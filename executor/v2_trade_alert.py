"""Telegram alerts for the v2 trader's daily session (alpha-engine-config-I13005).

Run by ``alpha-engine-v2-trade-alert.service``, which
``alpha-engine-trader-session.service`` starts when it ends, successfully or
not (``OnSuccess=`` and ``OnFailure=``).

**Why this exists.** When paper orders moved from this executor to the v2
trader (2026-11-03), the per-trade Telegram alerts stayed behind: the v2
trader is a public repository with no Telegram path, and it placed its first
13 orders on 2026-11-04 without a single alert. Three no-trade days before
that were equally silent.

**What it does.** Reads what the session WROTE, never the broker: the newest
``runs/trader.session/{day}/run.json`` and, when the run is ``ok``,
``trader/execution_shortfall/{day}.json``. It sends one trade alert per
filled order through :func:`executor.notifier.send_trade_alert` (the same
``#trades`` topic v1's fills used) and one essential session summary through
:func:`executor.notifier.send_daemon_status`. A refused book, a run that wrote
no record, or a session with no orders is said so in the summary, and so is
whether the session's order book was written (``trader_order_book_written``).

**Each order is announced when it is sent**, by
:mod:`executor.v2_release_alert` every five minutes in the session (Brian
2026-11-18: four orders released 09:45-10:30 ET all alerted at 10:31). So a
per-fill alert here is the FILL CONFIRMATION of an order already announced: its
trigger line names when the order was sent and why, joined by symbol from the
session's entry/exit watch, and reads as before when the watch is unreadable.

**Absent is not unreadable** (alpha-engine-config-I13284). S3 answers a GET
without ListBucket with AccessDenied whether the key is absent or merely
unreadable, so the run record decides: a shortfall file the run lists among
its ``outputs`` exists, and failing to read it is reported loudly as fills
that could not be read, never as "no orders". The process exits non-zero when
the summary was not delivered, the run record could not be read, or the
fills the run wrote could not be read, which pages through
``alpha-engine-trader-failed@``.

**Credentials.** The v2 store is read as the trader's own role, through the
profile named in the trader's env file. Everything else (the Telegram
secrets and topics in SSM) is read under this box's instance role, exactly as
v1's alerts are, so ``AWS_PROFILE`` is never put into this process's
environment.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, cast
from zoneinfo import ZoneInfo

from executor.notifier import send_daemon_status, send_trade_alert

logger = logging.getLogger(__name__)

#: What heals a failed or stalled session the same day (executor.v2_session_watchdog).
SESSION_WATCHDOG_AUTO_FIX = (
    "the session watchdog restarts a failed or stalled session within 5 minutes, from 09:45 ET "
    "to 10 minutes before the close, at most twice a day (never one an operator stopped, never "
    "under the kill switch); each restart sends its own notice"
)
TRADER_ENV = Path("/home/ec2-user/alpha-engine/infrastructure/trader-settings/trader.env")
RUNS_PREFIX = "runs/trader.session/"
#: The session's order book, read for the broker cost each sale realizes against.
ORDER_BOOK_PREFIX = "trader/order_books/"
#: The session's entry/exit watch (crucible-trader ``entry_timing.entry_watch_key``):
#: when and why each order was released, joined onto its fill alert.
ENTRY_WATCH_PREFIX = "trader/entry_watch/"
#: A run record older than this was not written by the session that just
#: ended: this run wrote nothing (it died before its manifest).
FRESH_WITHIN = dt.timedelta(hours=3)

#: The box's own disk, where a delivered session status leaves a marker so a rerun
#: of this unit the same day does not send the same message again
#: (alpha-engine-config-I14071: "NO ORDERS PLACED" for 11-30 went out three times
#: in 20 minutes as the watchdog restarted the session and each end started this unit).
STATE_DIR = Path("/home/ec2-user/.local/state/crucible-v2/trade-alert")

_NEW_YORK = ZoneInfo("America/New_York")


Doc = dict[str, object]


def _get(doc: Mapping[str, object] | None, key: str) -> object:
    return None if doc is None else doc.get(key)


def _docs(doc: Mapping[str, object] | None, key: str) -> list[Doc]:
    """A list of JSON objects under ``key``; anything else reads as empty."""
    value = _get(doc, key)
    if not isinstance(value, list):
        return []
    return [cast(Doc, item) for item in cast(list[object], value) if isinstance(item, dict)]


def _num(doc: Mapping[str, object], key: str) -> float:
    value = doc.get(key)
    return float(value) if isinstance(value, (int, float)) else 0.0


#: What S3 returns for a GET of an absent key: NoSuchKey with ListBucket on
#: the bucket, AccessDenied (403) without it. AccessDenied is also what an
#: unreadable key returns, so it reads as absent only when the run record does
#: not list the key among what it wrote (:func:`_read_shortfall`).
_ABSENT_CODES = frozenset({"NoSuchKey", "404", "AccessDenied", "403"})


def _error_code(exc: Exception) -> str:
    """The botocore ``Error.Code`` of ``exc``, or ``""`` for any other error."""
    response: object = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return ""
    error: object = cast(dict[str, object], response).get("Error")
    if not isinstance(error, dict):
        return ""
    return str(cast(dict[str, object], error).get("Code", ""))


class _Exceptions(Protocol):
    NoSuchKey: type[Exception]


class _Paginator(Protocol):
    def paginate(self, *, Bucket: str, Prefix: str) -> Iterable[Doc]: ...  # noqa: N803


class S3Client(Protocol):
    """The three S3 calls this module makes (a boto3 client, or a test fake)."""

    @property
    def exceptions(self) -> _Exceptions: ...

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]: ...  # noqa: N803

    def get_paginator(self, name: str) -> _Paginator: ...


@dataclass(frozen=True)
class Store:
    """The v2 store's bucket and key prefix, read through one S3 client."""

    client: S3Client
    bucket: str
    prefix: str

    def key(self, relative: str) -> str:
        return f"{self.prefix}/{relative}" if self.prefix else relative

    def read_json(self, relative: str) -> Doc | None:
        """The document, or ``None`` when absent (or AccessDenied); other errors raise.

        For readers that cannot tell absent from unreadable any better;
        :meth:`read` is the one that keeps the difference.
        """
        missing = self.client.exceptions.NoSuchKey
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self.key(relative))
        except missing:
            return None
        except Exception as exc:
            # The trader role has no bucket-level ListBucket, so S3 answers a
            # GET for an absent key with 403 AccessDenied, not NoSuchKey
            # (alpha-engine-config-I13279).
            if _error_code(exc) in _ABSENT_CODES:
                return None
            raise
        body = cast(BinaryIO, response["Body"])
        loaded: object = json.loads(body.read())
        return cast(Doc, loaded) if isinstance(loaded, dict) else None

    def read(self, relative: str) -> tuple[Doc | None, str | None]:
        """``(document, None)``, ``(None, None)`` when plainly absent, or ``(None, reason)``.

        ``reason`` is set whenever the object could not be read and S3 did not
        say it is absent: ``AccessDenied`` is returned as a reason (it may
        still mean absent; the caller decides from the run record), and so is
        any other error, instead of raising.
        """
        doc, reason, _ = self.read_stamped(relative)
        return doc, reason

    def read_stamped(self, relative: str) -> tuple[Doc | None, str | None, dt.datetime | None]:
        """:meth:`read`, plus when the object was last written (S3 ``LastModified``) if S3 said."""
        missing = self.client.exceptions.NoSuchKey
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self.key(relative))
            body = cast(BinaryIO, response["Body"])
            loaded: object = json.loads(body.read())
        except missing:
            return None, None, None
        except Exception as exc:
            code = _error_code(exc)
            if code in ("NoSuchKey", "404"):
                return None, None, None
            return None, code or type(exc).__name__, None
        if not isinstance(loaded, dict):
            return None, "not a JSON object", None
        modified = response.get("LastModified")
        return cast(Doc, loaded), None, modified if isinstance(modified, dt.datetime) else None

    def newest_run(self) -> tuple[str, dt.datetime] | None:
        """``(served day, LastModified)`` of the newest session run record."""
        newest: tuple[str, dt.datetime] | None = None
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.key(RUNS_PREFIX)):
            for obj in _docs(page, "Contents"):
                key = str(obj.get("Key", ""))
                modified = obj.get("LastModified")
                if not key.endswith("/run.json") or not isinstance(modified, dt.datetime):
                    continue
                if newest is None or modified > newest[1]:
                    newest = (key.rsplit("/", 2)[-2], modified)
        return newest


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=value`` lines of a systemd env file; comments and blanks skipped."""
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip().strip('"')
    return values


def open_store(env: Mapping[str, str]) -> Store:
    """The trader's store, read as the trader's role (its profile, its config file)."""
    import boto3  # pyright: ignore[reportMissingTypeStubs]
    import botocore.session  # pyright: ignore[reportMissingTypeStubs]

    uri = env["CRUCIBLE_TRADER_STORE_URI"]
    if not uri.startswith("s3://"):
        raise ValueError(f"CRUCIBLE_TRADER_STORE_URI is not an s3 URI: {uri!r}")
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    core = botocore.session.Session()
    if env.get("AWS_CONFIG_FILE"):
        core.set_config_variable("config_file", env["AWS_CONFIG_FILE"])  # pyright: ignore[reportUnknownMemberType]
    if env.get("AWS_PROFILE"):
        core.set_config_variable("profile", env["AWS_PROFILE"])  # pyright: ignore[reportUnknownMemberType]
    session = boto3.Session(botocore_session=core, region_name=env.get("AWS_REGION", "us-east-1"))
    client = cast(S3Client, session.client("s3"))  # pyright: ignore[reportUnknownMemberType]
    return Store(client, bucket, prefix.strip("/"))


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _held_reason(run: Mapping[str, object]) -> str | None:
    """Why an ``ok`` session served nothing, or ``None`` when it served.

    A held session (no predictions feed, say) ends ``ok`` with the
    ``trader_session_served`` flag at 0 and writes no execution_shortfall
    file; without this it read as "the book needed no orders".
    """
    for metric in _docs(run, "metrics"):
        if metric.get("name") == "trader_session_served" and metric.get("value") == 0:
            return str(metric.get("status_reason") or "none recorded")
    return None


#: How much of a store error the summary carries. Botocore's AccessDenied
#: text goes on to name the caller's role; that adds nothing to the page.
_REASON_CHARS = 160


def _short(reason: object) -> str:
    """``reason`` cut before any ARN, and to :data:`_REASON_CHARS`."""
    text = str(reason or "none recorded")
    cut = text.find("arn:")
    if cut > 0:
        text = text[:cut].removesuffix("User: ").rstrip(" :")
    return text if len(text) <= _REASON_CHARS else text[: _REASON_CHARS - 1] + "…"


def split_fills(orders: Iterable[Mapping[str, object]]) -> tuple[list[Doc], list[Doc], list[Doc]]:
    """``(filled, partly filled, not filled)`` orders of an execution_shortfall file.

    Filled means every share ordered filled. An order with some shares filled
    and not all is PARTLY filled and is never counted as filled: on 2026-11-10
    the summary said "7/7 orders filled" while CVLT had filled 220 of 657 and
    NTNX 817 of 1334.
    """
    full: list[Doc] = []
    partial: list[Doc] = []
    unfilled: list[Doc] = []
    for order in orders:
        filled, quantity = _num(order, "filled_quantity"), _num(order, "quantity")
        bucket = unfilled if filled <= 0 else full if filled >= quantity else partial
        bucket.append(dict(order))
    return full, partial, unfilled


def _fill_count(orders: list[Doc]) -> str:
    """``5/7 orders filled, 2 partly filled``: the headline count, partials named apart."""
    full, partial, _ = split_fills(orders)
    text = f"{len(full)}/{len(orders)} orders filled"
    return text + (f", {len(partial)} partly filled" if partial else "")


def shortfall_key(day: str) -> str:
    return f"trader/execution_shortfall/{day}.json"


def run_lists_output(run: Mapping[str, object], relative: str) -> bool:
    """Whether the run record says the run WROTE ``relative`` (store-relative key)."""
    keys = [str(o.get("key")) for o in _docs(run, "outputs")]
    link = _get(run, "money_path_link")
    if isinstance(link, dict):
        writes: object = cast(dict[str, object], link).get("money_path_writes")
        if isinstance(writes, list):
            keys += [str(w) for w in cast(list[object], writes)]
    return relative in keys


def order_book_line(run: Mapping[str, object]) -> str | None:
    """The session's order book, from the ``trader_order_book_written`` metric."""
    for metric in _docs(run, "metrics"):
        if metric.get("name") != "trader_order_book_written":
            continue
        if metric.get("status") == "OK" and _num(metric, "value") > 0:
            return "Order book: written"
        return f"*ORDER BOOK FAILED*: {_short(metric.get('status_reason'))}"
    return None


def _with_order_book(run: Mapping[str, object], lines: list[str]) -> str:
    book = order_book_line(run)
    return "\n".join([*lines, book] if book else lines)


def summarize(
    day: str,
    run: Mapping[str, object],
    shortfall: Mapping[str, object] | None,
    *,
    unreadable: str | None = None,
) -> str:
    """The essential one-message summary of a session.

    ``unreadable`` is why the execution_shortfall file the run wrote could not
    be read; the summary then says orders were placed and their fills are
    unknown, never "no orders".

    **A failed run is "no orders" only when it filed none.** The session runs
    all day (sells at 09:30, buys on their triggers until 15:55 ET), so a run
    that fails at 13:00 may have sent its sells and some buys; the trader files
    those orders before the run fails (``trader.session``'s run lists the
    execution_shortfall file among its outputs). Such a run is summarised with
    its orders, and ``NO ORDERS PLACED`` is said only of a failed run that
    filed no order at all.
    """
    if run.get("status") != "ok":
        failure = [
            f"Run status: {run.get('status')}",
            f"Reason: {run.get('reason') or 'none recorded'}",
        ]
        if unreadable is not None:
            return _with_order_book(
                run,
                [
                    f"*v2 session {day}: RUN FAILED after ORDERS WERE PLACED — fill details "
                    f"unreadable ({_short(unreadable)})*",
                    *failure,
                    f"The run wrote {shortfall_key(day)} before it failed but this alert could not "
                    "read it; check the broker for what is working and what filled.",
                    f"Auto-fix: {SESSION_WATCHDOG_AUTO_FIX}. Orders already at the broker stand. "
                    "Resolution: if no restart notice follows, fix the cause, then rerun today (a "
                    "rerun adopts the orders already sent and never resends them).",
                ],
            )
        orders = _docs(shortfall, "orders")
        if orders:
            full, partial, _ = split_fills(orders)
            partly = f", {len(partial)} partly filled" if partial else ""
            return _with_order_book(
                run,
                [
                    f"*v2 session {day}: RUN FAILED after {len(orders)} order(s) placed, {len(full)} filled{partly}*",
                    *failure,
                    *_order_lines(shortfall, orders),
                    f"Auto-fix: {SESSION_WATCHDOG_AUTO_FIX}. Orders already at the broker stand. "
                    "Resolution: if no restart notice follows, fix the cause, then rerun today (a "
                    "rerun adopts the orders already sent and never resends them).",
                ],
            )
        return _with_order_book(
            run,
            [
                f"*v2 session {day}: NO ORDERS PLACED*",
                f"Run status: {run.get('status')}",
                f"Reason: {run.get('reason') or 'none recorded'}",
                f"Auto-fix: {SESSION_WATCHDOG_AUTO_FIX}. "
                "Resolution: if no restart notice follows, fix the cause, or rerun today.",
            ],
        )
    held = _held_reason(run)
    if held is not None:
        return _with_order_book(
            run,
            [
                f"*v2 session {day}: HELD, NO ORDERS PLACED*",
                f"Reason: {held}",
                "Resolution: once the missing input is published, rerun the session today.",
            ],
        )
    if unreadable is not None:
        return _with_order_book(
            run,
            [
                f"*v2 session {day}: ORDERS PLACED — fill details unreadable ({_short(unreadable)})*",
                f"The run wrote {shortfall_key(day)} but this alert could not read it, "
                "so no per-fill alert was sent and the fills are unconfirmed here.",
                "Auto-fix: none. Resolution: give the trader role read on trader/execution_shortfall/, "
                "then start alpha-engine-v2-trade-alert.service within 3 hours of the session to resend its alerts.",
            ],
        )
    orders = _docs(shortfall, "orders")
    if not orders:
        reason = _get(shortfall, "reason") or "the book needed no orders"
        return _with_order_book(run, [f"*v2 session {day}: no orders*", str(reason)])
    lines = [f"*v2 session {day}: {_fill_count(orders)}*", *_order_lines(shortfall, orders)]
    return _with_order_book(run, lines)


def _order_lines(shortfall: Mapping[str, object] | None, orders: list[Doc]) -> list[str]:
    """What the filed orders did: notional filled each way, shortfall, unfilled, champion."""
    filled = [o for o in orders if _num(o, "filled_quantity") > 0]
    sells = sum(_num(o, "notional_usd") for o in filled if o.get("side") == "sell")
    buys = sum(_num(o, "notional_usd") for o in filled if o.get("side") == "buy")
    lines = [f"Sells {_money(sells)} · Buys {_money(buys)}"]
    for metric in _docs(shortfall, "metrics"):
        if metric.get("name") == "execution_shortfall_bps" and metric.get("value") is not None:
            lines.append(f"Shortfall {_num(metric, 'value'):+.1f} bps ({metric.get('status')})")
    _, partial, not_filled = split_fills(orders)
    if partial:
        shares = (f"{o.get('symbol')} {_num(o, 'filled_quantity'):,.0f}/{_num(o, 'quantity'):,.0f}" for o in partial)
        lines.append(f"PARTLY FILLED: {', '.join(shares)}")
    if not_filled:
        lines.append(f"UNFILLED: {', '.join(str(o.get('symbol')) for o in not_filled)}")
    champion = _get(shortfall, "champion")
    if champion:
        lines.append(f"Champion: {champion}")
    return lines


@dataclass(frozen=True)
class Outcome:
    """What one alert run delivered, and whether it must page."""

    delivered: int
    summary_delivered: bool
    run_unreadable: bool = False
    #: The run wrote fills this alert could not read: no per-fill alert went out.
    fills_unreadable: bool = False

    @property
    def failed(self) -> bool:
        return not self.summary_delivered or self.run_unreadable or self.fills_unreadable


def _status_once(status: Callable[..., bool], text: str, *, day: str, state_dir: Path) -> bool:
    """Send a session status once per day and condition.

    The condition is the whole message (day, verdict, reason, order counts): a
    restart that places orders or fails for another reason changes it and sends,
    an identical repeat does not. The marker is written only after delivery, so a
    failed send is retried by the next run. A suppressed repeat returns True (it
    was delivered earlier), so it never fails the unit. An unusable state
    directory sends rather than stays silent.
    """
    headline = text.split("\n", 1)[0]
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    marker = state_dir / f"{day}-{digest}"
    try:
        if marker.exists():
            logger.info("v2 trade alert: already sent today, not repeating: %s", headline)
            return True
    except OSError:
        logger.warning("v2 trade alert: cannot read %s; sending", marker, exc_info=True)
    delivered = bool(status(text, essential=True))
    if delivered:
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            marker.write_text(f"{dt.datetime.now(dt.UTC).isoformat()}\n{headline}\n")
        except OSError:
            logger.warning("v2 trade alert: could not record %s", marker, exc_info=True)
    return delivered


def _read_shortfall(store: Store, day: str, run: Mapping[str, object]) -> tuple[Doc | None, str | None]:
    """``(shortfall, unreadable reason)`` for an ``ok`` run.

    AccessDenied reads as absent only when the run does not list the file
    among its outputs: a held session writes none, and the trader role has no
    ListBucket to say NoSuchKey (alpha-engine-config-I13279).
    """
    key = shortfall_key(day)
    written = run_lists_output(run, key)
    shortfall, reason = store.read(key)
    if reason is not None:
        if reason in _ABSENT_CODES and not written:
            return None, None
        return None, reason
    if shortfall is None and written:
        return None, "listed in the run's outputs but not found"
    return shortfall, None


def _avg_costs(store: Store, day: str) -> dict[str, float]:
    """Each held name's broker average cost, from the session's own order book.

    The book's ``avg_cost_usd`` is IB's ``avgCost`` read at the session start,
    before any of the day's orders (crucible-trader: the hard-risk read). An
    unreadable book, or one written before the column existed, gives no costs
    and the alert goes out without a realized line rather than not at all.
    """
    book, _ = store.read(f"{ORDER_BOOK_PREFIX}{day}.json")
    costs: dict[str, float] = {}
    for row in _docs(book, "rows"):
        cost = row.get("avg_cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost > 0:
            costs[str(row.get("ticker"))] = float(cost)
    return costs


def realized_on_sale(price: float, shares: int, avg_cost: float | None) -> tuple[float, float] | None:
    """(realized P&L in dollars, return in percent) of selling ``shares`` at
    ``price`` against ``avg_cost``, before commission; None with no cost."""
    if avg_cost is None or avg_cost <= 0 or price <= 0 or shares <= 0:
        return None
    return round((price - avg_cost) * shares, 2), (price / avg_cost - 1.0) * 100.0


def _releases(store: Store, day: str) -> tuple[Doc | None, dict[str, Doc]]:
    """``(watch, entry by symbol)`` of the session's entry/exit watch; empty when unreadable.

    One order per name per day (crucible-trader ``order_router``), so the
    symbol joins a fill to the entry that released it.
    """
    watch, _ = store.read(f"{ENTRY_WATCH_PREFIX}{day}.json")
    return watch, {str(e.get("symbol")): e for e in _docs(watch, "entries") if e.get("symbol")}


def fill_trigger(day: str, order: Mapping[str, object], watch: Doc | None, entry: Doc | None) -> str:
    """The per-fill alert's ``Trigger:`` text.

    With the order's watch entry: when it was sent and why, so the fill reads
    as the confirmation of the order already announced at its release
    (:mod:`executor.v2_release_alert`). Without one: the book and decision
    price, as before.
    """
    if entry is None or not entry.get("released_at_utc"):
        return f"v2 book {day} (decision ${_num(order, 'decision_price'):,.2f})"
    # Imported here: executor.v2_release_alert imports this module.
    from executor.v2_release_alert import release_time_et, why

    return f"fill of the order sent {release_time_et(entry)}: {why(entry, watch)}"


def run_alerts(
    store: Store,
    *,
    now: dt.datetime,
    trade: Callable[..., bool] = send_trade_alert,
    status: Callable[..., bool] = send_daemon_status,
    state_dir: Path | None = None,
) -> Outcome:
    """Send the session's alerts; returns what was delivered.

    Each status message goes once per day and condition (:func:`_status_once`);
    per-fill alerts are untouched.
    """
    state = STATE_DIR if state_dir is None else state_dir
    newest = store.newest_run()
    today = now.astimezone(_NEW_YORK).date().isoformat()
    if newest is None or now - newest[1] > FRESH_WITHIN:
        ok = _status_once(
            status,
            f"*v2 session {today}: NO RUN RECORD*\n"
            "The session ended without writing runs/trader.session/{day}/run.json. "
            "It runs all day, so orders it sent before it died may be at the broker; "
            "check the broker. The unit's own failure page carries its journal.",
            day=today,
            state_dir=state,
        )
        return Outcome(int(bool(ok)), bool(ok))
    day = newest[0]
    run, run_error = store.read(f"{RUNS_PREFIX}{day}/run.json")
    if run is None:
        reason = run_error or "listed but not found"
        ok = _status_once(
            status,
            f"*v2 session {day}: RUN RECORD UNREADABLE ({_short(reason)})*\n"
            "Whether orders were placed is unknown here; no per-fill alert was sent.\n"
            "Auto-fix: none. Resolution: give the trader role read on runs/trader.session/, "
            "then start alpha-engine-v2-trade-alert.service within 3 hours of the session.",
            day=day,
            state_dir=state,
        )
        return Outcome(int(bool(ok)), bool(ok), run_unreadable=True)
    # A failed run is read too when it FILED its orders before failing (the
    # all-day session can fail after its sells and some buys went out).
    shortfall, unreadable = (
        _read_shortfall(store, day, run)
        if run.get("status") == "ok" or run_lists_output(run, shortfall_key(day))
        else (None, None)
    )
    costs = _avg_costs(store, day) if _docs(shortfall, "orders") else {}
    watch, released = _releases(store, day) if _docs(shortfall, "orders") else (None, {})
    sent = 0
    for order in _docs(shortfall, "orders"):
        quantity = _num(order, "filled_quantity")
        if quantity <= 0:
            continue
        price = _num(order, "fill_price") or _num(order, "decision_price")
        realized = (
            realized_on_sale(price, int(quantity), costs.get(str(order.get("symbol"))))
            if order.get("side") == "sell"
            else None
        )
        ok = trade(
            "BUY" if order.get("side") == "buy" else "SELL",
            str(order.get("symbol")),
            int(quantity),
            price,
            trigger=fill_trigger(day, order, watch, released.get(str(order.get("symbol")))),
            source="crucible v2 trader",
            fill_time=order.get("submitted_at_utc"),
            realized_pnl=None if realized is None else realized[0],
            realized_return_pct=None if realized is None else realized[1],
        )
        sent += int(bool(ok))
    delivered = _status_once(
        status, summarize(day, run, shortfall, unreadable=unreadable), day=day, state_dir=state
    )
    return Outcome(sent + int(delivered), delivered, fills_unreadable=unreadable is not None)


def main(argv: list[str] | None = None, *, now: dt.datetime | None = None) -> int:
    """``python -m executor.v2_trade_alert``; takes no arguments."""
    if argv:
        print(f"usage: v2_trade_alert (no arguments); got {argv!r}", file=sys.stderr)
        return 2
    store = open_store(read_env_file(TRADER_ENV))
    outcome = run_alerts(store, now=now or dt.datetime.now(dt.UTC))
    logger.info("v2 trade alerts delivered: %d", outcome.delivered)
    if outcome.run_unreadable:
        logger.error("v2 trade alert: the session's run record could not be read")
    if outcome.fills_unreadable:
        logger.error("v2 trade alert: the session's fills could not be read; no per-fill alert was sent")
    if not outcome.summary_delivered:
        logger.error("v2 trade alert: the session summary was not delivered")
    return 1 if outcome.failed else 0


if __name__ == "__main__":
    from krepis.logging import guard_entrypoint, setup_logging

    from executor.config_loader import get_flow_doctor_yaml_path

    setup_logging("v2-trade-alert", flow_doctor_yaml=get_flow_doctor_yaml_path())
    with guard_entrypoint():
        code = main(sys.argv[1:])
    sys.exit(code)

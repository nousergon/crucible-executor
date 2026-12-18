"""IB Gateway build retirement: warn before it, name it after (alpha-engine-config-I16299).

**Why this exists.** On 2026-12-17 the v2 trader session failed three times
because IB Gateway never opened its API port: IBKR stopped accepting gateway
build 1044.1g on 2026-12-15, and the login dialog said "The version of the
application you are running, 1044.1g, is no longer supported." IB had warned
two months earlier: every API session on that build got warning 2172, "...
will be desupported on 20261215". Nothing read it, and the failure page said
"re-authenticate", which was the wrong action.

Two pieces, both used by the connect paths in :mod:`executor.ibkr` and
:mod:`executor.v2_market_alert`:

* :func:`report_ib_warning` reads IB warning 2172 and, when the desupport date
  is :data:`DESUPPORT_ALERT_DAYS` days away or less, logs a WARNING and sends
  an ops alert through :func:`executor.notifier.publish_ops_alert`. At
  :data:`DESUPPORT_ACT_DAYS` or less the alert becomes an ERROR that asks the
  operator to run the upgrade.
* :func:`gateway_human_action` names the cause when the gateway never opens its
  port: if the newest IBC log shows the "no longer supported" dialog, the
  action is the build upgrade (:data:`UPGRADE_STEP`), not a re-login.

Neither ever raises into the connect path: a failure here is logged and the
caller carries on with what it would have done anyway.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from executor.v2_market_alert import Broker

logger = logging.getLogger(__name__)

#: IB's "this API version / gateway build will be desupported on YYYYMMDD".
IB_WARNING_DESUPPORT = 2172
#: Alert when the desupport date is this many days away or less.
DESUPPORT_ALERT_DAYS = 45
#: At this many days or less the alert asks the operator to act.
DESUPPORT_ACT_DAYS = 14
_DESUPPORT_DATE = re.compile(r"desupported\s+on\s+(\d{8})", re.IGNORECASE)

#: Where IBC writes one log per gateway start on the trader box.
IBC_LOG_DIR = Path("/home/ec2-user/ibc/logs")
#: The login dialog text IBC logs when IB refuses the installed build.
RETIRED_BUILD_TEXT = "is no longer supported"
#: Read at most this much of the newest IBC log's tail.
_IBC_LOG_TAIL_BYTES = 512 * 1024

GENERIC_GATEWAY_ACTION = "HUMAN ACTION: check ibgateway.service and the IB Gateway login on the trader box"
#: How the operator replaces a retired build. The one home for this text: the
#: 2172 alert, the port-never-opened diagnosis and the shell wait all read it.
UPGRADE_STEP = (
    "run sudo bash infrastructure/upgrade-ibgateway.sh <new build> on the trader box "
    "in a maintenance window (DOCS.md section 5)"
)
RETIRED_BUILD_ACTION = f"IB retired this gateway build: {UPGRADE_STEP}"
HUMAN_ACTION_RETIRED_BUILD = f"HUMAN ACTION: {RETIRED_BUILD_ACTION}"

#: The alert's dedup window: one alert per (date, severity) per day, across
#: processes (the marker lives in alerts.publish's S3 dedup store).
DEDUP_WINDOW_MIN = 24 * 60

#: (desupport date, act, UTC day) already alerted on by this process. Keyed on
#: ``act`` too, so the 14-day error still fires after the 45-day warning.
_ALERTED: set[tuple[dt.date, bool, dt.date]] = set()

Alert = Callable[..., bool]


def parse_desupport_date(message: str) -> dt.date | None:
    """The date in an IB 2172 warning text, or None if it carries none."""
    match = _DESUPPORT_DATE.search(message or "")
    if match is None:
        return None
    try:
        return dt.datetime.strptime(match.group(1), "%Y%m%d").date()
    except ValueError:
        return None


def _default_alert(
    message: str,
    *,
    severity: str,
    source: str,
    dedup_key: str | None = None,
    dedup_window_min: int | None = None,
) -> bool:
    from executor.notifier import publish_ops_alert

    return publish_ops_alert(
        message, severity=severity, source=source, dedup_key=dedup_key, dedup_window_min=dedup_window_min,
    )


def report_ib_warning(
    code: object,
    message: object,
    *,
    today: dt.date | None = None,
    alert: Alert | None = None,
) -> bool:
    """Alert on IB warning 2172 when the desupport date is near. True if it alerted.

    Called by :func:`desupport_watch` after the connect returns, never from
    inside an ``errorEvent`` callback. It never raises.
    """
    try:
        if not isinstance(code, int | str) or str(code).strip() != str(IB_WARNING_DESUPPORT):
            return False
        text = str(message)
        when = parse_desupport_date(text)
        if when is None:
            logger.warning("IB warning 2172 carried no desupport date: %s", text[:200])
            return False
        today = today or dt.datetime.now(dt.UTC).date()
        days = (when - today).days
        if days > DESUPPORT_ALERT_DAYS:
            logger.info("IB Gateway build desupported on %s (%d days away): %s", when, days, text[:200])
            return False
        logger.warning(
            "IB Gateway build will be desupported on %s, %d day(s) away (IB warning 2172): %s",
            when,
            days,
            text[:200],
        )
        act = days <= DESUPPORT_ACT_DAYS
        if (when, act, today) in _ALERTED:
            return False
        body = (
            f"IB Gateway build desupported on {when.isoformat()} ({days} day(s) away)\n"
            f"IB warning 2172: {text[:300]}\n"
            "Impact: once IB stops accepting the build, the gateway never opens its API port "
            "and no session can trade.\n"
            + (
                f"You: {UPGRADE_STEP} before {when.isoformat()}."
                if act
                else f"You: plan the upgrade before that date: {UPGRADE_STEP}."
            )
        )
        severity = "error" if act else "warning"
        delivered = (alert or _default_alert)(
            body,
            severity=severity,
            source="ibgateway_desupport",
            dedup_key=f"ib-2172-{when.isoformat()}-{severity}-{today.isoformat()}",
            dedup_window_min=DEDUP_WINDOW_MIN,
        )
        if not delivered:
            return False
        _ALERTED.add((when, act, today))
        return True
    except Exception as exc:  # noqa: BLE001 -- an errorEvent handler must never raise
        logger.warning("IB warning 2172 check failed: %s: %s", type(exc).__name__, exc)
        return False


@contextlib.contextmanager
def desupport_watch(ib: object, *, alert: Alert | None = None) -> Generator[None]:
    """Report IB warning 2172 for the messages ``ib`` emits inside the block.

    The ``errorEvent`` callback only records the warning; the report (and its
    alert publish) runs after the block ends, outside ib_insync's event loop.
    """
    seen: list[tuple[object, object]] = []

    def _on_error(_req_id: object, code: object, message: object = "", *_rest: object) -> None:
        if str(code).strip() == str(IB_WARNING_DESUPPORT):
            seen.append((code, message))

    error_event = getattr(ib, "errorEvent", None)
    if error_event is not None:
        error_event.connect(_on_error)
    try:
        yield
    finally:
        if error_event is not None:
            error_event.disconnect(_on_error)
        for code, message in seen:
            report_ib_warning(code, message, alert=alert)


def _ibc_log_tail(log_dir: Path | None) -> tuple[Path, str] | None:
    directory = IBC_LOG_DIR if log_dir is None else log_dir
    try:
        logs = [path for path in directory.iterdir() if path.is_file()]
        if not logs:
            return None
        newest = max(logs, key=lambda path: path.stat().st_mtime)
        with newest.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - _IBC_LOG_TAIL_BYTES))
            return newest, stream.read(_IBC_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
    except OSError as exc:
        logger.info("IBC log not read (%s): %s", directory, exc)
        return None


def retired_build_in_ibc_log(log_dir: Path | None = None) -> bool:
    """Whether the bounded tail of the newest IBC log shows a retired build."""
    log = _ibc_log_tail(log_dir)
    return log is not None and RETIRED_BUILD_TEXT in log[1]


def gateway_human_action(default: str, log_dir: Path | None = None) -> str:
    """The HUMAN ACTION for a gateway whose port never opened.

    The upgrade script when IBC logged a retired build, otherwise ``default``.
    """
    return HUMAN_ACTION_RETIRED_BUILD if retired_build_in_ibc_log(log_dir) else default


#: Exit codes of ``--api-ready``: 0 ready; 2 never retry (no usable client id,
#: or the gateway is logged in to a LIVE account); a timeout comes from the
#: caller's ``timeout``.
API_READY_OK = 0
API_READY_REFUSED = 2

ReadBroker = Callable[..., "Broker"]


def allocation_error(env: Mapping[str, str], client_id_text: str) -> str | None:
    """Why the read-only readiness session must not connect, or None.

    The client id is the market notices' own (``CRUCIBLE_V2_ALERT_IB_CLIENT_ID``,
    set only in their units); the trader's session and master ids from its env
    file and v1's ids are refused, as :func:`executor.v2_market_alert.read_broker`
    refuses them.
    """
    from executor.v2_market_alert import CLIENT_ID_VAR, refused_client_ids

    if not client_id_text.isdigit():
        return f"{CLIENT_ID_VAR} is unset or not a number"
    if int(client_id_text) in refused_client_ids(env):
        return f"client id {client_id_text} is one the trader or v1 uses"
    return None


def api_ready(
    env: Mapping[str, str],
    client_id: int,
    *,
    read: ReadBroker | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Poll a READ-ONLY API session until the gateway answers on a paper account.

    Returns :data:`API_READY_OK`, or :data:`API_READY_REFUSED` for a refused
    client id or a live account (never retried). Any other failure retries;
    the caller bounds the wait.
    """
    from executor.v2_market_alert import read_broker

    reader = read or read_broker
    while True:
        result = reader(env, client_id, want_orders=False)
        if result.error is None and result.account_kind == "paper":
            return API_READY_OK
        if result.error is None and result.account_kind == "live":
            print("the gateway is logged in to a LIVE account; refusing", file=sys.stderr)
            return API_READY_REFUSED
        if result.error is not None and result.error.startswith("client id "):
            print(result.error, file=sys.stderr)
            return API_READY_REFUSED
        sleep(2)


def _main() -> int:
    """``python -m executor.ibgateway_health MODE``.

    ``--retired-build-action`` prints the HUMAN ACTION for a gateway whose port
    never opened (``infrastructure/wait-for-ibgateway.sh``).
    ``--ibc-log-tail`` prints the tail of the newest IBC log.
    ``--api-ready`` waits for a read-only paper-account handshake, on the
    client id in ``CRUCIBLE_V2_ALERT_IB_CLIENT_ID`` against the trader's env
    file; with ``--check-only`` it only validates that allocation
    (``infrastructure/upgrade-ibgateway.sh``).
    """
    from executor.v2_market_alert import CLIENT_ID_VAR
    from executor.v2_trade_alert import TRADER_ENV, read_env_file

    parser = argparse.ArgumentParser(description="IB Gateway health")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--retired-build-action", action="store_true")
    modes.add_argument("--ibc-log-tail", action="store_true")
    modes.add_argument("--api-ready", action="store_true")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--env-file", type=Path, default=TRADER_ENV)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.retired_build_action:
        print(gateway_human_action(GENERIC_GATEWAY_ACTION, args.log_dir))
        return 0
    if args.ibc_log_tail:
        log = _ibc_log_tail(args.log_dir)
        if log is not None:
            name, tail = log
            print(f"IBC log tail ({name}):")
            print("\n".join(tail.splitlines()[-40:]))
        return 0
    try:
        env = read_env_file(args.env_file)
    except OSError as exc:
        print(f"trader env file not readable: {exc}", file=sys.stderr)
        return API_READY_REFUSED
    raw = os.environ.get(CLIENT_ID_VAR, "").strip()
    refused = allocation_error(env, raw)
    if refused is not None:
        print(refused, file=sys.stderr)
        return API_READY_REFUSED
    if args.check_only:
        return API_READY_OK
    return api_ready(env, int(raw))


if __name__ == "__main__":
    raise SystemExit(_main())

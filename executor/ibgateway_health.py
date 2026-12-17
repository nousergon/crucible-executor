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
  action is the upgrade script, not a re-login.

Neither ever raises into the connect path: a failure here is logged and the
caller carries on with what it would have done anyway.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import logging
import re
from collections.abc import Callable, Generator
from pathlib import Path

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

UPGRADE_SCRIPT = "infrastructure/upgrade-ibgateway.sh"
RETIRED_BUILD_ACTION = f"IB retired this gateway build: run {UPGRADE_SCRIPT} on the trader box"
HUMAN_ACTION_RETIRED_BUILD = f"HUMAN ACTION: {RETIRED_BUILD_ACTION}"

#: The alert's dedup window: one alert per (date, severity) per day, across
#: processes (the marker lives in alerts.publish's S3 dedup store).
DEDUP_WINDOW_MIN = 24 * 60

#: (desupport date, act, UTC day) already alerted on by this process. Keyed on
#: ``act`` too, so the 14-day error still fires after the 45-day warning.
_ALERTED: set[tuple[dt.date, bool, dt.date]] = set()

Alert = Callable[..., None]


def parse_desupport_date(message: str) -> dt.date | None:
    """The date in an IB 2172 warning text, or None if it carries none."""
    match = _DESUPPORT_DATE.search(message or "")
    if match is None:
        return None
    try:
        return dt.datetime.strptime(match.group(1), "%Y%m%d").date()
    except ValueError:
        return None


def desupport_days_left(message: str, today: dt.date) -> int | None:
    """Days from ``today`` to the desupport date in ``message`` (negative once past)."""
    when = parse_desupport_date(message)
    return None if when is None else (when - today).days


def _default_alert(
    message: str,
    *,
    severity: str,
    source: str,
    dedup_key: str | None = None,
    dedup_window_min: int | None = None,
) -> None:
    from executor.notifier import publish_ops_alert

    publish_ops_alert(message, severity=severity, source=source, dedup_key=dedup_key, dedup_window_min=dedup_window_min)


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
                f"You: run {UPGRADE_SCRIPT} on the trader box before {when.isoformat()}."
                if act
                else f"You: plan the upgrade ({UPGRADE_SCRIPT} on the trader box) before that date."
            )
        )
        severity = "error" if act else "warning"
        (alert or _default_alert)(
            body,
            severity=severity,
            source="ibgateway_desupport",
            dedup_key=f"ib-2172-{when.isoformat()}-{severity}-{today.isoformat()}",
            dedup_window_min=DEDUP_WINDOW_MIN,
        )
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


def retired_build_in_ibc_log(log_dir: Path | None = None) -> bool:
    """True when the newest IBC log (default :data:`IBC_LOG_DIR`) shows IB's
    "no longer supported" dialog.

    Never raises: anything unreadable is False.
    """
    log_dir = IBC_LOG_DIR if log_dir is None else log_dir
    try:
        logs = [p for p in log_dir.iterdir() if p.is_file()]
        if not logs:
            return False
        newest = max(logs, key=lambda p: p.stat().st_mtime)
        with newest.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - _IBC_LOG_TAIL_BYTES))
            tail = fh.read().decode("utf-8", errors="replace")
        return RETIRED_BUILD_TEXT in tail
    except Exception as exc:  # noqa: BLE001 -- cause naming must never mask the real failure
        logger.info("IBC log not read for a retired-build check (%s): %s", log_dir, exc)
        return False


def gateway_human_action(default: str, log_dir: Path | None = None) -> str:
    """The HUMAN ACTION for a gateway whose port never opened.

    The upgrade script when IBC logged a retired build, otherwise ``default``.
    """
    return HUMAN_ACTION_RETIRED_BUILD if retired_build_in_ibc_log(log_dir) else default

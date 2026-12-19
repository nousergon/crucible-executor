"""Page on a closed paper API port before the open or after a same-day late boot.

The watchdog starts this check through the tick at the session open. After
that tick, a boot timer checks during the open session, shortening the
gateway startup grace when it would otherwise put the check past the close. Both use the same dated key.
"""

from __future__ import annotations

import datetime as dt
import logging
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Literal

from krepis.trading_calendar import is_trading_day, session_close_et

from executor.ibgateway_health import GENERIC_GATEWAY_ACTION, gateway_human_action
from executor.ibkr import gateway_port_listening
from executor.session_schedule import (
    BOOT_TIMER,
    NEW_YORK,
    SystemdReadError,
    boot_uptime,
    default_boot_grace,
    read_boot_grace,
    read_schedule,
    run_systemd,
)
from executor.v2_market_alert import GATEWAY_UNIT, PAPER_PORT, Runner, unit_state

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"

#: Let the gateway ride out a service restart inside this check's own deadline.
WAIT = dt.timedelta(seconds=60)
POLL = dt.timedelta(seconds=2)
CONNECT_TIMEOUT_S = 1.0
RETRY_PAUSE = dt.timedelta(seconds=5)
#: One page per day: the publisher's dedup window for the dated key.
DEDUP_WINDOW_MIN = 24 * 60

SOURCE = "crucible-executor/executor/v2_preopen_gateway.py"

#: Which boot this box last held a boot activation in (see ``_record_boot_hold``).
STATE_DIR = Path("/home/ec2-user/.local/state/crucible-v2/preopen-gateway")
BOOT_ID_FILE = Path("/proc/sys/kernel/random/boot_id")

Outcome = Literal[
    "outside_window",
    "open",
    "booting",
    "alerted",
    "alert_failed",
]

Probe = Callable[[], bool]
Alert = Callable[[str, str], bool]


@dataclass(frozen=True)
class Result:
    """One run, as its log line records it."""

    outcome: Outcome
    day: str
    port: int = PAPER_PORT
    waited_s: float = 0.0
    gateway_unit: str = ""
    detail: str = ""


_gateway_probe = partial(gateway_port_listening, HOST, PAPER_PORT, timeout_s=CONNECT_TIMEOUT_S)


def wait_for_port(
    probe: Probe,
    *,
    wait: dt.timedelta = WAIT,
    poll: dt.timedelta = POLL,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, float]:
    """``(open, seconds waited)``: probe until open or ``wait`` has passed."""
    start = clock()
    while True:
        if probe():
            return True, clock() - start
        waited = clock() - start
        if waited >= wait.total_seconds():
            return False, waited
        sleep(min(poll.total_seconds(), wait.total_seconds() - waited))


def _at(day: dt.date, time_of_day: dt.time) -> dt.datetime:
    return dt.datetime.combine(day, time_of_day, NEW_YORK)


def decide(
    uptime_after_probe: dt.timedelta,
    port_open: bool,
    last_tick: bool,
    boot_grace: dt.timedelta | None,
) -> Literal["page", "wait", "ok"]:
    """Decide on the boot clock as it read when the probe finished.

    An unreadable boot grace (``None``) never holds a page: unknown is not booting.
    """
    if port_open:
        return "ok"
    if not last_tick and boot_grace is not None and uptime_after_probe < boot_grace:
        return "wait"
    return "page"


def _boot_grace(run: Runner) -> tuple[dt.timedelta | None, str]:
    """The effective ``OnBootSec``, and why it is not systemd's answer when it is not.

    systemd is slowest at boot, when a read can time out while the gateway is
    still logging in. Then the timer's unit-file ``OnBootSec`` stands in. It
    holds a page only while the uptime is under it and, on the boot path, only
    at the first activation of the boot (see ``check``). ``None`` (no grace at
    all) only when that file cannot be read either.
    """
    try:
        return read_boot_grace(run), ""
    except SystemdReadError as exc:
        reason = f"boot grace unreadable: {str(exc)[:160]}"
    try:
        fallback = default_boot_grace()
    except (OSError, ValueError) as exc:
        return None, f"{reason}; no default either: {str(exc)[:80]}"
    return fallback, f"{reason}; used the {BOOT_TIMER} default of {fallback // dt.timedelta(minutes=1)} min"


def record_boot_hold(state_dir: Path, boot_id_file: Path) -> bool:
    """Record that a boot activation held this boot; ``True`` if none had before.

    Any read or write failure answers ``False``, which never holds a page.
    """
    try:
        boot = boot_id_file.read_text(encoding="ascii").strip()
        marker = state_dir / "boot-hold"
        if marker.is_file() and marker.read_text(encoding="ascii").strip() == boot:
            return False
        state_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(boot + "\n", encoding="ascii")
    except OSError:
        return False
    return True


def _record_boot_hold() -> bool:
    return record_boot_hold(STATE_DIR, BOOT_ID_FILE)


def alert_message(
    day: str, *, at: str, waited_s: float, gateway_unit: str, since_boot: dt.timedelta | None,
    opening: dt.datetime, note: str = "",
) -> str:
    """``since_boot`` is set for the boot activation. Its timer also fires when it is
    started on a box that booted hours ago, so the text states the measured uptime
    rather than calling every activation a late boot. ``note`` says what the
    check could not read, so the page does not read as a fully informed one."""
    if since_boot is None:
        timing = "before the open"
        impact = f"The {opening.astimezone(NEW_YORK):%H:%M} v2 trader session will fail if this port stays closed."
    else:
        timing = f"{since_boot // dt.timedelta(minutes=1)} min after boot"
        impact = "The running session or its watchdog may need to reconnect."
    action = gateway_human_action(GENERIC_GATEWAY_ACTION)
    return (
        f"*IB Gateway API port closed {timing} — {day}*\n"
        f"{HOST}:{PAPER_PORT} accepted no connection for {waited_s:.0f} s at {at} ET; "
        f"{GATEWAY_UNIT} is {gateway_unit}. {impact}\n"
        + (f"Note: {note}.\n" if note else "")
        + action
    )


def _publish(message: str, dedup_key: str) -> bool:
    """Confirmed delivery, as the executor's one ops-alert contract reports it."""
    from executor.notifier import publish_ops_alert

    return publish_ops_alert(
        message, severity="error", source=SOURCE, dedup_key=dedup_key, dedup_window_min=DEDUP_WINDOW_MIN,
    )


_now_utc = partial(dt.datetime.now, dt.UTC)


def _send(alert: Alert, text: str, key: str) -> tuple[bool, str]:
    try:
        if alert(text, key):
            return True, ""
        return False, "no channel confirmed delivery"
    except Exception as exc:  # noqa: BLE001 -- an undelivered page is retried, never raised
        return False, f"{type(exc).__name__}: {exc}"[:200]


def check(
    *,
    boot_catchup: bool = False,
    now: Callable[[], dt.datetime] = _now_utc,
    probe: Probe = _gateway_probe,
    alert: Alert = _publish,
    run: Runner = run_systemd,
    wait: Callable[[Probe], tuple[bool, float]] = wait_for_port,
    sleep: Callable[[float], None] = time.sleep,
    uptime: Callable[[], dt.timedelta] = boot_uptime,
    boot_hold: Callable[[], bool] = _record_boot_hold,
) -> Result:
    """Check on a watchdog tick or once after a late boot."""
    start = now().astimezone(NEW_YORK)
    local_day = start.date()
    day = local_day.isoformat()
    if not is_trading_day(local_day):
        return Result("outside_window", day)
    close = _at(local_day, session_close_et(local_day))
    if start >= close:
        return Result("outside_window", day)

    # An unreadable schedule raises to guard_entrypoint, so flow-doctor pages it,
    # unlike an unreadable boot grace. Without the schedule the check cannot
    # tell whether it is inside its window: paging the gateway port from here
    # would page on every off-window tick and boot, and staying silent would
    # hide the broken read. The grace has a fallback; the schedule has none.
    schedule = read_schedule(local_day, run)
    if schedule.session_open.astimezone(NEW_YORK).date() != local_day:
        return Result("outside_window", day)
    if boot_catchup:
        if start <= schedule.final_tick:
            return Result("outside_window", day)
    elif not schedule.first_tick <= start < schedule.next_tick:
        return Result("outside_window", day)

    last_tick = boot_catchup or start >= schedule.final_tick
    grace: dt.timedelta | None = None
    unread = ""
    if boot_catchup:
        # The early activation covers boots whose normal grace would expire
        # at or after the close. Otherwise the OnBootSec activation owns it.
        grace, unread = _boot_grace(run)
        remaining = None if grace is None else grace - uptime()
        if remaining is not None and dt.timedelta() < remaining and start + remaining < close:
            # The timer runs one @boot instance for both triggers: at timer start
            # (OnStartupSec) and at OnBootSec. Nothing in the run says which fired,
            # and uptime cannot tell them apart when systemd cannot report the real
            # OnBootSec, which a drop-in may have shortened below the unit file's.
            # So the boot id marks the first hold of this boot. A readable grace
            # always holds; a fallback grace holds only the first activation of
            # the boot. A later one is the OnBootSec activation, the last chance,
            # and probes now. Unknown (an unreadable marker) never holds a page.
            first = boot_hold()
            if not unread or first:
                return Result("booting", day, detail=unread)

    is_open, waited = wait(probe)
    observed_at = now().astimezone(NEW_YORK)
    since_boot = uptime()
    if not is_open and not last_tick:
        grace, unread = _boot_grace(run)
    decision = decide(since_boot, is_open, last_tick, grace)
    if decision == "ok":
        return Result("open", day, waited_s=round(waited, 1))
    if decision == "wait":
        return Result("booting", day, waited_s=round(waited, 1))

    try:
        state = unit_state(GATEWAY_UNIT, run)
        gateway = f"{state.active}/{state.result}"
    except (OSError, subprocess.TimeoutExpired):
        gateway = "unknown"
    text = alert_message(
        day, at=f"{observed_at:%H:%M}", waited_s=waited, gateway_unit=gateway,
        since_boot=since_boot if boot_catchup else None, opening=schedule.session_open, note=unread,
    )
    key = f"preopen-gateway-port-closed-{day}"
    delivered, detail = _send(alert, text, key)
    if not delivered and last_tick:
        # No later tick retries this one: try once more inside the deadline.
        sleep(RETRY_PAUSE.total_seconds())
        delivered, detail = _send(alert, text, key)
    return Result(
        "alerted" if delivered else "alert_failed", day,
        waited_s=round(waited, 1), gateway_unit=gateway, detail="; ".join(filter(None, (unread, detail))),
    )


def log_result(result: Result) -> None:
    """The run's one structured line."""
    # WARNING, not ERROR, for a delivered or already-sent alert: flow-doctor
    # pages on ERROR, and the ops alert above is the one page. ERROR only when
    # that page did not go out, so flow-doctor's route is the fallback.
    level = {
        "alert_failed": logging.ERROR,
        "alerted": logging.WARNING,
        "booting": logging.WARNING,
    }.get(result.outcome, logging.INFO)
    fields = " ".join(f"{k}={v}" for k, v in asdict(result).items() if v not in ("", None))
    logger.log(level, "v2 preopen gateway: %s", fields, extra={"ctx": asdict(result)})


def main(argv: list[str] | None = None) -> int:
    """Check on a watchdog tick, or pass boot for the one-shot boot timer.

    Exits 1 when an alert was due and delivery was unconfirmed.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ["tick"], ["boot"]):
        print(f"usage: v2_preopen_gateway [tick|boot]; got {args!r}", file=sys.stderr)
        return 2
    result = check(boot_catchup=args == ["boot"])
    log_result(result)
    return 1 if result.outcome == "alert_failed" else 0


__all__ = ["Result", "check", "decide", "main", "wait_for_port"]


if __name__ == "__main__":
    from krepis.logging import guard_entrypoint, setup_logging

    from executor.config_loader import get_flow_doctor_yaml_path

    setup_logging("v2-preopen-gateway", flow_doctor_yaml=get_flow_doctor_yaml_path())
    with guard_entrypoint():
        code = main(sys.argv[1:])
    sys.exit(code)

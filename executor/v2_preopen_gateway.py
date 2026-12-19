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
from typing import Literal

from krepis.trading_calendar import is_trading_day, session_close_et

from executor.ibgateway_health import GENERIC_GATEWAY_ACTION, gateway_human_action
from executor.ibkr import gateway_port_listening
from executor.session_schedule import NEW_YORK, read_boot_grace, read_schedule, run_systemd
from executor.v2_market_alert import GATEWAY_UNIT, PAPER_PORT, Runner, booted_at, unit_state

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
    now_after_probe: dt.datetime,
    boot_time: dt.datetime | None,
    port_open: bool,
    last_tick: bool,
    boot_grace: dt.timedelta,
) -> Literal["page", "wait", "ok"]:
    """Decide using the time at which the probe actually finished."""
    if port_open:
        return "ok"
    if not last_tick and boot_time is not None and now_after_probe - boot_time < boot_grace:
        return "wait"
    return "page"


def alert_message(
    day: str, *, at: str, waited_s: float, gateway_unit: str, boot_catchup: bool, opening: dt.datetime,
) -> str:
    action = gateway_human_action(GENERIC_GATEWAY_ACTION)
    timing = "after a late boot" if boot_catchup else "before the open"
    impact = (
        "The running session or its watchdog may need to reconnect."
        if boot_catchup
        else f"The {opening.astimezone(NEW_YORK):%H:%M} v2 trader session will fail if this port stays closed."
    )
    return (
        f"*IB Gateway API port closed {timing} — {day}*\n"
        f"{HOST}:{PAPER_PORT} accepted no connection for {waited_s:.0f} s at {at} ET; "
        f"{GATEWAY_UNIT} is {gateway_unit}. {impact}\n"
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

    schedule = read_schedule(local_day, run)
    if schedule.session_open.astimezone(NEW_YORK).date() != local_day:
        return Result("outside_window", day)
    if boot_catchup:
        if start <= schedule.final_tick:
            return Result("outside_window", day)
    elif not schedule.first_tick <= start < schedule.next_tick:
        return Result("outside_window", day)

    last_tick = boot_catchup or start >= schedule.final_tick
    booted = None
    grace = dt.timedelta()
    if boot_catchup:
        # The early activation covers boots whose normal grace would expire
        # at or after the close. Otherwise the OnBootSec activation owns it.
        booted = booted_at(run)
        grace = read_boot_grace(run)
        if booted is not None and start < booted + grace < close:
            return Result("booting", day)

    is_open, waited = wait(probe)
    observed_at = now().astimezone(NEW_YORK)
    if not is_open and not last_tick:
        try:
            booted = booted_at(run)
        except (OSError, subprocess.TimeoutExpired):
            logger.debug("Unable to read systemd boot time", exc_info=True)
        if booted is not None:
            grace = read_boot_grace(run)
    decision = decide(observed_at, booted, is_open, last_tick, grace)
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
        boot_catchup=boot_catchup, opening=schedule.session_open,
    )
    key = f"preopen-gateway-port-closed-{day}"
    delivered, detail = _send(alert, text, key)
    if not delivered and last_tick:
        # No later tick retries this one: try once more inside the deadline.
        sleep(RETRY_PAUSE.total_seconds())
        delivered, detail = _send(alert, text, key)
    return Result(
        "alerted" if delivered else "alert_failed", day,
        waited_s=round(waited, 1), gateway_unit=gateway, detail=detail,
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

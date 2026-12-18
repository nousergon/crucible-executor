"""Page before the open when IB Gateway's API port is closed (alpha-engine-config-I15808).

The watchdog's timer starts a separate oneshot for this check through
``Wants=``. The two services run independently, each with its own deadline.
This service acts from :data:`WINDOW_OPEN` up to the trading session open
on an NYSE trading day.

**Why this exists.** On 2026-12-17 IB had retired the installed Gateway build
(IBC: "is no longer supported"), so the gateway never opened its API port. The
box booted at about 08:15 ET; nothing looked at the port until the 09:30
session failed on it three times, and no one knew until about 10:30 ET. A
closed port at 09:00, 45 minutes after boot, is a gateway that will not be up
at the open, and there is still time to act.

**What it does.** Waits up to :data:`WAIT` for ``127.0.0.1``:
:data:`~executor.v2_market_alert.PAPER_PORT` to accept a TCP connection (it
opens and closes the socket; it never speaks the IB API, so it takes no client
id). Open: nothing to say. Still closed: one ops alert through
:func:`executor.notifier.publish_ops_alert` (SNS and the ops Telegram topic)
naming the action. A box that booted less than :data:`BOOT_GRACE` ago is still
bringing the gateway up, so a closed port then is logged, not paged; the next
tick looks again.

**Once a day.** A delivered alert writes today's marker under
:data:`STATE_DIR`; later ticks that day probe once, without waiting, and send
nothing. An alert that was not delivered writes no marker, so the next
pre-open tick retries it. The dated ``dedup_key`` also holds back a repeat at
the alert library.

Every run writes exactly one log line, ``v2 preopen gateway: outcome=...``,
whose ``ctx`` carries the same fields as JSON (``ALPHA_ENGINE_JSON_LOGS=1``).
"""

from __future__ import annotations

import datetime as dt
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from krepis.trading_calendar import is_trading_day

from executor.ibgateway_health import GENERIC_GATEWAY_ACTION, gateway_human_action
from executor.ibkr import gateway_port_listening
from executor.v2_market_alert import GATEWAY_UNIT, PAPER_PORT, Runner, booted_at, unit_state
from executor.v2_release_alert import WINDOW_OPEN as SESSION_OPEN

logger = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
HOST = "127.0.0.1"

#: The watchdog's first tick of the day.
WINDOW_OPEN = dt.time(9, 0)
#: Let the gateway ride out a service restart inside this check's own deadline.
WAIT = dt.timedelta(seconds=60)
POLL = dt.timedelta(seconds=2)
CONNECT_TIMEOUT_S = 1.0
#: A box this young may still be starting the gateway (boot-pull, Xvfb, IBC
#: login); the box normally boots at about 08:15, 45 minutes before 09:00.
BOOT_GRACE = dt.timedelta(minutes=10)

SOURCE = "crucible-executor/executor/v2_preopen_gateway.py"
STATE_DIR = Path("/home/ec2-user/.local/state/crucible-v2/preopen-gateway")

Outcome = Literal[
    "outside_window",
    "open",
    "booting",
    "already_alerted",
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


def in_window(now: dt.datetime) -> bool:
    local = now.astimezone(NEW_YORK)
    return WINDOW_OPEN <= local.time() < SESSION_OPEN and is_trading_day(local.date())


def marker(state_dir: Path, day: str) -> Path:
    return state_dir / f"{day}.alerted"


def _mark(path: Path, now: dt.datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(now.astimezone(dt.UTC).isoformat() + "\n")
    tmp.replace(path)


def alert_message(day: str, *, at: str, waited_s: float, gateway_unit: str) -> str:
    action = gateway_human_action(GENERIC_GATEWAY_ACTION)
    return (
        f"*IB Gateway API port closed before the open — {day}*\n"
        f"{HOST}:{PAPER_PORT} accepted no connection for {waited_s:.0f} s at {at} ET; "
        f"{GATEWAY_UNIT} is {gateway_unit}. The {SESSION_OPEN:%H:%M} v2 trader session connects "
        "to this port and will fail at the open if it stays closed.\n"
        + action
    )


def _publish(message: str, dedup_key: str) -> bool:
    from executor.notifier import publish_ops_alert

    return publish_ops_alert(message, severity="error", source=SOURCE, dedup_key=dedup_key)


def check(
    *,
    now: dt.datetime,
    probe: Probe = _gateway_probe,
    alert: Alert = _publish,
    run: Runner | None = None,
    state_dir: Path = STATE_DIR,
    wait: Callable[[Probe], tuple[bool, float]] = wait_for_port,
) -> Result:
    """One pre-open check. Never raises for a closed port or a failed alert."""
    local = now.astimezone(NEW_YORK)
    day = local.date().isoformat()
    if not in_window(now):
        return Result("outside_window", day)
    done = marker(state_dir, day)
    if done.exists():
        is_open = probe()
        return Result("open" if is_open else "already_alerted", day)
    is_open, waited = wait(probe)
    if is_open:
        return Result("open", day, waited_s=round(waited, 1))
    gw = unit_state(GATEWAY_UNIT) if run is None else unit_state(GATEWAY_UNIT, run)
    gateway = f"{gw.active}/{gw.result}"
    booted = booted_at() if run is None else booted_at(run)
    if booted is not None and now - booted < BOOT_GRACE:
        return Result(
            "booting",
            day,
            waited_s=round(waited, 1),
            gateway_unit=gateway,
            detail=f"booted {int((now - booted).total_seconds())} s ago",
        )
    text = alert_message(day, at=f"{local:%H:%M}", waited_s=waited, gateway_unit=gateway)
    try:
        delivered = alert(text, f"preopen-gateway-port-closed-{day}")
        detail = "no channel confirmed delivery"
    except Exception as exc:  # noqa: BLE001 -- the next tick retries
        delivered = False
        detail = f"{type(exc).__name__}: {exc}"[:200]
    if not delivered:
        return Result("alert_failed", day, waited_s=round(waited, 1), gateway_unit=gateway, detail=detail)
    try:
        _mark(done, now)
    except OSError as exc:
        # The alert went out; a repeat on the next tick is the cost, and the
        # dated dedup_key holds it back at the alert library.
        return Result("alerted", day, waited_s=round(waited, 1), gateway_unit=gateway, detail=f"marker: {exc}"[:200])
    return Result("alerted", day, waited_s=round(waited, 1), gateway_unit=gateway)


def log_result(result: Result) -> None:
    """The run's one structured line."""
    # WARNING, not ERROR, for a delivered or already-sent alert: flow-doctor
    # pages on ERROR, and the ops alert above is the one page. ERROR only when
    # that page did not go out, so flow-doctor's route is the fallback.
    level = {
        "alert_failed": logging.ERROR,
        "alerted": logging.WARNING,
        "already_alerted": logging.WARNING,
        "booting": logging.WARNING,
    }.get(result.outcome, logging.INFO)
    fields = " ".join(f"{k}={v}" for k, v in asdict(result).items() if v not in ("", None))
    logger.log(level, "v2 preopen gateway: %s", fields, extra={"ctx": asdict(result)})


def main(argv: list[str] | None = None, *, now: dt.datetime | None = None) -> int:
    """``python -m executor.v2_preopen_gateway``; takes no arguments.

    Exits 1 when an alert was due and delivery was unconfirmed.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print(f"usage: v2_preopen_gateway (no arguments); got {args!r}", file=sys.stderr)
        return 2
    result = check(now=now or dt.datetime.now(dt.UTC))
    log_result(result)
    return 1 if result.outcome == "alert_failed" else 0


__all__ = ["Result", "check", "main", "wait_for_port"]


if __name__ == "__main__":
    from krepis.logging import guard_entrypoint, setup_logging

    from executor.config_loader import get_flow_doctor_yaml_path

    setup_logging("v2-preopen-gateway", flow_doctor_yaml=get_flow_doctor_yaml_path())
    with guard_entrypoint():
        code = main(sys.argv[1:])
    sys.exit(code)

"""Read the effective timer expressions and let systemd evaluate their calendars."""

import datetime as dt
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
SESSION_TIMER = "alpha-engine-trader-session.timer"
WATCHDOG_TIMER = "alpha-engine-v2-session-watchdog.timer"
BOOT_TIMER = "alpha-engine-v2-preopen-gateway.timer"
#: The unit file boot-pull installs for ``BOOT_TIMER``: the one home of its ``OnBootSec``.
BOOT_TIMER_FILE = Path(__file__).resolve().parents[1] / "infrastructure" / "systemd" / BOOT_TIMER

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


class SystemdReadError(RuntimeError):
    """systemd could not be asked, or its answer could not be read."""


def run_systemd(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv), capture_output=True, text=True, timeout=3, check=False,
        env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
    )


def _query(run: Runner, *args: str) -> str:
    try:
        result = run(args)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemdReadError(f"{' '.join(args)} failed: {exc}") from exc
    if result.returncode:
        raise SystemdReadError(f"{' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _calendars(timer: str, run: Runner) -> list[str]:
    output = _query(run, "systemctl", "show", "--property=TimersCalendar", "--value", timer)
    # Separate the D-Bus display fields without interpreting the calendar grammar.
    calendars = re.findall(r"\{ OnCalendar=(.*?) ; next_elapse=[^{}]*\}", output)
    if not calendars:
        raise SystemdReadError(f"{timer} has no effective calendar")
    return calendars


def _next(calendars: list[str], after: dt.datetime, run: Runner) -> dt.datetime:
    output = _query(
        run, "systemd-analyze", "calendar", f"--base-time=@{int(after.timestamp())}", *calendars,
    )
    events = re.findall(r"^\s*Next elapse: \w+ (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) UTC$", output, re.M)
    if not events:
        raise SystemdReadError(f"no next event for systemd calendar {calendars}")
    return min(dt.datetime.fromisoformat(event).replace(tzinfo=dt.UTC) for event in events)


def _midnight(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time.min, NEW_YORK)


def session_open(day: dt.date, run: Runner = run_systemd) -> dt.datetime:
    return _next(_calendars(SESSION_TIMER, run), _midnight(day) - dt.timedelta(seconds=1), run)


@dataclass(frozen=True)
class Schedule:
    session_open: dt.datetime
    first_tick: dt.datetime
    final_tick: dt.datetime
    next_tick: dt.datetime


def read_schedule(day: dt.date, run: Runner = run_systemd) -> Schedule:
    opening = session_open(day, run)
    watchdog = _calendars(WATCHDOG_TIMER, run)
    first = _next(watchdog, _midnight(day) - dt.timedelta(seconds=1), run)
    final = _next(watchdog, opening - dt.timedelta(seconds=1), run)
    return Schedule(opening, first, final, _next(watchdog, final, run))


def read_boot_grace(run: Runner = run_systemd) -> dt.timedelta:
    """The boot timer's effective ``OnBootSec``: how long the gateway gets to start after boot."""
    output = _query(run, "systemctl", "show", "--property=TimersMonotonic", "--value", BOOT_TIMER)
    durations = re.findall(r"\{ OnBoot(?:USec|Sec)=(.*?) ; next_elapse=[^{}]*\}", output)
    if len(durations) != 1:
        raise SystemdReadError(f"{BOOT_TIMER} must have one OnBootSec")
    duration = _query(run, "systemd-analyze", "timespan", durations[0])
    micros = re.search(r"^\s*us: (\d+)$", duration, re.M)
    if micros is None:
        raise SystemdReadError(f"cannot determine the OnBootSec duration of {BOOT_TIMER}")
    return dt.timedelta(microseconds=int(micros[1]))


_TIMESPAN_UNITS = {
    **dict.fromkeys(("us", "usec"), dt.timedelta(microseconds=1)),
    **dict.fromkeys(("ms", "msec"), dt.timedelta(milliseconds=1)),
    **dict.fromkeys(("s", "sec", "second", "seconds"), dt.timedelta(seconds=1)),
    **dict.fromkeys(("m", "min", "minute", "minutes"), dt.timedelta(minutes=1)),
    **dict.fromkeys(("h", "hr", "hour", "hours"), dt.timedelta(hours=1)),
}


def _timespan(text: str) -> dt.timedelta:
    """A systemd time span such as ``10min``, ``1h 30min`` or ``600``, for the units a
    timer's boot grace uses. As in systemd, a number without a unit is seconds.
    Anything else raises rather than guess a grace."""
    parts = re.findall(r"(\d+)\s*([a-z]*)", text)
    if not parts or re.sub(r"\d+\s*[a-z]*", "", text).strip():
        raise ValueError(f"cannot read time span {text!r}")
    total = dt.timedelta()
    for count, unit in parts:
        unit = unit or "s"
        if unit not in _TIMESPAN_UNITS:
            raise ValueError(f"unknown time span unit {unit!r} in {text!r}")
        total += int(count) * _TIMESPAN_UNITS[unit]
    return total


def default_boot_grace(unit_file: Path = BOOT_TIMER_FILE) -> dt.timedelta:
    """The ``OnBootSec`` that ``BOOT_TIMER``'s unit file declares, read without systemd.

    The fallback when systemd is too slow to answer ``read_boot_grace`` at boot.
    It ignores drop-in overrides, which only systemd can merge.
    """
    values = re.findall(r"^OnBootSec=(.+)$", unit_file.read_text(encoding="utf-8"), re.M)
    if len(values) != 1:
        raise ValueError(f"{unit_file.name} must declare one OnBootSec")
    return _timespan(values[0].strip())


def boot_uptime() -> dt.timedelta:
    """Time since this box booted, on the kernel's monotonic boot clock.

    ``OnBootSec`` counts from boot on a monotonic clock, so the boot grace is
    compared on one too, never against a wall-clock boot time that a clock step
    after boot can move. It needs no systemd query and is always known (Linux
    ``CLOCK_BOOTTIME``; it differs from ``CLOCK_MONOTONIC`` only across a
    suspend, which this box never does).
    """
    return dt.timedelta(seconds=time.clock_gettime(time.CLOCK_BOOTTIME))

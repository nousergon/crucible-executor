"""Read the effective timer expressions and let systemd evaluate their calendars."""

import datetime as dt
import os
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
SESSION_TIMER = "alpha-engine-trader-session.timer"
WATCHDOG_TIMER = "alpha-engine-v2-session-watchdog.timer"
BOOT_TIMER = "alpha-engine-v2-preopen-gateway.timer"

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def run_systemd(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv), capture_output=True, text=True, timeout=3, check=False,
        env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
    )


def _query(run: Runner, *args: str) -> str:
    result = run(args)
    if result.returncode:
        raise RuntimeError(f"{' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _calendars(timer: str, run: Runner) -> list[str]:
    output = _query(run, "systemctl", "show", "--property=TimersCalendar", "--value", timer)
    # Separate the D-Bus display fields without interpreting the calendar grammar.
    calendars = re.findall(r"\{ OnCalendar=(.*?) ; next_elapse=[^{}]*\}", output)
    if not calendars:
        raise ValueError(f"{timer} has no effective calendar")
    return calendars


def _next(calendars: list[str], after: dt.datetime, run: Runner) -> dt.datetime:
    output = _query(
        run, "systemd-analyze", "calendar", f"--base-time=@{int(after.timestamp())}", *calendars,
    )
    events = re.findall(r"^\s*Next elapse: \w+ (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) UTC$", output, re.M)
    if not events:
        raise ValueError(f"no next event for systemd calendar {calendars}")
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
    output = _query(run, "systemctl", "show", "--property=TimersMonotonic", "--value", BOOT_TIMER)
    durations = re.findall(r"\{ OnBoot(?:USec|Sec)=(.*?) ; next_elapse=[^{}]*\}", output)
    if len(durations) != 1:
        raise ValueError(f"{BOOT_TIMER} must have one OnBootSec")
    duration = _query(run, "systemd-analyze", "timespan", durations[0])
    micros = re.search(r"^\s*us: (\d+)$", duration, re.M)
    if micros is None:
        raise ValueError(f"cannot determine the OnBootSec duration of {BOOT_TIMER}")
    return dt.timedelta(microseconds=int(micros[1]))

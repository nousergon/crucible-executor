"""Read the New York clock and cadence from the managed systemd timers."""

import datetime as dt
import re
from pathlib import Path
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
_UNITS = Path(__file__).resolve().parents[1] / "infrastructure" / "systemd"


def read_schedule(units: Path = _UNITS) -> tuple[dt.time, dt.time, dt.timedelta]:
    """Read the open and the repeating watchdog calendar (skip its hard-stop tick)."""
    session = (units / "alpha-engine-trader-session.timer").read_text(encoding="utf-8")
    watchdog = (units / "alpha-engine-v2-session-watchdog.timer").read_text(encoding="utf-8")
    calendar = rf"^OnCalendar=Mon\.\.Fri \*-\*-\* {{clock}} {re.escape(str(NEW_YORK))}$"
    opens = re.findall(calendar.format(clock=r"(\d\d:\d\d:\d\d)"), session, re.M)
    ticks = re.findall(calendar.format(clock=r"(\d\d)\.\.\d\d:(\d\d)/(\d+):(\d\d)"), watchdog, re.M)
    if len(opens) != 1 or len(ticks) != 1:
        raise ValueError("expected one session-open calendar and one repeating watchdog calendar")
    hour, minute, interval, second = map(int, ticks[0])
    if not 1 <= interval <= 59:
        raise ValueError(f"invalid watchdog interval: {interval} minutes")
    return dt.time.fromisoformat(opens[0]), dt.time(hour, minute, second), dt.timedelta(minutes=interval)


SESSION_OPEN, WATCHDOG_START, WATCHDOG_INTERVAL = read_schedule()

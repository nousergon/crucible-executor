"""New York time boundaries shared by the trader and watchdog timers."""

import datetime as dt
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
WATCHDOG_START = dt.time(9)
WATCHDOG_INTERVAL = dt.timedelta(minutes=5)
SESSION_OPEN = dt.time(9, 30)

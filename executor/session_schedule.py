"""New York time boundaries shared by the trader and watchdog timers.

The one home for these values in Python. The systemd timers are static unit
files the deploy installs as written, so they cannot import this module:
``alpha-engine-v2-session-watchdog.timer`` repeats WATCHDOG_START and
WATCHDOG_INTERVAL and ``alpha-engine-trader-session.timer`` repeats
SESSION_OPEN. ``tests/test_trader_box_units.py``
(``test_the_watchdog_fires_every_five_minutes_in_market_hours_and_at_the_hard_stop``)
reads both timers and fails when either drifts from this module.
"""

import datetime as dt
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
WATCHDOG_START = dt.time(9)
WATCHDOG_INTERVAL = dt.timedelta(minutes=5)
SESSION_OPEN = dt.time(9, 30)

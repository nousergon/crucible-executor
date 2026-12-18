"""Pre-open decisions and the dated, confirmed-delivery publisher contract."""

from __future__ import annotations

import datetime as dt
import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock

import pytest

from executor import ibgateway_health, notifier
from executor import v2_preopen_gateway as g
from executor.session_schedule import NEW_YORK, read_schedule

DAY = dt.date(2026, 12, 17)


def _at(minute: int) -> dt.datetime:
    return dt.datetime.combine(DAY, dt.time(9, minute), NEW_YORK)


@pytest.mark.parametrize(
    ("observed", "boot", "port_open", "last_tick", "decision"),
    [
        (20, 17, False, False, "wait"),
        (25, 17, False, True, "page"),
        (25, 24, True, True, "ok"),
        (21, 11, False, False, "page"),
        (10, None, False, False, "page"),
    ],
)
def test_decide(
    observed: int, boot: int | None, port_open: bool, last_tick: bool, decision: str,
) -> None:
    assert g.decide(_at(observed), None if boot is None else _at(boot), port_open, last_tick) == decision


def _box(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    if "--property=KernelTimestamp" in argv:
        out = f"KernelTimestamp=@{int(_at(11).timestamp())}\n"
    else:
        out = "ActiveState=activating\nResult=exit-code\n"
    return subprocess.CompletedProcess(list(argv), 0, out, "")


def test_check_uses_post_probe_time_when_boot_grace_expires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "new.log").write_text("This build is no longer supported")
    monkeypatch.setattr(ibgateway_health, "IBC_LOG_DIR", tmp_path)
    clock = Mock(side_effect=[_at(20), _at(21)])
    send = Mock(return_value=True)
    result = g.check(now=clock, wait=lambda _: (False, 60.0), run=_box, alert=send)
    assert result.outcome == "alerted"
    message, key = send.call_args.args
    assert ibgateway_health.HUMAN_ACTION_RETIRED_BUILD in message
    assert "09:21 ET" in message and "activating/exit-code" in message
    assert key == f"preopen-gateway-port-closed-{DAY}"


@pytest.mark.parametrize(("day", "confirmed"), [(DAY, False), (DAY, True), (DAY + dt.timedelta(days=1), True)])
def test_the_page_uses_the_ops_alert_confirmation_and_a_dated_key(
    monkeypatch: pytest.MonkeyPatch, day: dt.date, confirmed: bool,
) -> None:
    publish = Mock(return_value=confirmed)
    monkeypatch.setattr(notifier, "publish_ops_alert", publish)
    result = g.check(
        now=lambda: dt.datetime.combine(day, dt.time(9, 25), NEW_YORK),
        wait=lambda _: (False, 60.0), run=_box,
    )
    assert result.outcome == ("alerted" if confirmed else "alert_failed")
    publish.assert_called_once()  # a pre-open tick leaves the retry to the next tick
    assert publish.call_args.kwargs == {
        "severity": "error", "source": g.SOURCE,
        "dedup_key": f"preopen-gateway-port-closed-{day}", "dedup_window_min": 24 * 60,
    }


def test_a_timer_activated_after_the_last_preopen_tick_pages_at_the_open() -> None:
    """Late boot at 09:26: the 09:30 tick probes once and pages, with no boot grace."""
    def booted_at_0926(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if "--property=KernelTimestamp" in argv:
            return subprocess.CompletedProcess(list(argv), 0, f"KernelTimestamp=@{int(_at(26).timestamp())}\n", "")
        return _box(argv)

    assert g.decide(_at(30), _at(26), port_open=False, last_tick=False) == "wait"  # grace alone would hold it
    send = Mock(return_value=True)
    result = g.check(now=lambda: _at(30), wait=lambda _: (False, 60.0), run=booted_at_0926, alert=send)
    assert result.outcome == "alerted"
    send.assert_called_once()


@pytest.mark.parametrize(
    ("minute", "deliveries", "outcome", "sends"),
    [
        (30, [False, True], "alerted", 2),
        (30, [RuntimeError("sns down"), False], "alert_failed", 2),
        (25, [False, True], "alert_failed", 1),
    ],
)
def test_only_the_final_tick_retries_an_unconfirmed_page_once(
    minute: int, deliveries: list[bool | Exception], outcome: str, sends: int,
) -> None:
    send = Mock(side_effect=deliveries)
    pauses: list[float] = []
    result = g.check(
        now=lambda: _at(minute), wait=lambda _: (False, 60.0), run=_box, alert=send, sleep=pauses.append,
    )
    assert result.outcome == outcome
    assert send.call_count == sends
    assert pauses == [g.RETRY_PAUSE.total_seconds()] * (sends - 1)


def test_an_open_port_does_not_read_systemd_or_publish() -> None:
    unused = Mock(side_effect=AssertionError("open port attempted diagnosis or delivery"))
    assert g.check(now=lambda: _at(25), probe=lambda: True, run=unused, alert=unused).outcome == "open"


@pytest.mark.parametrize("now", [_at(0) - dt.timedelta(minutes=1), _at(35), _at(0).replace(day=25)])
def test_outside_the_nyse_window_does_not_probe(now: dt.datetime) -> None:
    wait = Mock(side_effect=AssertionError("outside-window tick probed"))
    assert g.check(now=lambda: now, wait=wait).outcome == "outside_window"


class _ProbeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize("opens", [False, True])
def test_probe_stops_on_success_or_its_deadline(opens: bool) -> None:
    clock = _ProbeClock()
    result = g.wait_for_port(
        lambda: opens and clock.now == 4,
        clock=clock.monotonic,
        sleep=clock.sleep,
    )
    assert result == (opens, 4 if opens else g.WAIT.total_seconds())


@pytest.mark.parametrize(
    ("outcome", "status", "log_level"),
    [("alert_failed", 1, logging.ERROR), ("alerted", 0, logging.WARNING)],
)
def test_page_logs_one_result_and_exits_failed_only_when_unconfirmed(
    outcome: g.Outcome, status: int, log_level: int,
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(g, "check", lambda **_kwargs: g.Result(outcome, DAY.isoformat()))
    assert g.main([]) == status
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == log_level
    assert caplog.records[0].__dict__["ctx"]["outcome"] == outcome


def test_main_takes_no_arguments() -> None:
    assert g.main(["--now"]) == 2


@pytest.mark.parametrize(
    ("now", "port_open", "expected"),
    [
        (_at(33), False, "outside_window"),
        (_at(42), False, "alerted"),
        (_at(42), True, "open"),
        (_at(42).replace(hour=16), False, "outside_window"),
        (_at(42).replace(day=25), False, "outside_window"),
    ],
)
def test_the_boot_timer_checks_once_after_the_open_on_a_live_session_day(
    now: dt.datetime, port_open: bool, expected: g.Outcome,
) -> None:
    send = Mock(return_value=True)
    wait = Mock(return_value=(port_open, 60.0))
    result = g.check(boot_catchup=True, now=lambda: now, wait=wait, alert=send, run=_box)
    assert result.outcome == expected
    assert wait.call_count == (expected != "outside_window")
    if expected == "alerted":
        send.assert_called_once()
        message, key = send.call_args.args
        assert "after a late boot" in message
        assert key == f"preopen-gateway-port-closed-{DAY}"
    else:
        send.assert_not_called()


def test_calendar_changes_drive_the_open_and_watchdog_interval(tmp_path: Path) -> None:
    (tmp_path / "alpha-engine-trader-session.timer").write_text(
        "[Timer]\nOnCalendar=Mon..Fri *-*-* 09:42:00 America/New_York\n"
    )
    (tmp_path / "alpha-engine-v2-session-watchdog.timer").write_text(
        "[Timer]\nOnCalendar=Mon..Fri *-*-* 08..15:07/3:00 America/New_York\n"
        "OnCalendar=Mon..Fri *-*-* 16:05:00 America/New_York\n"
    )
    assert read_schedule(tmp_path) == (dt.time(9, 42), dt.time(8, 7), dt.timedelta(minutes=3))

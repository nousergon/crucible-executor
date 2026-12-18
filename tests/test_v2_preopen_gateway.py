"""`executor.v2_preopen_gateway`: page before the open when IB Gateway's API port is closed (alpha-engine-config-I15808)."""

from __future__ import annotations

import datetime as dt
import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from executor import v2_preopen_gateway as g
from executor.v2_market_alert import Runner

NY = dt.timezone(dt.timedelta(hours=-5))  # EST: 2026-12-17 is a Thursday in winter
TODAY = dt.date(2026, 12, 17)
DAY = TODAY.isoformat()
BOOT = dt.datetime(2026, 12, 17, 8, 15, tzinfo=NY)


def _at(hour: int, minute: int, day: dt.date = TODAY) -> dt.datetime:
    return dt.datetime(day.year, day.month, day.day, hour, minute, tzinfo=NY).astimezone(dt.UTC)


def _systemctl(*, booted: dt.datetime = BOOT, gateway: str = "activating", result: str = "exit-code") -> Runner:
    def run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if "--property=KernelTimestamp" in argv:
            out = f"KernelTimestamp=@{int(booted.timestamp())}\n"
        else:
            out = f"ActiveState={gateway}\nResult={result}\n"
        return subprocess.CompletedProcess(list(argv), 0, out, "")

    return run


class Alerts:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def __call__(self, message: str, dedup_key: str) -> bool:
        self.sent.append((message, dedup_key))
        return True


def _closed_wait(_probe: g.Probe) -> tuple[bool, float]:
    return False, 60.0


def _check(
    tmp_path: Path, now: dt.datetime, *, is_open: bool = False, alerts: Alerts | None = None, **kw: Any
) -> g.Result:
    return g.check(
        now=now,
        probe=lambda: is_open,
        alert=alerts if alerts is not None else Alerts(),
        run=kw.pop("run", _systemctl()),
        state_dir=tmp_path,
        wait=kw.pop("wait", (lambda p: (p(), 0.0)) if is_open else _closed_wait),
    )


# --- the decision -------------------------------------------------------------


def test_a_closed_port_with_a_retired_build_pages_once_with_the_upgrade_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from executor import ibgateway_health

    logs = tmp_path / "ibc"
    logs.mkdir()
    (logs / "current.log").write_text("The version of the application you are running is no longer supported.")
    monkeypatch.setattr(ibgateway_health, "IBC_LOG_DIR", logs)
    alerts = Alerts()
    result = _check(tmp_path, _at(9, 0), alerts=alerts)

    assert result.outcome == "alerted"
    assert result.gateway_unit == "activating/exit-code"
    [(message, key)] = alerts.sent
    assert ibgateway_health.HUMAN_ACTION_RETIRED_BUILD in message
    assert "127.0.0.1:4002" in message and "09:00 ET" in message and DAY in message
    assert key == f"preopen-gateway-port-closed-{DAY}"
    assert (tmp_path / f"{DAY}.alerted").is_file()


def test_later_ticks_that_day_send_nothing_and_do_not_wait(tmp_path: Path) -> None:
    alerts = Alerts()
    _check(tmp_path, _at(9, 0), alerts=alerts)

    def no_wait(_probe: g.Probe) -> tuple[bool, float]:
        raise AssertionError("an already-paged day must not wait")

    for minute in (5, 10, 25):
        assert _check(tmp_path, _at(9, minute), alerts=alerts, wait=no_wait).outcome == "already_alerted"
    assert len(alerts.sent) == 1


def test_the_next_day_pages_afresh(tmp_path: Path) -> None:
    alerts = Alerts()
    _check(tmp_path, _at(9, 0), alerts=alerts)
    friday = dt.date(2026, 12, 18)
    run = _systemctl(booted=dt.datetime(2026, 12, 18, 8, 15, tzinfo=NY))
    assert _check(tmp_path, _at(9, 0, friday), alerts=alerts, run=run).outcome == "alerted"
    assert len(alerts.sent) == 2


def test_an_open_port_sends_nothing(tmp_path: Path) -> None:
    alerts = Alerts()
    assert _check(tmp_path, _at(9, 5), is_open=True, alerts=alerts).outcome == "open"
    assert alerts.sent == []
    assert not (tmp_path / f"{DAY}.alerted").exists()


def test_unconfirmed_channels_leave_the_day_retryable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from krepis import alerts

    from executor import notifier

    results = iter((
        alerts.PublishResult(),
        alerts.PublishResult(sns=alerts.ChannelResult(ok=True, detail="confirmed")),
    ))
    monkeypatch.setattr(alerts, "publish", lambda **_kwargs: next(results))
    monkeypatch.setattr(notifier, "get_flow_doctor", lambda: None)

    def check(minute: int) -> g.Result:
        return g.check(
            now=_at(9, minute), probe=lambda: False, run=_systemctl(), state_dir=tmp_path, wait=_closed_wait,
        )

    result = check(0)
    assert result.outcome == "alert_failed" and "no channel confirmed delivery" in result.detail
    assert not g.marker(tmp_path, DAY).exists()
    assert check(5).outcome == "alerted"
    assert g.marker(tmp_path, DAY).is_file()


def test_a_box_still_booting_is_not_paged(tmp_path: Path) -> None:
    alerts = Alerts()
    run = _systemctl(booted=dt.datetime(2026, 12, 17, 8, 57, tzinfo=NY))
    result = _check(tmp_path, _at(9, 0), alerts=alerts, run=run)
    assert result.outcome == "booting" and "booted 180 s ago" in result.detail
    assert alerts.sent == []
    # Ten minutes after boot the same closed port pages.
    assert _check(tmp_path, _at(9, 10), alerts=alerts, run=run).outcome == "alerted"


def test_an_unknown_boot_time_does_not_hold_the_page(tmp_path: Path) -> None:
    def run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(list(argv), 1, "", "Failed to connect to bus")

    alerts = Alerts()
    result = _check(tmp_path, _at(9, 0), alerts=alerts, run=run)
    assert result.outcome == "alerted" and result.gateway_unit == "unknown/unknown"


@pytest.mark.parametrize(("hour", "minute"), [(8, 55), (9, 30), (9, 45), (15, 0), (16, 5)])
def test_outside_the_pre_open_window_it_neither_probes_nor_pages(tmp_path: Path, hour: int, minute: int) -> None:
    def probe() -> bool:
        raise AssertionError("must not probe outside the window")

    alerts = Alerts()
    result = g.check(now=_at(hour, minute), probe=probe, alert=alerts, run=_systemctl(), state_dir=tmp_path)
    assert result.outcome == "outside_window" and alerts.sent == []


def test_a_non_trading_day_does_nothing(tmp_path: Path) -> None:
    christmas = dt.date(2026, 12, 25)
    alerts = Alerts()
    assert _check(tmp_path, _at(9, 0, christmas), alerts=alerts).outcome == "outside_window"
    assert alerts.sent == []


# --- the bounded wait -----------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_the_wait_is_bounded() -> None:
    clock = FakeClock()
    is_open, waited = g.wait_for_port(lambda: False, clock=clock, sleep=clock.sleep)
    assert not is_open
    assert waited == pytest.approx(g.WAIT.total_seconds())
    assert sum(clock.sleeps) == pytest.approx(g.WAIT.total_seconds())


def test_the_wait_ends_as_soon_as_the_port_opens() -> None:
    clock = FakeClock()
    answers = iter([False, False, True])
    is_open, waited = g.wait_for_port(lambda: next(answers), clock=clock, sleep=clock.sleep)
    assert is_open and waited == pytest.approx(2 * g.POLL.total_seconds())


# --- the log line and the exit code ---------------------------------------------


def test_each_run_writes_one_structured_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=g.__name__)
    g.log_result(g.Result("alerted", DAY, waited_s=60.0, gateway_unit="failed/exit-code"))
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage().startswith("v2 preopen gateway: outcome=alerted day=2026-12-17 port=4002")
    assert record.__dict__["ctx"]["outcome"] == "alerted"


def test_only_an_undelivered_page_logs_at_error(caplog: pytest.LogCaptureFixture) -> None:
    """flow-doctor pages on ERROR: the ops alert is the one page, so ERROR is kept
    for the case where that page did not go out."""
    caplog.set_level(logging.INFO, logger=g.__name__)
    for outcome in ("outside_window", "open", "booting", "already_alerted", "alerted", "alert_failed"):
        g.log_result(g.Result(outcome, DAY))
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [r.__dict__["ctx"]["outcome"] for r in errors] == ["alert_failed"]


def test_main_exits_1_only_when_the_page_was_not_delivered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(g, "check", lambda **_k: g.Result("alert_failed", DAY))
    assert g.main([], now=_at(9, 0)) == 1
    monkeypatch.setattr(g, "check", lambda **_k: g.Result("alerted", DAY))
    assert g.main([], now=_at(9, 0)) == 0


def test_main_takes_no_arguments() -> None:
    assert g.main(["--now"]) == 2


def test_the_alert_goes_through_the_ops_alert_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from executor import notifier

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(notifier, "publish_ops_alert", lambda message, **kw: calls.append({"message": message, **kw}) or True)
    assert g._publish("body", "preopen-gateway-port-closed-2026-12-17")  # pyright: ignore[reportPrivateUsage]
    assert calls == [
        {
            "message": "body",
            "severity": "error",
            "source": g.SOURCE,
            "dedup_key": "preopen-gateway-port-closed-2026-12-17",
        }
    ]

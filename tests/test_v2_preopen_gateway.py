"""Pre-open decisions and the dated, confirmed-delivery publisher contract."""

from __future__ import annotations

import datetime as dt
import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock

import pytest
from krepis import alerts

from executor import ibgateway_health
from executor import v2_preopen_gateway as g
from executor.session_schedule import NEW_YORK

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


@pytest.mark.parametrize(
    ("day", "sns_ok", "telegram_ok", "dedup_skipped", "confirmed"),
    [
        (DAY, False, False, False, False),
        (DAY, True, False, False, True),
        (DAY, False, False, True, True),
        (DAY + dt.timedelta(days=1), False, True, False, True),
    ],
)
def test_dated_publisher_uses_only_confirmed_delivery(
    monkeypatch: pytest.MonkeyPatch, day: dt.date, sns_ok: bool, telegram_ok: bool,
    dedup_skipped: bool, confirmed: bool,
) -> None:
    adapter = Mock(return_value=alerts.PublishResult(
        sns=alerts.ChannelResult(ok=sns_ok),
        telegram=alerts.ChannelResult(ok=telegram_ok),
        dedup_skipped=dedup_skipped,
    ))
    monkeypatch.setattr(alerts, "publish", adapter)
    result = g.check(
        now=lambda: dt.datetime.combine(day, dt.time(9, 25), NEW_YORK),
        wait=lambda _: (False, 60.0), run=_box,
    )
    assert result.outcome == ("alerted" if confirmed else "alert_failed")
    assert adapter.call_args.kwargs["dedup_key"] == f"preopen-gateway-port-closed-{day}"


def test_an_open_port_does_not_read_systemd_or_publish() -> None:
    unused = Mock(side_effect=AssertionError("open port attempted diagnosis or delivery"))
    assert g.check(now=lambda: _at(25), probe=lambda: True, run=unused, alert=unused).outcome == "open"


@pytest.mark.parametrize("now", [_at(0) - dt.timedelta(minutes=1), _at(30), _at(0).replace(day=25)])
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
    monkeypatch.setattr(g, "check", lambda: g.Result(outcome, DAY.isoformat()))
    assert g.main([]) == status
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == log_level
    assert caplog.records[0].__dict__["ctx"]["outcome"] == outcome


def test_main_takes_no_arguments() -> None:
    assert g.main(["--now"]) == 2

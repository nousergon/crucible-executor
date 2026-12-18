"""Pre-open decisions and the dated, confirmed-delivery publisher contract."""

from __future__ import annotations

import datetime as dt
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
    ("sns_ok", "telegram_ok", "dedup_skipped", "confirmed"),
    [(False, False, False, False), (True, False, False, True),
     (False, True, False, True), (False, False, True, True)],
)
def test_dated_publisher_uses_only_confirmed_delivery(
    monkeypatch: pytest.MonkeyPatch, sns_ok: bool, telegram_ok: bool, dedup_skipped: bool, confirmed: bool,
) -> None:
    adapter = Mock(return_value=alerts.PublishResult(
        sns=alerts.ChannelResult(ok=sns_ok),
        telegram=alerts.ChannelResult(ok=telegram_ok),
        dedup_skipped=dedup_skipped,
    ))
    monkeypatch.setattr(alerts, "publish", adapter)
    result = g.check(now=lambda: _at(25), wait=lambda _: (False, 60.0), run=_box)
    assert result.outcome == ("alerted" if confirmed else "alert_failed")
    assert adapter.call_args.kwargs["dedup_key"] == f"preopen-gateway-port-closed-{DAY}"


def test_cutoff_and_exchange_holidays_do_not_probe() -> None:
    for now in (_at(30), _at(0).replace(day=25)):
        wait = Mock(side_effect=AssertionError("outside-window tick probed"))
        assert g.check(now=lambda now=now: now, wait=wait).outcome == "outside_window"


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


def test_undelivered_page_logs_and_exits_failed(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(g, "check", lambda: g.Result("alert_failed", DAY.isoformat()))
    assert g.main([]) == 1
    assert len(caplog.records) == 1
    assert caplog.records[0].__dict__["ctx"]["outcome"] == "alert_failed"


def test_main_takes_no_arguments() -> None:
    assert g.main(["--now"]) == 2

"""Pre-open decisions and the dated, confirmed-delivery publisher contract."""

from __future__ import annotations

import configparser
import datetime as dt
import logging
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock

import pytest

from executor import ibgateway_health, notifier
from executor import v2_preopen_gateway as g
from executor.session_schedule import (
    BOOT_TIMER_FILE,
    NEW_YORK,
    Schedule,
    boot_uptime,
    default_boot_grace,
    read_boot_grace,
    read_schedule,
    run_systemd,
)

DAY = dt.date(2026, 12, 17)


def _at(minute: int) -> dt.datetime:
    return dt.datetime.combine(DAY, dt.time(9, minute), NEW_YORK)


@pytest.fixture(autouse=True)
def _effective_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    def schedule(day: dt.date, _: g.Runner) -> Schedule:
        return Schedule(*(dt.datetime.combine(day, dt.time(9, m), NEW_YORK) for m in (30, 0, 30, 35)))

    monkeypatch.setattr(g, "read_schedule", schedule)
    monkeypatch.setattr(g, "read_boot_grace", lambda _: dt.timedelta(minutes=10))


@pytest.fixture(autouse=True)
def _boot_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the boot-hold marker off the real box path; one boot id per test."""
    boot_id = tmp_path / "boot_id"
    boot_id.write_text("boot-1\n")
    monkeypatch.setattr(g, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(g, "BOOT_ID_FILE", boot_id)
    return boot_id


GRACE = dt.timedelta(minutes=10)


def _up(minutes: float) -> dt.timedelta:
    return dt.timedelta(minutes=minutes)


@pytest.mark.parametrize(
    ("uptime", "port_open", "last_tick", "grace", "decision"),
    [
        (3, False, False, GRACE, "wait"),
        (8, False, True, GRACE, "page"),
        (1, True, True, GRACE, "ok"),
        (10, False, False, GRACE, "page"),
        (3, False, False, None, "page"),
    ],
)
def test_decide(
    uptime: int, port_open: bool, last_tick: bool, grace: dt.timedelta | None, decision: str,
) -> None:
    assert g.decide(_up(uptime), port_open, last_tick, grace) == decision


def _box(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    assert "--property=KernelTimestamp" not in argv, "the boot grace reads the boot clock, not systemd's wall-clock stamp"
    return subprocess.CompletedProcess(list(argv), 0, "ActiveState=activating\nResult=exit-code\n", "")


def test_check_uses_post_probe_time_when_boot_grace_expires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "new.log").write_text("This build is no longer supported")
    monkeypatch.setattr(ibgateway_health, "IBC_LOG_DIR", tmp_path)
    clock = Mock(side_effect=[_at(20), _at(21)])
    send = Mock(return_value=True)
    # The probe began 9 min after boot and ended 10 min after: the grace has expired.
    uptimes = Mock(side_effect=[_up(10)])
    result = g.check(now=clock, wait=lambda _: (False, 60.0), run=_box, alert=send, uptime=uptimes)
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
        wait=lambda _: (False, 60.0), run=_box, uptime=lambda: _up(600),
    )
    assert result.outcome == ("alerted" if confirmed else "alert_failed")
    publish.assert_called_once()  # a pre-open tick leaves the retry to the next tick
    assert publish.call_args.kwargs == {
        "severity": "error", "source": g.SOURCE,
        "dedup_key": f"preopen-gateway-port-closed-{day}", "dedup_window_min": 24 * 60,
    }


def test_a_timer_activated_after_the_last_preopen_tick_pages_at_the_open() -> None:
    """Late boot at 09:26: the 09:30 tick probes once and pages, with no boot grace."""
    assert g.decide(_up(4), port_open=False, last_tick=False, boot_grace=GRACE) == "wait"  # grace alone would hold it
    send = Mock(return_value=True)
    result = g.check(now=lambda: _at(30), wait=lambda _: (False, 60.0), run=_box, alert=send, uptime=lambda: _up(4))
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
        uptime=lambda: _up(600),
    )
    assert result.outcome == outcome
    assert send.call_count == sends
    assert pauses == [g.RETRY_PAUSE.total_seconds()] * (sends - 1)


def test_an_open_port_does_not_read_systemd_or_publish() -> None:
    unused = Mock(side_effect=AssertionError("open port attempted diagnosis or delivery"))
    assert g.check(now=lambda: _at(25), probe=lambda: True, run=unused, alert=unused, uptime=lambda: _up(1)).outcome == "open"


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
        (_at(30), False, "outside_window"),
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
    result = g.check(boot_catchup=True, now=lambda: now, wait=wait, alert=send, run=_box, uptime=lambda: _up(31))
    assert result.outcome == expected
    assert wait.call_count == (expected != "outside_window")
    if expected == "alerted":
        send.assert_called_once()
        message, key = send.call_args.args
        assert "closed 31 min after boot" in message
        assert key == f"preopen-gateway-port-closed-{DAY}"
    else:
        send.assert_not_called()


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="needs systemd calendar evaluation")
def test_effective_timer_overrides_drive_the_open_and_watchdog_ticks() -> None:
    installed = {
        "alpha-engine-trader-session.timer": ["Mon..Fri *-*-* 09:42 America/New_York"],
        "alpha-engine-v2-session-watchdog.timer": [
            "Mon..Fri *-*-* 08..15:07/3:00 America/New_York",
            "Mon..Fri *-*-* 16:05:00 America/New_York",
        ],
    }

    def systemd(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if argv[0] != "systemctl":
            return run_systemd(argv)
        assert "--property=TimersCalendar" in argv
        output = " ".join(f"{{ OnCalendar={calendar} ; next_elapse= }} " for calendar in installed[argv[-1]])
        return subprocess.CompletedProcess(list(argv), 0, output, "")

    schedule = read_schedule(DAY, systemd)
    assert schedule == Schedule(_at(42), _at(7).replace(hour=8), _at(43), _at(46))


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="needs systemd timespan evaluation")
@pytest.mark.parametrize(
    ("boot", "immediate"),
    [
        (_at(55).replace(hour=15), True),
        (_at(59).replace(hour=15), True),
        (_at(0).replace(hour=13), False),
        (dt.datetime(2026, 11, 27, 12, 55, tzinfo=NEW_YORK), True),
    ],
)
def test_boot_activations_get_one_check_before_the_close(
    monkeypatch: pytest.MonkeyPatch, boot: dt.datetime, immediate: bool,
) -> None:
    units = Path(__file__).resolve().parents[1] / "infrastructure" / "systemd"
    timer = configparser.ConfigParser()
    timer.read(units / "alpha-engine-v2-preopen-gateway.timer")
    service = configparser.ConfigParser(interpolation=None, strict=False)
    service.read(units / "alpha-engine-v2-preopen-gateway@.service")
    instance = timer["Timer"]["Unit"].split("@")[1].removesuffix(".service")
    args = service["Service"]["ExecStart"].split("executor.v2_preopen_gateway ")[1]
    args = args.replace("%i", instance).split()

    def systemd(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if argv[0] == "systemd-analyze":
            return run_systemd(argv)
        if "--property=TimersMonotonic" in argv:
            on_boot = timer["Timer"]["OnBootSec"]
            return subprocess.CompletedProcess(list(argv), 0, f"{{ OnBootUSec={on_boot} ; next_elapse= }}", "")
        return _box(argv)

    grace = read_boot_grace(systemd)
    initial = run_systemd(["systemd-analyze", "timespan", timer["Timer"]["OnStartupSec"]])
    start_delay = dt.timedelta(microseconds=int(initial.stdout.split("us:")[1].split()[0]))
    send = Mock(return_value=True)
    probe = Mock(return_value=(False, 0.0))
    check = g.check
    current = boot

    def activated_check(*, boot_catchup: bool) -> g.Result:
        return check(
            boot_catchup=boot_catchup, now=lambda: current, wait=probe, alert=send, run=systemd,
            uptime=lambda: current - boot,
        )

    monkeypatch.setattr(g, "read_boot_grace", read_boot_grace)
    monkeypatch.setattr(g, "check", activated_check)
    for delay in sorted((start_delay, grace)):
        current = boot + delay
        assert g.main(args) == 0
        assert probe.call_count == (1 if delay == grace or immediate else 0)
    send.assert_called_once()
    probe.assert_called_once()


def _slow_systemd(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """systemd at boot: too slow to answer the boot-grace read inside run_systemd's timeout."""
    if argv[0] == "systemctl" and "--property=TimersMonotonic" in argv:
        raise subprocess.TimeoutExpired(list(argv), 3)
    return _box(argv)


def test_the_default_boot_grace_is_the_timer_unit_files_on_boot_sec() -> None:
    """One home: the fallback is the OnBootSec of the timer file boot-pull installs."""
    timer = configparser.ConfigParser()
    timer.read(BOOT_TIMER_FILE)
    assert timer["Timer"]["OnBootSec"] == "10min"
    assert default_boot_grace() == GRACE


def _timer_file(tmp_path: Path, on_boot: str) -> Path:
    path = tmp_path / "boot.timer"
    path.write_text(f"[Timer]\n# OnBootSec=1us in a comment is not a declaration\nOnBootSec={on_boot}\n")
    return path


@pytest.mark.parametrize(
    ("text", "span"),
    [
        ("10min", _up(10)), ("1h 30min", _up(90)), ("90s", dt.timedelta(seconds=90)), ("2 minutes", _up(2)),
        ("600", _up(10)), ("5min 30", dt.timedelta(minutes=5, seconds=30)),
    ],
)
def test_time_spans_read_like_systemd(tmp_path: Path, text: str, span: dt.timedelta) -> None:
    assert default_boot_grace(_timer_file(tmp_path, text)) == span
    if shutil.which("systemd-analyze"):
        declared = run_systemd(["systemd-analyze", "timespan", text])
        assert span == dt.timedelta(microseconds=int(declared.stdout.split("us:")[1].split()[0]))


@pytest.mark.parametrize("text", ["", "10 fortnights", "10min junk!", "infinity", "-5"])
def test_an_unreadable_time_span_raises_rather_than_guess(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError):
        default_boot_grace(_timer_file(tmp_path, text))


@pytest.mark.parametrize("boot_catchup", [False, True])
def test_slow_systemd_at_boot_defers_to_the_unit_files_grace(
    boot_catchup: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A boot-time systemd timeout is not a closed port: 1 min after boot the gateway is still logging in."""
    monkeypatch.setattr(g, "read_boot_grace", read_boot_grace)
    send = Mock(return_value=True)
    probe = Mock(return_value=(False, 60.0))
    now = _at(42) if boot_catchup else _at(20)
    result = g.check(
        boot_catchup=boot_catchup, now=lambda: now, wait=probe, alert=send, run=_slow_systemd,
        uptime=lambda: _up(1),
    )
    assert result.outcome == "booting"
    send.assert_not_called()
    # The boot activation defers before probing; the OnBootSec activation re-checks.
    assert probe.call_count == (0 if boot_catchup else 1)


@pytest.mark.parametrize("boot_catchup", [False, True])
def test_a_closed_port_past_the_default_grace_pages_with_the_reason(
    boot_catchup: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallback holds nothing past its grace, and the page says the grace was not systemd's."""
    monkeypatch.setattr(g, "read_boot_grace", read_boot_grace)
    send = Mock(return_value=True)
    now = _at(42) if boot_catchup else _at(20)
    result = g.check(
        boot_catchup=boot_catchup, now=lambda: now, wait=lambda _: (False, 60.0), run=_slow_systemd, alert=send,
        uptime=lambda: _up(11),
    )
    assert result.outcome == "alerted"
    send.assert_called_once()
    message, key = send.call_args.args
    assert key == f"preopen-gateway-port-closed-{DAY}"
    assert "boot grace unreadable: systemctl show" in message
    assert "default of 10 min" in message
    assert result.detail.startswith("boot grace unreadable: systemctl show")


def test_no_grace_at_all_never_holds_a_closed_port_page(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Neither systemd nor the unit file can say: unknown is not booting."""
    monkeypatch.setattr(g, "read_boot_grace", read_boot_grace)
    monkeypatch.setattr(g, "default_boot_grace", lambda: default_boot_grace(tmp_path / "missing.timer"))
    send = Mock(return_value=True)
    result = g.check(
        now=lambda: _at(20), wait=lambda _: (False, 60.0), run=_slow_systemd, alert=send, uptime=lambda: _up(1),
    )
    assert result.outcome == "alerted"
    message, _ = send.call_args.args
    assert "boot grace unreadable" in message and "no default either" in message


def test_a_drop_in_grace_under_the_default_still_pages_at_its_on_boot_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A drop-in sets OnBootSec=5min and systemd is too slow at both boot activations.

    The first (timer start) holds on the unit file's 10 min. The second, at 5 min,
    is the boot path's last chance: no later activation runs, so it probes and pages.
    """
    monkeypatch.setattr(g, "read_boot_grace", read_boot_grace)
    send = Mock(return_value=True)
    probe = Mock(return_value=(False, 60.0))

    def activation(uptime: dt.timedelta) -> g.Result:
        return g.check(
            boot_catchup=True, now=lambda: _at(42), wait=probe, alert=send, run=_slow_systemd,
            uptime=lambda: uptime,
        )

    first = activation(_up(1))
    assert first.outcome == "booting" and first.detail.startswith("boot grace unreadable")
    probe.assert_not_called()
    second = activation(_up(5))
    assert second.outcome == "alerted"
    probe.assert_called_once()
    message, _ = send.call_args.args
    assert "boot grace unreadable: systemctl show" in message and "default of 10 min" in message


def test_a_readable_hold_counts_as_the_boots_first_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """systemd answered at timer start and held; it is slow at OnBootSec: that one still probes."""
    send = Mock(return_value=True)
    probe = Mock(return_value=(False, 60.0))
    first = g.check(boot_catchup=True, now=lambda: _at(42), wait=probe, alert=send, run=_box, uptime=lambda: _up(1))
    assert first.outcome == "booting"
    monkeypatch.setattr(g, "read_boot_grace", read_boot_grace)
    second = g.check(
        boot_catchup=True, now=lambda: _at(42), wait=probe, alert=send, run=_slow_systemd, uptime=lambda: _up(5),
    )
    assert second.outcome == "alerted"


def test_a_new_boot_may_hold_again(_boot_state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(g, "read_boot_grace", read_boot_grace)

    def activation() -> g.Result:
        return g.check(
            boot_catchup=True, now=lambda: _at(42), wait=lambda _: (False, 60.0), alert=Mock(return_value=True),
            run=_slow_systemd, uptime=lambda: _up(1),
        )

    assert activation().outcome == "booting"
    _boot_state.write_text("boot-2\n")
    assert activation().outcome == "booting"


def test_an_unreadable_boot_id_never_holds_on_a_fallback_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(g, "read_boot_grace", read_boot_grace)
    monkeypatch.setattr(g, "BOOT_ID_FILE", tmp_path / "missing")
    assert not g.record_boot_hold(tmp_path / "state", tmp_path / "missing")
    result = g.check(
        boot_catchup=True, now=lambda: _at(42), wait=lambda _: (False, 60.0), alert=Mock(return_value=True),
        run=_slow_systemd, uptime=lambda: _up(1),
    )
    assert result.outcome == "alerted"


def test_the_boot_clock_is_the_kernel_uptime() -> None:
    if not hasattr(time, "CLOCK_BOOTTIME"):
        pytest.skip("CLOCK_BOOTTIME is Linux-only; the box is Linux")
    before = time.clock_gettime(time.CLOCK_BOOTTIME)
    assert before <= boot_uptime().total_seconds() <= time.clock_gettime(time.CLOCK_BOOTTIME)

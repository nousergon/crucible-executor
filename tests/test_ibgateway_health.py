"""Tests for executor/ibgateway_health.py (alpha-engine-config-I16299).

IB warning 2172 names the date IB stops accepting the installed gateway build;
the 2026-12-17 outage was that date passing unread. These pin the date parse,
the 45/14-day thresholds, and that the cause naming for a port that never
opened falls back to the existing text on any read problem.
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import executor.ibgateway_health as h

# Shaped like the 2172 text IB sends (aec#12352); only "desupported on YYYYMMDD" is parsed.
WARNING_2172 = (
    "Warning: Your API version does not support fractional share size rules. "
    "Please upgrade to a minimum version 163. Trading will be desupported on 20261215."
)
DESUPPORT = dt.date(2026, 12, 15)
DIALOG = "The version of the application you are running, 1044.1g, is no longer supported."


@pytest.fixture(autouse=True)
def _fresh_dedup():
    h._ALERTED.clear()
    yield
    h._ALERTED.clear()


class _Alerts:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[dict] = []
        self.fail = fail

    def __call__(self, message: str, **kw) -> bool:
        self.calls.append({"message": message, **kw})
        if self.fail:
            raise RuntimeError("sns down")
        return True


# --- the 2172 date ---------------------------------------------------------------


def test_parses_the_desupport_date():
    assert h.parse_desupport_date(WARNING_2172) == DESUPPORT
    assert h.parse_desupport_date("will be DESUPPORTED  on 20270301") == dt.date(2027, 3, 1)


@pytest.mark.parametrize("text", ["", "no date here", "desupported on 2026121", "desupported on 20261345"])
def test_no_or_bad_date_is_none(text):
    assert h.parse_desupport_date(text) is None


# --- the threshold ---------------------------------------------------------------


def test_46_days_out_does_not_alert():
    alerts = _Alerts()
    assert h.report_ib_warning(2172, WARNING_2172, today=DESUPPORT - dt.timedelta(days=46), alert=alerts) is False
    assert alerts.calls == []


def test_45_days_out_warns(caplog):
    alerts = _Alerts()
    with caplog.at_level("WARNING", logger=h.__name__):
        fired = h.report_ib_warning(2172, WARNING_2172, today=DESUPPORT - dt.timedelta(days=45), alert=alerts)
    assert fired is True
    ((call,),) = [alerts.calls]
    assert call["severity"] == "warning"
    assert call["source"] == "ibgateway_desupport"
    assert "2026-12-15" in call["message"] and "45 day(s)" in call["message"]
    assert h.UPGRADE_STEP in call["message"]
    assert call["dedup_key"] == "ib-2172-2026-12-15-warning-2026-10-31"
    assert call["dedup_window_min"] == 24 * 60
    assert any(r.levelname == "WARNING" and "2026-12-15" in r.getMessage() for r in caplog.records)


def test_14_days_out_asks_the_operator():
    alerts = _Alerts()
    assert h.report_ib_warning("2172", WARNING_2172, today=DESUPPORT - dt.timedelta(days=14), alert=alerts)
    ((call,),) = [alerts.calls]
    assert call["severity"] == "error"
    assert f"You: {h.UPGRADE_STEP} before 2026-12-15." in call["message"]


def test_one_alert_per_date_and_severity_per_day():
    alerts = _Alerts()
    today = DESUPPORT - dt.timedelta(days=10)
    assert h.report_ib_warning(2172, WARNING_2172, today=today, alert=alerts)
    assert not h.report_ib_warning(2172, WARNING_2172, today=today, alert=alerts)
    assert len(alerts.calls) == 1
    # The next day alerts again (a standing condition is re-raised daily).
    assert h.report_ib_warning(2172, WARNING_2172, today=today + dt.timedelta(days=1), alert=alerts)
    assert len(alerts.calls) == 2


def test_the_14_day_error_fires_after_the_warning_in_one_process():
    """A warning already sent today for this date does not hold back the error."""
    alerts = _Alerts()
    today = DESUPPORT - dt.timedelta(days=14)
    h._ALERTED.add((DESUPPORT, False, today))  # the 45-day warning, sent earlier today
    assert h.report_ib_warning(2172, WARNING_2172, today=today, alert=alerts)
    assert [c["severity"] for c in alerts.calls] == ["error"]
    assert alerts.calls[0]["dedup_key"].endswith("-error-2026-12-01")


@pytest.mark.parametrize("code", [2104, 10141, "not-a-code", None])
def test_other_codes_are_ignored(code):
    alerts = _Alerts()
    assert h.report_ib_warning(code, WARNING_2172, today=DESUPPORT, alert=alerts) is False
    assert alerts.calls == []


def test_a_failing_alert_never_raises_and_retries_next_time():
    today = DESUPPORT - dt.timedelta(days=5)
    assert h.report_ib_warning(2172, WARNING_2172, today=today, alert=_Alerts(fail=True)) is False
    alerts = _Alerts()
    assert h.report_ib_warning(2172, WARNING_2172, today=today, alert=alerts) is True


def test_gateway_warning_retries_after_all_delivery_channels_fail(monkeypatch):
    from nousergon_lib import alerts

    from executor import notifier

    failed = alerts.PublishResult()
    success = alerts.PublishResult(sns=alerts.ChannelResult(ok=True, detail="confirmed"))
    results = iter((failed, success))
    monkeypatch.setattr(alerts, "publish", lambda **_kwargs: next(results))

    def fail_telegram(*_args, **_kwargs):
        raise RuntimeError("flow-doctor unavailable")

    monkeypatch.setattr(notifier, "get_flow_doctor", lambda: SimpleNamespace(notify_event=fail_telegram))
    today = DESUPPORT - dt.timedelta(days=5)
    assert not h.report_ib_warning(2172, WARNING_2172, today=today)
    assert h.report_ib_warning(2172, WARNING_2172, today=today)
    assert not h.report_ib_warning(2172, WARNING_2172, today=today)


def test_watch_publishes_only_after_the_block_and_detaches():
    handlers: list = []
    ib = SimpleNamespace(errorEvent=SimpleNamespace(connect=handlers.append, disconnect=handlers.remove))
    alerts = _Alerts()
    with h.desupport_watch(ib, alert=alerts):
        (handler,) = handlers
        handler(-1, 2172, WARNING_2172, None)
        handler(-1, 2104, "Market data farm connection is OK", None)
        assert alerts.calls == []  # nothing is published inside the ib_insync callback
    assert handlers == []
    assert len(alerts.calls) == 1  # the real clock is past 2026-12-15 minus 45 days


def test_watch_reports_even_when_the_connect_raises():
    handlers: list = []
    ib = SimpleNamespace(errorEvent=SimpleNamespace(connect=handlers.append, disconnect=handlers.remove))
    alerts = _Alerts()
    with pytest.raises(TimeoutError), h.desupport_watch(ib, alert=alerts):
        handlers[0](-1, 2172, WARNING_2172, None)
        raise TimeoutError()
    assert handlers == [] and len(alerts.calls) == 1


def test_watch_tolerates_a_client_without_error_event():
    with h.desupport_watch(object()):
        pass


# --- naming the cause when the port never opens -----------------------------------

DEFAULT = "HUMAN ACTION: re-authenticate IB Gateway"


def _log(path: Path, text: str, mtime: float) -> Path:
    path.write_text(text)
    os.utime(path, (mtime, mtime))
    return path


def test_retired_build_in_the_newest_log_names_the_upgrade(tmp_path):
    _log(tmp_path / "ibc-3.23.0_GATEWAY-1044_Monday.txt", "login ok", 1_000)
    _log(tmp_path / "ibc-3.23.0_GATEWAY-1044_Thursday.txt", f"... {DIALOG} ...", 2_000)
    assert h.retired_build_in_ibc_log(tmp_path) is True
    assert h.gateway_human_action(DEFAULT, tmp_path) == h.HUMAN_ACTION_RETIRED_BUILD
    assert h.UPGRADE_STEP in h.HUMAN_ACTION_RETIRED_BUILD


def test_only_the_newest_log_counts(tmp_path):
    _log(tmp_path / "old.txt", DIALOG, 1_000)
    _log(tmp_path / "new.txt", "login ok after the upgrade", 2_000)
    assert h.gateway_human_action(DEFAULT, tmp_path) == DEFAULT


def test_empty_or_missing_log_dir_falls_back(tmp_path):
    assert h.gateway_human_action(DEFAULT, tmp_path) == DEFAULT
    assert h.gateway_human_action(DEFAULT, tmp_path / "absent") == DEFAULT


def test_a_read_error_falls_back_and_never_raises(tmp_path, monkeypatch):
    _log(tmp_path / "ibc.txt", DIALOG, 1_000)

    def boom(*_a, **_k):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "open", boom)
    assert h.gateway_human_action(DEFAULT, tmp_path) == DEFAULT


def test_a_log_dir_that_is_a_file_falls_back(tmp_path):
    not_a_dir = _log(tmp_path / "ibc", DIALOG, 1_000)
    assert h.gateway_human_action(DEFAULT, not_a_dir) == DEFAULT


def test_default_dir_is_read_at_call_time(tmp_path, monkeypatch):
    _log(tmp_path / "ibc.txt", DIALOG, 1_000)
    monkeypatch.setattr(h, "IBC_LOG_DIR", tmp_path)
    assert h.gateway_human_action(DEFAULT) == h.HUMAN_ACTION_RETIRED_BUILD


# --- the shell wait reads the same diagnosis --------------------------------------

WAIT_SCRIPT = Path(__file__).parent.parent / "infrastructure" / "wait-for-ibgateway.sh"


def _closed_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_wait(repo: Path, log_dir: Path) -> subprocess.CompletedProcess[str]:
    """The real script, copied into ``repo`` with a one-second wait."""
    (repo / "infrastructure").mkdir(parents=True)
    script = repo / "infrastructure" / "wait-for-ibgateway.sh"
    script.write_text(WAIT_SCRIPT.read_text().replace("MAX_WAIT=120", "MAX_WAIT=1"))
    return subprocess.run(
        ["bash", str(script), str(_closed_port())],
        env={**os.environ, "IBC_LOG_DIR": str(log_dir), "PYTHONPATH": str(WAIT_SCRIPT.parents[1])},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_shell_wait_prints_the_modules_retired_build_action(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _log(logs / "ibc.txt", DIALOG, 1_000)
    repo = tmp_path / "repo"
    (repo / ".venv" / "bin").mkdir(parents=True)
    python = repo / ".venv" / "bin" / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    result = _run_wait(repo, logs)
    assert result.returncode == 1
    assert h.HUMAN_ACTION_RETIRED_BUILD in result.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_without_the_venv_the_shell_wait_points_at_the_module_and_copies_no_text(tmp_path):
    result = _run_wait(tmp_path / "repo", tmp_path / "logs")
    assert result.returncode == 1
    assert "executor.ibgateway_health --retired-build-action" in result.stdout
    assert h.GENERIC_GATEWAY_ACTION not in result.stdout
    assert h.HUMAN_ACTION_RETIRED_BUILD not in result.stdout

"""Tests for executor notifier flow-doctor routing (config#1741, config#1813)."""

from __future__ import annotations

import json
import logging
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError
from krepis import alerts as krepis_alerts

from executor.notifier import send_daemon_status, send_trade_alert

_REAL_PUBLISH = krepis_alerts.publish


@patch("executor.notifier.get_flow_doctor", return_value=None)
@patch("executor.notifier.send_message", return_value=True)
def test_send_trade_alert_legacy_fallback(mock_send, _mock_fd):
    assert send_trade_alert("BUY", "AAPL", 10, 150.0) is True
    mock_send.assert_called_once()


def test_send_trade_alert_routes_via_notify_event():
    mock_fd = MagicMock()
    mock_fd.notify_event.return_value = "report-id"
    mock_fd.last_dispatched.return_value = True
    mock_fd.last_dispatch_reason.return_value = "fired"
    with patch("executor.notifier.get_flow_doctor", return_value=mock_fd):
        assert send_trade_alert("SELL", "MSFT", 5, 400.0, "vwap", "daemon") is True
    kwargs = mock_fd.notify_event.call_args.kwargs
    assert kwargs["severity"] == "info"
    assert kwargs["dedup_key"] == "executor:trade:SELL:MSFT:5:400.0000"


def test_send_trade_alert_body_includes_timestamp_and_realized_pnl():
    """Trade alerts for closing/reducing trades must carry the execution
    timestamp and realized P&L already computed at the daemon's call
    sites — previously discarded, leaving the delivered alert as a bare
    "REDUCE COIN" with no fill/price/P&L detail."""
    mock_fd = MagicMock()
    mock_fd.notify_event.return_value = "report-id"
    mock_fd.last_dispatched.return_value = True
    with patch("executor.notifier.get_flow_doctor", return_value=mock_fd):
        assert (
            send_trade_alert(
                "REDUCE",
                "COIN",
                12,
                151.23,
                "atr_trail",
                "daemon",
                fill_time="2026-07-21T14:32:07+00:00",
                realized_pnl=340.11,
                realized_return_pct=8.4,
                realized_alpha_pct=6.1,
                days_held=9,
            )
            is True
        )
    body = mock_fd.notify_event.call_args.kwargs["body"]
    assert "2026-07-21 10:32:07 ET" in body  # UTC->ET conversion
    assert "Realized P&L: $+340.11 (+8.4%)" in body
    assert "Alpha vs SPY: +6.1% | Held: 9d" in body
    ctx = mock_fd.notify_event.call_args.kwargs["context"]
    assert ctx["realized_pnl"] == 340.11
    assert ctx["days_held"] == 9


def test_send_trade_alert_buy_omits_realized_pnl_block():
    """An ENTER/BUY has no prior fill to compare against — the realized
    P&L / alpha lines must not appear at all, not render as ``None``."""
    mock_fd = MagicMock()
    mock_fd.notify_event.return_value = "report-id"
    mock_fd.last_dispatched.return_value = True
    with patch("executor.notifier.get_flow_doctor", return_value=mock_fd):
        send_trade_alert("BUY", "AAPL", 10, 150.0, "pullback", "daemon")
    body = mock_fd.notify_event.call_args.kwargs["body"]
    assert "Realized P&L" not in body
    assert "Alpha vs SPY" not in body
    assert "Time:" in body


def test_send_trade_alert_false_success_regression_config_1813(caplog):
    """config#1813: notify_event() returns a non-None report id even when
    the event was severity_filtered (evaluated, dispatched to ZERO
    notifiers) — e.g. a stale/shadowed flow-doctor override yaml missing
    the trades Telegram topic. send_trade_alert() must NOT log "alert
    sent" in that case, and must return False so callers can tell the
    difference. This is the exact false-success bug from the 2026-07-06
    incident (report id returned, but nothing was actually delivered)."""
    mock_fd = MagicMock()
    mock_fd.notify_event.return_value = "report-id-but-nothing-sent"
    mock_fd.last_dispatched.return_value = False
    mock_fd.last_dispatch_reason.return_value = "severity_filtered"

    with patch("executor.notifier.get_flow_doctor", return_value=mock_fd):
        with caplog.at_level(logging.INFO, logger="executor.notifier"):
            result = send_trade_alert("REDUCE", "GE", 100, 377.51, "signal", "daemon")

    assert result is False
    assert not any("Telegram alert sent via flow-doctor" in r.getMessage() for r in caplog.records)
    assert any("NOT delivered" in r.getMessage() and "severity_filtered" in r.getMessage() for r in caplog.records)


def test_send_daemon_status_false_when_not_dispatched():
    mock_fd = MagicMock()
    mock_fd.notify_event.return_value = "rid"
    mock_fd.last_dispatched.return_value = False
    with patch("executor.notifier.get_flow_doctor", return_value=mock_fd):
        assert send_daemon_status("degraded mode") is False


def test_send_daemon_status_true_when_dispatched():
    mock_fd = MagicMock()
    mock_fd.notify_event.return_value = "rid"
    mock_fd.last_dispatched.return_value = True
    with patch("executor.notifier.get_flow_doctor", return_value=mock_fd):
        assert send_daemon_status("all good") is True


def test_publish_ops_alert_uses_the_krepis_dedup_window():
    from krepis import alerts

    from executor.notifier import publish_ops_alert

    with patch.object(alerts, "publish", return_value=alerts.PublishResult()) as publish:
        assert not publish_ops_alert("ib 2172", severity="warning", source="t", dedup_key="default")
        assert "dedup_window_min" not in publish.call_args.kwargs
        assert not publish_ops_alert(
            "ib 2172", severity="warning", source="t", dedup_key="dated", dedup_window_min=1440,
        )
    assert publish.call_args.kwargs["dedup_window_min"] == 1440


@pytest.fixture
def ops_alert_transports(monkeypatch: pytest.MonkeyPatch):
    from krepis import alert_tiers, alerts

    objects: dict[str, bytes] = {}
    etags: dict[str, str] = {}

    class S3:
        def get_object(self, *, Bucket: str, Key: str) -> dict[str, BytesIO | str]:
            if Key not in objects:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": BytesIO(objects[Key]), "ETag": etags[Key]}

        def put_object(
            self, *, Bucket: str, Key: str, Body: bytes, ContentType: str, **conditions: str,
        ) -> dict[str, str]:
            if ("IfNoneMatch" in conditions and Key in objects) or (
                "IfMatch" in conditions and etags.get(Key) != conditions["IfMatch"]
            ):
                raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
            objects[Key] = Body
            etags[Key] = str(int(etags.get(Key, "0")) + 1)
            return {"ETag": etags[Key]}

    monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
    monkeypatch.setattr(alerts, "publish", _REAL_PUBLISH)
    monkeypatch.setattr("boto3.client", lambda service, **kwargs: S3())
    monkeypatch.setattr(alerts, "_resolve_sns_topic_arn", lambda _: "paging-topic")
    monkeypatch.setattr(alerts, "_muted_topic_arn", lambda _: "muted-topic")
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kwargs: False)
    monkeypatch.setattr(
        alert_tiers, "resolve_tier",
        lambda *_: alert_tiers.TierDecision(tier=alert_tiers.TIER_PAGE, reason="test"),
    )
    telegram = MagicMock(return_value=alerts.ChannelResult(ok=True))
    monkeypatch.setattr(alerts, "_publish_telegram", telegram)
    sns = MagicMock(return_value=alerts.ChannelResult(ok=True))
    monkeypatch.setattr(alerts, "_publish_sns", sns)
    return objects, telegram, sns


def test_telegram_only_success_writes_the_krepis_receipt_and_the_retry_dedups(
    ops_alert_transports, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
):
    from krepis import alerts

    from executor.ibgateway_health import HUMAN_ACTION_RETIRED_BUILD
    from executor.notifier import publish_ops_alert

    objects, telegram, _ = ops_alert_transports
    monkeypatch.setattr(alerts, "_resolve_sns_topic_arn", lambda _: None)

    opts = {"severity": "error", "source": "test", "dedup_key": "ib-2172-2026-12-17"}
    message = f"Gateway build retired\n{HUMAN_ACTION_RETIRED_BUILD}"
    assert publish_ops_alert(message, **opts, dedup_window_min=1440)
    receipts = [
        json.loads(body)
        for key, body in objects.items()
        if key == alerts._dedup_marker_key(opts["dedup_key"])
    ]
    assert [receipt["dedup_key"] for receipt in receipts] == [opts["dedup_key"]]
    assert publish_ops_alert(message, **opts, dedup_window_min=1440)
    telegram.assert_called_once()
    assert "unconfirmed" not in caplog.text


def test_repeat_page_is_cooled_even_if_muted_sns_succeeds(
    ops_alert_transports, caplog: pytest.LogCaptureFixture,
):
    from executor.notifier import publish_ops_alert

    _, telegram, sns = ops_alert_transports
    # Expire the general publish receipt immediately to exercise the separate 24h chat hold.
    opts = {
        "severity": "error", "source": "ibgateway_desupport",
        "dedup_key": "ib-2172-retirement", "dedup_window_min": 0,
    }
    with caplog.at_level(logging.INFO, logger="executor.notifier"):
        assert publish_ops_alert("IB Gateway retires in 2 days", **opts)
        assert not publish_ops_alert("IB Gateway retires tomorrow", **opts)

    telegram.assert_called_once()
    assert sns.call_args.args[0] == "muted-topic"
    assert "Ops alert cooled" in caplog.text


def test_distinct_condition_keys_page_even_with_digit_folded_messages(ops_alert_transports):
    from krepis import alerts

    from executor.notifier import publish_ops_alert

    _, telegram, _ = ops_alert_transports
    for day in ("2026-12-15", "2026-12-16"):
        assert publish_ops_alert(
            f"IB Gateway unavailable on {day}", severity="error", source="v2_preopen_gateway",
            dedup_key=f"preopen-gateway-port-closed-{day}", dedup_window_min=1440,
        )

    assert [call.kwargs["destination"] for call in telegram.call_args_list] == [
        alerts.DESTINATION_OPERATOR_CHAT, alerts.DESTINATION_OPERATOR_CHAT,
    ]


@pytest.mark.parametrize("severity", ["WARN", "warning"])
def test_informational_warning_reaches_sns_without_paging(ops_alert_transports, severity):
    from executor.notifier import publish_ops_alert

    _, telegram, sns = ops_alert_transports
    assert publish_ops_alert("Optimizer moved weights", severity=severity, source="optimizer_shadow", dedup_key="move")

    sns.assert_called_once()
    telegram.assert_not_called()


def _rate_limited_fd():
    fd = MagicMock()
    fd.notify_event.return_value = "report-id"
    fd.last_dispatched.return_value = False
    fd.last_dispatch_reason.return_value = "rate_limited"
    return fd


def test_essential_daemon_status_sent_past_daily_cap(monkeypatch):
    """2026-10-23: the order-book message was dropped as rate_limited after
    overnight reruns used the executor's 10/day budget. Essential messages
    go straight to the same forum topic instead."""
    monkeypatch.setenv("FLOW_DOCTOR_TELEGRAM_THREAD_OPS_HEALTH", "3")
    with patch("executor.notifier.get_flow_doctor", return_value=_rate_limited_fd()), \
            patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_daemon_status("*Order book written*\nDate: x", essential=True) is True
    mock_send.assert_called_once()
    assert mock_send.call_args.kwargs["message_thread_id"] == 3


def test_non_essential_daemon_status_still_capped():
    with patch("executor.notifier.get_flow_doctor", return_value=_rate_limited_fd()), \
            patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_daemon_status("*IB Gateway reconnected*") is False
    mock_send.assert_not_called()


def test_essential_status_not_resent_for_other_reasons():
    fd = _rate_limited_fd()
    fd.last_dispatch_reason.return_value = "severity_filtered"
    with patch("executor.notifier.get_flow_doctor", return_value=fd), \
            patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_daemon_status("*Daemon crashed*", essential=True) is False
    mock_send.assert_not_called()


def test_trade_alert_sent_past_daily_cap(monkeypatch):
    monkeypatch.setenv("FLOW_DOCTOR_TELEGRAM_THREAD_TRADES", "5")
    with patch("executor.notifier.get_flow_doctor", return_value=_rate_limited_fd()), \
            patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_trade_alert("BUY", "DUOL", 10, 300.0, "pullback", "daemon") is True
    assert mock_send.call_args.kwargs["message_thread_id"] == 5


# ── alpha-engine-config-I12702: essential delivery survives a refusing topic ──


def _failed_fd(reason="delivery_failed"):
    fd = _rate_limited_fd()
    fd.last_dispatch_reason.return_value = reason
    return fd


def _topics(monkeypatch, trades="4", ops="3"):
    monkeypatch.setenv("FLOW_DOCTOR_TELEGRAM_THREAD_TRADES", trades)
    monkeypatch.setenv("FLOW_DOCTOR_TELEGRAM_THREAD_OPS_HEALTH", ops)
    import executor.notifier as notifier
    notifier._REROUTE_REPORTED.clear()


def test_trade_alert_resent_on_delivery_failed(monkeypatch):
    """2026-10-26: `delivery_failed` essential messages were dropped at WARNING."""
    _topics(monkeypatch)
    with patch("executor.notifier.get_flow_doctor", return_value=_failed_fd()), \
            patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_trade_alert("BUY", "PLTR", 5, 180.0, "pullback", "daemon") is True
    mock_send.assert_called_once()
    assert mock_send.call_args.kwargs["message_thread_id"] == 4


def test_refusing_topic_reroutes_to_ops_health_and_pages_once(monkeypatch, caplog):
    _topics(monkeypatch)

    def _send(text, message_thread_id=None):
        logging.getLogger("krepis.telegram").warning(
            "Telegram API returned 400: Bad Request: message thread not found")
        return message_thread_id != 4

    with patch("executor.notifier.get_flow_doctor", return_value=_rate_limited_fd()), \
            patch("executor.notifier.send_message", side_effect=_send) as mock_send, \
            caplog.at_level(logging.WARNING):
        assert send_trade_alert("BUY", "PLTR", 5, 180.0, "pullback", "daemon") is True
        assert send_trade_alert("SELL", "DUOL", 5, 140.0, "stop", "daemon") is True
    threads = [c.kwargs["message_thread_id"] for c in mock_send.call_args_list]
    assert threads == [4, 3, 4, 3]
    assert mock_send.call_args_list[1].args[0].startswith("[re-routed: Telegram topic 4")
    errors = [r.getMessage() for r in caplog.records
              if r.levelno >= logging.ERROR and r.name == "executor.notifier"]
    assert len(errors) == 1, errors
    assert "message thread not found" in errors[0]


def test_all_routes_failing_pages_with_transport_reason(monkeypatch, caplog):
    _topics(monkeypatch)

    def _send(text, message_thread_id=None):
        logging.getLogger("krepis.telegram").warning("Telegram API returned 403: Forbidden")
        return False

    with patch("executor.notifier.get_flow_doctor", return_value=_failed_fd()), \
            patch("executor.notifier.send_message", side_effect=_send) as mock_send, \
            caplog.at_level(logging.ERROR):
        assert send_trade_alert("BUY", "PLTR", 5, 180.0, "pullback", "daemon") is False
    assert [c.kwargs["message_thread_id"] for c in mock_send.call_args_list] == [4, 3, None]
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("NOT delivered on any route" in m and "403: Forbidden" in m for m in errors)
    # The capture handler is removed after the send.
    assert not any(
        type(h).__name__ == "_TransportErrorCapture"
        for h in logging.getLogger("krepis.telegram").handlers
    )


def test_essential_status_resent_on_delivery_failed(monkeypatch):
    _topics(monkeypatch)
    with patch("executor.notifier.get_flow_doctor", return_value=_failed_fd()), \
            patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_daemon_status("*Order book written*", essential=True) is True
    assert mock_send.call_args.kwargs["message_thread_id"] == 3


def test_non_essential_status_not_resent_on_delivery_failed():
    with patch("executor.notifier.get_flow_doctor", return_value=_failed_fd()), \
            patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_daemon_status("*IB Gateway reconnected*") is False
    mock_send.assert_not_called()


def test_trading_notice_goes_to_trades_without_flow_doctor(monkeypatch):
    """alpha-engine-config-I12024: the market open/close notices never pass
    flow-doctor (its daily cap cannot hold them) and carry only the footer
    their sender declares."""
    from krepis.telegram import INFORMATIONAL

    from executor.notifier import send_trading_notice

    monkeypatch.setenv("FLOW_DOCTOR_TELEGRAM_THREAD_TRADES", "5")
    with patch("executor.notifier.get_flow_doctor") as mock_fd, \
            patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_trading_notice("*Market open*", auto_fix=INFORMATIONAL) is True
    mock_fd.assert_not_called()
    mock_send.assert_called_once()
    assert mock_send.call_args.kwargs == {"message_thread_id": 5, "auto_fix": INFORMATIONAL}


def test_a_silent_trading_notice_is_sent_without_a_push(monkeypatch):
    """alpha-engine-config-I14071: a healthy market notice is recorded as info, not warning."""
    from executor.notifier import send_trading_notice

    monkeypatch.setenv("FLOW_DOCTOR_TELEGRAM_THREAD_TRADES", "5")
    with patch("executor.notifier.send_message", return_value=True) as mock_send:
        assert send_trading_notice("m", auto_fix="x", silent=True) is True
    assert mock_send.call_args.kwargs == {
        "message_thread_id": 5, "auto_fix": "x", "disable_notification": True,
    }


def test_trading_notice_falls_back_to_ops_health_then_no_topic(monkeypatch):
    from executor.notifier import send_trading_notice

    monkeypatch.setenv("FLOW_DOCTOR_TELEGRAM_THREAD_TRADES", "5")
    monkeypatch.setenv("FLOW_DOCTOR_TELEGRAM_THREAD_OPS_HEALTH", "3")
    with patch("executor.notifier.send_message", side_effect=[False, False, True]) as mock_send:
        assert send_trading_notice("*Market close*", auto_fix="none.") is True
    assert [c.kwargs["message_thread_id"] for c in mock_send.call_args_list] == [5, 3, None]
    with patch("executor.notifier.send_message", return_value=False):
        assert send_trading_notice("*Market close*", auto_fix="none.") is False

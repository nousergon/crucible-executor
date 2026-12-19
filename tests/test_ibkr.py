"""Unit tests for executor/ibkr.py — IB Gateway wrapper helpers.

IB connection logic is mocked; these tests cover the parsing layer only.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from executor.ibkr import IBKRClient


def _client_with_account_values(values):
    """Build an IBKRClient with a mocked ib.accountValues() response."""
    client = IBKRClient.__new__(IBKRClient)
    client.ib = MagicMock()
    client.ib.isConnected.return_value = True
    client.ib.accountValues.return_value = values
    return client


class TestAccruedDividendsBySymbol:
    def test_empty_account_values(self):
        client = _client_with_account_values([])
        assert client.get_accrued_dividends_by_symbol() == {}

    def test_parses_per_symbol_accruals(self):
        client = _client_with_account_values(
            [
                SimpleNamespace(
                    tag="AccruedDividend", value="12.50", currency="USD", modelCode="AAPL", account="DU123"
                ),
                SimpleNamespace(
                    tag="DividendAccruals", value="7.25", currency="USD", modelCode="MSFT", account="DU123"
                ),
                # No modelCode — a total-level entry, must be ignored here
                SimpleNamespace(tag="AccruedDividend", value="19.75", currency="USD", modelCode="", account="DU123"),
                # Unrelated tag — must be ignored
                SimpleNamespace(tag="NetLiquidation", value="100000", currency="USD", modelCode="", account="DU123"),
            ]
        )
        result = client.get_accrued_dividends_by_symbol()
        assert result == {"AAPL": 12.50, "MSFT": 7.25}

    def test_skips_zero_and_non_numeric(self):
        client = _client_with_account_values(
            [
                SimpleNamespace(tag="AccruedDividend", value="0", currency="USD", modelCode="AAPL", account="DU"),
                SimpleNamespace(
                    tag="AccruedDividend", value="not-a-number", currency="USD", modelCode="MSFT", account="DU"
                ),
                SimpleNamespace(tag="AccruedDividend", value="5.00", currency="USD", modelCode="GOOG", account="DU"),
            ]
        )
        result = client.get_accrued_dividends_by_symbol()
        assert result == {"GOOG": 5.00}

    def test_sums_multiple_entries_for_same_symbol(self):
        """IB sometimes splits a symbol across multiple AccountValue rows."""
        client = _client_with_account_values(
            [
                SimpleNamespace(tag="AccruedDividend", value="3.00", currency="USD", modelCode="AAPL", account="DU"),
                SimpleNamespace(tag="DividendAccruals", value="4.50", currency="USD", modelCode="AAPL", account="DU"),
            ]
        )
        result = client.get_accrued_dividends_by_symbol()
        assert result == {"AAPL": 7.50}


class TestInitialConnectRetry:
    """The constructor must retry a transient connect failure, not hard-fail.

    Regression for the 2026-06-05 weekday-SF failure: the morning planner's
    only IB touchpoint is ``IBKRClient.__init__``, which used to do a single
    bare ``connect()``. An IB Gateway ``reqExecutions`` stall mid-handshake
    raised ``TimeoutError`` and nuked the whole pipeline.
    """

    def _fake_ib(self, monkeypatch, connect_side_effect):
        import executor.ibkr as ibkr_mod
        import executor.retry as retry_mod

        fake_ib = MagicMock()
        fake_ib.connect.side_effect = connect_side_effect
        monkeypatch.setattr(ibkr_mod, "IB", lambda: fake_ib)
        monkeypatch.setattr(retry_mod.time, "sleep", lambda _s: None)  # no real backoff
        return fake_ib

    def test_retries_then_succeeds(self, monkeypatch):
        state = {"connected": False, "calls": 0}

        def connect_side(*_a, **_k):
            state["calls"] += 1
            if state["calls"] == 1:
                raise TimeoutError("reqExecutions stalled mid-handshake")
            state["connected"] = True

        fake_ib = self._fake_ib(monkeypatch, connect_side)
        fake_ib.isConnected.side_effect = lambda: state["connected"]

        client = IBKRClient()  # must not raise

        assert state["calls"] == 2  # one transient failure, one success
        assert client.ib.isConnected()
        # half-open socket / stale clientId cleared before the retry
        assert fake_ib.disconnect.called

    def test_raises_after_exhausting_attempts(self, monkeypatch):
        fake_ib = self._fake_ib(monkeypatch, TimeoutError("gateway down"))
        fake_ib.isConnected.return_value = False

        with pytest.raises(TimeoutError):
            IBKRClient(reconnect_attempts=2)

        assert fake_ib.connect.call_count == 2  # honors reconnect_attempts, then raises loud


class TestGetCurrentPricePolling:
    """get_current_price must poll for a tick, not read once after a fixed
    sleep.

    Regression for 2026-06-29: a momentary IB data-farm delay returned nan
    for every ticker within the old single ``sleep(1)`` window, producing a
    0-entry order book and silently dropping every optimizer allocation
    (GE's 8% target among them). Bounded polling absorbs the cold-start /
    hiccup window; a genuinely unpriceable contract still returns None.
    """

    def _client(self):
        client = IBKRClient.__new__(IBKRClient)
        client.ib = MagicMock()
        client.ib.isConnected.return_value = True
        return client

    def _wire_ticker(self, client, tick_values):
        """tick_values: list of (last, close) revealed on successive sleeps.

        The Ticker starts nan/nan and is updated in place each ib.sleep(),
        mirroring how ib_insync mutates the live Ticker as ticks arrive.
        """
        ticker = SimpleNamespace(last=float("nan"), close=float("nan"))
        client.ib.reqMktData.return_value = ticker
        seq = list(tick_values)

        def _sleep(_interval):
            if seq:
                last, close = seq.pop(0)
                ticker.last, ticker.close = last, close

        client.ib.sleep.side_effect = _sleep
        return ticker

    def test_returns_price_once_tick_arrives(self):
        client = self._client()
        # nan for the first two polls, then a valid last price.
        self._wire_ticker(client, [(float("nan"), float("nan")), (float("nan"), float("nan")), (231.5, 230.0)])
        price = client.get_current_price("GE", max_wait=6.0, poll_interval=0.5)
        assert price == 231.5
        assert client.ib.sleep.call_count == 3  # stopped as soon as valid
        client.ib.cancelMktData.assert_called_once()  # subscription released

    def test_falls_back_to_close_when_no_last(self):
        client = self._client()
        self._wire_ticker(client, [(float("nan"), 99.0)])
        assert client.get_current_price("SPY", max_wait=2.0, poll_interval=0.5) == 99.0

    def test_returns_none_after_deadline_when_never_priced(self):
        client = self._client()
        self._wire_ticker(client, [])  # never reveals a price
        price = client.get_current_price("XYZ", max_wait=1.0, poll_interval=0.5)
        assert price is None
        # polled to the deadline (1.0 / 0.5 = 2 polls), then gave up
        assert client.ib.sleep.call_count == 2
        client.ib.cancelMktData.assert_called_once()  # released even on failure

    def test_rejects_nonpositive_price(self):
        client = self._client()
        self._wire_ticker(client, [(0.0, -1.0)])
        assert client.get_current_price("BAD", max_wait=0.5, poll_interval=0.5) is None


class TestAccountSummaryStallGuard:
    """``reqAccountSummary`` must be bounded, not an indefinite await.

    Regression for 2026-07-24 and 2026-07-27: ``ne-preopen-trading-pipeline``
    failed at ``MorningPlannerPollTimeout`` both days. The planner connected,
    logged "Connected to IB Gateway", and then emitted nothing but
    ``updatePortfolio`` until SSM killed it at the 600s ``executionTimeout``
    — ``ib_insync``'s ``accountSummary()`` awaits ``accountSummaryEnd`` with
    no timeout, so a gateway that accepts the socket but never answers the
    request hangs the planner silently. No order book, no daemon, no trading.
    """

    def _client(self, monkeypatch, summary_side_effect):
        import executor.ibkr as ibkr_mod

        client = IBKRClient.__new__(IBKRClient)
        client.ib = MagicMock()
        client.ib.isConnected.return_value = True
        client.ib.run.side_effect = summary_side_effect
        client.ib.accountSummary.return_value = [
            SimpleNamespace(tag="NetLiquidation", value="1000000.00"),
        ]
        client._account_summary_primed = False
        client._host, client._port = "127.0.0.1", 4002
        client._client_id, client._reconnect_attempts = 1, 3
        monkeypatch.setattr(ibkr_mod, "ACCOUNT_SUMMARY_ATTEMPTS", 3)
        return client

    def test_bounded_wait_is_applied(self, monkeypatch):
        """The request is awaited under a timeout, never bare."""
        import executor.ibkr as ibkr_mod

        seen = {}

        def _run(awaitable):
            seen["awaited"] = awaitable
            awaitable.close()  # don't leave the coroutine un-awaited

        client = self._client(monkeypatch, _run)
        assert client.get_portfolio_nav() == 1000000.00
        # asyncio.wait_for() returns a coroutine wrapping the request —
        # a bare reqAccountSummaryAsync() would not be wrapped at all.
        assert seen["awaited"].__qualname__.startswith("wait_for")
        assert ibkr_mod.ACCOUNT_SUMMARY_TIMEOUT_SECONDS > 0

    def test_stall_then_success_reconnects_between_attempts(self, monkeypatch):
        """A stalled attempt reconnects — the stuck subscription is bound to
        this clientId, so retrying on the same socket inherits the stall."""
        calls = {"n": 0}

        def _run(awaitable):
            awaitable.close()
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("accountSummaryEnd never arrived")

        client = self._client(monkeypatch, _run)
        monkeypatch.setattr(client, "_connect", lambda: None)

        assert client.get_portfolio_nav() == 1000000.00
        assert calls["n"] == 2
        assert client.ib.disconnect.called

    def test_persistent_stall_raises_loud(self, monkeypatch):
        """Never degrade to a stale/assumed NAV — position sizing and the
        drawdown circuit breaker both read it."""

        def _run(awaitable):
            awaitable.close()
            raise TimeoutError("accountSummaryEnd never arrived")

        client = self._client(monkeypatch, _run)
        monkeypatch.setattr(client, "_connect", lambda: None)

        with pytest.raises(RuntimeError, match="account summary stalled"):
            client.get_portfolio_nav()

    def test_primed_once_then_served_from_cache(self, monkeypatch):
        """The handshake is one-shot: a second read must not re-request."""
        calls = {"n": 0}

        def _run(awaitable):
            awaitable.close()
            calls["n"] += 1

        client = self._client(monkeypatch, _run)
        client.get_portfolio_nav()
        client.get_account_snapshot()
        assert calls["n"] == 1

    def test_reconnect_clears_the_prime(self, monkeypatch):
        """ib_insync drops its cached summary on disconnect, so a reconnected
        client must re-issue rather than trust a stale prime."""
        import executor.ibkr as ibkr_mod
        import executor.retry as retry_mod

        fake_ib = MagicMock()
        fake_ib.isConnected.return_value = True
        monkeypatch.setattr(ibkr_mod, "IB", lambda: fake_ib)
        monkeypatch.setattr(retry_mod.time, "sleep", lambda _s: None)

        client = IBKRClient()
        client._account_summary_primed = True
        client._connect()
        assert client._account_summary_primed is False


class _ColdGateway:
    """A stand-in for ``ib_insync.IB`` that plays a cold-started gateway.

    ``script`` is one entry per API connect attempt: ``"refused"``,
    ``"disclaimer"`` (IB error 10141, then the handshake times out, exactly
    as on 2026-10-09), ``"timeout"``, ``"no_account"`` or ``"ready"``.
    """

    def __init__(self, script):
        self.script = list(script)
        self.connect_calls = 0
        self.disconnect_calls = 0
        self._connected = False
        self._accounts = []
        self._handlers = []
        self.errorEvent = SimpleNamespace(
            connect=self._handlers.append, disconnect=self._handlers.remove,
        )

    def connect(self, host, port, clientId, timeout):  # noqa: N803 - SDK spelling
        # Each failing step also writes what the real IB client library logs,
        # at the level it logs it (ERROR), to the loggers it uses — the
        # records the 2026-10-16 cold-start drill filed as flow-doctor issues.
        self.connect_calls += 1
        step = self.script.pop(0)
        if step == "refused":
            logging.getLogger("ib_insync.client").error(
                "API connection failed: ConnectionRefusedError(111, \"Connect call failed\")"
            )
            raise ConnectionRefusedError(111, f"Connect call failed ('{host}', {port})")
        if step == "disclaimer":
            for handler in self._handlers:
                handler(-1, 10141, "Paper trading disclaimer must first be accepted for API connection.", None)
            logging.getLogger("ib_insync.wrapper").error(
                "Error 10141, reqId -1: Paper trading disclaimer must first be accepted for API connection."
            )
            logging.getLogger("ib_insync.client").error("Peer closed connection. clientId 1 already in use?")
            logging.getLogger("ib_insync.client").error("API connection failed: TimeoutError()")
            raise TimeoutError()
        if step == "timeout":
            logging.getLogger("ib_insync.client").error("API connection failed: TimeoutError()")
            raise TimeoutError()
        self._connected = True
        self._accounts = [] if step == "no_account" else ["DU1234567"]

    def disconnect(self):
        self.disconnect_calls += 1
        self._connected = False
        self._accounts = []

    def isConnected(self):  # noqa: N802 - SDK spelling
        return self._connected

    def managedAccounts(self):  # noqa: N802 - SDK spelling
        return list(self._accounts)


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _ready_client(gateway, *, port_open):
    """An IBKRClient wired to ``gateway`` without running the constructor."""
    client = IBKRClient.__new__(IBKRClient)
    client.ib = gateway
    client._host, client._port, client._client_id = "127.0.0.1", 4002, 1
    client._reconnect_attempts = 3
    client._account_summary_primed = True
    probes = list(port_open)
    return client, (lambda _h, _p: probes.pop(0) if len(probes) > 1 else probes[0])


class TestGatewayReadinessWait:
    """alpha-engine-config-I12220: a capture on a cold-started box waits for the
    gateway to be READY (port open AND logged in past the paper disclaimer)
    instead of failing inside a ~30 s connect retry."""

    def test_cold_start_waits_through_closed_port_and_disclaimer_then_succeeds(self):
        """The 2026-10-09 sequence: port refused, then open but at the disclaimer,
        then logged in. The wait rides it out and leaves a live session."""
        gateway = _ColdGateway(["disclaimer", "disclaimer", "ready"])
        client, probe = _ready_client(gateway, port_open=[False, False, True])
        clock = _Clock()

        client._connect_when_ready(420, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert gateway.connect_calls == 3  # no API connect while the port was closed
        assert gateway.isConnected()
        assert gateway.managedAccounts() == ["DU1234567"]
        assert clock.sleeps == [5.0, 5.0, 5.0, 5.0]
        assert client._account_summary_primed is False  # a new socket is never primed
        assert gateway._handlers == []  # the error listener is detached

    def test_account_less_session_is_not_ready(self):
        gateway = _ColdGateway(["no_account", "ready"])
        client, probe = _ready_client(gateway, port_open=[True])
        clock = _Clock()

        client._connect_when_ready(420, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert gateway.connect_calls == 2
        assert gateway.isConnected()

    def test_warm_gateway_connects_on_the_first_probe_with_no_sleep(self):
        gateway = _ColdGateway(["ready"])
        client, probe = _ready_client(gateway, port_open=[True])
        clock = _Clock()

        client._connect_when_ready(420, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert gateway.connect_calls == 1
        assert clock.sleeps == []

    def test_never_ready_fails_with_the_readiness_reason(self):
        """Stuck at the disclaimer for the whole budget: GatewayNotReadyError,
        naming the disclaimer, the budget and the attempt count. No sleep runs
        past the budget."""
        from executor.ibkr import GatewayNotReadyError

        gateway = _ColdGateway(["disclaimer"] * 100)
        client, probe = _ready_client(gateway, port_open=[True])
        clock = _Clock()

        with pytest.raises(GatewayNotReadyError) as exc:
            client._connect_when_ready(12, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        message = str(exc.value)
        assert message.startswith("gateway_not_ready:")
        assert "10141" in message and "disclaimer" in message
        assert "budget 12s" in message
        assert clock.sleeps == [5.0, 5.0, 2.0]
        assert clock.now == 12.0
        assert not gateway.isConnected()
        assert gateway._handlers == []

    def test_port_never_opens_fails_naming_the_port(self):
        from executor.ibkr import GatewayNotReadyError

        gateway = _ColdGateway([])
        client, probe = _ready_client(gateway, port_open=[False])
        clock = _Clock()

        with pytest.raises(GatewayNotReadyError, match="API port 4002 not listening"):
            client._connect_when_ready(30, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert gateway.connect_calls == 0

    def test_port_never_opens_on_a_retired_build_names_the_upgrade(self, tmp_path, monkeypatch):
        """alpha-engine-config-I16299: IBC logged IB's "no longer supported" dialog,
        so the failure names the upgrade script, not a generic look at the gateway."""
        import executor.ibgateway_health as health
        from executor.ibkr import GatewayNotReadyError

        (tmp_path / "ibc.txt").write_text(
            "The version of the application you are running, 1044.1g, is no longer supported."
        )
        monkeypatch.setattr(health, "IBC_LOG_DIR", tmp_path)
        gateway = _ColdGateway([])
        client, probe = _ready_client(gateway, port_open=[False])
        clock = _Clock()

        with pytest.raises(GatewayNotReadyError) as exc:
            client._connect_when_ready(30, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert health.HUMAN_ACTION_RETIRED_BUILD in str(exc.value)
        assert "looked at on the box" not in str(exc.value)

    def test_port_never_opens_without_a_readable_log_keeps_the_generic_action(self, tmp_path, monkeypatch):
        import executor.ibgateway_health as health
        from executor.ibkr import GatewayNotReadyError

        monkeypatch.setattr(health, "IBC_LOG_DIR", tmp_path / "absent")
        gateway = _ColdGateway([])
        client, probe = _ready_client(gateway, port_open=[False])
        clock = _Clock()

        with pytest.raises(GatewayNotReadyError, match="looked at on the box"):
            client._connect_when_ready(30, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

    def test_warning_2172_during_the_wait_is_reported_once_after_connect(self, monkeypatch):
        import executor.ibgateway_health as health

        seen = []
        monkeypatch.setattr(health, "report_ib_warning", lambda code, message, **_k: seen.append((code, message)))
        gateway = _ColdGateway(["ready"])
        real_connect = gateway.connect

        def connect(*a, **k):
            for handler in gateway._handlers:
                handler(-1, 2172, "will be desupported on 20261215", None)
            return real_connect(*a, **k)

        gateway.connect = connect
        client, probe = _ready_client(gateway, port_open=[True])
        clock = _Clock()

        client._connect_when_ready(30, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert seen == [(2172, "will be desupported on 20261215")]

    def test_a_defect_propagates_as_itself(self):
        gateway = _ColdGateway([])
        gateway.connect = MagicMock(side_effect=ValueError("bad clientId"))
        client, probe = _ready_client(gateway, port_open=[True])

        with pytest.raises(ValueError, match="bad clientId"):
            client._connect_when_ready(420, probe=probe, sleep=lambda _s: None, monotonic=lambda: 0.0)

    def test_constructor_routes_through_the_wait_only_when_asked(self, monkeypatch):
        import executor.ibkr as ibkr_mod

        calls = []
        monkeypatch.setattr(ibkr_mod, "IB", MagicMock)
        monkeypatch.setattr(IBKRClient, "_connect", lambda self: calls.append("plain"))
        monkeypatch.setattr(
            IBKRClient, "_connect_when_ready", lambda self, budget: calls.append(("ready", budget)),
        )

        IBKRClient()
        IBKRClient(ready_timeout_s=420)

        assert calls == ["plain", ("ready", 420)]


class TestReadinessWaitLogLevels:
    """alpha-engine-config-I12349 / I12350 / I12217: a healthy cold start must
    not reach flow-doctor. Its handler sits on the root logger at ERROR, so the
    test stands one up the same way and counts what it receives."""

    @pytest.fixture
    def flow_doctor_like(self):
        records = []

        class _Handler(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = _Handler(level=logging.ERROR)
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            yield records
        finally:
            root.removeHandler(handler)

    def test_healthy_cold_start_sends_nothing_at_error(self, flow_doctor_like, caplog):
        """The drill's sequence: refused port, disclaimer, timeout, then ready."""
        caplog.set_level(logging.DEBUG)
        gateway = _ColdGateway(["refused", "disclaimer", "timeout", "ready"])
        client, probe = _ready_client(gateway, port_open=[True])
        clock = _Clock()

        client._connect_when_ready(420, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert gateway.isConnected()
        assert flow_doctor_like == []
        transient = [r for r in caplog.records if r.name.startswith("ib_insync.")]
        messages = [r.getMessage() for r in transient]
        assert any("clientId 1 already in use?" in m for m in messages)
        assert any("API connection failed: TimeoutError()" in m for m in messages)
        assert any("Error 10141" in m for m in messages)
        assert {r.levelno for r in transient} == {logging.WARNING}
        assert all(m.startswith("gateway readiness wait (transient, inside budget): ") for m in messages)

    def test_exhausted_budget_still_reaches_flow_doctor_once(self, flow_doctor_like):
        from executor.ibkr import GatewayNotReadyError

        gateway = _ColdGateway(["disclaimer"] * 100)
        client, probe = _ready_client(gateway, port_open=[True])
        clock = _Clock()

        with pytest.raises(GatewayNotReadyError):
            client._connect_when_ready(12, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert len(flow_doctor_like) == 1
        record = flow_doctor_like[0]
        assert record.name == "executor.ibkr"
        assert record.levelno == logging.ERROR
        assert record.getMessage().startswith("gateway_not_ready:")
        assert "10141" in record.getMessage()

    def test_port_never_opening_still_reaches_flow_doctor(self, flow_doctor_like):
        from executor.ibkr import GatewayNotReadyError

        gateway = _ColdGateway([])
        client, probe = _ready_client(gateway, port_open=[False])
        clock = _Clock()

        with pytest.raises(GatewayNotReadyError):
            client._connect_when_ready(30, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        assert [r.getMessage()[:18] for r in flow_doctor_like] == ["gateway_not_ready:"]

    def test_demotion_ends_with_the_wait(self, flow_doctor_like):
        """After the wait, an IB client error is an error again: a gateway that
        drops a live session must still page."""
        gateway = _ColdGateway(["disclaimer", "ready"])
        client, probe = _ready_client(gateway, port_open=[True])
        clock = _Clock()
        client._connect_when_ready(420, probe=probe, sleep=clock.sleep, monotonic=clock.monotonic)

        logging.getLogger("ib_insync.client").error("Peer closed connection.")

        assert [(r.name, r.levelno) for r in flow_doctor_like] == [("ib_insync.client", logging.ERROR)]
        for name in ("ib_insync.client", "ib_insync.wrapper", "ib_insync.ib"):
            assert logging.getLogger(name).filters == []

    def test_demotion_is_removed_when_a_round_raises_a_defect(self, flow_doctor_like):
        gateway = _ColdGateway([])
        gateway.connect = MagicMock(side_effect=ValueError("bad clientId"))
        client, probe = _ready_client(gateway, port_open=[True])

        with pytest.raises(ValueError, match="bad clientId"):
            client._connect_when_ready(420, probe=probe, sleep=lambda _s: None, monotonic=lambda: 0.0)

        for name in ("ib_insync.client", "ib_insync.wrapper", "ib_insync.ib"):
            assert logging.getLogger(name).filters == []

    def test_plain_connect_path_is_not_demoted(self, flow_doctor_like, monkeypatch):
        """Callers that do not opt in to the wait (daemon, planner) keep the
        IB client's ERROR records exactly as before."""
        gateway = _ColdGateway(["timeout", "ready"])
        client, _probe = _ready_client(gateway, port_open=[True])
        client.ib = gateway

        import executor.retry as retry_mod

        monkeypatch.setattr(retry_mod.time, "sleep", lambda _s: None)
        client._connect()

        assert any(
            r.name == "ib_insync.client" and r.levelno == logging.ERROR for r in flow_doctor_like
        )


class TestGatewayPortListening:
    def test_refused_port_is_not_listening(self):
        import socket

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]
        from executor.ibkr import gateway_port_listening

        assert gateway_port_listening("127.0.0.1", free_port) is False

    def test_listening_port_is_listening(self):
        import socket

        from executor.ibkr import gateway_port_listening

        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            assert gateway_port_listening("127.0.0.1", server.getsockname()[1]) is True

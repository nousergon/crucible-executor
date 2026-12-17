"""
Thin ib_insync wrapper for the 4 operations the executor needs:
  - get_portfolio_nav()
  - get_positions()
  - get_current_price(ticker)
  - place_market_order(ticker, action, shares)
  - get_historical_bar(ticker, date)   ← used by backtester price_loader fallback

IB Gateway must be running locally on port 4002 in paper mode.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import socket
import sqlite3
import time
from collections.abc import Callable, Generator, Iterable
from datetime import datetime

from ib_insync import IB, MarketOrder, Stock

from executor.ibgateway_health import desupport_watch, gateway_human_action, report_ib_warning
from executor.retry import retry

logger = logging.getLogger(__name__)

ACCOUNT_SUMMARY_TIMEOUT_SECONDS = 30.0
"""Bounded wait for the one-shot ``reqAccountSummary`` handshake.

IB answers a healthy request in ~250 ms, so 30 s is two orders of
magnitude of headroom — long enough that a merely slow gateway is never
mistaken for a stalled one, short enough that all
``ACCOUNT_SUMMARY_ATTEMPTS`` attempts plus backoff finish well inside the
morning planner's 600 s SSM ``executionTimeout``."""

ACCOUNT_SUMMARY_ATTEMPTS = 3
"""Attempts before the stall is raised as a hard failure.

Each retry reconnects first, which is what actually clears the condition:
the stalled subscription is registered against this clientId on the
gateway, so a fresh request on the same socket inherits the stall."""


GATEWAY_READY_POLL_SECONDS = 5.0
"""Seconds between two readiness probes while waiting for a cold gateway."""

GATEWAY_CONNECT_TIMEOUT_SECONDS = 20.0
"""One API handshake attempt. Same value the plain connect path uses."""

IB_ERROR_PAPER_DISCLAIMER = 10141
"""IB's "Paper trading disclaimer must first be accepted for API connection".

IBC clicks the disclaimer away as part of a paper login, so seeing this code
means the gateway is up and its login is still in progress. Measured on the
2026-10-09 cold start: the API port opened about 71 s after StartInstances
and this error arrived 0.5 s after the first accepted connect."""


class GatewayNotReadyError(RuntimeError):
    """IB Gateway did not become READY inside the wait budget.

    Ready means two things, both required: the API port accepts a TCP
    connect, and an API session completes its handshake on a gateway that
    has logged in (past the paper-trading disclaimer, managing an account).
    A listening port alone is not ready: on 2026-10-09 the port was open
    while the login was still at the disclaimer.
    """


def gateway_port_listening(host: str, port: int, timeout_s: float = 2.0) -> bool:
    """True when a TCP connect to ``host:port`` is accepted.

    Only a refusal or a timeout reads as "not listening yet". Any other
    socket error (an unresolvable host, say) is a configuration defect and
    propagates.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except (ConnectionRefusedError, TimeoutError):
        return False


def fill_commission_usd(fills: Iterable[object] | None) -> float | None:
    """Σ of the per-execution commission IB reports on ``fills``, or None.

    ``None`` and ``0.0`` are DIFFERENT facts and must not render identically:
    ``None`` means IB attached no ``commissionReport`` to any execution (the
    figure is unknown), ``0.0`` means it reported zero. Collapsing the two is
    how "paper-account commissions are trivial" became "there is no
    transaction-cost line anywhere in the P&L schema"
    (alpha-engine-config-I8188, defect 2) — the caller persists this onto
    ``trades.commission_usd`` and ``pnl_integrity.session_costs`` reports
    ``commission_available`` from whether any row carried a value.

    Sign is normalised to POSITIVE = a cost to the book; IB reports the debit
    as a positive number already, but a negative rebate must not silently
    subtract from the session's cost line.
    """
    if not fills:
        return None
    total = 0.0
    seen = False
    for f in fills:
        report = getattr(f, "commissionReport", None)
        if report is None:
            continue
        value = getattr(report, "commission", None)
        if value in (None, ""):
            continue
        try:
            total += abs(float(value))
        except (TypeError, ValueError):
            continue
        seen = True
    return total if seen else None


_DISCLAIMER_STATE = (
    f"paper-trading disclaimer not accepted yet (IB error {IB_ERROR_PAPER_DISCLAIMER}): "
    "the gateway's login is still completing"
)


def _saw_disclaimer(errors: list[tuple[int, str]]) -> bool:
    return any(code == IB_ERROR_PAPER_DISCLAIMER for code, _msg in errors)


IB_CLIENT_LOGGERS = ("ib_insync.client", "ib_insync.wrapper", "ib_insync.ib")
"""The loggers the IB client library writes its own connect errors to.

Each readiness round on a cold gateway makes the library log, at ERROR, the
very states the wait exists to ride out: ``Peer closed connection. clientId 1
already in use?``, ``API connection failed: TimeoutError()`` and ``Error 10141
... Paper trading disclaimer``. The root flow-doctor handler is attached at
ERROR, so a healthy cold start filed alpha-engine-config-I12349 and I12350
and bumped I12217 (the 2026-10-16 cold-start drill, nous-ergon-ops-I1661)."""

_TRANSIENT_PREFIX = "gateway readiness wait (transient, inside budget): "


class _ReadinessRoundFilter(logging.Filter):
    """Demote the IB client's own ERROR records to WARNING during one round.

    A logger's filters run before its records propagate, so the demoted level
    is what every root handler sees, flow-doctor's included. Only the IB
    client's loggers carry it, and only while a round runs. A wait that runs
    out of budget logs its own ERROR (see ``_connect_when_ready``), so the
    real failure still reaches flow-doctor.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno > logging.WARNING:
            record.levelno = logging.WARNING
            record.levelname = logging.getLevelName(logging.WARNING)
            record.msg = _TRANSIENT_PREFIX + str(record.msg)
        return True


@contextlib.contextmanager
def _ib_client_errors_as_transient() -> Generator[None]:
    """Attach :class:`_ReadinessRoundFilter` to the IB client's loggers for
    the duration of the block, and always detach it."""
    flt = _ReadinessRoundFilter()
    loggers = [logging.getLogger(name) for name in IB_CLIENT_LOGGERS]
    for lg in loggers:
        lg.addFilter(flt)
    try:
        yield
    finally:
        for lg in loggers:
            lg.removeFilter(flt)


class IBKRClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4002,
        client_id: int = 1,
        reconnect_attempts: int = 3,
        ready_timeout_s: float | None = None,
    ) -> None:
        """Connect to IB Gateway.

        ``ready_timeout_s`` (opt-in): first wait up to this many seconds for
        the gateway to be READY (API port open and logged in, see
        :class:`GatewayNotReadyError`), probing every
        :data:`GATEWAY_READY_POLL_SECONDS`. For a job that can land on a box
        that was just cold-started. ``None`` keeps the plain connect with its
        short exponential-backoff retry, for callers that run on a box whose
        gateway is already up.
        """
        self.ib = IB()
        self._host = host
        self._port = port
        self._client_id = client_id
        self._reconnect_attempts = reconnect_attempts
        # Cleared on every (re)connect — ib_insync drops its cached
        # wrapper.acctSummary on disconnect, so a reconnected client must
        # re-issue the request rather than trust a stale prime.
        self._account_summary_primed = False
        logger.info(f"Connecting to IB Gateway at {host}:{port} (clientId={client_id})")
        if ready_timeout_s is None:
            self._connect()
        else:
            self._connect_when_ready(ready_timeout_s)
        logger.info("Connected to IB Gateway")

    def ensure_connected(self) -> None:
        """Check IB Gateway connection; reconnect with exponential backoff if down."""
        if self.ib.isConnected():
            return
        logger.warning("IB Gateway connection lost — attempting reconnect")
        self._connect()

    def _connect(self) -> None:
        """Establish (or re-establish) the IB Gateway connection with
        exponential-backoff retry.

        Both the initial connect (constructor) and every later reconnect route
        through here, so they share identical resilience — the morning planner
        gets the same retry the daemon already had. A timed-out handshake (e.g.
        an IB Gateway ``reqExecutions`` stall mid-connect — the 2026-06-05
        weekday-SF failure) leaves a half-open socket with the clientId still
        registered on the gateway; ``disconnect()`` before each attempt clears
        that stale state so the retry doesn't fail on "clientId already in use".
        Raises loud after all attempts are exhausted — a genuinely-down gateway
        must still surface (no silent degrade).
        """

        @retry(max_attempts=self._reconnect_attempts, retryable=(Exception,), label="ibkr_connect")
        def _attempt() -> None:
            if self.ib.isConnected():
                return
            # idempotent on a fresh/clean IB object; clears half-open state
            # left by a timed-out handshake so the reconnect's clientId is free
            self.ib.disconnect()
            with desupport_watch(self.ib):
                self.ib.connect(self._host, self._port, clientId=self._client_id, timeout=20)
            if not self.ib.isConnected():
                raise RuntimeError("IB Gateway connect returned but isConnected() is False")

        _attempt()
        # A new socket means a new (empty) wrapper cache on the gateway side.
        self._account_summary_primed = False

    def _connect_when_ready(
        self,
        budget_s: float,
        *,
        probe: Callable[[str, int], bool] = gateway_port_listening,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        poll_s: float = GATEWAY_READY_POLL_SECONDS,
    ) -> None:
        """Wait, bounded by ``budget_s``, for a READY gateway, then stay connected.

        Each round probes the API port and, once it listens, tries one API
        session. A refused or timed-out handshake, IB error 10141 (paper
        disclaimer not yet accepted) or a session that manages no account
        means the gateway is still logging in: the session is dropped and the
        round repeats after ``poll_s``. Never sleeps past the budget. When the
        budget runs out, raises :class:`GatewayNotReadyError` naming the last
        state seen. Any other exception is a defect and propagates as itself.

        Logging: inside a round, the IB client's own ERROR records (refused or
        timed-out handshakes, IB error 10141) are demoted to WARNING, because
        they are the expected states of a gateway still starting and the root
        flow-doctor handler files every ERROR. A budget that runs out logs one
        ERROR naming the reason before raising, so a real failure still reaches
        flow-doctor. A defect that propagates is not demoted by the wait either:
        only records written while a round runs are, and only the IB client's.
        """
        start = monotonic()
        errors: list[tuple[int, str]] = []

        def _on_error(_req_id: int, code: int, message: str, *_rest: object) -> None:
            errors.append((code, message))
            report_ib_warning(code, message)

        error_event = getattr(self.ib, "errorEvent", None)
        if error_event is not None:
            error_event.connect(_on_error)
        attempts = 0
        try:
            while True:
                attempts += 1
                errors.clear()
                with _ib_client_errors_as_transient():
                    not_ready = self._readiness_attempt(probe, errors)
                elapsed = monotonic() - start
                if not_ready is None:
                    logger.info(
                        "IB Gateway ready at %s:%s after %.0fs (%d probe(s))",
                        self._host, self._port, elapsed, attempts,
                    )
                    break
                remaining = budget_s - elapsed
                if remaining <= 0:
                    message = (
                        f"gateway_not_ready: IB Gateway at {self._host}:{self._port} was not ready "
                        f"after {elapsed:.0f}s ({attempts} probe(s), budget {budget_s:.0f}s). "
                        f"Last state: {not_ready}. Ready means the API port is open AND the "
                        "gateway has logged in past the paper-trading disclaimer. "
                        + gateway_human_action(
                            "A cold start that never gets there needs the gateway "
                            "(ibgateway.service / IBC) looked at on the box."
                        )
                    )
                    # The rounds' own IB client errors were demoted to WARNING,
                    # so this ERROR is what carries the real failure to the
                    # root flow-doctor handler. Logged, then raised: the caller
                    # still fails loud.
                    logger.error(message)
                    raise GatewayNotReadyError(message)
                logger.info(
                    "IB Gateway not ready yet (%s) — %.0fs of %.0fs budget used, re-probing",
                    not_ready, elapsed, budget_s,
                )
                sleep(min(poll_s, remaining))
        finally:
            if error_event is not None:
                error_event.disconnect(_on_error)
        self._account_summary_primed = False

    def _readiness_attempt(
        self, probe: Callable[[str, int], bool], errors: list[tuple[int, str]]
    ) -> str | None:
        """One readiness round. None when connected to a logged-in gateway,
        else why not (the session, if any, is already dropped)."""
        if not probe(self._host, self._port):
            return f"API port {self._port} not listening yet (gateway still starting)"
        self.ib.disconnect()  # clean slate, so the clientId is free
        try:
            self.ib.connect(
                self._host, self._port, clientId=self._client_id,
                timeout=GATEWAY_CONNECT_TIMEOUT_SECONDS,
            )
        except (ConnectionError, TimeoutError) as exc:
            self.ib.disconnect()
            if _saw_disclaimer(errors):
                return _DISCLAIMER_STATE
            return (
                f"API handshake refused or timed out ({type(exc).__name__}): "
                "the gateway is still logging in"
            )
        if _saw_disclaimer(errors):
            self.ib.disconnect()
            return _DISCLAIMER_STATE
        if not self.ib.isConnected():
            self.ib.disconnect()
            return "connect returned but isConnected() is False"
        if not list(self.ib.managedAccounts() or []):
            self.ib.disconnect()
            return "API session open but it manages no account (gateway not logged in)"
        return None

    # ── Account ───────────────────────────────────────────────────────────────

    def _prime_account_summary(self) -> None:
        """Issue the one-shot ``reqAccountSummary`` under a bounded wait.

        ``ib_insync``'s ``IB.accountSummary()`` lazily issues
        ``reqAccountSummary`` on first use and awaits ``accountSummaryEnd``
        with **no timeout** (``reqAccountSummaryAsync`` is a bare
        ``await future``). When IB Gateway accepts the connection and
        streams positions/portfolio normally but never answers the
        account-summary request, that await blocks forever while the event
        loop keeps dispatching ``updatePortfolio`` callbacks — no error, no
        log line, no progress.

        Live consequence (2026-07-24 and 2026-07-27): the morning planner
        connected, logged "Connected to IB Gateway", and then emitted
        nothing but ``updatePortfolio`` until SSM killed it at the 600 s
        ``executionTimeout``. ``ne-preopen-trading-pipeline`` failed at
        ``MorningPlannerPollTimeout`` both days, so no order book was
        written and the daemon never started — a full lost trading day
        each time, from a call whose healthy latency is ~250 ms.

        This is the same failure class ``_connect`` already guards for the
        2026-06-05 ``reqExecutions`` mid-handshake stall; the guard simply
        did not extend to the first call *after* the handshake. Bounding it
        here converts an indefinite silent hang into a fast, loud,
        retryable failure, and the reconnect between attempts is what
        clears the stalled subscription (it is registered against this
        clientId on the gateway, so retrying on the same socket inherits
        the stall).

        Raises ``RuntimeError`` after ``ACCOUNT_SUMMARY_ATTEMPTS`` — a
        gateway that cannot answer an account-summary request must surface
        loudly. NAV is load-bearing for position sizing and the drawdown
        circuit breaker, so degrading to a stale or assumed NAV would risk
        sizing real orders off a wrong number.
        """
        if self._account_summary_primed:
            return

        for attempt in range(1, ACCOUNT_SUMMARY_ATTEMPTS + 1):
            try:
                self.ib.run(
                    asyncio.wait_for(
                        self.ib.reqAccountSummaryAsync(),
                        ACCOUNT_SUMMARY_TIMEOUT_SECONDS,
                    )
                )
            except TimeoutError:  # asyncio.TimeoutError is this alias on 3.11+
                logger.warning(
                    "[ibkr] reqAccountSummary stalled >%.0fs (attempt %d/%d) — "
                    "gateway accepted the connection but never sent "
                    "accountSummaryEnd; reconnecting to clear the subscription",
                    ACCOUNT_SUMMARY_TIMEOUT_SECONDS,
                    attempt,
                    ACCOUNT_SUMMARY_ATTEMPTS,
                )
                if attempt == ACCOUNT_SUMMARY_ATTEMPTS:
                    raise RuntimeError(
                        f"IB Gateway account summary stalled on all "
                        f"{ACCOUNT_SUMMARY_ATTEMPTS} attempts "
                        f"({ACCOUNT_SUMMARY_TIMEOUT_SECONDS:.0f}s each). The "
                        f"gateway is connected but not answering "
                        f"reqAccountSummary — restart IB Gateway before "
                        f"rerunning."
                    ) from None
                # Drop the socket so the retry gets a clean subscription.
                self.ib.disconnect()
                self._connect()
            else:
                self._account_summary_primed = True
                return

    def get_portfolio_nav(self) -> float:
        """Return current Net Liquidation Value from account summary."""
        self.ensure_connected()
        self._prime_account_summary()
        summary = {s.tag: s for s in self.ib.accountSummary()}
        nav = float(summary["NetLiquidation"].value)
        logger.info(f"Portfolio NAV: ${nav:,.2f}")
        return nav

    def get_account_snapshot(self) -> dict:
        """Return key account summary fields from IB Gateway.

        All values are IB's ground truth — mark-to-market, settled cash,
        accrued interest, etc. Use these as the basis for EOD metrics.
        """
        self.ensure_connected()
        self._prime_account_summary()
        summary = {s.tag: s for s in self.ib.accountSummary()}

        def _float(tag: str) -> float | None:
            return float(summary[tag].value) if tag in summary else None

        return {
            "net_liquidation": _float("NetLiquidation"),
            "total_cash": _float("TotalCashValue"),
            "settled_cash": _float("SettledCash"),
            "accrued_interest": _float("AccruedCash"),
            "gross_position_value": _float("GrossPositionValue"),
            "buying_power": _float("BuyingPower"),
            "unrealized_pnl": _float("UnrealizedPnL"),
            "realized_pnl": _float("RealizedPnL"),
        }

    def get_accrued_dividends_by_symbol(self) -> dict[str, float]:
        """Return per-symbol accrued dividends from IB Gateway.

        Iterates accountValues() and collects entries where tag suggests
        dividend accrual and modelCode carries the symbol. IB Gateway
        formats vary across versions/accounts; paper accounts often
        populate nothing. Returns {} in that case — callers should treat
        missing data as zero dividends, not as failure.

        Emits INFO log with count so we can observe behavior live vs paper.
        """
        self.ensure_connected()
        dividend_tags = {"AccruedDividend", "DividendAccruals"}
        result: dict[str, float] = {}
        for av in self.ib.accountValues():
            if av.tag in dividend_tags and av.modelCode:
                try:
                    val = float(av.value)
                except (TypeError, ValueError):
                    continue
                if val == 0:
                    continue
                # modelCode may be "AAPL" or similar symbol-like key
                result[av.modelCode] = result.get(av.modelCode, 0.0) + val
        logger.info("Accrued dividends by symbol: %d entries", len(result))
        return result

    def get_positions(self) -> dict[str, dict]:
        """
        Return current portfolio positions.

        Returns:
            {ticker: {"shares": int, "market_value": float, "avg_cost": float, "sector": str}}
        """
        self.ensure_connected()
        positions = {}
        for p in self.ib.portfolio():
            ticker = p.contract.symbol
            positions[ticker] = {
                "shares": int(p.position),
                "market_value": float(p.marketValue),
                "avg_cost": float(p.averageCost),
                "unrealized_pnl": float(p.unrealizedPNL),
                "sector": "",  # sector populated from signals.json by caller
            }
        logger.info(f"Open positions: {len(positions)}")
        return positions

    # ── Market data ───────────────────────────────────────────────────────────

    def get_current_price(
        self,
        ticker: str,
        *,
        max_wait: float = 6.0,
        poll_interval: float = 0.5,
    ) -> float | None:
        """
        Fetch last trade price for ticker.
        Returns None if no price available (pre-market, bad contract, etc.).

        Polls the live ``Ticker`` for up to ``max_wait`` seconds rather than
        reading once after a fixed sleep. A single ``sleep(1)`` is fragile:
        right after a gateway / data-farm (re)connect the first delayed
        ticks routinely take several seconds, so a momentary miss returns
        nan — and downstream that silently DROPS the ticker's entire
        optimizer allocation (observed 2026-06-29: a data-farm hiccup nan'd
        every ticker, producing a 0-entry order book; GE's 8% target was
        dropped). Bounded polling absorbs the cold-start/hiccup window
        while still returning None promptly for a genuinely unpriceable
        contract (the wait only runs to the deadline when no tick arrives).
        """
        self.ensure_connected()
        contract = Stock(ticker, "SMART", "USD")
        try:
            self.ib.qualifyContracts(contract)
        except Exception as e:
            logger.warning(f"Could not qualify contract for {ticker}: {e}")
            return None

        def _valid(v: float | None) -> float | None:
            return float(v) if (v is not None and math.isfinite(v) and v > 0) else None

        self.ib.reqMarketDataType(3)  # 3 = delayed (free); avoids Error 10089 on paper accounts
        ticker_data = self.ib.reqMktData(contract, "", False, False)
        price = None
        waited = 0.0
        try:
            while True:
                self.ib.sleep(poll_interval)
                waited += poll_interval
                price = _valid(ticker_data.last) or _valid(ticker_data.close)
                if price is not None or waited >= max_wait:
                    break
        finally:
            # Release the subscription so a 25-ticker planner sweep doesn't
            # accumulate streaming lines toward IB's market-data line cap.
            try:
                self.ib.cancelMktData(contract)
            except Exception as e:
                # (a) market-data unsubscribe failed for this contract.
                # (c) not recorded elsewhere — deliberate carve-out
                # (alpha-engine-config-I10031): connection teardown must
                # never block the caller; worst case is one extra
                # streaming line until IB's own idle timeout.
                logger.debug("cancelMktData failed for %s (non-fatal): %s", contract, e)

        if price is None:
            logger.warning(
                f"No valid price for {ticker} after {waited:.1f}s (last={ticker_data.last} close={ticker_data.close})"
            )
            return None

        return float(price)

    # ── Orders ────────────────────────────────────────────────────────────────

    def place_market_order(self, ticker: str, action: str, shares: int, timeout_seconds: float = 30.0) -> dict:
        """
        Place a market order and wait for fill confirmation.

        Args:
            ticker: stock symbol
            action: "BUY" | "SELL"
            shares: number of shares
            timeout_seconds: max seconds to wait for fill (default 30)

        Returns:
            {"ib_order_id": int, "status": str, "fill_price": float|None,
             "filled_shares": int|None, "fill_time": str|None}
            status values: "Filled", "PartialFill", "Rejected", "Timeout", or IB status
        """
        self.ensure_connected()
        contract = Stock(ticker, "SMART", "USD")
        try:
            self.ib.qualifyContracts(contract)
        except Exception as e:
            logger.error(f"Could not qualify contract for {ticker}: {e}")
            return {
                "ib_order_id": None,
                "status": "Rejected",
                "fill_price": None,
                "filled_shares": None,
                "fill_time": None,
            }

        order = MarketOrder(action, shares)
        # Set routing/lifecycle fields explicitly so the IB paper-account
        # order preset (which forces TIF=DAY via Error 10349) has nothing
        # to "override" — IB reads values as provided on the wire and
        # stops auto-cancelling orders whose preset-adjusted values
        # conflict with the market-order defaults. Observed 2026-04-13:
        # HSY SELL cancelled with Error 10349 on bare MarketOrder; setting
        # these fields matches ib_insync defaults and avoids the preset
        # reinterpretation path.
        order.tif = "DAY"
        order.outsideRth = False
        order.transmit = True
        trade = self.ib.placeOrder(contract, order)

        # Poll for fill confirmation
        terminal_states = {"Filled", "Cancelled", "Inactive", "ApiCancelled"}
        # PreSubmitted = IBKR accepted the order but is holding it (pre-open,
        # outside-RTH with outsideRth=False, regulatory hold). Orders in this
        # state WILL fill when the hold releases (e.g. market open), so the
        # retry layer must not re-place; treat as "Working".
        working_states = {"PendingSubmit", "PreSubmitted", "Submitted"}
        elapsed = 0.0
        poll_interval = 0.5
        while elapsed < timeout_seconds:
            self.ib.sleep(poll_interval)
            elapsed += poll_interval
            status = trade.orderStatus.status
            if status in terminal_states:
                break

        status = trade.orderStatus.status
        fill_price = None
        filled_shares = None
        fill_time = None

        commission_usd = None
        if trade.fills:
            total_qty = sum(f.execution.shares for f in trade.fills)
            total_cost = sum(f.execution.shares * f.execution.price for f in trade.fills)
            fill_price = round(total_cost / total_qty, 4) if total_qty > 0 else None
            filled_shares = int(total_qty)
            fill_time = trade.fills[-1].execution.time.isoformat() if trade.fills[-1].execution.time else None
            commission_usd = fill_commission_usd(trade.fills)

        # Normalize status
        if status == "Filled":
            result_status = "Filled"
        elif status in ("Cancelled", "Inactive", "ApiCancelled"):
            result_status = "Rejected"
        elif filled_shares and filled_shares < shares:
            result_status = "PartialFill"
        elif status in working_states:
            result_status = "Working"
        elif status not in terminal_states:
            result_status = "Timeout"
        else:
            result_status = status

        logger.info(
            f"Order {result_status}: {action} {shares} {ticker} "
            f"| orderId={trade.order.orderId} ibStatus={status} "
            f"fill_price={fill_price} filled_shares={filled_shares}"
        )
        return {
            "ib_order_id": trade.order.orderId,
            "status": result_status,
            "fill_price": fill_price,
            "filled_shares": filled_shares,
            "fill_time": fill_time,
            "commission_usd": commission_usd,
        }

    # ── Historical data ───────────────────────────────────────────────────────

    def get_historical_bar(self, ticker: str, date: str) -> dict | None:
        """
        Fetch a single daily OHLCV bar for ticker on date (YYYY-MM-DD).

        Used by the backtester's price_loader as a fallback when prices.json
        is missing from S3 and yfinance returns no data for a ticker.

        Returns:
            {"open": float, "close": float, "high": float, "low": float}
            or None if no data available.

        Note: IBKR rate-limits historical data requests (~50 req/10s on paper).
        The backtester only calls this for tickers yfinance missed, so volume
        should be low in practice.
        """
        contract = Stock(ticker, "SMART", "USD")
        try:
            self.ib.qualifyContracts(contract)
        except Exception as e:
            logger.warning(f"Could not qualify contract for {ticker}: {e}")
            return None

        # reqHistoricalData endDateTime format: "YYYYMMDD HH:MM:SS"
        end_dt = datetime.strptime(date, "%Y-%m-%d").strftime("%Y%m%d 23:59:59")
        try:
            bars = self.ib.reqHistoricalData(
                contract,
                endDateTime=end_dt,
                durationStr="1 D",
                barSizeSetting="1 day",
                whatToShow="TRADES",
                useRTH=True,
                formatDate=1,
            )
        except Exception as e:
            logger.warning(f"reqHistoricalData failed for {ticker} on {date}: {e}")
            return None

        if not bars:
            logger.debug(f"No historical bar for {ticker} on {date} (weekend/holiday?)")
            return None

        bar = bars[-1]
        return {
            "open": float(bar.open),
            "close": float(bar.close),
            "high": float(bar.high),
            "low": float(bar.low),
        }

    # ── Peak NAV ──────────────────────────────────────────────────────────────

    def get_peak_nav(self, db_conn: sqlite3.Connection | None) -> float:
        """
        Return the highest portfolio NAV recorded in trades.db.
        Used for drawdown circuit breaker.
        Falls back to current NAV if no history (or no database).
        """
        if db_conn is None:
            return self.get_portfolio_nav()
        row = db_conn.execute("SELECT MAX(portfolio_nav_at_order) FROM trades").fetchone()
        if row and row[0]:
            return float(row[0])
        return self.get_portfolio_nav()

    def cancel_all_orders(self) -> None:
        """Cancel all open orders for this account."""
        self.ensure_connected()
        self.ib.reqGlobalCancel()
        self.ib.sleep(2)  # Allow cancellations to propagate
        logger.info("Global cancel sent — all open orders cancelled")

    def cancel_order(self, ib_order_id: int) -> bool:
        """Cancel a single open order by its IB orderId. Best-effort.

        Returns True if we found the trade and issued cancelOrder, False if
        the orderId was not among openTrades. Safe to call on already-terminal
        orders (IBKR simply ignores unknown/done IDs).
        """
        if ib_order_id is None:
            return False
        self.ensure_connected()
        for trade in self.ib.openTrades():
            if trade.order.orderId == ib_order_id:
                self.ib.cancelOrder(trade.order)
                logger.info("Cancel requested for orderId=%s", ib_order_id)
                return True
        logger.debug("cancel_order: orderId=%s not in openTrades", ib_order_id)
        return False

    def get_open_orders(self) -> list:
        """Return list of open orders."""
        self.ensure_connected()
        return self.ib.openOrders()

    def get_open_sell_shares(self, ticker: str) -> int:
        """Return total un-filled SELL shares currently working at IB for ticker.

        Used by the short-sell guardrail so a new SELL can be capped against
        already-in-flight sells in addition to current position. Scans
        ``openTrades()`` for SELL orders matching ticker and sums
        ``totalQuantity - filled``.
        """
        self.ensure_connected()
        pending = 0
        for trade in self.ib.openTrades():
            if trade.contract.symbol != ticker:
                continue
            if trade.order.action != "SELL":
                continue
            remaining = int(trade.order.totalQuantity) - int(trade.orderStatus.filled or 0)
            if remaining > 0:
                pending += remaining
        return pending

    def get_open_buy_shares(self, ticker: str) -> int:
        """Return total un-filled BUY shares currently working at IB for ticker.

        Symmetric to ``get_open_sell_shares``. Used by the pre-BUY duplicate
        guard (config#2328) so a crash-restarted daemon won't re-place an ENTER
        whose original order is still working at the broker. Scans
        ``openTrades()`` for BUY orders matching ticker and sums
        ``totalQuantity - filled``.
        """
        self.ensure_connected()
        pending = 0
        for trade in self.ib.openTrades():
            if trade.contract.symbol != ticker:
                continue
            if trade.order.action != "BUY":
                continue
            remaining = int(trade.order.totalQuantity) - int(trade.orderStatus.filled or 0)
            if remaining > 0:
                pending += remaining
        return pending

    def disconnect(self) -> None:
        self.ib.disconnect()
        logger.info("Disconnected from IB Gateway")


class SimulatedIBKRClient:
    """Drop-in replacement for IBKRClient used in backtesting.
    Reads prices from a pre-loaded dict; never connects to IB Gateway.

    Tracks cash separately from positions so get_portfolio_nav() returns
    correct mark-to-market NAV (cash + position values at current prices).
    """

    def __init__(self, prices: dict[str, float], nav: float = 1_000_000.0) -> None:
        self._prices = prices  # {ticker: price} — swapped per date by backtester
        self._cash = nav
        self._positions: dict = {}
        self._simulation_date: str | None = None  # set by backtester before each iteration
        self._peak_nav: float = nav

    def get_portfolio_nav(self) -> float:
        mtm = sum(
            pos["shares"] * self._prices.get(ticker, pos.get("avg_cost", 0)) for ticker, pos in self._positions.items()
        )
        nav = self._cash + mtm
        self._peak_nav = max(self._peak_nav, nav)
        return nav

    def get_positions(self) -> dict:
        enriched = {}
        for ticker, pos in self._positions.items():
            price = self._prices.get(ticker, pos.get("avg_cost", 0))
            enriched[ticker] = {
                **pos,
                "market_value": pos["shares"] * price,
            }
        return enriched

    def get_peak_nav(self, conn: object) -> float:
        return self._peak_nav

    def get_current_price(self, ticker: str) -> float | None:
        return self._prices.get(ticker)

    def place_market_order(self, ticker: str, action: str, shares: int) -> dict:
        price = self._prices.get(ticker, 0)
        if action == "BUY":
            self._positions[ticker] = {
                "shares": shares,
                "avg_cost": price,
                "entry_date": self._simulation_date,
            }
            self._cash -= shares * price
        elif action == "SELL":
            held = self._positions.get(ticker)
            if held:
                held_shares = held["shares"]
                if shares >= held_shares:
                    self._positions.pop(ticker, None)
                else:
                    held["shares"] = held_shares - shares
            self._cash += shares * price
        return {
            "ib_order_id": None,
            "status": "Filled",
            "fill_price": price,
            "filled_shares": shares,
            "fill_time": None,
            # Simulated fills have no broker commission report. None (not 0.0)
            # is the honest value: the simulator does not know what the
            # commission would have been, and a simulated run must not
            # manufacture a $0.00 cost line (alpha-engine-config-I8188).
            "commission_usd": None,
        }

    def get_historical_bar(self, ticker: str, date: str) -> dict | None:
        price = self._prices.get(ticker)
        if price is None:
            return None
        return {"open": price, "close": price, "high": price, "low": price}

    def ensure_connected(self) -> None:
        """No-op — simulated client is always connected."""
        pass

    def disconnect(self) -> None:
        pass

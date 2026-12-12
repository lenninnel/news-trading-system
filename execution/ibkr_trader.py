"""
Interactive Brokers execution layer via ib_insync.

IBKRTrader places orders through IB Gateway / TWS and exposes the same
public interface as AlpacaTrader / PaperTrader so all three are
interchangeable behind broker_factory.

Environment variables
---------------------
IBKR_HOST         IB Gateway hostname (default "127.0.0.1")
IBKR_PORT         IB Gateway port (default auto: 4002 paper / 4001 live)
IBKR_CLIENT_ID    TWS API client ID (default 1)
IBKR_PAPER        "true" (default) or "false" for live trading
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import sys
import threading
import time
from typing import Any, Callable

import nest_asyncio
import pandas as pd

from emergency_stop import KillSwitch
from execution import exit_orders
from storage.database import Database

# ib_insync's sync API (IB.connect, IB.placeOrder, ib.sleep) internally calls
# util.run() which grabs the running event loop. When IBKRTrader is instantiated
# inside asyncio.run(run_batch(...)) — as happens in every scheduled session —
# there is already a running loop and the connect fails with
# "This event loop is already running". nest_asyncio patches asyncio to allow
# the nested use; it's a no-op when no loop is running (daemon startup path).
# Applied at module level so reconnect() also works inside async contexts.
nest_asyncio.apply()

log = logging.getLogger(__name__)

# Tickers that cannot be traded on IBKR via this integration.
UNSUPPORTED_IBKR: set[str] = set()


def _is_us_symbol(ticker: str) -> bool:
    """True if *ticker* is a US-listed symbol tradable via SMART/USD.

    Exchange-suffixed tickers contain a "." (VNA.DE, SAP.XETRA, COFA.PA).
    US class shares are stored dash-style in this system (BRK-B, never
    BRK.B — the Wikipedia scrape replaces "." with "-"), so a "." is a
    reliable non-US indicator.
    """
    return "." not in ticker

# Order outcome polling — wait this long for placeOrder to reach a terminal
# orderStatus before we give up and cancel. Tuned to cover normal Gateway
# round-trip plus a few seconds of slack for slow paper sessions.
ORDER_FILL_TIMEOUT = 30.0
ORDER_POLL_INTERVAL = 0.5

# Stop-loss / take-profit SELLs use an extended wait. IBKR fill confirmation
# for closing orders can lag 30-60s in volatile markets; cancelling at 30s
# and retrying cost $471 of slippage on VRT (2026-05-15) when the original
# would have filled at $364.30 but the retry hit $358.30. Strategy: fast-poll
# until STOP_EXTENDED_TIMEOUT, then slow-poll at STOP_SLOW_POLL_INTERVAL up to
# STOP_MAX_WAIT total. If still not filled, return ("stuck", …) so the caller
# alerts the user instead of auto-cancelling.
STOP_EXTENDED_TIMEOUT = 120.0
STOP_MAX_WAIT = 300.0
STOP_SLOW_POLL_INTERVAL = 10.0

# After a BUY-timeout cancelOrder the order sits in PendingCancel for a
# moment; fills can still land in that window (TXRH 2026-08-10: 100/132
# filled at 13:45:34, cancel requested 13:46:03, Cancelled 13:46:03.4).
# Wait this long for the cancel to settle before reading the final
# filled quantity so the recorded partial is the broker's final number.
CANCEL_SETTLE_WAIT = 5.0

# Resting exit orders (B5): how long to wait for IBKR to acknowledge a new
# stop / take-profit pair, and for a cancel to be confirmed.
EXIT_ORDER_ACK_WAIT = 5.0
EXIT_ORDER_CANCEL_WAIT = 5.0
EXIT_ORDER_POLL = 0.25

_TERMINAL_FILLED = {"Filled"}
_TERMINAL_CANCELLED = {"Cancelled", "Inactive", "ApiCancelled"}
_TERMINAL = _TERMINAL_FILLED | _TERMINAL_CANCELLED


def _is_pytest_running() -> bool:
    return "pytest" in sys.modules or "_pytest" in sys.modules


class _FillShim:
    """Just enough of an ib_insync Trade for ``_record_fill`` (commission
    and order id) when all we have is a single Fill of a resting order."""

    def __init__(self, fill: Any, order_id: Any) -> None:
        self.fills = [fill]
        self.order = type("_Order", (), {"orderId": order_id})()


class IBKRTrader:
    """
    Live / paper broker execution via Interactive Brokers (ib_insync).

    Keeps a persistent connection to IB Gateway. If the gateway is
    unreachable, raises ConnectionError immediately so the caller
    can fall back.

    Args:
        db:  Optional Database instance (used to sync positions locally).
        ib:  Optional pre-built ``ib_insync.IB`` instance (for testing).
    """

    def __init__(
        self,
        db: Database | None = None,
        ib: "IB | None" = None,
        client_id: int | None = None,
        sticky_client_id: bool = False,
    ) -> None:
        self._db = db or Database()

        paper = os.environ.get("IBKR_PAPER", "true").lower() in ("true", "1", "yes")
        host = os.environ.get("IBKR_HOST", "127.0.0.1")
        default_port = 4002 if paper else 4001
        port = int(os.environ.get("IBKR_PORT", str(default_port)))
        if client_id is None:
            client_id = int(os.environ.get("IBKR_CLIENT_ID", "1"))

        self._paper = paper
        self._host = host
        self._port = port
        self._client_id = client_id
        # B5: the connection that owns the resting exit orders must come
        # back under the SAME clientId after every reconnect — IBKR lets
        # only the placing client modify or cancel an order.  A sticky
        # trader always tries its original id first instead of the last
        # one that happened to work.
        self._preferred_client_id = client_id
        self._sticky_client_id = bool(sticky_client_id)
        # Serialises the exit-order calls of different threads
        # (PositionManager cycle vs. a session asking for a cancel before
        # its SELL): two overlapping reqAllOpenOrders on one connection
        # would overwrite each other's pending answer.
        self._exit_lock = threading.RLock()

        # Dedicated event-loop thread for all IBKR I/O. ib_insync's sync
        # API (placeOrder, qualifyContracts, ib.sleep) calls util.run()
        # which uses the *calling thread's* asyncio loop. When PositionManager
        # (a background thread) invoked placeOrder against an IB() built
        # on the main thread, the call hung forever because that thread's
        # loop knew nothing about the IB socket reader (verified
        # 2026-05-11: XOM SELL stalled inside _evaluate_position the
        # moment a position breached its stop). Pinning all IBKR I/O to
        # a single always-running loop on a dedicated thread eliminates
        # the race; cross-thread callers (PM, scheduler) dispatch via
        # asyncio.run_coroutine_threadsafe through _run_in_ib_loop with
        # a 60s timeout so a stuck broker call surfaces as a TimeoutError
        # instead of freezing the monitor.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._loop_thread_ident: int | None = None

        if ib is not None:
            self._ib = ib
            # In test mode, Stock/MarketOrder are not needed (tests mock placeOrder)
            self._Stock = None
            self._MarketOrder = None
            return

        if _is_pytest_running():
            raise RuntimeError(
                "IBKRTrader refuses to connect to real IB Gateway during "
                "pytest — pass a mock ib= argument instead"
            )

        from ib_insync import MarketOrder, Stock

        self._Stock = Stock
        self._MarketOrder = MarketOrder

        # Start the dedicated I/O loop thread before constructing IB().
        self._start_loop_thread()

        mode_label = "PAPER" if paper else "LIVE"
        # Dispatch timeout = (10s connect × 3) + (5s wait × 2) + slack = ~50s.
        try:
            self._run_in_ib_loop(self._build_and_connect_ib, timeout=60.0)
        except TimeoutError as exc:
            raise ConnectionError(
                f"Cannot connect to IB Gateway at {host}:{port} — "
                f"timed out after 60s across clientId retries: {exc}"
            ) from exc
        except Exception as exc:
            raise ConnectionError(
                f"Cannot connect to IB Gateway at {host}:{port} — "
                f"is TWS / IB Gateway running? Error: {exc}"
            ) from exc

        log.info("Connected to IB Gateway (%s)", mode_label)

    # ------------------------------------------------------------------
    # Event-loop thread (IBKR I/O isolation)
    # ------------------------------------------------------------------

    def _start_loop_thread(self) -> None:
        """Spawn a daemon thread that runs an asyncio loop forever.

        The loop owned by this thread is the *only* loop that ever
        sees the IB() socket. All public methods that touch
        ``self._ib`` dispatch onto this thread via :meth:`_run_in_ib_loop`.
        """
        ready = threading.Event()
        startup_err: list[BaseException] = []

        def _loop_main() -> None:
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                self._loop_thread_ident = threading.get_ident()
                ready.set()
                loop.run_forever()
            except BaseException as exc:  # pragma: no cover — daemon thread
                startup_err.append(exc)
                ready.set()

        self._loop_thread = threading.Thread(
            target=_loop_main,
            name=f"IBKRTrader-loop-cid{self._client_id}",
            daemon=True,
        )
        self._loop_thread.start()
        if not ready.wait(timeout=10):
            raise ConnectionError(
                "IBKRTrader event-loop thread failed to start within 10s"
            )
        if startup_err:
            raise ConnectionError(
                f"IBKRTrader loop thread crashed during startup: {startup_err[0]}"
            )

    def _build_and_connect_ib(self) -> None:
        """Construct IB() and connect with clientId retry — on the loop thread.

        Mirrors :meth:`reconnect`'s 3-attempt incrementing-clientId pattern.
        Necessary because IB Gateway holds a clientId briefly after the
        previous day's session disconnects — the first US_PRE of every
        morning hits "Peer closed connection" / "Socket disconnect" on
        clientId=1 (observed 4 days in a row, May 6–11 2026). Retrying
        on the same id never recovers; bumping to id+1 connects cleanly.
        """
        from ib_insync import IB
        mode_label = "PAPER" if self._paper else "LIVE"
        base_id = self._client_id
        MAX_ATTEMPTS = 3
        last_exc: Exception | None = None
        for attempt in range(MAX_ATTEMPTS):
            client_id_try = base_id + attempt
            self._ib = IB()
            try:
                log.info(
                    "Connecting to IB Gateway (%s) at %s:%d "
                    "(clientId=%d, attempt %d/%d) ...",
                    mode_label, self._host, self._port,
                    client_id_try, attempt + 1, MAX_ATTEMPTS,
                )
                self._ib.connect(
                    self._host, self._port,
                    clientId=client_id_try, timeout=10,
                )
                # Remember the id that worked so disconnect() logs it and
                # a subsequent reconnect starts from a known-good base.
                self._client_id = client_id_try
                return
            except Exception as exc:
                last_exc = exc
                # Best-effort teardown of the failed client before next try.
                try:
                    self._ib.disconnect()
                except Exception:
                    pass
                if attempt < MAX_ATTEMPTS - 1:
                    log.warning(
                        "Initial connect failed on clientId=%d (%s) — "
                        "waiting 5s and retrying with clientId=%d",
                        client_id_try, str(exc)[:120], client_id_try + 1,
                    )
                    time.sleep(5)
        # All attempts exhausted — re-raise the last error so __init__
        # turns it into the existing ConnectionError contract.
        raise last_exc if last_exc is not None else ConnectionError(
            f"IBKR connect failed after {MAX_ATTEMPTS} clientId attempts "
            f"(base={base_id})"
        )

    def _run_in_ib_loop(
        self,
        func: Callable[..., Any],
        *args: Any,
        timeout: float = 60.0,
        **kwargs: Any,
    ) -> Any:
        """Execute ``func`` on the IB event-loop thread.

        Same-thread callers run ``func`` directly. Cross-thread callers
        submit a coroutine wrapper via ``asyncio.run_coroutine_threadsafe``
        and block on the future for up to ``timeout`` seconds. On timeout
        the future is cancelled and a TimeoutError is raised so the
        caller can log loudly and alert — the alternative (no timeout)
        is the indefinite hang that wedged PositionManager for four
        days in May 2026.
        """
        # Test mode: a mock IB was injected, no loop thread exists.
        if self._loop is None:
            return func(*args, **kwargs)
        # Same-thread call: avoid the dispatch overhead.
        if threading.get_ident() == self._loop_thread_ident:
            return func(*args, **kwargs)

        async def _wrap() -> Any:
            return func(*args, **kwargs)

        future = asyncio.run_coroutine_threadsafe(_wrap(), self._loop)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            log.error(
                "IBKR call timed out after %.1fs in cross-thread dispatch "
                "(func=%s)",
                timeout, getattr(func, "__name__", repr(func)),
            )
            future.cancel()
            raise TimeoutError(
                f"IBKR call did not return within {timeout}s "
                f"(func={getattr(func, '__name__', repr(func))})"
            ) from exc

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def is_connected(self) -> bool:
        """Check if IBKR connection is alive."""
        if self._ib is None:
            return False
        def _impl() -> bool:
            try:
                return self._ib.isConnected()
            except Exception:
                return False
        try:
            return self._run_in_ib_loop(_impl, timeout=5.0)
        except TimeoutError:
            return False

    def _new_ib_client(self):
        """Build a fresh ib_insync.IB() instance.

        Extracted so the fresh-client path has a single seam that
        tests can monkey-patch.
        """
        from ib_insync import IB
        return IB()

    def reconnect(self) -> bool:
        """Create a fresh ib_async client and connect to IB Gateway.

        After ``disconnect()`` the underlying ib_async client is in a
        destroyed state that cannot be revived — calling ``connect()``
        on it silently fails with "Socket disconnect". We therefore
        discard the old client and build a new ``IB()`` instance on
        every reconnect.

        clientId retry: IB Gateway holds a clientId briefly after the
        socket drops. A fresh connect with the same id can fail with
        Error 326 "client id is already in use". We try up to 3 ids
        (self._client_id, +1, +2) with a 10s wait between 326 failures.
        The successfully-connected id is stored back on ``self._client_id``.

        Runs on the dedicated IB loop thread so the new IB() instance
        is bound to the same loop that owns the rest of the I/O.
        """
        def _impl() -> bool:
            mode_label = "PAPER" if self._paper else "LIVE"
            # Tear down any existing client so its socket / event loop
            # state is released before we replace it.
            try:
                if self._ib is not None:
                    self._ib.disconnect()
            except Exception:
                pass

            base_id = (
                self._preferred_client_id if self._sticky_client_id
                else self._client_id
            )
            MAX_ATTEMPTS = 3
            for attempt in range(MAX_ATTEMPTS):
                client_id_try = base_id + attempt
                try:
                    self._ib = self._new_ib_client()
                except Exception as exc:
                    log.error("Could not create fresh IB client: %s", exc)
                    return False
                try:
                    log.info(
                        "Reconnecting to IB Gateway (%s) at %s:%d "
                        "(clientId=%d, attempt %d/%d) ...",
                        mode_label, self._host, self._port,
                        client_id_try, attempt + 1, MAX_ATTEMPTS,
                    )
                    self._ib.connect(
                        self._host, self._port,
                        clientId=client_id_try, timeout=10,
                    )
                    log.info(
                        "Reconnected to IB Gateway (%s) using clientId=%d",
                        mode_label, client_id_try,
                    )
                    self._client_id = client_id_try
                    return True
                except Exception as exc:
                    err_str = str(exc)
                    is_326 = (
                        "326" in err_str
                        or "already in use" in err_str.lower()
                    )
                    try:
                        self._ib.disconnect()
                    except Exception:
                        pass
                    if not is_326:
                        log.error("IBKR reconnect failed (non-326): %s", exc)
                        return False
                    log.warning(
                        "clientId %d already in use (Error 326) — "
                        "waiting 10s before retry",
                        client_id_try,
                    )
                    if attempt < MAX_ATTEMPTS - 1:
                        time.sleep(10)
            log.error(
                "IBKR reconnect failed after %d clientId attempts (base=%d)",
                MAX_ATTEMPTS, base_id,
            )
            return False

        # reconnect itself can take up to 3 × (10s connect + 10s wait) = 60s.
        try:
            return self._run_in_ib_loop(_impl, timeout=90.0)
        except TimeoutError as exc:
            log.error("reconnect() dispatch timed out: %s", exc)
            return False

    def disconnect(self) -> None:
        """Cleanly sever the ib_async connection if one exists.

        Called at the end of each trading session so the next session
        starts with a fresh socket instead of inheriting a stale one.

        Sets ``self._ib = None`` so ``ensure_connected()`` knows to
        build a fresh ``IB()`` instance on the next call. Reusing the
        same client object after disconnect leaves it in a destroyed
        state that silently fails on subsequent connect attempts.

        Sleeps 5s before returning to give IB Gateway time to release
        the clientId server-side. Without this pause, the next
        ``reconnect()`` routinely hits Error 326 "client id already in
        use" on the first attempt.
        """
        def _impl() -> None:
            try:
                if self._ib is not None:
                    self._ib.disconnect()
                    log.info(
                        "IBKR disconnected cleanly (clientId=%d)",
                        self._client_id,
                    )
            except Exception:
                pass
            self._ib = None
        try:
            self._run_in_ib_loop(_impl, timeout=15.0)
        except TimeoutError as exc:
            log.warning("disconnect() dispatch timed out: %s", exc)
            self._ib = None
        time.sleep(5)

    def ensure_connected(self) -> bool:
        """Ensure a live connection — build a fresh client if needed.

        If ``self._ib`` is None (after ``disconnect()``) or the
        existing client is in an unhealthy state, a new ``IB()`` is
        created before connecting. Never tries to revive a dead
        client.
        """
        if self._ib is None:
            log.info("IBKR client is None — creating fresh instance")
            return self.reconnect()
        if self.is_connected():
            return True
        log.warning("IBKR connection lost — attempting reconnect")
        return self.reconnect()

    # ------------------------------------------------------------------
    # Public API  (mirrors AlpacaTrader / PaperTrader)
    # ------------------------------------------------------------------

    def track_trade(
        self,
        ticker: str,
        action: str,
        shares: int,
        price: float,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        strategy: str | None = None,
        intended_price: float | None = None,
        **kwargs: Any,
    ) -> dict:
        """Submit a market order to IBKR, wait for fill, sync locally."""
        ticker = ticker.upper()
        action = action.upper()

        # --stop-trading blocks new ENTRIES only (emergency_stop.py:9).
        # Exits always pass: blocking them turns bounded risk into
        # unbounded risk exactly when the switch is pulled — a position
        # reaches its stop and cannot be sold. --stop-all + SIGTERM is
        # the halt-everything path. Guard sits after action.upper() so a
        # lowercase "buy" cannot slip past it, and before the
        # _is_us_symbol check — same flow position as PaperTrader.
        if action == "BUY":
            KillSwitch.assert_trading_allowed()

        if not _is_us_symbol(ticker):
            log.warning("skipping non-US symbol %s — no US order path", ticker)
            return {
                "trade_id": None, "ticker": ticker, "action": action,
                "shares": shares, "price": price,
                "stop_loss": stop_loss, "take_profit": take_profit,
                "pnl": 0.0, "total_value": 0.0,
                "skipped": True,
                "skip_reason": f"{ticker} is not a US symbol — no US order path",
                "status": "skipped_non_us",
            }

        if ticker in UNSUPPORTED_IBKR:
            log.info("Skipping execution for %s — not supported on IBKR", ticker)
            return {
                "trade_id": None, "ticker": ticker, "action": action,
                "shares": shares, "price": price,
                "stop_loss": stop_loss, "take_profit": take_profit,
                "pnl": 0.0, "total_value": 0.0,
                "skipped": True, "skip_reason": f"{ticker} not supported on IBKR",
            }

        if action not in ("BUY", "SELL"):
            raise ValueError(f"action must be BUY or SELL, got '{action}'")
        if shares < 1:
            raise ValueError(f"shares must be >= 1, got {shares}")

        # SELL = stop/TP/exit, which IBKR can take 30-60s to confirm.
        # We give it STOP_MAX_WAIT before declaring it stuck; we never
        # auto-cancel a stuck SELL because doing so causes us to retry
        # against a worse price (VRT, 2026-05-15: $471 of slippage).
        # BUY = fresh entry; cancel + skip after 30s is fine, the next
        # session can re-evaluate.
        is_sell = action == "SELL"
        if is_sell:
            wait_kwargs = {
                "timeout": STOP_MAX_WAIT,
                "slow_poll_after": STOP_EXTENDED_TIMEOUT,
            }
            dispatch_timeout = STOP_MAX_WAIT + 20.0
        else:
            wait_kwargs = {}
            dispatch_timeout = ORDER_FILL_TIMEOUT + 20.0

        ctx = {
            "ticker": ticker, "action": action, "requested_shares": shares,
            "price": price, "stop_loss": stop_loss, "take_profit": take_profit,
            "strategy": strategy,
            "intended_price": intended_price if intended_price is not None else price,
        }

        def _impl() -> dict:
            return self._place_and_settle(ctx, wait_kwargs)

        return self._run_in_ib_loop(_impl, timeout=dispatch_timeout)

    def get_account(self) -> dict:
        """Return account summary: cash, portfolio_value, buying_power, plus
        (2026-09-23) prev_day_equity (IBKR PreviousDayEquityWithLoanValue —
        the previous-close reference for daily P&L) and
        gross_position_value.  Missing tags come back as 0.0 / None."""
        _TAGS = (
            "TotalCashValue", "NetLiquidation", "BuyingPower",
            "PreviousDayEquityWithLoanValue", "GrossPositionValue",
        )

        def _impl() -> dict:
            summary = self._ib.accountSummary()
            values: dict[str, float] = {}
            for item in summary:
                if item.tag in _TAGS:
                    try:
                        values[item.tag] = float(item.value)
                    except (TypeError, ValueError):
                        continue
            return {
                "cash": values.get("TotalCashValue", 0.0),
                "portfolio_value": values.get("NetLiquidation", 0.0),
                "buying_power": values.get("BuyingPower", 0.0),
                "prev_day_equity": values.get("PreviousDayEquityWithLoanValue"),
                "gross_position_value": values.get("GrossPositionValue"),
            }
        return self._run_in_ib_loop(_impl, timeout=15.0)

    def get_positions(self) -> list[dict]:
        """Return open *equity* positions from IBKR.

        FX cash positions (secType="CASH", e.g. EUR/USD/GBP balances after
        a currency conversion) and other non-stock contract types are
        filtered out: they share the namespace with the equity ticker
        column in portfolio_positions and confuse the PositionManager,
        which would try to evaluate stop-losses against yfinance prices
        for the symbol — e.g. a `pos.contract.symbol == "EUR"` from an
        FX balance hits yfinance's delisted "EUR" ETF and spams skip
        warnings every 60s. Only secType="STK" enters the local table.
        """
        def _impl() -> list[dict]:
            positions = self._ib.positions()
            result = []
            for pos in positions:
                sec_type = getattr(pos.contract, "secType", "STK")
                if sec_type != "STK":
                    log.debug(
                        "Skipping non-stock position: %s (secType=%s)",
                        pos.contract.symbol, sec_type,
                    )
                    continue
                ticker = pos.contract.symbol
                qty = int(pos.position)
                # IBKR Position.avgCost is already average cost per share for STK
                # (verified empirically 2026-05-04: dividing by qty produced
                # fill_price/qty noise — e.g. TRGP $254.49 fill recorded as $4.46).
                avg_entry = float(pos.avgCost) if qty != 0 else 0.0
                result.append({
                    "ticker": ticker,
                    "qty": qty,
                    "avg_entry": avg_entry,
                    "current_price": 0.0,    # requires market data subscription
                    "unrealized_pl": 0.0,
                    "unrealized_plpc": 0.0,
                })
            return result
        return self._run_in_ib_loop(_impl, timeout=15.0)

    def get_executions(self) -> list[dict]:
        """Today's executions visible to this client (``reqExecutions``) as
        broker_executions rows — see execution/broker_reconciliation.py.

        IBKR returns other clients' fills only to the Gateway's Master API
        client ID; any other client sees just its own.
        """
        from execution.broker_reconciliation import executions_from_fills

        def _impl() -> list[dict]:
            return executions_from_fills(self._ib.reqExecutions())
        return self._run_in_ib_loop(_impl, timeout=30.0)

    def get_broker_positions(self) -> dict[str, float]:
        """Fresh ``reqPositions``: {ticker: net shares} for stocks, account-wide.

        Unlike :meth:`get_positions` (cached ``positions()``, int qty) this
        asks the Gateway again and keeps zero rows out.
        """
        def _impl() -> dict[str, float]:
            out: dict[str, float] = {}
            for pos in self._ib.reqPositions():
                if getattr(pos.contract, "secType", "STK") != "STK":
                    continue
                qty = float(pos.position)
                if qty:
                    out[pos.contract.symbol] = out.get(pos.contract.symbol, 0.0) + qty
            return out
        return self._run_in_ib_loop(_impl, timeout=30.0)

    def get_portfolio(self) -> list[dict]:
        """Return positions in the format expected by the coordinator.

        Syncs shares / avg_price from IBKR into portfolio_positions and
        KEEPS the existing mark (2026-09-23, Database.sync_portfolio_position):
        IBKR's position list carries no market price, and until now this
        call overwrote current_value with qty × avg_entry at every session
        start and every PositionManager cycle — wiping the live mark, so
        the MCP/API view showed now == entry for days.  current_value is
        recomputed as shares × mark_price when a mark exists (fill or
        PositionManager feed) and only falls back to the entry value for a
        never-marked row.  Why not 0.0 for that fallback:
        PortfolioManager.can_add_position reads sum(current_value) for the
        deployment cap; a zero clobbered the numerator and silently
        disabled the 60 % cap (CASY breach 2026-05-05).
        """
        positions = self.get_positions()
        result = []
        for pos in positions:
            qty = int(pos["qty"])
            avg = float(pos["avg_entry"])
            row = self._db.sync_portfolio_position(
                ticker=pos["ticker"], shares=qty, avg_price=avg,
            )
            result.append({
                "ticker": pos["ticker"],
                "shares": qty,
                "avg_price": avg,
                "current_value": row["current_value"],
                "updated_at": row.get("updated_at"),
            })
        return result

    def get_orders(self) -> list[dict]:
        """Return open orders."""
        def _impl() -> list[dict]:
            orders = self._ib.openOrders()
            return [
                {
                    "order_id": o.orderId,
                    "ticker": o.contract.symbol if hasattr(o, "contract") else "?",
                    "action": o.action,
                    "qty": int(o.totalQuantity),
                    "status": o.orderStatus.status if hasattr(o, "orderStatus") else "unknown",
                }
                for o in orders
            ]
        return self._run_in_ib_loop(_impl, timeout=15.0)

    def close_position(self, ticker: str) -> bool:
        """Close an open position by submitting a market order for the opposite side.

        For long positions (the common case) this submits a SELL, which
        uses the extended wait semantics — a stop/exit can take up to 60s
        to confirm in volatile markets and auto-cancelling triggers a
        worse-priced retry (see ``STOP_EXTENDED_TIMEOUT``).

        No kill-switch guard: closing a position is by definition an
        exit, and --stop-trading blocks new entries only — exits must
        always pass (see track_trade).
        """
        if not _is_us_symbol(ticker.upper()):
            log.warning("skipping non-US symbol %s — no US order path", ticker)
            return False

        def _impl() -> bool:
            positions = self._ib.positions()
            for pos in positions:
                if pos.contract.symbol.upper() == ticker.upper():
                    qty = int(pos.position)
                    if qty == 0:
                        return False
                    side = "SELL" if qty > 0 else "BUY"
                    if side == "SELL":
                        wait_kwargs = {
                            "timeout": STOP_MAX_WAIT,
                            "slow_poll_after": STOP_EXTENDED_TIMEOUT,
                        }
                    else:
                        wait_kwargs = {}
                    ctx = {
                        "ticker": ticker.upper(), "action": side,
                        "requested_shares": abs(qty), "price": None,
                        "stop_loss": None, "take_profit": None,
                        "strategy": None, "intended_price": None,
                    }
                    # Every fill — complete or partial — is recorded in
                    # trade_history by _place_and_settle; True only when
                    # the whole position is gone.
                    result = self._place_and_settle(ctx, wait_kwargs)
                    return bool(result.get("trade_id")) and not result.get("partial")
            return False
        # SELL path may wait up to STOP_MAX_WAIT; BUY path 30s. Use the
        # larger window so the dispatch never strands a slow SELL.
        return self._run_in_ib_loop(_impl, timeout=STOP_MAX_WAIT + 20.0)

    def place_order(
        self,
        ticker: str,
        qty: int,
        side: str,
        order_type: str = "market",
    ) -> dict:
        """Submit an order and return a dict with order_id.

        Thin wrapper around IB's placeOrder without SL/TP or strategy
        attribution.  Since 2026-09-03 every fill (complete or partial)
        is still recorded in trade_history / portfolio_positions via
        ``_place_and_settle`` so the broker book and the DB cannot
        diverge.  Use ``track_trade`` for the full pipeline.
        """
        side = side.upper()
        if side not in ("BUY", "SELL"):
            raise ValueError(f"side must be BUY or SELL, got '{side}'")
        # --stop-trading blocks new ENTRIES only (emergency_stop.py:9).
        # Exits always pass: blocking them turns bounded risk into
        # unbounded risk exactly when the switch is pulled — a position
        # reaches its stop and cannot be sold. --stop-all + SIGTERM is
        # the halt-everything path. side is validated to exactly
        # BUY/SELL above, so "== BUY" is a complete entry test here.
        if side == "BUY":
            KillSwitch.assert_trading_allowed()
        if order_type != "market":
            raise ValueError(f"Unsupported order_type: {order_type}")
        if not _is_us_symbol(ticker.upper()):
            log.warning("skipping non-US symbol %s — no US order path", ticker)
            raise ValueError(f"non-US symbol {ticker}: no US order path")

        ctx = {
            "ticker": ticker.upper(), "action": side, "requested_shares": qty,
            "price": None, "stop_loss": None, "take_profit": None,
            "strategy": None, "intended_price": None,
        }

        def _impl() -> dict:
            result = self._place_and_settle(ctx, {})
            outcome = result.get("outcome")
            if result.get("trade_id") and not result.get("partial"):
                status = "Filled"
            elif result.get("partial"):
                status = "PartiallyFilled"
            elif outcome == "cancelled":
                status = "Cancelled"
            elif outcome == "stuck":
                status = "Stuck"
            else:
                status = "Timeout"
            return {
                "order_id": result.get("broker_order_id"),
                "status": status,
                "reason": result.get("skip_reason"),
                "trade_id": result.get("trade_id"),
                "filled_shares": result.get("filled_shares", 0),
            }
        return self._run_in_ib_loop(_impl, timeout=ORDER_FILL_TIMEOUT + 20.0)

    def is_market_open(self, now=None) -> bool:
        """True while the US regular session is open (NYSE calendar).

        Before C8c (2026-12-12) this sent ``reqMarketDataType(1)`` and
        returned True whenever the call did not raise, i.e. always while
        connected.  It now asks ``data.market_calendar.is_us_rth`` (holidays
        and early closes included); no Gateway round trip.
        """
        from datetime import datetime as _dt, timezone as _tz
        from data.market_calendar import is_us_rth
        return is_us_rth(now or _dt.now(_tz.utc))

    # ------------------------------------------------------------------
    # Bar data
    # ------------------------------------------------------------------

    # Timeframe mapping: our convention → IBKR (barSizeSetting, durationStr)
    _BAR_MAP: dict[str, tuple[str, str]] = {
        "1Day":  ("1 day",   "1 Y"),
        "1Hour": ("1 hour",  "5 D"),
        "15Min": ("15 mins", "2 D"),
    }

    def get_bars(
        self,
        ticker: str,
        timeframe: str = "1Day",
        limit: int = 252,
    ) -> pd.DataFrame:
        """Fetch OHLCV bars from IB Gateway.

        Args:
            ticker:    Stock symbol (XETRA suffixes are stripped).
            timeframe: ``"1Day"``, ``"1Hour"``, or ``"15Min"``.
            limit:     Number of bars to return (most recent).

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume.
        """
        if timeframe not in self._BAR_MAP:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. "
                f"Supported: {', '.join(self._BAR_MAP)}"
            )

        bar_size, duration = self._BAR_MAP[timeframe]

        # XETRA tickers: SAP.XETRA → SAP (IBKR uses exchange routing)
        symbol = ticker.upper()
        if symbol.endswith(".XETRA"):
            symbol = symbol.rsplit(".", 1)[0]
        elif symbol.endswith(".DE"):
            symbol = symbol.rsplit(".", 1)[0]

        def _impl() -> pd.DataFrame:
            contract = self._Stock(symbol, "SMART", "USD")
            self._ib.qualifyContracts(contract)
            bars = self._ib.reqHistoricalData(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=True,
                formatDate=1,
            )
            if not bars:
                raise ValueError(f"IBKR returned no bars for {ticker} ({timeframe})")
            rows = [
                {
                    "date": b.date,
                    "Open": b.open,
                    "High": b.high,
                    "Low": b.low,
                    "Close": b.close,
                    "Volume": int(b.volume),
                }
                for b in bars
            ]
            df_ = pd.DataFrame(rows).set_index("date")
            if len(df_) > limit:
                df_ = df_.iloc[-limit:]
            log.debug("IBKR bars: %s → %d bars (%s)", ticker, len(df_), timeframe)
            return df_

        return self._run_in_ib_loop(_impl, timeout=30.0)

    def get_trade_history(
        self,
        ticker: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """Return trade history from local DB."""
        return self._db.get_trade_history(ticker=ticker, limit=limit)

    # ------------------------------------------------------------------
    # Resting exit orders (B5) — see execution/exit_orders.py
    # ------------------------------------------------------------------

    # Only a real IBKR connection can hold resting orders; the
    # PositionManager checks ``is True`` so a MagicMock trader never
    # switches the broker-order path on by accident.
    supports_exit_orders = True

    @property
    def client_id(self) -> int:
        """clientId of the current connection."""
        return self._client_id

    @property
    def preferred_client_id(self) -> int:
        """clientId this trader was created for (see sticky_client_id)."""
        return self._preferred_client_id

    def _own_client_id(self) -> int:
        cid = getattr(getattr(self._ib, "client", None), "clientId", None)
        if isinstance(cid, int) and not isinstance(cid, bool):
            return cid
        return self._client_id

    def _stock_contract(self, ticker: str):
        stock_cls = self._Stock
        if stock_cls is None:
            from ib_insync import Stock as stock_cls
        return stock_cls(ticker, "SMART", "USD")

    def _exit_trades_impl(self, ticker: str | None = None) -> list:
        """Open exit-order trades of ALL clients, fresh from the Gateway.

        ``reqAllOpenOrders`` and not the cached ``openTrades()``: the answer
        must also show orders this connection does not own (placed under
        another clientId), because those cannot be managed from here.
        """
        out = []
        want = ticker.upper() if ticker else None
        for trade in self._ib.reqAllOpenOrders():
            parsed = exit_orders.parse_order_ref(
                getattr(trade.order, "orderRef", None))
            if parsed is None:
                continue
            if self._order_status(trade) in _TERMINAL:
                continue
            if want and parsed[0] != want:
                continue
            out.append(trade)
        return out

    def _exit_order_dict(self, trade) -> dict:
        order = trade.order
        ticker, kind = exit_orders.parse_order_ref(order.orderRef)
        total = self._num(getattr(order, "totalQuantity", None)) or 0.0
        filled = self._num(getattr(trade.orderStatus, "filled", None)) or 0.0
        if kind == exit_orders.KIND_STOP:
            price = self._num(getattr(order, "auxPrice", None))
        else:
            price = self._num(getattr(order, "lmtPrice", None))
        client_id = getattr(order, "clientId", None)
        return {
            "ticker": ticker,
            "kind": kind,
            "order_id": self._order_id(trade),
            "perm_id": getattr(order, "permId", None),
            "client_id": client_id,
            "own": client_id == self._own_client_id(),
            "qty": int(total),
            "filled": int(filled),
            "remaining": int(total - filled),
            "price": price,
            "status": self._order_status(trade),
            "oca_group": getattr(order, "ocaGroup", "") or "",
        }

    def list_exit_orders(self) -> list[dict]:
        """All open stop / take-profit orders placed by NTS (any clientId)."""
        def _impl() -> list[dict]:
            return [self._exit_order_dict(t) for t in self._exit_trades_impl()]
        with self._exit_lock:
            return self._run_in_ib_loop(_impl, timeout=20.0)

    def place_exit_orders(
        self,
        ticker: str,
        shares: int,
        stop_price: float | None = None,
        take_profit: float | None = None,
    ) -> dict:
        """Place the resting SELL stop and/or take-profit for a long position.

        Both GTC, regular hours only, in one OCA group (ocaType 3: a
        partial fill of one reduces the other, a full fill cancels it).

        Returns ``{"ok": bool, "orders": [...], "rejected": [reasons]}``.
        If IBKR rejects one of the two, the other is cancelled again so
        the caller starts from a clean slate.
        """
        ticker = ticker.upper()
        if not _is_us_symbol(ticker):
            return {"ok": False, "orders": [],
                    "rejected": [f"{ticker} is not a US symbol"]}
        if shares < 1 or (stop_price is None and take_profit is None):
            return {"ok": False, "orders": [], "rejected": ["nothing to place"]}

        def _impl() -> dict:
            from ib_insync import LimitOrder, StopOrder

            contract = self._stock_contract(ticker)
            self._ib.qualifyContracts(contract)
            common: dict[str, Any] = {"tif": "GTC", "outsideRth": False}
            if stop_price is not None and take_profit is not None:
                common["ocaGroup"] = f"{exit_orders.ORDER_REF_PREFIX}-{ticker}-{int(time.time())}"
                common["ocaType"] = 3
            orders = []
            if stop_price is not None:
                orders.append(StopOrder(
                    "SELL", shares, exit_orders.round_price(stop_price),
                    orderRef=exit_orders.order_ref(ticker, exit_orders.KIND_STOP),
                    **common,
                ))
            if take_profit is not None:
                orders.append(LimitOrder(
                    "SELL", shares, exit_orders.round_price(take_profit),
                    orderRef=exit_orders.order_ref(
                        ticker, exit_orders.KIND_TAKE_PROFIT),
                    **common,
                ))
            trades = [self._ib.placeOrder(contract, o) for o in orders]

            deadline = time.monotonic() + EXIT_ORDER_ACK_WAIT
            while time.monotonic() < deadline:
                if all(self._order_status(t) not in ("", "PendingSubmit")
                       for t in trades):
                    break
                try:
                    self._ib.sleep(EXIT_ORDER_POLL)
                except Exception:
                    time.sleep(EXIT_ORDER_POLL)

            rejected = []
            for t in trades:
                # "Filled" is fine: a stop already below the market (or a
                # limit already above it) executes at once.
                if self._order_status(t) in _TERMINAL_CANCELLED:
                    reason = ""
                    entries = getattr(t, "log", None) or []
                    if entries:
                        reason = getattr(entries[-1], "message", "") or ""
                    rejected.append(
                        f"{exit_orders.parse_order_ref(t.order.orderRef)[1]}: "
                        f"{reason or self._order_status(t)}")
            if rejected:
                for t in trades:
                    if self._order_status(t) not in _TERMINAL:
                        try:
                            self._ib.cancelOrder(t.order)
                        except Exception as exc:
                            log.warning(
                                "[%s] cancel after rejected exit pair failed: %s",
                                ticker, exc)
                log.warning("IBKR EXIT ORDERS REJECTED: %s — %s", ticker, rejected)
            else:
                log.info(
                    "IBKR EXIT ORDERS placed: %s %d sh stop=%s tp=%s (%s)",
                    ticker, shares, stop_price, take_profit,
                    [(self._order_id(t), self._order_status(t)) for t in trades],
                )
            return {
                "ok": not rejected,
                "orders": [self._exit_order_dict(t) for t in trades],
                "rejected": rejected,
            }

        with self._exit_lock:
            return self._run_in_ib_loop(_impl, timeout=EXIT_ORDER_ACK_WAIT + 25.0)

    def modify_exit_stop(self, ticker: str, new_stop: float) -> bool:
        """Raise the price of the resting stop order of *ticker*.

        Sends a fresh, minimal order under the existing orderId (IBKR's way
        of modifying) instead of re-submitting the server-filled Order
        object.  False when this connection has not exactly one own stop
        for the ticker.  The caller verifies the new price through
        :meth:`list_exit_orders` on its next cycle.
        """
        ticker = ticker.upper()

        def _impl() -> bool:
            from ib_insync import StopOrder

            own = self._own_client_id()
            stops = [
                t for t in self._exit_trades_impl(ticker)
                if exit_orders.parse_order_ref(t.order.orderRef)[1]
                == exit_orders.KIND_STOP
                and getattr(t.order, "clientId", None) == own
            ]
            if len(stops) != 1:
                log.warning(
                    "[%s] modify_exit_stop: %d own stop order(s) found, need 1",
                    ticker, len(stops))
                return False
            trade = stops[0]
            old = trade.order
            extra: dict[str, Any] = {}
            if getattr(old, "ocaGroup", ""):
                extra["ocaGroup"] = old.ocaGroup
                extra["ocaType"] = getattr(old, "ocaType", 3) or 3
            new = StopOrder(
                "SELL", old.totalQuantity, exit_orders.round_price(new_stop),
                orderId=old.orderId, tif="GTC", outsideRth=False,
                orderRef=old.orderRef, **extra,
            )
            new.clientId = old.clientId
            new.permId = getattr(old, "permId", 0) or 0
            self._ib.placeOrder(trade.contract, new)
            log.info(
                "IBKR EXIT STOP modified: %s orderId=%s %s -> %s",
                ticker, old.orderId, getattr(old, "auxPrice", None),
                exit_orders.round_price(new_stop),
            )
            return True

        with self._exit_lock:
            return self._run_in_ib_loop(_impl, timeout=25.0)

    def _cancel_exit_orders_impl(self, ticker: str | None = None) -> dict:
        """Cancel own exit orders (of *ticker*, or all).  IB loop thread only.

        Returns counts: ``cancelled`` (confirmed), ``pending`` (cancel sent,
        not confirmed within EXIT_ORDER_CANCEL_WAIT), ``foreign`` (placed by
        another clientId — cannot be cancelled from this connection).
        """
        own_id = self._own_client_id()
        own, foreign = [], 0
        for t in self._exit_trades_impl(ticker):
            if getattr(t.order, "clientId", None) == own_id:
                own.append(t)
            else:
                foreign += 1
        for t in own:
            try:
                self._ib.cancelOrder(t.order)
            except Exception as exc:
                log.warning("cancel exit order %s failed: %s",
                            self._order_id(t), exc)
        deadline = time.monotonic() + EXIT_ORDER_CANCEL_WAIT
        while own and time.monotonic() < deadline:
            if all(self._order_status(t) in _TERMINAL for t in own):
                break
            try:
                self._ib.sleep(EXIT_ORDER_POLL)
            except Exception:
                time.sleep(EXIT_ORDER_POLL)
        done = sum(1 for t in own if self._order_status(t) in _TERMINAL)
        return {"cancelled": done, "pending": len(own) - done, "foreign": foreign}

    def cancel_exit_orders(self, ticker: str | None = None) -> dict:
        """Cancel this connection's exit orders of *ticker* (None = all)."""
        def _impl() -> dict:
            return self._cancel_exit_orders_impl(ticker)
        with self._exit_lock:
            return self._run_in_ib_loop(_impl, timeout=EXIT_ORDER_CANCEL_WAIT + 20.0)

    def global_cancel(self) -> None:
        """Cancel EVERY open order of the account, whichever client placed
        it (``reqGlobalCancel``).  Operator tool only — the one way to
        remove resting orders that belong to another clientId
        (scripts/exit_orders.py --cancel-all).  Never called by the daemon.
        """
        def _impl() -> None:
            self._ib.reqGlobalCancel()
            try:
                self._ib.sleep(2.0)
            except Exception:
                time.sleep(2.0)
        with self._exit_lock:
            self._run_in_ib_loop(_impl, timeout=20.0)

    def record_exit_fills(
        self, strategy_for: Callable[[str], str | None] | None = None,
    ) -> list[dict]:
        """Write executions of resting exit orders to trade_history.

        Reads this connection's fills (live events plus what the Gateway
        reported at connect for the current day), keeps those whose
        orderRef marks an NTS exit order and records each execution once
        (claim in ``exit_order_fills``).  Returns the newly recorded rows,
        each with ``kind`` ('SL' | 'TP'), ``level`` (stop / limit price of
        the order, None if unknown) and ``position_closed``.
        """
        from execution.broker_reconciliation import _exec_base

        def _impl() -> list[dict]:
            recorded: list[dict] = []
            fills = sorted(
                self._ib.fills(),
                key=lambda f: str(getattr(f.execution, "time", "")),
            )
            for fill in fills:
                ex = fill.execution
                parsed = exit_orders.parse_order_ref(getattr(ex, "orderRef", None))
                if parsed is None:
                    continue
                if str(getattr(ex, "side", "")).upper() not in ("SLD", "SELL"):
                    continue
                ticker, kind = parsed
                shares = self._num(getattr(ex, "shares", None)) or 0.0
                price = self._num(getattr(ex, "price", None)) or 0.0
                if shares <= 0 or price <= 0:
                    continue
                exec_id = _exec_base(str(ex.execId))[0]
                order_id = getattr(ex, "orderId", None)
                if not self._db.claim_exit_fill(
                    exec_id, ticker, kind, shares, price, order_id,
                ):
                    continue
                level = None
                requested = int(shares)
                order_trade = getattr(
                    getattr(self._ib, "wrapper", None), "permId2Trade", {},
                )
                order_trade = order_trade.get(getattr(ex, "permId", None)) \
                    if isinstance(order_trade, dict) else None
                if order_trade is not None:
                    o = order_trade.order
                    level = self._num(
                        o.auxPrice if kind == exit_orders.KIND_STOP else o.lmtPrice)
                    requested = int(self._num(o.totalQuantity) or shares)
                strategy = None
                if strategy_for is not None:
                    try:
                        strategy = strategy_for(ticker)
                    except Exception as exc:
                        log.warning("[%s] strategy lookup failed: %s", ticker, exc)
                ctx = {
                    "ticker": ticker, "action": "SELL",
                    "requested_shares": requested, "price": price,
                    "stop_loss": None, "take_profit": None,
                    "strategy": strategy,
                    "intended_price": level if level else price,
                }
                shim = _FillShim(fill, order_id)
                try:
                    row = self._record_fill(
                        ctx, shares=int(shares), fill_price=price,
                        fill_status="filled", trade=shim,
                    )
                except Exception:
                    self._db.release_exit_fill(exec_id)
                    raise
                self._db.set_exit_fill_trade(exec_id, row.get("trade_id"))
                row.update({
                    "kind": kind, "level": level, "exec_id": exec_id,
                    "position_closed":
                        self._db.get_portfolio_position(ticker) is None,
                })
                recorded.append(row)
            return recorded

        with self._exit_lock:
            return self._run_in_ib_loop(_impl, timeout=30.0)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _wait_for_order_terminal(
        self, trade, timeout: float | None = None,
        poll: float | None = None,
        slow_poll_after: float | None = None,
        slow_poll: float | None = None,
    ) -> tuple[str, str]:
        """Poll ``trade.orderStatus.status`` until terminal or timeout.

        Returns (outcome, detail):
            ("filled",    last_status)
            ("cancelled", reason from trade.log[-1].message, or status)
            ("timeout",   last_status)   — fast-poll ceiling (BUY semantics)
            ("stuck",     last_status)   — slow-poll ceiling (SELL semantics)

        When ``slow_poll_after`` is set, polling switches from ``poll`` to
        ``slow_poll`` once that many seconds have elapsed, and the final
        ceiling outcome is ``stuck`` rather than ``timeout`` so the caller
        knows not to auto-cancel — the order may yet fill.

        ``timeout`` / ``poll`` resolve to the module-level constants when
        ``None`` so test patches of those constants take effect.
        """
        eff_timeout = ORDER_FILL_TIMEOUT if timeout is None else timeout
        eff_poll = ORDER_POLL_INTERVAL if poll is None else poll
        eff_slow_poll = STOP_SLOW_POLL_INTERVAL if slow_poll is None else slow_poll
        start = time.monotonic()
        deadline = start + eff_timeout
        while True:
            status = getattr(trade.orderStatus, "status", "") or ""
            if status in _TERMINAL_FILLED:
                return ("filled", status)
            if status in _TERMINAL_CANCELLED:
                reason = ""
                try:
                    log_entries = getattr(trade, "log", None) or []
                    if log_entries:
                        reason = getattr(log_entries[-1], "message", "") or ""
                except Exception:
                    reason = ""
                return ("cancelled", reason or status)
            if time.monotonic() >= deadline:
                return (
                    "stuck" if slow_poll_after is not None else "timeout",
                    status,
                )
            if (slow_poll_after is not None
                    and (time.monotonic() - start) >= slow_poll_after):
                interval = eff_slow_poll
            else:
                interval = eff_poll
            try:
                self._ib.sleep(interval)
            except Exception:
                time.sleep(interval)

    def _handle_unfilled(
        self, trade, ticker: str, outcome: str, detail: str,
    ) -> None:
        """Log + (on BUY timeout) cancel an order that didn't fill.

        Outcomes:
            cancelled — IBKR already cancelled; log only.
            stuck     — SELL still PreSubmitted past STOP_MAX_WAIT.
                        DO NOT cancel; the in-flight order is likely a
                        slow fill and cancelling it triggers a worse-priced
                        retry (VRT 2026-05-15 lost $471 this way).
            timeout   — fast-poll ceiling (BUY only). Cancel + move on.
        """
        if outcome == "cancelled":
            log.warning("IBKR ORDER CANCELLED: %s — %s", ticker, detail)
            return
        if outcome == "stuck":
            log.warning(
                "IBKR ORDER STUCK: %s — status=%s after %.0fs, NOT cancelling. "
                "Manual intervention required.",
                ticker, detail, STOP_MAX_WAIT,
            )
            return
        # timeout
        try:
            self._ib.cancelOrder(trade.order)
        except Exception as exc:
            log.warning(
                "IBKR ORDER TIMEOUT: %s — cancelOrder failed: %s",
                ticker, exc,
            )
        else:
            log.warning("IBKR ORDER TIMEOUT: %s — cancelled", ticker)

    # ------------------------------------------------------------------
    # Fill reconciliation (2026-09-03)
    #
    # Invariant: every execution that exists at the broker exists in
    # trade_history / portfolio_positions — also on timeout, partial
    # fill, cancel race or a SELL that fills after we stopped waiting.
    # Before this, a BUY that part-filled inside ORDER_FILL_TIMEOUT was
    # cancelled for the remainder and the filled shares were never
    # written (UFPI/TXRH/CACI, 8 orphan SELLs, 2026-06..08).
    # ------------------------------------------------------------------

    @staticmethod
    def _num(value: Any) -> float | None:
        """Return ``value`` as float when it is a real number, else None.

        MagicMock attributes and missing fields must never be mistaken
        for a quantity (``int(MagicMock()) == 1``).
        """
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        return None

    def _fill_state(self, trade) -> tuple[int, float | None]:
        """(filled_shares, avg_fill_price) from the broker's orderStatus.

        Either element degrades independently: ``0`` when the broker
        reports no usable quantity, ``None`` when no usable price.
        """
        status = getattr(trade, "orderStatus", None)
        filled = self._num(getattr(status, "filled", None)) or 0.0
        avg = self._num(getattr(status, "avgFillPrice", None))
        if not avg or avg <= 0:
            avg = self._num(getattr(status, "lastFillPrice", None))
        avg = avg if avg and avg > 0 else None
        # A price without a quantity is still meaningful on the Filled
        # path (quantity then defaults to the requested shares).
        return (int(filled) if filled > 0 else 0), avg

    @staticmethod
    def _order_id(trade) -> int | None:
        oid = getattr(getattr(trade, "order", None), "orderId", None)
        return int(oid) if isinstance(oid, (int, float)) and not isinstance(oid, bool) else None

    @staticmethod
    def _order_status(trade) -> str:
        return getattr(getattr(trade, "orderStatus", None), "status", "") or ""

    def _commission(self, trade) -> float | None:
        """Sum CommissionReports over the fills seen so far; None if none."""
        try:
            fills = getattr(trade, "fills", None) or []
            total = 0.0
            seen_any = False
            for f in fills:
                cr = getattr(f, "commissionReport", None)
                if cr is None:
                    continue
                c = self._num(getattr(cr, "commission", None))
                if c is None:
                    continue
                total += c
                seen_any = True
            return total if seen_any else None
        except Exception as exc:
            log.warning("commission parse failed (non-fatal): %s", exc)
            return None

    def _record_fill(
        self, ctx: dict, *, shares: int, fill_price: float,
        fill_status: str, trade,
    ) -> dict:
        """Sync portfolio_positions and append the trade_history row.

        Single write path for complete, partial and late fills so the
        three cannot drift apart in what they persist.
        """
        ticker, action = ctx["ticker"], ctx["action"]
        pnl = self._sync_position(ticker, action, shares, fill_price)
        trade_id = self._db.log_trade_history(
            ticker=ticker, action=action, shares=shares, price=fill_price,
            stop_loss=ctx.get("stop_loss"), take_profit=ctx.get("take_profit"),
            pnl=pnl, strategy=ctx.get("strategy"),
            commission=self._commission(trade),
            intended_price=ctx.get("intended_price"),
            executed_price=fill_price,
            fill_status=fill_status,
            requested_shares=ctx.get("requested_shares"),
            broker_order_id=self._order_id(trade),
        )
        log.log(
            logging.INFO if fill_status == "filled" else logging.WARNING,
            "IBKR ORDER %s: %s %d/%s shares of %s @ $%.2f (trade_id=%s, orderId=%s)",
            fill_status.upper(), action, shares, ctx.get("requested_shares"),
            ticker, fill_price, trade_id, self._order_id(trade),
        )
        return {
            "trade_id": trade_id, "ticker": ticker, "action": action,
            "shares": shares, "price": fill_price,
            "stop_loss": ctx.get("stop_loss"), "take_profit": ctx.get("take_profit"),
            "pnl": pnl, "total_value": round(shares * fill_price, 2),
            "skipped": False,
            "fill_status": fill_status,
            "filled_shares": shares,
            "requested_shares": ctx.get("requested_shares"),
            "broker_order_id": self._order_id(trade),
        }

    def _place_and_settle(self, ctx: dict, wait_kwargs: dict) -> dict:
        """Place a market order, wait, and persist whatever filled.

        Must run on the IB loop thread (callers dispatch via
        ``_run_in_ib_loop``).  Outcomes:

        * filled      → full row, ``fill_status='filled'``.
        * timeout     → cancel the remainder (BUY semantics), wait up to
                        CANCEL_SETTLE_WAIT for the cancel to settle, then
                        record the filled portion as ``'partial'``.  If
                        the fill beat the cancel the order is simply
                        filled.
        * cancelled   → broker cancelled; record any filled portion.
        * stuck       → SELL past STOP_MAX_WAIT, NOT cancelled; record any
                        filled portion and arm a late-fill watcher that
                        writes the rest as ``'late'`` when it lands.

        Return dict: ``skipped=True`` only when nothing filled.  A partial
        carries ``partial=True``, ``outcome``, ``unfilled_shares`` and the
        recorded ``shares`` so callers can distinguish it from a clean
        fill.
        """
        ticker, action = ctx["ticker"], ctx["action"]

        if action == "SELL":
            # B5: the stop / take-profit resting at IBKR must be gone
            # before a market SELL goes out, or both could fill.
            exit_orders.release_for_sell(ticker, self)
            try:
                result = self._place_and_settle_inner(ctx, wait_kwargs)
            except BaseException:
                exit_orders.settle_sell(ticker, None)
                raise
            exit_orders.settle_sell(ticker, result.get("outcome"))
            return result
        return self._place_and_settle_inner(ctx, wait_kwargs)

    def _place_and_settle_inner(self, ctx: dict, wait_kwargs: dict) -> dict:
        ticker, action = ctx["ticker"], ctx["action"]
        shares = int(ctx["requested_shares"])
        price = ctx.get("price")

        contract = self._Stock(ticker, "SMART", "USD")
        self._ib.qualifyContracts(contract)
        order = self._MarketOrder(action, shares)
        trade = self._ib.placeOrder(contract, order)
        outcome, detail = self._wait_for_order_terminal(trade, **wait_kwargs)

        if outcome != "filled":
            self._handle_unfilled(trade, ticker, outcome, detail)
            if outcome == "timeout":
                # Let the cancel settle so orderStatus.filled is final.
                settled, settled_status = self._wait_for_order_terminal(
                    trade, timeout=CANCEL_SETTLE_WAIT,
                )
                if settled == "filled":
                    log.warning(
                        "IBKR ORDER %s: fill arrived before the cancel took "
                        "effect — treating as filled", ticker,
                    )
                    outcome, detail = "filled", settled_status

        if outcome == "filled":
            filled, avg = self._fill_state(trade)
            qty = filled if filled > 0 else shares
            fill_price = avg if avg else self._num(price)
            if fill_price is None:
                log.error(
                    "IBKR ORDER FILLED without a usable price: %s %s — "
                    "recording at 0.0 so the fill is not lost", action, ticker,
                )
                fill_price = 0.0
            return self._record_fill(
                ctx, shares=qty, fill_price=fill_price,
                fill_status="filled", trade=trade,
            )

        # Not (fully) filled — reconcile whatever the broker did fill.
        filled, avg = self._fill_state(trade)
        order_id = self._order_id(trade)
        terminal = self._order_status(trade) in _TERMINAL
        skip_reason = f"IBKR order {outcome}: {detail}"

        if filled <= 0:
            if not terminal:
                self._watch_late_fills(trade, ctx, recorded_shares=0, recorded_avg=None)
            return {
                "trade_id": None, "ticker": ticker, "action": action,
                "shares": shares, "price": price,
                "stop_loss": ctx.get("stop_loss"), "take_profit": ctx.get("take_profit"),
                "pnl": 0.0, "total_value": 0.0,
                "skipped": True, "skip_reason": skip_reason,
                "outcome": outcome,
                "filled_shares": 0, "requested_shares": shares,
                "broker_order_id": order_id,
            }

        fill_price = avg if avg else self._num(price)
        if fill_price is None:
            log.error(
                "IBKR PARTIAL FILL without a usable price: %s %s %d sh — "
                "recording at 0.0 so the fill is not lost", action, ticker, filled,
            )
            fill_price = 0.0
        log.warning(
            "IBKR ORDER %s with PARTIAL FILL: %s %d/%d shares of %s filled "
            "@ $%.2f — recording the filled portion (orderId=%s)",
            outcome.upper(), action, filled, shares, ticker, fill_price, order_id,
        )
        record = self._record_fill(
            ctx, shares=filled, fill_price=fill_price,
            fill_status="partial", trade=trade,
        )
        if not terminal:
            self._watch_late_fills(
                trade, ctx, recorded_shares=filled, recorded_avg=fill_price,
            )
        record.update({
            "partial": True,
            "outcome": outcome,
            "unfilled_shares": shares - filled,
            "skip_reason": f"{skip_reason} — partial fill {filled}/{shares} recorded",
        })
        return record

    def _watch_late_fills(
        self, trade, ctx: dict, *, recorded_shares: int,
        recorded_avg: float | None,
    ) -> bool:
        """Arm a statusEvent listener that records fills landing after we
        stopped waiting (stuck SELL, cancel still pending).

        Runs on the IB loop thread (ib_insync emits events there), so
        the DB write is the same path as a synchronous fill.  Returns
        False when the trade object offers no event to hook — then the
        gap is logged loudly instead of silently.
        """
        ev = getattr(trade, "statusEvent", None)
        connect = getattr(ev, "connect", None)
        ticker, action = ctx["ticker"], ctx["action"]
        requested = int(ctx["requested_shares"])
        order_id = self._order_id(trade)
        if ev is None or not callable(connect):
            log.error(
                "IBKR LATE-FILL WATCH unavailable for %s %s orderId=%s "
                "(%d/%d recorded) — reconcile against the broker manually",
                action, ticker, order_id, recorded_shares, requested,
            )
            return False

        state = {"shares": recorded_shares, "avg": recorded_avg or 0.0, "done": False}

        def _on_status(tr, *_args) -> None:
            if state["done"]:
                return
            try:
                filled, avg = self._fill_state(tr)
                if filled > state["shares"]:
                    new = filled - state["shares"]
                    late_px = None
                    if avg:
                        # Marginal price of the late shares from the two
                        # cumulative averages; fall back to the cumulative
                        # average if the arithmetic is degenerate.
                        late_px = (avg * filled - state["avg"] * state["shares"]) / new
                        if late_px <= 0:
                            late_px = avg
                    if late_px is None:
                        late_px = self._num(ctx.get("price")) or 0.0
                    self._record_fill(
                        ctx, shares=new, fill_price=round(late_px, 4),
                        fill_status="late", trade=tr,
                    )
                    state["shares"] = filled
                    state["avg"] = avg or state["avg"]
                if self._order_status(tr) in _TERMINAL:
                    state["done"] = True
                    try:
                        ev.disconnect(_on_status)
                    except Exception:
                        pass
                    log.warning(
                        "IBKR LATE-FILL WATCH closed: %s %s orderId=%s status=%s "
                        "total recorded %d/%d",
                        action, ticker, order_id, self._order_status(tr),
                        state["shares"], requested,
                    )
            except Exception as exc:
                log.error(
                    "IBKR LATE-FILL WATCH handler failed for %s orderId=%s: %s",
                    ticker, order_id, exc,
                )

        try:
            connect(_on_status)
        except Exception as exc:
            log.error(
                "IBKR LATE-FILL WATCH could not attach for %s orderId=%s: %s",
                ticker, order_id, exc,
            )
            return False
        log.warning(
            "IBKR LATE-FILL WATCH armed: %s %s orderId=%s (%d/%d recorded so far)",
            action, ticker, order_id, recorded_shares, requested,
        )
        return True

    def _sync_position(
        self, ticker: str, action: str, shares: int, fill_price: float,
    ) -> float:
        """Update local portfolio DB after fill. Returns realised PnL."""
        pnl = 0.0
        existing = self._db.get_portfolio_position(ticker)

        if action == "BUY":
            if existing:
                total = existing["shares"] + shares
                avg = (existing["shares"] * existing["avg_price"]
                       + shares * fill_price) / total
            else:
                total = shares
                avg = fill_price
            # A fill IS a mark (the price the market just gave us).
            self._db.set_portfolio_position(
                ticker=ticker, shares=total, avg_price=avg,
                current_value=round(total * fill_price, 2),
                mark_price=fill_price, mark_source="fill",
            )
        else:
            if existing:
                pnl = round((fill_price - existing["avg_price"]) * shares, 2)
                remaining = existing["shares"] - shares
                if remaining <= 0:
                    self._db.delete_portfolio_position(ticker)
                else:
                    self._db.set_portfolio_position(
                        ticker=ticker, shares=remaining,
                        avg_price=existing["avg_price"],
                        current_value=round(remaining * fill_price, 2),
                        mark_price=fill_price, mark_source="fill",
                    )
        return pnl

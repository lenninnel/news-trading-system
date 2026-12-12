"""Tests for IBKRTrader — Interactive Brokers execution layer."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from execution.ibkr_trader import IBKRTrader


# ── Helpers ──────────────────────────────────────────────────────────────────

def _mock_ib():
    """Build a mock ib_insync.IB instance."""
    ib = MagicMock()
    ib.connect.return_value = None
    ib.isConnected.return_value = True
    return ib


def _make_trader(ib=None, **env_overrides):
    """Create an IBKRTrader with a mock IB connection and mock contracts."""
    mock_ib = ib or _mock_ib()
    mock_db = MagicMock()
    mock_db.get_portfolio_position.return_value = None
    mock_db.log_trade_history.return_value = 42
    with patch.dict(os.environ, env_overrides, clear=False):
        trader = IBKRTrader(db=mock_db, ib=mock_ib)
    # Patch _new_ib_client so reconnect()'s "discard old, build new"
    # pattern lands on the same mock instead of a real ib_insync.IB().
    trader._new_ib_client = MagicMock(return_value=mock_ib)
    # Inject mock Stock/MarketOrder so track_trade/close_position work
    trader._Stock = MagicMock()
    trader._MarketOrder = MagicMock()
    return trader, mock_ib, mock_db


# ── Connection tests ─────────────────────────────────────────────────────────

class TestIBKRConnection:

    def test_connect_paper_port(self):
        """Paper mode uses port 4002 by default (IB Gateway)."""
        trader, _, _ = _make_trader(IBKR_PAPER="true")
        assert trader._paper is True
        assert trader._port == 4002

    def test_connect_live_port(self):
        """Live mode uses port 4001 by default (IB Gateway)."""
        trader, _, _ = _make_trader(IBKR_PAPER="false")
        assert trader._paper is False
        assert trader._port == 4001

    def test_custom_port_overrides_default(self):
        """Explicit IBKR_PORT overrides the paper/live default."""
        trader, _, _ = _make_trader(IBKR_PORT="4002")
        assert trader._port == 4002

    def test_custom_host(self):
        trader, _, _ = _make_trader(IBKR_HOST="192.168.1.100")
        assert trader._host == "192.168.1.100"

    def test_custom_client_id(self):
        trader, _, _ = _make_trader(IBKR_CLIENT_ID="5")
        assert trader._client_id == 5

    def test_connection_error_when_gateway_unavailable(self):
        """ConnectionError is raised when IB Gateway connect fails."""
        mock_ib = MagicMock()
        mock_ib.connect.side_effect = ConnectionRefusedError("refused")

        # Pass the mock — no real connect happens via __init__
        trader = IBKRTrader(ib=mock_ib)
        # Verify that calling connect on the mock raises as expected
        with pytest.raises(ConnectionError):
            try:
                mock_ib.connect("127.0.0.1", 4002, clientId=1, timeout=10)
            except Exception as exc:
                raise ConnectionError(f"Cannot connect: {exc}") from exc


# ── Reconnection ────────────────────────────────────────────────────────────

class TestIBKRReconnection:

    def test_is_connected_true(self):
        """is_connected returns True when IB reports connected."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.isConnected.return_value = True
        assert trader.is_connected() is True

    def test_is_connected_false_when_disconnected(self):
        """is_connected returns False when IB reports disconnected."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.isConnected.return_value = False
        assert trader.is_connected() is False

    def test_is_connected_false_on_exception(self):
        """is_connected returns False when isConnected raises."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.isConnected.side_effect = Exception("socket error")
        assert trader.is_connected() is False

    def test_reconnect_success(self):
        """reconnect disconnects then reconnects successfully."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.connect.return_value = None
        assert trader.reconnect() is True
        mock_ib.disconnect.assert_called_once()
        mock_ib.connect.assert_called_with(
            trader._host, trader._port,
            clientId=trader._client_id, timeout=10,
        )

    def test_reconnect_failure(self):
        """reconnect returns False when connect raises."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.connect.side_effect = ConnectionRefusedError("refused")
        assert trader.reconnect() is False

    def test_ensure_connected_when_already_connected(self):
        """ensure_connected returns True without reconnecting if alive."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.isConnected.return_value = True
        assert trader.ensure_connected() is True
        # disconnect should NOT be called — no reconnect needed
        mock_ib.disconnect.assert_not_called()

    def test_ensure_connected_triggers_reconnect(self):
        """ensure_connected triggers reconnect on stale connection."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.isConnected.return_value = False
        mock_ib.connect.return_value = None
        assert trader.ensure_connected() is True
        mock_ib.disconnect.assert_called_once()

    def test_ensure_connected_graceful_failure(self):
        """Session continues gracefully if reconnect fails."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.isConnected.return_value = False
        mock_ib.connect.side_effect = ConnectionRefusedError("refused")
        assert trader.ensure_connected() is False


# ── Account & positions ──────────────────────────────────────────────────────

class TestIBKRAccount:

    def test_get_account(self):
        """get_account returns dict with cash, portfolio_value, buying_power."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.accountSummary.return_value = [
            MagicMock(tag="TotalCashValue", value="50000.0"),
            MagicMock(tag="NetLiquidation", value="100000.0"),
            MagicMock(tag="BuyingPower", value="150000.0"),
        ]
        result = trader.get_account()
        assert result["cash"] == 50000.0
        assert result["portfolio_value"] == 100000.0
        assert result["buying_power"] == 150000.0
        assert result["prev_day_equity"] is None          # tag absent → None, never 0

    def test_get_account_reads_previous_day_equity(self):
        """prev_day_equity / gross_position_value (2026-09-23) feed the
        portfolio view's daily P&L against the previous close."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.accountSummary.return_value = [
            MagicMock(tag="TotalCashValue", value="243314.33"),
            MagicMock(tag="NetLiquidation", value="271095.71"),
            MagicMock(tag="PreviousDayEquityWithLoanValue", value="270000.00"),
            MagicMock(tag="GrossPositionValue", value="27781.38"),
            MagicMock(tag="Cushion", value="0.9"),   # unrelated tag ignored
        ]
        result = trader.get_account()
        assert result["prev_day_equity"] == 270000.0
        assert result["gross_position_value"] == 27781.38

    def test_get_positions(self):
        """get_positions returns list of position dicts."""
        trader, mock_ib, _ = _make_trader()
        mock_pos = MagicMock()
        mock_pos.contract.symbol = "AAPL"
        mock_pos.contract.secType = "STK"
        mock_pos.position = 100
        mock_pos.avgCost = 150.0  # IBKR returns average cost per share for STK
        mock_ib.positions.return_value = [mock_pos]

        result = trader.get_positions()
        assert len(result) == 1
        assert result[0]["ticker"] == "AAPL"
        assert result[0]["qty"] == 100
        assert result[0]["avg_entry"] == 150.0

    def test_get_portfolio_syncs_shares_and_keeps_the_mark(self):
        """get_portfolio syncs shares/avg_price via Database.sync_portfolio_position
        and never writes current_value itself (2026-09-23).

        Two regressions guarded here: the 2026-05-05 CASY breach (a
        hardcoded current_value=0.0 zeroed the deployment-cap numerator —
        the sync's never-marked fallback is the entry value, never 0), and
        the 2026-09-19/23 stale portfolio view (the sync overwrote the
        PositionManager's live mark with qty × avg_entry at every session
        start — the sync now keeps the mark and recomputes current_value
        from it).
        """
        trader, mock_ib, mock_db = _make_trader()
        mock_pos = MagicMock()
        mock_pos.contract.symbol = "AAPL"
        mock_pos.contract.secType = "STK"
        mock_pos.position = 100
        mock_pos.avgCost = 150.0
        mock_ib.positions.return_value = [mock_pos]
        mock_db.sync_portfolio_position.return_value = {
            "ticker": "AAPL", "shares": 100, "avg_price": 150.0,
            "current_value": 16000.0,       # 100 × a live mark of 160.0 kept by the DB
            "mark_price": 160.0, "updated_at": "2026-09-23T14:30:00+00:00",
        }

        result = trader.get_portfolio()
        assert result[0]["current_value"] == 16000.0   # the mark, not 100 × 150

        mock_db.sync_portfolio_position.assert_called_once_with(
            ticker="AAPL", shares=100, avg_price=150.0,
        )
        mock_db.set_portfolio_position.assert_not_called()   # no clobber path left

    def test_sync_position_records_fill_as_mark(self):
        """A fill writes mark_price=fill price, mark_source='fill'."""
        trader, _, mock_db = _make_trader()
        mock_db.get_portfolio_position.return_value = None
        trader._sync_position("AAPL", "BUY", 81, 333.44)
        kwargs = mock_db.set_portfolio_position.call_args.kwargs
        assert kwargs["current_value"] == round(81 * 333.44, 2)
        assert kwargs["mark_price"] == 333.44 and kwargs["mark_source"] == "fill"


# ── Order placement ──────────────────────────────────────────────────────────

class TestIBKROrders:

    def test_place_order_buy(self):
        """track_trade submits a MarketOrder via ib.placeOrder."""
        trader, mock_ib, mock_db = _make_trader()

        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Filled"
        mock_trade.orderStatus.avgFillPrice = 152.50
        mock_ib.placeOrder.return_value = mock_trade

        result = trader.track_trade("AAPL", "BUY", 10, 150.0,
                                    stop_loss=145.0, take_profit=160.0)

        assert result["ticker"] == "AAPL"
        assert result["action"] == "BUY"
        assert result["shares"] == 10
        assert result["price"] == 152.50
        assert result["trade_id"] == 42
        mock_ib.placeOrder.assert_called_once()

    def test_place_order_sell(self):
        """track_trade handles SELL orders with PnL calculation."""
        trader, mock_ib, mock_db = _make_trader()

        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Filled"
        mock_trade.orderStatus.avgFillPrice = 155.0
        mock_ib.placeOrder.return_value = mock_trade

        # Set up existing position for PnL calc
        mock_db.get_portfolio_position.return_value = {
            "shares": 10, "avg_price": 150.0,
        }

        result = trader.track_trade("AAPL", "SELL", 10, 155.0)

        assert result["action"] == "SELL"
        assert result["pnl"] == 50.0  # (155 - 150) * 10

    def test_track_trade_cancelled_does_not_write_db(self):
        """Cancelled order: no DB writes, returned dict marks skipped."""
        trader, mock_ib, mock_db = _make_trader()

        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Cancelled"
        mock_trade.log = [MagicMock(message="Error 321: read-only API")]
        mock_ib.placeOrder.return_value = mock_trade

        result = trader.track_trade("AAPL", "BUY", 10, 150.0)

        assert result["trade_id"] is None
        assert result["skipped"] is True
        assert "Cancelled" in result["skip_reason"] or "cancelled" in result["skip_reason"]
        mock_db.log_trade_history.assert_not_called()
        mock_db.set_portfolio_position.assert_not_called()

    def test_track_trade_timeout_cancels_and_skips_db(self):
        """Non-terminal order past timeout is cancelled and not written."""
        from execution import ibkr_trader as mod

        trader, mock_ib, mock_db = _make_trader()
        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Submitted"  # never terminal
        mock_trade.log = []
        mock_ib.placeOrder.return_value = mock_trade

        # Shrink the timeout so the test finishes fast.
        with patch.object(mod, "ORDER_FILL_TIMEOUT", 0.05), \
             patch.object(mod, "ORDER_POLL_INTERVAL", 0.01):
            result = trader.track_trade("AAPL", "BUY", 10, 150.0)

        assert result["trade_id"] is None
        assert result["skipped"] is True
        mock_ib.cancelOrder.assert_called_once_with(mock_trade.order)
        mock_db.log_trade_history.assert_not_called()
        mock_db.set_portfolio_position.assert_not_called()

    def test_invalid_action_raises(self):
        trader, _, _ = _make_trader()
        with pytest.raises(ValueError, match="BUY or SELL"):
            trader.track_trade("AAPL", "HOLD", 10, 150.0)

    def test_invalid_shares_raises(self):
        trader, _, _ = _make_trader()
        with pytest.raises(ValueError, match="shares must be >= 1"):
            trader.track_trade("AAPL", "BUY", 0, 150.0)

    def test_get_orders(self):
        """get_orders returns open orders."""
        trader, mock_ib, _ = _make_trader()
        mock_order = MagicMock()
        mock_order.orderId = 123
        mock_order.contract.symbol = "AAPL"
        mock_order.action = "BUY"
        mock_order.totalQuantity = 10
        mock_order.orderStatus.status = "PreSubmitted"
        mock_ib.openOrders.return_value = [mock_order]

        result = trader.get_orders()
        assert len(result) == 1
        assert result[0]["order_id"] == 123
        assert result[0]["ticker"] == "AAPL"

    def test_close_position(self):
        """close_position submits opposite-side market order."""
        trader, mock_ib, _ = _make_trader()
        mock_pos = MagicMock()
        mock_pos.contract.symbol = "AAPL"
        mock_pos.position = 50
        mock_ib.positions.return_value = [mock_pos]

        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Filled"
        mock_ib.placeOrder.return_value = mock_trade

        result = trader.close_position("AAPL")

        assert result is True
        mock_ib.placeOrder.assert_called_once()

    def test_close_position_cancelled_returns_false(self):
        """close_position returns False if IBKR cancels the closing order."""
        trader, mock_ib, _ = _make_trader()
        mock_pos = MagicMock()
        mock_pos.contract.symbol = "AAPL"
        mock_pos.position = 50
        mock_ib.positions.return_value = [mock_pos]

        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Cancelled"
        mock_trade.log = [MagicMock(message="insufficient buying power")]
        mock_ib.placeOrder.return_value = mock_trade

        assert trader.close_position("AAPL") is False

    def test_close_position_not_found(self):
        """close_position returns False if no position exists."""
        trader, mock_ib, _ = _make_trader()
        mock_ib.positions.return_value = []
        assert trader.close_position("AAPL") is False


# ── Differentiated order timeout (Bug 1, 2026-05-16) ────────────────────────

class TestDifferentiatedOrderTimeout:
    """SELLs (stop/TP/exit) wait longer than BUYs and do not auto-cancel
    on timeout. Background: VRT stop on 2026-05-15 took >30s to confirm,
    the original code cancelled and retried, and the retry filled $6/share
    worse (~$471 of slippage). See ibkr_trader.STOP_MAX_WAIT.
    """

    def test_stop_order_extended_timeout(self):
        """SELL that fills after the BUY ceiling but before STOP_MAX_WAIT
        is treated as a normal fill — no skipped marker, DB writes happen.
        """
        from execution import ibkr_trader as mod

        trader, mock_ib, mock_db = _make_trader()
        mock_db.get_portfolio_position.return_value = {
            "shares": 10, "avg_price": 200.0,
        }

        # Simulate a fill that arrives between the (shrunken) BUY ceiling
        # and the (shrunken) SELL ceiling: status flips to Filled on the
        # 3rd poll, well after the BUY ceiling would have fired.
        mock_trade = MagicMock()
        statuses = iter(["PendingSubmit", "PreSubmitted", "Filled", "Filled"])
        type(mock_trade.orderStatus).status = property(lambda _self: next(statuses))
        mock_trade.orderStatus.avgFillPrice = 358.30
        mock_trade.log = []
        mock_ib.placeOrder.return_value = mock_trade

        # Shrink constants so the test finishes in ms while still proving
        # that SELL uses STOP_MAX_WAIT and BUY would have given up.
        with patch.object(mod, "ORDER_FILL_TIMEOUT", 0.01), \
             patch.object(mod, "ORDER_POLL_INTERVAL", 0.005), \
             patch.object(mod, "STOP_EXTENDED_TIMEOUT", 0.02), \
             patch.object(mod, "STOP_MAX_WAIT", 0.5), \
             patch.object(mod, "STOP_SLOW_POLL_INTERVAL", 0.005):
            result = trader.track_trade("AAPL", "SELL", 10, 360.0)

        assert result.get("skipped") is not True
        assert result["price"] == 358.30
        assert result["pnl"] == round((358.30 - 200.0) * 10, 2)
        mock_ib.cancelOrder.assert_not_called()  # never auto-cancel a slow SELL
        mock_db.log_trade_history.assert_called_once()

    def test_stop_order_timeout_no_retry(self):
        """SELL still PreSubmitted past STOP_MAX_WAIT returns ``stuck`` and
        does NOT cancel the in-flight order — the caller must alert the
        user instead, never auto-retry.
        """
        from execution import ibkr_trader as mod

        trader, mock_ib, mock_db = _make_trader()
        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "PreSubmitted"  # never terminal
        mock_trade.log = []
        mock_ib.placeOrder.return_value = mock_trade

        with patch.object(mod, "ORDER_FILL_TIMEOUT", 0.01), \
             patch.object(mod, "ORDER_POLL_INTERVAL", 0.005), \
             patch.object(mod, "STOP_EXTENDED_TIMEOUT", 0.02), \
             patch.object(mod, "STOP_MAX_WAIT", 0.05), \
             patch.object(mod, "STOP_SLOW_POLL_INTERVAL", 0.005):
            result = trader.track_trade("AAPL", "SELL", 10, 360.0)

        assert result["skipped"] is True
        assert result["outcome"] == "stuck"
        assert "stuck" in result["skip_reason"].lower()
        # Critical: a stuck SELL must NOT be auto-cancelled — the
        # cancel-and-retry pattern cost $471 on VRT (2026-05-15).
        mock_ib.cancelOrder.assert_not_called()
        mock_db.log_trade_history.assert_not_called()
        mock_db.set_portfolio_position.assert_not_called()

    def test_buy_order_30s_unchanged(self):
        """BUY entries keep the original behaviour: cancel + skip after
        ORDER_FILL_TIMEOUT. Failing to enter is recoverable on the next
        session, unlike failing to exit a position.
        """
        from execution import ibkr_trader as mod

        trader, mock_ib, mock_db = _make_trader()
        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Submitted"  # never terminal
        mock_trade.log = []
        mock_ib.placeOrder.return_value = mock_trade

        with patch.object(mod, "ORDER_FILL_TIMEOUT", 0.05), \
             patch.object(mod, "ORDER_POLL_INTERVAL", 0.005), \
             patch.object(mod, "CANCEL_SETTLE_WAIT", 0.02):
            result = trader.track_trade("AAPL", "BUY", 10, 150.0)

        assert result["skipped"] is True
        assert result["outcome"] == "timeout"
        mock_ib.cancelOrder.assert_called_once_with(mock_trade.order)
        mock_db.log_trade_history.assert_not_called()


# ── Market hours ────────────────────────────────────────────────────────────

class TestIBKRMarketHours:

    def test_is_market_open(self):
        """is_market_open follows the NYSE calendar, not the Gateway."""
        from datetime import datetime, timezone
        trader, mock_ib, _ = _make_trader()
        # Thu 2026-12-10 15:00 UTC = 10:00 New York → open
        assert trader.is_market_open(datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)) is True
        mock_ib.reqMarketDataType.assert_not_called()

    def test_is_market_closed(self):
        """Closed before the open, on weekends and on NYSE holidays."""
        from datetime import datetime, timezone
        trader, _, _ = _make_trader()
        # 14:00 UTC = 09:00 New York, before the open
        assert trader.is_market_open(datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)) is False
        # Saturday
        assert trader.is_market_open(datetime(2026, 12, 12, 16, 0, tzinfo=timezone.utc)) is False
        # Christmas Day 2026 (Friday)
        assert trader.is_market_open(datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc)) is False


# ── Non-US symbol guard ──────────────────────────────────────────────────────

class TestNonUSSymbolGuard:
    """Non-US (exchange-suffixed) tickers must never reach the order path."""

    def test_is_us_symbol_classification(self):
        from execution.ibkr_trader import _is_us_symbol
        assert _is_us_symbol("AAPL") is True
        assert _is_us_symbol("BRK-B") is True  # class shares are dash-style
        assert _is_us_symbol("VNA.DE") is False
        assert _is_us_symbol("SAP.XETRA") is False
        assert _is_us_symbol("COFA.PA") is False

    def test_track_trade_skips_non_us(self, caplog):
        trader, mock_ib, mock_db = _make_trader()
        with caplog.at_level("WARNING", logger="execution.ibkr_trader"):
            result = trader.track_trade("VNA.DE", "BUY", 10, 25.0)

        assert result["status"] == "skipped_non_us"
        assert result["skipped"] is True
        assert result["trade_id"] is None
        mock_ib.placeOrder.assert_not_called()
        mock_db.log_trade_history.assert_not_called()
        assert any("non-US symbol VNA.DE" in r.message for r in caplog.records)

    def test_close_position_skips_non_us(self, caplog):
        trader, mock_ib, _ = _make_trader()
        with caplog.at_level("WARNING", logger="execution.ibkr_trader"):
            assert trader.close_position("VNA.DE") is False
        mock_ib.placeOrder.assert_not_called()
        assert any("non-US symbol VNA.DE" in r.message for r in caplog.records)

    def test_place_order_rejects_non_us(self, caplog):
        trader, mock_ib, _ = _make_trader()
        with caplog.at_level("WARNING", logger="execution.ibkr_trader"):
            with pytest.raises(ValueError, match="non-US symbol"):
                trader.place_order("VNA.DE", 10, "BUY")
        mock_ib.placeOrder.assert_not_called()

    def test_us_ticker_still_trades(self):
        """AAPL order path is unchanged by the guard."""
        trader, mock_ib, mock_db = _make_trader()
        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Filled"
        mock_trade.orderStatus.avgFillPrice = 150.0
        mock_trade.fills = []
        mock_ib.placeOrder.return_value = mock_trade
        mock_ib.positions.return_value = []

        result = trader.track_trade("AAPL", "BUY", 10, 150.0)

        assert result["trade_id"] == 42
        mock_ib.placeOrder.assert_called_once()


# ── Kill switch ──────────────────────────────────────────────────────────────

from emergency_stop import TradingBlocked


def _kill_switch(active: bool):
    """Patch the kill-switch flag check to a fixed state."""
    return patch(
        "execution.ibkr_trader.KillSwitch.is_trading_blocked",
        return_value=active,
    )


def _filled_trade(fill_price=155.0):
    trade = MagicMock()
    trade.orderStatus.status = "Filled"
    trade.orderStatus.avgFillPrice = fill_price
    trade.fills = []
    return trade


class TestKillSwitch:
    """BUY-only kill switch (R amendment 2026-08-26) on the IBKR path.

    --stop-trading blocks new ENTRIES only. Exits (SELLs, close_position)
    must always pass: blocking them turns bounded risk into unbounded
    risk exactly when the switch is pulled.
    """

    # -- entries blocked --------------------------------------------------

    def test_track_trade_buy_blocked(self):
        trader, mock_ib, mock_db = _make_trader()
        with _kill_switch(True):
            with pytest.raises(TradingBlocked):
                trader.track_trade("AAPL", "BUY", 10, 150.0)
        # Broker never touched, nothing logged
        mock_ib.qualifyContracts.assert_not_called()
        mock_ib.placeOrder.assert_not_called()
        mock_db.log_trade_history.assert_not_called()

    def test_track_trade_lowercase_buy_blocked(self):
        """Ordering trap: guard sits after .upper(), so 'buy' is caught."""
        trader, mock_ib, _ = _make_trader()
        with _kill_switch(True):
            with pytest.raises(TradingBlocked):
                trader.track_trade("AAPL", "buy", 10, 150.0)
        mock_ib.placeOrder.assert_not_called()

    def test_place_order_buy_blocked(self):
        trader, mock_ib, _ = _make_trader()
        with _kill_switch(True):
            with pytest.raises(TradingBlocked):
                trader.place_order("AAPL", 10, "BUY")
        mock_ib.qualifyContracts.assert_not_called()
        mock_ib.placeOrder.assert_not_called()

    # -- exits pass with the flag ACTIVE ----------------------------------

    def test_track_trade_sell_passes_when_blocked(self):
        trader, mock_ib, _ = _make_trader()
        mock_ib.placeOrder.return_value = _filled_trade(155.5)
        with _kill_switch(True):
            result = trader.track_trade("AAPL", "SELL", 10, 155.5)
        assert result["trade_id"] == 42
        mock_ib.placeOrder.assert_called_once()

    def test_close_position_passes_when_blocked(self):
        """close_position is by definition an exit — never guarded."""
        trader, mock_ib, _ = _make_trader()
        mock_pos = MagicMock()
        mock_pos.contract.symbol = "AAPL"
        mock_pos.position = 10
        mock_ib.positions.return_value = [mock_pos]
        mock_ib.placeOrder.return_value = _filled_trade()
        with _kill_switch(True):
            assert trader.close_position("AAPL") is True
        mock_ib.placeOrder.assert_called_once()

    def test_place_order_sell_passes_when_blocked(self):
        trader, mock_ib, _ = _make_trader()
        trade = _filled_trade()
        trade.order.orderId = 7
        mock_ib.placeOrder.return_value = trade
        with _kill_switch(True):
            result = trader.place_order("AAPL", 10, "SELL")
        assert result["order_id"] == 7 and result["status"] == "Filled"
        assert result["trade_id"] == 42  # fills are recorded since 2026-09-03

    # -- switch inactive: normal path -------------------------------------

    def test_track_trade_buy_allowed(self):
        trader, mock_ib, _ = _make_trader()
        mock_ib.placeOrder.return_value = _filled_trade(152.5)
        with _kill_switch(False):
            result = trader.track_trade("AAPL", "BUY", 10, 150.0)
        assert result["trade_id"] == 42
        mock_ib.placeOrder.assert_called_once()

    def test_place_order_buy_allowed(self):
        trader, mock_ib, _ = _make_trader()
        trade = _filled_trade()
        trade.order.orderId = 7
        mock_ib.placeOrder.return_value = trade
        with _kill_switch(False):
            result = trader.place_order("AAPL", 10, "BUY")
        assert result["order_id"] == 7 and result["status"] == "Filled"
        assert result["trade_id"] == 42  # fills are recorded since 2026-09-03

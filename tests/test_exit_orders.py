"""Resting exit orders at IBKR (B5, 2026-12-10).

The broker is a small scripted stand-in (``FakeGateway``) that behaves like
IB Gateway where it matters here: orders belong to the clientId that placed
them, a second connection sees them through ``reqAllOpenOrders`` but its
``cancelOrder`` does nothing, an OCA sibling disappears when one order
fills, and a placeOrder with a known orderId is a modification.

Real code under test: IBKRTrader's exit-order methods, the SELL hook, the
PositionManager policy around them, and a real sqlite Database.
"""

from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from execution import exit_orders  # noqa: E402
from execution import ibkr_trader as mod  # noqa: E402
from execution.ibkr_trader import IBKRTrader  # noqa: E402
from monitoring.position_manager import PositionManager  # noqa: E402
from storage.database import Database  # noqa: E402


# ── Scripted Gateway ─────────────────────────────────────────────────────

class _Trade:
    def __init__(self, contract, order, status):
        self.contract = contract
        self.order = order
        self.orderStatus = SimpleNamespace(
            status=status, filled=0.0, remaining=float(order.totalQuantity),
            avgFillPrice=0.0, lastFillPrice=0.0,
        )
        self.fills = []
        self.log = []

    def isDone(self):
        return self.orderStatus.status in ("Filled", "Cancelled", "ApiCancelled", "Inactive")


class FakeGateway:
    """The account: orders of all clients, positions, executions."""

    def __init__(self):
        self.trades: list[_Trade] = []
        self.positions: dict[str, tuple[int, float]] = {}
        self.executions: list = []          # (client_id, Fill)
        self.next_id = 100
        self.reject_kinds: set[str] = set()  # 'STP' / 'LMT' → rejected on place
        self.cancel_sticks = False           # cancel stays PendingCancel
        self.calls: list[tuple] = []         # (client_id, verb, detail)

    def fill(self, ticker, kind, price, shares=None):
        """IBKR executes the resting order of *ticker* / kind ('SL'|'TP')."""
        ref = exit_orders.order_ref(ticker, kind)
        trade = next(t for t in self.trades
                     if t.order.orderRef == ref and not t.isDone())
        remaining = int(trade.orderStatus.remaining)
        qty = remaining if shares is None else shares
        trade.orderStatus.filled += qty
        trade.orderStatus.remaining -= qty
        full = trade.orderStatus.remaining <= 0
        if full:
            trade.orderStatus.status = "Filled"
        n = len(self.executions) + 1
        execution = SimpleNamespace(
            execId=f"0000e0d5.{n:08x}.01.01", orderRef=ref, side="SLD",
            shares=float(qty), price=float(price), orderId=trade.order.orderId,
            permId=trade.order.permId, time=f"2026-12-10T15:{n:02d}:00",
        )
        fill = SimpleNamespace(
            execution=execution,
            commissionReport=SimpleNamespace(commission=1.0),
        )
        self.executions.append((trade.order.clientId, fill))
        have, avg = self.positions[ticker]
        if have - qty <= 0:
            del self.positions[ticker]
        else:
            self.positions[ticker] = (have - qty, avg)
        # OCA: reduce / cancel the sibling
        for other in self.trades:
            if (other is not trade and not other.isDone()
                    and other.order.ocaGroup
                    and other.order.ocaGroup == trade.order.ocaGroup):
                other.orderStatus.remaining -= qty
                other.order.totalQuantity -= qty
                if full:
                    other.orderStatus.status = "Cancelled"
        return fill


class FakeIB:
    """One API connection (clientId) to the FakeGateway."""

    def __init__(self, gw: FakeGateway, client_id: int):
        self.gw = gw
        self.client = SimpleNamespace(clientId=client_id)
        self.wrapper = SimpleNamespace(permId2Trade={})
        self.market_fill = True   # market orders fill at once

    # connection
    def isConnected(self):
        return True

    def connect(self, *_a, clientId=None, **_k):
        if clientId is not None:
            self.client.clientId = clientId

    def disconnect(self):
        pass

    def sleep(self, _s=0):
        return True

    def qualifyContracts(self, *_c):
        return list(_c)

    # account
    def positions(self):
        return [
            SimpleNamespace(
                contract=SimpleNamespace(symbol=t, secType="STK"),
                position=q, avgCost=a,
            )
            for t, (q, a) in self.gw.positions.items()
        ]

    def reqPositions(self):
        return self.positions()

    def fills(self):
        return [f for cid, f in self.gw.executions if cid == self.client.clientId]

    # orders
    def reqAllOpenOrders(self):
        return [t for t in self.gw.trades if not t.isDone()]

    def placeOrder(self, contract, order):
        me = self.client.clientId
        existing = next(
            (t for t in self.gw.trades
             if order.orderId and t.order.orderId == order.orderId
             and t.order.clientId == me and not t.isDone()), None)
        if existing is not None:
            self.gw.calls.append((me, "modify", order.orderId, order.auxPrice))
            existing.order.auxPrice = order.auxPrice
            existing.order.lmtPrice = order.lmtPrice
            return existing
        order.orderId = self.gw.next_id
        order.permId = 9000 + self.gw.next_id
        order.clientId = me
        self.gw.next_id += 1
        if order.orderType == "MKT":
            trade = _Trade(contract, order, "Filled" if self.market_fill else "PreSubmitted")
            if self.market_fill:
                trade.orderStatus.filled = float(order.totalQuantity)
                trade.orderStatus.avgFillPrice = 100.0
                sym = contract.symbol
                if order.action == "SELL" and sym in self.gw.positions:
                    have, avg = self.gw.positions[sym]
                    if have - order.totalQuantity <= 0:
                        del self.gw.positions[sym]
                    else:
                        self.gw.positions[sym] = (have - order.totalQuantity, avg)
        elif order.orderType in self.gw.reject_kinds:
            trade = _Trade(contract, order, "Cancelled")
            trade.log.append(SimpleNamespace(message="Order rejected - reason: test"))
        else:
            trade = _Trade(contract, order, "PreSubmitted")
        self.gw.calls.append((me, "place", order.orderType, order.orderId))
        self.gw.trades.append(trade)
        self.wrapper.permId2Trade[order.permId] = trade
        return trade

    def cancelOrder(self, order):
        me = self.client.clientId
        self.gw.calls.append((me, "cancel", order.orderId))
        if order.clientId != me:
            return None   # IBKR: error 10147, order stays
        trade = next(t for t in self.gw.trades if t.order is order)
        if not trade.isDone():
            trade.orderStatus.status = (
                "PendingCancel" if self.gw.cancel_sticks else "Cancelled")
        return trade

    def reqGlobalCancel(self):
        for t in self.gw.trades:
            if not t.isDone():
                t.orderStatus.status = "Cancelled"


class _Contract(SimpleNamespace):
    pass


def _stock(symbol, *_a):
    return _Contract(symbol=symbol)


def _market(action, qty):
    from ib_insync import MarketOrder
    return MarketOrder(action, qty)


def _trader(db, gw, client_id, sticky=False):
    ib = FakeIB(gw, client_id)
    t = IBKRTrader(db=db, ib=ib, client_id=client_id, sticky_client_id=sticky)
    t._Stock = _stock
    t._MarketOrder = _market
    t._new_ib_client = lambda: FakeIB(gw, t._client_id)
    return t


_FAST = dict(EXIT_ORDER_ACK_WAIT=0.02, EXIT_ORDER_CANCEL_WAIT=0.02,
             EXIT_ORDER_POLL=0.001, STOP_EXTENDED_TIMEOUT=0.01,
             STOP_MAX_WAIT=0.03, STOP_SLOW_POLL_INTERVAL=0.001,
             ORDER_POLL_INTERVAL=0.001)


@pytest.fixture(autouse=True)
def _fast_and_clean(monkeypatch):
    exit_orders.reset()
    monkeypatch.delenv("BROKER_EXIT_ORDERS", raising=False)
    with patch.multiple(mod, **_FAST):
        yield
    exit_orders.reset()


@pytest.fixture
def db(tmp_path):
    return Database(str(tmp_path / "exit.db"))


@pytest.fixture
def gw():
    return FakeGateway()


def _open_position(db, gw, ticker="AAPL", shares=74, entry=100.0,
                   stop=98.5, tp=103.4):
    gw.positions[ticker] = (shares, entry)
    db.set_portfolio_position(ticker=ticker, shares=shares, avg_price=entry,
                              current_value=shares * entry)
    db.log_trade_history(ticker, "BUY", shares, entry, stop_loss=stop,
                         take_profit=tp, strategy="Combined")


def _history(db):
    with sqlite3.connect(db.db_path) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM trade_history ORDER BY id")]


def _open(gw, ticker=None):
    return [t for t in gw.trades if not t.isDone()
            and (ticker is None or t.contract.symbol == ticker)]


# ── Naming / switch ──────────────────────────────────────────────────────

class TestNaming:

    def test_order_ref_round_trip(self):
        assert exit_orders.parse_order_ref(exit_orders.order_ref("aapl", "SL")) == ("AAPL", "SL")
        assert exit_orders.parse_order_ref("NTS-EXIT|BRK-B|TP") == ("BRK-B", "TP")

    @pytest.mark.parametrize("ref", [None, "", "manual", "NTS-EXIT|AAPL", "NTS-EXIT|AAPL|XX",
                                     "OTHER|AAPL|SL", 7])
    def test_foreign_refs_are_not_ours(self, ref):
        assert exit_orders.parse_order_ref(ref) is None

    def test_switch_default_off(self, monkeypatch):
        assert exit_orders.enabled() is False
        monkeypatch.setenv("BROKER_EXIT_ORDERS", "true")
        assert exit_orders.enabled() is True

    def test_prices_in_cents(self):
        assert exit_orders.round_price(98.4567) == 98.46
        assert exit_orders.round_price(103.005) == 103.01


# ── IBKRTrader: place / modify / cancel / list ───────────────────────────

class TestTraderOrders:

    def test_place_pair_is_gtc_rth_oca(self, db, gw):
        t = _trader(db, gw, 10)
        res = t.place_exit_orders("AAPL", 74, stop_price=98.456, take_profit=103.4)
        assert res["ok"] and not res["rejected"]
        stop, tp = gw.trades
        assert (stop.order.orderType, stop.order.action, stop.order.auxPrice) == ("STP", "SELL", 98.46)
        assert (tp.order.orderType, tp.order.action, tp.order.lmtPrice) == ("LMT", "SELL", 103.4)
        for tr in (stop, tp):
            assert tr.order.tif == "GTC"
            assert tr.order.outsideRth is False
            assert tr.order.totalQuantity == 74
            assert tr.order.ocaType == 3
        assert stop.order.ocaGroup and stop.order.ocaGroup == tp.order.ocaGroup
        assert stop.order.orderRef == "NTS-EXIT|AAPL|SL"
        assert tp.order.orderRef == "NTS-EXIT|AAPL|TP"

        listed = t.list_exit_orders()
        assert {(o["kind"], o["price"], o["remaining"], o["own"]) for o in listed} == {
            ("SL", 98.46, 74, True), ("TP", 103.4, 74, True)}

    def test_stop_only_has_no_oca_group(self, db, gw):
        t = _trader(db, gw, 10)
        assert t.place_exit_orders("AAPL", 10, stop_price=98.0)["ok"]
        assert len(gw.trades) == 1 and gw.trades[0].order.ocaGroup == ""

    def test_rejected_leg_cancels_the_other(self, db, gw):
        gw.reject_kinds = {"LMT"}
        t = _trader(db, gw, 10)
        res = t.place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        assert res["ok"] is False
        assert "TP" in res["rejected"][0] and "rejected" in res["rejected"][0]
        assert _open(gw) == []          # the accepted stop was cancelled again

    def test_non_us_and_empty_requests_place_nothing(self, db, gw):
        t = _trader(db, gw, 10)
        assert t.place_exit_orders("SAP.XETRA", 5, stop_price=1.0)["ok"] is False
        assert t.place_exit_orders("AAPL", 5)["ok"] is False
        assert gw.trades == []

    def test_modify_keeps_order_id_and_oca(self, db, gw):
        t = _trader(db, gw, 10)
        t.place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        stop = gw.trades[0]
        oid, oca = stop.order.orderId, stop.order.ocaGroup
        assert t.modify_exit_stop("AAPL", 101.234) is True
        assert len(gw.trades) == 2                       # nothing new placed
        assert (stop.order.orderId, stop.order.ocaGroup) == (oid, oca)
        assert stop.order.auxPrice == 101.23
        assert (10, "modify", oid, 101.23) in gw.calls

    def test_modify_without_own_stop_returns_false(self, db, gw):
        _trader(db, gw, 10).place_exit_orders("AAPL", 74, stop_price=98.5)
        other = _trader(db, gw, 11)
        assert other.modify_exit_stop("AAPL", 99.0) is False
        assert gw.trades[0].order.auxPrice == 98.5

    def test_cancel_only_own_orders(self, db, gw):
        owner = _trader(db, gw, 10)
        owner.place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        owner.place_exit_orders("MSFT", 5, stop_price=400.0)
        other = _trader(db, gw, 11)

        assert other.cancel_exit_orders("AAPL") == {"cancelled": 0, "pending": 0, "foreign": 2}
        assert len(_open(gw)) == 3
        assert [o["own"] for o in other.list_exit_orders()] == [False, False, False]

        assert owner.cancel_exit_orders("AAPL") == {"cancelled": 2, "pending": 0, "foreign": 0}
        assert [t.contract.symbol for t in _open(gw)] == ["MSFT"]

    def test_cancel_not_confirmed_is_pending(self, db, gw):
        t = _trader(db, gw, 10)
        t.place_exit_orders("AAPL", 74, stop_price=98.5)
        gw.cancel_sticks = True
        assert t.cancel_exit_orders("AAPL") == {"cancelled": 0, "pending": 1, "foreign": 0}

    def test_orders_without_nts_ref_are_ignored(self, db, gw):
        t = _trader(db, gw, 10)
        from ib_insync import StopOrder
        t._ib.placeOrder(_stock("AAPL"), StopOrder("SELL", 5, 90.0, orderRef="manual"))
        assert t.list_exit_orders() == []
        assert t.cancel_exit_orders() == {"cancelled": 0, "pending": 0, "foreign": 0}
        assert len(_open(gw)) == 1

    def test_global_cancel_removes_foreign_orders(self, db, gw):
        _trader(db, gw, 10).place_exit_orders("AAPL", 74, stop_price=98.5)
        tool = _trader(db, gw, 40)
        tool.global_cancel()
        assert tool.list_exit_orders() == []


class TestStickyClientId:

    def test_sticky_reconnect_returns_to_original_id(self, db, gw):
        t = _trader(db, gw, 10, sticky=True)
        t._client_id = 11                      # an earlier reconnect drifted
        assert t.reconnect() is True
        assert t.client_id == 10

    def test_default_reconnect_keeps_last_id(self, db, gw):
        t = _trader(db, gw, 1)
        t._client_id = 2
        assert t.reconnect() is True
        assert t.client_id == 2


# ── Recording fills of resting orders ────────────────────────────────────

class TestRecordFills:

    def test_stop_fill_is_recorded_once(self, db, gw):
        _open_position(db, gw)
        t = _trader(db, gw, 10)
        t.place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        gw.fill("AAPL", "SL", 98.42)

        rows = t.record_exit_fills(lambda _t: "Combined")
        assert len(rows) == 1
        r = rows[0]
        assert (r["kind"], r["shares"], r["price"], r["level"]) == ("SL", 74, 98.42, 98.5)
        assert r["position_closed"] is True
        assert r["pnl"] == round((98.42 - 100.0) * 74, 2)

        hist = _history(db)
        sell = hist[-1]
        assert (sell["action"], sell["shares"], sell["price"]) == ("SELL", 74, 98.42)
        assert sell["strategy"] == "Combined"
        assert sell["intended_price"] == 98.5       # the stop level → slippage
        assert sell["fill_status"] == "filled"
        assert sell["commission"] == 1.0
        assert sell["broker_order_id"] == gw.trades[0].order.orderId
        assert db.get_portfolio_position("AAPL") is None

        # second read of the same executions (next cycle, daemon restart)
        assert t.record_exit_fills() == []
        assert len(_history(db)) == len(hist)

    def test_commission_correction_is_not_a_new_fill(self, db, gw):
        _open_position(db, gw)
        t = _trader(db, gw, 10)
        t.place_exit_orders("AAPL", 74, stop_price=98.5)
        fill = gw.fill("AAPL", "SL", 98.42)
        assert len(t.record_exit_fills()) == 1
        fill.execution.execId = fill.execution.execId[:-2] + "02"   # IBKR revision
        assert t.record_exit_fills() == []

    def test_partial_fill_keeps_position_open(self, db, gw):
        _open_position(db, gw)
        t = _trader(db, gw, 10)
        t.place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        gw.fill("AAPL", "TP", 103.4, shares=30)
        rows = t.record_exit_fills()
        assert rows[0]["position_closed"] is False and rows[0]["kind"] == "TP"
        assert db.get_portfolio_position("AAPL")["shares"] == 44

    def test_failed_write_releases_the_claim(self, db, gw):
        _open_position(db, gw)
        t = _trader(db, gw, 10)
        t.place_exit_orders("AAPL", 74, stop_price=98.5)
        gw.fill("AAPL", "SL", 98.42)
        with patch.object(db, "log_trade_history", side_effect=RuntimeError("db down")):
            with pytest.raises(RuntimeError):
                t.record_exit_fills()
        assert len(t.record_exit_fills()) == 1     # retried on the next cycle

    def test_fills_of_other_orders_are_left_alone(self, db, gw):
        t = _trader(db, gw, 10)
        ex = SimpleNamespace(execId="a.b.01.01", orderRef="", side="SLD", shares=5.0,
                             price=10.0, orderId=1, permId=1, time="t")
        gw.executions.append((10, SimpleNamespace(execution=ex, commissionReport=None)))
        assert t.record_exit_fills() == []
        assert _history(db) == []


# ── A market SELL releases the resting orders first ──────────────────────

class TestSellInterplay:

    def test_session_sell_cancels_owner_orders_before_selling(self, db, gw):
        _open_position(db, gw)
        owner = _trader(db, gw, 10)
        owner.place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        exit_orders.register_owner(owner)
        session = _trader(db, gw, 1)

        res = session.track_trade("AAPL", "SELL", 74, 100.0)
        assert res["trade_id"]
        verbs = [(c[0], c[1]) for c in gw.calls if c[1] in ("cancel", "place")][-3:]
        assert verbs == [(10, "cancel"), (10, "cancel"), (1, "place")]
        assert _open(gw) == []
        assert exit_orders.is_held("AAPL") is False      # released after the fill

    def test_buy_does_not_touch_exit_orders(self, db, gw):
        owner = _trader(db, gw, 10)
        owner.place_exit_orders("AAPL", 74, stop_price=98.5)
        exit_orders.register_owner(owner)
        _trader(db, gw, 1).track_trade("AAPL", "BUY", 5, 100.0)
        assert len(_open(gw, "AAPL")) == 1
        assert exit_orders.is_held("AAPL") is False

    def test_stuck_sell_keeps_the_hold(self, db, gw):
        _open_position(db, gw)
        owner = _trader(db, gw, 10)
        exit_orders.register_owner(owner)
        session = _trader(db, gw, 1)
        session._ib.market_fill = False
        res = session.track_trade("AAPL", "SELL", 74, 100.0)
        assert res["outcome"] == "stuck"
        assert exit_orders.is_held("AAPL") is True

    def test_owner_own_sell_cancels_directly(self, db, gw):
        _open_position(db, gw)
        owner = _trader(db, gw, 10)
        owner.place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        exit_orders.register_owner(owner)
        assert owner.track_trade("AAPL", "SELL", 74, 100.0)["trade_id"]
        assert _open(gw) == []

    def test_cancel_failure_never_blocks_the_sell(self, db, gw):
        _open_position(db, gw)
        owner = _trader(db, gw, 10)
        exit_orders.register_owner(owner)
        session = _trader(db, gw, 1)
        with patch.object(owner, "cancel_exit_orders", side_effect=TimeoutError("x")):
            assert session.track_trade("AAPL", "SELL", 74, 100.0)["trade_id"]

    def test_without_owner_nothing_is_held(self, db, gw):
        _open_position(db, gw)
        _trader(db, gw, 1).track_trade("AAPL", "SELL", 74, 100.0)
        assert exit_orders.is_held("AAPL") is False

    def test_hold_expires(self):
        exit_orders.hold("AAPL", 0.01)
        assert exit_orders.is_held("aapl") is True
        time.sleep(0.02)
        assert exit_orders.is_held("AAPL") is False


# ── PositionManager policy ───────────────────────────────────────────────

class _PM:
    """PositionManager on a real IBKRTrader + FakeGateway + sqlite."""

    def __init__(self, db, gw, *, client_id=10, on=True, monkeypatch=None):
        if on:
            monkeypatch.setenv("BROKER_EXIT_ORDERS", "true")
        self.gw, self.db = gw, db
        self.trader = _trader(db, gw, client_id, sticky=True)
        self.notifier = MagicMock()
        self.pm = PositionManager(trader=self.trader, notifier=self.notifier, db=db)
        self.price: dict[str, float | None] = {}
        self._patch = patch.object(
            self.pm, "_fetch_current_price", side_effect=lambda t: self.price.get(t))
        self._patch.start()

    def cycle(self):
        return self.pm._check_all_positions()

    def alerts(self):
        return [c.args[0] for c in self.notifier.send_price_alert.call_args_list]

    def stop_order(self, ticker="AAPL"):
        return next(t for t in _open(self.gw, ticker) if t.order.orderType == "STP")

    def close(self):
        self._patch.stop()


@pytest.fixture
def pm(db, gw, monkeypatch):
    h = _PM(db, gw, monkeypatch=monkeypatch)
    yield h
    h.close()


def _events(db):
    with sqlite3.connect(db.db_path) as c:
        return [r[0] for r in c.execute(
            "SELECT bull_case FROM signal_events WHERE strategy='PositionManager' ORDER BY id")]


class TestPositionManagerBrokerMode:

    def test_first_cycle_places_orders_once(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 100.5
        pm.cycle()
        assert {(t.order.orderType, t.order.totalQuantity) for t in _open(gw)} == {
            ("STP", 74), ("LMT", 74)}
        assert pm.stop_order().order.auxPrice == 98.5
        assert sum("Exit orders at IBKR: AAPL 74 sh" in a for a in pm.alerts()) == 1
        assert exit_orders.owner() is pm.trader

        n_calls = len(gw.calls)
        pm.cycle()
        pm.cycle()
        assert len(gw.calls) == n_calls            # nothing placed, changed, cancelled
        assert len(pm.alerts()) == 1

    def test_orders_are_placed_without_a_price(self, db, gw, pm):
        """A stale yfinance feed must not leave a position without a stop."""
        _open_position(db, gw)
        pm.price["AAPL"] = None
        pm.cycle()
        assert len(_open(gw, "AAPL")) == 2

    def test_no_market_sell_while_stop_rests_at_broker(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        pm.price["AAPL"] = 97.0        # yfinance print below the stop
        assert pm.cycle() == []
        assert [c for c in gw.calls if c[1] == "place" and c[2] == "MKT"] == []
        assert "AAPL" in gw.positions

    def test_trailing_raises_the_broker_stop_and_never_lowers_it(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        oid = pm.stop_order().order.orderId

        pm.price["AAPL"] = 103.0       # +3 % → trail = max(101.00, 100.94)
        res = pm.cycle()
        assert res and res[0]["action"] == "trailing_update"
        assert pm.stop_order().order.auxPrice == 101.0
        assert pm.stop_order().order.orderId == oid          # modified, not replaced

        pm.price["AAPL"] = 106.0       # trail = 103.88
        pm.cycle()
        assert pm.stop_order().order.auxPrice == 103.88

        pm.price["AAPL"] = 104.5       # falls back, still above the stop
        pm.cycle()
        assert pm.stop_order().order.auxPrice == 103.88
        assert db.get_trailing_stops()["AAPL"] == pytest.approx(103.88)

    def test_stop_fill_at_broker_is_booked_and_announced(self, db, gw, pm):
        _open_position(db, gw)
        from execution.portfolio_manager import delete_position_meta
        with sqlite3.connect(db.db_path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS position_metadata "
                      "(ticker TEXT PRIMARY KEY, strategy TEXT)")
            c.execute("INSERT INTO position_metadata VALUES ('AAPL', 'Momentum')")
        pm.price["AAPL"] = 100.0
        pm.cycle()

        gw.fill("AAPL", "SL", 98.40)   # IBKR: stop triggers, OCA cancels the TP
        res = pm.cycle()

        assert res == [{"ticker": "AAPL", "action": "stop_loss", "price": 98.4,
                        "pnl_pct": pytest.approx(-1.6), "source": "broker_order",
                        "trade_id": _history(db)[-1]["id"]}]
        sell = _history(db)[-1]
        assert (sell["action"], sell["shares"], sell["price"], sell["strategy"]) == (
            "SELL", 74, 98.4, "Combined")
        assert any("Stop-loss hit: AAPL -1.6%" in a for a in pm.alerts())
        assert "stop_loss_triggered at $98.50" in _events(db)   # re-entry lock format
        assert db.get_portfolio_position("AAPL") is None
        assert _open(gw) == []
        with sqlite3.connect(db.db_path) as c:
            assert c.execute("SELECT COUNT(*) FROM position_metadata").fetchone()[0] == 0
        assert delete_position_meta(db.db_path, "AAPL") == 0

        # a later cycle does not book it again
        assert pm.cycle() == []
        assert len([h for h in _history(db) if h["action"] == "SELL"]) == 1

    def test_take_profit_fill_at_broker(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        gw.fill("AAPL", "TP", 103.4)
        res = pm.cycle()
        assert res[0]["action"] == "take_profit"
        assert any("Take-profit hit: AAPL +3.4%" in a for a in pm.alerts())
        assert "take_profit_triggered at $103.40" in _events(db)

    def test_quantity_change_replaces_the_orders(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        gw.positions["AAPL"] = (50, 100.0)         # a session sold 24 shares
        pm.cycle()
        assert {(t.order.orderType, t.order.totalQuantity) for t in _open(gw)} == {
            ("STP", 50), ("LMT", 50)}
        assert len([t for t in gw.trades if t.orderStatus.status == "Cancelled"]) == 2

    def test_unconfirmed_cancel_waits_instead_of_doubling(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        gw.positions["AAPL"] = (50, 100.0)
        gw.cancel_sticks = True
        pm.cycle()
        assert len([c for c in gw.calls if c[1] == "place"]) == 2   # no second pair

    def test_orphan_orders_are_cancelled(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        del gw.positions["AAPL"]                   # closed elsewhere, orders left
        pm.cycle()
        assert _open(gw) == []
        assert any("Exit orders removed: AAPL" in a for a in pm.alerts())

    def test_failed_position_query_never_cancels(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        with patch.object(pm.trader, "get_portfolio", side_effect=TimeoutError("gw")):
            pm.cycle()
        assert len(_open(gw, "AAPL")) == 2
        # cached list empty but the Gateway still reports the shares
        with patch.object(pm.trader, "get_portfolio", return_value=[]):
            pm.cycle()
        assert len(_open(gw, "AAPL")) == 2

    def test_unreadable_orders_do_nothing(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 97.0
        with patch.object(pm.trader, "list_exit_orders", side_effect=TimeoutError("gw")):
            assert pm.cycle() == []
        assert gw.calls == []

    def test_rejected_orders_fall_back_to_the_loop(self, db, gw, pm):
        _open_position(db, gw)
        gw.reject_kinds = {"STP"}
        pm.price["AAPL"] = 100.0
        pm.cycle()
        assert _open(gw) == []
        assert sum("EXIT ORDERS REJECTED: AAPL" in a for a in pm.alerts()) == 1

        places = len([c for c in gw.calls if c[1] == "place"])
        pm.cycle()                                  # inside the retry pause
        assert len([c for c in gw.calls if c[1] == "place"]) == places
        assert sum("EXIT ORDERS REJECTED" in a for a in pm.alerts()) == 1

        pm.price["AAPL"] = 98.0                     # below the stop → loop sells
        res = pm.cycle()
        assert res[0]["action"] == "stop_loss"
        assert "AAPL" not in gw.positions

        # after the pause the next position gets orders again
        gw.reject_kinds = set()
        _open_position(db, gw, ticker="MSFT", shares=5, entry=400.0, stop=394.0, tp=412.0)
        pm.price["MSFT"] = 400.0
        pm.cycle()
        assert len(_open(gw, "MSFT")) == 2

    def test_retry_after_pause(self, db, gw, pm):
        _open_position(db, gw)
        gw.reject_kinds = {"STP"}
        pm.price["AAPL"] = 100.0
        pm.cycle()
        gw.reject_kinds = set()
        pm.pm._exit_retry_at["AAPL"] = time.monotonic() - 1
        pm.cycle()
        assert len(_open(gw, "AAPL")) == 2

    def test_sell_in_flight_places_nothing(self, db, gw, pm):
        _open_position(db, gw)
        exit_orders.hold("AAPL", 60)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        assert gw.trades == []
        exit_orders.release_hold("AAPL")
        pm.cycle()
        assert len(_open(gw)) == 2

    def test_position_without_levels_gets_no_orders(self, db, gw, pm):
        gw.positions["AAPL"] = (10, 100.0)          # no BUY row → no stop / TP
        pm.price["AAPL"] = 100.0
        pm.cycle()
        assert gw.trades == []

    def test_levels_survive_a_partial_sell(self, db, gw, pm):
        """The newest trade row is a SELL — the entry's levels still apply."""
        _open_position(db, gw)
        db.log_trade_history("AAPL", "SELL", 24, 101.0)
        gw.positions["AAPL"] = (50, 100.0)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        assert {(t.order.orderType, t.order.totalQuantity) for t in _open(gw)} == {
            ("STP", 50), ("LMT", 50)}
        assert pm.stop_order().order.auxPrice == 98.5

    def test_orders_without_known_levels_are_removed(self, db, gw, pm):
        gw.positions["AAPL"] = (10, 100.0)          # no BUY row
        pm.trader.place_exit_orders("AAPL", 74, stop_price=98.5)
        pm.price["AAPL"] = 100.0
        pm.cycle()
        assert _open(gw) == []

    def test_modify_not_taking_effect_is_reported_once(self, db, gw, pm):
        _open_position(db, gw)
        pm.price["AAPL"] = 103.0
        pm.cycle()                                   # placed at the trailed stop 101.00
        assert pm.stop_order().order.auxPrice == 101.0
        pm.price["AAPL"] = 106.0
        with patch.object(pm.trader, "modify_exit_stop", return_value=False):
            for _ in range(5):
                pm.cycle()
        assert sum("STOP NOT RAISED: AAPL" in a for a in pm.alerts()) == 1
        pm.cycle()
        assert pm.stop_order().order.auxPrice == 103.88


class TestForeignOrders:

    def test_orders_of_another_client_are_left_alone(self, db, gw, monkeypatch):
        _open_position(db, gw)
        _trader(db, gw, 10).place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        h = _PM(db, gw, client_id=10, monkeypatch=monkeypatch)
        h.trader._client_id = 11                    # monitor came back as 11
        h.trader._ib.client.clientId = 11
        try:
            h.price["AAPL"] = 97.0
            assert h.cycle() == []
            assert sum("EXIT ORDERS OF ANOTHER CLIENT: AAPL" in a for a in h.alerts()) == 1
            assert [c for c in gw.calls if c[1] == "place" and c[0] == 11] == []
            # the sticky reconnect got clientId 10 back → orders are ours again
            assert h.trader.client_id == 10
            h.price["AAPL"] = 103.0
            h.cycle()
            assert h.stop_order().order.auxPrice == 101.0
            assert sum("ANOTHER CLIENT" in a for a in h.alerts()) == 1
        finally:
            h.close()

    def test_foreign_orphans_raise_an_alarm(self, db, gw, monkeypatch):
        _trader(db, gw, 12).place_exit_orders("AAPL", 74, stop_price=98.5)
        h = _PM(db, gw, monkeypatch=monkeypatch)
        try:
            h.cycle()
            h.cycle()
            assert sum("ORPHAN EXIT ORDERS: AAPL" in a for a in h.alerts()) == 1
            assert len(_open(gw)) == 1
        finally:
            h.close()


class TestSwitchOff:

    def test_off_cancels_leftovers_once_and_loop_sells(self, db, gw, monkeypatch):
        _open_position(db, gw)
        _trader(db, gw, 10).place_exit_orders("AAPL", 74, stop_price=98.5, take_profit=103.4)
        h = _PM(db, gw, on=False, monkeypatch=monkeypatch)
        try:
            assert exit_orders.owner() is None
            h.price["AAPL"] = 100.0
            h.cycle()
            assert _open(gw) == []
            assert sum("BROKER_EXIT_ORDERS is off: 2" in a for a in h.alerts()) == 1
            n = len(gw.calls)
            h.cycle()
            assert len(gw.calls) == n               # cleanup runs once

            h.price["AAPL"] = 98.0
            res = h.cycle()
            assert res[0]["action"] == "stop_loss"
            assert "AAPL" not in gw.positions
        finally:
            h.close()

    def test_mock_trader_never_enters_broker_mode(self, monkeypatch):
        monkeypatch.setenv("BROKER_EXIT_ORDERS", "true")
        trader = MagicMock()
        trader.get_portfolio.return_value = []
        pm = PositionManager(trader=trader, db=MagicMock())
        assert pm._broker_exits is False
        pm._check_all_positions()
        trader.list_exit_orders.assert_not_called()
        trader.cancel_exit_orders.assert_not_called()

    def test_stop_unregisters_owner(self, db, gw, monkeypatch):
        h = _PM(db, gw, monkeypatch=monkeypatch)
        try:
            assert exit_orders.owner() is h.trader
            h.pm.stop()
            assert exit_orders.owner() is None
        finally:
            h.close()


class TestPostCloseGrace:

    def test_grace_window_after_the_close(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        ny = ZoneInfo("America/New_York")
        import monitoring.position_manager as pmod

        def at(h, m):
            class _DT(datetime):
                @classmethod
                def now(cls, tz=None):
                    return datetime(2026, 12, 10, h, m, tzinfo=ny)
            return patch.object(pmod, "datetime", _DT)

        with at(15, 59):
            assert PositionManager._is_post_close_grace() is False
        with at(16, 0):
            assert PositionManager._is_post_close_grace() is True
        with at(16, 14):
            assert PositionManager._is_post_close_grace() is True
        with at(16, 15):
            assert PositionManager._is_post_close_grace() is False


class TestTool:

    def test_listing_marks_missing_positions_and_stops(self):
        from scripts.exit_orders import format_orders
        orders = [
            {"ticker": "AAPL", "kind": "SL", "remaining": 74, "price": 98.5,
             "status": "PreSubmitted", "client_id": 10, "order_id": 5},
            {"ticker": "MSFT", "kind": "TP", "remaining": 5, "price": 412.0,
             "status": "Submitted", "client_id": 11, "order_id": 6},
        ]
        lines = format_orders(orders, {"AAPL": 74.0, "JPM": 3.0})
        assert "NO POSITION" not in lines[0] and "clientId=10" in lines[0]
        assert "NO POSITION" in lines[1]
        assert lines[2].startswith("JPM") and "NO stop order" in lines[2]
        assert format_orders([], {})[0] == "no NTS exit orders open at IBKR"

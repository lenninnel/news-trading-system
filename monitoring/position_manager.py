"""
PositionManager — continuous intraday stop-loss and trailing-stop monitor.

Runs as a background thread during the US regular session (09:30 to the
close in New York, per data.market_calendar).  Every 60 seconds it looks
at each open position.

Two modes (``BROKER_EXIT_ORDERS``, see execution/exit_orders.py):

* off — the loop itself is the stop: it reads a yfinance price and sends
  a market SELL below the stop-loss or above the take-profit;
* on (B5, 2026-12-10) — stop-loss and take-profit rest at IBKR as a GTC
  OCA pair.  The loop is the safety net around them: it places missing
  orders, raises the stop order when the trailing rule moves, records
  the fills of these orders, and removes orders without a position.  It
  sells at market itself only for a position whose orders IBKR rejected.

The trailing rule is the same in both modes: once a position is up more
than 2 %, the stop follows the price and locks in at least 1 %.

Decisions are logged to ``signal_events`` via :class:`SignalLogger` and
Telegram alerts are sent for every triggered action.

Integration
-----------
Started by :class:`DailyScheduler` in ``scheduler/daily_runner.py``::

    pm = PositionManager(trader=trader, notifier=tg)
    pm.start()   # non-blocking — runs in a daemon thread
    ...
    pm.stop()    # graceful shutdown
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

# US market hours expressed in exchange-local time so DST is handled
# automatically. Previously the constants were hardcoded UTC (14:30-21:00),
# which is correct only during EST (winter); during EDT (March-November)
# the NYSE opens at 13:30 UTC, so the monitor was skipping the first
# hour of every summer trading day.
_NY_TZ = ZoneInfo("America/New_York")
from data.market_calendar import is_us_trading_day, us_rth_close  # noqa: E402
from execution import exit_orders  # noqa: E402
_MARKET_OPEN_LOCAL = (9, 30)    # 9:30 AM ET
# Close comes from the calendar per day: 16:00 ET, or 13:00 ET on a NYSE
# early-close day (data.market_calendar.us_rth_close, 2026-09-23).  Before
# that the monitor treated the Friday after Thanksgiving / Dec 24 as a
# full session and would have escalated "stale feed" alerts for three
# hours on a closed market.

# Trailing-stop parameters
_TRAILING_ACTIVATION_PCT = 2.0   # position must be up >2% to activate
_TRAILING_LOCK_PCT = 1.0         # trail locks in at least 1% gain

# Evaluability guard: newest 1-minute bar must be at most this old for
# the price to be usable in exit evaluation. A frozen yfinance feed keeps
# returning the same last bar forever, which would silently disable every
# stop/TP/trailing exit — better to skip the ticker (fail closed) than to
# evaluate exits against a stale price.
_MAX_BAR_AGE_MINUTES = 5
# STALE FEED alerting cadence (2026-09-08): one Telegram message when a
# ticker's feed turns stale during RTH, then one reminder every
# _STALE_REALERT_MINUTES while it stays stale, one recovery line when a
# fresh bar returns.  Every stale poll still writes a journal WARNING.
# Before this the alert fired on every 60 s poll (Labor Day 2026-09-07:
# several hundred messages for six tickers on a closed market).
_STALE_REALERT_MINUTES = 60

# Consecutive market-hours cycles without a broker connection before the
# outage is escalated to Telegram (3 × 60s = ~3 minutes).
_RECONNECT_ALERT_AFTER = 3

# Broker account snapshot cadence during RTH (2026-09-23): every cycle
# would be 390 rows/day for nothing — cash only moves on a fill.  Five
# minutes keeps the read-only portfolio view (analytics/portfolio_view.py)
# within one poll of a stop-loss exit.
_ACCOUNT_SNAPSHOT_INTERVAL_S = 300.0

# Stuck-order cooldown: after a stop/TP SELL hits IBKR's STOP_MAX_WAIT and
# is left in flight, we don't want to evaluate the same position again on
# the next 60s cycle (which would submit a duplicate order). Wait this
# many seconds before re-evaluating so the original has a chance to fill
# or be cleared manually.
_STUCK_ORDER_COOLDOWN_S = 600.0

# --- Resting exit orders at IBKR (B5) ---------------------------------
# After IBKR rejected a stop / take-profit pair, wait this long before
# placing it again; until then the 60 s loop guards the position itself.
_EXIT_RETRY_S = 600.0
# A raised stop that still shows its old price after this many cycles is
# reported once.
_EXIT_MODIFY_ALERT_AFTER = 3
# Minimum gap between attempts to get the original clientId back when the
# resting orders belong to it and the monitor is connected under another.
_EXIT_RECLAIM_INTERVAL_S = 300.0
# After the close the loop keeps looking for fills of the resting orders
# for this long, so an exit in the last minute is recorded the same day.
_EXIT_POST_CLOSE_GRACE_MIN = 15
# Prices are compared in cents.
_EXIT_PRICE_TOL = 0.005


class PositionManager:
    """
    Background thread that monitors open positions every 60 seconds.

    Args:
        trader:    Broker instance (PaperTrader, AlpacaTrader, or IBKRTrader).
        notifier:  Optional TelegramNotifier for alerts.
        db:        Optional Database for signal logging.
        interval:  Seconds between checks (default 60).
    """

    def __init__(
        self,
        trader: Any,
        notifier: Any | None = None,
        db: Any | None = None,
        interval: int = 60,
    ) -> None:
        self._trader = trader
        self._notifier = notifier
        self._interval = interval
        self._shutdown = threading.Event()
        self._thread: threading.Thread | None = None

        # Trailing stops: ticker → current trailing stop price.
        # Primary working state is this in-memory dict; the DB
        # (portfolio_positions.trailing_stop column) is the persistence
        # layer used to survive daemon restarts. Rehydrated below.
        self._trailing_stops: dict[str, float] = {}

        # Stuck-order cooldown: ticker → monotonic timestamp of the most
        # recent ORDER STUCK alert. While a ticker is in cooldown, we
        # skip evaluation so we don't submit a duplicate SELL on top of
        # the in-flight one (which IBKR did not cancel for us).
        self._stuck_orders: dict[str, float] = {}

        # Stale-feed streaks: ticker → consecutive stale price polls.
        # Reset to 0 on any fresh bar. One stale poll is noise, ten in a
        # row is a dead feed — the streak is carried in both the journal
        # line and the Telegram escalation so severity is readable.
        self._stale_streaks: dict[str, int] = {}
        # Stale-feed alert state: ticker → monotonic time of the last
        # Telegram escalation. Present = an outage alert is outstanding
        # for that ticker (recovery line owed when a fresh bar returns).
        self._stale_alerted_at: dict[str, float] = {}

        # Broker-connection outage tracking: consecutive cycles in which
        # the trader could not be (re)connected during market hours. One
        # failed reconnect is a Gateway hiccup; several in a row means no
        # stop-loss is enforced — that is alerted once per outage, and
        # the recovery is alerted once so the channel shows the full arc.
        self._reconnect_failures: int = 0
        self._reconnect_alerted: bool = False

        # Exit orders IBKR cancelled/rejected: ticker → alerted flag so a
        # rejected stop-loss SELL is reported once per ticker, not every
        # 60s retry cycle. Cleared when a SELL for that ticker fills.
        self._exit_rejected_alerted: set[str] = set()

        # --- Resting exit orders at IBKR (B5) ---
        # True only for a real IBKR trader with the operator switch on.
        self._can_exit_orders: bool = (
            getattr(trader, "supports_exit_orders", False) is True
        )
        self._broker_exits: bool = self._can_exit_orders and exit_orders.enabled()
        # Set by _get_open_positions: the broker answered the position
        # query this cycle.  An empty list from a failed query must never
        # be read as "no positions" (orders would be cancelled as orphans).
        self._positions_ok: bool = False
        # ticker → monotonic time of the next placement attempt after a
        # rejection; presence also means the rejection was alerted.
        self._exit_retry_at: dict[str, float] = {}
        # ticker → cycles in which a raised stop was not yet visible.
        self._exit_modify_tries: dict[str, int] = {}
        # tickers / orphans already reported (once per occurrence).
        self._exit_foreign_alerted: set[str] = set()
        self._exit_orphan_alerted: set[str] = set()
        self._exit_read_failures: int = 0
        self._last_reclaim_attempt: float = float("-inf")
        # Switch off: cancel what an earlier run left at the broker, once.
        self._exit_cleanup_done: bool = False
        if self._broker_exits:
            exit_orders.register_owner(trader)
            log.info("PositionManager: exit orders rest at IBKR (BROKER_EXIT_ORDERS on)")

        # Signal logger for audit trail
        from analytics.signal_logger import SignalLogger
        self._signal_logger = SignalLogger(db=db)

        # monotonic time of the last account snapshot (see _snapshot_account)
        # -inf, not 0.0: time.monotonic() counts from host boot, so 0.0
        # suppressed the first snapshot for the first 5 min after a reboot
        # (2026-11-02).
        self._last_account_snapshot: float = float("-inf")

        # Direct DB handle so we can mark-to-market portfolio_positions every
        # cycle. Without this the EOD P&L summary reads stale current_value
        # (IBKRTrader.get_portfolio() writes 0 to current_value because IB
        # paper feeds don't include market prices).
        self._db = db

        # Rehydrate trailing stops from DB. Before 2026-05-12 the dict
        # was wiped on every restart, so any locked-in gain disappeared
        # until the next 60s cycle re-established the trail at the new
        # (lower) price. Best-effort — a DB error here is non-fatal;
        # the monitor simply re-trails on the next cycle.
        try:
            db_for_read = self._db
            if db_for_read is None:
                from storage.database import Database
                db_for_read = Database()
                self._db = db_for_read
            persisted = db_for_read.get_trailing_stops()
            if persisted:
                self._trailing_stops.update(persisted)
                log.info(
                    "PositionManager rehydrated %d trailing stop(s): %s",
                    len(persisted),
                    {t: f"${p:.2f}" for t, p in persisted.items()},
                )
            else:
                log.info("PositionManager rehydrate: no persisted trailing stops")
        except Exception as exc:
            log.warning(
                "PositionManager trailing-stop rehydrate failed (non-fatal): %s",
                exc,
            )

    # ------------------------------------------------------------------
    # Thread lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the monitor in a daemon thread."""
        if self._thread and self._thread.is_alive():
            log.warning("PositionManager already running")
            return
        self._shutdown.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="PositionManager",
            daemon=True,
        )
        self._thread.start()
        log.info("PositionManager started (interval=%ds)", self._interval)

    def stop(self) -> None:
        """Signal the thread to stop and wait for it to finish."""
        self._shutdown.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)
            log.info("PositionManager stopped")
        # The resting orders stay at IBKR on purpose — they are the
        # protection while the daemon is down.
        exit_orders.unregister_owner(self._trader)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        """Sleep-check loop that runs during US market hours.

        Every exception that could possibly escape from a cycle is
        caught here and logged as a warning — the position manager is
        a best-effort monitor and MUST NEVER crash the daemon, even
        when IB Gateway times out or the broker connection flaps.
        """
        log.info("PositionManager thread started")
        while not self._shutdown.is_set():
            # Belt-and-suspenders: wrap the whole cycle (market hours
            # check + position check + sleep) so a TimeoutError or any
            # other stray exception can never kill this thread.
            try:
                if not self._is_market_hours():
                    if self._broker_exits and self._is_post_close_grace():
                        self._record_exit_fills_after_close()
                    self._shutdown.wait(timeout=self._interval)
                    continue

                try:
                    self._check_all_positions()
                except TimeoutError as exc:
                    log.warning(
                        "PositionManager: request timed out (non-fatal): %s",
                        exc,
                    )
                except Exception as exc:
                    log.warning(
                        "PositionManager cycle error (non-fatal): %s", exc,
                    )

                self._shutdown.wait(timeout=self._interval)
            except Exception as exc:
                # Absolute safety net — nothing should escape _run_loop.
                log.warning(
                    "PositionManager thread-level error (swallowed): %s", exc,
                )
                self._shutdown.wait(timeout=self._interval)

        log.info("PositionManager thread exiting")

    # ------------------------------------------------------------------
    # Market hours check
    # ------------------------------------------------------------------

    @staticmethod
    def _is_market_hours() -> bool:
        """True during the US regular session: a trading day (weekday that
        is not a full-day NYSE holiday, per data.market_calendar) between
        9:30 and that day's close (16:00, or 13:00 on an early-close day)
        America/New_York."""
        now = datetime.now(_NY_TZ)
        if now.weekday() >= 5 or not is_us_trading_day(now.date()):
            return False

        now_minutes = now.hour * 60 + now.minute
        open_minutes = _MARKET_OPEN_LOCAL[0] * 60 + _MARKET_OPEN_LOCAL[1]
        close = us_rth_close(now.date())
        close_minutes = close.hour * 60 + close.minute
        return open_minutes <= now_minutes < close_minutes

    @staticmethod
    def _is_post_close_grace() -> bool:
        """True in the first minutes after the close of a US trading day."""
        now = datetime.now(_NY_TZ)
        if now.weekday() >= 5 or not is_us_trading_day(now.date()):
            return False
        close = us_rth_close(now.date())
        close_minutes = close.hour * 60 + close.minute
        now_minutes = now.hour * 60 + now.minute
        return close_minutes <= now_minutes < close_minutes + _EXIT_POST_CLOSE_GRACE_MIN

    # ------------------------------------------------------------------
    # Position checking
    # ------------------------------------------------------------------

    def _check_all_positions(self) -> list[dict]:
        """Iterate open positions and apply stop/profit/trailing logic."""
        log.info("PM heartbeat: _check_all_positions ENTRY")
        positions = self._get_open_positions()
        tickers = [p["ticker"] for p in positions]
        log.info("PM heartbeat: cycle running, %d positions to evaluate: %s",
                 len(positions), tickers)

        # B5: fills of the resting orders first (a position that IBKR just
        # closed is no longer in `positions`), then the orders themselves.
        results: list[dict] = []
        exit_state: dict[str, list[dict]] | None = None
        if self._positions_ok:
            if self._broker_exits:
                results.extend(self._process_exit_fills())
                exit_state = self._load_exit_orders()
            elif self._can_exit_orders:
                self._cleanup_exit_orders_once()

        if not positions:
            if exit_state:
                self._cancel_orphan_exit_orders(exit_state, positions)
            # Still take the account snapshot (cash after the last exit
            # must be current) — it is the only work left this cycle.
            self._snapshot_account()
            log.info("PM heartbeat: _check_all_positions EXIT (no positions)")
            return results

        for pos in positions:
            ticker = pos["ticker"]
            log.info("PM heartbeat: [%s] fetching price (sl=%s tp=%s)",
                     ticker, pos.get("stop_loss"), pos.get("take_profit"))
            current_price = self._fetch_current_price(ticker)
            if self._broker_exits:
                # The orders at IBKR do not depend on our price feed:
                # keep them in shape even when yfinance is stale.
                result = self._manage_position_at_broker(
                    pos, current_price, exit_state)
                log.info("PM heartbeat: [%s] broker-exit result=%s", ticker, result)
                if result:
                    results.append(result)
                continue
            if current_price is None:
                log.warning("No price for %s — skipping", ticker)
                continue
            log.info("PM heartbeat: [%s] price fetched = $%.2f", ticker, current_price)

            # Mark-to-market: persist live current_value so the EOD P&L
            # summary and dashboard see real numbers. Best-effort — never
            # block stop-loss evaluation if the DB write fails.
            self._mark_to_market(ticker, pos.get("shares", 0),
                                 pos.get("avg_price", 0), current_price)

            log.info("PM heartbeat: [%s] evaluating px=$%.2f sl=%s tp=%s",
                     ticker, current_price, pos.get("stop_loss"),
                     pos.get("take_profit"))
            result = self._evaluate_position(pos, current_price)
            log.info("PM heartbeat: [%s] eval result=%s", ticker, result)
            if result:
                results.append(result)

        if exit_state:
            self._cancel_orphan_exit_orders(exit_state, positions)

        # Broker account snapshot (cash, NetLiq, previous-day equity) for
        # the read-only portfolio view — AFTER the stop loop: get_account()
        # goes through the IB loop with a 15 s timeout and must never delay
        # a stop-loss evaluation.
        self._snapshot_account()

        log.info("PM heartbeat: _check_all_positions EXIT (results=%d)", len(results))
        return results

    def _mark_to_market(
        self,
        ticker: str,
        shares: int,
        avg_price: float,
        current_price: float,
    ) -> None:
        """Write the live mark (price, source, time) and current_value.

        Runs once per ticker per 60s cycle during market hours.  This is
        the SAME price the stop/trailing evaluation below uses, so the
        portfolio view shows positions at the price the exits are judged
        on.  Since 2026-09-23 the mark survives the broker sync
        (Database.sync_portfolio_position keeps mark_*), so outside RTH
        the view carries the last RTH mark instead of the entry price.
        """
        if shares <= 0 or current_price <= 0:
            return
        try:
            db = self._db
            if db is None:
                from storage.database import Database
                db = Database()
                self._db = db
            db.mark_portfolio_position(
                ticker=ticker, shares=shares, avg_price=avg_price,
                price=current_price, source="yfinance_1m",
            )
        except Exception as exc:
            log.warning(
                "Mark-to-market write failed for %s (non-fatal): %s",
                ticker, exc,
            )

    def _snapshot_account(self) -> None:
        """Record the broker's account values at most every
        _ACCOUNT_SNAPSHOT_INTERVAL_S seconds (best-effort, never raises).

        The API / MCP processes have no broker connection; this row is
        where they read cash and the previous-close equity from.
        """
        if time.monotonic() - self._last_account_snapshot < _ACCOUNT_SNAPSHOT_INTERVAL_S:
            return
        get_account = getattr(self._trader, "get_account", None)
        if get_account is None:
            return
        try:
            account = get_account() or {}
            net_liq = float(account.get("portfolio_value") or 0.0)
            if net_liq <= 0:
                log.warning("PM account snapshot: broker returned no NetLiquidation — not recorded")
                return
            db = self._db
            if db is None:
                from storage.database import Database
                db = Database()
                self._db = db
            db.record_account_snapshot(
                net_liquidation=net_liq,
                total_cash=account.get("cash"),
                gross_position_value=account.get("gross_position_value"),
                prev_day_equity=account.get("prev_day_equity"),
                buying_power=account.get("buying_power"),
                source="ibkr",
                kind="pm",
            )
            self._last_account_snapshot = time.monotonic()
            log.info("PM account snapshot: NetLiq $%.2f cash $%.2f prev-close %s",
                     net_liq, float(account.get("cash") or 0.0),
                     account.get("prev_day_equity"))
        except Exception as exc:
            # Throttle failures too: a disconnected Gateway must not add a
            # warning to every 60 s cycle on top of the reconnect alerts.
            self._last_account_snapshot = time.monotonic()
            log.warning("PM account snapshot failed (non-fatal): %s", exc)

    def _persist_trailing_stop(self, ticker: str, stop_price: float) -> None:
        """Best-effort DB write for the trailing-stop value.

        Errors are logged as warnings — the in-memory dict is authoritative
        for the current process; the DB is only consulted at startup
        rehydration. A failed write means a restart in the next few
        seconds would lose this update; we accept that risk rather than
        block the monitor on a transient SQLite error.
        """
        if self._db is None:
            return
        try:
            self._db.set_trailing_stop(ticker, stop_price)
        except Exception as exc:
            log.warning(
                "Trailing-stop persist failed for %s (non-fatal): %s",
                ticker, exc,
            )

    def _clear_persisted_trailing_stop(self, ticker: str) -> None:
        """Null out the trailing_stop column for *ticker*. Never raises."""
        if self._db is None:
            return
        try:
            self._db.set_trailing_stop(ticker, None)
        except Exception as exc:
            log.warning(
                "Trailing-stop clear failed for %s (non-fatal): %s",
                ticker, exc,
            )

    def _clear_position_meta(self, ticker: str) -> None:
        """Delete *ticker*'s position_metadata row. Never raises."""
        if self._db is None:
            return
        try:
            from execution.portfolio_manager import delete_position_meta
            delete_position_meta(self._db.db_path, ticker)
        except Exception as exc:
            log.warning(
                "position_metadata clear failed for %s (non-fatal): %s",
                ticker, exc,
            )

    def _ensure_trader_connected(self) -> bool:
        """Re-establish broker connection if it was torn down between sessions.

        Returns True when the broker is connected (or reconnected
        successfully), False when reconnect failed or raised. Callers must
        honour the return value — proceeding to query the broker after a
        False return hits ``'NoneType' object has no attribute 'positions'``
        because ``IBKRTrader.disconnect()`` sets ``self._ib = None``.

        Non-IBKR traders (PaperTrader, AlpacaTrader) lack ``ensure_connected``
        and are assumed always-on.
        """
        ensure = getattr(self._trader, "ensure_connected", None)
        if ensure is None:
            return True
        try:
            ok = ensure()
        except Exception as exc:
            log.warning(
                "PositionManager reconnect raised (non-fatal): %s", exc,
            )
            return False
        if not ok:
            log.warning(
                "PositionManager reconnect returned False — "
                "skipping portfolio query this cycle",
            )
            return False
        return True

    def _track_broker_connection(self, connected: bool) -> None:
        """Escalate a persistent broker outage to Telegram, once per outage.

        Called once per market-hours cycle with the reconnect outcome.
        Fires after ``_RECONNECT_ALERT_AFTER`` consecutive failures (a
        single failure is a normal Gateway hiccup) and sends one recovery
        message when the connection comes back. Never raises.
        """
        if connected:
            if self._reconnect_alerted:
                self._send_alert(
                    f"✅ IBKR connection restored after "
                    f"{self._reconnect_failures} failed cycle(s) — "
                    f"stop-loss monitoring active again."
                )
            self._reconnect_failures = 0
            self._reconnect_alerted = False
            return

        self._reconnect_failures += 1
        if (self._reconnect_failures >= _RECONNECT_ALERT_AFTER
                and not self._reconnect_alerted):
            self._reconnect_alerted = True
            self._send_alert(
                f"🚨 IBKR CONNECTION LOST: PositionManager could not "
                f"reconnect for {self._reconnect_failures} consecutive "
                f"cycles (~{self._reconnect_failures * self._interval // 60} min). "
                f"Stop-loss / take-profit are NOT enforced until it "
                f"reconnects — check ibgateway."
            )

    def _get_open_positions(self) -> list[dict]:
        """
        Get open positions with stop_loss/take_profit from trade history.

        Returns list of dicts with: ticker, shares, avg_price, stop_loss,
        take_profit.
        """
        self._positions_ok = False
        connected = self._ensure_trader_connected()
        log.info("PM heartbeat: ensure_connected=%s, is_connected=%s",
                 connected, getattr(self._trader, "is_connected", lambda: "n/a")())
        self._track_broker_connection(connected)
        if not connected:
            return []
        try:
            portfolio = self._trader.get_portfolio()
            log.info("PM heartbeat: trader.get_portfolio() returned %d items",
                     len(portfolio) if portfolio else 0)
        except TimeoutError as exc:
            log.warning(
                "Portfolio fetch timed out (non-fatal): %s", exc,
            )
            return []
        except AttributeError as exc:
            # Race: scheduler thread set self._ib=None between our
            # ensure_connected() call and this get_portfolio() call.
            # Next cycle will reconnect; for now, skip quietly.
            log.warning(
                "Portfolio query raced with disconnect (non-fatal): %s", exc,
            )
            return []
        except Exception as exc:
            log.warning("Failed to get portfolio (non-fatal): %s", exc)
            return []

        self._positions_ok = True
        if not portfolio:
            return []

        results: list[dict] = []
        for pos in portfolio:
            ticker = pos["ticker"]
            # Look up the original stop_loss / take_profit from trade history
            stop_loss = None
            take_profit = None
            try:
                # Levels of the entry = the newest BUY row.  Until B5 only
                # the newest row of any kind was read, so after a partial
                # SELL the rest of the position had no stop at all.
                trades = self._trader.get_trade_history(ticker=ticker, limit=20)
                entry = next(
                    (t for t in trades or [] if t.get("action") == "BUY"), None)
                if entry is not None:
                    stop_loss = entry.get("stop_loss")
                    take_profit = entry.get("take_profit")
            except Exception:
                pass

            results.append({
                "ticker": ticker,
                "shares": pos["shares"],
                "avg_price": pos["avg_price"],
                "stop_loss": stop_loss,
                "take_profit": take_profit,
            })
        return results

    def _evaluate_position(self, pos: dict, current_price: float) -> dict | None:
        """
        Check a single position against stop-loss, take-profit, and
        trailing-stop rules.

        Returns an action dict if something was triggered, else None.
        """
        ticker = pos["ticker"]
        shares = pos["shares"]
        avg_price = pos["avg_price"]
        stop_loss = pos.get("stop_loss")
        take_profit = pos.get("take_profit")

        # Stuck-order cooldown: if a recent SELL hit IBKR's STOP_MAX_WAIT
        # ceiling without confirming, sit out this cycle so we don't pile
        # a duplicate on top of the in-flight order. Cooldown elapses
        # after _STUCK_ORDER_COOLDOWN_S, by which point either the
        # original filled or the user intervened manually.
        last_stuck = self._stuck_orders.get(ticker)
        if last_stuck is not None and (time.monotonic() - last_stuck) < _STUCK_ORDER_COOLDOWN_S:
            remaining = _STUCK_ORDER_COOLDOWN_S - (time.monotonic() - last_stuck)
            log.info(
                "[%s] Skipping eval - stuck-order cooldown (%.0fs remaining)",
                ticker, remaining,
            )
            return None

        # Use trailing stop if it has been set, otherwise fall back to original
        effective_stop = self._trailing_stops.get(ticker, stop_loss)

        # 1. Stop-loss check
        if effective_stop and current_price <= effective_stop:
            pnl_pct = (current_price - avg_price) / avg_price * 100
            result = self._close_position(ticker, shares, current_price)
            return self._handle_close_result(
                result, ticker, current_price, pnl_pct,
                trigger="stop_loss", level=effective_stop,
                alert_emoji="\U0001f534", alert_label="Stop-loss",
            )

        # 2. Take-profit check
        if take_profit and current_price >= take_profit:
            pnl_pct = (current_price - avg_price) / avg_price * 100
            result = self._close_position(ticker, shares, current_price)
            return self._handle_close_result(
                result, ticker, current_price, pnl_pct,
                trigger="take_profit", level=take_profit,
                alert_emoji="\u2705", alert_label="Take-profit",
            )

        # 3. Trailing stop: activate when position is up >2%
        return self._advance_trailing(pos, current_price)

    def _advance_trailing(self, pos: dict, current_price: float) -> dict | None:
        """Apply the trailing rule; returns a ``trailing_update`` action when
        the stop moved up, else None.  Only ever raises the stop."""
        ticker = pos["ticker"]
        avg_price = pos["avg_price"]
        if avg_price > 0:
            gain_pct = (current_price - avg_price) / avg_price * 100
            if gain_pct > _TRAILING_ACTIVATION_PCT:
                # Trail stop to lock in at least 1% gain
                lock_price = avg_price * (1 + _TRAILING_LOCK_PCT / 100)
                # Trail at (current_price - activation_buffer)
                trail_price = current_price * (1 - _TRAILING_ACTIVATION_PCT / 100)
                new_stop = max(lock_price, trail_price)

                current_trailing = self._trailing_stops.get(ticker)
                if current_trailing is None or new_stop > current_trailing:
                    self._trailing_stops[ticker] = new_stop
                    self._persist_trailing_stop(ticker, new_stop)
                    log.info("Trailing stop updated: %s → $%.2f", ticker, new_stop)
                    self._log_event(ticker, "HOLD", current_price,
                                    f"trailing_stop_updated to ${new_stop:.2f}")
                    return {"ticker": ticker, "action": "trailing_update",
                            "price": current_price, "new_stop": new_stop}

        return None

    # ------------------------------------------------------------------
    # Resting exit orders at IBKR (B5)
    # ------------------------------------------------------------------

    def _desired_exit_levels(self, pos: dict) -> tuple[float | None, float | None]:
        """(stop, take_profit) the broker orders should carry, in cents.

        Stop = the trailing stop once it exists, else the stop-loss of the
        entry; the higher of the two if both are known.
        """
        candidates = [
            v for v in (self._trailing_stops.get(pos["ticker"]), pos.get("stop_loss"))
            if isinstance(v, (int, float)) and v > 0
        ]
        stop = exit_orders.round_price(max(candidates)) if candidates else None
        tp = pos.get("take_profit")
        tp = exit_orders.round_price(tp) if isinstance(tp, (int, float)) and tp > 0 else None
        return stop, tp

    def _load_exit_orders(self) -> dict[str, list[dict]] | None:
        """Open NTS exit orders at IBKR by ticker; None when unreadable.

        None means "unknown": the cycle then neither places nor cancels
        nor sells — the orders already at the broker keep working.
        """
        try:
            orders = self._trader.list_exit_orders()
        except Exception as exc:
            self._exit_read_failures += 1
            log.warning(
                "PM exit orders: could not read open orders from IBKR "
                "(%d cycle(s) in a row, non-fatal): %s",
                self._exit_read_failures, exc,
            )
            if self._exit_read_failures == _RECONNECT_ALERT_AFTER:
                self._send_alert(
                    f"⚠️ EXIT ORDERS UNREADABLE: IBKR did not return the open "
                    f"orders for {self._exit_read_failures} cycles. Orders "
                    f"already resting at IBKR keep working; new or changed "
                    f"stops are not placed until this recovers."
                )
            return None
        if self._exit_read_failures >= _RECONNECT_ALERT_AFTER:
            self._send_alert("✅ Exit orders readable again — management resumed.")
        self._exit_read_failures = 0
        by_ticker: dict[str, list[dict]] = {}
        for o in orders:
            by_ticker.setdefault(o["ticker"], []).append(o)
        return by_ticker

    def _manage_position_at_broker(
        self,
        pos: dict,
        current_price: float | None,
        exit_state: dict[str, list[dict]] | None,
    ) -> dict | None:
        """One position, broker-order mode: mark, trail, keep orders in shape.

        Falls back to the loop's own stop / take-profit check (market
        SELL) only when the position has no working orders at IBKR
        because they were rejected or cannot be expressed as orders.
        """
        ticker = pos["ticker"]
        result: dict | None = None
        if current_price is not None:
            log.info("PM heartbeat: [%s] price fetched = $%.2f", ticker, current_price)
            self._mark_to_market(ticker, pos.get("shares", 0),
                                 pos.get("avg_price", 0), current_price)
            result = self._advance_trailing(pos, current_price)
        else:
            log.warning("No price for %s — orders at IBKR stay as they are", ticker)

        if exit_state is None:
            return result

        try:
            status = self._sync_exit_orders(pos, exit_state.get(ticker, []))
        except Exception as exc:
            log.warning(
                "[%s] exit-order sync failed (non-fatal, retry next cycle): %s",
                ticker, exc,
            )
            status = "pending"
        log.info("PM heartbeat: [%s] exit orders: %s", ticker, status)

        if status == "unprotected" and current_price is not None:
            return self._evaluate_position(pos, current_price) or result
        return result

    def _sync_exit_orders(self, pos: dict, orders: list[dict]) -> str:
        """Make the resting orders of one position match what they should be.

        Returns
            "protected"   — a stop is working at IBKR;
            "pending"     — in transition (cancel/submit not confirmed, a
                            SELL in flight, an order filling) — do nothing;
            "unprotected" — no working orders: the caller's own 60 s
                            stop check is the protection for this cycle.
        """
        ticker = pos["ticker"]
        shares = int(pos.get("shares") or 0)
        stop, tp = self._desired_exit_levels(pos)

        if shares <= 0 or "." in ticker:
            # Not a long US position: nothing to rest at IBKR (orders left
            # over for it are removed by the orphan check).
            return "unprotected"
        if exit_orders.is_held(ticker):
            return "pending"

        own = [o for o in orders if o.get("own")]
        foreign = [o for o in orders if not o.get("own")]
        if foreign:
            self._handle_foreign_exit_orders(ticker, foreign)
            return ("protected"
                    if any(o["kind"] == exit_orders.KIND_STOP for o in foreign)
                    else "pending")
        self._exit_foreign_alerted.discard(ticker)

        if any(o["status"] in ("PendingCancel", "PendingSubmit", "") for o in own):
            return "pending"
        if any(o["filled"] > 0 for o in own):
            return "pending"   # triggered and filling

        stops = [o for o in own if o["kind"] == exit_orders.KIND_STOP]
        tps = [o for o in own if o["kind"] == exit_orders.KIND_TAKE_PROFIT]

        if own:
            reason = None
            if stop is None and tp is None:
                reason = "no stop / take-profit known for the position"
            elif len(stops) > 1 or len(tps) > 1:
                reason = "duplicate orders"
            elif any(o["remaining"] != shares for o in own):
                reason = (f"quantity {[o['remaining'] for o in own]} "
                          f"!= position {shares}")
            elif bool(stops) != (stop is not None) or bool(tps) != (tp is not None):
                reason = "stop/take-profit set differs"
            elif tps and abs((tps[0]["price"] or 0.0) - tp) > _EXIT_PRICE_TOL:
                reason = f"take-profit {tps[0]['price']} != {tp}"
            if reason:
                log.warning("[%s] exit orders replaced: %s", ticker, reason)
                res = self._trader.cancel_exit_orders(ticker)
                if res.get("pending") or res.get("foreign"):
                    return "pending"
                own, stops, tps = [], [], []

        if not own:
            if stop is None and tp is None:
                return "unprotected"
            retry_at = self._exit_retry_at.get(ticker)
            if retry_at is not None and time.monotonic() < retry_at:
                return "unprotected"
            res = self._trader.place_exit_orders(
                ticker, shares, stop_price=stop, take_profit=tp)
            if res.get("ok"):
                self._exit_retry_at.pop(ticker, None)
                self._exit_modify_tries.pop(ticker, None)
                parts = []
                if stop is not None:
                    parts.append(f"stop ${stop:.2f}")
                if tp is not None:
                    parts.append(f"take-profit ${tp:.2f}")
                self._send_alert(
                    f"🛡 Exit orders at IBKR: {ticker} {shares} sh — "
                    f"{', '.join(parts)} (GTC, regular hours)"
                )
                self._log_event(
                    ticker, "HOLD", pos.get("avg_price") or 0.0,
                    f"exit_orders_placed stop={stop} tp={tp} shares={shares}",
                )
                return "protected"
            first = ticker not in self._exit_retry_at
            self._exit_retry_at[ticker] = time.monotonic() + _EXIT_RETRY_S
            if first:
                self._send_alert(
                    f"🚨 EXIT ORDERS REJECTED: {ticker} — IBKR did not accept "
                    f"the stop / take-profit ({'; '.join(res.get('rejected') or []) or 'no reason given'}). "
                    f"The 60 s monitor guards this position meanwhile; "
                    f"next attempt in {int(_EXIT_RETRY_S // 60)} min."
                )
            return "unprotected"

        # Orders fit the position; only the stop may have to move up.
        if stops and stop is not None and stop > (stops[0]["price"] or 0.0) + _EXIT_PRICE_TOL:
            tries = self._exit_modify_tries.get(ticker, 0) + 1
            self._exit_modify_tries[ticker] = tries
            ok = self._trader.modify_exit_stop(ticker, stop)
            log.info("[%s] stop at IBKR raised %.2f -> %.2f (attempt %d, sent=%s)",
                     ticker, stops[0]["price"] or 0.0, stop, tries, ok)
            if tries == _EXIT_MODIFY_ALERT_AFTER:
                self._send_alert(
                    f"⚠️ STOP NOT RAISED: {ticker} stop at IBKR still shows "
                    f"${stops[0]['price']:.2f} after {tries} attempts to move "
                    f"it to ${stop:.2f}. The old stop keeps working."
                )
        else:
            self._exit_modify_tries.pop(ticker, None)
        return "protected"

    def _handle_foreign_exit_orders(self, ticker: str, foreign: list[dict]) -> None:
        """Exit orders of *ticker* belong to another clientId: IBKR will not
        let this connection change them.  Report once and try to get the
        original clientId back."""
        owner_ids = sorted({o.get("client_id") for o in foreign})
        mine = getattr(self._trader, "client_id", None)
        preferred = getattr(self._trader, "preferred_client_id", None)
        if ticker not in self._exit_foreign_alerted:
            self._exit_foreign_alerted.add(ticker)
            self._send_alert(
                f"⚠️ EXIT ORDERS OF ANOTHER CLIENT: {ticker} stop/take-profit "
                f"at IBKR were placed by clientId {owner_ids}, the monitor is "
                f"connected as {mine}. They keep working at IBKR but cannot be "
                f"trailed or cancelled from here."
                + (f" Trying to reconnect as {preferred}."
                   if preferred in owner_ids and mine != preferred else
                   " See docs/EXIT_ORDERS_2026-12-10.md (foreign orders).")
            )
        if (preferred in owner_ids and mine != preferred
                and time.monotonic() - self._last_reclaim_attempt
                >= _EXIT_RECLAIM_INTERVAL_S):
            self._last_reclaim_attempt = time.monotonic()
            try:
                ok = self._trader.reconnect()
                log.warning(
                    "PM exit orders: reconnect to reclaim clientId %s -> %s "
                    "(now %s)", preferred, ok,
                    getattr(self._trader, "client_id", None),
                )
            except Exception as exc:
                log.warning("PM exit orders: reclaim reconnect failed: %s", exc)

    def _cancel_orphan_exit_orders(
        self, exit_state: dict[str, list[dict]], positions: list[dict],
    ) -> None:
        """Cancel exit orders whose position no longer exists.

        A SELL order without shares behind it would open a short position
        when it triggers.  Before cancelling, the position list is asked
        again from the Gateway (``reqPositions``) — the cached list of
        this cycle alone is not enough evidence.
        """
        held = {p["ticker"] for p in positions if int(p.get("shares") or 0) > 0}
        orphans = [t for t in exit_state if t not in held and not exit_orders.is_held(t)]
        self._exit_orphan_alerted &= set(orphans)
        if not orphans:
            return
        try:
            fresh = self._trader.get_broker_positions()
        except Exception as exc:
            log.warning("PM exit orders: orphan check skipped, positions "
                        "not confirmed: %s", exc)
            return
        for ticker in orphans:
            if fresh.get(ticker, 0) > 0:
                continue
            orders = exit_state[ticker]
            try:
                res = self._trader.cancel_exit_orders(ticker)
            except Exception as exc:
                log.warning("[%s] orphan exit-order cancel failed: %s", ticker, exc)
                continue
            log.warning("[%s] orphan exit orders (no position): %s", ticker, res)
            if ticker in self._exit_orphan_alerted:
                continue
            self._exit_orphan_alerted.add(ticker)
            if res.get("foreign"):
                self._send_alert(
                    f"🚨 ORPHAN EXIT ORDERS: {ticker} has {res['foreign']} "
                    f"resting SELL order(s) at IBKR from another clientId and "
                    f"NO position. They cannot be cancelled from here and "
                    f"would open a short if triggered — cancel them "
                    f"(scripts/exit_orders.py --cancel-all)."
                )
            else:
                self._send_alert(
                    f"🧹 Exit orders removed: {ticker} had {len(orders)} "
                    f"resting order(s) at IBKR but no position "
                    f"({res.get('cancelled', 0)} cancelled"
                    + (f", {res['pending']} not yet confirmed" if res.get("pending") else "")
                    + ")."
                )

    def _process_exit_fills(self) -> list[dict]:
        """Record fills of the resting orders and do the close bookkeeping.

        The trade_history row is written by the trader (once per IBKR
        execution).  Here: Telegram, signal_events (the re-entry lock reads
        "stop_loss_triggered at $L"), trailing stop, position_metadata.
        """
        try:
            rows = self._trader.record_exit_fills(self._resolve_entry_strategy)
        except Exception as exc:
            log.warning("PM exit orders: recording fills failed "
                        "(non-fatal, retry next cycle): %s", exc)
            return []
        results: list[dict] = []
        for row in rows:
            ticker = row["ticker"]
            shares = row.get("shares") or 0
            price = row.get("price") or 0.0
            pnl = row.get("pnl") or 0.0
            cost = shares * price - pnl
            pnl_pct = (pnl / cost * 100) if cost > 0 else 0.0
            is_stop = row.get("kind") == exit_orders.KIND_STOP
            trigger = "stop_loss" if is_stop else "take_profit"
            label = "Stop-loss" if is_stop else "Take-profit"
            emoji = "\U0001f534" if is_stop else "\u2705"
            level = row.get("level") or price
            if row.get("position_closed"):
                self._send_alert(
                    f"{emoji} {label} hit: {ticker} {pnl_pct:+.1f}% — IBKR "
                    f"order filled {shares} sh @ ${price:.2f}"
                )
                self._exit_rejected_alerted.discard(ticker)
                self._log_event(ticker, "SELL", price,
                                f"{trigger}_triggered at ${level:.2f}")
                self._trailing_stops.pop(ticker, None)
                self._clear_persisted_trailing_stop(ticker)
                self._clear_position_meta(ticker)
                self._exit_retry_at.pop(ticker, None)
                self._exit_modify_tries.pop(ticker, None)
                action = trigger
            else:
                self._send_alert(
                    f"⚠️ PARTIAL EXIT: {ticker} {label} order at IBKR filled "
                    f"{shares} sh @ ${price:.2f}; the rest is still working."
                )
                self._log_event(ticker, "SELL", price,
                                f"{trigger}_partial_{shares} at ${level:.2f}")
                action = f"{trigger}_partial"
            results.append({
                "ticker": ticker, "action": action, "price": price,
                "pnl_pct": pnl_pct, "source": "broker_order",
                "trade_id": row.get("trade_id"),
            })
        return results

    def _record_exit_fills_after_close(self) -> None:
        """Shortly after the close: pick up fills from the last minutes."""
        try:
            if not self._ensure_trader_connected():
                return
            self._process_exit_fills()
        except Exception as exc:
            log.warning("PM exit orders: post-close fill check failed: %s", exc)

    def _cleanup_exit_orders_once(self) -> None:
        """Switch is off: remove resting orders an earlier run left at IBKR,
        so they cannot fill next to the loop's own market SELL."""
        if self._exit_cleanup_done:
            return
        try:
            res = self._trader.cancel_exit_orders()
        except Exception as exc:
            log.warning("PM exit orders: cleanup failed, retry next cycle: %s", exc)
            return
        if res.get("pending"):
            return
        self._exit_cleanup_done = True
        if res.get("cancelled") or res.get("foreign"):
            self._send_alert(
                f"🧹 BROKER_EXIT_ORDERS is off: {res.get('cancelled', 0)} "
                f"resting exit order(s) cancelled at IBKR"
                + (f"; {res['foreign']} of another clientId could NOT be "
                   f"cancelled (scripts/exit_orders.py --cancel-all)"
                   if res.get("foreign") else "")
                + ". The 60 s monitor enforces stops again."
            )

    # ------------------------------------------------------------------
    # Trade execution
    # ------------------------------------------------------------------

    def _resolve_entry_strategy(self, ticker: str) -> str | None:
        """Look up the *research attribution* of the BUY that opened this
        position so the matching SELL carries the same label.

        Reads the most recent ``trade_history`` BUY for this ticker — NOT
        ``position_metadata.strategy``.  The two intentionally diverge for
        cluster-fused trades: trade_history.strategy is ``"Combined"`` (the
        ensemble verdict that triggered the trade), while
        position_metadata.strategy is the router primary used for the
        per-strategy portfolio caps.  Per-trade research attribution
        belongs on trade_history; the cap accounting belongs on
        position_metadata.  See docs/ARCHITECTURE.md → trade_history.

        Returns None when there is no matching BUY, the column is unset,
        or the lookup raises — callers treat None as "attribution unknown"
        and the SELL still records.
        """
        if self._db is None:
            return None
        try:
            import sqlite3
            with sqlite3.connect(self._db.db_path, timeout=5.0) as conn:
                row = conn.execute(
                    "SELECT strategy FROM trade_history "
                    "WHERE ticker = ? AND action = 'BUY' AND strategy IS NOT NULL "
                    "ORDER BY created_at DESC, id DESC "
                    "LIMIT 1",
                    (ticker.upper(),),
                ).fetchone()
            if row and row[0]:
                return row[0]
        except Exception as exc:
            log.warning(
                "[%s] entry-strategy lookup failed (non-fatal): %s", ticker, exc,
            )
        return None

    def _close_position(
        self, ticker: str, shares: int, price: float,
    ) -> dict | None:
        """Sell all shares via the configured broker.

        Returns the broker result dict (or ``None`` on exception). The
        caller inspects ``outcome``/``skipped`` to decide alerting and
        bookkeeping. Never raises — broker errors are logged as warnings
        so the monitor loop keeps running.
        """
        try:
            # Carry the entry strategy onto the exit row so attribution
            # surfaces in the per-strategy PnL views.  Failure-soft.
            entry_strategy = self._resolve_entry_strategy(ticker)
            result = self._trader.track_trade(
                ticker=ticker, action="SELL", shares=shares, price=price,
                strategy=entry_strategy, intended_price=price,
            )
            log.info("Close requested: %s %d shares @ $%.2f", ticker, shares, price)
            return result
        except TimeoutError as exc:
            log.warning(
                "Close position timed out for %s (non-fatal): %s", ticker, exc,
            )
            return None
        except Exception as exc:
            log.warning("Failed to close %s (non-fatal): %s", ticker, exc)
            return None

    def _handle_close_result(
        self,
        result: dict | None,
        ticker: str,
        current_price: float,
        pnl_pct: float,
        *,
        trigger: str,
        level: float,
        alert_emoji: str,
        alert_label: str,
    ) -> dict | None:
        """Dispatch alerts and bookkeeping based on the SELL outcome.

        - filled  → fire the normal "<label> hit" Telegram alert, clear
          trailing-stop state, return the trigger dict.
        - stuck   → fire an "ORDER STUCK" alert, register cooldown so the
          next cycles don't pile duplicate orders on the in-flight SELL.
          DO NOT clear trailing-stop state — the original is still live
          and may yet fill.
        - cancelled / timeout / None → log only. The next 60s cycle will
          re-evaluate and retry naturally if conditions still hold.
        """
        filled = bool(
            result and result.get("trade_id") and not result.get("skipped")
        )
        outcome = (result or {}).get("outcome")

        # Partial exit (2026-09-03): the trader recorded the filled
        # portion in trade_history / portfolio_positions; the position is
        # still open for the remainder.  Never treat this as a clean
        # close — the trailing stop must survive and, on "stuck", the
        # in-flight remainder must not be doubled by a retry.
        if result and result.get("partial"):
            filled_sh = result.get("filled_shares") or result.get("shares")
            requested = result.get("requested_shares")
            fill_px = result.get("price")
            if outcome == "stuck":
                self._stuck_orders[ticker] = time.monotonic()
                tail = (
                    "remainder still in flight at IBKR (NOT cancelled) — "
                    "late fills are recorded automatically; check Gateway"
                )
            else:
                tail = "remainder cancelled — next cycle retries the rest"
            msg = (
                f"⚠️ PARTIAL EXIT: {ticker} {alert_label} SELL filled "
                f"{filled_sh}/{requested} sh @ ${fill_px:.2f}; {tail}"
            )
            self._send_alert(msg)
            self._log_event(
                ticker, "SELL", current_price,
                f"{trigger}_partial_{filled_sh}_of_{requested} at ${level:.2f}",
            )
            return {
                "ticker": ticker, "action": f"{trigger}_partial",
                "price": current_price, "pnl_pct": pnl_pct,
                "filled_shares": filled_sh, "requested_shares": requested,
                "outcome": outcome,
            }

        if filled:
            msg = f"{alert_emoji} {alert_label} hit: {ticker} {pnl_pct:+.1f}%"
            self._send_alert(msg)
            self._exit_rejected_alerted.discard(ticker)
            self._log_event(
                ticker, "SELL", current_price,
                f"{trigger}_triggered at ${level:.2f}",
            )
            # Belt-and-braces: a full close also wipes the
            # portfolio_positions row via _sync_position, but clear the
            # trailing stop explicitly so a partial-fill or stale row
            # never leaves a dangling trail.
            self._trailing_stops.pop(ticker, None)
            self._clear_persisted_trailing_stop(ticker)
            # Full close → drop the position_metadata row (strategy /
            # sector / entry_date), as the coordinator SELL path does.
            # Partial exits returned above and keep it.
            self._clear_position_meta(ticker)
            return {
                "ticker": ticker, "action": trigger,
                "price": current_price, "pnl_pct": pnl_pct,
            }

        if outcome == "stuck":
            self._stuck_orders[ticker] = time.monotonic()
            msg = (
                f"⚠️ ORDER STUCK: {ticker} {alert_label} SELL still "
                f"PreSubmitted after 5min. Order NOT cancelled — check IBKR "
                f"Gateway manually."
            )
            self._send_alert(msg)
            self._log_event(
                ticker, "SELL", current_price,
                f"{trigger}_order_stuck at ${level:.2f}",
            )
            return {
                "ticker": ticker, "action": f"{trigger}_stuck",
                "price": current_price, "pnl_pct": pnl_pct,
            }

        reason = (result or {}).get("skip_reason") or "no broker result"
        log.info(
            "[%s] %s SELL did not fill (%s); next cycle will retry",
            ticker, alert_label, reason,
        )
        # A broker-side cancellation is a rejection (insufficient
        # permissions, halted symbol, ...), not a slow fill: retrying
        # every cycle will not fix it, so say so — once per ticker.
        if outcome == "cancelled" and ticker not in self._exit_rejected_alerted:
            self._exit_rejected_alerted.add(ticker)
            self._send_alert(
                f"🚨 EXIT ORDER REJECTED: {ticker} {alert_label} SELL was "
                f"cancelled by the broker ({reason}). The position is "
                f"still open; retrying every cycle. Check IBKR Gateway / "
                f"account state."
            )
        return None

    # ------------------------------------------------------------------
    # Price fetching
    # ------------------------------------------------------------------

    def _fetch_current_price(self, ticker: str) -> float | None:
        """Fetch latest 1-minute price via yfinance, stale-guarded.

        Two separate concerns (R spec 2026-08-26):

        EVALUABILITY (always on, regardless of clock): if the newest bar
        is older than _MAX_BAR_AGE_MINUTES, return None — the caller in
        _check_all_positions already skips the ticker on None. Never
        evaluate exits against a stale price.

        ALARM (RTH only): escalate to Telegram only while the market is
        open. Outside RTH a stale last bar is expected (the feed idles
        overnight) and only a journal WARNING is written.

        "RTH" is _is_market_hours(): weekday, not a full-day NYSE holiday
        (data.market_calendar), 09:30–16:00 New York. Until 2026-09-08 it
        was weekday + time window only and escalated all through Labor Day.

        ALERT CADENCE: first stale poll in RTH → one Telegram message; while
        the feed stays stale → one reminder every _STALE_REALERT_MINUTES;
        first fresh bar after an alerted outage → one recovery line. The
        journal WARNING is written on every stale poll regardless.
        """
        try:
            import yfinance as yf
            data = yf.Ticker(ticker).history(period="1d", interval="1m")
            if data.empty:
                return None

            bar_time = data.index[-1]
            # yfinance returns a tz-aware DatetimeIndex (US/Eastern). A
            # naive index means the provider changed behaviour under us:
            # fail closed rather than guess a timezone for the age check.
            if getattr(bar_time, "tzinfo", None) is None:
                log.warning(
                    "[%s] yfinance bar index is tz-naive (last bar %s) — "
                    "cannot assess staleness, treating price as "
                    "unevaluable",
                    ticker, bar_time,
                )
                return None

            # Compare in the bar's own timezone — never naive vs aware.
            now = datetime.now(bar_time.tzinfo)
            age = now - bar_time
            if age > timedelta(minutes=_MAX_BAR_AGE_MINUTES):
                streak = self._stale_streaks.get(ticker, 0) + 1
                self._stale_streaks[ticker] = streak
                age_min = age.total_seconds() / 60.0
                log.warning(
                    "[%s] stale price bar: last bar %s is %.1f min old "
                    "(max %d) — %d consecutive stale poll(s); skipping "
                    "exit evaluation",
                    ticker, bar_time, age_min, _MAX_BAR_AGE_MINUTES,
                    streak,
                )
                if self._is_market_hours():
                    self._maybe_alert_stale(ticker, age_min, streak)
                return None

            self._stale_streaks.pop(ticker, None)
            self._alert_stale_recovered(ticker)
            return float(data["Close"].iloc[-1])
        except Exception as exc:
            log.warning("yfinance fetch failed for %s: %s", ticker, exc)
            return None

    def _maybe_alert_stale(self, ticker: str, age_min: float, streak: int) -> None:
        """Escalate a stale feed once at onset, then every
        _STALE_REALERT_MINUTES while it persists."""
        now = time.monotonic()
        last = self._stale_alerted_at.get(ticker)
        if last is not None and (now - last) < _STALE_REALERT_MINUTES * 60:
            return
        self._stale_alerted_at[ticker] = now
        prefix = "⚠️ STALE FEED" if last is None else "⚠️ STALE FEED (still)"
        self._send_alert(
            f"{prefix}: {ticker} last bar {age_min:.1f}min old during "
            f"market hours — {streak} consecutive stale poll(s). Exits "
            f"cannot be evaluated. Next reminder in "
            f"{_STALE_REALERT_MINUTES}min unless the feed recovers."
        )

    def _alert_stale_recovered(self, ticker: str) -> None:
        """One recovery line when a fresh bar follows an alerted outage."""
        if self._stale_alerted_at.pop(ticker, None) is None:
            return
        self._send_alert(
            f"✅ FEED RECOVERED: {ticker} fresh bar received — exit "
            f"evaluation resumed."
        )

    # ------------------------------------------------------------------
    # Logging & notifications
    # ------------------------------------------------------------------

    def _log_event(
        self,
        ticker: str,
        signal: str,
        price: float,
        detail: str,
    ) -> None:
        """Log decision to signal_events table (never raises)."""
        try:
            self._signal_logger.log({
                "ticker": ticker,
                "strategy": "PositionManager",
                "signal": signal,
                "price_at_signal": price,
                "bull_case": detail,
            })
        except Exception as exc:
            log.warning(
                "Signal log failed for %s (non-fatal): %s", ticker, exc,
            )

    def _send_alert(self, message: str) -> None:
        """Send Telegram alert (best-effort, never raises)."""
        log.info("ALERT: %s", message)
        if self._notifier is not None:
            try:
                self._notifier.send_price_alert(message)
            except Exception as exc:
                log.warning("Telegram alert failed: %s", exc)

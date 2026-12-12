"""
PortfolioManager — diversification and correlation controls for the paper portfolio.

Wraps PaperTrader to enforce position limits, sector concentration caps,
strategy-type caps, correlation-based blocks, and capital deployment limits.

Position limits (configurable via class constants)
---------------------------------------------------
  MAX_POSITIONS        8   total open positions
  MAX_PER_STRATEGY     2   positions per strategy type (momentum/mean-reversion/swing)
  MAX_PER_SECTOR       3   positions in the same broad sector
  MAX_DEPLOYED_PCT    60%  of account balance actually deployed
  MAX_POSITION_PCT    15%  a single position may represent of the portfolio
  MAX_SECTOR_PCT      40%  one sector may represent (blocks new entries above this)
  MAX_CORRELATION    0.80  pairwise 30-day price correlation that blocks a new entry
  WARN_CORRELATION   0.60  average portfolio correlation that triggers a warning

Sector groups
-------------
  yfinance "sector" strings are normalised to one of:
  Tech | Finance | Healthcare | Energy | Consumer | Industrial | Other

CLI
---
  python3 -m execution.portfolio_manager            # balance from IBKR / snapshot
  python3 -m execution.portfolio_manager --balance 250000
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone

import pandas as pd

from config.settings import (
    DB_PATH,
    REENTRY_LOCK_INCLUDE_TRAILING,
    REENTRY_LOCK_SESSIONS,
)
from data.alpaca_data import AlpacaDataClient
from data.market_calendar import NY_TZ, next_us_trading_day, us_sessions_between
from execution.paper_trader import PaperTrader
from storage.database import Database

log = logging.getLogger(__name__)

# ── Sector normalisation ───────────────────────────────────────────────────────

_SECTOR_MAP: dict[str, str] = {
    "Technology":              "Tech",
    "Communication Services":  "Tech",
    "Financial Services":      "Finance",
    "Real Estate":             "Finance",
    "Healthcare":              "Healthcare",
    "Energy":                  "Energy",
    "Utilities":               "Energy",
    "Consumer Cyclical":       "Consumer",
    "Consumer Defensive":      "Consumer",
    "Industrials":             "Industrial",
    "Basic Materials":         "Industrial",
}

_SECTOR_CACHE: dict[str, str] = {}   # ticker → normalised sector (process-level cache)


# ── Re-entry lock after a stop-loss exit (Q-016 → 2026-09-08) ──────────────────
# Block a BUY on a ticker whose LAST closed round-trip ended in a stop-loss
# exit within REENTRY_LOCK_SESSIONS US trading sessions (blind time gate — no
# downtrend/price condition).  The stop is reconstructed from trade_history:
# a closing SELL is a stop-loss exit when its executed price (fallback: price)
# is at/below the opening BUY's stop_loss, allowing a small tolerance for
# gap-throughs.  On the audited book this rule and the PositionManager's own
# 'stop_loss_triggered' rows agree on 84/84 entry stops and flag 0/57
# trailing exits and 0/24 targets (scripts/reentry_after_stop_audit.py).
# Session counting is holiday-aware (data.market_calendar): the 1-session
# cool-down it replaces counted Fri 2026-07-03 (a holiday) as a session and
# let two re-entries through.  Trailing-stop exits (a PositionManager
# 'stop_loss_triggered' row at a level above the entry stop) arm the lock
# only when REENTRY_LOCK_INCLUDE_TRAILING is set.
_COOLDOWN_STOP_TOL = 0.003   # 0.3% above stop_loss still counts as a stop exit
_COOLDOWN_SESSIONS = REENTRY_LOCK_SESSIONS
# PositionManager logs its SELL decision to signal_events a few seconds
# around the trade_history row; this is the match window for that lookup.
_PM_EXIT_MATCH_BEFORE_S = 15 * 60
_PM_EXIT_MATCH_AFTER_S = 2 * 60


def _fetch_sector(ticker: str) -> str:
    """Fetch the normalised sector for *ticker* from yfinance.

    Alpaca does not provide sector data, so yfinance is retained for this
    metadata lookup.  Falls back to 'Other' on any failure.
    """
    if ticker in _SECTOR_CACHE:
        return _SECTOR_CACHE[ticker]
    try:
        import yfinance as yf
        info   = yf.Ticker(ticker).info
        raw    = info.get("sector", "") or ""
        sector = _SECTOR_MAP.get(raw, "Other") if raw else "Other"
    except Exception:
        sector = "Other"
    _SECTOR_CACHE[ticker] = sector
    return sector


# ── position_metadata cleanup (shared with the PositionManager) ───────────────

def delete_position_meta(db_path: str, ticker: str) -> int:
    """Delete *ticker*'s position_metadata row; returns rows deleted.

    Called on every full close — coordinator SELLs (via
    PortfolioManager.clear_position_meta) and PositionManager stop /
    trailing-stop / take-profit exits — so a closed position leaves no
    orphan row. A DB without the table (PortfolioManager never ran)
    simply has nothing to delete.
    """
    conn = sqlite3.connect(db_path, timeout=5.0)
    try:
        with conn:
            cur = conn.execute(
                "DELETE FROM position_metadata WHERE ticker = ?",
                (ticker.upper(),),
            )
        return cur.rowcount
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return 0
        raise
    finally:
        conn.close()


# ── PortfolioManager ──────────────────────────────────────────────────────────

class PortfolioManager:
    """
    Diversification and correlation guard for the paper portfolio.

    Args:
        account_balance: Total account size in USD (used for deployment %).
                         No default: until a positive balance is set (here
                         or via set_account_balance) can_add_position
                         refuses every new position.
        db_path:         Path to the shared SQLite file.
    """

    # ── Limits ────────────────────────────────────────────────────────────────
    MAX_POSITIONS     = 8
    # MAX_PER_STRATEGY tuned for the active 11-ticker universe: router
    # routes 3 tickers to Momentum and 8 to Pullback. A cap of 4 keeps
    # Pullback from filling every slot while never binding on Momentum
    # (which only has 3 candidates). Total is still bounded by MAX_POSITIONS.
    MAX_PER_STRATEGY  = 4
    # MAX_PER_SECTOR=4: 6 of 11 watchlist tickers are Tech (META, AAPL,
    # MSFT, AMZN, TSLA, VRT). A cap of 3 was too tight — would refuse the
    # 4th Tech name even if signals all fired. 4 leaves room for diversification
    # without forcing rejection on a Tech-heavy day.
    MAX_PER_SECTOR    = 4
    MAX_DEPLOYED_PCT  = 0.60
    MAX_POSITION_PCT  = 0.15
    MAX_SECTOR_PCT    = 0.40
    MAX_CORRELATION   = 0.80
    WARN_CORRELATION  = 0.60
    WARN_THRESHOLD    = 0.80   # 80 % of a hard limit → yellow warning

    # ── Correlation / beta window ─────────────────────────────────────────────
    LOOKBACK_DAYS = 45     # calendar days to download (≈ 30 trading days)

    def __init__(
        self,
        account_balance: float | None = None,
        db_path: str = DB_PATH,
    ) -> None:
        # 0.0 = "no balance known": reports show 0 %, can_add_position
        # refuses every BUY (no made-up placeholder, see A1/A1b).
        self._balance      = (
            float(account_balance)
            if account_balance is not None and account_balance > 0
            else 0.0
        )
        self._db_path      = db_path
        # Latent bug: PaperTrader's first arg is `db: Database | None`,
        # not a path. Passing the path string left self._db as the string,
        # so `_paper_trader.get_portfolio() -> self._db.get_portfolio()`
        # raised "'str' object has no attribute 'get_portfolio'" the first
        # time PortfolioManager actually ran in production (US_PRE 2026-05-04
        # after wiring + EXECUTE_TRADES=true exposed the path). Pass a
        # proper Database instance bound to the same path.
        self._paper_trader = PaperTrader(Database(db_path))
        self._db           = Database(db_path)
        self._buy_block_reason: str | None = None
        self._init_meta_schema()

    def set_account_balance(self, balance: float) -> None:
        """Update the balance used for `MAX_DEPLOYED_PCT` cap math.

        Coordinator instantiates the PortfolioManager once at startup
        without a balance; the scheduler sets this each session from live
        IBKR NetLiquidation (main.py from the resolved CLI balance) so the
        deployment cap scales with the real account value. Until it is
        set, can_add_position refuses every new position.
        """
        if balance and balance > 0:
            self._balance = float(balance)

    def block_new_buys(self, reason: str) -> None:
        """Refuse every new position for the lifetime of this instance.

        The scheduler arms this when a session has no trustworthy account
        balance (broker unreachable and no IBKR snapshot younger than
        24 h): nothing may be sized on a number nobody measured. Exits
        never call can_add_position, so SELLs / stops / TPs are untouched.
        """
        self._buy_block_reason = reason or "new BUYs blocked for this session"

    # ------------------------------------------------------------------
    # Schema: position_metadata (strategy + sector per open position)
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_meta_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS position_metadata (
                    ticker      TEXT PRIMARY KEY,
                    strategy    TEXT NOT NULL DEFAULT 'unknown',
                    sector      TEXT NOT NULL DEFAULT 'Other',
                    entry_date  TEXT NOT NULL,
                    entry_price REAL NOT NULL DEFAULT 0
                );
                """
            )

    def register_position(
        self,
        ticker: str,
        strategy: str,
        entry_price: float = 0.0,
    ) -> None:
        """
        Record metadata for a newly opened position.

        Call this right after PaperTrader.track_trade("BUY", ...) to keep
        position_metadata in sync.

        Args:
            ticker:      Stock ticker symbol.
            strategy:    "momentum" | "mean-reversion" | "swing" | "all".
            entry_price: Price per share at entry.
        """
        sector     = _fetch_sector(ticker)
        entry_date = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO position_metadata
                    (ticker, strategy, sector, entry_date, entry_price)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ticker.upper(), strategy, sector, entry_date, entry_price),
            )

    def clear_position_meta(self, ticker: str) -> None:
        """Remove metadata when a position is fully closed."""
        delete_position_meta(self._db_path, ticker)

    # ------------------------------------------------------------------
    # Core check
    # ------------------------------------------------------------------

    def can_add_position(
        self,
        ticker: str,
        strategy: str,
        amount_usd: float,
        session: str | None = None,
        price: float | None = None,
    ) -> tuple[bool, str]:
        """
        Check whether a new position in *ticker* is allowed under all limits.

        Args:
            ticker:     Stock ticker symbol.
            strategy:   Strategy requesting the trade.
            amount_usd: Dollar value of the proposed position.
            session:    Scheduler session name (US_OPEN, PEAD_OPEN, …); only
                        carried into the signal_events row a rejection writes.
            price:      Proposed entry price, same purpose.

        Returns:
            (allowed, reason)  — reason is empty string when allowed.
        """
        ticker   = ticker.upper()
        strategy = strategy.lower().replace("-", "_")

        # 0a. Session-level BUY block (no trustworthy account balance).
        if self._buy_block_reason:
            self._log_violation(
                ticker, strategy, amount_usd, "balance_unavailable",
                self._buy_block_reason,
            )
            return False, self._buy_block_reason

        # 0a'. No account balance set — the deployment cap would be computed
        #      against nothing. Same refusal as the session BUY block.
        if self._balance <= 0:
            reason = (
                "no account balance set — new BUYs refused "
                "(PortfolioManager needs the live NetLiquidation)"
            )
            self._log_violation(
                ticker, strategy, amount_usd, "balance_unavailable", reason,
            )
            return False, reason

        # 0. Drawdown halt — BUY-only block. Designed 2026-05-01 / shipped
        #    2026-05-12. Manual unlock only (see execution.drawdown_halt
        #    CLI). PositionManager-driven SELLs / stops / TPs bypass this
        #    gate entirely because they never call can_add_position.
        halted, dd_reason = self._check_drawdown_halt()
        if halted:
            self._log_violation(ticker, strategy, amount_usd, "drawdown_halt", dd_reason)
            return False, dd_reason

        positions = self._open_positions_with_meta()
        tickers   = [p["ticker"] for p in positions]

        # 1. Duplicate ticker check
        if ticker in tickers:
            reason = f"Already holding {ticker}"
            self._log_violation(ticker, strategy, amount_usd, "duplicate", reason)
            return False, reason

        # 1b. Re-entry lock after a stop-loss exit (Q-016, widened 2026-09-08).
        #     A just-stopped ticker is no longer held, so the duplicate gate
        #     above cannot catch it; this is a per-ticker eligibility gate that
        #     blocks a re-entry within _COOLDOWN_SESSIONS trading sessions of
        #     the last stop-loss exit.  Every caller that can open a position
        #     (run_combined, run_combined_us_open, the cached US_OPEN executor,
        #     the PEAD path) comes through here, so this is the single place
        #     the lock lives.  A rejection is written to portfolio_violations
        #     AND to signal_events (reason + remaining sessions) so the effect
        #     can be measured later.  Fails OPEN — a guard bug must never block
        #     all trading.
        lock = self._reentry_lock_status(ticker)
        if lock is not None:
            cd_reason = lock["reason"]
            self._log_violation(ticker, strategy, amount_usd, "cooldown_stop", cd_reason)
            self._log_reentry_lock_event(ticker, strategy, session, price, lock)
            return False, cd_reason

        # 2. Total position cap
        if len(positions) >= self.MAX_POSITIONS:
            reason = f"Max {self.MAX_POSITIONS} open positions reached"
            self._log_violation(ticker, strategy, amount_usd, "max_positions", reason)
            return False, reason

        # 3. Per-strategy cap
        strat_count = sum(1 for p in positions if p["strategy"] == strategy)
        if strat_count >= self.MAX_PER_STRATEGY:
            reason = (
                f"Strategy '{strategy}' already has "
                f"{strat_count}/{self.MAX_PER_STRATEGY} positions"
            )
            self._log_violation(ticker, strategy, amount_usd, "max_per_strategy", reason)
            return False, reason

        # 4. Sector cap (fetch sector first)
        sector       = _fetch_sector(ticker)
        sector_count = sum(1 for p in positions if p["sector"] == sector)
        if sector_count >= self.MAX_PER_SECTOR:
            reason = (
                f"Sector '{sector}' already has "
                f"{sector_count}/{self.MAX_PER_SECTOR} positions"
            )
            self._log_violation(ticker, strategy, amount_usd, "max_per_sector", reason)
            return False, reason

        # 5. Capital deployment cap
        total_deployed = sum(p["current_value"] for p in positions)
        max_deploy     = self._balance * self.MAX_DEPLOYED_PCT
        if total_deployed + amount_usd > max_deploy:
            reason = (
                f"Deployment cap: ${total_deployed:,.0f} deployed + "
                f"${amount_usd:,.0f} new > ${max_deploy:,.0f} limit"
            )
            self._log_violation(ticker, strategy, amount_usd, "max_deployed", reason)
            return False, reason

        # 6. Correlation check (skip if fewer than 2 existing positions)
        if len(positions) >= 2:
            corr_blocked, corr_reason = self._check_correlation(ticker, tickers)
            if corr_blocked:
                self._log_violation(ticker, strategy, amount_usd, "correlation", corr_reason)
                return False, corr_reason

        return True, ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _open_positions_with_meta(self) -> list[dict]:
        """Return open portfolio positions merged with position_metadata."""
        portfolio = self._paper_trader.get_portfolio()  # shares > 0
        if not portfolio:
            return []

        tickers = [p["ticker"] for p in portfolio]
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT ticker, strategy, sector, entry_date, entry_price
                FROM position_metadata
                WHERE ticker IN ({','.join('?' * len(tickers))})
                """,
                tickers,
            ).fetchall()
        meta = {r["ticker"]: dict(r) for r in rows}

        merged = []
        for p in portfolio:
            t   = p["ticker"]
            m   = meta.get(t, {})
            merged.append({
                "ticker":        t,
                "shares":        p["shares"],
                "avg_price":     p["avg_price"],
                "current_value": p["current_value"],
                "strategy":      m.get("strategy", "unknown"),
                "sector":        m.get("sector", _fetch_sector(t)),
                "entry_date":    m.get("entry_date", ""),
                "entry_price":   m.get("entry_price", p["avg_price"]),
            })
        return merged

    def _check_correlation(
        self, ticker: str, existing_tickers: list[str]
    ) -> tuple[bool, str]:
        """
        Download 30-day returns for *ticker* and all existing holdings.

        Returns (blocked, reason).  blocked=True when any pairwise correlation
        with the new ticker exceeds MAX_CORRELATION.
        """
        try:
            all_tickers = existing_tickers + [ticker]
            returns     = self._download_returns(all_tickers)
            if returns.empty or ticker not in returns.columns:
                return False, ""

            new_ret = returns[ticker]
            for existing in existing_tickers:
                if existing not in returns.columns:
                    continue
                corr = new_ret.corr(returns[existing])
                if corr > self.MAX_CORRELATION:
                    return True, (
                        f"{ticker} has {corr:.2f} correlation with {existing} "
                        f"(limit: {self.MAX_CORRELATION:.2f})"
                    )
        except Exception as exc:
            log.warning("Correlation check failed for %s: %s", ticker, exc)
        return False, ""

    @staticmethod
    def _download_returns(tickers: list[str]) -> pd.DataFrame:
        """
        Download ~30 trading days of adjusted close for *tickers* via Alpaca
        and return daily percentage returns.  Empty DataFrame on failure.
        """
        try:
            alpaca = AlpacaDataClient()
            close_dict: dict[str, pd.Series] = {}
            for t in tickers:
                try:
                    bars = alpaca.get_bars(t, "1Day", limit=PortfolioManager.LOOKBACK_DAYS)
                    if not bars.empty and "Close" in bars.columns:
                        close_dict[t] = bars["Close"]
                except Exception as exc:
                    log.debug("Alpaca bars failed for %s in correlation check: %s", t, exc)

            if not close_dict:
                return pd.DataFrame()

            close = pd.DataFrame(close_dict)
            returns = close.pct_change().dropna()
            return returns
        except Exception as exc:
            log.warning("Price download failed: %s", exc)
            return pd.DataFrame()

    def _log_violation(
        self,
        ticker: str,
        strategy: str,
        amount_usd: float,
        violation_type: str,
        reason: str,
    ) -> None:
        try:
            self._db.log_portfolio_violation(
                ticker         = ticker,
                violation_type = violation_type,
                reason         = reason,
                strategy       = strategy,
                amount_usd     = amount_usd,
            )
        except Exception as exc:
            log.warning("Could not persist portfolio violation: %s", exc)

    def _recently_stopped(self, ticker: str) -> tuple[bool, "str | None"]:
        """(blocked, reason) view of :meth:`_reentry_lock_status`."""
        lock = self._reentry_lock_status(ticker)
        if lock is None:
            return False, None
        return True, lock["reason"]

    def _reentry_lock_status(self, ticker: str) -> "dict | None":
        """Return the active re-entry lock for *ticker*, or None.

        Locked when the ticker's LAST closed round-trip ended in a stop-loss
        exit (see the module constants for the classification) and fewer than
        ``_COOLDOWN_SESSIONS + 1`` US trading sessions have passed since that
        exit — same session = 0, next trading day = 1; weekends and full-day
        holidays are not sessions (``data.market_calendar``).

        The returned dict carries what the log row needs::

            exit_kind      "stop_loss" | "trailing_stop"
            stop_at        ISO timestamp of the closing SELL
            stop_date      New York date of that SELL
            gap_sessions   sessions elapsed since the stop (as of today)
            remaining      sessions still locked after today
            eligible_from  first New York date a BUY is allowed again
            reason         human-readable sentence for logs / violations

        Fails OPEN on any ambiguity (no closed round-trip, no opening
        stop_loss, unparseable prices/dates) or read error — a guard bug must
        never block all trading.
        """
        ticker = ticker.upper()
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT action, price, executed_price, stop_loss, created_at "
                    "FROM trade_history WHERE ticker = ? "
                    "ORDER BY created_at ASC, id ASC",
                    (ticker,),
                ).fetchall()
        except Exception as exc:
            log.warning("re-entry lock read failed for %s: %s", ticker, exc)
            return None

        # FIFO-pair BUYs with SELLs to isolate the LAST completed round-trip.
        open_buys: list = []
        last_rt: "tuple | None" = None  # (opening_buy_row, closing_sell_row)
        for r in rows:
            action = (r["action"] or "").upper()
            if action == "BUY":
                open_buys.append(r)
            elif action == "SELL":
                if open_buys:
                    last_rt = (open_buys.pop(0), r)  # FIFO
        if last_rt is None:
            return None  # never closed a round-trip → nothing to lock

        buy, sell = last_rt
        stop = buy["stop_loss"]
        if stop is None:
            return None  # cannot classify a stop without the opening stop

        close_px = sell["executed_price"]
        if close_px is None:
            close_px = sell["price"]
        if close_px is None:
            return None

        try:
            stop = float(stop)
            close_px = float(close_px)
            sell_dt = datetime.fromisoformat(sell["created_at"])
        except (TypeError, ValueError):
            return None
        if stop <= 0:
            return None
        if sell_dt.tzinfo is None:
            sell_dt = sell_dt.replace(tzinfo=timezone.utc)

        # Classification — price-vs-entry-stop first (blind, no PM row needed).
        if close_px <= stop * (1.0 + _COOLDOWN_STOP_TOL):
            exit_kind = "stop_loss"
        elif REENTRY_LOCK_INCLUDE_TRAILING and self._pm_logged_stop_exit(ticker, sell_dt):
            exit_kind = "trailing_stop"
        else:
            return None  # target / other exit → no lock

        # Trading-session gap between the stop and today, in New York dates.
        try:
            stop_date = sell_dt.astimezone(NY_TZ).date()
            today = datetime.now(NY_TZ).date()
            if stop_date > today:
                return None  # future-dated anomaly → fail open
            gap = us_sessions_between(stop_date, today)
            eligible_from = stop_date
            for _ in range(_COOLDOWN_SESSIONS + 1):
                eligible_from = next_us_trading_day(eligible_from)
        except Exception as exc:
            log.warning("re-entry lock gap calc failed for %s: %s", ticker, exc)
            return None

        if gap > _COOLDOWN_SESSIONS:
            return None

        remaining = _COOLDOWN_SESSIONS - gap
        label = "stop-loss" if exit_kind == "stop_loss" else "trailing-stop"
        reason = (
            f"Re-entry lock: {ticker} {label} exit on {stop_date.isoformat()} "
            f"({gap} of {_COOLDOWN_SESSIONS} trading session{'' if _COOLDOWN_SESSIONS == 1 else 's'} elapsed, "
            f"{remaining} remaining) — no BUY before {eligible_from.isoformat()}"
        )
        return {
            "exit_kind": exit_kind,
            "stop_at": sell_dt.isoformat(),
            "stop_date": stop_date.isoformat(),
            "gap_sessions": gap,
            "remaining": remaining,
            "eligible_from": eligible_from.isoformat(),
            "reason": reason,
        }

    def _pm_logged_stop_exit(self, ticker: str, sell_dt: datetime) -> bool:
        """True when PositionManager logged a 'stop_loss_triggered' SELL for
        *ticker* around *sell_dt* (its signal_events row lands within seconds
        of the trade_history row).  Used only for the trailing-stop option;
        any read problem counts as "no such row" (fail open)."""
        try:
            lo = (sell_dt - timedelta(seconds=_PM_EXIT_MATCH_BEFORE_S)).astimezone(timezone.utc)
            hi = (sell_dt + timedelta(seconds=_PM_EXIT_MATCH_AFTER_S)).astimezone(timezone.utc)
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT 1 FROM signal_events WHERE ticker = ? "
                    "AND strategy = 'PositionManager' AND signal = 'SELL' "
                    "AND bull_case LIKE 'stop_loss_triggered%' "
                    "AND timestamp BETWEEN ? AND ? LIMIT 1",
                    (ticker, lo.isoformat(), hi.isoformat()),
                ).fetchone()
            return row is not None
        except Exception as exc:
            log.warning("re-entry lock PM-row lookup failed for %s: %s", ticker, exc)
            return False

    def _log_reentry_lock_event(
        self,
        ticker: str,
        strategy: str,
        session: "str | None",
        price: "float | None",
        lock: dict,
    ) -> None:
        """Write the rejected BUY to signal_events (never raises).

        Row shape: strategy='PortfolioManager', signal='HOLD',
        signal_path='REENTRY_LOCK', trade_executed=0; bear_case carries the
        machine-readable detail (exit kind, stop timestamp, sessions elapsed /
        remaining, eligible date), bull_case the strategy that asked.
        """
        try:
            from analytics.signal_logger import SignalLogger
            SignalLogger(db=self._db).log({
                "session": session,
                "ticker": ticker,
                "strategy": "PortfolioManager",
                "signal": "HOLD",
                "signal_path": "REENTRY_LOCK",
                "trade_executed": 0,
                "price_at_signal": price,
                "bull_case": f"BUY requested by {strategy}",
                "bear_case": (
                    f"reentry_lock: {lock['exit_kind']} exit at {lock['stop_at']}; "
                    f"sessions_elapsed={lock['gap_sessions']}; "
                    f"sessions_remaining={lock['remaining']}; "
                    f"lock_sessions={_COOLDOWN_SESSIONS}; "
                    f"eligible_from={lock['eligible_from']}"
                ),
                "debate_outcome": "BUY_REJECTED",
            })
        except Exception as exc:
            log.warning("re-entry lock signal_events write failed for %s: %s", ticker, exc)

    def _check_drawdown_halt(self) -> tuple[bool, str]:
        """Return (halted, reason). Reason is empty when not halted.

        Reads from portfolio_peak — the peak is maintained by the daily
        scheduler (`_fetch_session_account_balance`) which calls
        Database.update_portfolio_peak each session. Any DB error here
        is non-fatal: better to allow a trade than to block on a transient
        read error (kill switch covers true emergencies).
        """
        try:
            state = self._db.get_drawdown_state()
        except Exception as exc:
            log.warning("Drawdown state read failed (allowing trade): %s", exc)
            return False, ""
        if not state.get("halted"):
            return False, ""
        reason = state.get("halt_reason") or "Drawdown halt active"
        return True, f"Drawdown halt: {reason} — manual unlock required"

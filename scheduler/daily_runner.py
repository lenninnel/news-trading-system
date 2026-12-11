"""
Async batch runner and daemon scheduler for the News Trading System.

Processes a watchlist of tickers concurrently using ``asyncio.gather()``
with configurable concurrency limits.  Prints progress after each ticker.

Usage::

    # Run now with default watchlist — analysis only, no orders.
    # Balance: IBKR NetLiquidation, else IBKR snapshot < 24 h, else abort.
    python -m scheduler.daily_runner --now

    # Send orders (explicit opt-in, same as main.py)
    python -m scheduler.daily_runner --now --execute

    # Custom watchlist + explicit balance
    python -m scheduler.daily_runner --now --watchlist AAPL,MSFT,NVDA --balance 25000

    # More concurrent workers
    python -m scheduler.daily_runner --now --workers 8

    # Run as daemon (4 scheduled runs/day, weekdays only)
    python -m scheduler.daily_runner --daemon

    # Benchmark: sync vs async on 10 tickers
    python -m scheduler.daily_runner --benchmark
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

from execution.account_balance import (
    SNAPSHOT_MAX_AGE,
    balance_or_exit,
    fresh_ibkr_snapshot,
    snapshot_age,
)
from orchestrator.coordinator import Coordinator

log = logging.getLogger(__name__)

# Default watchlist — 18 core US tickers (synced with config/watchlist.yaml)
DEFAULT_WATCHLIST = [
    "META", "JPM", "AMZN", "XOM", "CVX",
    "BAC", "PFE", "TSLA", "NVDA", "COIN",
    "MSTR", "SMCI", "VRT", "AXON", "UNH",
    "COST", "BE", "NBIS",
]


# ── Progress tracker ──────────────────────────────────────────────────

class _ProgressTracker:
    """Thread-safe progress counter for async batch runs."""

    def __init__(self, total: int) -> None:
        self._total = total
        self._completed = 0
        self._lock = asyncio.Lock()
        self._results: list[str] = []

    async def record(self, ticker: str, result: dict | None, error: str | None) -> None:
        async with self._lock:
            self._completed += 1
            idx = self._completed
        if error:
            line = f"[{idx}/{self._total}] {ticker} x FAILED — {error}"
        else:
            sig = result.get("combined_signal", "?")
            conf = result.get("confidence", 0)
            elapsed = result.get("elapsed_s", 0)
            line = f"[{idx}/{self._total}] {ticker} \u2713 {sig} ({conf:.0%}) — {elapsed:.1f}s"
        print(line, flush=True)
        async with self._lock:
            self._results.append(line)

    @property
    def lines(self) -> list[str]:
        return list(self._results)


# ── Single-ticker wrapper ─────────────────────────────────────────────

async def _process_ticker(
    coordinator: Coordinator,
    ticker: str,
    *,
    account_balance: float,
    execute: bool,
    api_semaphore: asyncio.Semaphore,
    data_semaphore: asyncio.Semaphore,
    db_lock: asyncio.Lock,
    worker_semaphore: asyncio.Semaphore,
    tracker: _ProgressTracker,
    session: str | None = None,
    session_type: str = "signal",
    scanner_candidates: set[str] | None = None,
) -> dict | None:
    """Process one ticker under the worker semaphore, report progress."""
    async with worker_semaphore:
        try:
            result = await coordinator.analyse_ticker_async(
                ticker,
                account_balance=account_balance,
                execute=execute,
                api_semaphore=api_semaphore,
                data_semaphore=data_semaphore,
                db_lock=db_lock,
                session=session,
                session_type=session_type,
                scanner_candidates=scanner_candidates,
            )
            await tracker.record(ticker, result, None)
            return result
        except Exception as exc:
            await tracker.record(ticker, None, str(exc))
            return None


# ── Batch runner ──────────────────────────────────────────────────────

async def run_batch(
    tickers: list[str],
    *,
    workers: int = 5,
    account_balance: float,
    execute: bool = False,
    session: str | None = None,
    session_type: str = "signal",
    macro_context: str = "",
    scanner_candidates: set[str] | None = None,
    block_new_buys: str | None = None,
) -> dict:
    """
    Analyse a list of tickers concurrently.

    Args:
        tickers:         List of ticker symbols.
        workers:         Max concurrent tickers.
        account_balance: Account size in USD (required — live NetLiquidation,
                         an IBKR snapshot or an explicit --balance; never a
                         default).
        execute:         When True, execute trades via broker.
        session:         Trading session name (e.g. "US_OPEN").
        session_type:    "signal" | "execution" | "monitor".
        macro_context:   Session-level macro block from MacroContextAgent.
                         Empty string when the feature is off. Recorded via
                         the macro_context_used flag in signal_events.
        block_new_buys:  Reason string; when set, the session opens no new
                         position (the scheduler has no trustworthy account
                         balance). Exits are unaffected.

    Returns:
        dict with keys: results, elapsed_s, success_count, fail_count.
    """
    api_semaphore = asyncio.Semaphore(5)
    data_semaphore = asyncio.Semaphore(10)
    db_lock = asyncio.Lock()
    worker_semaphore = asyncio.Semaphore(workers)
    tracker = _ProgressTracker(len(tickers))

    coordinator = Coordinator(macro_context=macro_context)
    if block_new_buys:
        # Fail closed: if the BUY block cannot be armed, nothing executes.
        try:
            coordinator._portfolio_manager.block_new_buys(block_new_buys)
        except Exception as exc:
            log.error(
                "BUY block could not be armed (%s) — session runs analysis-only",
                exc,
            )
            execute = False
    else:
        # Push the live account balance into the PortfolioManager so its
        # MAX_DEPLOYED_PCT cap (60% of account) is computed against the
        # actual NetLiquidation. Without it the PortfolioManager has no
        # balance and refuses every new position.
        try:
            coordinator._portfolio_manager.set_account_balance(account_balance)
        except Exception as exc:
            log.warning("PortfolioManager balance update failed (non-fatal): %s", exc)

    t0 = time.monotonic()

    try:
        tasks = [
            _process_ticker(
                coordinator,
                ticker,
                account_balance=account_balance,
                execute=execute,
                api_semaphore=api_semaphore,
                data_semaphore=data_semaphore,
                db_lock=db_lock,
                worker_semaphore=worker_semaphore,
                tracker=tracker,
                session=session,
                session_type=session_type,
                scanner_candidates=scanner_candidates,
            )
            for ticker in tickers
        ]

        results = await asyncio.gather(*tasks)
    finally:
        if hasattr(coordinator, 'paper_trader') and hasattr(coordinator.paper_trader, 'disconnect'):
            try:
                coordinator.paper_trader.disconnect()
            except Exception:
                pass

    elapsed = time.monotonic() - t0
    success = sum(1 for r in results if r is not None)

    return {
        "results": results,
        "elapsed_s": round(elapsed, 2),
        "success_count": success,
        "fail_count": len(tickers) - success,
    }


# ── Sync runner (for comparison) ──────────────────────────────────────

def run_batch_sync(
    tickers: list[str],
    *,
    account_balance: float,
    execute: bool = False,
) -> dict:
    """
    Analyse tickers sequentially (for benchmarking).

    Returns:
        dict with keys: results, elapsed_s, success_count, fail_count.
    """
    coordinator = Coordinator()
    t0 = time.monotonic()
    results = []
    for i, ticker in enumerate(tickers, 1):
        try:
            r = coordinator.run_combined(
                ticker,
                verbose=False,
                account_balance=account_balance,
                execute=execute,
            )
            sig = r.get("combined_signal", "?")
            conf = r.get("confidence", 0)
            elapsed_tick = time.monotonic() - t0
            print(f"[{i}/{len(tickers)}] {ticker} \u2713 {sig} ({conf:.0%}) — {elapsed_tick:.1f}s (sync)")
            results.append(r)
        except Exception as exc:
            print(f"[{i}/{len(tickers)}] {ticker} x FAILED — {exc} (sync)")
            results.append(None)

    elapsed = time.monotonic() - t0
    success = sum(1 for r in results if r is not None)
    return {
        "results": results,
        "elapsed_s": round(elapsed, 2),
        "success_count": success,
        "fail_count": len(tickers) - success,
    }


# ── Daemon scheduler ─────────────────────────────────────────────────

# Session-specific watchlists (fallback — prefer YAML config).
# XETRA tickers are dropped from the live watchlist as of 2026-04-09; the
# scheduler entries below stay in place but resolve to an empty ticker list,
# making the XETRA sessions effective no-ops until tickers are re-added.
_XETRA_TICKERS: list[str] = []

# Session types:
#   "signal"    — full signal generation, store forward signals for next session
#   "pre_signal"— lightweight signal refresh (news + sentiment + debate, no TA)
#   "execution" — validate yesterday's EOD signals, execute if conditions hold
#   "monitor"   — lightweight position check only, no new signals
#
# Schedule: 8 runs per weekday, times in exchange time (New York for US,
# Berlin for XETRA, EOD on UTC) — B7, 2026-12-09.  Times come from
# config/sessions.py (single source of truth shared with api/main.py);
# per-session metadata stays here.  Never read run["hour"]/run["minute"]
# as a UTC clock time: use _session_time_utc(run, day).
from config.sessions import SCHEDULE as _BASE_SCHEDULE
from config.sessions import session_fires_at as _session_fires_at
from config.sessions import session_runs_on as _session_runs_on
from config.sessions import session_time_utc as _session_time_utc

_SESSION_METADATA = {
    "XETRA_PRE":      {"tickers": _XETRA_TICKERS, "workers": 2, "eod": False, "session_type": "pre_signal"},
    "XETRA_OPEN":     {"tickers": _XETRA_TICKERS, "workers": 2, "eod": False, "session_type": "signal"},
    "PREMARKET_SCAN": {"tickers": None,           "workers": 1, "eod": False, "session_type": "scanner"},
    "US_PRE":         {"tickers": None,           "workers": 3, "eod": False, "session_type": "signal"},
    "PEAD_OPEN":      {"tickers": None,           "workers": 3, "eod": False, "session_type": "signal"},
    "US_OPEN":        {"tickers": None,           "workers": 3, "eod": False, "session_type": "execution"},
    "MIDDAY":         {"tickers": None,           "workers": 3, "eod": False, "session_type": "monitor"},
    "EOD":            {"tickers": None,           "workers": 3, "eod": True,  "session_type": "signal"},
}

SCHEDULE = [
    {**entry, **_SESSION_METADATA[entry["name"]]}
    for entry in _BASE_SCHEDULE
]

# ── Weekly jobs ──────────────────────────────────────────────────────────────
# Cron-style entries that fire on a specific weekday rather than every weekday.
# Entries here are dispatched by ``_execute_weekly_run`` (not _execute_run) and
# DO NOT participate in the ticker pipeline.
WEEKLY_JOBS: list[dict] = [
    {
        "name": "SECTOR_CORRELATION",
        "weekday": 6,   # Sunday (Mon=0 .. Sun=6)
        "hour": 6,
        "minute": 0,
        "kind": "weekly",
    },
]

# End of the trading window (UTC).  The start is the first session of the
# day (XETRA_PRE, 08:45 Berlin), which moves in UTC with DST.
_WINDOW_END   = (23, 0)   # 23:00 (EOD at 22:45 UTC must still count as open)


def _runner_id() -> str:
    """Stable identifier for *this* daemon process.

    Used in logs / Telegram so that two daemons firing the same session
    after a Railway rolling deploy can be told apart at a glance.
    """
    return (
        os.environ.get("RAILWAY_REPLICA_ID")
        or os.environ.get("RAILWAY_DEPLOYMENT_ID")
        or os.environ.get("RAILWAY_GIT_COMMIT_SHA", "")[:7]
        or os.environ.get("HOSTNAME")
        or f"pid-{os.getpid()}"
    )


def _is_execution_allowed() -> tuple[bool, str]:
    """
    Check whether trade execution is allowed based on environment.

    Returns (allowed, reason).

    Rules:
      1. EXECUTE_TRADES=false  → blocked (explicit toggle)
      2. Not on Railway AND EXECUTE_TRADES not explicitly "true"
         → blocked (prevents accidental local execution)
      3. Otherwise → allowed
    """
    env_val = os.environ.get("EXECUTE_TRADES", "").strip().lower()

    # Explicit disable
    if env_val == "false":
        return False, "EXECUTE_TRADES=false"

    # Local safety: block unless explicitly opted-in
    on_railway = bool(os.environ.get("RAILWAY_ENVIRONMENT"))
    if not on_railway and env_val != "true":
        return False, "not running on Railway and EXECUTE_TRADES != true"

    return True, "ok"


class DailyScheduler:
    """
    Daemon that sleeps between the daily trading runs (weekdays, UTC).

    Runs (exchange time, config/sessions.py): XETRA_PRE (08:45 Berlin),
          XETRA_OPEN (09:00 Berlin), PREMARKET_SCAN (09:00 New York),
          US_PRE (09:15), PEAD_OPEN (09:45), US_OPEN (10:30), MIDDAY (14:00),
          EOD (22:45 UTC, after the 22:30 UTC daily_ohlc ingest).

    Calendar (config/sessions.py, since 2026-09-23): US sessions exist only
    on US trading days (data/market_calendar.py) and, except EOD, only
    before that day's New York close — so on a NYSE holiday only the (empty)
    XETRA sessions fire, and on an early-close day (13:00 ET) MIDDAY is
    skipped.  The watchdog, the API and the MCP server use the same rule.
    """

    def __init__(self, full_watchlist: list[str] | None = None) -> None:
        self._full_watchlist = full_watchlist or self._load_watchlist()
        self._tg = self._build_telegram()

    @staticmethod
    def _load_watchlist() -> list[str]:
        path = Path(__file__).resolve().parent.parent / "config" / "watchlist.yaml"
        try:
            with open(path) as fh:
                cfg = yaml.safe_load(fh) or {}
            return cfg.get("watchlist", DEFAULT_WATCHLIST)
        except Exception:
            return DEFAULT_WATCHLIST

    def _run_post_session_review(
        self,
        session: str,
        tickers: list[str],
        batch: dict,
    ) -> None:
        """Run PostSessionReviewer and persist / deliver the result.

        Fire-and-forget helper: the reviewer's own flag gating + fallback
        to "" handles the disabled case. On any unexpected failure we log
        and return — the session has already completed, nothing to roll
        back.

        Responsibilities split from the agent:
            1. Extract a lightweight signals list from the batch results
               (the agent doesn't touch the full Coordinator output).
            2. Call the agent (async; wrap in asyncio.run since we're
               on the sync _execute_run hot path).
            3. Send the text via Telegram (self._tg).
            4. Log the review to signal_events under strategy
               "PostSessionReviewer" so the text is retrievable later.
        """
        # 1. Build the signals list the agent expects: one dict per
        #    ticker with the fields the prompt / flags need.
        signals: list[dict] = []
        for r in (batch.get("results") or []):
            if not r:
                continue
            execution = r.get("execution") or {}
            signals.append({
                "ticker": r.get("ticker"),
                "signal": r.get("combined_signal") or r.get("signal"),
                "confidence": r.get("confidence"),
                # Q-014: debate removed — kept as a key for prompt-shape
                # stability in the reviewer, always None now.
                "debate_outcome": None,
                "trade_executed": bool(execution.get("trade_id")),
            })

        # 2. Run the agent. The reviewer has its own ENABLE flag check —
        #    returns "" immediately if disabled or on any failure.
        reviewer = getattr(self, "_reviewer", None)
        if reviewer is None:
            try:
                from agents.post_session_reviewer import PostSessionReviewer
                reviewer = PostSessionReviewer()
            except Exception as exc:
                log.warning("PostSessionReviewer: could not create reviewer: %s", exc)
                return
        try:
            review_text = asyncio.run(
                reviewer.review(session, tickers, signals)
            )
        except Exception as exc:
            log.warning("PostSessionReviewer: agent call failed: %s", exc)
            review_text = ""

        if not review_text:
            return  # disabled or failed; nothing more to do

        # 3. Telegram
        if self._tg:
            try:
                self._tg._send(review_text)
            except Exception as exc:
                log.warning("PostSessionReviewer: Telegram send failed: %s", exc)

        # 4. signal_events row for later retrieval
        try:
            from analytics.signal_logger import SignalLogger
            SignalLogger().log({
                "session": session,
                "ticker": "SESSION",  # sentinel — not a real ticker
                "strategy": "PostSessionReviewer",
                "signal": "REVIEW",
                "bull_case": review_text,
            })
        except Exception as exc:
            log.warning("PostSessionReviewer: signal_events log failed: %s", exc)

    @staticmethod
    def _fetch_macro_context(session: str) -> str:
        """Run ``MacroContextAgent.get_context`` in a fresh event loop.

        This is called from the sync ``_execute_run`` path before
        ``asyncio.run(run_batch(...))``. MacroContextAgent itself handles
        the ENABLE_MACRO_CONTEXT feature flag, US-only session filter, and
        timeout — returning an empty string on any failure. We just route
        the call through a dedicated ``asyncio.run`` so the subsequent
        ``run_batch`` call still starts with a clean loop.
        """
        try:
            from agents.macro_context_agent import MacroContextAgent
            agent = MacroContextAgent()
            return asyncio.run(agent.get_context(session))
        except Exception as exc:
            log.warning("MacroContext fetch failed (non-fatal): %s", exc)
            return ""

    @staticmethod
    def _load_us_tickers_core() -> list[str]:
        """Load raw US core watchlist — no scanner layering.

        Used by the scanner itself (to avoid infinite recursion) and as the
        safety-floor fallback when the scanner is disabled or has no fresh
        output.
        """
        path = Path(__file__).resolve().parent.parent / "config" / "watchlist.yaml"
        try:
            with open(path) as fh:
                cfg = yaml.safe_load(fh) or {}
            us = cfg.get("us_tickers")
            if us:
                return us
        except Exception:
            pass
        # Fallback: full watchlist minus XETRA
        return [t for t in DEFAULT_WATCHLIST if not t.endswith(".XETRA")]

    # Safety cap on session ticker count to bound per-session API cost even
    # when the scanner floods candidates on a volatile day.
    _US_SESSION_TICKER_CAP = 30
    # Tier-2 scanner-candidate cap. Scanner picks skip the bull/bear debate
    # (Sonnet) so every additional candidate is cheap, but we still cap at a
    # small number to keep signal-generation latency bounded.
    _SCANNER_CANDIDATE_CAP = 10

    @staticmethod
    def _resolve_scanner_additions(core: list[str]) -> list[str]:
        """Return the ordered list of scanner-only tickers to add alongside
        *core*. Empty when the scanner is disabled or the candidate cache is
        missing / stale. Caller handles merging and logging.
        """
        try:
            from scripts.premarket_scanner import (
                _is_scanner_enabled,
                load_premarket_candidates,
            )
        except Exception as exc:
            log.warning("Scanner module import failed: %s", exc)
            return []

        if not _is_scanner_enabled():
            return []

        try:
            candidates = load_premarket_candidates()
        except Exception as exc:
            log.warning("Candidates load failed: %s", exc)
            return []

        if not candidates:
            return []

        core_upper = {t.upper() for t in core}
        added: list[str] = []
        for c in candidates:
            ticker = (c.get("ticker") or "").upper()
            if not ticker or ticker in core_upper or ticker in added:
                continue
            added.append(ticker)
            if len(added) >= DailyScheduler._SCANNER_CANDIDATE_CAP:
                break
        return added

    @staticmethod
    def _load_us_tickers() -> list[str]:
        """Load US tickers for today's sessions.

        When ENABLE_PREMARKET_SCANNER=true and a fresh
        premarket_candidates.json exists, merges the scanner's
        high-confidence picks (conf ≥ 0.8, up to _SCANNER_CANDIDATE_CAP
        tickers) with the core watchlist — deduplicated and capped at
        _US_SESSION_TICKER_CAP overall so a volatile day doesn't blow
        out API budget. Otherwise returns the raw core watchlist —
        preserving legacy behaviour.
        """
        core = DailyScheduler._load_us_tickers_core()
        added = DailyScheduler._resolve_scanner_additions(core)
        if not added:
            return core

        merged = list(core) + added
        if len(merged) > DailyScheduler._US_SESSION_TICKER_CAP:
            truncated = len(merged) - DailyScheduler._US_SESSION_TICKER_CAP
            merged = merged[: DailyScheduler._US_SESSION_TICKER_CAP]
            log.info("Capped session ticker list at %d (dropped %d)",
                     DailyScheduler._US_SESSION_TICKER_CAP, truncated)

        kept_added = [t for t in added if t in merged]
        if kept_added:
            log.info("Added %d pre-market candidates to session (Tier 2, debate skipped): %s",
                     len(kept_added), ", ".join(kept_added))
            print(f"[scheduler] Added {len(kept_added)} pre-market candidates: "
                  f"{', '.join(kept_added)}", flush=True)

        return merged

    @staticmethod
    def _load_scanner_candidate_tickers() -> set[str]:
        """Return the upper-cased tickers that came from the scanner this
        session (Tier 2). These skip the bull/bear debate in the coordinator.

        Empty set when the scanner is disabled, the cache is missing/stale,
        or any failure occurs — fail-safe so a broken scanner never causes
        every ticker to be treated as scanner tier.
        """
        try:
            core = DailyScheduler._load_us_tickers_core()
            added = DailyScheduler._resolve_scanner_additions(core)
        except Exception as exc:
            log.warning("Scanner candidate set load failed (defaulting to empty): %s", exc)
            return set()
        return {t.upper() for t in added}

    @staticmethod
    def _load_xetra_tickers() -> list[str]:
        """Load XETRA tickers from watchlist.yaml (xetra_tickers key)."""
        path = Path(__file__).resolve().parent.parent / "config" / "watchlist.yaml"
        try:
            with open(path) as fh:
                cfg = yaml.safe_load(fh) or {}
            xetra = cfg.get("xetra_tickers")
            if xetra:
                return xetra
        except Exception:
            pass
        return _XETRA_TICKERS

    @staticmethod
    def _claim_session_slot(session_name: str) -> bool:
        """Atomically claim today's slot for *session_name*.

        Returns True if this caller is the first to run the session today
        (and should proceed), False if another runner already claimed it.

        Uses an ``INSERT OR IGNORE`` against a tiny ``session_runs`` table
        in the shared SQLite database. SQLite serialises writes with file
        locks, so two daemons sharing /data on Railway will see exactly
        one INSERT succeed — the loser's INSERT no-ops with rowcount 0.

        On any DB error this fails OPEN (returns True) so we never block
        a real run because of a transient connectivity issue.
        """
        try:
            from storage.database import _resolve_db_path
            db_path = _resolve_db_path()
        except Exception as exc:
            log.warning("Could not resolve DB path for slot claim: %s", exc)
            return True

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        started_at = datetime.now(timezone.utc).isoformat()
        runner_id = _runner_id()

        try:
            with sqlite3.connect(db_path, timeout=10) as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS session_runs ("
                    " session TEXT NOT NULL,"
                    " run_date TEXT NOT NULL,"
                    " started_at TEXT NOT NULL,"
                    " runner_id TEXT,"
                    " PRIMARY KEY (session, run_date)"
                    ")"
                )
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO session_runs "
                    "(session, run_date, started_at, runner_id) VALUES (?, ?, ?, ?)",
                    (session_name, today, started_at, runner_id),
                )
                conn.commit()
                claimed = cursor.rowcount > 0
            if claimed:
                log.info(
                    "[%s] Claimed session slot for %s (runner=%s)",
                    session_name, today, runner_id,
                )
            else:
                log.info(
                    "[%s] Slot for %s already claimed (this runner=%s)",
                    session_name, today, runner_id,
                )
            return claimed
        except Exception as exc:
            log.warning(
                "[%s] Slot claim failed (%s) — failing open",
                session_name, exc,
            )
            return True

    @staticmethod
    def _build_telegram():
        try:
            from notifications.telegram_bot import TelegramNotifier
            token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
            chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
            if token and chat_id:
                return TelegramNotifier(bot_token=token, chat_id=chat_id)
            log.warning(
                "Telegram disabled — TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set"
            )
        except Exception as exc:
            log.warning("Failed to build TelegramNotifier: %s", exc)
        return None

    # ── Helper methods ────────────────────────────────────────────────

    @staticmethod
    def _annotate_session_slot(session_name: str, note: str) -> None:
        """Write a free-text note onto today's ``session_runs`` row.

        Used by the bar-freshness gate ("ABORTED: …" / "SKIPPED …") so the
        watchdog can tell an aborted session from one that ran.  The
        column is added on first use (additive, idempotent); any failure
        is logged and swallowed — the Telegram alert is the primary path.
        """
        try:
            from storage.database import _resolve_db_path
            db_path = _resolve_db_path()
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            with sqlite3.connect(db_path, timeout=10) as conn:
                try:
                    conn.execute("ALTER TABLE session_runs ADD COLUMN note TEXT")
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise
                conn.execute(
                    "UPDATE session_runs SET note = ? WHERE session = ? AND run_date = ?",
                    (note[:500], session_name, today),
                )
                conn.commit()
        except Exception as exc:
            log.warning("[%s] session_runs note failed (non-fatal): %s",
                        session_name, exc)

    def _apply_bar_freshness_gate(
        self, run_name: str, session_type: str, tickers: list[str],
    ) -> list[str] | None:
        """Refuse to compute signals on a stale daily bar.

        Returns the (possibly reduced) ticker list to run, or ``None`` when
        the session must not run at all.  See scheduler/bar_freshness.py
        for the rules.  Fails OPEN on unexpected errors: a broken check is
        logged loudly but never blocks a session by itself.
        """
        from config.settings import (
            BAR_FRESHNESS_EOD_WAIT_S,
            BAR_FRESHNESS_GATE_ENABLED,
            BAR_FRESHNESS_POLL_S,
        )
        from scheduler.bar_freshness import (
            GATED_SESSION_TYPES,
            POST_INGEST_SESSIONS,
            check_bar_freshness,
        )

        if not BAR_FRESHNESS_GATE_ENABLED or session_type not in GATED_SESSION_TYPES:
            return tickers
        try:
            from storage.database import Database
            db = Database()
            result = check_bar_freshness(db, run_name, tickers)

            # EOD starts 15 min after the ingest timer; give a late ingest
            # a bounded chance to land before judging.
            if result.verdict != "ok" and run_name in POST_INGEST_SESSIONS:
                deadline = time.monotonic() + max(0, BAR_FRESHNESS_EOD_WAIT_S)
                while result.verdict != "ok" and time.monotonic() < deadline:
                    log.warning(
                        "[%s] store not fresh yet (%s) — waiting %ds for the ingest",
                        run_name, result.summary(), BAR_FRESHNESS_POLL_S,
                    )
                    time.sleep(max(1, BAR_FRESHNESS_POLL_S))
                    result = check_bar_freshness(db, run_name, tickers)
        except Exception as exc:
            log.error("[%s] bar freshness gate crashed — failing OPEN: %s",
                      run_name, exc, exc_info=True)
            return tickers

        if result.verdict == "ok":
            log.info("[%s] %s", run_name, result.summary())
            return tickers

        summary = result.summary()
        log.error("[%s] %s", run_name, summary)
        print(f"[scheduler] {run_name}: {summary}", flush=True)
        if result.verdict == "abort":
            note = f"ABORTED: stale daily bars ({summary})"
            self._annotate_session_slot(run_name, note)
            if self._tg:
                try:
                    self._tg._send(
                        f"\U0001f6d1 *{run_name} ABORTED — stale daily bars*\n"
                        f"Expected MAX(date)={result.expected.isoformat()}, all "
                        f"{len(result.checked)} store tickers behind. "
                        f"No signals were computed. Check nts-ohlc-ingest."
                    )
                except Exception as tg_exc:
                    log.warning("Telegram stale-bar alert failed: %s", tg_exc)
            return None

        kept = [t for t in tickers if t not in result.stale]
        note = (
            f"SKIPPED {len(result.stale)} ticker(s) on stale bars: "
            + ", ".join(sorted(result.stale))
        )
        self._annotate_session_slot(run_name, note)
        if self._tg:
            try:
                self._tg._send(
                    f"\u26a0\ufe0f *{run_name}: {len(result.stale)} ticker(s) skipped — "
                    f"stale daily bars*\n"
                    f"Expected MAX(date)={result.expected.isoformat()}: "
                    + ", ".join(f"{t}={d}" for t, d in sorted(result.stale.items()))
                    + f"\nRunning the remaining {len(kept)}."
                )
            except Exception as tg_exc:
                log.warning("Telegram stale-bar alert failed: %s", tg_exc)
        return kept

    def next_run_time(self, after: datetime | None = None) -> datetime:
        """Return the next scheduled run time (UTC) strictly after *after*.

        Considers both the weekday SCHEDULE and any WEEKLY_JOBS (e.g. the
        Sunday sector-correlation refresh) and returns whichever fires first.
        """
        now = after or datetime.now(timezone.utc)
        candidates: list[datetime] = []

        # Look at the next 14 days — enough to cover any weekend skip, the
        # first Sunday weekly job after a Friday EOD, and the longest US
        # holiday cluster (Christmas + weekend + New Year).
        for offset in range(14):
            day = (now + timedelta(days=offset)).replace(
                hour=0, minute=0, second=0, microsecond=0,
            )
            # Calendar binding (config/sessions.py): US sessions exist only
            # on US trading days and before that day's NY close (13:00 on
            # early-close days), XETRA sessions on weekdays.  Labor Day
            # 2026-09-07 fired all eight sessions on a closed market.
            for run in SCHEDULE:
                if not _session_runs_on(run, day.date())[0]:
                    continue
                t = _session_time_utc(run, day.date())
                if t > now:
                    candidates.append(t)
            for job in WEEKLY_JOBS:
                if day.weekday() == job["weekday"]:
                    t = day.replace(hour=job["hour"], minute=job["minute"])
                    if t > now:
                        candidates.append(t)

        return min(candidates)

    def seconds_until_next_run(self) -> int:
        """Seconds from now until the next scheduled run."""
        delta = self.next_run_time() - datetime.now(timezone.utc)
        return max(0, int(delta.total_seconds()))

    def current_session(self) -> str:
        """Return ``'XETRA_OPEN'``, ``'US_OPEN'``, ``'MIDDAY'``, ``'EOD'``, or ``'CLOSED'``."""
        now = datetime.now(timezone.utc)
        if now.weekday() >= 5:
            return "CLOSED"

        now_min = now.hour * 60 + now.minute
        end_min = _WINDOW_END[0] * 60 + _WINDOW_END[1]
        if now_min >= end_min:
            return "CLOSED"

        # Before the day's first session nothing has started -> CLOSED.
        session = "CLOSED"
        for run in SCHEDULE:
            if not _session_runs_on(run, now.date())[0]:
                continue   # US holiday / early-close casualty (config/sessions.py)
            if now >= _session_time_utc(run, now.date()):
                session = run["name"]
        return session

    # ── Main loop ─────────────────────────────────────────────────────

    def run_forever(self) -> None:
        """Sleep-loop daemon: find next run, sleep, execute, repeat."""
        log.info("DailyScheduler daemon started — %d tickers in full watchlist",
                 len(self._full_watchlist))
        print(f"[scheduler] Daemon started — full watchlist: "
              f"{', '.join(self._full_watchlist)}", flush=True)

        # Startup sanity: purge ghost positions AND trades with known
        # test-fixture prices. Mechanism is an exact-match whitelist
        # (see scripts/clean_ghost_trades.py:_KNOWN_TEST_PRICES) NOT a
        # <$200 threshold — the threshold approach deleted real TOL/XOM
        # trades on 2026-05-05 (fixed in commit 0bf2ba0).
        try:
            from scripts.clean_ghost_trades import clean_ghost_data, _resolve_db_path
            db_path = _resolve_db_path()
            result = clean_ghost_data(db_path, apply=True)
            n_pos = result["deleted_positions"]
            n_trades = result["deleted_trades"]
            if n_pos or n_trades:
                log.warning(
                    "[startup] Ghost cleanup: deleted %d positions, %d trades (fixture-price match)",
                    n_pos, n_trades,
                )
                print(f"[scheduler] Startup cleanup: removed {n_pos} ghost positions, "
                      f"{n_trades} ghost trades", flush=True)
                if self._tg:
                    try:
                        details = ", ".join(
                            f"{p['ticker']} @${p['avg_price']:.2f}"
                            for p in result["ghost_positions"]
                        )
                        self._tg._send(
                            f"\u26a0\ufe0f *Startup ghost cleanup*\n"
                            f"Deleted {n_pos} positions, {n_trades} trades (fixture-price match)\n"
                            f"Positions: {details or 'none'}"
                        )
                    except Exception:
                        pass
            else:
                log.info("[startup] Ghost cleanup: database clean")
        except Exception as exc:
            log.warning("Startup ghost cleanup failed: %s", exc)

        # Startup notification so we know the daemon is alive
        if self._tg:
            nrt = self.next_run_time()
            try:
                self._tg._send(
                    "\U0001f7e2 *News Trading Daemon started*\n"
                    f"Watchlist: {len(self._full_watchlist)} tickers\n"
                    f"Next run: {nrt.strftime('%Y-%m-%d %H:%M')} UTC"
                )
            except Exception as exc:
                log.warning("Telegram startup notification failed: %s", exc)

        # Create PostSessionReviewer once at startup (reused across sessions)
        self._reviewer = None
        try:
            from agents.post_session_reviewer import PostSessionReviewer
            self._reviewer = PostSessionReviewer()
            log.info("PostSessionReviewer initialised")
        except Exception as exc:
            log.warning("PostSessionReviewer init failed (non-fatal): %s", exc)

        # Start the intraday position manager (stop-loss / trailing-stop monitor)
        position_manager = None
        self._position_manager_trader = None
        try:
            from execution.broker_factory import create_trader
            from monitoring.position_manager import PositionManager
            # clientId=10 so this persistent monitor connection never
            # collides with per-session trading connections (which use
            # clientId 1/2/3). IBKR rejects duplicate clientIds, so a
            # shared id would block all trading sessions.
            #
            # Retry on connect failure: nts-trading and ibgateway.service
            # come up independently after host boot, and on a cold reboot
            # ibgateway can take 3+ minutes longer (IBC dialog handlers,
            # JTS auth). Without a retry loop a single boot-time race
            # leaves the monitor permanently dead until the next daemon
            # restart, so positions opened that day get no stop-loss
            # protection.
            backoffs = [5, 10, 20, 30, 60, 60]   # ~3 minutes total
            trader = None
            last_exc: Exception | None = None
            for attempt, wait_s in enumerate([0, *backoffs], start=1):
                if wait_s:
                    time.sleep(wait_s)
                try:
                    # sticky: this connection owns the resting exit orders
                    # (B5) and must come back as clientId 10 after a reconnect.
                    trader = create_trader(client_id=10, sticky_client_id=True)
                    if attempt > 1:
                        log.info(
                            "PositionManager IBKR connect succeeded on attempt %d",
                            attempt,
                        )
                    break
                except Exception as exc:
                    last_exc = exc
                    log.warning(
                        "PositionManager IBKR connect failed (attempt %d/%d): %s",
                        attempt, len(backoffs) + 1, exc,
                    )
            if trader is None:
                raise last_exc or RuntimeError(
                    "PositionManager could not connect to IBKR"
                )

            self._position_manager_trader = trader
            position_manager = PositionManager(
                trader=trader, notifier=self._tg,
            )
            position_manager.start()
            log.info("PositionManager background thread started")
            print("[scheduler] PositionManager started (60s interval)", flush=True)
        except Exception as exc:
            log.warning("PositionManager startup failed (non-fatal): %s", exc)
            # Loud Telegram alert: a silent dead monitor means the next
            # filled BUY has no stop-loss enforcement until next restart.
            if self._tg:
                try:
                    self._tg._send(
                        "\U0001f6a8 *PositionManager failed to start*\n"
                        f"`{str(exc)[:200]}`\n"
                        "Stop-loss / take-profit monitoring is OFFLINE "
                        "until the next daemon restart."
                    )
                except Exception:
                    pass

        # Run once immediately on startup if within trading hours
        last_executed: str | None = None
        session = self.current_session()
        if session != "CLOSED":
            startup_run = self._run_for_session(session)
            if startup_run:
                print(f"[scheduler] Immediate startup run: {startup_run['name']}",
                      flush=True)
                self._execute_run(startup_run)
                last_executed = startup_run["name"]

        try:
            while True:
                try:
                    nrt = self.next_run_time()
                    wait_s = max(0, math.ceil((nrt - datetime.now(timezone.utc)).total_seconds()))
                    run_info = self._run_for_time(nrt)
                    run_name = run_info["name"] if run_info else "UNKNOWN"

                    # Skip if this is the same session we just ran at startup
                    if run_info and run_info["name"] == last_executed and wait_s == 0:
                        log.info("Skipping %s — already executed at startup", run_name)
                        print(f"[scheduler] Skipping {run_name} — already ran at startup",
                              flush=True)
                        last_executed = None  # only skip once
                        continue

                    print(f"[scheduler] Next: {run_name} at "
                          f"{nrt.strftime('%Y-%m-%d %H:%M')} UTC ({wait_s}s away)",
                          flush=True)
                    log.info("Sleeping %ds until %s at %s", wait_s, run_name,
                             nrt.strftime("%H:%M"))

                    time.sleep(wait_s)

                    if run_info:
                        if run_info.get("kind") == "weekly":
                            self._execute_weekly_run(run_info)
                        else:
                            self._execute_run(run_info)
                        last_executed = run_info["name"]

                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    log.error("Unhandled exception in scheduler loop: %s", exc,
                              exc_info=True)
                    print(f"[scheduler] LOOP ERROR (restarting in 60s): {exc}", flush=True)
                    if self._tg:
                        try:
                            self._tg._send(
                                f"\U0001f6a8 *Scheduler loop crashed:*\n"
                                f"{str(exc)[:300]}\nRestarting in 60s\u2026"
                            )
                        except Exception:
                            pass
                    time.sleep(60)
        finally:
            if position_manager is not None:
                position_manager.stop()
                log.info("PositionManager stopped on shutdown")

    # ── Execution ─────────────────────────────────────────────────────

    def _run_for_time(self, dt: datetime) -> dict | None:
        # Daily runs only fire on days the session exists on (weekday,
        # and for US sessions a US trading day before the NY close).
        for run in SCHEDULE:
            if _session_fires_at(run, dt):
                if _session_runs_on(run, dt.astimezone(timezone.utc).date())[0]:
                    return run
        # Weekly jobs are weekday-specific
        for job in WEEKLY_JOBS:
            if (
                dt.weekday() == job["weekday"]
                and dt.hour == job["hour"]
                and dt.minute == job["minute"]
            ):
                return job
        return None

    def _run_for_session(self, session_name: str) -> dict | None:
        """Return the schedule entry matching the given session name."""
        for run in SCHEDULE:
            if run["name"] == session_name:
                return run
        return None

    @staticmethod
    def _session_allowed_today(run: dict) -> tuple[bool, str | None]:
        """Calendar guard shared with next_run_time / current_session.

        Belt-and-braces for callers that reach _execute_run without going
        through the scheduling path (a future manual trigger, a startup
        run on a day the clock-only check would accept).  Returns the
        ``config.sessions.session_runs_on`` verdict for today (UTC).
        """
        return _session_runs_on(run, datetime.now(timezone.utc).date())

    def _execute_run(self, run: dict) -> None:
        run_name = run["name"]
        session_type = run.get("session_type", "signal")

        # No US session on a NYSE holiday / behind an early close, no
        # session at all on a weekend.  Nothing is claimed or written: an
        # empty session_runs day is what the watchdog expects on such a
        # day (it uses the same calendar), and signal_events stays clean.
        allowed, why = self._session_allowed_today(run)
        if not allowed:
            log.info("Skipping %s — %s (no session on this day)", run_name, why)
            print(f"[scheduler] Skipping {run_name} — {why}", flush=True)
            return

        # Skip PRE sessions when disabled
        if session_type == "pre_signal":
            from config.settings import ENABLE_PRE_SESSIONS
            if not ENABLE_PRE_SESSIONS:
                log.info("Skipping %s — ENABLE_PRE_SESSIONS=false", run_name)
                print(f"[scheduler] Skipping {run_name} — PRE sessions disabled",
                      flush=True)
                return

        # Idempotency: prevent the same session from firing twice on the
        # same UTC day. This protects against deployment overlap (Railway
        # rolling deploys leave the old container alive briefly, so both
        # the old and new daemon would otherwise fire US_OPEN at 14:30,
        # each loading whichever watchlist.yaml is baked into its image).
        # The claim is atomic via SQLite INSERT OR IGNORE so any second
        # caller — same process or different container sharing /data —
        # sees the row already exists and bails out cleanly.
        if not self._claim_session_slot(run_name):
            log.warning(
                "[%s] Skipping — session already claimed today by another runner",
                run_name,
            )
            print(
                f"[scheduler] Skipping {run_name} — already ran today "
                f"(duplicate runner / deploy overlap)",
                flush=True,
            )
            # Only send Telegram for non-XETRA duplicates (XETRA overlaps
            # are common during deploys and just create noise).
            if self._tg and run_name not in ("XETRA_OPEN", "XETRA_PRE"):
                try:
                    self._tg._send(
                        f"\u26a0\ufe0f Skipped duplicate *{run_name}* run "
                        f"(another daemon already executed it today)."
                    )
                except Exception:
                    pass
            return

        # D9 pre-market scanner — no ticker batch, just builds today's
        # scanner_output.json. Subsequent US_PRE/US_OPEN sessions read it via
        # _load_us_tickers() when ENABLE_PREMARKET_SCANNER=true.
        if session_type == "scanner":
            try:
                from scripts.premarket_scanner import main as run_scanner_main
                out = run_scanner_main(core_watchlist=self._load_us_tickers_core())
                stats = out.get("stats", {})
                log.info(
                    "[%s] scanner complete — final=%d (universe=%d, liquid=%d, "
                    "earnings=%d, momentum=%d, volume=%d)",
                    run_name, stats.get("final_count", 0),
                    stats.get("universe_size", 0), stats.get("post_liquidity", 0),
                    stats.get("earnings_flagged", 0), stats.get("momentum_flagged", 0),
                    stats.get("volume_flagged", 0),
                )
                if self._tg:
                    try:
                        self._tg._send(
                            f"\U0001f50d *{run_name}* complete — {stats.get('final_count', 0)} "
                            f"tickers picked (universe={stats.get('universe_size', 0)}, "
                            f"earnings={stats.get('earnings_flagged', 0)}, "
                            f"momentum={stats.get('momentum_flagged', 0)}, "
                            f"volume={stats.get('volume_flagged', 0)})"
                        )
                    except Exception as exc:
                        log.warning("Telegram scanner summary failed: %s", exc)
            except Exception as exc:
                log.warning("[%s] scanner failed (non-fatal, falls back to core watchlist): %s",
                            run_name, exc)
                print(f"[scheduler] {run_name} ERROR (fallback to core): {exc}",
                      flush=True)
            return

        # Resolve ticker list based on session
        if run_name in ("XETRA_OPEN", "XETRA_PRE"):
            tickers = run["tickers"] or self._load_xetra_tickers()
            if not tickers:
                log.info("Skipping %s — no XETRA tickers configured", run_name)
                print(f"[scheduler] Skipping {run_name} — no XETRA tickers",
                      flush=True)
                return
        elif run_name == "PEAD_OPEN":
            from config.settings import PEAD_ENABLED, PEAD_TICKERS
            if not PEAD_ENABLED:
                log.info("Skipping %s — PEAD_ENABLED=false", run_name)
                print(f"[scheduler] Skipping {run_name} — PEAD disabled", flush=True)
                return
            tickers = PEAD_TICKERS
        else:
            tickers = run["tickers"] or self._load_us_tickers()
            # Safety belt: also strip any XETRA tickers that snuck in
            tickers = [t for t in tickers if not t.endswith(".XETRA")]
            log.info("Excluded XETRA tickers from %s session", run["name"])

        # Tier-2 scanner candidates — these skip the bull/bear debate so the
        # cost of adding them to the session is essentially free. Resolved
        # here (not inside run_batch) so tests that patch _load_us_tickers
        # keep a clear, injectable seam.
        if run_name in ("XETRA_OPEN", "XETRA_PRE", "PEAD_OPEN"):
            scanner_candidates: set[str] = set()
        else:
            scanner_candidates = self._load_scanner_candidate_tickers()

        # Bar-freshness gate: no strategy evaluation on a daily bar the
        # store should have replaced by now (scheduler/bar_freshness.py).
        gated = self._apply_bar_freshness_gate(run_name, session_type, tickers)
        if gated is None:
            return
        tickers = gated

        workers = run["workers"]
        now_str = datetime.now(timezone.utc).strftime("%H:%M")
        runner_id = _runner_id()

        # Fetch session-level macro context BEFORE the Telegram start
        # message so it can be included in the preview. The agent returns
        # "" when ENABLE_MACRO_CONTEXT=false, the session is non-US, or
        # anything goes wrong — so this call is always safe to make.
        macro_context = self._fetch_macro_context(run_name)
        macro_preview = ""
        if macro_context:
            # Collapse whitespace so Telegram doesn't render multiple lines
            flat = " ".join(macro_context.split())
            macro_preview = flat[:100] + ("…" if len(flat) > 100 else "")

        # Telegram: starting. Include runner_id + ticker count + first three
        # tickers so a stale daemon firing an old watchlist is obvious in
        # real-time (two messages with two different runner ids = deploy
        # overlap, two messages with different ticker counts = stale yaml).
        # MIDDAY ("monitor") session is suppressed — too noisy.
        if self._tg and session_type != "monitor":
            try:
                preview = ", ".join(tickers[:3])
                if len(tickers) > 3:
                    preview += f", \u2026 (+{len(tickers) - 3})"
                message = (
                    f"\U0001f558 *{run_name}* ({session_type}) starting \u2014 {now_str} UTC\n"
                    f"Runner: `{runner_id}`\n"
                    f"Tickers ({len(tickers)}): {preview}"
                )
                if macro_preview:
                    message += f"\nMacro: {macro_preview}"
                self._tg._send(message)
            except Exception as exc:
                log.warning("Telegram session-start notification failed: %s", exc)

        log.info("Starting %s [%s]: %d tickers, %d workers (runner=%s)",
                 run_name, session_type, len(tickers), workers, runner_id)
        print(f"[scheduler] Running {run_name} [{session_type}] (runner={runner_id}): "
              f"{', '.join(tickers)} ({workers} workers)", flush=True)

        execute, reason = _is_execution_allowed()
        if not execute:
            log.warning("Trade execution DISABLED: %s", reason)
            print(f"[scheduler] Execution disabled ({reason}) — analysis only",
                  flush=True)

        # Expire stale forward signals before execution sessions
        if session_type == "execution":
            try:
                from analytics.signal_logger import SignalLogger
                expired = SignalLogger().expire_stale_forward_signals()
                if expired:
                    log.info("Expired %d stale forward signals", expired)
            except Exception as exc:
                log.warning("Forward signal expiry failed (non-fatal): %s", exc)

        # Ensure IBKR connection is alive before running the batch.
        # IB Gateway drops idle connections after a few hours; this
        # reconnects transparently so the session doesn't fail with
        # "Socket disconnect".
        if hasattr(self, '_position_manager_trader'):
            try:
                if hasattr(self._position_manager_trader, 'ensure_connected'):
                    if not self._position_manager_trader.ensure_connected():
                        log.error("IBKR reconnect failed — session will run without execution")
                        print("[scheduler] WARNING: IBKR reconnect failed", flush=True)
                        if self._tg:
                            try:
                                self._tg._send(
                                    f"\U0001f6a8 *IBKR reconnect failed before {run_name}*\n"
                                    "Session runs without broker connection — "
                                    "no execution, no stop enforcement. Check ibgateway."
                                )
                            except Exception:
                                pass
            except Exception as exc:
                log.warning("IBKR ensure_connected check failed (non-fatal): %s", exc)

            # Force a portfolio sync so the PortfolioManager gate reads
            # current state. Outside US market hours (XETRA, US_PRE, EOD)
            # the 60s PositionManager mark-to-market loop is idle, so the
            # local portfolio_positions table can be hours stale.
            try:
                if hasattr(self._position_manager_trader, 'get_portfolio'):
                    self._position_manager_trader.get_portfolio()
            except Exception as exc:
                log.warning(
                    "Pre-session portfolio sync failed (non-fatal): %s", exc,
                )

        # Live account balance for risk sizing — fetch once per session
        # (cached as a local variable for the duration of run_batch).
        # We piggyback on the persistent PositionManager trader (clientId=10)
        # which we just confirmed is connected. If the broker query fails
        # the newest IBKR account snapshot (< 24 h) stands in; without one
        # the session opens no new position (None → BUY block, balance 0
        # so the RiskAgent sizes nothing). Never a made-up number.
        account_balance = self._fetch_session_account_balance(run_name)
        block_new_buys = None
        if account_balance is None:
            block_new_buys = (
                "account balance unavailable (broker query failed, no IBKR "
                "snapshot younger than 24 h) — no new BUYs this session"
            )
            account_balance = 0.0

        try:
            batch = asyncio.run(
                run_batch(
                    tickers,
                    workers=workers,
                    account_balance=account_balance,
                    execute=execute,
                    session=run_name,
                    session_type=session_type,
                    macro_context=macro_context,
                    scanner_candidates=scanner_candidates,
                    block_new_buys=block_new_buys,
                )
            )

            ok = batch["success_count"]
            total = len(tickers)
            elapsed = batch["elapsed_s"]
            log.info("%s complete: %d/%d in %.1fs", run_name, ok, total, elapsed)
            print(f"[scheduler] {run_name} done: {ok}/{total} in "
                  f"{elapsed:.1f}s", flush=True)

            # Telegram: run summary (suppress MIDDAY — too noisy)
            if self._tg and session_type != "monitor":
                try:
                    self._send_run_summary(run_name, batch, tickers)
                except Exception as exc:
                    log.warning("Telegram run-summary notification failed: %s", exc)

            # EOD P&L summary
            if run["eod"]:
                try:
                    send_eod_summary(self._tg, batch, tickers)
                except Exception as exc:
                    log.warning("EOD summary failed: %s", exc)

                # Backfill signal outcomes (3d/5d/10d) from the daily_ohlc
                # store — runs AFTER the ingest now that EOD is at 22:45.
                # The tracker logs its own per-run summary (always, even
                # for zero rows); a crash here is an ERROR with traceback
                # plus a Telegram line, never a silent WARNING.
                try:
                    from analytics.outcome_tracker import run_outcome_tracker
                    outcome_result = run_outcome_tracker()
                    log.info("EOD outcome tracker: %s", outcome_result.summary())
                except Exception as exc:
                    log.error("EOD outcome tracker FAILED: %s", exc, exc_info=True)
                    print(f"[scheduler] EOD outcome tracker FAILED: {exc}", flush=True)
                    if self._tg:
                        try:
                            self._tg._send(
                                f"\u26a0\ufe0f *EOD outcome tracker failed*\n{str(exc)[:300]}"
                            )
                        except Exception:
                            pass

                # Daily NTS ↔ IBKR reconciliation (A2): import today's
                # executions, compare positions + fills, alert on any
                # difference.  Runs after the summary so it can never hold
                # it up; run_daily_reconciliation never raises (failures
                # are an ERROR + Telegram alarm of its own) — the guard
                # below only covers an import error.
                try:
                    from execution.broker_reconciliation import run_daily_reconciliation
                    recon = run_daily_reconciliation(tg=self._tg)
                    print(f"[scheduler] {recon.summary()}", flush=True)
                except Exception as exc:
                    log.error("EOD broker reconciliation crashed: %s", exc, exc_info=True)

                # Nightly per-strategy performance tracker
                try:
                    from analytics.strategy_performance import StrategyPerformanceTracker
                    perf = StrategyPerformanceTracker()
                    metrics = perf.compute()
                    parts = []
                    for name, m in sorted(metrics.items()):
                        sr = f"SR={m.sharpe_30d:.2f}" if m.sharpe_30d is not None else "SR=N/A"
                        wr = f"WR={m.win_rate_30d:.0%}" if m.win_rate_30d is not None else "WR=N/A"
                        parts.append(f"{name} {sr}, {wr}")
                    log.info("Strategy performance: %s", " | ".join(parts))
                    print(f"[scheduler] Strategy performance: {' | '.join(parts)}",
                          flush=True)
                except Exception as exc:
                    log.warning("Strategy performance tracker failed (non-fatal): %s", exc)

            # Post-session review (EOD always, US_OPEN only when a trade
            # was actually executed during the session). Fire-and-forget —
            # the reviewer has its own feature flag and never blocks if
            # disabled or failing.
            try:
                any_trade = any(
                    ((r or {}).get("execution") or {}).get("trade_id")
                    for r in (batch.get("results") or [])
                )
                should_review = run["eod"] or (
                    run_name == "US_OPEN" and any_trade
                )
                if should_review:
                    self._run_post_session_review(run_name, tickers, batch)
            except Exception as exc:
                log.warning("PostSessionReviewer dispatch failed (non-fatal): %s", exc)

        except Exception as exc:
            log.error("Scheduler error in %s: %s", run_name, exc)
            print(f"[scheduler] ERROR in {run_name}: {exc}", flush=True)
            if self._tg:
                try:
                    self._tg._send(
                        f"\U0001f6a8 *Scheduler error in {run_name}:*\n"
                        f"{str(exc)[:300]}"
                    )
                except Exception as tg_exc:
                    log.warning("Telegram error notification failed: %s", tg_exc)
        # Intentionally NOT disconnecting self._position_manager_trader
        # here. The position manager owns that connection (clientId=10)
        # and monitors stop-losses continuously between sessions. An
        # end-of-session disconnect nulls its self._ib, racing with the
        # background thread and producing
        # "'NoneType' object has no attribute 'positions'" every 60s
        # until the next session reconnects. The per-session trader
        # (clientId=1) is separate and still disconnected inside
        # run_batch() itself.

    def _fetch_session_account_balance(self, run_name: str | None = None) -> float | None:
        """Account value this session's risk sizing may use, or ``None``.

        1. Live IBKR NetLiquidation. Also records an ``account_snapshots``
           row (2026-09-23): NetLiq, cash, previous-day equity — the
           read-only portfolio view's source for cash and daily P&L.
           ``kind`` is 'eod' for the EOD session (the previous-close
           reference) and 'session' otherwise.
        2. Broker error / zero NetLiquidation: the newest snapshot with
           ``source='ibkr'`` if it is younger than 24 h (WARNING with its
           age). The PositionManager writes one every <= 5 min in RTH.
        3. Neither: ``None``. The caller runs the session without new
           BUYs; this method logs the ERROR and sends the Telegram alarm.

        There is deliberately no configured or hardcoded balance: on
        2026-10-12 a broker hiccup sized a whole session on the literal
        paper-deposit value while the account stood near $270k.
        """
        trader = getattr(self, "_position_manager_trader", None)
        if trader is None or not hasattr(trader, "get_account"):
            failure = "no broker connection for the balance query"
        else:
            try:
                account = trader.get_account() or {}
                value = float(account.get("portfolio_value") or 0.0)
                if value > 0:
                    log.info(
                        "Session account balance from IBKR: $%.2f (NetLiquidation)",
                        value,
                    )
                    self._update_drawdown_peak(value)
                    self._record_account_snapshot(account, run_name)
                    return value
                failure = "IBKR returned zero NetLiquidation"
            except Exception as exc:
                failure = f"IBKR balance fetch failed: {exc}"
        return self._balance_from_snapshot(run_name, failure)

    def _balance_from_snapshot(self, run_name: str | None, failure: str) -> float | None:
        """Newest IBKR snapshot younger than 24 h, else None plus alarm."""
        session = run_name or "session"
        value, snap, age, snapshot_state = fresh_ibkr_snapshot()
        if value is not None:
            log.warning(
                "[%s] %s — sizing on the IBKR account snapshot from %s "
                "(%.1f h old): $%.2f",
                session, failure, snap.get("ts"),
                max(age.total_seconds(), 0.0) / 3600, value,
            )
            return value

        reason = f"{failure}; {snapshot_state}"
        log.error(
            "[%s] No trustworthy account balance (%s) — session runs "
            "WITHOUT new BUYs",
            session, reason,
        )
        print(f"[scheduler] ERROR {session}: no account balance ({reason}) "
              "— no new BUYs", flush=True)
        tg = getattr(self, "_tg", None)
        if tg:
            try:
                tg._send(
                    f"\U0001f6a8 *{session}: account balance unavailable*\n"
                    f"Reason: {reason[:300]}\n"
                    "No new BUYs this session \u2014 nothing is sized without "
                    "a balance. PositionManager stops / TPs keep running."
                )
            except Exception as exc:
                log.warning("Balance-unavailable Telegram alert failed: %s", exc)
        return None

    @staticmethod
    def _record_account_snapshot(account: dict, run_name: str | None) -> None:
        """Best-effort account_snapshots row from a get_account() dict."""
        try:
            from storage.database import Database
            Database().record_account_snapshot(
                net_liquidation=float(account.get("portfolio_value") or 0.0),
                total_cash=account.get("cash"),
                gross_position_value=account.get("gross_position_value"),
                prev_day_equity=account.get("prev_day_equity"),
                buying_power=account.get("buying_power"),
                source="ibkr",
                kind="eod" if run_name == "EOD" else "session",
            )
        except Exception as exc:
            log.warning("Account snapshot failed (non-fatal): %s", exc)

    def _update_drawdown_peak(self, current_value: float) -> None:
        """Ratchet portfolio peak and fire a one-time Telegram alert on halt.

        Wired into every session balance fetch so the peak tracks live
        NetLiquidation without a separate cron. The DB call is best-effort
        — a failure here must not break the session.
        """
        try:
            from config.settings import DRAWDOWN_HALT_THRESHOLD
            from storage.database import Database
            db = Database()
            state = db.update_portfolio_peak(current_value, DRAWDOWN_HALT_THRESHOLD)
        except Exception as exc:
            log.warning("Drawdown peak update failed (non-fatal): %s", exc)
            return

        dd = state.get("drawdown_pct") or 0.0
        peak = state.get("peak_value") or 0.0
        log.info(
            "Drawdown state: peak=$%.0f current=$%.0f dd=%.2f%% halted=%s",
            peak, current_value, dd * 100, state.get("halted"),
        )

        if state.get("newly_halted") and self._tg:
            try:
                self._tg._send(
                    "\U0001f6d1 *DRAWDOWN HALT TRIGGERED*\n"
                    f"NetLiq: ${current_value:,.0f}\n"
                    f"Peak: ${peak:,.0f}\n"
                    f"Drawdown: {dd:.2%}\n\n"
                    "New BUYs are blocked. SELLs / stops / TPs still fire.\n"
                    "Manual unlock: `python3 -m execution.drawdown_halt --unlock`"
                )
            except Exception as exc:
                log.warning("Drawdown halt Telegram alert failed: %s", exc)

    # ── Weekly job dispatch ───────────────────────────────────────────

    def _execute_weekly_run(self, job: dict) -> None:
        """Run a weekly maintenance job (e.g. sector correlation refresh)."""
        name = job["name"]
        log.info("Starting weekly job %s", name)
        print(f"[scheduler] Running weekly job {name}", flush=True)

        if name == "SECTOR_CORRELATION":
            try:
                from scripts.sector_correlation import run as run_sector_correlation
                summary = run_sector_correlation()
                log.info("%s complete: %s", name, summary)
                print(f"[scheduler] {name} done: {summary}", flush=True)
                if self._tg:
                    try:
                        self._tg._send(
                            f"\U0001f4ca *Sector correlation refresh*\n"
                            f"Universe: {summary.get('universe_size')} tickers\n"
                            f"Static refreshed: {summary.get('static_refreshed')}\n"
                            f"Matrix refreshed: {summary.get('matrix_refreshed')}"
                        )
                    except Exception as exc:
                        log.warning("Telegram weekly notification failed: %s", exc)
            except Exception as exc:
                log.error("Weekly job %s failed: %s", name, exc, exc_info=True)
                print(f"[scheduler] ERROR in weekly job {name}: {exc}", flush=True)
                if self._tg:
                    try:
                        self._tg._send(
                            f"\U0001f6a8 *Weekly job {name} crashed:*\n{str(exc)[:300]}"
                        )
                    except Exception:
                        pass
        else:
            log.warning("Unknown weekly job: %s", name)

    def _send_run_summary(self, run_name: str, batch: dict,
                          tickers: list[str]) -> None:
        results = batch["results"]
        signals = []
        trades = 0
        unfilled = []
        for r in results:
            if r is None:
                continue
            sig = r.get("combined_signal", "HOLD")
            conf = r.get("confidence", 0)
            ticker = r.get("ticker", "?")
            signals.append(f"  {ticker}: {sig} ({conf:.0%})")
            execution = r.get("execution") or {}
            if execution.get("trade_id"):
                trades += 1
            elif execution.get("outcome") in ("cancelled", "timeout"):
                # Order reached the broker and did not fill (rejected /
                # cancelled / timed out) — silent otherwise.
                unfilled.append(
                    f"  \u26a0\ufe0f {ticker} {execution.get('action', '?')} "
                    f"{execution.get('skip_reason') or execution['outcome']}"
                )

        lines = [
            f"\u2705 *{run_name}* complete",
            f"{batch['success_count']}/{len(tickers)} succeeded | "
            f"{batch['elapsed_s']:.0f}s",
        ]
        if trades:
            lines.append(f"Trades executed: {trades}")
        if unfilled:
            lines.append(f"\U0001f6a8 Orders NOT filled ({len(unfilled)}):")
            lines.extend(unfilled[:6])
        if signals:
            lines.append("")
            lines.extend(signals[:12])

        if self._tg:
            self._tg._send("\n".join(lines))


# ── Account snapshot age (session balance fallback + EOD summary) ────

# Snapshot age helpers live in execution.account_balance (shared with the
# manual CLIs); the old names stay importable from here.
_BALANCE_SNAPSHOT_MAX_AGE = SNAPSHOT_MAX_AGE
_snapshot_age = snapshot_age


# ── EOD summary (daemon) ─────────────────────────────────────────────

def send_eod_summary(tg, batch: dict, tickers: list[str]) -> None:
    """
    Send an end-of-day P&L summary via Telegram.

    Reads open positions from the local ``portfolio_positions`` table and
    today's executed trades from ``trade_history`` \u2014 both populated by
    the PositionManager (mark-to-market every 60s) and the broker trade
    hooks.

    Account value and percentage base come from the newest
    ``account_snapshots`` row with ``source='ibkr'`` (the EOD session
    writes one right before the batch): portfolio = NetLiquidation, daily
    % against the previous close (``prev_day_equity``, else
    NetLiquidation). Without a snapshot the message says so and carries
    no percentage — there is no configured balance to fall back on.
    """
    if tg is None:
        return

    results = batch["results"]
    day_name = datetime.now(timezone.utc).strftime("%a %b %d")

    # Count trades attempted in today's batch
    trades_executed = sum(
        1 for r in results
        if r and (r.get("execution") or {}).get("trade_id")
    )
    trades_failed = batch.get("fail_count", 0)

    # \u2500\u2500 P&L from local DB \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    snapshot: dict | None = None
    realized_today = 0.0
    unrealized = 0.0
    pos_lines: list[str] = []

    try:
        from storage.database import Database
        db = Database()
        try:
            snapshot = db.get_latest_account_snapshot(source="ibkr")
        except Exception as exc:
            log.warning("EOD account snapshot lookup failed (non-fatal): %s", exc)
        today_iso = datetime.now(timezone.utc).date().isoformat()
        with db._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(pnl), 0) AS pnl "
                "FROM trade_history "
                "WHERE date(created_at) = date(?)",
                (today_iso,),
            ).fetchone()
            realized_today = float(row["pnl"] or 0) if row else 0.0

            # Open positions, mark-to-market via current_value (refreshed
            # every 60s by PositionManager during US market hours).
            positions = conn.execute(
                "SELECT ticker, shares, avg_price, current_value "
                "FROM portfolio_positions "
                "WHERE shares > 0 ORDER BY ticker"
            ).fetchall()

        for p in positions:
            shares = p["shares"] or 0
            avg = float(p["avg_price"] or 0)
            cur_val = float(p["current_value"] or 0)
            cost = avg * shares
            pos_pnl = cur_val - cost
            pos_pct = (pos_pnl / cost * 100) if cost else 0.0
            unrealized += pos_pnl
            sign = "+" if pos_pct >= 0 else ""
            pos_lines.append(f"{p['ticker']} {sign}{pos_pct:.1f}%")
    except Exception as exc:
        log.warning("EOD P&L from DB failed (non-fatal): %s", exc)

    daily_pnl = realized_today + unrealized
    net_liq = float((snapshot or {}).get("net_liquidation") or 0.0)
    pct_base = float((snapshot or {}).get("prev_day_equity") or 0.0) or net_liq

    # Top signals for next session
    strong: list[str] = []
    for r in results:
        if r is None:
            continue
        sig = r.get("combined_signal", "HOLD")
        if sig not in ("HOLD", "CONFLICTING"):
            strong.append(f"{r['ticker']} {sig}")

    sign = "+" if daily_pnl >= 0 else ""
    if net_liq > 0:
        age = _snapshot_age(snapshot.get("ts"))
        stale = ""
        if age is None or age > _BALANCE_SNAPSHOT_MAX_AGE:
            stale = f" [snapshot from {str(snapshot.get('ts'))[:16]}]"
        portfolio_line = (
            f"\U0001f4bc Portfolio: ${net_liq:,.0f}{stale} "
            f"({sign}${daily_pnl:,.0f} today, "
            f"{sign}{daily_pnl / pct_base * 100:.2f}%)"
        )
    else:
        portfolio_line = (
            f"\U0001f4bc Portfolio: value unavailable \u2014 no IBKR account "
            f"snapshot ({sign}${daily_pnl:,.0f} today, no % without a base)"
        )
    lines = [
        f"\U0001f4ca *EOD Summary \u2014 {day_name}*",
        portfolio_line,
        f"   Realized: ${realized_today:+,.0f} \u2502 "
        f"Unrealized: ${unrealized:+,.0f}",
        f"\U0001f4c8 Trades today: {trades_executed} executed, "
        f"{trades_failed} failed",
    ]
    if pos_lines:
        lines.append(f"\U0001f513 Open positions: {', '.join(pos_lines)}")
    if strong:
        lines.append(
            f"\U0001f52e Top signals for tomorrow: {', '.join(strong[:5])}"
        )

    try:
        tg._send("\n".join(lines))
    except Exception as exc:
        log.warning("Failed to send EOD summary: %s", exc)


# ── CLI ───────────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="News Trading System — async batch runner"
    )
    parser.add_argument(
        "--now",
        action="store_true",
        default=False,
        help="Run the pipeline immediately (required to start).",
    )
    parser.add_argument(
        "--watchlist",
        type=str,
        default=None,
        help="Comma-separated list of tickers (default: built-in 20 stocks).",
    )
    parser.add_argument(
        "--balance",
        type=float,
        default=None,
        metavar="USD",
        help=(
            "Explicit account balance in USD for position sizing. Without it "
            "the balance comes from IBKR (NetLiquidation), else from the "
            "newest IBKR account snapshot (< 24 h); with neither the run aborts."
        ),
    )
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Send orders to the broker. Off by default: --now is analysis-only.",
    )
    execution.add_argument(
        "--no-execute",
        action="store_true",
        default=False,
        help="Analysis only (the default; kept for existing scripts).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        metavar="N",
        help="Max concurrent tickers (default: 2).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        default=False,
        help="Run sync vs async benchmark on 10 tickers.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        default=False,
        help="Run as a daemon on the session plan in config/sessions.py (exchange time).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    if args.benchmark:
        _run_benchmark(balance_or_exit(args.balance)[0])
        return

    if args.daemon:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        scheduler = DailyScheduler()
        scheduler.run_forever()
        return  # unreachable, but explicit

    if not args.now:
        print("Use --now to run the pipeline. See --help for options.")
        return

    tickers = (
        [t.strip().upper() for t in args.watchlist.split(",")]
        if args.watchlist
        else DEFAULT_WATCHLIST
    )
    execute = bool(args.execute)
    balance, balance_source = balance_or_exit(args.balance)

    print(f"\nAsync batch runner")
    print(f"  Tickers:  {len(tickers)}")
    print(f"  Workers:  {args.workers}")
    print(f"  Balance:  ${balance:,.2f} ({balance_source})")
    print(f"  Execute:  {execute}{'' if execute else ' (analysis only; --execute sends orders)'}")
    print(f"{'=' * 50}\n")

    batch = asyncio.run(
        run_batch(
            tickers,
            workers=args.workers,
            account_balance=balance,
            execute=execute,
        )
    )

    print(f"\n{'=' * 50}")
    print(f"  Done: {batch['success_count']}/{len(tickers)} succeeded")
    print(f"  Time: {batch['elapsed_s']:.1f}s")
    print(f"{'=' * 50}\n")


def _run_benchmark(account_balance: float) -> None:
    """Run sync vs async comparison on 10 tickers (analysis only)."""
    tickers = DEFAULT_WATCHLIST[:10]

    print(f"\nBenchmark: {len(tickers)} tickers")
    print("=" * 50)

    # Sync
    print("\n--- Sync ---")
    sync_result = run_batch_sync(
        tickers, account_balance=account_balance, execute=False,
    )
    print(f"\nSync: {len(tickers)} tickers in {sync_result['elapsed_s']:.1f}s")

    # Async
    print("\n--- Async (5 workers) ---")
    async_result = asyncio.run(
        run_batch(
            tickers, workers=5, account_balance=account_balance, execute=False,
        )
    )
    print(f"\nAsync: {len(tickers)} tickers in {async_result['elapsed_s']:.1f}s")

    # Comparison
    speedup = sync_result["elapsed_s"] / async_result["elapsed_s"] if async_result["elapsed_s"] > 0 else 0
    print(f"\n{'=' * 50}")
    print(f"  Sync:    {sync_result['elapsed_s']:.1f}s")
    print(f"  Async:   {async_result['elapsed_s']:.1f}s")
    print(f"  Speedup: {speedup:.1f}x")
    print(f"{'=' * 50}\n")


if __name__ == "__main__":
    main()

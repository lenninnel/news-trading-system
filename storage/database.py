"""
SQLite persistence layer for the News Trading System.

Provides a Database class that initialises the schema on first use and
exposes methods for logging analysis runs and individual headline scores.
All writes use context managers so connections are always cleanly closed.

Schema
------
runs
    id               INTEGER  Primary key
    ticker           TEXT     Stock ticker symbol
    headlines_fetched INTEGER Total items retrieved from all sources
    headlines_analysed INTEGER Items successfully scored
    avg_score        REAL     Weighted average sentiment score (-1.0 to +1.0)
    signal           TEXT     BUY / SELL / HOLD
    source_breakdown TEXT     JSON: per-source {count, avg}
    created_at       TEXT     ISO-8601 UTC timestamp

headline_scores
    id              INTEGER  Primary key
    run_id          INTEGER  Foreign key → runs.id
    headline        TEXT     Original headline text
    sentiment       TEXT     bullish / bearish / neutral
    score           INTEGER  Numeric score (+1 / 0 / -1)
    reason          TEXT     One-sentence explanation from Claude
    source          TEXT     newsapi / stocktwits / reddit

technical_signals
    id              INTEGER  Primary key
    ticker          TEXT     Stock ticker symbol
    signal          TEXT     BUY / SELL / HOLD
    rsi             REAL     RSI-14 value
    macd            REAL     MACD line value
    macd_signal     REAL     MACD signal line value
    macd_hist       REAL     MACD histogram value
    sma_20          REAL     20-period simple moving average
    sma_50          REAL     50-period simple moving average
    bb_upper        REAL     Upper Bollinger Band (20, 2σ)
    bb_lower        REAL     Lower Bollinger Band (20, 2σ)
    price           REAL     Latest close price
    reasoning       TEXT     Human-readable list of triggered conditions
    rvol            REAL     Relative volume (current / 20-day avg)
    obv_trend       TEXT     OBV direction: "rising" or "falling"
    volume_confirmed INTEGER 1 = volume confirms signal, 0 = not confirmed
    sma_200         REAL     200-period simple moving average
    ma200_distance_pct REAL  Distance from SMA-200 as a percentage
    golden_cross_recent INTEGER 1 = golden cross detected recently
    death_cross_recent  INTEGER 1 = death cross detected recently
    adx             REAL     Average Directional Index value
    trend_strength  TEXT     Trend strength label (e.g. "strong", "weak")
    bull_flag_detected INTEGER 1 = bull flag pattern detected
    wedge_type      TEXT     Wedge pattern type (e.g. "rising", "falling")
    wedge_breakout  INTEGER 1 = wedge breakout detected
    nearest_support REAL     Nearest support level price
    nearest_resistance REAL  Nearest resistance level price
    created_at      TEXT     ISO-8601 UTC timestamp

combined_signals
    id               INTEGER  Primary key
    ticker           TEXT     Stock ticker symbol
    combined_signal  TEXT     STRONG BUY / STRONG SELL / WEAK BUY / WEAK SELL / CONFLICTING / HOLD
    sentiment_signal TEXT     BUY / SELL / HOLD from SentimentAgent
    technical_signal TEXT     BUY / SELL / HOLD from TechnicalAgent
    sentiment_score  REAL     Avg sentiment score (-1.0 to +1.0)
    confidence       REAL     Confidence score (0.0 to 1.0)
    run_id           INTEGER  Foreign key → runs.id
    technical_id     INTEGER  Foreign key → technical_signals.id
    created_at       TEXT     ISO-8601 UTC timestamp

risk_calculations
    id                INTEGER  Primary key
    ticker            TEXT     Stock ticker symbol
    signal            TEXT     Combined signal that triggered sizing
    confidence        REAL     Confidence score 0–100
    current_price     REAL     Price per share at time of calculation
    account_balance   REAL     Total account value used for sizing
    position_size_usd REAL     Dollar value to deploy (0 if skipped)
    shares            INTEGER  Whole shares to trade (0 if skipped)
    stop_loss         REAL     Stop-loss price (NULL if skipped)
    take_profit       REAL     Take-profit price (NULL if skipped)
    risk_amount       REAL     Max loss if stop-loss is hit
    kelly_fraction    REAL     Half-Kelly fraction used
    stop_pct          REAL     Stop-loss percentage (NULL if skipped)
    skipped           INTEGER  1 = no position taken, 0 = position taken
    skip_reason       TEXT     Explanation when skipped (NULL otherwise)
    event_risk_flag   TEXT     none / earnings_week / earnings_imminent
    days_to_earnings  INTEGER  Trading days until earnings (NULL if unknown)
    created_at        TEXT     ISO-8601 UTC timestamp

portfolio_positions
    id              INTEGER  Primary key
    ticker          TEXT     Stock ticker symbol (UNIQUE)
    shares          INTEGER  Number of shares held
    avg_price       REAL     Weighted-average cost basis per share
    current_value   REAL     shares × mark_price (or × avg_price before the first mark)
    mark_price      REAL     last mark (fill / PositionManager feed) — 2026-09-23
    mark_source     TEXT     'fill' | 'yfinance_1m' | 'alpaca' | …
    marked_at       TEXT     ISO-8601 UTC of the mark
    updated_at      TEXT     ISO-8601 UTC timestamp

trade_history
    id              INTEGER  Primary key
    ticker          TEXT     Stock ticker symbol
    action          TEXT     BUY or SELL
    shares          INTEGER  Number of shares traded
    price           REAL     Fill price per share
    stop_loss       REAL     Stop-loss price (NULL if not set)
    take_profit     REAL     Take-profit price (NULL if not set)
    pnl             REAL     Realised PnL (0.0 for buys)
    created_at      TEXT     ISO-8601 UTC timestamp

optimization_runs
    id                    INTEGER  Primary key
    ticker                TEXT     Stock ticker symbol
    start_date            TEXT     ISO date string
    end_date              TEXT     ISO date string
    best_params           TEXT     JSON-encoded parameter dict
    in_sample_sharpe      REAL     Average in-sample Sharpe
    out_of_sample_sharpe  REAL     Average out-of-sample Sharpe
    total_windows         INTEGER  Number of walk-forward windows
    equity_curve          TEXT     JSON-encoded OOS equity curve
    created_at            TEXT     ISO-8601 UTC timestamp
"""

from __future__ import annotations

import functools
import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone

from filelock import FileLock

from config.settings import DB_PATH

logger = logging.getLogger(__name__)

_MAX_RETRIES = 5
_BASE_BACKOFF = 1.0  # seconds


def _retry_on_locked(func):
    """Decorator that retries on 'database is locked' OperationalError.

    Retries up to _MAX_RETRIES times with exponential back-off
    (1s, 2s, 4s, 8s, 16s).
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        last_exc: sqlite3.OperationalError | None = None
        for attempt in range(_MAX_RETRIES + 1):
            try:
                return func(*args, **kwargs)
            except sqlite3.OperationalError as exc:
                if "database is locked" not in str(exc):
                    raise
                last_exc = exc
                if attempt < _MAX_RETRIES:
                    wait = _BASE_BACKOFF * (2 ** attempt)
                    logger.warning(
                        "database is locked (attempt %d/%d), retrying in %.1fs",
                        attempt + 1, _MAX_RETRIES, wait,
                    )
                    time.sleep(wait)
        raise last_exc  # type: ignore[misc]
    return wrapper


def _resolve_db_path(default: str = DB_PATH) -> str:
    """Use a Railway persistent volume if /data exists and is writable, else fall back."""
    railway_dir = "/data"
    if os.path.isdir(railway_dir) and os.access(railway_dir, os.W_OK):
        return os.path.join(railway_dir, "news_trading.db")
    return default


class Database:
    """Thin wrapper around a SQLite database for logging trading analysis.

    SQLite is used intentionally — it is the right fit for a single-process
    trading system that runs one daemon per host.  On Railway the DB file
    lives on a persistent volume (/data).  PostgreSQL is NOT required;
    DATABASE_URL is only used by the legacy migration script and the
    docker-compose Postgres service (neither is used in production).
    """

    _write_lock = threading.Lock()

    def __init__(self, db_path: str | None = None) -> None:
        """
        Initialise the database and create tables if they don't exist.

        Args:
            db_path: Path to the SQLite file. Defaults to settings.DB_PATH.
        """
        self.db_path = db_path or _resolve_db_path()
        self._file_lock = FileLock(self.db_path + ".lock", timeout=30)
        self._init_schema()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @_retry_on_locked
    def _init_schema(self) -> None:
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker              TEXT    NOT NULL,
                    headlines_fetched   INTEGER NOT NULL DEFAULT 0,
                    headlines_analysed  INTEGER NOT NULL DEFAULT 0,
                    avg_score           REAL,
                    signal              TEXT,
                    source_breakdown    TEXT,
                    created_at          TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS headline_scores (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id      INTEGER NOT NULL REFERENCES runs(id),
                    headline    TEXT    NOT NULL,
                    sentiment   TEXT    NOT NULL,
                    score       INTEGER NOT NULL,
                    reason      TEXT,
                    source      TEXT    NOT NULL DEFAULT 'newsapi'
                );

                CREATE TABLE IF NOT EXISTS technical_signals (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker           TEXT    NOT NULL,
                    signal           TEXT    NOT NULL,
                    rsi              REAL,
                    macd             REAL,
                    macd_signal      REAL,
                    macd_hist        REAL,
                    sma_20           REAL,
                    sma_50           REAL,
                    bb_upper         REAL,
                    bb_lower         REAL,
                    price            REAL,
                    reasoning        TEXT,
                    rvol             REAL,
                    obv_trend        TEXT,
                    volume_confirmed INTEGER NOT NULL DEFAULT 0,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS combined_signals (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker           TEXT    NOT NULL,
                    combined_signal  TEXT    NOT NULL,
                    sentiment_signal TEXT    NOT NULL,
                    technical_signal TEXT    NOT NULL,
                    sentiment_score  REAL,
                    confidence       REAL,
                    run_id           INTEGER REFERENCES runs(id),
                    technical_id     INTEGER REFERENCES technical_signals(id),
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS risk_calculations (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker            TEXT    NOT NULL,
                    signal            TEXT    NOT NULL,
                    confidence        REAL    NOT NULL,
                    current_price     REAL    NOT NULL,
                    account_balance   REAL    NOT NULL,
                    position_size_usd REAL    NOT NULL DEFAULT 0,
                    shares            INTEGER NOT NULL DEFAULT 0,
                    stop_loss         REAL,
                    take_profit       REAL,
                    risk_amount       REAL    NOT NULL DEFAULT 0,
                    kelly_fraction    REAL,
                    stop_pct          REAL,
                    skipped           INTEGER NOT NULL DEFAULT 0,
                    skip_reason       TEXT,
                    event_risk_flag   TEXT    NOT NULL DEFAULT 'none',
                    days_to_earnings  INTEGER,
                    created_at        TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_positions (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker        TEXT    NOT NULL UNIQUE,
                    shares        INTEGER NOT NULL,
                    avg_price     REAL    NOT NULL,
                    current_value REAL    NOT NULL DEFAULT 0,
                    updated_at    TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trade_history (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker      TEXT    NOT NULL,
                    action      TEXT    NOT NULL,
                    shares      INTEGER NOT NULL,
                    price       REAL    NOT NULL,
                    stop_loss   REAL,
                    take_profit REAL,
                    pnl         REAL    NOT NULL DEFAULT 0,
                    created_at  TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS optimization_runs (
                    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker                TEXT    NOT NULL,
                    start_date            TEXT    NOT NULL,
                    end_date              TEXT    NOT NULL,
                    best_params           TEXT    NOT NULL,
                    in_sample_sharpe      REAL    NOT NULL DEFAULT 0,
                    out_of_sample_sharpe  REAL    NOT NULL DEFAULT 0,
                    total_windows         INTEGER NOT NULL DEFAULT 0,
                    equity_curve          TEXT,
                    created_at            TEXT    NOT NULL
                );
                """
            )
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS recovery_log (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    service          TEXT    NOT NULL,
                    event_type       TEXT    NOT NULL,
                    ticker           TEXT,
                    attempt          INTEGER,
                    error_msg        TEXT,
                    recovery_action  TEXT,
                    duration_ms      INTEGER,
                    success          INTEGER NOT NULL DEFAULT 0,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS screener_results (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at      TEXT    NOT NULL,
                    ticker      TEXT    NOT NULL,
                    market      TEXT,
                    hotness     REAL,
                    price_change REAL,
                    volume_ratio REAL,
                    rsi         REAL,
                    price       REAL,
                    created_at  TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS strategy_signals (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker           TEXT    NOT NULL,
                    strategy         TEXT    NOT NULL,
                    signal           TEXT    NOT NULL,
                    confidence       REAL,
                    timeframe        TEXT,
                    risk_calc_id     INTEGER,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS strategy_performance (
                    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker                TEXT    NOT NULL,
                    run_at                TEXT    NOT NULL,
                    combined_signal       TEXT,
                    ensemble_confidence   REAL,
                    voting_method         TEXT,
                    momentum_signal       TEXT,
                    momentum_confidence   REAL,
                    mean_rev_signal       TEXT,
                    mean_rev_confidence   REAL,
                    swing_signal          TEXT,
                    swing_confidence      REAL,
                    created_at            TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS health_checks (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at           TEXT    NOT NULL,
                    newsapi_ok       INTEGER NOT NULL DEFAULT 0,
                    yfinance_ok      INTEGER NOT NULL DEFAULT 0,
                    anthropic_ok     INTEGER NOT NULL DEFAULT 0,
                    database_ok      INTEGER NOT NULL DEFAULT 0,
                    network_ok       INTEGER NOT NULL DEFAULT 0,
                    scheduler_ok     INTEGER NOT NULL DEFAULT 0,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS emergency_stops (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    action           TEXT    NOT NULL,
                    reason           TEXT,
                    activated_by     TEXT,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_violations (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    violation_type   TEXT    NOT NULL,
                    ticker           TEXT,
                    details          TEXT,
                    strategy         TEXT,
                    amount_usd       REAL,
                    reason           TEXT,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_peak (
                    id                   INTEGER PRIMARY KEY,
                    peak_value           REAL    NOT NULL,
                    peak_observed_at     TEXT    NOT NULL,
                    halted               INTEGER NOT NULL DEFAULT 0,
                    halted_at            TEXT,
                    halted_value         REAL,
                    halted_drawdown_pct  REAL,
                    halt_reason          TEXT,
                    unlocked_at          TEXT,
                    unlocked_by          TEXT,
                    unlock_reason        TEXT,
                    updated_at           TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drawdown_events (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type       TEXT    NOT NULL,
                    peak_value       REAL,
                    current_value    REAL,
                    drawdown_pct     REAL,
                    actor            TEXT,
                    reason           TEXT,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS price_alerts (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker           TEXT    NOT NULL,
                    alert_type       TEXT    NOT NULL,
                    price            REAL,
                    message          TEXT,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS optimization_results (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker           TEXT    NOT NULL,
                    strategy         TEXT,
                    params           TEXT,
                    score            REAL,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS backtest_results (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker           TEXT    NOT NULL,
                    strategy         TEXT,
                    start_date       TEXT,
                    end_date         TEXT,
                    total_return     REAL,
                    sharpe_ratio     REAL,
                    max_drawdown     REAL,
                    params           TEXT,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS backtest_strategy_comparison (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at           TEXT    NOT NULL,
                    ticker           TEXT    NOT NULL,
                    comparison       TEXT,
                    created_at       TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_ohlc (
                    ticker       TEXT    NOT NULL,
                    date         TEXT    NOT NULL,
                    open         REAL    NOT NULL,
                    high         REAL    NOT NULL,
                    low          REAL    NOT NULL,
                    close        REAL    NOT NULL,
                    adj_close    REAL,
                    volume       INTEGER,
                    source       TEXT    NOT NULL DEFAULT 'polygon',
                    quality_flag TEXT,
                    ingested_at  TEXT    NOT NULL,
                    PRIMARY KEY (ticker, date)
                );

                -- Broker account snapshots (2026-09-23): what IBKR said the
                -- account was worth, when.  Written by the daemon (every
                -- session start, kind='session'; EOD, kind='eod') and by
                -- the PositionManager during RTH (kind='pm', every few
                -- minutes).  The read-only portfolio view (analytics/
                -- portfolio_view.py) takes cash and the previous-close
                -- equity from the newest row — API/MCP processes have no
                -- broker connection of their own.
                CREATE TABLE IF NOT EXISTS account_snapshots (
                    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts                   TEXT    NOT NULL,
                    net_liquidation      REAL    NOT NULL,
                    total_cash           REAL,
                    gross_position_value REAL,
                    prev_day_equity      REAL,
                    buying_power         REAL,
                    source               TEXT    NOT NULL,
                    kind                 TEXT    NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_account_snapshots_ts
                    ON account_snapshots(ts);

                -- Broker reconciliation (A2, 2026-12-05).  What IBKR says
                -- was executed, one row per execution (exec_id is IBKR's
                -- execId / Flex IBExecID, identical in both sources).
                -- Written by the EOD reconciliation (source='ibkr_api')
                -- and scripts/import_flex_executions.py ('flex_import').
                -- exec_time is UTC ISO.  Read-only reference: nothing in
                -- trade_history is ever corrected from it.
                CREATE TABLE IF NOT EXISTS broker_executions (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    exec_id     TEXT    NOT NULL UNIQUE,
                    order_id    INTEGER,
                    perm_id     INTEGER,
                    client_id   INTEGER,
                    ticker      TEXT    NOT NULL,
                    side        TEXT    NOT NULL,
                    shares      REAL    NOT NULL,
                    price       REAL    NOT NULL,
                    commission  REAL,
                    exec_time   TEXT    NOT NULL,
                    account     TEXT,
                    source      TEXT    NOT NULL,
                    imported_at TEXT    NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_broker_executions_time
                    ON broker_executions(exec_time);

                -- One row per reconciliation run (status ok | mismatch |
                -- failed | skipped); the watchdog's "last run" line.
                CREATE TABLE IF NOT EXISTS reconciliation_runs (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_date            TEXT    NOT NULL,
                    started_at          TEXT    NOT NULL,
                    finished_at         TEXT,
                    status              TEXT    NOT NULL,
                    n_events            INTEGER NOT NULL DEFAULT 0,
                    client_id           INTEGER,
                    executions_confirmed INTEGER NOT NULL DEFAULT 0,
                    imported            INTEGER NOT NULL DEFAULT 0,
                    duplicates          INTEGER NOT NULL DEFAULT 0,
                    detail              TEXT
                );

                -- One row per discrepancy found by a run.  kind:
                -- position_portfolio | position_history | execution.
                -- confirmed=0 marks execution mismatches found while the
                -- master-client setup is not confirmed (fills of other
                -- clientIds may be invisible to the reconciliation).
                CREATE TABLE IF NOT EXISTS reconciliation_events (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id       INTEGER,
                    run_date     TEXT    NOT NULL,
                    kind         TEXT    NOT NULL,
                    ticker       TEXT    NOT NULL,
                    side         TEXT,
                    broker_value REAL,
                    nts_value    REAL,
                    confirmed    INTEGER NOT NULL DEFAULT 1,
                    detail       TEXT,
                    created_at   TEXT    NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reconciliation_events_date
                    ON reconciliation_events(run_date);

                -- B5 (2026-12-10): executions of the resting exit orders
                -- (stop / take-profit at IBKR, orderRef 'NTS-EXIT|…') that
                -- the PositionManager has already written to trade_history.
                -- exec_id is IBKR's execId; the row is the claim that keeps
                -- a fill from being recorded twice (daemon restart, repeated
                -- reqExecutions answers).
                CREATE TABLE IF NOT EXISTS exit_order_fills (
                    exec_id     TEXT    PRIMARY KEY,
                    ticker      TEXT    NOT NULL,
                    kind        TEXT    NOT NULL,
                    shares      REAL    NOT NULL,
                    price       REAL    NOT NULL,
                    order_id    INTEGER,
                    trade_id    INTEGER,
                    recorded_at TEXT    NOT NULL
                );

                -- One-row-per-migration bookkeeping table.  Intentionally
                -- lightweight (no framework) — only the PEAD signal log
                -- registers itself here so we can answer "was this DB
                -- initialised with the PEAD sidecar?" without parsing
                -- sqlite_master.
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    migration_name TEXT    NOT NULL UNIQUE,
                    applied_at     TEXT    NOT NULL
                );

                -- PEAD signal-attribution sidecar (Q-004 Fork B).
                -- Observability only — writes are wrapped at every call
                -- site so a logging failure NEVER affects signal generation
                -- or trade execution.  Forward-only: history is not
                -- backfilled, the table fills from deploy forward.
                CREATE TABLE IF NOT EXISTS pead_signal_log (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp       TEXT    NOT NULL,
                    ticker          TEXT    NOT NULL,
                    session         TEXT,
                    signal          TEXT,
                    threshold_met   INTEGER,
                    surprise_pct    REAL,
                    announce_date   TEXT,
                    confidence      REAL,
                    hold_days       INTEGER,
                    stop_mode       TEXT,
                    earnings_source TEXT,
                    trade_id        TEXT,
                    created_at      TEXT    NOT NULL
                );

                -- Benzinga PRE-ANNOUNCEMENT estimate snapshot sidecar
                -- (Q-013 Step 4).  ARCHIVE since C8b (2026-12-12): the
                -- capture script and its timer were removed; the table keeps
                -- its 1,665 rows (last capture 2026-07-28) and nothing
                -- writes it any more.  It held a daily snapshot of
                -- Benzinga's CURRENT consensus estimate at T-1 for upcoming reporters, so a FUTURE
                -- analysis can compare it against Benzinga's historical
                -- record for the same event and certify whether Benzinga
                -- preserves the pre-announcement estimate (PIT) or restates
                -- it.  estimated_eps + raw_json are stored VERBATIM in
                -- Benzinga's NATIVE units — NO unit conversion, NO surprise
                -- computation here (unlike the Q-005 live sidecar, which
                -- ×100s the surprise FRACTION at its mapping boundary).
                CREATE TABLE IF NOT EXISTS benzinga_estimate_preann_snapshot (
                    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker                TEXT    NOT NULL,
                    scheduled_report_date TEXT    NOT NULL,  -- Benzinga 'date'
                    date_status           TEXT,              -- confirmed/projected
                    capture_timestamp_utc TEXT    NOT NULL,  -- when WE captured (T-1)
                    estimated_eps         REAL,              -- consensus, VERBATIM
                    eps_method            TEXT,
                    importance            INTEGER,
                    fiscal_period         TEXT,
                    fiscal_year           TEXT,
                    benzinga_id           TEXT,
                    raw_json              TEXT    NOT NULL,   -- full untouched record
                    UNIQUE(ticker, scheduled_report_date, capture_timestamp_utc)
                );

                -- B3 signal attribution (R spec 2026-08-27): one row per
                -- EXECUTED BUY, carrying the per-strategy vote vector that
                -- produced the fill.  All confidences on the 0-1 scale.
                -- Never backfilled for pre-deploy trades (R spec item 4).
                CREATE TABLE IF NOT EXISTS signal_attribution (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_id            INTEGER NOT NULL,
                    ticker              TEXT    NOT NULL,
                    session             TEXT    NOT NULL,  -- execution path (A3)
                    evaluated_at        TEXT,
                    executed_at         TEXT    NOT NULL,
                    staleness_minutes   REAL,              -- executed - evaluated (A2)
                    momentum_signal     TEXT,
                    momentum_conf       REAL,
                    pullback_signal     TEXT,
                    pullback_conf       REAL,
                    newscatalyst_signal TEXT,
                    newscatalyst_conf   REAL,
                    pead_signal         TEXT,
                    pead_conf           REAL,
                    directional_count   INTEGER,           -- cluster_strength
                    strongest_supplier  TEXT,              -- max()-ranked voter
                    combined_conf       REAL,
                    boost_applied       REAL,              -- 0.00 / 0.10 / 0.20
                    floors_applied      INTEGER,           -- 1 if floor clamped
                    conf_pre_floor      REAL,
                    conf_post_floor     REAL,
                    attribution_status  TEXT    NOT NULL,  -- 'complete' | 'no_vote_vector'
                    attribution_reason  TEXT,              -- why, when not complete (A4)
                    created_at          TEXT    NOT NULL
                );
                """
            )

            # Migrate existing DBs: add volume columns to technical_signals
            for col, typedef in [
                ("rvol", "REAL"),
                ("obv_trend", "TEXT"),
                ("volume_confirmed", "INTEGER NOT NULL DEFAULT 0"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE technical_signals ADD COLUMN {col} {typedef}"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

            # Migrate existing DBs: add advanced TA columns to technical_signals
            for col, typedef in [
                ("sma_200", "REAL"),
                ("ma200_distance_pct", "REAL"),
                ("golden_cross_recent", "INTEGER DEFAULT 0"),
                ("death_cross_recent", "INTEGER DEFAULT 0"),
                ("adx", "REAL"),
                ("trend_strength", "TEXT"),
                ("bull_flag_detected", "INTEGER DEFAULT 0"),
                ("wedge_type", "TEXT"),
                ("wedge_breakout", "INTEGER DEFAULT 0"),
                ("nearest_support", "REAL"),
                ("nearest_resistance", "REAL"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE technical_signals ADD COLUMN {col} {typedef}"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

            # Migrate existing DBs: add multi-source columns
            for table, col, typedef in [
                ("runs", "source_breakdown", "TEXT"),
                ("headline_scores", "source", "TEXT NOT NULL DEFAULT 'newsapi'"),
                # News age (2026-09-03): provider publication time, ISO-8601
                # UTC.  NULL = provider gave no timestamp (or it was
                # unparseable) — never silently "now".
                ("headline_scores", "published_at", "TEXT"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {col} {typedef}"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

            # Migrate existing DBs: add event risk + regime columns to risk_calculations
            for col, typedef in [
                ("event_risk_flag", "TEXT NOT NULL DEFAULT 'none'"),
                ("days_to_earnings", "INTEGER"),
                ("regime", "TEXT"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE risk_calculations ADD COLUMN {col} {typedef}"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

            # Migrate existing DBs: add violation detail columns. Before
            # 2026-05-12 only (violation_type, ticker, details) existed and
            # PortfolioManager._log_violation crashed because the method
            # was never implemented — every cap-blocked signal was lost.
            for col, typedef in [
                ("strategy",   "TEXT"),
                ("amount_usd", "REAL"),
                ("reason",     "TEXT"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE portfolio_violations ADD COLUMN {col} {typedef}"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

            # Migrate existing DBs: persist trailing-stop state so the
            # PositionManager._trailing_stops dict survives daemon restarts.
            # Before this column existed (≤ 2026-05-11), any trailing
            # progress was lost on restart and the trail had to re-establish
            # from scratch on the next 60s cycle.
            try:
                conn.execute(
                    "ALTER TABLE portfolio_positions "
                    "ADD COLUMN trailing_stop REAL"
                )
            except sqlite3.OperationalError:
                pass  # column already exists

            # 2026-09-23: mark provenance.  current_value used to be
            # overwritten with shares × avg_price by every broker sync
            # (IBKRTrader.get_portfolio at each session start), wiping the
            # PositionManager's live mark — the MCP/API view then showed
            # now == entry for days.  The mark now lives in its own columns
            # (price, source, time); a sync keeps it, a fill/mark sets it.
            for col, typedef in [
                ("mark_price",  "REAL"),
                ("mark_source", "TEXT"),
                ("marked_at",   "TEXT"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE portfolio_positions ADD COLUMN {col} {typedef}"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

            # Migrate existing DBs: strategy attribution + execution-quality
            # split on trade_history.  Existing rows keep NULL; populated at
            # execution for new trades.  `price` is preserved as-is for
            # backward compat (continues to mirror the executed fill price).
            for col, typedef in [
                ("strategy",       "TEXT"),
                ("commission",     "REAL"),
                ("intended_price", "REAL"),
                ("executed_price", "REAL"),
                # Fill reconciliation (2026-09-03): every execution that
                # exists at the broker must exist here, including the
                # filled portion of a timed-out / cancelled / stuck order.
                #   fill_status      'filled' | 'partial' | 'late'
                #   requested_shares shares originally sent to the broker
                #   broker_order_id  IBKR orderId for cross-checking
                ("fill_status",      "TEXT"),
                ("requested_shares", "INTEGER"),
                ("broker_order_id",  "INTEGER"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE trade_history ADD COLUMN {col} {typedef}"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

            # Migrate existing DBs: Benzinga earnings comparison columns
            # (Q-005).  RECORDED-ONLY observability — Benzinga earnings are
            # logged in parallel to the live yfinance source so a future,
            # gated source decision can be made on real disagreement data.
            # These columns are populated only on benzinga rows
            # (earnings_source='benzinga'); yfinance rows leave them NULL.
            # evaluation_id is the pairing key shared by the yfinance +
            # benzinga rows of one PEAD evaluation.  All nullable; the
            # try/except keeps re-runs idempotent.
            for col, typedef in [
                ("evaluation_id", "TEXT"),
                ("actual_eps",    "REAL"),
                ("estimate_eps",  "REAL"),
                ("eps_method",    "TEXT"),
                ("eps_time",      "TEXT"),
                ("date_status",   "TEXT"),
                ("importance",    "INTEGER"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE pead_signal_log ADD COLUMN {col} {typedef}"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

            # Record the PEAD signal-log migration.  Idempotent via
            # UNIQUE(migration_name) + INSERT OR IGNORE — re-running
            # _init_schema does NOT add a duplicate row.  Kept deliberately
            # ad-hoc (no migration framework — out of scope for Q-004).
            conn.execute(
                """
                INSERT OR IGNORE INTO schema_migrations
                    (migration_name, applied_at)
                VALUES (?, ?)
                """,
                ("20260527_pead_signal_log",
                 datetime.now(timezone.utc).isoformat()),
            )

            # Q-005: register the Benzinga-columns migration (same ad-hoc
            # one-row bookkeeping as above; INSERT OR IGNORE → idempotent).
            conn.execute(
                """
                INSERT OR IGNORE INTO schema_migrations
                    (migration_name, applied_at)
                VALUES (?, ?)
                """,
                ("20260529_pead_signal_log_benzinga_columns",
                 datetime.now(timezone.utc).isoformat()),
            )

            conn.execute(
                """
                INSERT OR IGNORE INTO schema_migrations
                    (migration_name, applied_at)
                VALUES (?, ?)
                """,
                ("20260923_portfolio_marks_account_snapshots",
                 datetime.now(timezone.utc).isoformat()),
            )

            # Q-013 Step 4: register the Benzinga pre-announcement estimate
            # snapshot table migration (same ad-hoc one-row bookkeeping;
            # INSERT OR IGNORE → idempotent, re-running _init_schema does NOT
            # add a duplicate row).
            conn.execute(
                """
                INSERT OR IGNORE INTO schema_migrations
                    (migration_name, applied_at)
                VALUES (?, ?)
                """,
                ("20260609_benzinga_estimate_preann_snapshot",
                 datetime.now(timezone.utc).isoformat()),
            )

            # A2: broker_executions + reconciliation_runs/_events (additive).
            conn.execute(
                """
                INSERT OR IGNORE INTO schema_migrations
                    (migration_name, applied_at)
                VALUES (?, ?)
                """,
                ("20261205_broker_reconciliation",
                 datetime.now(timezone.utc).isoformat()),
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @_retry_on_locked
    def log_run(
        self,
        ticker: str,
        headlines_fetched: int,
        headlines_analysed: int,
        avg_score: float,
        signal: str,
        source_breakdown: "dict | None" = None,
    ) -> int:
        """
        Persist a completed analysis run and return its auto-generated ID.

        Args:
            ticker:               Stock ticker symbol.
            headlines_fetched:    Number of items retrieved from all sources.
            headlines_analysed:   Number of items successfully scored.
            avg_score:            Weighted sentiment score.
            signal:               Trading signal (BUY / SELL / HOLD).
            source_breakdown:     Per-source {count, avg} dict (stored as JSON).

        Returns:
            The integer primary key of the newly inserted row.
        """
        now = datetime.now(timezone.utc).isoformat()
        breakdown_json = json.dumps(source_breakdown) if source_breakdown else None
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs
                    (ticker, headlines_fetched, headlines_analysed, avg_score,
                     signal, source_breakdown, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ticker, headlines_fetched, headlines_analysed, avg_score,
                 signal, breakdown_json, now),
            )
            return cur.lastrowid

    @_retry_on_locked
    def log_headline_score(
        self,
        run_id: int,
        headline: str,
        sentiment: str,
        score: int,
        reason: str,
        source: str = "newsapi",
        published_at: "str | None" = None,
    ) -> None:
        """
        Persist a single headline score linked to a run.

        Args:
            run_id:       ID of the parent run (from log_run).
            headline:     Original headline text.
            sentiment:    bullish / bearish / neutral.
            score:        Numeric score (+1 / 0 / -1).
            reason:       Claude's one-sentence explanation.
            source:       Data source: newsapi / stocktwits / reddit.
            published_at: Provider publication time as ISO-8601 UTC, or
                          None when the provider supplied none.  Stored
                          verbatim so the age at decision time can be
                          evaluated later against runs.created_at.
        """
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO headline_scores
                    (run_id, headline, sentiment, score, reason, source,
                     published_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, headline, sentiment, score, reason, source,
                 published_at),
            )

    @_retry_on_locked
    def log_technical_signal(
        self,
        ticker: str,
        signal: str,
        reasoning: str,
        rsi: "float | None" = None,
        macd: "float | None" = None,
        macd_signal: "float | None" = None,
        macd_hist: "float | None" = None,
        sma_20: "float | None" = None,
        sma_50: "float | None" = None,
        bb_upper: "float | None" = None,
        bb_lower: "float | None" = None,
        price: "float | None" = None,
        rvol: "float | None" = None,
        obv_trend: "str | None" = None,
        volume_confirmed: bool = False,
        sma_200: "float | None" = None,
        ma200_distance_pct: "float | None" = None,
        golden_cross_recent: bool = False,
        death_cross_recent: bool = False,
        adx: "float | None" = None,
        trend_strength: "str | None" = None,
        bull_flag_detected: bool = False,
        wedge_type: "str | None" = None,
        wedge_breakout: bool = False,
        nearest_support: "float | None" = None,
        nearest_resistance: "float | None" = None,
    ) -> int:
        """
        Persist a technical analysis signal and return its auto-generated ID.

        Args:
            ticker:              Stock ticker symbol.
            signal:              BUY / SELL / HOLD.
            reasoning:           Semicolon-separated list of triggered conditions.
            rsi:                 RSI-14 value.
            macd:                MACD line value.
            macd_signal:         MACD signal line value.
            macd_hist:           MACD histogram value.
            sma_20:              20-period SMA.
            sma_50:              50-period SMA.
            bb_upper:            Upper Bollinger Band.
            bb_lower:            Lower Bollinger Band.
            price:               Latest close price.
            rvol:                Relative volume (current / 20-day avg).
            obv_trend:           OBV direction: "rising" or "falling".
            volume_confirmed:    True when volume confirms the signal direction.
            sma_200:             200-period SMA.
            ma200_distance_pct:  Distance from SMA-200 as a percentage.
            golden_cross_recent: True if golden cross detected recently.
            death_cross_recent:  True if death cross detected recently.
            adx:                 Average Directional Index value.
            trend_strength:      Trend strength label (e.g. "strong", "weak").
            bull_flag_detected:  True if bull flag pattern detected.
            wedge_type:          Wedge pattern type (e.g. "rising", "falling").
            wedge_breakout:      True if wedge breakout detected.
            nearest_support:     Nearest support level price.
            nearest_resistance:  Nearest resistance level price.

        Returns:
            The integer primary key of the newly inserted row.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO technical_signals
                    (ticker, signal, rsi, macd, macd_signal, macd_hist,
                     sma_20, sma_50, bb_upper, bb_lower, price, reasoning,
                     rvol, obv_trend, volume_confirmed,
                     sma_200, ma200_distance_pct, golden_cross_recent,
                     death_cross_recent, adx, trend_strength,
                     bull_flag_detected, wedge_type, wedge_breakout,
                     nearest_support, nearest_resistance,
                     created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker, signal, rsi, macd, macd_signal, macd_hist,
                    sma_20, sma_50, bb_upper, bb_lower, price, reasoning,
                    rvol, obv_trend, int(volume_confirmed),
                    sma_200, ma200_distance_pct,
                    int(golden_cross_recent), int(death_cross_recent),
                    adx, trend_strength,
                    int(bull_flag_detected), wedge_type, int(wedge_breakout),
                    nearest_support, nearest_resistance,
                    now,
                ),
            )
            return cur.lastrowid

    @_retry_on_locked
    def log_combined_signal(
        self,
        ticker: str,
        combined_signal: str,
        sentiment_signal: str,
        technical_signal: str,
        sentiment_score: float,
        confidence: float,
        run_id: int,
        technical_id: int,
    ) -> int:
        """
        Persist a combined analysis result and return its auto-generated ID.

        Args:
            ticker:           Stock ticker symbol.
            combined_signal:  STRONG BUY / STRONG SELL / WEAK BUY / WEAK SELL /
                              CONFLICTING / HOLD.
            sentiment_signal: BUY / SELL / HOLD from SentimentAgent.
            technical_signal: BUY / SELL / HOLD from TechnicalAgent.
            sentiment_score:  Averaged sentiment score (−1.0 to +1.0).
            confidence:       Confidence score (0.0 to 1.0).
            run_id:           FK to the sentiment run in runs table.
            technical_id:     FK to the technical result in technical_signals table.

        Returns:
            The integer primary key of the newly inserted row.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO combined_signals
                    (ticker, combined_signal, sentiment_signal, technical_signal,
                     sentiment_score, confidence, run_id, technical_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker, combined_signal, sentiment_signal, technical_signal,
                    sentiment_score, confidence, run_id, technical_id, now,
                ),
            )
            return cur.lastrowid

    @_retry_on_locked
    def log_risk_calculation(
        self,
        ticker: str,
        signal: str,
        confidence: float,
        current_price: float,
        account_balance: float,
        position_size_usd: float = 0.0,
        shares: int = 0,
        stop_loss: "float | None" = None,
        take_profit: "float | None" = None,
        risk_amount: float = 0.0,
        kelly_fraction: float = 0.0,
        stop_pct: "float | None" = None,
        skipped: bool = False,
        skip_reason: "str | None" = None,
        event_risk_flag: str = "none",
        days_to_earnings: "int | None" = None,
        regime: "str | None" = None,
    ) -> int:
        """
        Persist a risk calculation result and return its auto-generated ID.

        Args:
            ticker:            Stock ticker symbol.
            signal:            Combined signal string.
            confidence:        Signal confidence 0–100.
            current_price:     Price per share at calculation time.
            account_balance:   Total account value used for sizing.
            position_size_usd: Dollar value to deploy.
            shares:            Whole shares to trade.
            stop_loss:         Stop-loss price (None when skipped).
            take_profit:       Take-profit price (None when skipped).
            risk_amount:       Max dollar loss if stop-loss is hit.
            kelly_fraction:    Half-Kelly fraction used.
            stop_pct:          Stop-loss percentage (None when skipped).
            skipped:           True when no position is recommended.
            skip_reason:       Explanation when skipped.
            event_risk_flag:   none / earnings_week / earnings_imminent.
            days_to_earnings:  Trading days until earnings (None if unknown).
            regime:            Market regime (None if not detected).

        Returns:
            The integer primary key of the newly inserted row.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO risk_calculations
                    (ticker, signal, confidence, current_price, account_balance,
                     position_size_usd, shares, stop_loss, take_profit,
                     risk_amount, kelly_fraction, stop_pct,
                     skipped, skip_reason,
                     event_risk_flag, days_to_earnings, regime, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker, signal, confidence, current_price, account_balance,
                    position_size_usd, shares, stop_loss, take_profit,
                    risk_amount, kelly_fraction, stop_pct,
                    int(skipped), skip_reason,
                    event_risk_flag, days_to_earnings, regime, now,
                ),
            )
            return cur.lastrowid

    def get_recent_runs(self, limit: int = 10) -> list[dict]:
        """
        Return the most recent analysis runs, newest first.

        Args:
            limit: Maximum number of rows to return.

        Returns:
            List of dicts, each representing one row from the runs table.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_scores_for_run(self, run_id: int) -> list[dict]:
        """
        Return all headline scores associated with a given run.

        Args:
            run_id: Primary key of the run.

        Returns:
            List of dicts, each representing one headline_scores row.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM headline_scores WHERE run_id = ?", (run_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Portfolio & trade history (used by PaperTrader)
    # ------------------------------------------------------------------

    def get_portfolio_position(self, ticker: str) -> "dict | None":
        """
        Return the current position for *ticker*, or None if no position exists.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            Dict with keys: id, ticker, shares, avg_price, current_value,
            updated_at — or None.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM portfolio_positions WHERE ticker = ?", (ticker,)
            ).fetchone()
            return dict(row) if row else None

    @_retry_on_locked
    def set_portfolio_position(
        self,
        ticker: str,
        shares: int,
        avg_price: float,
        current_value: float,
        *,
        mark_price: "float | None" = None,
        mark_source: "str | None" = None,
    ) -> None:
        """
        Insert or update a portfolio position (upsert).

        Args:
            ticker:        Stock ticker symbol.
            shares:        Total shares held after the trade.
            avg_price:     Weighted-average cost basis per share.
            current_value: shares x latest price.
            mark_price:    The price behind current_value, when it is a
                           real mark (a fill, a broker/feed quote).  Left
                           untouched when None — see sync_portfolio_position
                           for the "shares changed, keep the mark" case.
            mark_source:   Where the mark came from ("fill", "yfinance_1m",
                           "alpaca", …).
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            if mark_price is not None and mark_price > 0:
                conn.execute(
                    """
                    INSERT INTO portfolio_positions
                        (ticker, shares, avg_price, current_value, updated_at,
                         mark_price, mark_source, marked_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(ticker) DO UPDATE SET
                        shares        = excluded.shares,
                        avg_price     = excluded.avg_price,
                        current_value = excluded.current_value,
                        updated_at    = excluded.updated_at,
                        mark_price    = excluded.mark_price,
                        mark_source   = excluded.mark_source,
                        marked_at     = excluded.marked_at
                    """,
                    (ticker, shares, avg_price, current_value, now,
                     float(mark_price), mark_source, now),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO portfolio_positions
                        (ticker, shares, avg_price, current_value, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(ticker) DO UPDATE SET
                        shares        = excluded.shares,
                        avg_price     = excluded.avg_price,
                        current_value = excluded.current_value,
                        updated_at    = excluded.updated_at
                    """,
                    (ticker, shares, avg_price, current_value, now),
                )

    @_retry_on_locked
    def sync_portfolio_position(
        self,
        ticker: str,
        shares: int,
        avg_price: float,
    ) -> dict:
        """Broker-sync upsert that keeps the existing mark.

        Used by IBKRTrader.get_portfolio (every session start, every
        PositionManager cycle).  IBKR's position list carries no market
        price, so the sync must not pretend it does: shares / avg_price are
        taken from the broker, ``current_value`` is recomputed as
        shares × mark_price when a mark exists (a fill or a PositionManager
        mark), and shares × avg_price only for a row that has never been
        marked.  The mark columns are never touched here.

        Returns the row as written (dict).
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT mark_price FROM portfolio_positions WHERE ticker = ?",
                (ticker,),
            ).fetchone()
            mark = float(row["mark_price"]) if row and row["mark_price"] else None
            price = mark if (mark and mark > 0) else float(avg_price)
            current_value = round(shares * price, 2)
            conn.execute(
                """
                INSERT INTO portfolio_positions
                    (ticker, shares, avg_price, current_value, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    shares        = excluded.shares,
                    avg_price     = excluded.avg_price,
                    current_value = excluded.current_value,
                    updated_at    = excluded.updated_at
                """,
                (ticker, shares, avg_price, current_value, now),
            )
        return {
            "ticker": ticker, "shares": shares, "avg_price": avg_price,
            "current_value": current_value, "mark_price": mark,
            "updated_at": now,
        }

    @_retry_on_locked
    def mark_portfolio_position(
        self,
        ticker: str,
        shares: int,
        avg_price: float,
        price: float,
        source: str,
    ) -> None:
        """Mark a position to market: current_value = shares × price, and
        record the price, its source and the time (PositionManager, every
        RTH cycle).  Upserts so a position the broker reports but the local
        table does not yet hold gets a row too."""
        if price is None or price <= 0 or shares <= 0:
            return
        self.set_portfolio_position(
            ticker=ticker, shares=shares, avg_price=avg_price,
            current_value=round(shares * float(price), 2),
            mark_price=float(price), mark_source=source,
        )

    # ------------------------------------------------------------------
    # Broker account snapshots (2026-09-23)
    # ------------------------------------------------------------------

    @_retry_on_locked
    def record_account_snapshot(
        self,
        *,
        net_liquidation: float,
        total_cash: "float | None" = None,
        gross_position_value: "float | None" = None,
        prev_day_equity: "float | None" = None,
        buying_power: "float | None" = None,
        source: str = "ibkr",
        kind: str = "session",
        ts: "str | None" = None,
    ) -> "int | None":
        """Persist what the broker says the account is worth right now.

        ``kind``: 'session' (daemon, every session start), 'eod' (the EOD
        session — the previous-close reference), 'pm' (PositionManager
        during RTH).  Zero / missing NetLiquidation is not recorded — a
        broker hiccup must not become a $0 account in the view.
        """
        if net_liquidation is None or net_liquidation <= 0:
            return None
        ts = ts or datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO account_snapshots
                    (ts, net_liquidation, total_cash, gross_position_value,
                     prev_day_equity, buying_power, source, kind)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, float(net_liquidation), total_cash, gross_position_value,
                 prev_day_equity, buying_power, source, kind),
            )
            return cur.lastrowid

    def get_latest_account_snapshot(self, source: "str | None" = None) -> "dict | None":
        """Newest snapshot row; ``source`` (e.g. 'ibkr') restricts it to
        rows the named source wrote."""
        sql = "SELECT * FROM account_snapshots"
        params: tuple = ()
        if source is not None:
            sql += " WHERE source = ?"
            params = (source,)
        with self._connect() as conn:
            row = conn.execute(sql + " ORDER BY ts DESC, id DESC LIMIT 1", params).fetchone()
            return dict(row) if row else None

    # ------------------------------------------------------------------
    # Broker reconciliation (A2, 2026-12-05) — see execution/broker_reconciliation.py
    # ------------------------------------------------------------------

    _BROKER_EXEC_COLS = (
        "exec_id", "order_id", "perm_id", "client_id", "ticker", "side",
        "shares", "price", "commission", "exec_time", "account", "source",
    )

    @_retry_on_locked
    def insert_broker_executions(self, rows: "list[dict]") -> "tuple[int, int]":
        """Store broker executions; an exec_id already present is ignored.

        Returns ``(inserted, duplicates)``.  Duplicates inside ``rows``
        count as duplicates too.
        """
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        cols = self._BROKER_EXEC_COLS
        sql = (
            f"INSERT OR IGNORE INTO broker_executions ({', '.join(cols)}, imported_at) "
            f"VALUES ({', '.join('?' * len(cols))}, ?)"
        )
        with self._file_lock, self._write_lock, self._connect() as conn:
            for r in rows:
                cur = conn.execute(sql, tuple(r.get(c) for c in cols) + (now,))
                inserted += cur.rowcount
        return inserted, len(rows) - inserted

    @_retry_on_locked
    def claim_exit_fill(
        self, exec_id: str, ticker: str, kind: str, shares: float,
        price: float, order_id: "int | None" = None,
    ) -> bool:
        """Claim one execution of a resting exit order for recording.

        True when *exec_id* was not known yet (the caller must now write
        the trade_history row), False when it has been recorded before.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO exit_order_fills "
                "(exec_id, ticker, kind, shares, price, order_id, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (exec_id, ticker, kind, shares, price, order_id, now),
            )
            return cur.rowcount == 1

    @_retry_on_locked
    def set_exit_fill_trade(self, exec_id: str, trade_id: "int | None") -> None:
        """Link a claimed exit fill to its trade_history row."""
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.execute(
                "UPDATE exit_order_fills SET trade_id = ? WHERE exec_id = ?",
                (trade_id, exec_id),
            )

    @_retry_on_locked
    def release_exit_fill(self, exec_id: str) -> None:
        """Drop a claim whose trade_history write failed, so the next
        PositionManager cycle tries again."""
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM exit_order_fills WHERE exec_id = ?", (exec_id,),
            )

    def get_broker_executions_between(self, start_utc: str, end_utc: str) -> "list[dict]":
        """broker_executions with ``start_utc <= exec_time < end_utc`` (ISO strings)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM broker_executions WHERE exec_time >= ? AND exec_time < ? "
                "ORDER BY exec_time, id",
                (start_utc, end_utc),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_trade_history_between(self, start_utc: str, end_utc: str) -> "list[dict]":
        """trade_history rows with ``start_utc <= created_at < end_utc``."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ticker, action, shares, price, created_at FROM trade_history "
                "WHERE created_at >= ? AND created_at < ? ORDER BY id",
                (start_utc, end_utc),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_trade_history_net_shares(self) -> "dict[str, int]":
        """Net shares per ticker over all of trade_history (BUY − SELL)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ticker, SUM(CASE WHEN UPPER(action) = 'BUY' THEN shares "
                "WHEN UPPER(action) = 'SELL' THEN -shares ELSE 0 END) AS net "
                "FROM trade_history GROUP BY ticker"
            ).fetchall()
            return {r["ticker"]: int(r["net"] or 0) for r in rows}

    def get_portfolio_shares(self) -> "dict[str, int]":
        """{ticker: shares} for every portfolio_positions row with shares != 0."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ticker, shares FROM portfolio_positions WHERE shares != 0"
            ).fetchall()
            return {r["ticker"]: int(r["shares"]) for r in rows}

    @_retry_on_locked
    def record_reconciliation_run(self, run: dict, events: "list[dict]") -> int:
        """Persist one reconciliation run and its events; returns the run id."""
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reconciliation_runs
                    (run_date, started_at, finished_at, status, n_events, client_id,
                     executions_confirmed, imported, duplicates, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run["run_date"], run["started_at"], run.get("finished_at") or now,
                 run["status"], len(events), run.get("client_id"),
                 1 if run.get("executions_confirmed") else 0,
                 run.get("imported", 0), run.get("duplicates", 0), run.get("detail")),
            )
            run_id = cur.lastrowid
            for e in events:
                conn.execute(
                    """
                    INSERT INTO reconciliation_events
                        (run_id, run_date, kind, ticker, side, broker_value, nts_value,
                         confirmed, detail, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, run["run_date"], e["kind"], e["ticker"], e.get("side"),
                     e.get("broker_value"), e.get("nts_value"),
                     1 if e.get("confirmed", True) else 0, e.get("detail"), now),
                )
            return run_id

    @_retry_on_locked
    def set_trailing_stop(self, ticker: str, trailing_stop: "float | None") -> None:
        """Persist or clear the trailing-stop for *ticker*.

        Writes only the trailing_stop column, leaving shares/avg_price/
        current_value untouched. Pass ``None`` to clear (NULL out) the
        value when a trail is deactivated or the position is being closed.

        Silently no-ops if the position row doesn't exist — the caller
        (PositionManager) only ever sets a trail for tickers that came
        from get_portfolio(), so a missing row means the position was
        already closed by a concurrent write and the in-memory dict has
        a stale entry. Returning silently is safer than raising.
        """
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.execute(
                "UPDATE portfolio_positions SET trailing_stop = ? "
                "WHERE ticker = ?",
                (trailing_stop, ticker),
            )

    def get_trailing_stops(self) -> dict:
        """Return ``{ticker: trailing_stop}`` for every position that has one.

        Used by PositionManager at startup to rehydrate its in-memory
        ``_trailing_stops`` dict so trailing progress survives daemon
        restarts. Positions with NULL trailing_stop are excluded.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ticker, trailing_stop FROM portfolio_positions "
                "WHERE trailing_stop IS NOT NULL"
            ).fetchall()
            return {row["ticker"]: float(row["trailing_stop"]) for row in rows}

    @_retry_on_locked
    def delete_portfolio_position(self, ticker: str) -> None:
        """
        Remove a position from the portfolio (called when shares reach zero).

        Args:
            ticker: Stock ticker symbol.
        """
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM portfolio_positions WHERE ticker = ?", (ticker,)
            )

    @_retry_on_locked
    def log_trade_history(
        self,
        ticker: str,
        action: str,
        shares: int,
        price: float,
        stop_loss: "float | None" = None,
        take_profit: "float | None" = None,
        pnl: float = 0.0,
        strategy: "str | None" = None,
        commission: "float | None" = None,
        intended_price: "float | None" = None,
        executed_price: "float | None" = None,
        fill_status: "str | None" = None,
        requested_shares: "int | None" = None,
        broker_order_id: "int | None" = None,
    ) -> int:
        """
        Append an immutable trade record and return its auto-generated ID.

        Args:
            ticker:         Stock ticker symbol.
            action:         "BUY" or "SELL".
            shares:         Number of shares traded.
            price:          Fill price per share (kept for backward compat;
                            mirrors ``executed_price`` for new rows).
            stop_loss:      Stop-loss price (None if not set).
            take_profit:    Take-profit price (None if not set).
            pnl:            Realised PnL (0.0 for buys).
            strategy:       Attribution at execution time.  One of
                            "Momentum" | "Pullback" | "NewsCatalyst" |
                            "Combined" | "PEAD".  None for historical rows.
            commission:     Broker commission for the fill, in account
                            currency.  None when unknown (paper trades).
            intended_price: Price at signal-trigger time, captured by the
                            caller before the broker round-trip.  Together
                            with executed_price quantifies slippage.
            executed_price: Actual fill price returned by the broker.  Equals
                            ``price`` for new rows; both retained so legacy
                            queries against ``price`` keep working.
            fill_status:    "filled" (complete), "partial" (the filled
                            portion of an order that timed out / was
                            cancelled / is stuck) or "late" (shares that
                            filled after the trader stopped waiting).
                            None for paper trades and historical rows.
            requested_shares: Shares originally sent to the broker; differs
                            from ``shares`` on partial/late rows.
            broker_order_id: Broker order id (IBKR orderId) for
                            reconciliation against the broker's own book.

        Returns:
            The integer primary key of the newly inserted row.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trade_history
                    (ticker, action, shares, price, stop_loss, take_profit, pnl, created_at,
                     strategy, commission, intended_price, executed_price,
                     fill_status, requested_shares, broker_order_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ticker, action, shares, price, stop_loss, take_profit, pnl, now,
                 strategy, commission, intended_price, executed_price,
                 fill_status, requested_shares, broker_order_id),
            )
            return cur.lastrowid

    def get_portfolio(self) -> list[dict]:
        """
        Return all open positions, ordered by ticker.

        Returns:
            List of dicts, each with: id, ticker, shares, avg_price,
            current_value, updated_at.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM portfolio_positions ORDER BY ticker"
            ).fetchall()
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # PEAD signal log (Q-004 Fork B — observability-only sidecar)
    # ------------------------------------------------------------------
    #
    # These two methods are the ONLY writers to pead_signal_log.  Every
    # call site MUST wrap them in try/except so a logging failure cannot
    # propagate, block, or alter PEAD signal generation or execution
    # (the freeze-safe contract).  Raising from here is fine — the
    # wrappers swallow it.
    #
    # Forward-only: the table starts empty on deploy and fills from
    # there.  Historical surprise_pct / announce_date were never
    # persisted (signal_events drops them) and cannot be reconstructed.

    @_retry_on_locked
    def log_pead_signal(self, row: dict) -> "int | None":
        """Insert a pead_signal_log row, return the new row id.

        Expected keys in *row* (any may be None except ticker / timestamp /
        created_at, which are NOT NULL in the schema):

            timestamp, ticker, session, signal, threshold_met,
            surprise_pct, announce_date, confidence, hold_days,
            stop_mode, earnings_source, trade_id, created_at,
            evaluation_id (Q-005 pairing key; None on legacy callers)

        Returns the auto-generated row id, or None when the row was
        rejected before INSERT (currently never — kept as Optional so
        callers can treat 'no id' uniformly).
        """
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO pead_signal_log
                    (timestamp, ticker, session, signal, threshold_met,
                     surprise_pct, announce_date, confidence, hold_days,
                     stop_mode, earnings_source, trade_id, created_at,
                     evaluation_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.get("timestamp"),
                    row.get("ticker"),
                    row.get("session"),
                    row.get("signal"),
                    row.get("threshold_met"),
                    row.get("surprise_pct"),
                    row.get("announce_date"),
                    row.get("confidence"),
                    row.get("hold_days"),
                    row.get("stop_mode"),
                    row.get("earnings_source"),
                    row.get("trade_id"),
                    row.get("created_at"),
                    # Q-005: pairing key linking this yfinance row to its
                    # sibling benzinga row from the same PEAD evaluation.
                    # None on legacy callers that don't set it.
                    row.get("evaluation_id"),
                ),
            )
            return cur.lastrowid

    @_retry_on_locked
    def log_benzinga_earnings_row(self, row: dict) -> None:
        """Insert one Benzinga earnings row into pead_signal_log (Q-005).

        RECORDED-ONLY: Benzinga earnings are logged in parallel to the
        live yfinance source so a future, gated source decision can be
        made on real disagreement data.  Benzinga data is NEVER read by
        the PEAD signal, sizing, threshold, or trade logic.

        The PEAD decision columns (signal, threshold_met, confidence,
        hold_days, stop_mode, trade_id) are deliberately left NULL on
        benzinga rows — those are PEAD decisions, not recorded earnings
        data.  earnings_source MUST be 'benzinga'.  The benzinga row is
        paired to its sibling yfinance row via the shared evaluation_id.

        Expected keys (any may be None except ticker / timestamp /
        created_at, which are NOT NULL in the schema):

            timestamp, ticker, session, earnings_source, evaluation_id,
            surprise_pct, announce_date, actual_eps, estimate_eps,
            eps_method, eps_time, date_status, importance, created_at

        Raising is fine — the call site (Coordinator._record_benzinga_
        earnings) wraps this in try/except → log.warning → swallow, so a
        write failure NEVER blocks, delays, or alters PEAD signal
        generation, the yfinance row write, or trade execution.
        """
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pead_signal_log
                    (timestamp, ticker, session, earnings_source,
                     evaluation_id, surprise_pct, announce_date,
                     actual_eps, estimate_eps, eps_method, eps_time,
                     date_status, importance, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.get("timestamp"),
                    row.get("ticker"),
                    row.get("session"),
                    row.get("earnings_source"),
                    row.get("evaluation_id"),
                    row.get("surprise_pct"),
                    row.get("announce_date"),
                    row.get("actual_eps"),
                    row.get("estimate_eps"),
                    row.get("eps_method"),
                    row.get("eps_time"),
                    row.get("date_status"),
                    row.get("importance"),
                    row.get("created_at"),
                ),
            )

    @_retry_on_locked
    def update_pead_log_trade_id(self, log_id: int, trade_id: str) -> None:
        """Stamp ``trade_id`` onto an existing pead_signal_log row.

        Called at execution time (phase 2) after the broker round-trip
        returns a trade id, so the row written at signal time (phase 1,
        when trade_id was None) can be joined back to trade_history.
        Silently no-ops if *log_id* doesn't exist — the caller has
        nothing else to do, and raising would just be swallowed.
        """
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.execute(
                "UPDATE pead_signal_log SET trade_id = ? WHERE id = ?",
                (trade_id, log_id),
            )

    # ------------------------------------------------------------------
    # Optimisation runs
    # ------------------------------------------------------------------

    @_retry_on_locked
    def log_optimization_run(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        best_params: dict,
        in_sample_sharpe: float = 0.0,
        out_of_sample_sharpe: float = 0.0,
        total_windows: int = 0,
        equity_curve: "list[float] | None" = None,
    ) -> int:
        """
        Persist a completed optimisation run and return its ID.

        Args:
            ticker:               Stock ticker symbol.
            start_date:           ISO date string for the overall start.
            end_date:             ISO date string for the overall end.
            best_params:          Best parameter combo (stored as JSON).
            in_sample_sharpe:     Average in-sample Sharpe ratio.
            out_of_sample_sharpe: Average out-of-sample Sharpe ratio.
            total_windows:        Number of walk-forward windows.
            equity_curve:         Concatenated OOS equity curve (stored as JSON).

        Returns:
            The integer primary key of the newly inserted row.
        """
        now = datetime.now(timezone.utc).isoformat()
        params_json = json.dumps(best_params)
        curve_json = json.dumps(equity_curve) if equity_curve else None
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO optimization_runs
                    (ticker, start_date, end_date, best_params,
                     in_sample_sharpe, out_of_sample_sharpe,
                     total_windows, equity_curve, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker, start_date, end_date, params_json,
                    in_sample_sharpe, out_of_sample_sharpe,
                    total_windows, curve_json, now,
                ),
            )
            return cur.lastrowid

    def get_optimization_runs(
        self,
        ticker: "str | None" = None,
        limit: int = 20,
    ) -> list[dict]:
        """
        Return past optimisation runs, newest first.

        Args:
            ticker: Filter by ticker symbol (None = all tickers).
            limit:  Maximum number of rows to return.

        Returns:
            List of dicts, each representing one optimization_runs row.
        """
        with self._connect() as conn:
            if ticker:
                rows = conn.execute(
                    "SELECT * FROM optimization_runs WHERE ticker = ? "
                    "ORDER BY id DESC LIMIT ?",
                    (ticker, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM optimization_runs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(row) for row in rows]

    def get_trade_history(
        self,
        ticker: "str | None" = None,
        limit: int = 50,
    ) -> list[dict]:
        """
        Return past trades, newest first.

        Args:
            ticker: Filter by ticker symbol (None = all tickers).
            limit:  Maximum number of rows to return.

        Returns:
            List of dicts, each representing one trade_history row.
        """
        with self._connect() as conn:
            if ticker:
                rows = conn.execute(
                    "SELECT * FROM trade_history WHERE ticker = ? ORDER BY id DESC LIMIT ?",
                    (ticker, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM trade_history ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Recovery log
    # ------------------------------------------------------------------

    @_retry_on_locked
    def log_recovery_event(
        self,
        service: str,
        event_type: str,
        *,
        ticker: "str | None" = None,
        attempt: "int | None" = None,
        error_msg: "str | None" = None,
        recovery_action: "str | None" = None,
        duration_ms: "int | None" = None,
        success: bool = False,
    ) -> int:
        """Persist a recovery event and return its row ID."""
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO recovery_log
                    (service, event_type, ticker, attempt, error_msg,
                     recovery_action, duration_ms, success, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (service, event_type, ticker, attempt, error_msg,
                 recovery_action, duration_ms, int(success), now),
            )
            return cur.lastrowid

    # ------------------------------------------------------------------
    # Screener results
    # ------------------------------------------------------------------

    @_retry_on_locked
    def log_screener_results(self, run_at: str, candidates: list[dict]) -> None:
        """Persist screener results."""
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            for c in candidates:
                conn.execute(
                    """
                    INSERT INTO screener_results
                        (run_at, ticker, market, hotness, price_change,
                         volume_ratio, rsi, price, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (run_at, c.get("ticker"), c.get("market"),
                     c.get("hotness"), c.get("price_change"),
                     c.get("volume_ratio"), c.get("rsi"),
                     c.get("price"), now),
                )

    # ------------------------------------------------------------------
    # Strategy signals + performance
    # ------------------------------------------------------------------

    @_retry_on_locked
    def log_strategy_signal(
        self,
        ticker: str,
        strategy: str,
        signal: str,
        confidence: float,
        *,
        timeframe: "str | None" = None,
        risk_calc_id: "int | None" = None,
    ) -> int:
        """Persist a strategy signal and return its row ID."""
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO strategy_signals
                    (ticker, strategy, signal, confidence, timeframe,
                     risk_calc_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ticker, strategy, signal, confidence, timeframe,
                 risk_calc_id, now),
            )
            return cur.lastrowid

    @_retry_on_locked
    def log_strategy_performance(
        self,
        ticker: str,
        run_at: str,
        combined_signal: str,
        ensemble_confidence: float,
        voting_method: str,
        *,
        momentum_signal: "str | None" = None,
        momentum_confidence: "float | None" = None,
        mean_rev_signal: "str | None" = None,
        mean_rev_confidence: "float | None" = None,
        swing_signal: "str | None" = None,
        swing_confidence: "float | None" = None,
    ) -> int:
        """Persist a strategy performance record."""
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO strategy_performance
                    (ticker, run_at, combined_signal, ensemble_confidence,
                     voting_method, momentum_signal, momentum_confidence,
                     mean_rev_signal, mean_rev_confidence,
                     swing_signal, swing_confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ticker, run_at, combined_signal, ensemble_confidence,
                 voting_method, momentum_signal, momentum_confidence,
                 mean_rev_signal, mean_rev_confidence,
                 swing_signal, swing_confidence, now),
            )
            return cur.lastrowid

    # ------------------------------------------------------------------
    # Health checks, emergency stops, scheduler logs
    # ------------------------------------------------------------------

    @_retry_on_locked
    def log_health_check(
        self, run_at: str,
        newsapi_ok: bool, yfinance_ok: bool, anthropic_ok: bool,
        database_ok: bool, network_ok: bool, scheduler_ok: bool,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO health_checks
                    (run_at, newsapi_ok, yfinance_ok, anthropic_ok,
                     database_ok, network_ok, scheduler_ok, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_at, int(newsapi_ok), int(yfinance_ok), int(anthropic_ok),
                 int(database_ok), int(network_ok), int(scheduler_ok), now),
            )
            return cur.lastrowid

    @_retry_on_locked
    def log_emergency_stop(
        self, action: str, reason: "str | None" = None,
        activated_by: "str | None" = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO emergency_stops (action, reason, activated_by, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (action, reason, activated_by, now),
            )
            return cur.lastrowid

    # ------------------------------------------------------------------
    # Portfolio violations (cap-block audit trail) and drawdown halt
    # ------------------------------------------------------------------

    @_retry_on_locked
    def log_portfolio_violation(
        self,
        ticker: str,
        violation_type: str,
        reason: str,
        strategy: "str | None" = None,
        amount_usd: "float | None" = None,
        details: "dict | None" = None,
    ) -> int:
        """Persist a PortfolioManager cap-block / gate event.

        The table schema existed since 2026-04 but no insert method was wired
        up; every PortfolioManager._log_violation call crashed silently with
        "'Database' object has no attribute 'log_portfolio_violation'" and
        dropped the record. This restores the audit trail used by
        _count_violations_today and the cap-block dashboards.
        """
        now = datetime.now(timezone.utc).isoformat()
        details_json = json.dumps(details) if details else None
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO portfolio_violations
                    (violation_type, ticker, details, strategy,
                     amount_usd, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (violation_type, ticker, details_json, strategy,
                 amount_usd, reason, now),
            )
            return cur.lastrowid

    # ── Drawdown halt state ──────────────────────────────────────────

    def get_drawdown_state(self) -> dict:
        """Return the current peak/halt state.

        Returns dict with keys: peak_value, peak_observed_at, halted (bool),
        halted_at, halted_value, halted_drawdown_pct, halt_reason,
        unlocked_at, unlocked_by, unlock_reason, updated_at. All fields
        are None / 0 when no row exists yet (peak not initialized).
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM portfolio_peak WHERE id = 1"
            ).fetchone()
            if row is None:
                return {
                    "peak_value":          None,
                    "peak_observed_at":    None,
                    "halted":              False,
                    "halted_at":           None,
                    "halted_value":        None,
                    "halted_drawdown_pct": None,
                    "halt_reason":         None,
                    "unlocked_at":         None,
                    "unlocked_by":         None,
                    "unlock_reason":       None,
                    "updated_at":          None,
                }
            d = dict(row)
            d["halted"] = bool(d.get("halted") or 0)
            return d

    @_retry_on_locked
    def update_portfolio_peak(
        self,
        current_value: float,
        threshold: float,
    ) -> dict:
        """Ratchet the peak NetLiq up and trigger halt on threshold breach.

        Semantics:
          • Peak only goes UP — never reset by a lower current_value.
          • If a peak already exists and current_value / peak indicates a
            drawdown > threshold, set halted=1 (one-shot — does not flip
            back on recovery; manual unlock only).
          • Returns a dict describing the new state plus a `newly_halted`
            bool so the caller can fire a one-time alert.

        Args:
            current_value: Live NetLiquidation in USD.
            threshold:     Drawdown fraction that triggers halt (e.g. 0.10).
        """
        if current_value is None or current_value <= 0:
            state = self.get_drawdown_state()
            state["newly_halted"] = False
            state["drawdown_pct"] = 0.0
            return state

        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM portfolio_peak WHERE id = 1"
            ).fetchone()

            if row is None:
                # First call ever — seed the peak at current value.
                conn.execute(
                    """
                    INSERT INTO portfolio_peak
                        (id, peak_value, peak_observed_at, halted, updated_at)
                    VALUES (1, ?, ?, 0, ?)
                    """,
                    (current_value, now, now),
                )
                conn.execute(
                    """
                    INSERT INTO drawdown_events
                        (event_type, peak_value, current_value,
                         drawdown_pct, actor, reason, created_at)
                    VALUES ('peak_init', ?, ?, 0.0, 'system',
                            'peak seeded on first observation', ?)
                    """,
                    (current_value, current_value, now),
                )
                return {
                    "peak_value":          current_value,
                    "peak_observed_at":    now,
                    "halted":              False,
                    "halted_at":           None,
                    "halted_value":        None,
                    "halted_drawdown_pct": None,
                    "halt_reason":         None,
                    "updated_at":          now,
                    "drawdown_pct":        0.0,
                    "newly_halted":        False,
                }

            d            = dict(row)
            peak         = float(d["peak_value"])
            already_halt = bool(d.get("halted") or 0)

            new_peak  = max(peak, current_value)
            ratcheted = new_peak > peak
            drawdown  = (new_peak - current_value) / new_peak if new_peak > 0 else 0.0

            should_halt   = (drawdown > threshold) and not already_halt
            newly_halted  = should_halt

            if ratcheted:
                conn.execute(
                    """
                    UPDATE portfolio_peak
                       SET peak_value       = ?,
                           peak_observed_at = ?,
                           updated_at       = ?
                     WHERE id = 1
                    """,
                    (new_peak, now, now),
                )
                conn.execute(
                    """
                    INSERT INTO drawdown_events
                        (event_type, peak_value, current_value,
                         drawdown_pct, actor, reason, created_at)
                    VALUES ('peak_update', ?, ?, ?, 'system',
                            'new high NetLiq', ?)
                    """,
                    (new_peak, current_value, drawdown, now),
                )
            else:
                conn.execute(
                    "UPDATE portfolio_peak SET updated_at = ? WHERE id = 1",
                    (now,),
                )

            if should_halt:
                halt_reason = (
                    f"NetLiq ${current_value:,.0f} is {drawdown:.2%} below peak "
                    f"${new_peak:,.0f} (threshold {threshold:.0%})"
                )
                conn.execute(
                    """
                    UPDATE portfolio_peak
                       SET halted              = 1,
                           halted_at           = ?,
                           halted_value        = ?,
                           halted_drawdown_pct = ?,
                           halt_reason         = ?,
                           updated_at          = ?
                     WHERE id = 1
                    """,
                    (now, current_value, drawdown, halt_reason, now),
                )
                conn.execute(
                    """
                    INSERT INTO drawdown_events
                        (event_type, peak_value, current_value,
                         drawdown_pct, actor, reason, created_at)
                    VALUES ('halt_triggered', ?, ?, ?, 'system', ?, ?)
                    """,
                    (new_peak, current_value, drawdown, halt_reason, now),
                )

            return {
                "peak_value":          new_peak,
                "peak_observed_at":    now if ratcheted else d["peak_observed_at"],
                "halted":              already_halt or newly_halted,
                "halted_at":           now if newly_halted else d.get("halted_at"),
                "halted_value":        current_value if newly_halted else d.get("halted_value"),
                "halted_drawdown_pct": drawdown if newly_halted else d.get("halted_drawdown_pct"),
                "halt_reason":         (
                    f"NetLiq ${current_value:,.0f} is {drawdown:.2%} below peak "
                    f"${new_peak:,.0f} (threshold {threshold:.0%})"
                    if newly_halted else d.get("halt_reason")
                ),
                "updated_at":          now,
                "drawdown_pct":        drawdown,
                "newly_halted":        newly_halted,
            }

    @_retry_on_locked
    def unlock_drawdown_halt(
        self,
        unlocked_by: str,
        reason: "str | None" = None,
    ) -> bool:
        """Clear an active halt. Returns True if a halt was actually cleared."""
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT halted FROM portfolio_peak WHERE id = 1"
            ).fetchone()
            if row is None or not (row["halted"] or 0):
                return False
            conn.execute(
                """
                UPDATE portfolio_peak
                   SET halted              = 0,
                       halted_at           = NULL,
                       halted_value        = NULL,
                       halted_drawdown_pct = NULL,
                       halt_reason         = NULL,
                       unlocked_at         = ?,
                       unlocked_by         = ?,
                       unlock_reason       = ?,
                       updated_at          = ?
                 WHERE id = 1
                """,
                (now, unlocked_by, reason, now),
            )
            conn.execute(
                """
                INSERT INTO drawdown_events
                    (event_type, peak_value, current_value,
                     drawdown_pct, actor, reason, created_at)
                SELECT 'halt_cleared', peak_value, NULL, NULL, ?, ?, ?
                  FROM portfolio_peak WHERE id = 1
                """,
                (unlocked_by, reason, now),
            )
            return True

    @_retry_on_locked
    def reset_drawdown_peak(
        self,
        new_peak: float,
        reset_by: str,
        reason: "str | None" = None,
    ) -> dict:
        """Manually reset the peak (e.g. after a deposit / withdrawal).

        Also clears any active halt. Use sparingly — the whole point of
        the peak is that it ratchets without operator intervention.
        """
        if new_peak <= 0:
            raise ValueError("new_peak must be > 0")
        now = datetime.now(timezone.utc).isoformat()
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_peak
                    (id, peak_value, peak_observed_at, halted,
                     unlocked_at, unlocked_by, unlock_reason, updated_at)
                VALUES (1, ?, ?, 0, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    peak_value          = excluded.peak_value,
                    peak_observed_at    = excluded.peak_observed_at,
                    halted              = 0,
                    halted_at           = NULL,
                    halted_value        = NULL,
                    halted_drawdown_pct = NULL,
                    halt_reason         = NULL,
                    unlocked_at         = excluded.unlocked_at,
                    unlocked_by         = excluded.unlocked_by,
                    unlock_reason       = excluded.unlock_reason,
                    updated_at          = excluded.updated_at
                """,
                (new_peak, now, now, reset_by, reason, now),
            )
            conn.execute(
                """
                INSERT INTO drawdown_events
                    (event_type, peak_value, current_value,
                     drawdown_pct, actor, reason, created_at)
                VALUES ('peak_reset', ?, NULL, NULL, ?, ?, ?)
                """,
                (new_peak, reset_by, reason, now),
            )
        # Re-read outside the write transaction so the commit is visible.
        return self.get_drawdown_state()

    # ------------------------------------------------------------------
    # Signal cache (US_PRE → US_OPEN fast path)
    # ------------------------------------------------------------------

    def get_cached_signal(
        self,
        ticker: str,
        *,
        max_age_minutes: int = 90,
        valid_sessions: tuple[str, ...] = ("US_PRE", "XETRA_PRE"),
    ) -> "dict | None":
        """Return the latest signal_events row for *ticker* if fresh enough.

        A cached signal is only considered valid when **all** of the
        following hold:

        * its ``session`` is in *valid_sessions* (defaults to the pre-signal
          sessions — never EOD/MIDDAY/US_OPEN);
        * its ``timestamp`` falls on today's UTC date (no overnight reuse);
        * its ``timestamp`` is within *max_age_minutes* of now.

        Returns ``None`` when no row qualifies. When a row exists but is
        rejected, the reason is logged at INFO level so callers can see
        why the cache missed.
        """
        from datetime import datetime as _dt, timedelta, timezone as _tz

        ticker = ticker.upper()
        now_utc = _dt.now(_tz.utc)
        today_str = now_utc.date().isoformat()  # e.g. "2026-04-08"
        cutoff = (now_utc - timedelta(minutes=max_age_minutes)).isoformat()

        try:
            with self._connect() as conn:
                # Diagnostic: latest row for this ticker, any session/date.
                # Used purely for the rejection-reason log below.
                latest = conn.execute(
                    """
                    SELECT id, timestamp, session, signal
                    FROM signal_events
                    WHERE ticker = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (ticker,),
                ).fetchone()

                placeholders = ",".join("?" * len(valid_sessions))
                row = conn.execute(
                    f"""
                    SELECT * FROM signal_events
                    WHERE ticker = ?
                      AND session IN ({placeholders})
                      AND substr(timestamp, 1, 10) = ?
                      AND timestamp >= ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (ticker, *valid_sessions, today_str, cutoff),
                ).fetchone()

            if row:
                return dict(row)

            # No valid cache — log why if there's anything at all to diagnose.
            if latest:
                lat = dict(latest)
                ts = lat.get("timestamp") or ""
                sess = lat.get("session") or "<none>"
                row_date = ts[:10] if len(ts) >= 10 else "unknown"
                if row_date != today_str:
                    logger.info(
                        "[%s] Cached signal rejected: from previous day (%s)",
                        ticker, row_date,
                    )
                elif sess not in valid_sessions:
                    logger.info(
                        "[%s] Cached signal rejected: session=%s not in %s",
                        ticker, sess, list(valid_sessions),
                    )
                elif ts < cutoff:
                    logger.info(
                        "[%s] Cached signal rejected: older than %d min (ts=%s)",
                        ticker, max_age_minutes, ts,
                    )
            return None
        except Exception as exc:
            logger.warning("get_cached_signal(%s) failed: %s", ticker, exc)
            return None

    @_retry_on_locked
    def mark_signal_executed(self, signal_event_id: int, trade_id: "str | int | None") -> bool:
        """Stamp an analysis-session signal_events row as executed.

        The US_OPEN fast path trades on a *cached* US_PRE row
        (``get_cached_signal``) and never writes a signal_events row of
        its own, so before 2026-10-28 every executed signal still read
        ``trade_executed=0`` (KW44 review: 0 of 35 gate-passed Combined
        signals flagged, 7 real buys).  Called right after a successful
        ``track_trade``; never raises.
        """
        if not signal_event_id:
            return False
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "UPDATE signal_events SET trade_executed = 1, "
                    "trade_id = COALESCE(?, trade_id) WHERE id = ?",
                    (None if trade_id is None else str(trade_id), int(signal_event_id)),
                )
                return cur.rowcount == 1
        except Exception as exc:
            logger.warning("mark_signal_executed(%s) failed: %s", signal_event_id, exc)
            return False

    @staticmethod
    def is_price_stale(
        current_price: float,
        cached_price: float,
        threshold: float = 0.02,
    ) -> bool:
        """Return True if *current_price* moved more than *threshold* from *cached_price*.

        Both prices must be positive; returns True (stale) on bad input so
        the caller falls through to a full re-computation.
        """
        if not cached_price or cached_price <= 0 or not current_price or current_price <= 0:
            return True
        return abs(current_price - cached_price) / cached_price > threshold

    # ------------------------------------------------------------------
    # daily_ohlc (Research-side OHLC store; populated by scripts/ingest_ohlc.py)
    # ------------------------------------------------------------------

    @_retry_on_locked
    def upsert_daily_ohlc(self, rows: list[dict]) -> int:
        """Idempotently insert/update daily OHLC bars.

        Args:
            rows: list of dicts with keys:
                ticker, date (YYYY-MM-DD), open, high, low, close,
                adj_close (nullable), volume (nullable), source (default
                'polygon'), quality_flag (nullable).

        Returns:
            Number of rows passed in (insert + update are not distinguished
            by SQLite ON CONFLICT; the count is the rows attempted).
        """
        if not rows:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        payload = [
            (
                r["ticker"].upper(),
                r["date"],
                float(r["open"]),
                float(r["high"]),
                float(r["low"]),
                float(r["close"]),
                None if r.get("adj_close") is None else float(r["adj_close"]),
                None if r.get("volume") is None else int(r["volume"]),
                r.get("source", "polygon"),
                r.get("quality_flag"),
                now,
            )
            for r in rows
        ]
        with self._file_lock, self._write_lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO daily_ohlc
                    (ticker, date, open, high, low, close, adj_close,
                     volume, source, quality_flag, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, date) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    adj_close=excluded.adj_close,
                    volume=excluded.volume,
                    source=excluded.source,
                    quality_flag=excluded.quality_flag,
                    ingested_at=excluded.ingested_at
                """,
                payload,
            )
        return len(payload)

    # ------------------------------------------------------------------
    # signal_attribution (B3 — one row per executed BUY)
    # ------------------------------------------------------------------

    @_retry_on_locked
    def insert_signal_attribution(self, row: dict) -> int | None:
        """Insert one signal_attribution row for an executed BUY.

        Same locking discipline as upsert_daily_ohlc (file + write locks).
        Required keys: trade_id, ticker, session, executed_at,
        attribution_status.  All vote-vector keys are optional and stored
        as NULL when absent — a missing vector must be visible AS missing
        (A4), never fabricated.

        Returns the new row id.  Raises on write failure — callers on the
        trade path wrap this (A6: log ERROR and continue, never unwind
        the trade).
        """
        now = datetime.now(timezone.utc).isoformat()
        trade_id = row["trade_id"]
        try:
            trade_id = int(trade_id)
        except (TypeError, ValueError):
            pass  # store raw — losing the row would hide the attribution
        with self._file_lock, self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO signal_attribution
                    (trade_id, ticker, session, evaluated_at, executed_at,
                     staleness_minutes,
                     momentum_signal, momentum_conf,
                     pullback_signal, pullback_conf,
                     newscatalyst_signal, newscatalyst_conf,
                     pead_signal, pead_conf,
                     directional_count, strongest_supplier,
                     combined_conf, boost_applied,
                     floors_applied, conf_pre_floor, conf_post_floor,
                     attribution_status, attribution_reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade_id,
                    row["ticker"].upper(),
                    row["session"],
                    row.get("evaluated_at"),
                    row["executed_at"],
                    row.get("staleness_minutes"),
                    row.get("momentum_signal"),
                    row.get("momentum_conf"),
                    row.get("pullback_signal"),
                    row.get("pullback_conf"),
                    row.get("newscatalyst_signal"),
                    row.get("newscatalyst_conf"),
                    row.get("pead_signal"),
                    row.get("pead_conf"),
                    row.get("directional_count"),
                    row.get("strongest_supplier"),
                    row.get("combined_conf"),
                    row.get("boost_applied"),
                    row.get("floors_applied"),
                    row.get("conf_pre_floor"),
                    row.get("conf_post_floor"),
                    row["attribution_status"],
                    row.get("attribution_reason"),
                    now,
                ),
            )
            return cur.lastrowid

    def get_daily_ohlc(
        self, ticker: str, start: str, end: str,
    ) -> list[dict]:
        """Read daily_ohlc rows for `ticker` between `start` and `end` (inclusive),
        ordered ascending by date.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT ticker, date, open, high, low, close, adj_close,
                       volume, source, quality_flag, ingested_at
                FROM daily_ohlc
                WHERE ticker = ? AND date BETWEEN ? AND ?
                ORDER BY date ASC
                """,
                (ticker.upper(), start, end),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_daily_ohlc_max_dates(self, tickers: list[str]) -> dict[str, str | None]:
        """Latest stored bar date per ticker (None for tickers with no rows).

        Freshness source of truth for the ingest gate: reads what actually
        landed in the store, so a silent write failure surfaces too.
        """
        result: dict[str, str | None] = {t.upper(): None for t in tickers}
        if not result:
            return result
        placeholders = ",".join("?" for _ in result)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT ticker, MAX(date) AS max_date
                FROM daily_ohlc
                WHERE ticker IN ({placeholders})
                GROUP BY ticker
                """,
                tuple(result),
            ).fetchall()
        for r in rows:
            result[r["ticker"]] = r["max_date"]
        return result

    def _select(self, sql: str, params: tuple = ()) -> list[dict]:
        """Run a raw SELECT and return rows as dicts."""
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]


# ─────────────────────────────────────────────────────────────────────────────
# Sector / peer lookups (sourced from config/sector_map.json)
# ─────────────────────────────────────────────────────────────────────────────

_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config",
)
# Tracked seed (git) and the weekly job's output (untracked, gitignored,
# 2026-11-02).  Until then the Sunday job rewrote the tracked file, which
# left the VPS checkout dirty and blocked every ``git pull``.
_SECTOR_MAP_PATH = os.path.join(_CONFIG_DIR, "sector_map.json")
_SECTOR_MAP_RUNTIME_PATH = os.path.join(_CONFIG_DIR, "runtime", "sector_map.json")
_SECTOR_MAP_CACHE: dict | None = None
_SECTOR_MAP_MTIME: float | None = None
_SECTOR_MAP_SOURCE: str | None = None


def _sector_map_source() -> str:
    """The weekly job's runtime file when present, else the tracked seed."""
    if os.path.exists(_SECTOR_MAP_RUNTIME_PATH):
        return _SECTOR_MAP_RUNTIME_PATH
    return _SECTOR_MAP_PATH


def _load_sector_map() -> dict:
    """Load (and memoise) the sector map. Reloads when the file changes on disk."""
    global _SECTOR_MAP_CACHE, _SECTOR_MAP_MTIME, _SECTOR_MAP_SOURCE
    path = _sector_map_source()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        _SECTOR_MAP_CACHE = {}
        _SECTOR_MAP_MTIME = None
        _SECTOR_MAP_SOURCE = None
        return _SECTOR_MAP_CACHE
    if _SECTOR_MAP_CACHE is None or mtime != _SECTOR_MAP_MTIME or path != _SECTOR_MAP_SOURCE:
        try:
            with open(path) as fh:
                _SECTOR_MAP_CACHE = json.load(fh) or {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("could not read %s: %s", path, exc)
            _SECTOR_MAP_CACHE = {}
        _SECTOR_MAP_MTIME = mtime
        _SECTOR_MAP_SOURCE = path
    return _SECTOR_MAP_CACHE


def get_peers(ticker: str) -> list[str]:
    """Return the list of correlated peers for *ticker* (empty if none)."""
    entry = _load_sector_map().get(ticker.upper(), {})
    peers = entry.get("peers") or []
    return list(peers)


def get_sector(ticker: str) -> str | None:
    """Return the sector slug for *ticker*, or ``None`` if unknown."""
    entry = _load_sector_map().get(ticker.upper(), {})
    return entry.get("sector")

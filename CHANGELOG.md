# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### 2026-12-16 — main.py on the daemon pipeline (C8c-2a)

- **`main.py` combined mode** now runs `Coordinator.analyse_ticker_async` (the pipeline the daemon sessions use) with `session_type="manual"`: full analysis, no forward signal stored for the next session. Output and flags unchanged.
- **Removed**: the synchronous copy `Coordinator.run_combined` (~330 lines), `scheduler.daily_runner.run_batch_sync` and `daily_runner --benchmark`; unused import `get_strategy` in the coordinator.
- **Tests**: the cluster-gate and signal-attribution end-to-end tests drive the async pipeline (`tests/_async_harness.py`); new test that a manual run uses the gated RiskAgent levels and stores no forward signal.

### 2026-12-12 — Cleanup: code leftovers (C8c-1)

- **Railway removed from the code**: `_runner_id` no longer reads `RAILWAY_*`; `_is_execution_allowed` allows trading only with `EXECUTE_TRADES=true` (before, `RAILWAY_ENVIRONMENT` also allowed it); `storage.database._resolve_db_path` and `api.main._resolve_db_path` no longer prefer a writable `/data`; `mcp_server/server.py` defaults to `http://localhost:8001`.
- **Startup ghost cleanup removed**: `scripts/clean_ghost_trades.py` deleted, together with its call at daemon start and in `entrypoint.sh` (it deleted trades/positions at fixture prices on every start).
- **Dead reports removed**: `PortfolioManager.get_diversification_metrics / get_correlation_matrix / check_risk_limits / rebalance_if_needed / capacity_summary / _count_violations_today` and the `python -m execution.portfolio_manager` CLI that alone used them; `RiskAgent.calculate_portfolio_var` (VaR, only tests called it). Unused imports dropped.
- **Fixed**: `IBKRTrader.is_market_open` now asks the NYSE calendar (`data.market_calendar.is_us_rth`); before it returned True whenever connected. No production caller.
- **Not in this PR**: coordinator split and the Kelly fallback (see `docs/ROADMAP_NTS.md`, C8c-2).

### 2026-12-12 — Cleanup: old earnings collectors (C8b)

- **Verdict** of the Q2 earnings-source eval (due since 2026-11-20): `docs/Q2_EARNINGS_SOURCE_VERDICT_2026-12-12.md`. 24 realized events: yfinance lists dates best (24/24 within ±1 day) but 14.5 % of its rows carry an already-past date; Finnhub has EPS actuals fastest (20/24 same day) but missed 5 dates and was ~1 week off 4 times; yfinance EPS disagreed with Finnhub + Alpha Vantage in 5 of 6 cases. Alpha Vantage (budget) and FMP (HTTP 403) out. D9 (`finance_lab.db`) already collects Finnhub + Yahoo, so the eval ends.
- **Removed**: `scripts/earnings_source_eval.py`, `scripts/_yf_eval_fetch.py`, `scripts/capture_preann_estimates.py` (Q-013 Benzinga T-1 snapshot, timer disabled since 2026-11-25, last row 2026-07-28), their tests, `deployment/nts-earnings-eval-{cal,eps}.{service,timer}`, `deployment/systemd/nts-preann-estimates.{service,timer}`.
- **Kept**: the table `benzinga_estimate_preann_snapshot` (schema comment now says archive) and the databases `earnings_source_eval.db` / `earnings_source_probe.db` on the VPS as read-only archives.
- **No runtime change**: nothing the daemon, API, MCP or the D9 timers import was removed.

### 2026-12-11 — Cleanup: docs and dead files (C8a)

- **Removed (unused)**: `track.py` (manual CLI, replaced by `scheduler/daily_runner.py --now`; its tests in `tests/test_no_default_balance.py` dropped, the Telegram daily-summary rendering test kept), `scheduler/install_cron.sh`, `monitoring/price_monitor.py` + `tests/test_price_monitor_hours.py` (a second, older stop watcher with its own SELL path; only the Railway setup started it), the Railway / Render / PostgreSQL deployment set (`deployment/deploy_railway.sh`, `deploy.sh`, `railway_config.py`, `.env.railway.template`, `health_server.py`, `migrate_to_postgres.py`, `test_migration.py`, `test_docker.sh`, `test_docker_local.sh`, `run_tests.sh`, `.railwayignore`), the old setup scripts `deployment/hetzner_setup.sh`, `setup_env.sh`, `backup_db.sh` (superseded by `scripts/backup_db.py` + `nts-backup.timer`), `deployment/setup_ibgateway_hetzner.sh` (IBC 3.18 / `/opt/ibc`; the VPS runs IBC 3.23 in `/opt/ibc-3.23`), `docs/DEPLOYMENT_CHECKLIST.md`.
- **Moved**: `deployment/nts-mcp.service` → `deployment/systemd/`.
- **`docs/DEPLOYMENT.md`** rewritten for the VPS: paths, services, deploy rules, deploy / restart (incl. `nts-api` + `nts-mcp` after a `config/sessions.py` change) / rollback, read-only checks without the `sqlite3` CLI, `--now` vs `--execute`.
- **Docs fixed**: README (Railway badges and production section, scheduler examples now show `--execute`, project tree), SETUP_GUIDE / HOW_TO_USE / TROUBLESHOOTING / RUNBOOK (cron and Railway steps → systemd on the VPS), DEVELOPMENT tree, `notifications/README.md` (`--notify` does not exist), `deployment/systemd/README.md` (python instead of `sqlite3`, restart rule), `.env.docker` (no `ACCOUNT_BALANCE`), docker-compose header; DATA_PATHS / DATA_INTEGRITY / SHADOW_STRATEGY_BOOK carry a note that their session times are summer-2026 UTC. `--daemon` help text no longer says "UTC".
- **No runtime change**: nothing the daemon, API, MCP or timers import was removed. Remaining cleanup (code, earnings collectors, pre-VPS operator docs) is listed under C8 in `docs/ROADMAP_NTS.md`.

### 2026-12-10 — Stop and take-profit rest at IBKR (B5, PR 14)

- **Problem (audit)**: the only stop of an open position was the PositionManager loop — yfinance price every 60 s, market SELL below the stop. Daemon down, Gateway connection lost or feed stale meant no stop at all.
- **Now** (`BROKER_EXIT_ORDERS=true`, default off): per long position one `STP` SELL and one `LMT` SELL at IBKR, `GTC`, regular hours only, one OCA group (`ocaType=3`), `orderRef` `NTS-EXIT|<ticker>|SL|TP`. Decisions Lenni 2026-12-10: plain stop raised by NTS (keeps the "+2 % / lock in +1 %" trailing rule), take-profit at the broker too, RTH only, loop stays as safety net.
- **Loop as safety net (`monitoring/position_manager.py`)**: each cycle it records fills of these orders (`trade_history` SELL, once per execution via new table `exit_order_fills`; Telegram, `stop_loss_triggered at $L` event, trailing stop and `position_metadata` cleared — the A4a gap for exits at the broker), places missing orders, replaces them when size or take-profit no longer fit, raises the stop order when the trailing value moved, cancels orders without a position (after a fresh `reqPositions`). Orders are kept in shape without a yfinance price too. The loop sells at market itself only for positions whose orders IBKR rejected. Unreadable orders or positions → the cycle changes nothing. Fills are also collected for 15 min after the close.
- **Ownership (`execution/exit_orders.py`, `execution/ibkr_trader.py`)**: IBKR lets only the placing client change an order, so all exit orders belong to the PositionManager connection (clientId 10, now `sticky_client_id`: reconnects try 10 first). A market SELL from a session cancels the ticker's resting orders through the owner before it is placed and holds the ticker until it settled (10 min if stuck). Orders of another clientId are reported, left alone, and the monitor tries to get clientId 10 back.
- **Trader API**: `IBKRTrader.list_exit_orders / place_exit_orders / modify_exit_stop / cancel_exit_orders / record_exit_fills / global_cancel`; exit-order calls are serialised per connection.
- **Tool**: `scripts/exit_orders.py` lists resting orders with owner and position (read-only); `--cancel-all --yes` = IBKR global cancel.
- **Switch off**: `BROKER_EXIT_ORDERS=false` + restart → resting orders cancelled on the first RTH cycle, loop enforces stops as before.
- **Tests**: `tests/test_exit_orders.py` (57) against a scripted Gateway with per-client order ownership and OCA. Not tested against a real Gateway — first placement on the paper account is the deploy check. Doc: `docs/EXIT_ORDERS_2026-12-10.md`.

### 2026-12-09 — Finance-Lab data collection (D9, PR 12)

- **What**: `scripts/finance_lab_collect.py`, data for the Finance Lab only. Nothing in the signal / risk / execution path reads it; the script imports nothing from the trading path and writes only its own SQLite file `/home/trading/trading-data/finance_lab.db` (`FINANCE_LAB_DB`).
- **Universe** (decision Lenni 2026-12-09): `config/finance_lab_universe.csv`, frozen 2026-12-09: S&P 100 (101 incl. GOOG/GOOGL, Wikipedia table as of 2026-09-21) + NTS names outside it (16: VRT, the nine US PEAD names, the six EU PEAD names) = 117. Never updated automatically.
- **News archive (`--mode news`, `nts-lab-news.timer` every 15 min)**: Finnhub company-news per ticker (US only, header auth, ≤55 calls/min), Yahoo Finance RSS per ticker, Polygon `/v2/reference/news` (one global call, filtered to the universe; skipped without `POLYGON_API_KEY`). Sources run in parallel threads. NewsAPI is deliberately not used (its 100/day budget belongs to the trading path). `news_items` stores source, provider id, source publication time (`published_at`, NULL when absent, raw value in `published_raw`), our receive time (`received_at`), publisher, URL, headline, body (summary/description as delivered, free sources give no full text) and the raw JSON. Key `(source, source_item_id, content_hash)`: first sighting is kept, a later edit by the source becomes a new row. `news_tickers` links articles to tickers with first-seen time.
- **Earnings snapshots (`--mode earnings`, `nts-lab-earnings.timer` daily 11:30 UTC)**: Finnhub earnings calendar T−3 … T+60 in weekly chunks; one row per (snapshot day, source, ticker, report date) with time of day (bmo/amc/dmh/unknown), fiscal year/quarter, EPS and revenue consensus, actuals when present, raw JSON.
- **Append-only**: triggers reject UPDATE/DELETE on all four tables (`news_items`, `news_tickers`, `earnings_snapshots`, `run_log`). `run_log` records every run per source (calls, errors, rows seen/new, status).
- **Failure handling**: per-ticker errors are soft; exit 1 (→ `nts-alert@`) only when every active source fails or the DB cannot be opened.
- **Backup**: `scripts/backup_db.py` names and prunes backups after the source DB's stem (default unchanged: `news_trading_*`); new `nts-backup-lab.{service,timer}` (03:30 UTC, 7 days) backs up `finance_lab.db`.

### 2026-12-09 — Sessions on exchange time (B7)

- **Problem (audit B9)**: `config/sessions.py` stored every session in UTC, so each one moved by an exchange hour at every DST switch. US_OPEN 14:30 UTC was 10:30 New York in summer but 09:30 in winter (the opening auction); PEAD_OPEN 13:45 UTC was 09:45 vs. 08:45 (before the open); XETRA_OPEN 07:00 UTC was 09:00 Berlin in summer but 08:00 in winter. Shown by `tests/test_sessions_timezone.py` (14 of 37 cases fail on the old schedule).
- **Fix**: `hour`/`minute` are exchange-local. `session_tz(entry)` = explicit `tz`, else `MARKET_TZ` (US → America/New_York, XETRA → Europe/Berlin); `session_time_utc` converts, `session_fires_at` matches a UTC instant. Values = the summer times NTS ran on June–November 2026 (decision Lenni 2026-12-09): XETRA_PRE 08:45 / XETRA_OPEN 09:00 Berlin; PREMARKET_SCAN 09:00, US_PRE 09:15, PEAD_OPEN 09:45, US_OPEN 10:30, MIDDAY 14:00 New York. **EOD stays 22:45 UTC** (`tz="UTC"`), chained to the 22:30 UTC `nts-ohlc-ingest.timer`.
- **Consumers**: `DailyScheduler.next_run_time` / `current_session` / `_run_for_time` and the watchdog's `_due_sessions` no longer read `hour`/`minute` as UTC; `_WINDOW_START` removed (the window opens with the first session). API and MCP already used `next/last_session_run`. Watchdog fallback schedule mirrors the new one.
- **Effect in winter (from deploy until 08.03.2027)**: all US sessions except EOD fire one hour later in UTC (US_OPEN 15:30 UTC = 16:30 Berlin); XETRA sessions 07:45/08:00 UTC. In the March/October gap weeks each market follows its own clock.

### 2026-12-01 — No hardcoded account balance (fix/no-hardcoded-balance)

- **Incident 2026-10-12**: a failed IBKR balance query made `DailyScheduler._fetch_session_account_balance` fall back to `_configured_account_balance()`, which read a config key that never existed (`trading.balance`; the file had `account.balance`) and therefore always returned the literal 98,412 — eleven risk calculations were sized on it while the account stood near $270k. The EOD summary used the same literal as portfolio base every day.
- **Session balance (`scheduler/daily_runner.py`)**: broker error / zero NetLiquidation / no trader → newest `account_snapshots` row with `source='ibkr'` younger than 24 h (WARNING with its age). No such row → the method returns `None`, logs an ERROR and sends a Telegram alarm with session name and reason; the session runs with `run_batch(block_new_buys=…, account_balance=0)`.
- **No new BUYs without a balance**: `PortfolioManager.block_new_buys()` (gate 0a in `can_add_position`, violation type `balance_unavailable`) and an explicit RiskAgent skip for `account_balance <= 0` ("Account balance unavailable — position not sized"). PositionManager stops / TPs are untouched. Signal-driven SELLs are sized from the same balance and are therefore not executed in such a session either.
- **EOD summary**: portfolio = NetLiquidation of the newest IBKR snapshot, daily % against `prev_day_equity` (else NetLiquidation); a snapshot older than 24 h is labelled with its date; without a snapshot the line carries no percentage and says so.
- **`/api/state` (`api/main.py`)**: the account balance no longer falls back to a literal $10,000. Order: newest `account_snapshots` row with `source='ibkr'` (NetLiquidation) → newest `risk_calculations.account_balance > 0` → `null`. New keys `account_balance_source` / `account_balance_as_of`; without a balance `account_balance`, `deployment.pct`, `sectors[].pct` and the drawdown's `current` / `drawdown_pct` are `null`. The React dashboard (lenninnel/trading-dashboard-react, `components/portfolio/RiskLimits.tsx`) handles these `null`s since its merge "/api/state null tolerance" (2026-12-05): "—" instead of a percentage and a "no account balance" hint.
- **Removed**: `_configured_account_balance()`, `account.balance` in `config/watchlist.yaml` (no reader), the `account:` examples in `README.md` / `docs/USER_MANUAL.md`. `Database.get_latest_account_snapshot()` takes an optional `source`.

### 2026-09-23 — Portfolio view shows the truth (dev)

- **Root cause of the stale `get_portfolio` / `/api/portfolio`** (identical on 09-19 and 09-23): `IBKRTrader.get_portfolio()` overwrote `portfolio_positions.current_value` with shares × avg_price at every session start and PositionManager cycle (IBKR's position list has no price), wiping the PositionManager's live mark; outside RTH nothing re-marked. "Total value" was positions only, "cash" was NetLiq − cost basis, "Daily P&L" was today's realised SELL P&L.
- **Marks with provenance (`storage/database.py`)**: `portfolio_positions.mark_price / mark_source / marked_at` (additive). `sync_portfolio_position` (broker sync) keeps the mark and recomputes `current_value` from it; `mark_portfolio_position` (PositionManager, `yfinance_1m`), fills (`fill`) and the Alpaca sync (`alpaca`) set it.
- **Broker account snapshots**: new table `account_snapshots`; written at every session start (`kind` session/eod, `DailyScheduler._fetch_session_account_balance`) and by the PositionManager every ≤ 5 min in RTH (`pm`). `IBKRTrader.get_account` adds `prev_day_equity` (PreviousDayEquityWithLoanValue) and `gross_position_value`.
- **One view (`analytics/portfolio_view.py`)**: NAV = cash (broker TotalCashValue) + Σ shares × mark; daily P&L = NAV − previous close (broker previous-day equity, else last `eod` snapshot), `null` with a stated reason instead of an invented 0; realised-today kept separately; `broker_nav` / `nav_minus_broker` for reconciliation; `cash_as_of`, `marks_as_of`, per-position source/time. `/api/portfolio` and MCP `get_portfolio` (SQLite mode) both use it; legacy keys kept for the dashboard, `value` is now NAV. Tolerates pre-migration DBs.
- Doc: `docs/PORTFOLIO_VIEW_2026-09-23.md` (before/after against IBKR NetLiq). Deploy: restart `nts-trading`, `nts-api`, `nts-mcp`; migration is additive and automatic.

### 2026-09-23 — No US sessions on NYSE holidays / early closes (dev)

- **Calendar-bound schedule (`config/sessions.py`)**: every entry carries `market` (`US` / `XETRA`); `session_runs_on(entry, day)` says whether a session exists on a day — US sessions only on US trading days (`data/market_calendar.py`) and before that day's New York close (EOD is `after_close`), XETRA sessions on weekdays, deliberately not coupled to the US calendar. `next_session_run` / `last_session_run` / `us_calendar_note` built on it. Labor Day 2026-09-07 had fired all eight sessions (120 `signal_events` rows on a closed market).
- **Scheduler (`scheduler/daily_runner.py`)**: `next_run_time`, `_run_for_time`, `current_session` and a guard at the top of `_execute_run` use that rule. A skipped session claims no `session_runs` slot and writes nothing. Lookahead 8 → 14 days.
- **Early closes (`data/market_calendar.py`)**: `us_early_closes(year)` (Fri after Thanksgiving; Jul 3 / Dec 24 when Mon–Thu), `is_us_early_close`, `us_rth_close`, `us_rth_close_at`; `is_us_rth` ends at 13:00 on those days. Cross-checked against the published NYSE calendars 2020–2027. Only MIDDAY (18:00 UTC) falls behind an early close and is skipped; `PositionManager` / `PriceMonitor` market-hours checks end at the real close.
- **Watchdog (`scripts/watchdog.py`)**: expects only sessions that exist today (no "session missing" on a holiday); status block gains a `US calendar:` info line. Fallback schedule carries the market keys.
- **`/api/status` + MCP `get_status`**: `next_session` / `next_run_at` name the real next firing (date included) over weekends and holidays; `calendar_note` added. The MCP server's private schedule copy (EOD still 22:15) is removed in favour of `config.sessions`.
- Doc: `docs/HOLIDAY_SESSIONS_2026-09-23.md`. Deploy: restart `nts-trading`, `nts-api`, `nts-mcp` after pull; no schema change.

### 2026-09-23 — Data paths + honest logging (dev)

- **EOD after the ingest (`config/sessions.py`)**: EOD moves 22:15 → 22:45 UTC so it evaluates today's completed `daily_ohlc` bar (ingest timer 22:30, ~15 s) instead of yesterday's; the forward signals it hands to the next US_OPEN now rest on bar T. `_WINDOW_END` 23:00; watchdog fallback schedule updated. No unit-file change; DST-safe (close 20:00/21:00 UTC, same-day cutoff 22:00).
- **Bar-freshness gate (`scheduler/bar_freshness.py`, hook in `DailyScheduler._execute_run`)**: before a signal/execution session runs, every store ticker's `MAX(date)` must be the expected bar (T-1 intraday, T for EOD). Stale tickers are skipped, a fully stale store aborts the session; both log ERROR, alert via Telegram and write `session_runs.note` (additive column), which the watchdog reports (`ABORTED…` → session check fails). EOD waits up to `BAR_FRESHNESS_EOD_WAIT_S` for a late ingest. Fail-open on check crashes. Settings: `BAR_FRESHNESS_GATE_ENABLED`, `BAR_FRESHNESS_EOD_WAIT_S`, `BAR_FRESHNESS_POLL_S`.
- **Bar provenance on every signal row (`signal_events`)**: `indicator_bar_date`, `indicator_bar_close`, `indicator_bar_source`, `live_price`, `live_price_source` (additive, NULL on legacy rows). `TechnicalAgent` tags its daily frame with its source (`daily_ohlc` / `yfinance` / `eodhd` / `binance`) and exposes `bar_date`/`bar_close`/`bar_source` next to the indicators; the coordinator writes them on Combined and strategy rows. `price_at_signal` keeps its meaning (= indicator-bar close) and is now explained by the new columns.
- **Outcome tracker on the store (`analytics/outcome_tracker.py`)**: was NOT dead (20 EOD runs / 30 d, last fill 2026-09-22 22:20 UTC) but ran on a second price path (Alpaca bars, then yfinance). Now fills 3d/5d/10d from `daily_ohlc` only, same horizon semantics; new `outcome_status` / `outcome_note` / `outcome_source` / `outcome_updated_at`. Sentinel rows and tickers without store bars become `unevaluable` instead of silently pending (421 rows on prod); missing entry prices (scanner rows) are backfilled from the store's raw close. Always logs a summary; EOD crash is ERROR + Telegram. `scripts/update_outcomes.py` is a thin wrapper (yfinance fixups removed).
- **RiskAgent skips (`agents/risk_agent.py`)**: `event_risk_flag`, `days_to_earnings`, `regime` are now persisted on the skip path (3,089 prod rows had flag=none/NULL incl. all 20 real earnings skips); an unknown earnings date logs "earnings filter open". Thresholds unchanged.
- **Alpha Vantage key (`data/price_fallback.py`)**: reads `ALPHA_VANTAGE_KEY` or `ALPHA_VANTAGE_API_KEY`. Reported: the whole `PriceFallback` chain is not wired into the live path (`MarketData.fetch` = Alpaca trade → quote → degraded); left as is.
- Doc: `docs/DATA_PATHS_2026-09-23.md` (evidence, rules, VPS commands).

### 2026-09-08 — Re-entry lock after a stop-loss exit + holiday-aware stale guard (dev)

- **Re-entry lock (`execution/portfolio_manager.py`, gate 1b)**: the Q-016 1-session cool-down becomes a 5-session lock (`config/settings.py` `REENTRY_LOCK_SESSIONS`), counted in US trading sessions via `data/market_calendar.py` — the weekday-only counter it replaces treated Fri 2026-07-03 (holiday) as a session and let TRGP and VRT back in on the Monday (VRT −2 902 USD). Every rejected BUY is now also written to `signal_events` (`strategy='PortfolioManager'`, `signal='HOLD'`, `signal_path='REENTRY_LOCK'`, `bear_case` with the stop timestamp, sessions elapsed / remaining and the first eligible date, `session` and `price_at_signal` from the caller). All four entry paths in `orchestrator/coordinator.py` pass `session=`/`price=` into `can_add_position`; no path bypasses the gate. Trailing-stop exits arm the lock only with `REENTRY_LOCK_INCLUDE_TRAILING` (off). Duration derived from the audited gap distribution (62 % of after-stop re-entries within 4 sessions, sessions 5–6 empty), not from P&L — `docs/REENTRY_LOCK_2026-09-08.md`, `scripts/reentry_after_stop_audit.py` (read-only). The audit also shows the shadow book's −1.02 % selection effect is NOT carried by these re-entries (they are the better half of the filled signals in the shadow model).
- **Stale-feed guard (`monitoring/position_manager.py`)**: `_is_market_hours()` consults the NYSE holiday calendar, so a stale bar on Labor Day / Thanksgiving / Christmas is journal-only. Telegram cadence: one `STALE FEED` message at onset, one reminder every `_STALE_REALERT_MINUTES` (60) while stale, one `FEED RECOVERED` line on the first fresh bar (was: one message per 60 s poll — several hundred on 2026-09-07). Evaluability rule unchanged: no exit is evaluated on a stale price.
- **`monitoring/price_monitor.py`** (not a running service): same calendar for the US window, `US holiday` status, wake-up computed from the next trading-day open. XETRA window stays weekday-only (no EU calendar).
- **`data/market_calendar.py`**: `us_sessions_between`, `next_us_trading_day`, `is_us_rth`, `next_us_rth_open`.
- **Not changed, reported**: `scheduler/daily_runner.py` still fires all sessions on US holidays (US_PRE/EOD wrote 89 signal rows on 2026-09-07); `scripts/watchdog.py::_due_sessions`, `data/events_feed.py::_trading_days_between`, `api/main.py::_add_business_days` remain weekday-based — see doc §5.

### 2026-09-03 — Data integrity in the execution path (dev)

- **Fill reconciliation (`execution/ibkr_trader.py`)**: every execution that exists at the broker now exists in `trade_history` / `portfolio_positions`. A BUY that part-fills inside `ORDER_FILL_TIMEOUT` is cancelled for the remainder as before, but the filled shares are recorded (`fill_status='partial'`) after a `CANCEL_SETTLE_WAIT` so the quantity is the broker's final number. Broker-side cancels after a part-fill are recorded the same way. A stuck SELL (past `STOP_MAX_WAIT`) arms a `statusEvent` late-fill watcher that writes any later fill as `fill_status='late'`, with SL/TP/strategy carried over. `close_position` and `place_order` share the same write path. New `trade_history` columns: `fill_status`, `requested_shares`, `broker_order_id`. `PositionManager` treats a partial exit as still-open (alert `PARTIAL EXIT`, trailing stop kept, stuck cooldown so the in-flight remainder is not doubled).
- **News age (`data/news_feed.py`, `orchestrator/coordinator.py`, `analytics/signal_logger.py`)**: `NewsFeed.fetch_articles()` keeps NewsAPI `publishedAt`; Marketaux / EODHD / StockTwits / Reddit items carry `published_at` too (UTC ISO-8601, `NULL` when the provider gave none). The timestamp rides on every scored headline into `headline_scores.published_at`, and the signal rows get `news_newest_published_at`, `news_age_minutes`, `news_ts_missing` (`signal_events`, both the NewsCatalyst strategy row and the Combined row). New helper `utils/timeparse.py`. No strategy logic reads the new fields.
- **F2 gate visibility (`orchestrator/level_gate.py`)**: level adoption now logs at INFO. Diagnosis of the executed R:R spread (1.30–2.24 on 2026-09-01/02) is in `docs/DATA_INTEGRITY_2026-09-03.md`: not slippage — the gate rejects the forward SL (model_mismatch) but adopts the forward TP unchecked. Gate logic deliberately unchanged in this deploy.

### Planned
- Live broker integration (Alpaca / IBKR paper API)
- MacroAgent for economic indicator analysis (CPI, Fed rate decisions)
- ML signal scoring (train on historical signal → outcome pairs)
- REST API for external signal consumption
- Mobile app dashboard

---

## [0.7.0] — 2026-02-20 — Production Ready (Pending Deployment)

### Added

#### Error Recovery System
- **`utils/api_recovery.py`**: `CircuitBreaker` (3-state FSM: CLOSED → OPEN → HALF_OPEN; 5-failure threshold, 5-minute reset) and `APIRecovery` class with per-service retry configs (NewsAPI: 3 retries / 60s backoff; Anthropic: 2 retries / 30s; yfinance: 5 retries / 5s)
  - HTTP-status-aware retry: 429 → full backoff, 401 → immediate `UnauthorizedError`, 502/503 → short wait
- **`utils/network_recovery.py`**: `NetworkMonitor` (probes httpbin.org + google.com; 60s throttle; `is_degraded()` mode skips NewsAPI) and `ResponseCache` (thread-safe TTL dict, `get()` returns `(value, hit)` tuple, module-level singleton)
- **`utils/state_recovery.py`**: `CheckpointManager` (atomic JSON writes via temp-file rename, auto-save every N ops, schema-version + age validation, `get_pending()` for crash resume)
- **`recovery_log` table** in database: records service, event_type, ticker, attempt, error_msg, recovery_action, duration_ms, success for every degradation event
- **`--resilience-test` flag** on `daily_runner.py`: 6 automated tests (circuit breaker FSM, NewsAPI cache fallback, Anthropic rule-based fallback, yfinance cache/skip, network degraded mode, checkpoint save/load/resume)

#### 4-Level API Fallback Chains
- **`data/news_aggregator.py`**: 4-level news chain — NewsAPI → Yahoo/Nasdaq RSS → Google News RSS → 24h `ResponseCache`. Always returns a list (never raises). CLI: `python3 -m data.news_aggregator --test-fallbacks`
  - RSS parser: stdlib `xml.etree.ElementTree` (no feedparser dependency), with regex fallback for malformed XML; supports RSS 2.0 and Atom
  - `NewsResult` dataclass: `headlines`, `source`, `level`, `ticker`, `degraded`, `count`
- **`data/price_fallback.py`**: 4-level price chain — yfinance → Alpha Vantage (GLOBAL_QUOTE) → Yahoo Finance chart JSON API → cached last price
  - `FreshDataRequired` exception when `require_fresh=True` and all live sources fail
  - `PriceResult` dataclass: `ticker`, `price`, `source`, `level`, `is_fresh`, `is_estimated`, `currency`, `name`, `market_cap`, `change_pct`, `degraded`
- **`data/sentiment_lexicon.json`**: 81 bullish + 87 bearish terms with per-term weights (1.0–2.0), 18 amplifiers, 19 negators, 14 compound-bullish + 16 compound-bearish phrases
- **`data/fallback_coordinator.py`**: central fallback registry; tracks active level per service; alerts after >24h on any non-primary level; `daily_health_check()` probes primary sources; `reset()` for testing
- **`ALPHA_VANTAGE_KEY`** added to `config/settings.py` and `config/watchlist.yaml` `fallbacks:` block

#### Production Safety Features
- **Health Monitor** (`scheduler/health_monitor.py`): disk space, memory %, scheduler age, circuit breaker states; embedded JSON `/health` endpoint on configurable port
- **Kill Switch**: persistent halt flag in DB; `--kill-switch on/off/status` CLI; survives process restarts
- **Email Alerts**: SMTP failure notifications with traceback; `email:` block in `watchlist.yaml`
- **`health_monitor:` and `monitoring:` sections** in `config/watchlist.yaml`

#### Testing Infrastructure
- **202 unit tests** across 4 test files: `test_coordinator.py`, `test_risk_agent.py`, `test_technical_agent.py`, `test_recovery.py` (51 tests), `test_fallbacks.py` (45 tests)
- **GitHub Actions CI/CD** (`.github/workflows/test.yml`): schema validation, unit tests, integration tests, resilience test on every push
- **Docker integration test** (`tests/docker_test.sh`): isolated clean-DB test environment
- **Load test** (`tests/load_test.py`): 10 concurrent requests, 30s soak

#### Operations Documentation
- **`docs/TROUBLESHOOTING.md`**: 7 issue categories (system not trading, API errors, DB locked, OOM, Telegram, scheduler, stale prices), copy-paste diagnostic commands, escalation guide
- **`docs/RUNBOOK.md`**: daily (5–10 min), weekly (20–30 min), monthly (60–90 min) task checklists; 3 emergency procedures (system down, bad trades, data corruption)
- **`docs/COST_MONITORING.md`**: Railway.app tier breakdown, per-headline Anthropic costs (Haiku ~$0.00036, Sonnet ~$0.00135), free-tier optimisation tips, monthly SQL cost report script
- **`docs/DEPLOYMENT_CHECKLIST.md`**: 8 sections (code quality, env vars, DB, health checks, tests, monitoring, kill switch, backups), every check has expected output, formal sign-off table
- **`docs/SESSION_SUMMARY_2026-02-18.md`**: full session retrospective with architecture snapshot, statistics, performance metrics, known limitations, and next-phase roadmap

### Changed
- `orchestrator/coordinator.py`: `NewsAggregator` is now the default news source (replaces bare `NewsFeed`); backward-compatible — `NewsFeed` still accepted via constructor injection
- `data/market_data.py`: delegates to `PriceFallback` internally; `fetch()` now returns `source` and `degraded` keys in addition to the original five
- `agents/sentiment_agent.py`: lexicon loaded from `data/sentiment_lexicon.json` at module import (falls back to hardcoded set if file missing); confidence scores added: 0.85 (Claude), 0.55 (rule-based); all results carry `degraded` flag

### Fixed
- Scheduler crash-recovery: `CheckpointManager` resumes from last completed ticker after an unexpected exit
- yfinance circuit breaker shared state between test suites: `APIRecovery.reset_circuit()` called in `setUp()` of price-related tests

---

## [0.6.0] — 2026-02-18

### Added
- **ScreenerAgent** (`agents/screener_agent.py`): Multi-market momentum screener covering DAX 40, MDAX (~50), SDAX (~70), TecDAX (30), S&P 500, NASDAQ 100, EURO STOXX 50, FTSE 100, and CAC 40
  - Composite "hotness" score (0–10 scale): volume spike (30%), price change (30%), RSI extreme (20%), liquidity (10%), market priority (10%)
  - Market-type-specific filters: blue chips require 2× volume and 3% price move; mid/small-caps require 1.5× volume and 4% move
  - Focus-market quota: German stocks guaranteed ≥ 10 slots when `focus_market=DE`
  - In-process price cache (5-minute TTL) and constituent-list cache (24-hour TTL)
  - CLI: `python3 -m agents.screener_agent --markets US DE EU --focus DE --top 40`
- **Screener page** in dashboard (`dashboard/app.py`): Run Screener tab with live results, Saved Runs tab with historical data; includes hotness bar chart, country donut, RSI histogram, volume/price scatter, CSV export
- **`screener_results` table** in database: stores all screener runs with ticker, market, country, hotness, price, price_change, volume_ratio, volume, rsi, avg_volume
- **`UNIQUE INDEX`** on `screener_results (run_at, ticker)` with `INSERT OR IGNORE` upsert semantics
- **`_migrate_schema()`** method in `Database`: idempotently adds new columns to existing databases
- **`screener:` section** in `config/watchlist.yaml`: configures markets, focus market, top_candidates, german_indices, and optional threshold overrides
- Comprehensive documentation in `docs/` folder: USER_MANUAL.md, ARCHITECTURE.md, SETUP_GUIDE.md, OPERATIONS.md, DEVELOPMENT.md
- GitHub templates: `.github/ISSUE_TEMPLATE.md`, `.github/PULL_REQUEST_TEMPLATE.md`
- `CHANGELOG.md` (this file)

### Changed
- `DPW.DE` → `DHL.DE` in DAX 40 ticker list (Deutsche Post renamed to DHL Group in 2023)
- `MAN.DE` replaced with `GXI.DE` in MDAX list (MAN SE taken private in 2022)
- yfinance ERROR logs suppressed at `CRITICAL` level to silence delisted-ticker noise
- Batch downloads in ScreenerAgent now include per-chunk progress logging and 100ms rate-limit pause between chunks
- Added retry logic (`_download_with_retry`, max 2 retries with exponential backoff) to batch downloads
- SQLite connection timeout increased to 5 seconds; `check_same_thread=False` for concurrent Streamlit + CLI access
- Updated `README.md` with full feature list, architecture diagram, ASCII pipeline diagram, signal reference tables, and contributing guidelines

### Fixed
- `screener_results` table missing `price` and `volume` columns (required by candidate dicts)
- `log_screener_results()` did not persist `price` or `volume` fields

---

## [0.5.0] — 2026-02-17

### Added
- **Telegram notifications** (`notifications/telegram_bot.py`): Real-time alerts for trade signals, executed trades, and daily summaries
  - `TelegramNotifier.from_config()` factory method reads from `watchlist.yaml` + env vars
  - Optional inline dashboard URL button in messages
  - Non-blocking: all exceptions swallowed to never interrupt the trading pipeline
- `telegram:` section in `config/watchlist.yaml`
- `--notify` flag to `scheduler/daily_runner.py` and `main.py`
- `notifications/README.md` with full BotFather setup walkthrough

---

## [0.4.0] — 2026-02-16

### Added
- **RiskAgent** (`agents/risk_agent.py`): Half-Kelly Criterion position sizing
  - Position constraints: Kelly fraction, 10% portfolio cap, 2% max risk budget (tightest wins)
  - Stop-loss: 2% (STRONG signals), 1% (WEAK signals)
  - Take-profit: 2:1 reward-to-risk ratio
  - Safety gates: skip below 30% confidence, skip HOLD/CONFLICTING signals
  - Logs to `risk_calculations` table
- **`risk_calculations` table** in database
- Risk section in dashboard Agents page

---

## [0.3.0] — 2026-02-15

### Added
- **TechnicalAgent** (`agents/technical_agent.py`): Deterministic signal from RSI-14, MACD (12/26/9), SMA-20/50, Bollinger Bands (20, 2σ)
  - Signal rules: RSI < 30 / > 70, MACD crossovers, price vs. Bollinger Bands
  - Logs to `technical_signals` table
- **Signal fusion** in `Coordinator.combine_signals()`: merges sentiment + technical into STRONG BUY / STRONG SELL / WEAK BUY / WEAK SELL / CONFLICTING / HOLD
- **`combined_signals` table** in database
- **`Coordinator.run_combined()`**: full multi-agent pipeline wiring all four agents
- `--agent {sentiment,technical}` flag to `main.py` for single-agent mode
- `--execute` flag to `main.py` for paper-trade logging
- **Technical signals** and **Combined signals** pages in dashboard

### Changed
- Python 3.9 compatibility: removed walrus operator, replaced `str | None` with `Optional[str]`, added `from __future__ import annotations`
- Fixed Jinja2 prompt template escaping (braces in agent prompts)

---

## [0.2.0] — 2026-02-14

### Added
- **BacktestEngine** (`backtest/engine.py`): Day-by-day historical simulation
  - Metrics: total return, buy-and-hold return, Sharpe ratio, max drawdown, win rate, avg win/loss
  - Sentiment modes: `random`, `bullish`, `bearish`, `neutral`
  - Plotly visualisation: equity curve, drawdown chart, monthly returns heatmap
  - Logs to `backtest_results` table
- **PaperTrader** (`execution/paper_trader.py`): Simulated order execution
  - Tracks `portfolio` (open positions) and `trade_history` tables
  - Calculates realised P&L on SELL orders
- **Daily scheduler** (`scheduler/daily_runner.py`): Batch processor for multiple tickers
  - Daemon mode (fires at `schedule.time`) and immediate mode (`--now`)
  - Email failure alerts via SMTP
  - Cron installation helper (`scheduler/install_cron.sh`)
  - Logs to `scheduler_logs` table
- **Streamlit dashboard** (`dashboard/app.py`): Interactive 7-page UI
  - Overview, Signals, Portfolio, History, Agents, Backtesting, Screener pages
  - Plotly charts, filterable tables, CSV downloads
  - 60-second auto-refresh
- `config/watchlist.yaml`: Externalised scheduler and screener configuration
- `watchlist:`, `account:`, `execution:`, `schedule:`, `email:` config sections

---

## [0.1.0] — 2026-02-12 (Initial Release)

### Added
- **SentimentAgent** (`agents/sentiment_agent.py`): Claude-powered headline classifier
  - Classifies each headline as bullish (+1), neutral (0), or bearish (−1)
  - Returns structured JSON with sentiment, score, and one-sentence reason
  - Model: `claude-sonnet-4-6`
- **BaseAgent** (`agents/base_agent.py`): Abstract base class with `name` and `run()` interface
- **NewsFeed** (`data/news_feed.py`): NewsAPI adapter; fetches up to 10 English headlines per ticker
- **MarketData** (`data/market_data.py`): yfinance adapter for current price and fundamentals
- **Coordinator** (`orchestrator/coordinator.py`): Sentiment pipeline wiring
  - `run()`: fetch → score × N → aggregate → signal → log
  - Signal thresholds: BUY ≥ +0.30, SELL ≤ −0.30, HOLD otherwise
- **Database** (`storage/database.py`): SQLite persistence
  - Tables: `runs`, `headline_scores`
  - `CREATE TABLE IF NOT EXISTS` (idempotent schema init)
- **`config/settings.py`**: Centralised constants; loads from `.env` via `python-dotenv`
- **`main.py`**: CLI entry point: `python main.py TICKER`
- `requirements.txt` with initial dependency list
- Basic `README.md`

---

[Unreleased]: https://github.com/lenninnel/news-trading-system/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/lenninnel/news-trading-system/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/lenninnel/news-trading-system/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/lenninnel/news-trading-system/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/lenninnel/news-trading-system/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/lenninnel/news-trading-system/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/lenninnel/news-trading-system/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/lenninnel/news-trading-system/releases/tag/v0.1.0

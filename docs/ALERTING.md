# Telegram Alerting — what reports, what deliberately doesn't, how the watchdog behaves

Goal: the system runs unattended; you look only when Telegram beeps.
Two layers:

1. **In-process alerts** (daemon, PositionManager, ingest script) report
   *events*. They all go through `notifications/telegram_bot.py`.
2. **The watchdog** (`scripts/watchdog.py`, systemd user timer) reports the
   *absence* of expected events and the failure of the units themselves.
   It does not depend on the daemon and cannot fail silently (see below).

## 1. Formatting contract — why there are no more Markdown 400s

`TelegramNotifier._send` is the single choke point. Every message goes out as
Telegram **HTML**:

* Legacy Markdown-styled text (all 13 direct `_send` callers in
  `scheduler/daily_runner.py`, the reviewer text, EOD summary) is converted by
  `legacy_markdown_to_html`: `*bold*` → `<b>`, `` `code` `` → `<code>`, only
  for non-empty spans closed on the same line. Everything else — underscores,
  stray `*`/backticks, `<`, `>`, `&` inside interpolated error strings — is
  escaped and shown verbatim. The converter only emits balanced, non-nested
  tags, so Telegram's parser accepts it for **any** input.
* The typed methods (`send_message`, `send_error`, `send_price_alert`,
  `send_trade_executed`, `send_signal`, `send_daily_summary`) build HTML and
  escape their dynamic fields.
* Messages over 4096 characters are sent plain and truncated.
* The plain-text retry stays as a net; if it ever fires, the
  `Telegram API error` warning in the journal is the signal.

`TelegramNotifier.from_env()` builds the notifier from `TELEGRAM_BOT_TOKEN` /
`TELEGRAM_CHAT_ID` regardless of `telegram.enabled` in `watchlist.yaml` (which
ships `false`). The kill switch, the drawdown CLI and the health monitor now
use it — before, they called a non-existent `send_message` on a notifier that
`from_config` never returned, i.e. the kill-switch alert was dead.

## 2. Event matrix

| Class | Reports? | Where | Notes |
|---|---|---|---|
| Daemon started | yes | daemon | "🟢 News Trading Daemon started" |
| Daemon dead / unit failed | **yes** | watchdog (`daemon`) + `nts-alert@` drop-in | watchdog: within 15 min, reminder every 6 h, recovery line. nts-alert@: when systemd gives up restarting |
| Daemon restart loop | **yes** | watchdog (`restarts` event) | NRestarts delta since last check, reported every time |
| nts-api / nts-mcp / nts-dashboard restart loop | **yes** | watchdog (`restarts:<unit>` event) + `nts-alert@` drop-in | same NRestarts delta and wording as the daemon (`EVENT nts-api restart: nts-api.service auto-restarted N× since the last check …`). Restarts only — whether these units are *active* is not checked. nts-alert@ fires only if a unit actually reaches `failed` |
| Scheduled session missing | **yes** | watchdog (`session:<date>:<NAME>`) | session time + 20 min grace without a `session_runs` row, for sessions that exist on today's calendar (`config/sessions.py`: US sessions only on US trading days and before the NY close, XETRA on weekdays — `docs/HOLIDAY_SESSIONS_2026-09-23.md`); per-day keys expire silently at midnight. EOD is at 22:45 UTC (due 23:05) since 2026-09-23 |
| Session refused to run on a stale daily bar | **yes** | daemon (🛑/⚠️ "stale daily bars") + watchdog (same `session:` key, `session_runs.note` starts with `ABORTED`) | bar-freshness gate, `scheduler/bar_freshness.py`; partial skips are ok with detail |
| Session started / completed | yes | daemon | not for MIDDAY (monitor) |
| Session crashed | yes | daemon | "🚨 Scheduler error in …" |
| Scheduler loop crashed | yes | daemon | restarts in 60 s |
| Duplicate session skipped | yes | daemon | not for XETRA sessions |
| OHLC ingest failed (gate, fetch, key) | yes | `scripts/ingest_ohlc.py` (own alert) + `nts-alert@` (journal tail) | two messages on a real failure day: script's summary + unit failure with journal |
| OHLC ingest **did not run / no new data** | **yes** | watchdog (`ohlc`) | `MAX(date)` in `daily_ohlc` must be the last US trading day once it is ≥ 23:00 UTC; uses `data/market_calendar.py` (Labor Day etc.) |
| Ingest / backup timer disabled | **yes** | watchdog (`timer:*`) | |
| Backup missing (> 26 h) | **yes** | watchdog (`backup`) + `nts-alert@` on unit failure | |
| IB Gateway unreachable | **yes** | watchdog (`gateway`) | TCP to `IBKR_HOST:IBKR_PORT`, after 2 consecutive misses. An outage that *starts* inside the nightly maintenance window (00:00–06:15 UTC) is muted, not alerted — see §3a |
| IBKR connection lost in the daemon | **yes** | PositionManager | market hours only: after 3 consecutive failed reconnect cycles, once per outage, plus "✅ restored" |
| IBKR reconnect failed before a session | **yes** | daemon | "🚨 IBKR reconnect failed before US_OPEN" |
| PositionManager failed to start | yes | daemon | |
| Entry order rejected / cancelled / timed out | **yes** | daemon run summary | "🚨 Orders NOT filled (n)" with the broker reason; pre-broker skips (non-US, unsupported) stay quiet |
| Exit (stop/TP) order rejected by broker | **yes** | PositionManager | once per ticker until a SELL fills |
| Exit order stuck (PreSubmitted > 5 min) | yes | PositionManager | |
| Exit orders placed at IBKR (B5) | yes | PositionManager | "🛡 Exit orders at IBKR: <ticker> n sh — stop $x, take-profit $y" once per placement (new position, changed size); raising the stop is silent — `docs/EXIT_ORDERS_2026-12-10.md` |
| Exit orders rejected by IBKR | **yes** | PositionManager | "🚨 EXIT ORDERS REJECTED" once per ticker; the 60 s loop guards the position, new attempt every 10 min |
| Exit orders belong to another clientId | **yes** | PositionManager | "⚠️ EXIT ORDERS OF ANOTHER CLIENT" once per ticker; they keep working but cannot be trailed. Monitor tries to reconnect as clientId 10 |
| Exit orders without a position | **yes** | PositionManager | "🧹 Exit orders removed" after cancelling; "🚨 ORPHAN EXIT ORDERS" when they belong to another clientId and cannot be cancelled (`scripts/exit_orders.py --cancel-all --yes`) |
| Raised stop not visible at IBKR | yes | PositionManager | "⚠️ STOP NOT RAISED" after 3 cycles, once; the old stop keeps working |
| Open orders unreadable | yes | PositionManager | after 3 cycles, plus "✅ readable again" |
| `BROKER_EXIT_ORDERS` switched off with orders resting | yes | PositionManager | "🧹 BROKER_EXIT_ORDERS is off: n resting exit order(s) cancelled", once after the restart |
| Stop-loss / take-profit / trailing hit | yes | PositionManager | with B5 on: "… — IBKR order filled n sh @ $p" when the resting order executed |
| Stale price feed during RTH | yes | PositionManager | every stale poll (unchanged, by decision) |
| Kill switch activated / resumed | **yes** (fixed) | `emergency_stop.py` | was dead: `send_message` missing + yaml `enabled: false` |
| Kill switch still active | yes | watchdog status block | info line, daily |
| Drawdown halt triggered | yes | daemon | one-shot; watchdog status block shows "HALTED" daily |
| Drawdown unlock (CLI) | **yes** (fixed) | `execution/drawdown_halt.py` | |
| Disk < 1 GB on DB volume | **yes** | watchdog (`disk`) | |
| DB missing / unreadable | **yes** | watchdog (`db`) | dependent checks are skipped, not faked |
| NTS record differs from IBKR (positions, today's fills) | **yes** | daemon, EOD (`execution/broker_reconciliation.py`) | "⚠️ Broker reconciliation <date>: n mismatch(es)" with one plain line per difference; rows in `reconciliation_events`. Nothing is corrected. Execution mismatches are marked *(unconfirmed)* until the master client id is confirmed — `docs/BROKER_RECONCILIATION_2026-12-05.md` |
| Reconciliation could not run | **yes** | daemon, EOD | "🚨 Broker reconciliation could not run" + ERROR in the log; the EOD session and its summary are not affected |
| Reconciliation stale (> 2 US trading days) / newest run failed | ⚠ | watchdog status block (`reconciliation`) | info line with warning, never an alert |
| Watchdog itself broken | **yes** | `nts-alert@` via `OnFailure` + daily status block | exit 2 when a due message could not be delivered; exit 1 on a traceback |
| Ghost cleanup at startup | yes | daemon | |
| Weekly sector correlation | yes | daemon | |
| Pre-market scanner result | yes | daemon | |

### Deliberately NOT reported

* MIDDAY session start/summary (existing design: the monitor session is too noisy). A MIDDAY crash still reports via "Scheduler error", and a missed MIDDAY via the watchdog.
* XETRA duplicate-run skips (deploy overlap noise).
* A single failed IBKR reconnect cycle, a single Gateway port miss, a
  single missing session before its grace.
* The Gateway's nightly maintenance gap 00:00–06:00 UTC (§3a): shown in
  the status block as ⏸ if it happens to be open at heartbeat time,
  never a 🚨.
* Exit orders that *time out* (not rejected): the PositionManager retries
  next cycle; only broker-side cancellation is alerted.
* Watchdog runs where nothing changed: no message at all. Silence between
  the daily status blocks means "nothing is wrong".
* Weekend session expectations, and the Sunday weekly job.
* US sessions on a NYSE holiday and MIDDAY on an early-close day (13:00 ET):
  the daemon does not fire them and the watchdog does not expect them; the
  daily status block carries a `US calendar:` line saying so.
* Health-monitor daemon (`monitoring/health_monitor.py --daemon`) is not
  deployed; the watchdog covers disk/DB. Its `--notify` path is fixed anyway.

## 3. Watchdog behaviour

Runs every 15 minutes (`nts-watchdog.timer`). Each run:

1. Evaluates all checks (stdlib only: `systemctl --user show`, TCP connect,
   SQLite read-only, file mtimes, `shutil.disk_usage`).
2. Diffs against `watchdog_state.json` (next to the DB):
   * check flips to failing → **NEW** line;
   * still failing and last alert ≥ 6 h ago → **STILL** line;
   * failing → ok → **OK … recovered after N h** line;
   * events (auto-restarts of nts-trading, nts-api, nts-mcp, nts-dashboard) → **EVENT** line every time.
3. Once per day at/after 06:00 UTC adds the **🫀 status block** (every check
   with ✓/✗, kill switch, drawdown halt, open positions).
4. Sends everything as **one plain-text message** (no parse mode → no 400).

What you see in the failure case, e.g. daemon dead at 10:42 UTC:

```
🚨 NTS watchdog — claw — 2026-09-01 10:45 UTC
NEW  daemon: nts-trading.service ActiveState=failed SubState=failed Result=exit-code exit=1 NRestarts=5
```
then, if unattended, a `STILL daemon (since 2026-09-01 10:45): …` line at
16:45, 22:45, …, and `✅ … OK   daemon recovered after 6.3 h` once fixed. If
systemd's own restart limit was hit, `nts-alert@` additionally posts
`❌ nts-trading.service FAILED on claw …` with the last 15 journal lines.

### 3a. IB Gateway maintenance window (2026-09-07)

Data, not assumption. Watchdog journal + state on `claw`, five nights
2026-09-03 → 09-07 (every night since the watchdog went live): the port
probe flips to unreachable at the 00:00:26 run (23:45 was fine) and is
back at the 06:00:26/41 run (05:45 still down) — `🚨 NEW … unreachable
for 2 consecutive checks` at 00:00 and `✅ OK … recovered after 6.0 h`
at 06:00, five times. Cause on the host: the Gateway logs off at 00:00
UTC (its own auto-logoff; the IBC ini on `claw` sets no restart time),
and the root-side `ibc-restart.timer` (`OnCalendar=*-*-* 06:00:00 UTC`,
`systemctl restart ibgateway.service`) brings it back —
`ExecMainStartTimestamp=06:00:01`, port listening within ~40 s. Six
hours of no Gateway is the plan, and it sits entirely outside US RTH.

Behaviour (`check_gateway`):

* Unreachable **inside** the window and not already failing → the check
  is `muted`: no NEW, no STILL, no OK line; the state file never marks
  it failing. If the 06:00 status block catches it still down, the line
  reads `⏸ IB Gateway: … unreachable for N consecutive checks (since
  2026-09-07 00:00 UTC) — inside the nightly Gateway maintenance window
  00:00–06:15 UTC, alert suppressed; …` and the summary says
  `… 1 muted (planned maintenance).`
* Still unreachable at the first run **after** the window (06:15) →
  `🚨 NEW IB Gateway: … unreachable for 26 consecutive checks (since
  2026-09-07 00:00 UTC) — did not come back after the maintenance window
  00:00–06:15 UTC — …`, then STILL every 6 h and OK on recovery with the
  true duration.
* Outage that **started before** the window (e.g. 22:00) → alerted at
  22:30 as before, stays failing through the window (no bogus recovery
  or second alert), STILL reminders continue, `OK … recovered after
  7.8 h` when the 06:00 restart brings it back.
* Outage **outside** the window → unchanged: 2 misses → 🚨 within 30 min,
  STILL every 6 h, ✅ recovery. The first-miss time is now part of the
  line.

Window: `NTS_WATCHDOG_GATEWAY_MAINT_UTC=HH:MM-HH:MM` (default
`00:00-06:15`, may wrap midnight, empty/`off` disables; a malformed
value fails the unit loudly via `nts-alert@`). The 15-min tail past
06:00 covers the restart itself. If the root-side timer ever moves,
move the window with it.

**How you know the watchdog itself is alive:** the 🫀 status block arrives
every morning at 06:00 UTC (08:00 Berlin summer). If it does not, one of
these is broken — watchdog script, its timer, `.env` credentials, Telegram,
or the host — and that absence is the one thing this design cannot page
you for. Check `systemctl --user list-timers` and
`journalctl --user -u nts-watchdog`. A delivery failure exits 2, which
triggers `nts-alert@` (a second, independent send attempt), and the state
file is rolled back so the next run retries the same alert.

Tunables (env, all optional): `NTS_WATCHDOG_DB` (default `DB_PATH` →
`/home/trading/trading-data/news_trading.db`), `NTS_WATCHDOG_STATE`,
`NTS_WATCHDOG_SESSION_GRACE_MIN=20`, `NTS_WATCHDOG_REALERT_HOURS=6`,
`NTS_WATCHDOG_HEARTBEAT_UTC_HOUR=6`, `NTS_WATCHDOG_BACKUP_MAX_AGE_H=26`,
`NTS_WATCHDOG_DISK_MIN_GB=1`, `NTS_WATCHDOG_GATEWAY_MAINT_UTC=00:00-06:15`,
`NTS_BACKUP_DST_DIR`, `IBKR_HOST`, `IBKR_PORT`, `ENABLE_PRE_SESSIONS`
(XETRA_PRE expectation follows the daemon's flag).

## 4. Install on the VPS (as `trading`, after `git pull` of the merged main)

```bash
cd ~/news-trading-system

# units + drop-in
cp deployment/systemd/nts-alert@.service deployment/systemd/nts-watchdog.service deployment/systemd/nts-watchdog.timer ~/.config/systemd/user/
cp deployment/systemd/nts-ohlc-ingest.service deployment/systemd/nts-backup.service deployment/systemd/nts-preann-estimates.service ~/.config/systemd/user/
mkdir -p ~/.config/systemd/user/nts-trading.service.d
cp deployment/systemd/nts-trading.service.d/10-alerting.conf ~/.config/systemd/user/nts-trading.service.d/
for u in nts-api nts-mcp nts-dashboard; do   # same OnFailure drop-in (dashboard: + SuccessExitStatus=143)
  mkdir -p ~/.config/systemd/user/$u.service.d
  cp deployment/systemd/$u.service.d/10-alerting.conf ~/.config/systemd/user/$u.service.d/
done
systemctl --user daemon-reload

# daemon picks up the Telegram / PositionManager changes
systemctl --user restart nts-trading

# watchdog
systemctl --user enable --now nts-watchdog.timer

# verify — preview (sends nothing), then a real status block (one message)
set -a; . ./.env; set +a
/usr/bin/python3 scripts/watchdog.py --dry-run --heartbeat
systemctl --user start nts-watchdog.service && journalctl --user -u nts-watchdog -n 20 --no-pager

# verify the OnFailure chain end-to-end (one "❌ selftest FAILED" message)
systemctl --user start nts-alert@selftest.service
systemctl --user list-timers --no-pager | grep nts-
```

Expected after install: "🟢 News Trading Daemon started" from the restart,
one 🫀 status block from the manual `--heartbeat` run (all ✓ except possibly
`session …` lines for sessions earlier today, which expire at midnight),
and the ❌ selftest message. The first automatic 🫀 arrives the next morning
at 06:00 UTC.

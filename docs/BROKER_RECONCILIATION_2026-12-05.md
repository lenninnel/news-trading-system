# Daily NTS ↔ IBKR reconciliation (A2, 2026-12-05)

**Why.** The audit found 8 BUY fills (June–August 2026) that never reached
`trade_history`; they were noticed months later. NTS now compares its own
record with the broker once a day and says so the same evening.

## What runs, when

At the end of the **EOD session** (22:45 UTC), after the EOD summary and the
outcome tracker (`scheduler/daily_runner.py` → `execution/broker_reconciliation.py`):

1. **Short IBKR connection, clientId 30** (`RECON_IBKR_CLIENT_ID`), like the
   manual balance query (20). It is disconnected right after. The
   PositionManager (10) is not involved.
2. **Import** `reqExecutions` (today's fills) → `broker_executions`,
   `source='ibkr_api'`. An `exec_id` already stored is ignored. IBKR
   corrections (same execId, higher last segment) replace the original in
   the comparison.
3. **Compare**
   | kind | IBKR | NTS | finds |
   |---|---|---|---|
   | `position_portfolio` | `reqPositions` net shares | `portfolio_positions.shares` | ghost rows, failed syncs (the table is synced from IBKR every session / PM cycle, so this is rarely different) |
   | `position_history` | `reqPositions` net shares | BUY − SELL over **all** `trade_history` rows | a missing BUY/SELL row (the audit case). Only for tickers held at IBKR or in NTS, or traded today — long-closed tickers with the known old gaps (CACI −82, TXRH −100, UFPI −949) stay quiet |
   | `execution` | today's `broker_executions`, sum per ticker/side | today's `trade_history`, sum per ticker/side | fill without a row, row without a fill, different share counts (partial and late fills add up) |

   "Today" is the US/Eastern calendar date for both sides (timestamps are
   stored in UTC).
4. **Report.** Every difference becomes a `reconciliation_events` row. One
   Telegram message lists them in plain words. Each run is a
   `reconciliation_runs` row (`ok` / `mismatch` / `failed` / `skipped`).
   **Nothing is corrected automatically.**

**Fail-open.** A failing reconciliation (Gateway unreachable, DB error) is an
ERROR in the log, a `failed` run and a "🚨 Broker reconciliation could not
run" Telegram. It never touches the session or the summary. Outside IBKR
mode (`TRADING_MODE=paper_local`, tests) it is `skipped`.

**Watchdog.** The status block shows `reconciliation: last run <date>, <n>
mismatch(es)`. It warns (⚠, no alert) when the last successful run is more
than 2 US trading days behind or the newest run failed.

## Master API client ID: why, and the install step

`reqExecutions` returns the fills of **other** API clients (sessions = 1,
PositionManager = 10) only to the Gateway's *Master API client ID*. Any
other client sees only its own fills, and the `execution` check would then
alarm on every NTS fill. Until the master setup is confirmed, execution
mismatches are stored with `confirmed=0` and the Telegram line is marked
*(unconfirmed)*. Position checks are account-wide and always confirmed.
The same marking applies when the connect fell back to 31/32 because 30
was busy.

On the VPS (root; IBC 3.23 is started by `/usr/local/bin/start-ibgateway.sh`
with `--ibc-ini=/opt/ibc-3.23/config.ini`. `/opt/ibc/config.ini` is **not** used):

```bash
sudo sed -i 's/^OverrideTwsMasterClientID=$/OverrideTwsMasterClientID=30/' /opt/ibc-3.23/config.ini
grep -n '^OverrideTwsMasterClientID' /opt/ibc-3.23/config.ini     # → OverrideTwsMasterClientID=30
```

IBC applies it shortly after the Gateway starts. Either wait for the nightly
`ibc-restart.timer` (06:00 UTC), or restart `ibgateway.service` outside US
market hours. The daemon and the PositionManager reconnect on their own.

Then, on a trading day **after** at least one NTS fill, as `trading`:

```bash
cd ~/news-trading-system && set -a && . ./.env && set +a
.venv/bin/python scripts/check_recon_master_client.py
```

`CONFIRMED` (exit 0) → put `RECON_MASTER_CLIENT_CONFIRMED=true` into `.env`
and restart `nts-trading`. The script places no orders and writes no data.
It also prints `orderId` / `permId` / `execId` per fill. Comparing them with
a Flex import of the same day shows whether Flex `IBOrderID` equals the API
`permId` (it is stored as `perm_id` on import).

## Back-fill from a Flex statement

```bash
.venv/bin/python scripts/import_flex_executions.py /path/to/flex.csv           # dry-run (default)
.venv/bin/python scripts/import_flex_executions.py /path/to/flex.csv --apply
```

This reads the multi-section Flex CSV (header row repeated per section; the
trades section is the one with `IBExecID`). It takes stock executions only,
`LevelOfDetail=EXECUTION` only, and converts `DateTime` from US/Eastern to UTC.
It writes `source='flex_import'`, and a known `exec_id` is ignored. Local check
against the 2026-01-01…11-30 statement: 532 executions parsed, no warnings.
Do not commit real statements; tests use `tests/fixtures/flex_executions_synthetic.csv`.

## Configuration

| env | default | meaning |
|---|---|---|
| `RECON_IBKR_CLIENT_ID` | 30 | clientId of the reconciliation connection (= Gateway master id) |
| `RECON_MASTER_CLIENT_CONFIRMED` | false | set after the self-test said CONFIRMED |

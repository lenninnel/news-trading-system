# Deployment Guide

NTS runs on one Hetzner VPS (`ssh trading-vps`, user `trading`) as systemd
**user** units next to IB Gateway (IBC 3.23, `/opt/ibc-3.23`). There is no
cloud deployment any more: the Railway / Render / PostgreSQL setup this file
used to describe was removed in C8a (2026-12-11).

| Path on the VPS | What |
|---|---|
| `~/news-trading-system` | repo checkout (branch `main`), `.venv`, `.env` |
| `~/trading-data/news_trading.db` | live SQLite DB (`DB_PATH` in `.env`) |
| `~/trading-data/finance_lab.db` | D9 data collection (`FINANCE_LAB_DB`) |
| `~/.config/systemd/user/` | unit files; repo copies in `deployment/systemd/` |

## Services

| Unit | Purpose |
|---|---|
| `nts-trading` | scheduler daemon: sessions from `config/sessions.py`, PositionManager (exit orders at IBKR, `docs/EXIT_ORDERS_2026-12-10.md`), EOD reconciliation |
| `nts-api` | FastAPI on 8001 (dashboard backend) |
| `nts-mcp` | MCP server on 8003 (`mcp_server.nts_mcp`) |
| `nts-dashboard` | dashboard |
| timers | watchdog, OHLC ingest, backups, Finance-Lab collection, pre-announcement estimates — `deployment/systemd/README.md` |

## Deploy rules

- PRs go directly against `main`; every PR updates `docs/ROADMAP_NTS.md`.
- One topic per deploy, outside the US session (before 15:30 Berlin or after
  the close; EOD runs 22:45 UTC).
- Note the rollback commit first, check the effect after.

## Deploy a change

```bash
ssh trading-vps
cd ~/news-trading-system
git rev-parse --short HEAD            # rollback point — write it down
git pull --ff-only origin main
git rev-parse --short HEAD            # the merged commit
```

New Python dependencies:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -r requirements-alpaca.txt   # see the file header
```

Restart what the change touches:

```bash
systemctl --user restart nts-trading                 # daemon code, .env, sessions
systemctl --user restart nts-api nts-mcp             # API / MCP code, and ALSO after a
                                                     # change of config/sessions.py:
                                                     # both read it only at start
systemctl --user is-active nts-trading nts-api nts-mcp
journalctl --user -u nts-trading --since "5 min ago" --no-pager | tail -40
```

Changed unit files: copy them from `deployment/systemd/` to
`~/.config/systemd/user/` and run `systemctl --user daemon-reload`
(`deployment/systemd/README.md`).

## Rollback

```bash
cd ~/news-trading-system
git checkout <rollback commit>        # detached HEAD on the old commit
systemctl --user restart nts-trading  # (+ nts-api nts-mcp if they were restarted)
# later, back to the branch:
git checkout main && git pull --ff-only origin main
```

Schema changes are additive (`CREATE TABLE IF NOT EXISTS`, `ADD COLUMN`), so
older code runs on a newer DB.

## Checks

```bash
# read-only DB query — the sqlite3 CLI is not installed on the VPS
python3 -c "import sqlite3; c=sqlite3.connect('file:/home/trading/trading-data/news_trading.db?mode=ro', uri=True); print(c.execute('SELECT session, run_date, started_at FROM session_runs ORDER BY started_at DESC LIMIT 5').fetchall())"

# exit orders resting at IBKR (read-only)
set -a && . ./.env && set +a && .venv/bin/python scripts/exit_orders.py
```

The watchdog's daily 06:00 UTC Telegram block shows the running commit,
the daemon's start time and the last reconciliation.

## Manual runs

```bash
set -a && . ./.env && set +a
.venv/bin/python scheduler/daily_runner.py --now --watchlist AAPL            # analysis only
.venv/bin/python scheduler/daily_runner.py --now --watchlist AAPL --execute  # sends orders
```

`--now` is analysis-only unless `--execute` is given. Without `--balance` the
balance comes from IBKR (clientId 20), else from the newest IBKR snapshot
younger than 24 h, else the run aborts.

## Local development

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-test.txt
pip install --no-deps -r requirements-alpaca.txt
python -m pytest -q
```

`docker compose up` still builds the image CI builds; it is not how
production runs.

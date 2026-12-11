# NTS systemd unit definitions (user scope)

These are copies of the unit files that live in
`~/.config/systemd/user/` on the VPS. The repo is the source of
truth for the definitions; the VPS copies must be updated when
these change.

## Deploy a new or updated unit

```bash
# nts-backup
ssh trading-vps 'cp /home/trading/news-trading-system/deployment/systemd/nts-backup.service ~/.config/systemd/user/'
ssh trading-vps 'cp /home/trading/news-trading-system/deployment/systemd/nts-backup.timer ~/.config/systemd/user/'
ssh trading-vps 'systemctl --user daemon-reload && systemctl --user enable --now nts-backup.timer'

# nts-ohlc-ingest
ssh trading-vps 'cp /home/trading/news-trading-system/deployment/systemd/nts-ohlc-ingest.service ~/.config/systemd/user/'
ssh trading-vps 'cp /home/trading/news-trading-system/deployment/systemd/nts-ohlc-ingest.timer ~/.config/systemd/user/'
ssh trading-vps 'systemctl --user daemon-reload && systemctl --user enable --now nts-ohlc-ingest.timer'

# nts-preann-estimates (Q-013 — recorded-only Benzinga T-1 estimate snapshot)
ssh trading-vps 'cp /home/trading/news-trading-system/deployment/systemd/nts-preann-estimates.service ~/.config/systemd/user/'
ssh trading-vps 'cp /home/trading/news-trading-system/deployment/systemd/nts-preann-estimates.timer ~/.config/systemd/user/'
ssh trading-vps 'systemctl --user daemon-reload && systemctl --user enable --now nts-preann-estimates.timer'

# D9 Finance Lab: news archive (15 min), earnings snapshot (11:30 UTC), lab DB backup (03:30 UTC)
ssh trading-vps 'cd ~/news-trading-system && cp deployment/systemd/nts-lab-news.{service,timer} deployment/systemd/nts-lab-earnings.{service,timer} deployment/systemd/nts-backup-lab.{service,timer} ~/.config/systemd/user/'
ssh trading-vps 'systemctl --user daemon-reload && systemctl --user enable --now nts-lab-news.timer nts-lab-earnings.timer nts-backup-lab.timer'
ssh trading-vps 'systemctl --user start nts-lab-earnings.service nts-lab-news.service'   # first run by hand
# read-only check; the sqlite3 CLI is not installed on the VPS
ssh trading-vps "python3 -c \"import sqlite3; c=sqlite3.connect('file:/home/trading/trading-data/finance_lab.db?mode=ro', uri=True); [print(r) for r in c.execute('SELECT mode, source, status, calls, call_errors, rows_new, finished_at FROM run_log ORDER BY id DESC LIMIT 6')]\""

# nts-alert@ (OnFailure → Telegram, user scope) + nts-watchdog (absence alerting)
ssh trading-vps 'cd ~/news-trading-system && cp deployment/systemd/nts-alert@.service deployment/systemd/nts-watchdog.service deployment/systemd/nts-watchdog.timer ~/.config/systemd/user/'
ssh trading-vps 'cd ~/news-trading-system && mkdir -p ~/.config/systemd/user/nts-trading.service.d && cp deployment/systemd/nts-trading.service.d/10-alerting.conf ~/.config/systemd/user/nts-trading.service.d/'
ssh trading-vps 'systemctl --user daemon-reload && systemctl --user enable --now nts-watchdog.timer'
# re-copy the oneshot units above afterwards — they now carry OnFailure=nts-alert@%n.service

# OnFailure drop-ins for the long-running services (same as nts-trading;
# nts-dashboard's also sets SuccessExitStatus=143 — see the file)
ssh trading-vps 'cd ~/news-trading-system && for u in nts-api nts-mcp nts-dashboard; do mkdir -p ~/.config/systemd/user/$u.service.d && cp deployment/systemd/$u.service.d/10-alerting.conf ~/.config/systemd/user/$u.service.d/; done'
ssh trading-vps 'systemctl --user daemon-reload'   # no restart needed; the restart check under "Verify" confirms SuccessExitStatus
```

See `docs/ALERTING.md` for what alerts, what deliberately does not, and how
the watchdog behaves.

## Verify

```bash
ssh trading-vps 'systemctl --user list-timers --no-pager | grep -E "nts-backup|nts-ohlc-ingest|nts-preann-estimates|nts-watchdog"'
ssh trading-vps 'cd ~/news-trading-system && set -a && . ./.env && set +a && /usr/bin/python3 scripts/watchdog.py --dry-run --heartbeat'   # preview, sends nothing
ssh trading-vps 'systemctl --user start nts-alert@selftest.service'   # end-to-end OnFailure chain → one "❌ selftest FAILED" message

# OnFailure drop-ins wired? Each line must name nts-alert@<unit>.service.service
ssh trading-vps 'for u in nts-trading nts-api nts-mcp nts-dashboard; do systemctl --user show $u -p Id -p OnFailure; done'
ssh trading-vps 'systemctl --user show nts-dashboard -p SuccessExitStatus'   # → SuccessExitStatus=143
# Self-test per unit (sends one "❌ nts-api.service FAILED" message with nts-api's real
# status + journal tail; nts-api itself is not touched). Same for nts-mcp / nts-dashboard.
ssh trading-vps 'systemctl --user start nts-alert@nts-api.service.service'
# nts-dashboard: a restart must NOT page any more (before: exit 143 → "failed")
ssh trading-vps 'systemctl --user restart nts-dashboard && sleep 5 && systemctl --user show nts-dashboard -p Result -p ActiveState'   # → Result=success, active
ssh trading-vps 'systemctl --user status nts-backup.service --no-pager'
ssh trading-vps 'systemctl --user status nts-ohlc-ingest.service --no-pager'
ssh trading-vps 'journalctl --user -u nts-backup -n 30 --no-pager'
ssh trading-vps 'journalctl --user -u nts-ohlc-ingest -n 30 --no-pager'
```

## Existing services (already deployed)

- nts-api.service
- nts-trading.service
- nts-mcp.service
- nts-dashboard.service
- nts-backup.timer (daily 00:30 UTC)
- nts-ohlc-ingest.timer (daily 22:30 UTC — Alpaca (default since 2026-09-08; Polygon = rollback)
  daily-bar incremental ingest into `daily_ohlc`, ~15 s.
  22:30 UTC is after the US close in both DST and winter, and the ingest window includes
  *today* past 22:00 UTC, so after a run on trading day T the store's MAX(date) must be T.
  The daemon's EOD session runs at 22:45 UTC (since 2026-09-23, `config/sessions.py`) so it
  evaluates bar T; its bar-freshness gate waits up to 10 min for a late ingest and aborts
  with a Telegram alert + `session_runs.note` otherwise (`docs/DATA_PATHS_2026-09-23.md`).
  A freshness gate enforces that per ticker against the US trading calendar
  (`data/market_calendar.py`); a stale store exits 1 and sends a Telegram alert via the
  app credentials — a silent "ok" on zero new rows is not possible.)
- nts-watchdog.timer (every 15 min — `scripts/watchdog.py`, stdlib-only, /usr/bin/python3. Checks
  daemon active + auto-restarts (auto-restarts also for nts-api, nts-mcp, nts-dashboard), every session that exists on today's calendar (`config/sessions.py`:
  no US sessions on NYSE holidays, no MIDDAY on early-close days) claimed its `session_runs` slot, `daily_ohlc`
  holds the last completed US trading day, ingest/backup timers active, backup < 26 h, IB Gateway port,
  disk, DB readable. One message per run, re-alert every 6 h, recovery message, daily 06:00 UTC status
  block as its own liveness signal. Its failure routes through nts-alert@.)
- nts-alert@.service (template; `OnFailure=nts-alert@%n.service` on every unit above and, via the
  drop-ins `<unit>.service.d/10-alerting.conf`, on nts-trading, nts-api, nts-mcp and nts-dashboard.
  Posts unit result + journal tail.)
- crontab (user `trading`, not a unit): `0 23 * * * … scripts/update_outcomes.py --backfill --quiet`
  — the outcome tracker's safety net after EOD (same tracker, `daily_ohlc` only, idempotent).
- nts-preann-estimates.timer (daily 11:00 UTC — Q-013 recorded-only Benzinga T-1 pre-announcement estimate snapshot into `benzinga_estimate_preann_snapshot`; standalone, off the trading path)

Of the four long-running services only `nts-mcp.service` is captured
here (moved from `deployment/` in C8a, 2026-12-11); for nts-trading,
nts-api and nts-dashboard only the alerting drop-ins are. Capturing those
three unit files is a follow-up.

Restart after a deploy: `nts-trading` for daemon code or `.env`;
`nts-api` and `nts-mcp` for their own code **and after any change of
`config/sessions.py`** — both load the session plan only at start, so
their "next session" stays on the old plan otherwise (B7 deploy,
2026-12-09). Full deploy steps: `docs/DEPLOYMENT.md`.

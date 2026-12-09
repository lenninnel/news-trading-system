"""
Tests for scripts/watchdog.py — absence alerting, dedupe, recovery, heartbeat.

All probes (systemd, TCP, disk, clock, hostname) are injected; the DB is
a temp SQLite file; the sender is a recording stub. No network, no systemd.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from scripts import watchdog as wd  # noqa: E402


# ── helpers ─────────────────────────────────────────────────────────────────

TUE_1030 = datetime(2026, 9, 1, 10, 30, tzinfo=timezone.utc)   # Tue, after XETRA sessions


def _make_db(path: Path, *, sessions=(), max_ohlc="2026-08-31", halted=0, positions=2):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE session_runs(session TEXT NOT NULL, run_date TEXT NOT NULL,
            started_at TEXT NOT NULL, runner_id TEXT, PRIMARY KEY(session, run_date));
        CREATE TABLE daily_ohlc(ticker TEXT, date TEXT);
        CREATE TABLE portfolio_peak(id INTEGER PRIMARY KEY, peak_value REAL,
            halted INTEGER NOT NULL DEFAULT 0, halted_at TEXT, halted_drawdown_pct REAL);
        CREATE TABLE portfolio_positions(ticker TEXT, shares REAL);
        """
    )
    for name, run_date in sessions:
        conn.execute("INSERT INTO session_runs VALUES (?,?,?,?)",
                     (name, run_date, f"{run_date}T07:00:05+00:00", "r1"))
    if max_ohlc:
        for t in ("AAPL", "MSFT"):
            conn.execute("INSERT INTO daily_ohlc VALUES (?,?)", (t, max_ohlc))
    conn.execute("INSERT INTO portfolio_peak(peak_value, halted, halted_at, halted_drawdown_pct) "
                 "VALUES (100000, ?, ?, ?)", (halted, "2026-08-20T15:00:00" if halted else None,
                                             0.12 if halted else None))
    for i in range(positions):
        conn.execute("INSERT INTO portfolio_positions VALUES (?, 10)", (f"T{i}",))
    conn.commit()
    conn.close()


class FakeSystemd:
    def __init__(self):
        self.units = {
            "nts-trading.service": {
                "LoadState": "loaded", "ActiveState": "active", "SubState": "running",
                "Result": "success", "NRestarts": "0",
                "ActiveEnterTimestamp": "Mon 2026-08-31 14:02:11 UTC", "ExecMainStatus": "0",
            },
            "nts-ohlc-ingest.timer": {"LoadState": "loaded", "ActiveState": "active"},
            "nts-backup.timer": {"LoadState": "loaded", "ActiveState": "active"},
        }
        self.raise_for: set[str] = set()

    def __call__(self, unit):
        if unit in self.raise_for:
            raise RuntimeError("systemctl unavailable")
        return dict(self.units[unit])


class Harness:
    """One watchdog environment: temp DB, temp state, fake probes, recording sender."""

    def __init__(self, tmp_path: Path, *, now=TUE_1030, **db_kwargs):
        self.now = now
        self.systemd = FakeSystemd()
        self.tcp_ok = True
        self.free_gb = 40.0
        self.sent: list[str] = []
        self.send_ok = True
        self.db = tmp_path / "t.db"
        _make_db(self.db, **db_kwargs)
        self.backup_dir = tmp_path / "backups"
        self.backup_dir.mkdir()
        self.touch_backup(age_h=5)
        self.cfg = wd.Config(
            db_path=self.db, state_path=tmp_path / "state.json", repo_dir=tmp_path,
            backup_dir=self.backup_dir, realert_hours=6, heartbeat_utc_hour=6,
        )
        self.probes = wd.Probes(
            now=lambda: self.now,
            systemctl_show=self.systemd,
            tcp_open=lambda h, p: self.tcp_ok,
            disk_free_gb=lambda p: self.free_gb,
            hostname=lambda: "claw",
        )

    def touch_backup(self, *, age_h: float):
        f = self.backup_dir / f"news_trading_{int(age_h)}.db"
        f.write_bytes(b"x")
        ts = (self.now - timedelta(hours=age_h)).timestamp()
        os.utime(f, (ts, ts))

    def sender(self, token, chat_id, text):
        self.sent.append(text)
        return (True, "HTTP 200") if self.send_ok else (False, "HTTP 502")

    def run(self, *args) -> int:
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("TELEGRAM_BOT_TOKEN", "t")
            mp.setenv("TELEGRAM_CHAT_ID", "c")
            return wd.main(list(args), probes=self.probes, cfg=self.cfg, sender=self.sender)

    def state(self) -> dict:
        return json.loads(self.cfg.state_path.read_text())

    def advance(self, **kw):
        self.now = self.now + timedelta(**kw)


# ── all green ───────────────────────────────────────────────────────────────

class TestQuiet:
    def test_healthy_system_after_heartbeat_sends_nothing(self, tmp_path):
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        # first run of the day → heartbeat only
        assert h.run() == 0
        assert len(h.sent) == 1
        assert h.sent[0].startswith("🫀 NTS watchdog status — claw")
        assert "All checks passing." in h.sent[0]
        assert "🚨" not in h.sent[0]
        # second run same day → silence
        h.advance(minutes=15)
        assert h.run() == 0
        assert len(h.sent) == 1
        assert h.state()["failing"] == {}
        assert h.state()["last_heartbeat_date"] == "2026-09-01"

    def test_heartbeat_not_before_configured_hour(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 5, 45, tzinfo=timezone.utc))
        assert h.run() == 0
        assert h.sent == []
        h.now = datetime(2026, 9, 1, 6, 0, tzinfo=timezone.utc)
        assert h.run() == 0
        assert len(h.sent) == 1 and "🫀" in h.sent[0]

    def test_forced_heartbeat_lists_info_lines(self, tmp_path):
        h = Harness(tmp_path, halted=1, positions=3)
        (tmp_path / "emergency_stop.flag").write_text(
            json.dumps({"action": "stop_trading", "activated_at": "2026-08-30T10:00:00+00:00"}))
        h.now = datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc)
        assert h.run("--heartbeat") == 0
        text = h.sent[0]
        assert "· kill switch: ACTIVE — stop_trading since 2026-08-30" in text
        assert "· drawdown halt: HALTED since 2026-08-20" in text
        assert "· open positions: 3" in text
        assert "✓ daemon: nts-trading.service up" in text
        assert "✓ IB Gateway: 127.0.0.1:4002 accepts connections" in text


# ── daemon ──────────────────────────────────────────────────────────────────

class TestDaemon:
    def test_inactive_daemon_alerts_once_then_reminds_after_realert(self, tmp_path):
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        h.run()  # heartbeat
        h.systemd.units["nts-trading.service"].update(
            ActiveState="failed", SubState="failed", Result="exit-code", ExecMainStatus="1")
        h.advance(minutes=15)
        assert h.run() == 0
        assert len(h.sent) == 2
        assert "🚨 NTS watchdog — claw" in h.sent[1]
        assert "NEW  daemon: nts-trading.service ActiveState=failed" in h.sent[1]
        # still failing 15 min later → no repeat
        h.advance(minutes=15)
        h.run()
        assert len(h.sent) == 2
        # ... but after the re-alert interval → reminder
        h.advance(hours=6)
        h.run()
        assert len(h.sent) == 3
        assert "STILL daemon (since 2026-09-01 10:45)" in h.sent[2]

    def test_recovery_message_once(self, tmp_path):
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        h.run()
        h.systemd.units["nts-trading.service"]["ActiveState"] = "inactive"
        h.advance(minutes=15); h.run()
        h.systemd.units["nts-trading.service"]["ActiveState"] = "active"
        h.advance(minutes=30); h.run()
        assert h.sent[-1].startswith("✅ NTS watchdog — claw")
        assert "OK   daemon recovered after 0.5 h" in h.sent[-1]
        h.advance(minutes=15); h.run()
        assert len(h.sent) == 3
        assert h.state()["failing"] == {}

    def test_auto_restart_is_reported_as_event_every_time(self, tmp_path):
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        h.run()
        assert h.state()["nrestarts"] == 0
        h.systemd.units["nts-trading.service"]["NRestarts"] = "2"
        h.advance(minutes=15); h.run()
        assert "EVENT daemon restart: nts-trading.service auto-restarted 2× since the last check" in h.sent[-1]
        h.advance(minutes=15); h.run()
        assert len(h.sent) == 2          # no restart since → nothing
        h.systemd.units["nts-trading.service"]["NRestarts"] = "3"
        h.advance(minutes=15); h.run()
        assert "auto-restarted 1×" in h.sent[-1]

    def test_systemctl_failure_is_loud_not_silent(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        h.systemd.raise_for = {"nts-trading.service"}
        assert h.run() == 0
        assert "NEW  daemon: cannot query systemd for nts-trading.service" in h.sent[0]

    def test_missing_unit_fails(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        h.systemd.units["nts-trading.service"]["LoadState"] = "not-found"
        h.run()
        assert "LoadState=not-found" in h.sent[0]


class TestServiceRestarts:
    """nts-api / nts-mcp / nts-dashboard: same NRestarts event as the daemon."""

    UNITS = ("nts-api.service", "nts-mcp.service", "nts-dashboard.service")

    def _h(self, tmp_path):
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        for u in self.UNITS:
            h.systemd.units[u] = {"LoadState": "loaded", "ActiveState": "active", "NRestarts": "0"}
        return h

    def test_first_run_records_counts_without_event(self, tmp_path):
        h = self._h(tmp_path)
        h.run()
        st = h.state()
        assert all(st[f"nrestarts:{u}"] == 0 for u in self.UNITS)
        assert st["nrestarts"] == 0                      # daemon key unchanged
        assert not any("EVENT" in m for m in h.sent)

    def test_api_auto_restart_is_reported_every_time(self, tmp_path):
        h = self._h(tmp_path)
        h.run()
        h.systemd.units["nts-api.service"]["NRestarts"] = "2"
        h.advance(minutes=15); h.run()
        assert ("EVENT nts-api restart: nts-api.service auto-restarted 2× since the last check "
                "(NRestarts=2); currently active") in h.sent[-1]
        n = len(h.sent)
        h.advance(minutes=15); h.run()
        assert len(h.sent) == n                          # no restart since → nothing
        h.systemd.units["nts-api.service"]["NRestarts"] = "3"
        h.systemd.units["nts-api.service"]["ActiveState"] = "activating"
        h.advance(minutes=15); h.run()
        assert "nts-api.service auto-restarted 1× since the last check (NRestarts=3); currently activating" in h.sent[-1]

    def test_mcp_and_dashboard_each_get_their_own_line(self, tmp_path):
        h = self._h(tmp_path)
        h.run()
        h.systemd.units["nts-mcp.service"]["NRestarts"] = "1"
        h.systemd.units["nts-dashboard.service"]["NRestarts"] = "4"
        h.advance(minutes=15); h.run()
        msg = h.sent[-1]
        assert "EVENT nts-mcp restart: nts-mcp.service auto-restarted 1×" in msg
        assert "EVENT nts-dashboard restart: nts-dashboard.service auto-restarted 4×" in msg
        assert "nts-api" not in msg and "daemon restart" not in msg

    def test_counter_reset_only_records(self, tmp_path):
        """A manual start resets NRestarts — not an event, new baseline."""
        h = self._h(tmp_path)
        h.systemd.units["nts-api.service"]["NRestarts"] = "5"
        h.run()
        h.systemd.units["nts-api.service"]["NRestarts"] = "0"
        h.advance(minutes=15); h.run()
        assert h.state()["nrestarts:nts-api.service"] == 0
        assert not any("EVENT" in m for m in h.sent)

    def test_unqueryable_or_missing_unit_is_skipped_not_alerted(self, tmp_path):
        h = self._h(tmp_path)
        h.run()
        h.systemd.raise_for.add("nts-mcp.service")
        h.systemd.units["nts-dashboard.service"]["LoadState"] = "not-found"
        h.systemd.units["nts-api.service"]["NRestarts"] = "1"
        h.advance(minutes=15); h.run()
        msg = h.sent[-1]
        assert "nts-api.service auto-restarted 1×" in msg
        assert "nts-mcp" not in msg and "nts-dashboard" not in msg
        assert h.state()["nrestarts:nts-mcp.service"] == 0   # kept, not reset
        assert h.state()["failing"] == {}

    def test_restart_events_are_never_state_failures(self, tmp_path):
        h = self._h(tmp_path)
        h.run()
        h.systemd.units["nts-dashboard.service"]["NRestarts"] = "1"
        h.advance(minutes=15); h.run()
        assert h.state()["failing"] == {}


# ── sessions ────────────────────────────────────────────────────────────────

class TestSessions:
    def test_missing_session_after_grace(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 7, 25, tzinfo=timezone.utc),
                    sessions=[("XETRA_PRE", "2026-09-01")])
        h.run()
        text = h.sent[0]
        assert "NEW  session XETRA_OPEN: no session_runs row by 07:25 UTC (scheduled 07:00 UTC + 20 min grace)" in text
        assert "session XETRA_PRE: ran" in text
        assert "session:2026-09-01:XETRA_OPEN" in h.state()["failing"]

    def test_not_due_before_grace(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 7, 10, tzinfo=timezone.utc),
                    sessions=[("XETRA_PRE", "2026-09-01")])
        h.run()
        assert "XETRA_OPEN" not in h.sent[0]

    def test_late_session_recovers(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 7, 25, tzinfo=timezone.utc),
                    sessions=[("XETRA_PRE", "2026-09-01")])
        h.run()
        conn = sqlite3.connect(h.db)
        conn.execute("INSERT INTO session_runs VALUES ('XETRA_OPEN','2026-09-01','2026-09-01T07:31:00','r1')")
        conn.commit(); conn.close()
        h.advance(minutes=15); h.run()
        assert "OK   session XETRA_OPEN recovered" in h.sent[-1]

    def test_per_day_keys_expire_silently_at_midnight(self, tmp_path):
        # 23:15: every session incl. EOD (22:45 + 20 min grace) is due
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 23, 15, tzinfo=timezone.utc), sessions=[])
        h.run()  # heartbeat + 8 missing sessions
        assert sum(1 for k in h.state()["failing"] if k.startswith("session:")) == 8
        h.now = datetime(2026, 9, 2, 0, 5, tzinfo=timezone.utc)
        h.run()
        assert not any(k.startswith("session:") for k in h.state()["failing"])
        assert "recovered" not in h.sent[-1]     # expiry is not a recovery
        assert len(h.sent) == 1                  # nothing sent at 00:05

    def test_no_session_expectations_on_weekend(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc), sessions=[])
        h.run()
        assert "session " not in h.sent[0]
        assert not any(k.startswith("session:") for k in h.state()["failing"])

    def test_pre_session_skipped_when_disabled(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 7, 25, tzinfo=timezone.utc),
                    sessions=[("XETRA_OPEN", "2026-09-01")])
        h.cfg.pre_sessions_enabled = False
        h.run()
        assert "XETRA_PRE" not in h.sent[0]
        assert "0 failing" not in h.sent[0] or "All checks passing." in h.sent[0]

    def test_missing_table_is_reported(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 7, 25, tzinfo=timezone.utc))
        conn = sqlite3.connect(h.db); conn.execute("DROP TABLE session_runs"); conn.commit(); conn.close()
        h.run()
        assert "session_runs unreadable" in h.sent[0]


# ── OHLC ingest ─────────────────────────────────────────────────────────────

class TestOhlc:
    @pytest.mark.parametrize("now, expected", [
        (datetime(2026, 9, 1, 23, 30, tzinfo=timezone.utc), date(2026, 9, 1)),   # after ingest same day
        (datetime(2026, 9, 1, 22, 45, tzinfo=timezone.utc), date(2026, 8, 31)),  # ingest running
        (datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc), date(2026, 9, 1)),    # next morning
        (datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc), date(2026, 9, 4)),    # Saturday → Friday
        (datetime(2026, 9, 8, 10, 0, tzinfo=timezone.utc), date(2026, 9, 4)),    # Tue after Labor Day
    ])
    def test_expected_date(self, tmp_path, now, expected):
        cfg = wd.Config(db_path=tmp_path / "x", state_path=tmp_path / "s")
        assert wd.expected_ohlc_date(cfg, now) == expected

    def test_stale_store_alerts(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc),
                    max_ohlc="2026-08-31", sessions=[("XETRA_PRE", "2026-09-02"), ("XETRA_OPEN", "2026-09-02")])
        h.run()
        assert "NEW  OHLC ingest: STALE — MAX(date)=2026-08-31 (2 tickers), expected ≥ 2026-09-01" in h.sent[0]

    def test_fresh_store_passes(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc),
                    max_ohlc="2026-09-01", sessions=[("XETRA_PRE", "2026-09-02"), ("XETRA_OPEN", "2026-09-02")])
        h.run()
        assert "✓ OHLC ingest: MAX(date)=2026-09-01" in h.sent[0]
        assert "All checks passing." in h.sent[0]

    def test_empty_store_alerts(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc), max_ohlc=None)
        h.run()
        assert "OHLC ingest: daily_ohlc is empty" in h.sent[0]

    def test_disabled_timer_alerts(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        h.systemd.units["nts-ohlc-ingest.timer"]["ActiveState"] = "inactive"
        h.run()
        assert "NEW  nts-ohlc-ingest.timer: ActiveState=inactive — timer not running" in h.sent[0]


# ── backup / gateway / disk / db ────────────────────────────────────────────

class TestOtherChecks:
    def test_old_backup_alerts(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        for f in h.backup_dir.iterdir():
            f.unlink()
        h.touch_backup(age_h=30)
        h.run()
        assert "NEW  DB backup: STALE — news_trading_30.db written" in h.sent[0]
        assert "(30.0 h ago), limit 26 h" in h.sent[0]

    def test_missing_backup_dir_alerts(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        h.cfg.backup_dir = tmp_path / "nope"
        h.run()
        assert "backup dir" in h.sent[0] and "does not exist" in h.sent[0]

    def test_gateway_needs_two_misses(self, tmp_path):
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        h.run()
        h.tcp_ok = False
        h.advance(minutes=15); h.run()
        assert len(h.sent) == 1                       # one miss tolerated
        assert h.state()["gateway_fail_streak"] == 1
        h.advance(minutes=15); h.run()
        assert "NEW  IB Gateway: 127.0.0.1:4002 unreachable for 2 consecutive checks" in h.sent[-1]
        h.tcp_ok = True
        h.advance(minutes=15); h.run()
        assert "OK   IB Gateway recovered" in h.sent[-1]
        assert h.state()["gateway_fail_streak"] == 0

    def test_low_disk_alerts(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        h.free_gb = 0.4
        h.run()
        assert "NEW  disk: 0.4 GB free on DB volume (min 1.0 GB)" in h.sent[0]

    def test_missing_db_alerts_and_skips_db_checks(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 7, 25, tzinfo=timezone.utc))
        h.db.unlink()
        h.run()
        assert "NEW  database:" in h.sent[0] and "does not exist" in h.sent[0]
        assert "session" not in h.sent[0]
        assert "OHLC" not in h.sent[0]


# ── gateway maintenance window ──────────────────────────────────────────────
#
# Data 2026-09-07 (claw): the Gateway API port closes at 00:00 UTC every
# night and is brought back by the root-side ibc-restart.timer at 06:00 UTC.
# Watchdog journal 09-03..09-07: 🚨 NEW at 00:00:26, "recovered after 6.0 h"
# at 06:00:26/41, every night. The window suppresses the alert for a
# planned outage — nothing else.

def _night(tmp_path, *, down_from=0, up_at=6):
    """Harness starting Sun 2026-09-06 23:30 UTC; tcp probe follows a
    nightly outage [down_from:00, up_at:00) on 2026-09-07."""
    h = Harness(tmp_path, now=datetime(2026, 9, 6, 23, 30, tzinfo=timezone.utc),
                max_ohlc="2026-09-04",                       # Fri before the weekend
                sessions=[("XETRA_PRE", "2026-09-07"), ("XETRA_OPEN", "2026-09-07")])
    # heartbeat for 09-06 already sent → nothing else fires at 23:30
    h.cfg.state_path.write_text(json.dumps({"failing": {}, "last_heartbeat_date": "2026-09-06",
                                            "nrestarts": 0, "gateway_fail_streak": 0}))

    def probe(_h, _p):
        t = h.now
        if t.date() == date(2026, 9, 7) and down_from <= t.hour < up_at:
            return False
        return True
    h.probes = wd.Probes(now=lambda: h.now, systemctl_show=h.systemd, tcp_open=probe,
                         disk_free_gb=lambda p: h.free_gb, hostname=lambda: "claw")
    return h


def _step_through(h, until: datetime, step_min=15):
    while h.now <= until:
        assert h.run() == 0
        h.advance(minutes=step_min)


class TestGatewayMaintenanceWindow:
    def test_nightly_restart_produces_no_alert_only_honest_heartbeat(self, tmp_path):
        """Replay of one real night: down 00:00–06:00, back at 06:00."""
        h = _night(tmp_path)
        _step_through(h, datetime(2026, 9, 7, 6, 30, tzinfo=timezone.utc))
        alarms = [m for m in h.sent if "🚨" in m or "NEW  IB Gateway" in m]
        assert alarms == [], f"planned outage must not alert: {alarms}"
        assert not any("recovered" in m for m in h.sent), "never failing → no recovery line"
        # exactly the daily status block, and it shows the Gateway up (06:00 restart)
        assert len(h.sent) == 1
        assert h.sent[0].startswith("🫀 NTS watchdog status")
        assert "✓ IB Gateway: 127.0.0.1:4002 accepts connections" in h.sent[0]
        assert "All checks passing." in h.sent[0]
        assert h.state()["failing"] == {}
        assert h.state()["gateway_fail_streak"] == 0
        assert "gateway_fail_since" not in h.state()

    def test_heartbeat_inside_window_shows_muted_line_not_failure(self, tmp_path):
        """If the status block fires while the port is still closed (e.g.
        restart slower than the 06:00 tick), the line is shown as ⏸ with
        the since-time — information kept, alert suppressed."""
        h = _night(tmp_path, up_at=7)     # Gateway back only at 07:00 today
        h.cfg.heartbeat_utc_hour = 5      # status block at 05:00, inside the window
        _step_through(h, datetime(2026, 9, 7, 5, 0, tzinfo=timezone.utc))
        assert len(h.sent) == 1
        text = h.sent[0]
        assert "🚨" not in text
        assert ("⏸ IB Gateway: 127.0.0.1:4002 unreachable for 21 consecutive checks "
                "(since 2026-09-07 00:00 UTC) — inside the nightly Gateway maintenance "
                "window 00:00–06:15 UTC, alert suppressed; alerts if still down after the window") in text
        assert "All checks passing. 1 muted (planned maintenance)." in text
        assert h.state()["failing"] == {}

    def test_not_back_after_window_alerts_at_first_tick_outside(self, tmp_path):
        """Restart failed: still down at 06:15 → 🚨 immediately, naming the
        first miss; later recovery is reported with the true duration."""
        h = _night(tmp_path, up_at=8)
        _step_through(h, datetime(2026, 9, 7, 6, 0, tzinfo=timezone.utc))
        assert not any("🚨" in m for m in h.sent)
        assert h.run() == 0                                  # 06:15 — window over
        msg = h.sent[-1]
        assert msg.startswith("🚨 NTS watchdog — claw — 2026-09-07 06:15 UTC")
        assert ("NEW  IB Gateway: 127.0.0.1:4002 unreachable for 26 consecutive checks "
                "(since 2026-09-07 00:00 UTC) — did not come back after the maintenance "
                "window 00:00–06:15 UTC — no execution, no stop enforcement possible") in msg
        assert "gateway" in h.state()["failing"]
        h.advance(minutes=15); h.run()                       # 06:30 still down → silent
        assert h.sent[-1] is msg
        h.now = datetime(2026, 9, 7, 8, 0, tzinfo=timezone.utc); h.run()
        assert "OK   IB Gateway recovered after 1.8 h" in h.sent[-1]
        assert h.state()["failing"] == {}

    def test_outage_outside_window_unchanged(self, tmp_path):
        """A real daytime outage: 2 misses → 🚨 within 30 min, STILL after
        6 h, ✅ recovery — exactly the pre-window behaviour."""
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        h.run()                                              # 10:30 heartbeat
        h.tcp_ok = False
        h.advance(minutes=15); h.run()                       # 10:45 miss 1 tolerated
        assert len(h.sent) == 1
        h.advance(minutes=15); h.run()                       # 11:00 miss 2 → alert
        assert ("NEW  IB Gateway: 127.0.0.1:4002 unreachable for 2 consecutive checks "
                "(since 2026-09-01 10:45 UTC) — no execution, no stop enforcement possible") in h.sent[-1]
        assert "maintenance" not in h.sent[-1]
        h.advance(hours=6); h.run()
        assert "STILL IB Gateway (since 2026-09-01 11:00)" in h.sent[-1]
        h.tcp_ok = True
        h.advance(minutes=15); h.run()
        assert "OK   IB Gateway recovered after 6.2 h" in h.sent[-1]

    def test_outage_that_started_before_window_stays_failing_through_it(self, tmp_path):
        """Down since 22:00: alerted at 22:30, must NOT flip to ok at 00:00
        (no bogus recovery / re-alert) and reports the real 8 h outage
        when the 06:00 restart brings it back."""
        h = _night(tmp_path, down_from=0, up_at=6)
        h.now = datetime(2026, 9, 6, 22, 0, tzinfo=timezone.utc)
        real_probe = h.probes.tcp_open
        h.probes.tcp_open = lambda a, b: False if h.now.date() == date(2026, 9, 6) else real_probe(a, b)
        _step_through(h, datetime(2026, 9, 6, 22, 30, tzinfo=timezone.utc))
        assert any("NEW  IB Gateway" in m for m in h.sent)
        n_before = len(h.sent)
        _step_through(h, datetime(2026, 9, 7, 5, 45, tzinfo=timezone.utc))
        later = h.sent[n_before:]
        assert not any("recovered" in m or "NEW  IB Gateway" in m for m in later)
        assert [m for m in later if "STILL IB Gateway (since 2026-09-06 22:15)" in m], "6 h reminder still comes"
        assert "gateway" in h.state()["failing"]
        h.now = datetime(2026, 9, 7, 6, 0, tzinfo=timezone.utc); h.run()
        assert "OK   IB Gateway recovered after 7.8 h" in h.sent[-1]

    def test_window_disabled_restores_old_behaviour(self, tmp_path):
        h = _night(tmp_path)
        h.cfg.gateway_maint_window = None
        _step_through(h, datetime(2026, 9, 7, 0, 15, tzinfo=timezone.utc))
        assert any("NEW  IB Gateway: 127.0.0.1:4002 unreachable for 2 consecutive checks" in m
                   for m in h.sent)

    @pytest.mark.parametrize("spec,expected", [
        ("00:00-06:15", (wd.time(0, 0), wd.time(6, 15))),
        (" 23:30 - 06:00 ", (wd.time(23, 30), wd.time(6, 0))),
        ("", None), ("off", None), (None, None),
    ])
    def test_parse_window(self, spec, expected):
        assert wd.parse_window(spec) == expected

    @pytest.mark.parametrize("spec", ["00:00", "6-7", "00:00-00:00", "aa:bb-cc:dd"])
    def test_parse_window_rejects_garbage_loudly(self, spec):
        with pytest.raises(ValueError):
            wd.parse_window(spec)

    @pytest.mark.parametrize("hour,minute,inside", [
        (23, 59, False), (0, 0, True), (3, 0, True), (6, 14, True), (6, 15, False), (12, 0, False),
    ])
    def test_in_window_default(self, hour, minute, inside):
        now = datetime(2026, 9, 7, hour, minute, tzinfo=timezone.utc)
        assert wd.in_window(now, (wd.time(0, 0), wd.time(6, 15))) is inside

    @pytest.mark.parametrize("hour,minute,inside", [
        (23, 29, False), (23, 30, True), (2, 0, True), (5, 59, True), (6, 0, False), (22, 0, False),
    ])
    def test_in_window_wraps_midnight(self, hour, minute, inside):
        now = datetime(2026, 9, 7, hour, minute, tzinfo=timezone.utc)
        assert wd.in_window(now, (wd.time(23, 30), wd.time(6, 0))) is inside

    def test_env_window_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("DB_PATH", str(tmp_path / "db.sqlite"))
        monkeypatch.setenv("NTS_WATCHDOG_GATEWAY_MAINT_UTC", "23:45-06:30")
        assert wd.Config.from_env().gateway_maint_window == (wd.time(23, 45), wd.time(6, 30))
        monkeypatch.setenv("NTS_WATCHDOG_GATEWAY_MAINT_UTC", "")
        assert wd.Config.from_env().gateway_maint_window is None
        monkeypatch.delenv("NTS_WATCHDOG_GATEWAY_MAINT_UTC")
        assert wd.Config.from_env().gateway_maint_window == (wd.time(0, 0), wd.time(6, 15))


# ── delivery + state robustness ─────────────────────────────────────────────

class TestDelivery:
    def test_failed_send_returns_2_and_retries_next_run(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        h.systemd.units["nts-trading.service"]["ActiveState"] = "inactive"
        h.send_ok = False
        assert h.run("--heartbeat") == 2
        # alert bookkeeping rolled back: failure is still "new", heartbeat still due
        assert "daemon" not in h.state()["failing"]
        assert h.state().get("last_heartbeat_date") is None
        h.send_ok = True
        h.advance(minutes=15)
        assert h.run("--heartbeat") == 0
        assert "NEW  daemon" in h.sent[-1]
        assert "daemon" in h.state()["failing"]

    def test_missing_credentials_returns_2(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        with pytest.MonkeyPatch.context() as mp:
            mp.delenv("TELEGRAM_BOT_TOKEN", raising=False)
            mp.delenv("TELEGRAM_CHAT_ID", raising=False)
            rc = wd.main(["--heartbeat"], probes=h.probes, cfg=h.cfg, sender=h.sender)
        assert rc == 2
        assert h.sent == []

    def test_dry_run_sends_nothing_and_writes_no_state(self, tmp_path, capsys):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        assert h.run("--dry-run", "--heartbeat") == 0
        assert h.sent == []
        assert not h.cfg.state_path.exists()
        assert "🫀 NTS watchdog status" in capsys.readouterr().out

    def test_corrupt_state_file_starts_fresh(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 1, 3, 0, tzinfo=timezone.utc))
        h.cfg.state_path.write_text("{not json")
        assert h.run() == 0
        assert h.state()["version"] == wd.STATE_VERSION

    def test_one_message_per_run_combines_sections(self, tmp_path):
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        h.run()
        h.free_gb = 0.2
        h.systemd.units["nts-trading.service"]["NRestarts"] = "1"
        h.advance(minutes=15); h.run()
        msg = h.sent[-1]
        assert msg.count("🚨 NTS watchdog") == 1
        assert "NEW  disk" in msg and "EVENT daemon restart" in msg


class TestConfigFromEnv:
    def test_defaults_and_overrides(self, monkeypatch, tmp_path):
        monkeypatch.setenv("DB_PATH", str(tmp_path / "db.sqlite"))
        monkeypatch.delenv("NTS_WATCHDOG_DB", raising=False)
        monkeypatch.delenv("NTS_WATCHDOG_STATE", raising=False)
        monkeypatch.setenv("IBKR_PAPER", "false")
        monkeypatch.setenv("ENABLE_PRE_SESSIONS", "false")
        monkeypatch.setenv("NTS_WATCHDOG_REALERT_HOURS", "2.5")
        cfg = wd.Config.from_env()
        assert cfg.db_path == tmp_path / "db.sqlite"
        assert cfg.state_path == tmp_path / "watchdog_state.json"
        assert cfg.ibkr_port == 4001
        assert cfg.pre_sessions_enabled is False
        assert cfg.realert_hours == 2.5

    def test_relative_db_path_resolves_against_repo(self, monkeypatch):
        monkeypatch.setenv("DB_PATH", "news_trading.db")
        monkeypatch.delenv("NTS_WATCHDOG_DB", raising=False)
        cfg = wd.Config.from_env()
        assert cfg.db_path == (wd.REPO_DIR / "news_trading.db").resolve()

    def test_systemd_timestamp_parsing(self):
        ts = wd._parse_systemd_ts("Mon 2026-08-31 14:02:11 UTC")
        assert ts == datetime(2026, 8, 31, 14, 2, 11, tzinfo=timezone.utc)
        assert wd._parse_systemd_ts("") is None
        assert wd._parse_systemd_ts("n/a") is None


# ── NYSE holidays / early closes (config/sessions.py, 2026-09-23) ──────────

class TestHolidayCalendar:
    def test_labor_day_expects_only_xetra_sessions(self, tmp_path):
        # 15:00 UTC on Labor Day 2026: every US session time + grace has
        # passed, none of them exist today → no "missing session" alert.
        h = Harness(tmp_path, now=datetime(2026, 9, 7, 15, 0, tzinfo=timezone.utc),
                    sessions=[("XETRA_PRE", "2026-09-07"), ("XETRA_OPEN", "2026-09-07")],
                    max_ohlc="2026-09-04")   # last trading day before the holiday
        h.run()
        assert not any(k.startswith("session:") for k in h.state()["failing"])
        # First run of the day → the status block; it must be all green and
        # carry no session line at all (nothing was due, nothing ran late).
        assert len(h.sent) == 1 and "All checks passing." in h.sent[0]
        for name in ("PREMARKET_SCAN", "US_PRE", "PEAD_OPEN", "US_OPEN", "MIDDAY", "EOD"):
            assert f"session {name}" not in h.sent[0]
        assert "✓ session XETRA_OPEN: ran" in h.sent[0]

    def test_labor_day_missing_xetra_session_still_alerts(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 7, 7, 25, tzinfo=timezone.utc),
                    sessions=[("XETRA_PRE", "2026-09-07")], max_ohlc="2026-09-04")
        h.run()
        assert "NEW  session XETRA_OPEN: no session_runs row" in h.sent[0]
        assert "session US_OPEN" not in h.sent[0]
        assert [k for k in h.state()["failing"] if k.startswith("session:")] == \
            ["session:2026-09-07:XETRA_OPEN"]

    def test_holiday_heartbeat_names_the_calendar(self, tmp_path):
        h = Harness(tmp_path, now=datetime(2026, 9, 7, 8, 0, tzinfo=timezone.utc),
                    sessions=[("XETRA_PRE", "2026-09-07"), ("XETRA_OPEN", "2026-09-07")])
        h.run("--heartbeat")
        text = h.sent[0]
        assert "US calendar: US market holiday" in text
        assert "not expected today: PREMARKET_SCAN, US_PRE, PEAD_OPEN, US_OPEN, MIDDAY, EOD" in text

    def test_early_close_does_not_expect_midday(self, tmp_path):
        # Friday after Thanksgiving 2026, 18:25 UTC: MIDDAY (18:00) + grace
        # has passed but MIDDAY does not exist behind the 13:00 ET close.
        ran = [(n, "2026-11-27") for n in
               ("XETRA_PRE", "XETRA_OPEN", "PREMARKET_SCAN", "US_PRE", "PEAD_OPEN", "US_OPEN")]
        h = Harness(tmp_path, now=datetime(2026, 11, 27, 18, 25, tzinfo=timezone.utc),
                    sessions=ran)
        h.run("--heartbeat")
        text = h.sent[0]
        assert "session MIDDAY" not in text
        assert "US calendar: US early close 13:00 ET — not expected today: MIDDAY" in text
        # ...but EOD is still expected after its time + grace.
        h.now = datetime(2026, 11, 27, 23, 10, tzinfo=timezone.utc)
        h.run()
        assert "NEW  session EOD: no session_runs row" in h.sent[-1]

    def test_ordinary_day_has_no_calendar_line(self, tmp_path):
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        h.run("--heartbeat")
        assert "US calendar" not in h.sent[0]


# ── A4b: running commit + restart after pull (status block, warn only) ──────


class FakeGit:
    """git probe: canned rev-parse / rev-list answers, or an exception."""

    def __init__(self, head="a" * 40, main="a" * 40, branch="main",
                 counts="0\t0", fail: set[str] | None = None):
        self.head, self.main, self.branch, self.counts = head, main, branch, counts
        self.fail = fail or set()
        self.calls: list[list[str]] = []

    def __call__(self, repo, args):
        self.calls.append(list(args))
        key = " ".join(args)
        for f in self.fail:
            if f in key:
                raise RuntimeError(f"fatal: {f}")
        if args == ["rev-parse", "HEAD"]:
            return self.head
        if args == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return self.branch
        if args == ["rev-parse", "origin/main"]:
            return self.main
        if args[:3] == ["rev-list", "--left-right", "--count"]:
            return self.counts
        raise AssertionError(f"unexpected git call {args}")


# Daemon ActiveEnterTimestamp in FakeSystemd: Mon 2026-08-31 14:02:11 UTC
DAEMON_START = datetime(2026, 8, 31, 14, 2, 11, tzinfo=timezone.utc)


_TODAY_RAN = [("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")]


def _commit_harness(tmp_path, *, git=None, marks=None):
    h = Harness(tmp_path, sessions=_TODAY_RAN)
    (tmp_path / ".git").mkdir()
    h.git = git or FakeGit()
    marks = {"logs/HEAD": DAEMON_START - timedelta(hours=2)} if marks is None else marks
    stamps = {tmp_path / ".git" / k: v.timestamp() for k, v in marks.items()}
    h.probes.git = h.git
    h.probes.file_mtime = lambda p: stamps.get(p)
    return h


def _by_key(checks):
    return {c.key: c for c in checks}


class TestRunningCommit:
    def test_head_equals_origin_main_is_plain_info(self, tmp_path):
        h = _commit_harness(tmp_path)
        c = _by_key(wd.check_commit(h.cfg, h.probes))["commit"]
        assert c.kind == "info" and not c.warn
        assert "aaaaaaaa (branch main) = origin/main" in c.detail
        assert "no fetch" in c.detail

    def test_head_differs_from_origin_main_warns_with_counts(self, tmp_path):
        h = _commit_harness(tmp_path, git=FakeGit(head="b" * 40, counts="0\t3"))
        c = _by_key(wd.check_commit(h.cfg, h.probes))["commit"]
        assert c.warn and c.mark == "⚠"
        assert "bbbbbbbb" in c.detail and "≠ origin/main aaaaaaaa" in c.detail
        assert "0 ahead / 3 behind" in c.detail

    def test_never_fetches(self, tmp_path):
        h = _commit_harness(tmp_path, git=FakeGit(head="b" * 40))
        wd.check_commit(h.cfg, h.probes)
        assert all(call[0] in ("rev-parse", "rev-list") for call in h.git.calls)
        assert not any("fetch" in " ".join(call) for call in h.git.calls)

    def test_missing_origin_main_warns(self, tmp_path):
        h = _commit_harness(tmp_path, git=FakeGit(fail={"origin/main"}))
        c = _by_key(wd.check_commit(h.cfg, h.probes))["commit"]
        assert c.warn and "no local origin/main" in c.detail

    def test_detached_head_is_named(self, tmp_path):
        h = _commit_harness(tmp_path, git=FakeGit(branch="HEAD"))
        assert "detached HEAD" in _by_key(wd.check_commit(h.cfg, h.probes))["commit"].detail

    def test_git_failure_warns_but_does_not_raise(self, tmp_path):
        h = _commit_harness(tmp_path, git=FakeGit(fail={"rev-parse HEAD"}))
        checks = wd.check_commit(h.cfg, h.probes)
        assert len(checks) == 1 and checks[0].warn and "cannot read HEAD" in checks[0].detail

    def test_not_a_git_checkout_is_quiet_info(self, tmp_path):
        h = Harness(tmp_path)                       # no .git in repo_dir
        checks = wd.check_commit(h.cfg, h.probes)
        assert len(checks) == 1 and not checks[0].warn
        assert "not a git checkout" in checks[0].detail


class TestRestartAfterPull:
    def test_daemon_started_after_last_change_is_ok(self, tmp_path):
        h = _commit_harness(tmp_path)
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert not c.warn
        assert "started 2026-08-31 14:02 UTC" in c.detail and "logs/HEAD" in c.detail

    def test_pull_after_daemon_start_warns_restart_pending(self, tmp_path):
        h = _commit_harness(tmp_path, marks={
            "logs/HEAD": DAEMON_START + timedelta(hours=1),
            "HEAD": DAEMON_START - timedelta(days=30),
        })
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert c.warn and "RESTART PENDING" in c.detail
        assert "2026-08-31 15:02 UTC (logs/HEAD)" in c.detail

    def test_orig_head_counts_as_a_code_change(self, tmp_path):
        h = _commit_harness(tmp_path, marks={
            "logs/HEAD": DAEMON_START - timedelta(hours=1),
            "ORIG_HEAD": DAEMON_START + timedelta(minutes=5),
        })
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert c.warn and "(ORIG_HEAD)" in c.detail

    def test_fetch_head_alone_does_not_count(self, tmp_path):
        """A bare `git fetch` changes no running code."""
        h = _commit_harness(tmp_path, marks={
            "logs/HEAD": DAEMON_START - timedelta(hours=1),
            "FETCH_HEAD": DAEMON_START + timedelta(hours=5),
        })
        assert not _by_key(wd.check_commit(h.cfg, h.probes))["restart"].warn

    def test_inactive_daemon_warns(self, tmp_path):
        h = _commit_harness(tmp_path)
        h.systemd.units["nts-trading.service"]["ActiveState"] = "failed"
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert c.warn and "not active" in c.detail

    def test_systemd_failure_warns_but_does_not_raise(self, tmp_path):
        h = _commit_harness(tmp_path)
        h.systemd.raise_for.add("nts-trading.service")
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert c.warn and "cannot query systemd" in c.detail

    def test_no_markers_warns(self, tmp_path):
        h = _commit_harness(tmp_path, marks={})
        assert _by_key(wd.check_commit(h.cfg, h.probes))["restart"].warn


# Live case 2026-12-05 (VPS): `git pull` wrote .git/logs/HEAD at
# 06:04:55.921524, systemd started nts-trading at 06:04:55.973577 — the
# default ActiveEnterTimestamp "06:04:55" (whole seconds) read as *before*
# the pull and raised a false "RESTART PENDING".
LIVE_PULL = datetime(2026, 12, 5, 6, 4, 55, 921524, tzinfo=timezone.utc)


def _live_harness(tmp_path, active_enter):
    h = _commit_harness(tmp_path, marks={
        "logs/HEAD": LIVE_PULL,
        "ORIG_HEAD": LIVE_PULL - timedelta(microseconds=9000),
        "HEAD": LIVE_PULL - timedelta(days=99),
    })
    h.systemd.units["nts-trading.service"]["ActiveEnterTimestamp"] = active_enter
    return h


class TestRestartSameSecondAsPull:
    def test_live_case_microsecond_timestamp_is_ok(self, tmp_path):
        h = _live_harness(tmp_path, "Sat 2026-12-05 06:04:55.973577 UTC")
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert not c.warn, c.detail
        assert "RESTART PENDING" not in c.detail

    def test_live_case_whole_second_timestamp_is_ok(self, tmp_path):
        """Fallback when systemd prints whole seconds only (truncated)."""
        h = _live_harness(tmp_path, "Sat 2026-12-05 06:04:55 UTC")
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert not c.warn, c.detail

    def test_start_just_before_pull_in_same_second_still_warns(self, tmp_path):
        h = _live_harness(tmp_path, "Sat 2026-12-05 06:04:55.900000 UTC")
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert c.warn and "RESTART PENDING" in c.detail

    def test_whole_second_start_one_second_before_pull_warns(self, tmp_path):
        h = _live_harness(tmp_path, "Sat 2026-12-05 06:04:54 UTC")
        c = _by_key(wd.check_commit(h.cfg, h.probes))["restart"]
        assert c.warn and "RESTART PENDING" in c.detail

    def test_parse_systemd_ts_keeps_microseconds(self):
        ts = wd._parse_systemd_ts("Sat 2026-12-05 06:04:55.973577 UTC")
        assert ts == datetime(2026, 12, 5, 6, 4, 55, 973577, tzinfo=timezone.utc)
        assert wd._parse_systemd_ts("Sat 2026-12-05 06:04:55 UTC").microsecond == 0

    def test_systemctl_show_requests_microsecond_utc_timestamps(self, monkeypatch):
        seen = {}

        class _P:
            returncode = 0
            stdout = "ActiveEnterTimestamp=Sat 2026-12-05 06:04:55.973577 UTC\n"
            stderr = ""

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            return _P()

        monkeypatch.setattr(wd.subprocess, "run", fake_run)
        props = wd.systemctl_show("nts-trading.service")
        assert "--timestamp=us+utc" in seen["cmd"]
        assert props["ActiveEnterTimestamp"].endswith("55.973577 UTC")


def _recon_runs(db: Path, runs):
    """reconciliation_runs as the daemon creates it (storage/database.py)."""
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS reconciliation_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "run_date TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL, "
        "n_events INTEGER NOT NULL DEFAULT 0, client_id INTEGER, "
        "executions_confirmed INTEGER NOT NULL DEFAULT 0, imported INTEGER NOT NULL DEFAULT 0, "
        "duplicates INTEGER NOT NULL DEFAULT 0, detail TEXT)"
    )
    for run_date, status, n, detail in runs:
        conn.execute(
            "INSERT INTO reconciliation_runs (run_date, started_at, status, n_events, detail) "
            "VALUES (?, ?, ?, ?, ?)", (run_date, run_date + "T22:50:00+00:00", status, n, detail))
    conn.commit()
    conn.close()


class TestReconciliationLine:
    """Status line for the A2 broker reconciliation.  TUE_1030 → the last
    US trading day whose EOD should be done is Mon 2026-08-31."""

    def _line(self, h):
        conn = sqlite3.connect(h.db)
        try:
            return wd.check_reconciliation(h.cfg, conn, h.now)
        finally:
            conn.close()

    def test_no_table_is_plain_info(self, tmp_path):
        c = self._line(Harness(tmp_path))
        assert not c.warn and "no reconciliation table yet" in c.detail

    def test_recent_run_shows_date_and_count(self, tmp_path):
        h = Harness(tmp_path)
        _recon_runs(h.db, [("2026-08-31", "mismatch", 2, None)])
        c = self._line(h)
        assert c.kind == "info" and not c.warn
        assert c.detail == "last run 2026-08-31, 2 mismatch(es)"

    def test_two_trading_days_behind_is_still_fine(self, tmp_path):
        h = Harness(tmp_path)
        _recon_runs(h.db, [("2026-08-27", "ok", 0, None)])      # Thu; Fri 28 + Mon 31 missing
        assert not self._line(h).warn

    def test_three_trading_days_behind_warns(self, tmp_path):
        h = Harness(tmp_path)
        _recon_runs(h.db, [("2026-08-26", "ok", 0, None)])      # Wed; Thu, Fri, Mon missing
        c = self._line(h)
        assert c.warn and "3 US trading days without a run (limit 2)" in c.detail

    def test_newest_run_failed_warns_and_names_last_success(self, tmp_path):
        h = Harness(tmp_path)
        _recon_runs(h.db, [("2026-08-28", "ok", 0, None),
                           ("2026-08-31", "failed", 0, "ConnectionError: gateway down")])
        c = self._line(h)
        assert c.warn
        assert c.detail.startswith("last run 2026-08-28, 0 mismatch(es); newest run 2026-08-31 FAILED")
        assert "gateway down" in c.detail

    def test_never_successful_warns(self, tmp_path):
        h = Harness(tmp_path)
        _recon_runs(h.db, [("2026-08-31", "failed", 0, "boom")])
        c = self._line(h)
        assert c.warn and "never ran successfully" in c.detail and "FAILED" in c.detail

    def test_line_appears_in_status_block(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
        h = Harness(tmp_path, sessions=[("XETRA_PRE", "2026-09-01"), ("XETRA_OPEN", "2026-09-01")])
        _recon_runs(h.db, [("2026-08-31", "ok", 0, None)])
        wd.main(["--heartbeat"], probes=h.probes, cfg=h.cfg, sender=h.sender)
        assert "· reconciliation: last run 2026-08-31, 0 mismatch(es)" in h.sent[-1]


class TestCommitInStatusBlock:
    def test_status_block_shows_both_lines_and_counts_warnings(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
        h = _commit_harness(tmp_path, git=FakeGit(head="b" * 40, counts="0\t2"), marks={
            "logs/HEAD": DAEMON_START + timedelta(hours=1)})
        rc = wd.main(["--heartbeat"], probes=h.probes, cfg=h.cfg, sender=h.sender)
        assert rc == 0
        msg = h.sent[-1]
        assert "⚠ running commit: bbbbbbbb" in msg
        assert "⚠ daemon restart: RESTART PENDING" in msg
        assert "All checks passing. 2 warning(s) (⚠)." in msg

    def test_warnings_never_alert_or_enter_failing_state(self, tmp_path):
        h = _commit_harness(tmp_path, git=FakeGit(head="b" * 40), marks={
            "logs/HEAD": DAEMON_START + timedelta(hours=1)})
        state: dict = {"last_heartbeat_date": h.now.strftime("%Y-%m-%d")}
        checks = wd.run_checks(h.cfg, h.probes, state)
        outcome = wd.compose(h.cfg, h.probes, state, checks)
        assert outcome.message is None                     # no alert, no heartbeat due
        assert not any(c.failing for c in checks if c.key in ("commit", "restart"))
        assert "commit" not in state["failing"] and "restart" not in state["failing"]

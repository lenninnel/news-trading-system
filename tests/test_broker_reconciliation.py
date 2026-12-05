"""Daily NTS ↔ IBKR reconciliation (A2) — execution/broker_reconciliation.py,
scripts/import_flex_executions.py, scripts/check_recon_master_client.py and
the EOD hook in scheduler/daily_runner.py.

Run date in all tests: Tue 2026-12-01 (US/Eastern), the run itself at
23:00 UTC = 18:00 ET.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from execution import broker_reconciliation as br
from execution.broker_reconciliation import BrokerSnapshot, run_daily_reconciliation
from storage.database import Database

NOW = datetime(2026, 12, 1, 23, 0, tzinfo=timezone.utc)
FIXTURE = Path(__file__).parent / "fixtures" / "flex_executions_synthetic.csv"


class FakeTG:
    def __init__(self):
        self.sent: list[str] = []

    def _send(self, text, **kw):
        self.sent.append(text)
        return True


@pytest.fixture
def db(tmp_path):
    return Database(str(tmp_path / "recon.db"))


@pytest.fixture(autouse=True)
def _confirmed(monkeypatch):
    monkeypatch.setenv("RECON_MASTER_CLIENT_CONFIRMED", "true")
    monkeypatch.delenv("RECON_IBKR_CLIENT_ID", raising=False)


def _th(db, ticker, action, shares, created_at, price=10.0):
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(
            "INSERT INTO trade_history (ticker, action, shares, price, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (ticker, action, shares, price, created_at),
        )


def _ex(exec_id, ticker, side, shares, when, *, order_id=11, price=10.0, client_id=1):
    return {"exec_id": exec_id, "order_id": order_id, "perm_id": 900 + order_id,
            "client_id": client_id, "ticker": ticker, "side": side, "shares": shares,
            "price": price, "commission": 1.0, "exec_time": when,
            "account": "DU0000000", "source": "ibkr_api"}


def _run(db, execs, positions, *, tg=None, client_id=30):
    return run_daily_reconciliation(
        db, tg, now=NOW, fetch=lambda: BrokerSnapshot(list(execs), dict(positions), client_id),
    )


def _events(db):
    with sqlite3.connect(db.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM reconciliation_events ORDER BY id")]


def _runs(db):
    with sqlite3.connect(db.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM reconciliation_runs ORDER BY id")]


# ── schema ──────────────────────────────────────────────────────────────────

def test_migration_is_additive_and_registered(db):
    with sqlite3.connect(db.db_path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        names = {r[0] for r in conn.execute("SELECT migration_name FROM schema_migrations")}
    assert {"broker_executions", "reconciliation_runs", "reconciliation_events"} <= tables
    assert "20261205_broker_reconciliation" in names
    Database(db.db_path)                                   # re-init: idempotent
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM schema_migrations WHERE migration_name="
                            "'20261205_broker_reconciliation'").fetchone()[0] == 1


# ── import ──────────────────────────────────────────────────────────────────

def test_import_ignores_duplicates_by_exec_id(db):
    e = _ex("0001.aa.01.01", "AAA", "BUY", 10, "2026-12-01T15:00:00+00:00")
    _th(db, "AAA", "BUY", 10, "2026-12-01T15:00:01+00:00")
    db.sync_portfolio_position("AAA", 10, 10.0)
    first = _run(db, [e, dict(e)], {"AAA": 10})             # duplicate inside one batch
    assert (first.imported, first.duplicates) == (1, 1)
    second = _run(db, [e], {"AAA": 10})                     # and again on the next run
    assert (second.imported, second.duplicates) == (0, 1)
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM broker_executions").fetchone()[0] == 1
    assert first.status == second.status == "ok"


def test_partial_and_late_fills_of_one_order_add_up(db):
    """One order, three exec_ids: two partials at the open and a late fill at
    20:30 ET (01:30 UTC next day — still the same US/Eastern trading day).
    trade_history logged 100 at the open and a 'late' row of 25."""
    execs = [
        _ex("0002.aa.01.01", "AAA", "BUY", 60, "2026-12-01T14:30:05+00:00"),
        _ex("0002.ab.01.01", "AAA", "BUY", 40, "2026-12-01T14:30:09+00:00"),
        _ex("0002.ac.01.01", "AAA", "BUY", 25, "2026-12-02T01:30:00+00:00"),
        # yesterday's fill (other ET day) is imported but not compared today
        _ex("0002.zz.01.01", "AAA", "BUY", 99, "2026-11-30T20:00:00+00:00", order_id=7),
    ]
    _th(db, "AAA", "BUY", 99, "2026-11-30T20:00:01+00:00")
    _th(db, "AAA", "BUY", 100, "2026-12-01T14:30:10+00:00")
    _th(db, "AAA", "BUY", 25, "2026-12-02T01:30:02+00:00")
    db.sync_portfolio_position("AAA", 224, 10.0)
    res = _run(db, execs, {"AAA": 224})
    assert res.status == "ok", [e["detail"] for e in res.events]
    assert res.imported == 4


def test_execution_correction_replaces_the_original(db):
    """IBKR corrects an execution by re-issuing the execId with a higher last
    segment — only the newest revision counts."""
    execs = [
        _ex("0003.aa.01.01", "AAA", "SELL", 50, "2026-12-01T16:00:00+00:00"),
        _ex("0003.aa.01.02", "AAA", "SELL", 45, "2026-12-01T16:00:00+00:00"),
    ]
    _th(db, "AAA", "BUY", 45, "2026-11-20T15:00:00+00:00")
    _th(db, "AAA", "SELL", 45, "2026-12-01T16:00:01+00:00")
    assert _run(db, execs, {}).status == "ok"


# ── detection ───────────────────────────────────────────────────────────────

def test_missing_buy_row_in_trade_history_is_detected(db):
    tg = FakeTG()
    db.sync_portfolio_position("AAPL", 74, 200.0)               # synced from IBKR
    res = _run(db, [_ex("0004.aa.01.01", "AAPL", "BUY", 74, "2026-12-01T14:30:09+00:00")],
               {"AAPL": 74}, tg=tg)
    assert res.status == "mismatch"
    kinds = {(e["kind"], e["ticker"]) for e in res.events}
    assert kinds == {("execution", "AAPL"), ("position_history", "AAPL")}
    ex = next(e for e in _events(db) if e["kind"] == "execution")
    assert (ex["side"], ex["broker_value"], ex["nts_value"], ex["confirmed"]) == ("BUY", 74, 0, 1)
    assert ex["run_date"] == "2026-12-01"
    msg = tg.sent[-1]
    assert "Broker reconciliation 2026-12-01: 2 mismatch(es)" in msg
    assert "AAPL BUY today: IBKR 74 shares, trade history 0 — fill at IBKR without a trade history row" in msg
    assert "AAPL: IBKR holds 74 shares, trade history nets to 0" in msg
    assert "Nothing was corrected automatically." in msg
    assert "(unconfirmed)" not in msg
    with sqlite3.connect(db.db_path) as conn:                   # nothing corrected
        assert conn.execute("SELECT COUNT(*) FROM trade_history").fetchone()[0] == 0
    run = _runs(db)[-1]
    assert (run["status"], run["n_events"], run["client_id"], run["executions_confirmed"]) == \
        ("mismatch", 2, 30, 1)


def test_trade_history_row_without_broker_fill_is_detected(db):
    _th(db, "MSFT", "SELL", 20, "2026-12-01T19:00:00+00:00")
    _th(db, "MSFT", "BUY", 20, "2026-11-25T15:00:00+00:00")
    res = _run(db, [], {"MSFT": 20})
    ex = next(e for e in res.events if e["kind"] == "execution")
    assert "trade history row without an IBKR fill" in ex["detail"]


def test_position_difference_is_detected(db):
    """Ghost row in portfolio_positions: NTS shows 62 TSLA, IBKR holds none."""
    db.sync_portfolio_position("TSLA", 62, 400.0)
    _th(db, "TSLA", "BUY", 62, "2026-11-20T15:00:00+00:00")
    res = _run(db, [], {})
    by_kind = {e["kind"]: e for e in res.events}
    assert set(by_kind) == {"position_portfolio", "position_history"}
    assert (by_kind["position_portfolio"]["broker_value"], by_kind["position_portfolio"]["nts_value"]) == (0, 62)
    assert "TSLA: IBKR holds 0 shares, portfolio_positions 62" in by_kind["position_portfolio"]["detail"]


def test_old_gaps_of_closed_untraded_tickers_do_not_alarm(db):
    """CACI/TXRH/UFPI: SELL rows whose BUY rows are missing (audit) — not
    held, not traded today → outside the history-net scope."""
    _th(db, "UFPI", "SELL", 949, "2026-08-10T15:00:00+00:00")
    assert _run(db, [], {}).status == "ok"


def test_broker_position_without_any_nts_record_is_detected(db):
    res = _run(db, [], {"XOM": 15})
    assert {e["kind"] for e in res.events} == {"position_portfolio", "position_history"}


# ── confirmation of the master client ──────────────────────────────────────

def test_execution_mismatch_unconfirmed_until_flag_set(db, monkeypatch):
    monkeypatch.setenv("RECON_MASTER_CLIENT_CONFIRMED", "false")
    tg = FakeTG()
    _th(db, "AAA", "BUY", 5, "2026-12-01T15:00:00+00:00")
    db.sync_portfolio_position("AAA", 5, 10.0)
    res = _run(db, [], {"AAA": 5}, tg=tg)
    ev = _events(db)
    assert [(e["kind"], e["confirmed"]) for e in ev] == [("execution", 0)]
    assert "(unconfirmed)" in tg.sent[-1] and "not yet confirmed as IBKR master" in tg.sent[-1]
    assert "RECON_MASTER_CLIENT_CONFIRMED is not set" in res.detail
    assert _runs(db)[-1]["executions_confirmed"] == 0


def test_fallback_client_id_is_unconfirmed(db):
    """30 busy → connect fell back to 31, which is not the master."""
    _th(db, "AAA", "BUY", 5, "2026-12-01T15:00:00+00:00")
    db.sync_portfolio_position("AAA", 5, 10.0)
    res = _run(db, [], {"AAA": 5}, client_id=31)
    assert not res.executions_confirmed
    assert "connected as clientId 31, master is 30" in res.detail
    assert _events(db)[0]["confirmed"] == 0


def test_position_mismatches_stay_confirmed_without_flag(db, monkeypatch):
    """reqPositions is account-wide — independent of the master client."""
    monkeypatch.setenv("RECON_MASTER_CLIENT_CONFIRMED", "false")
    _run(db, [], {"XOM": 15})
    assert {e["confirmed"] for e in _events(db)} == {1}


# ── fail-open ──────────────────────────────────────────────────────────────

def test_broker_unreachable_alarms_instead_of_crashing(db, caplog):
    tg = FakeTG()

    def boom():
        raise ConnectionError("Cannot connect to IB Gateway at 127.0.0.1:4002")

    with caplog.at_level(logging.ERROR, logger="execution.broker_reconciliation"):
        res = run_daily_reconciliation(db, tg, now=NOW, fetch=boom)
    assert res.status == "failed"
    assert "ConnectionError: Cannot connect to IB Gateway" in res.detail
    assert any("Broker reconciliation FAILED" in r.message for r in caplog.records)
    assert "Broker reconciliation could not run* (2026-12-01)" in tg.sent[-1]
    assert "Trading is not affected" in tg.sent[-1]
    run = _runs(db)[-1]
    assert (run["status"], run["run_date"]) == ("failed", "2026-12-01")


def test_db_failure_alarms_instead_of_crashing(db):
    tg = FakeTG()
    db.insert_broker_executions = MagicMock(side_effect=sqlite3.OperationalError("disk I/O error"))
    res = _run(db, [], {}, tg=tg)
    assert res.status == "failed" and "disk I/O error" in res.detail
    assert tg.sent and "could not run" in tg.sent[-1]


def test_telegram_failure_does_not_raise(db):
    class BadTG:
        def _send(self, text, **kw):
            raise RuntimeError("telegram down")
    res = _run(db, [], {"XOM": 1}, tg=BadTG())
    assert res.status == "mismatch"


def test_skipped_outside_ibkr_mode(db):
    tg = FakeTG()
    res = run_daily_reconciliation(db, tg, now=NOW)        # conftest: TRADING_MODE=paper_local
    assert res.status == "skipped" and "paper_local" in res.detail
    assert tg.sent == [] and _runs(db) == []


# ── broker rows ────────────────────────────────────────────────────────────

def _fill(symbol, side, shares, *, sec="STK", commission=1.25, exec_id="e.1.01.01"):
    return SimpleNamespace(
        contract=SimpleNamespace(symbol=symbol, secType=sec),
        execution=SimpleNamespace(
            execId=exec_id, orderId=5, permId=123456, clientId=10, side=side,
            shares=shares, price=101.5, acctNumber="DU0000000",
            time=datetime(2026, 12, 1, 19, 0, 1, tzinfo=timezone.utc)),
        commissionReport=SimpleNamespace(commission=commission),
    )


def test_executions_from_fills_maps_ib_insync_fields():
    rows = br.executions_from_fills([
        _fill("AAPL", "BOT", 10),
        _fill("TSLA", "SLD", 3, commission=1.7976931348623157e308, exec_id="e.2.01.01"),
        _fill("AAPL  261218C00200000", "BOT", 1, sec="OPT", exec_id="e.3.01.01"),
    ])
    assert [r["ticker"] for r in rows] == ["AAPL", "TSLA"]
    a, t = rows
    assert (a["side"], a["shares"], a["commission"], a["client_id"], a["perm_id"]) == ("BUY", 10.0, 1.25, 10, 123456)
    assert a["exec_time"] == "2026-12-01T19:00:01+00:00" and a["source"] == "ibkr_api"
    assert (t["side"], t["commission"]) == ("SELL", None)          # UNSET_DOUBLE sentinel


def test_commission_report_not_yet_arrived_is_unknown():
    f = _fill("AAPL", "BOT", 10)
    f.commissionReport = SimpleNamespace(execId="", commission=0.0)
    assert br.executions_from_fills([f])[0]["commission"] is None


def test_ibkr_trader_queries_executions_and_positions(db):
    from execution.ibkr_trader import IBKRTrader
    ib = MagicMock()
    ib.reqExecutions.return_value = [_fill("AAPL", "BOT", 10)]
    ib.reqPositions.return_value = [
        SimpleNamespace(contract=SimpleNamespace(symbol="AAPL", secType="STK"), position=74.0),
        SimpleNamespace(contract=SimpleNamespace(symbol="EUR", secType="CASH"), position=1000.0),
        SimpleNamespace(contract=SimpleNamespace(symbol="AMZN", secType="STK"), position=0.0),
    ]
    trader = IBKRTrader(db=db, ib=ib)
    assert trader.get_executions()[0]["exec_id"] == "e.1.01.01"
    assert trader.get_broker_positions() == {"AAPL": 74.0}


def test_et_day_bounds_follow_dst():
    s, e = br.et_day_bounds_utc(datetime(2026, 7, 1).date())          # EDT, UTC-4
    assert (s.hour, e.hour) == (4, 4)
    s, e = br.et_day_bounds_utc(datetime(2026, 12, 1).date())         # EST, UTC-5
    assert (s.hour, e.hour) == (5, 5)


# ── Flex CSV ───────────────────────────────────────────────────────────────

def test_flex_parser_handles_repeated_headers_and_sections():
    rows, warnings = br.parse_flex_csv(FIXTURE)
    # AAA×2 + BBB (first trades section) + BBB again + DDD (second section);
    # OPT row, ORDER-level summary, cash/FX sections skipped.
    assert [(r["ticker"], r["side"], r["shares"]) for r in rows] == [
        ("AAA", "BUY", 60.0), ("AAA", "BUY", 40.0), ("BBB", "SELL", 50.0),
        ("BBB", "SELL", 50.0), ("DDD", "BUY", 25.0),
    ]
    a = rows[0]
    assert a["exec_id"] == "0000aaaa.00000001.01.01"
    assert a["exec_time"] == "2026-06-04T13:30:01+00:00"       # 09:30:01 EDT
    assert (a["commission"], a["perm_id"], a["order_id"], a["account"], a["source"]) == \
        (1.000192, 700000001, None, "DU0000000", "flex_import")
    assert rows[4]["exec_time"] == "2026-06-05T19:59:59+00:00"
    assert any("LevelOfDetail=ORDER" in w for w in warnings)


def test_flex_parser_warns_on_unusable_rows(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text(
        '"ClientAccountID","AssetClass","Symbol","DateTime","TradeDate","Quantity","TradePrice",'
        '"IBCommission","Buy/Sell","IBOrderID","IBExecID","LevelOfDetail"\n'
        '"DU1","STK","AAA","garbage","","1","1","0","BUY","1","x.1.01.01","EXECUTION"\n'
        '"DU1","STK","BBB","20260604;100000","20260604","1","1","0","BUY","1","","EXECUTION"\n'
    )
    rows, warnings = br.parse_flex_csv(p)
    assert rows == [] and len(warnings) == 2


def test_import_script_dry_run_writes_nothing_then_apply(tmp_path):
    from scripts import import_flex_executions as imp
    dbp = str(tmp_path / "flex.db")
    out: list[str] = []
    dry = imp.run(str(FIXTURE), dbp, out=out.append)
    assert (dry["parsed"], dry["new"], dry["duplicates"], dry["inserted"]) == (5, 4, 1, 0)
    assert not Path(dbp).exists()                               # dry-run: not even created
    assert any("Dry-run" in line for line in out)
    applied = imp.run(str(FIXTURE), dbp, apply=True, out=out.append)
    assert applied["inserted"] == 4
    again = imp.run(str(FIXTURE), dbp, apply=True, out=out.append)
    assert (again["new"], again["inserted"]) == (0, 0)
    with sqlite3.connect(dbp) as conn:
        assert conn.execute("SELECT COUNT(*), MIN(source), MAX(source) FROM broker_executions"
                            ).fetchone() == (4, "flex_import", "flex_import")


def test_flex_and_api_rows_share_exec_ids(db):
    """A Flex row already imported is a duplicate for the API import."""
    rows, _ = br.parse_flex_csv(FIXTURE)
    db.insert_broker_executions(rows[:1])
    api_row = dict(rows[0], source="ibkr_api")
    assert db.insert_broker_executions([api_row]) == (0, 1)


# ── master-client self-test verdict ────────────────────────────────────────

def test_master_client_verdict():
    from scripts.check_recon_master_client import verdict
    own = {"client_id": 30}
    assert verdict(30, 30, [{"client_id": 1}, own], 1)[0] == 0
    code, text = verdict(30, 30, [own], 1)
    assert code == 1 and "only clientId 30's own fills" in text
    code, text = verdict(30, 30, [], 2)
    assert code == 1 and "master id not set to 30" in text
    assert "INCONCLUSIVE" in verdict(30, 30, [], 0)[1]
    assert "not the master" in verdict(30, 31, [{"client_id": 1}], 1)[1]


# ── EOD hook ───────────────────────────────────────────────────────────────

class TestEodHook:
    _TRADING_DAY = datetime(2026, 12, 1, 22, 45, tzinfo=timezone.utc)

    def _execute_eod(self, recon_side_effect):
        from scheduler.daily_runner import DailyScheduler
        sched = DailyScheduler(full_watchlist=["AAPL"])
        run = sched._run_for_session("EOD")
        calls: list[str] = []
        instant = self._TRADING_DAY

        class _Frozen(datetime):
            @classmethod
            def now(cls, tz=None):
                return instant if tz is None else instant.astimezone(tz)

        async def fake_run_batch(tickers, **kw):
            return {"results": [], "success_count": 0, "fail_count": 0, "elapsed_s": 0.0}

        def recon(**kw):
            calls.append("reconciliation")
            return recon_side_effect()

        with patch("scheduler.daily_runner.run_batch", side_effect=fake_run_batch), \
             patch("scheduler.daily_runner._is_execution_allowed", return_value=(False, "test")), \
             patch.object(DailyScheduler, "_load_us_tickers", return_value=["AAPL"]), \
             patch.object(DailyScheduler, "_claim_session_slot", return_value=True), \
             patch("scheduler.daily_runner.send_eod_summary",
                   side_effect=lambda *a, **k: calls.append("eod_summary")), \
             patch("execution.broker_reconciliation.run_daily_reconciliation", side_effect=recon), \
             patch("scheduler.daily_runner.datetime", _Frozen):
            sched._execute_run(run)
        return calls

    def test_reconciliation_runs_after_the_eod_summary(self):
        ok = br.ReconciliationResult(NOW.date(), "ok")
        assert self._execute_eod(lambda: ok) == ["eod_summary", "reconciliation"]

    def test_crashing_reconciliation_does_not_break_the_session(self, caplog):
        def boom():
            raise RuntimeError("unexpected")
        with caplog.at_level(logging.ERROR):
            calls = self._execute_eod(boom)
        assert calls == ["eod_summary", "reconciliation"]
        assert any("EOD broker reconciliation crashed" in r.message for r in caplog.records)
        assert not any("Scheduler error in EOD" in r.message for r in caplog.records)

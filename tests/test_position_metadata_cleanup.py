"""A4a commit 2 — no orphaned position_metadata rows.

* PositionManager full closes (stop-loss, trailing stop, take-profit)
  delete the row; partial / stuck / rejected exits keep it.
* scripts/cleanup_position_metadata.py lists orphans (dry-run default)
  and deletes them only with --apply.
"""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from monitoring.position_manager import PositionManager
from storage.database import Database

REPO = Path(__file__).resolve().parent.parent


def _meta_tickers(db_path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {r[0] for r in conn.execute("SELECT ticker FROM position_metadata")}
    finally:
        conn.close()


@pytest.fixture
def env(tmp_path):
    db_path = tmp_path / "pm.db"
    db = Database(str(db_path))
    from execution.portfolio_manager import PortfolioManager
    with patch("execution.portfolio_manager._fetch_sector", return_value="Tech"):
        pmgr = PortfolioManager(account_balance=100_000.0, db_path=str(db_path))
        pmgr.register_position("AAPL", "momentum", 200.0)
        pmgr.register_position("MSFT", "pullback", 400.0)
    return db, db_path


def _trader(result):
    trader = MagicMock()
    trader.get_portfolio.return_value = [
        {"ticker": "AAPL", "shares": 10, "avg_price": 200.0}]
    trader.get_trade_history.return_value = [
        {"action": "BUY", "stop_loss": 190.0, "take_profit": 220.0}]
    trader.track_trade.return_value = result
    return trader


FILLED = {"trade_id": 7, "ticker": "AAPL", "action": "SELL", "shares": 10,
          "price": 189.0, "pnl": -110.0}


def _run(db, trader, price, trailing=None):
    pm = PositionManager(trader=trader, db=db)
    if trailing is not None:
        pm._trailing_stops["AAPL"] = trailing
    with patch.object(pm, "_fetch_current_price", return_value=price):
        return pm._check_all_positions()


class TestPositionManagerFullClose:
    def test_stop_loss_clears_metadata(self, env):
        db, path = env
        results = _run(db, _trader(FILLED), 189.0)
        assert results[0]["action"] == "stop_loss"
        assert _meta_tickers(path) == {"MSFT"}

    def test_take_profit_clears_metadata(self, env):
        db, path = env
        results = _run(db, _trader({**FILLED, "price": 221.0}), 221.0)
        assert results[0]["action"] == "take_profit"
        assert _meta_tickers(path) == {"MSFT"}

    def test_trailing_stop_clears_metadata(self, env):
        db, path = env
        results = _run(db, _trader({**FILLED, "price": 204.0}), 204.0, trailing=205.0)
        assert results[0]["action"] == "stop_loss"          # trailing level hit
        assert _meta_tickers(path) == {"MSFT"}


class TestPositionManagerKeepsMetadata:
    def test_partial_exit_keeps_metadata(self, env):
        db, path = env
        partial = {**FILLED, "shares": 4, "partial": True, "filled_shares": 4,
                   "requested_shares": 10, "outcome": "cancelled"}
        results = _run(db, _trader(partial), 189.0)
        assert results[0]["action"] == "stop_loss_partial"
        assert _meta_tickers(path) == {"AAPL", "MSFT"}

    @pytest.mark.parametrize("outcome", ["stuck", "cancelled", "timeout"])
    def test_unfilled_exit_keeps_metadata(self, env, outcome):
        db, path = env
        unfilled = {"trade_id": None, "ticker": "AAPL", "action": "SELL",
                    "shares": 10, "price": 189.0, "skipped": True,
                    "skip_reason": f"IBKR order {outcome}", "outcome": outcome}
        _run(db, _trader(unfilled), 189.0)
        assert _meta_tickers(path) == {"AAPL", "MSFT"}

    def test_clear_failure_never_breaks_the_exit(self, env):
        db, _ = env
        with patch("execution.portfolio_manager.delete_position_meta",
                   side_effect=sqlite3.OperationalError("locked")):
            results = _run(db, _trader(FILLED), 189.0)
        assert results[0]["action"] == "stop_loss"


class TestDeletePositionMeta:
    def test_returns_rows_deleted_and_ignores_case(self, env):
        from execution.portfolio_manager import delete_position_meta
        _, path = env
        assert delete_position_meta(str(path), "aapl") == 1
        assert delete_position_meta(str(path), "AAPL") == 0

    def test_db_without_table_is_a_no_op(self, tmp_path):
        from execution.portfolio_manager import delete_position_meta
        path = tmp_path / "empty.db"
        sqlite3.connect(str(path)).close()
        assert delete_position_meta(str(path), "AAPL") == 0

    def test_coordinator_path_uses_the_same_delete(self, env):
        from execution.portfolio_manager import PortfolioManager
        _, path = env
        PortfolioManager(db_path=str(path)).clear_position_meta("MSFT")
        assert _meta_tickers(path) == {"AAPL"}

    def test_rebuy_after_full_close_gets_fresh_metadata(self, env):
        from execution.portfolio_manager import PortfolioManager
        db, path = env
        _run(db, _trader(FILLED), 189.0)                  # full close
        assert "AAPL" not in _meta_tickers(path)
        with patch("execution.portfolio_manager._fetch_sector", return_value="Tech"):
            PortfolioManager(db_path=str(path)).register_position("AAPL", "pullback", 180.0)
        conn = sqlite3.connect(str(path))
        strategy, price = conn.execute(
            "SELECT strategy, entry_price FROM position_metadata WHERE ticker='AAPL'"
        ).fetchone()
        conn.close()
        assert (strategy, price) == ("pullback", 180.0)


# ── cleanup script ───────────────────────────────────────────────────


def _script():
    spec = importlib.util.spec_from_file_location(
        "cleanup_position_metadata", REPO / "scripts" / "cleanup_position_metadata.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def orphan_db(tmp_path):
    path = tmp_path / "orph.db"
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE portfolio_positions (ticker TEXT PRIMARY KEY, shares INTEGER,
            avg_price REAL, current_value REAL);
        CREATE TABLE position_metadata (ticker TEXT PRIMARY KEY, strategy TEXT,
            sector TEXT, entry_date TEXT, entry_price REAL);
        INSERT INTO portfolio_positions VALUES ('AAPL', 10, 200, 2000);
        INSERT INTO portfolio_positions VALUES ('XOM', 0, 100, 0);
        INSERT INTO position_metadata VALUES ('AAPL', 'momentum', 'Tech', '2026-12-01T14:00:00', 200);
        INSERT INTO position_metadata VALUES ('XOM', 'pullback', 'Energy', '2026-05-26T14:00:00', 105);
        INSERT INTO position_metadata VALUES ('JPM', 'pullback', 'Finance', '2026-05-27T14:00:00', 265);
        """
    )
    conn.commit()
    conn.close()
    return path


class TestCleanupScript:
    def test_dry_run_is_the_default_and_lists_rows(self, orphan_db, capsys):
        rc = _script().main(["--db", str(orphan_db)])
        out = capsys.readouterr().out
        assert rc == 0
        assert "2 orphaned position_metadata row(s)" in out
        assert "XOM" in out and "JPM" in out and "2026-05-26" in out
        assert "Dry run" in out
        assert _meta_tickers(orphan_db) == {"AAPL", "XOM", "JPM"}

    def test_explicit_dry_run_changes_nothing(self, orphan_db):
        assert _script().main(["--db", str(orphan_db), "--dry-run"]) == 0
        assert _meta_tickers(orphan_db) == {"AAPL", "XOM", "JPM"}

    def test_apply_deletes_only_orphans(self, orphan_db, capsys):
        rc = _script().main(["--db", str(orphan_db), "--apply"])
        assert rc == 0
        assert "Deleted 2 row(s)" in capsys.readouterr().out
        assert _meta_tickers(orphan_db) == {"AAPL"}       # zero-share XOM counts as closed

    def test_apply_and_dry_run_are_exclusive(self, orphan_db):
        with pytest.raises(SystemExit):
            _script().main(["--db", str(orphan_db), "--apply", "--dry-run"])

    def test_nothing_to_do(self, orphan_db, capsys):
        _script().main(["--db", str(orphan_db), "--apply"])
        _script().main(["--db", str(orphan_db)])
        assert "No orphaned" in capsys.readouterr().out

    def test_missing_db_is_an_error(self, tmp_path, capsys):
        assert _script().main(["--db", str(tmp_path / "nope.db")]) == 1
        assert "not found" in capsys.readouterr().err

    def test_db_without_metadata_table(self, tmp_path, capsys):
        path = tmp_path / "bare.db"
        sqlite3.connect(str(path)).close()
        assert _script().main(["--db", str(path)]) == 0
        assert "No orphaned" in capsys.readouterr().out

    def test_not_wired_into_any_deploy_or_startup_hook(self):
        hooks = [REPO / "entrypoint.sh", REPO / "Dockerfile", *(REPO / "deployment").rglob("*")]
        for f in hooks:
            if f.is_file():
                assert "cleanup_position_metadata" not in f.read_text(errors="ignore"), f

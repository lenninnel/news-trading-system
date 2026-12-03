"""A1b — no default account balance in manual runs or in the sizing path.

1. main.py / track.py / daily_runner --now: balance from IBKR NetLiquidation,
   else the newest IBKR snapshot < 24 h, else abort; --balance only explicit.
2. daily_runner --now is analysis-only unless --execute.
3. account_balance is a required argument (Coordinator, run_batch,
   run_batch_sync, RiskAgent.calculate_atr_stops).
4. PortfolioManager without a balance refuses every new position.
5. track.py daily summary: portfolio value from the IBKR snapshot.
"""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from execution import account_balance as ab


# ── helpers ───────────────────────────────────────────────────────────


def _db(tmp_path, *, age_hours=None, value=265_000.0, source="ibkr"):
    from storage.database import Database
    db = Database(str(tmp_path / "nb.db"))
    if age_hours is not None:
        ts = datetime.now(timezone.utc) - timedelta(hours=age_hours)
        db.record_account_snapshot(
            net_liquidation=value, total_cash=value, source=source,
            kind="pm", ts=ts.isoformat(),
        )
    return db


def _trader(account=None, exc=None):
    t = MagicMock()
    if exc is not None:
        t.get_account.side_effect = exc
    else:
        t.get_account.return_value = account
    return t


def _resolve(db, trader=None, trader_exc=None, explicit=None):
    factory = MagicMock()
    if trader_exc is not None:
        factory.side_effect = trader_exc
    else:
        factory.return_value = trader
    with patch("storage.database.Database", return_value=db), \
         patch("execution.broker_factory.create_trader", factory):
        result = ab.resolve_manual_account_balance(explicit)
    return result, factory


# ── 1. resolver ───────────────────────────────────────────────────────


class TestResolveManualBalance:
    def test_live_netliquidation_wins(self, tmp_path):
        trader = _trader({"portfolio_value": 271_095.71})
        (value, source), factory = _resolve(_db(tmp_path, age_hours=1, value=1.0), trader)
        assert value == 271_095.71
        assert source == "ibkr:NetLiquidation"
        factory.assert_called_once_with(client_id=ab.MANUAL_BALANCE_CLIENT_ID)
        trader.disconnect.assert_called_once()

    def test_broker_error_uses_fresh_snapshot(self, tmp_path):
        trader = _trader(exc=ConnectionError("socket disconnect"))
        (value, source), _ = _resolve(_db(tmp_path, age_hours=3), trader)
        assert value == 265_000.0
        assert source.startswith("ibkr snapshot")
        trader.disconnect.assert_called_once()

    def test_connect_failure_uses_fresh_snapshot(self, tmp_path):
        (value, _), _ = _resolve(
            _db(tmp_path, age_hours=23.5), trader_exc=ConnectionError("no gateway"))
        assert value == 265_000.0

    def test_zero_netliquidation_uses_fresh_snapshot(self, tmp_path):
        (value, _), _ = _resolve(_db(tmp_path, age_hours=0.1),
                                 _trader({"portfolio_value": 0.0}))
        assert value == 265_000.0

    def test_non_ibkr_trader_without_account_query_uses_snapshot(self, tmp_path):
        paper = object()  # PaperTrader/AlpacaTrader: no get_account()
        (value, _), _ = _resolve(_db(tmp_path, age_hours=2), paper)
        assert value == 265_000.0

    def test_old_snapshot_aborts(self, tmp_path):
        with pytest.raises(ab.AccountBalanceUnavailable) as exc:
            _resolve(_db(tmp_path, age_hours=30), trader_exc=ConnectionError("down"))
        assert "30.0 h old" in str(exc.value) and "down" in str(exc.value)

    def test_no_snapshot_aborts(self, tmp_path):
        with pytest.raises(ab.AccountBalanceUnavailable) as exc:
            _resolve(_db(tmp_path), trader_exc=ConnectionError("down"))
        assert "no account_snapshots row" in str(exc.value)

    def test_snapshot_of_another_source_is_not_trusted(self, tmp_path):
        with pytest.raises(ab.AccountBalanceUnavailable):
            _resolve(_db(tmp_path, age_hours=1, source="manual"),
                     trader_exc=ConnectionError("down"))

    def test_explicit_balance_skips_the_broker(self, tmp_path):
        (value, source), factory = _resolve(_db(tmp_path), explicit=25_000.0)
        assert value == 25_000.0
        assert "explicit" in source
        factory.assert_not_called()

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_explicit_balance_must_be_positive(self, tmp_path, bad):
        with pytest.raises(ab.AccountBalanceUnavailable):
            _resolve(_db(tmp_path), explicit=bad)

    def test_balance_or_exit_exits_2_with_a_clear_message(self, capsys):
        with patch.object(ab, "resolve_manual_account_balance",
                          side_effect=ab.AccountBalanceUnavailable("why")):
            with pytest.raises(SystemExit) as exc:
                ab.balance_or_exit(None)
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "no account balance" in err and "why" in err and "--balance" in err


# ── 1+2. CLIs ─────────────────────────────────────────────────────────


def _batch():
    return {"results": [], "elapsed_s": 0.0, "success_count": 0, "fail_count": 0}


class TestDailyRunnerNow:
    def _main(self, argv, balance=(271_095.71, "ibkr:NetLiquidation")):
        import scheduler.daily_runner as runner
        captured = {}

        async def fake_run_batch(tickers, **kwargs):
            captured.update(kwargs)
            return _batch()

        resolver = MagicMock(return_value=balance)
        with patch.object(runner, "run_batch", fake_run_batch), \
             patch.object(runner, "balance_or_exit", resolver):
            runner.main(argv)
        return captured, resolver

    def test_parser_has_no_balance_default(self):
        from scheduler.daily_runner import _parse_args
        assert _parse_args(["--now"]).balance is None

    def test_now_resolves_the_balance_and_is_analysis_only(self):
        captured, resolver = self._main(["--now", "--watchlist", "AAPL"])
        resolver.assert_called_once_with(None)
        assert captured["account_balance"] == 271_095.71
        assert captured["execute"] is False

    def test_execute_is_an_explicit_opt_in(self):
        captured, _ = self._main(["--now", "--watchlist", "AAPL", "--execute"])
        assert captured["execute"] is True

    def test_no_execute_still_accepted(self):
        captured, _ = self._main(["--now", "--watchlist", "AAPL", "--no-execute"])
        assert captured["execute"] is False

    def test_execute_and_no_execute_conflict(self):
        from scheduler.daily_runner import _parse_args
        with pytest.raises(SystemExit):
            _parse_args(["--now", "--execute", "--no-execute"])

    def test_explicit_balance_is_passed_to_the_resolver(self):
        captured, resolver = self._main(
            ["--now", "--watchlist", "AAPL", "--balance", "50000"],
            balance=(50_000.0, "--balance (explicit)"))
        resolver.assert_called_once_with(50_000.0)
        assert captured["account_balance"] == 50_000.0

    def test_without_balance_the_run_aborts_before_any_batch(self, tmp_path):
        import scheduler.daily_runner as runner
        run_batch = AsyncMock()
        with patch.object(runner, "run_batch", run_batch), \
             patch("storage.database.Database", return_value=_db(tmp_path)), \
             patch("execution.broker_factory.create_trader",
                   side_effect=ConnectionError("no gateway")):
            with pytest.raises(SystemExit) as exc:
                runner.main(["--now", "--watchlist", "AAPL", "--execute"])
        assert exc.value.code == 2
        run_batch.assert_not_called()

    def test_help_text_names_the_new_behaviour(self, capsys):
        from scheduler.daily_runner import _parse_args
        with pytest.raises(SystemExit):
            _parse_args(["--help"])
        text = capsys.readouterr().out
        assert "10000" not in text
        assert "--execute" in text and "NetLiquidation" in text


class TestTrackCli:
    def _main(self, argv, balance=(271_095.71, "ibkr:NetLiquidation")):
        import track
        captured = {}

        async def fake_run_batch(tickers, **kwargs):
            captured.update(kwargs)
            return _batch()

        resolver = MagicMock(return_value=balance)
        with patch.object(track, "run_batch", fake_run_batch), \
             patch.object(track, "balance_or_exit", resolver):
            track.main(argv)
        return captured, resolver

    def test_parser_has_no_balance_default(self):
        import track
        assert track._parse_args([]).balance is None

    def test_balance_comes_from_the_resolver(self):
        captured, resolver = self._main(["--watchlist", "AAPL", "--no-execute"])
        resolver.assert_called_once_with(None)
        assert captured["account_balance"] == 271_095.71

    def test_without_balance_track_aborts(self, tmp_path):
        import track
        run_batch = AsyncMock()
        with patch.object(track, "run_batch", run_batch), \
             patch("storage.database.Database", return_value=_db(tmp_path)), \
             patch("execution.broker_factory.create_trader",
                   side_effect=ConnectionError("no gateway")):
            with pytest.raises(SystemExit) as exc:
                track.main(["--watchlist", "AAPL"])
        assert exc.value.code == 2
        run_batch.assert_not_called()


class TestMainCli:
    def _run(self, argv, balance=(271_095.71, "ibkr:NetLiquidation")):
        import main as main_mod
        coord = MagicMock()
        resolver = MagicMock(return_value=balance)
        with patch.object(sys, "argv", ["main.py", *argv]), \
             patch.object(main_mod, "validate_api_keys"), \
             patch.object(main_mod, "get_trading_mode", return_value="ibkr_paper"), \
             patch.object(main_mod, "Coordinator", return_value=coord), \
             patch.object(main_mod, "print_combined_report"), \
             patch.object(main_mod, "print_sentiment_report"), \
             patch.object(main_mod, "balance_or_exit", resolver):
            main_mod.main()
        return coord, resolver

    def test_combined_sizes_on_the_resolved_balance(self):
        coord, resolver = self._run(["AAPL"])
        resolver.assert_called_once_with(None)
        kwargs = coord.run_combined.call_args.kwargs
        assert kwargs["account_balance"] == 271_095.71
        assert kwargs["execute"] is False
        coord._portfolio_manager.set_account_balance.assert_called_once_with(271_095.71)

    def test_explicit_balance(self):
        coord, resolver = self._run(["AAPL", "--balance", "25000", "--execute"],
                                    balance=(25_000.0, "--balance (explicit)"))
        resolver.assert_called_once_with(25_000.0)
        assert coord.run_combined.call_args.kwargs["account_balance"] == 25_000.0
        assert coord.run_combined.call_args.kwargs["execute"] is True

    def test_single_agent_modes_need_no_balance(self):
        coord, resolver = self._run(["AAPL", "--agent", "sentiment"])
        resolver.assert_not_called()

    def test_without_balance_main_aborts(self, tmp_path):
        import main as main_mod
        coord = MagicMock()
        with patch.object(sys, "argv", ["main.py", "AAPL", "--execute"]), \
             patch.object(main_mod, "validate_api_keys"), \
             patch.object(main_mod, "get_trading_mode", return_value="ibkr_paper"), \
             patch.object(main_mod, "Coordinator", return_value=coord), \
             patch("storage.database.Database", return_value=_db(tmp_path)), \
             patch("execution.broker_factory.create_trader",
                   side_effect=ConnectionError("no gateway")):
            with pytest.raises(SystemExit) as exc:
                main_mod.main()
        assert exc.value.code == 2
        coord.run_combined.assert_not_called()


# ── 3. required arguments ─────────────────────────────────────────────


def _required(func):
    param = inspect.signature(func).parameters["account_balance"]
    return param.default is inspect.Parameter.empty


class TestAccountBalanceIsRequired:
    @pytest.mark.parametrize("name", [
        "run_combined", "analyse_ticker_async",
        "_run_pead_only_async", "_execute_forward_signals_async",
    ])
    def test_coordinator_methods(self, name):
        from orchestrator.coordinator import Coordinator
        assert _required(getattr(Coordinator, name))

    def test_run_batch_and_run_batch_sync(self):
        from scheduler.daily_runner import run_batch, run_batch_sync
        assert _required(run_batch)
        assert _required(run_batch_sync)

    def test_run_batch_without_balance_is_a_type_error(self):
        from scheduler.daily_runner import run_batch
        with pytest.raises(TypeError):
            asyncio.run(run_batch(["AAPL"], execute=False))

    def test_calculate_atr_stops(self):
        from agents.risk_agent import RiskAgent
        assert _required(RiskAgent.calculate_atr_stops)
        agent = RiskAgent.__new__(RiskAgent)
        with pytest.raises(TypeError):
            agent.calculate_atr_stops("AAPL", 100.0)

    def test_no_ten_thousand_default_left_in_the_sizing_path(self):
        import agents.risk_agent
        import execution.portfolio_manager
        import main
        import orchestrator.coordinator
        import scheduler.daily_runner
        import track
        for mod in (agents.risk_agent, execution.portfolio_manager, main,
                    orchestrator.coordinator, scheduler.daily_runner, track):
            src = inspect.getsource(mod)
            assert "= 10_000.0" not in src, mod.__name__
            assert "default=10_000.0" not in src, mod.__name__


# ── 4. PortfolioManager ──────────────────────────────────────────────


class TestPortfolioManagerWithoutBalance:
    def _pm(self, tmp_path, **kwargs):
        from execution.portfolio_manager import PortfolioManager
        return PortfolioManager(db_path=str(tmp_path / "pm.db"), **kwargs)

    def _violations(self, tmp_path):
        conn = sqlite3.connect(str(tmp_path / "pm.db"))
        rows = conn.execute(
            "SELECT ticker, violation_type FROM portfolio_violations").fetchall()
        conn.close()
        return rows

    def test_no_placeholder_default(self):
        from execution.portfolio_manager import PortfolioManager
        default = inspect.signature(PortfolioManager.__init__).parameters[
            "account_balance"].default
        assert default is None

    def test_refuses_buys_until_a_balance_is_set(self, tmp_path):
        pm = self._pm(tmp_path)
        with patch("execution.portfolio_manager._fetch_sector", return_value="Tech"):
            allowed, reason = pm.can_add_position("AAPL", "momentum", 5_000.0)
            assert allowed is False
            assert "no account balance" in reason
            pm.set_account_balance(271_095.71)
            assert pm.can_add_position("AAPL", "momentum", 5_000.0)[0] is True
        assert ("AAPL", "balance_unavailable") in self._violations(tmp_path)

    @pytest.mark.parametrize("bad", [0.0, -5.0])
    def test_non_positive_balance_counts_as_unset(self, tmp_path, bad):
        pm = self._pm(tmp_path, account_balance=bad)
        pm.set_account_balance(bad)
        with patch("execution.portfolio_manager._fetch_sector", return_value="Tech"):
            assert pm.can_add_position("AAPL", "momentum", 5_000.0)[0] is False

    def test_constructor_balance_allows_buys(self, tmp_path):
        pm = self._pm(tmp_path, account_balance=100_000.0)
        with patch("execution.portfolio_manager._fetch_sector", return_value="Tech"):
            assert pm.can_add_position("AAPL", "momentum", 5_000.0)[0] is True

    def test_reports_still_work_without_balance(self, tmp_path):
        cap = self._pm(tmp_path).capacity_summary()
        assert cap["deploy_max_usd"] == 0.0
        assert cap["deployed_pct"] == 0.0

    def test_coordinator_portfolio_manager_starts_without_balance(self):
        from orchestrator.coordinator import Coordinator
        src = inspect.getsource(Coordinator.__init__)
        assert "PortfolioManager()" in src  # no balance argument
        from execution.portfolio_manager import PortfolioManager
        with patch.object(PortfolioManager, "_init_meta_schema"):
            assert PortfolioManager(db_path=":memory:")._balance == 0.0


# ── 5. track.py daily summary ────────────────────────────────────────


class TestTrackDailySummary:
    def _summary(self, db, results):
        import track
        tg = MagicMock()
        batch = {"results": results, "success_count": len(results), "fail_count": 0}
        with patch("storage.database.Database", return_value=db):
            track._send_notifications(tg, batch, [r["ticker"] for r in results])
        return tg.send_daily_summary.call_args.kwargs

    def test_portfolio_value_is_the_ibkr_snapshot_not_the_sizing_balance(self, tmp_path):
        db = _db(tmp_path, age_hours=1, value=271_095.71)
        kwargs = self._summary(db, [{
            "ticker": "AAPL", "combined_signal": "HOLD", "confidence": 0.1,
            "account_balance": 25_000.0,   # explicit --balance used for sizing
        }])
        assert kwargs["portfolio_value"] == 271_095.71
        assert kwargs["portfolio_as_of"]

    def test_without_snapshot_the_value_is_unknown(self, tmp_path):
        kwargs = self._summary(_db(tmp_path), [{
            "ticker": "AAPL", "combined_signal": "HOLD", "confidence": 0.1,
            "account_balance": 10_000.0,
        }])
        assert kwargs["portfolio_value"] is None

    def test_other_source_snapshot_is_ignored(self, tmp_path):
        kwargs = self._summary(_db(tmp_path, age_hours=1, source="manual"), [{
            "ticker": "AAPL", "combined_signal": "HOLD", "confidence": 0.1,
        }])
        assert kwargs["portfolio_value"] is None

    def test_telegram_renders_value_and_unknown(self):
        from notifications.telegram_bot import TelegramNotifier
        tg = TelegramNotifier(bot_token="x", chat_id="y")
        with patch.object(tg, "_send") as send:
            tg.send_daily_summary(
                signals_count=1, trades_count=0, portfolio_value=271_095.71,
                portfolio_as_of="2026-12-03T15:00", results=[], errors=[],
                status="success",
            )
            tg.send_daily_summary(
                signals_count=1, trades_count=0, portfolio_value=None,
                results=[], errors=[], status="success",
            )
        first, second = (c.args[0] for c in send.call_args_list)
        assert "$271,095.71" in first and "2026-12-03T15:00" in first
        value_line = next(l for l in second.splitlines() if "Portfolio value" in l)
        assert "unavailable" in value_line and "$" not in value_line

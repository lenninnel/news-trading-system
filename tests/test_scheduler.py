"""
Tests for the DailyScheduler daemon.

Covers: run time calculation, weekend skipping, session detection,
and EOD summary formatting.
"""

import asyncio
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from scheduler.daily_runner import (
    SCHEDULE,
    DailyScheduler,
    run_batch,
    send_eod_summary,
)


@pytest.fixture
def scheduler():
    return DailyScheduler(full_watchlist=["AAPL", "MSFT", "META"])


# ── next_run_time ─────────────────────────────────────────────────────


class TestNextRunTime:
    def test_before_first_run_returns_xetra_pre(self, scheduler):
        """Monday 05:00 UTC → next run is XETRA_PRE at 08:45 Berlin.
        2026-03-16 Berlin is still on CET (UTC+1) → 07:45 UTC."""
        monday_5am = datetime(2026, 3, 16, 5, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=monday_5am)
        assert nrt.hour == 7
        assert nrt.minute == 45
        assert nrt.day == 16

    def test_between_runs_returns_next(self, scheduler):
        """Monday 10:00 UTC → next run is PREMARKET_SCAN at 13:00."""
        monday_10am = datetime(2026, 3, 16, 10, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=monday_10am)
        assert nrt.hour == 13
        assert nrt.minute == 0

    def test_after_midday_returns_eod(self, scheduler):
        """Monday 20:00 UTC → next run is EOD at 22:45 (after the 22:30 ingest)."""
        monday_8pm = datetime(2026, 3, 16, 20, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=monday_8pm)
        assert nrt.hour == 22
        assert nrt.minute == 45

    def test_after_last_run_returns_next_day(self, scheduler):
        """Monday 23:00 UTC → next run is Tuesday XETRA_PRE 08:45 CET (07:45 UTC)."""
        monday_late = datetime(2026, 3, 16, 23, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=monday_late)
        assert nrt.weekday() == 1  # Tuesday
        assert nrt.hour == 7
        assert nrt.minute == 45

    def test_all_eight_runs_fire_on_weekday(self, scheduler):
        """Starting from Monday 00:00, iterating should hit all 8 run times
        (7 session runs + the D9 PREMARKET_SCAN at 13:00).

        2026-03-16 sits in the March gap week: New York is already on EDT
        (UTC-4, since 08.03.), Berlin still on CET (UTC+1, until 29.03.)."""
        t = datetime(2026, 3, 16, 0, 0, 0, tzinfo=timezone.utc)
        run_hours = []
        for _ in range(8):
            t = scheduler.next_run_time(after=t)
            run_hours.append((t.hour, t.minute))
            t = t.replace(second=1)
        assert run_hours == [
            (7, 45), (8, 0), (13, 0), (13, 15), (13, 45),
            (14, 30), (18, 0), (22, 45),
        ]


# ── Weekend skip ──────────────────────────────────────────────────────


class TestWeekendSkip:
    def test_friday_after_eod_runs_sunday_sector_correlation(self, scheduler):
        """Friday 23:00 UTC → next run is the Sunday sector-correlation job at 06:00."""
        # 2026-03-20 is a Friday
        friday_late = datetime(2026, 3, 20, 23, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=friday_late)
        assert nrt.weekday() == 6  # Sunday
        assert nrt.day == 22
        assert nrt.hour == 6
        assert nrt.minute == 0

    def test_saturday_runs_sunday_sector_correlation(self, scheduler):
        """Saturday 12:00 UTC → next run is the Sunday sector-correlation job at 06:00."""
        saturday = datetime(2026, 3, 21, 12, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=saturday)
        assert nrt.weekday() == 6  # Sunday
        assert nrt.hour == 6
        assert nrt.minute == 0

    def test_sunday_after_weekly_skips_to_monday(self, scheduler):
        """Sunday 18:00 UTC → next run is Monday XETRA_PRE at 08:45 CET (07:45 UTC)."""
        sunday = datetime(2026, 3, 22, 18, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=sunday)
        assert nrt.weekday() == 0
        assert nrt.hour == 7
        assert nrt.minute == 45


# ── current_session ───────────────────────────────────────────────────


class TestCurrentSession:
    def _session_at(self, scheduler, dt):
        with patch("scheduler.daily_runner.datetime") as mock_dt:
            mock_dt.now.return_value = dt
            mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
            return scheduler.current_session()

    def test_before_trading_is_closed(self, scheduler):
        dt = datetime(2026, 3, 16, 5, 0, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "CLOSED"

    def test_before_xetra_pre_is_closed(self, scheduler):
        # 06:50 UTC = 07:50 CET: XETRA_PRE (08:45 Berlin) has not started.
        dt = datetime(2026, 3, 16, 6, 50, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "CLOSED"

    def test_xetra_pre_session(self, scheduler):
        dt = datetime(2026, 3, 16, 7, 50, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "XETRA_PRE"

    def test_xetra_session(self, scheduler):
        dt = datetime(2026, 3, 16, 8, 0, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "XETRA_OPEN"

    def test_us_pre_session(self, scheduler):
        dt = datetime(2026, 3, 16, 13, 30, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "US_PRE"

    def test_us_open_session(self, scheduler):
        dt = datetime(2026, 3, 16, 15, 0, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "US_OPEN"

    def test_midday_session(self, scheduler):
        dt = datetime(2026, 3, 16, 19, 0, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "MIDDAY"

    def test_eod_session(self, scheduler):
        dt = datetime(2026, 3, 16, 22, 50, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "EOD"

    def test_between_ingest_and_eod_is_still_midday(self, scheduler):
        """22:35 UTC: ingest done, EOD not yet fired → the window is open
        and the last started session is MIDDAY (startup-run semantics)."""
        dt = datetime(2026, 3, 16, 22, 35, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "MIDDAY"

    def test_after_close_is_closed(self, scheduler):
        dt = datetime(2026, 3, 16, 23, 5, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "CLOSED"

    def test_weekend_is_closed(self, scheduler):
        dt = datetime(2026, 3, 21, 14, 0, 0, tzinfo=timezone.utc)  # Saturday
        assert self._session_at(scheduler, dt) == "CLOSED"


# ── seconds_until_next_run ────────────────────────────────────────────


class TestSecondsUntilNextRun:
    def test_returns_positive(self, scheduler):
        assert scheduler.seconds_until_next_run() >= 0

    def test_consistent_with_next_run_time(self, scheduler):
        secs = scheduler.seconds_until_next_run()
        nrt = scheduler.next_run_time()
        delta = (nrt - datetime.now(timezone.utc)).total_seconds()
        assert abs(secs - delta) < 2  # allow 2s tolerance


# ── EOD summary formatting ────────────────────────────────────────────


class TestEodSummary:
    """The account value and the percentage base come from the newest IBKR
    account snapshot — never from a configured or hardcoded balance."""

    _BATCH = {
        "results": [
            {
                "ticker": "AAPL",
                "combined_signal": "STRONG BUY",
                "confidence": 0.72,
                "execution": {"trade_id": 1},
                "account_balance": 10000,
            },
            {
                "ticker": "MSFT",
                "combined_signal": "HOLD",
                "confidence": 0.25,
                "execution": {},
                "account_balance": 10000,
            },
            None,
        ],
        "success_count": 2,
        "fail_count": 1,
        "elapsed_s": 120.0,
    }

    @pytest.fixture
    def db(self, tmp_path):
        """Throwaway DB with one open position: +$1,000 unrealized."""
        from storage.database import Database
        db = Database(str(tmp_path / "eod.db"))
        db.set_portfolio_position(
            ticker="AAPL", shares=100, avg_price=100.0, current_value=11_000.0,
        )
        return db

    def _send(self, db):
        tg = MagicMock()
        with patch("storage.database.Database", return_value=db):
            send_eod_summary(tg, self._BATCH, ["AAPL", "MSFT", "NVDA"])
        tg._send.assert_called_once()
        return tg._send.call_args[0][0]

    @staticmethod
    def _portfolio_line(msg):
        return next(line for line in msg.splitlines() if "Portfolio" in line)

    def test_sends_formatted_message(self, db):
        """send_eod_summary calls tg._send with the expected structure."""
        db.record_account_snapshot(
            net_liquidation=200_000.0, prev_day_equity=100_000.0, kind="eod",
        )
        msg = self._send(db)
        assert "EOD Summary" in msg
        assert "Portfolio" in msg
        assert "Trades today" in msg
        assert "AAPL STRONG BUY" in msg

    def test_with_snapshot_uses_netliq_and_prev_day_equity(self, db):
        """Portfolio = NetLiquidation; daily % against the previous close."""
        db.record_account_snapshot(
            net_liquidation=200_000.0, prev_day_equity=100_000.0, kind="eod",
        )
        line = self._portfolio_line(self._send(db))
        assert "$200,000" in line
        assert "+$1,000 today" in line
        assert "+1.00%" in line                 # 1,000 / 100,000
        assert "snapshot from" not in line      # fresh snapshot, no stale tag

    def test_with_snapshot_without_prev_day_equity_uses_netliq_as_base(self, db):
        db.record_account_snapshot(net_liquidation=200_000.0, kind="eod")
        line = self._portfolio_line(self._send(db))
        assert "$200,000" in line
        assert "+0.50%" in line                 # 1,000 / 200,000

    def test_newest_ibkr_snapshot_wins_over_other_sources(self, db):
        db.record_account_snapshot(
            net_liquidation=200_000.0, prev_day_equity=100_000.0, kind="eod",
            ts=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
        )
        db.record_account_snapshot(net_liquidation=5.0, source="manual")
        assert "$200,000" in self._portfolio_line(self._send(db))

    def test_old_snapshot_is_labelled_with_its_date(self, db):
        db.record_account_snapshot(
            net_liquidation=200_000.0, prev_day_equity=100_000.0, kind="eod",
            ts="2026-10-09T22:45:00+00:00",
        )
        line = self._portfolio_line(self._send(db))
        assert "$200,000" in line
        assert "snapshot from 2026-10-09T22:45" in line

    def test_without_snapshot_no_percentage_but_a_hint(self, db):
        """No snapshot → no invented base: the line says so, without a %."""
        msg = self._send(db)
        line = self._portfolio_line(msg)
        assert "no IBKR account snapshot" in line
        assert "+$1,000 today" in line
        assert "%" not in line.replace("no % without a base", "")
        assert "98,412" not in msg
        assert "Trades today" in msg            # rest of the summary intact

    def test_no_crash_without_telegram(self):
        """send_eod_summary(None, ...) does nothing."""
        send_eod_summary(None, {"results": [], "fail_count": 0}, [])


# ── Schedule constants ────────────────────────────────────────────────


class TestScheduleConstants:
    def test_eight_runs_defined(self):
        # 7 ticker-batch sessions + D9 PREMARKET_SCAN (scanner)
        assert len(SCHEDULE) == 8

    def test_run_names(self):
        names = [r["name"] for r in SCHEDULE]
        assert names == [
            "XETRA_PRE", "XETRA_OPEN", "PREMARKET_SCAN", "US_PRE",
            "PEAD_OPEN", "US_OPEN", "MIDDAY", "EOD",
        ]

    def test_runs_are_chronological(self):
        minutes = [r["hour"] * 60 + r["minute"] for r in SCHEDULE]
        assert minutes == sorted(minutes)

    def test_eod_is_last_run(self):
        assert SCHEDULE[-1]["eod"] is True
        assert all(not r["eod"] for r in SCHEDULE[:-1])

    def test_pre_sessions_types(self):
        """US_PRE runs full pipeline (signal); XETRA_PRE is lightweight (pre_signal)."""
        pre_sessions = {r["name"]: r for r in SCHEDULE if r["name"].endswith("_PRE")}
        assert len(pre_sessions) == 2
        assert pre_sessions["XETRA_PRE"]["session_type"] == "pre_signal"
        assert pre_sessions["US_PRE"]["session_type"] == "signal"


# ── XETRA ticker filtering ──────────────────────────────────────────


class TestXetraTickerFiltering:
    """XETRA tickers must only appear in XETRA_OPEN, never in US sessions.

    XETRA tickers were removed from the live watchlist on 2026-04-09. The
    scheduler routing logic still needs to work in case they are re-added,
    so these tests stub the loaders to inject XETRA + US tickers explicitly.

    The clock is pinned: ``_execute_run`` asks ``_session_allowed_today``
    (config.sessions.session_runs_on) for *today*. On the system clock these
    tests failed on weekends (every session "weekend"), on NYSE holidays
    (US sessions) and on early-close days (MIDDAY) — run_batch was never
    called and the captured ticker list stayed None.
    """

    _STUB_US = ["NVDA", "META", "JPM"]
    _STUB_XETRA = ["SAP.XETRA", "SIE.XETRA"]
    # Tuesday, regular US + XETRA trading day, no early close.
    _TRADING_DAY = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    _SATURDAY = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)

    @pytest.fixture
    def mixed_scheduler(self):
        """Scheduler whose full watchlist includes both US and XETRA tickers."""
        return DailyScheduler(
            full_watchlist=self._STUB_US + self._STUB_XETRA
        )

    @staticmethod
    def _frozen_datetime(instant):
        """``datetime`` stand-in for scheduler.daily_runner whose now() is fixed."""
        class _Frozen(datetime):
            @classmethod
            def now(cls, tz=None):
                return instant if tz is None else instant.astimezone(tz)
        return _Frozen

    def _captured_tickers(self, scheduler, session_name, now=None):
        """Execute a session at ``now`` (default: a regular Tuesday) and
        return the ticker list passed to run_batch (None if it was skipped)."""
        run = scheduler._run_for_session(session_name)
        assert run is not None, f"No schedule entry for {session_name}"
        captured = {}

        async def fake_run_batch(tickers, **kwargs):
            captured["tickers"] = list(tickers)
            return {
                "results": [],
                "success_count": 0,
                "fail_count": 0,
                "elapsed_s": 0.0,
            }

        with patch("scheduler.daily_runner.run_batch", side_effect=fake_run_batch), \
             patch("scheduler.daily_runner._is_execution_allowed", return_value=(False, "test")), \
             patch.object(DailyScheduler, "_load_us_tickers", return_value=list(self._STUB_US)), \
             patch.object(DailyScheduler, "_load_xetra_tickers", return_value=list(self._STUB_XETRA)), \
             patch.object(DailyScheduler, "_claim_session_slot", return_value=True), \
             patch("scheduler.daily_runner.datetime",
                   self._frozen_datetime(now or self._TRADING_DAY)):
            scheduler._execute_run(run)

        return captured.get("tickers")

    def test_clock_is_pinned_weekend_would_skip(self, mixed_scheduler):
        """Guard against regressing to the system clock: the same run on a
        Saturday is skipped by the calendar, on the pinned Tuesday it runs."""
        assert self._captured_tickers(mixed_scheduler, "US_OPEN", now=self._SATURDAY) is None
        assert self._captured_tickers(mixed_scheduler, "US_OPEN") is not None

    def test_xetra_pre_includes_xetra_tickers(self, mixed_scheduler):
        tickers = self._captured_tickers(mixed_scheduler, "XETRA_PRE")
        assert "SAP.XETRA" in tickers
        assert "SIE.XETRA" in tickers

    def test_xetra_open_includes_xetra_tickers(self, mixed_scheduler):
        tickers = self._captured_tickers(mixed_scheduler, "XETRA_OPEN")
        assert "SAP.XETRA" in tickers
        assert "SIE.XETRA" in tickers

    def test_us_pre_excludes_xetra_tickers(self, mixed_scheduler):
        tickers = self._captured_tickers(mixed_scheduler, "US_PRE")
        assert "NVDA" in tickers
        assert "SAP.XETRA" not in tickers

    def test_us_open_excludes_xetra_tickers(self, mixed_scheduler):
        tickers = self._captured_tickers(mixed_scheduler, "US_OPEN")
        assert "NVDA" in tickers
        assert "META" in tickers
        assert "SAP.XETRA" not in tickers
        assert "SIE.XETRA" not in tickers

    def test_midday_excludes_xetra_tickers(self, mixed_scheduler):
        tickers = self._captured_tickers(mixed_scheduler, "MIDDAY")
        assert "NVDA" in tickers
        assert "SAP.XETRA" not in tickers
        assert "SIE.XETRA" not in tickers

    def test_eod_excludes_xetra_tickers(self, mixed_scheduler):
        tickers = self._captured_tickers(mixed_scheduler, "EOD")
        assert "NVDA" in tickers
        assert "SAP.XETRA" not in tickers
        assert "SIE.XETRA" not in tickers


# ── Slot-claim idempotency (deploy-overlap protection) ───────────────


class TestSessionSlotClaim:
    """The daemon must not let the same session fire twice on the same UTC day.

    On Railway a rolling deploy can leave the old container alive while the
    new one starts; both daemons would otherwise call _execute_run for the
    same session and fire two batches with two different watchlist.yaml
    contents (each baked into its own image). The slot claim sits in the
    shared SQLite DB so the second caller sees the row already exists.
    """

    @pytest.fixture
    def isolated_db(self, tmp_path, monkeypatch):
        """Point _resolve_db_path at a throwaway file."""
        db_file = tmp_path / "slot_claim.db"
        monkeypatch.setattr(
            "storage.database._resolve_db_path",
            lambda default=None: str(db_file),
        )
        return db_file

    def test_first_claim_returns_true(self, isolated_db):
        assert DailyScheduler._claim_session_slot("US_OPEN") is True

    def test_second_claim_same_day_returns_false(self, isolated_db):
        assert DailyScheduler._claim_session_slot("US_OPEN") is True
        assert DailyScheduler._claim_session_slot("US_OPEN") is False

    def test_different_sessions_independent(self, isolated_db):
        assert DailyScheduler._claim_session_slot("US_OPEN") is True
        assert DailyScheduler._claim_session_slot("MIDDAY") is True
        assert DailyScheduler._claim_session_slot("EOD") is True

    def test_failure_to_open_db_fails_open(self, monkeypatch):
        """If we cannot reach the DB, the slot claim must NOT block real runs."""
        def boom(*a, **kw):
            raise RuntimeError("simulated DB outage")
        monkeypatch.setattr(
            "storage.database._resolve_db_path",
            lambda default=None: "/no/such/path/forbidden.db",
        )
        monkeypatch.setattr("sqlite3.connect", boom)
        assert DailyScheduler._claim_session_slot("US_OPEN") is True

    def test_execute_run_skips_when_claim_lost(self):
        """_execute_run must early-return when the claim returns False."""
        sched = DailyScheduler(full_watchlist=["NVDA", "META"])
        run = {
            "name": "US_OPEN",
            "hour": 14,
            "minute": 30,
            "tickers": None,
            "workers": 3,
            "eod": False,
            "session_type": "execution",
        }
        with patch.object(DailyScheduler, "_claim_session_slot", return_value=False), \
             patch("scheduler.daily_runner.run_batch") as mock_run_batch:
            sched._execute_run(run)
        mock_run_batch.assert_not_called()


# ── NYSE holidays / early closes (config/sessions.py, 2026-09-23) ──────


class TestHolidayCalendar:
    """Labor Day 2026-09-07 fired all eight sessions on a closed market.
    US sessions now exist only on US trading days and before the NY close;
    XETRA sessions stay on the weekday rule."""

    def _session_at(self, scheduler, dt):
        with patch("scheduler.daily_runner.datetime") as mock_dt:
            mock_dt.now.return_value = dt
            mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
            return scheduler.current_session()

    def test_next_run_over_labor_day_weekend_is_monday_xetra(self, scheduler):
        friday_late = datetime(2026, 9, 4, 23, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=friday_late)
        # Sunday 06:00 weekly job fires first, then Monday's XETRA sessions.
        assert nrt == datetime(2026, 9, 6, 6, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=nrt)
        assert nrt == datetime(2026, 9, 7, 6, 45, tzinfo=timezone.utc)
        assert scheduler._run_for_time(nrt)["name"] == "XETRA_PRE"

    def test_no_us_session_fires_on_labor_day(self, scheduler):
        after_xetra = datetime(2026, 9, 7, 7, 0, 0, tzinfo=timezone.utc)
        nrt = scheduler.next_run_time(after=after_xetra)
        assert nrt == datetime(2026, 9, 8, 6, 45, tzinfo=timezone.utc)   # Tuesday XETRA_PRE
        for hour, minute in ((13, 0), (13, 15), (13, 45), (14, 30), (18, 0), (22, 45)):
            assert scheduler._run_for_time(
                datetime(2026, 9, 7, hour, minute, tzinfo=timezone.utc)) is None

    def test_early_close_skips_midday_only(self, scheduler):
        # Friday after Thanksgiving 2026 (EST): MIDDAY 14:00 ET = 19:00 UTC,
        # after the 13:00 ET close; US_OPEN 10:30 ET = 15:30 UTC.
        assert scheduler._run_for_time(datetime(2026, 11, 27, 19, 0, tzinfo=timezone.utc)) is None
        assert scheduler._run_for_time(datetime(2026, 11, 27, 15, 30, tzinfo=timezone.utc))["name"] == "US_OPEN"
        assert scheduler._run_for_time(datetime(2026, 11, 27, 22, 45, tzinfo=timezone.utc))["name"] == "EOD"
        nrt = scheduler.next_run_time(after=datetime(2026, 11, 27, 15, 31, tzinfo=timezone.utc))
        assert nrt == datetime(2026, 11, 27, 22, 45, tzinfo=timezone.utc)

    def test_startup_session_on_labor_day_is_xetra_not_us(self, scheduler):
        # 15:00 UTC on Labor Day: the clock says US_OPEN, the calendar says
        # only XETRA_OPEN existed today → a startup run must not fire US_OPEN.
        dt = datetime(2026, 9, 7, 15, 0, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "XETRA_OPEN"
        dt = datetime(2026, 9, 8, 15, 0, 0, tzinfo=timezone.utc)
        assert self._session_at(scheduler, dt) == "US_OPEN"

    def test_execute_run_guard_skips_us_session_on_holiday(self):
        sched = DailyScheduler(full_watchlist=["NVDA", "META"])
        run = next(r for r in SCHEDULE if r["name"] == "US_OPEN")
        labor_day = datetime(2026, 9, 7, 14, 30, tzinfo=timezone.utc)
        with patch("scheduler.daily_runner.datetime") as mock_dt, \
             patch.object(DailyScheduler, "_claim_session_slot") as claim, \
             patch("scheduler.daily_runner.run_batch") as mock_run_batch:
            mock_dt.now.return_value = labor_day
            mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
            sched._execute_run(run)
        claim.assert_not_called()          # no session_runs row, no pollution
        mock_run_batch.assert_not_called()

    def test_execute_run_guard_lets_xetra_through_on_us_holiday(self):
        sched = DailyScheduler(full_watchlist=["NVDA", "META"])
        run = next(r for r in SCHEDULE if r["name"] == "XETRA_OPEN")
        labor_day = datetime(2026, 9, 7, 7, 0, tzinfo=timezone.utc)
        with patch("scheduler.daily_runner.datetime") as mock_dt, \
             patch.object(DailyScheduler, "_claim_session_slot", return_value=True) as claim, \
             patch("scheduler.daily_runner.run_batch") as mock_run_batch:
            mock_dt.now.return_value = labor_day
            mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
            sched._execute_run(run)
        claim.assert_called_once()         # claimed, then skipped: no XETRA tickers
        mock_run_batch.assert_not_called()


# ── Broker account snapshots per session (analytics/portfolio_view) ────


class TestAccountSnapshot:
    def _trader(self, prev=270000.0):
        trader = MagicMock()
        trader.get_account.return_value = {
            "cash": 243314.33, "portfolio_value": 271095.71, "buying_power": 0.0,
            "prev_day_equity": prev, "gross_position_value": 27781.38,
        }
        return trader

    def test_session_balance_records_snapshot_kind(self, scheduler, tmp_path):
        from storage.database import Database
        db = Database(str(tmp_path / "s.db"))
        scheduler._position_manager_trader = self._trader()
        with patch("storage.database.Database", return_value=db), \
             patch.object(DailyScheduler, "_update_drawdown_peak"):
            assert scheduler._fetch_session_account_balance("US_OPEN") == 271095.71
            assert scheduler._fetch_session_account_balance("EOD") == 271095.71
        with db._connect() as conn:
            rows = conn.execute(
                "SELECT kind, net_liquidation, total_cash, prev_day_equity "
                "FROM account_snapshots ORDER BY id"
            ).fetchall()
        assert [tuple(r) for r in rows] == [
            ("session", 271095.71, 243314.33, 270000.0),
            ("eod", 271095.71, 243314.33, 270000.0),
        ]

    def test_snapshot_failure_does_not_break_the_session(self, scheduler):
        scheduler._position_manager_trader = self._trader()
        with patch("storage.database.Database", side_effect=RuntimeError("db down")), \
             patch.object(DailyScheduler, "_update_drawdown_peak"):
            assert scheduler._fetch_session_account_balance("US_OPEN") == 271095.71


# ── Session balance when the broker fails (no hardcoded fallback) ──────


def _snapshot_db(tmp_path, *, age_hours=None, value=265_000.0, source="ibkr"):
    """Throwaway DB, optionally holding one account snapshot of that age."""
    from storage.database import Database
    db = Database(str(tmp_path / "balance.db"))
    if age_hours is not None:
        ts = datetime.now(timezone.utc) - timedelta(hours=age_hours)
        db.record_account_snapshot(
            net_liquidation=value, total_cash=value, source=source,
            kind="pm", ts=ts.isoformat(),
        )
    return db


class TestSessionBalanceFallback:
    """On 2026-10-12 a broker error sized eleven risk calculations on a
    literal $98,412 while the account stood near $270k. A failed query now
    falls back to the newest IBKR snapshot (< 24 h) or to nothing at all."""

    @pytest.fixture
    def sched(self):
        s = DailyScheduler(full_watchlist=["AAPL", "MSFT"])
        s._tg = MagicMock()
        return s

    @staticmethod
    def _failing_trader(exc=None, account=None):
        trader = MagicMock()
        if exc is not None:
            trader.get_account.side_effect = exc
        else:
            trader.get_account.return_value = account
        return trader

    def _fetch(self, sched, db, run_name="US_OPEN"):
        with patch("storage.database.Database", return_value=db), \
             patch.object(DailyScheduler, "_update_drawdown_peak") as peak:
            value = sched._fetch_session_account_balance(run_name)
        return value, peak

    def test_broker_ok_uses_live_value_not_the_snapshot(self, sched, tmp_path):
        db = _snapshot_db(tmp_path, age_hours=1, value=1.0)
        sched._position_manager_trader = self._failing_trader(
            account={"portfolio_value": 271_095.71, "cash": 243_314.33})
        value, peak = self._fetch(sched, db)
        assert value == 271_095.71
        peak.assert_called_once_with(271_095.71)
        sched._tg._send.assert_not_called()

    def test_broker_error_with_fresh_snapshot(self, sched, tmp_path, caplog):
        db = _snapshot_db(tmp_path, age_hours=3)
        sched._position_manager_trader = self._failing_trader(
            exc=ConnectionError("socket disconnect"))
        with caplog.at_level(logging.WARNING, logger="scheduler.daily_runner"):
            value, peak = self._fetch(sched, db)
        assert value == 265_000.0
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any("3.0 h old" in r.getMessage()
                   and "socket disconnect" in r.getMessage() for r in warnings)
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        peak.assert_not_called()               # a snapshot is not a live mark
        sched._tg._send.assert_not_called()    # degraded, but not an alarm
        with db._connect() as conn:            # and it writes no new snapshot
            assert conn.execute(
                "SELECT COUNT(*) FROM account_snapshots").fetchone()[0] == 1

    def test_zero_netliquidation_with_fresh_snapshot(self, sched, tmp_path):
        db = _snapshot_db(tmp_path, age_hours=0.1)
        sched._position_manager_trader = self._failing_trader(
            account={"portfolio_value": 0.0})
        assert self._fetch(sched, db)[0] == 265_000.0

    def test_no_trader_with_fresh_snapshot(self, sched, tmp_path):
        db = _snapshot_db(tmp_path, age_hours=23.5)
        sched._position_manager_trader = None
        assert self._fetch(sched, db)[0] == 265_000.0

    def test_broker_error_with_old_snapshot(self, sched, tmp_path, caplog):
        db = _snapshot_db(tmp_path, age_hours=30)
        sched._position_manager_trader = self._failing_trader(
            exc=ConnectionError("socket disconnect"))
        with caplog.at_level(logging.WARNING, logger="scheduler.daily_runner"):
            value, _ = self._fetch(sched, db)
        assert value is None
        errors = [r.getMessage() for r in caplog.records
                  if r.levelno == logging.ERROR]
        assert any("30.0 h old" in m and "WITHOUT new BUYs" in m for m in errors)
        alarm = sched._tg._send.call_args[0][0]
        assert "US_OPEN" in alarm and "30.0 h old" in alarm

    def test_broker_error_without_snapshot_alarms(self, sched, tmp_path, caplog):
        db = _snapshot_db(tmp_path)
        sched._position_manager_trader = self._failing_trader(
            exc=ConnectionError("socket disconnect"))
        with caplog.at_level(logging.WARNING, logger="scheduler.daily_runner"):
            value, _ = self._fetch(sched, db, run_name="XETRA_OPEN")
        assert value is None
        errors = [r.getMessage() for r in caplog.records
                  if r.levelno == logging.ERROR]
        assert any("XETRA_OPEN" in m and "socket disconnect" in m for m in errors)
        sched._tg._send.assert_called_once()
        alarm = sched._tg._send.call_args[0][0]
        assert "XETRA_OPEN" in alarm                    # session name
        assert "socket disconnect" in alarm             # reason: broker
        assert "no account_snapshots row" in alarm      # reason: snapshot
        assert "No new BUYs" in alarm

    def test_snapshot_from_another_source_is_not_trusted(self, sched, tmp_path):
        db = _snapshot_db(tmp_path, age_hours=1, source="manual")
        sched._position_manager_trader = None
        assert self._fetch(sched, db)[0] is None

    def test_snapshot_lookup_failure_means_no_balance(self, sched):
        sched._position_manager_trader = None
        with patch("storage.database.Database", side_effect=RuntimeError("db down")):
            assert sched._fetch_session_account_balance("US_OPEN") is None
        assert "db down" in sched._tg._send.call_args[0][0]

    def test_alarm_failure_does_not_break_the_session(self, sched, tmp_path):
        sched._tg._send.side_effect = RuntimeError("telegram down")
        sched._position_manager_trader = None
        assert self._fetch(sched, _snapshot_db(tmp_path))[0] is None

    def test_no_configured_or_hardcoded_balance_is_left(self):
        import inspect

        import yaml

        import scheduler.daily_runner as runner
        assert not hasattr(runner, "_configured_account_balance")
        source = inspect.getsource(runner)
        assert "98_412" not in source and "98412" not in source
        cfg_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "config", "watchlist.yaml")
        with open(cfg_path) as fh:
            cfg = yaml.safe_load(fh)
        assert "balance" not in (cfg.get("account") or {})
        assert "balance" not in (cfg.get("trading") or {})


class TestSessionWithoutBalanceBuysNothing:
    """No trustworthy balance → the batch runs with the BUY block armed and
    a zero balance, so nothing is opened and nothing is sized."""

    _RUN = {"name": "US_OPEN", "hour": 14, "minute": 30, "tickers": None,
            "workers": 3, "eod": False, "session_type": "execution"}

    def _execute(self, db, trader):
        sched = DailyScheduler(full_watchlist=["AAPL", "MSFT"])
        sched._tg = MagicMock()
        sched._position_manager_trader = trader
        captured = {}

        async def fake_run_batch(tickers, **kwargs):
            captured.update(kwargs)
            return {"results": [], "success_count": 0, "fail_count": 0,
                    "elapsed_s": 0.0}

        with patch("scheduler.daily_runner.run_batch", side_effect=fake_run_batch), \
             patch("scheduler.daily_runner._is_execution_allowed", return_value=(True, "")), \
             patch.object(DailyScheduler, "_load_us_tickers", return_value=["AAPL"]), \
             patch.object(DailyScheduler, "_load_scanner_candidate_tickers", return_value=set()), \
             patch.object(DailyScheduler, "_claim_session_slot", return_value=True), \
             patch.object(DailyScheduler, "_session_allowed_today", return_value=(True, None)), \
             patch.object(DailyScheduler, "_apply_bar_freshness_gate",
                          side_effect=lambda run_name, session_type, tickers: tickers), \
             patch.object(DailyScheduler, "_fetch_macro_context", return_value=""), \
             patch.object(DailyScheduler, "_update_drawdown_peak"), \
             patch("storage.database.Database", return_value=db):
            sched._execute_run(dict(self._RUN))
        return captured, sched

    @staticmethod
    def _broken_trader():
        trader = MagicMock()
        trader.ensure_connected.return_value = False
        trader.get_account.side_effect = ConnectionError("socket disconnect")
        return trader

    def test_without_snapshot_session_blocks_buys_and_alarms(self, tmp_path):
        captured, sched = self._execute(_snapshot_db(tmp_path), self._broken_trader())
        assert "no new BUYs" in captured["block_new_buys"]
        assert captured["account_balance"] == 0.0
        assert captured["execute"] is True      # exits are not switched off
        alarms = [c.args[0] for c in sched._tg._send.call_args_list]
        assert any("US_OPEN: account balance unavailable" in a for a in alarms)

    def test_with_fresh_snapshot_session_trades_on_it(self, tmp_path):
        captured, _ = self._execute(
            _snapshot_db(tmp_path, age_hours=2), self._broken_trader())
        assert captured["block_new_buys"] is None
        assert captured["account_balance"] == 265_000.0

    def test_broker_ok_session_trades_on_live_value(self, tmp_path):
        trader = MagicMock()
        trader.get_account.return_value = {"portfolio_value": 271_095.71}
        captured, _ = self._execute(_snapshot_db(tmp_path), trader)
        assert captured["block_new_buys"] is None
        assert captured["account_balance"] == 271_095.71

    def _run_batch(self, **kwargs):
        coordinator = MagicMock()
        coordinator.analyse_ticker_async = AsyncMock(return_value={
            "ticker": "AAPL", "combined_signal": "HOLD", "confidence": 0.1,
        })
        with patch("scheduler.daily_runner.Coordinator", return_value=coordinator):
            asyncio.run(run_batch(["AAPL"], execute=True, **kwargs))
        return coordinator

    def test_run_batch_arms_the_buy_block(self):
        coordinator = self._run_batch(account_balance=0.0, block_new_buys="no balance")
        pm = coordinator._portfolio_manager
        pm.block_new_buys.assert_called_once_with("no balance")
        pm.set_account_balance.assert_not_called()
        assert coordinator.analyse_ticker_async.call_args.kwargs["execute"] is True

    def test_run_batch_without_block_sets_the_balance(self):
        coordinator = self._run_batch(account_balance=271_095.71)
        pm = coordinator._portfolio_manager
        pm.block_new_buys.assert_not_called()
        pm.set_account_balance.assert_called_once_with(271_095.71)

    def test_run_batch_fails_closed_when_block_cannot_be_armed(self):
        coordinator = MagicMock()
        coordinator.analyse_ticker_async = AsyncMock(return_value=None)
        coordinator._portfolio_manager.block_new_buys.side_effect = RuntimeError("boom")
        with patch("scheduler.daily_runner.Coordinator", return_value=coordinator):
            asyncio.run(run_batch(["AAPL"], execute=True, account_balance=0.0,
                                  block_new_buys="no balance"))
        assert coordinator.analyse_ticker_async.call_args.kwargs["execute"] is False

    def test_portfolio_manager_refuses_every_buy_once_blocked(self, tmp_path):
        from execution.portfolio_manager import PortfolioManager
        db_path = str(tmp_path / "pm.db")
        pm = PortfolioManager(account_balance=100_000.0, db_path=db_path)
        with patch("execution.portfolio_manager._fetch_sector", return_value="Tech"):
            assert pm.can_add_position("AAPL", "momentum", 5_000.0)[0] is True
            pm.block_new_buys("account balance unavailable")
            allowed, reason = pm.can_add_position("AAPL", "momentum", 5_000.0)
        assert allowed is False
        assert reason == "account balance unavailable"
        import sqlite3
        conn = sqlite3.connect(db_path)
        row = conn.execute(
            "SELECT ticker FROM portfolio_violations "
            "WHERE violation_type='balance_unavailable'"
        ).fetchone()
        conn.close()
        assert row == ("AAPL",)

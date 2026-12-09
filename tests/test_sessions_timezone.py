"""B7: session times follow the exchange clock, not UTC.

Until 2026-12 ``config/sessions.py`` stored every session in UTC.  New
York and Berlin shift their clocks twice a year, so one fixed UTC time
lands on two different exchange times:

* US_OPEN 14:30 UTC = 10:30 New York in summer (EDT), 09:30 in winter
  (EST) — exactly the opening auction.
* PEAD_OPEN 13:45 UTC = 09:45 New York in summer, 08:45 in winter —
  before the open.
* XETRA_OPEN 07:00 UTC = 09:00 Berlin in summer (CEST), 08:00 in winter
  (CET) — an hour before XETRA opens.

The tests below pin each session to its exchange-local time on dates in
both halves of the year and in the March/October weeks where the US and
the EU have switched at different dates.  EOD is the deliberate
exception: it is tied to the 22:30 UTC ``nts-ohlc-ingest.timer`` and
stays at 22:45 UTC.
"""
from __future__ import annotations

from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

import pytest

from config.sessions import (
    SCHEDULE,
    last_session_run,
    next_session_run,
    session_time_utc,
    session_tz,
)

NY = ZoneInfo("America/New_York")
BERLIN = ZoneInfo("Europe/Berlin")

_BY_NAME = {e["name"]: e for e in SCHEDULE}

# Exchange-local target times (B7, 2026-12-09: the summer values the
# system ran on from June to early November 2026).
EXPECTED_LOCAL = {
    "XETRA_PRE":      (BERLIN, time(8, 45)),
    "XETRA_OPEN":     (BERLIN, time(9, 0)),
    "PREMARKET_SCAN": (NY, time(9, 0)),
    "US_PRE":         (NY, time(9, 15)),
    "PEAD_OPEN":      (NY, time(9, 45)),
    "US_OPEN":        (NY, time(10, 30)),
    "MIDDAY":         (NY, time(14, 0)),
}

# Wednesdays (all regular trading days in both markets).
DAYS = [
    date(2026, 7, 15),   # both on summer time
    date(2026, 12, 9),   # both on winter time
    date(2027, 3, 17),   # US already on EDT (since 14.03.), Berlin still CET
    date(2026, 10, 28),  # Berlin back on CET (since 25.10.), US still EDT
]


@pytest.mark.parametrize("day", DAYS, ids=str)
@pytest.mark.parametrize("name", sorted(EXPECTED_LOCAL))
def test_session_fires_at_same_exchange_time_all_year(name, day):
    tz, local = EXPECTED_LOCAL[name]
    fired = session_time_utc(_BY_NAME[name], day).astimezone(tz)
    assert fired.date() == day
    assert fired.time() == local, (
        f"{name} on {day} fires at {fired:%H:%M} {fired.tzname()}, "
        f"expected {local:%H:%M}"
    )


@pytest.mark.parametrize("day", DAYS, ids=str)
def test_eod_stays_on_utc_after_ingest(day):
    # nts-ohlc-ingest.timer runs at 22:30 UTC; EOD must follow it.
    assert session_time_utc(_BY_NAME["EOD"], day) == datetime(
        day.year, day.month, day.day, 22, 45, tzinfo=timezone.utc)


def test_us_open_utc_time_moves_with_new_york_dst():
    us_open = _BY_NAME["US_OPEN"]
    assert session_time_utc(us_open, date(2026, 7, 15)).hour == 14   # EDT
    assert session_time_utc(us_open, date(2026, 12, 9)).hour == 15   # EST


def test_session_tz_defaults_by_market():
    assert str(session_tz({"name": "X", "hour": 1, "minute": 0, "market": "US"})) == "America/New_York"
    assert str(session_tz({"name": "X", "hour": 1, "minute": 0, "market": "XETRA"})) == "Europe/Berlin"
    assert str(session_tz({"name": "X", "hour": 1, "minute": 0})) == "America/New_York"
    assert str(session_tz(_BY_NAME["EOD"])) == "UTC"


def test_schedule_order_is_chronological_in_both_seasons():
    for day in DAYS:
        times = [session_time_utc(e, day) for e in SCHEDULE]
        assert times == sorted(times), day


def test_next_session_run_in_winter_uses_est():
    # 2026-12-09 15:00 UTC = 10:00 EST: next is US_OPEN at 10:30 EST.
    entry, at = next_session_run(datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc))
    assert entry["name"] == "US_OPEN"
    assert at == datetime(2026, 12, 9, 15, 30, tzinfo=timezone.utc)


def test_last_session_run_in_summer_uses_edt():
    entry, at = last_session_run(datetime(2026, 7, 15, 15, 0, tzinfo=timezone.utc))
    assert entry["name"] == "US_OPEN"
    assert at == datetime(2026, 7, 15, 14, 30, tzinfo=timezone.utc)

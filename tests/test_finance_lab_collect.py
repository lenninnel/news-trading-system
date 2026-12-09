"""Tests für D9 (scripts/finance_lab_collect.py) — offline, ohne Netz.

Festgehalten wird der Vertrag:
* Archiv nur anhängend: UPDATE/DELETE werden von Triggern abgewiesen.
* Ein Artikel wird beim ersten Sehen gespeichert; erneutes Sehen fügt nichts
  hinzu, eine geänderte Überschrift ergibt eine neue Version.
* published_at kommt von der Quelle oder ist NULL, received_at ist unser
  Empfang.
* Earnings: eine Zeile je (Tag, Quelle, Ticker, Termin), gefiltert auf das
  Universum; ein zweiter Lauf am selben Tag ergänzt nichts.
* Isolation: das Skript importiert nichts aus dem Trading-Pfad.
* Exit-Code: 1 nur, wenn alle aktiven Quellen scheitern.
"""
from __future__ import annotations

import ast
import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from scripts import finance_lab_collect as lab

SCRIPT = Path(lab.__file__)


class FakeResp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def store(tmp_path):
    conn = lab.connect(str(tmp_path / "lab.db"))
    yield lab.Store(conn)
    conn.close()


def _no_sleep(_):
    return None


FINNHUB_ITEM = {
    "category": "company", "datetime": 1765280000, "headline": "Apple tops",
    "id": 1234, "image": "", "related": "AAPL", "source": "Reuters",
    "summary": "Apple beat estimates.", "url": "https://example.com/a",
}

RSS = """<?xml version="1.0"?><rss><channel>
<item><title>MSFT news</title><link>https://example.com/m</link>
<guid>yahoo-1</guid><pubDate>Tue, 09 Dec 2026 13:05:00 +0000</pubDate>
<description>Body text</description></item>
<item><title>No date</title><link>https://example.com/n</link><guid>yahoo-2</guid></item>
</channel></rss>"""


# ── Universum ────────────────────────────────────────────────────────


def test_universe_frozen_file_loads():
    tickers = lab.load_universe()
    assert len(tickers) == 117
    assert {"AAPL", "BRK.B", "VRT", "CASY", "TXRH", "VNA.DE", "LEG.DE"} <= set(tickers)


def test_yahoo_symbol_mapping():
    assert lab.yahoo_symbol("BRK.B") == "BRK-B"
    assert lab.yahoo_symbol("VNA.DE") == "VNA.DE"
    assert lab.yahoo_symbol("AAPL") == "AAPL"


# ── Zeitstempel ──────────────────────────────────────────────────────


@pytest.mark.parametrize("raw,expected", [
    (1765280000, "2025-12-09T11:33:20+00:00"),
    ("2026-12-09T13:05:00Z", "2026-12-09T13:05:00+00:00"),
    ("Tue, 09 Dec 2026 13:05:00 +0000", "2026-12-09T13:05:00+00:00"),
    (None, None), ("", None), ("kein datum", None), (0, None),
])
def test_parse_published(raw, expected):
    assert lab.parse_published(raw) == expected


# ── Nur anhängend ────────────────────────────────────────────────────


def test_news_dedup_and_versions(store):
    recs = lab.parse_finnhub_news([FINNHUB_ITEM], "AAPL", "2026-12-09T13:10:00+00:00")
    assert store.add_news(recs) == 1
    # Gleicher Artikel später nochmal gesehen: keine neue Zeile, erste Empfangszeit bleibt.
    again = lab.parse_finnhub_news([FINNHUB_ITEM], "AAPL", "2026-12-09T13:25:00+00:00")
    assert store.add_news(again) == 0
    row = store.conn.execute(
        "SELECT published_at, published_raw, received_at, headline, body FROM news_items"
    ).fetchone()
    assert row == ("2025-12-09T11:33:20+00:00", "1765280000",
                   "2026-12-09T13:10:00+00:00", "Apple tops", "Apple beat estimates.")
    # Quelle ändert die Überschrift: neue Version, alte bleibt.
    edited = dict(FINNHUB_ITEM, headline="Apple tops, shares up")
    assert store.add_news(lab.parse_finnhub_news([edited], "AAPL", "2026-12-09T13:40:00+00:00")) == 1
    assert store.conn.execute("SELECT COUNT(*) FROM news_items").fetchone()[0] == 2


def test_news_ticker_links_first_seen(store):
    store.add_news(lab.parse_finnhub_news([FINNHUB_ITEM], "AAPL", "t1"))
    store.add_news(lab.parse_finnhub_news([FINNHUB_ITEM], "MSFT", "t2"))
    links = store.conn.execute(
        "SELECT ticker, first_seen_at FROM news_tickers ORDER BY ticker").fetchall()
    assert links == [("AAPL", "t1"), ("MSFT", "t2")]


@pytest.mark.parametrize("sql", [
    "UPDATE news_items SET headline='x'",
    "DELETE FROM news_items",
    "UPDATE news_tickers SET ticker='X'",
    "DELETE FROM earnings_snapshots",
    "DELETE FROM run_log",
])
def test_append_only_triggers(store, sql):
    # Zeilen-Trigger feuern nur auf vorhandene Zeilen: jede Tabelle befüllen.
    store.add_news(lab.parse_finnhub_news([FINNHUB_ITEM], "AAPL", "t1"))
    store.add_earnings([lab.normalize_finnhub_cal(CAL["earningsCalendar"][0], "2026-12-09", "t1")])
    store.log_run("news", lab.SourceStats("finnhub"))
    with pytest.raises(sqlite3.IntegrityError, match="nur anhängend"):
        store.conn.execute(sql)


def test_schema_idempotent(tmp_path):
    p = str(tmp_path / "lab.db")
    lab.connect(p).close()
    lab.connect(p).close()


# ── Parser ───────────────────────────────────────────────────────────


def test_parse_yahoo_rss_keeps_missing_date_as_null(store):
    recs = lab.parse_yahoo_rss(RSS, "MSFT", "2026-12-09T13:10:00+00:00")
    assert [r.source_item_id for r in recs] == ["yahoo-1", "yahoo-2"]
    store.add_news(recs)
    rows = store.conn.execute(
        "SELECT source_item_id, published_at, body FROM news_items ORDER BY id").fetchall()
    assert rows == [("yahoo-1", "2026-12-09T13:05:00+00:00", "Body text"),
                    ("yahoo-2", None, None)]


def test_parse_polygon_filters_to_universe():
    results = [
        {"id": "p1", "tickers": ["AAPL", "XYZ"], "published_utc": "2026-12-09T12:00:00Z",
         "title": "t", "description": "d", "publisher": {"name": "Benzinga"}},
        {"id": "p2", "tickers": ["XYZ"], "title": "nope"},
    ]
    recs = lab.parse_polygon_news(results, {"AAPL", "MSFT"}, "now")
    assert len(recs) == 1 and recs[0].tickers == {"AAPL"}
    assert recs[0].publisher == "Benzinga"


# ── Quellen-Läufe ────────────────────────────────────────────────────


def test_run_news_finnhub_and_yahoo(store, monkeypatch):
    monkeypatch.setenv("FINNHUB_API_KEY", "k")
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    calls = []

    def http(url, **kw):
        calls.append((url, kw.get("params"), kw.get("headers")))
        if url == lab.FINNHUB_NEWS_URL:
            if kw["params"]["symbol"] == "MSFT":
                return FakeResp(500)
            return FakeResp(payload=[FINNHUB_ITEM])
        return FakeResp(text=RSS)

    stats = lab.run_news(store, ["AAPL", "MSFT", "VNA.DE"],
                         ["finnhub", "yahoo_rss", "polygon"], http=http,
                         today=date(2026, 12, 9), sleep=_no_sleep)
    by = {s.source: s for s in stats}
    assert by["finnhub"].status == "partial" and by["finnhub"].calls == 2  # VNA.DE übersprungen
    assert by["yahoo_rss"].status == "ok" and by["yahoo_rss"].calls == 3
    assert by["polygon"].status == "skipped"
    # Key nur im Header, nie in der URL/den Parametern
    for url, params, headers in calls:
        if url == lab.FINNHUB_NEWS_URL:
            assert "token" not in (params or {}) and headers == {"X-Finnhub-Token": "k"}
    assert store.conn.execute("SELECT COUNT(*) FROM run_log").fetchone()[0] == 3
    assert lab.exit_code(stats) == 0


def test_exit_code_all_failed():
    a = lab.SourceStats("finnhub", status="failed")
    b = lab.SourceStats("polygon", status="skipped")
    assert lab.exit_code([a, b]) == 1
    assert lab.exit_code([b]) == 1
    assert lab.exit_code([lab.SourceStats("yahoo_rss", status="partial"), a]) == 0


# ── Earnings ─────────────────────────────────────────────────────────


CAL = {"earningsCalendar": [
    {"symbol": "AAPL", "date": "2027-01-29", "hour": "amc", "year": 2027, "quarter": 1,
     "epsEstimate": 2.35, "revenueEstimate": 1.38e11, "epsActual": None,
     "revenueActual": None},
    {"symbol": "ZZZZ", "date": "2027-01-10", "hour": "bmo", "epsEstimate": 1},
    {"symbol": "JPM", "date": "2027-01-13", "hour": "", "epsEstimate": "4.1"},
]}


def test_run_earnings_snapshot(store, monkeypatch):
    monkeypatch.setenv("FINNHUB_API_KEY", "k")
    params_seen = []

    def http(url, **kw):
        params_seen.append(kw["params"])
        return FakeResp(payload=CAL)

    stats = lab.run_earnings(store, ["AAPL", "JPM"], http=http,
                             today=date(2026, 12, 9), sleep=_no_sleep)
    assert stats[0].status == "ok" and stats[0].rows_new == 2
    # Fenster T-3 .. T+60 in Wochenstücken, lückenlos
    assert params_seen[0]["from"] == "2026-12-06"
    assert params_seen[-1]["to"] == "2027-02-07"
    for a, b in zip(params_seen, params_seen[1:]):
        assert date.fromisoformat(a["to"]).toordinal() + 1 == date.fromisoformat(b["from"]).toordinal()
    rows = store.conn.execute(
        "SELECT ticker, report_date, time_of_day, eps_estimate, revenue_estimate "
        "FROM earnings_snapshots ORDER BY ticker").fetchall()
    assert rows == [("AAPL", "2027-01-29", "amc", 2.35, 1.38e11),
                    ("JPM", "2027-01-13", "unknown", 4.1, None)]
    # Zweiter Lauf am selben Tag: nichts Neues
    again = lab.run_earnings(store, ["AAPL", "JPM"], http=http,
                             today=date(2026, 12, 9), sleep=_no_sleep)
    assert again[0].rows_new == 0
    # Nächster Tag: neuer Abzug
    nxt = lab.run_earnings(store, ["AAPL", "JPM"], http=http,
                           today=date(2026, 12, 10), sleep=_no_sleep)
    assert nxt[0].rows_new == 2


def test_run_earnings_without_key_fails(store, monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    stats = lab.run_earnings(store, ["AAPL"], http=lambda *a, **k: None,
                             today=date(2026, 12, 9), sleep=_no_sleep)
    assert lab.exit_code(stats) == 1


# ── Isolation ────────────────────────────────────────────────────────


def test_no_trading_path_imports():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    forbidden = {"storage", "orchestrator", "agents", "execution", "data", "scheduler",
                 "strategies", "config", "monitoring", "utils"}
    assert not (mods & forbidden), mods & forbidden


def test_main_writes_only_own_db(tmp_path, monkeypatch):
    db = tmp_path / "lab.db"
    monkeypatch.setenv("FINANCE_LAB_DB", str(db))
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    monkeypatch.setattr(lab, "load_dotenv", None, raising=False)
    monkeypatch.setattr(lab, "REPO_ROOT", tmp_path)  # keine echte .env laden
    monkeypatch.setattr(lab, "load_universe", lambda: ["AAPL"])
    assert lab.main(["--mode", "earnings"]) == 1
    conn = sqlite3.connect(db)
    run = conn.execute("SELECT mode, source, status, error_text FROM run_log").fetchone()
    assert run == ("earnings", "finnhub", "failed", "FINNHUB_API_KEY fehlt")
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".db") == ["lab.db"]

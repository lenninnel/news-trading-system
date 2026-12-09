#!/usr/bin/env python3
"""D9 Finance-Lab-Datensammlung: News-Archiv + tägliche Earnings-Abzüge.

Reine Datensammlung für das Finance Lab. KEIN NTS-Signal: nichts im
Trading-, Signal- oder Ausführungspfad liest oder schreibt diese Daten.

Isolation (nicht verhandelbar)
------------------------------
* Importiert NICHTS aus dem Trading-Pfad (kein storage/database.py, kein
  orchestrator/, keine data/*_feed.py). Nur Standardbibliothek + requests.
* Schreibt NUR die eigene DB ``/home/trading/trading-data/finance_lab.db``
  (überschreibbar per ``FINANCE_LAB_DB``). ``news_trading.db`` bleibt
  unberührt.
* NewsAPI wird bewusst NICHT abgefragt: dessen Tageslimit gehört dem
  Trading-Pfad.

Universum
---------
``config/finance_lab_universe.csv`` — eingefroren am 2026-12-09 (S&P 100
+ NTS-Namen außerhalb davon, 117 Titel). Wird nie automatisch geändert.

Modi
----
``--mode news``      (Timer alle 15 min) Pro Quelle ein Durchlauf über das
    Universum, Quellen parallel in eigenen Threads:
      finnhub    company-news je Ticker (Header X-Finnhub-Token, ≤55/min)
      yahoo_rss  Yahoo-Finance-RSS je Ticker (ohne Key)
      polygon    /v2/reference/news, ein globaler Abruf, auf das Universum
                 gefiltert (nur mit POLYGON_API_KEY)
``--mode earnings``  (Timer täglich 11:30 UTC) Ein Abzug je Ticker und Tag
    aus dem Finnhub-Kalender (T-3 .. T+60, wochenweise abgefragt):
    Termin, Uhrzeit (bmo/amc/dmh), EPS-/Umsatzkonsens, Quartal.

Speicherregeln
--------------
* ``news_items`` ist nur anhängend (Trigger blockieren UPDATE/DELETE).
  Schlüssel ist (source, source_item_id, content_hash): ein Artikel wird
  beim ersten Sehen gespeichert; ändert die Quelle später Überschrift oder
  Text, entsteht eine neue Zeile (Versionen bleiben erhalten).
* ``published_at`` ist die Zeit der Quelle (UTC, ISO-8601) oder NULL, nie
  "jetzt". ``published_raw`` hält den Originalwert. ``received_at`` ist der
  Zeitpunkt, an dem unsere HTTP-Antwort ankam.
* ``news_tickers`` verknüpft Artikel mit Tickern (erstes Sehen je Paar).
* ``earnings_snapshots``: eine Zeile je (Abzugstag, Quelle, Ticker,
  Termin); ebenfalls nur anhängend. Ein zweiter Lauf am selben Tag
  ergänzt nichts.
* ``run_log`` hält jeden Lauf je Quelle (Aufrufe, neue Zeilen, Fehler).

Exit-Code: 0, wenn mindestens eine aktive Quelle ohne Totalausfall lief;
1, wenn alle aktiven Quellen scheiterten oder die DB nicht schreibbar ist
(dann greift ``OnFailure=nts-alert@``).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sqlite3
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import requests

logger = logging.getLogger("finance_lab_collect")

REPO_ROOT = Path(__file__).resolve().parent.parent
UNIVERSE_PATH = REPO_ROOT / "config" / "finance_lab_universe.csv"
DB_PATH_DEFAULT = "/home/trading/trading-data/finance_lab.db"

FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
FINNHUB_CAL_URL = "https://finnhub.io/api/v1/calendar/earnings"
YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"
POLYGON_NEWS_URL = "https://api.polygon.io/v2/reference/news"

NEWS_SOURCES_DEFAULT = "finnhub,yahoo_rss,polygon"
HTTP_TIMEOUT = 20
USER_AGENT = "nts-finance-lab/1.0"

# Abstand zwischen zwei Aufrufen derselben Quelle (Sekunden).
FINNHUB_PAUSE = float(os.environ.get("FINANCE_LAB_FINNHUB_PAUSE", "1.1"))
YAHOO_PAUSE = float(os.environ.get("FINANCE_LAB_YAHOO_PAUSE", "0.5"))
# Finnhub company-news: Rückblick in Tagen (Duplikate fängt der Schlüssel).
NEWS_LOOKBACK_DAYS = int(os.environ.get("FINANCE_LAB_NEWS_LOOKBACK_DAYS", "2"))
EARNINGS_BACK_DAYS = 3
EARNINGS_AHEAD_DAYS = 60

_TIME_OF_DAY = {"bmo", "amc", "dmh"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS news_items (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source          TEXT NOT NULL,
    source_item_id  TEXT NOT NULL,
    content_hash    TEXT NOT NULL,
    published_at    TEXT,
    published_raw   TEXT,
    received_at     TEXT NOT NULL,
    publisher       TEXT,
    url             TEXT,
    headline        TEXT,
    body            TEXT,
    provider_tickers TEXT,
    raw_json        TEXT NOT NULL,
    UNIQUE (source, source_item_id, content_hash)
);
CREATE INDEX IF NOT EXISTS ix_news_items_published ON news_items(published_at);
CREATE INDEX IF NOT EXISTS ix_news_items_received ON news_items(received_at);

CREATE TABLE IF NOT EXISTS news_tickers (
    news_id     INTEGER NOT NULL REFERENCES news_items(id),
    ticker      TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    PRIMARY KEY (news_id, ticker)
);
CREATE INDEX IF NOT EXISTS ix_news_tickers_ticker ON news_tickers(ticker);

CREATE TABLE IF NOT EXISTS earnings_snapshots (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_date    TEXT NOT NULL,
    captured_at      TEXT NOT NULL,
    source           TEXT NOT NULL,
    ticker           TEXT NOT NULL,
    report_date      TEXT NOT NULL,
    time_of_day      TEXT NOT NULL,
    time_raw         TEXT,
    fiscal_year      INTEGER,
    fiscal_quarter   INTEGER,
    eps_estimate     REAL,
    revenue_estimate REAL,
    eps_actual       REAL,
    revenue_actual   REAL,
    raw_json         TEXT NOT NULL,
    UNIQUE (snapshot_date, source, ticker, report_date)
);
CREATE INDEX IF NOT EXISTS ix_earn_ticker ON earnings_snapshots(ticker, report_date);

CREATE TABLE IF NOT EXISTS run_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    mode         TEXT NOT NULL,
    source       TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    finished_at  TEXT NOT NULL,
    calls        INTEGER NOT NULL,
    call_errors  INTEGER NOT NULL,
    rows_seen    INTEGER NOT NULL,
    rows_new     INTEGER NOT NULL,
    status       TEXT NOT NULL,
    error_text   TEXT
);
"""

_APPEND_ONLY_TABLES = ("news_items", "news_tickers", "earnings_snapshots", "run_log")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_published(value: Any) -> str | None:
    """Zeitstempel der Quelle → ISO-8601 UTC, oder None. Erfindet nie 'jetzt'."""
    if value is None or isinstance(value, bool) or value == "":
        return None
    dt: datetime | None
    try:
        if isinstance(value, (int, float)):
            if value <= 0 or value > 4102444800:
                return None
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
        else:
            text = str(value).strip()
            if text.endswith(("Z", "z")):
                text = text[:-1] + "+00:00"
            try:
                dt = datetime.fromisoformat(text)
            except ValueError:
                dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError, OSError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return _iso(dt)


def content_hash(headline: str | None, body: str | None) -> str:
    h = hashlib.sha256()
    h.update((headline or "").encode("utf-8"))
    h.update(b"\x00")
    h.update((body or "").encode("utf-8"))
    return h.hexdigest()


# ── Universum ────────────────────────────────────────────────────────


def load_universe(path: Path = UNIVERSE_PATH) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]
    tickers = [row["ticker"].strip().upper() for row in csv.DictReader(lines)]
    if not tickers:
        raise RuntimeError(f"Universum leer: {path}")
    if len(set(tickers)) != len(tickers):
        raise RuntimeError(f"Universum enthält Duplikate: {path}")
    return tickers


def yahoo_symbol(ticker: str) -> str:
    """BRK.B → BRK-B; Börsensuffixe wie VNA.DE bleiben."""
    base, _, suffix = ticker.partition(".")
    if suffix and len(suffix) == 1:
        return f"{base}-{suffix}"
    return ticker


# ── DB ───────────────────────────────────────────────────────────────


def connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    for table in _APPEND_ONLY_TABLES:
        for op in ("UPDATE", "DELETE"):
            conn.execute(
                f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op.lower()} "
                f"BEFORE {op} ON {table} "
                f"BEGIN SELECT RAISE(ABORT, '{table} ist nur anhängend'); END"
            )
    conn.commit()


@dataclass
class NewsRecord:
    source: str
    source_item_id: str
    published_raw: Any
    received_at: str
    publisher: str | None
    url: str | None
    headline: str | None
    body: str | None
    provider_tickers: list[str]
    raw: dict
    tickers: set[str] = field(default_factory=set)


class Store:
    """Thread-sicherer Schreiber (eine Verbindung, ein Lock)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.lock = threading.Lock()

    def add_news(self, records: Iterable[NewsRecord]) -> int:
        new = 0
        with self.lock:
            cur = self.conn.cursor()
            for r in records:
                chash = content_hash(r.headline, r.body)
                cur.execute(
                    "INSERT OR IGNORE INTO news_items (source, source_item_id, "
                    "content_hash, published_at, published_raw, received_at, "
                    "publisher, url, headline, body, provider_tickers, raw_json) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        r.source, r.source_item_id, chash,
                        parse_published(r.published_raw),
                        None if r.published_raw is None else str(r.published_raw),
                        r.received_at, r.publisher, r.url, r.headline, r.body,
                        json.dumps(sorted(r.provider_tickers)) if r.provider_tickers else None,
                        json.dumps(r.raw, sort_keys=True, ensure_ascii=False, default=str),
                    ),
                )
                if cur.rowcount:
                    new += 1
                news_id = cur.execute(
                    "SELECT id FROM news_items WHERE source=? AND source_item_id=? "
                    "AND content_hash=?",
                    (r.source, r.source_item_id, chash),
                ).fetchone()[0]
                for t in sorted(r.tickers):
                    cur.execute(
                        "INSERT OR IGNORE INTO news_tickers (news_id, ticker, first_seen_at) "
                        "VALUES (?,?,?)",
                        (news_id, t, r.received_at),
                    )
            self.conn.commit()
        return new

    def add_earnings(self, rows: Iterable[dict]) -> int:
        new = 0
        with self.lock:
            cur = self.conn.cursor()
            for row in rows:
                cur.execute(
                    "INSERT OR IGNORE INTO earnings_snapshots (snapshot_date, captured_at, "
                    "source, ticker, report_date, time_of_day, time_raw, fiscal_year, "
                    "fiscal_quarter, eps_estimate, revenue_estimate, eps_actual, "
                    "revenue_actual, raw_json) VALUES "
                    "(:snapshot_date,:captured_at,:source,:ticker,:report_date,:time_of_day,"
                    ":time_raw,:fiscal_year,:fiscal_quarter,:eps_estimate,:revenue_estimate,"
                    ":eps_actual,:revenue_actual,:raw_json)",
                    row,
                )
                new += cur.rowcount
            self.conn.commit()
        return new

    def log_run(self, mode: str, stats: "SourceStats") -> None:
        with self.lock:
            self.conn.execute(
                "INSERT INTO run_log (mode, source, started_at, finished_at, calls, "
                "call_errors, rows_seen, rows_new, status, error_text) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (mode, stats.source, stats.started_at, _iso(_utcnow()), stats.calls,
                 stats.call_errors, stats.rows_seen, stats.rows_new, stats.status,
                 "; ".join(stats.errors[:20]) or None),
            )
            self.conn.commit()


@dataclass
class SourceStats:
    source: str
    started_at: str = field(default_factory=lambda: _iso(_utcnow()))
    calls: int = 0
    call_errors: int = 0
    rows_seen: int = 0
    rows_new: int = 0
    status: str = "ok"
    errors: list[str] = field(default_factory=list)

    def error(self, msg: str) -> None:
        self.call_errors += 1
        self.errors.append(msg[:200])

    def finish(self) -> None:
        if self.status != "ok":
            return
        if self.calls and self.call_errors >= self.calls:
            self.status = "failed"
        elif self.call_errors:
            self.status = "partial"


# ── HTTP ─────────────────────────────────────────────────────────────

HttpGet = Callable[..., requests.Response]


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def _get(http: HttpGet, url: str, **kw) -> requests.Response:
    resp = http(url, timeout=HTTP_TIMEOUT, **kw)
    if resp.status_code == 429:
        time.sleep(5)
        resp = http(url, timeout=HTTP_TIMEOUT, **kw)
    resp.raise_for_status()
    return resp


# ── News-Quellen ─────────────────────────────────────────────────────


def parse_finnhub_news(items: list, ticker: str, received_at: str) -> list[NewsRecord]:
    out = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        item_id = it.get("id") or it.get("url")
        if not item_id:
            continue
        related = [t.strip().upper() for t in str(it.get("related") or "").split(",") if t.strip()]
        out.append(NewsRecord(
            source="finnhub", source_item_id=str(item_id),
            published_raw=it.get("datetime"), received_at=received_at,
            publisher=it.get("source"), url=it.get("url"),
            headline=it.get("headline"), body=it.get("summary"),
            provider_tickers=related, raw=it, tickers={ticker},
        ))
    return out


def parse_yahoo_rss(xml_text: str, ticker: str, received_at: str) -> list[NewsRecord]:
    root = ET.fromstring(xml_text)
    out = []
    for item in root.iter("item"):
        def txt(tag: str) -> str | None:
            el = item.find(tag)
            return el.text.strip() if el is not None and el.text else None
        raw = {child.tag: (child.text or "") for child in item}
        item_id = txt("guid") or txt("link")
        if not item_id:
            continue
        out.append(NewsRecord(
            source="yahoo_rss", source_item_id=item_id,
            published_raw=txt("pubDate"), received_at=received_at,
            publisher=txt("source"), url=txt("link"),
            headline=txt("title"), body=txt("description"),
            provider_tickers=[], raw=raw, tickers={ticker},
        ))
    return out


def parse_polygon_news(results: list, universe: set[str], received_at: str) -> list[NewsRecord]:
    out = []
    for it in results or []:
        if not isinstance(it, dict) or not it.get("id"):
            continue
        provider = [str(t).upper() for t in it.get("tickers") or []]
        hits = {t for t in provider if t in universe}
        if not hits:
            continue
        out.append(NewsRecord(
            source="polygon", source_item_id=str(it["id"]),
            published_raw=it.get("published_utc"), received_at=received_at,
            publisher=(it.get("publisher") or {}).get("name"),
            url=it.get("article_url"), headline=it.get("title"),
            body=it.get("description"), provider_tickers=provider, raw=it,
            tickers=hits,
        ))
    return out


def collect_finnhub_news(store: Store, universe: list[str], http: HttpGet,
                         today: date, sleep=time.sleep) -> SourceStats:
    st = SourceStats("finnhub")
    key = os.environ.get("FINNHUB_API_KEY", "")
    if not key:
        st.status = "skipped"
        st.errors.append("FINNHUB_API_KEY fehlt")
        return st
    frm = (today - timedelta(days=NEWS_LOOKBACK_DAYS)).isoformat()
    for i, ticker in enumerate(universe):
        if "." in ticker and len(ticker.partition(".")[2]) > 1:
            continue  # Free-Tier: keine Nicht-US-Titel
        if i:
            sleep(FINNHUB_PAUSE)
        st.calls += 1
        try:
            resp = _get(http, FINNHUB_NEWS_URL,
                        params={"symbol": ticker, "from": frm, "to": today.isoformat()},
                        headers={"X-Finnhub-Token": key})
            recs = parse_finnhub_news(resp.json(), ticker, _iso(_utcnow()))
        except Exception as exc:  # noqa: BLE001 — je Ticker weich
            st.error(f"{ticker}: {exc!r}")
            continue
        st.rows_seen += len(recs)
        st.rows_new += store.add_news(recs)
    st.finish()
    return st


def collect_yahoo_news(store: Store, universe: list[str], http: HttpGet,
                       today: date, sleep=time.sleep) -> SourceStats:
    st = SourceStats("yahoo_rss")
    for i, ticker in enumerate(universe):
        if i:
            sleep(YAHOO_PAUSE)
        st.calls += 1
        try:
            resp = _get(http, YAHOO_RSS_URL,
                        params={"s": yahoo_symbol(ticker), "region": "US", "lang": "en-US"})
            recs = parse_yahoo_rss(resp.text, ticker, _iso(_utcnow()))
        except Exception as exc:  # noqa: BLE001
            st.error(f"{ticker}: {exc!r}")
            continue
        st.rows_seen += len(recs)
        st.rows_new += store.add_news(recs)
    st.finish()
    return st


def collect_polygon_news(store: Store, universe: list[str], http: HttpGet,
                         today: date, sleep=time.sleep) -> SourceStats:
    st = SourceStats("polygon")
    key = os.environ.get("POLYGON_API_KEY", "")
    if not key:
        st.status = "skipped"
        st.errors.append("POLYGON_API_KEY fehlt")
        return st
    since = _iso(_utcnow() - timedelta(hours=6))
    st.calls += 1
    try:
        resp = _get(http, POLYGON_NEWS_URL,
                    params={"published_utc.gte": since, "order": "desc",
                            "sort": "published_utc", "limit": 1000},
                    headers={"Authorization": f"Bearer {key}"})
        payload = resp.json()
        recs = parse_polygon_news(payload.get("results"), set(universe), _iso(_utcnow()))
    except Exception as exc:  # noqa: BLE001
        st.error(repr(exc))
        st.finish()
        return st
    st.rows_seen = len(recs)
    st.rows_new = store.add_news(recs)
    st.finish()
    return st


NEWS_COLLECTORS = {
    "finnhub": collect_finnhub_news,
    "yahoo_rss": collect_yahoo_news,
    "polygon": collect_polygon_news,
}


def run_news(store: Store, universe: list[str], sources: list[str],
             http: HttpGet | None = None, today: date | None = None,
             sleep=time.sleep) -> list[SourceStats]:
    today = today or _utcnow().date()
    results: dict[str, SourceStats] = {}

    def worker(name: str) -> None:
        get = http or _session().get
        try:
            results[name] = NEWS_COLLECTORS[name](store, universe, get, today, sleep)
        except Exception as exc:  # noqa: BLE001 — Quelle darf andere nicht stoppen
            st = SourceStats(name, status="failed")
            st.errors.append(repr(exc))
            results[name] = st

    threads = [threading.Thread(target=worker, args=(n,), name=n) for n in sources]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out = [results[n] for n in sources]
    for st in out:
        store.log_run("news", st)
    return out


# ── Earnings ─────────────────────────────────────────────────────────


def _num(v: Any) -> float | None:
    try:
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return None


def _int(v: Any) -> int | None:
    try:
        return None if v is None or v == "" else int(v)
    except (TypeError, ValueError):
        return None


def normalize_finnhub_cal(row: dict, snapshot_date: str, captured_at: str) -> dict | None:
    ticker, report_date = row.get("symbol"), row.get("date")
    if not ticker or not report_date:
        return None
    raw_tod = row.get("hour")
    tod = (raw_tod or "").strip().lower()
    return {
        "snapshot_date": snapshot_date,
        "captured_at": captured_at,
        "source": "finnhub",
        "ticker": str(ticker).upper(),
        "report_date": str(report_date)[:10],
        "time_of_day": tod if tod in _TIME_OF_DAY else "unknown",
        "time_raw": raw_tod,
        "fiscal_year": _int(row.get("year")),
        "fiscal_quarter": _int(row.get("quarter")),
        "eps_estimate": _num(row.get("epsEstimate")),
        "revenue_estimate": _num(row.get("revenueEstimate")),
        "eps_actual": _num(row.get("epsActual")),
        "revenue_actual": _num(row.get("revenueActual")),
        "raw_json": json.dumps(row, sort_keys=True),
    }


def run_earnings(store: Store, universe: list[str], http: HttpGet | None = None,
                 today: date | None = None, sleep=time.sleep) -> list[SourceStats]:
    today = today or _utcnow().date()
    http = http or _session().get
    st = SourceStats("finnhub")
    key = os.environ.get("FINNHUB_API_KEY", "")
    if not key:
        st.status = "failed"
        st.errors.append("FINNHUB_API_KEY fehlt")
        store.log_run("earnings", st)
        return [st]
    wanted = set(universe)
    snapshot_date = today.isoformat()
    start = today - timedelta(days=EARNINGS_BACK_DAYS)
    end = today + timedelta(days=EARNINGS_AHEAD_DAYS)
    rows: dict[tuple, dict] = {}
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=6), end)
        if st.calls:
            sleep(FINNHUB_PAUSE)
        st.calls += 1
        try:
            resp = _get(http, FINNHUB_CAL_URL,
                        params={"from": chunk_start.isoformat(), "to": chunk_end.isoformat()},
                        headers={"X-Finnhub-Token": key})
            cal = (resp.json() or {}).get("earningsCalendar") or []
        except Exception as exc:  # noqa: BLE001
            st.error(f"{chunk_start}..{chunk_end}: {exc!r}")
            cal = []
        captured_at = _iso(_utcnow())
        for raw in cal:
            row = normalize_finnhub_cal(raw, snapshot_date, captured_at)
            if row and row["ticker"] in wanted:
                rows[(row["ticker"], row["report_date"])] = row
        chunk_start = chunk_end + timedelta(days=1)
    st.rows_seen = len(rows)
    st.rows_new = store.add_earnings(rows.values())
    st.finish()
    store.log_run("earnings", st)
    return [st]


# ── CLI ──────────────────────────────────────────────────────────────


def exit_code(stats: list[SourceStats]) -> int:
    active = [s for s in stats if s.status != "skipped"]
    if not active or all(s.status == "failed" for s in active):
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("news", "earnings"), required=True)
    ap.add_argument("--sources", default=os.environ.get("FINANCE_LAB_NEWS_SOURCES",
                                                        NEWS_SOURCES_DEFAULT))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass

    try:
        universe = load_universe()
        conn = connect(os.environ.get("FINANCE_LAB_DB", DB_PATH_DEFAULT))
    except Exception as exc:  # noqa: BLE001
        logger.error("Start fehlgeschlagen: %r", exc)
        return 1
    store = Store(conn)
    try:
        if args.mode == "news":
            sources = [s.strip() for s in args.sources.split(",") if s.strip()]
            unknown = [s for s in sources if s not in NEWS_COLLECTORS]
            if unknown:
                logger.error("Unbekannte Quelle(n): %s", unknown)
                return 1
            stats = run_news(store, universe, sources)
        else:
            stats = run_earnings(store, universe)
    except Exception as exc:  # noqa: BLE001
        logger.error("Lauf abgebrochen: %r", exc)
        return 1
    finally:
        conn.close()
    for s in stats:
        logger.info("%s/%s: %s calls=%d errors=%d seen=%d new=%d %s", args.mode,
                    s.source, s.status, s.calls, s.call_errors, s.rows_seen,
                    s.rows_new, "; ".join(s.errors[:3]))
    return exit_code(stats)


if __name__ == "__main__":
    sys.exit(main())

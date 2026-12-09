"""
Daily NTS ↔ IBKR reconciliation (A2, 2026-12-05).

Why: the audit found 8 BUY fills (June–August 2026) that never reached
``trade_history`` and were noticed months later.  NTS now checks its own
record against the broker once a day, right after the EOD session:

1. **Import** — today's executions (``reqExecutions``) into
   ``broker_executions``; an ``exec_id`` already stored is ignored.
2. **Compare**
   a) positions: IBKR ``reqPositions`` net shares per ticker against
      * ``portfolio_positions`` (``position_portfolio``) — mostly catches
        ghost rows and failed syncs, since the table is synced from the
        broker every session / PositionManager cycle;
      * the net of all ``trade_history`` BUY − SELL rows
        (``position_history``) — the check that finds a missing fill row.
        Only for tickers held at IBKR or in NTS, or traded today, so the
        old, known gaps of long-closed tickers (CACI, TXRH, UFPI) do not
        alarm every day.
   b) today's executions per ticker and side (US/Eastern trading date):
      ``broker_executions`` against ``trade_history`` (``execution``).
3. **Report** — every difference is a ``reconciliation_events`` row; one
   Telegram message lists them in plain words.  Nothing in
   ``trade_history`` is ever corrected.

Fail-open: :func:`run_daily_reconciliation` never raises.  If the
reconciliation itself cannot run (broker unreachable, DB error) it logs an
ERROR, records a ``failed`` run and sends a Telegram alarm — the EOD
session and its summary are unaffected.

Broker connection: its own short-lived IBKR client (``RECON_IBKR_CLIENT_ID``,
default 30), disconnected afterwards — like the manual balance query (20).
``reqExecutions`` only returns other clients' fills (sessions = 1,
PositionManager = 10) when the requesting client is the Gateway's *Master
API client ID*.  Until that is confirmed on the VPS
(``scripts/check_recon_master_client.py``, then
``RECON_MASTER_CLIENT_CONFIRMED=true``) execution mismatches are stored and
reported as **unconfirmed**.  The same applies when the connect fell back to
another clientId (30 busy → 31/32 are not the master).
"""

from __future__ import annotations

import csv
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

DEFAULT_RECON_CLIENT_ID = 30

KIND_POSITION_PORTFOLIO = "position_portfolio"
KIND_POSITION_HISTORY = "position_history"
KIND_EXECUTION = "execution"


def recon_client_id() -> int:
    return int(os.environ.get("RECON_IBKR_CLIENT_ID", str(DEFAULT_RECON_CLIENT_ID)))


def master_client_confirmed() -> bool:
    """Operator flag: the Gateway's Master API client ID is the recon client."""
    return os.environ.get("RECON_MASTER_CLIENT_CONFIRMED", "false").strip().lower() in (
        "1", "true", "yes",
    )


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def _parse_utc(value: Any) -> datetime | None:
    """ISO string / datetime → aware UTC datetime (naive = UTC); None if unreadable."""
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def et_date(value: Any) -> date | None:
    """US/Eastern calendar date of a UTC timestamp."""
    dt = _parse_utc(value)
    return dt.astimezone(ET).date() if dt else None


def et_day_bounds_utc(day: date) -> tuple[datetime, datetime]:
    """[start, end) of the US/Eastern calendar day ``day`` in UTC."""
    start = datetime.combine(day, time(0, 0), tzinfo=ET)
    end = datetime.combine(day + timedelta(days=1), time(0, 0), tzinfo=ET)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Broker rows
# ---------------------------------------------------------------------------

def executions_from_fills(fills: Iterable[Any], *, source: str = "ibkr_api") -> list[dict]:
    """ib_insync ``Fill`` objects → broker_executions rows (stocks only).

    ``side`` is BUY/SELL (IBKR: BOT/SLD), ``shares`` positive, commission
    positive (IBKR reports it as a cost), ``exec_time`` UTC ISO.
    """
    rows: list[dict] = []
    for f in fills:
        contract, ex = f.contract, f.execution
        if getattr(contract, "secType", "STK") != "STK":
            continue
        side_raw = str(getattr(ex, "side", "")).upper()
        side = "BUY" if side_raw in ("BOT", "BUY") else "SELL" if side_raw in ("SLD", "SELL") else side_raw
        when = _parse_utc(getattr(ex, "time", None))
        report = getattr(f, "commissionReport", None)
        commission = getattr(report, "commission", None) if report is not None else None
        # An empty CommissionReport (execId '') means it has not arrived yet:
        # its 0.0 is "unknown", not "free".
        if report is not None and getattr(report, "execId", None) == "":
            commission = None
        # ib_insync uses a huge sentinel (UNSET_DOUBLE) for "not yet known".
        if commission is not None and (commission != commission or abs(commission) > 1e9):
            commission = None
        rows.append({
            "exec_id": ex.execId,
            "order_id": getattr(ex, "orderId", None),
            "perm_id": getattr(ex, "permId", None),
            "client_id": getattr(ex, "clientId", None),
            "ticker": contract.symbol,
            "side": side,
            "shares": abs(float(ex.shares)),
            "price": float(ex.price),
            "commission": abs(float(commission)) if commission is not None else None,
            "exec_time": when.isoformat() if when else None,
            "account": getattr(ex, "acctNumber", None),
            "source": source,
        })
    return rows


def _exec_base(exec_id: str) -> tuple[str, int]:
    """IBKR execId ``<a>.<b>.<c>.<n>``: a correction re-issues it with a
    higher last segment.  → (base, revision)."""
    head, _, tail = exec_id.rpartition(".")
    if head and tail.isdigit():
        return head, int(tail)
    return exec_id, 0


def latest_revisions(rows: Iterable[dict]) -> list[dict]:
    """Drop executions superseded by a correction (same base, higher revision)."""
    best: dict[str, tuple[int, dict]] = {}
    for r in rows:
        base, rev = _exec_base(str(r["exec_id"]))
        if base not in best or rev > best[base][0]:
            best[base] = (rev, r)
    return [r for _, r in best.values()]


# ---------------------------------------------------------------------------
# Comparison (pure functions)
# ---------------------------------------------------------------------------

def _num(v: float) -> float | int:
    return int(v) if float(v).is_integer() else round(float(v), 4)


def compare_positions(broker: dict[str, float], portfolio: dict[str, float],
                      history_net: dict[str, float], traded_today: set[str]) -> list[dict]:
    """Position mismatches (see module docstring, check 2a)."""
    events: list[dict] = []
    for t in sorted(set(broker) | set(portfolio)):
        b, p = broker.get(t, 0), portfolio.get(t, 0)
        if b != p:
            events.append({
                "kind": KIND_POSITION_PORTFOLIO, "ticker": t,
                "broker_value": _num(b), "nts_value": _num(p),
                "detail": f"{t}: IBKR holds {_num(b)} shares, portfolio_positions {_num(p)}",
            })
    scope = {t for t, q in broker.items() if q} | {t for t, q in portfolio.items() if q} | set(traded_today)
    for t in sorted(scope):
        b, h = broker.get(t, 0), history_net.get(t, 0)
        if b != h:
            events.append({
                "kind": KIND_POSITION_HISTORY, "ticker": t,
                "broker_value": _num(b), "nts_value": _num(h),
                "detail": (f"{t}: IBKR holds {_num(b)} shares, trade history nets to "
                           f"{_num(h)} (BUY − SELL over all rows)"),
            })
    return events


def sum_by_ticker_side(rows: Iterable[dict], *, side_key: str) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = defaultdict(float)
    for r in rows:
        out[(r["ticker"], str(r[side_key]).upper())] += float(r["shares"])
    return dict(out)


def compare_executions(broker_rows: list[dict], nts_rows: list[dict], *,
                       confirmed: bool) -> list[dict]:
    """Per ticker/side share sums of one ET day (check 2b)."""
    b = sum_by_ticker_side(latest_revisions(broker_rows), side_key="side")
    n = sum_by_ticker_side(nts_rows, side_key="action")
    events: list[dict] = []
    for key in sorted(set(b) | set(n)):
        bv, nv = b.get(key, 0.0), n.get(key, 0.0)
        if abs(bv - nv) < 1e-9:
            continue
        t, side = key
        if nv == 0:
            why = "fill at IBKR without a trade history row"
        elif bv == 0:
            why = "trade history row without an IBKR fill"
        else:
            why = "share counts differ"
        events.append({
            "kind": KIND_EXECUTION, "ticker": t, "side": side,
            "broker_value": _num(bv), "nts_value": _num(nv), "confirmed": confirmed,
            "detail": f"{t} {side} today: IBKR {_num(bv)} shares, trade history {_num(nv)} — {why}",
        })
    return events


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

@dataclass
class BrokerSnapshot:
    executions: list[dict]
    positions: dict[str, float]
    client_id: int | None


@dataclass
class ReconciliationResult:
    run_date: date
    status: str                       # ok | mismatch | failed | skipped
    events: list[dict] = field(default_factory=list)
    imported: int = 0
    duplicates: int = 0
    client_id: int | None = None
    executions_confirmed: bool = False
    detail: str | None = None
    run_id: int | None = None

    def summary(self) -> str:
        if self.status in ("failed", "skipped"):
            return f"reconciliation {self.run_date}: {self.status.upper()} — {self.detail}"
        return (f"reconciliation {self.run_date}: {len(self.events)} mismatch(es), "
                f"{self.imported} execution(s) imported, {self.duplicates} duplicate(s)")


def fetch_from_ibkr(client_id: int | None = None) -> BrokerSnapshot:
    """Short-lived IBKR connection: today's executions + positions.

    Always disconnects.  Raises on any broker failure (the caller turns
    that into a ``failed`` run + alarm).
    """
    from execution.broker_factory import create_trader

    wanted = recon_client_id() if client_id is None else client_id
    trader = create_trader(client_id=wanted)
    try:
        if not hasattr(trader, "get_executions"):
            raise RuntimeError(f"{type(trader).__name__} has no execution query (TRADING_MODE is not IBKR)")
        executions = trader.get_executions()
        positions = trader.get_broker_positions()
        return BrokerSnapshot(executions, positions, getattr(trader, "_client_id", wanted))
    finally:
        if hasattr(trader, "disconnect"):
            try:
                trader.disconnect()
            except Exception as exc:
                log.warning("Reconciliation disconnect failed (non-fatal): %s", exc)


def reconcile(db, snapshot: BrokerSnapshot, run_date: date, *,
              confirmed_flag: bool, expected_client_id: int) -> ReconciliationResult:
    """Import + compare for one ET trading day (no broker I/O, no Telegram)."""
    imported, duplicates = db.insert_broker_executions(snapshot.executions)

    start, end = et_day_bounds_utc(run_date)
    # Window ±1 day in SQL (string compare), exact ET date in Python —
    # robust against mixed ISO spellings ('Z', '+00:00', naive).
    lo = (start - timedelta(days=1)).isoformat()
    hi = (end + timedelta(days=1)).isoformat()
    broker_rows = [r for r in db.get_broker_executions_between(lo, hi)
                   if et_date(r["exec_time"]) == run_date]
    nts_rows = [r for r in db.get_trade_history_between(lo, hi)
                if et_date(r["created_at"]) == run_date]

    confirmed = confirmed_flag and snapshot.client_id == expected_client_id
    traded_today = {r["ticker"] for r in broker_rows} | {r["ticker"] for r in nts_rows}
    events = compare_positions(
        snapshot.positions, db.get_portfolio_shares(),
        db.get_trade_history_net_shares(), traded_today,
    )
    events += compare_executions(broker_rows, nts_rows, confirmed=confirmed)

    detail = None
    if not confirmed:
        detail = ("executions unconfirmed: "
                  + ("RECON_MASTER_CLIENT_CONFIRMED is not set" if not confirmed_flag
                     else f"connected as clientId {snapshot.client_id}, "
                          f"master is {expected_client_id}"))
    return ReconciliationResult(
        run_date=run_date, status="mismatch" if events else "ok", events=events,
        imported=imported, duplicates=duplicates, client_id=snapshot.client_id,
        executions_confirmed=confirmed, detail=detail,
    )


def format_alert(result: ReconciliationResult) -> str:
    """Plain-language Telegram text (legacy Markdown, no underscores)."""
    if result.status == "failed":
        return (f"\U0001f6a8 *Broker reconciliation could not run* ({result.run_date})\n"
                f"{result.detail}\n"
                "Trading is not affected. NTS has NOT been checked against IBKR today.")
    lines = [f"⚠️ *Broker reconciliation {result.run_date}: "
             f"{len(result.events)} mismatch(es) between NTS and IBKR*"]
    for e in result.events:
        mark = "" if e.get("confirmed", True) else " (unconfirmed)"
        lines.append(f"• {e['detail']}{mark}")
    if any(not e.get("confirmed", True) for e in result.events):
        lines.append(
            "(unconfirmed: the reconciliation client is not yet confirmed as IBKR master "
            "client — fills of other clientIds may be missing on the IBKR side)"
        )
    lines.append("Nothing was corrected automatically.")
    return "\n".join(lines)


def run_daily_reconciliation(
    db=None,
    tg=None,
    *,
    now: datetime | None = None,
    fetch: Callable[[], BrokerSnapshot] | None = None,
) -> ReconciliationResult:
    """EOD entry point.  Never raises; see module docstring."""
    now = now or datetime.now(timezone.utc)
    run_date = now.astimezone(ET).date()
    started_at = now.isoformat()
    expected = recon_client_id()

    def _alert(text: str) -> None:
        if tg is None:
            return
        try:
            tg._send(text)
        except Exception as exc:
            log.warning("Reconciliation Telegram alert failed: %s", exc)

    if fetch is None:
        try:
            from execution.broker_factory import get_trading_mode
            mode = get_trading_mode()
        except Exception as exc:
            mode = f"unknown ({exc})"
        if not str(mode).startswith("ibkr"):
            log.info("Reconciliation skipped — TRADING_MODE=%s is not IBKR", mode)
            return ReconciliationResult(run_date, "skipped", detail=f"TRADING_MODE={mode}")
        fetch = fetch_from_ibkr

    try:
        if db is None:
            from storage.database import Database
            db = Database()
        snapshot = fetch()
        result = reconcile(db, snapshot, run_date,
                           confirmed_flag=master_client_confirmed(), expected_client_id=expected)
    except Exception as exc:
        log.error("Broker reconciliation FAILED for %s: %s", run_date, exc, exc_info=True)
        result = ReconciliationResult(run_date, "failed", detail=f"{type(exc).__name__}: {exc}"[:400])
        try:
            if db is not None:
                result.run_id = db.record_reconciliation_run(
                    {"run_date": run_date.isoformat(), "started_at": started_at,
                     "status": "failed", "detail": result.detail}, [])
        except Exception as rec_exc:
            log.error("Could not record the failed reconciliation run: %s", rec_exc)
        _alert(format_alert(result))
        return result

    try:
        result.run_id = db.record_reconciliation_run(
            {"run_date": run_date.isoformat(), "started_at": started_at,
             "status": result.status, "client_id": result.client_id,
             "executions_confirmed": result.executions_confirmed,
             "imported": result.imported, "duplicates": result.duplicates,
             "detail": result.detail},
            result.events,
        )
    except Exception as exc:
        log.error("Could not record reconciliation run %s: %s", run_date, exc, exc_info=True)
        _alert(f"\U0001f6a8 *Broker reconciliation {run_date}: result not stored*\n{exc}"[:500])

    if result.events:
        log.warning("%s", result.summary())
        for e in result.events:
            log.warning("reconciliation mismatch: %s", e["detail"])
        _alert(format_alert(result))
    else:
        log.info("%s", result.summary())
    return result


# ---------------------------------------------------------------------------
# Flex CSV import (scripts/import_flex_executions.py)
# ---------------------------------------------------------------------------

_FLEX_HEADER_FIRST = "ClientAccountID"


def _flex_time(dt_value: str, trade_date: str) -> datetime | None:
    """Flex ``DateTime`` ('20260604;103004', US/Eastern) → UTC."""
    raw = (dt_value or "").strip()
    for sep in (";", ",", " "):
        if sep in raw:
            d, _, t = raw.partition(sep)
            d, t = d.strip(), t.strip().replace(":", "")
            break
    else:
        d, t = (raw or trade_date or "").strip(), "000000"
    d = d.replace("-", "")
    try:
        naive = datetime.strptime(f"{d}{t.zfill(6)}", "%Y%m%d%H%M%S")
    except ValueError:
        return None
    return naive.replace(tzinfo=ET).astimezone(timezone.utc)


def parse_flex_csv(path: str | Path) -> tuple[list[dict], list[str]]:
    """IBKR Flex CSV (multi-section, header row repeated per section) →
    ``(broker_executions rows with source='flex_import', warnings)``.

    A section starts with a header row whose first cell is
    ``ClientAccountID``; only sections whose header has ``IBExecID`` are
    trades.  Rows of other sections (cash report, FX rates, …) and of other
    widths are skipped.  Only ``AssetClass=STK``; ``LevelOfDetail`` other
    than EXECUTION (ORDER / CLOSED_LOT summaries) would double-count and
    is skipped with a warning.
    """
    rows: list[dict] = []
    warnings: list[str] = []
    header: list[str] | None = None
    skipped_detail: dict[str, int] = defaultdict(int)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for lineno, rec in enumerate(csv.reader(fh), start=1):
            if not rec:
                continue
            if rec[0] == _FLEX_HEADER_FIRST:
                header = rec if "IBExecID" in rec else None
                continue
            if header is None or len(rec) != len(header):
                continue
            r = dict(zip(header, rec))
            if (r.get("AssetClass") or "STK") != "STK":
                continue
            lod = (r.get("LevelOfDetail") or "EXECUTION").upper()
            if lod != "EXECUTION":
                skipped_detail[lod] += 1
                continue
            exec_id = (r.get("IBExecID") or "").strip()
            when = _flex_time(r.get("DateTime", ""), r.get("TradeDate", ""))
            side = (r.get("Buy/Sell") or "").strip().upper()
            if not exec_id or when is None or side not in ("BUY", "SELL"):
                warnings.append(f"line {lineno}: unusable trade row "
                                f"(IBExecID={exec_id!r}, DateTime={r.get('DateTime')!r}, Buy/Sell={side!r})")
                continue
            try:
                shares = abs(float(r["Quantity"]))
                price = float(r["TradePrice"])
            except (KeyError, ValueError):
                warnings.append(f"line {lineno}: unreadable Quantity/TradePrice")
                continue
            comm = r.get("IBCommission")
            try:
                commission = abs(float(comm)) if comm not in (None, "") else None
            except ValueError:
                commission = None
            order = (r.get("IBOrderID") or "").strip()
            rows.append({
                "exec_id": exec_id,
                "order_id": None,
                # Flex IBOrderID is account-wide, not the per-client API
                # orderId; stored as perm_id. Whether it equals the API
                # permId is checked by scripts/check_recon_master_client.py
                # (same exec_id in both sources).
                "perm_id": int(order) if order.isdigit() else None,
                "client_id": None,
                "ticker": r["Symbol"],
                "side": side,
                "shares": shares,
                "price": price,
                "commission": commission,
                "exec_time": when.isoformat(),
                "account": r.get("ClientAccountID") or None,
                "source": "flex_import",
            })
    for lod, n in skipped_detail.items():
        warnings.append(f"skipped {n} row(s) with LevelOfDetail={lod} (only EXECUTION is imported)")
    return rows, warnings

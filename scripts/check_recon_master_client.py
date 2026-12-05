#!/usr/bin/env python3
"""
Self-test (read-only): does the reconciliation client see ALL executions?

``reqExecutions`` returns other API clients' fills only to the IB Gateway's
*Master API client ID*.  NTS orders with clientId 1 (sessions) and 10
(PositionManager); the daily reconciliation queries with its own client
(``RECON_IBKR_CLIENT_ID``, default 30).  Run this on the VPS on a trading
day AFTER at least one NTS fill, once the Gateway's master id is set to 30:

    cd ~/news-trading-system && set -a && . ./.env && set +a
    .venv/bin/python scripts/check_recon_master_client.py

It connects as the reconciliation client, lists today's executions grouped
by the clientId that placed them, and compares the count with today's
trade_history rows.  No orders, no data written (trade_history is read
through a read-only connection; the IBKR client's DB handle only runs the
usual idempotent CREATE-IF-NOT-EXISTS schema init).

Verdict / exit code:
  0  CONFIRMED   fills of another clientId are visible → set
                 RECON_MASTER_CLIENT_CONFIRMED=true in .env
  1  NOT CONFIRMED / INCONCLUSIVE  (only own fills, no fills today, or the
                 connect fell back to another clientId)
  2  could not connect / query
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from execution.broker_reconciliation import (  # noqa: E402
    ET, et_date, et_day_bounds_utc, recon_client_id,
)


def verdict(wanted: int, used: int | None, executions: list[dict],
            nts_rows_today: int) -> tuple[int, str]:
    """Pure decision (tested): (exit code, explanation)."""
    if used != wanted:
        return 1, (f"connected as clientId {used}, not {wanted} (30 busy?) — "
                   "this connection is not the master; nothing can be concluded")
    by_client = Counter(e.get("client_id") for e in executions)
    foreign = {c: n for c, n in by_client.items() if c not in (wanted, None)}
    if foreign:
        return 0, (f"CONFIRMED — fills placed by clientId(s) {sorted(foreign)} are visible "
                   f"to clientId {wanted}; set RECON_MASTER_CLIENT_CONFIRMED=true")
    if not executions:
        if nts_rows_today:
            return 1, (f"NOT CONFIRMED — trade_history has {nts_rows_today} row(s) today but "
                       f"clientId {wanted} sees no executions: master id not set to {wanted}?")
        return 1, "INCONCLUSIVE — no executions today; run again after an NTS fill"
    return 1, (f"NOT CONFIRMED — only clientId {wanted}'s own fills are visible")


def main() -> int:
    wanted = recon_client_id()
    now = datetime.now(timezone.utc)
    day = now.astimezone(ET).date()
    print(f"Reconciliation master-client self-test — {day} (US/Eastern), clientId {wanted}")
    try:
        from execution.broker_reconciliation import fetch_from_ibkr
        snap = fetch_from_ibkr(wanted)
    except Exception as exc:
        print(f"ERROR: IBKR query failed: {exc}")
        return 2

    today = [e for e in snap.executions if et_date(e["exec_time"]) == day]
    print(f"connected as clientId {snap.client_id}; executions today: {len(today)}")
    for c, n in sorted(Counter(e.get("client_id") for e in today).items(), key=lambda x: str(x[0])):
        print(f"  placed by clientId {c}: {n}")
    for e in today[:20]:
        print(f"    {e['exec_time']}  {e['ticker']:6} {e['side']:4} {e['shares']:>8g} @ {e['price']:<10g}"
              f" orderId={e['order_id']} permId={e['perm_id']} execId={e['exec_id']}")

    try:
        import sqlite3
        from storage.database import _resolve_db_path
        DB_PATH = _resolve_db_path()
        start, end = et_day_bounds_utc(day)
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            nts_today = conn.execute(
                "SELECT id FROM trade_history WHERE created_at >= ? AND created_at < ?",
                (start.isoformat(), end.isoformat()),
            ).fetchall()
        finally:
            conn.close()
    except Exception as exc:
        print(f"(trade_history not readable: {exc})")
        nts_today = []
    print(f"trade_history rows today: {len(nts_today)}")
    print(f"positions (reqPositions, account-wide): {snap.positions}")

    code, text = verdict(wanted, snap.client_id, today, len(nts_today))
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())

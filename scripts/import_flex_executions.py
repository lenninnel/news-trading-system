#!/usr/bin/env python3
"""
One-off import of an IBKR Flex CSV into ``broker_executions`` (A2).

Reads the multi-section Flex CSV (header row repeated per section; the
trades section is the one with ``TradeID`` / ``IBExecID``) and stores each
stock execution with ``source='flex_import'``.  An ``exec_id`` that is
already stored (from the daily API import or an earlier run) is ignored.
Nothing else is written — in particular trade_history stays untouched.

Usage::

    python scripts/import_flex_executions.py FLEX.csv            # dry-run (default)
    python scripts/import_flex_executions.py FLEX.csv --apply    # write
    python scripts/import_flex_executions.py FLEX.csv --db /path/to/news_trading.db

Run by hand only — NOT part of any deploy or startup hook.  Do not commit a
real statement to the repo (tests use a small synthetic file).
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from execution.broker_reconciliation import parse_flex_csv  # noqa: E402


def _default_db_path() -> str:
    env = os.environ.get("DB_PATH", "").strip()
    if env:
        return env
    from config.settings import DB_PATH
    return DB_PATH


def _known_exec_ids(db_path: str) -> set[str]:
    """exec_ids already stored (read-only; empty if the table does not exist yet)."""
    if not Path(db_path).exists():
        return set()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {r[0] for r in conn.execute("SELECT exec_id FROM broker_executions")}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def run(csv_path: str, db_path: str, *, apply: bool = False, out=print) -> dict:
    rows, warnings = parse_flex_csv(csv_path)
    known = _known_exec_ids(db_path)
    seen: set[str] = set()
    new_rows = []
    for r in rows:
        if r["exec_id"] in known or r["exec_id"] in seen:
            continue
        seen.add(r["exec_id"])
        new_rows.append(r)

    months = Counter(r["exec_time"][:7] for r in new_rows)
    sides = Counter(r["side"] for r in new_rows)
    out(f"Flex file: {csv_path}")
    out(f"  executions parsed : {len(rows)}")
    out(f"  new (not stored)  : {len(new_rows)}")
    out(f"  duplicates        : {len(rows) - len(new_rows)} (already stored or repeated in the file)")
    if new_rows:
        out(f"  new by side       : {dict(sides)}")
        out(f"  new by month (UTC): {dict(sorted(months.items()))}")
    for w in warnings:
        out(f"  WARNING {w}")

    result = {"parsed": len(rows), "new": len(new_rows),
              "duplicates": len(rows) - len(new_rows), "warnings": warnings, "inserted": 0}
    if not apply:
        out("Dry-run — nothing written. Re-run with --apply to import.")
        return result

    from storage.database import Database
    inserted, dup = Database(db_path).insert_broker_executions(new_rows)
    result["inserted"] = inserted
    out(f"Imported {inserted} execution(s) into broker_executions "
        f"({dup} ignored as duplicates) — {db_path}")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", help="IBKR Flex CSV statement")
    ap.add_argument("--db", default=None, help="SQLite DB (default: DB_PATH)")
    ap.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    args = ap.parse_args(argv)
    if not Path(args.csv).exists():
        print(f"ERROR: {args.csv} not found", file=sys.stderr)
        return 2
    run(args.csv, args.db or _default_db_path(), apply=args.apply)
    return 0


if __name__ == "__main__":
    sys.exit(main())

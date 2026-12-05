#!/usr/bin/env python3
"""
One-off cleanup of orphaned ``position_metadata`` rows.

A row is orphaned when its ticker has no open position in
``portfolio_positions`` (shares > 0). Until 2026-12 PositionManager exits
(stop-loss, trailing stop, take-profit) never removed the row; since then
every full close does, so this only clears the backlog.

Usage::

    python scripts/cleanup_position_metadata.py            # dry-run (default): list rows
    python scripts/cleanup_position_metadata.py --apply    # delete them
    python scripts/cleanup_position_metadata.py --db /path/to/news_trading.db

Run by hand only — NOT part of any deploy or startup hook.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Rows whose ticker is not held (case-insensitive; IBKR sync and
# register_position both upper-case, this is belt and braces).
_ORPHANS_WHERE = (
    "UPPER(ticker) NOT IN ("
    "SELECT UPPER(ticker) FROM portfolio_positions WHERE shares > 0)"
)


def _default_db_path() -> str:
    env = os.environ.get("DB_PATH", "").strip()
    if env:
        return env
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from config.settings import DB_PATH
    return DB_PATH


def find_orphans(conn: sqlite3.Connection) -> list[dict]:
    """position_metadata rows without an open position, oldest first."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT ticker, strategy, sector, entry_date, entry_price "
        f"FROM position_metadata WHERE {_ORPHANS_WHERE} "
        "ORDER BY entry_date, ticker"
    ).fetchall()
    return [dict(r) for r in rows]


def cleanup(db_path: str, *, apply: bool = False) -> list[dict]:
    """List (and with ``apply`` delete) orphaned rows; returns the rows."""
    if not Path(db_path).exists():
        raise FileNotFoundError(f"database not found: {db_path}")
    conn = sqlite3.connect(db_path, timeout=10.0)
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        missing = {"position_metadata", "portfolio_positions"} - tables
        if "position_metadata" in missing:
            return []
        if missing:
            raise RuntimeError(f"table(s) missing: {', '.join(sorted(missing))}")
        with conn:   # one transaction: what is listed is what is deleted
            orphans = find_orphans(conn)
            if apply and orphans:
                conn.execute(f"DELETE FROM position_metadata WHERE {_ORPHANS_WHERE}")
        return orphans
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Remove position_metadata rows for tickers without an open position.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True,
                      help="list the orphaned rows, change nothing (default)")
    mode.add_argument("--apply", action="store_true", default=False,
                      help="delete the listed rows")
    parser.add_argument("--db", default=None,
                        help="SQLite path (default: $DB_PATH, else config.settings.DB_PATH)")
    args = parser.parse_args(argv)

    db_path = args.db or _default_db_path()
    try:
        orphans = cleanup(db_path, apply=args.apply)
    except (FileNotFoundError, RuntimeError, sqlite3.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"DB: {db_path}")
    if not orphans:
        print("No orphaned position_metadata rows.")
        return 0
    print(f"{len(orphans)} orphaned position_metadata row(s) (no open position):")
    print(f"  {'ticker':<8} {'strategy':<16} {'sector':<12} {'entry_date':<26} entry_price")
    for r in orphans:
        print(f"  {r['ticker']:<8} {str(r['strategy']):<16} {str(r['sector']):<12} "
              f"{str(r['entry_date']):<26} {r['entry_price']}")
    if args.apply:
        print(f"Deleted {len(orphans)} row(s).")
    else:
        print("Dry run — nothing deleted. Re-run with --apply to delete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

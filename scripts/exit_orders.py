#!/usr/bin/env python3
"""
Operator tool for the exit orders resting at IBKR (B5).

    cd ~/news-trading-system && set -a && . ./.env && set +a
    .venv/bin/python scripts/exit_orders.py                # list (read-only)
    .venv/bin/python scripts/exit_orders.py --cancel-all --yes

Default: connects with its own short-lived clientId
(``EXIT_TOOL_IBKR_CLIENT_ID``, default 40), prints every open stop /
take-profit order NTS placed (orderRef ``NTS-EXIT|<ticker>|SL|TP``) with
the clientId that owns it, next to the account's positions.  Nothing is
changed.

``--cancel-all --yes``: IBKR's global cancel — removes EVERY open order of
the account, whichever client placed it.  IBKR lets only the placing
client cancel a single order, so this is the way out when orders belong to
a clientId the daemon no longer connects with, or before switching
``BROKER_EXIT_ORDERS`` off by hand.  With the switch on, the
PositionManager places fresh orders for the open positions on its next
60 s cycle in regular trading hours.  Do not run it while a session is
sending orders.

Exit code: 0 ok, 2 could not connect / query.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CLIENT_ID = 40


def format_orders(orders: list[dict], positions: dict[str, float]) -> list[str]:
    """Plain lines for the listing (tested)."""
    lines = []
    if not orders:
        lines.append("no NTS exit orders open at IBKR")
    for o in sorted(orders, key=lambda o: (o["ticker"], o["kind"])):
        kind = "stop       " if o["kind"] == "SL" else "take-profit"
        pos = positions.get(o["ticker"], 0)
        note = "" if pos > 0 else "   <-- NO POSITION"
        lines.append(
            f"{o['ticker']:6} {kind} SELL {o['remaining']:>5} @ {o['price']:<9g} "
            f"{o['status']:<13} clientId={o['client_id']} orderId={o['order_id']}"
            f"{note}"
        )
    covered = {o["ticker"] for o in orders if o["kind"] == "SL"}
    for ticker, qty in sorted(positions.items()):
        if qty > 0 and ticker not in covered:
            lines.append(f"{ticker:6} position {qty:g} sh has NO stop order at IBKR")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cancel-all", action="store_true",
                    help="global cancel: every open order of the account")
    ap.add_argument("--yes", action="store_true",
                    help="required together with --cancel-all")
    args = ap.parse_args()

    client_id = int(os.environ.get("EXIT_TOOL_IBKR_CLIENT_ID", str(DEFAULT_CLIENT_ID)))
    try:
        from execution.broker_factory import create_trader
        trader = create_trader(client_id=client_id)
        if getattr(trader, "supports_exit_orders", False) is not True:
            print(f"ERROR: {type(trader).__name__} has no exit orders "
                  "(TRADING_MODE is not IBKR)")
            return 2
    except Exception as exc:
        print(f"ERROR: could not connect to IBKR: {exc}")
        return 2

    try:
        orders = trader.list_exit_orders()
        positions = trader.get_broker_positions()
        print(f"connected as clientId {trader.client_id}; positions: {positions}")
        for line in format_orders(orders, positions):
            print(line)

        if args.cancel_all:
            if not args.yes:
                print("--cancel-all needs --yes (it cancels EVERY open order "
                      "of the account)")
                return 0
            trader.global_cancel()
            left = trader.list_exit_orders()
            print(f"global cancel sent; NTS exit orders still open: {len(left)}")
            for line in format_orders(left, positions) if left else []:
                print(line)
        return 0
    except Exception as exc:
        print(f"ERROR: IBKR query failed: {exc}")
        return 2
    finally:
        try:
            trader.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())

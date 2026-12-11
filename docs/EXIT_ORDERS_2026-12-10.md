# Exit orders at IBKR (B5, 2026-12-10)

## Why

Until B5 the stop-loss of an open position existed only inside the daemon:
the PositionManager read a yfinance 1-minute price every 60 s and sent a
market SELL when it was below the stop (or above the take-profit). With the
daemon down, the Gateway connection lost or the price feed stale, nothing
was enforced.

Now the stop and the take-profit **rest at the broker**. The 60 s loop
stays, as the safety net around them.

## What rests at IBKR

Per long position, placed by the PositionManager on its next cycle after
the entry filled (≤ 60 s, regular hours):

| Order | Type | Price | Common |
|---|---|---|---|
| stop | `STP` SELL | stop-loss of the entry, later the trailing stop | `GTC`, `outsideRth=False`, full position size |
| take-profit | `LMT` SELL | take-profit of the entry | same |

Both carry `orderRef` `NTS-EXIT|<ticker>|SL` / `|TP` and one OCA group
(`ocaType=3`): a full fill of one cancels the other, a partial fill reduces
it. Decisions Lenni 2026-12-10: plain stop whose price NTS raises (not
IBKR's `TRAIL` type, which has no "lock in at least +1 %" floor),
take-profit at the broker too, regular trading hours only, loop stays as
safety net.

The trailing rule is unchanged (`monitoring/position_manager.py`): above
+2 % the stop follows at price − 2 %, never below entry + 1 %, and only
ever moves up. In broker mode a new trailing value **modifies the price of
the resting stop order** (same orderId).

## What the 60 s loop does now (`BROKER_EXIT_ORDERS=true`)

Each cycle in regular hours, per position:

1. **Fills first.** Executions of `NTS-EXIT` orders are written to
   `trade_history` (SELL, entry strategy, `intended_price` = the order's
   stop/limit, commission), once per IBKR execution — table
   `exit_order_fills` is the claim. A full close sends "🔴 Stop-loss hit" /
   "✅ Take-profit hit", writes the `stop_loss_triggered at $L` event the
   re-entry lock reads, clears the trailing stop and deletes the
   `position_metadata` row (closes the gap from A4a: exits directly at the
   broker). For 15 minutes after the close the loop keeps checking, so an
   exit in the last minute is booked the same day.
2. **Mark and trail** from the yfinance price, as before. Without a fresh
   price the orders are still checked — they do not depend on our feed.
3. **Orders match the position?**
   - none → place the pair ("🛡 Exit orders at IBKR: …");
   - quantity, take-profit or set differs (partial SELL by a session,
     added shares, duplicates) → cancel and place fresh;
   - desired stop above the resting one → modify;
   - cancel/submit not confirmed, an order filling, a SELL in flight →
     wait for the next cycle.
4. **Orders without a position** are cancelled, after asking the Gateway
   for the positions once more (`reqPositions`). A SELL order with no
   shares behind it would open a short.

The loop sells at market itself **only** for a position whose orders IBKR
rejected ("🚨 EXIT ORDERS REJECTED", new attempt every 10 minutes). While a
stop rests at IBKR the loop never sends its own SELL, even when the
yfinance price is below the stop — IBKR's trigger decides.

If the open orders or the positions cannot be read in a cycle, nothing is
placed, cancelled or sold; what already rests at IBKR keeps working.

## Who owns the orders

IBKR lets only the API client that placed an order modify or cancel it.
All exit orders are placed by the PositionManager connection, **clientId
10**. Consequences:

- That connection is created *sticky* (`create_trader(client_id=10,
  sticky_client_id=True)`): a reconnect always tries 10 first instead of
  the last id that worked.
- **Session SELLs** (clientId 1, same daemon process) ask the owner to
  cancel the resting orders of the ticker before the market SELL goes out
  (`execution/exit_orders.release_for_sell`, called in
  `IBKRTrader._place_and_settle`). While that SELL is in flight the ticker
  is on hold and gets no new exit orders; a SELL that ends "stuck" keeps
  the hold for 10 minutes.
- A **manual SELL from another process** (`main.py --now --execute`)
  cannot cancel them. The loop removes the leftover orders on its next
  cycle (≤ 60 s in regular hours).
- If the monitor ever comes back under another clientId (10 busy), the
  orders of clientId 10 keep working at IBKR but cannot be trailed. Alert
  "⚠️ EXIT ORDERS OF ANOTHER CLIENT", and the monitor tries every 5 minutes
  to reconnect as 10.

## Operator tool

```bash
cd ~/news-trading-system && set -a && . ./.env && set +a
.venv/bin/python scripts/exit_orders.py                    # list, read-only
.venv/bin/python scripts/exit_orders.py --cancel-all --yes # IBKR global cancel
```

The listing shows every open NTS exit order with its owner clientId, marks
orders without a position and positions without a stop order. It connects
as clientId 40 (`EXIT_TOOL_IBKR_CLIENT_ID`).

`--cancel-all --yes` is IBKR's global cancel: **every** open order of the
account, whichever client placed it. Use it for orders of a clientId the
daemon no longer has ("foreign orders"). With the switch on, the loop
places fresh orders for the open positions on its next cycle.

## Switch and rollback

| Variable | Default | Meaning |
|---|---|---|
| `BROKER_EXIT_ORDERS` | `false` | `true` = stop / take-profit rest at IBKR |
| `EXIT_TOOL_IBKR_CLIENT_ID` | 40 | clientId of `scripts/exit_orders.py` |

Rollback without a code change: set `BROKER_EXIT_ORDERS=false` in `.env`
and restart `nts-trading`. On its first cycle in regular hours the
PositionManager cancels the resting orders (Telegram: "🧹
BROKER_EXIT_ORDERS is off: n resting exit order(s) cancelled") and the loop
enforces stops as before B5. Outside regular hours the orders stay until
the next open — they cannot trigger before it either.

## Daemon down, kill switch

The orders are `GTC` and stay at IBKR when `nts-trading` stops, restarts or
crashes, and through the Gateway's nightly restart — that is the point.
`emergency_stop.py --stop-all` (flag + SIGTERM) does not close positions,
so their stops keep working at the broker. `--stop-trading` blocks entries
only; exits, including these orders, are never blocked.

## Limits

- Between an entry fill and the next loop cycle (≤ 60 s) there is no stop,
  as before B5.
- Orders trigger in regular trading hours only; a gap at the open fills the
  stop at the opening price, not at the stop price.
- The stop triggers on IBKR's price, the trailing value is computed from
  yfinance. A second price source for that is B6.
- `scripts/exit_orders.py` and the daily reconciliation (A2) are the checks
  that NTS and the broker agree; the reconciliation compares executions per
  US trading day, so a fill booked only on the next day shows up there as a
  mismatch once.
- Tested against a scripted Gateway (`tests/test_exit_orders.py`); the
  first live placement on the paper account is the deploy check.

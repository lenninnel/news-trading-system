"""
Resting exit orders at IBKR (B5, 2026-12-10).

Until B5 the only protection of an open position was the PositionManager
loop: every 60 s it read a yfinance price and, below the stop or above the
take-profit, sent a market SELL.  If the daemon, the Gateway connection or
the price feed was down, nothing was enforced.

Now the stop and the take-profit rest at the broker:

* per position one ``STP`` SELL (stop) and one ``LMT`` SELL (take-profit),
  both ``GTC``, regular trading hours only (``outsideRth=False``), tied
  together as an OCA group — when one fills, IBKR cancels the other;
* the trailing rule (activate above +2 %, lock in at least +1 %) is still
  computed by the PositionManager; it only *raises the price* of the
  resting stop order;
* the 60 s loop stays as the safety net: it checks that the orders exist
  and fit the position, re-places what is missing, records the fills of
  these orders in ``trade_history`` and removes orders without a position.

Ownership.  IBKR lets only the API client that placed an order modify or
cancel it.  All exit orders are therefore placed by ONE connection — the
PositionManager's (clientId 10).  Trading sessions (clientId 1) and the
PositionManager live in the same daemon process, so a session that wants
to SELL asks the owner through this module to cancel the resting orders
first (:func:`release_for_sell`); otherwise the market SELL and a
triggered stop could both fill and leave a short position.

This module holds only the small shared pieces: naming, the on/off switch,
the owner registry and the per-ticker "a SELL is in flight" hold.  The
broker calls are methods of :class:`execution.ibkr_trader.IBKRTrader`, the
policy lives in :mod:`monitoring.position_manager`.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

log = logging.getLogger(__name__)

ORDER_REF_PREFIX = "NTS-EXIT"
KIND_STOP = "SL"
KIND_TAKE_PROFIT = "TP"

# How long a ticker stays on hold after a market SELL was sent and did not
# confirm (IBKRTrader returns "stuck" after STOP_MAX_WAIT and leaves the
# order working).  While on hold the PositionManager places no new exit
# orders for it — they would sit next to the in-flight SELL.
STUCK_SELL_HOLD_S = 600.0
# Upper bound for a hold taken at the start of a SELL, in case the caller
# dies before it settles (STOP_MAX_WAIT 300 s + dispatch slack).
SELL_HOLD_MAX_S = 360.0


def enabled() -> bool:
    """Operator switch ``BROKER_EXIT_ORDERS`` (default off).

    Off = behaviour before B5 (60 s loop sells at market).  Switching it
    off again makes the PositionManager cancel the resting orders first.
    """
    return os.environ.get("BROKER_EXIT_ORDERS", "false").strip().lower() in (
        "1", "true", "yes",
    )


def order_ref(ticker: str, kind: str) -> str:
    return f"{ORDER_REF_PREFIX}|{ticker.upper()}|{kind}"


def parse_order_ref(ref: Any) -> tuple[str, str] | None:
    """``'NTS-EXIT|AAPL|SL'`` → ``('AAPL', 'SL')``; anything else → None."""
    if not isinstance(ref, str):
        return None
    parts = ref.split("|")
    if len(parts) != 3 or parts[0] != ORDER_REF_PREFIX:
        return None
    if parts[2] not in (KIND_STOP, KIND_TAKE_PROFIT) or not parts[1]:
        return None
    return parts[1], parts[2]


def round_price(price: float) -> float:
    """US stocks above $1 trade in cents; IBKR rejects finer prices."""
    return round(float(price) + 1e-9, 2)


# ---------------------------------------------------------------------------
# Owner registry and SELL holds (process-wide)
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_owner: Any | None = None
_holds: dict[str, float] = {}


def register_owner(trader: Any) -> None:
    """The PositionManager's trader announces itself as owner of all exit orders."""
    global _owner
    with _lock:
        _owner = trader


def unregister_owner(trader: Any | None = None) -> None:
    global _owner
    with _lock:
        if trader is None or _owner is trader:
            _owner = None


def owner() -> Any | None:
    with _lock:
        return _owner


def hold(ticker: str, seconds: float) -> None:
    with _lock:
        _holds[ticker.upper()] = time.monotonic() + seconds


def release_hold(ticker: str) -> None:
    with _lock:
        _holds.pop(ticker.upper(), None)


def is_held(ticker: str) -> bool:
    with _lock:
        until = _holds.get(ticker.upper())
        if until is None:
            return False
        if time.monotonic() >= until:
            _holds.pop(ticker.upper(), None)
            return False
        return True


def reset() -> None:
    """Forget owner and holds (tests)."""
    global _owner
    with _lock:
        _owner = None
        _holds.clear()


def release_for_sell(ticker: str, requester: Any) -> None:
    """Cancel the resting exit orders of *ticker* before a market SELL.

    Called by ``IBKRTrader`` on its IB loop thread right before the SELL is
    placed.  Never raises: an exit must not be blocked by this step — if
    the cancel fails, the PositionManager removes orders without a position
    on its next cycle.
    """
    own = owner()
    if own is None:
        # No PositionManager with exit orders in this process (switch off,
        # or a manual run in its own process).
        return
    hold(ticker, SELL_HOLD_MAX_S)
    try:
        if own is requester:
            res = own._cancel_exit_orders_impl(ticker)
        else:
            res = own.cancel_exit_orders(ticker)
        if res.get("cancelled") or res.get("pending") or res.get("foreign"):
            log.info(
                "[%s] exit orders released before SELL: %s", ticker, res,
            )
        if res.get("pending") or res.get("foreign"):
            log.warning(
                "[%s] %d exit order(s) not confirmed cancelled before the "
                "SELL (%d of another clientId) — PositionManager will "
                "clean up", ticker,
                res.get("pending", 0) + res.get("foreign", 0),
                res.get("foreign", 0),
            )
    except Exception as exc:
        log.warning(
            "[%s] could not cancel exit orders before SELL (non-fatal): %s",
            ticker, exc,
        )


def settle_sell(ticker: str, outcome: str | None) -> None:
    """End of a market SELL: keep the hold only while the order is stuck."""
    if owner() is None:
        return
    if outcome == "stuck":
        hold(ticker, STUCK_SELL_HOLD_S)
    else:
        release_hold(ticker)

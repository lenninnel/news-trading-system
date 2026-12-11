"""
Account balance for risk sizing — never a configured or hardcoded number.

Order (same as the scheduler daemon's session fetch):

1. Live broker NetLiquidation (``trader.get_account()["portfolio_value"]``).
2. The newest ``account_snapshots`` row with ``source='ibkr'`` if it is
   younger than 24 h (the PositionManager writes one every <= 5 min in RTH).
3. Nothing: the caller must not size anything. The daemon runs the session
   without new BUYs; manual CLI runs abort (:func:`balance_or_exit`).

On 2026-10-12 a broker hiccup sized a whole session on the literal
paper-deposit value while the account stood near $270k; manual runs
(``main.py``, ``track.py`` — removed 2026-12-11 —, ``daily_runner --now``) still defaulted to
$10,000 until A1b. An explicit ``--balance`` remains possible, but only
as a deliberate operator input.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone

log = logging.getLogger(__name__)

# Oldest IBKR account snapshot that may stand in for a failed live query.
SNAPSHOT_MAX_AGE = timedelta(hours=24)

# IBKR clientId for the one-shot balance query of a manual run. Distinct
# from the daemon's trading sessions (1/2/3, +2 retries) and its
# PositionManager monitor (10), so a manual run never kicks either off.
MANUAL_BALANCE_CLIENT_ID = 20


class AccountBalanceUnavailable(RuntimeError):
    """No trustworthy account balance — nothing may be sized."""


def snapshot_age(ts: str | None) -> timedelta | None:
    """Age of an account_snapshots ``ts`` (ISO, UTC when naive).

    None when the timestamp cannot be read or lies more than five minutes
    in the future — such a row says nothing reliable about "now".
    """
    try:
        taken = datetime.fromisoformat(str(ts))
    except (TypeError, ValueError):
        return None
    if taken.tzinfo is None:
        taken = taken.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - taken
    if age < timedelta(minutes=-5):
        return None
    return age


def fresh_ibkr_snapshot() -> tuple[float | None, dict | None, timedelta | None, str]:
    """Newest IBKR snapshot usable as an account balance.

    Returns ``(value, snapshot, age, state)``. ``value`` is set only when
    the newest ``source='ibkr'`` row is younger than :data:`SNAPSHOT_MAX_AGE`
    and carries a positive NetLiquidation; otherwise ``state`` says why not.
    """
    try:
        from storage.database import Database
        snap = Database().get_latest_account_snapshot(source="ibkr")
    except Exception as exc:
        return None, None, None, f"snapshot lookup failed: {exc}"

    if not snap:
        return None, None, None, "no account_snapshots row with source='ibkr'"

    value = float(snap.get("net_liquidation") or 0.0)
    age = snapshot_age(snap.get("ts"))
    if age is None:
        return None, snap, None, (
            f"latest IBKR snapshot has an unusable timestamp ({snap.get('ts')!r})"
        )
    if age > SNAPSHOT_MAX_AGE:
        return None, snap, age, (
            f"latest IBKR snapshot is {age.total_seconds() / 3600:.1f} h old "
            f"(limit {SNAPSHOT_MAX_AGE.total_seconds() / 3600:.0f} h)"
        )
    if value <= 0:
        return None, snap, age, "latest IBKR snapshot has no NetLiquidation"
    return value, snap, age, "ok"


def _query_broker_net_liquidation(client_id: int) -> tuple[float | None, str]:
    """One-shot broker query: ``(NetLiquidation, "")`` or ``(None, failure)``.

    Opens its own connection and always disconnects it again.
    """
    trader = None
    try:
        from execution.broker_factory import create_trader
        trader = create_trader(client_id=client_id)
        if not hasattr(trader, "get_account"):
            return None, (
                f"{type(trader).__name__} has no account query "
                "(TRADING_MODE is not IBKR)"
            )
        account = trader.get_account() or {}
        value = float(account.get("portfolio_value") or 0.0)
        if value > 0:
            return value, ""
        return None, "IBKR returned zero NetLiquidation"
    except Exception as exc:
        return None, f"IBKR balance fetch failed: {exc}"
    finally:
        if trader is not None and hasattr(trader, "disconnect"):
            try:
                trader.disconnect()
            except Exception as exc:
                log.warning("Balance-query disconnect failed (non-fatal): %s", exc)


def resolve_manual_account_balance(
    explicit: float | None = None,
    *,
    client_id: int = MANUAL_BALANCE_CLIENT_ID,
) -> tuple[float, str]:
    """Account balance for a manual run as ``(value, source)``.

    ``explicit`` (``--balance``) wins when given and must be positive.
    Otherwise live IBKR NetLiquidation, else an IBKR snapshot < 24 h.

    Raises:
        AccountBalanceUnavailable: none of the above yields a balance.
    """
    if explicit is not None:
        if explicit <= 0:
            raise AccountBalanceUnavailable(
                f"--balance must be a positive USD amount (got {explicit})"
            )
        return float(explicit), "--balance (explicit)"

    value, failure = _query_broker_net_liquidation(client_id)
    if value is not None:
        log.info("Account balance from IBKR: $%.2f (NetLiquidation)", value)
        return value, "ibkr:NetLiquidation"

    value, snap, age, state = fresh_ibkr_snapshot()
    if value is not None:
        hours = max(age.total_seconds(), 0.0) / 3600
        log.warning(
            "%s — sizing on the IBKR account snapshot from %s (%.1f h old): $%.2f",
            failure, snap.get("ts"), hours, value,
        )
        return value, f"ibkr snapshot {snap.get('ts')} ({hours:.1f} h old)"

    raise AccountBalanceUnavailable(f"{failure}; {state}")


def balance_or_exit(explicit: float | None = None) -> tuple[float, str]:
    """CLI wrapper: :func:`resolve_manual_account_balance` or exit code 2."""
    try:
        return resolve_manual_account_balance(explicit)
    except AccountBalanceUnavailable as exc:
        print(
            "\nERROR: no account balance — nothing is sized on a made-up number.\n"
            f"  Reason: {exc}\n"
            "  Fix: start IB Gateway (live NetLiquidation), or wait for a fresh\n"
            "  IBKR account snapshot (< 24 h), or pass --balance USD explicitly.",
            file=sys.stderr,
        )
        raise SystemExit(2)

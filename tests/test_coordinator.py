"""
Unit tests for Coordinator signal fusion and confidence scoring.

Both combine_signals() and confidence() are static methods with no I/O,
so these tests run entirely offline and complete in milliseconds.

Run with:
    python3 -m pytest tests/ -v
"""

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from orchestrator.coordinator import Coordinator

def combine(sentiment_signal, technical_signal):
    """Label-only adapter — combine_signals now returns (label, confidence)."""
    return Coordinator.combine_signals(sentiment_signal, technical_signal)[0]


conf = Coordinator.confidence


# ===========================================================================
# combine_signals — all 9 cells of the fusion matrix
# ===========================================================================

class TestCombineSignals:
    """Verify every cell in the fusion matrix."""

    # --- STRONG signals ---
    def test_buy_buy_gives_strong_buy(self):
        assert combine("BUY", "BUY") == "STRONG BUY"

    def test_sell_sell_gives_strong_sell(self):
        assert combine("SELL", "SELL") == "STRONG SELL"

    # --- WEAK signals ---
    def test_buy_hold_gives_weak_buy(self):
        assert combine("BUY", "HOLD") == "WEAK BUY"

    def test_sell_hold_gives_weak_sell(self):
        assert combine("SELL", "HOLD") == "WEAK SELL"

    # --- CONFLICTING ---
    def test_buy_sell_gives_conflicting(self):
        assert combine("BUY", "SELL") == "CONFLICTING"

    def test_sell_buy_gives_conflicting(self):
        assert combine("SELL", "BUY") == "CONFLICTING"

    # --- HOLD (technical signal ignored when sentiment is neutral) ---
    def test_hold_hold_gives_hold(self):
        assert combine("HOLD", "HOLD") == "HOLD"

    def test_hold_buy_gives_hold(self):
        assert combine("HOLD", "BUY") == "HOLD"

    def test_hold_sell_gives_hold(self):
        assert combine("HOLD", "SELL") == "HOLD"


# ===========================================================================
# confidence — scaling behaviour
# ===========================================================================

class TestConfidence:
    """Confidence should scale with sentiment strength and combined signal type."""

    # --- STRONG BUY / SELL: range [0.60, 1.00] ---

    def test_strong_buy_full_sentiment_gives_max_confidence(self):
        assert conf("STRONG BUY", 1.0) == 1.0

    def test_strong_sell_full_sentiment_gives_max_confidence(self):
        assert conf("STRONG SELL", -1.0) == 1.0

    def test_strong_buy_minimum_sentiment_gives_0_6(self):
        # avg_score = 0.0 → 0.6 + 0*0.4 = 0.6
        assert conf("STRONG BUY", 0.0) == 0.6

    def test_strong_signal_scales_between_0_6_and_1_0(self):
        c = conf("STRONG BUY", 0.5)
        assert 0.6 <= c <= 1.0

    # --- WEAK BUY / SELL: range [0.35, 0.60] ---
    # Floor raised from 0.30 to 0.35 and technical confidence blended in so
    # that a normal trending market produces 40-60% confidence.

    def test_weak_buy_full_sentiment_gives_0_6(self):
        assert conf("WEAK BUY", 1.0) == 0.6

    def test_weak_sell_full_sentiment_gives_0_6(self):
        assert conf("WEAK SELL", -1.0) == 0.6

    def test_weak_buy_zero_sentiment_gives_0_35(self):
        # Floor raised to 0.35 (sentiment-only fallback)
        assert conf("WEAK BUY", 0.0) == 0.35

    def test_weak_signal_scales_between_0_35_and_0_6(self):
        c = conf("WEAK SELL", 0.3)
        assert 0.35 <= c <= 0.6

    # --- CONFLICTING: fixed 0.10 ---

    def test_conflicting_is_always_0_10(self):
        assert conf("CONFLICTING", 1.0)  == 0.10
        assert conf("CONFLICTING", -1.0) == 0.10
        assert conf("CONFLICTING", 0.0)  == 0.10

    # --- HOLD: data-driven, scales 0.0-0.40 with input strength (Phase B) ---

    def test_hold_is_data_driven(self):
        # 0 input → 0 confidence; max input → 0.40 cap
        assert conf("HOLD", 0.0)  == 0.0
        assert conf("HOLD", 1.0)  == 0.40
        assert conf("HOLD", -1.0) == 0.40
        # Monotonic in |avg_score|
        assert conf("HOLD", 0.3) < conf("HOLD", 0.8)

    # --- Confidence is always within [0, 1] ---

    @pytest.mark.parametrize("signal,score", [
        ("STRONG BUY",  0.31),
        ("STRONG SELL", -0.31),
        ("WEAK BUY",    0.31),
        ("WEAK SELL",   -0.31),
        ("CONFLICTING", 0.5),
        ("HOLD",        0.0),
    ])
    def test_confidence_always_in_0_to_1(self, signal, score):
        c = conf(signal, score)
        assert 0.0 <= c <= 1.0

    # --- Symmetry: positive and negative avg_score give same confidence ---

    @pytest.mark.parametrize("signal", ["STRONG BUY", "STRONG SELL"])
    def test_strong_signals_symmetric_around_zero(self, signal):
        assert conf(signal, 0.7) == conf(signal, -0.7)

    @pytest.mark.parametrize("signal", ["WEAK BUY", "WEAK SELL"])
    def test_weak_signals_symmetric_around_zero(self, signal):
        assert conf(signal, 0.4) == conf(signal, -0.4)

    # --- Monotonicity: higher |avg_score| → higher confidence ---

    def test_strong_buy_confidence_increases_with_sentiment_strength(self):
        low  = conf("STRONG BUY", 0.3)
        high = conf("STRONG BUY", 0.9)
        assert high > low

    def test_weak_buy_confidence_increases_with_sentiment_strength(self):
        low  = conf("WEAK BUY", 0.3)
        high = conf("WEAK BUY", 0.9)
        assert high > low


# ===========================================================================
# confidence — volume adjustments
# ===========================================================================

class TestConfidenceVolume:
    """Volume confirmation should boost confidence; low RVOL should reduce it."""

    def test_volume_confirmed_boosts_strong_buy(self):
        base = conf("STRONG BUY", 0.5)
        boosted = conf("STRONG BUY", 0.5, volume_confirmed=True)
        assert boosted == round(base + 0.10, 2)

    def test_volume_confirmed_boosts_weak_sell(self):
        base = conf("WEAK SELL", 0.5)
        boosted = conf("WEAK SELL", 0.5, volume_confirmed=True)
        assert boosted == round(base + 0.10, 2)

    def test_low_rvol_does_not_reduce_strong_buy(self):
        """Low rvol penalty was removed — rvol < 1.0 is normal intraday."""
        base = conf("STRONG BUY", 0.5)
        same = conf("STRONG BUY", 0.5, rvol=0.5)
        assert same == base

    def test_low_rvol_does_not_reduce_weak_sell(self):
        """Low rvol penalty was removed — rvol < 1.0 is normal intraday."""
        base = conf("WEAK SELL", 0.5)
        same = conf("WEAK SELL", 0.5, rvol=0.5)
        assert same == base

    def test_volume_does_not_affect_hold(self):
        assert conf("HOLD", 0.5, volume_confirmed=True) == conf("HOLD", 0.5)
        assert conf("HOLD", 0.5, rvol=0.3) == conf("HOLD", 0.5)

    def test_volume_does_not_affect_conflicting(self):
        assert conf("CONFLICTING", 0.5, volume_confirmed=True) == conf("CONFLICTING", 0.5)

    def test_confidence_clamped_to_1_with_boost(self):
        # STRONG BUY with max sentiment = 1.0, then +0.10 should still be 1.0
        c = conf("STRONG BUY", 1.0, volume_confirmed=True)
        assert c == 1.0

    def test_confidence_floor_with_low_rvol(self):
        # WEAK BUY with 0.0 sentiment = 0.35 (floor raised; no rvol penalty)
        c = conf("WEAK BUY", 0.0, rvol=0.3)
        assert c == 0.35
        assert c >= 0.0


# ===========================================================================
# confidence -- technical confidence blending
# ===========================================================================

class TestConfidenceTechnicalBlend:
    """When technical_confidence is provided, it blends with sentiment strength."""

    def test_technical_confidence_boosts_weak_signal(self):
        """A WEAK BUY with moderate sentiment (0.35) and strong technical (0.5)
        should produce confidence in the 40-60% range."""
        # blended = 0.35*0.6 + 0.5*0.4 = 0.21 + 0.20 = 0.41
        # base = 0.35 + 0.41*0.25 = 0.4525 -> 0.45
        c = conf("WEAK BUY", 0.35, technical_confidence=0.5)
        assert 0.40 <= c <= 0.60, f"Expected 40-60% for normal trend, got {c}"

    def test_strong_signal_with_high_technical_confidence(self):
        """STRONG BUY with moderate sentiment + high technical confidence
        should produce high confidence."""
        # blended = 0.4*0.6 + 0.65*0.4 = 0.24 + 0.26 = 0.50
        # base = 0.6 + 0.50*0.4 = 0.80
        c = conf("STRONG BUY", 0.4, technical_confidence=0.65)
        assert 0.75 <= c <= 0.85, f"Expected 75-85%, got {c}"

    def test_technical_confidence_none_falls_back_to_sentiment(self):
        """When technical_confidence is None, the result should match the
        sentiment-only calculation (backward compatibility)."""
        with_none = conf("WEAK BUY", 0.4, technical_confidence=None)
        without = conf("WEAK BUY", 0.4)
        assert with_none == without

    def test_weak_buy_moderate_sentiment_strong_technical_hits_target(self):
        """Core scenario: sentiment avg_score ~0.35 (just above BUY_THRESHOLD),
        technical agent returned BUY but combined is WEAK BUY (because tech=HOLD
        for this scenario).  Technical adjusted_confidence = 0.5.
        The result should be in the 40-60% range."""
        c = conf("WEAK BUY", 0.35, technical_confidence=0.5)
        assert 0.40 <= c <= 0.60

    def test_technical_affects_hold(self):
        """Phase B: HOLD is data-driven (blended * 0.4), so a stronger
        technical signal raises HOLD confidence."""
        low  = conf("HOLD", 0.5, technical_confidence=0.2)
        high = conf("HOLD", 0.5, technical_confidence=0.9)
        assert high > low
        # Both still bounded by the 0.40 HOLD cap
        assert low <= 0.40 and high <= 0.40

    def test_technical_does_not_affect_conflicting(self):
        """CONFLICTING confidence is fixed at 0.10 regardless."""
        c = conf("CONFLICTING", 0.5, technical_confidence=0.8)
        assert c == 0.10

    def test_higher_technical_confidence_increases_weak_signal(self):
        """Monotonicity: higher technical confidence -> higher confidence."""
        low = conf("WEAK BUY", 0.3, technical_confidence=0.25)
        high = conf("WEAK BUY", 0.3, technical_confidence=0.60)
        assert high > low

    def test_higher_technical_confidence_increases_strong_signal(self):
        """Monotonicity: higher technical confidence -> higher confidence."""
        low = conf("STRONG BUY", 0.3, technical_confidence=0.25)
        high = conf("STRONG BUY", 0.3, technical_confidence=0.60)
        assert high > low

    def test_weak_signal_never_exceeds_0_6_without_volume(self):
        """WEAK signals are capped at 0.60 before volume adjustment."""
        c = conf("WEAK BUY", 1.0, technical_confidence=1.0)
        assert c == 0.60

    def test_weak_signal_with_volume_can_exceed_0_6(self):
        """Volume boost on top of max WEAK should produce 0.70."""
        c = conf("WEAK BUY", 1.0, technical_confidence=1.0, volume_confirmed=True)
        assert c == 0.70


# ===========================================================================
# End-to-end: bullish setup produces BUY with 40-60% confidence
# ===========================================================================

class TestBullishSetupConfidence:
    """Verify that a realistic bullish market scenario produces the expected
    confidence level when sentiment and technical signals are combined."""

    def test_typical_bullish_trend_produces_40_to_60_confidence(self):
        """
        Scenario: normal trending market.
        - Sentiment: avg_score = 0.35 (modestly bullish, above BUY threshold).
        - Technical: RSI=45 (mildly oversold, +0.5), MACD histogram positive (+1),
          bullish SMA alignment (+1) -> score 2.5 -> BUY signal.
          Technical adjusted_confidence = 0.5 (base for BUY).

        Combined: BUY + BUY = STRONG BUY.
        Confidence = 0.6 + blended*0.4 where blended = 0.35*0.6 + 0.5*0.4 = 0.41.
        Result = 0.6 + 0.41*0.4 = 0.764 -> ~76%.

        When technical is HOLD (more common in mild trends):
        Combined: BUY + HOLD = WEAK BUY.
        Confidence = 0.35 + blended*0.25 = 0.35 + 0.41*0.25 = 0.4525 -> 45%.
        """
        # WEAK BUY case (most common: sentiment BUY + technical HOLD)
        c_weak = conf("WEAK BUY", 0.35, technical_confidence=0.5)
        assert 0.40 <= c_weak <= 0.60, (
            f"WEAK BUY with moderate sentiment + technical should be 40-60%, got {c_weak}"
        )

        # STRONG BUY case (both agree)
        c_strong = conf("STRONG BUY", 0.35, technical_confidence=0.5)
        assert c_strong > c_weak, "STRONG BUY should always beat WEAK BUY"
        assert c_strong >= 0.60, f"STRONG BUY should be at least 60%, got {c_strong}"

    def test_end_to_end_signal_rules_plus_confidence(self):
        """
        Full integration: build indicators -> apply signal rules -> compute
        combined confidence.  Verifies the entire chain from raw indicators
        to a final 40-60% confidence number.
        """
        from agents.technical_agent import TechnicalAgent

        # Known bullish indicators
        ind = {
            "rsi": 45.0,                 # mildly oversold -> +0.5
            "macd_bull_cross": True,      # bullish crossover -> +2
            "macd_bear_cross": False,
            "macd_hist": 0.5,            # positive momentum -> +1
            "price": 160.0,
            "bb_lower": 148.0,
            "bb_upper": 172.0,
            "sma_20": 158.0,             # bullish alignment -> +1
            "sma_50": 154.0,
            "golden_cross_recent": False,
            "death_cross_recent": False,
        }

        signal, reasons = TechnicalAgent._apply_signal_rules(ind)
        assert signal == "BUY", f"Expected BUY, got {signal}; reasons: {reasons}"

        # Compute technical confidence
        tech_conf, _ = TechnicalAgent._apply_confidence_adjustments(signal, {
            **ind,
            "adx": None, "sma_200": None, "price": 160.0,
            "trend_strength": None,
            "bull_flag_breakout": False,
            "wedge_type": None, "wedge_breakout": False,
            "death_cross_recent": False,
        })
        assert tech_conf == 0.5, f"Base tech confidence for BUY should be 0.5, got {tech_conf}"

        # Combine: sentiment BUY (avg_score=0.35) + technical BUY -> STRONG BUY
        combined = combine("BUY", signal)
        assert combined == "STRONG BUY"

        c = conf(combined, 0.35, technical_confidence=tech_conf)
        assert c >= 0.60, f"STRONG BUY should be >= 60%, got {c}"

        # More common: sentiment BUY + technical HOLD -> WEAK BUY
        combined_weak = combine("BUY", "HOLD")
        c_weak = conf(combined_weak, 0.35, technical_confidence=tech_conf)
        assert 0.40 <= c_weak <= 0.60, (
            f"WEAK BUY with moderate sentiment + tech confidence 0.5 "
            f"should be 40-60%, got {c_weak}"
        )


# ===========================================================================
# Signal-type confidence floor enforcement (Q-014: always applied post-fusion)
# ===========================================================================

class TestSignalFloorEnforcement:
    """Confidence must not drop below the signal-type minimum floor.

    Q-014 removed the bull/bear debate; the floor clamp that used to live
    inside the debate block is now applied UNCONDITIONALLY after signal
    fusion via ``Coordinator._apply_signal_floor`` — these tests exercise
    that real method, not a replica.
    """

    @staticmethod
    def _apply_floor(signal: str, conf: float) -> float:
        return Coordinator._apply_signal_floor("TEST", signal, conf)

    def test_weak_buy_never_below_035(self):
        """Even a very low fused confidence keeps WEAK BUY >= 0.35."""
        assert self._apply_floor("WEAK BUY", 0.15) == 0.35
        assert self._apply_floor("WEAK BUY", 0.0) == 0.35
        assert self._apply_floor("WEAK BUY", 0.34) == 0.35

    def test_weak_buy_above_floor_unchanged(self):
        """If fused confidence is already above the floor, it stays."""
        assert self._apply_floor("WEAK BUY", 0.45) == 0.45

    def test_weak_sell_never_below_035(self):
        assert self._apply_floor("WEAK SELL", 0.10) == 0.35

    def test_strong_buy_never_below_060(self):
        """STRONG BUY must stay >= 0.60."""
        assert self._apply_floor("STRONG BUY", 0.40) == 0.60
        assert self._apply_floor("STRONG BUY", 0.59) == 0.60

    def test_strong_buy_above_floor_unchanged(self):
        assert self._apply_floor("STRONG BUY", 0.75) == 0.75

    def test_strong_sell_never_below_060(self):
        assert self._apply_floor("STRONG SELL", 0.30) == 0.60

    def test_hold_no_floor_phase_b(self):
        """Phase B: HOLD has no floor — data-driven values (e.g. 0.20)
        survive instead of being clamped up to 0.25."""
        assert self._apply_floor("HOLD", 0.20) == 0.20
        assert self._apply_floor("HOLD", 0.10) == 0.10
        assert self._apply_floor("HOLD", 0.0)  == 0.0

    def test_conflicting_stays_at_010(self):
        """CONFLICTING floor is 0.10."""
        assert self._apply_floor("CONFLICTING", 0.05) == 0.10
        assert self._apply_floor("CONFLICTING", 0.10) == 0.10

    def test_floor_applied_without_debate_weak_buy(self):
        """Q-014 regression: the floor fires with NO debate in the pipeline —
        a fused WEAK BUY below 0.35 is clamped up to exactly 0.35."""
        assert Coordinator._apply_signal_floor("AAPL", "WEAK BUY", 0.20) == 0.35

    def test_floor_applied_without_debate_strong_signals(self):
        """Q-014 regression: STRONG signals below 0.60 are clamped to 0.60."""
        assert Coordinator._apply_signal_floor("AAPL", "STRONG BUY", 0.50) == 0.60
        assert Coordinator._apply_signal_floor("AAPL", "STRONG SELL", 0.42) == 0.60

    def test_floor_map_matches_module_constant(self):
        """The helper reads the module-level _SIGNAL_FLOORS map."""
        from orchestrator.coordinator import _SIGNAL_FLOORS
        assert _SIGNAL_FLOORS == {
            "STRONG BUY": 0.60, "STRONG SELL": 0.60,
            "WEAK BUY": 0.35, "WEAK SELL": 0.35,
            "CONFLICTING": 0.10,
        }
        for sig, floor in _SIGNAL_FLOORS.items():
            assert self._apply_floor(sig, 0.0) == floor


# ===========================================================================
# Signal event logging without debate (Q-014)
# ===========================================================================

class TestSignalEventNoDebate:
    """After Q-014, signal_events rows must carry bull_case=None,
    bear_case=None, and a debate_outcome without debate-derived values."""

    @staticmethod
    def _make_result(**overrides):
        result = {
            "ticker": "AAPL",
            "combined_signal": "WEAK BUY",
            "confidence": 0.35,
            "technical": {"indicators": {"price": 180.0, "rsi": 45.0}},
            "sentiment": {"avg_score": 0.4, "source_breakdown": {}},
            "execution": {},
        }
        result.update(overrides)
        return result

    def _logged_row(self, result):
        from unittest.mock import MagicMock
        coordinator = Coordinator.__new__(Coordinator)
        coordinator.signal_logger = MagicMock()
        coordinator._log_signal_event(result, session="US_OPEN")
        coordinator.signal_logger.log.assert_called_once()
        return coordinator.signal_logger.log.call_args[0][0]

    def test_bull_and_bear_case_are_none(self):
        row = self._logged_row(self._make_result())
        assert row["bull_case"] is None
        assert row["bear_case"] is None

    def test_debate_outcome_skipped_for_regular_signal(self):
        row = self._logged_row(self._make_result())
        assert row["debate_outcome"] == "skipped"

    def test_debate_outcome_scanner_tag_preserved(self):
        """The scanner_no_debate tag (a different write) must survive."""
        row = self._logged_row(self._make_result(is_scanner_candidate=True))
        assert row["debate_outcome"] == "scanner_no_debate"
        assert row["bull_case"] is None
        assert row["bear_case"] is None


# ===========================================================================
# Session propagation
# ===========================================================================

class TestSessionPropagation:
    """Verify that a session name passed to _log_signal_event and
    _log_strategy_result reaches the SignalLogger."""

    def test_session_passed_to_signal_logger_via_log_signal_event(self):
        """When session='US_OPEN' is passed to _log_signal_event, the
        SignalLogger.log() call should receive session='US_OPEN'."""
        from unittest.mock import MagicMock, patch

        coordinator = Coordinator.__new__(Coordinator)
        coordinator.signal_logger = MagicMock()

        fake_result = {
            "ticker": "AAPL",
            "combined_signal": "STRONG BUY",
            "confidence": 0.85,
            "technical": {
                "indicators": {"price": 180.0, "rsi": 45.0, "sma_50": 175.0, "rvol": 1.5},
            },
            "sentiment": {"avg_score": 0.6, "source_breakdown": {}},
            "execution": {},
        }

        coordinator._log_signal_event(fake_result, session="US_OPEN")

        coordinator.signal_logger.log.assert_called_once()
        logged = coordinator.signal_logger.log.call_args[0][0]
        assert logged["session"] == "US_OPEN"

    def test_session_passed_to_signal_logger_via_log_strategy_result(self):
        """When session='MIDDAY' is passed to _log_strategy_result, the
        SignalLogger.log() call should receive session='MIDDAY'."""
        from unittest.mock import MagicMock

        coordinator = Coordinator.__new__(Coordinator)
        coordinator.signal_logger = MagicMock()

        fake_strategy = MagicMock()
        fake_strategy.strategy_name = "TrendFollowing"
        fake_strategy.signal = "BUY"
        fake_strategy.confidence = 75.0
        fake_strategy.indicators = {"price": 180.0, "rsi": 45.0, "sma_50": 175.0}

        coordinator._log_strategy_result("AAPL", fake_strategy, session="MIDDAY")

        coordinator.signal_logger.log.assert_called_once()
        logged = coordinator.signal_logger.log.call_args[0][0]
        assert logged["session"] == "MIDDAY"

    def test_session_defaults_to_none(self):
        """Without a session argument, session should be None (backward compat)."""
        from unittest.mock import MagicMock

        coordinator = Coordinator.__new__(Coordinator)
        coordinator.signal_logger = MagicMock()

        fake_result = {
            "ticker": "AAPL",
            "combined_signal": "HOLD",
            "confidence": 0.25,
            "technical": {"indicators": {}},
            "sentiment": {"avg_score": 0.0, "source_breakdown": {}},
            "execution": {},
        }

        coordinator._log_signal_event(fake_result)

        logged = coordinator.signal_logger.log.call_args[0][0]
        assert logged["session"] is None


# ===========================================================================
# Cached US_OPEN execution path — PortfolioManager gate + register_position
# ===========================================================================

class TestCachedUSOpenPortfolioGate:
    """Verify that _execute_forward_signals_async honours the PortfolioManager
    can_add_position gate and registers metadata after a successful BUY.

    Was missing on 2026-05-04: AAPL/MSFT/XOM executed via this path with
    no metadata row in position_metadata, and no portfolio cap enforcement
    beyond duplicate-ticker. See coordinator.py:_execute_forward_signals_async.
    """

    def _make_coordinator(self):
        from unittest.mock import MagicMock, AsyncMock
        from orchestrator.coordinator import Coordinator

        c = Coordinator.__new__(Coordinator)
        c.db = MagicMock()
        c.db.get_cached_signal.return_value = {
            "signal": "WEAK BUY",
            "confidence": 0.42,
            "price_at_signal": 100.0,
            "strategy": "momentum",
            "sentiment_score": 0.2,
        }
        c.db.get_portfolio_position.return_value = None  # no duplicate

        c.market_data = MagicMock()
        c.market_data.fetch.return_value = {"price": 100.5, "degraded": False}

        c.signal_logger = MagicMock()
        c.signal_logger.get_pending_forward_signals.return_value = []

        c.risk_agent = MagicMock()
        c.risk_agent.run.return_value = {
            "skipped": False,
            "direction": "BUY",
            "shares": 10,
            "stop_loss": 95.0,
            "take_profit": 110.0,
        }

        c.paper_trader = MagicMock()
        c.paper_trader.track_trade.return_value = {
            "trade_id": 999, "price": 100.5,
        }

        c._portfolio_manager = MagicMock()
        c._has_alpaca_position = lambda _t: False
        return c

    def test_pm_gate_blocks_track_trade(self):
        """can_add_position returning (False, reason) prevents track_trade."""
        import asyncio
        c = self._make_coordinator()
        c._portfolio_manager.can_add_position.return_value = (
            False, "Max 8 positions reached",
        )

        result = asyncio.run(c._execute_forward_signals_async(
            "AAPL",
            account_balance=10_000.0,
            execute=True,
            api_semaphore=asyncio.Semaphore(1),
            data_semaphore=asyncio.Semaphore(1),
            db_lock=asyncio.Lock(),
        ))

        c._portfolio_manager.can_add_position.assert_called_once()
        c.paper_trader.track_trade.assert_not_called()
        c._portfolio_manager.register_position.assert_not_called()
        assert result["execution"] is None

    def test_pm_gate_allows_then_registers(self):
        """When can_add_position allows, track_trade fires and metadata
        is registered with the resolved strategy name."""
        import asyncio
        c = self._make_coordinator()
        c._portfolio_manager.can_add_position.return_value = (True, "")

        result = asyncio.run(c._execute_forward_signals_async(
            "AAPL",
            account_balance=10_000.0,
            execute=True,
            api_semaphore=asyncio.Semaphore(1),
            data_semaphore=asyncio.Semaphore(1),
            db_lock=asyncio.Lock(),
        ))

        c._portfolio_manager.can_add_position.assert_called_once()
        # Strategy name should resolve to cached signal_events.strategy
        args, kwargs = c._portfolio_manager.can_add_position.call_args
        assert "momentum" in (list(args) + list(kwargs.values()))

        c.paper_trader.track_trade.assert_called_once()
        c._portfolio_manager.register_position.assert_called_once()
        reg_kwargs = c._portfolio_manager.register_position.call_args.kwargs
        assert reg_kwargs["ticker"] == "AAPL"
        assert reg_kwargs["strategy"] == "momentum"
        assert result["execution"] is not None


# ===========================================================================
# EOD BUY guardrail (Bug 2, 2026-05-16)
# ===========================================================================

class TestEODBuyGuardrail:
    """EOD session emits BUYs after the US close. IBKR returns Warning 399
    and holds them for the next session; our 30s timeout then cancels every
    one (12-for-12 cancellation, week of 2026-05-12). The fix is to log
    the signal but skip the placeOrder. SELLs (stops/TPs/exits) remain
    enabled because closing a position at EOD is still meaningful.
    """

    def _make_coordinator(self, *, direction="BUY"):
        from unittest.mock import MagicMock
        from orchestrator.coordinator import Coordinator

        c = Coordinator.__new__(Coordinator)
        c.db = MagicMock()
        c.db.get_cached_signal.return_value = {
            "signal": "WEAK BUY" if direction == "BUY" else "WEAK SELL",
            "confidence": 0.42,
            "price_at_signal": 100.0,
            "strategy": "momentum",
            "sentiment_score": 0.2,
        }
        c.db.get_portfolio_position.return_value = (
            None if direction == "BUY"
            else {"ticker": "AAPL", "shares": 10, "avg_price": 100.0}
        )

        c.market_data = MagicMock()
        c.market_data.fetch.return_value = {"price": 100.5, "degraded": False}

        c.signal_logger = MagicMock()
        c.signal_logger.get_pending_forward_signals.return_value = []

        c.risk_agent = MagicMock()
        c.risk_agent.run.return_value = {
            "skipped": False,
            "direction": direction,
            "shares": 10,
            "stop_loss": 95.0,
            "take_profit": 110.0,
        }

        c.paper_trader = MagicMock()
        c.paper_trader.track_trade.return_value = {
            "trade_id": 999, "price": 100.5,
        }

        c._portfolio_manager = MagicMock()
        c._portfolio_manager.can_add_position.return_value = (True, "")
        c._has_alpaca_position = lambda _t: False
        return c

    def test_eod_buy_skipped(self):
        """EOD session + BUY direction → track_trade NOT called and
        execution is None on the returned result. The signal still gets
        logged via _log_signal_event (downstream of the gate)."""
        import asyncio
        c = self._make_coordinator(direction="BUY")

        result = asyncio.run(c._execute_forward_signals_async(
            "AAPL",
            account_balance=10_000.0,
            execute=True,
            api_semaphore=asyncio.Semaphore(1),
            data_semaphore=asyncio.Semaphore(1),
            db_lock=asyncio.Lock(),
            session="EOD",
        ))

        c.paper_trader.track_trade.assert_not_called()
        c._portfolio_manager.register_position.assert_not_called()
        assert result["execution"] is None

    def test_eod_sell_still_fires(self):
        """EOD session + SELL direction → track_trade IS called.
        Stops/TPs/exits must still execute at EOD."""
        import asyncio
        c = self._make_coordinator(direction="SELL")

        asyncio.run(c._execute_forward_signals_async(
            "AAPL",
            account_balance=10_000.0,
            execute=True,
            api_semaphore=asyncio.Semaphore(1),
            data_semaphore=asyncio.Semaphore(1),
            db_lock=asyncio.Lock(),
            session="EOD",
        ))

        c.paper_trader.track_trade.assert_called_once()
        kwargs = c.paper_trader.track_trade.call_args.kwargs
        assert kwargs["action"] == "SELL"


# ===========================================================================
# F2 sanity gate — forward SL/TP override vs actual fill (2026-07-02 replay)
# ===========================================================================

class TestF2ForwardOverrideSanityGate:
    """Per-leg sanity gate on the forward-signal SL/TP override in
    _execute_forward_signals_async (long-only BUY path).

    On 2026-07-02 stale US_PRE forward levels were adopted unchecked:
    TRGP and VRT got a stop-loss ABOVE the fill, AAPL a take-profit
    BELOW the fill. The gate adopts a forward level only when it sits
    on the correct side of the actual fill price (SL < fill, TP > fill);
    a wrong-side level keeps the fresh risk_agent value and logs a
    WARNING.

    Since the F2 chokepoint migration (R-spec v1.1) the gate lives in
    orchestrator/level_gate; this site's former inline comparisons,
    WARNINGs, and broad fail-to-fresh try/except were replaced by helper
    calls per pending signal (S6a). Since 2026-09-07 the site calls the
    PAIR helper (apply_level_pair_override): a rejected leg keeps BOTH
    fresh levels, so SL and TP never come from different runs (the
    2026-09-01/02 R:R spread, docs/DATA_INTEGRITY_2026-09-03.md).
    """

    # Fresh risk_agent levels per case (correct-side, distinct from the
    # forward levels so accept vs reject is unambiguous). Since the
    # level-integrity invariant v2 (model_mismatch, tolerance 0.05, on
    # both legs since 2026-09-07) the synthetic fresh level of the leg
    # that passes on its own must sit within tolerance of the forward
    # level — AAPL's fresh SL and TRGP/VRT's fresh TP are chosen
    # accordingly; the wrong-side leg rejects before the invariant runs.
    FRESH = {
        "TRGP": (254.89, 289.50),
        "VRT": (306.71, 399.00),
        "AAPL": (283.60, 320.17),
        "HLTH": (98.50, 103.00),
    }

    def _make_coordinator(self, *, fill, fwd_sl, fwd_tp, fresh_sl, fresh_tp):
        from unittest.mock import MagicMock
        from orchestrator.coordinator import Coordinator

        c = Coordinator.__new__(Coordinator)
        c.db = MagicMock()
        c.db.get_cached_signal.return_value = {
            "signal": "WEAK BUY",
            "confidence": 0.42,
            "price_at_signal": fill,  # zero drift → forward stays confirmed
            "strategy": "momentum",
            "sentiment_score": 0.2,
        }
        c.db.get_portfolio_position.return_value = None

        c.market_data = MagicMock()
        c.market_data.fetch.return_value = {"price": fill, "degraded": False}

        c.signal_logger = MagicMock()
        c.signal_logger.get_pending_forward_signals.return_value = [{
            "id": 4711,
            "signal": "WEAK BUY",
            "price_at_signal": fill,
            "stop_loss": fwd_sl,
            "take_profit": fwd_tp,
            "strategy_name": "momentum",
        }]

        c.risk_agent = MagicMock()
        c.risk_agent.run.return_value = {
            "skipped": False,
            "direction": "BUY",
            "shares": 10,
            "stop_loss": fresh_sl,
            "take_profit": fresh_tp,
        }

        c.paper_trader = MagicMock()
        c.paper_trader.track_trade.return_value = {
            "trade_id": 999, "price": fill,
        }

        c._portfolio_manager = MagicMock()
        c._portfolio_manager.can_add_position.return_value = (True, "")
        c._has_alpaca_position = lambda _t: False
        return c

    def _run(self, c, ticker):
        import asyncio
        return asyncio.run(c._execute_forward_signals_async(
            ticker,
            account_balance=10_000.0,
            execute=True,
            api_semaphore=asyncio.Semaphore(1),
            data_semaphore=asyncio.Semaphore(1),
            db_lock=asyncio.Lock(),
        ))

    @staticmethod
    def _f2_warnings(caplog):
        return [
            r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING
            and r.getMessage().startswith("F2-gate")
        ]

    @pytest.mark.parametrize(
        "ticker,fill,fwd_sl,fwd_tp,wrong_leg",
        [
            ("TRGP", 257.67, 262.7772, 289.8278, "sl"),
            ("VRT", 310.00, 328.1236, 399.2282, "sl"),
            ("AAPL", 304.92, 283.5728, 300.9344, "tp"),
        ],
    )
    def test_replay_2026_07_02(
        self, caplog, ticker, fill, fwd_sl, fwd_tp, wrong_leg,
    ):
        """Replay of the three 2026-07-02 fills with the real forward
        levels: the wrong-side leg is rejected (WARNING) and — pair rule —
        the other leg is held back as pair_rejected, so BOTH fresh
        levels execute. (Before 2026-09-07 the correct-side leg was
        adopted alone, i.e. a mixed pair.)"""
        fresh_sl, fresh_tp = self.FRESH[ticker]
        c = self._make_coordinator(
            fill=fill, fwd_sl=fwd_sl, fwd_tp=fwd_tp,
            fresh_sl=fresh_sl, fresh_tp=fresh_tp,
        )
        with caplog.at_level(logging.WARNING, logger="orchestrator.level_gate"):
            result = self._run(c, ticker)

        risk = result["risk"]
        assert risk["stop_loss"] == fresh_sl
        assert risk["take_profit"] == fresh_tp

        warnings = self._f2_warnings(caplog)
        assert len(warnings) == 2, "one line per leg"
        other_leg = "tp" if wrong_leg == "sl" else "sl"
        wrong_cand = fwd_sl if wrong_leg == "sl" else fwd_tp
        wrong_fresh = fresh_sl if wrong_leg == "sl" else fresh_tp
        other_cand = fwd_tp if wrong_leg == "sl" else fwd_sl
        other_fresh = fresh_tp if wrong_leg == "sl" else fresh_sl
        assert any(
            f"origin=forward leg={wrong_leg} reason=wrong_side candidate={wrong_cand} "
            f"fill={fill} kept fresh={wrong_fresh}" in w
            for w in warnings
        )
        assert any(
            f"origin=forward leg={other_leg} reason=pair_rejected candidate={other_cand} "
            f"other_leg={wrong_leg}:wrong_side fill={fill} kept fresh={other_fresh}" in w
            for w in warnings
        )

        # The trade executes with the gated levels.
        kwargs = c.paper_trader.track_trade.call_args.kwargs
        assert kwargs["stop_loss"] == risk["stop_loss"]
        assert kwargs["take_profit"] == risk["take_profit"]

    def test_healthy_forward_levels_pass_through_unchanged(self, caplog):
        """Correct-side forward levels are adopted verbatim (level
        continuity: the exact objects, no transformation) and no
        F2-gate WARNING is emitted."""
        # both legs within invariant tolerance of the fresh levels:
        # sl |98.50 − 98.45| / (100 − 98.50) = 0.0333 ≤ 0.05
        # tp |103.00 − 103.10| / (103.00 − 100) = 0.0333 ≤ 0.05
        fresh_sl, fresh_tp = self.FRESH["HLTH"]
        c = self._make_coordinator(
            fill=100.00, fwd_sl=98.45, fwd_tp=103.10,
            fresh_sl=fresh_sl, fresh_tp=fresh_tp,
        )
        fwd_row = c.signal_logger.get_pending_forward_signals.return_value[0]

        with caplog.at_level(logging.WARNING, logger="orchestrator.coordinator"):
            result = self._run(c, "HLTH")

        risk = result["risk"]
        # Byte-identical pass-through: same objects as in the forward row.
        assert risk["stop_loss"] is fwd_row["stop_loss"]
        assert risk["take_profit"] is fwd_row["take_profit"]
        assert risk["stop_loss"] == 98.45
        assert risk["take_profit"] == 103.10
        assert self._f2_warnings(caplog) == []

        kwargs = c.paper_trader.track_trade.call_args.kwargs
        assert kwargs["stop_loss"] == 98.45
        assert kwargs["take_profit"] == 103.10

    def test_corrupt_forward_value_raises(self):
        """MIGRATION NOTE (F2 chokepoint, R-spec v1.1 S6a): the former
        site-local broad try/except gave fail-to-fresh on a corrupt
        (non-numeric) forward level — both legs kept fresh, WARNING,
        trade executed. S6a replaced that try/except with the bare
        helper calls and the spec's adoption rule covers only
        None/fill_valid/side, so a non-comparable candidate now raises
        TypeError out of the pipeline and NO trade fires. This test
        pins that literal-spec behavior; flagged for review in the
        F2 build report (2026-08-20)."""
        fresh_sl, fresh_tp = self.FRESH["HLTH"]
        c = self._make_coordinator(
            fill=100.00, fwd_sl="corrupt-not-a-price", fwd_tp=106.00,
            fresh_sl=fresh_sl, fresh_tp=fresh_tp,
        )
        with pytest.raises(TypeError):
            self._run(c, "HLTH")

        # No half-applied trade: the exception aborts before execution.
        c.paper_trader.track_trade.assert_not_called()

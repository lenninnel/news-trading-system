"""
Coordinator — the central orchestrator for the News Trading System.

Single-agent pipeline (unchanged, backward-compatible):

    1. NewsFeed       → fetch headlines for a ticker
    2. MarketData     → fetch current price and fundamentals
    3. SentimentAgent → score each headline via Claude
    4. Aggregate      → compute average sentiment score → BUY / SELL / HOLD
    5. Database       → persist run + headline scores

Combined pipeline (run_combined):

    1–5 above (sentiment)
    6. TechnicalAgent → RSI, MACD, Bollinger, SMA → BUY / SELL / HOLD
    7. Fusion         → combine both signals into STRONG BUY / WEAK SELL / etc.
    8. RiskAgent      → position size, stop-loss, take-profit
    9. Database       → persist to combined_signals + risk_calculations tables

Signal fusion matrix
--------------------
Sentiment  Technical  Combined
─────────  ─────────  ─────────────
BUY        BUY        STRONG BUY
SELL       SELL       STRONG SELL
BUY        HOLD       WEAK BUY
SELL       HOLD       WEAK SELL
BUY        SELL       CONFLICTING
SELL       BUY        CONFLICTING
HOLD       *          HOLD

Per-trade strategy attribution (trade_history.strategy)
-------------------------------------------------------
At every ``paper_trader.track_trade`` call site we resolve which strategy
"owns" the trade and pass it as ``strategy=...`` so trade_history captures
attribution at the moment of execution.  Resolution rules:

    PEAD path (run_combined PEAD branch)         → "PEAD"
    PEAD-overridden cluster (run_combined_us_open
        when ``strat_name == "PEAD"``)           → "PEAD"
    Cluster-fused run_combined                   → "Combined"
    Cluster-fused run_combined_us_open           → "Combined"
    Cached US_OPEN executor                      → passes through
        ``strat_name`` (already resolved from
        ``signal_events.strategy`` / forward
        signal at line ~2263; "Combined", "PEAD",
        or a single-strategy label as recorded).

The cluster-fused paths cover signal_path ∈ {CLUSTER, CLUSTER_PARTIAL,
FUSION_FALLBACK} — every path that takes votes from Momentum + Pullback +
NewsCatalyst and emits an ensemble verdict.  This is intentionally
distinct from ``strat_name`` (= router primary), which still drives the
per-strategy portfolio caps but does *not* identify the signal source.
(The strategy SL/TP override was removed 2026-09-01 — SL and TP on the
analysis paths come solely from the RiskAgent; only forward-origin
candidates still route through level_gate.)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time as _time
from datetime import datetime, timezone


log = logging.getLogger(__name__)


def _bar_fields(bars, indicators: dict | None = None) -> dict:
    """signal_events bar-provenance fields for a daily frame.

    Prefers the ``bar_date``/``bar_close``/``bar_source`` keys TechnicalAgent
    puts on its indicators; derives them from the frame itself otherwise
    (strategy rows carry the same frame).  Never raises.
    """
    ind = indicators or {}
    if ind.get("bar_date") or ind.get("bar_close") is not None:
        return {
            "indicator_bar_date": ind.get("bar_date"),
            "indicator_bar_close": ind.get("bar_close"),
            "indicator_bar_source": ind.get("bar_source"),
        }
    try:
        from agents.technical_agent import bar_provenance
        prov = bar_provenance(bars)
    except Exception:
        prov = {}
    return {
        "indicator_bar_date": prov.get("bar_date"),
        "indicator_bar_close": prov.get("bar_close"),
        "indicator_bar_source": prov.get("bar_source"),
    }


def _live_fields(market: dict | None) -> dict:
    """signal_events live-price fields from a MarketData.fetch() result.

    ``live_price`` is the price the sizing / price guard saw; NULL when the
    fetch failed or was degraded (the coordinator then falls back to the
    indicator-bar close for analysis and blocks execution).
    """
    m = market or {}
    price = m.get("price")
    if price and not m.get("degraded"):
        return {"live_price": float(price), "live_price_source": m.get("source") or "unknown"}
    return {"live_price": None, "live_price_source": None}

from agents.regime_agent import RegimeAgent
from agents.regime_detector import RegimeDetector
from agents.risk_agent import RiskAgent
from agents.sentiment_agent import SentimentAgent
from agents.technical_agent import TechnicalAgent
from analytics.signal_logger import SignalLogger
from config.settings import (
    BUY_THRESHOLD,
    ENABLE_REGIME_FILTER,
    SELL_THRESHOLD,
    SOURCE_WEIGHTS,
    SOURCE_WEIGHTS_NO_NEWSAPI,
    SOURCE_WEIGHTS_NO_REDDIT,
    SOURCE_WEIGHTS_NO_REDDIT_NO_NEWSAPI,
)
from data.events_feed import get_days_to_earnings
from data.market_data import MarketData
from data.news_feed import NewsFeed
from data.marketaux_feed import MarketauxFeed
from data.social_feed import AdanosFeed, ApeWisdomFeed, RedditFeed, StockTwitsFeed, is_reddit_configured
from execution.broker_factory import create_trader
from execution.portfolio_manager import PortfolioManager
from orchestrator.cluster_detector import (
    GATE_CONFLICTING,
    GATE_REJECTED,
    ClusterDetector,
)
from orchestrator.level_gate import apply_level_pair_override
from utils.timeparse import age_minutes, parse_utc, to_iso_utc
from storage.database import Database
from strategies.base import StrategyResult
from strategies.momentum import MomentumStrategy
from strategies.news_catalyst import NewsCatalystStrategy
from strategies.pead_strategy import PEADStrategy
from strategies.pullback import PullbackStrategy
from strategies.router import get_strategy, strategy_label

# Maps (sentiment_signal, technical_signal) → combined label
_FUSION_TABLE: dict[tuple[str, str], str] = {
    ("BUY",  "BUY"):  "STRONG BUY",
    ("SELL", "SELL"): "STRONG SELL",
    ("BUY",  "HOLD"): "WEAK BUY",
    ("SELL", "HOLD"): "WEAK SELL",
    ("BUY",  "SELL"): "CONFLICTING",
    ("SELL", "BUY"):  "CONFLICTING",
    ("HOLD", "BUY"):  "HOLD",
    ("HOLD", "SELL"): "HOLD",
    ("HOLD", "HOLD"): "HOLD",
}

# Confidence floors per signal type. Applied unconditionally after signal
# fusion (Q-014: formerly lived inside the bull/bear debate block) —
# directional signals must stay above their execution gates. HOLD is
# intentionally absent: strategies emit data-driven HOLD confidence
# (Phase A) and clamping back to 0.25 erases the variance.
_SIGNAL_FLOORS: dict[str, float] = {
    "STRONG BUY":  0.60,
    "STRONG SELL": 0.60,
    "WEAK BUY":    0.35,
    "WEAK SELL":   0.35,
    "CONFLICTING": 0.10,
}


_news_catalyst = NewsCatalystStrategy()


class Coordinator:
    """
    Orchestrates agents and data sources to produce a trading signal.

    Args:
        news_feed:        NewsFeed instance.  Created automatically if omitted.
        market_data:      MarketData instance. Created automatically if omitted.
        sentiment_agent:  SentimentAgent.      Created automatically if omitted.
        technical_agent:  TechnicalAgent.      Created automatically if omitted.
        db:               Database.            Created automatically if omitted.

    All collaborators accept constructor injection for testing.

    Examples::

        # Combined (default) mode
        report = Coordinator().run_combined("AAPL", account_balance=nav)
        print(report["combined_signal"])  # "STRONG BUY", "WEAK SELL", ...

        # Sentiment only (backward-compatible)
        report = Coordinator().run("AAPL")
        print(report["signal"])           # "BUY" | "SELL" | "HOLD"
    """

    def __init__(
        self,
        news_feed: NewsFeed | None = None,
        market_data: MarketData | None = None,
        sentiment_agent: SentimentAgent | None = None,
        technical_agent: TechnicalAgent | None = None,
        risk_agent: RiskAgent | None = None,
        regime_agent: RegimeAgent | None = None,
        db: Database | None = None,
        paper_trader=None,
        reddit_feed: RedditFeed | None = None,
        stocktwits_feed: StockTwitsFeed | None = None,
        marketaux_feed: MarketauxFeed | None = None,
        apewisdom_feed: ApeWisdomFeed | None = None,
        adanos_feed: AdanosFeed | None = None,
        macro_context: str = "",
    ) -> None:
        self.db = db or Database()
        self.news_feed = news_feed or NewsFeed()
        self.market_data = market_data or MarketData()
        self.sentiment_agent = sentiment_agent or SentimentAgent()
        # All agents share the same DB instance
        self.technical_agent = technical_agent or TechnicalAgent(db=self.db)
        self.risk_agent = risk_agent or RiskAgent(db=self.db)
        self.regime_agent = regime_agent or RegimeAgent()
        self.regime_detector = RegimeDetector()
        self.paper_trader = paper_trader or create_trader(db=self.db)
        self.reddit_feed = reddit_feed or RedditFeed()
        self.stocktwits_feed = stocktwits_feed or StockTwitsFeed()
        self.marketaux_feed = marketaux_feed or MarketauxFeed()
        self.apewisdom_feed = apewisdom_feed or ApeWisdomFeed()
        self.adanos_feed = adanos_feed or AdanosFeed()
        self.signal_logger = SignalLogger(db=self.db)
        # Once-per-session macro context injected by the scheduler. Empty
        # string when ENABLE_MACRO_CONTEXT is off, the session is non-US,
        # or the Haiku call failed. Currently only recorded via the
        # macro_context_used flag in signal_events (Q-014 removed its
        # former consumer, the bull/bear debate prompts).
        self.macro_context = macro_context or ""

        # PEAD strategy (no Claude API needed — pure data).
        # The signal_log_writer wraps db.log_pead_signal in try/except so
        # any failure is logged + swallowed (Q-004 Fork B contract: the
        # sidecar log must NEVER affect signal generation or execution).
        from config.settings import PEAD_ENABLED, PEAD_TICKERS, PEAD_EARNINGS_CACHE_PATH
        self._pead_enabled = PEAD_ENABLED
        self._pead_tickers = set(t.upper() for t in PEAD_TICKERS)
        self._pead_strategy = PEADStrategy(
            cache_path=PEAD_EARNINGS_CACHE_PATH,
            signal_log_writer=self._write_pead_signal_log,
            # Q-005: RECORDED-ONLY Benzinga earnings, logged in parallel
            # to the live yfinance source.  Fail-safe wrapped (see
            # _record_benzinga_earnings) — a Benzinga failure NEVER blocks
            # PEAD signal generation, the yfinance row write, or a trade.
            benzinga_recorder=self._record_benzinga_earnings,
        )

        # Phase 2b — multi-strategy cluster detector as the combination layer.
        # Momentum/Pullback strategies are stateless, so one instance each is
        # enough.  NewsCatalyst already lives at module scope as `_news_catalyst`.
        self._cluster_detector = ClusterDetector()
        self._momentum_strategy = MomentumStrategy()
        self._pullback_strategy = PullbackStrategy()

        # Portfolio-level safety caps (max positions, sector concentration,
        # correlation, deployment %). Instantiated WITHOUT a balance — it
        # refuses every new position until set_account_balance() is called
        # (scheduler: live IBKR NetLiquidation each session; main.py: the
        # resolved CLI balance) so MAX_DEPLOYED_PCT never uses a made-up value.
        self._portfolio_manager = PortfolioManager()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _has_alpaca_position(self, ticker: str) -> bool:
        """Check Alpaca directly for an open position in *ticker*.

        Alpaca is the source of truth — the local DB can be out of sync
        after bracket orders fill or expire.  Returns False on any error
        so the caller falls through to the local-DB guard.
        """
        try:
            api = self.paper_trader._api
            pos = api.get_position(ticker.upper())
            qty = int(pos.qty)
            if qty > 0:
                log.info(
                    "[%s] Alpaca position exists (%d shares) — blocking duplicate BUY",
                    ticker, qty,
                )
                return True
        except Exception:
            # get_position raises 404 if no position — that's the happy path
            pass
        return False

    def _last_combined_signal(self, ticker: str) -> str:
        """Return the last combined_signal for *ticker* from DB, or ''."""
        try:
            with self.db._connect() as conn:
                row = conn.execute(
                    "SELECT combined_signal FROM combined_signals "
                    "WHERE ticker = ? ORDER BY id DESC LIMIT 1",
                    (ticker.upper(),),
                ).fetchone()
            return row[0] if row else ""
        except Exception:
            return ""

    @staticmethod
    def _aggregate(scored: list[dict]) -> float:
        """Return the mean numeric score across all scored headlines."""
        if not scored:
            return 0.0
        return sum(s["score"] for s in scored) / len(scored)

    @staticmethod
    def _active_weights() -> dict[str, float]:
        """Return the source-weight map appropriate for the current config.

        Considers both Reddit availability and NewsAPI rate-limit status.
        When Reddit credentials are present and NewsAPI is within budget,
        the standard ``SOURCE_WEIGHTS`` are used.  Otherwise an appropriate
        fallback weight map compensates for the missing source(s).
        """
        from data.news_feed import is_newsapi_limit_reached

        reddit_ok = is_reddit_configured()
        newsapi_ok = not is_newsapi_limit_reached()

        if reddit_ok and newsapi_ok:
            return SOURCE_WEIGHTS
        elif reddit_ok and not newsapi_ok:
            return SOURCE_WEIGHTS_NO_NEWSAPI
        elif not reddit_ok and newsapi_ok:
            return SOURCE_WEIGHTS_NO_REDDIT
        else:
            return SOURCE_WEIGHTS_NO_REDDIT_NO_NEWSAPI

    @staticmethod
    def _weighted_aggregate(scored: list[dict], weights: dict[str, float] | None = None) -> float:
        """Return a weighted average score using *weights* (default: SOURCE_WEIGHTS)."""
        if not scored:
            return 0.0
        if weights is None:
            weights = SOURCE_WEIGHTS
        total_weight = 0.0
        weighted_sum = 0.0
        for s in scored:
            w = weights.get(s.get("source", "newsapi"), 1.0)
            weighted_sum += s["score"] * w
            total_weight += w
        return weighted_sum / total_weight if total_weight else 0.0

    @staticmethod
    def _source_breakdown(scored: list[dict]) -> dict:
        """Compute per-source count and average from scored items."""
        buckets: dict[str, list[int]] = {}
        for s in scored:
            src = s.get("source", "newsapi")
            buckets.setdefault(src, []).append(s["score"])
        return {
            src: {
                "count": len(scores),
                "avg": round(sum(scores) / len(scores), 4) if scores else 0.0,
            }
            for src, scores in buckets.items()
        }

    def _signal(self, avg_score: float) -> str:
        """Map an average score to a trading signal string."""
        if avg_score >= BUY_THRESHOLD:
            return "BUY"
        if avg_score <= SELL_THRESHOLD:
            return "SELL"
        return "HOLD"

    @staticmethod
    def _is_eod_buy(session: str | None, action: str | None) -> bool:
        """Return True if this is a BUY emitted by the EOD session.

        EOD BUY signals are advisory only: the EOD session runs after
        the US close, when IBKR routes new BUYs as "Warning 399, order
        held for next session". Those orders sit PreSubmitted overnight,
        get cancelled by our 30s timeout, and never execute (12-for-12
        cancellation week of 2026-05-12). The role of EOD is monitoring
        and analytics, not entry — so we log the signal but skip the
        IBKR placeOrder call. SELLs (stops/TPs/exits) remain enabled.
        """
        return session == "EOD" and (action or "").upper() == "BUY"

    def _log_signal_event(self, result: dict, *, session: str | None = None) -> None:
        """Extract signal context and log it. Never raises."""
        try:
            technical = result.get("technical") or {}
            indicators = technical.get("indicators") or {}
            sentiment = result.get("sentiment") or {}

            price = indicators.get("price")
            sma_50 = indicators.get("sma_50")
            sma_ratio = (price / sma_50) if (price and sma_50 and sma_50 > 0) else None
            rvol = indicators.get("rvol")

            # Compute news vs social scores from source breakdown
            breakdown = sentiment.get("source_breakdown") or {}
            news_sources = ("newsapi", "marketaux")
            social_sources = ("reddit", "stocktwits", "apewisdom", "adanos")
            news_scores = [v["avg"] for k, v in breakdown.items() if k in news_sources and v.get("count")]
            social_scores = [v["avg"] for k, v in breakdown.items() if k in social_sources and v.get("count")]
            news_score = (sum(news_scores) / len(news_scores) + 1) / 2 if news_scores else None  # map -1..1 to 0..1
            social_score = (sum(social_scores) / len(social_scores) + 1) / 2 if social_scores else None

            avg = sentiment.get("avg_score", 0)
            # PEAD signals have no sentiment — show null instead of 0.5 default
            is_pead = result.get("strategy_name") == "PEAD"
            sentiment_score = None if is_pead else (avg + 1) / 2  # map -1..1 to 0..1

            execution = result.get("execution") or {}
            gate = result.get("cluster_gate") or {}

            # Debate removed (Q-014) — the bull_case/bear_case/debate_outcome
            # columns stay in the schema but no longer receive debate output.
            # The scanner path keeps its distinct tag; everything else logs
            # the pre-existing no-debate value.
            if result.get("is_scanner_candidate"):
                debate_outcome = "scanner_no_debate"
            else:
                debate_outcome = "skipped"

            self.signal_logger.log({
                "ticker": result.get("ticker"),
                "session": session,
                "strategy": "Combined",
                "signal": result.get("combined_signal"),
                "confidence": result.get("confidence"),
                "rsi": indicators.get("rsi"),
                "sma_ratio": sma_ratio,
                "volume_ratio": rvol,
                "sentiment_score": sentiment_score,
                "news_score": news_score,
                "social_score": social_score,
                "bull_case": None,
                "bear_case": None,
                "debate_outcome": debate_outcome,
                "price_at_signal": price,
                "trade_executed": 1 if execution.get("trade_id") else 0,
                "trade_id": execution.get("trade_id"),
                # getattr fallback: some tests use Coordinator.__new__() to
                # build a stub that skips __init__, so macro_context may not
                # exist as an attribute. Default to empty/False.
                "macro_context_used": bool(getattr(self, "macro_context", "")),
                "signal_path": result.get("signal_path"),
                "cluster_gate": gate.get("status"),
                "cluster_votes": gate.get("votes"),
                "cluster_direction": gate.get("direction"),
                "cluster_voters": gate.get("voters"),
                **self._news_timing(sentiment.get("scored")),
                **_bar_fields(technical.get("bars"), indicators),
                **_live_fields(sentiment.get("market")),
            })
        except Exception as exc:
            log.warning("Signal event logging failed (non-fatal): %s", exc)

    def _log_strategy_result(
        self,
        ticker: str,
        strategy_result,
        *,
        session: str | None = None,
        regime: str | None = None,
        bars=None,
        live_market: dict | None = None,
    ) -> None:
        """Log an individual strategy result to signal_events. Never raises.

        Every strategy result is logged regardless of signal type or
        confidence so the dashboard can show sub-strategy signals.
        ``bars`` is the daily frame the strategy voted on (bar provenance),
        ``live_market`` the MarketData.fetch() result of this run (live
        price at decision time); both optional, NULL when absent.
        """
        try:
            indicators = strategy_result.indicators or {}
            provenance = _bar_fields(bars, None) if bars is not None else {
                "indicator_bar_date": None,
                "indicator_bar_close": None,
                "indicator_bar_source": None,
            }
            price = indicators.get("price")
            sma_50 = indicators.get("sma50") or indicators.get("sma_50")
            sma_ratio = (price / sma_50) if (price and sma_50 and sma_50 > 0) else None
            vol_ratio = indicators.get("vol_ratio") or indicators.get("rvol")

            self.signal_logger.log({
                "ticker": ticker,
                "session": session,
                "strategy": strategy_result.strategy_name,
                "signal": strategy_result.signal,
                "confidence": strategy_result.confidence / 100.0,
                "rsi": indicators.get("rsi"),
                "sma_ratio": sma_ratio,
                "volume_ratio": vol_ratio,
                "sentiment_score": None,
                "news_score": indicators.get("news_score"),
                "social_score": None,
                "bull_case": None,
                "bear_case": None,
                "regime": regime,
                "debate_outcome": None,
                "price_at_signal": price,
                "trade_executed": 0,
                "trade_id": None,
                "news_newest_published_at": indicators.get("news_newest_published_at"),
                "news_age_minutes": indicators.get("news_age_minutes"),
                "news_ts_missing": indicators.get("news_ts_missing"),
                **provenance,
                **_live_fields(live_market),
            })
        except Exception as exc:
            log.warning("Strategy result logging failed (non-fatal): %s", exc)

    def _write_pead_signal_log(self, row: dict) -> "int | None":
        """Persist one pead_signal_log row.  Never raises.

        Injected into :class:`PEADStrategy` so phase-1 writes go through
        the coordinator's DB handle.  Any failure (DB locked, disk full,
        schema drift) is logged at WARN and turned into ``None`` — the
        caller still returns the BUY result, the trade still fires, and
        the row that would have been written is simply lost.

        Mirrors the precedent in ``_log_strategy_result``: observability
        writes can fail without affecting trading.
        """
        try:
            return self.db.log_pead_signal(row)
        except Exception as exc:
            log.warning("PEAD signal log write failed (non-fatal): %s", exc)
            return None

    def _record_benzinga_earnings(
        self,
        ticker: str,
        evaluation_id: str,
        session: "str | None" = None,
    ) -> None:
        """Record a Benzinga earnings row in parallel to yfinance (Q-005).

        RECORDED-ONLY: this writes a second pead_signal_log row
        (earnings_source='benzinga') paired to the yfinance row of the
        same evaluation via *evaluation_id*.  Benzinga data is NEVER read
        by the PEAD signal, sizing, threshold, or trade logic — this is
        observability to inform a future, gated source decision.

        Fully fail-safe: the entire body is wrapped in try/except →
        log.warning → return.  ANY Benzinga error/timeout/missing-ticker/
        parse/DB failure is swallowed here so it can NEVER block, delay,
        or alter PEAD signal generation, the yfinance row write, or trade
        execution.  Mirrors the _write_pead_signal_log / _log_strategy_
        result precedent.  A missing record (e.g. EU names Benzinga does
        not cover) is a normal no-op miss.
        """
        try:
            from config.settings import POLYGON_API_KEY
            from data import benzinga_feed
            from datetime import datetime, timezone

            if not POLYGON_API_KEY:
                return
            rec = benzinga_feed.fetch_latest_reported_earnings(
                ticker, api_key=POLYGON_API_KEY, timeout=4.0,
            )
            if not rec:
                return  # miss (no reported record) — expected for EU names
            now = datetime.now(timezone.utc).isoformat()
            self.db.log_benzinga_earnings_row({
                **rec,
                "ticker":          ticker,
                "session":         session,
                "earnings_source": "benzinga",
                "evaluation_id":   evaluation_id,
                "timestamp":       now,
                "created_at":      now,
            })
        except Exception as exc:
            log.warning(
                "[%s] Benzinga earnings record failed (non-fatal): %s",
                ticker, exc,
            )
            return

    def _run_pead(self, ticker: str, *, session: str | None = None) -> dict | None:
        """Run PEAD strategy for a ticker if eligible. Returns result dict or None."""
        if not self._pead_enabled:
            return None
        if ticker.upper() not in self._pead_tickers:
            return None
        from datetime import date as _date

        # Pass session through so the phase-1 pead_signal_log row records
        # which session generated the evaluation (PEAD_OPEN in production).
        result = self._pead_strategy.generate_signal(
            ticker, _date.today(), session=session,
        )
        if result is None:
            return None
        self._log_strategy_result(ticker, result, session=session)
        log.info("[%s] PEAD signal: %s (%.0f%%)", ticker, result.signal, result.confidence)
        return {
            "signal": result.signal,
            "confidence": result.confidence / 100.0,
            "strategy_name": "PEAD",
            "reasoning": result.reasoning,
            "indicators": result.indicators,
        }

    async def _run_pead_only_async(
        self,
        ticker: str,
        *,
        account_balance: float,
        execute: bool = False,
        data_semaphore: asyncio.Semaphore,
        db_lock: asyncio.Lock,
        session: str | None = None,
    ) -> dict:
        """PEAD-only fast path — skips news/sentiment/technical pipeline."""
        t0 = _time.monotonic()
        ticker = ticker.upper()

        pead_result = self._run_pead(ticker, session=session)

        if pead_result is None or pead_result["signal"] != "BUY":
            elapsed = _time.monotonic() - t0
            return {
                "ticker": ticker,
                "combined_signal": "HOLD",
                "confidence": 0.0,
                "strategy_name": "PEAD",
                "sentiment": {"signal": "N/A", "avg_score": 0.0},
                "technical": {"signal": "N/A", "indicators": {}},
                "risk": {"skipped": True},
                "execution": None,
                "elapsed_s": round(elapsed, 2),
            }

        combined_signal = "BUY"
        conf = pead_result["confidence"]

        # Fetch price for risk sizing
        market: dict = {}
        async with data_semaphore:
            try:
                market = await asyncio.to_thread(self.market_data.fetch, ticker)
            except Exception as exc:
                log.warning("[%s] PEAD market data fetch failed: %s", ticker, exc)

        price = (market or {}).get("price")
        price_is_live = bool(price) and not (market or {}).get("degraded")

        # Risk sizing
        async with db_lock:
            risk = self.risk_agent.run(
                ticker=ticker,
                signal=combined_signal,
                confidence=conf * 100,
                current_price=price,
                account_balance=account_balance,
            )

        # Execution
        execution = None
        if execute and not risk["skipped"] and price and price > 0 and price_is_live:
            if risk.get("stop_loss") and risk["stop_loss"] > 0 \
                    and risk.get("take_profit") and risk["take_profit"] > 0:
                async with db_lock:
                    if risk["direction"] == "BUY" and (
                        self._has_alpaca_position(ticker)
                        or self.db.get_portfolio_position(ticker)
                    ):
                        log.info("[%s] PEAD duplicate BUY blocked", ticker)
                    else:
                        # Portfolio-level gate (BUY only).
                        pm_blocked = False
                        if risk["direction"] == "BUY":
                            proposed_usd = float(risk["shares"]) * float(price)
                            allowed, pm_reason = self._portfolio_manager.can_add_position(
                                ticker, "PEAD", proposed_usd,
                                session=session, price=price,
                            )
                            if not allowed:
                                pm_blocked = True
                                log.info(
                                    "[%s] PortfolioManager blocked: %s",
                                    ticker, pm_reason,
                                )
                        if not pm_blocked:
                            if self._is_eod_buy(session, risk["direction"]):
                                log.info(
                                    "[%s] EOD BUY signals are advisory only; "
                                    "skipping execution.",
                                    ticker,
                                )
                            else:
                                # PEAD-emitted trade: pure data-driven, single
                                # strategy.  intended_price == the signal-time
                                # market price (passed in `price`).
                                execution = self.paper_trader.track_trade(
                                    ticker=ticker,
                                    action=risk["direction"],
                                    shares=risk["shares"],
                                    price=price,
                                    stop_loss=risk["stop_loss"],
                                    take_profit=risk["take_profit"],
                                    strategy="PEAD",
                                    intended_price=price,
                                )
                                # B3 (A3/A6): PEAD same-run attribution —
                                # pead vote only, no cluster ran.  This
                                # path is dormant while PEAD is disabled;
                                # wired anyway per spec.
                                try:
                                    self._record_signal_attribution(
                                        execution=execution,
                                        direction=risk["direction"],
                                        ticker=ticker,
                                        session=session or "PEAD_OPEN",
                                        vote_ctx=self._pead_vote_ctx(conf),
                                        combined_conf=conf,
                                        # _apply_signal_floor never runs on
                                        # this path — floor fields stay NULL.
                                    )
                                except Exception as exc:
                                    log.error(
                                        "[%s] attribution write failed "
                                        "(non-fatal): %s",
                                        ticker, exc,
                                    )
                                if execution and execution.get("trade_id"):
                                    try:
                                        if risk["direction"] == "BUY":
                                            self._portfolio_manager.register_position(
                                                ticker=ticker,
                                                strategy="PEAD",
                                                entry_price=execution.get("price", price),
                                            )
                                        else:
                                            self._portfolio_manager.clear_position_meta(ticker)
                                    except Exception as exc:
                                        log.warning(
                                            "[%s] PortfolioManager metadata update failed: %s",
                                            ticker, exc,
                                        )

                                    # Phase-2 PEAD log stamp (Q-004 Fork B).
                                    # Links the phase-1 pead_signal_log row
                                    # (written at signal time, trade_id=NULL)
                                    # to the trade_history row that actually
                                    # filled.  Direct row-id link via
                                    # indicators['pead_log_id'] stashed by
                                    # PEADStrategy.generate_signal.
                                    #
                                    # Wrapped + swallowed: the trade has
                                    # already fired; a logging failure here
                                    # must not affect anything downstream.
                                    log_id = (
                                        (pead_result.get("indicators") or {})
                                        .get("pead_log_id")
                                    )
                                    if log_id is not None:
                                        try:
                                            self.db.update_pead_log_trade_id(
                                                int(log_id),
                                                str(execution["trade_id"]),
                                            )
                                        except Exception as exc:
                                            log.warning(
                                                "[%s] PEAD trade_id stamp failed (non-fatal): %s",
                                                ticker, exc,
                                            )

        # Store forward signal for execution session
        if combined_signal not in ("HOLD", "CONFLICTING"):
            try:
                # B3 (A1a): pead-only vote vector on the forward row.
                self.signal_logger.store_forward_signal({
                    "source_session": session or "PEAD_OPEN",
                    "target_session": "US_OPEN",
                    "ticker": ticker,
                    "signal": combined_signal,
                    "confidence": conf,
                    "price_at_signal": price,
                    "strategy_name": "PEAD",
                    "stop_loss": risk.get("stop_loss") if not risk.get("skipped") else None,
                    "take_profit": risk.get("take_profit") if not risk.get("skipped") else None,
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                    "vote_vector_json": json.dumps(
                        self._pead_vote_ctx(conf)["strategy_votes"],
                    ),
                })
            except Exception as exc:
                log.warning("[%s] PEAD forward signal storage failed: %s", ticker, exc)

        elapsed = _time.monotonic() - t0

        final_result = {
            "ticker": ticker,
            "combined_signal": combined_signal,
            "confidence": conf,
            "strategy_name": "PEAD",
            "sentiment": {"signal": "PEAD", "avg_score": 0.0},
            "technical": {"signal": "N/A", "indicators": {}},
            "risk": risk,
            "execution": execution,
            "elapsed_s": round(elapsed, 2),
        }
        self._log_signal_event(final_result, session=session)
        return final_result

    # ------------------------------------------------------------------
    # News age (2026-09-03)
    # ------------------------------------------------------------------

    def _fetch_newsapi_items(self, ticker: str) -> list[dict]:
        """NewsAPI items as ``{"text", "source", "published_at"}``.

        Uses ``NewsFeed.fetch_articles`` (keeps the provider's
        ``publishedAt``).  Feed doubles that only expose ``fetch()``
        still work — their items carry ``published_at=None``, i.e. age
        unknown, never "now".
        """
        feed = self.news_feed
        if callable(getattr(type(feed), "fetch_articles", None)):
            return [
                {"text": a["text"], "source": "newsapi",
                 "published_at": a.get("published_at")}
                for a in feed.fetch_articles(ticker)
                if isinstance(a, dict) and a.get("text")
            ]
        return [
            {"text": h, "source": "newsapi", "published_at": None}
            for h in feed.fetch(ticker)
        ]

    @staticmethod
    def _news_timing(scored: "list[dict] | None", now=None) -> dict:
        """Age of the news behind a signal, from per-headline ``published_at``.

        Returns ``news_newest_published_at`` (ISO UTC or None),
        ``news_age_minutes`` (age of that newest item at ``now``, or
        None) and ``news_ts_missing`` (headlines that carried no
        provider timestamp).  All-None means no timestamped news
        reached this decision — recorded as such, not as fresh.
        """
        newest = None
        missing = 0
        for item in scored or []:
            ts = item.get("published_at") if isinstance(item, dict) else None
            dt = parse_utc(ts)
            if dt is None:
                missing += 1
                continue
            if newest is None or dt > newest:
                newest = dt
        newest_iso = to_iso_utc(newest)
        return {
            "news_newest_published_at": newest_iso,
            "news_age_minutes": age_minutes(newest_iso, now),
            "news_ts_missing": missing,
        }

    @staticmethod
    def _build_news_data(sentiment: dict) -> dict | None:
        """Build *news_data* dict for NewsCatalystStrategy from a sentiment result.

        Returns None when the sentiment result has no scored headlines.
        """
        avg = sentiment.get("avg_score", 0.0)
        scored = sentiment.get("scored")
        if not scored:
            return None
        return {
            "news_score": (avg + 1) / 2,  # map -1..+1 to 0..1
            "headline_count": len(scored),
            "sentiment_direction": sentiment.get("signal", "HOLD"),
            # Observability only — NewsCatalyst passes these through to
            # its indicators; no condition reads them.
            **Coordinator._news_timing(scored),
        }

    def _run_news_catalyst(
        self,
        ticker: str,
        bars,
        sentiment: dict,
        *,
        session: str | None = None,
        live_market: dict | None = None,
    ) -> StrategyResult | None:
        """Run NewsCatalystStrategy and log the result. Never raises."""
        try:
            if bars is None or (hasattr(bars, "empty") and bars.empty):
                return None
            news_data = self._build_news_data(sentiment)
            result = _news_catalyst.analyze(
                ticker, bars, sentiment.get("signal", "HOLD"),
                news_data=news_data,
            )
            log.info(
                "[%s] NewsCatalyst → %s (%.0f%%)",
                ticker, result.signal, result.confidence,
            )
            self._log_strategy_result(
                ticker, result, session=session,
                bars=bars, live_market=live_market,
            )
            return result
        except Exception as exc:
            log.warning("[%s] NewsCatalyst failed (non-fatal): %s", ticker, exc)
            return None

    # ------------------------------------------------------------------
    # Multi-strategy cluster fusion (Phase 2b)
    # ------------------------------------------------------------------

    def _gather_strategy_votes(
        self,
        ticker: str,
        bars,
        sentiment: dict,
        *,
        session: str | None = None,
        regime: str | None = None,
        live_market: dict | None = None,
    ) -> list[StrategyResult]:
        """Run Momentum, Pullback, and NewsCatalyst and return the successful
        results.  Each vote is logged to signal_events individually.  Never
        raises — a failing strategy is skipped, the others still contribute.
        ``live_market`` (MarketData.fetch() result) only feeds the logged
        live_price columns — the strategies themselves vote on ``bars``.
        """
        votes: list[StrategyResult] = []

        if bars is None or (hasattr(bars, "empty") and bars.empty):
            # No price history → strategies can't vote.  NewsCatalyst also
            # short-circuits on empty bars, so we return empty.
            return votes

        sentiment_label = sentiment.get("signal", "HOLD")

        for strategy, name in (
            (self._momentum_strategy, "Momentum"),
            (self._pullback_strategy, "Pullback"),
        ):
            try:
                result = strategy.analyze(ticker, bars, sentiment_label)
                votes.append(result)
                log.info(
                    "[%s] Strategy %s → %s (%.0f%%)",
                    ticker, name, result.signal, result.confidence,
                )
                self._log_strategy_result(
                    ticker, result, session=session, regime=regime,
                    bars=bars, live_market=live_market,
                )
            except Exception as exc:
                log.warning("[%s] Strategy %s failed (non-fatal): %s",
                            ticker, name, exc)

        # _run_news_catalyst handles its own logging and returns None on
        # failure or when bars are empty.
        nc_result = self._run_news_catalyst(
            ticker, bars, sentiment, session=session, live_market=live_market,
        )
        if nc_result is not None:
            votes.append(nc_result)

        return votes

    # The combined pipeline always asks three strategies to vote
    # (Momentum, Pullback, NewsCatalyst).  Anything less means one or more
    # strategies failed/short-circuited and the cluster is partial.
    _EXPECTED_VOTE_COUNT = 3

    def _fuse_signals(
        self,
        ticker: str,
        strategy_votes: list[StrategyResult],
        sentiment_signal: str,
        sentiment_confidence: float,
        fallback_technical_signal: str,
        fallback_technical_confidence: float | None,
    ) -> tuple[str, float, str, dict | None]:
        """Combine strategy votes via ClusterDetector, falling back to
        combine_signals() on exception.

        Returns (combined_label, combined_confidence, signal_path,
        vote_ctx) where signal_path is one of:
          * ``CLUSTER``          — all three strategies voted and
                                   ClusterDetector produced the verdict.
          * ``CLUSTER_PARTIAL``  — fewer than three strategies voted
                                   (one or more failed/short-circuited)
                                   and ClusterDetector still produced a
                                   verdict on the surviving votes.
          * ``FUSION_FALLBACK``  — no strategies voted or ClusterDetector
                                   raised; ``combine_signals()`` produced
                                   the verdict.

        vote_ctx (B3 attribution carry-along — never feeds back into any
        decision) is a dict with keys ``strategy_votes`` (list of
        {strategy_name, signal, confidence} with confidence on the 0-1
        scale), ``directional_count``, ``strongest_supplier`` and
        ``boost_applied`` — or None on the two non-cluster exits:
        CONFLICTING (no directional consensus — a strongest supplier
        would be fabricated) and FUSION_FALLBACK (no vote vector exists
        at all).  Downstream both must persist NULL vote fields (A4).
        """
        if strategy_votes:
            try:
                cluster = self._cluster_detector.detect(strategy_votes)
                path = (
                    "CLUSTER"
                    if len(strategy_votes) >= self._EXPECTED_VOTE_COUNT
                    else "CLUSTER_PARTIAL"
                )
                if path == "CLUSTER_PARTIAL":
                    voters = [r.strategy_name for r in strategy_votes]
                    log.info(
                        "[%s] Cluster partial (%d/%d votes: %s)",
                        ticker, len(strategy_votes),
                        self._EXPECTED_VOTE_COUNT, voters,
                    )
                if cluster.gate_status == GATE_REJECTED:
                    # Agreement gate (2026-09-07): one side only, but
                    # fewer distinct sources than the threshold.  The
                    # verdict is already HOLD; this line is the journal
                    # contract (grep "Cluster-gate:").
                    log.info(
                        "Cluster-gate: rejected ticker=%s direction=%s "
                        "votes=%d sources=%d min=%d voters=%s",
                        ticker, cluster.vote_direction,
                        cluster.cluster_strength, cluster.distinct_sources,
                        self._cluster_detector.MIN_AGREEING_STRATEGIES,
                        ",".join(cluster.agreeing_strategies),
                    )
                if cluster.cluster_signal == "CONFLICTING":
                    vote_ctx = None
                else:
                    vote_ctx = {
                        "strategy_votes": [
                            {
                                "strategy_name": r.strategy_name,
                                "signal": r.signal,
                                "confidence": round(r.confidence / 100.0, 4),
                            }
                            for r in strategy_votes
                        ],
                        "directional_count": cluster.cluster_strength,
                        "strongest_supplier": cluster.strongest_supplier,
                        "boost_applied": cluster.boost_applied,
                        # Agreement-gate carry-along → signal_events
                        # cluster_* columns (see _cluster_gate_fields).
                        "gate_status": cluster.gate_status,
                        "gate_votes": cluster.cluster_strength,
                        "gate_direction": cluster.vote_direction,
                        "gate_voters": ",".join(cluster.agreeing_strategies),
                    }
                return (
                    cluster.cluster_signal,
                    round(max(0.0, min(1.0, cluster.confidence)), 2),
                    path,
                    vote_ctx,
                )
            except Exception as exc:
                log.warning(
                    "[%s] ClusterDetector failed, falling back to combine_signals: %s",
                    ticker, exc,
                )

        label, conf = self.combine_signals(
            sentiment_signal,
            fallback_technical_signal,
            sentiment_confidence=sentiment_confidence,
            technical_confidence=fallback_technical_confidence,
        )
        return label, conf, "FUSION_FALLBACK", None

    @staticmethod
    def _cluster_gate_fields(
        vote_ctx: dict | None,
        combined_signal: str,
        signal_path: str | None,
    ) -> dict | None:
        """signal_events cluster_* payload for one Combined row.

        Only runs that actually went through ClusterDetector get a
        value (signal_path CLUSTER / CLUSTER_PARTIAL).  CONFLICTING
        carries no vote_ctx by design (A4) but is still a detector exit,
        so it is recorded from the signal itself.  PEAD override and
        FUSION_FALLBACK never reached the gate → None → NULL columns.
        """
        if not (signal_path or "").startswith("CLUSTER"):
            return None
        if vote_ctx and vote_ctx.get("gate_status"):
            return {
                "status": vote_ctx["gate_status"],
                "votes": vote_ctx.get("gate_votes"),
                "direction": vote_ctx.get("gate_direction"),
                "voters": vote_ctx.get("gate_voters"),
            }
        if combined_signal == "CONFLICTING":
            return {
                "status": GATE_CONFLICTING,
                "votes": None,
                "direction": None,
                "voters": None,
            }
        return None

    @staticmethod
    def _apply_signal_floor(ticker: str, signal: str, conf: float) -> float:
        """Clamp confidence to the signal-type minimum floor.

        Applied unconditionally after signal fusion (Q-014: the clamp
        formerly lived inside the bull/bear debate block and only ran
        when the debate was enabled). Directional signals must not fall
        below their execution gates; HOLD has no floor — strategies emit
        data-driven HOLD confidence and clamping erases the variance.
        """
        floor = _SIGNAL_FLOORS.get(signal, 0.0)
        if conf < floor:
            log.debug(
                "[%s] Confidence %.2f below %s floor %.2f — clamping",
                ticker, conf, signal, floor,
            )
            return floor
        return conf

    # ------------------------------------------------------------------
    # B3 signal attribution (R spec 2026-08-27) — pure observation layer.
    # Nothing in here may alter a trading decision.
    # ------------------------------------------------------------------

    # StrategyResult.strategy_name → signal_attribution column pair.
    _ATTRIBUTION_VOTE_COLUMNS = {
        "Momentum": ("momentum_signal", "momentum_conf"),
        "Pullback": ("pullback_signal", "pullback_conf"),
        "NewsCatalyst": ("newscatalyst_signal", "newscatalyst_conf"),
        "PEAD": ("pead_signal", "pead_conf"),
    }

    @staticmethod
    def _pead_vote_ctx(pead_conf: float) -> dict:
        """Vote context for a PEAD-driven signal that bypassed the cluster.

        PEAD genuinely voted BUY (that is what fired the path), so
        pead_signal/pead_conf are facts; there was no cluster, so
        directional_count / strongest_supplier / boost stay None —
        recording them would fabricate a cluster that never ran (A4).
        """
        return {
            "strategy_votes": [{
                "strategy_name": "PEAD",
                "signal": "BUY",
                "confidence": round(float(pead_conf), 4),
            }],
            "directional_count": None,
            "strongest_supplier": None,
            "boost_applied": None,
        }

    def _record_signal_attribution(
        self,
        *,
        execution: dict | None,
        direction: str | None,
        ticker: str,
        session: str | None,
        vote_ctx: dict | None,
        combined_conf: float | None,
        conf_pre_floor: float | None = None,
        conf_post_floor: float | None = None,
        same_run: bool = True,
        evaluated_at: str | None = None,
        no_vector_reason: str | None = None,
    ) -> None:
        """Write one signal_attribution row for an executed BUY.

        Called IMMEDIATELY AFTER track_trade returns (A6).  Never raises
        and never blocks the trade — any failure is logged at ERROR with
        ticker and trade_id and swallowed.  No-op for SELLs, skipped
        trades, and executions without a delivered trade_id.

        same_run=True stamps evaluated_at == executed_at and staleness
        0.0 (A3).  same_run=False (forward path, A1/A2) uses the passed
        ``evaluated_at`` from the consumed forward row and computes
        staleness_minutes from it; with no evaluated_at both stay NULL.
        """
        trade_id = (execution or {}).get("trade_id")
        if not trade_id or direction != "BUY":
            return
        try:
            executed_at = datetime.now(timezone.utc).isoformat()
            if same_run:
                eval_at: str | None = executed_at
                staleness: float | None = 0.0
            else:
                eval_at = evaluated_at
                staleness = None
                if eval_at:
                    try:
                        delta = (
                            datetime.fromisoformat(executed_at)
                            - datetime.fromisoformat(eval_at)
                        )
                        staleness = round(delta.total_seconds() / 60.0, 2)
                    except (ValueError, TypeError):
                        staleness = None

            row: dict = {
                "trade_id": trade_id,
                "ticker": ticker,
                "session": session or "UNKNOWN",
                "evaluated_at": eval_at,
                "executed_at": executed_at,
                "staleness_minutes": staleness,
                "combined_conf": combined_conf,
                "conf_pre_floor": conf_pre_floor,
                "conf_post_floor": conf_post_floor,
                "floors_applied": (
                    None
                    if conf_pre_floor is None or conf_post_floor is None
                    else int(conf_post_floor != conf_pre_floor)
                ),
            }
            if vote_ctx:
                for vote in vote_ctx.get("strategy_votes") or []:
                    cols = self._ATTRIBUTION_VOTE_COLUMNS.get(
                        vote.get("strategy_name"),
                    )
                    if cols:
                        row[cols[0]] = vote.get("signal")
                        row[cols[1]] = vote.get("confidence")
                row["directional_count"] = vote_ctx.get("directional_count")
                row["strongest_supplier"] = vote_ctx.get("strongest_supplier")
                row["boost_applied"] = vote_ctx.get("boost_applied")
                row["attribution_status"] = "complete"
            else:
                # A4 — no silent skip: missing attribution is written AS
                # missing (NULL vote fields), never fabricated.
                row["attribution_status"] = "no_vote_vector"
                row["attribution_reason"] = (
                    no_vector_reason or "no vote vector available"
                )
            self.db.insert_signal_attribution(row)
        except Exception as exc:
            log.error(
                "[%s] signal_attribution write failed for trade %s "
                "(trade unaffected): %s",
                ticker, trade_id, exc,
            )

    def _record_forward_attribution(
        self,
        *,
        execution: dict | None,
        direction: str | None,
        ticker: str,
        session: str | None,
        forward_row: dict | None,
        combined_conf: float | None,
    ) -> None:
        """Attribution for the cached US_OPEN executor (A1b).

        Reads the vote vector back from the consumed forward_signals row.
        A missing row or missing/unparseable vector still produces a row
        with NULL vote fields and status 'no_vote_vector' (A4 — no silent
        skip).  Never raises.
        """
        try:
            vote_ctx: dict | None = None
            reason: str | None = None
            evaluated_at: str | None = None
            conf_pre = conf_post = None

            if forward_row is None:
                reason = (
                    "no pending forward row — trade executed from cached "
                    "signal_events entry only"
                )
            else:
                evaluated_at = forward_row.get("evaluated_at")
                conf_pre = forward_row.get("conf_pre_floor")
                conf_post = forward_row.get("conf_post_floor")
                raw = forward_row.get("vote_vector_json")
                if not raw:
                    reason = (
                        f"forward row {forward_row.get('id')} has no vote "
                        "vector (pre-deploy row, sentiment-only PRE "
                        "refresh, or failed vector write)"
                    )
                else:
                    try:
                        vote_ctx = {
                            "strategy_votes": json.loads(raw),
                            "directional_count": forward_row.get(
                                "directional_count",
                            ),
                            "strongest_supplier": forward_row.get(
                                "strongest_supplier",
                            ),
                            "boost_applied": forward_row.get("boost_applied"),
                        }
                    except (ValueError, TypeError) as exc:
                        vote_ctx = None
                        reason = (
                            f"forward row {forward_row.get('id')} vote "
                            f"vector unparseable: {exc}"
                        )

            self._record_signal_attribution(
                execution=execution,
                direction=direction,
                ticker=ticker,
                session=session,
                vote_ctx=vote_ctx,
                combined_conf=combined_conf,
                conf_pre_floor=conf_pre,
                conf_post_floor=conf_post,
                same_run=False,
                evaluated_at=evaluated_at,
                no_vector_reason=reason,
            )
        except Exception as exc:
            log.error(
                "[%s] forward attribution failed for trade %s "
                "(trade unaffected): %s",
                ticker, (execution or {}).get("trade_id"), exc,
            )

    # ------------------------------------------------------------------
    # Signal fusion (static — easily unit-testable)
    # ------------------------------------------------------------------

    @staticmethod
    def combine_signals(
        sentiment_signal: str,
        technical_signal: str,
        sentiment_confidence: float = 0.5,
        technical_confidence: float = 0.5,
    ) -> tuple[str, float]:
        """
        Fuse sentiment and technical signals into a combined label and
        a combined confidence score.

        The label comes from _FUSION_TABLE (unchanged 3x3 matrix).
        The confidence is computed from the two input confidences:

          * Both BUY or both SELL  → max(s, t) * 1.1  (agreement bonus,
                                                       capped at 1.0)
          * BUY vs SELL            → abs(s - t) * 0.7 (disagreement penalty)
          * One HOLD, one non-HOLD → non-HOLD confidence * 0.8
                                     (both HOLD: max(s, t) * 0.8)

        Args:
            sentiment_signal:     "BUY" | "SELL" | "HOLD"
            technical_signal:     "BUY" | "SELL" | "HOLD"
            sentiment_confidence: 0.0 - 1.0 (default 0.5)
            technical_confidence: 0.0 - 1.0 (default 0.5)

        Returns:
            (combined_label, combined_confidence) — label is one of
            STRONG BUY, STRONG SELL, WEAK BUY, WEAK SELL, CONFLICTING,
            HOLD; confidence is clamped to [0.0, 1.0] and rounded to
            two decimal places.
        """
        label = _FUSION_TABLE.get((sentiment_signal, technical_signal), "HOLD")

        s = 0.5 if sentiment_confidence is None else sentiment_confidence
        t = 0.5 if technical_confidence is None else technical_confidence
        s = max(0.0, min(1.0, s))
        t = max(0.0, min(1.0, t))

        sent_dir = sentiment_signal in ("BUY", "SELL")
        tech_dir = technical_signal in ("BUY", "SELL")

        if sent_dir and tech_dir and sentiment_signal == technical_signal:
            combined_conf = min(1.0, max(s, t) * 1.1)
        elif sent_dir and tech_dir:
            combined_conf = abs(s - t) * 0.7
        else:
            if sentiment_signal == "HOLD" and technical_signal == "HOLD":
                non_hold = max(s, t)
            elif sentiment_signal == "HOLD":
                non_hold = t
            else:
                non_hold = s
            combined_conf = non_hold * 0.8

        return label, round(max(0.0, min(1.0, combined_conf)), 2)

    @staticmethod
    def confidence(
        combined_signal: str,
        avg_score: float,
        volume_confirmed: bool = False,
        rvol: "float | None" = None,
        technical_confidence: "float | None" = None,
    ) -> float:
        """
        Compute a confidence score (0.0-1.0) for the combined signal.

        The score blends sentiment strength with the technical agent's own
        confidence so that both agents contribute to the final number.

        STRONG signals start at 0.60 and scale up with a blend of sentiment
        strength (60%) and technical confidence (40%).  Range [0.60, 1.00].

        WEAK signals start at 0.35 and scale with the same blend.  Range
        [0.35, 0.60].  A normal trending market with moderate sentiment and
        a directional technical signal now lands in the 40-60% band.

        CONFLICTING is fixed at 0.10 (agents actively disagree).
        HOLD is data-driven: `blended * 0.4` (range 0.0-0.40) so a
        no-conviction HOLD reads weaker than a high-conviction HOLD —
        no constant floor that would erase strategy-level variance.

        Volume adjustment (applied after base calculation):
            +0.10 when volume_confirmed is True (RVOL > 1.5 + OBV aligns).

        Args:
            combined_signal:      Output of combine_signals().
            avg_score:            Raw sentiment average (-1.0 to +1.0).
            volume_confirmed:     True when volume supports the signal direction.
            rvol:                 Relative volume (current / 20-day avg).
            technical_confidence: Technical agent's own confidence (0.0 - 1.0).
                                  When None the calculation falls back to
                                  sentiment-only scaling.

        Returns:
            Confidence float rounded to two decimal places, clamped to [0, 1].
        """
        sent_strength = abs(avg_score)  # 0.0 - 1.0
        tech_strength = technical_confidence if technical_confidence is not None else sent_strength

        # Blend: 60% sentiment, 40% technical
        blended = sent_strength * 0.6 + tech_strength * 0.4

        if combined_signal in ("STRONG BUY", "STRONG SELL"):
            base = min(1.0, 0.6 + blended * 0.4)
        elif combined_signal in ("WEAK BUY", "WEAK SELL"):
            base = min(0.6, 0.35 + blended * 0.25)
        elif combined_signal == "CONFLICTING":
            base = 0.10
        else:
            # HOLD — data-driven, scales 0.0-0.40 with blended input strength.
            # Phase B: removed the 0.25 constant floor so a low-conviction
            # HOLD reads below a high-conviction HOLD and the variance from
            # the strategy/cluster layer survives.
            base = blended * 0.4

        # Volume adjustment (only for directional signals)
        # Note: low-rvol penalty removed -- rvol compares partial intraday
        # volume to full-day average, making it structurally < 1.0 during
        # market hours and penalising every signal incorrectly.
        if combined_signal not in ("HOLD", "CONFLICTING"):
            if volume_confirmed:
                base += 0.10

        return round(max(0.0, min(1.0, base)), 2)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, ticker: str, verbose: bool = True) -> dict:
        """
        Execute the multi-source sentiment pipeline for *ticker*.

        Collects headlines from NewsAPI, StockTwits, and Reddit, scores each
        via Claude, and computes a weighted average using SOURCE_WEIGHTS.

        Logs current NewsAPI usage at each invocation to track rate limits.

        Args:
            ticker:  Stock ticker symbol (e.g. "AAPL").
            verbose: When True, print step-by-step progress to stdout.

        Returns:
            dict with keys: ticker, market, headlines_fetched, scored,
                            avg_score, signal, run_id, source_breakdown
        """
        ticker = ticker.upper()

        # Log NewsAPI usage at session start
        self.news_feed.log_usage()

        # Step 1 — market context
        market: dict = {}
        try:
            market = self.market_data.fetch(ticker)
            if verbose and market.get("price"):
                currency = market.get("currency", "")
                print(f"  {ticker}  |  {market['name']}  |  {market['price']} {currency}\n")
        except Exception as exc:
            if verbose:
                print(f"  [market data unavailable: {exc}]\n")

        # Step 2 — collect from all sources
        items: list[dict] = []  # each: {"text": ..., "source": ...}

        # NewsAPI
        if verbose:
            print(f"Fetching headlines for {ticker}...")
        newsapi_items = self._fetch_newsapi_items(ticker)
        items.extend(newsapi_items)
        if verbose:
            print(f"  NewsAPI: {len(newsapi_items)} headline(s)")

        # StockTwits
        stocktwits_items = self.stocktwits_feed.fetch(ticker)
        for st in stocktwits_items:
            items.append({"text": st["text"], "source": "stocktwits",
                          "published_at": st.get("published_at")})
        if verbose:
            print(f"  StockTwits: {len(stocktwits_items)} message(s)")

        # Reddit
        reddit_items = self.reddit_feed.fetch(ticker)
        for rd in reddit_items:
            items.append({"text": rd["text"], "source": "reddit",
                          "published_at": rd.get("published_at")})
        if verbose:
            print(f"  Reddit: {len(reddit_items)} post(s)")

        # Marketaux (pass last signal hint to skip HOLD tickers and save quota)
        _last_sig = self._last_combined_signal(ticker)
        marketaux_items = self.marketaux_feed.fetch(ticker, signal_hint=_last_sig)
        for mx in marketaux_items:
            items.append({"text": mx["text"], "source": mx.get("source", "marketaux"),
                          "published_at": mx.get("published_at")})
        if verbose:
            print(f"  Marketaux: {len(marketaux_items)} article(s)")

        # ApeWisdom
        apewisdom_items = self.apewisdom_feed.fetch(ticker)
        for aw in apewisdom_items:
            items.append({"text": aw["text"], "source": "apewisdom"})
        if verbose:
            print(f"  ApeWisdom: {len(apewisdom_items)} mention(s)")

        # Adanos
        adanos_items = self.adanos_feed.fetch(ticker)
        for ad in adanos_items:
            items.append({"text": ad["text"], "source": "adanos"})
        if verbose:
            print(f"  Adanos: {len(adanos_items)} signal(s)")
            print(f"  Total: {len(items)} item(s)\n")

        # Step 3 — sentiment scoring
        scored: list[dict] = []
        for i, item in enumerate(items, 1):
            text = item["text"]
            source = item["source"]
            label = f"[{source}]"
            if verbose:
                print(f"[{i}/{len(items)}] {label} {text[:80]}")
            try:
                result = self.sentiment_agent.run(text, ticker)
                result["source"] = source
                result["published_at"] = item.get("published_at")
                scored.append(result)
                if verbose:
                    icon = {"bullish": "+", "bearish": "-", "neutral": "~"}.get(
                        result["sentiment"], "?"
                    )
                    print(f"         [{icon}] {result['sentiment'].upper()} — {result['reason']}")
            except (json.JSONDecodeError, KeyError, Exception) as exc:
                if verbose:
                    print(f"         [!] Skipped ({exc})")

        # Step 4 — weighted aggregate + signal
        avg_score = self._weighted_aggregate(scored, self._active_weights())
        signal = self._signal(avg_score)
        breakdown = self._source_breakdown(scored)

        # Step 5 — persist
        run_id = self.db.log_run(
            ticker=ticker,
            headlines_fetched=len(items),
            headlines_analysed=len(scored),
            avg_score=avg_score,
            signal=signal,
            source_breakdown=breakdown,
        )
        for s in scored:
            self.db.log_headline_score(
                run_id=run_id,
                headline=s["headline"],
                sentiment=s["sentiment"],
                score=s["score"],
                reason=s.get("reason", ""),
                source=s.get("source", "newsapi"),
                published_at=s.get("published_at"),
            )

        return {
            "ticker": ticker,
            "market": market,
            "headlines_fetched": len(items),
            "scored": scored,
            "avg_score": avg_score,
            "signal": signal,
            "run_id": run_id,
            "source_breakdown": breakdown,
        }

    def run_combined(
        self,
        ticker: str,
        verbose: bool = True,
        *,
        account_balance: float,
        execute: bool = False,
        session: str | None = None,
    ) -> dict:
        """
        Run sentiment, technical, and risk agents, then fuse their signals.

        Args:
            ticker:          Stock ticker symbol (e.g. "AAPL").
            verbose:         When True, print step-by-step progress to stdout.
            account_balance: Account size in USD used for position sizing.
                             Required — no default (live NetLiquidation, an
                             IBKR snapshot or an explicit --balance).
            execute:         When True, execute the trade via PaperTrader.

        Returns:
            dict with keys:
                ticker           (str):   The analysed ticker.
                sentiment        (dict):  Full output of run() — sentiment pipeline.
                technical        (dict):  Full output of TechnicalAgent.run().
                combined_signal  (str):   Fused signal label.
                confidence       (float): Confidence score 0.0–1.0.
                combined_id      (int):   DB primary key for combined_signals row.
                risk             (dict):  Full output of RiskAgent.run().
                execution        (dict|None): PaperTrader result if execute=True.
        """
        ticker = ticker.upper()

        # --- Market regime (once per session, cached) ---
        regime_info: dict = {}
        try:
            regime_info = self.regime_agent.run()
            if verbose:
                regime = regime_info.get("regime", "UNKNOWN")
                cached = " (cached)" if regime_info.get("cached") else ""
                print(f"\n  Market regime: {regime}{cached}")
        except Exception as exc:
            if verbose:
                print(f"\n  [regime detection unavailable: {exc}]")

        # --- Sentiment pipeline ---
        if verbose:
            print(f"\n[1/3] Sentiment analysis for {ticker}...")
        sentiment = self.run(ticker, verbose=verbose)

        # --- Technical pipeline (always run for DB record) ---
        if verbose:
            print(f"\n[2/3] Technical analysis for {ticker}...")
        technical = self.technical_agent.run(ticker)
        if verbose:
            ind = technical["indicators"]
            p = ind.get("price")
            r = ind.get("rsi")
            fmt_p = f"{p:.2f}" if p is not None else "N/A"
            fmt_r = f"{r:.1f}" if r is not None else "N/A"
            print(f"  Price: {fmt_p}  RSI: {fmt_r}  →  {technical['signal']}")

        # --- Per-ticker regime detection ---
        ticker_regime = None
        if ENABLE_REGIME_FILTER:
            try:
                bars_for_regime = technical.get("bars")
                vix_val = regime_info.get("vix")
                if bars_for_regime is not None and not bars_for_regime.empty:
                    ticker_regime = self.regime_detector.detect(
                        ticker, bars_for_regime, vix=vix_val,
                    )
                    if verbose:
                        print(f"  Regime: {ticker_regime.regime} "
                              f"(ADX={ticker_regime.adx}, VIX={ticker_regime.vix}, "
                              f"ATR_pct={ticker_regime.atr_percentile:.0f}, "
                              f"size={ticker_regime.size_multiplier:.0%})")
            except Exception as exc:
                log.warning("[%s] Regime detection failed: %s", ticker, exc)

        # --- Strategy votes (Momentum + Pullback + NewsCatalyst) ---
        # strat_name is kept for downstream labels (result dict, logging).
        # The router-selected name names the "primary" strategy for
        # this ticker even though all votes feed into the cluster detector.
        strat_name = strategy_label(ticker)
        _regime_name = ticker_regime.regime if ticker_regime else None

        bars = technical.get("bars")
        strategy_votes = self._gather_strategy_votes(
            ticker, bars, sentiment,
            session=session, regime=_regime_name,
            live_market=sentiment.get("market"),
        )
        if verbose and strategy_votes:
            summary = ", ".join(
                f"{r.strategy_name}={r.signal}({r.confidence:.0f}%)"
                for r in strategy_votes
            )
            print(f"  Strategy votes: {summary}")

        # --- Fuse via cluster detector (falls back to combine_signals) ---
        combined_signal, conf, signal_path, vote_ctx = self._fuse_signals(
            ticker,
            strategy_votes,
            sentiment_signal=sentiment["signal"],
            sentiment_confidence=abs(sentiment["avg_score"]),
            fallback_technical_signal=technical["signal"],
            fallback_technical_confidence=technical.get("adjusted_confidence"),
        )

        # --- Signal-type confidence floors (always applied post-fusion) ---
        conf_pre_floor = conf
        conf = self._apply_signal_floor(ticker, combined_signal, conf)

        # --- Persist combined ---
        combined_id = self.db.log_combined_signal(
            ticker=ticker,
            combined_signal=combined_signal,
            sentiment_signal=sentiment["signal"],
            technical_signal=technical["signal"],
            sentiment_score=sentiment["avg_score"],
            confidence=conf,
            run_id=sentiment["run_id"],
            technical_id=technical["signal_id"],
        )

        # --- Risk sizing ---
        if verbose:
            print(f"\n[3/3] Risk sizing for {ticker}...")
        # Prefer live market price; fall back to technical close price for analysis only
        market_info = sentiment.get("market") or {}
        market_price = market_info.get("price")
        tech_price = technical["indicators"].get("price")
        price = market_price or tech_price
        price_is_live = bool(market_price) and not market_info.get("degraded")
        if not price_is_live and verbose:
            print(f"  [WARNING] No live market price for {ticker} — using technical close")
        # Cross-validate: if both prices exist but diverge >20%, abort loudly
        if market_price and tech_price and tech_price > 0:
            divergence = abs(market_price - tech_price) / tech_price
            if divergence > 0.20:
                msg = (
                    f"[{ticker}] PRICE MISMATCH ABORT: "
                    f"market=${market_price:.2f} vs technical=${tech_price:.2f} "
                    f"({divergence * 100:.0f}% divergence) — possible ghost/stale price"
                )
                log.critical(msg)
                raise RuntimeError(msg)

        # Pre-compute event risk so we can downgrade signals before sizing
        days_to_earn = get_days_to_earnings(ticker)
        if days_to_earn is not None and days_to_earn <= 2:
            event_risk_flag = "earnings_imminent"
        elif days_to_earn is not None and days_to_earn <= 5:
            event_risk_flag = "earnings_week"
        else:
            event_risk_flag = "none"

        # Use per-ticker regime when available, fall back to broad market
        _effective_regime = (ticker_regime.regime if ticker_regime
                             else regime_info.get("regime"))
        risk = self.risk_agent.run(
            ticker=ticker,
            signal=combined_signal,
            confidence=conf * 100,          # convert 0–1 → 0–100
            current_price=price,
            account_balance=account_balance,
            regime=_effective_regime,
        )

        # Strategy SL/TP override removed 2026-09-01: the SL leg had been
        # rejected on every attempt since invariant v2 (audited: 0 journal
        # adoptions since 2026-08-24, all executed stops match the fresh
        # RiskAgent calc); the TP leg — ungated by model_mismatch — was
        # silently adopting stale-price×1.04 levels (all 4 executed BUYs
        # since 2026-08-24). The RiskAgent ATR path is now the only source
        # for both levels on this path. Forward-origin gating (level_gate)
        # is untouched.

        if verbose:
            if risk["skipped"]:
                print(f"  No position — {risk['skip_reason']}")
            else:
                print(
                    f"  ${risk['position_size_usd']:,.2f}  "
                    f"({risk['shares']} shares)  "
                    f"SL: ${risk['stop_loss']:.2f}  "
                    f"TP: ${risk['take_profit']:.2f}"
                    f"  [{strat_name}]"
                )

        # --- Paper trade execution ---
        execution = None
        if execute and not risk["skipped"]:
            # Guard: abort if price is invalid or not live
            if not price or price <= 0:
                if verbose:
                    print(f"\n  [ABORTED] No valid price for {ticker} — skipping trade")
            elif not price_is_live:
                log.warning(
                    "[%s] Trade blocked — no live market price (price=%s, source=%s, degraded=%s)",
                    ticker, price, market_info.get("source", "none"),
                    market_info.get("degraded", "key_missing"),
                )
                if verbose:
                    print(f"\n  [ABORTED] No live market price for {ticker} — refusing to trade on stale data")
            # Guard: abort if stop_loss or take_profit missing/zero
            elif not risk.get("stop_loss") or risk["stop_loss"] <= 0 \
                    or not risk.get("take_profit") or risk["take_profit"] <= 0:
                if verbose:
                    print(f"\n  [ABORTED] Missing/invalid stop_loss/take_profit for {ticker}"
                          f" (SL={risk.get('stop_loss')}, TP={risk.get('take_profit')})")
            # Guard: skip if position already open (duplicate trade prevention)
            # Check Alpaca first (source of truth), fall back to local DB
            elif risk["direction"] == "BUY" and (
                self._has_alpaca_position(ticker)
                or self.db.get_portfolio_position(ticker)
            ):
                log.info("[%s] Duplicate BUY blocked — position already open", ticker)
                if verbose:
                    print(f"\n  [SKIPPED] Position already open for {ticker}")
            else:
                # Portfolio-level gate (BUY only)
                pm_blocked = False
                if risk["direction"] == "BUY":
                    proposed_usd = float(risk["shares"]) * float(price)
                    allowed, pm_reason = self._portfolio_manager.can_add_position(
                        ticker, strat_name, proposed_usd,
                        session=session, price=price,
                    )
                    if not allowed:
                        pm_blocked = True
                        log.info("[%s] PortfolioManager blocked: %s", ticker, pm_reason)
                        if verbose:
                            print(f"\n  [SKIPPED] PortfolioManager: {pm_reason}")
                if pm_blocked:
                    execution = None
                elif self._is_eod_buy(session, risk["direction"]):
                    log.info(
                        "[%s] EOD BUY signals are advisory only; "
                        "skipping execution.",
                        ticker,
                    )
                    execution = None
                else:
                    # Cluster-fused path (run_combined): the signal that
                    # triggered this trade is the ensemble verdict over
                    # Momentum + Pullback + NewsCatalyst votes (signal_path
                    # is one of CLUSTER, CLUSTER_PARTIAL, FUSION_FALLBACK),
                    # so the per-trade attribution is "Combined".  Note
                    # this is *intentionally* distinct from `strat_name`
                    # (= router primary), which still drives SL/TP and the
                    # per-strategy portfolio caps.
                    trade_strategy = (
                        "PEAD" if strat_name == "PEAD" else "Combined"
                    )
                    execution = self.paper_trader.track_trade(
                        ticker=ticker,
                        action=risk["direction"],
                        shares=risk["shares"],
                        price=price,
                        stop_loss=risk["stop_loss"],
                        take_profit=risk["take_profit"],
                        strategy=trade_strategy,
                        intended_price=price,
                    )
                    # B3 (A6): attribution row immediately after
                    # track_trade — same run, so evaluated == executed.
                    try:
                        self._record_signal_attribution(
                            execution=execution,
                            direction=risk["direction"],
                            ticker=ticker,
                            session=session,
                            vote_ctx=vote_ctx,
                            combined_conf=conf,
                            conf_pre_floor=conf_pre_floor,
                            conf_post_floor=conf,
                            no_vector_reason=(
                                f"signal_path={signal_path}: no cluster "
                                "vote vector (CONFLICTING or fallback "
                                "fusion)"
                            ),
                        )
                    except Exception as exc:
                        log.error(
                            "[%s] attribution write failed (non-fatal): %s",
                            ticker, exc,
                        )
                    if execution and execution.get("trade_id"):
                        try:
                            if risk["direction"] == "BUY":
                                self._portfolio_manager.register_position(
                                    ticker=ticker,
                                    strategy=strat_name,
                                    entry_price=execution.get("price", price),
                                )
                            else:
                                self._portfolio_manager.clear_position_meta(ticker)
                        except Exception as exc:
                            log.warning(
                                "[%s] PortfolioManager metadata update failed: %s",
                                ticker, exc,
                            )
                if execution and verbose:
                    print(f"\n  [EXECUTED] Paper trade #{execution['trade_id']}: "
                          f"{risk['direction']} {risk['shares']} {ticker} "
                          f"@ ${price:.2f}")

        final_result = {
            "ticker": ticker,
            "sentiment": sentiment,
            "technical": technical,
            "combined_signal": combined_signal,
            "confidence": conf,
            "combined_id": combined_id,
            "risk": risk,
            "account_balance": account_balance,
            "execution": execution,
            "event_risk_flag": event_risk_flag,
            "regime": regime_info,
            "strategy_name": strat_name,
            "signal_path": signal_path,
            "cluster_gate": self._cluster_gate_fields(
                vote_ctx, combined_signal, signal_path,
            ),
        }

        # Signal analytics logging (fire-and-forget)
        self._log_signal_event(final_result, session=session)

        return final_result

    # ------------------------------------------------------------------
    # Async pipeline (for batch / scheduler usage)
    # ------------------------------------------------------------------

    async def analyse_ticker_async(
        self,
        ticker: str,
        *,
        account_balance: float,
        execute: bool = False,
        api_semaphore: asyncio.Semaphore,
        data_semaphore: asyncio.Semaphore,
        db_lock: asyncio.Lock,
        session: str | None = None,
        session_type: str = "signal",
        scanner_candidates: set[str] | None = None,
    ) -> dict:
        """
        Async version of ``run_combined()`` with semaphore-controlled phases.

        Breaks the pipeline into four phases, each guarded by the
        appropriate concurrency primitive:

        1. **Data fetch** (market data, headlines, social) — *data_semaphore*
        2. **Sentiment scoring** (Claude API per headline) — *api_semaphore*
        3. **Technical analysis** (yfinance indicators) — *data_semaphore*
        4. **DB writes, risk sizing, execution** — *db_lock*

        The existing synchronous ``run_combined()`` is unchanged.

        Args:
            ticker:          Stock ticker symbol.
            account_balance: Account size in USD.
            execute:         When True, execute via broker.
            api_semaphore:   Limits concurrent Claude API calls.
            data_semaphore:  Limits concurrent yfinance / HTTP fetches.
            db_lock:         Serialises all database writes.
            session_type:    "signal" | "execution" | "monitor".

        Returns:
            Same dict shape as ``run_combined()``, plus ``elapsed_s``.
        """
        # ── Dispatch by session type ──────────────────────────────────
        if session_type == "monitor":
            return await self._monitor_position_async(
                ticker,
                data_semaphore=data_semaphore,
                db_lock=db_lock,
                session=session,
            )
        if session_type == "execution":
            return await self._execute_forward_signals_async(
                ticker,
                account_balance=account_balance,
                execute=execute,
                api_semaphore=api_semaphore,
                data_semaphore=data_semaphore,
                db_lock=db_lock,
                session=session,
                scanner_candidates=scanner_candidates,
            )
        if session_type == "pre_signal":
            return await self._pre_signal_refresh_async(
                ticker,
                api_semaphore=api_semaphore,
                data_semaphore=data_semaphore,
                db_lock=db_lock,
                session=session,
            )
        if session_type == "pead":
            return await self._run_pead_only_async(
                ticker,
                account_balance=account_balance,
                execute=execute,
                data_semaphore=data_semaphore,
                db_lock=db_lock,
                session=session,
            )

        t0 = _time.monotonic()
        ticker = ticker.upper()

        # --- Market regime (cached, fast) ---
        regime_info: dict = {}
        try:
            regime_info = self.regime_agent.run()
        except Exception:
            pass

        # ── Phase 1: Data fetches ──────────────────────────────────────
        async with data_semaphore:
            market: dict = {}
            try:
                market = await asyncio.to_thread(self.market_data.fetch, ticker)
            except Exception as exc:
                log.warning("[%s] Market data fetch failed: %s", ticker, exc)

            newsapi_items = await asyncio.to_thread(
                self._fetch_newsapi_items, ticker,
            )
            stocktwits_items = await asyncio.to_thread(
                self.stocktwits_feed.fetch, ticker,
            )
            reddit_items = await asyncio.to_thread(
                self.reddit_feed.fetch, ticker,
            )
            _last_sig = self._last_combined_signal(ticker)
            marketaux_items = await asyncio.to_thread(
                self.marketaux_feed.fetch, ticker, _last_sig,
            )
            apewisdom_items = await asyncio.to_thread(
                self.apewisdom_feed.fetch, ticker,
            )
            adanos_items = await asyncio.to_thread(
                self.adanos_feed.fetch, ticker,
            )

        # Build items list — published_at rides along per item (None when
        # the provider gave none; ApeWisdom/Adanos are aggregates).
        items: list[dict] = list(newsapi_items)
        for st_item in stocktwits_items:
            items.append({"text": st_item["text"], "source": "stocktwits",
                          "published_at": st_item.get("published_at")})
        for rd in reddit_items:
            items.append({"text": rd["text"], "source": "reddit",
                          "published_at": rd.get("published_at")})
        for mx in marketaux_items:
            items.append({"text": mx["text"], "source": mx.get("source", "marketaux"),
                          "published_at": mx.get("published_at")})
        for aw in apewisdom_items:
            items.append({"text": aw["text"], "source": "apewisdom",
                          "published_at": None})
        for ad in adanos_items:
            items.append({"text": ad["text"], "source": "adanos",
                          "published_at": None})

        # ── Phase 2: Sentiment scoring (Claude API) ────────────────────
        scored: list[dict] = []
        for item in items:
            async with api_semaphore:
                try:
                    result = await asyncio.to_thread(
                        self.sentiment_agent.run, item["text"], ticker,
                    )
                    result["source"] = item["source"]
                    result["published_at"] = item.get("published_at")
                    scored.append(result)
                except Exception:
                    pass

        avg_score = self._weighted_aggregate(scored, self._active_weights())
        sentiment_signal = self._signal(avg_score)
        breakdown = self._source_breakdown(scored)

        # ── Phase 3: Technical analysis (yfinance) ─────────────────────
        async with data_semaphore:
            technical = await asyncio.to_thread(
                self.technical_agent.run, ticker,
            )

        # ── Per-ticker regime detection ────────────────────────────────
        ticker_regime = None
        if ENABLE_REGIME_FILTER:
            try:
                bars_for_regime = technical.get("bars")
                vix_val = regime_info.get("vix")
                if bars_for_regime is not None and not bars_for_regime.empty:
                    ticker_regime = self.regime_detector.detect(
                        ticker, bars_for_regime, vix=vix_val,
                    )
            except Exception as exc:
                log.warning("[%s] Regime detection failed: %s", ticker, exc)

        # ── Strategy votes (Momentum + Pullback + NewsCatalyst) ─────────
        # strat_name is kept for downstream labels (result dict, logging).
        # The router-selected name names the "primary" strategy for
        # this ticker even though all votes feed into the cluster detector.
        strat_name = strategy_label(ticker)
        _regime_name = ticker_regime.regime if ticker_regime else None

        bars = technical.get("bars")
        sentiment_for_cluster = {
            "avg_score": avg_score,
            "scored": scored,
            "signal": sentiment_signal,
        }
        strategy_votes = await asyncio.to_thread(
            self._gather_strategy_votes,
            ticker, bars, sentiment_for_cluster,
            session=session, regime=_regime_name,
            live_market=market,
        )

        # ── PEAD check (no API calls — pure data) ─────────────────────
        pead_result = self._run_pead(ticker, session=session)

        # ── Fuse signals ───────────────────────────────────────────────
        if pead_result is not None and pead_result["signal"] == "BUY":
            # PEAD BUY acts as a strong additional vote — bypass the cluster
            # and use the legacy sentiment-vs-PEAD fusion so PEAD's confidence
            # dominates (matches pre-Phase-2b PEAD override semantics).
            combined_signal, conf = self.combine_signals(
                sentiment_signal, "BUY",
                sentiment_confidence=abs(avg_score),
                technical_confidence=pead_result["confidence"],
            )
            signal_path = "FUSION_FALLBACK"
            strat_name = "PEAD"
            # B3: PEAD's BUY vote is the fact that fired this path; the
            # cluster never ran, so the cluster-derived fields stay None.
            vote_ctx = self._pead_vote_ctx(pead_result["confidence"])
            log.info("[%s] PEAD overriding strategy: %s (%.0f%%)",
                     ticker, combined_signal, conf * 100)
        else:
            combined_signal, conf, signal_path, vote_ctx = self._fuse_signals(
                ticker,
                strategy_votes,
                sentiment_signal=sentiment_signal,
                sentiment_confidence=abs(avg_score),
                fallback_technical_signal=technical["signal"],
                fallback_technical_confidence=technical.get("adjusted_confidence"),
            )

        # ── Signal-type confidence floors (always applied post-fusion) ──
        # Mirrors the sync run_combined() clamp — without this the async
        # production path lets WEAK BUY drop below the 0.35 execution gate
        # (observed bug: TSLA WEAK BUY 0.41 → 0.26).
        conf_pre_floor = conf
        conf = self._apply_signal_floor(ticker, combined_signal, conf)
        is_scanner_candidate = ticker.upper() in (scanner_candidates or set())

        # ── Phase 4: DB writes + risk sizing ───────────────────────────
        async with db_lock:
            run_id = self.db.log_run(
                ticker=ticker,
                headlines_fetched=len(items),
                headlines_analysed=len(scored),
                avg_score=avg_score,
                signal=sentiment_signal,
                source_breakdown=breakdown,
            )
            for s in scored:
                self.db.log_headline_score(
                    run_id=run_id,
                    headline=s["headline"],
                    sentiment=s["sentiment"],
                    score=s["score"],
                    reason=s.get("reason", ""),
                    source=s.get("source", "newsapi"),
                    published_at=s.get("published_at"),
                )

            combined_id = self.db.log_combined_signal(
                ticker=ticker,
                combined_signal=combined_signal,
                sentiment_signal=sentiment_signal,
                technical_signal=technical["signal"],
                sentiment_score=avg_score,
                confidence=conf,
                run_id=run_id,
                technical_id=technical["signal_id"],
            )

        # --- Risk sizing ---
        market_price = (market or {}).get("price")
        tech_price = technical["indicators"].get("price")
        price = market_price or tech_price
        price_is_live = bool(market_price) and not (market or {}).get("degraded")
        # Cross-validate: if both prices exist but diverge >20%, abort loudly
        if market_price and tech_price and tech_price > 0:
            divergence = abs(market_price - tech_price) / tech_price
            if divergence > 0.20:
                msg = (
                    f"[{ticker}] PRICE MISMATCH ABORT: "
                    f"market=${market_price:.2f} vs technical=${tech_price:.2f} "
                    f"({divergence * 100:.0f}% divergence) — possible ghost/stale price"
                )
                log.critical(msg)
                raise RuntimeError(msg)

        days_to_earn = get_days_to_earnings(ticker)
        if days_to_earn is not None and days_to_earn <= 2:
            event_risk_flag = "earnings_imminent"
        elif days_to_earn is not None and days_to_earn <= 5:
            event_risk_flag = "earnings_week"
        else:
            event_risk_flag = "none"

        async with db_lock:
            risk = self.risk_agent.run(
                ticker=ticker,
                signal=combined_signal,
                confidence=conf * 100,
                current_price=price,
                account_balance=account_balance,
                regime=regime_info.get("regime"),
            )

        # Strategy SL/TP override removed 2026-09-01 (see the sync
        # run_combined() twin above); the RiskAgent ATR path is the only
        # source for both levels here. Forward-origin gating is untouched.

        # --- Execution ---
        execution = None
        if execute and not risk["skipped"]:
            # Guard: abort if price is invalid
            if not price or price <= 0:
                pass  # skip — no valid price
            # Guard: abort if price is not live (stale/fallback data)
            elif not price_is_live:
                log.warning(
                    "[%s] Trade blocked — no live market price (price=%s, source=%s, degraded=%s)",
                    ticker, price, (market or {}).get("source", "none"),
                    (market or {}).get("degraded", "key_missing"),
                )
            # Guard: abort if stop_loss or take_profit missing/zero
            elif not risk.get("stop_loss") or risk["stop_loss"] <= 0 \
                    or not risk.get("take_profit") or risk["take_profit"] <= 0:
                pass  # skip — missing or invalid protective levels
            else:
                # Atomic check-then-execute under a single lock acquisition
                async with db_lock:
                    # Check Alpaca first (source of truth), fall back to local DB
                    if risk["direction"] == "BUY" and (
                        self._has_alpaca_position(ticker)
                        or self.db.get_portfolio_position(ticker)
                    ):
                        log.info("[%s] Duplicate BUY blocked — position already open", ticker)
                    else:
                        # Portfolio-level gate (BUY only — SELLs reduce exposure)
                        pm_blocked = False
                        if risk["direction"] == "BUY":
                            proposed_usd = float(risk["shares"]) * float(price)
                            allowed, reason = self._portfolio_manager.can_add_position(
                                ticker, strat_name, proposed_usd,
                                session=session, price=price,
                            )
                            if not allowed:
                                pm_blocked = True
                                log.info(
                                    "[%s] PortfolioManager blocked: %s",
                                    ticker, reason,
                                )
                        if pm_blocked:
                            pass
                        elif self._is_eod_buy(session, risk["direction"]):
                            log.info(
                                "[%s] EOD BUY signals are advisory only; "
                                "skipping execution.",
                                ticker,
                            )
                        else:
                            # Cluster-fused path (run_combined_us_open).
                            # Same attribution rule as run_combined above:
                            # the actual signal is the ensemble verdict, so
                            # per-trade strategy = "Combined" (or "PEAD" if
                            # PEAD overrode the cluster, line ~1565).
                            trade_strategy = (
                                "PEAD" if strat_name == "PEAD" else "Combined"
                            )
                            execution = self.paper_trader.track_trade(
                                ticker=ticker,
                                action=risk["direction"],
                                shares=risk["shares"],
                                price=price,
                                stop_loss=risk["stop_loss"],
                                take_profit=risk["take_profit"],
                                strategy=trade_strategy,
                                intended_price=price,
                            )
                            # B3 (A6): attribution row immediately after
                            # track_trade — same run, evaluated == executed.
                            try:
                                self._record_signal_attribution(
                                    execution=execution,
                                    direction=risk["direction"],
                                    ticker=ticker,
                                    session=session,
                                    vote_ctx=vote_ctx,
                                    combined_conf=conf,
                                    conf_pre_floor=conf_pre_floor,
                                    conf_post_floor=conf,
                                    no_vector_reason=(
                                        f"signal_path={signal_path}: no "
                                        "cluster vote vector (CONFLICTING "
                                        "or fallback fusion)"
                                    ),
                                )
                            except Exception as exc:
                                log.error(
                                    "[%s] attribution write failed "
                                    "(non-fatal): %s",
                                    ticker, exc,
                                )
                            # Register / clear position metadata so the
                            # per-strategy and per-sector caps actually
                            # see meaningful tags on the next gate check.
                            if execution and execution.get("trade_id"):
                                try:
                                    if risk["direction"] == "BUY":
                                        self._portfolio_manager.register_position(
                                            ticker=ticker,
                                            strategy=strat_name,
                                            entry_price=execution.get("price", price),
                                        )
                                    else:
                                        self._portfolio_manager.clear_position_meta(ticker)
                                except Exception as exc:
                                    log.warning(
                                        "[%s] PortfolioManager metadata update failed: %s",
                                        ticker, exc,
                                    )

                            # Q-004 Fork B follow-up: stamp pead_signal_log.trade_id
                            # for PEAD-override trades that fire through
                            # analyse_ticker_async.  Mirrors the
                            # _run_pead_only_async stamp (coordinator.py
                            # ~_run_pead_only_async).  pead_result is defined
                            # earlier in this function (line ~ self._run_pead
                            # call).  Wrapped + swallowed: trade has already
                            # fired; a logging failure must not affect anything
                            # downstream.  Gated on strat_name == "PEAD" so
                            # Combined trades never touch pead_signal_log.
                            if (
                                strat_name == "PEAD"
                                and execution
                                and execution.get("trade_id")
                            ):
                                log_id = (
                                    (pead_result.get("indicators") or {})
                                    .get("pead_log_id")
                                    if pead_result else None
                                )
                                if log_id is not None:
                                    try:
                                        self.db.update_pead_log_trade_id(
                                            int(log_id),
                                            str(execution["trade_id"]),
                                        )
                                    except Exception as exc:
                                        log.warning(
                                            "[%s] PEAD trade_id stamp failed (non-fatal): %s",
                                            ticker, exc,
                                        )

        elapsed = _time.monotonic() - t0

        sentiment_result = {
            "ticker": ticker,
            "market": market,
            "headlines_fetched": len(items),
            "scored": scored,
            "avg_score": avg_score,
            "signal": sentiment_signal,
            "run_id": run_id,
            "source_breakdown": breakdown,
        }

        final_result = {
            "ticker": ticker,
            "sentiment": sentiment_result,
            "technical": technical,
            "combined_signal": combined_signal,
            "confidence": conf,
            "combined_id": combined_id,
            "risk": risk,
            "account_balance": account_balance,
            "execution": execution,
            "event_risk_flag": event_risk_flag,
            "regime": regime_info,
            "strategy_name": strat_name,
            "signal_path": signal_path,
            "cluster_gate": self._cluster_gate_fields(
                vote_ctx, combined_signal, signal_path,
            ),
            "is_scanner_candidate": is_scanner_candidate,
            "elapsed_s": round(elapsed, 2),
        }

        # Signal analytics logging (fire-and-forget)
        self._log_signal_event(final_result, session=session)

        # ── Forward signal storage (EOD → US_OPEN pipeline) ──────────
        # In signal mode, store actionable signals as forward signals
        # so the next execution session can validate and trade them.
        if session_type == "signal" and combined_signal not in ("HOLD", "CONFLICTING"):
            try:
                # B3 (A1a): persist the vote vector alongside the forward
                # row so the executing session reads it back instead of
                # re-inferring attribution.  vote_ctx is None on the
                # FUSION_FALLBACK exit — the columns then stay NULL and
                # execution writes a 'no_vote_vector' attribution row (A4).
                fwd_payload = {
                    "source_session": session or "EOD",
                    "target_session": "US_OPEN",
                    "ticker": ticker,
                    "signal": combined_signal,
                    "confidence": conf,
                    "price_at_signal": price,
                    "strategy_name": strat_name,
                    "stop_loss": risk.get("stop_loss") if not risk.get("skipped") else None,
                    "take_profit": risk.get("take_profit") if not risk.get("skipped") else None,
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                    "conf_pre_floor": conf_pre_floor,
                    "conf_post_floor": conf,
                }
                if vote_ctx:
                    fwd_payload.update({
                        "vote_vector_json": json.dumps(
                            vote_ctx["strategy_votes"],
                        ),
                        "directional_count": vote_ctx.get("directional_count"),
                        "strongest_supplier": vote_ctx.get("strongest_supplier"),
                        "boost_applied": vote_ctx.get("boost_applied"),
                    })
                self.signal_logger.store_forward_signal(fwd_payload)
            except Exception as exc:
                log.warning("[%s] Forward signal storage failed (non-fatal): %s", ticker, exc)

        return final_result

    # ------------------------------------------------------------------
    # Monitor mode (MIDDAY — position check only)
    # ------------------------------------------------------------------

    async def _monitor_position_async(
        self,
        ticker: str,
        *,
        data_semaphore: asyncio.Semaphore,
        db_lock: asyncio.Lock,
        session: str | None = None,
    ) -> dict:
        """Lightweight position check — no signal generation."""
        t0 = _time.monotonic()
        ticker = ticker.upper()

        position = None
        async with db_lock:
            position = self.db.get_portfolio_position(ticker)

        if not position:
            return {
                "ticker": ticker,
                "session_type": "monitor",
                "combined_signal": "MONITOR",
                "confidence": 0,
                "has_position": False,
                "elapsed_s": round(_time.monotonic() - t0, 2),
            }

        # Fetch current price
        current_price = None
        async with data_semaphore:
            try:
                market = await asyncio.to_thread(self.market_data.fetch, ticker)
                current_price = market.get("price")
            except Exception as exc:
                log.warning("[%s] Monitor price fetch failed: %s", ticker, exc)

        # Load stop-loss / take-profit from most recent trade
        trade_info: dict = {}
        async with db_lock:
            try:
                with self.db._connect() as conn:
                    row = conn.execute(
                        "SELECT stop_loss, take_profit FROM trade_history "
                        "WHERE ticker = ? ORDER BY id DESC LIMIT 1",
                        (ticker,),
                    ).fetchone()
                    if row:
                        trade_info = dict(row)
            except Exception:
                pass

        stop_loss = trade_info.get("stop_loss")
        take_profit = trade_info.get("take_profit")

        # Compute distances
        dist_to_stop = None
        dist_to_tp = None
        if current_price and stop_loss:
            dist_to_stop = round((current_price - stop_loss) / current_price * 100, 2)
        if current_price and take_profit:
            dist_to_tp = round((take_profit - current_price) / current_price * 100, 2)

        elapsed = _time.monotonic() - t0

        return {
            "ticker": ticker,
            "session_type": "monitor",
            "combined_signal": "MONITOR",
            "confidence": 0,
            "has_position": True,
            "current_price": current_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "distance_to_stop_pct": dist_to_stop,
            "distance_to_tp_pct": dist_to_tp,
            "elapsed_s": round(elapsed, 2),
        }

    # ------------------------------------------------------------------
    # Pre-signal mode (XETRA_PRE, US_PRE — news + sentiment refresh)
    # ------------------------------------------------------------------

    _PRE_CONVICTION_DELTA = 0.10  # only update forward signal if >10% change

    async def _pre_signal_refresh_async(
        self,
        ticker: str,
        *,
        api_semaphore: asyncio.Semaphore,
        data_semaphore: asyncio.Semaphore,
        db_lock: asyncio.Lock,
        session: str | None = None,
    ) -> dict:
        """
        Lightweight signal refresh — news + sentiment only.

        Skips: technical analysis, position sizing, execution.
        Only updates the forward signal if conviction changed by >10%.
        """
        t0 = _time.monotonic()
        ticker = ticker.upper()
        log.info("[%s] Refreshing signals (pre-session)", ticker)

        # ── Phase 1: Data fetches ─────────────────────────────────────
        async with data_semaphore:
            newsapi_items = await asyncio.to_thread(
                self._fetch_newsapi_items, ticker,
            )
            stocktwits_items = await asyncio.to_thread(
                self.stocktwits_feed.fetch, ticker,
            )
            marketaux_items = await asyncio.to_thread(
                self.marketaux_feed.fetch, ticker,
                self._last_combined_signal(ticker),
            )

        items: list[dict] = list(newsapi_items)
        for st_item in stocktwits_items:
            items.append({"text": st_item["text"], "source": "stocktwits",
                          "published_at": st_item.get("published_at")})
        for mx in marketaux_items:
            items.append({"text": mx["text"], "source": mx.get("source", "marketaux"),
                          "published_at": mx.get("published_at")})

        # ── Phase 2: Sentiment scoring (Claude API) ───────────────────
        scored: list[dict] = []
        for item in items:
            async with api_semaphore:
                try:
                    result = await asyncio.to_thread(
                        self.sentiment_agent.run, item["text"], ticker,
                    )
                    result["source"] = item["source"]
                    result["published_at"] = item.get("published_at")
                    scored.append(result)
                except Exception:
                    pass

        avg_score = self._weighted_aggregate(scored, self._active_weights())
        sentiment_signal = self._signal(avg_score)

        # ── Fuse with sentiment-only (no TA, no strategies) ───────────
        combined_signal, conf = self.combine_signals(
            sentiment_signal, "HOLD",
            sentiment_confidence=abs(avg_score),
            technical_confidence=0.5,
        )
        signal_path = "FUSION_FALLBACK"

        # ── Check existing forward signal for conviction delta ────────
        updated_forward = False
        if combined_signal not in ("HOLD", "CONFLICTING"):
            try:
                # Determine target execution session
                target_session = "XETRA_OPEN" if session and "XETRA" in session else "US_OPEN"
                pending = self.signal_logger.get_pending_forward_signals(
                    target_session, ticker,
                )
                if pending:
                    old_conf = pending[0].get("confidence", 0)
                    delta = abs(conf - old_conf)
                    if delta > self._PRE_CONVICTION_DELTA:
                        log.info(
                            "[%s] PRE conviction changed %.0f%% → %.0f%% (delta %.0f%%) — updating forward signal",
                            ticker, old_conf * 100, conf * 100, delta * 100,
                        )
                        # B3 (A1a): sentiment-only refresh — no strategy
                        # votes exist, so no vote vector is written (the
                        # executing session records 'no_vote_vector', A4).
                        # evaluated_at still lands for staleness.
                        self.signal_logger.store_forward_signal({
                            "source_session": session or "PRE",
                            "target_session": target_session,
                            "ticker": ticker,
                            "signal": combined_signal,
                            "confidence": conf,
                            "price_at_signal": None,
                            "evaluated_at": datetime.now(timezone.utc).isoformat(),
                        })
                        updated_forward = True
                    else:
                        log.info(
                            "[%s] PRE conviction stable (%.0f%% → %.0f%%, delta %.0f%%) — no update",
                            ticker, old_conf * 100, conf * 100, delta * 100,
                        )
                else:
                    # No existing forward signal — store new one
                    log.info(
                        "[%s] PRE new forward signal: %s (%.0f%%)",
                        ticker, combined_signal, conf * 100,
                    )
                    # B3 (A1a): sentiment-only — no vote vector (see above).
                    self.signal_logger.store_forward_signal({
                        "source_session": session or "PRE",
                        "target_session": "XETRA_OPEN" if session and "XETRA" in session else "US_OPEN",
                        "ticker": ticker,
                        "signal": combined_signal,
                        "confidence": conf,
                        "price_at_signal": None,
                        "evaluated_at": datetime.now(timezone.utc).isoformat(),
                    })
                    updated_forward = True
            except Exception as exc:
                log.warning("[%s] PRE forward signal update failed: %s", ticker, exc)

        elapsed = _time.monotonic() - t0

        return {
            "ticker": ticker,
            "session_type": "pre_signal",
            "combined_signal": combined_signal,
            "confidence": conf,
            "headlines_fetched": len(items),
            "headlines_scored": len(scored),
            "avg_score": avg_score,
            "sentiment_signal": sentiment_signal,
            "updated_forward": updated_forward,
            "elapsed_s": round(elapsed, 2),
        }

    # ------------------------------------------------------------------
    # Execution mode (US_OPEN — validate and execute forward signals)
    # ------------------------------------------------------------------

    _FORWARD_PRICE_DRIFT_PCT = 2.0  # max acceptable price drift

    async def _execute_forward_signals_async(
        self,
        ticker: str,
        *,
        account_balance: float,
        execute: bool = False,
        api_semaphore: asyncio.Semaphore,
        data_semaphore: asyncio.Semaphore,
        db_lock: asyncio.Lock,
        session: str | None = None,
        scanner_candidates: set[str] | None = None,
    ) -> dict:
        """
        Execute trades using cached US_PRE signals (fast path).

        1. Read cached signal from signal_events (max 90 min old).
        2. Fetch current price.
        3. Execute trade based on the cached signal (adverse price drift
           >2% still invalidates pending forward signals below).

        Falls back to the full pipeline only when no cached signal exists.
        """
        t0 = _time.monotonic()
        ticker = ticker.upper()

        # ── Step 1: Try cached US_PRE signal ─────────────────────────────
        cached = self.db.get_cached_signal(ticker, max_age_minutes=90)

        if not cached or not cached.get("signal"):
            log.info(
                "[%s] No valid US_PRE cache — running full pipeline as fallback",
                ticker,
            )
            fallback = await self.analyse_ticker_async(
                ticker,
                account_balance=account_balance,
                execute=execute,
                api_semaphore=api_semaphore,
                data_semaphore=data_semaphore,
                db_lock=db_lock,
                session=session,
                session_type="signal",
                scanner_candidates=scanner_candidates,
            )
            fallback["session_type"] = "execution"
            fallback["cache_status"] = "miss"
            fallback["elapsed_s"] = round(_time.monotonic() - t0, 2)
            return fallback

        cached_signal = cached["signal"]
        cached_conf = cached.get("confidence") or 0.5
        cached_price = cached.get("price_at_signal")

        log.info(
            "[%s] Cached signal: %s (%.0f%%) @ $%.2f",
            ticker, cached_signal, cached_conf * 100,
            cached_price or 0,
        )

        # ── Step 2: Fetch current price ──────────────────────────────────
        current_price = None
        async with data_semaphore:
            try:
                market = await asyncio.to_thread(self.market_data.fetch, ticker)
                current_price = market.get("price")
            except Exception as exc:
                log.warning("[%s] Execution mode price fetch failed: %s", ticker, exc)

        if not current_price or current_price <= 0:
            return {
                "ticker": ticker,
                "session_type": "execution",
                "combined_signal": cached_signal,
                "confidence": cached_conf,
                "cache_status": "used_no_price",
                "execution": None,
                "elapsed_s": round(_time.monotonic() - t0, 2),
            }

        # ── Step 3: Use cached signal as-is ──────────────────────────────
        # Q-014: the >2% drift debate-refresh is gone with the debate.
        # Adverse price drift still invalidates pending forward signals
        # in Step 4 below.
        combined_signal = cached_signal
        conf = cached_conf

        # ── Step 4: Process pending forward signals ──────────────────────
        pending = self.signal_logger.get_pending_forward_signals(
            target_session="US_OPEN", ticker=ticker,
        )
        forward_results: list[dict] = []
        for fwd in pending:
            fwd_id = fwd["id"]
            signal_price = fwd.get("price_at_signal")
            fwd_signal = fwd.get("signal", "")

            if not current_price or not signal_price:
                self.signal_logger.update_forward_signal(
                    fwd_id, "invalidated", "no price data available",
                )
                forward_results.append({"id": fwd_id, "status": "invalidated", "reason": "no_price"})
                continue

            is_buy = "BUY" in fwd_signal.upper()
            if is_buy:
                adverse_drift = (signal_price - current_price) / signal_price * 100
            else:
                adverse_drift = (current_price - signal_price) / signal_price * 100

            if adverse_drift > self._FORWARD_PRICE_DRIFT_PCT:
                reason = (
                    f"price moved {adverse_drift:.1f}% against signal "
                    f"(was {signal_price:.2f}, now {current_price:.2f})"
                )
                self.signal_logger.update_forward_signal(fwd_id, "invalidated", reason)
                log.info("[%s] Forward signal invalidated: %s", ticker, reason)
                forward_results.append({"id": fwd_id, "status": "invalidated", "reason": reason})
                continue

            self.signal_logger.update_forward_signal(fwd_id, "confirmed")
            forward_results.append({"id": fwd_id, "status": "confirmed"})

        # ── Step 5: Execute trade based on cached/refreshed signal ───────
        execution = None
        risk = {"skipped": True, "skip_reason": "no actionable signal"}

        if combined_signal not in ("HOLD", "CONFLICTING") and execute:
            async with db_lock:
                risk = self.risk_agent.run(
                    ticker=ticker,
                    signal=combined_signal,
                    confidence=conf * 100,
                    current_price=current_price,
                    account_balance=account_balance,
                )

            if not risk["skipped"]:
                # Use forward signal SL/TP if available — the candidate
                # PAIR routes through the F2 chokepoint gate
                # (level_gate.py): both legs must sit on the correct side
                # of the fill (long-only BUY path) AND both must satisfy
                # the level-integrity invariant v2 against the fresh
                # risk_agent calc; otherwise BOTH fresh levels are kept.
                # 2026-07-02: stale US_PRE levels landed above the fill
                # (TRGP/VRT SL) or below it (AAPL TP). 2026-09-01/02:
                # per-leg gating combined a fresh SL with a forward TP
                # (executed R:R 1.30–2.24 vs the 2.00 model) — hence the
                # all-or-nothing pair rule (2026-09-07).
                _gate_ctx = {
                    "ticker": ticker,
                    "session": session,
                    "origin": "forward",
                    "fill_valid": bool(current_price and current_price > 0),
                }
                for fwd in pending:
                    apply_level_pair_override(
                        risk, fwd.get("stop_loss"), fwd.get("take_profit"),
                        current_price, _gate_ctx,
                    )
                    break  # use first matching forward signal

                if (risk.get("stop_loss") and risk["stop_loss"] > 0
                        and risk.get("take_profit") and risk["take_profit"] > 0):
                    # Resolve strategy: cached signal_events.strategy first,
                    # then forward_signal.strategy_name, then "unknown".
                    strat_name = (
                        cached.get("strategy")
                        or next(
                            (f.get("strategy_name") for f in pending
                             if f.get("strategy_name")),
                            None,
                        )
                        or "unknown"
                    )
                    async with db_lock:
                        if risk["direction"] == "BUY" and (
                            self._has_alpaca_position(ticker)
                            or self.db.get_portfolio_position(ticker)
                        ):
                            log.info("[%s] BUY blocked — position already open", ticker)
                        else:
                            # Portfolio-level gate (BUY only). Mirrors the
                            # gate applied in run_combined / analyse_ticker_async
                            # so cached US_OPEN executions also respect
                            # max_positions / sector / strategy / deployment caps.
                            pm_blocked = False
                            if risk["direction"] == "BUY":
                                proposed_usd = float(risk["shares"]) * float(current_price)
                                allowed, pm_reason = self._portfolio_manager.can_add_position(
                                    ticker, strat_name, proposed_usd,
                                    session=session, price=current_price,
                                )
                                if not allowed:
                                    pm_blocked = True
                                    log.info(
                                        "[%s] PortfolioManager blocked: %s",
                                        ticker, pm_reason,
                                    )
                            if pm_blocked:
                                pass
                            elif self._is_eod_buy(session, risk["direction"]):
                                log.info(
                                    "[%s] EOD BUY signals are advisory only; "
                                    "skipping execution.",
                                    ticker,
                                )
                            else:
                                # Cached US_OPEN executor — `strat_name` was
                                # resolved from cached signal_events.strategy
                                # (or the forward signal's strategy_name) at
                                # line ~2263, so it already reflects the true
                                # source of the original signal ("Combined"
                                # for cluster-fused, "PEAD" for PEAD, etc.).
                                execution = self.paper_trader.track_trade(
                                    ticker=ticker,
                                    action=risk["direction"],
                                    shares=risk["shares"],
                                    price=current_price,
                                    stop_loss=risk["stop_loss"],
                                    take_profit=risk["take_profit"],
                                    strategy=strat_name if strat_name != "unknown" else None,
                                    intended_price=current_price,
                                )
                                # B3 (A1b/A6): read the vote vector back
                                # from the consumed forward row (pending[0]
                                # — the same row the level adoption used)
                                # and write attribution immediately after
                                # track_trade.  Pre-deploy rows / failed
                                # vector writes land as 'no_vote_vector'
                                # — visible AS missing, never fabricated
                                # (A4).
                                try:
                                    self._record_forward_attribution(
                                        execution=execution,
                                        direction=risk["direction"],
                                        ticker=ticker,
                                        session=session,
                                        forward_row=(
                                            pending[0] if pending else None
                                        ),
                                        combined_conf=conf,
                                    )
                                except Exception as exc:
                                    log.error(
                                        "[%s] attribution write failed "
                                        "(non-fatal): %s",
                                        ticker, exc,
                                    )
                                log.info(
                                    "[%s] Cached signal executed: %s %d shares @ %.2f",
                                    ticker, risk["direction"], risk["shares"], current_price,
                                )
                                # 2026-10-28: stamp the cached US_PRE row the
                                # trade came from (it was never updated, so
                                # signal_events showed 0 executed signals).
                                if execution and execution.get("trade_id") and cached.get("id"):
                                    try:
                                        # Already inside ``async with db_lock``.
                                        self.db.mark_signal_executed(
                                            cached["id"], execution["trade_id"],
                                        )
                                    except Exception as exc:
                                        log.warning(
                                            "[%s] signal_events executed-stamp failed "
                                            "(non-fatal): %s", ticker, exc,
                                        )
                                # Register / clear position metadata so the
                                # per-strategy and per-sector caps see meaningful
                                # tags on the next gate check.
                                if execution and execution.get("trade_id"):
                                    try:
                                        if risk["direction"] == "BUY":
                                            self._portfolio_manager.register_position(
                                                ticker=ticker,
                                                strategy=strat_name,
                                                entry_price=execution.get("price", current_price),
                                            )
                                        else:
                                            self._portfolio_manager.clear_position_meta(ticker)
                                    except Exception as exc:
                                        log.warning(
                                            "[%s] PortfolioManager metadata update failed: %s",
                                            ticker, exc,
                                        )
                                for fr in forward_results:
                                    if fr["status"] == "confirmed":
                                        self.signal_logger.update_forward_signal(
                                            fr["id"], "executed",
                                        )

        elapsed = _time.monotonic() - t0

        return {
            "ticker": ticker,
            "session_type": "execution",
            "combined_signal": combined_signal,
            "confidence": conf,
            "risk": risk,
            "execution": execution,
            "forward_signals": forward_results,
            "cache_status": "hit",
            "cached_price": cached_price,
            "current_price": current_price,
            "elapsed_s": round(elapsed, 2),
        }

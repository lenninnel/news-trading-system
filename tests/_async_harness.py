"""Shared helpers for driving Coordinator.analyse_ticker_async in tests.

Since C8c-2 (2026-12-16) the async pipeline is the only analysis/trade
pipeline (the synchronous ``run_combined`` twin was removed), so the
end-to-end tests drive it directly.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

_FEEDS = (
    "news_feed", "stocktwits_feed", "reddit_feed",
    "marketaux_feed", "apewisdom_feed", "adanos_feed",
)


def add_async_feeds(coord, price: float = 100.0) -> None:
    """Mock every data source the async pipeline fetches: a live market
    price and empty headline/social feeds (so no sentiment calls fire)."""
    coord.market_data = MagicMock()
    coord.market_data.fetch.return_value = {"price": price}
    for feed in _FEEDS:
        m = MagicMock()
        m.fetch.return_value = []
        setattr(coord, feed, m)
    coord.sentiment_agent = MagicMock()
    coord._run_pead = MagicMock(return_value=None)


def drive_async(coord, ticker: str, *, session_type: str = "manual", **kwargs) -> dict:
    """Run analyse_ticker_async to completion and return its result."""
    async def _go():
        return await coord.analyse_ticker_async(
            ticker,
            api_semaphore=asyncio.Semaphore(4),
            data_semaphore=asyncio.Semaphore(4),
            db_lock=asyncio.Lock(),
            session_type=session_type,
            **kwargs,
        )
    return asyncio.run(_go())

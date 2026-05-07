"""Async StockNow API client.

Endpoints discovered & supported:
    GET /api/v1/sectors
    GET /api/v1/instruments
    GET /api/v1/instruments/{TICKER}/history?data2=true&resolution=1D&skip=0
    GET /api/v1/instruments/{TICKER}/history?resolution=1&date=YYYY-MM-DD
    GET /api/v1/fundamentals
    GET /api/v1/fundamentals-hash
    GET /api/v1/news
    GET /api/v1/news/events
    GET /api/v1/news/block-transactions
    GET /api/v1/trades
    GET /api/v1/config
"""
from __future__ import annotations
import asyncio
from typing import Any
import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from utils.cache import DiskCache


class StockNowClient:
    def __init__(self, cfg):
        self.base = cfg.api.base_url.rstrip("/")
        self.timeout = cfg.api.timeout_seconds
        self.concurrency = cfg.api.concurrency
        self.headers = {
            "User-Agent": cfg.api.user_agent,
            "Accept": "application/json,text/plain,*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Origin": "https://stocknow.com.bd",
            "Referer": "https://stocknow.com.bd/",
        }
        self.cache = DiskCache(cfg.api.cache_dir, cfg.api.cache_ttl_seconds)
        self.history_ttl = cfg.api.history_cache_ttl_seconds
        self._sem: asyncio.Semaphore | None = None
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        self._sem = asyncio.Semaphore(self.concurrency)
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            headers=self.headers,
            http2=True,
            limits=httpx.Limits(max_connections=self.concurrency * 2,
                                max_keepalive_connections=self.concurrency),
        )
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._client:
            await self._client.aclose()

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        wait=wait_exponential(multiplier=1.0, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _get(self, path: str, params: dict | None = None) -> Any:
        assert self._client is not None and self._sem is not None
        url = f"{self.base}/{path.lstrip('/')}"
        async with self._sem:
            r = await self._client.get(url, params=params)
            r.raise_for_status()
            ct = r.headers.get("content-type", "")
            if "json" in ct:
                return r.json()
            # Some endpoints return JSON without proper header
            try:
                return r.json()
            except Exception:
                return r.text

    async def _get_cached(self, path: str, params: dict | None = None,
                          ttl: int | None = None) -> Any:
        key = f"{path}?{params}" if params else path
        cached = self.cache.get(key, ttl=ttl)
        if cached is not None:
            return cached
        try:
            data = await self._get(path, params)
        except Exception as e:
            logger.warning(f"API failure {path}: {e}")
            stale = self.cache.get(key, ttl=0)  # fall back to any cached value
            if stale is not None:
                logger.info(f"Using stale cache for {path}")
                return stale
            raise
        self.cache.set(key, data)
        return data

    # ---------------- High-level endpoints ----------------

    async def get_sectors(self) -> dict:
        return await self._get_cached("sectors", ttl=24 * 3600)

    async def get_instruments(self) -> dict:
        return await self._get_cached("instruments")

    async def get_fundamentals(self) -> dict:
        return await self._get_cached("fundamentals", ttl=6 * 3600)

    async def get_fundamentals_hash(self) -> str:
        try:
            return await self._get("fundamentals-hash")
        except Exception:
            return ""

    async def get_history_daily(self, ticker: str) -> list:
        """Daily OHLCV history (~400 bars)."""
        return await self._get_cached(
            f"instruments/{ticker}/history",
            params={"data2": "true", "resolution": "1D", "skip": 0},
            ttl=self.history_ttl,
        )

    async def get_history_intraday(self, ticker: str, date: str) -> list:
        return await self._get_cached(
            f"instruments/{ticker}/history",
            params={"resolution": "1", "date": date},
            ttl=300,
        )

    async def get_news(self) -> dict:
        return await self._get_cached("news", ttl=600)

    async def get_news_events(self) -> list:
        return await self._get_cached("news/events", ttl=900)

    async def get_block_transactions(self) -> list:
        return await self._get_cached("news/block-transactions", ttl=900)

    async def get_trades(self) -> dict:
        return await self._get_cached("trades", ttl=120)

    async def get_app_config(self) -> dict:
        return await self._get_cached("config", ttl=86400)

    # ---------------- Bulk parallel ----------------

    async def fetch_history_bulk(self, tickers: list[str]) -> dict[str, list]:
        """Fetch daily history for many tickers concurrently."""
        async def _one(t: str):
            try:
                return t, await self.get_history_daily(t)
            except Exception as e:
                logger.debug(f"history fail {t}: {e}")
                return t, None

        results = await asyncio.gather(*[_one(t) for t in tickers])
        return {t: data for t, data in results if data}

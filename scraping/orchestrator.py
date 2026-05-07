"""Combines all data sources (StockNow APIs + optional fallbacks) into a
single normalised dataset for downstream analysis.
"""
from __future__ import annotations
import asyncio
from typing import Any
import pandas as pd
from loguru import logger

from api.stocknow_client import StockNowClient
from data.parsers import (
    parse_instruments,
    parse_daily_history,
    parse_fundamentals,
    parse_events,
    parse_block_trades,
    parse_news,
)


class DataOrchestrator:
    """Top-level data collector. Use as `await orch.collect_all()`."""

    def __init__(self, cfg):
        self.cfg = cfg

    async def collect_all(self) -> dict[str, Any]:
        """Returns dict with keys: stocks, fundamentals, history, events,
        blocks, news, trades, sectors."""
        async with StockNowClient(self.cfg) as client:
            # 1. Live snapshot + sector lookup + fundamentals + market totals
            sectors_t = client.get_sectors()
            instr_t = client.get_instruments()
            fund_t = client.get_fundamentals()
            events_t = client.get_news_events()
            blocks_t = client.get_block_transactions()
            trades_t = client.get_trades()
            news_t = client.get_news()

            sectors, instruments, fundamentals, events, blocks, trades, news = await asyncio.gather(
                sectors_t, instr_t, fund_t, events_t, blocks_t, trades_t, news_t,
                return_exceptions=True,
            )
            for name, val in [("sectors", sectors), ("instruments", instruments),
                              ("fundamentals", fundamentals)]:
                if isinstance(val, Exception):
                    raise RuntimeError(f"Failed to fetch {name}: {val}")

            stocks = parse_instruments(instruments, sectors)
            funds = parse_fundamentals(fundamentals if not isinstance(fundamentals, Exception) else {})
            events_df = parse_events(events if not isinstance(events, Exception) else [])
            blocks_df = parse_block_trades(blocks if not isinstance(blocks, Exception) else [])
            news_df = parse_news(news if not isinstance(news, Exception) else {})
            trades_dict = trades if not isinstance(trades, Exception) else {}

            logger.info(f"Snapshot: {len(stocks)} instruments, "
                        f"fundamentals for {len(funds)} tickers, "
                        f"{len(events_df)} corporate events, "
                        f"{len(blocks_df)} block trades")

            # 2. Filter to tradeable universe
            universe = self._filter_universe(stocks)
            logger.info(f"Tradeable universe: {len(universe)} tickers (after filters)")

            # 3. Bulk fetch daily history for the filtered universe + indices
            include = list(self.cfg.universe.include_indices)
            tickers_for_history = list(set(universe["ticker"].tolist() + include))
            logger.info(f"Fetching daily history for {len(tickers_for_history)} tickers …")
            history_raw = await client.fetch_history_bulk(tickers_for_history)

            history = {t: parse_daily_history(raw) for t, raw in history_raw.items()}
            history = {t: df for t, df in history.items()
                       if not df.empty and len(df) >= self.cfg.universe.min_history_bars}
            logger.info(f"History parsed for {len(history)} tickers (>= "
                        f"{self.cfg.universe.min_history_bars} bars)")

            return {
                "stocks_all": stocks,
                "stocks": universe.merge(funds, on="ticker", how="left"),
                "fundamentals": funds,
                "history": history,
                "events": events_df,
                "blocks": blocks_df,
                "news": news_df,
                "trades": trades_dict,
                "sectors": sectors,
            }

    def _filter_universe(self, stocks: pd.DataFrame) -> pd.DataFrame:
        u = self.cfg.universe
        df = stocks.copy()
        if u.exclude_categories:
            df = df[~df["category"].isin(u.exclude_categories)]
        if u.exclude_sme:
            df = df[~df["is_sme"]]
        if u.exclude_sectors:
            df = df[~df["sector_id"].isin(u.exclude_sectors)]
        if u.min_avg_daily_value_lacs:
            min_cr = u.min_avg_daily_value_lacs / 100.0  # 1 Cr = 100 Lac
            df = df[df["turnover_cr"].fillna(0) >= min_cr]
        # Drop the index pseudo-tickers from the tradable universe
        df = df[~df["ticker"].isin(["DSEX", "DS30", "DSES", "DSE30"])]
        return df.reset_index(drop=True)

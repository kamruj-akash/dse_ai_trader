"""Lightweight walk-forward backtest of the recommendation logic.

Strategy: each "rebalance day" we look back at the prior N bars, score each
ticker using technical+ML features, take the top-K by confidence, hold for
H days, then repeat. Compare to DSEX buy & hold.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from loguru import logger


class Backtester:
    def __init__(self, cfg, history: dict[str, pd.DataFrame]):
        self.cfg = cfg
        self.history = history

    def run(self, rebalance_every: int = 5, hold_days: int = 5,
            top_k: int = 10, lookback: int = 60) -> dict:
        # Build aligned closes panel
        closes = pd.DataFrame({t: df["close"] for t, df in self.history.items()
                              if df is not None and not df.empty})
        closes = closes.sort_index()
        if closes.shape[0] < lookback + hold_days * 4:
            logger.warning("Not enough data for backtest.")
            return {"error": "insufficient data"}

        # Simple momentum-based scoring as proxy (lookback return + recent vol penalty)
        rets = closes.pct_change()
        equity = []
        port = pd.Series(1.0, index=closes.index)
        last_pick: list[str] = []
        bench = closes["DSEX"] / closes["DSEX"].iloc[lookback] if "DSEX" in closes.columns else None

        for i in range(lookback, len(closes), rebalance_every):
            window = closes.iloc[i - lookback: i]
            score = window.pct_change(20).iloc[-1] / window.pct_change().std().clip(lower=1e-4)
            score = score.dropna()
            picks = score.sort_values(ascending=False).head(top_k).index.tolist()
            # Equal-weight forward return over hold_days
            end_idx = min(i + hold_days, len(closes) - 1)
            window_rets = closes.iloc[i: end_idx + 1].pct_change().dropna(how="all")
            if window_rets.empty or not picks:
                continue
            picks_in = [p for p in picks if p in window_rets.columns]
            if not picks_in:
                continue
            daily = window_rets[picks_in].mean(axis=1)
            for d, r in daily.items():
                port.loc[d] = port.loc[d] * (1 + r)
            last_pick = picks_in

        port = port.ffill().fillna(1.0)
        cumret = port.iloc[-1] - 1
        n_years = len(closes) / 252
        cagr = (port.iloc[-1]) ** (1 / max(n_years, 1e-6)) - 1
        max_dd = (port / port.cummax() - 1).min()
        sharpe = (port.pct_change().mean() / max(port.pct_change().std(), 1e-9)) * (252 ** 0.5)

        result = {
            "cumulative_return": round(float(cumret), 4),
            "cagr": round(float(cagr), 4),
            "max_drawdown": round(float(max_dd), 4),
            "sharpe": round(float(sharpe), 3),
            "rebalances": int((len(closes) - lookback) / rebalance_every),
            "last_pick": last_pick,
        }
        if bench is not None:
            result["dsex_cumret"] = round(float(bench.iloc[-1] - 1), 4)
        return result

"""Composite AI scorer — combines fundamental, technical, momentum, ML,
LSTM and sentiment scores into a single confidence score, then maps to a
BUY / SELL / HOLD signal with a target price + stop loss.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from loguru import logger


class AIScorer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.w = cfg.scoring.composite_weights
        self.buy_th = cfg.scoring.buy_threshold
        self.sell_th = cfg.scoring.sell_threshold
        self.risk_pen = cfg.scoring.risk_penalty_factor
        self.tgt_mult = cfg.recommendations.target_price_atr_multiple
        self.sl_mult = cfg.recommendations.stop_loss_atr_multiple

    def merge_all(self, stocks: pd.DataFrame, fundamental: pd.DataFrame,
                  technical: pd.DataFrame, ml: pd.DataFrame,
                  lstm: pd.DataFrame, sentiment: pd.DataFrame,
                  risk: pd.DataFrame) -> pd.DataFrame:
        df = stocks.merge(fundamental.drop(columns=[c for c in stocks.columns if c != "ticker"],
                                           errors="ignore"),
                          on="ticker", how="left", suffixes=("", "_f"))
        if not technical.empty:
            df = df.merge(technical, on="ticker", how="left", suffixes=("", "_t"))
        if not ml.empty:
            df = df.merge(ml, on="ticker", how="left")
        if not lstm.empty:
            df = df.merge(lstm, on="ticker", how="left")
        if not sentiment.empty:
            df = df.merge(sentiment, on="ticker", how="left")
        if not risk.empty:
            df = df.merge(risk, on="ticker", how="left")
        return df

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        d = df.copy()
        # Fill missing scores with neutral 50
        for col in ["fundamental_score", "technical_score", "momentum_score",
                    "ml_score", "lstm_score", "sentiment_score", "risk_score"]:
            if col not in d.columns:
                d[col] = 50.0
            d[col] = d[col].fillna(50.0)

        w = self.w
        d["base_confidence"] = (
            d["fundamental_score"] * w.fundamental
            + d["technical_score"] * w.technical
            + d["momentum_score"] * w.momentum
            + d["ml_score"] * w.ml
            + d["lstm_score"] * w.lstm
            + d["sentiment_score"] * w.sentiment
        )
        # Apply risk penalty: confidence *= (1 - risk * factor / 100)
        risk_adj = 1.0 - (d["risk_score"] * self.risk_pen / 100.0)
        d["confidence"] = (d["base_confidence"] * risk_adj).clip(0, 100).round(2)

        # BUY / SELL / HOLD
        d["signal"] = "HOLD"
        d.loc[d["confidence"] >= self.buy_th, "signal"] = "BUY"
        d.loc[d["confidence"] <= self.sell_th, "signal"] = "SELL"

        # Target & stop loss based on ATR
        atr = d.get("atr", pd.Series(0, index=d.index)).fillna(0)
        price = d["close"].fillna(0)
        d["target_price"] = (price + self.tgt_mult * atr).round(2)
        d["stop_loss"] = (price - self.sl_mult * atr).round(2)
        d["upside_pct"] = ((d["target_price"] - price) / price.replace(0, np.nan) * 100).round(2)
        d["downside_pct"] = ((price - d["stop_loss"]) / price.replace(0, np.nan) * 100).round(2)
        # SELL signals invert target/stop expectations
        sell_mask = d["signal"] == "SELL"
        d.loc[sell_mask, "target_price"] = (price - self.tgt_mult * atr).round(2)[sell_mask]
        d.loc[sell_mask, "stop_loss"] = (price + self.sl_mult * atr).round(2)[sell_mask]

        return d.sort_values("confidence", ascending=False)

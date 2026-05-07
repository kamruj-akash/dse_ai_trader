"""Feature engineering for ML models.

For each ticker we build a feature matrix from its enriched daily history
(indicator columns already attached by TechnicalAnalyzer) plus the latest
fundamental snapshot.
"""
from __future__ import annotations
import pandas as pd
import numpy as np


# Columns from enriched history we use as features
PRICE_FEATS = [
    "close", "volume", "log_ret",
    "sma_10", "sma_20", "sma_50",
    "ema_9", "ema_21",
    "rsi", "macd", "macd_signal", "macd_hist",
    "bb_pct", "bb_width", "atr",
    "stoch_k", "stoch_d",
    "obv", "mfi",
    "vol_spike", "breakout",
]

# Distance / ratio features derived from raw indicators
def _price_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "sma_20" in d:
        d["dist_sma20"] = (d["close"] - d["sma_20"]) / d["sma_20"]
    if "sma_50" in d:
        d["dist_sma50"] = (d["close"] - d["sma_50"]) / d["sma_50"]
    if "atr" in d:
        d["atr_pct"] = d["atr"] / d["close"].replace(0, np.nan)
    # Lagged returns
    for lag in [1, 3, 5, 10, 21]:
        d[f"ret_{lag}d"] = d["close"].pct_change(lag)
    # Rolling vol & momentum
    d["vol_20"] = d["log_ret"].rolling(20).std()
    d["mom_10"] = d["close"].pct_change(10)
    d["mom_21"] = d["close"].pct_change(21)
    return d


def build_supervised(df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Build (X, y) for binary up/down classification at given horizon."""
    d = _price_features(df).copy()
    d["future_ret"] = d["close"].shift(-horizon) / d["close"] - 1
    d["target"] = (d["future_ret"] > 0).astype(int)
    feats = [c for c in PRICE_FEATS + [
        "dist_sma20", "dist_sma50", "atr_pct",
        "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_21d",
        "vol_20", "mom_10", "mom_21",
    ] if c in d.columns]
    d = d.dropna(subset=feats + ["target"])
    return d[feats], d["target"]


def latest_features(df: pd.DataFrame) -> pd.Series | None:
    """Return the feature row for the most recent bar (no target)."""
    d = _price_features(df).copy()
    feats = [c for c in PRICE_FEATS + [
        "dist_sma20", "dist_sma50", "atr_pct",
        "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_21d",
        "vol_20", "mom_10", "mom_21",
    ] if c in d.columns]
    d = d.dropna(subset=feats)
    if d.empty:
        return None
    return d[feats].iloc[-1]

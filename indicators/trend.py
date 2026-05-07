"""Trend-following indicators: SMA / EMA / cross signals."""
from __future__ import annotations
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def add_moving_averages(df: pd.DataFrame, sma_periods: list[int], ema_periods: list[int]) -> pd.DataFrame:
    out = df.copy()
    for p in sma_periods:
        out[f"sma_{p}"] = sma(df["close"], p)
    for p in ema_periods:
        out[f"ema_{p}"] = ema(df["close"], p)
    # Golden / death cross indicators (50 over 200)
    if "sma_50" in out and "sma_200" in out:
        out["above_50_200"] = (out["sma_50"] > out["sma_200"]).astype(int)
    return out


def trend_strength(df: pd.DataFrame, lookback: int = 50) -> float:
    """Linear-regression slope of log price (0-100 normalised score)."""
    if len(df) < lookback:
        return 50.0
    import numpy as np
    y = pd.to_numeric(df["close"].iloc[-lookback:], errors="coerce").dropna()
    if len(y) < 5:
        return 50.0
    x = np.arange(len(y))
    log_y = np.log(y.replace(0, float("nan")).dropna())
    if len(log_y) < 5:
        return 50.0
    x = x[: len(log_y)]
    slope, _ = np.polyfit(x, log_y.values, 1)
    # Convert daily log-slope to ~annualised return %, then normalise
    annual_pct = (pow(2.71828, slope * 252) - 1) * 100
    score = 50 + annual_pct  # 0% → 50, +50% → 100, -50% → 0
    return max(0.0, min(100.0, score))

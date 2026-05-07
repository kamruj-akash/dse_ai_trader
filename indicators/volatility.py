"""Volatility indicators: Bollinger Bands, ATR, daily-return stdev."""
from __future__ import annotations
import pandas as pd
import numpy as np


def bollinger(series: pd.Series, period: int = 20, num_std: float = 2.0):
    mid = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    pct_b = (series - lower) / (upper - lower).replace(0, np.nan)
    bw = (upper - lower) / mid.replace(0, np.nan)
    return mid, upper, lower, pct_b, bw


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    return true_range(high, low, close).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def realised_vol(close: pd.Series, lookback: int = 30) -> float:
    rets = np.log(close / close.shift(1))
    return float(rets.tail(lookback).std() or 0.0)

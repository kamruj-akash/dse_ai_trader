"""Support / resistance and breakout detection."""
from __future__ import annotations
import pandas as pd
import numpy as np


def donchian_channel(df: pd.DataFrame, lookback: int = 55):
    upper = df["high"].rolling(window=lookback).max()
    lower = df["low"].rolling(window=lookback).min()
    mid = (upper + lower) / 2
    return upper, lower, mid


def breakout_signal(df: pd.DataFrame, lookback: int = 55) -> pd.Series:
    """+1 = upside breakout, -1 = downside, 0 = inside channel."""
    upper, lower, _ = donchian_channel(df, lookback)
    sig = pd.Series(0, index=df.index)
    sig[df["close"] > upper.shift(1)] = 1
    sig[df["close"] < lower.shift(1)] = -1
    return sig


def pivot_levels(df: pd.DataFrame) -> dict:
    """Floor-trader pivot levels off the last bar."""
    if len(df) < 1:
        return {}
    h, l, c = df["high"].iloc[-1], df["low"].iloc[-1], df["close"].iloc[-1]
    p = (h + l + c) / 3
    return {
        "pivot": float(p),
        "r1": float(2 * p - l),
        "s1": float(2 * p - h),
        "r2": float(p + (h - l)),
        "s2": float(p - (h - l)),
        "r3": float(h + 2 * (p - l)),
        "s3": float(l - 2 * (h - p)),
    }


def nearest_swing_levels(df: pd.DataFrame, window: int = 5, n: int = 3) -> dict:
    """Find recent swing-high resistance and swing-low support."""
    highs, lows = [], []
    h, l = df["high"].values, df["low"].values
    for i in range(window, len(df) - window):
        if h[i] == max(h[i - window: i + window + 1]):
            highs.append(h[i])
        if l[i] == min(l[i - window: i + window + 1]):
            lows.append(l[i])
    return {
        "resistance_levels": sorted(set(highs[-n:]), reverse=True) if highs else [],
        "support_levels": sorted(set(lows[-n:])) if lows else [],
    }

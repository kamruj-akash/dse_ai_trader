"""Momentum indicators: RSI, MACD, Stochastic, ROC."""
from __future__ import annotations
import pandas as pd
import numpy as np


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    # Wilder's smoothing via EMA(alpha=1/period)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig
    return line, sig, hist


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k: int = 14, d: int = 3):
    lowest = low.rolling(window=k).min()
    highest = high.rolling(window=k).max()
    k_line = ((close - lowest) / (highest - lowest).replace(0, np.nan)) * 100
    d_line = k_line.rolling(window=d).mean()
    return k_line.fillna(50), d_line.fillna(50)


def roc(series: pd.Series, period: int = 10) -> pd.Series:
    """Rate of Change."""
    return ((series - series.shift(period)) / series.shift(period).replace(0, np.nan)) * 100

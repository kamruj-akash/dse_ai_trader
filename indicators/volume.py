"""Volume indicators: OBV, volume spike, money flow."""
from __future__ import annotations
import pandas as pd
import numpy as np


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0))
    return (direction * volume).cumsum()


def volume_spike(volume: pd.Series, lookback: int = 20, multiplier: float = 2.0) -> pd.Series:
    """Returns 1 where today's volume > multiplier × rolling-mean."""
    avg = volume.rolling(window=lookback).mean()
    return (volume > multiplier * avg).astype(int)


def vwap(df: pd.DataFrame, period: int = 20) -> pd.Series:
    typical = (df["high"] + df["low"] + df["close"]) / 3
    pv = typical * df["volume"]
    return pv.rolling(window=period).sum() / df["volume"].rolling(window=period).sum().replace(0, np.nan)


def money_flow_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    typical = (df["high"] + df["low"] + df["close"]) / 3
    mf = typical * df["volume"]
    pos = mf.where(typical > typical.shift(1), 0)
    neg = mf.where(typical < typical.shift(1), 0)
    pos_sum = pos.rolling(window=period).sum()
    neg_sum = neg.rolling(window=period).sum().replace(0, np.nan)
    mfr = pos_sum / neg_sum
    return (100 - (100 / (1 + mfr))).fillna(50)

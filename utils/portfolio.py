"""Mini portfolio optimiser — equal-risk and equal-weight allocations
for the BUY recommendations.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def equal_weight(buys: pd.DataFrame, capital: float = 100000) -> pd.DataFrame:
    if buys.empty:
        return pd.DataFrame()
    n = len(buys)
    alloc = capital / n
    out = buys[["ticker", "name", "close", "confidence"]].copy()
    out["allocation_bdt"] = alloc
    out["shares"] = (alloc / out["close"].replace(0, np.nan)).fillna(0).astype(int)
    out["actual_value"] = out["shares"] * out["close"]
    out["weight_pct"] = (out["actual_value"] / out["actual_value"].sum() * 100).round(2)
    return out


def confidence_weighted(buys: pd.DataFrame, capital: float = 100000) -> pd.DataFrame:
    if buys.empty:
        return pd.DataFrame()
    w = buys["confidence"].clip(lower=1)
    weights = w / w.sum()
    out = buys[["ticker", "name", "close", "confidence"]].copy()
    out["allocation_bdt"] = (weights.values * capital).round(0)
    out["shares"] = (out["allocation_bdt"] / out["close"].replace(0, np.nan)).fillna(0).astype(int)
    out["actual_value"] = out["shares"] * out["close"]
    out["weight_pct"] = (out["actual_value"] / out["actual_value"].sum() * 100).round(2)
    return out


def inverse_vol_weighted(buys: pd.DataFrame,
                         history: dict[str, pd.DataFrame],
                         capital: float = 100000) -> pd.DataFrame:
    if buys.empty:
        return pd.DataFrame()
    vols = []
    for t in buys["ticker"]:
        df = history.get(t)
        if df is None or len(df) < 30:
            vols.append(0.05)
        else:
            vols.append(df["close"].pct_change().tail(30).std() or 0.05)
    inv = 1 / np.array(vols)
    weights = inv / inv.sum()
    out = buys[["ticker", "name", "close", "confidence"]].copy()
    out["volatility_30d"] = vols
    out["allocation_bdt"] = (weights * capital).round(0)
    out["shares"] = (out["allocation_bdt"] / out["close"].replace(0, np.nan)).fillna(0).astype(int)
    out["actual_value"] = out["shares"] * out["close"]
    out["weight_pct"] = (out["actual_value"] / out["actual_value"].sum() * 100).round(2)
    return out

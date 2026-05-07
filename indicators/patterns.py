"""Lightweight candlestick pattern detection (no TA-Lib dep)."""
from __future__ import annotations
import pandas as pd


def _body(o, c):
    return abs(c - o)


def _range(h, l):
    return max(h - l, 1e-9)


def detect_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Append boolean columns for common candlestick patterns to the bar df."""
    if df.empty:
        return df
    out = df.copy()
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    body = (c - o).abs()
    rng = (h - l).clip(lower=1e-9)
    upper_wick = h - out[["open", "close"]].max(axis=1)
    lower_wick = out[["open", "close"]].min(axis=1) - l

    # Doji: body < 10% of range
    out["doji"] = (body / rng < 0.1).astype(int)
    # Hammer: small body near top, long lower wick
    out["hammer"] = ((lower_wick > 2 * body) & (upper_wick < body) & (c >= o)).astype(int)
    # Shooting star
    out["shooting_star"] = ((upper_wick > 2 * body) & (lower_wick < body) & (c < o)).astype(int)
    # Bullish engulfing
    prev_o, prev_c = o.shift(1), c.shift(1)
    out["bull_engulf"] = ((prev_c < prev_o) & (c > o) & (c >= prev_o) & (o <= prev_c)).astype(int)
    out["bear_engulf"] = ((prev_c > prev_o) & (c < o) & (o >= prev_c) & (c <= prev_o)).astype(int)
    # Marubozu: tiny wicks
    out["marubozu"] = ((upper_wick < 0.05 * rng) & (lower_wick < 0.05 * rng) &
                      (body / rng > 0.8)).astype(int)
    return out


def latest_patterns(df: pd.DataFrame, k: int = 3) -> list[str]:
    """Return list of pattern names that fired in the last k bars."""
    if df.empty:
        return []
    cols = ["doji", "hammer", "shooting_star", "bull_engulf", "bear_engulf", "marubozu"]
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return []
    recent = df[cols].tail(k)
    found = [c for c in cols if recent[c].any()]
    return found

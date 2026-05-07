"""Small utility helpers used across the system."""
from __future__ import annotations
from datetime import datetime
from typing import Any
import math
import numpy as np
import pandas as pd


def safe_float(x: Any, default: float = float("nan")) -> float:
    """Best-effort float conversion."""
    if x is None or x == "":
        return default
    try:
        return float(str(x).strip())
    except (ValueError, TypeError):
        return default


def safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(float(x))
    except (ValueError, TypeError):
        return default


def parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except (ValueError, AttributeError):
            continue
    return None


def pct(numer: float, denom: float, default: float = float("nan")) -> float:
    """Safe percentage / division."""
    if denom is None or denom == 0 or (isinstance(denom, float) and math.isnan(denom)):
        return default
    return numer / denom


def winsorize(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    """Cap extreme values to reduce outlier impact."""
    if s.empty:
        return s
    q_lo, q_hi = s.quantile(lo), s.quantile(hi)
    return s.clip(lower=q_lo, upper=q_hi)


def normalize(s: pd.Series, invert: bool = False) -> pd.Series:
    """Min-max normalise a Series to [0, 100]. Invert flips so low→high score."""
    if s.empty:
        return s
    s = pd.to_numeric(s, errors="coerce")
    valid = s.dropna()
    if valid.empty or valid.max() == valid.min():
        return pd.Series(50.0, index=s.index)
    norm = (s - valid.min()) / (valid.max() - valid.min()) * 100
    if invert:
        norm = 100 - norm
    return norm.fillna(50.0)


def rank_score(s: pd.Series, ascending: bool = False) -> pd.Series:
    """Convert to percentile rank (0-100). Higher is better by default."""
    if s.empty:
        return s
    s = pd.to_numeric(s, errors="coerce")
    return s.rank(method="average", ascending=ascending, pct=True).fillna(0.5) * 100


def annualise_eps(quarterly: list[float]) -> float:
    """Annualise from available quarter EPS values."""
    vals = [v for v in quarterly if v is not None and not math.isnan(v)]
    if not vals:
        return float("nan")
    if len(vals) >= 4:
        return float(sum(vals[-4:]))
    return float(sum(vals) * (4.0 / len(vals)))


def fmt_money(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if abs(v) >= 1_000_000_000:
        return f"৳{v/1_000_000_000:.2f}B"
    if abs(v) >= 10_000_000:
        return f"৳{v/10_000_000:.2f}Cr"
    if abs(v) >= 100_000:
        return f"৳{v/100_000:.2f}L"
    if abs(v) >= 1_000:
        return f"৳{v/1_000:.1f}K"
    return f"৳{v:.2f}"

"""Fundamental analysis & scoring engine.

Produces one score (0-100) per ticker plus per-pillar sub-scores:
    pe_score, eps_growth_score, nav_score, dividend_score,
    quarterly_trend_score, profitability_score, capital_quality_score,
    ownership_score, fundamental_score
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from loguru import logger

from utils.helpers import normalize, rank_score, pct


class FundamentalAnalyzer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.w = cfg.fundamental.weights
        self.pe_thresh = cfg.fundamental.pe_thresholds

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Returns a DataFrame keyed by ticker with all derived metrics
        and a final fundamental_score in [0, 100]."""
        if df.empty:
            return df
        d = df.copy()

        # ---- Derived ratios ---------------------------------------------------
        # P/E based on TTM EPS where available, else annual
        d["pe"] = d.apply(lambda r: pct(r["close"], r.get("eps_used")), axis=1)
        # P/B (price-to-book)
        d["pb"] = d.apply(lambda r: pct(r["close"], r.get("nav")), axis=1)

        # Dividend in BD = % of face value. yield = (cd% / 100 * fv) / price
        d["dividend_yield_pct"] = d.apply(
            lambda r: pct(
                r.get("cash_dividend") or 0,
                r["close"] * 100 / max(r.get("face_value") or 10.0, 1e-9),
            ) * 100,
            axis=1,
        )
        # Total dividend (cash + stock) for consistency check
        d["total_dividend_pct"] = (
            d["cash_dividend"].fillna(0) + d["stock_dividend"].fillna(0)
        )

        # Market cap (in Cr BDT) ≈ close * total_shares / 1e7
        d["market_cap_cr"] = d["close"] * d["total_shares"].fillna(0) / 1e7

        # Quarterly EPS trend (already computed in parser as eps_q_trend_pct)
        # Reserve / paid-up capital ratio (capital quality proxy)
        d["reserve_to_capital"] = d["reserve_cr"] / d["paid_up_capital_cr"].replace(0, np.nan)
        # Loan / equity proxy
        d["loan_to_capital"] = (
            (d["short_term_loan_cr"].fillna(0) + d["long_term_loan_cr"].fillna(0))
            / d["paid_up_capital_cr"].replace(0, np.nan)
        )
        # ROE proxy: EPS / NAV (approximation since we don't have full income stmt)
        d["roe_proxy"] = d["eps_used"] / d["nav"].replace(0, np.nan)

        # ---- Pillar scores ----------------------------------------------------
        d["pe_score"] = self._score_pe(d["pe"])
        d["eps_growth_score"] = self._score_eps_growth(d)
        d["nav_score"] = self._score_nav(d["pb"])
        d["dividend_score"] = self._score_dividend(d)
        d["quarterly_trend_score"] = self._score_quarterly_trend(d["eps_q_trend_pct"])
        d["profitability_score"] = self._score_profitability(d["roe_proxy"])
        d["capital_quality_score"] = self._score_capital_quality(d)
        d["ownership_score"] = self._score_ownership(d)

        # ---- Composite -------------------------------------------------------
        w = self.w
        d["fundamental_score"] = (
            d["pe_score"] * w.pe
            + d["eps_growth_score"] * w.eps_growth
            + d["nav_score"] * w.nav_discount
            + d["dividend_score"] * w.dividend
            + d["quarterly_trend_score"] * w.quarterly_trend
            + d["profitability_score"] * w.profitability
            + d["capital_quality_score"] * w.capital_quality
            + d["ownership_score"] * w.ownership
        ).round(2)
        return d

    # ------------------------------------------------ pillar implementations

    def _score_pe(self, pe: pd.Series) -> pd.Series:
        t = self.pe_thresh
        out = pd.Series(50.0, index=pe.index)
        # Negative or zero EPS → 20
        out[pe.isna() | (pe <= 0)] = 20
        out[(pe > 0) & (pe <= t.excellent)] = 95
        out[(pe > t.excellent) & (pe <= t.good)] = 80
        out[(pe > t.good) & (pe <= t.fair)] = 60
        out[(pe > t.fair) & (pe <= t.poor)] = 40
        out[pe > t.poor] = 20
        return out

    def _score_eps_growth(self, df: pd.DataFrame) -> pd.Series:
        # Use quarterly trend as proxy (no historical full-year data here)
        t = df.get("eps_q_trend_pct")
        if t is None or t.empty:
            return pd.Series(50.0, index=df.index)
        out = pd.Series(50.0, index=df.index)
        out[t.isna()] = 50
        out[t >= 50] = 95
        out[(t >= 25) & (t < 50)] = 85
        out[(t >= 10) & (t < 25)] = 70
        out[(t >= 0) & (t < 10)] = 55
        out[(t >= -10) & (t < 0)] = 40
        out[(t >= -25) & (t < -10)] = 25
        out[t < -25] = 10
        return out

    def _score_nav(self, pb: pd.Series) -> pd.Series:
        out = pd.Series(50.0, index=pb.index)
        out[pb.isna() | (pb <= 0)] = 30
        out[pb < 0.7] = 95
        out[(pb >= 0.7) & (pb < 1.0)] = 85
        out[(pb >= 1.0) & (pb < 1.5)] = 70
        out[(pb >= 1.5) & (pb < 2.5)] = 55
        out[(pb >= 2.5) & (pb < 4.0)] = 35
        out[pb >= 4.0] = 20
        return out

    def _score_dividend(self, df: pd.DataFrame) -> pd.Series:
        target = self.cfg.fundamental.dividend_yield_target * 100  # %
        y = df["dividend_yield_pct"].fillna(0)
        # Linear up to target, capped at 100
        score = (y / target).clip(0, 1.5) * 70  # 0–105
        # Bonus for any cash dividend at all
        score = score + (df["cash_dividend"].fillna(0) > 0).astype(int) * 10
        return score.clip(0, 100)

    def _score_quarterly_trend(self, t: pd.Series) -> pd.Series:
        if t.empty:
            return pd.Series(50.0, index=t.index)
        return self._score_eps_growth(pd.DataFrame({"eps_q_trend_pct": t}))

    def _score_profitability(self, roe: pd.Series) -> pd.Series:
        # ROE is a fraction (e.g., 0.15 = 15%)
        out = pd.Series(50.0, index=roe.index)
        out[roe.isna() | (roe <= 0)] = 20
        out[roe >= 0.30] = 100
        out[(roe >= 0.20) & (roe < 0.30)] = 90
        out[(roe >= 0.15) & (roe < 0.20)] = 80
        out[(roe >= 0.10) & (roe < 0.15)] = 70
        out[(roe >= 0.05) & (roe < 0.10)] = 55
        out[(roe > 0) & (roe < 0.05)] = 40
        return out

    def _score_capital_quality(self, df: pd.DataFrame) -> pd.Series:
        rs = df["reserve_to_capital"].fillna(0)
        loan = df["loan_to_capital"].fillna(0)
        # Higher reserves vs paid-up capital is good; high loans relative to capital is risky
        rs_score = rank_score(rs)
        loan_score = rank_score(loan, ascending=True)  # invert: more loan → lower score
        return ((rs_score + loan_score) / 2).clip(0, 100)

    def _score_ownership(self, df: pd.DataFrame) -> pd.Series:
        # Reward higher institute + foreign ownership; penalise very high public free float
        inst = df["ownership_institute"].fillna(0)
        fgn = df["ownership_foreign"].fillna(0)
        director = df["ownership_director"].fillna(0)
        # Quality investors: institute + foreign
        smart = inst + fgn
        out = pd.Series(50.0, index=df.index)
        out[smart >= 30] = 90
        out[(smart >= 20) & (smart < 30)] = 80
        out[(smart >= 10) & (smart < 20)] = 65
        out[(smart >= 5) & (smart < 10)] = 55
        out[smart < 5] = 40
        # Penalty for excessive insider control (>75%)
        out[director > 75] -= 10
        return out.clip(0, 100)

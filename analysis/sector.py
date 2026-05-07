"""Sector-relative analysis: peer comparison, sector momentum, rotation."""
from __future__ import annotations
import pandas as pd


class SectorAnalyzer:
    def analyze(self, fund_df: pd.DataFrame, tech_df: pd.DataFrame) -> pd.DataFrame:
        """Compute sector-level aggregates and a sector_momentum score."""
        if fund_df.empty:
            return pd.DataFrame()
        df = fund_df.merge(tech_df[["ticker", "technical_score", "trend_score"]],
                           on="ticker", how="left")
        agg = df.groupby("sector", dropna=True).agg(
            sector_count=("ticker", "count"),
            sector_avg_pe=("pe", "median"),
            sector_avg_pb=("pb", "median"),
            sector_avg_yield=("dividend_yield_pct", "median"),
            sector_avg_fund_score=("fundamental_score", "mean"),
            sector_avg_tech_score=("technical_score", "mean"),
            sector_avg_trend_score=("trend_score", "mean"),
            sector_avg_30d_return=("ret_30d", "mean"),
        ).round(2).reset_index()
        # Sector momentum = blend of trend & 30d return
        agg["sector_momentum"] = (
            agg["sector_avg_trend_score"].fillna(50) * 0.6 +
            (agg["sector_avg_30d_return"].fillna(0).clip(-30, 30) + 30) * 0.4 / 60 * 100
        ).round(2)
        return agg

    def attach_sector_relative(self, full_df: pd.DataFrame, sector_df: pd.DataFrame) -> pd.DataFrame:
        """Add `pe_vs_sector`, `tech_vs_sector` to each row."""
        if sector_df.empty:
            return full_df
        s = sector_df.set_index("sector")[["sector_avg_pe", "sector_avg_tech_score",
                                            "sector_momentum"]]
        out = full_df.merge(s, on="sector", how="left")
        out["pe_vs_sector"] = out["pe"] / out["sector_avg_pe"].replace(0, float("nan"))
        out["tech_vs_sector"] = out["technical_score"] - out["sector_avg_tech_score"]
        return out

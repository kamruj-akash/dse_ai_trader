"""Risk analysis: volatility, liquidity, manipulation patterns."""
from __future__ import annotations
import pandas as pd
import numpy as np
from loguru import logger


class RiskAnalyzer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.r = cfg.risk

    def analyze(self, stocks: pd.DataFrame, technical: pd.DataFrame,
                history: dict[str, pd.DataFrame]) -> pd.DataFrame:
        rows = []
        tech_lookup = technical.set_index("ticker").to_dict("index") if not technical.empty else {}
        for _, s in stocks.iterrows():
            t = s["ticker"]
            df = history.get(t)
            if df is None or df.empty or len(df) < 20:
                continue
            tech = tech_lookup.get(t, {})
            rows.append(self._risk_one(s, tech, df))
        return pd.DataFrame(rows)

    def _risk_one(self, snap: pd.Series, tech: dict, df: pd.DataFrame) -> dict:
        rv = float(tech.get("realised_vol_30d") or 0.0)
        atr_pct = float(tech.get("atr") or 0) / max(float(tech.get("last_close") or 1), 1)

        # Volatility risk score (higher vol → higher risk)
        vol_risk = min(100.0, (rv / max(self.r.max_acceptable_volatility, 1e-9)) * 50)

        # Liquidity risk
        avg_value_cr = df["close"].tail(20).mean() * df["volume"].tail(20).mean() / 1e7
        liq_risk = 80.0 if avg_value_cr < (self.r.min_liquidity_value_lacs / 100.0) else \
                  (50.0 if avg_value_cr < 1.0 else 20.0)

        # Manipulation flag — extreme z-score in last 5 day returns
        rets = np.log(df["close"] / df["close"].shift(1))
        last5 = rets.tail(5)
        zmax = float((last5 - rets.mean()).abs().max() / max(rets.std() or 1e-9, 1e-9))
        manip_risk = 70.0 if zmax > self.r.manipulation_zscore_threshold else 30.0

        # Floor / Z category penalty
        category_risk = 0
        if str(snap.get("category") or "").upper() == "Z":
            category_risk = 80
        elif str(snap.get("category") or "").upper() == "B":
            category_risk = 35
        elif snap.get("floor_price") and snap.get("floor_price") > 0:
            category_risk = 50

        # Composite risk (0-100, higher = riskier)
        risk_score = round(0.40 * vol_risk + 0.25 * liq_risk + 0.20 * manip_risk +
                           0.15 * category_risk, 2)

        risk_level = "LOW"
        if risk_score >= 70:
            risk_level = "HIGH"
        elif risk_score >= 45:
            risk_level = "MEDIUM"

        return {
            "ticker": snap["ticker"],
            "realised_vol_30d": round(rv, 4),
            "atr_pct": round(atr_pct * 100, 2),
            "avg_daily_value_cr": round(float(avg_value_cr), 2),
            "manipulation_zscore": round(zmax, 2),
            "vol_risk": round(vol_risk, 2),
            "liquidity_risk": round(liq_risk, 2),
            "manipulation_risk": round(manip_risk, 2),
            "category_risk": category_risk,
            "risk_score": risk_score,
            "risk_level": risk_level,
        }

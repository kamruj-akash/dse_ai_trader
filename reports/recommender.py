"""Recommendation engine — picks Top BUY / Top SELL / HOLD watchlist with
human-readable reasoning attached to each pick.
"""
from __future__ import annotations
import pandas as pd
from utils.helpers import fmt_money


class Recommender:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n_buy = cfg.recommendations.top_buys
        self.n_sell = cfg.recommendations.top_sells

    def generate(self, scored: pd.DataFrame) -> dict[str, pd.DataFrame]:
        if scored.empty:
            return {"buys": pd.DataFrame(), "sells": pd.DataFrame(), "holds": pd.DataFrame()}
        scored = scored.copy()
        scored["reasoning"] = scored.apply(self._reasoning, axis=1)

        cols_keep = [
            "ticker", "name", "sector", "category", "close", "ycp", "change_pct",
            "target_price", "stop_loss", "upside_pct", "downside_pct",
            "confidence", "signal",
            "fundamental_score", "technical_score", "ml_score", "lstm_score",
            "sentiment_score", "risk_score", "risk_level",
            "pe", "pb", "dividend_yield_pct", "rsi", "macd_hist", "atr",
            "ret_30d", "ret_90d", "ret_365d",
            "ml_prob_up", "lstm_pred_pct",
            "patterns", "breakout_flag", "vol_spike_flag",
            "ownership_institute", "ownership_foreign",
            "support_levels", "resistance_levels",
            "reasoning",
        ]
        cols_keep = [c for c in cols_keep if c in scored.columns]
        s = scored[cols_keep]

        buys = s[s["signal"] == "BUY"].head(self.n_buy).reset_index(drop=True)
        sells = s[s["signal"] == "SELL"].sort_values("confidence").head(self.n_sell).reset_index(drop=True)
        holds = s[s["signal"] == "HOLD"].head(20).reset_index(drop=True)

        return {"buys": buys, "sells": sells, "holds": holds, "all": s}

    @staticmethod
    def _reasoning(r: pd.Series) -> str:
        bits: list[str] = []
        sig = r.get("signal") or "HOLD"

        def _safe_float(v):
            try:
                f = float(v)
                if pd.isna(f):
                    return None
                return f
            except (TypeError, ValueError):
                return None

        def _safe_str(v):
            if v is None:
                return ""
            try:
                if pd.isna(v):
                    return ""
            except (TypeError, ValueError):
                pass
            return str(v).strip()

        pe = _safe_float(r.get("pe"))
        if pe is not None and pe > 0:
            bits.append(f"P/E {pe:.1f}")
        pb = _safe_float(r.get("pb"))
        if pb is not None and pb > 0:
            bits.append(f"P/B {pb:.1f}")
        dy = _safe_float(r.get("dividend_yield_pct"))
        if dy is not None and dy > 0:
            bits.append(f"yield {dy:.1f}%")
        rsi = _safe_float(r.get("rsi"))
        if rsi is not None:
            bits.append(f"RSI {rsi:.0f}")
        bo = _safe_float(r.get("breakout_flag"))
        if bo == 1:
            bits.append("Donchian breakout↑")
        elif bo == -1:
            bits.append("Donchian breakdown↓")
        if _safe_float(r.get("vol_spike_flag")) == 1:
            bits.append("vol spike")
        mlp = _safe_float(r.get("ml_prob_up"))
        if mlp is not None and mlp != 0.5:
            bits.append(f"ML up-prob {mlp*100:.0f}%")
        lpp = _safe_float(r.get("lstm_pred_pct"))
        if lpp is not None:
            bits.append(f"LSTM {lpp:+.1f}%")
        rl = _safe_str(r.get("risk_level"))
        if rl:
            bits.append(f"risk {rl}")
        pat = _safe_str(r.get("patterns"))
        if pat:
            bits.append(pat)
        ss = _safe_float(r.get("sentiment_score"))
        if ss is not None:
            if ss >= 70:
                bits.append("positive title")
            elif ss <= 35:
                bits.append("negative title")
        emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(sig, "⚪")
        return f"{emoji} {sig} | " + " · ".join(bits) if bits else f"{emoji} {sig}"

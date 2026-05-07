"""Technical analysis engine — runs all indicators on each ticker's daily
history and produces a per-ticker technical_score plus signal context.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from loguru import logger

from indicators.trend import add_moving_averages, trend_strength
from indicators.momentum import rsi, macd, stochastic
from indicators.volatility import bollinger, atr, realised_vol
from indicators.volume import obv, volume_spike, money_flow_index
from indicators.support_resistance import breakout_signal, pivot_levels, nearest_swing_levels
from indicators.patterns import detect_patterns, latest_patterns


class TechnicalAnalyzer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ind = cfg.indicators
        self.w = cfg.technical.weights

    def analyze(self, history: dict[str, pd.DataFrame]) -> pd.DataFrame:
        rows = []
        for ticker, df in history.items():
            if df is None or df.empty or len(df) < 30:
                continue
            try:
                rows.append(self._analyze_one(ticker, df))
            except Exception as e:
                logger.debug(f"technical fail {ticker}: {e}")
        return pd.DataFrame(rows)

    def enriched_history(self, history: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """Return history with all indicator columns appended (used for ML & charts)."""
        out = {}
        for ticker, df in history.items():
            if df is None or df.empty or len(df) < 30:
                continue
            try:
                out[ticker] = self._enrich(df)
            except Exception as e:
                logger.debug(f"enrich fail {ticker}: {e}")
        return out

    # ------------------------------------------------------------------

    def _enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        i = self.ind
        d = add_moving_averages(df, list(i.sma_periods), list(i.ema_periods))
        d["rsi"] = rsi(d["close"], i.rsi_period)
        macd_line, macd_sig, macd_hist = macd(d["close"], i.macd.fast, i.macd.slow, i.macd.signal)
        d["macd"] = macd_line
        d["macd_signal"] = macd_sig
        d["macd_hist"] = macd_hist
        mid, up, lo, pctb, bw = bollinger(d["close"], i.bollinger.period, i.bollinger.num_std)
        d["bb_mid"] = mid
        d["bb_upper"] = up
        d["bb_lower"] = lo
        d["bb_pct"] = pctb
        d["bb_width"] = bw
        d["atr"] = atr(d["high"], d["low"], d["close"], i.atr_period)
        k, dline = stochastic(d["high"], d["low"], d["close"], i.stoch.k, i.stoch.d)
        d["stoch_k"] = k
        d["stoch_d"] = dline
        d["obv"] = obv(d["close"], d["volume"])
        d["mfi"] = money_flow_index(d, 14)
        d["vol_spike"] = volume_spike(d["volume"], i.volume_spike_lookback, i.volume_spike_multiplier)
        d["breakout"] = breakout_signal(d, i.breakout_lookback)
        d = detect_patterns(d)
        d["log_ret"] = np.log(d["close"] / d["close"].shift(1))
        return d

    def _analyze_one(self, ticker: str, df: pd.DataFrame) -> dict:
        d = self._enrich(df)
        last = d.iloc[-1]
        prev = d.iloc[-2] if len(d) >= 2 else last

        # ----- pillar sub-scores ----------------------------------------
        trend_score = trend_strength(d, self.cfg.technical.trend_lookback)
        # Above which moving averages?
        above_ma = sum(int(last["close"] > last[f"sma_{p}"])
                       for p in self.ind.sma_periods if f"sma_{p}" in last and not pd.isna(last[f"sma_{p}"]))
        ma_alignment = (above_ma / max(len(self.ind.sma_periods), 1)) * 100

        rsi_v = float(last["rsi"]) if not pd.isna(last["rsi"]) else 50.0
        # RSI score: 50-65 = bullish neutral (great), 35-50 = bearish neutral, extremes = caution
        if 50 <= rsi_v <= 65:
            rsi_score = 90
        elif 65 < rsi_v <= 75:
            rsi_score = 70
        elif 35 <= rsi_v < 50:
            rsi_score = 55
        elif rsi_v > 75:
            rsi_score = 30      # overbought
        elif 25 <= rsi_v < 35:
            rsi_score = 35      # oversold (bounce candidate)
        elif rsi_v < 25:
            rsi_score = 50      # very oversold — could rebound
        else:
            rsi_score = 50

        macd_score = 50
        if not pd.isna(last["macd"]) and not pd.isna(last["macd_signal"]):
            if last["macd"] > last["macd_signal"]:
                macd_score = 80 if last["macd_hist"] > prev["macd_hist"] else 65
            else:
                macd_score = 35 if last["macd_hist"] < prev["macd_hist"] else 45

        bb_score = 50
        if not pd.isna(last["bb_pct"]):
            p = last["bb_pct"]
            if 0.4 <= p <= 0.7:
                bb_score = 80
            elif p < 0.2:
                bb_score = 70   # near lower band — bounce
            elif p > 0.9:
                bb_score = 35   # near upper band — exhaustion
            elif 0.2 <= p < 0.4:
                bb_score = 60
            else:
                bb_score = 50

        vol_score = 70 if last["vol_spike"] == 1 and last["close"] > prev["close"] else 50
        if not pd.isna(last["mfi"]):
            mfi_v = float(last["mfi"])
            if mfi_v > 70:
                vol_score -= 5
            elif 45 < mfi_v < 65:
                vol_score += 10

        breakout_score = 50
        if last["breakout"] == 1:
            breakout_score = 90
        elif last["breakout"] == -1:
            breakout_score = 20
        else:
            # Approaching breakout — close near upper Donchian
            if not pd.isna(last["bb_upper"]) and last["close"] >= 0.97 * last["bb_upper"]:
                breakout_score = 65

        momentum_score = (rsi_score + macd_score) / 2

        # ----- weighted technical score ---------------------------------
        w = self.w
        tech_score = (
            trend_score * w.trend
            + momentum_score * w.momentum
            + macd_score * w.macd
            + rsi_score * w.rsi
            + bb_score * w.bollinger
            + vol_score * w.volume
            + breakout_score * w.breakout
        )

        # ----- additional context for reporting -------------------------
        atr_v = float(last["atr"]) if not pd.isna(last["atr"]) else 0.0
        rv = realised_vol(d["close"], self.cfg.risk.vol_lookback)
        sr = nearest_swing_levels(d, window=5, n=3)
        pivots = pivot_levels(d)
        patterns = latest_patterns(d, k=3)

        return {
            "ticker": ticker,
            "technical_score": round(tech_score, 2),
            "trend_score": round(trend_score, 2),
            "momentum_score": round(momentum_score, 2),
            "rsi_score": round(rsi_score, 2),
            "macd_score": round(macd_score, 2),
            "bb_score": round(bb_score, 2),
            "vol_score": round(vol_score, 2),
            "breakout_score": round(breakout_score, 2),
            "ma_alignment_pct": round(ma_alignment, 2),
            "rsi": rsi_v,
            "macd_hist": float(last.get("macd_hist") or 0),
            "atr": atr_v,
            "realised_vol_30d": rv,
            "bb_pct": float(last["bb_pct"]) if not pd.isna(last["bb_pct"]) else 0.5,
            "breakout_flag": int(last["breakout"]),
            "vol_spike_flag": int(last["vol_spike"]),
            "patterns": ",".join(patterns) if patterns else "",
            "support_levels": sr.get("support_levels", []),
            "resistance_levels": sr.get("resistance_levels", []),
            "pivot": pivots.get("pivot"),
            "last_close": float(last["close"]),
        }

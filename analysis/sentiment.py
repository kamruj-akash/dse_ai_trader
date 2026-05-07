"""Lightweight news/event sentiment scoring (rule-based on keywords + analysis title).

For DSE the news feed is mostly Bangla. We use simple keyword polarity until
a proper Bangla model can be plugged in.
"""
from __future__ import annotations
import pandas as pd
from typing import Dict


# Keyword-based polarity dictionaries (Bangla + English)
POSITIVE = [
    "buy", "bullish", "breakout", "rally", "surge", "uptrend", "growth",
    "record", "profit", "dividend", "expansion", "strong",
    "ব্রেকআউট", "বুলিশ", "টার্ন", "মুভ", "চমক", "শক্তিশালী", "লাভ", "বৃদ্ধি",
    "বড় মুভ", "বাউন্স",
]
NEGATIVE = [
    "sell", "bearish", "decline", "downtrend", "loss", "fall", "drop",
    "crash", "weak", "warning", "concern", "default",
    "বিয়ারিশ", "পতন", "নিম্নমুখী", "ক্ষতি", "দুর্বল", "বিপদ", "সমস্যা",
    "ডেড", "ফাঁদ", "ক্র্যাশ",
]


class SentimentAnalyzer:
    def analyze(self, stocks: pd.DataFrame, events: pd.DataFrame,
                blocks: pd.DataFrame) -> pd.DataFrame:
        rows = []
        events_per_t = (
            events.groupby("ticker").size().to_dict() if not events.empty else {}
        )
        block_buys = (
            blocks.groupby("ticker")["value_cr"].sum().to_dict() if not blocks.empty else {}
        )
        for _, s in stocks.iterrows():
            t = s["ticker"]
            title = (s.get("analysis_title") or "").lower()
            pos = sum(1 for k in POSITIVE if k in title)
            neg = sum(1 for k in NEGATIVE if k in title)
            score = 50 + (pos - neg) * 10
            if events_per_t.get(t, 0) > 0:
                score += 5  # upcoming event = catalyst
            if block_buys.get(t, 0) > 5:
                score += 10  # smart-money block accumulation
            score = max(0, min(100, score))
            rows.append({
                "ticker": t,
                "sentiment_score": score,
                "has_upcoming_event": bool(events_per_t.get(t, 0)),
                "block_value_cr_today": float(block_buys.get(t, 0.0)),
                "title_keywords_pos": pos,
                "title_keywords_neg": neg,
            })
        return pd.DataFrame(rows)

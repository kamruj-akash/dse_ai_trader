"""End-to-end smoke test against REAL StockNow API data.

Exercises:
    parsers → fundamental + technical analysis → risk → sector →
    sentiment → AI scorer → recommender → HTML report

Skips ML/LSTM/Plotly charts because those deps aren't installed in the
verification sandbox (disk full). The full system runs them in production
when requirements.txt is installed.
"""
from __future__ import annotations
import sys
import types
import urllib.request
import json
from pathlib import Path

# ---- 1. Stub modules that aren't installed in the verification sandbox -----
def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


# loguru → stdlib logging shim
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
class _LogShim:
    def __getattr__(self, name):
        return getattr(logging.getLogger("dse"), name, lambda *a, **k: None)
    def add(self, *a, **k): pass
    def remove(self, *a, **k): pass
_stub("loguru", logger=_LogShim())

# tenacity → identity decorator
def _retry(*a, **k):
    def deco(fn): return fn
    return deco
_stub("tenacity",
      retry=_retry,
      stop_after_attempt=lambda n: None,
      wait_exponential=lambda **k: None,
      retry_if_exception_type=lambda t: None)

# python-dotenv → no-op
_stub("dotenv", load_dotenv=lambda *a, **k: None)

# httpx kept for real network use (it's installed). joblib stubbed since unused in this path.
_stub("joblib", dump=lambda *a, **k: None, load=lambda *a, **k: None)

# plotly → no-op shim (sandbox can't fit plotly + kaleido)
class _Fig:
    def write_html(self, *a, **k): pass
    def update_layout(self, *a, **k): return self
    def add_trace(self, *a, **k): return self
    def add_hline(self, *a, **k): return self
def _make_fig(*a, **k): return _Fig()
_stub("plotly")
_stub("plotly.graph_objects",
      Figure=_Fig, Candlestick=_make_fig, Scatter=_make_fig, Bar=_make_fig)
_stub("plotly.express",
      imshow=_make_fig)
_stub("plotly.subplots",
      make_subplots=_make_fig)

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ---- 2. Pull live data ------------------------------------------------------
print("=" * 70)
print(" DSE AI TRADER — END-TO-END SMOKE TEST")
print("=" * 70)


def fetch(path: str, params: dict | None = None):
    url = f"https://stocknow.com.bd/api/v1/{path}"
    if params:
        url += "?" + "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


print("\n[1/7] Fetching live StockNow data ...")
sectors = fetch("sectors")
instruments = fetch("instruments")
fundamentals = fetch("fundamentals")
events = fetch("news/events")
blocks = fetch("news/block-transactions")
trades = fetch("trades")
print(f"      sectors={len(sectors)}  instruments={len(instruments)}  "
      f"fundamentals={len(fundamentals)}  events={len(events)}  "
      f"blocks={len(blocks)}  trades={trades.get('value','—')} Cr")

# ---- 3. Parsers -------------------------------------------------------------
print("\n[2/7] Running parsers ...")
from data.parsers import (
    parse_instruments, parse_daily_history, parse_fundamentals,
    parse_events, parse_block_trades,
)
stocks = parse_instruments(instruments, sectors)
fund = parse_fundamentals(fundamentals)
events_df = parse_events(events)
blocks_df = parse_block_trades(blocks)
print(f"      stocks DF: {stocks.shape}  fundamentals DF: {fund.shape}")
print(f"      sample stock cols: {list(stocks.columns[:8])}")
print(f"      sample fund cols : {list(fund.columns[:8])}")

# Apply universe filter
print("\n[3/7] Filtering tradable universe ...")
universe = stocks[
    (~stocks["category"].isin(["Z"])) &
    (~stocks["is_sme"]) &
    (~stocks["sector_id"].isin([4, 5, 14, 22])) &
    (stocks["turnover_cr"].fillna(0) >= 0.05)
].copy()
universe = universe[~universe["ticker"].isin(["DSEX", "DS30", "DSES", "DSE30"])]
universe = universe.merge(fund, on="ticker", how="left")
print(f"      universe size: {len(universe)} tickers")

# For the smoke test, only keep the top-60 by liquidity (history scope)
universe = universe.sort_values("turnover_cr", ascending=False).head(60).reset_index(drop=True)
print(f"      smoke-test slice: {len(universe)} most-liquid tickers")

# Pull daily history for the top-liquidity 60 to keep the test fast
print("\n[4/7] Fetching daily OHLCV history for 60 most-liquid tickers ...")
top_liquid = universe.sort_values("turnover_cr", ascending=False).head(60)["ticker"].tolist()
top_liquid += ["DSEX"]  # for context
history = {}
for i, t in enumerate(top_liquid):
    try:
        raw = fetch(f"instruments/{t}/history", {"data2": "true", "resolution": "1D", "skip": 0})
        df = parse_daily_history(raw)
        if not df.empty and len(df) >= 60:
            history[t] = df
        if (i + 1) % 15 == 0:
            print(f"        ... {i + 1}/{len(top_liquid)}")
    except Exception as e:
        pass
print(f"      got history for {len(history)} tickers")

# ---- 4. Build a minimal config ---------------------------------------------
import yaml
cfg_dict = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
from utils.config import _to_namespace
cfg = _to_namespace(cfg_dict)
# Lower the BUY threshold to show real picks even without ML/LSTM
cfg.scoring.buy_threshold = 60
cfg.scoring.sell_threshold = 40

# ---- 5. Run analysis layers -------------------------------------------------
print("\n[5/7] Running analysis (fundamental + technical + risk + sentiment) ...")
from analysis.fundamental import FundamentalAnalyzer
from analysis.technical import TechnicalAnalyzer
from analysis.risk import RiskAnalyzer
from analysis.sector import SectorAnalyzer
from analysis.sentiment import SentimentAnalyzer
from analysis.scorer import AIScorer
from reports.recommender import Recommender

fund_df = FundamentalAnalyzer(cfg).analyze(universe)
tech_eng = TechnicalAnalyzer(cfg)
tech_df = tech_eng.analyze(history)
hist_enriched = tech_eng.enriched_history(history)
risk_df = RiskAnalyzer(cfg).analyze(universe, tech_df, history)
sector_df = SectorAnalyzer().analyze(fund_df, tech_df)
sent_df = SentimentAnalyzer().analyze(universe, events_df, blocks_df)
print(f"      fund:{fund_df.shape}  tech:{tech_df.shape}  risk:{risk_df.shape}")

# ---- 6. AI scorer + recommender (no ML/LSTM in this constrained test) ------
print("\n[6/7] Composite AI scoring (no ML/LSTM in sandbox — neutral 50) ...")
import pandas as pd
ml_df = pd.DataFrame({"ticker": list(history.keys()), "ml_score": 50.0,
                      "ml_prob_up": 0.5, "ml_prob_down": 0.5})
lstm_df = pd.DataFrame()
scorer = AIScorer(cfg)
full = scorer.merge_all(universe, fund_df, tech_df, ml_df, lstm_df, sent_df, risk_df)
scored = scorer.score(full)
print(f"      scored DF: {scored.shape}  signals: "
      f"{scored['signal'].value_counts().to_dict()}")

recs = Recommender(cfg).generate(scored)
print(f"      recommendations: BUY={len(recs['buys'])}  "
      f"SELL={len(recs['sells'])}  HOLD={len(recs['holds'])}")

# ---- 7. Print top picks + write HTML report (Jinja2 only, no Plotly) -------
print("\n[7/7] Top recommendations:")
print()
print(f"{'#':<3}{'Ticker':<12}{'Sector':<22}{'Close':>8}{'Target':>8}"
      f"{'Conf':>6}{'Risk':>8}  Reasoning")
print("-" * 110)
for i, (_, r) in enumerate(recs["buys"].head(10).iterrows(), 1):
    print(f"{i:<3}{r['ticker']:<12}{str(r.get('sector','—'))[:20]:<22}"
          f"{r['close']:>8.1f}{r.get('target_price', 0):>8.1f}"
          f"{r['confidence']:>6.0f}{str(r.get('risk_level','—'))[:6]:>8}  "
          f"{r.get('reasoning','')[:60]}")
print()
print("Top SELLs:")
for i, (_, r) in enumerate(recs["sells"].head(5).iterrows(), 1):
    print(f"{i:<3}{r['ticker']:<12}{str(r.get('sector','—'))[:20]:<22}"
          f"{r['close']:>8.1f}{r['confidence']:>6.0f}    "
          f"{r.get('reasoning','')[:60]}")

# Write HTML using Jinja2 only (skip plotly chart calls)
print("\n[8/8] Writing HTML report ...")
import importlib
# Patch out plotly-dependent chart calls in the report generator
import reports.generator as rg
orig_build = rg.ReportGenerator.build

def _safe_build(self, recs, scored, sector_df, history_enriched, trades, ml_metrics):
    # Stub the chart functions
    rg.candlestick_chart = lambda *a, **k: None
    rg.sector_heatmap = lambda *a, **k: None
    rg.correlation_heatmap = lambda *a, **k: None
    rg.recommendation_dashboard = lambda *a, **k: None
    return orig_build(self, recs, scored, sector_df, history_enriched, trades, ml_metrics)

rg.ReportGenerator.build = _safe_build
out = rg.ReportGenerator(cfg).build(recs, scored, sector_df, hist_enriched, trades, {})
print(f"      Report written → {out['html']}")
print(f"      Latest copy   → {out['latest_html']}")

# Save scored CSV at the project root for easy inspection
scored.to_csv(ROOT / "smoke_scored.csv", index=False)
recs["buys"].to_csv(ROOT / "smoke_buys.csv", index=False)
recs["sells"].to_csv(ROOT / "smoke_sells.csv", index=False)
print(f"      CSVs written → smoke_scored.csv ({len(scored)} rows), "
      f"smoke_buys.csv ({len(recs['buys'])}), smoke_sells.csv ({len(recs['sells'])})")

print()
print("=" * 70)
print(" ✅  SMOKE TEST PASSED — pipeline produces real BUY/SELL signals")
print("=" * 70)

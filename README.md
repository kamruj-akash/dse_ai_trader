# DSE AI Trader

Production-grade quantitative analysis & recommendation engine for the
**Dhaka Stock Exchange (DSE)**. Pulls live data straight from
[`stocknow.com.bd`](https://stocknow.com.bd) public JSON APIs, runs full
fundamental + technical analysis, trains a classical-ML ensemble plus an
LSTM, and emits ranked **BUY / SELL / HOLD** recommendations with target,
stop-loss, risk and a reasoning blurb — all delivered as a polished
HTML / Excel / CSV daily report.

```
            ┌──────────────────────┐
            │ StockNow Public APIs │
            └──────────┬───────────┘
                       │ async httpx
            ┌──────────▼───────────┐
            │  Data Orchestrator   │   parsers + universe filter
            └──────────┬───────────┘
                       │
   ┌───────────────────┼─────────────────────┐
   │                   │                     │
   ▼                   ▼                     ▼
Fundamental       Technical             Risk / Sentiment
 (EPS, NAV,        (SMA/EMA, RSI,        (vol, liquidity,
  P/E, dividend,    MACD, BB, ATR,        manipulation,
  ownership)        Donchian, OBV,        block trades)
                    candles)
   │                   │                     │
   └────────┬──────────┴───────────┬─────────┘
            │                      │
            ▼                      ▼
       Sector model       ML ensemble (XGB/LGBM/RF) + LSTM
            │                      │
            └────────┬─────────────┘
                     ▼
            Composite AI Scorer  (confidence 0-100, BUY/SELL/HOLD)
                     │
                     ▼
            Recommender + Reporter
        ┌────────────┬────────────┐
        ▼            ▼            ▼
   Excel          HTML report   Plotly charts
   CSV exports   (per-stock)
```

## Discovered APIs

| Endpoint | Used for |
|---|---|
| `/api/v1/sectors` | Sector ID → name lookup (23 sectors) |
| `/api/v1/instruments` | Live snapshot for all 473 listed instruments |
| `/api/v1/instruments/{T}/history?data2=true&resolution=1D&skip=0` | 400 daily OHLCV bars |
| `/api/v1/instruments/{T}/history?resolution=1&date=Y-M-D` | Intraday minute bars |
| `/api/v1/fundamentals` | Full fundamentals (1012 tickers × 40 fields) |
| `/api/v1/fundamentals-hash` | Cache invalidation hash |
| `/api/v1/news/events` | Upcoming corporate events / board meetings |
| `/api/v1/news/block-transactions` | Daily block trades |
| `/api/v1/news` | News feed |
| `/api/v1/trades` | Market totals (turnover, volume, trades) |
| `/api/v1/config` | App-level config |

The fundamentals endpoint exposes per-ticker fields: `earning_per_share`,
`net_asset_val_per_share`, `q1/q2/q3_eps_cont_op`, `nocf_per_share`,
`cash_dividend`, `stock_dividend`, `paid_up_capital`, `total_no_securities`,
`reserve_and_surp`, ownership splits (director/foreign/govt/institute/public),
loans, listing year, AGM dates, DSEX/DS30 membership and more.

## Project layout

```
dse_ai_trader/
├── api/                 stocknow_client.py — async httpx with retry+cache
├── scraping/            orchestrator.py    — combines all data sources
├── data/                parsers.py         — JSON → pandas DataFrames
├── indicators/          trend, momentum, volatility, volume,
│                        support_resistance, patterns
├── analysis/            fundamental, technical, risk, sector,
│                        sentiment, scorer
├── models/              features, ml_pipeline (XGB+LGBM+RF), lstm_predictor
├── reports/             recommender, generator (HTML/Excel/CSV)
├── charts/              candlestick, dashboard, heatmap
├── utils/               config, logger, cache, helpers,
│                        backtest, portfolio, alerts
├── config/config.yaml   all tunable parameters
├── main.py              async orchestrator / CLI
└── requirements.txt
```

## Installation

```bash
# 1. Create a virtualenv
python3 -m venv .venv
source .venv/bin/activate          # mac/linux
# .venv\Scripts\activate            # windows

# 2. Install Python deps
pip install -r requirements.txt

# 3. (Optional) copy env template
cp .env.example .env
```

If `torch` is heavy for your environment, install a CPU-only build first:
```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
```
The pipeline will gracefully skip the LSTM model if torch is missing.

## Running

```bash
# Full daily pipeline (default)
python main.py

# Faster smoke run (tighter universe, no LSTM)
python main.py --quick --skip-lstm

# With walk-forward backtest summary
python main.py --backtest
```

The pipeline outputs land at:

```
reports/output/<YYYY-MM-DD>/
├── report.html               main interactive report
├── report.xlsx               multi-sheet Excel workbook
├── scored.csv                full scored universe
├── buys.csv / sells.csv / holds.csv
├── sectors.csv
├── portfolio_equal_weight.csv
├── portfolio_confidence_weighted.csv
├── portfolio_inverse_vol.csv
├── backtest.json             (when --backtest)
└── charts/
    ├── _dashboard.html
    ├── _sector_heatmap.html
    ├── _correlation.html
    └── <TICKER>.html         per top-pick candle dashboards
```

`reports/output/latest.html` always points to the most recent run.

## Configuration

All tunables live in `config/config.yaml`. Highlights:

- `universe.exclude_categories` – default excludes Z (junk).
- `universe.min_avg_daily_value_lacs` – liquidity floor.
- `fundamental.weights` & `technical.weights` – pillar weights.
- `scoring.composite_weights` – fundamental / technical / momentum / ml /
  lstm / sentiment.
- `scoring.buy_threshold` / `sell_threshold` – signal cutoffs.
- `recommendations.target_price_atr_multiple` / `stop_loss_atr_multiple` –
  ATR-based price targets.
- `ml.models` – any subset of `xgb`, `lgbm`, `rf`.
- `lstm.*` – sequence length, hidden size, epochs, etc.

## Scoring system

Each stock receives:

| Pillar | Range | Source |
|---|---|---|
| `fundamental_score` | 0–100 | P/E, EPS, NAV/PB, dividend, quarter trend, ROE proxy, capital quality, ownership |
| `technical_score`   | 0–100 | Trend strength, MA alignment, RSI, MACD, Bollinger %B, volume spike, breakout |
| `ml_score`          | 0–100 | Mean P(up) across XGBoost / LightGBM / Random Forest |
| `lstm_score`        | 0–100 | LSTM next-`H`-day return (amplified to 0–100) |
| `sentiment_score`   | 0–100 | Keyword polarity in StockNow analysis title + corporate events + block trades |
| `risk_score`        | 0–100 | Realised vol, liquidity, manipulation z-score, category |

Final **confidence** = weighted sum × `(1 − risk·penalty)`. Mapped to:

- `confidence ≥ buy_threshold (70)` → **BUY**
- `confidence ≤ sell_threshold (30)` → **SELL**
- otherwise → **HOLD**

Target & stop-loss are derived from the latest ATR with configurable multiples.

## Backtesting

`utils/backtest.py` implements a simple walk-forward backtest of the
core scoring logic against equal-weighted top-K picks vs DSEX. Run with:

```bash
python main.py --backtest
```
The `backtest.json` artifact reports cumulative return, CAGR, max drawdown
and Sharpe.

## Caveats

- DSE is illiquid relative to global venues; all signals should be paired
  with manual fundamental review.
- The `analysisTitle` field surfaced via StockNow is an editorial blurb
  — used only as a soft sentiment signal, not a primary input.
- The ML/LSTM models are intentionally lean; they assume 6+ months of bars.
- This system is for research / education. **Not financial advice.**

## Disclaimer

Bangladesh Securities and Exchange Commission (BSEC) regulates DSE.
Trade at your own risk. The author and Anthropic make no warranty of
profitability. Always validate with your own analysis.

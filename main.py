"""DSE AI Trader — top-level async orchestrator.

Run:
    python main.py                        # full pipeline + report
    python main.py --skip-lstm            # skip the deep model
    python main.py --skip-ml              # skip classical ML too
    python main.py --quick                # smoke run on small universe
    python main.py --backtest             # also run a walk-forward backtest

The report opens at reports/output/<date>/report.html (and latest.html).
"""
from __future__ import annotations
import asyncio
import sys
import argparse
from datetime import datetime
from pathlib import Path
from loguru import logger
from rich.console import Console
from rich.table import Table

# Allow running from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.config import load_config
from utils.logger import setup_logger
from scraping.orchestrator import DataOrchestrator
from analysis.fundamental import FundamentalAnalyzer
from analysis.technical import TechnicalAnalyzer
from analysis.risk import RiskAnalyzer
from analysis.sector import SectorAnalyzer
from analysis.sentiment import SentimentAnalyzer
from analysis.scorer import AIScorer
from models.ml_pipeline import MLPipeline
from models.lstm_predictor import LSTMPredictor
from reports.recommender import Recommender
from reports.generator import ReportGenerator
from utils.backtest import Backtester
from utils.portfolio import equal_weight, confidence_weighted, inverse_vol_weighted
from utils.alerts import send_alerts


def _print_console_summary(recs, ml_metrics, backtest_result):
    console = Console()
    console.rule("[bold cyan]DSE AI Trader — Summary")

    if not recs["buys"].empty:
        t = Table(title="🟢 Top BUYs", show_lines=False)
        for col in ["ticker", "sector", "close", "target_price",
                    "upside_pct", "confidence", "risk_level"]:
            t.add_column(col)
        for _, r in recs["buys"].iterrows():
            t.add_row(
                str(r["ticker"]), str(r.get("sector", "")),
                f"{r['close']:.1f}", f"{r['target_price']:.1f}",
                f"{r.get('upside_pct',0):.1f}%",
                f"{r['confidence']:.0f}", str(r.get("risk_level", "—")),
            )
        console.print(t)

    if not recs["sells"].empty:
        t = Table(title="🔴 Top SELLs", show_lines=False)
        for col in ["ticker", "sector", "close", "confidence", "risk_level"]:
            t.add_column(col)
        for _, r in recs["sells"].iterrows():
            t.add_row(
                str(r["ticker"]), str(r.get("sector", "")),
                f"{r['close']:.1f}", f"{r['confidence']:.0f}",
                str(r.get("risk_level", "—")),
            )
        console.print(t)

    if ml_metrics:
        console.print("[dim]ML metrics:[/dim]", ml_metrics)
    if backtest_result:
        console.print("[bold]Backtest:[/bold]", backtest_result)


async def run(args):
    cfg = load_config(args.config) if args.config else load_config()
    log = setup_logger(args.log_level)
    log.info(f"DSE AI Trader starting at {datetime.now()}")
    started = datetime.now()

    if args.quick:
        cfg.universe.min_avg_daily_value_lacs = 30  # tighter universe
        cfg.ml.min_samples_for_training = 200

    # 1. DATA --------------------------------------------------------------
    orch = DataOrchestrator(cfg)
    bundle = await orch.collect_all()
    stocks = bundle["stocks"]
    history = bundle["history"]
    log.info(f"Universe={len(stocks)} tickers, history for {len(history)} tickers")

    # 2. ANALYSIS ---------------------------------------------------------
    fund = FundamentalAnalyzer(cfg).analyze(stocks)
    tech_eng = TechnicalAnalyzer(cfg)
    technical = tech_eng.analyze(history)
    history_enriched = tech_eng.enriched_history(history)
    log.info(f"Technical analysis on {len(technical)} tickers")
    risk = RiskAnalyzer(cfg).analyze(stocks, technical, history)
    sector_df = SectorAnalyzer().analyze(fund, technical)
    sentiment = SentimentAnalyzer().analyze(stocks, bundle["events"], bundle["blocks"])

    # 3. ML ---------------------------------------------------------------
    ml_metrics = {}
    ml_df = pd.DataFrame()
    if cfg.ml.enabled and not args.skip_ml:
        try:
            ml = MLPipeline(cfg)
            ml.train(history)
            ml_df = ml.predict(history)
            ml_metrics = ml.metrics
        except Exception as e:
            log.exception(f"ML pipeline failed: {e}")

    # 4. LSTM --------------------------------------------------------------
    lstm_df = pd.DataFrame()
    if cfg.lstm.enabled and not args.skip_lstm:
        try:
            lstm_df = LSTMPredictor(cfg).predict_sequences(history)
        except Exception as e:
            log.exception(f"LSTM predictor failed: {e}")

    # 5. SCORING + RECOMMENDATIONS ----------------------------------------
    scorer = AIScorer(cfg)
    full = scorer.merge_all(stocks, fund, technical, ml_df, lstm_df, sentiment, risk)
    scored = scorer.score(full)
    recs = Recommender(cfg).generate(scored)

    # Portfolios
    portfolios = {
        "equal_weight": equal_weight(recs["buys"]),
        "confidence_weighted": confidence_weighted(recs["buys"]),
        "inverse_vol": inverse_vol_weighted(recs["buys"], history),
    }

    # 6. BACKTEST (optional) ----------------------------------------------
    backtest_result = None
    if args.backtest:
        try:
            backtest_result = Backtester(cfg, history).run()
        except Exception as e:
            log.exception(f"Backtest failed: {e}")

    # 7. REPORTS -----------------------------------------------------------
    report_paths = ReportGenerator(cfg).build(
        recs, scored, sector_df, history_enriched,
        bundle.get("trades", {}), ml_metrics,
    )
    log.info(f"Report → {report_paths['html']}")

    # Save portfolios as CSV
    out_dir = Path(report_paths["report_dir"])
    for k, p in portfolios.items():
        if not p.empty:
            p.to_csv(out_dir / f"portfolio_{k}.csv", index=False)
    if backtest_result:
        import json
        (out_dir / "backtest.json").write_text(json.dumps(backtest_result, indent=2))

    # 8. ALERTS ------------------------------------------------------------
    try:
        send_alerts(cfg, recs["buys"])
    except Exception as e:
        log.warning(f"Alert dispatch failed: {e}")

    elapsed = (datetime.now() - started).total_seconds()
    log.info(f"Done in {elapsed:.1f}s. {len(recs['buys'])} BUYs · "
             f"{len(recs['sells'])} SELLs · {len(recs['holds'])} HOLDs")
    _print_console_summary(recs, ml_metrics, backtest_result)
    return {"report": report_paths, "metrics": ml_metrics,
            "backtest": backtest_result, "portfolios": portfolios}


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--log-level", default=None)
    p.add_argument("--skip-ml", action="store_true")
    p.add_argument("--skip-lstm", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="smaller universe / faster run for smoke testing")
    p.add_argument("--backtest", action="store_true")
    args = p.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    import pandas as pd     # noqa: F401  (used inside async fn)
    cli()

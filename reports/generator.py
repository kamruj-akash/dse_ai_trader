"""Report generator — produces:
  • CSV exports of every layer (snapshot, fundamental, technical, ml, scored)
  • Master Excel workbook with separate sheets
  • HTML report (BUY / SELL / HOLD tables + linked charts)
"""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
import pandas as pd
from jinja2 import Template
from loguru import logger

from utils.config import project_root
from charts.candlestick import candlestick_chart
from charts.heatmap import sector_heatmap, correlation_heatmap
from charts.dashboard import recommendation_dashboard


HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<title>DSE AI Trader — {{ run_date }}</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --accent:#22d3ee;
          --green:#22c55e; --red:#ef4444; --yellow:#eab308; }
  body { margin:0; font-family:'Inter',system-ui,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:24px 32px; border-bottom:1px solid #334155; background:linear-gradient(135deg,#0f172a,#1e3a8a); }
  h1 { margin:0; font-size:24px; }
  .sub { color:var(--muted); font-size:14px; margin-top:4px; }
  main { padding:24px 32px; max-width:1500px; margin:0 auto; }
  section { background:var(--card); border-radius:12px; padding:20px; margin-bottom:24px;
            border:1px solid #334155; }
  section h2 { margin:0 0 16px 0; font-size:18px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th { text-align:left; padding:8px 10px; background:#0f172a; color:var(--muted);
       font-weight:600; border-bottom:1px solid #334155; position:sticky; top:0; }
  td { padding:8px 10px; border-bottom:1px solid #334155; }
  tr:hover { background:#334155; }
  .buy { color:var(--green); font-weight:600; }
  .sell { color:var(--red); font-weight:600; }
  .hold { color:var(--yellow); font-weight:600; }
  .conf { display:inline-block; padding:2px 8px; border-radius:6px;
          background:#0f172a; font-weight:600; }
  .pos { color:var(--green); }
  .neg { color:var(--red); }
  .grid { display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:20px; }
  .stat { background:var(--card); padding:14px; border-radius:8px; border:1px solid #334155; }
  .stat .label { color:var(--muted); font-size:12px; text-transform:uppercase; }
  .stat .value { font-size:22px; font-weight:700; margin-top:4px; }
  .pill { background:#0f172a; padding:2px 8px; border-radius:99px; font-size:11px;
          color:var(--accent); border:1px solid #334155; }
  a { color:var(--accent); text-decoration:none; }
  a:hover { text-decoration:underline; }
  .reason { color:var(--muted); font-size:12px; max-width:380px; }
</style>
</head>
<body>
<header>
  <h1>📈 DSE AI Trader — Daily Recommendations</h1>
  <div class="sub">Run at {{ run_time }} · Universe: {{ universe_size }} stocks ·
    Fundamentals: {{ fund_count }} tickers · ML AUC: {{ ml_auc }}</div>
</header>
<main>
  <div class="grid">
    <div class="stat"><div class="label">DSEX</div>
      <div class="value">{{ dsex_close }}</div>
      <div class="sub {{ dsex_change_class }}">{{ dsex_change }}</div>
    </div>
    <div class="stat"><div class="label">Total Turnover</div>
      <div class="value">৳{{ turnover_cr }} Cr</div></div>
    <div class="stat"><div class="label">BUY signals</div>
      <div class="value buy">{{ n_buys }}</div></div>
    <div class="stat"><div class="label">SELL signals</div>
      <div class="value sell">{{ n_sells }}</div></div>
  </div>

  <section>
    <h2>🟢 Top BUY Picks</h2>
    {% if buys|length == 0 %}<p class="sub">No BUY signals today.</p>{% else %}
    <table><thead><tr>
      <th>#</th><th>Ticker</th><th>Sector</th><th>Close</th><th>Target</th><th>Stop</th>
      <th>Upside</th><th>Conf</th><th>Risk</th><th>Reasoning</th>
    </tr></thead><tbody>
    {% for r in buys %}
      <tr>
        <td>{{ loop.index }}</td>
        <td><strong><a href="charts/{{ r.ticker }}.html">{{ r.ticker }}</a></strong>
            <div class="sub">{{ r.name }}</div></td>
        <td><span class="pill">{{ r.sector }}</span></td>
        <td>৳{{ '%.1f'|format(r.close) }}</td>
        <td>৳{{ '%.1f'|format(r.target_price) }}</td>
        <td>৳{{ '%.1f'|format(r.stop_loss) }}</td>
        <td class="pos">+{{ '%.1f'|format(r.upside_pct) }}%</td>
        <td><span class="conf">{{ '%.0f'|format(r.confidence) }}</span></td>
        <td>{{ r.risk_level }}</td>
        <td class="reason">{{ r.reasoning }}</td>
      </tr>
    {% endfor %}
    </tbody></table>{% endif %}
  </section>

  <section>
    <h2>🔴 Top SELL Picks</h2>
    {% if sells|length == 0 %}<p class="sub">No SELL signals today.</p>{% else %}
    <table><thead><tr>
      <th>#</th><th>Ticker</th><th>Sector</th><th>Close</th><th>Conf</th>
      <th>Risk</th><th>Reasoning</th>
    </tr></thead><tbody>
    {% for r in sells %}
      <tr>
        <td>{{ loop.index }}</td>
        <td><strong>{{ r.ticker }}</strong>
            <div class="sub">{{ r.name }}</div></td>
        <td><span class="pill">{{ r.sector }}</span></td>
        <td>৳{{ '%.1f'|format(r.close) }}</td>
        <td><span class="conf">{{ '%.0f'|format(r.confidence) }}</span></td>
        <td>{{ r.risk_level }}</td>
        <td class="reason">{{ r.reasoning }}</td>
      </tr>
    {% endfor %}
    </tbody></table>{% endif %}
  </section>

  <section>
    <h2>🟡 HOLD Watchlist (top 20 by confidence)</h2>
    <table><thead><tr>
      <th>#</th><th>Ticker</th><th>Sector</th><th>Close</th><th>Conf</th><th>Risk</th><th>Note</th>
    </tr></thead><tbody>
    {% for r in holds %}
      <tr>
        <td>{{ loop.index }}</td>
        <td><strong>{{ r.ticker }}</strong></td>
        <td><span class="pill">{{ r.sector }}</span></td>
        <td>৳{{ '%.1f'|format(r.close) }}</td>
        <td><span class="conf">{{ '%.0f'|format(r.confidence) }}</span></td>
        <td>{{ r.risk_level }}</td>
        <td class="reason">{{ r.reasoning }}</td>
      </tr>
    {% endfor %}
    </tbody></table>
  </section>

  <section>
    <h2>🌐 Sector heatmap</h2>
    <p><a href="charts/_sector_heatmap.html">Open sector heatmap →</a></p>
    <p><a href="charts/_correlation.html">Open correlation matrix →</a></p>
    <p><a href="charts/_dashboard.html">Open recommendation dashboard →</a></p>
  </section>
</main>
</body></html>
"""


class ReportGenerator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out_dir = Path(cfg.reporting.output_dir)
        if not self.out_dir.is_absolute():
            self.out_dir = project_root() / self.out_dir
        self.charts_dir = self.out_dir / "charts"
        self.charts_dir.mkdir(parents=True, exist_ok=True)

    def build(self, recs: dict, scored: pd.DataFrame, sector_df: pd.DataFrame,
              history_enriched: dict, trades: dict, ml_metrics: dict) -> dict:
        date_tag = datetime.now().strftime("%Y-%m-%d")
        report_dir = self.out_dir / date_tag
        report_dir.mkdir(parents=True, exist_ok=True)
        charts_dir = report_dir / "charts"
        charts_dir.mkdir(parents=True, exist_ok=True)

        # CSV exports
        for name, df in [("scored", scored), ("buys", recs["buys"]),
                          ("sells", recs["sells"]), ("holds", recs["holds"]),
                          ("sectors", sector_df)]:
            try:
                if isinstance(df, pd.DataFrame) and not df.empty:
                    df.to_csv(report_dir / f"{name}.csv", index=False)
            except Exception as e:
                logger.warning(f"CSV write fail {name}: {e}")

        # Excel
        try:
            with pd.ExcelWriter(report_dir / "report.xlsx", engine="openpyxl") as wr:
                if not scored.empty:
                    scored.to_excel(wr, sheet_name="All Scored", index=False)
                for name, df in [("Top BUYs", recs["buys"]), ("Top SELLs", recs["sells"]),
                                  ("Holds", recs["holds"]), ("Sectors", sector_df)]:
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        df.to_excel(wr, sheet_name=name[:31], index=False)
        except Exception as e:
            logger.warning(f"Excel write failed: {e}")

        # Per-stock charts (only top picks)
        chart_limit = self.cfg.reporting.per_stock_chart_limit
        top_tickers = (
            list(recs["buys"]["ticker"].head(chart_limit)) if not recs["buys"].empty else []
        ) + (
            list(recs["sells"]["ticker"].head(min(5, chart_limit))) if not recs["sells"].empty else []
        )
        for t in top_tickers:
            df = history_enriched.get(t)
            if df is not None and not df.empty:
                try:
                    candlestick_chart(df.tail(180), t, charts_dir / f"{t}.html")
                except Exception as e:
                    logger.debug(f"chart fail {t}: {e}")

        # Sector + correlation + dashboard
        try:
            sector_heatmap(sector_df, charts_dir / "_sector_heatmap.html")
        except Exception as e:
            logger.debug(f"sector heatmap fail: {e}")
        try:
            correlation_heatmap(history_enriched, top_n=30,
                                save_path=charts_dir / "_correlation.html")
        except Exception as e:
            logger.debug(f"corr heatmap fail: {e}")
        try:
            recommendation_dashboard(recs["buys"], recs["sells"],
                                     save_path=charts_dir / "_dashboard.html")
        except Exception as e:
            logger.debug(f"dashboard fail: {e}")

        # HTML report
        ml_auc = "—"
        if ml_metrics:
            aucs = [m.get("auc") for m in ml_metrics.values() if m.get("auc")]
            if aucs:
                ml_auc = f"{sum(aucs)/len(aucs):.3f}"

        # Find DSEX from scored or history if available
        dsex_close = "—"; dsex_change = ""; dsex_change_class = ""
        if "DSEX" in history_enriched:
            df = history_enriched["DSEX"]
            if len(df) >= 2:
                cl = df["close"].iloc[-1]; pr = df["close"].iloc[-2]
                pct = (cl - pr) / pr * 100
                dsex_close = f"{cl:,.2f}"
                dsex_change = f"{cl-pr:+.2f} ({pct:+.2f}%)"
                dsex_change_class = "pos" if pct >= 0 else "neg"

        ctx = {
            "run_date": date_tag,
            "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "universe_size": int(scored.shape[0]) if not scored.empty else 0,
            "fund_count": int(scored["eps_used"].notna().sum()) if "eps_used" in scored.columns else 0,
            "ml_auc": ml_auc,
            "n_buys": len(recs["buys"]),
            "n_sells": len(recs["sells"]),
            "dsex_close": dsex_close,
            "dsex_change": dsex_change,
            "dsex_change_class": dsex_change_class,
            "turnover_cr": trades.get("value", "—") if isinstance(trades, dict) else "—",
            "buys": recs["buys"].to_dict("records"),
            "sells": recs["sells"].to_dict("records"),
            "holds": recs["holds"].to_dict("records"),
        }
        html = Template(HTML_TEMPLATE).render(**ctx)
        report_path = report_dir / "report.html"
        report_path.write_text(html, encoding="utf-8")

        # Also write a "latest" symlink-style copy at report root
        latest = self.out_dir / "latest.html"
        latest.write_text(html, encoding="utf-8")

        logger.info(f"Report written: {report_path}")
        return {"report_dir": str(report_dir), "html": str(report_path),
                "latest_html": str(latest)}

"""Combined recommendation dashboard chart (top picks bar chart, etc)."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def recommendation_dashboard(buys: pd.DataFrame, sells: pd.DataFrame,
                             save_path: Path | None = None) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, row_heights=[0.5, 0.5], vertical_spacing=0.12,
        subplot_titles=("Top BUYs — Confidence vs Upside", "Top SELLs — Confidence vs Downside"),
    )
    if not buys.empty:
        fig.add_trace(go.Bar(
            x=buys["ticker"], y=buys["confidence"],
            marker_color="#16a34a",
            name="BUY confidence",
            text=[f"{c:.0f}%" for c in buys["confidence"]],
            textposition="outside",
        ), row=1, col=1)
        if "upside_pct" in buys.columns:
            fig.add_trace(go.Scatter(
                x=buys["ticker"], y=buys["upside_pct"],
                mode="markers+lines",
                marker=dict(size=10, color="#0ea5e9"),
                name="Upside %",
                yaxis="y2",
            ), row=1, col=1, secondary_y=False)
    if not sells.empty:
        fig.add_trace(go.Bar(
            x=sells["ticker"], y=sells["confidence"],
            marker_color="#dc2626",
            name="SELL confidence",
            text=[f"{c:.0f}%" for c in sells["confidence"]],
            textposition="outside",
        ), row=2, col=1)
    fig.update_layout(template="plotly_white", height=700, showlegend=True,
                      title=dict(text="DSE AI Trader — Daily Picks", x=0.5),
                      margin=dict(l=40, r=20, t=80, b=40))
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path), include_plotlyjs="cdn")
    return fig

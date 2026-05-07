"""Sector heatmap and correlation visualisations."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def sector_heatmap(sector_df: pd.DataFrame, save_path: Path | None = None) -> go.Figure:
    if sector_df.empty:
        return go.Figure()
    df = sector_df.set_index("sector")[
        ["sector_avg_fund_score", "sector_avg_tech_score",
         "sector_avg_30d_return", "sector_momentum"]
    ].fillna(0)
    fig = px.imshow(
        df.T, color_continuous_scale="RdYlGn", aspect="auto",
        title="Sector Performance Heatmap",
    )
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=40, t=60, b=40))
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path), include_plotlyjs="cdn")
    return fig


def correlation_heatmap(history: dict[str, pd.DataFrame], top_n: int = 30,
                        save_path: Path | None = None) -> go.Figure:
    rets = {}
    for t, df in list(history.items())[:top_n * 3]:
        if df is not None and not df.empty:
            rets[t] = df["close"].pct_change().dropna()
    if not rets:
        return go.Figure()
    R = pd.DataFrame(rets).dropna(how="all").iloc[-120:]
    R = R.dropna(axis=1, thresh=int(len(R) * 0.7)).head(top_n)
    if R.shape[1] < 2:
        return go.Figure()
    corr = R.corr()
    fig = px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1,
                    title=f"Top {len(corr)} ticker correlation matrix")
    fig.update_layout(template="plotly_white", height=700, margin=dict(l=40, r=40, t=60, b=40))
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path), include_plotlyjs="cdn")
    return fig

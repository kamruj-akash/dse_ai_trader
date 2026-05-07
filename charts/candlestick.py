"""Plotly candlestick + RSI + MACD + volume chart for a single ticker."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def candlestick_chart(df: pd.DataFrame, ticker: str, save_path: Path | None = None) -> go.Figure:
    """Build a 4-panel chart: price+BB+SMA, volume, RSI, MACD."""
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        row_heights=[0.55, 0.15, 0.15, 0.15],
        vertical_spacing=0.02,
        subplot_titles=(f"{ticker} — Price + Bollinger + SMA", "Volume", "RSI", "MACD"),
    )

    # Price + indicators
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name="Price", increasing_line_color="#16a34a", decreasing_line_color="#dc2626",
    ), row=1, col=1)
    if "sma_20" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["sma_20"], line=dict(width=1, color="#2563eb"),
                                  name="SMA 20"), row=1, col=1)
    if "sma_50" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["sma_50"], line=dict(width=1, color="#f59e0b"),
                                  name="SMA 50"), row=1, col=1)
    if "bb_upper" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_upper"], line=dict(width=1, dash="dash", color="#94a3b8"),
                                  name="BB Upper"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_lower"], line=dict(width=1, dash="dash", color="#94a3b8"),
                                  fill="tonexty", fillcolor="rgba(148,163,184,0.1)",
                                  name="BB Lower"), row=1, col=1)

    # Volume
    colors = ["#16a34a" if c >= o else "#dc2626" for c, o in zip(df["close"], df["open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["volume"], marker_color=colors,
                         name="Volume", showlegend=False), row=2, col=1)

    # RSI
    if "rsi" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["rsi"], line=dict(color="#7c3aed"),
                                  name="RSI"), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="#dc2626", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#16a34a", row=3, col=1)

    # MACD
    if "macd" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["macd"], line=dict(color="#0ea5e9"),
                                  name="MACD"), row=4, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["macd_signal"], line=dict(color="#f59e0b"),
                                  name="Signal"), row=4, col=1)
        if "macd_hist" in df:
            mc = ["#16a34a" if v >= 0 else "#dc2626" for v in df["macd_hist"]]
            fig.add_trace(go.Bar(x=df.index, y=df["macd_hist"], marker_color=mc,
                                 name="Histogram", showlegend=False), row=4, col=1)

    fig.update_layout(
        height=900, template="plotly_white", showlegend=True,
        xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=20, t=60, b=40),
        title=dict(text=f"{ticker} — DSE Technical Dashboard", x=0.5),
    )
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path), include_plotlyjs="cdn")
    return fig

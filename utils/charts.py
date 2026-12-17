"""Interactive dark-themed Plotly financial charts styled after modern trading terminals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import COLORS, COMPARE_COLORS
from utils.stock_data import get_currency_symbol

_PLOTLY_FONT = dict(
    family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
    size=12,
    color=COLORS["text_secondary"],
)


def _format_x_labels(index: pd.DatetimeIndex, date_range: str) -> list[str]:
    """Format DatetimeIndex into clean category labels without market-gap distortion."""
    has_intraday_time = bool(((index.hour != 0) | (index.minute != 0)).any())
    if date_range == "1D" and has_intraday_time:
        unique_dates = pd.Series(index.date).nunique()
        fmt = "%H:%M" if unique_dates <= 1 else "%b %d %H:%M"
    elif date_range == "1W" and has_intraday_time:
        fmt = "%b %d %H:%M"
    else:
        fmt = "%Y-%m-%d"
    return [ts.strftime(fmt) for ts in index]


def _pick_tick_indices(length: int, max_ticks: int = 7) -> list[int]:
    """Select evenly spaced indices for legible x-axis tick labels."""
    if length <= 0:
        return []
    if length <= max_ticks:
        return list(range(length))
    indices = np.linspace(0, length - 1, num=max_ticks, dtype=int)
    return sorted(set(int(i) for i in indices))


def _base_layout(title: str = "", height: int = 500) -> dict[str, Any]:
    """Shared dark navy/obsidian Plotly layout tokens."""
    return dict(
        title=dict(
            text=title,
            font=dict(size=14, color=COLORS["text_primary"]),
            x=0.01,
            xanchor="left",
        )
        if title
        else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13, 20, 36, 0.72)",
        font=_PLOTLY_FONT,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor=COLORS["border_strong"],
            font=dict(color=COLORS["text_primary"], size=12),
        ),
        margin=dict(l=10, r=16, t=46 if title else 34, b=14),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=COLORS["text_secondary"]),
        ),
    )


def create_price_volume_chart(
    df: pd.DataFrame,
    symbol: str,
    chart_type: str = "Candlestick",
    date_range: str = "6M",
    currency: str | None = None,
    show_sma_20: bool = True,
    show_sma_50: bool = True,
    show_sma_200: bool = False,
    show_volume: bool = True,
    show_bb: bool = False,
) -> go.Figure:
    """Create an interactive Candlestick or Historical Price Line chart with SMAs, Bollinger Bands, and Volume."""
    if df is None or df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(f"{symbol} — No Price Data Available", height=440))
        return fig

    x_labels = _format_x_labels(df.index, date_range)
    tick_idx = _pick_tick_indices(len(x_labels), max_ticks=7)
    tickvals = [x_labels[i] for i in tick_idx]
    curr_sym = get_currency_symbol(currency)

    rows = 2 if show_volume else 1
    row_heights = [0.74, 0.26] if show_volume else [1.0]

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=row_heights,
    )

    close_vals = df["Close"].astype(float)
    is_period_positive = float(close_vals.iloc[-1]) >= float(close_vals.iloc[0])
    line_color = COLORS["bull"] if is_period_positive else COLORS["bear"]
    fill_color = COLORS["bull_fill"] if is_period_positive else COLORS["bear_fill"]

    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=x_labels,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=symbol,
                increasing=dict(
                    line=dict(color=COLORS["bull"], width=1.2),
                    fillcolor=COLORS["bull"],
                ),
                decreasing=dict(
                    line=dict(color=COLORS["bear"], width=1.2),
                    fillcolor=COLORS["bear"],
                ),
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=df["Close"],
                mode="lines",
                name=f"{symbol} Close",
                line=dict(color=line_color, width=2.2),
                fill="tozeroy",
                fillcolor=fill_color,
                hovertemplate=f"{curr_sym}%{{y:,.2f}}<extra>{symbol}</extra>",
            ),
            row=1,
            col=1,
        )

    if show_bb and {"BB_Upper", "BB_Lower"}.issubset(df.columns) and df["BB_Upper"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=df["BB_Upper"],
                mode="lines",
                name="BB Upper (20,2)",
                line=dict(color=COLORS["bb_line"], width=1, dash="dot"),
                hovertemplate=f"{curr_sym}%{{y:,.2f}}<extra>BB Upper</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=df["BB_Lower"],
                mode="lines",
                name="BB Lower (20,2)",
                line=dict(color=COLORS["bb_line"], width=1, dash="dot"),
                fill="tonexty",
                fillcolor=COLORS["bb_fill"],
                hovertemplate=f"{curr_sym}%{{y:,.2f}}<extra>BB Lower</extra>",
            ),
            row=1,
            col=1,
        )

    sma_specs = [
        ("SMA_20", "SMA 20", COLORS["sma_20"], show_sma_20),
        ("SMA_50", "SMA 50", COLORS["sma_50"], show_sma_50),
        ("SMA_200", "SMA 200", COLORS["sma_200"], show_sma_200),
    ]
    for col_name, label, color, enabled in sma_specs:
        if enabled and col_name in df.columns and df[col_name].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_labels,
                    y=df[col_name],
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1.5),
                    hovertemplate=f"{curr_sym}%{{y:,.2f}}<extra>{label}</extra>",
                ),
                row=1,
                col=1,
            )

    if show_volume and "Volume" in df.columns:
        vol_colors = [
            COLORS["bull"] if float(c) >= float(o) else COLORS["bear"]
            for o, c in zip(df["Open"], df["Close"])
        ]
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=df["Volume"],
                name="Volume",
                marker=dict(color=vol_colors, opacity=0.72, line=dict(width=0)),
                hovertemplate="%{y:,.0f}<extra>Volume</extra>",
            ),
            row=2,
            col=1,
        )

    layout = _base_layout(height=540 if show_volume else 430)
    fig.update_layout(**layout)
    fig.update_xaxes(
        type="category",
        rangeslider_visible=False,
        tickmode="array",
        tickvals=tickvals,
        ticktext=tickvals,
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        linecolor=COLORS["border"],
        tickfont=dict(size=11, color=COLORS["text_muted"]),
    )
    fig.update_yaxes(
        row=1,
        col=1,
        side="right",
        tickprefix=curr_sym,
        separatethousands=True,
        hoverformat=",.2f",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zeroline=False,
        tickfont=dict(size=11, color=COLORS["text_secondary"]),
    )
    if show_volume:
        fig.update_yaxes(
            row=2,
            col=1,
            side="right",
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.08)",
            zeroline=False,
            tickfont=dict(size=10, color=COLORS["text_muted"]),
            title_text="Vol",
            title_font=dict(size=10, color=COLORS["text_muted"]),
        )
    return fig


def create_rsi_chart(df: pd.DataFrame, symbol: str, date_range: str = "6M") -> go.Figure:
    """Create an interactive RSI (14) oscillator chart with 30/70 threshold zones."""
    fig = go.Figure()
    if df is None or df.empty or "RSI" not in df.columns or not df["RSI"].notna().any():
        fig.update_layout(**_base_layout(f"{symbol} — RSI (14) Unavailable", height=270))
        return fig

    x_labels = _format_x_labels(df.index, date_range)
    tick_idx = _pick_tick_indices(len(x_labels), max_ticks=6)
    tickvals = [x_labels[i] for i in tick_idx]

    # Overbought (70-100) and Oversold (0-30) shading
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(255, 90, 101, 0.08)", line_width=0)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(34, 197, 94, 0.08)", line_width=0)

    fig.add_hline(y=70, line_dash="dash", line_color="rgba(255, 90, 101, 0.65)", line_width=1)
    fig.add_hline(y=50, line_dash="dot", line_color="rgba(148, 163, 184, 0.35)", line_width=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(34, 197, 94, 0.65)", line_width=1)

    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=df["RSI"],
            mode="lines",
            name="RSI (14)",
            line=dict(color=COLORS["accent"], width=2),
            hovertemplate="%{y:.2f}<extra>RSI (14)</extra>",
        )
    )

    layout = _base_layout("Relative Strength Index (RSI 14)", height=280)
    fig.update_layout(**layout)
    fig.update_xaxes(
        type="category",
        tickmode="array",
        tickvals=tickvals,
        ticktext=tickvals,
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        tickfont=dict(size=10, color=COLORS["text_muted"]),
    )
    fig.update_yaxes(
        range=[0, 100],
        side="right",
        tickvals=[0, 30, 50, 70, 100],
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        tickfont=dict(size=10, color=COLORS["text_secondary"]),
    )
    return fig


def create_macd_chart(df: pd.DataFrame, symbol: str, date_range: str = "6M") -> go.Figure:
    """Create an interactive MACD (12, 26, 9) chart with histogram."""
    fig = go.Figure()
    if df is None or df.empty or "MACD" not in df.columns or not df["MACD"].notna().any():
        fig.update_layout(**_base_layout(f"{symbol} — MACD Unavailable", height=270))
        return fig

    x_labels = _format_x_labels(df.index, date_range)
    tick_idx = _pick_tick_indices(len(x_labels), max_ticks=6)
    tickvals = [x_labels[i] for i in tick_idx]

    hist_vals = df["MACD_Hist"].fillna(0.0)
    hist_colors = [COLORS["bull"] if v >= 0 else COLORS["bear"] for v in hist_vals]

    fig.add_hline(y=0, line_color="rgba(148, 163, 184, 0.3)", line_width=1)

    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=df["MACD_Hist"],
            name="Histogram",
            marker=dict(color=hist_colors, opacity=0.72),
            hovertemplate="%{y:.3f}<extra>Histogram</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=df["MACD"],
            mode="lines",
            name="MACD (12,26)",
            line=dict(color=COLORS["accent"], width=1.8),
            hovertemplate="%{y:.3f}<extra>MACD</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=df["MACD_Signal"],
            mode="lines",
            name="Signal (9)",
            line=dict(color=COLORS["sma_50"], width=1.6),
            hovertemplate="%{y:.3f}<extra>Signal</extra>",
        )
    )

    layout = _base_layout("MACD (12, 26, 9)", height=280)
    fig.update_layout(**layout)
    fig.update_xaxes(
        type="category",
        tickmode="array",
        tickvals=tickvals,
        ticktext=tickvals,
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        tickfont=dict(size=10, color=COLORS["text_muted"]),
    )
    fig.update_yaxes(
        side="right",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zeroline=False,
        tickfont=dict(size=10, color=COLORS["text_secondary"]),
    )
    return fig


def create_returns_volatility_chart(
    daily_df: pd.DataFrame, symbol: str, lookback_bars: int = 126
) -> go.Figure:
    """Plot trailing daily percentage returns alongside rolling 20D annualized volatility."""
    if daily_df is None or daily_df.empty or "Daily_Return_Pct" not in daily_df.columns:
        fig = go.Figure()
        fig.update_layout(**_base_layout(f"{symbol} — Returns & Volatility Unavailable", height=320))
        return fig

    window_df = daily_df.tail(lookback_bars).dropna(subset=["Daily_Return_Pct"])
    if window_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(f"{symbol} — Returns & Volatility Unavailable", height=320))
        return fig

    x_labels = [ts.strftime("%Y-%m-%d") for ts in window_df.index]
    tick_idx = _pick_tick_indices(len(x_labels), max_ticks=6)
    tickvals = [x_labels[i] for i in tick_idx]

    ret_vals = window_df["Daily_Return_Pct"]
    bar_colors = [COLORS["bull"] if v >= 0 else COLORS["bear"] for v in ret_vals]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.55, 0.45],
        subplot_titles=("Daily Returns (%)", "20-Day Rolling Annualized Volatility (%)"),
    )

    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=ret_vals,
            name="Daily Return %",
            marker=dict(color=bar_colors, opacity=0.85),
            hovertemplate="%{y:+.2f}%<extra>Daily Return</extra>",
        ),
        row=1,
        col=1,
    )

    if "Volatility_20D_Pct" in window_df.columns and window_df["Volatility_20D_Pct"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=window_df["Volatility_20D_Pct"],
                mode="lines",
                name="20D Annualized Vol %",
                line=dict(color=COLORS["sma_200"], width=2),
                fill="tozeroy",
                fillcolor="rgba(192, 132, 252, 0.14)",
                hovertemplate="%{y:.2f}%<extra>Volatility</extra>",
            ),
            row=2,
            col=1,
        )

    layout = _base_layout(height=360)
    fig.update_layout(**layout)
    fig.update_annotations(font=dict(size=12, color=COLORS["text_primary"]))
    fig.update_xaxes(
        type="category",
        tickmode="array",
        tickvals=tickvals,
        ticktext=tickvals,
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        tickfont=dict(size=10, color=COLORS["text_muted"]),
    )
    fig.update_yaxes(
        side="right",
        ticksuffix="%",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(size=10, color=COLORS["text_secondary"]),
    )
    return fig


def create_watchlist_performance_chart(snapshots: list[dict[str, Any]]) -> go.Figure:
    """Create a sorted horizontal bar chart of daily % moves across watchlist tickers."""
    valid_items = [
        s for s in snapshots if s.get("valid") and s.get("change_pct") is not None
    ]
    if not valid_items:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Watchlist Performance Unavailable", height=260))
        return fig

    ordered = sorted(valid_items, key=lambda x: float(x["change_pct"]))
    tickers = [item["ticker"] for item in ordered]
    changes = [float(item["change_pct"]) for item in ordered]
    colors = [COLORS["bull"] if c >= 0 else COLORS["bear"] for c in changes]

    fig = go.Figure(
        go.Bar(
            x=changes,
            y=tickers,
            orientation="h",
            marker=dict(color=colors, opacity=0.88),
            text=[f"{c:+.2f}%" for c in changes],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11, color=COLORS["text_primary"]),
            hovertemplate="%{y}: %{x:+.2f}%<extra>Daily Move</extra>",
        )
    )

    min_x = min(changes)
    max_x = max(changes)
    pad = max(abs(min_x), abs(max_x), 1.0) * 0.28

    layout = _base_layout("Watchlist Daily Movers (%)", height=max(260, 42 * len(tickers) + 80))
    layout["margin"] = dict(l=14, r=40, t=42, b=14)
    layout["showlegend"] = False
    fig.update_layout(**layout)
    fig.update_xaxes(
        range=[min(0.0, min_x) - pad, max(0.0, max_x) + pad],
        ticksuffix="%",
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.35)",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        tickfont=dict(size=10, color=COLORS["text_muted"]),
    )
    fig.update_yaxes(
        showgrid=False,
        tickfont=dict(size=11, color=COLORS["text_primary"]),
    )
    return fig


def create_comparison_chart(items: list[dict[str, Any]], horizon: str = "6M") -> go.Figure:
    """Create normalized percentage return comparison chart across multiple stocks."""
    valid_items = [item for item in items if item.get("valid") and not item["norm_series"].empty]
    if not valid_items:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Multi-Stock Comparison Unavailable", height=400))
        return fig

    fig = go.Figure()
    fig.add_hline(y=0.0, line_color="rgba(148, 163, 184, 0.35)", line_dash="dot", line_width=1)

    for idx, item in enumerate(valid_items):
        series: pd.Series = item["norm_series"]
        sym = item["ticker"]
        color = COMPARE_COLORS[idx % len(COMPARE_COLORS)]
        x_vals = [ts.strftime("%Y-%m-%d") for ts in series.index]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=series.values,
                mode="lines",
                name=sym,
                line=dict(color=color, width=2.2),
                hovertemplate="%{y:+.2f}%<extra>" + sym + "</extra>",
            )
        )

    layout = _base_layout(f"Normalized Cumulative Return Comparison ({horizon})", height=430)
    fig.update_layout(**layout)
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        tickfont=dict(size=11, color=COLORS["text_muted"]),
    )
    fig.update_yaxes(
        side="right",
        ticksuffix="%",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zeroline=False,
        tickfont=dict(size=11, color=COLORS["text_secondary"]),
    )
    return fig

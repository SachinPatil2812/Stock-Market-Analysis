"""ApexTrade Market Terminal — Modern Stock Market Price Dashboard built with Streamlit."""

from __future__ import annotations

import html
import time
from typing import Any

import pandas as pd
import streamlit as st

from config import (
    APP_ICON,
    APP_NAME,
    CSS_FILE,
    DATE_RANGES,
    DEFAULT_TICKER,
    POPULAR_TICKERS,
    REFRESH_INTERVALS,
)
from utils.charts import (
    create_comparison_chart,
    create_macd_chart,
    create_price_volume_chart,
    create_returns_volatility_chart,
    create_rsi_chart,
    create_watchlist_performance_chart,
)
from utils.indicators import analyze_market_trend, compute_technical_summary
from utils.stock_data import (
    add_to_watchlist,
    clear_market_caches,
    fetch_chart_and_daily_data,
    fetch_comparison_data,
    fetch_stock_overview,
    fetch_watchlist_snapshots,
    format_large_number,
    format_price,
    format_volume,
    load_watchlist,
    remove_from_watchlist,
    reset_watchlist,
    validate_ticker,
)

st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Load and inject custom dark theme CSS stylesheet."""
    try:
        css = CSS_FILE.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except OSError:
        pass


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys safely."""
    defaults: dict[str, Any] = {
        "active_ticker": DEFAULT_TICKER,
        "sidebar_search_input": DEFAULT_TICKER,
        "date_range": "6M",
        "chart_type": "Candlestick",
        "show_sma_20": True,
        "show_sma_50": True,
        "show_sma_200": False,
        "show_bb": False,
        "show_volume": True,
        "refresh_label": "Off (Manual)",
        "last_auto_tick": time.time(),
        "watchlist_feedback": None,
        "search_feedback": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state or st.session_state[key] is None:
            st.session_state[key] = val

    pending_ticker = st.session_state.pop("_pending_ticker", None)
    if pending_ticker:
        st.session_state["active_ticker"] = pending_ticker
        st.session_state["sidebar_search_input"] = pending_ticker
        st.session_state["search_feedback"] = None


def _set_active_ticker(symbol: str) -> None:
    """Queue a ticker switch cleanly before widgets are instantiated on next rerun."""
    norm = symbol.strip().upper()
    st.session_state["_pending_ticker"] = norm
    st.session_state["active_ticker"] = norm
    st.session_state["search_feedback"] = None


def _compute_range_pct(value: float | None, low: float | None, high: float | None) -> float:
    """Compute percentage position [0, 100] of value inside [low, high]."""
    if value is None or low is None or high is None or high <= low:
        return 50.0
    pct = ((value - low) / (high - low)) * 100.0
    return max(0.0, min(100.0, pct))


def _format_signed_pct(val: float | None) -> str:
    """Format signed percentage with arrow indicator or N/A."""
    if val is None:
        return "N/A"
    arrow = "▲" if val > 0 else ("▼" if val < 0 else "◆")
    return f"{arrow} {val:+.2f}%"


def _format_signed_price_change(val: float | None, currency: str | None, with_arrow: bool = False) -> str:
    """Format signed monetary change without producing '-$0.00' on zero change."""
    if val is None:
        return "N/A"
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    formatted = f"{sign}{format_price(abs(val), currency)}"
    if with_arrow:
        arrow = "▲" if val > 0 else ("▼" if val < 0 else "◆")
        return f"{arrow} {formatted}"
    return formatted


def _sentiment_class(val: float | None) -> str:
    """Map signed number to CSS semantic badge class."""
    if val is None:
        return "delta-neutral"
    if val > 0:
        return "delta-bull"
    if val < 0:
        return "delta-bear"
    return "delta-neutral"


def _render_sidebar(watchlist: list[str]) -> int | None:
    """Render sidebar navigation, search, presets, watchlist shortcuts, and refresh controls."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">📈 ApexTrade Terminal</p>
                <div class="sidebar-brand-sub">US &amp; India (NSE/BSE) Live Market Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-title">Stock Search</div>', unsafe_allow_html=True)
        with st.form("sidebar_search_form", clear_on_submit=False):
            search_query = st.text_input(
                "Ticker Symbol",
                key="sidebar_search_input",
                placeholder="e.g. AAPL, MSFT, RELIANCE.NS",
                help="Enter US symbols (AAPL, MSFT) or Indian NSE (.NS) / BSE (.BO) symbols.",
            )
            submitted = st.form_submit_button(
                "Analyze Stock", type="primary", width="stretch"
            )
            if submitted:
                ok, norm, err = validate_ticker(search_query)
                if ok:
                    st.session_state["active_ticker"] = norm
                    st.session_state["search_feedback"] = None
                    if search_query != norm:
                        st.session_state["_pending_ticker"] = norm
                        st.rerun()
                else:
                    st.session_state["search_feedback"] = err

        if st.session_state.get("search_feedback"):
            st.error(st.session_state["search_feedback"])

        st.caption("Examples: `AAPL`, `MSFT`, `GOOGL`, `RELIANCE.NS`, `TCS.NS`, `INFY.NS`")

        # Popular quick-select grouped by market
        st.markdown('<div class="sidebar-section-title">Quick Market Presets</div>', unsafe_allow_html=True)
        market_group = st.selectbox(
            "Market Exchange",
            options=list(POPULAR_TICKERS.keys()),
            key="preset_market_group",
        )
        preset_options = POPULAR_TICKERS[market_group]
        preset_labels = [f"{sym} — {name}" for sym, name in preset_options]
        selected_label = st.selectbox(
            "Select Instrument",
            options=preset_labels,
            key="preset_instrument_select",
        )
        if st.button("Load Selected Preset", width="stretch"):
            chosen_sym = selected_label.split(" — ", 1)[0]
            _set_active_ticker(chosen_sym)
            st.rerun()

        # Quick Watchlist Switcher
        st.markdown('<div class="sidebar-section-title">Watchlist Quick Switch</div>', unsafe_allow_html=True)
        if watchlist:
            cols = st.columns(2)
            for idx, sym in enumerate(watchlist):
                is_active = sym == st.session_state["active_ticker"]
                btn_type = "primary" if is_active else "secondary"
                if cols[idx % 2].button(
                    sym,
                    key=f"sb_wl_{sym}",
                    type=btn_type,
                    width="stretch",
                ):
                    _set_active_ticker(sym)
                    st.rerun()
        else:
            st.info("Your watchlist is empty. Add stocks from the Watchlist tab.")

        # Auto-Refresh & Data Sync Controls
        st.markdown('<div class="sidebar-section-title">Data Refresh Settings</div>', unsafe_allow_html=True)
        refresh_label = st.selectbox(
            "Auto-Refresh Interval",
            options=list(REFRESH_INTERVALS.keys()),
            key="refresh_label",
        )
        refresh_seconds = REFRESH_INTERVALS[refresh_label]

        if st.button("Refresh Market Data Now", width="stretch"):
            clear_market_caches()
            st.session_state["last_auto_tick"] = time.time()
            st.rerun()

        st.caption(
            "Market quotes are sourced directly via Yahoo Finance (`yfinance`). "
            "No simulated prices are generated. Exchange feeds may be delayed per market rules."
        )
        return refresh_seconds


def _render_market_pulse_strip(snapshots: list[dict[str, Any]], active_ticker: str) -> None:
    """Render compact horizontal watchlist ticker tape at top of workspace."""
    valid_snaps = [s for s in snapshots if s.get("valid")]
    if not valid_snaps:
        return

    chips: list[str] = []
    for snap in valid_snaps:
        sym = snap["ticker"]
        curr = snap.get("currency")
        price_txt = format_price(snap.get("current_price"), curr)
        chg_pct = snap.get("change_pct")
        if chg_pct is None:
            pct_txt, pct_cls = "N/A", "tape-neutral"
        elif chg_pct > 0:
            pct_txt, pct_cls = f"▲ {chg_pct:+.2f}%", "tape-bull"
        elif chg_pct < 0:
            pct_txt, pct_cls = f"▼ {chg_pct:+.2f}%", "tape-bear"
        else:
            pct_txt, pct_cls = "◆ 0.00%", "tape-neutral"

        active_cls = " tape-chip-active" if sym == active_ticker else ""
        chips.append(
            f'<div class="tape-chip{active_cls}">'
            f'<span class="tape-sym">{html.escape(sym)}</span>'
            f'<span class="tape-price">{html.escape(price_txt)}</span>'
            f'<span class="{pct_cls}">{html.escape(pct_txt)}</span>'
            f"</div>"
        )
    st.markdown(f'<div class="ticker-tape">{"".join(chips)}</div>', unsafe_allow_html=True)


def _render_hero_header(
    overview: dict[str, Any],
    trend: dict[str, Any],
    watchlist: list[str],
) -> None:
    """Render top asset banner with price, delta pill, trend badge, fundamentals, and freshness metadata."""
    ticker = overview["ticker"]
    currency = overview.get("currency")
    name = html.escape(str(overview.get("name") or ticker))
    exchange = html.escape(str(overview.get("exchange") or "Unknown Exchange"))
    sector_parts = [p for p in [overview.get("sector"), overview.get("industry")] if p]
    sector_text = html.escape(" • ".join(sector_parts)) if sector_parts else html.escape(
        str(overview.get("quote_type") or "Equities").title()
    )

    price_str = html.escape(format_price(overview.get("current_price"), currency))
    change = overview.get("change")
    change_pct = overview.get("change_pct")
    if change is not None and change_pct is not None:
        chg_str = _format_signed_price_change(change, currency, with_arrow=True)
        delta_text = f"{chg_str} ({change_pct:+.2f}%)"
    else:
        delta_text = "◆ Daily Change N/A"

    delta_cls = _sentiment_class(change)

    direction = trend.get("direction", "neutral")
    regime = html.escape(str(trend.get("regime", "Neutral")))
    trend_cls = (
        "delta-bull"
        if direction == "bullish"
        else ("delta-bear" if direction == "bearish" else "delta-neutral")
    )
    trend_arrow = "▲" if direction == "bullish" else ("▼" if direction == "bearish" else "◆")

    status_label = html.escape(str(overview.get("status_label", "")))
    fetched_at = html.escape(str(overview.get("fetched_at", "")))
    freshness_cls = "freshness-delayed" if overview.get("is_delayed") else "freshness-live"

    st.markdown(
        f"""
        <div class="ticker-hero">
            <div class="ticker-hero-inner">
                <div class="ticker-identity">
                    <div class="ticker-title-row">
                        <h1 class="ticker-name">{name}</h1>
                        <span class="ticker-pill">{html.escape(ticker)}</span>
                        <span class="exchange-pill">{exchange}</span>
                        <span class="delta-badge {trend_cls}">{trend_arrow} {regime}</span>
                    </div>
                    <div class="ticker-meta-row">
                        <span>{sector_text}</span>
                        <span>•</span>
                        <span>Currency: {html.escape(str(currency or 'N/A'))}</span>
                        <span>•</span>
                        <span>Market Cap: {html.escape(format_large_number(overview.get('market_cap'), currency))}</span>
                    </div>
                </div>
                <div class="ticker-price-block">
                    <div class="hero-price">{price_str}</div>
                    <div class="delta-badge {delta_cls}">{html.escape(delta_text)}</div>
                </div>
            </div>
            <div class="freshness-bar">
                <span class="{freshness_cls}">● {status_label}</span>
                <span>Last updated: {fetched_at}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compact Valuation & Risk Fundamentals strip when available
    fund_items: list[str] = []
    if overview.get("pe_ratio") is not None:
        fund_items.append(f'<span class="fund-pill">Trailing P/E: <strong>{overview["pe_ratio"]:.2f}</strong></span>')
    if overview.get("forward_pe") is not None:
        fund_items.append(f'<span class="fund-pill">Forward P/E: <strong>{overview["forward_pe"]:.2f}</strong></span>')
    if overview.get("eps") is not None:
        fund_items.append(
            f'<span class="fund-pill">EPS (TTM): <strong>{html.escape(format_price(overview["eps"], currency))}</strong></span>'
        )
    if overview.get("dividend_yield") is not None:
        fund_items.append(f'<span class="fund-pill">Div Yield: <strong>{overview["dividend_yield"]:.2f}%</strong></span>')
    if overview.get("beta") is not None:
        fund_items.append(f'<span class="fund-pill">Beta: <strong>{overview["beta"]:.2f}</strong></span>')
    if fund_items:
        st.markdown(f'<div class="fund-row">{"".join(fund_items)}</div>', unsafe_allow_html=True)

    # Inline Watchlist toggle action for current ticker + optional Company Profile expander
    in_watchlist = ticker in watchlist
    col_wl, col_about = st.columns([1.5, 4.5])
    with col_wl:
        if in_watchlist:
            if st.button(f"✓ In Watchlist — Remove {ticker}", key="hero_wl_remove", width="stretch"):
                ok, msg, _ = remove_from_watchlist(ticker)
                st.session_state["watchlist_feedback"] = (ok, msg)
                st.rerun(scope="app")
        else:
            if st.button(f"+ Add {ticker} to Watchlist", key="hero_wl_add", type="primary", width="stretch"):
                ok, msg, _ = add_to_watchlist(ticker)
                st.session_state["watchlist_feedback"] = (ok, msg)
                st.rerun(scope="app")

    summary_text = overview.get("business_summary")
    if summary_text:
        with col_about:
            with st.expander(f"About {overview.get('name') or ticker}", expanded=False):
                st.write(summary_text)

    if st.session_state.get("watchlist_feedback"):
        ok, msg = st.session_state["watchlist_feedback"]
        if ok:
            st.success(msg)
        else:
            st.warning(msg)
        st.session_state["watchlist_feedback"] = None


def _render_market_overview_cards(overview: dict[str, Any]) -> None:
    """Render responsive 6-card Market Overview grid."""
    currency = overview.get("currency")
    curr_price = overview.get("current_price")
    prev_close = overview.get("previous_close")
    open_price = overview.get("open")
    change = overview.get("change")
    change_pct = overview.get("change_pct")
    day_low = overview.get("day_low")
    day_high = overview.get("day_high")
    volume = overview.get("volume")
    avg_vol = overview.get("avg_volume_10d")
    w52_low = overview.get("week_52_low")
    w52_high = overview.get("week_52_high")

    day_pos = _compute_range_pct(curr_price, day_low, day_high)
    w52_pos = _compute_range_pct(curr_price, w52_low, w52_high)

    chg_val_cls = "kpi-value-bull" if (change or 0) > 0 else ("kpi-value-bear" if (change or 0) < 0 else "")
    if change is not None and change_pct is not None:
        chg_display = _format_signed_price_change(change, currency, with_arrow=True)
        chg_pct_display = f"{change_pct:+.2f}% vs prev close"
    else:
        chg_display = "N/A"
        chg_pct_display = "Previous close unavailable"

    day_range_text = (
        f"{format_price(day_low, currency)} – {format_price(day_high, currency)}"
        if day_low is not None and day_high is not None
        else "N/A"
    )
    w52_range_text = (
        f"{format_price(w52_low, currency)} – {format_price(w52_high, currency)}"
        if w52_low is not None and w52_high is not None
        else "N/A"
    )

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Current Price</div>
                <div class="kpi-value">{html.escape(format_price(curr_price, currency))}</div>
                <div class="kpi-sub">Session Open: {html.escape(format_price(open_price, currency))}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Daily Change</div>
                <div class="kpi-value {chg_val_cls}">{html.escape(chg_display)}</div>
                <div class="kpi-sub">{html.escape(chg_pct_display)}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Previous Close</div>
                <div class="kpi-value">{html.escape(format_price(prev_close, currency))}</div>
                <div class="kpi-sub">Official Prior Session</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Day High / Low</div>
                <div class="kpi-value" style="font-size:0.98rem;">{html.escape(day_range_text)}</div>
                <div class="range-track"><div class="range-fill" style="width:{day_pos:.1f}%;"></div></div>
                <div class="kpi-sub">Intraday Range ({day_pos:.0f}% pos)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Trading Volume</div>
                <div class="kpi-value">{html.escape(format_volume(volume))}</div>
                <div class="kpi-sub">10D Avg: {html.escape(format_volume(avg_vol))}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">52-Week High / Low</div>
                <div class="kpi-value" style="font-size:0.98rem;">{html.escape(w52_range_text)}</div>
                <div class="range-track"><div class="range-fill" style="width:{w52_pos:.1f}%;"></div></div>
                <div class="kpi-sub">52W Position ({w52_pos:.0f}% pos)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_charts_tab(
    overview: dict[str, Any],
    chart_payload: dict[str, Any],
    tech_summary: dict[str, Any],
    trend: dict[str, Any],
) -> None:
    """Render Interactive Stock Charts tab with timeframe, chart mode, SMAs, and Volume."""
    ticker = overview["ticker"]
    currency = overview.get("currency")

    ctrl_col1, ctrl_col2 = st.columns([2.4, 1.3])
    with ctrl_col1:
        selected_range = st.segmented_control(
            "Timeframe",
            options=DATE_RANGES,
            key="date_range",
            required=True,
            width="stretch",
        )
    with ctrl_col2:
        selected_type = st.segmented_control(
            "Chart Type",
            options=["Candlestick", "Price Line"],
            key="chart_type",
            required=True,
            width="stretch",
        )

    ov_cols = st.columns(5)
    show_sma_20 = ov_cols[0].checkbox("SMA 20", key="show_sma_20")
    show_sma_50 = ov_cols[1].checkbox("SMA 50", key="show_sma_50")
    show_sma_200 = ov_cols[2].checkbox("SMA 200", key="show_sma_200")
    show_bb = ov_cols[3].checkbox("Bollinger Bands", key="show_bb")
    show_volume = ov_cols[4].checkbox("Volume Bars", key="show_volume")

    # Re-fetch slice if user changed segmented control during this run
    active_range = selected_range or "6M"
    active_chart_type = selected_type or "Candlestick"
    if active_range != chart_payload.get("requested_range"):
        chart_payload = fetch_chart_and_daily_data(ticker, active_range)

    chart_df = chart_payload.get("chart_df", pd.DataFrame())
    if chart_df.empty:
        st.warning(chart_payload.get("error") or f"No chart bars available for {ticker} ({active_range}).")
        return

    # Selected Period Summary Bar
    start_close = float(chart_df["Close"].iloc[0])
    end_close = float(chart_df["Close"].iloc[-1])
    period_ret = ((end_close - start_close) / start_close) * 100.0 if start_close != 0 else None
    period_high = float(chart_df["High"].max())
    period_low = float(chart_df["Low"].min())
    period_avg_vol = float(chart_df["Volume"].mean()) if "Volume" in chart_df.columns else None
    ret_color_cls = "kpi-value-bull" if (period_ret or 0) > 0 else ("kpi-value-bear" if (period_ret or 0) < 0 else "")

    st.markdown(
        f"""
        <div class="period-stats-bar">
            <div class="period-stat-pill">
                <div class="period-stat-label">{html.escape(active_range)} Period Return</div>
                <div class="period-stat-val {ret_color_cls}">{html.escape(_format_signed_pct(period_ret))}</div>
            </div>
            <div class="period-stat-pill">
                <div class="period-stat-label">{html.escape(active_range)} High</div>
                <div class="period-stat-val">{html.escape(format_price(period_high, currency))}</div>
            </div>
            <div class="period-stat-pill">
                <div class="period-stat-label">{html.escape(active_range)} Low</div>
                <div class="period-stat-val">{html.escape(format_price(period_low, currency))}</div>
            </div>
            <div class="period-stat-pill">
                <div class="period-stat-label">Avg Bar Volume</div>
                <div class="period-stat-val">{html.escape(format_volume(period_avg_vol) if period_avg_vol and period_avg_vol > 0 else 'N/A')}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig = create_price_volume_chart(
        df=chart_df,
        symbol=ticker,
        chart_type=active_chart_type,
        date_range=active_range,
        currency=currency,
        show_sma_20=show_sma_20,
        show_sma_50=show_sma_50,
        show_sma_200=show_sma_200,
        show_volume=show_volume,
        show_bb=show_bb,
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    resolution = chart_payload.get("resolution", "Daily")
    note = chart_payload.get("chart_note")
    note_suffix = f" — {note}" if note else ""
    st.markdown(
        f'<div class="chart-toolbar-note">Resolution: <strong>{html.escape(resolution)}</strong> '
        f'• {len(chart_df):,} bars displayed{html.escape(note_suffix)}</div>',
        unsafe_allow_html=True,
    )

    # Compact Technical Quick-Strip below chart
    if tech_summary.get("available"):
        rsi_val = tech_summary.get("rsi_14")
        vol_val = tech_summary.get("annualized_volatility_pct")
        sma_20_val = tech_summary.get("sma_20")
        sma_50_val = tech_summary.get("sma_50")

        rsi_str = f"{rsi_val:.1f}" if rsi_val is not None else "N/A"
        vol_str = f"{vol_val:.1f}%" if vol_val is not None else "N/A"

        st.markdown(
            f"""
            <div class="kpi-grid" style="margin-top:0.5rem;">
                <div class="kpi-card">
                    <div class="kpi-label">MA Trend Posture</div>
                    <div class="kpi-value" style="font-size:1.05rem;">{html.escape(str(trend.get('regime', 'N/A')))}</div>
                    <div class="kpi-sub">Score: {trend.get('score', 50)} / 100</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">RSI (14-Day)</div>
                    <div class="kpi-value">{html.escape(rsi_str)}</div>
                    <div class="kpi-sub">{html.escape(str(tech_summary.get('rsi_label', 'N/A')))}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">MACD Signal</div>
                    <div class="kpi-value" style="font-size:1.02rem;">{html.escape(str(tech_summary.get('macd_label', 'N/A')))}</div>
                    <div class="kpi-sub">SMA 20: {html.escape(format_price(sma_20_val, currency))} • SMA 50: {html.escape(format_price(sma_50_val, currency))}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Annualized Volatility</div>
                    <div class="kpi-value">{html.escape(vol_str)}</div>
                    <div class="kpi-sub">Trailing 1Y realized std dev</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_technical_analysis_tab(
    overview: dict[str, Any],
    daily_df: pd.DataFrame,
    tech_summary: dict[str, Any],
) -> None:
    """Render RSI, MACD, 20D/50D SMAs, Daily Returns, and Volatility analysis."""
    ticker = overview["ticker"]
    currency = overview.get("currency")

    if not tech_summary.get("available") or daily_df.empty:
        st.warning("Insufficient historical daily data to compute technical indicators.")
        return

    latest_close = tech_summary.get("latest_close")
    sma_20 = tech_summary.get("sma_20")
    sma_50 = tech_summary.get("sma_50")
    sma_200 = tech_summary.get("sma_200")
    rsi_14 = tech_summary.get("rsi_14")
    macd_val = tech_summary.get("macd")
    macd_sig = tech_summary.get("macd_signal")
    latest_ret = tech_summary.get("latest_daily_return_pct")
    daily_vol = tech_summary.get("daily_volatility_pct")
    ann_vol = tech_summary.get("annualized_volatility_pct")
    roll_20_vol = tech_summary.get("rolling_20d_volatility_pct")

    def _vs_sma_sub(sma_v: float | None) -> str:
        if latest_close is None or sma_v is None or sma_v == 0:
            return "Need more trading history"
        diff_pct = ((latest_close - sma_v) / sma_v) * 100.0
        return f"Price is {diff_pct:+.2f}% vs average"

    ret_cls = "kpi-value-bull" if (latest_ret or 0) > 0 else ("kpi-value-bear" if (latest_ret or 0) < 0 else "")

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">RSI (14-Day)</div>
                <div class="kpi-value">{f"{rsi_14:.2f}" if rsi_14 is not None else "N/A"}</div>
                <div class="kpi-sub">{html.escape(str(tech_summary.get('rsi_label', 'N/A')))}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">MACD (12, 26, 9)</div>
                <div class="kpi-value">{f"{macd_val:.3f}" if macd_val is not None else "N/A"}</div>
                <div class="kpi-sub">Signal: {f"{macd_sig:.3f}" if macd_sig is not None else "N/A"} • {html.escape(str(tech_summary.get('macd_label', '')))}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">20-Day SMA</div>
                <div class="kpi-value">{html.escape(format_price(sma_20, currency))}</div>
                <div class="kpi-sub">{html.escape(_vs_sma_sub(sma_20))}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">50-Day SMA</div>
                <div class="kpi-value">{html.escape(format_price(sma_50, currency))}</div>
                <div class="kpi-sub">{html.escape(_vs_sma_sub(sma_50))}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Latest Daily Return</div>
                <div class="kpi-value {ret_cls}">{html.escape(_format_signed_pct(latest_ret))}</div>
                <div class="kpi-sub">200D SMA: {html.escape(format_price(sma_200, currency))}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Volatility (Ann. / Daily)</div>
                <div class="kpi-value">{f"{ann_vol:.2f}%" if ann_vol is not None else "N/A"}</div>
                <div class="kpi-sub">Daily σ: {f"{daily_vol:.2f}%" if daily_vol is not None else "N/A"} • 20D: {f"{roll_20_vol:.1f}%" if roll_20_vol is not None else "N/A"}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Oscillator window selector
    osc_window = st.segmented_control(
        "Indicator Chart Horizon",
        options=["3M", "6M", "1Y", "2Y"],
        default="6M",
        required=True,
        key="tech_osc_horizon",
    )
    days_map = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504}
    bars = days_map.get(osc_window or "6M", 126)
    osc_df = daily_df.tail(bars)

    col_rsi, col_macd = st.columns(2)
    with col_rsi:
        st.plotly_chart(
            create_rsi_chart(osc_df, ticker, date_range=osc_window or "6M"),
            width="stretch",
            config={"displaylogo": False},
        )
    with col_macd:
        st.plotly_chart(
            create_macd_chart(osc_df, ticker, date_range=osc_window or "6M"),
            width="stretch",
            config={"displaylogo": False},
        )

    st.plotly_chart(
        create_returns_volatility_chart(daily_df, ticker, lookback_bars=bars),
        width="stretch",
        config={"displaylogo": False},
    )

    # Recent Daily OHLCV + Indicator Table & CSV Export
    st.subheader("Recent Trading Sessions & Indicator Values")
    recent = daily_df.tail(30).copy().sort_index(ascending=False)
    display_cols = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily_Return_Pct",
        "SMA_20",
        "SMA_50",
        "RSI",
        "MACD",
    ]
    available_cols = [c for c in display_cols if c in recent.columns]
    table_df = recent[available_cols].copy()
    table_df.index = table_df.index.strftime("%Y-%m-%d")
    table_df.index.name = "Date"

    rename_map = {
        "Daily_Return_Pct": "Daily Return (%)",
        "SMA_20": "SMA 20",
        "SMA_50": "SMA 50",
        "RSI": "RSI (14)",
    }
    table_df = table_df.rename(columns=rename_map)

    st.dataframe(
        table_df.style.format(
            {
                "Open": "{:,.2f}",
                "High": "{:,.2f}",
                "Low": "{:,.2f}",
                "Close": "{:,.2f}",
                "Volume": "{:,.0f}",
                "Daily Return (%)": "{:+.2f}%",
                "SMA 20": "{:,.2f}",
                "SMA 50": "{:,.2f}",
                "RSI (14)": "{:.2f}",
                "MACD": "{:.3f}",
            },
            na_rep="—",
        ),
        width="stretch",
    )

    csv_bytes = table_df.to_csv().encode("utf-8")
    st.download_button(
        label=f"Download {ticker} Technical Data (CSV)",
        data=csv_bytes,
        file_name=f"{ticker.replace('^', '')}_technical_data.csv",
        mime="text/csv",
    )

    with st.expander("Technical Indicators Methodology & Formula Reference", expanded=False):
        st.markdown(
            """
            - **Simple Moving Average (`SMA 20`, `SMA 50`, `SMA 200`)**: Arithmetic mean of closing prices over the trailing *N* trading sessions, used to identify short-, medium-, and long-term trend direction.
            - **Bollinger Bands (`20, 2σ`)**: `SMA 20 ± 2 × σ₂₀`, framing dynamic volatility channels around price action.
            - **Wilder's RSI (`14`)**: `100 - 100 / (1 + RS)` using Wilder exponential smoothing (`α = 1/14`). Readings `>= 70` indicate overbought conditions; `<= 30` indicate oversold conditions.
            - **MACD (`12, 26, 9`)**: `EMA(12) - EMA(26)` paired with a 9-day EMA Signal line and Histogram (`MACD - Signal`) to detect momentum shifts and crossovers.
            - **Annualized Realized Volatility**: Sample standard deviation (`ddof=1`) of trailing daily percentage returns scaled by `√252` trading days per year.
            """
        )


def _render_watchlist_tab(watchlist: list[str], snapshots: list[dict[str, Any]]) -> None:
    """Render persisted Watchlist manager, live prices table, and quick actions."""
    st.subheader("Manage Watchlist")
    with st.form("watchlist_add_form", clear_on_submit=True):
        c_input, c_btn = st.columns([3.5, 1.2])
        with c_input:
            new_symbol = st.text_input(
                "Add Ticker to Watchlist",
                placeholder="Enter symbol e.g. NVDA, HDFCBANK.NS, RELIANCE.BO",
                label_visibility="collapsed",
            )
        with c_btn:
            add_clicked = st.form_submit_button("+ Add Stock", type="primary", width="stretch")

        if add_clicked:
            ok, msg, _ = add_to_watchlist(new_symbol)
            st.session_state["watchlist_feedback"] = (ok, msg)
            st.rerun(scope="app")

    if not watchlist:
        st.info("Your watchlist is currently empty. Add US or Indian tickers above to track them.")
        if st.button("Restore Default Watchlist", key="wl_restore_empty"):
            ok, msg, _ = reset_watchlist()
            st.session_state["watchlist_feedback"] = (ok, msg)
            st.rerun(scope="app")
        return

    # Summary Dataframe
    rows: list[dict[str, Any]] = []
    for snap in snapshots:
        sym = snap.get("ticker", "N/A")
        if snap.get("valid"):
            curr = snap.get("currency")
            chg_pct = snap.get("change_pct")
            chg_val = snap.get("change")
            rows.append(
                {
                    "Ticker": sym,
                    "Company": snap.get("name", sym),
                    "Exchange": snap.get("exchange") or "—",
                    "Currency": curr or "—",
                    "Price": format_price(snap.get("current_price"), curr),
                    "Daily Change": _format_signed_price_change(chg_val, curr),
                    "Change %": chg_pct,
                    "Day High": format_price(snap.get("day_high"), curr),
                    "Day Low": format_price(snap.get("day_low"), curr),
                    "Volume": format_volume(snap.get("volume")),
                    "Feed Status": "Delayed" if snap.get("is_delayed") else (snap.get("market_state") or "Latest"),
                }
            )
        else:
            rows.append(
                {
                    "Ticker": sym,
                    "Company": "Unavailable",
                    "Exchange": "—",
                    "Currency": "—",
                    "Price": "N/A",
                    "Daily Change": "N/A",
                    "Change %": None,
                    "Day High": "N/A",
                    "Day Low": "N/A",
                    "Volume": "N/A",
                    "Feed Status": "Error / Unavailable",
                }
            )

    wl_df = pd.DataFrame(rows)

    def _color_change(val: Any) -> str:
        if pd.isna(val):
            return "color: #94a3b8;"
        try:
            num = float(val)
        except (TypeError, ValueError):
            return ""
        if num > 0:
            return "color: #22c55e; font-weight: 600;"
        if num < 0:
            return "color: #ff5a65; font-weight: 600;"
        return "color: #cbd5e1;"

    styled_wl = wl_df.style.map(_color_change, subset=["Change %"]).format(
        {"Change %": lambda v: "N/A" if pd.isna(v) else f"{'▲' if v > 0 else ('▼' if v < 0 else '◆')} {v:+.2f}%"}
    )
    st.dataframe(styled_wl, hide_index=True, width="stretch")

    wl_act_col1, wl_act_col2, _ = st.columns([1.4, 1.4, 3.2])
    with wl_act_col1:
        wl_csv = wl_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Watchlist (CSV)",
            data=wl_csv,
            file_name="watchlist_snapshot.csv",
            mime="text/csv",
            width="stretch",
        )
    with wl_act_col2:
        if st.button("Restore Default Watchlist", key="wl_restore_defaults", width="stretch"):
            ok, msg, _ = reset_watchlist()
            st.session_state["watchlist_feedback"] = (ok, msg)
            st.rerun(scope="app")

    st.markdown("#### Quick Actions (Inspect or Remove)")
    for snap in snapshots:
        sym = snap.get("ticker", "")
        if not sym:
            continue
        is_valid = snap.get("valid", False)
        curr = snap.get("currency")
        price_txt = format_price(snap.get("current_price"), curr) if is_valid else "Unavailable"
        chg_pct = snap.get("change_pct") if is_valid else None
        pct_txt = _format_signed_pct(chg_pct)
        pct_cls = _sentiment_class(chg_pct)
        comp_name = html.escape(str(snap.get("name") or sym))

        c_info, c_inspect, c_del = st.columns([3.8, 1.0, 0.9])
        with c_info:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;justify-content:space-between;gap:0.75rem;
                            padding:0.45rem 0.75rem;background:#0d1424;border:1px solid #1e2d4a;border-radius:0.55rem;">
                    <div>
                        <strong style="color:#f1f5f9;">{html.escape(sym)}</strong>
                        <span style="color:#94a3b8;font-size:0.84rem;margin-left:0.5rem;">{comp_name}</span>
                    </div>
                    <div style="display:flex;align-items:center;gap:0.65rem;font-variant-numeric:tabular-nums;">
                        <span style="color:#f1f5f9;font-weight:600;">{html.escape(price_txt)}</span>
                        <span class="delta-badge {pct_cls}" style="padding:0.12rem 0.5rem;font-size:0.78rem;">{html.escape(pct_txt)}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_inspect:
            if st.button("Analyze", key=f"wl_go_{sym}", width="stretch"):
                _set_active_ticker(sym)
                st.rerun(scope="app")
        with c_del:
            if st.button("Remove", key=f"wl_rm_{sym}", width="stretch"):
                ok, msg, _ = remove_from_watchlist(sym)
                st.session_state["watchlist_feedback"] = (ok, msg)
                st.rerun(scope="app")


def _render_insights_tab(
    overview: dict[str, Any],
    tech_summary: dict[str, Any],
    trend: dict[str, Any],
    snapshots: list[dict[str, Any]],
) -> None:
    """Render Moving-Average Trend Insights, Performance Summary, and Best/Worst Watchlist Movers."""
    ticker = overview["ticker"]
    currency = overview.get("currency")
    direction = trend.get("direction", "neutral")
    badge_cls = (
        "delta-bull"
        if direction == "bullish"
        else ("delta-bear" if direction == "bearish" else "delta-neutral")
    )
    arrow = "▲" if direction == "bullish" else ("▼" if direction == "bearish" else "◆")

    score = int(trend.get("score", 50))
    score_color = "#22c55e" if score >= 58 else ("#ff5a65" if score <= 42 else "#fbbf24")

    st.markdown(
        f"""
        <div class="insight-panel">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.6rem;margin-bottom:0.55rem;">
                <div>
                    <span class="kpi-label">Technical Trend Diagnosis — {html.escape(ticker)}</span>
                    <h3 style="margin:0.15rem 0 0 0;font-size:1.18rem;color:#f1f5f9;">{html.escape(str(trend.get('regime', 'Neutral')))}</h3>
                </div>
                <span class="delta-badge {badge_cls}">{arrow} Trend Score: {score} / 100</span>
            </div>
            <p>{html.escape(str(trend.get('narrative', '')))}</p>
            <div class="score-track"><div class="score-fill" style="width:{score}%;background:{score_color};"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    signals = trend.get("signals", [])
    if signals:
        signal_cards = []
        for sig in signals:
            s_cls = "delta-bull" if sig["sentiment"] == "bull" else "delta-bear"
            s_arrow = "▲" if sig["sentiment"] == "bull" else "▼"
            signal_cards.append(
                f"""
                <div class="signal-item">
                    <div class="signal-header">
                        <span class="signal-title">{html.escape(sig['label'])}</span>
                        <span class="delta-badge {s_cls}" style="padding:0.1rem 0.45rem;font-size:0.74rem;">{s_arrow} {html.escape(sig['status'])}</span>
                    </div>
                    <div class="signal-detail">{html.escape(sig['detail'])}</div>
                </div>
                """
            )
        st.markdown(f'<div class="signal-grid">{"".join(signal_cards)}</div>', unsafe_allow_html=True)

    # Stock Performance Summary across horizons
    st.subheader(f"{ticker} Performance Summary")
    if tech_summary.get("available"):
        period_returns: dict[str, float | None] = tech_summary.get("period_returns", {})
        max_dd = tech_summary.get("max_drawdown_1y_pct")

        perf_cards: list[str] = []
        for horizon in ["1W", "1M", "3M", "6M", "YTD", "1Y"]:
            val = period_returns.get(horizon)
            v_cls = "kpi-value-bull" if (val or 0) > 0 else ("kpi-value-bear" if (val or 0) < 0 else "")
            perf_cards.append(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{horizon} Return</div>
                    <div class="kpi-value {v_cls}">{html.escape(_format_signed_pct(val))}</div>
                    <div class="kpi-sub">Historical close-to-close</div>
                </div>
                """
            )
        dd_text = f"{max_dd:.2f}%" if max_dd is not None else "N/A"
        perf_cards.append(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">1Y Max Drawdown</div>
                <div class="kpi-value kpi-value-bear">{html.escape(dd_text)}</div>
                <div class="kpi-sub">Peak-to-trough decline</div>
            </div>
            """
        )
        st.markdown(f'<div class="kpi-grid">{"".join(perf_cards)}</div>', unsafe_allow_html=True)
    else:
        st.info("Performance history unavailable for this instrument.")

    # Best & Worst Performing Stocks in Watchlist
    st.subheader("Watchlist Leaders & Laggards")
    valid_snaps = [
        s for s in snapshots if s.get("valid") and s.get("change_pct") is not None
    ]
    if not valid_snaps:
        st.info("Add stocks to your watchlist with available daily quotes to compare top gainers and losers.")
        return

    best = max(valid_snaps, key=lambda x: float(x["change_pct"]))
    worst = min(valid_snaps, key=lambda x: float(x["change_pct"]))

    best_pct = float(best["change_pct"])
    worst_pct = float(worst["change_pct"])
    best_card_cls = "mover-card-bull" if best_pct >= 0 else "mover-card-bear"
    worst_card_cls = "mover-card-bear" if worst_pct < 0 else "mover-card-bull"

    st.markdown(
        f"""
        <div class="mover-grid">
            <div class="mover-card {best_card_cls}">
                <div class="kpi-label">Best Performing in Watchlist</div>
                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:0.35rem;gap:0.5rem;">
                    <div>
                        <div style="font-size:1.25rem;font-weight:700;color:#f1f5f9;">{html.escape(best['ticker'])}</div>
                        <div style="font-size:0.82rem;color:#94a3b8;">{html.escape(str(best.get('name', '')))}</div>
                    </div>
                    <div style="text-align:right;font-variant-numeric:tabular-nums;">
                        <div style="font-size:1.15rem;font-weight:700;color:#f1f5f9;">{html.escape(format_price(best.get('current_price'), best.get('currency')))}</div>
                        <span class="delta-badge {_sentiment_class(best_pct)}">{html.escape(_format_signed_pct(best_pct))}</span>
                    </div>
                </div>
            </div>
            <div class="mover-card {worst_card_cls}">
                <div class="kpi-label">Worst Performing in Watchlist</div>
                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:0.35rem;gap:0.5rem;">
                    <div>
                        <div style="font-size:1.25rem;font-weight:700;color:#f1f5f9;">{html.escape(worst['ticker'])}</div>
                        <div style="font-size:0.82rem;color:#94a3b8;">{html.escape(str(worst.get('name', '')))}</div>
                    </div>
                    <div style="text-align:right;font-variant-numeric:tabular-nums;">
                        <div style="font-size:1.15rem;font-weight:700;color:#f1f5f9;">{html.escape(format_price(worst.get('current_price'), worst.get('currency')))}</div>
                        <span class="delta-badge {_sentiment_class(worst_pct)}">{html.escape(_format_signed_pct(worst_pct))}</span>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.plotly_chart(
        create_watchlist_performance_chart(valid_snaps),
        width="stretch",
        config={"displaylogo": False},
    )


def _render_compare_tab(active_ticker: str, watchlist: list[str]) -> None:
    """Render side-by-side multi-stock normalized return comparison and metrics table."""
    st.subheader("Multi-Stock Performance & Risk Comparison")
    st.caption(
        "Compare normalized cumulative returns (rebased to 0% at the start of the selected horizon) "
        "across US and Indian equities regardless of currency or share price."
    )

    popular_syms = [sym for group in POPULAR_TICKERS.values() for sym, _ in group]
    options: list[str] = []
    for sym in [active_ticker] + watchlist + popular_syms:
        if sym and sym not in options:
            options.append(sym)

    default_selection = [s for s in ([active_ticker] + [w for w in watchlist if w != active_ticker])[:3] if s in options]
    if "compare_tickers" not in st.session_state:
        st.session_state["compare_tickers"] = default_selection
    else:
        # Ensure any custom tickers previously added remain in options
        for sym in st.session_state["compare_tickers"]:
            if sym not in options:
                options.append(sym)

    c_sel, c_custom, c_horizon = st.columns([2.4, 1.4, 1.4])
    with c_sel:
        selected = st.multiselect(
            "Select Instruments (up to 5)",
            options=options,
            max_selections=5,
            key="compare_tickers",
        )
    with c_custom:
        custom_raw = st.text_input(
            "Add Custom Tickers (comma-separated)",
            placeholder="e.g. NVDA, ^NSEI",
            key="compare_custom_input",
        )
    with c_horizon:
        horizon = st.segmented_control(
            "Comparison Horizon",
            options=["1M", "3M", "6M", "1Y", "5Y"],
            default="6M",
            required=True,
            key="compare_horizon",
            width="stretch",
        )

    symbols_to_compare: list[str] = list(selected)
    invalid_inputs: list[str] = []
    if custom_raw.strip():
        for part in custom_raw.split(","):
            ok, norm, err = validate_ticker(part)
            if ok:
                if norm not in symbols_to_compare and len(symbols_to_compare) < 5:
                    symbols_to_compare.append(norm)
            elif part.strip():
                invalid_inputs.append(err)

    for err_msg in invalid_inputs:
        st.warning(err_msg)

    if not symbols_to_compare:
        st.info("Select at least one ticker above to view the normalized comparison chart.")
        return

    with st.spinner("Comparing selected instruments..."):
        comp_items = fetch_comparison_data(tuple(symbols_to_compare), horizon=horizon or "6M")

    failed = [item for item in comp_items if not item.get("valid")]
    for item in failed:
        st.warning(item.get("error") or f"Could not load comparison data for '{item.get('ticker')}'.")

    valid_items = [item for item in comp_items if item.get("valid")]
    if not valid_items:
        return

    st.plotly_chart(
        create_comparison_chart(valid_items, horizon=horizon or "6M"),
        width="stretch",
        config={"displaylogo": False},
    )

    comp_rows: list[dict[str, Any]] = []
    for item in valid_items:
        ov = item["overview"]
        curr = ov.get("currency")
        comp_rows.append(
            {
                "Ticker": item["ticker"],
                "Company": ov.get("name") or item["ticker"],
                "Currency": curr or "—",
                "Price": format_price(ov.get("current_price"), curr),
                "Day Change %": ov.get("change_pct"),
                f"{horizon or '6M'} Return %": item.get("period_return_pct"),
                "Ann. Volatility": (
                    f"{item['annualized_volatility_pct']:.1f}%"
                    if item.get("annualized_volatility_pct") is not None
                    else "N/A"
                ),
                "RSI (14)": f"{item['rsi_14']:.1f}" if item.get("rsi_14") is not None else "N/A",
                "Market Cap": format_large_number(ov.get("market_cap"), curr),
                "P/E": f"{ov['pe_ratio']:.2f}" if ov.get("pe_ratio") is not None else "N/A",
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    ret_col = f"{horizon or '6M'} Return %"

    def _color_pct(val: Any) -> str:
        if pd.isna(val):
            return "color: #94a3b8;"
        num = float(val)
        if num > 0:
            return "color: #22c55e; font-weight: 600;"
        if num < 0:
            return "color: #ff5a65; font-weight: 600;"
        return "color: #cbd5e1;"

    styled_comp = comp_df.style.map(_color_pct, subset=["Day Change %", ret_col]).format(
        {
            "Day Change %": lambda v: "N/A" if pd.isna(v) else f"{v:+.2f}%",
            ret_col: lambda v: "N/A" if pd.isna(v) else f"{v:+.2f}%",
        }
    )
    st.dataframe(styled_comp, hide_index=True, width="stretch")


def _render_live_dashboard(watchlist: list[str], refresh_seconds: int | None) -> None:
    """Render the main dashboard workspace inside an optional auto-refresh fragment."""
    if refresh_seconds is not None:
        now = time.time()
        if now - st.session_state.get("last_auto_tick", now) >= max(refresh_seconds - 1.0, 5.0):
            clear_market_caches()
            st.session_state["last_auto_tick"] = now

    active_ticker = st.session_state.get("active_ticker") or DEFAULT_TICKER
    date_range = st.session_state.get("date_range") or "6M"

    with st.spinner(f"Loading market data for {active_ticker}..."):
        overview = fetch_stock_overview(active_ticker, include_profile=True)
        watchlist_snapshots = fetch_watchlist_snapshots(watchlist) if watchlist else []

    if watchlist_snapshots:
        _render_market_pulse_strip(watchlist_snapshots, active_ticker)

    if not overview.get("valid"):
        st.error(overview.get("error") or f"Unable to load data for '{active_ticker}'.")
        st.info(
            "Verify the ticker symbol in the sidebar search bar. "
            "US stocks use base tickers (e.g., `AAPL`, `MSFT`, `GOOGL`), "
            "while Indian stocks require `.NS` for NSE (`RELIANCE.NS`, `TCS.NS`) or `.BO` for BSE (`RELIANCE.BO`)."
        )
        if st.button(f"Return to {DEFAULT_TICKER}", type="primary"):
            _set_active_ticker(DEFAULT_TICKER)
            st.rerun(scope="app")

        if watchlist_snapshots:
            st.divider()
            _render_watchlist_tab(watchlist, watchlist_snapshots)
        return

    chart_payload = fetch_chart_and_daily_data(active_ticker, date_range)
    chart_payload["requested_range"] = date_range
    daily_df = chart_payload.get("daily_df", pd.DataFrame())
    tech_summary = compute_technical_summary(daily_df)
    trend = analyze_market_trend(tech_summary)

    _render_hero_header(overview, trend, watchlist)
    _render_market_overview_cards(overview)

    tab_charts, tab_tech, tab_watchlist, tab_insights, tab_compare = st.tabs(
        [
            "📈 Price & Charts",
            "📐 Technical Analysis",
            f"⭐ Watchlist ({len(watchlist)})",
            "💡 Market Insights",
            "⚖️ Compare Stocks",
        ]
    )

    with tab_charts:
        _render_charts_tab(overview, chart_payload, tech_summary, trend)

    with tab_tech:
        _render_technical_analysis_tab(overview, daily_df, tech_summary)

    with tab_watchlist:
        _render_watchlist_tab(watchlist, watchlist_snapshots)

    with tab_insights:
        _render_insights_tab(overview, tech_summary, trend, watchlist_snapshots)

    with tab_compare:
        _render_compare_tab(active_ticker, watchlist)


def main() -> None:
    """Application entrypoint."""
    _inject_custom_css()
    _init_session_state()

    watchlist = load_watchlist()
    refresh_seconds = _render_sidebar(watchlist)

    if refresh_seconds is not None:

        @st.fragment(run_every=refresh_seconds)
        def _auto_refresh_view() -> None:
            current_wl = load_watchlist()
            _render_live_dashboard(current_wl, refresh_seconds)

        _auto_refresh_view()
    else:
        _render_live_dashboard(watchlist, None)


if __name__ == "__main__":
    main()

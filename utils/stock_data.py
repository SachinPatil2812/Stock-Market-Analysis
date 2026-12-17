"""Yahoo Finance market data fetching, caching, formatting, and watchlist persistence."""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from config import (
    CACHE_TTL_INFO_SECONDS,
    CACHE_TTL_INTRADAY_SECONDS,
    CACHE_TTL_PRICE_SECONDS,
    CURRENCY_SYMBOLS,
    DATA_DIR,
    DEFAULT_WATCHLIST,
    POPULAR_TICKERS,
    WATCHLIST_FILE,
)
from utils.indicators import add_technical_indicators

_TICKER_PATTERN = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=&^]{0,19}$")

# Build static lookup of known company names as instant fallback if quoteSummary slows down.
_KNOWN_NAMES: dict[str, str] = {
    sym: name
    for group in POPULAR_TICKERS.values()
    for sym, name in group
}


def validate_ticker(raw_symbol: str) -> tuple[bool, str, str]:
    """Validate and normalize a ticker symbol.

    Returns (is_valid, normalized_symbol, error_message).
    """
    if not raw_symbol or not isinstance(raw_symbol, str):
        return False, "", "Please enter a ticker symbol (e.g., AAPL, MSFT, RELIANCE.NS)."

    cleaned = raw_symbol.strip().upper()
    if not cleaned:
        return False, "", "Please enter a ticker symbol (e.g., AAPL, MSFT, RELIANCE.NS)."

    if not _TICKER_PATTERN.match(cleaned):
        return (
            False,
            cleaned,
            f"Invalid ticker format '{cleaned}'. Use letters, digits, '.', '-', '&', or '^' (e.g., AAPL, RELIANCE.NS, M&M.NS).",
        )
    return True, cleaned, ""


def get_currency_symbol(currency_code: str | None) -> str:
    """Return display symbol for an ISO currency code."""
    if not currency_code:
        return ""
    return CURRENCY_SYMBOLS.get(currency_code.upper(), f"{currency_code.upper()} ")


def format_price(value: float | None, currency: str | None = None, decimals: int = 2) -> str:
    """Format a price with currency symbol, returning 'N/A' if missing."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    symbol = get_currency_symbol(currency)
    return f"{symbol}{value:,.{decimals}f}"


def format_large_number(value: float | int | None, currency: str | None = None) -> str:
    """Format market cap or volume into compact T/B/M/K units."""
    if value is None:
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if np.isnan(num) or np.isinf(num):
        return "N/A"

    prefix = get_currency_symbol(currency) if currency else ""
    abs_num = abs(num)
    sign = "-" if num < 0 else ""
    if abs_num >= 1e12:
        return f"{sign}{prefix}{abs_num / 1e12:.2f}T"
    if abs_num >= 1e9:
        return f"{sign}{prefix}{abs_num / 1e9:.2f}B"
    if abs_num >= 1e6:
        return f"{sign}{prefix}{abs_num / 1e6:.2f}M"
    if abs_num >= 1e3:
        return f"{sign}{prefix}{abs_num / 1e3:.2f}K"
    return f"{sign}{prefix}{abs_num:,.0f}"


def format_volume(value: float | int | None) -> str:
    """Format share trading volume concisely."""
    return format_large_number(value, currency=None)


def _to_float(val: Any) -> float | None:
    """Safely convert numeric values to float or None."""
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if np.isnan(fval) or np.isinf(fval):
        return None
    return fval


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV dataframe columns and datetime index."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [col[0] if isinstance(col, tuple) else col for col in out.columns]

    required = ["Open", "High", "Low", "Close"]
    if not all(col in out.columns for col in required):
        return pd.DataFrame()

    if "Volume" not in out.columns:
        out["Volume"] = 0.0

    keep_cols = ["Open", "High", "Low", "Close", "Volume"]
    out = out[keep_cols].copy()

    for col in keep_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0)

    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, errors="coerce")
        out = out[out.index.notna()]

    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _first_valid(*values: float | None) -> float | None:
    """Return the first value that is not None (preserving valid 0.0 values)."""
    for val in values:
        if val is not None:
            return val
    return None


def _raw_ticker_info(symbol: str) -> dict[str, Any]:
    """Fetch descriptive quote metadata from yfinance without Streamlit cache."""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        if isinstance(info, dict):
            return info
    except Exception:
        pass
    return {}


_FAST_INFO_KEYS = (
    "lastPrice",
    "regularMarketPreviousClose",
    "previousClose",
    "dayHigh",
    "dayLow",
    "open",
    "lastVolume",
    "yearHigh",
    "yearLow",
    "currency",
    "exchange",
    "marketCap",
    "tenDayAverageVolume",
    "quoteType",
)


def _raw_fast_info(symbol: str) -> dict[str, Any]:
    """Safely extract fast_info fields without letting one missing key abort the whole dict."""
    out: dict[str, Any] = {}
    try:
        fi = yf.Ticker(symbol).fast_info
        for key in _FAST_INFO_KEYS:
            try:
                val = fi[key]
                if val is not None:
                    out[key] = val
            except Exception:
                continue
    except Exception:
        pass
    return out


def _raw_daily_history(symbol: str, period: str = "max") -> tuple[pd.DataFrame, str]:
    """Fetch normalized daily OHLCV history without Streamlit cache, with fallback on transient max failures."""
    periods_to_try = [period]
    if period == "max":
        periods_to_try.append("10y")
    elif period == "5y":
        periods_to_try.append("2y")

    for p in periods_to_try:
        try:
            ticker = yf.Ticker(symbol)
            raw = ticker.history(period=p, interval="1d", auto_adjust=True)
            df = _normalize_ohlcv(raw)
            if not df.empty:
                fetched_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
                return df, fetched_at
        except Exception:
            continue
    return pd.DataFrame(), ""


@st.cache_data(ttl=CACHE_TTL_INFO_SECONDS, show_spinner=False)
def _fetch_ticker_info(symbol: str) -> dict[str, Any]:
    """Fetch descriptive quote metadata from yfinance with safe fallback."""
    return _raw_ticker_info(symbol)


@st.cache_data(ttl=CACHE_TTL_PRICE_SECONDS, show_spinner=False)
def _fetch_fast_info(symbol: str) -> dict[str, Any]:
    """Fetch fast quote snapshot from yfinance."""
    return _raw_fast_info(symbol)


@st.cache_data(ttl=CACHE_TTL_PRICE_SECONDS, show_spinner=False)
def _fetch_daily_history_raw(symbol: str, period: str = "max") -> tuple[pd.DataFrame, str]:
    """Fetch normalized daily OHLCV history and return (df, fetched_at_iso)."""
    return _raw_daily_history(symbol, period=period)


@st.cache_data(ttl=CACHE_TTL_INTRADAY_SECONDS, show_spinner=False)
def _fetch_intraday_history_raw(
    symbol: str, period: str, interval: str
) -> tuple[pd.DataFrame, str]:
    """Fetch normalized intraday OHLCV history and return (df, fetched_at_iso)."""
    try:
        ticker = yf.Ticker(symbol)
        raw = ticker.history(period=period, interval=interval, auto_adjust=True)
        df = _normalize_ohlcv(raw)
        fetched_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        return df, fetched_at
    except Exception:
        return pd.DataFrame(), ""


def clear_market_caches() -> None:
    """Clear all cached market data so next read fetches fresh data from Yahoo Finance."""
    _fetch_fast_info.clear()
    _fetch_daily_history_raw.clear()
    _fetch_intraday_history_raw.clear()
    _fetch_ticker_info.clear()
    _fetch_watchlist_snapshots_cached.clear()
    fetch_comparison_data.clear()


def _build_freshness_status(
    market_state: str | None,
    delay_minutes: int | None,
    exchange: str | None,
    last_bar_ts: pd.Timestamp | None,
) -> tuple[str, bool]:
    """Build clear human-readable data delay/availability indicator."""
    state = (market_state or "").upper()
    delay = delay_minutes or 0
    exch_label = f" ({exchange})" if exchange else ""

    bar_str = ""
    if last_bar_ts is not None:
        if last_bar_ts.hour == 0 and last_bar_ts.minute == 0:
            bar_str = last_bar_ts.strftime("%Y-%m-%d")
        else:
            bar_str = last_bar_ts.strftime("%Y-%m-%d %H:%M %Z").strip()

    if state == "REGULAR":
        if delay > 0:
            return f"Delayed {delay} min{exch_label} • Latest bar: {bar_str}", True
        return f"Active Market Session{exch_label} • Latest bar: {bar_str}", False

    if state in {"PRE", "POST", "POSTPOST", "CLOSED"}:
        state_desc = {
            "PRE": "Pre-Market",
            "POST": "After-Hours",
            "POSTPOST": "Market Closed",
            "CLOSED": "Market Closed",
        }[state]
        delay_note = f" • Feed delayed {delay}m" if delay > 0 else ""
        return f"{state_desc}{exch_label}{delay_note} • Latest session: {bar_str}", delay > 0

    if delay > 0:
        return f"Delayed {delay} min{exch_label} • Latest data: {bar_str}", True
    return f"Latest Available Data{exch_label} • Bar: {bar_str}", False


def _assemble_overview(
    symbol: str,
    fast_info: dict[str, Any],
    info: dict[str, Any],
    daily_bars: pd.DataFrame,
    fetched_at: str,
    daily_1y_fallback: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Assemble standardized market overview dictionary from raw quote & history payloads."""
    if daily_bars.empty and not fast_info:
        return {
            "valid": False,
            "ticker": symbol,
            "error": (
                f"No market data found for '{symbol}'. Verify the ticker symbol — "
                "use '.NS' for NSE India (e.g. RELIANCE.NS) or '.BO' for BSE (e.g. TCS.BO)."
            ),
        }

    recent_bars = daily_bars.tail(25) if not daily_bars.empty else pd.DataFrame()

    current_price = _first_valid(
        _to_float(fast_info.get("lastPrice")),
        _to_float(info.get("regularMarketPrice")),
        _to_float(info.get("currentPrice")),
    )
    if current_price is None and not recent_bars.empty:
        current_price = _to_float(recent_bars["Close"].iloc[-1])

    if current_price is None:
        return {
            "valid": False,
            "ticker": symbol,
            "error": f"Price data is currently unavailable for '{symbol}'. Please try again later.",
        }

    previous_close = _first_valid(
        _to_float(fast_info.get("regularMarketPreviousClose")),
        _to_float(info.get("regularMarketPreviousClose")),
        _to_float(info.get("previousClose")),
        _to_float(fast_info.get("previousClose")),
    )
    if previous_close is None and len(recent_bars) >= 2:
        previous_close = _to_float(recent_bars["Close"].iloc[-2])

    if previous_close is not None and previous_close != 0.0:
        change = current_price - previous_close
        change_pct = (change / previous_close) * 100.0
    else:
        change = None
        change_pct = None

    day_high = _first_valid(_to_float(fast_info.get("dayHigh")), _to_float(info.get("dayHigh")))
    day_low = _first_valid(_to_float(fast_info.get("dayLow")), _to_float(info.get("dayLow")))
    open_price = _first_valid(_to_float(fast_info.get("open")), _to_float(info.get("open")))
    volume = _first_valid(_to_float(fast_info.get("lastVolume")), _to_float(info.get("volume")))

    if not recent_bars.empty:
        latest_bar = recent_bars.iloc[-1]
        if day_high is None:
            day_high = _to_float(latest_bar["High"])
        if day_low is None:
            day_low = _to_float(latest_bar["Low"])
        if open_price is None:
            open_price = _to_float(latest_bar["Open"])
        if volume is None or volume == 0.0:
            vol_bar = _to_float(latest_bar["Volume"])
            if vol_bar is not None and vol_bar > 0:
                volume = vol_bar

    week_52_high = _first_valid(
        _to_float(fast_info.get("yearHigh")), _to_float(info.get("fiftyTwoWeekHigh"))
    )
    week_52_low = _first_valid(
        _to_float(fast_info.get("yearLow")), _to_float(info.get("fiftyTwoWeekLow"))
    )

    if week_52_high is None or week_52_low is None:
        source_1y = daily_bars if len(daily_bars) > 30 else (daily_1y_fallback if daily_1y_fallback is not None else daily_bars)
        if source_1y is not None and not source_1y.empty:
            recent_1y = source_1y.tail(252)
            if week_52_high is None:
                week_52_high = _to_float(recent_1y["High"].max())
            if week_52_low is None:
                week_52_low = _to_float(recent_1y["Low"].min())

    currency = fast_info.get("currency") or info.get("currency")
    exchange = fast_info.get("exchange") or info.get("exchange")
    quote_type = info.get("quoteType") or fast_info.get("quoteType")
    name = (
        info.get("shortName")
        or info.get("longName")
        or _KNOWN_NAMES.get(symbol)
        or symbol
    )
    sector = info.get("sector")
    industry = info.get("industry")
    market_cap = _first_valid(_to_float(fast_info.get("marketCap")), _to_float(info.get("marketCap")))
    avg_vol_10d = _first_valid(
        _to_float(fast_info.get("tenDayAverageVolume")),
        _to_float(info.get("averageDailyVolume10Day")),
    )

    pe_ratio = _to_float(info.get("trailingPE"))
    forward_pe = _to_float(info.get("forwardPE"))
    eps = _to_float(info.get("trailingEps"))
    dividend_yield = _to_float(info.get("dividendYield"))
    beta = _to_float(info.get("beta"))
    business_summary = info.get("longBusinessSummary")

    delay_raw = info.get("exchangeDataDelayedBy")
    delay_minutes = int(delay_raw) if isinstance(delay_raw, (int, float)) else None
    market_state = info.get("marketState")
    last_bar_ts = recent_bars.index[-1] if not recent_bars.empty else None

    if not fetched_at:
        fetched_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    status_label, is_delayed = _build_freshness_status(
        market_state=market_state,
        delay_minutes=delay_minutes,
        exchange=exchange,
        last_bar_ts=last_bar_ts,
    )

    return {
        "valid": True,
        "ticker": symbol,
        "name": name,
        "currency": currency,
        "exchange": exchange,
        "quote_type": quote_type,
        "sector": sector,
        "industry": industry,
        "current_price": current_price,
        "previous_close": previous_close,
        "open": open_price,
        "change": change,
        "change_pct": change_pct,
        "day_high": day_high,
        "day_low": day_low,
        "volume": volume,
        "avg_volume_10d": avg_vol_10d,
        "week_52_high": week_52_high,
        "week_52_low": week_52_low,
        "market_cap": market_cap,
        "pe_ratio": pe_ratio,
        "forward_pe": forward_pe,
        "eps": eps,
        "dividend_yield": dividend_yield,
        "beta": beta,
        "business_summary": business_summary,
        "market_state": market_state,
        "is_delayed": is_delayed,
        "delay_minutes": delay_minutes,
        "status_label": status_label,
        "fetched_at": fetched_at,
        "last_bar_ts": last_bar_ts,
        "error": None,
    }


def fetch_stock_overview(raw_symbol: str, include_profile: bool = True) -> dict[str, Any]:
    """Fetch complete Market Overview quote and metadata for a ticker symbol.

    Never returns fabricated prices. Returns {'valid': False, 'error': ...} on invalid tickers or failures.
    """
    is_valid, symbol, validation_err = validate_ticker(raw_symbol)
    if not is_valid:
        return {"valid": False, "ticker": symbol, "error": validation_err}

    fast_info = _fetch_fast_info(symbol)
    # Reuse period="max" when loading full profile so chart fetch hits the cache immediately.
    history_period = "max" if include_profile else "1mo"
    daily_bars, fetched_at = _fetch_daily_history_raw(symbol, period=history_period)

    if daily_bars.empty and not fast_info:
        return _assemble_overview(symbol, fast_info, {}, daily_bars, fetched_at)

    need_profile = include_profile or (symbol not in _KNOWN_NAMES)
    info = _fetch_ticker_info(symbol) if need_profile else {}

    daily_1y_fallback = None
    if (
        not include_profile
        and _first_valid(_to_float(fast_info.get("yearHigh")), _to_float(info.get("fiftyTwoWeekHigh"))) is None
    ):
        daily_1y_fallback, _ = _fetch_daily_history_raw(symbol, period="1y")

    return _assemble_overview(
        symbol=symbol,
        fast_info=fast_info,
        info=info,
        daily_bars=daily_bars,
        fetched_at=fetched_at,
        daily_1y_fallback=daily_1y_fallback,
    )


def _build_overview_uncached(symbol: str) -> dict[str, Any]:
    """Pure-Python uncached overview fetcher safe for ThreadPoolExecutor worker threads."""
    fast_info = _raw_fast_info(symbol)
    daily_bars, fetched_at = _raw_daily_history(symbol, period="1mo")
    if daily_bars.empty and not fast_info:
        return _assemble_overview(symbol, fast_info, {}, daily_bars, fetched_at)
    info = _raw_ticker_info(symbol) if (symbol not in _KNOWN_NAMES) else {}
    return _assemble_overview(symbol, fast_info, info, daily_bars, fetched_at)


def _resample_weekly_preserving_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Resample multi-decade daily bars to weekly OHLCV while keeping precomputed daily SMAs/RSI/MACD."""
    agg_map: dict[str, str] = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    for col in [
        "SMA_20",
        "SMA_50",
        "SMA_200",
        "BB_Upper",
        "BB_Middle",
        "BB_Lower",
        "RSI",
        "MACD",
        "MACD_Signal",
        "MACD_Hist",
    ]:
        if col in df.columns:
            agg_map[col] = "last"

    weekly = df.resample("W-FRI").agg(agg_map).dropna(subset=["Open", "High", "Low", "Close"])
    return weekly


def fetch_chart_and_daily_data(symbol: str, date_range: str) -> dict[str, Any]:
    """Fetch both display chart OHLCV (with indicators) and full daily OHLCV for technical analysis.

    Ensures moving averages and oscillators are pre-warmed prior to slicing the visible window.
    """
    is_valid, norm_symbol, err = validate_ticker(symbol)
    if not is_valid:
        return {"valid": False, "error": err, "chart_df": pd.DataFrame(), "daily_df": pd.DataFrame()}

    daily_raw, daily_fetched_at = _fetch_daily_history_raw(norm_symbol, period="max")
    if daily_raw.empty:
        return {
            "valid": False,
            "error": f"Historical price data is unavailable for '{norm_symbol}'.",
            "chart_df": pd.DataFrame(),
            "daily_df": pd.DataFrame(),
        }

    daily_enriched = add_technical_indicators(daily_raw)
    chart_note: str | None = None
    resolution_label = "Daily"
    chart_df = pd.DataFrame()
    fetched_at = daily_fetched_at

    if date_range == "1D":
        intraday_raw, intra_ts = _fetch_intraday_history_raw(norm_symbol, period="5d", interval="5m")
        if intraday_raw.empty:
            intraday_raw, intra_ts = _fetch_intraday_history_raw(norm_symbol, period="5d", interval="15m")
        if not intraday_raw.empty:
            # Estimate intraday annualization periods (~78 5m bars/day * 252 days)
            enriched_intra = add_technical_indicators(intraday_raw, annualize_periods=78 * 252)
            latest_date = enriched_intra.index[-1].date()
            chart_df = enriched_intra[enriched_intra.index.date == latest_date].copy()
            resolution_label = "5m Intraday"
            fetched_at = intra_ts or daily_fetched_at
        else:
            chart_df = daily_enriched.tail(5).copy()
            resolution_label = "Daily (Fallback)"
            chart_note = "Intraday 5m feed unavailable for this symbol; showing recent daily sessions."

    elif date_range == "1W":
        intraday_raw, intra_ts = _fetch_intraday_history_raw(norm_symbol, period="1mo", interval="15m")
        if intraday_raw.empty:
            intraday_raw, intra_ts = _fetch_intraday_history_raw(norm_symbol, period="1mo", interval="60m")
        if not intraday_raw.empty:
            enriched_intra = add_technical_indicators(intraday_raw, annualize_periods=26 * 252)
            cutoff = enriched_intra.index[-1] - pd.Timedelta(days=7)
            chart_df = enriched_intra[enriched_intra.index >= cutoff].copy()
            resolution_label = "15m Intraday"
            fetched_at = intra_ts or daily_fetched_at
        else:
            chart_df = daily_enriched.tail(7).copy()
            resolution_label = "Daily (Fallback)"
            chart_note = "Intraday 15m feed unavailable for this symbol; showing recent daily sessions."

    else:
        lookback_days_map = {
            "1M": 31,
            "3M": 92,
            "6M": 183,
            "1Y": 366,
            "5Y": 5 * 365 + 2,
        }
        if date_range in lookback_days_map:
            cutoff = daily_enriched.index[-1] - pd.Timedelta(days=lookback_days_map[date_range])
            chart_df = daily_enriched[daily_enriched.index >= cutoff].copy()
            resolution_label = "Daily"
        else:
            # ALL range
            if len(daily_enriched) > 2000:
                chart_df = _resample_weekly_preserving_indicators(daily_enriched)
                resolution_label = "Weekly (ALL)"
                chart_note = (
                    "Multi-year history grouped into Weekly OHLCV bars for visual clarity; "
                    "SMA overlays preserve daily 20/50/200-day values."
                )
            else:
                chart_df = daily_enriched.copy()
                resolution_label = "Daily (ALL)"

    return {
        "valid": True,
        "error": None,
        "chart_df": chart_df,
        "daily_df": daily_enriched,
        "resolution": resolution_label,
        "chart_note": chart_note,
        "fetched_at": fetched_at,
    }


# ---------------------------------------------------------------------------
# Local Watchlist Persistence
# ---------------------------------------------------------------------------


def load_watchlist(path: Path = WATCHLIST_FILE) -> list[str]:
    """Load persisted watchlist ticker symbols from JSON, creating defaults if missing."""
    try:
        if not path.exists():
            save_watchlist(DEFAULT_WATCHLIST, path=path)
            return list(DEFAULT_WATCHLIST)

        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        raw_tickers = payload.get("tickers", []) if isinstance(payload, dict) else payload
        if not isinstance(raw_tickers, list):
            return list(DEFAULT_WATCHLIST)

        seen: set[str] = set()
        cleaned: list[str] = []
        for item in raw_tickers:
            ok, norm, _ = validate_ticker(str(item))
            if ok and norm not in seen:
                seen.add(norm)
                cleaned.append(norm)
        return cleaned
    except Exception:
        return list(DEFAULT_WATCHLIST)


def save_watchlist(tickers: list[str], path: Path = WATCHLIST_FILE) -> bool:
    """Persist watchlist ticker symbols atomically to local JSON."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        seen: set[str] = set()
        deduped: list[str] = []
        for t in tickers:
            ok, norm, _ = validate_ticker(str(t))
            if ok and norm not in seen:
                seen.add(norm)
                deduped.append(norm)

        tmp_path = path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump({"tickers": deduped}, fh, indent=2)
        os.replace(tmp_path, path)
        return True
    except Exception:
        return False


def add_to_watchlist(raw_symbol: str, path: Path = WATCHLIST_FILE) -> tuple[bool, str, list[str]]:
    """Validate ticker against live Yahoo Finance before adding to persisted watchlist."""
    is_valid, symbol, err = validate_ticker(raw_symbol)
    current = load_watchlist(path=path)
    if not is_valid:
        return False, err, current

    if symbol in current:
        return False, f"'{symbol}' is already in your watchlist.", current

    # Verify the symbol actually exists before adding.
    snapshot = fetch_stock_overview(symbol, include_profile=False)
    if not snapshot.get("valid"):
        return False, snapshot.get("error") or f"Could not verify '{symbol}'.", current

    updated = current + [symbol]
    if not save_watchlist(updated, path=path):
        return False, "Failed to save watchlist to disk.", current

    return True, f"Added '{symbol}' to watchlist.", updated


def remove_from_watchlist(symbol: str, path: Path = WATCHLIST_FILE) -> tuple[bool, str, list[str]]:
    """Remove a ticker symbol from the persisted watchlist."""
    norm = symbol.strip().upper()
    current = load_watchlist(path=path)
    if norm not in current:
        return False, f"'{norm}' was not found in watchlist.", current

    updated = [t for t in current if t != norm]
    if not save_watchlist(updated, path=path):
        return False, "Failed to update watchlist on disk.", current

    return True, f"Removed '{norm}' from watchlist.", updated


def reset_watchlist(path: Path = WATCHLIST_FILE) -> tuple[bool, str, list[str]]:
    """Restore the watchlist to the default preset tickers."""
    defaults = list(DEFAULT_WATCHLIST)
    if not save_watchlist(defaults, path=path):
        return False, "Failed to reset watchlist on disk.", load_watchlist(path=path)
    return True, "Watchlist restored to default instruments.", defaults


@st.cache_data(ttl=CACHE_TTL_PRICE_SECONDS, show_spinner=False)
def _fetch_watchlist_snapshots_cached(tickers_tuple: tuple[str, ...]) -> list[dict[str, Any]]:
    """Concurrently fetch latest quote summaries for all watchlist tickers."""
    if not tickers_tuple:
        return []
    workers = min(6, len(tickers_tuple))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_build_overview_uncached, tickers_tuple))


def fetch_watchlist_snapshots(tickers: list[str]) -> list[dict[str, Any]]:
    """Fetch latest quote summaries for all tickers in the watchlist."""
    if not tickers:
        return []
    return _fetch_watchlist_snapshots_cached(tuple(tickers))


def _compare_single_symbol(symbol: str, lookback_days: int) -> dict[str, Any]:
    """Fetch overview + normalized return series for one ticker in comparison mode."""
    ok, norm, err = validate_ticker(symbol)
    if not ok:
        return {"valid": False, "ticker": symbol, "error": err}

    fast_info = _raw_fast_info(norm)
    daily_full, fetched_at = _raw_daily_history(norm, period="5y")
    if daily_full.empty:
        return {"valid": False, "ticker": norm, "error": f"No historical data for '{norm}'."}

    info = _raw_ticker_info(norm)
    overview = _assemble_overview(norm, fast_info, info, daily_full, fetched_at)
    if not overview.get("valid"):
        return overview

    enriched = add_technical_indicators(daily_full)
    cutoff = enriched.index[-1] - pd.Timedelta(days=lookback_days)
    sliced = enriched[enriched.index >= cutoff].copy()
    if sliced.empty or len(sliced) < 2:
        sliced = enriched.tail(min(len(enriched), 30)).copy()

    base_close = float(sliced["Close"].iloc[0])
    if base_close != 0.0:
        norm_series = ((sliced["Close"].astype(float) / base_close) - 1.0) * 100.0
    else:
        norm_series = pd.Series(0.0, index=sliced.index)

    period_return_pct = float(norm_series.iloc[-1]) if not norm_series.empty else None
    trailing_ret = enriched["Daily_Return_Pct"].dropna().tail(252)
    ann_vol = float(np.std(trailing_ret.to_numpy(dtype=float), ddof=1) * np.sqrt(252)) if len(trailing_ret) >= 2 else None
    rsi_14 = _to_float(enriched["RSI"].iloc[-1]) if "RSI" in enriched.columns else None

    return {
        "valid": True,
        "ticker": norm,
        "overview": overview,
        "norm_series": norm_series,
        "period_return_pct": period_return_pct,
        "annualized_volatility_pct": ann_vol,
        "rsi_14": rsi_14,
    }


@st.cache_data(ttl=CACHE_TTL_PRICE_SECONDS, show_spinner=False)
def fetch_comparison_data(symbols_tuple: tuple[str, ...], horizon: str = "6M") -> list[dict[str, Any]]:
    """Concurrently fetch comparison histories and metrics for 2-5 tickers."""
    if not symbols_tuple:
        return []
    days_map = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366, "5Y": 5 * 365 + 2}
    lookback_days = days_map.get(horizon, 183)
    workers = min(5, len(symbols_tuple))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda s: _compare_single_symbol(s, lookback_days), symbols_tuple))

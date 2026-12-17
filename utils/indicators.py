"""Technical indicator calculations and trend analysis built on Pandas and NumPy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import (
    BB_STD_DEV,
    BB_WINDOW,
    MACD_FAST,
    MACD_SIGNAL,
    MACD_SLOW,
    RSI_PERIOD,
    SMA_WINDOWS,
    TRADING_DAYS_PER_YEAR,
)


def _safe_float(value: Any) -> float | None:
    """Convert a scalar/NumPy number to Python float, returning None for NaN/Inf."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(num) or np.isinf(num):
        return None
    return num


def compute_sma(series: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average with strict minimum period requirement."""
    return series.rolling(window=window, min_periods=window).mean()


def compute_bollinger_bands(
    series: pd.Series,
    window: int = BB_WINDOW,
    num_std: float = BB_STD_DEV,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands (middle SMA, upper band, lower band)."""
    middle = compute_sma(series, window)
    rolling_std = series.rolling(window=window, min_periods=window).std()
    upper = middle + (rolling_std * num_std)
    lower = middle - (rolling_std * num_std)
    return upper, middle, lower


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def compute_rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's Relative Strength Index (0-100 scale)."""
    if len(series) < period + 1:
        return pd.Series(np.nan, index=series.index, dtype="float64")

    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rsi = pd.Series(np.nan, index=series.index, dtype="float64")
    valid = avg_gain.notna() & avg_loss.notna()

    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    zero_loss = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    normal = valid & (avg_loss > 0.0)

    rsi.loc[both_zero] = 50.0
    rsi.loc[zero_loss] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_macd(
    series: pd.Series,
    fast: int = MACD_FAST,
    slow: int = MACD_SLOW,
    signal: int = MACD_SIGNAL,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, Signal line, and Histogram."""
    ema_fast = compute_ema(series, fast)
    ema_slow = compute_ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def add_technical_indicators(
    df: pd.DataFrame,
    annualize_periods: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Return a copy of OHLCV dataframe enriched with SMA, RSI, MACD, returns, and volatility."""
    if df is None or df.empty or "Close" not in df.columns:
        return pd.DataFrame()

    out = df.copy()
    close = out["Close"].astype(float)

    for window in SMA_WINDOWS:
        out[f"SMA_{window}"] = compute_sma(close, window)

    bb_upper, bb_middle, bb_lower = compute_bollinger_bands(close)
    out["BB_Upper"] = bb_upper
    out["BB_Middle"] = bb_middle
    out["BB_Lower"] = bb_lower

    out["RSI"] = compute_rsi(close, RSI_PERIOD)
    macd_line, signal_line, histogram = compute_macd(close)
    out["MACD"] = macd_line
    out["MACD_Signal"] = signal_line
    out["MACD_Hist"] = histogram

    pct_returns = close.pct_change()
    out["Daily_Return_Pct"] = pct_returns * 100.0
    out["Volatility_20D_Pct"] = (
        pct_returns.rolling(window=20, min_periods=10).std()
        * np.sqrt(annualize_periods)
        * 100.0
    )
    return out


def _classify_rsi(rsi_val: float | None) -> tuple[str, str]:
    """Return (label, sentiment) for an RSI value."""
    if rsi_val is None:
        return "Insufficient Data", "neutral"
    if rsi_val >= 70.0:
        return "Overbought (>= 70)", "bear"
    if rsi_val >= 55.0:
        return "Bullish Zone (55–70)", "bull"
    if rsi_val > 45.0:
        return "Neutral (45–55)", "neutral"
    if rsi_val > 30.0:
        return "Weak / Bearish (30–45)", "bear"
    return "Oversold (<= 30)", "bull"


def _classify_macd(df: pd.DataFrame) -> tuple[str, str]:
    """Classify MACD momentum and recent crossovers."""
    valid = df.dropna(subset=["MACD", "MACD_Signal"])
    if valid.empty:
        return "Insufficient Data", "neutral"

    curr_macd = float(valid["MACD"].iloc[-1])
    curr_sig = float(valid["MACD_Signal"].iloc[-1])
    if len(valid) >= 2:
        prev_macd = float(valid["MACD"].iloc[-2])
        prev_sig = float(valid["MACD_Signal"].iloc[-2])
        if prev_macd <= prev_sig and curr_macd > curr_sig:
            return "Bullish Crossover", "bull"
        if prev_macd >= prev_sig and curr_macd < curr_sig:
            return "Bearish Crossover", "bear"

    if curr_macd > curr_sig:
        return "Bullish Momentum", "bull"
    if curr_macd < curr_sig:
        return "Bearish Momentum", "bear"
    return "Neutral", "neutral"


def _compute_trailing_return(close: pd.Series, bars_back: int) -> float | None:
    """Compute percentage return over `bars_back` bars strictly from available history."""
    if len(close) <= bars_back:
        return None
    end_price = _safe_float(close.iloc[-1])
    start_price = _safe_float(close.iloc[-(bars_back + 1)])
    if end_price is None or start_price is None or start_price == 0.0:
        return None
    return ((end_price - start_price) / start_price) * 100.0


def _compute_ytd_return(close: pd.Series) -> float | None:
    """Compute Year-to-Date return using the last close of the previous calendar year or first close of current year."""
    if close.empty or not isinstance(close.index, pd.DatetimeIndex):
        return None
    latest_ts = close.index[-1]
    prev_year_bars = close[close.index.year < latest_ts.year]
    if not prev_year_bars.empty:
        base_price = _safe_float(prev_year_bars.iloc[-1])
    else:
        curr_year_bars = close[close.index.year == latest_ts.year]
        if len(curr_year_bars) < 2:
            return None
        base_price = _safe_float(curr_year_bars.iloc[0])

    end_price = _safe_float(close.iloc[-1])
    if base_price is None or end_price is None or base_price == 0.0:
        return None
    return ((end_price - base_price) / base_price) * 100.0


def compute_technical_summary(daily_df: pd.DataFrame) -> dict[str, Any]:
    """Compute technical metrics, returns, and volatility statistics from daily bars."""
    if daily_df is None or daily_df.empty or "Close" not in daily_df.columns:
        return {"available": False}

    enriched = (
        daily_df
        if {"SMA_20", "SMA_50", "RSI", "MACD"}.issubset(daily_df.columns)
        else add_technical_indicators(daily_df)
    )
    if enriched.empty:
        return {"available": False}

    close = enriched["Close"].astype(float).dropna()
    if close.empty:
        return {"available": False}

    latest_close = _safe_float(close.iloc[-1])
    sma_20 = _safe_float(enriched["SMA_20"].iloc[-1])
    sma_50 = _safe_float(enriched["SMA_50"].iloc[-1])
    sma_200 = _safe_float(enriched["SMA_200"].iloc[-1])
    bb_upper = _safe_float(enriched["BB_Upper"].iloc[-1]) if "BB_Upper" in enriched.columns else None
    bb_lower = _safe_float(enriched["BB_Lower"].iloc[-1]) if "BB_Lower" in enriched.columns else None
    rsi_14 = _safe_float(enriched["RSI"].iloc[-1])
    macd_val = _safe_float(enriched["MACD"].iloc[-1])
    macd_signal = _safe_float(enriched["MACD_Signal"].iloc[-1])
    macd_hist = _safe_float(enriched["MACD_Hist"].iloc[-1])

    rsi_label, rsi_sentiment = _classify_rsi(rsi_14)
    macd_label, macd_sentiment = _classify_macd(enriched)

    daily_ret_series = enriched["Daily_Return_Pct"].dropna()
    latest_daily_return = _safe_float(daily_ret_series.iloc[-1]) if not daily_ret_series.empty else None

    # Use trailing 252 trading days (~1Y) for return/volatility statistics so numbers reflect current regime.
    trailing_returns = daily_ret_series.tail(TRADING_DAYS_PER_YEAR)
    if len(trailing_returns) >= 2:
        daily_vol = float(np.std(trailing_returns.to_numpy(dtype=float), ddof=1))
        annual_vol = float(daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR))
        mean_daily_ret = float(np.mean(trailing_returns.to_numpy(dtype=float)))
    else:
        daily_vol = None
        annual_vol = None
        mean_daily_ret = None

    rolling_20d_vol = _safe_float(enriched["Volatility_20D_Pct"].iloc[-1])

    trailing_1y_close = close.tail(TRADING_DAYS_PER_YEAR)
    if len(trailing_1y_close) >= 2:
        running_peak = trailing_1y_close.cummax()
        drawdowns = ((trailing_1y_close - running_peak) / running_peak) * 100.0
        max_drawdown_1y = _safe_float(drawdowns.min())
    else:
        max_drawdown_1y = None

    period_returns = {
        "1W": _compute_trailing_return(close, 5),
        "1M": _compute_trailing_return(close, 21),
        "3M": _compute_trailing_return(close, 63),
        "6M": _compute_trailing_return(close, 126),
        "YTD": _compute_ytd_return(close),
        "1Y": _compute_trailing_return(close, 252),
    }

    return {
        "available": True,
        "bars_count": len(close),
        "latest_close": latest_close,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "rsi_14": rsi_14,
        "rsi_label": rsi_label,
        "rsi_sentiment": rsi_sentiment,
        "macd": macd_val,
        "macd_signal": macd_signal,
        "macd_hist": macd_hist,
        "macd_label": macd_label,
        "macd_sentiment": macd_sentiment,
        "latest_daily_return_pct": latest_daily_return,
        "mean_daily_return_pct": mean_daily_ret,
        "daily_volatility_pct": daily_vol,
        "annualized_volatility_pct": annual_vol,
        "rolling_20d_volatility_pct": rolling_20d_vol,
        "max_drawdown_1y_pct": max_drawdown_1y,
        "period_returns": period_returns,
    }


def analyze_market_trend(summary: dict[str, Any]) -> dict[str, Any]:
    """Identify bullish/bearish market posture based on moving averages and momentum."""
    if not summary or not summary.get("available"):
        return {
            "regime": "Unavailable",
            "direction": "neutral",
            "score": 50,
            "headline": "Insufficient historical data to evaluate trend structure.",
            "signals": [],
            "narrative": "Not enough daily price history is available for moving average analysis.",
        }

    price = summary.get("latest_close")
    sma_20 = summary.get("sma_20")
    sma_50 = summary.get("sma_50")
    sma_200 = summary.get("sma_200")
    rsi_14 = summary.get("rsi_14")
    macd_val = summary.get("macd")
    macd_sig = summary.get("macd_signal")

    signals: list[dict[str, str]] = []
    weighted_points = 0.0
    max_points = 0.0

    def add_signal(label: str, is_bull: bool, detail: str, weight: float) -> None:
        nonlocal weighted_points, max_points
        max_points += weight
        weighted_points += weight if is_bull else -weight
        signals.append(
            {
                "label": label,
                "status": "Bullish" if is_bull else "Bearish",
                "sentiment": "bull" if is_bull else "bear",
                "detail": detail,
            }
        )

    if price is not None and sma_20 is not None and sma_20 != 0.0:
        pct = ((price - sma_20) / sma_20) * 100.0
        add_signal(
            "Price vs SMA 20",
            price >= sma_20,
            f"{pct:+.2f}% {'above' if price >= sma_20 else 'below'} 20-day average",
            1.0,
        )

    if price is not None and sma_50 is not None and sma_50 != 0.0:
        pct = ((price - sma_50) / sma_50) * 100.0
        add_signal(
            "Price vs SMA 50",
            price >= sma_50,
            f"{pct:+.2f}% {'above' if price >= sma_50 else 'below'} 50-day average",
            1.25,
        )

    if price is not None and sma_200 is not None and sma_200 != 0.0:
        pct = ((price - sma_200) / sma_200) * 100.0
        add_signal(
            "Price vs SMA 200",
            price >= sma_200,
            f"{pct:+.2f}% {'above' if price >= sma_200 else 'below'} 200-day average",
            1.5,
        )

    if sma_20 is not None and sma_50 is not None and sma_50 != 0.0:
        pct = ((sma_20 - sma_50) / sma_50) * 100.0
        add_signal(
            "Short/Medium Trend (SMA 20 vs 50)",
            sma_20 >= sma_50,
            f"SMA 20 is {abs(pct):.2f}% {'above' if sma_20 >= sma_50 else 'below'} SMA 50",
            1.25,
        )

    if sma_50 is not None and sma_200 is not None and sma_200 != 0.0:
        pct = ((sma_50 - sma_200) / sma_200) * 100.0
        cross_name = "Golden Cross Structure" if sma_50 >= sma_200 else "Death Cross Structure"
        add_signal(
            "Long-Term Alignment (SMA 50 vs 200)",
            sma_50 >= sma_200,
            f"{cross_name} ({pct:+.2f}%)",
            1.5,
        )

    if macd_val is not None and macd_sig is not None:
        add_signal(
            "MACD Momentum",
            macd_val >= macd_sig,
            summary.get("macd_label", "Neutral"),
            0.75,
        )

    if rsi_14 is not None:
        add_signal(
            "RSI (14) Momentum",
            rsi_14 >= 50.0,
            f"RSI at {rsi_14:.1f} — {summary.get('rsi_label', 'Neutral')}",
            0.75,
        )

    if max_points == 0.0:
        return {
            "regime": "Insufficient Data",
            "direction": "neutral",
            "score": 50,
            "headline": "Not enough bars to compute moving average crossovers.",
            "signals": [],
            "narrative": "At least 20 daily sessions are needed for initial trend evaluation.",
        }

    # Normalize score from [-max_points, +max_points] -> [0, 100].
    normalized = ((weighted_points / max_points) + 1.0) * 50.0
    score = int(round(max(0.0, min(100.0, normalized))))

    if score >= 75:
        regime, direction = "Strong Bullish", "bullish"
        headline = "Strong uptrend across short- and long-term moving averages."
    elif score >= 58:
        regime, direction = "Bullish", "bullish"
        headline = "Constructive bullish bias supported by key moving averages."
    elif score > 42:
        regime, direction = "Neutral / Consolidating", "neutral"
        headline = "Mixed moving-average signals indicate range-bound consolidation."
    elif score > 25:
        regime, direction = "Bearish", "bearish"
        headline = "Bearish pressure with price lagging key trend averages."
    else:
        regime, direction = "Strong Bearish", "bearish"
        headline = "Broad downtrend across short- and long-term moving averages."

    narrative_parts = [headline]
    if rsi_14 is not None:
        narrative_parts.append(f"14-day RSI sits at {rsi_14:.1f} ({summary.get('rsi_label', '')}).")
    ann_vol = summary.get("annualized_volatility_pct")
    if ann_vol is not None:
        narrative_parts.append(f"Trailing annualized volatility is {ann_vol:.1f}%.")

    return {
        "regime": regime,
        "direction": direction,
        "score": score,
        "headline": headline,
        "signals": signals,
        "narrative": " ".join(narrative_parts),
    }

"""Application configuration, palette tokens, and market presets."""

from __future__ import annotations

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
WATCHLIST_FILE: Path = DATA_DIR / "watchlist.json"
ASSETS_DIR: Path = BASE_DIR / "assets"
CSS_FILE: Path = ASSETS_DIR / "style.css"

APP_NAME: str = "ApexTrade Market Terminal"
APP_SHORT_NAME: str = "ApexTrade"
APP_ICON: str = "📈"

# Color palette inspired by TradingView dark navy/obsidian workspace.
# Foreground colors are chosen for >= 4.5:1 contrast on card/panel surfaces.
COLORS: dict[str, str] = {
    "bg_primary": "#070b14",
    "bg_secondary": "#0d1424",
    "bg_card": "#111a2e",
    "bg_elevated": "#16223a",
    "border": "#1e2d4a",
    "border_strong": "#33476b",
    "text_primary": "#f1f5f9",
    "text_secondary": "#cbd5e1",
    "text_muted": "#94a3b8",
    "accent": "#38bdf8",
    "accent_indigo": "#818cf8",
    "bull": "#22c55e",
    "bull_fill": "rgba(34, 197, 94, 0.14)",
    "bull_line": "#22c55e",
    "bear": "#ff5a65",
    "bear_fill": "rgba(255, 90, 101, 0.14)",
    "bear_line": "#ff5a65",
    "sma_20": "#38bdf8",
    "sma_50": "#f59e0b",
    "sma_200": "#c084fc",
    "bb_line": "rgba(148, 163, 184, 0.55)",
    "bb_fill": "rgba(56, 189, 248, 0.06)",
    "warning": "#fbbf24",
}

COMPARE_COLORS: list[str] = [
    "#38bdf8",
    "#22c55e",
    "#f59e0b",
    "#c084fc",
    "#ff5a65",
]

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "INR": "₹",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CAD": "C$",
    "AUD": "A$",
    "HKD": "HK$",
    "SGD": "S$",
    "CHF": "CHF ",
}

# Supported chart timeframe filters (matches specification 4.C).
DATE_RANGES: list[str] = ["1D", "1W", "1M", "3M", "6M", "1Y", "5Y", "ALL"]

# Auto-refresh intervals in seconds (None = manual refresh only).
REFRESH_INTERVALS: dict[str, int | None] = {
    "Off (Manual)": None,
    "Every 30 seconds": 30,
    "Every 1 minute": 60,
    "Every 5 minutes": 300,
    "Every 15 minutes": 900,
}

# Initial watchlist tickers if local persistence file does not exist.
DEFAULT_WATCHLIST: list[str] = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
]

DEFAULT_TICKER: str = "AAPL"

# Quick-access tickers organized by market for fast discovery.
POPULAR_TICKERS: dict[str, list[tuple[str, str]]] = {
    "US Markets (NASDAQ / NYSE)": [
        ("AAPL", "Apple Inc."),
        ("MSFT", "Microsoft Corp."),
        ("GOOGL", "Alphabet Inc."),
        ("NVDA", "NVIDIA Corp."),
        ("AMZN", "Amazon.com Inc."),
        ("TSLA", "Tesla Inc."),
    ],
    "India — NSE (.NS)": [
        ("RELIANCE.NS", "Reliance Industries"),
        ("TCS.NS", "Tata Consultancy Services"),
        ("INFY.NS", "Infosys Ltd."),
        ("HDFCBANK.NS", "HDFC Bank Ltd."),
        ("ICICIBANK.NS", "ICICI Bank Ltd."),
        ("SBIN.NS", "State Bank of India"),
    ],
    "India — BSE (.BO)": [
        ("RELIANCE.BO", "Reliance Industries (BSE)"),
        ("TCS.BO", "TCS Ltd. (BSE)"),
        ("INFY.BO", "Infosys Ltd. (BSE)"),
    ],
}

# Technical analysis parameters.
SMA_WINDOWS: tuple[int, int, int] = (20, 50, 200)
BB_WINDOW: int = 20
BB_STD_DEV: float = 2.0
RSI_PERIOD: int = 14
MACD_FAST: int = 12
MACD_SLOW: int = 26
MACD_SIGNAL: int = 9
TRADING_DAYS_PER_YEAR: int = 252

# Caching TTLs in seconds.
CACHE_TTL_PRICE_SECONDS: int = 60
CACHE_TTL_INFO_SECONDS: int = 600
CACHE_TTL_INTRADAY_SECONDS: int = 45

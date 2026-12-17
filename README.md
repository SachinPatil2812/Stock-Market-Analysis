# ApexTrade Market Terminal — Stock Market Price Dashboard

A modern, TradingView-inspired interactive Stock Market Price Dashboard built with **Python**, **Streamlit**, **Pandas**, **Plotly**, **yfinance**, and **NumPy**. Supports both US equities (NASDAQ/NYSE) and Indian equities (NSE `.NS` / BSE `.BO`) with real Yahoo Finance market data, technical indicators, persistent watchlists, and trend insights.

---

## Features

- **Market Overview**: Current price, daily price & percentage change, previous close, session open, day high/low with intraday range bar, trading volume vs 10-day average, 52-week high/low position indicator, company fundamentals (`P/E`, `Forward P/E`, `EPS`, `Div Yield`, `Beta`), and top Watchlist Market Pulse strip.
- **Global Stock Search**: Search US tickers (`AAPL`, `MSFT`, `GOOGL`, `NVDA`) and Indian NSE/BSE tickers (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `RELIANCE.BO`) or market indices (`^NSEI`, `^GSPC`) with validation and clear error handling for invalid symbols.
- **Interactive Plotly Charts**:
  - Candlestick and Historical Price Line charts
  - Synchronized Trading Volume subplot
  - Toggleable Moving Averages (`SMA 20`, `SMA 50`, `SMA 200`) and Bollinger Bands (`20, 2σ`)
  - Period Summary bar (`Period Return`, `High`, `Low`, `Avg Bar Volume`)
  - Timeframe filters: `1D`, `1W`, `1M`, `3M`, `6M`, `1Y`, `5Y`, `ALL`
- **Technical Analysis**:
  - Wilder's `RSI (14)` with overbought (70) / oversold (30) threshold bands
  - `MACD (12, 26, 9)` with Signal line and color-coded Histogram
  - `20-Day`, `50-Day`, & `200-Day` Simple Moving Averages (`SMA`) and Bollinger Bands (`20, 2σ`)
  - Daily percentage returns, annualized realized volatility, indicator methodology reference, and downloadable CSV data
- **Persistent Watchlist**: Add and remove stocks stored locally in `data/watchlist.json`, inspect latest prices and daily percentage changes, export watchlist snapshots to CSV, restore defaults, and switch the active chart with one click.
- **Market Insights**: Automated bullish/bearish trend classification based on moving average alignment, MACD, and RSI momentum with visual Trend Score gauge, multi-horizon performance summary (`1W`, `1M`, `3M`, `6M`, `YTD`, `1Y`, `1Y Max Drawdown`), and Watchlist Best & Worst performer tracking.
- **Multi-Stock Comparison**: Compare 2–5 stocks across US and Indian markets side-by-side with a normalized cumulative return (%) chart (`1M`, `3M`, `6M`, `1Y`, `5Y`) and risk/valuation metrics table.
- **Reliability & Performance**:
  - Concurrent watchlist & comparison fetching (`ThreadPoolExecutor`) with Streamlit `@st.cache_data` caching
  - Configurable auto-refresh (`Off`, `30s`, `1m`, `5m`, `15m`) plus manual refresh
  - Displays last successful update timestamp and exchange feed delay / market state (`Live`, `Delayed`, or `Market Closed`)
  - Never fabricates synthetic or mock prices

---

## Project Structure

```text
stock-dashboard/
├── .streamlit/
│   └── config.toml         # Dark theme defaults for Streamlit
├── app.py                  # Main Streamlit dashboard application
├── config.py               # Theme tokens, timeframes, presets, and parameters
├── requirements.txt        # Python package dependencies
├── README.md               # Documentation & setup guide
├── data/
│   └── watchlist.json      # Local persisted watchlist tickers
├── utils/
│   ├── __init__.py
│   ├── stock_data.py       # yfinance fetching, caching, formatting, watchlist I/O
│   ├── indicators.py       # SMA, RSI, MACD, returns, volatility, trend scoring
│   └── charts.py           # Plotly dark financial charts
└── assets/
    └── style.css           # Custom TradingView-inspired dark navy UI styling
```

---

## Installation & Setup

### Prerequisites
- Python **3.11+** (verified on Python 3.13)
- Internet connection for live/historical Yahoo Finance market data

### 1. Navigate to the Project Directory
```bash
cd stock-dashboard
```

### 2. (Recommended) Create and Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Running the Application

Launch the dashboard with:
```bash
streamlit run app.py
```

*(If `streamlit` is not directly on your system `PATH`, run `python -m streamlit run app.py`.)*

The app will open automatically in your default browser at `http://localhost:8501`.

---

## Usage Tips

- **US Stocks**: Enter symbols directly (`AAPL`, `MSFT`, `GOOGL`, `TSLA`, `NVDA`).
- **Indian Stocks (NSE)**: Append `.NS` (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`).
- **Indian Stocks (BSE)**: Append `.BO` (`RELIANCE.BO`, `TCS.BO`, `INFY.BO`).
- **Data Freshness**: Yahoo Finance quotes for some international exchanges (such as NSE/BSE) may be delayed by ~15 minutes per exchange feed rules. The header status bar always indicates whether the feed is active, delayed, or showing the latest closed session alongside the last successful fetch timestamp.

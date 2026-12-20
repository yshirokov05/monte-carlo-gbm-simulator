"""Getting daily closing prices.

Two sources:
- load_prices(): real prices from Yahoo Finance through the free yfinance library.
- demo_prices(): made-up prices so the project runs offline (for tests or no internet).
  Demo prices are NOT real market data.
"""
import numpy as np
import pandas as pd


def load_prices(tickers, start, end=None):
    """Download adjusted daily closing prices (dividends and splits included).

    Returns a DataFrame: one row per trading day, one column per ticker.
    Rows are trimmed to the dates where every ticker has a price.
    """
    import yfinance as yf  # imported here so the demo mode works without it

    def download(symbols):
        # threads=False downloads one ticker at a time. It's a little slower but avoids
        # a yfinance cache error ("database is locked") that can drop tickers at random.
        data = yf.download(list(symbols), start=start, end=end, auto_adjust=True,
                           progress=False, threads=False)
        if data is None or data.empty:
            return pd.DataFrame()
        closes = data["Close"]
        if isinstance(closes, pd.Series):  # older yfinance returns a Series for one ticker
            closes = closes.to_frame(name=symbols[0])
        return closes

    def missing_from(frame):
        return [t for t in tickers if t not in frame.columns or frame[t].isna().all()]

    prices = download(tickers)
    if missing_from(prices):  # one retry for anything that failed (network hiccups happen)
        retry = download(missing_from(prices))
        prices = pd.concat([prices.drop(columns=retry.columns, errors="ignore"), retry], axis=1)

    if prices.empty:
        raise ValueError("No prices came back. Check the tickers and your internet connection.")
    missing = missing_from(prices)
    if missing:
        raise ValueError(f"No price data for: {', '.join(missing)}")

    # Keep only days where all tickers traded (a newer stock limits the window).
    return prices[list(tickers)].dropna()


def demo_prices(tickers, start="2019-01-01", end="2024-12-31", seed=7):
    """Simulated prices for offline use. Each ticker gets its own growth rate and
    volatility, and all of them share a common 'market' move so they are correlated."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n_days, n_tickers = len(dates), len(tickers)

    yearly_growth = rng.uniform(0.04, 0.20, n_tickers)
    yearly_vol = rng.uniform(0.15, 0.40, n_tickers)
    market = rng.standard_normal(n_days)            # shared daily shock
    own = rng.standard_normal((n_days, n_tickers))  # each stock's own shock
    shocks = 0.6 * market[:, None] + 0.8 * own      # 0.6^2 + 0.8^2 = 1, so variance stays 1

    daily_drift = yearly_growth / 252
    daily_vol = yearly_vol / np.sqrt(252)
    log_returns = daily_drift - 0.5 * daily_vol**2 + daily_vol * shocks
    prices = 100 * np.exp(np.cumsum(log_returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=list(tickers))

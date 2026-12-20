"""Geometric Brownian motion (GBM), the standard textbook model for stock prices.

Under GBM, each day's log return is drawn from a normal distribution:
    log(S_t+1 / S_t) = (mu - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z,   Z ~ Normal(0, 1)
where mu is the yearly drift, sigma the yearly volatility and dt one day in years.
Adding up those log returns and taking exp() gives a price path that can never go below zero.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class GBMParams:
    mu: float      # yearly drift (expected growth rate)
    sigma: float   # yearly volatility


def estimate_params(prices):
    """Estimate mu and sigma from a price history.

    The average daily log return m equals (mu - sigma^2 / 2) * dt, so
    mu = m * 252 + sigma^2 / 2 and sigma = std(daily log returns) * sqrt(252)."""
    log_returns = np.log(prices / prices.shift(1)).dropna()
    sigma = log_returns.std() * np.sqrt(TRADING_DAYS)
    mu = log_returns.mean() * TRADING_DAYS + 0.5 * sigma**2
    return GBMParams(mu=float(mu), sigma=float(sigma))


def simulate_paths(start_price, params, n_days=252, n_paths=10_000, seed=None):
    """Simulate many GBM price paths at once, with no Python loop.

    Returns an array shaped (n_days + 1, n_paths): row 0 is today's price,
    and each column is one possible future."""
    rng = np.random.default_rng(seed)
    dt = 1 / TRADING_DAYS
    shocks = rng.standard_normal((n_days, n_paths))                 # every random draw at once
    daily_log_returns = (params.mu - 0.5 * params.sigma**2) * dt + params.sigma * np.sqrt(dt) * shocks
    cumulative = np.cumsum(daily_log_returns, axis=0)               # running total down each path
    paths = start_price * np.exp(cumulative)
    return np.vstack([np.full(n_paths, float(start_price)), paths])


def percentile_bands(paths, percentiles=(5, 50, 95)):
    """For each future day, the price that p% of simulated paths are below."""
    return pd.DataFrame(np.percentile(paths, percentiles, axis=1).T,
                        columns=[f"p{p}" for p in percentiles])


def risk_summary(paths, start_price, confidence=0.95):
    """Plain-language risk numbers about the final day of the simulation."""
    final = paths[-1]
    returns = final / start_price - 1
    cutoff = np.percentile(returns, (1 - confidence) * 100)
    return {
        "Start price": float(start_price),
        "Median final price": float(np.median(final)),
        "Mean final price": float(final.mean()),
        "5th percentile final price": float(np.percentile(final, 5)),
        "95th percentile final price": float(np.percentile(final, 95)),
        "Chance of a loss": float((final < start_price).mean()),
        # Value at Risk: the loss you'd beat in 95% of outcomes.
        f"VaR {confidence:.0%}": float(-cutoff),
        # Expected shortfall: the average loss in the worst 5% of outcomes.
        f"Expected shortfall {confidence:.0%}": float(-returns[returns <= cutoff].mean()),
    }


def tail_check(prices):
    """How fat are the real return tails compared with GBM's normal assumption?

    Excess kurtosis is 0 for a normal distribution; real daily stock returns are
    usually well above 0, meaning big moves happen more often than GBM expects."""
    log_returns = np.log(prices / prices.shift(1)).dropna()
    z = (log_returns - log_returns.mean()) / log_returns.std()
    return {
        "Excess kurtosis": float(log_returns.kurt()),
        "Days beyond 3 std devs (actual)": int((z.abs() > 3).sum()),
        "Days beyond 3 std devs (normal would expect)": round(len(z) * 0.0027, 1),
        "Trading days": int(len(z)),
    }

"""Runs the whole simulation once, so the script and the app share the same steps."""
import pandas as pd

from . import gbm


def run(history, n_days=252, n_paths=10_000, seed=42, mu=None, sigma=None):
    """history: a price Series. mu / sigma override the values estimated from it."""
    params = gbm.estimate_params(history)
    if mu is not None:
        params.mu = mu
    if sigma is not None:
        params.sigma = sigma
    start_price = float(history.iloc[-1])
    paths = gbm.simulate_paths(start_price, params, n_days, n_paths, seed)
    summary = {"Drift (mu, yearly)": params.mu, "Volatility (sigma, yearly)": params.sigma,
               **gbm.risk_summary(paths, start_price)}
    return params, paths, pd.Series(summary), pd.Series(gbm.tail_check(history))

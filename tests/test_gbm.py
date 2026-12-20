"""Checks the simulation against results known from the GBM formulas."""
import numpy as np
import pandas as pd
import pytest

from montecarlo import gbm


def test_shape_and_start():
    paths = gbm.simulate_paths(100, gbm.GBMParams(0.08, 0.2), n_days=10, n_paths=50, seed=0)
    assert paths.shape == (11, 50)
    assert (paths[0] == 100).all()
    assert (paths > 0).all()  # GBM prices can't go negative


def test_same_seed_same_paths():
    p = gbm.GBMParams(0.08, 0.2)
    assert np.array_equal(gbm.simulate_paths(100, p, seed=5), gbm.simulate_paths(100, p, seed=5))


def test_mean_and_median_match_theory():
    # Theory: mean final price = S0 * e^(mu*T); median = S0 * e^((mu - sigma^2/2) * T).
    p = gbm.GBMParams(mu=0.10, sigma=0.30)
    final = gbm.simulate_paths(100, p, n_days=252, n_paths=200_000, seed=1)[-1]
    assert final.mean() == pytest.approx(100 * np.exp(0.10), rel=0.01)
    assert np.median(final) == pytest.approx(100 * np.exp(0.10 - 0.5 * 0.30**2), rel=0.01)


def test_estimate_recovers_true_parameters():
    true = gbm.GBMParams(mu=0.12, sigma=0.25)
    one_long_path = gbm.simulate_paths(50, true, n_days=252 * 200, n_paths=1, seed=2)[:, 0]
    est = gbm.estimate_params(pd.Series(one_long_path))
    assert est.sigma == pytest.approx(0.25, rel=0.02)
    assert est.mu == pytest.approx(0.12, abs=0.04)  # drift is much harder to pin down than volatility


def test_percentile_bands_are_ordered():
    paths = gbm.simulate_paths(100, gbm.GBMParams(0.05, 0.3), n_days=60, n_paths=5000, seed=3)
    bands = gbm.percentile_bands(paths)
    assert (bands["p5"] <= bands["p50"]).all() and (bands["p50"] <= bands["p95"]).all()


def test_risk_summary_makes_sense():
    paths = gbm.simulate_paths(100, gbm.GBMParams(0.05, 0.3), n_days=252, n_paths=20_000, seed=4)
    s = gbm.risk_summary(paths, 100)
    assert 0 <= s["Chance of a loss"] <= 1
    assert s["Expected shortfall 95%"] >= s["VaR 95%"]  # average of the worst 5% is past the 5% cutoff


def test_tail_check_on_normal_data_is_near_zero():
    rng = np.random.default_rng(6)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 50_000))))
    assert abs(gbm.tail_check(prices)["Excess kurtosis"]) < 0.1

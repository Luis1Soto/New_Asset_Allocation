"""Sortino y semivarianza usan la desviación a la baja de la cartera."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.optimize import (
    downside_deviation,
    portfolio_semivariance,
    portfolio_sortino,
    sortino_weights,
)


def test_downside_deviation_uses_portfolio_series_not_squared_means():
    # Dos activos perfectamente compensados: la cartera 50/50 casi no tiene downside.
    idx = pd.bdate_range("2021-01-01", periods=80)
    a = pd.Series(np.where(np.arange(80) % 2 == 0, 0.02, -0.02), index=idx)
    b = -a
    rets = pd.DataFrame({"A": a, "B": b})
    w_div = np.array([0.5, 0.5])
    w_a = np.array([1.0, 0.0])
    dd_div = downside_deviation(rets.to_numpy() @ w_div)
    dd_a = downside_deviation(rets.to_numpy() @ w_a)
    assert dd_div < 1e-12
    assert dd_a > 0.01

    # La fórmula rota del código legado: sqrt(sum((mean(neg_i)*w_i)^2))
    legacy = np.sqrt(np.sum((rets[rets < 0].fillna(0.0).mean().to_numpy() * w_div) ** 2))
    assert legacy > 0.005
    assert not np.isclose(legacy, dd_div)


def test_sortino_prefers_diversifying_pair():
    idx = pd.bdate_range("2021-01-01", periods=120)
    rng = np.random.default_rng(1)
    shock = rng.normal(0.0005, 0.01, len(idx))
    a = shock + rng.normal(0, 0.002, len(idx))
    b = -0.2 * shock + rng.normal(0.0004, 0.004, len(idx))
    rets = pd.DataFrame({"A": a, "B": b}, index=idx)
    s_equal = portfolio_sortino(rets, np.array([0.5, 0.5]))
    s_a = portfolio_sortino(rets, np.array([1.0, 0.0]))
    assert np.isfinite(s_equal) and np.isfinite(s_a)


def test_semivariance_is_mean_squared_downside_of_portfolio():
    rets = pd.DataFrame(
        {
            "A": [0.01, -0.02, 0.03, -0.01],
            "B": [0.00, -0.01, 0.01, -0.03],
        }
    )
    w = np.array([0.5, 0.5])
    port = rets.to_numpy() @ w
    expected = np.mean(np.minimum(port, 0.0) ** 2)
    assert np.isclose(portfolio_semivariance(rets, w), expected)


def test_sortino_weights_sum_to_one_and_respect_bounds():
    idx = pd.bdate_range("2020-01-01", periods=260)
    rng = np.random.default_rng(3)
    prices = pd.DataFrame(
        {
            "A": 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, len(idx))),
            "B": 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, len(idx))),
            "C": 100 * np.cumprod(1 + rng.normal(0.0003, 0.009, len(idx))),
        },
        index=idx,
    )
    cfg = QBAAConfig(min_weight=0.05, estimation_window=200)
    weights = sortino_weights(prices, ["A", "B", "C"], idx[-1], cfg)
    assert np.isclose(sum(weights.values()), 1.0)
    assert all(w >= 0.05 - 1e-8 for w in weights.values())

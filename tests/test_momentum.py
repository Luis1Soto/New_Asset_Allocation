from __future__ import annotations

import numpy as np
import pandas as pd

from qbaa.momentum import decide_regime, momentum_13612u, momentum_13612w, ret12_momentum, sma12_momentum


def test_13612w_matches_keller_formula():
    idx = pd.bdate_range("2019-01-01", periods=400)
    # Precio mensual creciente conocido.
    prices = pd.Series(np.linspace(100, 140, len(idx)), index=idx)
    asof = idx[-1]
    me = prices.resample("ME").last().dropna()
    p0 = me.iloc[-1]
    r1 = p0 / me.iloc[-2] - 1
    r3 = p0 / me.iloc[-4] - 1
    r6 = p0 / me.iloc[-7] - 1
    r12 = p0 / me.iloc[-13] - 1
    expected = 12 * r1 + 4 * r3 + 2 * r6 + r12
    assert np.isclose(momentum_13612w(prices, asof), expected)


def test_sma12_and_ret12_are_causal():
    idx = pd.bdate_range("2019-01-01", periods=400)
    prices = pd.Series(np.linspace(50, 80, len(idx)), index=idx)
    asof = idx[300]
    a = sma12_momentum(prices, asof)
    b = sma12_momentum(prices.loc[:asof], asof)
    assert np.isclose(a, b)
    c = ret12_momentum(prices, asof)
    d = ret12_momentum(prices.loc[:asof], asof)
    assert np.isclose(c, d)


def test_canary_rules():
    scores = pd.Series({"A": 0.1, "B": -0.02, "C": 0.05})
    regime_avg, _ = decide_regime(scores, "average")
    regime_b1, detail = decide_regime(scores, "breadth_b1")
    assert regime_avg == "Offensive"
    assert regime_b1 == "Defensive"
    assert detail["n_negative"] == 1

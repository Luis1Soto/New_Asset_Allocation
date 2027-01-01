"""Backtest: días hábiles, sin bfill y costos de transacción."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qbaa.backtest import apply_rebalance, run_backtest, turnover_one_way
from qbaa.config import QBAAConfig
from qbaa.data import prices_asof_no_bfill


def test_no_bfill_leaves_leading_nans():
    idx = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"A": [np.nan, np.nan, 10.0, 11.0, 12.0, 13.0]}, index=idx)
    filled = prices_asof_no_bfill(prices)
    assert pd.isna(filled["A"].iloc[0])
    assert pd.isna(filled["A"].iloc[1])
    assert filled["A"].iloc[2] == 10.0
    # bfill habría copiado 10 hacia el pasado.
    assert filled["A"].bfill().iloc[0] == 10.0


def test_transaction_costs_reduce_capital_with_turnover():
    # La asignación inicial compra el 100%: one-way legado y two-way coinciden
    # en turnover 1. El cambio de convención se cubre en test_convencion.py.
    idx = pd.bdate_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": [10.0, 10.0, 10.0], "B": [20.0, 20.0, 20.0]}, index=idx)
    shares, capital, turn, cost = apply_rebalance(
        capital=1000.0,
        target_weights={"A": 0.5, "B": 0.5},
        prices=prices,
        date=idx[0],
        cost_bps=10.0,
        drifted={},
    )
    assert turn == 1.0
    assert np.isclose(cost, 1000.0 * 0.001)
    assert np.isclose(capital, 999.0)
    assert shares["A"] > 0 and shares["B"] > 0


def test_zero_turnover_implies_zero_cost():
    assert turnover_one_way({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}) == 0.0
    idx = pd.bdate_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"A": [10.0, 10.0], "B": [10.0, 10.0]}, index=idx)
    _, capital, turn, cost = apply_rebalance(
        1000.0, {"A": 0.5, "B": 0.5}, prices, idx[0], 25.0, drifted={"A": 0.5, "B": 0.5}
    )
    assert turn == 0.0
    assert cost == 0.0
    assert capital == 1000.0


def test_backtest_uses_trading_days_and_applies_costs():
    idx = pd.bdate_range("2020-01-01", periods=80)
    prices = pd.DataFrame(
        {
            "A": np.linspace(10, 12, len(idx)),
            "B": np.linspace(20, 21, len(idx)),
        },
        index=idx,
    )
    benchmark = pd.Series(np.linspace(100, 110, len(idx)), index=idx, name="SPY")
    decisions = pd.DataFrame(
        [
            {
                "Date": idx[10],
                "chosen_universe": "Offensive",
                "selected_stocks": ["A", "B"],
            },
            {
                "Date": idx[40],
                "chosen_universe": "Defensive",
                "selected_stocks": ["A", "B"],
            },
        ]
    )
    # Convención nueva: ejecución al cierre siguiente y costos two-way.
    # El largo de la curva sigue anclado a la primera fecha de decisión porque
    # ese día la cartera espera en caja hasta el cierre siguiente.
    cfg_cost = QBAAConfig(cost_bps=50.0, initial_capital=100_000, min_weight=0.05, estimation_window=30)
    cfg_free = QBAAConfig(cost_bps=0.0, initial_capital=100_000, min_weight=0.05, estimation_window=30)
    costly = run_backtest(decisions, prices, benchmark, cfg_cost)
    free = run_backtest(decisions, prices, benchmark, cfg_free)

    assert (costly.equity.index.day_of_week < 5).all()
    assert costly.diagnostics["bfill_used"] is False
    assert costly.diagnostics["calendar"] == "trading_days"
    assert costly.costs.sum() > 0
    assert free.costs.sum() == 0
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]
    # No hay fines de semana inyectados.
    assert len(costly.equity) == len(idx[idx >= idx[10]])

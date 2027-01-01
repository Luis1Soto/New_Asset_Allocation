"""Convención común: costos two-way, ejecución t+1, caja y fuente única de precios."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qbaa.backtest import apply_rebalance, simulate_weights, traded_two_way, turnover_one_way
from qbaa.config import QBAAConfig
from qbaa.data import elegir_fuente_por_ticker, panel_fuente_unica
from qbaa.ft_data import load_ft_price_series


def test_costo_two_way_cobra_compra_mas_venta():
    bought, sold, traded = traded_two_way({"A": 0.5, "B": 0.5}, {"A": 1.0, "B": 0.0})
    assert bought == pytest.approx(0.5)
    assert sold == pytest.approx(0.5)
    assert traded == pytest.approx(1.0)
    assert turnover_one_way({"A": 0.5, "B": 0.5}, {"A": 1.0, "B": 0.0}) == pytest.approx(0.5)

    idx = pd.bdate_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"A": [10.0, 10.0], "B": [10.0, 10.0]}, index=idx)
    _, capital, turn, cost = apply_rebalance(
        1000.0,
        {"A": 1.0, "B": 0.0},
        prices,
        idx[0],
        cost_bps=10.0,
        drifted={"A": 0.5, "B": 0.5},
        slippage_bps=5.0,
        cost_convention="two_way",
    )
    assert turn == pytest.approx(1.0)
    # 10 bps + 5 bps sobre el importe two-way 1.0
    assert cost == pytest.approx(1000.0 * 0.0015)
    assert capital == pytest.approx(998.5)


def test_costo_one_way_legado_sigue_disponible():
    idx = pd.bdate_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"A": [10.0, 10.0], "B": [10.0, 10.0]}, index=idx)
    _, capital, turn, cost = apply_rebalance(
        1000.0,
        {"A": 1.0},
        prices,
        idx[0],
        cost_bps=10.0,
        drifted={"A": 0.5, "B": 0.5},
        cost_convention="one_way",
    )
    assert turn == pytest.approx(0.5)
    assert cost == pytest.approx(1000.0 * 0.001 * 0.5)
    assert capital == pytest.approx(999.5)


def test_ejecucion_siguiente_cierre_retrasa_el_rebalanceo():
    idx = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15], "B": [10, 10, 10, 10, 10, 10]}, index=idx, dtype=float)
    bench = pd.Series(np.linspace(100, 105, len(idx)), index=idx)
    weights = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=pd.DatetimeIndex([idx[1]], name="Date"))
    cfg_next = QBAAConfig(ejecucion="siguiente_cierre", cost_bps=0.0, cost_convention="two_way", initial_capital=1000.0)
    cfg_same = QBAAConfig(ejecucion="mismo_cierre", cost_bps=0.0, cost_convention="two_way", initial_capital=1000.0)
    nxt = simulate_weights(weights, prices, bench, cfg_next)
    same = simulate_weights(weights, prices, bench, cfg_same)
    # El retorno del día de decisión lo gana la cartera previa (caja).
    # mismo_cierre compra A a 11; siguiente_cierre sigue en caja ese día y compra A a 12.
    assert nxt.equity.loc[idx[1]] == pytest.approx(1000.0)
    assert same.equity.loc[idx[1]] == pytest.approx(1000.0)
    assert nxt.equity.loc[idx[2]] == pytest.approx(1000.0)
    assert same.equity.loc[idx[2]] == pytest.approx(1000.0 * 12 / 11)
    assert same.equity.iloc[-1] == pytest.approx(1000.0 * 15 / 11)
    assert nxt.equity.iloc[-1] == pytest.approx(1000.0 * 15 / 12)
    assert same.equity.iloc[-1] > nxt.equity.iloc[-1]


def test_cash_rinde_tasa_configurable():
    idx = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"A": [10.0] * 5}, index=idx)
    bench = pd.Series([100.0] * 5, index=idx)
    weights = pd.DataFrame({"CASH": [1.0]}, index=pd.DatetimeIndex([idx[0]], name="Date"))
    flat = simulate_weights(
        weights, prices, bench, QBAAConfig(ejecucion="mismo_cierre", cost_bps=0.0, cash_rf_annual=0.0)
    )
    grown = simulate_weights(
        weights, prices, bench, QBAAConfig(ejecucion="mismo_cierre", cost_bps=0.0, cash_rf_annual=0.252)
    )
    assert flat.equity.iloc[-1] == pytest.approx(flat.equity.iloc[0])
    assert grown.equity.iloc[-1] > grown.equity.iloc[0]


def test_pesos_derivan_entre_decisiones():
    idx = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"A": [10.0, 20.0, 20.0, 20.0], "B": [10.0, 10.0, 10.0, 10.0]}, index=idx)
    bench = pd.Series([100.0] * 4, index=idx)
    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=pd.DatetimeIndex([idx[0]], name="Date"))
    result = simulate_weights(
        weights,
        prices,
        bench,
        QBAAConfig(ejecucion="mismo_cierre", cost_bps=0.0, initial_capital=1000.0),
    )
    # A se duplica y B queda plano: el capital pasa de 1000 a 1500, no se
    # rellena el peso objetivo 50/50.
    assert result.equity.loc[idx[1]] == pytest.approx(1500.0)
    assert result.diagnostics["weights_drift"] is True


def test_fuente_unica_no_mezcla_fechas():
    idx = pd.bdate_range("2020-01-01", periods=4)
    local = pd.DataFrame({"AAA": [1.0, np.nan, 3.0, 4.0], "BBB": [10.0, 11.0, 12.0, 13.0]}, index=idx)
    ft = pd.DataFrame({"AAA": [1.5, 2.5, np.nan, 4.5]}, index=idx)
    fuentes = elegir_fuente_por_ticker(local, ft)
    assert fuentes["AAA"] == "ft"
    assert fuentes["BBB"] == "local"
    panel = panel_fuente_unica(local, ft, fuentes)
    # AAA sale entero de FT: el hueco de FT no se rellena con el 3.0 local.
    assert panel.loc[idx[1], "AAA"] == pytest.approx(2.5)
    assert pd.isna(panel.loc[idx[2], "AAA"])
    assert panel.loc[idx[2], "BBB"] == pytest.approx(12.0)


def test_dividendos_ft_ausentes_avisan(tmp_path):
    folder = tmp_path / "SPY"
    folder.mkdir()
    stamps = pd.bdate_range("2021-01-04", periods=3)
    pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [100.0, 101.0, 102.0],
            "high": [100.0, 101.0, 102.0],
            "low": [100.0, 101.0, 102.0],
            "close": [100.0, 101.0, 102.0],
            "volume": [1, 1, 1],
        }
    ).to_parquet(folder / "df_1d.parquet")
    with pytest.warns(UserWarning, match="dividends.parquet"):
        load_ft_price_series("SPY", tmp_path, total_return=True)


def test_dato_faltante_no_inventa_precio():
    idx = pd.bdate_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": [10.0, np.nan, np.nan]}, index=idx)
    bench = pd.Series([100.0, 100.0, 101.0], index=idx)
    weights = pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex([idx[0]], name="Date"))
    result = simulate_weights(
        weights,
        prices,
        bench,
        QBAAConfig(ejecucion="mismo_cierre", cost_bps=0.0, initial_capital=1000.0),
    )
    # ffill conserva el último precio conocido; no hay bfill hacia el pasado.
    assert result.equity.iloc[-1] == pytest.approx(1000.0)
    assert result.diagnostics["bfill_used"] is False

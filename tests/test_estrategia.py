"""Contrato de la estrategia pura: paridad, causalidad, restricciones y pureza."""

from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qbaa.config import QBAAConfig
from qbaa.data import load_market_data
from qbaa.estrategia import crear_qbaa
from qbaa.proveedor import PanelEnMemoria
from qbaa.strategy import panel_para_estrategia, run_qbaa, universo_desde_datos
from qbaa.tactical import ensure_cash_series, run_tactical
from qbaa.tickers import universo_invertible


def _cfg(**kwargs) -> QBAAConfig:
    base = dict(
        start_date="2018-01-02",
        end_date="2019-12-31",
        warmup_months=12,
        ejecucion="mismo_cierre",
        cost_convention="one_way",
        cash_rf_annual=0.0,
    )
    base.update(kwargs)
    return QBAAConfig(**base)


@pytest.fixture(scope="module")
def datos_cortos():
    # Paridad histórica: CSV y snapshot FactSet, camino legado explícito.
    cfg = _cfg(fuente_datos="legacy_csv")
    data = load_market_data(cfg)
    return cfg, data


def _pesos_estrategia(cfg, data, modo: str) -> pd.DataFrame:
    panel = panel_para_estrategia(data, cfg)
    if modo == "tactico":
        panel = ensure_cash_series(panel, data.cash, cfg)
    estrategia = crear_qbaa(
        PanelEnMemoria(data.fundamentals),
        modo=modo,
        universo=universo_desde_datos(data, cfg),
        mercado=cfg.market_ticker,
        benchmark=cfg.benchmark_ticker,
        tickers_manga=tuple(cfg.bond_universe) + tuple(cfg.sector_universe),
    )
    return estrategia(panel, cfg.strategy_params())


def _assert_pesos_iguales(actual: pd.DataFrame, expected: pd.DataFrame, tol: float = 1e-10):
    cols = sorted(set(actual.columns) | set(expected.columns))
    left = actual.reindex(columns=cols).fillna(0.0)
    right = expected.reindex(index=actual.index, columns=cols).fillna(0.0)
    assert list(actual.index) == list(expected.index)
    diff = (left - right).abs().to_numpy().max()
    assert diff <= tol, f"diferencia máxima de pesos {diff}"


def _assert_restricciones(pesos: pd.DataFrame, precios: pd.DataFrame):
    assert len(pesos) > 0
    assert pesos.index.is_unique
    assert pesos.index.is_monotonic_increasing
    assert set(pesos.index).issubset(set(precios.index))
    assert (pesos.fillna(0.0) >= -1e-12).all().all()
    sums = pesos.fillna(0.0).sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-8)
    # Diagnósticos no viven en el frame de pesos.
    assert "regime" not in pesos.columns
    assert "offensive_weight" not in pesos.columns


@pytest.mark.parametrize(
    "modo,sleeve,transition",
    [
        ("base", "low_beta_equities", "binary"),
        ("tactico", "low_beta_equities", "binary"),
        ("tactico", "low_beta_equities", "stepped"),
        ("tactico", "cash", "binary"),
        ("tactico", "tactical_bonds", "binary"),
        ("tactico", "tactical_bonds", "stepped"),
    ],
)
def test_paridad_pesos_con_backtest(datos_cortos, modo, sleeve, transition):
    _, data = datos_cortos
    cfg = _cfg(defensive_sleeve=sleeve, transition_mode=transition)
    pesos = _pesos_estrategia(cfg, data, modo)
    if modo == "base":
        run = run_qbaa(cfg, data)
    else:
        run = run_tactical(cfg, data)
    _assert_pesos_iguales(pesos, run.backtest.weights_history)
    panel = panel_para_estrategia(data, cfg)
    _assert_restricciones(pesos, panel)
    assert "SPY" not in pesos.columns
    assert "BIL" not in universo_invertible(universo_desde_datos(data, cfg))


def test_causalidad_truncar_y_perturbar(datos_cortos):
    cfg, data = datos_cortos
    panel = panel_para_estrategia(data, cfg)
    estrategia = crear_qbaa(
        PanelEnMemoria(data.fundamentals),
        modo="tactico",
        universo=universo_desde_datos(data, cfg),
    )
    pesos, diag = estrategia.generar_pesos(panel, cfg.strategy_params())
    corte = pesos.index[len(pesos) // 2]

    trunc = panel.loc[:corte]
    pesos_t, _ = estrategia.generar_pesos(trunc, cfg.strategy_params())
    comunes = pesos_t.index.intersection(pesos.index[pesos.index <= corte])
    _assert_pesos_iguales(pesos_t.loc[comunes], pesos.loc[comunes])

    mut = panel.copy()
    mut.loc[mut.index > corte] = mut.loc[mut.index > corte] * 3.0
    pesos_m, diag_m = estrategia.generar_pesos(mut, cfg.strategy_params())
    previas = pesos.index[pesos.index <= corte]
    _assert_pesos_iguales(pesos_m.loc[previas], pesos.loc[previas])
    assert list(diag_m.loc[previas, "regime"]) == list(diag.loc[previas, "regime"])

    # Fundamentales posteriores a la fecha de corte no cambian pesos previos.
    fund = data.fundamentals.long.copy()
    fund.loc[fund["available_date"] > corte, "value"] = 999.0
    estrategia_f = crear_qbaa(PanelEnMemoria(fund), modo="tactico", universo=universo_desde_datos(data, cfg))
    pesos_f, _ = estrategia_f.generar_pesos(panel, cfg.strategy_params())
    _assert_pesos_iguales(pesos_f.loc[previas], pesos.loc[previas])


def test_cien_por_ciento_cash_y_un_solo_activo():
    idx = pd.bdate_range("2019-01-02", periods=280)
    precios = pd.DataFrame(
        {
            "SPY": np.linspace(100, 110, len(idx)),
            "BIL": np.linspace(100, 101, len(idx)),
        },
        index=idx,
    )
    vacio = pd.DataFrame(columns=["ticker", "ratio", "period_end", "available_date", "value"])
    estrategia = crear_qbaa(vacio, modo="tactico", universo=["AAA"], start_date="2019-01-02", warmup_months=12)
    pesos = estrategia(precios, {"start_date": "2019-01-02", "warmup_months": 12, "defensive_sleeve": "cash"})
    assert len(pesos) > 0
    # Sin acciones elegibles la manga de caja queda en BIL o CASH, un solo activo.
    assert np.allclose(pesos.max(axis=1), 1.0)
    assert np.allclose(pesos.sum(axis=1), 1.0)
    assert ((pesos > 0).sum(axis=1) == 1).all()

    solo = pd.DataFrame({"ONLY": np.linspace(10, 12, len(idx)), "SPY": np.linspace(100, 120, len(idx))}, index=idx)
    estrategia_one = crear_qbaa(vacio, modo="base", universo=["ONLY"], start_date="2019-01-02")
    pesos_one = estrategia_one(solo, {"start_date": "2019-01-02", "warmup_months": 12})
    assert len(pesos_one) > 0
    assert np.allclose(pesos_one.sum(axis=1), 1.0)
    assert (pesos_one.fillna(0) >= -1e-12).all().all()


def test_estrategia_es_pura_y_no_muta(datos_cortos, monkeypatch):
    cfg, data = datos_cortos
    panel = panel_para_estrategia(data, cfg)
    proveedor = PanelEnMemoria(data.fundamentals)
    precios = panel.copy()
    antes = precios.copy()
    fund_antes = data.fundamentals.long.copy()

    def _boom(*_args, **_kwargs):
        raise AssertionError("la estrategia no debe leer disco")

    monkeypatch.setattr(builtins, "open", _boom)
    monkeypatch.setattr(pd, "read_csv", _boom)
    monkeypatch.setattr(pd, "read_excel", _boom)
    monkeypatch.setattr(pd, "read_parquet", _boom)

    estrategia = crear_qbaa(proveedor, modo="base", universo=universo_desde_datos(data, cfg))
    pesos = estrategia(precios, cfg.strategy_params())
    diag = estrategia.diagnosticos(precios, cfg.strategy_params())
    assert len(pesos) == len(diag)
    pd.testing.assert_frame_equal(precios, antes)
    pd.testing.assert_frame_equal(data.fundamentals.long, fund_antes)
    assert not hasattr(data, "_beta_cache")


def test_paridad_contra_weights_history_anterior_a_la_extraccion():
    """Los pesos legados deben coincidir con el motor anterior a crear_qbaa.

    La referencia se capturó en main antes de la extracción, con ejecución al
    mismo cierre y costos one-way. Solo prueba que la extracción no cambió la
    lógica. El táctico puede diferir en ~1e-8 porque ADBE/BRK-B ya no se
    mezclan fecha a fecha con el suplemento.
    """
    root = Path(__file__).resolve().parent / "fixtures" / "legacy_parity"
    cfg = QBAAConfig(
        fuente_datos="legacy_csv",
        ejecucion="mismo_cierre",
        cost_convention="one_way",
        cash_rf_annual=0.0,
    )
    data = load_market_data(cfg)
    base = run_qbaa(cfg, data).backtest.weights_history
    tac = run_tactical(cfg, data).backtest.weights_history
    old_base = pd.read_parquet(root / "weights_base.parquet")
    old_tac = pd.read_parquet(root / "weights_tactical.parquet")
    _assert_pesos_iguales(base, old_base, tol=1e-10)
    _assert_pesos_iguales(tac, old_tac, tol=1e-6)


def test_alias_brk_y_etf_fuera_del_universo(datos_cortos):
    cfg, data = datos_cortos
    panel = panel_para_estrategia(data, cfg).rename(columns={"BRK-B": "BRK.B"})
    universo = universo_desde_datos(data, cfg) + ["SPY", "BIL", "BRK.B"]
    estrategia = crear_qbaa(PanelEnMemoria(data.fundamentals), modo="base", universo=universo)
    pesos = estrategia(panel, cfg.strategy_params())
    assert "SPY" not in pesos.columns
    assert "BRK.B" not in pesos.columns
    diag = estrategia.diagnosticos()
    usados = set()
    for selected in diag["selected_stocks"]:
        usados.update(selected)
    assert "SPY" not in usados
    assert "BIL" not in usados

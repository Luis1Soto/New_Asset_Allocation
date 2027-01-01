"""La manga defensiva es configurable; los defaults conservan el comportamiento actual."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.estrategia import crear_qbaa
from qbaa.sleeves import select_defensive_sleeve


def _panel_defensivo():
    idx = pd.bdate_range("2019-01-01", periods=400)
    up = pd.Series(np.linspace(80, 120, len(idx)), index=idx)
    down = pd.Series(np.linspace(120, 70, len(idx)), index=idx)
    prices = pd.DataFrame(
        {
            "IEF": down,
            "TIP": down * 0.99,
            "BIL": np.linspace(100, 104, len(idx)),
            "SHY": np.linspace(100, 103, len(idx)),
            "GLD": down,
            "SPY": up,
        },
        index=idx,
    )
    return idx, prices


def test_defaults_conservan_fallback_a_bil():
    idx, prices = _panel_defensivo()
    cfg = QBAAConfig(canary_signal="sma12", sleeve_top_n=2, require_positive_abs_momentum=True)
    assert cfg.cash_explicito is False
    assert cfg.fallback_defensivo == "legacy"
    assert cfg.defensive_sleeve == "low_beta_equities"
    assert select_defensive_sleeve("cash", prices, idx[-1], cfg, []) == ["BIL"]
    # Bonos con momentum negativo: el default sigue cayendo a BIL, no a CASH.
    assert select_defensive_sleeve("tactical_bonds", prices, idx[-1], cfg, []) == ["BIL"]
    # SHY forma parte del universo sectorial por defecto y tiene momentum positivo.
    assert select_defensive_sleeve("sector_rotation", prices, idx[-1], cfg, []) == ["SHY"]


def test_cash_explicito_usa_cash_aunque_exista_bil():
    idx, prices = _panel_defensivo()
    cfg = QBAAConfig(cash_explicito=True, canary_signal="sma12")
    assert select_defensive_sleeve("cash", prices, idx[-1], cfg, []) == ["CASH"]


def test_fallback_cash_cuando_falla_el_momentum():
    idx, prices = _panel_defensivo()
    cfg = QBAAConfig(
        canary_signal="sma12",
        require_positive_abs_momentum=True,
        fallback_defensivo="cash",
        sleeve_top_n=2,
        bond_universe=("IEF", "TIP"),
        sector_universe=("GLD",),
    )
    assert select_defensive_sleeve("tactical_bonds", prices, idx[-1], cfg, []) == ["CASH"]
    assert select_defensive_sleeve("sector_rotation", prices, idx[-1], cfg, []) == ["CASH"]


def test_universo_defensivo_configurable():
    idx, prices = _panel_defensivo()
    cfg = QBAAConfig(
        canary_signal="sma12",
        bond_universe=("IEF",),
        require_positive_abs_momentum=False,
        sleeve_top_n=1,
        fallback_defensivo="cash",
    )
    # IEF cae, pero sin filtro de momentum absoluto entra igual.
    assert select_defensive_sleeve("tactical_bonds", prices, idx[-1], cfg, []) == ["IEF"]


def test_cash_explicito_produce_pesos_validos_y_puede_ser_cien_por_cien():
    idx, prices = _panel_defensivo()
    vacio = pd.DataFrame(columns=["ticker", "ratio", "period_end", "available_date", "value"])
    estrategia = crear_qbaa(
        vacio,
        modo="tactico",
        universo=["AAA"],
        start_date="2019-01-02",
        warmup_months=12,
        defensive_sleeve="cash",
        cash_explicito=True,
        transition_mode="binary",
        regime_freq="6M",
        rebalance_freq="6M",
    )
    pesos = estrategia(
        prices,
        {
            "start_date": "2019-01-02",
            "warmup_months": 12,
            "defensive_sleeve": "cash",
            "cash_explicito": True,
            "regime_freq": "6M",
            "rebalance_freq": "6M",
        },
    )
    assert len(pesos) > 0
    assert np.allclose(pesos.sum(axis=1), 1.0)
    assert (pesos.fillna(0.0) >= -1e-12).all().all()
    assert "CASH" in pesos.columns
    assert np.allclose(pesos["CASH"], 1.0)


def test_cash_etf_elige_bil_o_shy():
    idx, prices = _panel_defensivo()
    cfg = QBAAConfig(canary_signal="sma12", sleeve_top_n=1, require_positive_abs_momentum=True)
    picked = select_defensive_sleeve("cash_etf", prices, idx[-1], cfg, [])
    assert picked[0] in {"BIL", "SHY"}

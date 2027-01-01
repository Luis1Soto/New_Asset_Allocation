"""Frecuencias, régimen stepped/binary, mangas, IS/OOS y timing luck."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.experiments import run_experiment_grid, timing_luck_sensitivity
from qbaa.momentum import decide_exposure, momentum_13612u
from qbaa.schedule import schedule_dates
from qbaa.sleeves import select_defensive_sleeve, select_sector_rotation
from qbaa.tactical import blend_weights, split_is_oos


def test_schedule_supports_all_requested_frequencies():
    idx = pd.bdate_range("2020-01-02", "2021-12-31")
    start = pd.Timestamp("2020-02-03")
    counts = {}
    for freq in ["2W", "1M", "2M", "3M", "6M"]:
        dates = schedule_dates(idx, freq, start, idx.max())
        assert dates, freq
        assert all(d in idx for d in dates)
        counts[freq] = len(dates)
    assert counts["2W"] > counts["1M"] > counts["2M"] > counts["3M"] > counts["6M"]
    # 2W = cada 10 sesiones
    tw = schedule_dates(idx, "2W", start, idx.max())
    pos = [int(idx.get_indexer([d])[0]) for d in tw]
    assert all(b - a == 10 for a, b in zip(pos, pos[1:]))


def test_timing_luck_offset_shifts_trading_days():
    idx = pd.bdate_range("2020-01-02", periods=80)
    base = schedule_dates(idx, "1M", pd.Timestamp("2020-02-03"), idx.max(), offset_days=0)
    shifted = schedule_dates(idx, "1M", pd.Timestamp("2020-02-03"), idx.max(), offset_days=3)
    assert len(base) == len(shifted)
    for a, b in zip(base, shifted):
        assert int(idx.get_indexer([b])[0]) - int(idx.get_indexer([a])[0]) == 3


def test_stepped_vs_binary_transition():
    scores = pd.Series({"A": 0.2, "B": -0.1, "C": 0.05, "D": -0.02})
    regime_b, w_b, _ = decide_exposure(scores, "binary", rule="average")
    regime_s, w_s, detail = decide_exposure(scores, "stepped", rule="average")
    assert w_b in (0.0, 1.0)
    assert regime_b in {"Offensive", "Defensive"}
    assert detail["frac_positive"] == 0.5
    assert w_s == 0.5
    assert regime_s == "Mixed"

    all_pos = pd.Series({"A": 0.1, "B": 0.2})
    _, w_all, _ = decide_exposure(all_pos, "stepped")
    assert w_all == 1.0
    none_pos = pd.Series({"A": -0.1, "B": -0.2})
    _, w_none, _ = decide_exposure(none_pos, "stepped")
    assert w_none == 0.0


def test_13612u_is_unweighted_average():
    idx = pd.bdate_range("2019-01-01", periods=400)
    prices = pd.Series(np.linspace(100, 140, len(idx)), index=idx)
    asof = idx[-1]
    me = prices.resample("ME").last().dropna()
    p0 = me.iloc[-1]
    expected = np.mean(
        [
            p0 / me.iloc[-2] - 1,
            p0 / me.iloc[-4] - 1,
            p0 / me.iloc[-7] - 1,
            p0 / me.iloc[-13] - 1,
        ]
    )
    assert np.isclose(momentum_13612u(prices, asof), expected)


def test_sector_rotation_falls_back_to_cash_when_momentum_not_positive():
    idx = pd.bdate_range("2019-01-01", periods=400)
    # Precios decrecientes: momentum absoluto negativo.
    down = pd.Series(np.linspace(100, 60, len(idx)), index=idx)
    prices = pd.DataFrame({"GLD": down, "XLE": down * 0.9, "BIL": np.linspace(100, 104, len(idx))}, index=idx)
    cfg = QBAAConfig(
        sector_universe=("GLD", "XLE"),
        require_positive_abs_momentum=True,
        canary_signal="sma12",
        cash_proxy="BIL",
        sleeve_top_n=2,
    )
    picked = select_sector_rotation(prices, idx[-1], cfg)
    assert picked == ["BIL"]


def test_defensive_sleeve_modes_and_cash_fallback():
    idx = pd.bdate_range("2019-01-01", periods=400)
    up = pd.Series(np.linspace(80, 120, len(idx)), index=idx)
    prices = pd.DataFrame(
        {
            "IEF": up,
            "TIP": up * 1.01,
            "BIL": np.linspace(100, 103, len(idx)),
            "JNJ": up,
        },
        index=idx,
    )
    cfg = QBAAConfig(canary_signal="sma12", sleeve_top_n=2, require_positive_abs_momentum=True)
    cash = select_defensive_sleeve("cash", prices, idx[-1], cfg, ["JNJ"])
    bonds = select_defensive_sleeve("tactical_bonds", prices, idx[-1], cfg, ["JNJ"])
    lowb = select_defensive_sleeve("low_beta_equities", prices, idx[-1], cfg, ["JNJ"])
    missing_sector = select_defensive_sleeve("sector_rotation", prices, idx[-1], cfg, ["JNJ"])
    assert cash == ["BIL"]
    assert set(bonds).issubset({"IEF", "TIP", "BIL"})
    assert lowb == ["JNJ"]
    # No hay GLD/DBC/... en el panel: cae a caja.
    assert missing_sector == ["BIL"]


def test_blend_weights_respects_offensive_fraction():
    blended = blend_weights({"A": 1.0}, {"BIL": 1.0}, 0.5)
    assert np.isclose(blended["A"], 0.5)
    assert np.isclose(blended["BIL"], 0.5)


def test_is_oos_split_returns_side_by_side():
    idx = pd.bdate_range("2018-01-02", "2019-12-31")
    equity = pd.Series(np.linspace(100, 140, len(idx)), index=idx)
    bench = pd.Series(np.linspace(100, 120, len(idx)), index=idx)
    table = split_is_oos(equity, bench, "2018-12-31")
    assert list(table.columns) == ["IS", "OOS"]
    assert "CAGR" in table.index
    assert np.isfinite(table.loc["CAGR", "IS"])
    assert np.isfinite(table.loc["CAGR", "OOS"])


def test_experiment_grid_and_timing_luck_on_ft_fixtures(ft_fixture_dir):
    # Rejilla mínima sobre fixture FT sintético: el camino de producción, offline.
    cfg = QBAAConfig(
        ft_data_dir=ft_fixture_dir,
        fuente_datos="ft",
        start_date="2018-01-02",
        end_date="2019-12-31",
        warmup_months=12,
        regime_freq="6M",
        rebalance_freq="6M",
        in_sample_end="2019-06-30",
        cost_bps=10.0,
        beta_min_obs=60,
        beta_window=80,
    )
    grid = run_experiment_grid(
        {
            "regime_freq": ["6M"],
            "transition_mode": ["binary", "stepped"],
            "defensive_sleeve": ["cash", "low_beta_equities"],
        },
        base_config=cfg,
    )
    for col in ["CAGR", "Volatility", "Sharpe", "Sortino", "MaxDD", "Turnover", "PctTimeDefensive", "IS_CAGR", "OOS_CAGR"]:
        assert col in grid.columns
    assert len(grid) == 4

    luck = timing_luck_sensitivity(cfg, offsets=(0, 3))
    assert list(luck["schedule_offset_days"]) == [0, 3]
    assert luck["CAGR"].notna().all()

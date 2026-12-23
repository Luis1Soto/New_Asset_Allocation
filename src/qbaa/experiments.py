"""Rejilla de experimentos, IS/OOS y sensibilidad a timing luck."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.data import MarketData, load_market_data
from qbaa.tactical import run_tactical, split_is_oos


def _row_from_run(name: str, run) -> dict:
    metrics = run.backtest.metrics["QBAA"]
    is_oos = run.is_oos if run.is_oos is not None else split_is_oos(
        run.backtest.equity, run.backtest.benchmark, run.config.in_sample_end, run.config.trading_days
    )
    row = {
        "experiment": name,
        "regime_freq": run.config.regime_freq,
        "rebalance_freq": run.config.rebalance_freq,
        "canary_signal": run.config.canary_signal,
        "transition_mode": run.config.transition_mode,
        "defensive_sleeve": run.config.defensive_sleeve,
        "cost_bps": run.config.cost_bps,
        "slippage_bps": run.config.slippage_bps,
        "tax_rate": run.config.tax_rate,
        "CAGR": metrics.get("CAGR"),
        "Volatility": metrics.get("Volatility"),
        "Sharpe": metrics.get("Sharpe"),
        "Sortino": metrics.get("Sortino"),
        "MaxDD": metrics.get("MaxDrawdown"),
        "Turnover": run.backtest.diagnostics.get("mean_turnover"),
        "PctTimeDefensive": run.backtest.diagnostics.get("pct_time_defensive"),
        "TotalCosts": run.backtest.diagnostics.get("total_costs"),
        "TotalTaxes": run.backtest.diagnostics.get("total_taxes"),
    }
    if "IS" in is_oos.columns:
        row["IS_CAGR"] = is_oos.loc["CAGR", "IS"] if "CAGR" in is_oos.index else None
        row["IS_Sharpe"] = is_oos.loc["Sharpe", "IS"] if "Sharpe" in is_oos.index else None
        row["OOS_CAGR"] = is_oos.loc["CAGR", "OOS"] if "CAGR" in is_oos.index else None
        row["OOS_Sharpe"] = is_oos.loc["Sharpe", "OOS"] if "Sharpe" in is_oos.index else None
    return row


def run_experiment_grid(
    grid: dict[str, list] | None = None,
    base_config: QBAAConfig | None = None,
    data: MarketData | None = None,
) -> pd.DataFrame:
    """Corre una rejilla y devuelve un DataFrame de comparación.

    ``grid`` mapea campos de ``QBAAConfig`` a listas de valores.
    """
    base = base_config or QBAAConfig()
    data = data or load_market_data(base)
    grid = grid or {
        "regime_freq": ["6M"],
        "rebalance_freq": ["6M"],
        "canary_signal": ["ret12"],
        "transition_mode": ["binary"],
        "defensive_sleeve": ["low_beta_equities"],
    }
    keys = list(grid.keys())
    rows = []
    for values in product(*[grid[k] for k in keys]):
        overrides = dict(zip(keys, values))
        cfg = replace(base, **overrides)
        name = "|".join(f"{k}={v}" for k, v in overrides.items())
        run = run_tactical(cfg, data)
        rows.append(_row_from_run(name, run))
    return pd.DataFrame(rows)


def timing_luck_sensitivity(
    config: QBAAConfig | None = None,
    data: MarketData | None = None,
    offsets: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Repite el mismo experimento desplazando el calendario N días hábiles."""
    config = config or QBAAConfig()
    data = data or load_market_data(config)
    offsets = offsets or config.timing_luck_offsets
    rows = []
    for offset in offsets:
        cfg = replace(config, schedule_offset_days=int(offset))
        run = run_tactical(cfg, data)
        row = _row_from_run(f"offset={offset}", run)
        row["schedule_offset_days"] = int(offset)
        rows.append(row)
    return pd.DataFrame(rows)

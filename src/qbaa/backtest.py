"""Backtest en días hábiles con deriva de pesos y costos de transacción."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.metrics import summarize
from qbaa.optimize import semivariance_weights, sortino_weights


@dataclass
class BacktestResult:
    equity: pd.Series
    benchmark: pd.Series
    weights_history: pd.DataFrame
    decisions: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    metrics: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)


def _price_on(prices: pd.DataFrame, ticker: str, date: pd.Timestamp) -> float:
    if ticker not in prices.columns:
        return np.nan
    series = prices[ticker].loc[:date].dropna()
    if series.empty:
        return np.nan
    return float(series.iloc[-1])


def _portfolio_value(shares: dict[str, float], prices: pd.DataFrame, date: pd.Timestamp) -> float:
    total = 0.0
    for ticker, qty in shares.items():
        px = _price_on(prices, ticker, date)
        if np.isnan(px):
            continue
        total += qty * px
    return float(total)


def _drifted_weights(
    shares: dict[str, float],
    prices: pd.DataFrame,
    date: pd.Timestamp,
    capital: float,
) -> dict[str, float]:
    if capital <= 0:
        return {t: 0.0 for t in shares}
    weights = {}
    for ticker, qty in shares.items():
        px = _price_on(prices, ticker, date)
        weights[ticker] = 0.0 if np.isnan(px) else qty * px / capital
    return weights


def turnover_one_way(old: dict[str, float], new: dict[str, float]) -> float:
    keys = set(old) | set(new)
    return 0.5 * sum(abs(new.get(k, 0.0) - old.get(k, 0.0)) for k in keys)


def apply_rebalance(
    capital: float,
    target_weights: dict[str, float],
    prices: pd.DataFrame,
    date: pd.Timestamp,
    cost_bps: float,
    drifted: dict[str, float] | None = None,
) -> tuple[dict[str, float], float, float, float]:
    """Rebalancea a pesos objetivo y descuenta costos sobre el turnover one-way."""
    drifted = drifted or {}
    turn = turnover_one_way(drifted, target_weights) if drifted else 1.0
    cost = capital * (cost_bps / 10_000.0) * turn
    capital_after = max(capital - cost, 0.0)
    shares: dict[str, float] = {}
    for ticker, weight in target_weights.items():
        px = _price_on(prices, ticker, date)
        if np.isnan(px) or px <= 0:
            continue
        shares[ticker] = (capital_after * weight) / px
    return shares, capital_after, turn, cost


def _target_weights(
    selected: list[str],
    universe: str,
    prices: pd.DataFrame,
    date: pd.Timestamp,
    config: QBAAConfig,
) -> dict[str, float]:
    live = [t for t in selected if t in prices.columns and pd.notna(_price_on(prices, t, date))]
    if not live:
        return {}
    if universe == "Offensive":
        weights = sortino_weights(prices, live, date, config)
    else:
        weights = semivariance_weights(prices, live, date, config)
    if not weights:
        eq = 1.0 / len(live)
        weights = {t: eq for t in live}
    return weights


def run_backtest(
    decisions: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark: pd.Series,
    config: QBAAConfig,
    cash: pd.Series | None = None,
) -> BacktestResult:
    """Simula la cartera en el calendario de días hábiles de ``prices``."""
    if decisions.empty:
        raise ValueError("No hay decisiones para backtestear.")

    px = prices.copy()
    if cash is not None and config.include_cash_in_defensive:
        px[config.cash_ticker] = cash.reindex(px.index)

    # Solo ffill del último precio conocido. Nunca bfill.
    px = px.ffill()
    calendar = px.index
    decision_map = {
        pd.Timestamp(row.Date): row for row in decisions.itertuples(index=False)
    }

    start = min(decision_map)
    calendar = calendar[calendar >= start]
    if calendar.empty:
        raise ValueError("El calendario de precios no cubre la primera fecha de decisión.")

    capital = float(config.initial_capital)
    shares: dict[str, float] = {}
    equity_rows: list[tuple[pd.Timestamp, float]] = []
    weight_rows: list[dict] = []
    turnover_rows: list[tuple[pd.Timestamp, float]] = []
    cost_rows: list[tuple[pd.Timestamp, float]] = []
    started = False

    for date in calendar:
        date = pd.Timestamp(date)
        if date in decision_map:
            row = decision_map[date]
            selected = list(row.selected_stocks)
            universe = str(row.chosen_universe)
            if started and shares:
                capital = _portfolio_value(shares, px, date)
                drifted = _drifted_weights(shares, px, date, capital)
            else:
                capital = float(config.initial_capital)
                drifted = {}
            targets = _target_weights(selected, universe, px, date, config)
            shares, capital, turn, cost = apply_rebalance(
                capital, targets, px, date, config.cost_bps, drifted=drifted
            )
            weight_rows.append({"Date": date, **targets})
            turnover_rows.append((date, turn))
            cost_rows.append((date, cost))
            started = True

        if not started:
            continue
        value = _portfolio_value(shares, px, date) if shares else capital
        equity_rows.append((date, value))

    equity = pd.Series({d: v for d, v in equity_rows}, name="QBAA").sort_index()
    bench_px = benchmark.reindex(equity.index).ffill()
    first_bench = bench_px.first_valid_index()
    if first_bench is None:
        raise ValueError("El benchmark no tiene precios en el calendario del backtest.")
    bench_px = bench_px.loc[first_bench:]
    equity = equity.loc[first_bench:]
    benchmark_equity = config.initial_capital * bench_px / float(bench_px.iloc[0])
    benchmark_equity.name = "Benchmark"

    weights_history = (
        pd.DataFrame(weight_rows).set_index("Date") if weight_rows else pd.DataFrame()
    )
    turnover = pd.Series({d: t for d, t in turnover_rows}, name="turnover")
    costs = pd.Series({d: c for d, c in cost_rows}, name="costs")

    metrics = pd.DataFrame(
        {
            "QBAA": summarize(equity, benchmark_equity, config.trading_days),
            "Benchmark": summarize(benchmark_equity, benchmark_equity, config.trading_days),
        }
    )
    diagnostics = {
        "n_rebalances": int(len(weight_rows)),
        "total_costs": float(costs.sum()) if len(costs) else 0.0,
        "mean_turnover": float(turnover.mean()) if len(turnover) else 0.0,
        "calendar": "trading_days",
        "bfill_used": False,
        "cost_bps": config.cost_bps,
        "weekend_rows": int((equity.index.day_of_week >= 5).sum()),
    }
    return BacktestResult(
        equity=equity,
        benchmark=benchmark_equity,
        weights_history=weights_history,
        decisions=decisions,
        turnover=turnover,
        costs=costs,
        metrics=metrics,
        diagnostics=diagnostics,
    )

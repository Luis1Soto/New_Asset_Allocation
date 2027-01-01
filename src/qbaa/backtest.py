"""Backtest en días hábiles con deriva de pesos y costos de transacción.

Convención común (default, comparable con el laboratorio FT):
- costos = ``cost_rate * (bruto comprado + bruto vendido)`` como fracción del capital;
- ``slippage_bps`` se aplica aparte sobre el mismo importe negociado;
- ejecución al cierre siguiente: se decide al cierre ``t`` y se negocia al cierre ``t+1``;
- ``CASH`` rinde ``cash_rf_annual`` (0% en corridas de paridad);
- entre fechas de decisión los pesos derivan con los retornos.

La convención antigua (turnover one-way y ejecución al mismo cierre) queda
disponible solo como opción explícita de reproducción:
``cost_convention="one_way"`` y ``ejecucion="mismo_cierre"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.metrics import summarize
from qbaa.optimize import semivariance_weights, sortino_weights

CASH = "CASH"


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


def traded_two_way(old: dict[str, float], new: dict[str, float]) -> tuple[float, float, float]:
    """Devuelve (bruto comprado, bruto vendido, suma) como fracción del capital."""
    keys = set(old) | set(new)
    bought = 0.0
    sold = 0.0
    for key in keys:
        delta = float(new.get(key, 0.0) - old.get(key, 0.0))
        if delta > 0:
            bought += delta
        elif delta < 0:
            sold += -delta
    return bought, sold, bought + sold


def apply_rebalance(
    capital: float,
    target_weights: dict[str, float],
    prices: pd.DataFrame,
    date: pd.Timestamp,
    cost_bps: float,
    drifted: dict[str, float] | None = None,
    slippage_bps: float = 0.0,
    cost_convention: str = "two_way",
) -> tuple[dict[str, float], float, float, float]:
    """Rebalancea a pesos objetivo y descuenta costos y slippage.

    ``two_way``: cobra ``cost_bps`` y ``slippage_bps`` sobre comprado+vendido.
    ``one_way``: convención legada sobre ``0.5 * sum |Δw|`` (o 1 si no hay cartera previa).
    """
    drifted = drifted or {}
    convention = str(cost_convention).strip().lower()
    if convention == "one_way":
        turn = turnover_one_way(drifted, target_weights) if drifted else 1.0
        friction_bps = float(cost_bps) + float(slippage_bps)
        cost = capital * (friction_bps / 10_000.0) * turn
    elif convention == "two_way":
        if drifted:
            _, _, turn = traded_two_way(drifted, target_weights)
        else:
            # Primera asignación: se compra el 100% y no se vende nada.
            turn = float(sum(max(w, 0.0) for w in target_weights.values())) or 1.0
        cost = capital * ((float(cost_bps) + float(slippage_bps)) / 10_000.0) * turn
        # slippage se informa aparte en el simulador; aquí el total descontado
        # coincide con cobrar ambas tasas sobre el mismo importe negociado.
    else:
        raise ValueError(f"cost_convention desconocida: {cost_convention}")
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


def serie_cash(index: pd.DatetimeIndex, rf_annual: float, trading_days: int = 252) -> pd.Series:
    """Índice de caja. Con rf=0 el nivel es constante y el retorno es nulo."""
    daily = (1.0 + float(rf_annual)) ** (1.0 / float(trading_days)) - 1.0
    level = (1.0 + daily) ** np.arange(len(index))
    return pd.Series(level, index=index, name=CASH)


def _preparar_precios(
    prices: pd.DataFrame,
    cash: pd.Series | None,
    config: QBAAConfig,
) -> pd.DataFrame:
    px = prices.copy()
    if cash is not None and config.include_cash_in_defensive:
        px[config.cash_ticker] = cash.reindex(px.index)
    if CASH not in px.columns:
        px[CASH] = serie_cash(px.index, config.cash_rf_annual, config.trading_days)
    # Solo ffill del último precio conocido. Nunca bfill.
    return px.ffill()


def _pesos_desde_decisiones(
    decisions: pd.DataFrame,
    prices: pd.DataFrame,
    config: QBAAConfig,
) -> pd.DataFrame:
    """Camino legado de ``run_backtest`` cuando solo hay decisiones.

    El pipeline QBAA ya no usa este atajo: ``run_qbaa`` pasa los pesos de
    ``crear_qbaa``. Se conserva para tests unitarios del simulador.
    """
    rows = []
    index = []
    for row in decisions.itertuples(index=False):
        date = pd.Timestamp(row.Date)
        selected = list(row.selected_stocks)
        universe = str(row.chosen_universe)
        targets = _target_weights(selected, universe, prices, date, config)
        if not targets:
            targets = {CASH: 1.0}
        rows.append(targets)
        index.append(date)
    frame = pd.DataFrame(rows)
    frame.index = pd.DatetimeIndex(index, name="Date")
    return frame.fillna(0.0)


def simulate_weights(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark: pd.Series,
    config: QBAAConfig,
    cash: pd.Series | None = None,
    decisions: pd.DataFrame | None = None,
) -> BacktestResult:
    """Simula una historia de pesos objetivo. Única fuente de ejecución."""
    if weights is None or weights.empty:
        raise ValueError("No hay pesos para backtestear.")

    px = _preparar_precios(prices, cash, config)
    calendar = px.index
    weight_map = {pd.Timestamp(idx): row for idx, row in weights.iterrows()}
    start = min(weight_map)
    calendar = calendar[calendar >= start]
    if calendar.empty:
        raise ValueError("El calendario de precios no cubre la primera fecha de decisión.")

    ejecucion = str(getattr(config, "ejecucion", "siguiente_cierre")).strip().lower()
    if ejecucion not in {"siguiente_cierre", "mismo_cierre"}:
        raise ValueError(f"ejecucion desconocida: {ejecucion}")
    convention = str(getattr(config, "cost_convention", "two_way")).strip().lower()

    capital = float(config.initial_capital)
    shares: dict[str, float] = {}
    equity_rows: list[tuple[pd.Timestamp, float]] = []
    weight_rows: list[dict] = []
    turnover_rows: list[tuple[pd.Timestamp, float]] = []
    cost_rows: list[tuple[pd.Timestamp, float]] = []
    started = False
    pending: dict[str, float] | None = None
    pending_decision: pd.Timestamp | None = None

    def _rebalance(date: pd.Timestamp, targets: dict[str, float], decision_date: pd.Timestamp) -> None:
        nonlocal capital, shares, started
        if started and shares:
            capital_now = _portfolio_value(shares, px, date)
            drifted = _drifted_weights(shares, px, date, capital_now)
        else:
            capital_now = float(config.initial_capital) if not started else capital
            drifted = {CASH: 1.0} if not shares else {}
        clean = {k: float(v) for k, v in targets.items() if pd.notna(v) and float(v) > 0}
        if not clean:
            clean = {CASH: 1.0}
        shares, capital, turn, cost = apply_rebalance(
            capital_now,
            clean,
            px,
            date,
            config.cost_bps,
            drifted=drifted,
            slippage_bps=float(getattr(config, "slippage_bps", 0.0)),
            cost_convention=convention,
        )
        turnover_rows.append((date, turn))
        cost_rows.append((date, cost))
        started = True

    for date in calendar:
        date = pd.Timestamp(date)
        if pending is not None and ejecucion == "siguiente_cierre":
            _rebalance(date, pending, pending_decision or date)
            pending = None
            pending_decision = None

        if date in weight_map:
            row = weight_map[date]
            targets = {str(k): float(v) for k, v in row.items() if pd.notna(v)}
            weight_rows.append({"Date": date, **{k: float(v) for k, v in targets.items() if float(v) > 0}})
            if ejecucion == "mismo_cierre":
                _rebalance(date, targets, date)
            else:
                pending = targets
                pending_decision = date

        if not started and pending is None:
            continue
        if not started:
            # Decisión tomada, todavía en caja hasta el cierre siguiente.
            equity_rows.append((date, capital))
            continue
        value = _portfolio_value(shares, px, date) if shares else capital
        equity_rows.append((date, value))

    if not equity_rows:
        raise ValueError("La ejecución no produjo ninguna marca de capital.")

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
        "slippage_bps": float(getattr(config, "slippage_bps", 0.0)),
        "cost_convention": convention,
        "ejecucion": ejecucion,
        "cash_rf_annual": float(config.cash_rf_annual),
        "weekend_rows": int((equity.index.day_of_week >= 5).sum()),
        "weights_drift": True,
    }
    return BacktestResult(
        equity=equity,
        benchmark=benchmark_equity,
        weights_history=weights_history,
        decisions=decisions if decisions is not None else pd.DataFrame(),
        turnover=turnover,
        costs=costs,
        metrics=metrics,
        diagnostics=diagnostics,
    )


def run_backtest(
    decisions: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark: pd.Series,
    config: QBAAConfig,
    cash: pd.Series | None = None,
    weights: pd.DataFrame | None = None,
) -> BacktestResult:
    """Simula la cartera. Si llegan ``weights``, no recalcula la estrategia."""
    if decisions is None or (isinstance(decisions, pd.DataFrame) and decisions.empty and weights is None):
        raise ValueError("No hay decisiones para backtestear.")
    px = _preparar_precios(prices, cash, config)
    if weights is None:
        if decisions.empty:
            raise ValueError("No hay decisiones para backtestear.")
        weights = _pesos_desde_decisiones(decisions, px, config)
    return simulate_weights(weights, prices, benchmark, config, cash=cash, decisions=decisions)

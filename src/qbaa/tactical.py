"""Laboratorio táctico: frecuencias desacopladas, régimen y mangas."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qbaa.backtest import (
    BacktestResult,
    _drifted_weights,
    _portfolio_value,
    _price_on,
    apply_rebalance,
    turnover_one_way,
)
from qbaa.config import QBAAConfig
from qbaa.data import MarketData, load_market_data
from qbaa.estrategia import crear_qbaa
from qbaa.metrics import summarize
from qbaa.proveedor import PanelEnMemoria
from qbaa.strategy import panel_para_estrategia, universo_desde_datos
from qbaa.momentum import decide_exposure, month_end_panel, score_universe
from qbaa.optimize import semivariance_weights, sortino_weights
from qbaa.piotroski import rank_piotroski, select_top_tickers
from qbaa.schedule import schedule_dates, union_event_dates
from qbaa.sleeves import cash_ticker_or_synthetic, select_defensive_sleeve
from qbaa.universe import beta_asof, classify_universes, eligible_on_date, rolling_beta


@dataclass
class TacticalRun:
    data: MarketData
    decisions: pd.DataFrame
    betas: pd.DataFrame
    backtest: BacktestResult
    config: QBAAConfig
    is_oos: pd.DataFrame | None = None


def ensure_cash_series(prices: pd.DataFrame, cash: pd.Series | None, config: QBAAConfig) -> pd.DataFrame:
    """Añade BIL/CASH. Si no hay ETF de caja, crea un índice con rf diario."""
    out = prices.copy()
    if cash is not None:
        name = cash.name or config.cash_proxy
        out[name] = cash.reindex(out.index)
        if config.cash_proxy not in out.columns:
            out[config.cash_proxy] = out[name]
    if config.cash_ticker not in out.columns and config.cash_proxy not in out.columns:
        daily = (1.0 + config.cash_rf_annual) ** (1.0 / config.trading_days) - 1.0
        level = (1.0 + daily) ** np.arange(len(out))
        out[config.cash_ticker] = level
    elif config.cash_ticker not in out.columns and config.cash_proxy in out.columns:
        out[config.cash_ticker] = out[config.cash_proxy]
    return out


def _sleeve_weights(
    tickers: list[str],
    prices: pd.DataFrame,
    date: pd.Timestamp,
    config: QBAAConfig,
    offensive: bool,
) -> dict[str, float]:
    live = [t for t in tickers if t in prices.columns and pd.notna(_price_on(prices, t, date))]
    if not live:
        return {}
    if len(live) == 1:
        return {live[0]: 1.0}
    if offensive:
        weights = sortino_weights(prices, live, date, config)
    else:
        weights = semivariance_weights(prices, live, date, config)
    if not weights:
        eq = 1.0 / len(live)
        weights = {t: eq for t in live}
    return weights


def blend_weights(
    offensive_weights: dict[str, float],
    defensive_weights: dict[str, float],
    offensive_weight: float,
) -> dict[str, float]:
    off_w = float(np.clip(offensive_weight, 0.0, 1.0))
    blended: dict[str, float] = {}
    for ticker, weight in offensive_weights.items():
        blended[ticker] = blended.get(ticker, 0.0) + off_w * weight
    for ticker, weight in defensive_weights.items():
        blended[ticker] = blended.get(ticker, 0.0) + (1.0 - off_w) * weight
    total = sum(blended.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in blended.items()}


def build_tactical_decisions(
    data: MarketData,
    config: QBAAConfig,
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    investable = universo_desde_datos(data, config)
    cols = [t for t in investable if t in data.prices.columns]
    asset_rets = data.prices[cols].pct_change(fill_method=None)
    market_rets = data.market.pct_change(fill_method=None)
    betas = rolling_beta(asset_rets, market_rets, config.beta_window, config.beta_min_obs)
    month_ends = month_end_panel(prices)

    start = pd.Timestamp(config.start_date) + pd.DateOffset(months=config.warmup_months)
    end = prices.index.max()
    regime_dates = schedule_dates(
        prices.index, config.regime_freq, start, end, offset_days=config.schedule_offset_days
    )
    rebalance_dates = schedule_dates(
        prices.index, config.rebalance_freq, start, end, offset_days=config.schedule_offset_days
    )
    events = union_event_dates(regime_dates, rebalance_dates)
    regime_set = set(regime_dates)
    rebalance_set = set(rebalance_dates)

    last_offensive: list[str] = []
    last_defensive: list[str] = []
    last_weight = 0.0
    last_regime = "Defensive"
    ranking_cache: dict[tuple, list[str]] = {}
    rows = []

    for date in events:
        eligible = eligible_on_date(data.prices, date, investable, config.beta_min_obs)
        universes = classify_universes(beta_asof(betas, date), eligible, config)
        scores = score_universe(
            data.prices, universes["canary"], date, config.canary_signal, month_ends=month_ends
        )
        regime, off_weight, detail = decide_exposure(
            scores, transition_mode=config.transition_mode, rule=config.canary_rule
        )

        refresh_holdings = date in rebalance_set or not last_offensive
        if date in regime_set:
            last_weight = off_weight
            last_regime = regime
        if refresh_holdings:
            cache_id = (pd.Timestamp(date), tuple(universes["offensive"]), config.offensive_top_n)
            if cache_id in ranking_cache:
                last_offensive = ranking_cache[cache_id]
            else:
                ranking = rank_piotroski(
                    data.fundamentals,
                    universes["offensive"],
                    date,
                    top_n=config.offensive_top_n,
                    min_criteria=config.min_piotroski_criteria,
                    max_report_age_days=config.max_report_age_days,
                )
                last_offensive = select_top_tickers(ranking, config.offensive_top_n)
                ranking_cache[cache_id] = last_offensive
            last_defensive = select_defensive_sleeve(
                config.defensive_sleeve,
                prices,
                date,
                config,
                universes["defensive"],
            )
        elif date in regime_set:
            # El régimen puede cambiar la manga defensiva aunque no toque el ranking ofensivo.
            last_defensive = select_defensive_sleeve(
                config.defensive_sleeve,
                prices,
                date,
                config,
                universes["defensive"],
            )

        rows.append(
            {
                "Date": date,
                "chosen_universe": last_regime,
                "offensive_weight": last_weight,
                "offensive_stocks": list(last_offensive),
                "defensive_stocks": list(last_defensive),
                "selected_stocks": list(last_offensive if last_weight >= 1 else last_defensive),
                "regime_event": date in regime_set,
                "rebalance_event": date in rebalance_set,
                "canary_average": detail["average"],
                "frac_positive": detail["frac_positive"],
                "n_canary": len(universes["canary"]),
                "canary_signal": config.canary_signal,
                "transition_mode": config.transition_mode,
                "defensive_sleeve": config.defensive_sleeve,
            }
        )
    return pd.DataFrame(rows), betas


def _realized_gain_on_rebalance(
    shares: dict[str, float],
    target_weights: dict[str, float],
    prices: pd.DataFrame,
    date: pd.Timestamp,
    capital: float,
    cost_basis: dict[str, float],
) -> tuple[float, dict[str, float]]:
    """Estima ganancia realizada al pasar de la cartera actual a los pesos objetivo."""
    if capital <= 0 or not shares:
        new_basis = {t: capital * w for t, w in target_weights.items()}
        return 0.0, new_basis

    current_value = {}
    for ticker, qty in shares.items():
        px = _price_on(prices, ticker, date)
        current_value[ticker] = 0.0 if np.isnan(px) else qty * px

    realized = 0.0
    new_basis = dict(cost_basis)
    tickers = set(current_value) | set(target_weights)
    for ticker in tickers:
        old_val = current_value.get(ticker, 0.0)
        new_val = capital * target_weights.get(ticker, 0.0)
        basis = cost_basis.get(ticker, old_val)
        if new_val + 1e-12 < old_val and old_val > 0:
            sold_frac = (old_val - new_val) / old_val
            sold_basis = basis * sold_frac
            proceeds = old_val - new_val
            realized += proceeds - sold_basis
            new_basis[ticker] = basis - sold_basis
        elif new_val > old_val:
            new_basis[ticker] = basis + (new_val - old_val)
        if new_val <= 1e-12:
            new_basis.pop(ticker, None)
    return float(realized), new_basis


def run_tactical_backtest(
    decisions: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark: pd.Series,
    config: QBAAConfig,
    weights: pd.DataFrame | None = None,
) -> BacktestResult:
    if decisions.empty and (weights is None or weights.empty):
        raise ValueError("No hay decisiones tácticas para backtestear.")

    px = prices.ffill()
    if "CASH" not in px.columns:
        from qbaa.backtest import serie_cash

        px["CASH"] = serie_cash(px.index, config.cash_rf_annual, config.trading_days)
    if weights is not None and not weights.empty:
        decision_dates = [pd.Timestamp(d) for d in weights.index]
        weight_map = {pd.Timestamp(idx): row for idx, row in weights.iterrows()}
    else:
        decision_dates = []
        weight_map = {}
    decision_map = {pd.Timestamp(r.Date): r for r in decisions.itertuples(index=False)} if not decisions.empty else {}
    start = min(decision_dates or decision_map)
    calendar = px.index[px.index >= start]
    ejecucion = str(getattr(config, "ejecucion", "siguiente_cierre")).strip().lower()
    convention = str(getattr(config, "cost_convention", "two_way")).strip().lower()

    capital = float(config.initial_capital)
    shares: dict[str, float] = {}
    cost_basis: dict[str, float] = {}
    year_realized = 0.0
    equity_rows = []
    weight_rows = []
    turnover_rows = []
    cost_rows = []
    tax_rows = []
    started = False
    current_year = None
    pending = None
    pending_date = None

    def _targets_on(date: pd.Timestamp) -> dict[str, float]:
        if date in weight_map:
            row = weight_map[date]
            return {str(k): float(v) for k, v in row.items() if pd.notna(v) and float(v) > 0}
        row = decision_map[date]
        off_w = float(row.offensive_weight)
        off_weights = _sleeve_weights(list(row.offensive_stocks), px, date, config, offensive=True)
        def_weights = _sleeve_weights(list(row.defensive_stocks), px, date, config, offensive=False)
        targets = blend_weights(off_weights, def_weights, off_w)
        if not targets:
            cash_name = cash_ticker_or_synthetic(px, config)
            targets = {cash_name: 1.0} if cash_name in px.columns else {"CASH": 1.0}
        return targets

    def _execute(date: pd.Timestamp, targets: dict[str, float], decision_date: pd.Timestamp) -> None:
        nonlocal capital, shares, cost_basis, year_realized, started
        if started and shares:
            capital_now = _portfolio_value(shares, px, date)
            drifted = _drifted_weights(shares, px, date, capital_now)
        else:
            capital_now = float(config.initial_capital)
            drifted = {"CASH": 1.0}
        realized, cost_basis = _realized_gain_on_rebalance(
            shares, targets, px, date, capital_now, cost_basis
        )
        year_realized += realized
        shares, capital, turn, cost = apply_rebalance(
            capital_now,
            targets,
            px,
            date,
            config.cost_bps,
            drifted=drifted,
            slippage_bps=config.slippage_bps,
            cost_convention=convention,
        )
        turnover_rows.append((date, turn))
        cost_rows.append((date, cost))
        started = True

    decision_set = set(weight_map) | set(decision_map)

    for date in calendar:
        date = pd.Timestamp(date)
        if current_year is None:
            current_year = date.year

        if date.year != current_year:
            if config.tax_rate > 0 and year_realized > 0:
                tax = config.tax_rate * year_realized
                capital_now = _portfolio_value(shares, px, date) if shares else capital
                if capital_now > 0 and shares:
                    scale = max(capital_now - tax, 0.0) / capital_now
                    shares = {t: q * scale for t, q in shares.items()}
                    cost_basis = {t: b * scale for t, b in cost_basis.items()}
                tax_rows.append((date, tax))
            year_realized = 0.0
            current_year = date.year

        if pending is not None and ejecucion == "siguiente_cierre":
            _execute(date, pending, pending_date or date)
            pending = None
            pending_date = None

        if date in decision_set:
            targets = _targets_on(date)
            weight_rows.append({"Date": date, **targets})
            if ejecucion == "mismo_cierre":
                _execute(date, targets, date)
            else:
                pending = targets
                pending_date = date

        if not started and pending is None:
            continue
        if not started:
            equity_rows.append((date, capital))
            continue
        value = _portfolio_value(shares, px, date) if shares else capital
        equity_rows.append((date, value))

    # Impuesto del último año incompleto, si aplica.
    if started and config.tax_rate > 0 and year_realized > 0 and equity_rows:
        last_date = equity_rows[-1][0]
        tax = config.tax_rate * year_realized
        last_val = equity_rows[-1][1]
        equity_rows[-1] = (last_date, max(last_val - tax, 0.0))
        tax_rows.append((last_date, tax))

    equity = pd.Series({d: v for d, v in equity_rows}, name="QBAA").sort_index()
    bench_px = benchmark.reindex(equity.index).ffill()
    first_bench = bench_px.first_valid_index()
    if first_bench is None:
        raise ValueError("El benchmark no tiene precios en el calendario del backtest.")
    bench_px = bench_px.loc[first_bench:]
    equity = equity.loc[first_bench:]
    benchmark_equity = config.initial_capital * bench_px / float(bench_px.iloc[0])
    benchmark_equity.name = "Benchmark"

    weights_history = pd.DataFrame(weight_rows).set_index("Date") if weight_rows else pd.DataFrame()
    turnover = pd.Series({d: t for d, t in turnover_rows}, name="turnover")
    costs = pd.Series({d: c for d, c in cost_rows}, name="costs")
    taxes = pd.Series({d: t for d, t in tax_rows}, name="taxes")
    metrics = pd.DataFrame(
        {
            "QBAA": summarize(equity, benchmark_equity, config.trading_days),
            "Benchmark": summarize(benchmark_equity, benchmark_equity, config.trading_days),
        }
    )
    defensive_share = float((decisions["offensive_weight"] < 1.0).mean()) if len(decisions) else np.nan
    diagnostics = {
        "n_rebalances": int(len(weight_rows)),
        "total_costs": float(costs.sum()) if len(costs) else 0.0,
        "total_taxes": float(taxes.sum()) if len(taxes) else 0.0,
        "mean_turnover": float(turnover.mean()) if len(turnover) else 0.0,
        "pct_time_defensive": defensive_share,
        "calendar": "trading_days",
        "bfill_used": False,
        "cost_bps": config.cost_bps,
        "slippage_bps": config.slippage_bps,
        "cost_convention": convention,
        "ejecucion": ejecucion,
        "tax_rate": config.tax_rate,
        "regime_freq": config.regime_freq,
        "rebalance_freq": config.rebalance_freq,
        "weekend_rows": int((equity.index.day_of_week >= 5).sum()),
    }
    result = BacktestResult(
        equity=equity,
        benchmark=benchmark_equity,
        weights_history=weights_history,
        decisions=decisions,
        turnover=turnover,
        costs=costs,
        metrics=metrics,
        diagnostics=diagnostics,
    )
    result.diagnostics["taxes"] = taxes
    return result


def split_is_oos(
    equity: pd.Series,
    benchmark: pd.Series,
    in_sample_end: str | None,
    trading_days: int = 252,
) -> pd.DataFrame:
    if not in_sample_end:
        full = summarize(equity, benchmark, trading_days)
        return pd.DataFrame({"Full": full})
    cut = pd.Timestamp(in_sample_end)
    is_eq = equity.loc[:cut]
    oos_eq = equity.loc[cut:]
    is_bm = benchmark.reindex(is_eq.index).ffill()
    oos_bm = benchmark.reindex(oos_eq.index).ffill()
    rows = {
        "IS": summarize(is_eq, is_bm, trading_days) if len(is_eq) > 2 else {},
        "OOS": summarize(oos_eq, oos_bm, trading_days) if len(oos_eq) > 2 else {},
    }
    return pd.DataFrame(rows)


def run_tactical(config: QBAAConfig | None = None, data: MarketData | None = None) -> TacticalRun:
    config = config or QBAAConfig()
    data = data or load_market_data(config)
    prices = panel_para_estrategia(data, config)
    prices = ensure_cash_series(prices, data.cash, config)
    decisions, betas = build_tactical_decisions(data, config, prices)
    estrategia = crear_qbaa(
        PanelEnMemoria(data.fundamentals),
        modo="tactico",
        universo=universo_desde_datos(data, config),
        mercado=config.market_ticker,
        benchmark=config.benchmark_ticker,
        tickers_manga=tuple(config.bond_universe) + tuple(config.sector_universe),
    )
    pesos, _diagnostico = estrategia.generar_pesos(prices, config.strategy_params())
    # El laboratorio táctico consume los mismos pesos que exportaría a FT.
    backtest = run_tactical_backtest(decisions, prices, data.market, config, weights=pesos)
    backtest.weights_history = pesos
    is_oos = split_is_oos(
        backtest.equity, backtest.benchmark, config.in_sample_end, config.trading_days
    )
    return TacticalRun(
        data=data,
        decisions=decisions,
        betas=betas,
        backtest=backtest,
        config=config,
        is_oos=is_oos,
    )


def with_overrides(config: QBAAConfig, **kwargs) -> QBAAConfig:
    return replace(config, **kwargs)

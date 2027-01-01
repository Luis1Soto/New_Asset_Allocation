"""Orquestación causal del pipeline QBAA."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from qbaa.backtest import BacktestResult, run_backtest
from qbaa.config import QBAAConfig
from qbaa.data import MarketData, load_market_data
from qbaa.estrategia import crear_qbaa
from qbaa.momentum import decide_regime, score_universe
from qbaa.piotroski import rank_piotroski, select_top_tickers
from qbaa.proveedor import PanelEnMemoria
from qbaa.tickers import universo_invertible
from qbaa.universe import beta_asof, classify_universes, eligible_on_date, rolling_beta


@dataclass
class StrategyRun:
    data: MarketData
    decisions: pd.DataFrame
    betas: pd.DataFrame
    backtest: BacktestResult
    config: QBAAConfig


def decision_dates(index: pd.DatetimeIndex, config: QBAAConfig) -> list[pd.Timestamp]:
    start = pd.Timestamp(config.start_date) + pd.DateOffset(months=config.warmup_months)
    end = index.max()
    dates = []
    current = start
    while current <= end:
        # Primera sesión hábil en o después de la fecha teórica.
        loc = index[index >= current]
        if len(loc) == 0:
            break
        dates.append(pd.Timestamp(loc[0]))
        current = current + pd.DateOffset(months=config.rebalance_months)
    # únicos y ordenados
    out = []
    for d in dates:
        if not out or d != out[-1]:
            out.append(d)
    return out


def panel_para_estrategia(data: MarketData, config: QBAAConfig) -> pd.DataFrame:
    """Arma el frame fecha x ticker que consume la estrategia, sin leer disco."""
    prices = data.prices.copy()
    if data.market is not None:
        prices[data.market.name or config.market_ticker] = data.market.reindex(prices.index)
    if data.cash is not None:
        prices[data.cash.name or config.cash_proxy] = data.cash.reindex(prices.index)
    if data.aux_prices is not None and not data.aux_prices.empty:
        for col in data.aux_prices.columns:
            if col not in prices.columns:
                prices[col] = data.aux_prices[col].reindex(prices.index)
    return prices


def universo_desde_datos(data: MarketData, config: QBAAConfig) -> list[str]:
    declared = data.diagnostics.get("investable_tickers") or []
    reservados = {
        config.market_ticker,
        config.benchmark_ticker,
        config.cash_proxy,
        "BIL",
        "IEF",
        "TIP",
        *config.bond_universe,
        *config.sector_universe,
    }
    return universo_invertible(declared, reservados)


def build_decisions(data: MarketData, config: QBAAConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = data.prices
    investable = universo_desde_datos(data, config)
    asset_rets = prices[[t for t in investable if t in prices.columns]].pct_change(fill_method=None)
    market_rets = data.market.pct_change(fill_method=None)
    betas = rolling_beta(asset_rets, market_rets, config.beta_window, config.beta_min_obs)

    rows = []
    for date in decision_dates(prices.index, config):
        eligible = eligible_on_date(prices, date, investable, config.beta_min_obs)
        beta_row = beta_asof(betas, date)
        universes = classify_universes(beta_row, eligible, config)
        canary_scores = score_universe(prices, universes["canary"], date, config.canary_momentum)
        regime, detail = decide_regime(canary_scores, config.canary_rule)

        ranking = pd.DataFrame()
        if regime == "Offensive":
            ranking = rank_piotroski(
                data.fundamentals,
                universes["offensive"],
                date,
                top_n=config.offensive_top_n,
                min_criteria=config.min_piotroski_criteria,
                max_report_age_days=config.max_report_age_days,
            )
            selected = select_top_tickers(ranking, config.offensive_top_n)
        else:
            selected = list(universes["defensive"])
            if config.include_cash_in_defensive and data.cash is not None:
                selected = selected + [config.cash_ticker]

        rows.append(
            {
                "Date": date,
                "chosen_universe": regime,
                "selected_stocks": selected,
                "n_offensive": len(universes["offensive"]),
                "n_defensive": len(universes["defensive"]),
                "n_canary": len(universes["canary"]),
                "canary_average": detail["average"],
                "canary_negative": detail["n_negative"],
                "canary_rule": config.canary_rule,
                "canary_momentum": config.canary_momentum,
                "offensive_universe": universes["offensive"],
                "defensive_universe": universes["defensive"],
                "canary_universe": universes["canary"],
                "piotroski_table": ranking,
            }
        )
    return pd.DataFrame(rows), betas


def run_qbaa(config: QBAAConfig | None = None, data: MarketData | None = None) -> StrategyRun:
    config = config or QBAAConfig()
    data = data or load_market_data(config)
    decisions, betas = build_decisions(data, config)
    panel = panel_para_estrategia(data, config)
    estrategia = crear_qbaa(
        PanelEnMemoria(data.fundamentals),
        modo="base",
        universo=universo_desde_datos(data, config),
        mercado=config.market_ticker,
        benchmark=config.benchmark_ticker,
        tickers_manga=tuple(config.bond_universe) + tuple(config.sector_universe),
    )
    pesos, _diagnostico = estrategia.generar_pesos(panel, config.strategy_params())
    bt_prices = data.prices.copy()
    if config.include_cash_in_defensive and data.cash is not None:
        bt_prices[config.cash_ticker] = data.cash.reindex(bt_prices.index)
    # El backtest consume los pesos de la estrategia: una sola fuente de verdad.
    backtest = run_backtest(
        decisions=decisions,
        prices=bt_prices,
        benchmark=data.market,
        config=config,
        cash=data.cash,
        weights=pesos,
    )
    backtest.weights_history = pesos
    return StrategyRun(
        data=data,
        decisions=decisions,
        betas=betas,
        backtest=backtest,
        config=config,
    )

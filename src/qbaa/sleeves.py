"""Mangas defensivas enchufables del laboratorio táctico."""

from __future__ import annotations

import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.momentum import score_universe


def _available(prices: pd.DataFrame, tickers: list[str] | tuple[str, ...], date: pd.Timestamp) -> list[str]:
    live = []
    for ticker in tickers:
        if ticker not in prices.columns:
            continue
        series = prices[ticker].loc[:date].dropna()
        if not series.empty:
            live.append(ticker)
    return live


def cash_ticker_or_synthetic(prices: pd.DataFrame, config: QBAAConfig) -> str:
    if config.cash_proxy in prices.columns:
        return config.cash_proxy
    if "BIL" in prices.columns:
        return "BIL"
    if config.cash_ticker in prices.columns:
        return config.cash_ticker
    return config.cash_ticker


def _fallback_defensivo(prices: pd.DataFrame, date: pd.Timestamp, config: QBAAConfig) -> list[str]:
    """Fallback cuando no hay candidatos. El default conserva BIL si existe."""
    modo = str(getattr(config, "fallback_defensivo", "legacy")).strip().lower()
    if bool(getattr(config, "cash_explicito", False)) or modo == "cash":
        return [getattr(config, "cash_ticker", "CASH")]
    return select_cash_sleeve(prices, date, config)


def select_cash_sleeve(prices: pd.DataFrame, date: pd.Timestamp, config: QBAAConfig) -> list[str]:
    if bool(getattr(config, "cash_explicito", False)):
        return [getattr(config, "cash_ticker", "CASH")]
    ticker = cash_ticker_or_synthetic(prices, config)
    if ticker in prices.columns and not prices[ticker].loc[:date].dropna().empty:
        return [ticker]
    return [config.cash_ticker]


def _rank_top_n(
    prices: pd.DataFrame,
    candidates: list[str],
    date: pd.Timestamp,
    config: QBAAConfig,
    require_positive: bool,
) -> list[str]:
    if not candidates:
        return _fallback_defensivo(prices, date, config)
    scores = score_universe(prices, candidates, date, config.canary_signal).dropna()
    if scores.empty:
        return _fallback_defensivo(prices, date, config)
    ranked = scores.sort_values(ascending=False)
    picked = []
    for ticker, value in ranked.items():
        if require_positive and float(value) <= 0:
            continue
        picked.append(str(ticker))
        if len(picked) >= config.sleeve_top_n:
            break
    if not picked:
        return _fallback_defensivo(prices, date, config)
    return picked


def select_tactical_bonds(prices: pd.DataFrame, date: pd.Timestamp, config: QBAAConfig) -> list[str]:
    live = _available(prices, config.bond_universe, date)
    return _rank_top_n(
        prices,
        live,
        date,
        config,
        require_positive=config.require_positive_abs_momentum,
    )


def select_sector_rotation(prices: pd.DataFrame, date: pd.Timestamp, config: QBAAConfig) -> list[str]:
    live = _available(prices, config.sector_universe, date)
    return _rank_top_n(
        prices,
        live,
        date,
        config,
        require_positive=config.require_positive_abs_momentum,
    )


def select_low_beta_equities(defensive_universe: list[str]) -> list[str]:
    return list(defensive_universe)


def select_defensive_sleeve(
    mode: str,
    prices: pd.DataFrame,
    date: pd.Timestamp,
    config: QBAAConfig,
    low_beta_universe: list[str],
) -> list[str]:
    key = str(mode).strip().lower()
    if key == "cash":
        return select_cash_sleeve(prices, date, config)
    if key == "cash_etf":
        live = _available(prices, getattr(config, "cash_etf_universe", ("BIL", "SHY")), date)
        return _rank_top_n(
            prices,
            live,
            date,
            config,
            require_positive=config.require_positive_abs_momentum,
        )
    if key == "tactical_bonds":
        return select_tactical_bonds(prices, date, config)
    if key == "low_beta_equities":
        selected = select_low_beta_equities(low_beta_universe)
        return selected or _fallback_defensivo(prices, date, config)
    if key == "sector_rotation":
        return select_sector_rotation(prices, date, config)
    raise ValueError(f"Manga defensiva desconocida: {mode}")

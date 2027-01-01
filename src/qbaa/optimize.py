"""Optimización de pesos con Sortino y semivarianza de cartera reales."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from qbaa.config import QBAAConfig


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
    return returns.to_numpy(dtype=float) @ weights


def downside_deviation(port_rets: np.ndarray, mar: float = 0.0) -> float:
    """Desvío a la baja de la serie de cartera respecto de MAR.

    DD = sqrt(mean(min(r_p - MAR, 0)^2))
    Usa la serie conjunta, así que incorpora covarianzas de forma implícita.
    """
    downside = np.minimum(port_rets - mar, 0.0)
    return float(np.sqrt(np.mean(np.square(downside))))


def portfolio_sortino(returns: pd.DataFrame, weights: np.ndarray, mar: float = 0.0) -> float:
    port = portfolio_returns(returns, weights)
    dd = downside_deviation(port, mar=mar)
    excess = float(np.mean(port) - mar)
    if dd == 0.0:
        return np.inf if excess > 0 else 0.0
    return excess / dd


def portfolio_semivariance(returns: pd.DataFrame, weights: np.ndarray, mar: float = 0.0) -> float:
    port = portfolio_returns(returns, weights)
    downside = np.minimum(port - mar, 0.0)
    return float(np.mean(np.square(downside)))


def _bounds_for_n(n: int, config: QBAAConfig) -> tuple[tuple[float, float], ...]:
    min_w = min(config.min_weight, 1.0 / n)
    max_w = max(config.max_weight, min_w)
    return tuple((min_w, max_w) for _ in range(n))


def _optimize(
    returns: pd.DataFrame,
    objective,
    config: QBAAConfig,
) -> dict[str, float]:
    tickers = list(returns.columns)
    n = len(tickers)
    if n == 0:
        return {}
    if n == 1:
        return {tickers[0]: 1.0}

    x0 = np.full(n, 1.0 / n)
    bounds = _bounds_for_n(n, config)
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 400, "ftol": 1e-12},
    )
    weights = result.x if result.success else x0
    weights = np.clip(weights, 0.0, None)
    total = weights.sum()
    if total <= 0:
        weights = x0
    else:
        weights = weights / total
    return {ticker: float(weights[i]) for i, ticker in enumerate(tickers)}


def estimation_returns(
    prices: pd.DataFrame,
    tickers: list[str],
    end_date: pd.Timestamp,
    window: int,
) -> pd.DataFrame:
    """Retornos diarios de la ventana de estimación, solo hasta ``end_date``."""
    cols = [t for t in tickers if t in prices.columns]
    hist = prices.loc[:end_date, cols].ffill()
    rets = hist.pct_change(fill_method=None).dropna(how="any")
    if len(rets) > window:
        rets = rets.iloc[-window:]
    return rets


def sortino_weights(
    prices: pd.DataFrame,
    tickers: list[str],
    end_date: pd.Timestamp,
    config: QBAAConfig,
) -> dict[str, float]:
    rets = estimation_returns(prices, tickers, end_date, config.estimation_window)
    if rets.empty or rets.shape[1] == 0:
        return {}

    def objective(w: np.ndarray) -> float:
        return -portfolio_sortino(rets, w, mar=config.mar_daily)

    return _optimize(rets, objective, config)


def semivariance_weights(
    prices: pd.DataFrame,
    tickers: list[str],
    end_date: pd.Timestamp,
    config: QBAAConfig,
) -> dict[str, float]:
    rets = estimation_returns(prices, tickers, end_date, config.estimation_window)
    if rets.empty or rets.shape[1] == 0:
        return {}

    def objective(w: np.ndarray) -> float:
        return portfolio_semivariance(rets, w, mar=config.mar_daily)

    return _optimize(rets, objective, config)

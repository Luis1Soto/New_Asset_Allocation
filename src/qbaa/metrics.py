"""Métricas de desempeño sobre series de días hábiles."""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_returns(values: pd.Series) -> pd.Series:
    return values.pct_change(fill_method=None).dropna()


def cagr(values: pd.Series, trading_days: int = 252) -> float:
    values = values.dropna()
    if len(values) < 2 or values.iloc[0] <= 0:
        return np.nan
    years = (len(values) - 1) / trading_days
    if years <= 0:
        return np.nan
    return float((values.iloc[-1] / values.iloc[0]) ** (1.0 / years) - 1.0)


def volatility(values: pd.Series, trading_days: int = 252) -> float:
    rets = to_returns(values)
    if rets.empty:
        return np.nan
    return float(rets.std(ddof=1) * np.sqrt(trading_days))


def sharpe(values: pd.Series, trading_days: int = 252, rf: float = 0.0) -> float:
    rets = to_returns(values)
    if rets.empty or rets.std(ddof=1) == 0:
        return np.nan
    excess = rets - rf / trading_days
    return float(excess.mean() / rets.std(ddof=1) * np.sqrt(trading_days))


def sortino(values: pd.Series, trading_days: int = 252, mar: float = 0.0) -> float:
    rets = to_returns(values)
    if rets.empty:
        return np.nan
    downside = np.minimum(rets - mar / trading_days, 0.0)
    dd = np.sqrt(np.mean(np.square(downside)))
    if dd == 0:
        return np.nan
    return float((rets.mean() - mar / trading_days) / dd * np.sqrt(trading_days))


def max_drawdown(values: pd.Series) -> float:
    values = values.dropna()
    if values.empty:
        return np.nan
    peak = values.cummax()
    dd = values / peak - 1.0
    return float(dd.min())


def var_historic(values: pd.Series, alpha: float = 0.05) -> float:
    rets = to_returns(values)
    if rets.empty:
        return np.nan
    return float(rets.quantile(alpha))


def beta_alpha(
    strategy: pd.Series,
    benchmark: pd.Series,
    trading_days: int = 252,
) -> tuple[float, float]:
    aligned = pd.concat(
        [to_returns(strategy).rename("s"), to_returns(benchmark).rename("b")],
        axis=1,
    ).dropna()
    if len(aligned) < 3 or aligned["b"].var() == 0:
        return np.nan, np.nan
    cov = aligned.cov()
    beta = float(cov.loc["s", "b"] / cov.loc["b", "b"])
    alpha = float((aligned["s"].mean() - beta * aligned["b"].mean()) * trading_days)
    return beta, alpha


def summarize(values: pd.Series, benchmark: pd.Series | None = None, trading_days: int = 252) -> dict:
    out = {
        "CAGR": cagr(values, trading_days),
        "Volatility": volatility(values, trading_days),
        "Sharpe": sharpe(values, trading_days),
        "Sortino": sortino(values, trading_days),
        "MaxDrawdown": max_drawdown(values),
        "VaR_5": var_historic(values),
    }
    if benchmark is not None:
        b, a = beta_alpha(values, benchmark, trading_days)
        out["Beta"] = b
        out["Alpha"] = a
    return out

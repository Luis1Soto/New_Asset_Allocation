"""Medidas de momentum mensuales, causales y comparables."""

from __future__ import annotations

import numpy as np
import pandas as pd


def month_end_prices(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Último precio hábil de cada mes. No rellena meses futuros."""
    return prices.resample("ME").last()


def monthly_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    me = month_end_prices(prices)
    return me.pct_change(fill_method=None)


def ret12_momentum(prices: pd.Series, asof: pd.Timestamp, window: int = 12) -> float:
    """Media de los últimos ``window`` retornos mensuales, regla del código QBAA."""
    rets = monthly_returns(prices.loc[:asof]).dropna()
    if len(rets) < window:
        return np.nan
    return float(rets.iloc[-window:].mean())


def sma12_momentum(prices: pd.Series, asof: pd.Timestamp, window: int = 12) -> float:
    """SMA(12) de Keller: precio actual / media de 13 cierres mensuales - 1."""
    me = month_end_prices(prices.loc[:asof]).dropna()
    if len(me) < window + 1:
        return np.nan
    last = me.iloc[-(window + 1) :]
    return float(last.iloc[-1] / last.mean() - 1.0)


def momentum_13612w(prices: pd.Series, asof: pd.Timestamp) -> float:
    """13612W de Keller: 12*r1 + 4*r3 + 2*r6 + 1*r12, con r_k = p0/p_k - 1."""
    me = month_end_prices(prices.loc[:asof]).dropna()
    if len(me) < 13:
        return np.nan
    p0 = float(me.iloc[-1])
    def ret(months: int) -> float:
        return p0 / float(me.iloc[-1 - months]) - 1.0
    return 12.0 * ret(1) + 4.0 * ret(3) + 2.0 * ret(6) + 1.0 * ret(12)


MOMENTUM_FUNCS = {
    "ret12": ret12_momentum,
    "sma12": sma12_momentum,
    "13612w": momentum_13612w,
}


def score_universe(
    prices: pd.DataFrame,
    tickers: list[str],
    asof: pd.Timestamp,
    method: str,
) -> pd.Series:
    if method not in MOMENTUM_FUNCS:
        raise ValueError(f"Método de momentum desconocido: {method}")
    func = MOMENTUM_FUNCS[method]
    scores = {}
    for ticker in tickers:
        if ticker not in prices.columns:
            continue
        scores[ticker] = func(prices[ticker], asof)
    return pd.Series(scores, dtype=float)


def decide_regime(
    scores: pd.Series,
    rule: str = "average",
) -> tuple[str, dict]:
    """Decide ofensivo vs defensivo a partir del momentum canario."""
    clean = scores.dropna()
    detail = {
        "n_canary": int(len(scores)),
        "n_scored": int(len(clean)),
        "n_negative": int((clean < 0).sum()) if len(clean) else 0,
        "average": float(clean.mean()) if len(clean) else np.nan,
        "rule": rule,
    }
    if clean.empty:
        return "Defensive", detail
    if rule == "average":
        regime = "Offensive" if detail["average"] > 0 else "Defensive"
    elif rule == "breadth_b1":
        regime = "Offensive" if detail["n_negative"] == 0 else "Defensive"
    else:
        raise ValueError(f"Regla canario desconocida: {rule}")
    detail["regime"] = regime
    return regime, detail

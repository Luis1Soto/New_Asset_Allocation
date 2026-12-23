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


def momentum_13612u(prices: pd.Series, asof: pd.Timestamp) -> float:
    """13612U de Keller HAA: media simple de retornos a 1, 3, 6 y 12 meses."""
    me = month_end_prices(prices.loc[:asof]).dropna()
    if len(me) < 13:
        return np.nan
    p0 = float(me.iloc[-1])
    def ret(months: int) -> float:
        return p0 / float(me.iloc[-1 - months]) - 1.0
    return float(np.mean([ret(1), ret(3), ret(6), ret(12)]))


MOMENTUM_FUNCS = {
    "ret12": ret12_momentum,
    "sma12": sma12_momentum,
    "13612w": momentum_13612w,
    "13612u": momentum_13612u,
}


def normalize_signal(method: str) -> str:
    key = str(method).strip().lower()
    aliases = {
        "13612w": "13612w",
        "13612u": "13612u",
        "sma12": "sma12",
        "ret12": "ret12",
    }
    if key not in aliases:
        raise ValueError(f"Método de momentum desconocido: {method}")
    return aliases[key]


def month_end_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """Cierres de mes de todo el panel. Se calcula una vez y se reutiliza."""
    return prices.resample("ME").last()


def _score_from_month_end(me: pd.Series, method: str) -> float:
    me = me.dropna()
    if method == "ret12":
        rets = me.pct_change(fill_method=None).dropna()
        if len(rets) < 12:
            return np.nan
        return float(rets.iloc[-12:].mean())
    if method == "sma12":
        if len(me) < 13:
            return np.nan
        last = me.iloc[-13:]
        return float(last.iloc[-1] / last.mean() - 1.0)
    if len(me) < 13:
        return np.nan
    p0 = float(me.iloc[-1])
    r1 = p0 / float(me.iloc[-2]) - 1.0
    r3 = p0 / float(me.iloc[-4]) - 1.0
    r6 = p0 / float(me.iloc[-7]) - 1.0
    r12 = p0 / float(me.iloc[-13]) - 1.0
    if method == "13612w":
        return 12.0 * r1 + 4.0 * r3 + 2.0 * r6 + r12
    if method == "13612u":
        return float(np.mean([r1, r3, r6, r12]))
    raise ValueError(f"Método de momentum desconocido: {method}")


def _history_with_partial_month(
    prices: pd.DataFrame,
    month_ends: pd.DataFrame,
    cols: list[str],
    asof: pd.Timestamp,
) -> pd.DataFrame:
    """Meses cerrados anteriores + el último precio conocido en ``asof``.

    Equivale a ``prices.loc[:asof].resample('ME').last()``: el mes en curso
    entra con la última sesión disponible, sin usar precios posteriores.
    """
    cols = [c for c in cols if c in month_ends.columns and c in prices.columns]
    month_label = pd.Timestamp(asof) + pd.offsets.MonthEnd(0)
    prior = month_ends.loc[month_ends.index < month_label, cols]
    last = prices.loc[:asof, cols].ffill().iloc[-1]
    hist = pd.concat([prior, last.to_frame().T.set_axis([month_label])])
    return hist


def score_universe(
    prices: pd.DataFrame,
    tickers: list[str],
    asof: pd.Timestamp,
    method: str,
    month_ends: pd.DataFrame | None = None,
) -> pd.Series:
    method = normalize_signal(method)
    cols = [t for t in tickers if t in prices.columns]
    if not cols:
        return pd.Series(dtype=float)
    if month_ends is None:
        month_ends = month_end_panel(prices[cols])
    hist = _history_with_partial_month(prices, month_ends, cols, pd.Timestamp(asof))
    scores = {ticker: _score_from_month_end(hist[ticker], method) for ticker in hist.columns}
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
    detail["offensive_weight"] = 1.0 if regime == "Offensive" else 0.0
    return regime, detail


def decide_exposure(
    scores: pd.Series,
    transition_mode: str = "binary",
    rule: str = "average",
) -> tuple[str, float, dict]:
    """Devuelve régimen, peso ofensivo y detalle de amplitud.

    ``binary``: 100% ofensivo o 100% defensivo.
    ``stepped``: 100% / 50% / 0% según la fracción de canarios positivos.
    """
    regime, detail = decide_regime(scores, rule=rule)
    clean = scores.dropna()
    n = int(len(clean))
    n_positive = int((clean > 0).sum()) if n else 0
    frac_positive = float(n_positive / n) if n else 0.0
    detail["n_positive"] = n_positive
    detail["frac_positive"] = frac_positive
    mode = str(transition_mode).strip().lower()
    if mode == "binary":
        weight = 1.0 if regime == "Offensive" else 0.0
    elif mode == "stepped":
        if n == 0 or frac_positive <= 0.0:
            weight = 0.0
        elif frac_positive >= 1.0:
            weight = 1.0
        elif frac_positive >= 0.5:
            weight = 0.5
        else:
            weight = 0.0
        regime = "Offensive" if weight >= 1.0 else ("Mixed" if weight > 0 else "Defensive")
    else:
        raise ValueError(f"transition_mode desconocido: {transition_mode}")
    detail["transition_mode"] = mode
    detail["offensive_weight"] = weight
    detail["regime"] = regime
    return regime, weight, detail

"""Clasificación causal de universos ofensivo, defensivo y canario."""

from __future__ import annotations

import pandas as pd

from qbaa.config import QBAAConfig


def rolling_beta(
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
    window: int,
    min_obs: int,
) -> pd.DataFrame:
    """Beta rolling estrictamente causal: cada fecha usa solo la ventana pasada."""
    aligned_market = market_returns.reindex(asset_returns.index)
    betas = pd.DataFrame(index=asset_returns.index, columns=asset_returns.columns, dtype=float)
    market_var = aligned_market.rolling(window=window, min_periods=min_obs).var()
    for col in asset_returns.columns:
        cov = asset_returns[col].rolling(window=window, min_periods=min_obs).cov(aligned_market)
        betas[col] = cov / market_var
    return betas


def beta_asof(betas: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    """Última beta disponible en o antes de ``date``. Sin mirar el futuro."""
    hist = betas.loc[:date]
    if hist.empty:
        return pd.Series(dtype=float)
    return hist.iloc[-1]


def classify_universes(
    beta_row: pd.Series,
    eligible: list[str],
    config: QBAAConfig,
) -> dict[str, list[str]]:
    """Clasifica con umbrales fijos y desempate alfabético determinista.

    - Defensivo: beta <= 0.60
    - Ofensivo: beta > 0.60
    - Canario: beta >= 0.90
    Un nombre canario también puede ser ofensivo; el canario solo se usa
    como termómetro, no como cartera.
    """
    defensive, offensive, canary = [], [], []
    for ticker in sorted(eligible):
        beta = beta_row.get(ticker, pd.NA)
        if pd.isna(beta):
            continue
        beta = float(beta)
        if beta <= config.defensive_beta_max:
            defensive.append(ticker)
        else:
            offensive.append(ticker)
        if beta >= config.canary_beta_min:
            canary.append(ticker)
    return {
        "defensive": defensive,
        "offensive": offensive,
        "canary": canary,
    }


def eligible_on_date(
    prices: pd.DataFrame,
    date: pd.Timestamp,
    investable: list[str],
    min_history: int,
) -> list[str]:
    """Nombres con precio conocido en ``date`` y suficiente historia previa."""
    cols = [t for t in investable if t in prices.columns]
    hist = prices.loc[:date, cols]
    if hist.empty:
        return []
    counts = hist.notna().sum()
    # Última fecha con precio: ffill del índice, sin mirar el futuro.
    idx_frame = pd.DataFrame(
        {ticker: hist.index.where(hist[ticker].notna()) for ticker in cols},
        index=hist.index,
    ).ffill()
    last_valid = idx_frame.iloc[-1]
    eligible = []
    for ticker in cols:
        if int(counts.get(ticker, 0)) < min_history:
            continue
        last = last_valid.get(ticker)
        if last is None or pd.isna(last):
            continue
        last = pd.Timestamp(last)
        if last < date and (date - last).days > 7:
            continue
        eligible.append(ticker)
    return eligible

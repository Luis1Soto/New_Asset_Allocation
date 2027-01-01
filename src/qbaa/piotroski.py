"""Piotroski F-Score point-in-time con comparaciones intertemporales reales."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qbaa.data import FundamentalPanel

# Criterios clásicos de Piotroski (2000), adaptados a ratios FactSet LTM.
# Cada criterio vale 1 punto. No se añade P/E < 15 ni media armónica.
CRITERIA = (
    "roa_positive",
    "cfo_positive",
    "delta_roa_positive",
    "accrual_quality",
    "delta_leverage_negative",
    "delta_current_ratio_positive",
    "no_equity_issuance",
    "delta_gross_margin_positive",
    "delta_asset_turnover_positive",
)


@dataclass
class PiotroskiResult:
    ticker: str
    score: int
    n_available: int
    criteria: dict[str, float | None]
    period_end: pd.Timestamp | None
    available_date: pd.Timestamp | None
    prior_period_end: pd.Timestamp | None
    roa: float | None


def _ratio_series(panel: FundamentalPanel, ticker: str, ratio: str) -> pd.DataFrame:
    long = panel.long
    mask = (long["ticker"] == ticker) & (long["ratio"] == ratio)
    out = long.loc[mask, ["period_end", "available_date", "value"]].dropna(subset=["period_end"])
    return out.sort_values("period_end")


def latest_two_reports(
    panel: FundamentalPanel,
    ticker: str,
    decision_date: pd.Timestamp,
    max_report_age_days: int | None = 450,
) -> tuple[pd.Series | None, pd.Series | None, pd.Timestamp | None, pd.Timestamp | None]:
    """Últimos dos periodos cuya fecha de disponibilidad es <= decision_date.

    Si ``max_report_age_days`` no es ``None``, se descarta el ticker cuando el
    ``period_end`` más reciente ya disponible es más viejo que ese tope.
    Un reporte rancio no debe seguir puntuando años después.
    """
    long = panel.long
    avail = long[(long["ticker"] == ticker) & (long["available_date"] <= decision_date)]
    if avail.empty:
        return None, None, None, None
    periods = sorted(pd.Timestamp(p) for p in avail["period_end"].unique())
    current_end = pd.Timestamp(periods[-1])
    if max_report_age_days is not None:
        age = (pd.Timestamp(decision_date) - current_end).days
        if age > int(max_report_age_days):
            return None, None, None, None
    comparison = getattr(panel, "comparison", "previous")
    prior_end = _periodo_previo(periods, current_end, comparison)

    def snapshot(period_end: pd.Timestamp) -> pd.Series:
        rows = avail[avail["period_end"] == period_end].sort_values("available_date")
        # Restatements: entre filas ya publicadas, gana la available_date más reciente.
        rows = rows.drop_duplicates(subset=["ratio"], keep="last")
        series = rows.set_index("ratio")["value"]
        series.name = period_end
        return series

    current = snapshot(current_end)
    prior = snapshot(prior_end) if prior_end is not None else None
    current_rows = avail[avail["period_end"] == current_end]
    available_date = pd.Timestamp(current_rows["available_date"].max())
    return current, prior, current_end, available_date


def _periodo_previo(
    periods: list[pd.Timestamp],
    current_end: pd.Timestamp,
    comparison: str,
) -> pd.Timestamp | None:
    anteriores = [p for p in periods if p < current_end]
    if not anteriores:
        return None
    if str(comparison).strip().lower() != "yoy":
        return anteriores[-1]
    objetivo = current_end - pd.DateOffset(years=1)
    candidatos = [p for p in anteriores if abs((p - objetivo).days) <= 45]
    if not candidatos:
        return None
    return min(candidatos, key=lambda p: abs((p - objetivo).days))


def _get(snapshot: pd.Series | None, *names: str) -> float | None:
    if snapshot is None:
        return None
    for name in names:
        if name in snapshot.index and pd.notna(snapshot[name]):
            return float(snapshot[name])
    return None


def score_snapshot(current: pd.Series, prior: pd.Series | None) -> tuple[int, dict[str, float | None], int]:
    """Evalúa los 9 criterios. Un criterio sin dato no suma y no se imputa."""
    roa = _get(current, "Return on Assets", "Return on Common Equity")
    cfo = _get(current, "Cash Flow per Share")
    eps = _get(current, "EPS (diluted)", "EPS (basic)")
    leverage = _get(current, "LT Debt/Total Assets", "Total Debt/Total Assets (%)")
    current_ratio = _get(current, "Current Ratio (x)")
    shares = _get(current, "Total Shares Outstanding  (M)")
    gross = _get(current, "Gross Margin")
    turnover = _get(current, "Asset Turnover (x)", "Asset Turnover")

    prior_roa = _get(prior, "Return on Assets", "Return on Common Equity")
    prior_leverage = _get(prior, "LT Debt/Total Assets", "Total Debt/Total Assets (%)")
    prior_cr = _get(prior, "Current Ratio (x)")
    prior_shares = _get(prior, "Total Shares Outstanding  (M)")
    prior_gross = _get(prior, "Gross Margin")
    prior_turnover = _get(prior, "Asset Turnover (x)", "Asset Turnover")

    flags: dict[str, float | None] = {k: None for k in CRITERIA}
    if roa is not None:
        flags["roa_positive"] = 1.0 if roa > 0 else 0.0
    if cfo is not None:
        flags["cfo_positive"] = 1.0 if cfo > 0 else 0.0
    if roa is not None and prior_roa is not None:
        flags["delta_roa_positive"] = 1.0 if roa > prior_roa else 0.0
    if cfo is not None and eps is not None:
        flags["accrual_quality"] = 1.0 if cfo > eps else 0.0
    if leverage is not None and prior_leverage is not None:
        flags["delta_leverage_negative"] = 1.0 if leverage < prior_leverage else 0.0
    if current_ratio is not None and prior_cr is not None:
        flags["delta_current_ratio_positive"] = 1.0 if current_ratio > prior_cr else 0.0
    if shares is not None and prior_shares is not None:
        flags["no_equity_issuance"] = 1.0 if shares <= prior_shares else 0.0
    if gross is not None and prior_gross is not None:
        flags["delta_gross_margin_positive"] = 1.0 if gross > prior_gross else 0.0
    if turnover is not None and prior_turnover is not None:
        flags["delta_asset_turnover_positive"] = 1.0 if turnover > prior_turnover else 0.0

    available = [v for v in flags.values() if v is not None]
    score = int(sum(available))
    return score, flags, len(available)


def score_ticker(
    panel: FundamentalPanel,
    ticker: str,
    decision_date: pd.Timestamp,
    min_criteria: int = 6,
    max_report_age_days: int | None = 450,
) -> PiotroskiResult | None:
    current, prior, period_end, available_date = latest_two_reports(
        panel, ticker, decision_date, max_report_age_days=max_report_age_days
    )
    if current is None or prior is None:
        return None
    score, flags, n_available = score_snapshot(current, prior)
    if n_available < min_criteria:
        return None
    roa = _get(current, "Return on Assets", "Return on Common Equity")
    return PiotroskiResult(
        ticker=ticker,
        score=score,
        n_available=n_available,
        criteria=flags,
        period_end=period_end,
        available_date=available_date,
        prior_period_end=pd.Timestamp(prior.name) if prior is not None else None,
        roa=roa,
    )


def rank_piotroski(
    panel: FundamentalPanel,
    tickers: list[str],
    decision_date: pd.Timestamp,
    top_n: int,
    min_criteria: int = 6,
    max_report_age_days: int | None = 450,
) -> pd.DataFrame:
    """Orden determinista: F-Score desc, ROA desc, ticker asc."""
    rows = []
    for ticker in tickers:
        result = score_ticker(
            panel,
            ticker,
            decision_date,
            min_criteria=min_criteria,
            max_report_age_days=max_report_age_days,
        )
        if result is None:
            continue
        rows.append(
            {
                "ticker": result.ticker,
                "f_score": result.score,
                "n_available": result.n_available,
                "roa": result.roa if result.roa is not None else -np.inf,
                "period_end": result.period_end,
                "available_date": result.available_date,
                "prior_period_end": result.prior_period_end,
                **{f"c_{k}": v for k, v in result.criteria.items()},
            }
        )
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    table = table.sort_values(
        ["f_score", "roa", "ticker"], ascending=[False, False, True]
    ).reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    table["selected"] = table["rank"] <= top_n
    return table


def select_top_tickers(ranked: pd.DataFrame, top_n: int) -> list[str]:
    if ranked.empty:
        return []
    return ranked.loc[ranked["selected"], "ticker"].head(top_n).tolist()

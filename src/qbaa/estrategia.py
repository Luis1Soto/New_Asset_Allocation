"""Estrategia QBAA pura: ``pesos = estrategia(precios, params)``.

El laboratorio FT (u otro backtester) es el único juez. Este módulo no lee
disco, no muta los precios ni el panel fundamental, y no mezcla diagnósticos
dentro del frame de pesos.

Contrato de salida
------------------
- índice: solo fechas de decisión (unión de calendarios de régimen y
  rebalanceo), ordenadas, únicas y presentes en el índice de precios;
- columnas: tickers más la columna reservada ``CASH`` cuando hace falta;
- cada fila es una cartera completa: pesos >= 0 y suma 1 (tolerancia);
- se admite 100% ``CASH`` o un solo activo.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.data import FundamentalPanel
from qbaa.momentum import decide_exposure, decide_regime, month_end_panel, score_universe
from qbaa.optimize import semivariance_weights, sortino_weights
from qbaa.piotroski import rank_piotroski, select_top_tickers
from qbaa.proveedor import PanelEnMemoria, ProveedorFundamentales
from qbaa.schedule import schedule_dates, union_event_dates
from qbaa.sleeves import select_defensive_sleeve
from qbaa.tickers import (
    TICKERS_RESERVADOS,
    normalizar_ticker,
    universo_invertible,
)
from qbaa.universe import beta_asof, classify_universes, eligible_on_date, rolling_beta

PESO_TOL = 1e-8
CASH = "CASH"


def _params_por_defecto(modo: str) -> dict[str, Any]:
    cfg = QBAAConfig()
    params = cfg.strategy_params()
    if modo == "base":
        # El motor semestral original usa rebalance_months y canary_momentum.
        params["regime_freq"] = f"{cfg.rebalance_months}M" if cfg.rebalance_months in {1, 2, 3, 6} else "6M"
        params["rebalance_freq"] = params["regime_freq"]
        params["canary_signal"] = cfg.canary_momentum
        params["transition_mode"] = "binary"
        params["defensive_sleeve"] = "low_beta_equities"
    return params


def _resolver_params(modo: str, params: dict | None, cierre: dict | None = None) -> dict[str, Any]:
    out = _params_por_defecto(modo)
    if cierre:
        out.update({k: v for k, v in cierre.items() if v is not None})
    if params:
        out.update(params)
    return out


def _ns_desde_params(params: dict[str, Any], extras: dict[str, Any] | None = None) -> SimpleNamespace:
    data = dict(params)
    if extras:
        data.update(extras)
    # Campos que sleeves/optimize leen y que no son hiperparámetros de Optuna.
    data.setdefault("cash_ticker", CASH)
    data.setdefault("cash_proxy", "BIL")
    data.setdefault("bond_universe", ("IEF", "TIP", "BIL"))
    data.setdefault(
        "sector_universe",
        ("GLD", "DBC", "XLE", "UUP", "XLP", "XLU", "XLV", "SHY"),
    )
    data.setdefault("market_ticker", "SPY")
    data.setdefault("benchmark_ticker", "SPY")
    data.setdefault("cash_explicito", False)
    data.setdefault("fallback_defensivo", "legacy")
    data.setdefault("cash_etf_universe", ("BIL", "SHY"))
    data.setdefault("require_positive_abs_momentum", True)
    data.setdefault("sleeve_top_n", 3)
    data.setdefault("canary_signal", "ret12")
    return SimpleNamespace(**data)


def _copiar_precios(precios: pd.DataFrame) -> pd.DataFrame:
    """Copia y normaliza columnas. No modifica el frame de entrada."""
    if not isinstance(precios, pd.DataFrame):
        raise TypeError("precios debe ser un DataFrame fecha x ticker")
    out = precios.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).tz_localize(None)
    out = out.sort_index()
    out = out.loc[~out.index.duplicated(keep="last")]
    renamed = {}
    for col in out.columns:
        canon = normalizar_ticker(col)
        if canon in renamed:
            # Si llegan BRK.B y BRK-B, se conserva la primera serie no vacía
            # y se completa solo con valores de la misma copia, nunca del input.
            renamed[canon] = renamed[canon].combine_first(out[col])
        else:
            renamed[canon] = out[col]
    out = pd.DataFrame(renamed, index=out.index)
    return out


def _serie_mercado(precios: pd.DataFrame, mercado: str) -> pd.Series:
    mercado = normalizar_ticker(mercado)
    if mercado in precios.columns:
        return precios[mercado].rename(mercado)
    # Proxy causal documentado: igual ponderación de columnas con precio.
    rets = precios.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    return (1.0 + rets).cumprod().rename("EW_UNIVERSE")


def _precio_en(precios: pd.DataFrame, ticker: str, date: pd.Timestamp) -> float:
    if ticker not in precios.columns:
        return np.nan
    series = precios[ticker].loc[:date].dropna()
    if series.empty:
        return np.nan
    return float(series.iloc[-1])


def _pesos_manga(
    tickers: list[str],
    precios: pd.DataFrame,
    date: pd.Timestamp,
    cfg: SimpleNamespace,
    offensive: bool,
) -> dict[str, float]:
    live = [
        t
        for t in tickers
        if t == CASH or (t in precios.columns and pd.notna(_precio_en(precios, t, date)))
    ]
    if not live:
        return {}
    if len(live) == 1:
        return {live[0]: 1.0}
    if CASH in live and CASH not in precios.columns:
        # CASH sintético no entra al optimizador: se reparte solo si es el único nombre.
        live = [t for t in live if t != CASH]
        if not live:
            return {CASH: 1.0}
        if len(live) == 1:
            return {live[0]: 1.0}
    if offensive:
        weights = sortino_weights(precios, live, date, cfg)
    else:
        weights = semivariance_weights(precios, live, date, cfg)
    if not weights:
        eq = 1.0 / len(live)
        weights = {t: eq for t in live}
    return weights


def _mezclar(offensive_weights: dict[str, float], defensive_weights: dict[str, float], offensive_weight: float) -> dict[str, float]:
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


def _fila_completa(weights: dict[str, float], columnas: list[str]) -> dict[str, float]:
    """Normaliza una fila: no negativos, suma 1, CASH de residual o de vacío."""
    clean: dict[str, float] = {}
    for ticker, weight in weights.items():
        canon = normalizar_ticker(ticker) if ticker != CASH else CASH
        value = float(weight)
        if not np.isfinite(value) or value < 0:
            value = 0.0
        clean[canon] = clean.get(canon, 0.0) + value
    total = sum(clean.values())
    if total <= PESO_TOL:
        row = {c: 0.0 for c in columnas}
        row[CASH] = 1.0
        return row
    clean = {k: v / total for k, v in clean.items()}
    # Recorte numérico: el residual mínimo va a CASH solo si ya existía o
    # si la suma se desvía; si no, se reescala otra vez.
    row = {c: float(clean.get(c, 0.0)) for c in columnas}
    for ticker, value in clean.items():
        if ticker not in row:
            row[ticker] = float(value)
    suma = sum(row.values())
    if abs(suma - 1.0) > PESO_TOL and suma > 0:
        row = {k: v / suma for k, v in row.items()}
    return row


def _frame_pesos(rows: list[dict], index: list[pd.Timestamp]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
    frame = pd.DataFrame(rows)
    frame.index = pd.DatetimeIndex(index, name="Date")
    # CASH al final; el resto en orden alfabético estable.
    cols = [c for c in frame.columns if c != CASH]
    cols = sorted(cols)
    if CASH in frame.columns and float(frame[CASH].fillna(0.0).abs().sum()) > 0:
        cols.append(CASH)
    elif CASH in frame.columns:
        frame = frame.drop(columns=[CASH])
    frame = frame.reindex(columns=cols).fillna(0.0)
    frame = frame.clip(lower=0.0)
    sums = frame.sum(axis=1).replace(0.0, np.nan)
    frame = frame.div(sums, axis=0).fillna(0.0)
    # Si alguna fila quedó vacía, 100% CASH.
    vacias = frame.sum(axis=1) <= PESO_TOL
    if bool(vacias.any()):
        if CASH not in frame.columns:
            frame[CASH] = 0.0
        frame.loc[vacias, :] = 0.0
        frame.loc[vacias, CASH] = 1.0
    return frame


def _criterios_faltantes(ranking: pd.DataFrame) -> dict[str, list[str]]:
    """Criterios que no se pudieron calcular, por ticker."""
    if ranking is None or ranking.empty:
        return {}
    out: dict[str, list[str]] = {}
    crit_cols = [c for c in ranking.columns if str(c).startswith("c_")]
    for row in ranking.itertuples(index=False):
        missing = [c[2:] for c in crit_cols if pd.isna(getattr(row, c))]
        if missing:
            out[str(row.ticker)] = missing
    return out


def _panel_de_proveedor(proveedor: ProveedorFundamentales | FundamentalPanel | pd.DataFrame) -> FundamentalPanel:
    if isinstance(proveedor, FundamentalPanel):
        return proveedor
    if isinstance(proveedor, pd.DataFrame):
        return PanelEnMemoria(proveedor).panel()
    if hasattr(proveedor, "panel"):
        panel = proveedor.panel()
        if isinstance(panel, FundamentalPanel):
            return panel
        return PanelEnMemoria(panel).panel()
    raise TypeError("proveedor debe exponer panel() o ser un FundamentalPanel")


@dataclass
class _Estado:
    betas: pd.DataFrame | None = None
    beta_key: tuple | None = None
    month_ends: pd.DataFrame | None = None
    month_key: tuple | None = None


class EstrategiaQBAA:
    """Callable con diagnósticos separados y caché local al cierre."""

    def __init__(
        self,
        proveedor: ProveedorFundamentales | FundamentalPanel | pd.DataFrame,
        modo: str = "base",
        universo: list[str] | tuple[str, ...] | None = None,
        universe_provider=None,
        mercado: str = "SPY",
        benchmark: str = "SPY",
        tickers_manga: list[str] | tuple[str, ...] | None = None,
        params_cierre: dict | None = None,
    ):
        modo = str(modo).strip().lower()
        if modo not in {"base", "tactico"}:
            raise ValueError("modo debe ser 'base' o 'tactico'")
        self.modo = modo
        self.mercado = normalizar_ticker(mercado)
        self.benchmark = normalizar_ticker(benchmark)
        reservados = set(TICKERS_RESERVADOS) | {self.mercado, self.benchmark}
        mangas = tickers_manga
        if mangas is None:
            mangas = ("IEF", "TIP", "BIL", "GLD", "DBC", "XLE", "UUP", "XLP", "XLU", "XLV", "SHY")
        self.tickers_manga = tuple(normalizar_ticker(t) for t in mangas)
        reservados.update(self.tickers_manga)
        self._reservados = reservados
        self._universo_declarado = None if universo is None else universo_invertible(universo, reservados)
        self._universe_provider = universe_provider
        self._panel = _panel_de_proveedor(proveedor)
        self._params_cierre = dict(params_cierre or {})
        self._estado = _Estado()
        self._ultimo_diagnostico: pd.DataFrame | None = None
        self._ultimas_betas: pd.DataFrame | None = None

    def __call__(self, precios: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        pesos, diagnostico = self.generar_pesos(precios, params)
        self._ultimo_diagnostico = diagnostico
        return pesos

    def diagnosticos(self, precios: pd.DataFrame | None = None, params: dict | None = None) -> pd.DataFrame:
        """Diagnósticos alineados por fecha. Nunca van dentro del frame de pesos."""
        if precios is None:
            if self._ultimo_diagnostico is None:
                raise ValueError("No hay diagnósticos: llame antes a la estrategia o pase precios.")
            return self._ultimo_diagnostico.copy()
        _, diagnostico = self.generar_pesos(precios, params)
        self._ultimo_diagnostico = diagnostico
        return diagnostico.copy()

    def generar_pesos(
        self,
        precios: pd.DataFrame,
        params: dict | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        px = _copiar_precios(precios)
        resolved = _resolver_params(self.modo, params, self._params_cierre)
        cfg = _ns_desde_params(
            resolved,
            {
                "market_ticker": self.mercado,
                "benchmark_ticker": self.benchmark,
                "cash_ticker": CASH,
                "cash_proxy": "BIL",
            },
        )
        universo = self._universo_para(px)
        self._universo_union = universo
        market = _serie_mercado(px, self.mercado)
        betas = self._betas(px, market, universo, cfg)
        self._ultimas_betas = betas
        month_ends = self._month_ends(px)

        if self.modo == "base":
            pesos, diagnostico = self._pesos_base(px, universo, betas, month_ends, cfg, resolved)
        else:
            pesos, diagnostico = self._pesos_tactico(px, universo, betas, month_ends, cfg, resolved)
        self._ultimo_diagnostico = diagnostico
        return pesos, diagnostico

    def _universo_para(self, precios: pd.DataFrame) -> list[str]:
        funded = set(self._panel.tickers)
        priced = set(precios.columns)
        if self._universo_declarado is not None:
            base = list(self._universo_declarado)
        else:
            base = sorted(funded & priced)
        return universo_invertible([t for t in base if t in priced], self._reservados)

    def _universo_en(self, fecha: pd.Timestamp, precios: pd.DataFrame) -> list[str]:
        base = self._universo_para(precios)
        if self._universe_provider is None:
            return base
        vigentes = set(self._universe_provider.universo(pd.Timestamp(fecha)))
        return [t for t in base if t in vigentes]

    def _betas(
        self,
        precios: pd.DataFrame,
        market: pd.Series,
        universo: list[str],
        cfg: SimpleNamespace,
    ) -> pd.DataFrame:
        key = (
            int(cfg.beta_window),
            int(cfg.beta_min_obs),
            tuple(universo),
            str(precios.index.min()),
            str(precios.index.max()),
            int(len(precios)),
            float(np.nansum(precios[universo].to_numpy(dtype=float))) if universo else 0.0,
        )
        if self._estado.betas is not None and self._estado.beta_key == key:
            return self._estado.betas
        cols = [t for t in universo if t in precios.columns]
        asset_rets = precios[cols].pct_change(fill_method=None) if cols else pd.DataFrame(index=precios.index)
        market_rets = market.reindex(precios.index).pct_change(fill_method=None)
        betas = rolling_beta(asset_rets, market_rets, int(cfg.beta_window), int(cfg.beta_min_obs))
        self._estado.betas = betas
        self._estado.beta_key = key
        return betas

    def _month_ends(self, precios: pd.DataFrame) -> pd.DataFrame:
        key = (str(precios.index.min()), str(precios.index.max()), int(len(precios)), tuple(precios.columns))
        if self._estado.month_ends is not None and self._estado.month_key == key:
            return self._estado.month_ends
        month_ends = month_end_panel(precios)
        self._estado.month_ends = month_ends
        self._estado.month_key = key
        return month_ends

    def _fechas_base(self, index: pd.DatetimeIndex, params: dict) -> list[pd.Timestamp]:
        # Misma regla que strategy.decision_dates: primera sesión en o después
        # de start + warmup, y luego cada rebalance_months.
        start = pd.Timestamp(params.get("start_date") or index.min()) + pd.DateOffset(
            months=int(params["warmup_months"])
        )
        months = int(params["rebalance_months"])
        freq = f"{months}M" if months in {1, 2, 3, 6} else None
        if freq is not None:
            dates = schedule_dates(index, freq, start, index.max(), offset_days=0)
        else:
            dates = []
            current = start
            while current <= index.max():
                loc = index[index >= current]
                if len(loc) == 0:
                    break
                dates.append(pd.Timestamp(loc[0]))
                current = current + pd.DateOffset(months=months)
            uniq = []
            for d in dates:
                if not uniq or d != uniq[-1]:
                    uniq.append(d)
            dates = uniq
        return [d for d in dates if d in index]

    def _pesos_base(self, px, universo, betas, month_ends, cfg, params):
        dates = self._fechas_base(px.index, params)
        weight_rows = []
        diag_rows = []
        columnas_vistas: set[str] = set()
        crudos: list[dict[str, float]] = []

        for date in dates:
            eligible = eligible_on_date(px, date, self._universo_en(date, px), int(cfg.beta_min_obs))
            beta_row = beta_asof(betas, date)
            universes = classify_universes(beta_row, eligible, cfg)
            signal = params.get("canary_momentum") or params.get("canary_signal") or "ret12"
            canary_scores = score_universe(px, universes["canary"], date, signal, month_ends=month_ends)
            regime, detail = decide_regime(canary_scores, params.get("canary_rule", "average"))

            ranking = pd.DataFrame()
            missing_criteria = {}
            if regime == "Offensive":
                ranking = rank_piotroski(
                    self._panel,
                    universes["offensive"],
                    date,
                    top_n=int(cfg.offensive_top_n),
                    min_criteria=int(cfg.min_piotroski_criteria),
                    max_report_age_days=params.get("max_report_age_days", 450),
                )
                selected = select_top_tickers(ranking, int(cfg.offensive_top_n))
                missing_criteria = _criterios_faltantes(ranking)
                weights = _pesos_manga(selected, px, date, cfg, offensive=True)
            else:
                selected = list(universes["defensive"])
                if bool(params.get("include_cash_in_defensive")):
                    selected = selected + [CASH]
                    # CASH sintético: si no hay serie, se asigna al residual luego.
                    live = [t for t in selected if t == CASH or (t in px.columns and pd.notna(_precio_en(px, t, date)))]
                    if CASH in live and CASH not in px.columns:
                        others = [t for t in live if t != CASH]
                        base_w = _pesos_manga(others, px, date, cfg, offensive=False) if others else {}
                        if base_w:
                            # Parte defensiva en acciones; CASH no se optimiza aquí.
                            weights = dict(base_w)
                        else:
                            weights = {CASH: 1.0}
                    else:
                        weights = _pesos_manga(live, px, date, cfg, offensive=False)
                else:
                    weights = _pesos_manga(selected, px, date, cfg, offensive=False)

            if not weights:
                weights = {CASH: 1.0}
            crudos.append(weights)
            columnas_vistas.update(weights)
            diag_rows.append(
                {
                    "Date": date,
                    "modo": "base",
                    "regime": regime,
                    "offensive_weight": 1.0 if regime == "Offensive" else 0.0,
                    "selected_stocks": list(selected),
                    "offensive_stocks": list(selected) if regime == "Offensive" else [],
                    "defensive_stocks": list(selected) if regime != "Offensive" else [],
                    "n_offensive": len(universes["offensive"]),
                    "n_defensive": len(universes["defensive"]),
                    "n_canary": len(universes["canary"]),
                    "canary_average": detail.get("average"),
                    "canary_negative": detail.get("n_negative"),
                    "offensive_universe": list(universes["offensive"]),
                    "defensive_universe": list(universes["defensive"]),
                    "canary_universe": list(universes["canary"]),
                    "betas": {t: (None if pd.isna(beta_row.get(t, np.nan)) else float(beta_row.get(t))) for t in eligible},
                    "piotroski_scores": (
                        ranking.set_index("ticker")["f_score"].to_dict() if not ranking.empty else {}
                    ),
                    "piotroski_missing": missing_criteria,
                }
            )

        columnas = sorted(c for c in columnas_vistas if c != CASH)
        if CASH in columnas_vistas or any(CASH in w for w in crudos):
            columnas.append(CASH)
        for weights in crudos:
            weight_rows.append(_fila_completa(weights, columnas))
        pesos = _frame_pesos(weight_rows, dates)
        diagnostico = pd.DataFrame(diag_rows).set_index("Date") if diag_rows else pd.DataFrame()
        return pesos, diagnostico

    def _pesos_tactico(self, px, universo, betas, month_ends, cfg, params):
        start = pd.Timestamp(params.get("start_date") or px.index.min()) + pd.DateOffset(
            months=int(params["warmup_months"])
        )
        end = px.index.max()
        regime_dates = schedule_dates(
            px.index, params["regime_freq"], start, end, offset_days=int(params.get("schedule_offset_days", 0))
        )
        rebalance_dates = schedule_dates(
            px.index, params["rebalance_freq"], start, end, offset_days=int(params.get("schedule_offset_days", 0))
        )
        events = [d for d in union_event_dates(regime_dates, rebalance_dates) if d in px.index]
        regime_set = set(regime_dates)
        rebalance_set = set(rebalance_dates)

        last_offensive: list[str] = []
        last_defensive: list[str] = []
        last_weight = 0.0
        last_regime = "Defensive"
        ranking_cache: dict[tuple, tuple[list[str], dict]] = {}
        crudos: list[dict[str, float]] = []
        diag_rows = []
        columnas_vistas: set[str] = set()

        # Precios de manga: el frame ya trae ETF; CASH se añade solo como peso.
        sleeve_prices = px

        for date in events:
            eligible = eligible_on_date(px, date, self._universo_en(date, px), int(cfg.beta_min_obs))
            universes = classify_universes(beta_asof(betas, date), eligible, cfg)
            scores = score_universe(
                px, universes["canary"], date, params.get("canary_signal", "ret12"), month_ends=month_ends
            )
            regime, off_weight, detail = decide_exposure(
                scores,
                transition_mode=params.get("transition_mode", "binary"),
                rule=params.get("canary_rule", "average"),
            )

            refresh_holdings = date in rebalance_set or not last_offensive
            ranking = pd.DataFrame()
            scores_map: dict = {}
            if date in regime_set:
                last_weight = off_weight
                last_regime = regime
            if refresh_holdings:
                cache_id = (pd.Timestamp(date), tuple(universes["offensive"]), int(cfg.offensive_top_n))
                if cache_id in ranking_cache:
                    last_offensive, scores_map = ranking_cache[cache_id]
                else:
                    ranking = rank_piotroski(
                        self._panel,
                        universes["offensive"],
                        date,
                        top_n=int(cfg.offensive_top_n),
                        min_criteria=int(cfg.min_piotroski_criteria),
                        max_report_age_days=params.get("max_report_age_days", 450),
                    )
                    last_offensive = select_top_tickers(ranking, int(cfg.offensive_top_n))
                    scores_map = ranking.set_index("ticker")["f_score"].to_dict() if not ranking.empty else {}
                    ranking_cache[cache_id] = (list(last_offensive), dict(scores_map))
                last_defensive = select_defensive_sleeve(
                    params.get("defensive_sleeve", "low_beta_equities"),
                    sleeve_prices,
                    date,
                    cfg,
                    universes["defensive"],
                )
            elif date in regime_set:
                last_defensive = select_defensive_sleeve(
                    params.get("defensive_sleeve", "low_beta_equities"),
                    sleeve_prices,
                    date,
                    cfg,
                    universes["defensive"],
                )

            off_weights = _pesos_manga(list(last_offensive), px, date, cfg, offensive=True)
            def_weights = _pesos_manga(list(last_defensive), px, date, cfg, offensive=False)
            targets = _mezclar(off_weights, def_weights, last_weight)
            if not targets:
                if bool(params.get("cash_explicito")) or str(params.get("fallback_defensivo", "legacy")) == "cash":
                    targets = {CASH: 1.0}
                elif "BIL" in px.columns and pd.notna(_precio_en(px, "BIL", date)):
                    targets = {"BIL": 1.0}
                else:
                    targets = {CASH: 1.0}
            # Cash sleeve puede devolver BIL o CASH; se respeta el ticker con precio.
            crudos.append(targets)
            columnas_vistas.update(targets)
            beta_row = beta_asof(betas, date)
            diag_rows.append(
                {
                    "Date": date,
                    "modo": "tactico",
                    "regime": last_regime,
                    "offensive_weight": float(last_weight),
                    "selected_stocks": list(last_offensive if last_weight >= 1 else last_defensive),
                    "offensive_stocks": list(last_offensive),
                    "defensive_stocks": list(last_defensive),
                    "regime_event": date in regime_set,
                    "rebalance_event": date in rebalance_set,
                    "canary_average": detail.get("average"),
                    "frac_positive": detail.get("frac_positive"),
                    "n_canary": len(universes["canary"]),
                    "offensive_universe": list(universes["offensive"]),
                    "defensive_universe": list(universes["defensive"]),
                    "canary_universe": list(universes["canary"]),
                    "betas": {
                        t: (None if pd.isna(beta_row.get(t, np.nan)) else float(beta_row.get(t)))
                        for t in eligible
                    },
                    "piotroski_scores": scores_map,
                    "canary_scores": {k: (None if pd.isna(v) else float(v)) for k, v in scores.items()},
                }
            )

        columnas = sorted(c for c in columnas_vistas if c != CASH)
        if any(CASH in w for w in crudos):
            columnas.append(CASH)
        weight_rows = [_fila_completa(w, columnas) for w in crudos]
        pesos = _frame_pesos(weight_rows, events)
        diagnostico = pd.DataFrame(diag_rows).set_index("Date") if diag_rows else pd.DataFrame()
        return pesos, diagnostico


def crear_qbaa(
    proveedor: ProveedorFundamentales | FundamentalPanel | pd.DataFrame,
    modo: str = "base",
    universo: list[str] | tuple[str, ...] | None = None,
    universe_provider=None,
    mercado: str = "SPY",
    benchmark: str = "SPY",
    tickers_manga: list[str] | tuple[str, ...] | None = None,
    **params_cierre,
) -> EstrategiaQBAA:
    """Construye la estrategia pura.

    ``proveedor`` ya debe tener los fundamentales en memoria.
    ``universo`` declara las acciones candidatas; los ETF reservados se excluyen
    aunque aparezcan en ``precios``.
    ``params`` de la llamada solo contiene hiperparámetros de estrategia.
    """
    return EstrategiaQBAA(
        proveedor=proveedor,
        modo=modo,
        universo=universo,
        universe_provider=universe_provider,
        mercado=mercado,
        benchmark=benchmark,
        tickers_manga=tickers_manga,
        params_cierre=params_cierre or None,
    )


def generar_pesos(
    proveedor,
    precios: pd.DataFrame,
    params: dict | None = None,
    modo: str = "base",
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Núcleo funcional: devuelve ``(pesos, diagnostico)`` alineados por fecha."""
    estrategia = crear_qbaa(proveedor, modo=modo, **kwargs)
    return estrategia.generar_pesos(precios, params)

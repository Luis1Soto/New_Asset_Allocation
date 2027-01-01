"""Proveedor de fundamentales en formato largo.

El contrato es un panel con columnas
``ticker, ratio, period_end, available_date, value``.
La estrategia solo consulta filas con ``available_date <= fecha de decisión``.
La lectura de disco ocurre aquí, una sola vez; la estrategia no abre archivos.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

from qbaa.data import FundamentalPanel, load_fundamentals
from qbaa.edgar import (
    cargar_edgar_crudo,
    cargar_quarterly_crudo,
    listar_tickers_ft,
    panel_desde_edgar,
    quarterly_a_edgar_like,
)
from qbaa.ft_data import resolve_ft_data_dir
from qbaa.tickers import normalizar_ticker

COLUMNAS_PANEL = ("ticker", "ratio", "period_end", "available_date", "value")


@runtime_checkable
class ProveedorFundamentales(Protocol):
    """Protocolo mínimo que consume ``crear_qbaa``."""

    def panel(self) -> FundamentalPanel:
        """Panel largo ya cargado en memoria."""

    def consultar(self, fecha: pd.Timestamp) -> pd.DataFrame:
        """Filas point-in-time con ``available_date <= fecha``."""


def validar_panel_largo(frame: pd.DataFrame) -> pd.DataFrame:
    """Comprueba el esquema largo y normaliza tipos. No lee disco.

    Acepta ``ratio`` o ``metric`` como nombre de la magnitud.
    """
    frame = frame.copy()
    if "ratio" not in frame.columns and "metric" in frame.columns:
        frame = frame.rename(columns={"metric": "ratio"})
    missing = [c for c in COLUMNAS_PANEL if c not in frame.columns]
    if missing:
        raise ValueError(f"El panel fundamental no tiene columnas {missing}")
    out = frame.loc[:, list(COLUMNAS_PANEL)].copy()
    out["ticker"] = out["ticker"].map(normalizar_ticker)
    out["ratio"] = out["ratio"].astype(str)
    out["period_end"] = pd.to_datetime(out["period_end"])
    out["available_date"] = pd.to_datetime(out["available_date"])
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out


def panel_desde_largo(frame: pd.DataFrame) -> FundamentalPanel:
    long = validar_panel_largo(frame)
    tickers = sorted(long["ticker"].dropna().unique().tolist())
    coverage = (
        long.groupby("ticker", as_index=False)
        .agg(
            n_obs=("value", lambda s: int(s.notna().sum())),
            first_period=("period_end", "min"),
            last_period=("period_end", "max"),
            n_ratios=("ratio", "nunique"),
        )
        .sort_values("ticker")
        .reset_index(drop=True)
    )
    return FundamentalPanel(long=long, tickers=tickers, coverage=coverage)


class PanelEnMemoria:
    """Proveedor ya materializado. Útil en tests y en el laboratorio FT."""

    def __init__(self, panel: FundamentalPanel | pd.DataFrame):
        if isinstance(panel, FundamentalPanel):
            built = panel_desde_largo(panel.long) if not panel.long.empty else panel
            built.comparison = getattr(panel, "comparison", "previous")
            self._panel = built
        else:
            self._panel = panel_desde_largo(panel)

    def panel(self) -> FundamentalPanel:
        return self._panel

    def consultar(self, fecha: pd.Timestamp) -> pd.DataFrame:
        fecha = pd.Timestamp(fecha)
        long = self._panel.long
        if long.empty:
            return long.copy()
        return long.loc[long["available_date"] <= fecha].copy()


class FactSetSnapshotProvider:
    """Snapshot FactSet congelado, solo para reproducir el histórico.

    Lee los Excel ya versionados en ``Stocks_financials/``. No es una fuente
    viva: el autor ya no tiene cuenta FactSet. No debe ser el proveedor por
    defecto cuando existe un directorio FT con fundamentales EDGAR.

    ``available_date = period_end + publication_lag_days`` (90 por defecto).
    El rezago es una aproximación: no usa la fecha real de publicación 10-Q/10-K.
    """

    nombre = "FactSetSnapshotProvider"

    def __init__(
        self,
        financials_dir: str | Path,
        publication_lag_days: int = 90,
    ):
        self.financials_dir = Path(financials_dir)
        self.publication_lag_days = int(publication_lag_days)
        # I/O únicamente en el constructor del proveedor.
        loaded = load_fundamentals(self.financials_dir, self.publication_lag_days)
        if loaded.long.empty:
            self._panel = loaded
        else:
            long = loaded.long.copy()
            long["ticker"] = long["ticker"].map(normalizar_ticker)
            self._panel = FundamentalPanel(
                long=long,
                tickers=sorted({normalizar_ticker(t) for t in loaded.tickers}),
                coverage=loaded.coverage,
                comparison="previous",
            )

    def panel(self) -> FundamentalPanel:
        return self._panel

    def consultar(self, fecha: pd.Timestamp) -> pd.DataFrame:
        fecha = pd.Timestamp(fecha)
        long = self._panel.long
        if long.empty:
            return long.copy()
        return long.loc[long["available_date"] <= fecha].copy()


# Alias legado. El nombre vigente es FactSetSnapshotProvider.
FactSetProvider = FactSetSnapshotProvider


class FTEdgarProvider:
    """Fundamentales EDGAR del caché FT. Proveedor por defecto si hay ``FT_DATA_DIR``.

    Solo lectura. ``available_date`` es la fecha real ``filed``, no
    ``period_end + 90``. Los flujos se llevan a TTM cuando hay cuatro
    trimestres; los deltas del F-Score comparan el mismo trimestre del año
    anterior (``comparison='yoy'``).
    """

    nombre = "FTEdgarProvider"

    def __init__(
        self,
        ft_data_dir: str | Path,
        tickers: list[str] | None = None,
        yahoo_lag_days: int | None = None,
    ):
        root = resolve_ft_data_dir(ft_data_dir)
        if root is None:
            raise FileNotFoundError(f"No hay directorio FT legible: {ft_data_dir}")
        self.ft_data_dir = root
        self.yahoo_lag_days = yahoo_lag_days
        wanted = [normalizar_ticker(t) for t in (tickers or listar_tickers_ft(root))]
        frames = []
        coverage_rows = []
        for ticker in wanted:
            edgar = cargar_edgar_crudo(ticker, root)
            if edgar.empty:
                quarterly = cargar_quarterly_crudo(ticker, root)
                edgar = quarterly_a_edgar_like(quarterly, yahoo_lag_days=yahoo_lag_days)
            if edgar.empty:
                continue
            derived = panel_desde_edgar(edgar, ticker)
            if derived.empty:
                continue
            frames.append(derived)
            coverage_rows.append(
                {
                    "ticker": normalizar_ticker(ticker),
                    "n_obs": int(derived["value"].notna().sum()),
                    "first_period": derived["period_end"].min(),
                    "last_period": derived["period_end"].max(),
                    "n_ratios": int(derived["ratio"].nunique()),
                }
            )
        long = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["ticker", "ratio", "period_end", "available_date", "value"]
        )
        coverage = pd.DataFrame(coverage_rows)
        tickers_ok = sorted(coverage["ticker"].unique().tolist()) if not coverage.empty else []
        self._panel = FundamentalPanel(
            long=long,
            tickers=tickers_ok,
            coverage=coverage,
            comparison="yoy",
        )

    def panel(self) -> FundamentalPanel:
        return self._panel

    def consultar(self, fecha: pd.Timestamp) -> pd.DataFrame:
        fecha = pd.Timestamp(fecha)
        long = self._panel.long
        if long.empty:
            return long.copy()
        conocidas = long.loc[long["available_date"] <= fecha].sort_values("available_date")
        return conocidas.drop_duplicates(subset=["ticker", "ratio", "period_end"], keep="last")


def proveedor_por_defecto(
    ft_data_dir: str | Path | None = None,
    financials_dir: str | Path | None = None,
    publication_lag_days: int = 90,
    yahoo_lag_days: int | None = None,
) -> FactSetSnapshotProvider | FTEdgarProvider:
    """EDGAR de FT si el directorio existe; si no, el snapshot FactSet offline."""
    root = resolve_ft_data_dir(ft_data_dir)
    if root is not None and listar_tickers_ft(root):
        return FTEdgarProvider(root, yahoo_lag_days=yahoo_lag_days)
    if financials_dir is None:
        raise FileNotFoundError(
            "No hay FT_DATA_DIR con fundamentales EDGAR ni directorio FactSet de respaldo."
        )
    return FactSetSnapshotProvider(financials_dir, publication_lag_days)

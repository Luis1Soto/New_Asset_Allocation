"""Lectura point-in-time de fundamentales SEC EDGAR guardados por FT.

No importa código de FT. Solo lee, en solo lectura:

- ``<TICKER>/fundamentals_edgar.parquet`` (fuente primaria, append-only)
- ``<TICKER>/fundamentals_quarterly.parquet`` (fuente secundaria)

Regla de FT para el día D: filas con ``filed <= D``, luego la última
``filed`` por ``(concept, period_end)``. ``available_date = filed``.
Las filas Yahoo sin ``filed`` se excluyen salvo un rezago explícito.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from qbaa.tickers import normalizar_ticker

CONCEPTOS_FLUJO = (
    "revenue",
    "gross_profit",
    "cost_of_revenue",
    "operating_income",
    "net_income",
    "ocf",
    "capex",
    "sbc",
)
CONCEPTOS_STOCK = (
    "cash",
    "short_term_debt",
    "long_term_debt",
    "total_debt",
    "equity",
    "shares_diluted",
    "total_assets",
    "current_assets",
    "current_liabilities",
)
CONCEPTOS_FT = CONCEPTOS_FLUJO + CONCEPTOS_STOCK

# Ratios que consume el F-Score. Los nombres coinciden con el snapshot
# FactSet para reutilizar los 9 criterios, con el matiz de accruals
# documentado en ``derivar_ratios_piotroski``.
RATIO_ROA = "Return on Assets"
RATIO_CFO = "Cash Flow per Share"
RATIO_NI = "EPS (diluted)"
RATIO_LEV = "LT Debt/Total Assets"
RATIO_CR = "Current Ratio (x)"
RATIO_SHARES = "Total Shares Outstanding  (M)"
RATIO_GM = "Gross Margin"
RATIO_AT = "Asset Turnover (x)"


def _leer_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def cargar_edgar_crudo(ticker: str, ft_data_dir: str | Path) -> pd.DataFrame:
    path = Path(ft_data_dir) / normalizar_ticker(ticker) / "fundamentals_edgar.parquet"
    # FT guarda la carpeta en mayúsculas; también aceptar el nombre original.
    if not path.exists():
        path = Path(ft_data_dir) / str(ticker).upper() / "fundamentals_edgar.parquet"
    frame = _leer_parquet(path)
    if frame.empty:
        return frame
    out = frame.copy()
    out["ticker"] = normalizar_ticker(ticker)
    out["period_end"] = pd.to_datetime(out["period_end"])
    out["filed"] = pd.to_datetime(out["filed"])
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out["concept"] = out["concept"].astype(str)
    return out


def cargar_quarterly_crudo(ticker: str, ft_data_dir: str | Path) -> pd.DataFrame:
    path = Path(ft_data_dir) / str(ticker).upper() / "fundamentals_quarterly.parquet"
    frame = _leer_parquet(path)
    if frame.empty:
        return frame
    out = frame.copy()
    out["ticker"] = normalizar_ticker(ticker)
    out["period_end"] = pd.to_datetime(out["period_end"])
    if "filed" in out.columns:
        out["filed"] = pd.to_datetime(out["filed"])
    else:
        out["filed"] = pd.NaT
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out


def hechos_conocidos(edgar: pd.DataFrame, fecha: pd.Timestamp) -> pd.DataFrame:
    """Filas con ``filed <= fecha`` y la última versión por concepto y periodo."""
    if edgar.empty:
        return edgar
    fecha = pd.Timestamp(fecha)
    conocidas = edgar.loc[edgar["filed"].notna() & (edgar["filed"] <= fecha)].copy()
    if conocidas.empty:
        return conocidas
    conocidas = conocidas.sort_values(["concept", "period_end", "filed"])
    return conocidas.groupby(["concept", "period_end"], as_index=False).tail(1)


def _es_trimestral(row: pd.Series) -> bool:
    fp = str(row.get("fiscal_period", "") or "").upper()
    form = str(row.get("form", "") or "").upper()
    if fp in {"Q1", "Q2", "Q3", "Q4"}:
        return True
    if fp in {"FY", "CY"} or form in {"10-K", "10-K/A", "20-F", "40-F"}:
        return False
    start = row.get("period_start")
    end = row.get("period_end")
    if pd.notna(start) and pd.notna(end):
        days = (pd.Timestamp(end) - pd.Timestamp(start)).days
        return days <= 120
    return True


def _ttm_o_anual(hechos: pd.DataFrame, concept: str, period_end: pd.Timestamp) -> float | None:
    """Flujo TTM si hay 4 trimestres conocidos; si no, el anual del mismo cierre.

    Los stocks no pasan por aquí. Un 10-K anual no se suma a los trimestres.
    """
    rows = hechos.loc[hechos["concept"] == concept].copy()
    if rows.empty:
        return None
    rows["period_end"] = pd.to_datetime(rows["period_end"])
    actual = rows.loc[rows["period_end"] == pd.Timestamp(period_end)]
    if actual.empty:
        return None
    row = actual.iloc[-1]
    if not _es_trimestral(row):
        return None if pd.isna(row["value"]) else float(row["value"])

    trimestrales = rows.loc[rows.apply(_es_trimestral, axis=1)].sort_values("period_end")
    ventana = trimestrales.loc[trimestrales["period_end"] <= pd.Timestamp(period_end)].tail(4)
    if len(ventana) < 4 or pd.Timestamp(ventana["period_end"].iloc[-1]) != pd.Timestamp(period_end):
        return None
    # Los cuatro cierres deben cubrir cerca de un año, no cuatro copias del mismo dato.
    span = (pd.Timestamp(ventana["period_end"].iloc[-1]) - pd.Timestamp(ventana["period_end"].iloc[0])).days
    if span < 240 or span > 400:
        return None
    if ventana["value"].isna().any():
        return None
    return float(ventana["value"].sum())


def _stock(hechos: pd.DataFrame, concept: str, period_end: pd.Timestamp) -> float | None:
    rows = hechos.loc[
        (hechos["concept"] == concept) & (hechos["period_end"] == pd.Timestamp(period_end))
    ]
    if rows.empty or pd.isna(rows.iloc[-1]["value"]):
        return None
    return float(rows.iloc[-1]["value"])


def derivar_ratios_piotroski(hechos: pd.DataFrame, period_end: pd.Timestamp) -> dict[str, float]:
    """Mapea conceptos FT a los ratios del F-Score.

    Accruals: el snapshot FactSet comparaba CFO por acción contra EPS.
    Con el esquema FT se usa CFO > beneficio neto, ambos en TTM o anual.
    Para reutilizar el criterio existente se guardan CFO y NI en las
    columnas que ``score_snapshot`` ya compara (``Cash Flow per Share`` y
    ``EPS (diluted)``). No son cifras por acción.
    """
    ratios: dict[str, float] = {}
    ni = _ttm_o_anual(hechos, "net_income", period_end)
    assets = _stock(hechos, "total_assets", period_end)
    ocf = _ttm_o_anual(hechos, "ocf", period_end)
    ltd = _stock(hechos, "long_term_debt", period_end)
    ca = _stock(hechos, "current_assets", period_end)
    cl = _stock(hechos, "current_liabilities", period_end)
    shares = _stock(hechos, "shares_diluted", period_end)
    revenue = _ttm_o_anual(hechos, "revenue", period_end)
    gross = _ttm_o_anual(hechos, "gross_profit", period_end)
    cogs = _ttm_o_anual(hechos, "cost_of_revenue", period_end)

    if ni is not None and assets not in (None, 0.0):
        ratios[RATIO_ROA] = ni / assets
    if ocf is not None:
        ratios[RATIO_CFO] = ocf
    if ni is not None:
        ratios[RATIO_NI] = ni
    if ltd is not None and assets not in (None, 0.0):
        ratios[RATIO_LEV] = ltd / assets
    if ca is not None and cl not in (None, 0.0):
        ratios[RATIO_CR] = ca / cl
    if shares is not None:
        ratios[RATIO_SHARES] = shares
    if revenue not in (None, 0.0):
        if gross is not None:
            ratios[RATIO_GM] = gross / revenue
        elif cogs is not None:
            ratios[RATIO_GM] = (revenue - cogs) / revenue
    if revenue is not None and assets not in (None, 0.0):
        ratios[RATIO_AT] = revenue / assets
    return ratios


def panel_desde_edgar(
    edgar: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    """Emite ratios derivados en cada fecha de presentación, sin mirar el futuro."""
    if edgar.empty:
        return pd.DataFrame(columns=["ticker", "ratio", "period_end", "available_date", "value"])
    fechas = sorted(pd.Timestamp(f) for f in edgar["filed"].dropna().unique())
    records = []
    canon = normalizar_ticker(ticker)
    for fecha in fechas:
        conocidos = hechos_conocidos(edgar, fecha)
        if conocidos.empty:
            continue
        for period_end in sorted(conocidos["period_end"].unique()):
            ratios = derivar_ratios_piotroski(conocidos, pd.Timestamp(period_end))
            for ratio, value in ratios.items():
                records.append(
                    {
                        "ticker": canon,
                        "ratio": ratio,
                        "period_end": pd.Timestamp(period_end),
                        "available_date": fecha,
                        "value": value,
                    }
                )
    if not records:
        return pd.DataFrame(columns=["ticker", "ratio", "period_end", "available_date", "value"])
    out = pd.DataFrame.from_records(records)
    # Una fila por versión: si el ratio no cambió, basta la primera available_date
    # y las posteriores; drop de duplicados exactos consecutivos no es obligatorio.
    out = out.sort_values(["ticker", "ratio", "period_end", "available_date"])
    out = out.drop_duplicates(subset=["ticker", "ratio", "period_end", "available_date"], keep="last")
    return out.reset_index(drop=True)


def quarterly_a_edgar_like(
    quarterly: pd.DataFrame,
    yahoo_lag_days: int | None = None,
) -> pd.DataFrame:
    """Convierte el parquet trimestral secundario al esquema de hechos.

    Prefiere ``source=EDGAR``. Yahoo sin ``filed`` se excluye, salvo que
    ``yahoo_lag_days`` fije ``available_date = period_end + lag``.
    """
    if quarterly.empty:
        return pd.DataFrame()
    frame = quarterly.copy()
    frame["source"] = frame.get("source", pd.Series(index=frame.index, dtype=object)).astype(str)
    edgar = frame.loc[frame["source"].str.upper() == "EDGAR"].copy()
    yahoo = frame.loc[frame["source"].str.upper() == "YAHOO"].copy()
    if yahoo_lag_days is None:
        yahoo = yahoo.loc[yahoo["filed"].notna()]
    else:
        missing = yahoo["filed"].isna()
        yahoo.loc[missing, "filed"] = yahoo.loc[missing, "period_end"] + pd.Timedelta(days=int(yahoo_lag_days))
    # EDGAR pisa a Yahoo en el mismo metric/period_end cuando ambos tienen fecha.
    chosen = pd.concat([yahoo, edgar], ignore_index=True)
    if chosen.empty:
        return chosen
    chosen = chosen.rename(columns={"metric": "concept"})
    chosen = chosen.loc[chosen["filed"].notna() & chosen["concept"].notna()]
    return chosen


def listar_tickers_ft(ft_data_dir: str | Path) -> list[str]:
    root = Path(ft_data_dir)
    if not root.exists():
        return []
    tickers = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        if (path / "fundamentals_edgar.parquet").exists() or (path / "fundamentals_quarterly.parquet").exists():
            tickers.append(path.name.upper())
    return tickers

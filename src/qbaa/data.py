"""Carga local de precios ajustados y fundamentales FactSet.

Los notebooks y el backtest no descargan datos de internet. El panel de
precios usa Adj Close (retorno total). El pickle legado ``prices.pkl``
guardaba Close sin dividendos y no se usa.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from qbaa.config import QBAAConfig
from qbaa.ft_data import ft_data_available, load_ft_panel, resolve_ft_data_dir

FILE_TICKER_ALIASES = {
    "ABDE": "ADBE",
    "BRKB": "BRK-B",
}

RATIO_ALIASES = {
    "Total Shares Outstanding  (M) (M)": "Total Shares Outstanding  (M)",
    "Total Shares Outstanding (M)": "Total Shares Outstanding  (M)",
    "Diluted Shares Outstanding  (M) (M)": "Diluted Shares Outstanding  (M)",
    "Basic Shares Outstanding  (M) (M)": "Basic Shares Outstanding  (M)",
    "Return on Equity": "Return on Equity",
}

MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


@dataclass
class FundamentalPanel:
    """Fundamentales en formato largo, listos para consultas point-in-time."""

    long: pd.DataFrame
    tickers: list[str]
    coverage: pd.DataFrame
    # "previous": periodo inmediatamente anterior (snapshot FactSet).
    # "yoy": mismo trimestre del año anterior, preferido con flujos TTM de EDGAR.
    comparison: str = "previous"


@dataclass
class MarketData:
    prices: pd.DataFrame
    fundamentals: FundamentalPanel
    market: pd.Series
    cash: pd.Series | None
    diagnostics: dict
    aux_prices: pd.DataFrame | None = None


def parse_factset_period(label: object) -> pd.Timestamp | pd.NaT:
    """Convierte etiquetas FactSet ``JUN '24`` al último día del mes."""
    if not isinstance(label, str) or "'" not in label:
        return pd.NaT
    parts = label.replace("'", " ").split()
    if len(parts) != 2:
        return pd.NaT
    month = MONTHS.get(parts[0][:3].upper())
    if month is None:
        return pd.NaT
    year = int(parts[1])
    if year < 100:
        # FactSet usa '99 para 1999 y '00 para 2000.
        year += 1900 if year >= 70 else 2000
    return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)


def _normalize_ratio_name(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    cleaned = " ".join(name.split())
    if not cleaned or cleaned.endswith("Analysis") or cleaned in {
        "Profitability",
        "Valuation",
        "Per Share",
        "Liquidity",
        "Coverage",
        "Leverage",
        "DuPont Analysis",
        "Operating Efficiency",
        "Operating Cycle - Days",
        "Asset Turnover Analysis",
    }:
        return None
    if cleaned.startswith("All figures"):
        return None
    return RATIO_ALIASES.get(cleaned, cleaned)


def read_factset_workbook(path: Path) -> tuple[str, pd.DataFrame]:
    """Lee un Excel FactSet y devuelve ticker + tabla de ratios por periodo."""
    raw = pd.read_excel(path, header=None)
    ticker_line = str(raw.iloc[5, 0])
    ticker = ticker_line.split()[0]
    ticker = FILE_TICKER_ALIASES.get(path.stem, ticker)
    ticker = FILE_TICKER_ALIASES.get(ticker, ticker)

    period_labels = raw.iloc[7, 1:]
    period_ends = [parse_factset_period(v) for v in period_labels]
    body = raw.iloc[10:, :].copy()
    body.columns = ["ratio"] + list(range(1, raw.shape[1]))
    records: list[dict] = []
    for _, row in body.iterrows():
        ratio = _normalize_ratio_name(row["ratio"])
        if ratio is None:
            continue
        for idx, period_end in enumerate(period_ends, start=1):
            if pd.isna(period_end):
                continue
            value = pd.to_numeric(row.iloc[idx], errors="coerce")
            records.append(
                {
                    "ticker": ticker,
                    "ratio": ratio,
                    "period_end": pd.Timestamp(period_end),
                    "value": value,
                }
            )
    frame = pd.DataFrame.from_records(records)
    return ticker, frame


def load_fundamentals(financials_dir: Path, publication_lag_days: int) -> FundamentalPanel:
    frames = []
    coverage_rows = []
    for path in sorted(financials_dir.glob("*.xlsx")):
        ticker, frame = read_factset_workbook(path)
        if frame.empty:
            continue
        frame["available_date"] = frame["period_end"] + pd.Timedelta(days=publication_lag_days)
        frames.append(frame)
        coverage_rows.append(
            {
                "ticker": ticker,
                "file": path.name,
                "n_obs": int(frame["value"].notna().sum()),
                "first_period": frame["period_end"].min(),
                "last_period": frame["period_end"].max(),
                "n_ratios": int(frame["ratio"].nunique()),
            }
        )
    long = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    coverage = pd.DataFrame(coverage_rows).sort_values("ticker").reset_index(drop=True)
    tickers = sorted(coverage["ticker"].unique().tolist()) if not coverage.empty else []
    return FundamentalPanel(long=long, tickers=tickers, coverage=coverage)


def _read_primary_prices(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Adj Close"].copy()
    else:
        prices = raw.copy()
    prices.columns = [str(c) for c in prices.columns]
    return prices.sort_index()


def _read_supplement(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    extra = pd.read_csv(path, index_col=0, parse_dates=True)
    extra.index = pd.to_datetime(extra.index).tz_localize(None)
    extra.columns = [str(c) for c in extra.columns]
    return extra.sort_index()


def elegir_fuente_por_ticker(
    local: pd.DataFrame,
    ft_panel: pd.DataFrame | None,
) -> dict[str, str]:
    """Elige FT o local por ticker. Nunca mezcla las dos fuentes fecha a fecha."""
    fuentes: dict[str, str] = {}
    tickers = set(local.columns)
    if ft_panel is not None and not ft_panel.empty:
        tickers.update(ft_panel.columns)
    for ticker in sorted(tickers):
        ft_ok = (
            ft_panel is not None
            and ticker in ft_panel.columns
            and bool(ft_panel[ticker].notna().any())
        )
        if ft_ok:
            fuentes[ticker] = "ft"
        elif ticker in local.columns:
            fuentes[ticker] = "local"
    return fuentes


def panel_fuente_unica(
    local: pd.DataFrame,
    ft_panel: pd.DataFrame | None,
    fuentes: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Construye el panel con una sola fuente por ticker.

    Si el ticker está en FT, se usa solo la serie FT (reindexada al calendario
    local; los huecos quedan NaN). No se rellena con el CSV local.
    """
    fuentes = fuentes or elegir_fuente_por_ticker(local, ft_panel)
    columnas = {}
    index = local.index
    if ft_panel is not None and not ft_panel.empty:
        index = index.union(ft_panel.index)
    index = pd.DatetimeIndex(index).sort_values().unique()
    for ticker, fuente in fuentes.items():
        if fuente == "ft" and ft_panel is not None and ticker in ft_panel.columns:
            columnas[ticker] = ft_panel[ticker].reindex(index)
        elif ticker in local.columns:
            columnas[ticker] = local[ticker].reindex(index)
    if not columnas:
        return pd.DataFrame(index=index)
    panel = pd.DataFrame(columnas, index=index).sort_index()
    panel = panel.loc[~panel.index.duplicated(keep="last")]
    return panel


def _overlay_prices(base: pd.DataFrame, extra: pd.DataFrame, skip: set[str] | None = None) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Compatibilidad: ahora delega en fuente única por ticker.

    El comportamiento anterior mezclaba FT y local con ``combine_first``.
    Eso queda prohibido: cada ticker sale entero de FT o entero del CSV.
    """
    skip = skip or set()
    extra_use = extra.drop(columns=[c for c in extra.columns if c in skip], errors="ignore")
    fuentes = elegir_fuente_por_ticker(base, extra_use)
    panel = panel_fuente_unica(base, extra_use, fuentes)
    added = [c for c in panel.columns if c not in base.columns]
    replaced = [c for c, src in fuentes.items() if src == "ft" and c in base.columns]
    return panel, added, replaced


class DatosFTIncompletos(RuntimeError):
    """El camino de producción no encontró precios FT para todos los tickers."""


def load_price_panel(config: QBAAConfig) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, dict]:
    """Panel de retorno total.

    Producción (``fuente_datos='ft'``): solo parquet FT, una fuente por ticker.
    Si falta el directorio o un ``df_1d.parquet``, falla y lista los tickers.
    ``legacy_csv`` queda reservado a la reproducción histórica explícita.
    """
    fuente = str(getattr(config, "fuente_datos", "ft")).strip().lower()
    if fuente == "legacy_csv":
        return _load_price_panel_legacy_csv(config)
    if fuente != "ft":
        raise ValueError(f"fuente_datos desconocida: {config.fuente_datos}")
    return _load_price_panel_ft(config)


def _load_price_panel_ft(config: QBAAConfig) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, dict]:
    ft_root = resolve_ft_data_dir(config.ft_data_dir)
    if ft_root is None or not ft_data_available(ft_root):
        raise DatosFTIncompletos(
            "El camino principal exige FT_DATA_DIR con parquet por ticker. "
            "No hay fallback silencioso a Data/prices.csv. "
            "Para la reproducción histórica use QBAAConfig(fuente_datos='legacy_csv')."
        )
    ft_panel = load_ft_panel(None, ft_root, total_return=config.total_return)
    if ft_panel.empty:
        raise DatosFTIncompletos(f"No hay df_1d.parquet legible en {ft_root}")
    ft_panel = ft_panel.copy()
    ft_panel.columns = [str(c) for c in ft_panel.columns]
    dividend_warnings = list(ft_panel.attrs.get("dividend_warnings", []))
    prices = ft_panel.sort_index()
    prices = prices.loc[~prices.index.duplicated(keep="last")].dropna(how="all")
    market_name = config.market_ticker
    if market_name not in prices.columns:
        raise DatosFTIncompletos(f"Falta df_1d.parquet para el mercado {market_name} en {ft_root}")
    market = prices[market_name].rename(market_name)
    cash = None
    if config.cash_proxy in prices.columns:
        cash = prices[config.cash_proxy].rename(config.cash_proxy)
    fuentes = {str(c): "ft" for c in prices.columns}
    diagnostics = {
        "primary_tickers": sorted(prices.columns.tolist()),
        "supplement_added": [],
        "supplement_completed": [],
        "n_price_tickers": int(prices.shape[1]),
        "price_start": str(prices.index.min().date()) if len(prices) else None,
        "price_end": str(prices.index.max().date()) if len(prices) else None,
        "n_trading_days": int(len(prices)),
        "weekend_rows": int((prices.index.day_of_week >= 5).sum()) if len(prices) else 0,
        "market_source": str(market.name),
        "cash_available": cash is not None,
        "ft_data_dir": str(ft_root),
        "ft_used": True,
        "ft_tickers": sorted(prices.columns.tolist()),
        "price_source": "ft_total_return",
        "price_source_by_ticker": fuentes,
        "price_convention": "single_source_per_ticker",
        "ft_dividend_warnings": dividend_warnings,
        "total_return": bool(config.total_return),
        "fuente_datos": "ft",
    }
    return prices, market, cash, diagnostics


def _load_price_panel_legacy_csv(config: QBAAConfig) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, dict]:
    """Reproducción histórica con los CSV del repositorio. No es producción."""
    primary = _read_primary_prices(config.resolved_prices_csv())
    supplement = _read_supplement(config.resolved_supplement_csv())

    # Panel local: CSV primario y, solo para tickers ausentes, el suplemento.
    # Un ticker presente en prices.csv no se completa fecha a fecha con el suplemento.
    local = primary.copy()
    added = []
    replaced = []
    if not supplement.empty:
        for col in supplement.columns:
            if col in {config.market_ticker, config.benchmark_ticker, "BIL", "IEF", "TIP", "^GSPC"}:
                continue
            if col not in local.columns:
                local[col] = supplement[col].reindex(local.index)
                added.append(col)

    # Camino legado: solo CSV. No se mezcla con parquet FT.
    ft_root = None
    ft_used = False
    ft_tickers: list[str] = []
    ft_panel = pd.DataFrame()
    dividend_warnings: list[str] = []
    fuentes = elegir_fuente_por_ticker(local, None)
    prices = panel_fuente_unica(local, None, fuentes)
    prices = prices.reindex(local.index)
    prices = prices.sort_index()
    prices = prices.loc[~prices.index.duplicated(keep="last")]
    # Solo días hábiles presentes en la fuente. Nunca bfill.
    prices = prices.dropna(how="all")
    replaced = [t for t, src in fuentes.items() if src == "ft" and t in local.columns]

    def _serie_unica(nombre: str) -> pd.Series | None:
        fuente = fuentes.get(nombre)
        if fuente == "ft" and nombre in prices.columns:
            return prices[nombre].rename(nombre)
        if nombre in supplement.columns and (fuente in {None, "local"} or nombre not in local.columns):
            # Mercado y caja viven en el suplemento local cuando no hay FT.
            if ft_used and nombre in (ft_panel.columns if not ft_panel.empty else []):
                return ft_panel[nombre].rename(nombre)
            return supplement[nombre].rename(nombre)
        if nombre in prices.columns:
            return prices[nombre].rename(nombre)
        if nombre in local.columns:
            return local[nombre].rename(nombre)
        return None

    market = _serie_unica(config.market_ticker)
    if market is None:
        market = _serie_unica(config.benchmark_ticker)
        if market is not None:
            market = market.rename(config.market_ticker)
    if market is None:
        # Proxy causal: igual ponderación del universo con precio, usando solo
        # información contemporánea. Se documenta como limitación.
        market = prices.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
        market = (1.0 + market).cumprod().rename("EW_UNIVERSE")

    cash = None
    cash_name = config.cash_proxy if hasattr(config, "cash_proxy") else "BIL"
    cash = _serie_unica(cash_name)
    if cash is None:
        cash = _serie_unica("BIL")

    diagnostics = {
        "primary_tickers": sorted(primary.columns.tolist()),
        "supplement_added": sorted(set(added)),
        "supplement_completed": sorted(set(replaced)),
        "n_price_tickers": int(prices.shape[1]),
        "price_start": str(prices.index.min().date()) if len(prices) else None,
        "price_end": str(prices.index.max().date()) if len(prices) else None,
        "n_trading_days": int(len(prices)),
        "weekend_rows": int((prices.index.day_of_week >= 5).sum()) if len(prices) else 0,
        "market_source": str(market.name),
        "cash_available": cash is not None,
        "ft_data_dir": str(ft_root) if ft_root is not None else None,
        "ft_used": ft_used,
        "ft_tickers": ft_tickers,
        "price_source": "legacy_csv",
        "price_source_by_ticker": fuentes,
        "price_convention": "single_source_per_ticker",
        "ft_dividend_warnings": dividend_warnings,
        "total_return": bool(config.total_return),
        "fuente_datos": "legacy_csv",
        "legacy_note": "Reproducción histórica con Data/prices.csv y el suplemento. No es el camino de producción.",
    }
    return prices, market, cash, diagnostics


def align_calendar(
    prices: pd.DataFrame,
    market: pd.Series,
    cash: pd.Series | None,
    start: str,
    end: str | None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else prices.index.max()
    idx = prices.index.intersection(market.dropna().index)
    idx = idx[(idx >= start_ts) & (idx <= end_ts)]
    prices = prices.reindex(idx)
    market = market.reindex(idx)
    if cash is not None:
        cash = cash.reindex(idx)
    return prices, market, cash


def load_market_data(config: QBAAConfig | None = None) -> MarketData:
    config = config or QBAAConfig()
    prices, market, cash, price_diag = load_price_panel(config)
    fuente = str(getattr(config, "fuente_datos", "ft")).strip().lower()
    if fuente == "legacy_csv":
        from qbaa.proveedor import FactSetSnapshotProvider

        provider = FactSetSnapshotProvider(
            config.resolved_financials_dir(), config.publication_lag_days
        )
    else:
        from qbaa.edgar import listar_tickers_ft
        from qbaa.proveedor import FTEdgarProvider

        ft_root = resolve_ft_data_dir(config.ft_data_dir)
        if ft_root is None or not listar_tickers_ft(ft_root):
            raise DatosFTIncompletos(
                "El camino principal exige fundamentals_edgar.parquet en FT_DATA_DIR. "
                "El snapshot FactSet solo se usa con fuente_datos='legacy_csv'."
            )
        provider = FTEdgarProvider(ft_root, yahoo_lag_days=getattr(config, "yahoo_lag_days", None))
    fundamentals = provider.panel()
    fundamentals_provider = getattr(provider, "nombre", type(provider).__name__)
    prices, market, cash = align_calendar(
        prices, market, cash, config.start_date, config.end_date
    )

    priced = set(prices.columns)
    funded = set(fundamentals.tickers)
    missing_prices = sorted(funded - priced)
    if fuente != "legacy_csv" and missing_prices:
        raise DatosFTIncompletos(
            "Faltan precios FT (df_1d.parquet) para tickers con fundamentales: "
            + ", ".join(missing_prices)
        )
    investable = sorted(priced & funded)
    missing_fundamentals = sorted(priced - funded)

    if fuente == "legacy_csv":
        supplement = _read_supplement(config.resolved_supplement_csv())
        local_aux = supplement.copy() if not supplement.empty else pd.DataFrame(index=prices.index)
        faltan_aux = [col for col in prices.columns if col not in local_aux.columns]
        if faltan_aux:
            local_aux = pd.concat([local_aux.copy(), prices[faltan_aux].copy()], axis=1)
        aux = local_aux.reindex(prices.index)
    else:
        # En producción el panel FT ya es la única fuente, incluidos SPY y mangas.
        aux = prices.copy()
        requeridos = [
            config.market_ticker,
            config.cash_proxy,
            *config.bond_universe,
            *config.sector_universe,
        ]
        faltan_mangas = sorted({t for t in requeridos if t not in prices.columns})
        if faltan_mangas:
            raise DatosFTIncompletos(
                "Faltan df_1d.parquet para mercado o mangas: " + ", ".join(faltan_mangas)
            )

    diagnostics = {
        **price_diag,
        "fundamental_tickers": fundamentals.tickers,
        "investable_tickers": investable,
        "fundamentals_without_adj_close": missing_prices,
        "prices_without_fundamentals": missing_fundamentals,
        "publication_lag_days": config.publication_lag_days,
        "fundamentals_provider": fundamentals_provider,
        "fundamentals_comparison": getattr(fundamentals, "comparison", "previous"),
        "aux_tickers": sorted(aux.columns.tolist()),
        "survivorship_note": (
            "El universo FactSet es estático y corresponde a nombres que "
            "seguían cubiertos hacia 2024. No incluye empresas quebradas, "
            "adquiridas o excluidas antes de esa fecha. El backtest tiene "
            "sesgo de supervivencia."
        ),
    }
    return MarketData(
        prices=prices,
        fundamentals=fundamentals,
        market=market,
        cash=cash,
        diagnostics=diagnostics,
        aux_prices=aux,
    )


def prices_asof_no_bfill(prices: pd.DataFrame) -> pd.DataFrame:
    """Rellena solo hacia adelante (último precio conocido). Nunca bfill."""
    return prices.ffill()


def first_valid_dates(prices: pd.DataFrame) -> pd.Series:
    return prices.apply(lambda s: s.first_valid_index())

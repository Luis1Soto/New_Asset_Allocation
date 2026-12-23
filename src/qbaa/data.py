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


def _overlay_prices(base: pd.DataFrame, extra: pd.DataFrame, skip: set[str] | None = None) -> tuple[pd.DataFrame, list[str], list[str]]:
    prices = base.copy()
    added, completed = [], []
    skip = skip or set()
    if extra.empty:
        return prices, added, completed
    union = prices.index.union(extra.index).sort_values()
    prices = prices.reindex(union)
    extra = extra.reindex(union)
    for col in extra.columns:
        if col in skip:
            continue
        if col not in prices.columns:
            prices[col] = extra[col]
            added.append(col)
        else:
            # FT pisa donde tiene dato; el resto conserva la fuente local.
            prices[col] = extra[col].combine_first(prices[col])
            completed.append(col)
    return prices, added, completed


def load_price_panel(config: QBAAConfig) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, dict]:
    """Construye el panel de retorno total y las series de mercado y caja.

    Si ``ft_data_dir`` o ``FT_DATA_DIR`` apunta a un caché FT legible, se lee
    en solo lectura y se reconstruye total return. Si no, se usa
    ``Data/prices.csv`` más el suplemento local.
    """
    primary = _read_primary_prices(config.resolved_prices_csv())
    supplement = _read_supplement(config.resolved_supplement_csv())

    prices = primary.copy()
    added = []
    replaced = []
    if not supplement.empty:
        for col in supplement.columns:
            if col in {config.market_ticker, config.benchmark_ticker, "BIL", "IEF", "TIP", "^GSPC"}:
                continue
            if col not in prices.columns:
                prices[col] = supplement[col]
                added.append(col)
            else:
                # Completa solo fechas faltantes; no pisa Adj Close ya presente.
                prices[col] = prices[col].combine_first(supplement[col])
                replaced.append(col)

    ft_root = resolve_ft_data_dir(config.ft_data_dir)
    ft_used = False
    ft_tickers: list[str] = []
    if ft_root is not None and ft_data_available(ft_root):
        ft_panel = load_ft_panel(None, ft_root, total_return=config.total_return)
        if not ft_panel.empty:
            prices, ft_added, ft_completed = _overlay_prices(prices, ft_panel)
            added.extend(ft_added)
            replaced.extend(ft_completed)
            ft_used = True
            ft_tickers = sorted(ft_panel.columns.tolist())
            for col in ft_panel.columns:
                if col not in supplement.columns:
                    supplement[col] = ft_panel[col]
                else:
                    supplement[col] = ft_panel[col].combine_first(supplement[col])

    prices = prices.sort_index()
    prices = prices.loc[~prices.index.duplicated(keep="last")]
    # Solo días hábiles presentes en la fuente. Nunca bfill.
    prices = prices.dropna(how="all")

    if config.market_ticker in supplement.columns:
        market = supplement[config.market_ticker].rename(config.market_ticker)
    elif config.market_ticker in prices.columns:
        market = prices[config.market_ticker].rename(config.market_ticker)
    elif config.benchmark_ticker in supplement.columns:
        market = supplement[config.benchmark_ticker].rename(config.market_ticker)
    else:
        # Proxy causal: igual ponderación del universo con precio, usando solo
        # información contemporánea. Se documenta como limitación.
        market = prices.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
        market = (1.0 + market).cumprod().rename("EW_UNIVERSE")

    cash = None
    cash_name = config.cash_proxy if hasattr(config, "cash_proxy") else "BIL"
    if cash_name in supplement.columns:
        cash = supplement[cash_name].rename(cash_name)
    elif cash_name in prices.columns:
        cash = prices[cash_name].rename(cash_name)
    elif "BIL" in supplement.columns:
        cash = supplement["BIL"].rename("BIL")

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
        "price_source": "ft_total_return" if ft_used else "local_adj_close",
        "total_return": bool(config.total_return),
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
    fundamentals = load_fundamentals(
        config.resolved_financials_dir(), config.publication_lag_days
    )
    prices, market, cash = align_calendar(
        prices, market, cash, config.start_date, config.end_date
    )

    priced = set(prices.columns)
    funded = set(fundamentals.tickers)
    investable = sorted(priced & funded)
    missing_prices = sorted(funded - priced)
    missing_fundamentals = sorted(priced - funded)

    supplement = _read_supplement(config.resolved_supplement_csv())
    aux_cols = {}
    for col in list(dict.fromkeys(list(supplement.columns) + list(prices.columns))):
        if col in supplement.columns:
            aux_cols[col] = supplement[col].reindex(prices.index)
        elif col in prices.columns:
            aux_cols[col] = prices[col].reindex(prices.index)
    ft_root = resolve_ft_data_dir(config.ft_data_dir)
    if ft_root is not None and ft_data_available(ft_root):
        ft_panel = load_ft_panel(None, ft_root, total_return=config.total_return)
        for col in ft_panel.columns:
            ft_series = ft_panel[col].reindex(prices.index)
            aux_cols[col] = ft_series.combine_first(aux_cols[col]) if col in aux_cols else ft_series
    aux = pd.DataFrame(aux_cols, index=prices.index)

    diagnostics = {
        **price_diag,
        "fundamental_tickers": fundamentals.tickers,
        "investable_tickers": investable,
        "fundamentals_without_adj_close": missing_prices,
        "prices_without_fundamentals": missing_fundamentals,
        "publication_lag_days": config.publication_lag_days,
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

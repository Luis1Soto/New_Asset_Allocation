"""Construye un caché FT sintético, pequeño y offline, para los tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ACCIONES = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "BRK-B")
MERCADO = ("SPY", "BIL", "IEF", "TIP", "GLD", "DBC", "XLE", "UUP", "XLP", "XLU", "XLV", "SHY")


def _ohlcv(index: pd.DatetimeIndex, close: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": index,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": np.full(len(index), 1000),
        }
    )


def _fundamentales(ticker: str, index_end: pd.Timestamp) -> pd.DataFrame:
    rows = []
    periods = pd.period_range("2017Q1", "2019Q4", freq="Q")
    for i, period in enumerate(periods):
        end = period.end_time.normalize()
        filed = end + pd.Timedelta(days=35)
        if filed > index_end:
            continue
        ni = 2.0 + 0.05 * i + (0.3 if ticker < "DDD" else 0.0)
        values = {
            "net_income": ni,
            "total_assets": 100.0 + i,
            "ocf": ni + 0.8,
            "long_term_debt": 22.0 - 0.1 * i,
            "shares_diluted": 40.0,
            "revenue": 25.0 + 0.4 * i,
            "gross_profit": 9.0 + 0.2 * i,
            "current_assets": 18.0 + 0.1 * i,
            "current_liabilities": 10.0,
        }
        for concept, value in values.items():
            rows.append(
                {
                    "concept": concept,
                    "period_end": end,
                    "period_start": end - pd.Timedelta(days=90),
                    "fiscal_year": int(period.year),
                    "fiscal_period": f"Q{period.quarter}",
                    "form": "10-Q",
                    "accn": f"{ticker}-{concept}-{end.date()}",
                    "tag": concept,
                    "cik": 1000,
                    "value": value,
                    "unit": "USD",
                    "filed": filed,
                    "retrieved": filed,
                }
            )
    return pd.DataFrame(rows)


def construir_ft(root: Path, seed: int = 11) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    index = pd.bdate_range("2017-01-03", "2019-12-31")
    rng = np.random.default_rng(seed)
    market = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, len(index)))
    mret = pd.Series(market, index=index).pct_change().fillna(0.0).to_numpy()
    betas = {
        "AAA": 1.4,
        "BBB": 1.2,
        "CCC": 1.1,
        "DDD": 0.4,
        "EEE": 0.35,
        "FFF": 0.5,
        "BRK-B": 0.8,
        "SPY": 1.0,
        "BIL": 0.02,
        "IEF": 0.1,
        "TIP": 0.12,
        "GLD": 0.05,
        "DBC": 0.2,
        "XLE": 1.1,
        "UUP": -0.1,
        "XLP": 0.5,
        "XLU": 0.4,
        "XLV": 0.6,
        "SHY": 0.03,
    }
    for ticker, beta in betas.items():
        noise = rng.normal(0.0001, 0.004, len(index))
        close = 50 * np.cumprod(1 + beta * mret + noise)
        folder = root / ticker
        folder.mkdir(exist_ok=True)
        _ohlcv(index, close).to_parquet(folder / "df_1d.parquet")
        pd.DataFrame(
            {
                "ticker": [ticker],
                "Date": [index[20]],
                "Dividend_Amount": [0.0],
            }
        ).to_parquet(folder / "dividends.parquet")
        if ticker in ACCIONES:
            _fundamentales(ticker, index.max()).to_parquet(folder / "fundamentals_edgar.parquet")
    return root

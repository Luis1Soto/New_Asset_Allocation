"""Lector de solo lectura del caché local de mercado FT.

Nunca importa código de FT ni escribe en ``FT_DATA_DIR``. Solo lee
``df_1d.parquet``, ``dividends.parquet`` y ``splits.parquet``.

El ``close`` de FT está ajustado por splits, no por dividendos. Con
``total_return=True`` se reconstruye un precio de retorno total
reinvirtiendo ``Dividend_Amount`` en la fecha ex-dividendo.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

NY_TZ = "America/New_York"


def resolve_ft_data_dir(ft_data_dir: str | Path | None = None) -> Path | None:
    """Resuelve el directorio FT. ``None`` si no está configurado o no existe."""
    raw = ft_data_dir if ft_data_dir is not None else os.environ.get("FT_DATA_DIR")
    if raw is None or str(raw).strip() == "":
        return None
    path = Path(raw).expanduser()
    if not path.exists() or not path.is_dir():
        return None
    return path


def ft_data_available(ft_data_dir: str | Path | None = None) -> bool:
    root = resolve_ft_data_dir(ft_data_dir)
    if root is None:
        return False
    return any(p.is_dir() and (p / "df_1d.parquet").exists() for p in root.iterdir())


def list_ft_tickers(ft_data_dir: str | Path | None = None) -> list[str]:
    root = resolve_ft_data_dir(ft_data_dir)
    if root is None:
        return []
    tickers = []
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "df_1d.parquet").exists():
            tickers.append(path.name.upper())
    return tickers


def normalize_ft_timestamps(values: pd.Series | pd.Index | list) -> pd.DatetimeIndex:
    """Normaliza timestamps FT a fechas de sesión en America/New_York, sin tz.

    Acepta ``datetime64[ns]`` naive, timestamps con tz, o ``object`` con
    offsets mixtos ``-04:00`` / ``-05:00``.
    """
    series = pd.Series(values)
    if series.empty:
        return pd.DatetimeIndex([])

    dtype = series.dtype
    tz_aware = isinstance(dtype, pd.DatetimeTZDtype)
    needs_utc = (not pd.api.types.is_datetime64_any_dtype(series)) or tz_aware
    if needs_utc or series.map(lambda x: isinstance(x, str)).any():
        parsed = pd.to_datetime(series, utc=True, errors="coerce")
        parsed = parsed.dt.tz_convert(NY_TZ).dt.tz_localize(None)
    else:
        parsed = pd.to_datetime(series, errors="coerce")
        if getattr(parsed.dt, "tz", None) is not None:
            parsed = parsed.dt.tz_convert(NY_TZ).dt.tz_localize(None)
    return pd.DatetimeIndex(parsed).normalize()


def _read_parquet_readonly(path: Path) -> pd.DataFrame:
    # pandas/pyarrow abren el archivo en modo lectura; no se escribe nada.
    return pd.read_parquet(path)


def _carpeta_ft(ticker: str, ft_data_dir: str | Path) -> Path:
    from qbaa.tickers import alias_de_carpeta

    root = Path(ft_data_dir)
    for nombre in alias_de_carpeta(ticker):
        folder = root / nombre
        if folder.is_dir():
            return folder
    return root / ticker.upper()


def load_ft_ohlcv(ticker: str, ft_data_dir: str | Path) -> pd.DataFrame:
    """Lee ``df_1d.parquet`` y devuelve OHLCV diario limpio."""
    folder = _carpeta_ft(ticker, ft_data_dir)
    path = folder / "df_1d.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}")
    raw = _read_parquet_readonly(path)
    if "timestamp" not in raw.columns or "close" not in raw.columns:
        raise ValueError(f"{path} no tiene columnas timestamp/close")

    frame = raw.copy()
    frame["session"] = normalize_ft_timestamps(frame["timestamp"])
    frame = frame.dropna(subset=["session", "close"])
    frame = frame.sort_values("session")
    frame = frame.drop_duplicates(subset=["session"], keep="last")
    frame = frame.set_index("session")
    cols = [c for c in ["open", "high", "low", "close", "volume"] if c in frame.columns]
    out = frame[cols].apply(pd.to_numeric, errors="coerce")
    out.index.name = "Date"
    return out.sort_index()


def load_ft_dividends(ticker: str, ft_data_dir: str | Path) -> pd.Series:
    path = _carpeta_ft(ticker, ft_data_dir) / "dividends.parquet"
    if not path.exists():
        warnings.warn(
            f"FT no tiene dividends.parquet para {ticker.upper()}; "
            "el retorno total se reconstruye sin dividendos. No se asume en silencio que el activo no paga.",
            UserWarning,
            stacklevel=2,
        )
        return pd.Series(dtype=float, name="Dividend_Amount")
    raw = _read_parquet_readonly(path)
    if raw.empty or "Date" not in raw.columns or "Dividend_Amount" not in raw.columns:
        warnings.warn(
            f"FT dividends.parquet de {ticker.upper()} está vacío o incompleto; "
            "no se imputan dividendos.",
            UserWarning,
            stacklevel=2,
        )
        return pd.Series(dtype=float, name="Dividend_Amount")
    dates = normalize_ft_timestamps(raw["Date"])
    amounts = pd.to_numeric(raw["Dividend_Amount"], errors="coerce").fillna(0.0)
    series = pd.Series(amounts.to_numpy(), index=dates, name="Dividend_Amount")
    series = series.groupby(level=0).sum().sort_index()
    return series


def load_ft_splits(ticker: str, ft_data_dir: str | Path) -> pd.DataFrame:
    """Lee splits si existen. El close de FT ya viene ajustado por split."""
    path = Path(ft_data_dir) / ticker.upper() / "splits.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["ticker", "Date", "Split_Ratio"])
    raw = _read_parquet_readonly(path)
    if raw.empty:
        return pd.DataFrame(columns=["ticker", "Date", "Split_Ratio"])
    out = raw.copy()
    if "Date" in out.columns:
        out["Date"] = normalize_ft_timestamps(out["Date"])
    return out


def reconstruct_total_return(
    close: pd.Series,
    dividends: pd.Series | None = None,
) -> pd.Series:
    """Compone un precio de retorno total.

    En la fecha ex-dividendo ``t``:
    ``r_t = (close_t + div_t) / close_{t-1} - 1``.
    El primer precio se ancla al primer ``close`` observado.
    """
    close = pd.to_numeric(close, errors="coerce").dropna().sort_index()
    close = close[~close.index.duplicated(keep="last")]
    if close.empty:
        return close.rename("total_return")

    div = pd.Series(0.0, index=close.index)
    if dividends is not None and len(dividends) > 0:
        aligned = dividends.copy()
        aligned.index = pd.DatetimeIndex(aligned.index).normalize()
        aligned = aligned.groupby(level=0).sum()
        div = div.add(aligned.reindex(close.index).fillna(0.0), fill_value=0.0)

    prev = close.shift(1)
    rets = (close + div) / prev - 1.0
    rets.iloc[0] = 0.0
    # Si un close previo es 0 o NaN, no inventar retorno.
    rets = rets.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    wealth = (1.0 + rets).cumprod()
    tr = wealth * float(close.iloc[0])
    tr.name = close.name or "total_return"
    return tr


def load_ft_price_series(
    ticker: str,
    ft_data_dir: str | Path,
    total_return: bool = True,
) -> pd.Series:
    ohlcv = load_ft_ohlcv(ticker, ft_data_dir)
    close = ohlcv["close"].astype(float)
    close.name = ticker.upper()
    if not total_return:
        return close
    dividends = load_ft_dividends(ticker, ft_data_dir)
    tr = reconstruct_total_return(close, dividends)
    tr.name = ticker.upper()
    return tr


def load_ft_panel(
    tickers: list[str] | None,
    ft_data_dir: str | Path | None = None,
    total_return: bool = True,
) -> pd.DataFrame:
    """Carga un panel de precios FT. Omite tickers ausentes; no escribe nada."""
    root = resolve_ft_data_dir(ft_data_dir)
    if root is None:
        return pd.DataFrame()
    wanted = [t.upper() for t in (tickers or list_ft_tickers(root))]
    series = {}
    missing_div = []
    for ticker in wanted:
        folder = root / ticker
        if not (folder / "df_1d.parquet").exists():
            continue
        if total_return and not (folder / "dividends.parquet").exists():
            missing_div.append(ticker)
        series[ticker] = load_ft_price_series(ticker, root, total_return=total_return)
    if not series:
        return pd.DataFrame()
    panel = pd.DataFrame(series).sort_index()
    panel = panel.loc[~panel.index.duplicated(keep="last")]
    panel.attrs["dividend_warnings"] = missing_div
    return panel

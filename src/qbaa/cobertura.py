"""Cobertura del caché FT para los tickers que QBAA necesita.

No descarga nada. Solo informa qué carpetas o archivos faltan, resolviendo
alias como BRK-B / BRK.B / BRKB.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from qbaa.ft_data import resolve_ft_data_dir
from qbaa.tickers import TICKERS_RESERVADOS, alias_de_carpeta, normalizar_ticker

ARCHIVOS = ("df_1d.parquet", "dividends.parquet", "fundamentals_edgar.parquet")
MANGAS_Y_MERCADO = tuple(sorted(t for t in TICKERS_RESERVADOS if t not in {"CASH", "^GSPC"}))


def carpeta_ticker(ft_data_dir: str | Path, ticker: str) -> Path | None:
    root = Path(ft_data_dir)
    for nombre in alias_de_carpeta(ticker):
        path = root / nombre
        if path.is_dir():
            return path
    return None


def verificar_cobertura(
    ft_data_dir: str | Path,
    tickers: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Una fila por ticker canónico con presencia de precio, dividendo y EDGAR."""
    root = resolve_ft_data_dir(ft_data_dir)
    if root is None:
        raise FileNotFoundError(f"No hay directorio FT legible: {ft_data_dir}")
    pedidos = [normalizar_ticker(t) for t in (tickers or [])]
    if not pedidos:
        pedidos = sorted({normalizar_ticker(p.name) for p in root.iterdir() if p.is_dir()})
    filas = []
    for ticker in pedidos:
        folder = carpeta_ticker(root, ticker)
        fila = {
            "ticker": ticker,
            "carpeta": None if folder is None else folder.name,
            "df_1d": bool(folder and (folder / "df_1d.parquet").exists()),
            "dividends": bool(folder and (folder / "dividends.parquet").exists()),
            "fundamentals_edgar": bool(folder and (folder / "fundamentals_edgar.parquet").exists()),
        }
        fila["completo_precios"] = fila["df_1d"]
        filas.append(fila)
    return pd.DataFrame(filas)


def faltantes(cobertura: pd.DataFrame, columna: str = "df_1d") -> list[str]:
    if cobertura.empty:
        return []
    return cobertura.loc[~cobertura[columna], "ticker"].tolist()

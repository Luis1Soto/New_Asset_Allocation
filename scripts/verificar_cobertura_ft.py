#!/usr/bin/env python3
"""Informa qué tickers de QBAA no están completos en el caché FT."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qbaa.cobertura import MANGAS_Y_MERCADO, faltantes, verificar_cobertura
from qbaa.config import QBAAConfig
from qbaa.data import load_fundamentals
from qbaa.tickers import universo_invertible


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifica cobertura FT para QBAA.")
    parser.add_argument("--ft-dir", default=None, help="Directorio FT/data. Si se omite, usa FT_DATA_DIR.")
    args = parser.parse_args()
    ft_dir = args.ft_dir
    # El universo de referencia del snapshot legado solo sirve para listar nombres.
    # No se usa como fuente de producción.
    legacy = load_fundamentals(QBAAConfig().resolved_financials_dir(), 90)
    tickers = universo_invertible(legacy.tickers) + list(MANGAS_Y_MERCADO)
    tabla = verificar_cobertura(ft_dir, tickers)
    print(tabla.to_string(index=False))
    print("\nSin df_1d.parquet:", faltantes(tabla, "df_1d"))
    print("Sin dividends.parquet:", faltantes(tabla, "dividends"))
    print("Sin fundamentals_edgar.parquet:", faltantes(tabla, "fundamentals_edgar"))
    if faltantes(tabla, "df_1d"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

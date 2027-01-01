"""Cobertura FT, alias y universo point-in-time."""

from __future__ import annotations

import pandas as pd

from qbaa.cobertura import faltantes, verificar_cobertura
from qbaa.config import QBAAConfig
from qbaa.data import DatosFTIncompletos, load_market_data
from qbaa.universo_pit import MembershipUniverseProvider, StaticUniverseProvider


def test_cobertura_detecta_alias_y_faltantes(ft_fixture_dir):
    tabla = verificar_cobertura(ft_fixture_dir, ["BRK.B", "SPY", "NOPE"])
    por_ticker = tabla.set_index("ticker")
    assert bool(por_ticker.loc["BRK-B", "df_1d"])
    assert bool(por_ticker.loc["SPY", "dividends"])
    assert "NOPE" in faltantes(tabla, "df_1d")
    assert "NOPE" in faltantes(tabla, "fundamentals_edgar")


def test_produccion_lista_tickers_sin_precio(ft_fixture_dir):
    # Quitar una manga obliga a fallar con el ticker en el mensaje.
    objetivo = ft_fixture_dir / "SHY" / "df_1d.parquet"
    backup = objetivo.read_bytes()
    objetivo.unlink()
    try:
        try:
            load_market_data(
                QBAAConfig(
                    ft_data_dir=ft_fixture_dir,
                    start_date="2018-01-02",
                    end_date="2019-12-31",
                )
            )
        except DatosFTIncompletos as exc:
            assert "SHY" in str(exc)
        else:
            raise AssertionError("debía fallar por SHY ausente")
    finally:
        objetivo.write_bytes(backup)


def test_universo_estatico_y_membresia():
    static = StaticUniverseProvider(["BRK.B", "SPY", "AAA"])
    assert static.universo(pd.Timestamp("2020-01-02")) == ["AAA", "BRK-B"]

    tabla = pd.DataFrame(
        [
            {"ticker": "AAA", "start_date": "2018-01-01", "end_date": "2019-06-30"},
            {"ticker": "BBB", "start_date": "2019-01-01", "end_date": None},
            {"ticker": "SPY", "start_date": "2010-01-01", "end_date": None},
        ]
    )
    pit = MembershipUniverseProvider(tabla)
    assert pit.universo(pd.Timestamp("2018-06-01")) == ["AAA"]
    assert pit.universo(pd.Timestamp("2019-03-01")) == ["AAA", "BBB"]
    assert pit.universo(pd.Timestamp("2019-07-01")) == ["BBB"]

"""Universo invertible point-in-time.

El snapshot FactSet es una lista estática de supervivientes hacia 2024.
Para quitar el sesgo de supervivencia hace falta una tabla histórica de
pertenencia. Este módulo no inventa esa tabla: solo define el contrato y
dos implementaciones, una estática (legado) y otra que lee una membresía
ya existente con columnas ``ticker, start_date, end_date``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

from qbaa.tickers import normalizar_ticker, universo_invertible


@runtime_checkable
class UniverseProvider(Protocol):
    def universo(self, fecha: pd.Timestamp) -> list[str]:
        """Tickers invertibles conocidos en ``fecha``."""


class StaticUniverseProvider:
    """Lista fija. Reproduce el universo legado y queda sesgada por supervivencia."""

    def __init__(self, tickers: list[str] | tuple[str, ...]):
        self._tickers = universo_invertible(tickers)

    def universo(self, fecha: pd.Timestamp) -> list[str]:
        return list(self._tickers)


class MembershipUniverseProvider:
    """Membresía histórica. ``end_date`` vacío significa que sigue vigente.

    Un nombre entra si ``start_date <= fecha`` y (``end_date`` es nulo o
    ``fecha <= end_date``). No se rellena ninguna fila que no venga en la tabla.
    """

    def __init__(self, membership: pd.DataFrame | str | Path):
        if isinstance(membership, (str, Path)):
            path = Path(membership)
            if path.suffix.lower() == ".parquet":
                frame = pd.read_parquet(path)
            else:
                frame = pd.read_csv(path)
        else:
            frame = membership.copy()
        required = {"ticker", "start_date"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"La membresía no tiene columnas {sorted(missing)}")
        frame = frame.copy()
        frame["ticker"] = frame["ticker"].map(normalizar_ticker)
        frame["start_date"] = pd.to_datetime(frame["start_date"])
        if "end_date" in frame.columns:
            frame["end_date"] = pd.to_datetime(frame["end_date"])
        else:
            frame["end_date"] = pd.NaT
        self.membership = frame

    def universo(self, fecha: pd.Timestamp) -> list[str]:
        fecha = pd.Timestamp(fecha)
        vigente = self.membership["start_date"] <= fecha
        abierto = self.membership["end_date"].isna() | (self.membership["end_date"] >= fecha)
        tickers = self.membership.loc[vigente & abierto, "ticker"].tolist()
        return universo_invertible(tickers)

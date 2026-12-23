"""Calendarios de régimen y rebalanceo alineados a días hábiles."""

from __future__ import annotations

import pandas as pd

FREQ_MONTHS = {"1M": 1, "2M": 2, "3M": 3, "6M": 6}
SUPPORTED_FREQS = ("2W", "1M", "2M", "3M", "6M")


def normalize_freq(freq: str) -> str:
    key = str(freq).strip().upper()
    if key not in SUPPORTED_FREQS:
        raise ValueError(f"Frecuencia no soportada: {freq}. Use {SUPPORTED_FREQS}")
    return key


def _snap_to_trading_day(index: pd.DatetimeIndex, date: pd.Timestamp) -> pd.Timestamp | None:
    loc = index[index >= date]
    if len(loc) == 0:
        return None
    return pd.Timestamp(loc[0])


def _shift_trading_days(index: pd.DatetimeIndex, date: pd.Timestamp, offset: int) -> pd.Timestamp | None:
    if offset == 0:
        return date if date in index else _snap_to_trading_day(index, date)
    pos = index.get_indexer([date])[0]
    if pos < 0:
        snapped = _snap_to_trading_day(index, date)
        if snapped is None:
            return None
        pos = int(index.get_indexer([snapped])[0])
    new_pos = pos + int(offset)
    if new_pos < 0 or new_pos >= len(index):
        return None
    return pd.Timestamp(index[new_pos])


def schedule_dates(
    index: pd.DatetimeIndex,
    freq: str,
    start: pd.Timestamp,
    end: pd.Timestamp | None = None,
    offset_days: int = 0,
) -> list[pd.Timestamp]:
    """Fechas de evento alineadas al calendario hábil.

    ``2W`` avanza 10 sesiones. ``1M``/``2M``/``3M``/``6M`` avanzan meses
    calendario y se anclan a la primera sesión en o después de esa fecha.
    ``offset_days`` desplaza cada fecha N días hábiles (timing luck).
    """
    freq = normalize_freq(freq)
    index = pd.DatetimeIndex(index).sort_values().unique()
    if len(index) == 0:
        return []
    end = pd.Timestamp(end) if end is not None else pd.Timestamp(index.max())
    start = pd.Timestamp(start)
    dates: list[pd.Timestamp] = []

    if freq == "2W":
        first = _snap_to_trading_day(index, start)
        if first is None:
            return []
        pos = int(index.get_indexer([first])[0])
        while pos < len(index) and index[pos] <= end:
            dates.append(pd.Timestamp(index[pos]))
            pos += 10
    else:
        step = FREQ_MONTHS[freq]
        current = start
        while current <= end:
            snapped = _snap_to_trading_day(index, current)
            if snapped is None or snapped > end:
                break
            dates.append(snapped)
            current = current + pd.DateOffset(months=step)

    shifted: list[pd.Timestamp] = []
    for date in dates:
        moved = _shift_trading_days(index, date, offset_days)
        if moved is None or moved > end:
            continue
        if not shifted or moved != shifted[-1]:
            shifted.append(moved)
    return shifted


def union_event_dates(*schedules: list[pd.Timestamp]) -> list[pd.Timestamp]:
    merged = sorted({pd.Timestamp(d) for sched in schedules for d in sched})
    return merged

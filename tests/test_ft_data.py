"""Lector FT de solo lectura: TZ mixta, deduplicación y total return."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qbaa.data import load_market_data
from qbaa.config import QBAAConfig
from qbaa.ft_data import (
    ft_data_available,
    load_ft_ohlcv,
    load_ft_price_series,
    normalize_ft_timestamps,
    reconstruct_total_return,
    resolve_ft_data_dir,
)


def _write_ticker(root: Path, ticker: str, timestamps, closes, dividends=None):
    folder = root / ticker
    folder.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000] * len(closes),
        }
    )
    frame.to_parquet(folder / "df_1d.parquet")
    if dividends is not None:
        dividends.to_parquet(folder / "dividends.parquet")
    return folder


def test_normalize_mixed_utc_offsets_and_ny_tz():
    mixed = pd.Series(
        [
            "2020-01-02 16:00:00-05:00",
            "2020-07-01 16:00:00-04:00",
            pd.Timestamp("2020-03-09 16:00:00", tz="America/New_York"),
        ]
    )
    out = normalize_ft_timestamps(mixed)
    assert list(out) == [
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-07-01"),
        pd.Timestamp("2020-03-09"),
    ]
    assert out.tz is None


def test_ohlcv_deduplicates_keeping_last(tmp_path: Path):
    stamps = [
        "2021-01-04 16:00:00-05:00",
        "2021-01-04 16:30:00-05:00",
        "2021-01-05 16:00:00-05:00",
    ]
    _write_ticker(tmp_path, "SPY", stamps, [100.0, 101.5, 102.0])
    ohlcv = load_ft_ohlcv("SPY", tmp_path)
    assert list(ohlcv.index) == [pd.Timestamp("2021-01-04"), pd.Timestamp("2021-01-05")]
    assert float(ohlcv.loc[pd.Timestamp("2021-01-04"), "close"]) == 101.5


def test_total_return_compounds_dividend_on_ex_date():
    idx = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06"])
    close = pd.Series([100.0, 100.0, 101.0], index=idx, name="BIL")
    dividends = pd.Series([0.0, 1.0, 0.0], index=idx)
    tr = reconstruct_total_return(close, dividends)
    # r_2021-01-05 = (100 + 1) / 100 - 1 = 0.01
    # r_2021-01-06 = (101 + 0) / 100 - 1 = 0.01
    expected = pd.Series([100.0, 101.0, 102.01], index=idx)
    pd.testing.assert_series_equal(tr, expected, check_names=False)


def test_load_ft_price_series_uses_dividends(tmp_path: Path):
    stamps = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06"])
    div = pd.DataFrame(
        {
            "ticker": ["BIL"],
            "Date": pd.to_datetime(["2021-01-05"]).tz_localize("America/New_York"),
            "Dividend_Amount": [1.0],
        }
    )
    # one dividend row is enough; RangeIndex like the verified schema
    div = div.reset_index(drop=True)
    _write_ticker(tmp_path, "BIL", stamps, [100.0, 100.0, 101.0], dividends=div)
    raw = load_ft_price_series("BIL", tmp_path, total_return=False)
    tr = load_ft_price_series("BIL", tmp_path, total_return=True)
    assert float(raw.iloc[-1]) == 101.0
    assert np.isclose(float(tr.iloc[-1]), 102.01)


def test_missing_ft_dir_fails_on_production_path(monkeypatch):
    from qbaa.data import DatosFTIncompletos

    monkeypatch.delenv("FT_DATA_DIR", raising=False)
    assert resolve_ft_data_dir(None) is None
    assert ft_data_available(None) is False
    try:
        load_market_data(QBAAConfig(ft_data_dir="/path/that/does/not/exist"))
    except DatosFTIncompletos as exc:
        assert "FT_DATA_DIR" in str(exc)
        assert "legacy_csv" in str(exc)
    else:
        raise AssertionError("el camino principal no debe caer a los CSV")


def test_legacy_csv_path_is_explicit(monkeypatch):
    monkeypatch.delenv("FT_DATA_DIR", raising=False)
    data = load_market_data(QBAAConfig(fuente_datos="legacy_csv", start_date="2018-01-02", end_date="2018-03-01"))
    assert data.diagnostics["price_source"] == "legacy_csv"
    assert data.diagnostics["fundamentals_provider"] == "FactSetSnapshotProvider"
    assert "AAPL" in data.prices.columns


def test_ft_overlay_is_read_only(tmp_path: Path):
    stamps = pd.bdate_range("2020-01-02", periods=5)
    _write_ticker(tmp_path, "SPY", stamps, [100, 101, 102, 103, 104])
    before = {p: p.stat().st_mtime for p in tmp_path.rglob("*") if p.is_file()}
    series = load_ft_price_series("SPY", tmp_path, total_return=True)
    after = {p: p.stat().st_mtime for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after
    assert len(series) == 5

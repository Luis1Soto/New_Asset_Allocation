from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))


@pytest.fixture(scope="session")
def ft_fixture_dir(tmp_path_factory) -> Path:
    from fixtures.construir_ft import construir_ft

    root = tmp_path_factory.mktemp("ft_data")
    return construir_ft(root)


@pytest.fixture
def trading_index() -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=320)


@pytest.fixture
def synthetic_prices(trading_index: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = len(trading_index)
    market = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    high_beta = 100 * np.cumprod(1 + 1.4 * np.diff(market, prepend=market[0]) / np.concatenate([[market[0]], market[:-1]]) + rng.normal(0, 0.004, n))
    # rebuild high/low beta more cleanly
    mret = pd.Series(market, index=trading_index).pct_change().fillna(0.0)
    low = 100 * np.cumprod(1 + 0.3 * mret + rng.normal(0, 0.003, n))
    high = 100 * np.cumprod(1 + 1.5 * mret + rng.normal(0, 0.003, n))
    mid = 100 * np.cumprod(1 + 0.9 * mret + rng.normal(0, 0.003, n))
    return pd.DataFrame({"LOW": low, "MID": mid, "HIGH": high, "SPY": market}, index=trading_index)

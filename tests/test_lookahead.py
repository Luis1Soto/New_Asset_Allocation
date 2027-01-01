"""Pruebas de causalidad: beta rolling y rezago de publicación."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qbaa.data import parse_factset_period
from qbaa.piotroski import latest_two_reports
from qbaa.universe import rolling_beta
from helpers import make_fundamental_panel


def test_rolling_beta_ignores_future_prices(synthetic_prices):
    rets = synthetic_prices[["LOW", "HIGH"]].pct_change()
    market = synthetic_prices["SPY"].pct_change()
    betas = rolling_beta(rets, market, window=60, min_obs=40)
    asof = betas.index[120]
    before = betas.loc[asof].copy()

    mutated = synthetic_prices.copy()
    mutated.loc[mutated.index > asof, ["LOW", "HIGH", "SPY"]] *= 3.0
    rets2 = mutated[["LOW", "HIGH"]].pct_change()
    market2 = mutated["SPY"].pct_change()
    betas2 = rolling_beta(rets2, market2, window=60, min_obs=40)
    after = betas2.loc[asof]
    pd.testing.assert_series_equal(before, after, check_names=False)


def test_rolling_beta_changes_when_past_changes(synthetic_prices):
    rets = synthetic_prices[["HIGH"]].pct_change()
    market = synthetic_prices["SPY"].pct_change()
    betas = rolling_beta(rets, market, window=60, min_obs=40)
    asof = betas.index[120]
    mutated = synthetic_prices.copy()
    mutated.loc[mutated.index[80], "HIGH"] *= 1.5
    betas2 = rolling_beta(mutated[["HIGH"]].pct_change(), market, window=60, min_obs=40)
    assert not np.isclose(betas.loc[asof, "HIGH"], betas2.loc[asof, "HIGH"])


def test_publication_lag_blocks_unreleased_quarter():
    panel = make_fundamental_panel(90)
    # 2020-03-31 + 90d = 2020-06-29. El 1 de junio todavía no está publicado.
    current, prior, period_end, available = latest_two_reports(
        panel, "AAA", pd.Timestamp("2020-06-01")
    )
    assert period_end == pd.Timestamp("2019-12-31")
    assert available == pd.Timestamp("2019-12-31") + pd.Timedelta(days=90)
    assert prior is None

    current, prior, period_end, available = latest_two_reports(
        panel, "AAA", pd.Timestamp("2020-06-29")
    )
    assert period_end == pd.Timestamp("2020-03-31")
    assert prior is not None


def test_zero_lag_would_use_period_end_immediately():
    panel = make_fundamental_panel(0)
    _, _, period_end, _ = latest_two_reports(panel, "AAA", pd.Timestamp("2020-03-31"))
    assert period_end == pd.Timestamp("2020-03-31")


def test_stale_reports_are_discarded():
    panel = make_fundamental_panel(90)
    # El último periodo del fixture es 2020-06-30. A 450 días sigue vivo;
    # a más de 450 días se descarta y no hay score usable.
    current, prior, period_end, _ = latest_two_reports(
        panel, "AAA", pd.Timestamp("2021-09-01"), max_report_age_days=450
    )
    assert period_end == pd.Timestamp("2020-06-30")
    assert current is not None and prior is not None

    current, prior, period_end, available = latest_two_reports(
        panel, "AAA", pd.Timestamp("2022-01-15"), max_report_age_days=450
    )
    assert current is None and prior is None
    assert period_end is None and available is None

    # Sin tope se conserva el comportamiento anterior: el reporte viejo sigue.
    _, _, period_end_open, _ = latest_two_reports(
        panel, "AAA", pd.Timestamp("2022-01-15"), max_report_age_days=None
    )
    assert period_end_open == pd.Timestamp("2020-06-30")


def test_parse_factset_period_month_end():
    assert parse_factset_period("JUN '24") == pd.Timestamp("2024-06-30")
    assert parse_factset_period("FEB '20") == pd.Timestamp("2020-02-29")
    assert parse_factset_period("SEP '99") == pd.Timestamp("1999-09-30")

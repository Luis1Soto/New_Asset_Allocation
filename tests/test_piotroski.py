"""Piotroski: criterios intertemporales, empates y fixture sintético."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qbaa.piotroski import rank_piotroski, score_snapshot, score_ticker
from helpers import make_fundamental_panel


def test_legacy_nproll_on_scalar_does_not_detect_improvement():
    current = 1.5
    rolled = np.roll(current, shift=1)
    # np.roll sobre un escalar 0-d o un valor único no produce el periodo previo.
    assert rolled == current or np.asarray(rolled).shape == ()


def test_intertemporal_criteria_trigger_on_improvement():
    current = pd.Series(
        {
            "Return on Assets": 0.12,
            "Cash Flow per Share": 2.0,
            "EPS (diluted)": 1.0,
            "LT Debt/Total Assets": 0.20,
            "Current Ratio (x)": 1.8,
            "Total Shares Outstanding  (M)": 100.0,
            "Gross Margin": 45.0,
            "Asset Turnover (x)": 1.1,
        }
    )
    prior = pd.Series(
        {
            "Return on Assets": 0.08,
            "Cash Flow per Share": 1.5,
            "EPS (diluted)": 0.9,
            "LT Debt/Total Assets": 0.30,
            "Current Ratio (x)": 1.4,
            "Total Shares Outstanding  (M)": 100.0,
            "Gross Margin": 40.0,
            "Asset Turnover (x)": 1.0,
        }
    )
    score, flags, n_available = score_snapshot(current, prior)
    assert n_available == 9
    assert score == 9
    assert flags["delta_roa_positive"] == 1.0
    assert flags["delta_current_ratio_positive"] == 1.0
    assert flags["delta_leverage_negative"] == 1.0
    assert flags["no_equity_issuance"] == 1.0
    assert flags["delta_gross_margin_positive"] == 1.0
    assert flags["delta_asset_turnover_positive"] == 1.0
    assert flags["accrual_quality"] == 1.0


def test_intertemporal_criteria_fail_when_deteriorating():
    current = pd.Series(
        {
            "Return on Assets": 0.05,
            "Cash Flow per Share": 0.4,
            "EPS (diluted)": 0.8,
            "LT Debt/Total Assets": 0.40,
            "Current Ratio (x)": 1.1,
            "Total Shares Outstanding  (M)": 120.0,
            "Gross Margin": 30.0,
            "Asset Turnover (x)": 0.7,
        }
    )
    prior = pd.Series(
        {
            "Return on Assets": 0.09,
            "Cash Flow per Share": 1.0,
            "EPS (diluted)": 0.7,
            "LT Debt/Total Assets": 0.25,
            "Current Ratio (x)": 1.5,
            "Total Shares Outstanding  (M)": 100.0,
            "Gross Margin": 35.0,
            "Asset Turnover (x)": 0.9,
        }
    )
    score, flags, n_available = score_snapshot(current, prior)
    assert n_available == 9
    assert flags["roa_positive"] == 1.0
    assert flags["cfo_positive"] == 1.0
    assert flags["delta_roa_positive"] == 0.0
    assert flags["accrual_quality"] == 0.0
    assert flags["delta_leverage_negative"] == 0.0
    assert flags["delta_current_ratio_positive"] == 0.0
    assert flags["no_equity_issuance"] == 0.0
    assert flags["delta_gross_margin_positive"] == 0.0
    assert flags["delta_asset_turnover_positive"] == 0.0
    assert score == 2


def test_score_ticker_matches_expected_fixture():
    panel = make_fundamental_panel(90)
    result = score_ticker(panel, "AAA", pd.Timestamp("2020-10-15"), min_criteria=6)
    assert result is not None
    assert result.period_end == pd.Timestamp("2020-06-30")
    assert result.prior_period_end == pd.Timestamp("2020-03-31")
    # ROA 3>0, CFO 1.5>0, dROA 3>2, CFO 1.5>EPS 1.0, leverage baja,
    # current ratio sube, shares iguales, GM sube, AT sube.
    assert result.score == 9


def test_tie_break_is_deterministic_by_roa_then_ticker():
    rows = []
    for ticker, roa in [("BBB", 0.10), ("AAA", 0.10), ("CCC", 0.20)]:
        for period, scale in [(pd.Timestamp("2019-12-31"), 1.0), (pd.Timestamp("2020-03-31"), 1.1)]:
            base = {
                "ticker": ticker,
                "period_end": period,
                "available_date": period + pd.Timedelta(days=90),
            }
            values = {
                "Return on Assets": roa * scale,
                "Cash Flow per Share": 2.0,
                "EPS (diluted)": 1.0,
                "LT Debt/Total Assets": 0.2,
                "Current Ratio (x)": 1.5,
                "Total Shares Outstanding  (M)": 50.0,
                "Gross Margin": 40.0,
                "Asset Turnover (x)": 1.0,
            }
            for ratio, value in values.items():
                rows.append({**base, "ratio": ratio, "value": value})
    from qbaa.data import FundamentalPanel

    panel = FundamentalPanel(long=pd.DataFrame(rows), tickers=["AAA", "BBB", "CCC"], coverage=pd.DataFrame())
    ranked = rank_piotroski(panel, ["BBB", "AAA", "CCC"], pd.Timestamp("2020-07-15"), top_n=2)
    assert ranked["ticker"].tolist()[:3] == ["CCC", "AAA", "BBB"]
    assert ranked.loc[ranked["selected"], "ticker"].tolist() == ["CCC", "AAA"]

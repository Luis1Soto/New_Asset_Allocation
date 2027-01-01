from __future__ import annotations

import pandas as pd

from qbaa.data import FundamentalPanel


def make_fundamental_panel(lag_days: int = 90) -> FundamentalPanel:
    rows = []
    periods = [
        (pd.Timestamp("2019-12-31"), 1.0),
        (pd.Timestamp("2020-03-31"), 2.0),
        (pd.Timestamp("2020-06-30"), 3.0),
    ]
    for period_end, value in periods:
        available = period_end + pd.Timedelta(days=lag_days)
        values = {
            "Return on Assets": value,
            "Cash Flow per Share": 1.5,
            "EPS (diluted)": 1.0,
            "LT Debt/Total Assets": 0.4 - 0.01 * value,
            "Current Ratio (x)": 1.0 + 0.1 * value,
            "Total Shares Outstanding  (M)": 100.0,
            "Gross Margin": 40.0 + value,
            "Asset Turnover (x)": 0.8 + 0.05 * value,
        }
        for ratio, ratio_value in values.items():
            rows.append(
                {
                    "ticker": "AAA",
                    "ratio": ratio,
                    "period_end": period_end,
                    "available_date": available,
                    "value": ratio_value,
                }
            )
    long = pd.DataFrame(rows)
    coverage = pd.DataFrame([{"ticker": "AAA"}])
    return FundamentalPanel(long=long, tickers=["AAA"], coverage=coverage)

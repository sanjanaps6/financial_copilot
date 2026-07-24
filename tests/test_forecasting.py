"""Forecasting core tests."""

import numpy as np
import pandas as pd

from modules.forecasting import forecast_expenses


def _year_df(monthly_expense=10000, n_months=12, year=2021):
    rows = []
    for m in range(1, n_months + 1):
        # a few expense rows per month summing ~monthly_expense
        for k in range(5):
            rows.append({"date": pd.Timestamp(year, m, 3 + k),
                         "category": ["Food", "Rent", "Misc"][k % 3],
                         "amount": monthly_expense / 5,
                         "transaction_type": "Expense"})
        rows.append({"date": pd.Timestamp(year, m, 1), "category": "Salary",
                     "amount": 40000, "transaction_type": "Income"})
    return pd.DataFrame(rows)


def test_forecast_shape_and_horizon():
    fc = forecast_expenses(_year_df(), horizon=3)
    assert len(fc["history"]) == 12
    assert len(fc["forecast"]) == 3
    assert fc["next_month_total"] > 0
    assert fc["by_category_next"]                       # non-empty
    # forecast months follow the history
    assert fc["forecast"][0]["month"] == "2022-01"


def test_forecast_tracks_flat_series():
    """A flat ~10k/month series should forecast near 10k, not wild values."""
    fc = forecast_expenses(_year_df(monthly_expense=10000), horizon=1)
    assert 7000 <= fc["next_month_total"] <= 13000


def test_forecast_empty():
    fc = forecast_expenses(pd.DataFrame(
        columns=["date", "category", "amount", "transaction_type"]), horizon=3)
    assert fc["history"] == [] and fc["next_month_total"] == 0.0

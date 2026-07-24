"""
forecasting.py  ·  GenAI Financial Analyst Copilot
==================================================
Lightweight expense forecasting (pure pandas/numpy — no heavy dependencies,
so it always builds in Docker).

Method: aggregate expenses into a monthly series, then blend
  (a) a linear trend (least-squares slope over the months), and
  (b) a recent seasonal average (mean of the last few months),
falling back to the overall mean when there is little history. Per-category
next-month predictions use each category's recent average.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _monthly_expense_series(df: pd.DataFrame) -> pd.Series:
    exp = df[df["transaction_type"] == "Expense"].copy()
    if exp.empty:
        return pd.Series(dtype=float)
    exp["date"] = pd.to_datetime(exp["date"])
    exp["amt"] = exp["amount"].abs()
    s = exp.groupby(pd.Grouper(key="date", freq="MS"))["amt"].sum()
    return s.astype(float)


def _blended_forecast(values: np.ndarray, horizon: int) -> list[float]:
    """Blend a linear trend with the recent mean; clamp to non-negative."""
    n = len(values)
    if n == 0:
        return [0.0] * horizon
    if n == 1:
        return [float(values[-1])] * horizon

    x = np.arange(n)
    slope, intercept = np.polyfit(x, values, 1)          # least-squares line
    recent_mean = float(values[-min(3, n):].mean())
    out = []
    for h in range(1, horizon + 1):
        trend_pred = slope * (n - 1 + h) + intercept
        pred = 0.5 * trend_pred + 0.5 * recent_mean       # blend
        out.append(max(0.0, float(pred)))
    return out


def forecast_expenses(df: pd.DataFrame, horizon: int = 3) -> dict:
    """
    Returns:
      history          : [{month, expense}]  monthly expense totals
      forecast         : [{month, expense}]  next `horizon` months (predicted)
      by_category_next : [{category, predicted}]  next-month per category
      next_month_total : float
      method           : short description
    """
    series = _monthly_expense_series(df)
    if series.empty:
        return {"history": [], "forecast": [], "by_category_next": [],
                "next_month_total": 0.0, "method": "no data"}

    values = series.values
    months = list(series.index)

    # per-category next-month = recent mean of last up-to-3 months
    exp = df[df["transaction_type"] == "Expense"].copy()
    exp["date"] = pd.to_datetime(exp["date"])
    exp["amt"] = exp["amount"].abs()
    cat_month = (exp.groupby([pd.Grouper(key="date", freq="MS"), "category"])["amt"]
                    .sum().unstack(fill_value=0.0))
    by_category_next = []
    for cat in cat_month.columns:
        col = cat_month[cat].values
        pred = float(col[-min(3, len(col)):].mean())
        if pred > 0:
            by_category_next.append({"category": str(cat), "predicted": round(pred, 2)})
    by_category_next.sort(key=lambda r: r["predicted"], reverse=True)

    total_fc = _blended_forecast(values, horizon)
    next_month_total = round(sum(r["predicted"] for r in by_category_next), 2)
    if next_month_total > 0:
        total_fc[0] = next_month_total                    # keep month-1 consistent

    # label future months
    future_months = pd.date_range(months[-1], periods=horizon + 1, freq="MS")[1:]

    method = "trend + seasonal average" if len(values) >= 3 else "recent average"
    return {
        "history": [{"month": m.strftime("%Y-%m"), "expense": round(float(v), 2)}
                    for m, v in zip(months, values)],
        "forecast": [{"month": m.strftime("%Y-%m"), "expense": round(float(v), 2)}
                     for m, v in zip(future_months, total_fc)],
        "by_category_next": by_category_next[:8],
        "next_month_total": next_month_total or round(float(total_fc[0]), 2),
        "method": method,
    }

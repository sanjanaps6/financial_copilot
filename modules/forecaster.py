"""
forecaster.py  ·  GenAI Financial Analyst Copilot
=================================================
Expense forecasting over a user's transaction history.

Dependency-light on purpose (pandas + numpy only) so it always builds and never
depends on a heavy time-series library. The method blends a linear trend with a
recent-average level, and applies a month-of-year seasonal adjustment once there
is enough history — a robust approach for the short, noisy series typical of
personal finance data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _forecast_series(hist: np.ndarray, horizon: int, month_nums: list[int] | None = None,
                     future_month_nums: list[int] | None = None) -> list[float]:
    """Forecast the next `horizon` values of a monthly series."""
    hist = np.asarray(hist, dtype=float)
    n = len(hist)
    if n == 0:
        return [0.0] * horizon
    if n == 1:
        return [max(0.0, float(hist[-1]))] * horizon

    # level from the recent few months
    recent = float(np.mean(hist[-min(3, n):]))

    # linear trend
    if n >= 3:
        x = np.arange(n)
        slope, intercept = np.polyfit(x, hist, 1)
        trend = [intercept + slope * (n - 1 + h) for h in range(1, horizon + 1)]
    else:
        trend = [hist[-1]] * horizon

    preds = [max(0.0, 0.5 * t + 0.5 * recent) for t in trend]

    # seasonal adjustment (month-of-year) once we have >= ~2 years
    if month_nums is not None and future_month_nums is not None and n >= 18:
        s = pd.Series(hist, index=month_nums)
        overall = s.mean() or 1.0
        seasonal = (s.groupby(s.index).mean() / overall).to_dict()
        preds = [max(0.0, p * seasonal.get(m, 1.0))
                 for p, m in zip(preds, future_month_nums)]

    return [round(p, 2) for p in preds]


def forecast_expenses(df: pd.DataFrame, horizon: int = 3) -> dict:
    """
    Returns a forecast bundle:
      history            list of {month, amount}         (monthly expense totals)
      forecast           list of {month, amount}         (next `horizon` months)
      next_month_total   float
      by_category        list of {category, forecast}    (top categories, next month)
      pace               {month, so_far, projected} | None  (current-month projection)
    """
    if df.empty:
        return {"history": [], "forecast": [], "next_month_total": 0.0,
                "by_category": [], "pace": None}

    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    exp = d[d["transaction_type"] == "Expense"].copy()
    if exp.empty:
        return {"history": [], "forecast": [], "next_month_total": 0.0,
                "by_category": [], "pace": None}
    exp["abs_amount"] = exp["amount"].abs()
    exp["period"] = exp["date"].dt.to_period("M")

    # ── monthly totals ───────────────────────────────────────────────────────
    monthly = exp.groupby("period")["abs_amount"].sum().sort_index()
    periods = list(monthly.index)
    hist_vals = monthly.values
    month_nums = [p.month for p in periods]

    future_periods = [periods[-1] + i for i in range(1, horizon + 1)]
    future_month_nums = [p.month for p in future_periods]

    fc = _forecast_series(hist_vals, horizon, month_nums, future_month_nums)

    history = [{"month": str(p), "amount": round(float(v), 2)}
               for p, v in zip(periods, hist_vals)]
    forecast = [{"month": str(p), "amount": v} for p, v in zip(future_periods, fc)]

    # ── per-category next-month forecast (top categories) ────────────────────
    top_cats = (exp.groupby("category")["abs_amount"].sum()
                   .sort_values(ascending=False).head(6).index)
    by_category = []
    for cat in top_cats:
        cm = (exp[exp["category"] == cat].groupby("period")["abs_amount"].sum()
              .reindex(periods, fill_value=0.0))
        nxt = _forecast_series(cm.values, 1)[0]
        by_category.append({"category": str(cat), "forecast": round(float(nxt), 2)})

    # ── current-month pace projection ────────────────────────────────────────
    last_p = periods[-1]
    last_month_txns = exp[exp["period"] == last_p]
    so_far = float(last_month_txns["abs_amount"].sum())
    last_day = int(last_month_txns["date"].dt.day.max())
    days_in_month = last_p.days_in_month
    frac = max(last_day / days_in_month, 1e-6)
    projected = round(so_far / frac, 2) if frac < 1.0 else round(so_far, 2)
    pace = {"month": str(last_p), "so_far": round(so_far, 2), "projected": projected}

    return {
        "history": history,
        "forecast": forecast,
        "next_month_total": fc[0] if fc else 0.0,
        "by_category": by_category,
        "pace": pace,
    }

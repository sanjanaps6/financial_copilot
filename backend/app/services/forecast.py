"""Forecast service — expense projection over the user's (scoped) history."""

from modules.forecasting import forecast_expenses


def forecast_for_user(user_id, txn_repo, years=None, horizon=3) -> dict:
    df = txn_repo.load_df(user_id, years)
    if df.empty:
        return {"history": [], "forecast": [], "by_category_next": [],
                "next_month_total": 0.0, "method": "no data"}
    return forecast_expenses(df[["date", "category", "amount", "transaction_type"]], horizon)

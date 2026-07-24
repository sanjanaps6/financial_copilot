"""Analytics service — metrics and anomalies, scoped to all data or one upload.

When an upload_id is given, metrics AND anomaly detection are computed on just
that upload's transactions, so a statement uploaded on its own is analysed on
its own; with no upload_id, everything is analysed together.
"""

from modules.data_processor import process_data
from modules.anomaly_detector import detect_anomalies


def _empty_metrics() -> dict:
    return {
        "num_transactions": 0, "total_income": 0.0, "total_expenses": 0.0,
        "net_savings": 0.0, "savings_rate": 0.0, "top_expense_category": None,
        "anomaly_count": 0,
    }


def _detected(df, dismissal_repo, user_id):
    """Run detection on the scoped df; return (detected_df, dismissed_ids)."""
    core = df[["date", "category", "amount", "transaction_type"]]
    det = detect_anomalies(process_data(core)["df"])
    dismissed = dismissal_repo.dismissed_ids(user_id)
    return det, dismissed


def metrics_for_user(user_id, txn_repo, dismissal_repo, years=None) -> dict:
    df = txn_repo.load_df(user_id, years)
    if df.empty:
        return _empty_metrics()

    core = df[["date", "category", "amount", "transaction_type"]]
    proc = process_data(core)
    m = proc["metrics"]
    det = detect_anomalies(proc["df"])
    dismissed = dismissal_repo.dismissed_ids(user_id)
    anomaly_count = int(det[(det["is_anomaly"]) & (~det["txn_id"].isin(dismissed))].shape[0])

    return {
        "num_transactions": int(m.get("num_transactions", len(df))),
        "total_income": float(m.get("total_income", 0.0)),
        "total_expenses": float(m.get("total_expenses", 0.0)),
        "net_savings": float(m.get("net_savings", 0.0)),
        "savings_rate": float(m.get("savings_rate", 0.0)),
        "top_expense_category": m.get("top_expense_category"),
        "anomaly_count": anomaly_count,
    }


def anomalies_for_user(user_id, txn_repo, dismissal_repo, years=None) -> list[dict]:
    df = txn_repo.load_df(user_id, years)
    if df.empty:
        return []
    det, dismissed = _detected(df, dismissal_repo, user_id)
    flagged = det[(det["is_anomaly"]) & (~det["txn_id"].isin(dismissed))]
    flagged = flagged.sort_values("anomaly_score", ascending=False)
    return [{
        "txn_id": r.txn_id,
        "date": r.date,
        "category": r.category,
        "amount": float(abs(r.abs_amount if hasattr(r, "abs_amount") else r.amount)),
        "transaction_type": r.transaction_type,
        "is_anomaly": True,
        "anomaly_score": float(r.anomaly_score),
        "anomaly_reason": r.anomaly_reason,
        "source_file": "",
    } for r in flagged.itertuples()]

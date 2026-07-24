"""Ingestion service.

Orchestrates the domain core (file_parser -> data_processor -> anomaly_detector)
and persists results, so a user's transactions accumulate across uploads and
anomaly detection is always computed over their *entire* history.
"""

from modules.file_parser import parse_files
from modules.data_processor import process_data
from modules.anomaly_detector import detect_anomalies


def ingest(files, user_id, txn_repo, upload_repo) -> dict:
    # 1. parse + standardise the newly uploaded files (7.1 / 7.2 in the core)
    df_new, notes = parse_files(files)
    processed_new = process_data(df_new)          # adds stable txn_id
    dfn = processed_new["df"]

    # 2. record the upload, then persist the new rows (deduplicated by txn_id)
    upload = upload_repo.create(user_id, ",".join(sorted({*dfn.get("source_file", [])})) or "upload",
                                num_new=0, num_total=0)
    rows = [{
        "txn_id": r.txn_id, "date": r.date, "category": r.category,
        "amount": r.amount, "transaction_type": r.transaction_type,
        "source_file": getattr(r, "source_file", ""),
    } for r in dfn.itertuples()]
    added = txn_repo.add_many(user_id, upload.id, rows)

    # 3. re-run anomaly detection over the user's FULL transaction history
    df_all = txn_repo.load_df(user_id)[["date", "category", "amount", "transaction_type"]]
    detected = detect_anomalies(process_data(df_all)["df"])
    flags = {
        r.txn_id: {
            "is_anomaly": bool(r.is_anomaly),
            "anomaly_score": float(getattr(r, "anomaly_score", 0.0)),
            "anomaly_reason": str(getattr(r, "anomaly_reason", "")),
        }
        for r in detected.itertuples()
    }
    txn_repo.update_anomaly_flags(user_id, flags)

    total = txn_repo.count(user_id)
    upload_repo.set_counts(upload, num_new=added, num_total=total)

    return {"added": added, "total": total, "notes": notes, "upload_id": upload.id}

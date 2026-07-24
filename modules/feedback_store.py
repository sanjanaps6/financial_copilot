"""
feedback_store.py  ·  GenAI Financial Analyst Copilot
=====================================================
7.3 — User feedback for false positives.

Persists the transactions a user has marked as "Not an Anomaly" to a local
SQLite database so the correction survives reruns, new uploads, and app
restarts — and is filtered out of every future metric, chart, and report.

Dismissals are keyed by the stable content-hash `txn_id` produced in
data_processor.process_data(), never by the volatile pandas row index.

Public API
----------
dismiss(row)            mark one transaction as not-an-anomaly
undismiss(txn_id)       remove a dismissal
get_dismissed_ids()     -> set[str] of all dismissed txn_ids
apply_dismissals(df)    -> df with is_anomaly forced False for dismissed rows
list_dismissed()        -> DataFrame of the full dismissal log
reset_all()             clear every dismissal
"""

import os
import sqlite3
from contextlib import closing

import pandas as pd

# DB lives at the project root, next to app.py
DB_PATH = os.path.join(os.path.dirname(__file__), os.pardir, "feedback.db")


# ─────────────────────────────────────────────────────────────────────────────
# Connection / schema
# ─────────────────────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dismissed_anomalies (
            txn_id            TEXT PRIMARY KEY,
            date              TEXT,
            category          TEXT,
            amount            REAL,
            transaction_type  TEXT,
            dismissed_at      TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    return conn


# ─────────────────────────────────────────────────────────────────────────────
# Writes
# ─────────────────────────────────────────────────────────────────────────────

def dismiss(row) -> None:
    """Persist one 'not an anomaly' decision. `row` is a df row / mapping
    containing at least txn_id, date, category, amount, transaction_type."""
    with closing(_connect()) as conn:
        conn.execute(
            """INSERT OR IGNORE INTO dismissed_anomalies
               (txn_id, date, category, amount, transaction_type)
               VALUES (?, ?, ?, ?, ?)""",
            (
                str(row["txn_id"]),
                pd.to_datetime(row["date"]).isoformat(),
                str(row["category"]),
                float(row["amount"]),
                str(row["transaction_type"]),
            ),
        )
        conn.commit()


def undismiss(txn_id: str) -> None:
    """Undo a dismissal (re-enable the transaction as an anomaly)."""
    with closing(_connect()) as conn:
        conn.execute("DELETE FROM dismissed_anomalies WHERE txn_id = ?", (str(txn_id),))
        conn.commit()


def reset_all() -> None:
    """Clear every stored dismissal."""
    with closing(_connect()) as conn:
        conn.execute("DELETE FROM dismissed_anomalies")
        conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# Reads
# ─────────────────────────────────────────────────────────────────────────────

def get_dismissed_ids() -> set[str]:
    """Return the set of all dismissed txn_ids."""
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT txn_id FROM dismissed_anomalies").fetchall()
    return {r[0] for r in rows}


def apply_dismissals(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with is_anomaly forced False for any transaction
    whose txn_id has been dismissed. Safe to call on any processed df."""
    if "txn_id" not in df.columns or "is_anomaly" not in df.columns:
        return df
    dismissed = get_dismissed_ids()
    if not dismissed:
        return df
    df = df.copy()
    df.loc[df["txn_id"].isin(dismissed), "is_anomaly"] = False
    return df


def list_dismissed() -> pd.DataFrame:
    """Full dismissal log, most recent first (for an audit / review panel)."""
    with closing(_connect()) as conn:
        return pd.read_sql_query(
            "SELECT * FROM dismissed_anomalies ORDER BY dismissed_at DESC", conn
        )

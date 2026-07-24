"""
evaluate_anomaly.py  ·  GenAI Financial Analyst Copilot
=======================================================
7.4 — Step 2 of formal ML evaluation.

Joins your hand-labeled ground truth (anomaly_labeling_template.csv) to the
detector's predictions on the same transactions and reports Precision,
Recall, F1-score, and a confusion matrix — the standard way to characterise
a binary classifier's performance.

Prerequisite:
    1. python make_labeling_template.py
    2. fill the `true_anomaly` column (0/1) and save
    3. python evaluate_anomaly.py

Requires: scikit-learn (already a project dependency).
"""

import sys
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

from modules.file_parser     import _standardize
from modules.data_processor   import process_data
from modules.anomaly_detector import detect_anomalies

DATASET   = sys.argv[1] if len(sys.argv) > 1 else "personal finance data.xlsx"
LABELS    = "anomaly_labeling_template.csv"
REPORT    = "anomaly_eval_report.txt"


def main() -> None:
    # ── Ground truth ─────────────────────────────────────────────────────────
    labels = pd.read_csv(LABELS, dtype={"txn_id": str})
    labels = labels[labels["true_anomaly"].astype(str).str.strip() != ""]
    if labels.empty:
        sys.exit("❌ No labels found. Fill the `true_anomaly` column first.")
    labels["true_anomaly"] = labels["true_anomaly"].astype(float).astype(int)

    # ── Predictions (same pipeline the app uses) ─────────────────────────────
    df   = process_data(_standardize(pd.read_excel(DATASET)))["df"]
    pred = detect_anomalies(df)[["txn_id", "is_anomaly"]]
    pred["is_anomaly"] = pred["is_anomaly"].astype(int)

    # ── Align on the stable txn_id ───────────────────────────────────────────
    merged = labels.merge(pred, on="txn_id", how="inner")
    missing = len(labels) - len(merged)
    if merged.empty:
        sys.exit("❌ No labeled rows matched a prediction (txn_id mismatch).")

    y_true = merged["true_anomaly"].values
    y_pred = merged["is_anomaly"].values

    # ── Metrics ──────────────────────────────────────────────────────────────
    p  = precision_score(y_true, y_pred, zero_division=0)
    r  = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])   # [[TP,FN],[FP,TN]]
    tp, fn, fp, tn = cm.ravel()

    W = 60
    out = []
    out.append("=" * W)
    out.append("  Anomaly Detector — Formal ML Evaluation (7.4)")
    out.append(f"  Labeled: {len(merged)}  |  Anomalies (truth): {int(y_true.sum())}"
               f"  |  Skipped (unmatched): {missing}")
    out.append("=" * W)
    out.append("")
    out.append(f"  Precision : {p:6.3f}   (of flagged, how many were real)")
    out.append(f"  Recall    : {r:6.3f}   (of real anomalies, how many caught)")
    out.append(f"  F1-score  : {f1:6.3f}   (harmonic mean)")
    out.append("")
    out.append("  Confusion matrix")
    out.append("                 pred=anomaly   pred=normal")
    out.append(f"    true=anomaly       {tp:4d}          {fn:4d}")
    out.append(f"    true=normal        {fp:4d}          {tn:4d}")
    out.append("")
    out.append("  Per-class report")
    out.append("  " + classification_report(
        y_true, y_pred, labels=[1, 0],
        target_names=["anomaly", "normal"], zero_division=0
    ).replace("\n", "\n  "))
    out.append("=" * W)

    report = "\n".join(out)
    print(report)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"\n  Saved → {REPORT}")


if __name__ == "__main__":
    main()

"""
make_labeling_template.py  ·  GenAI Financial Analyst Copilot
=============================================================
7.4 — Step 1 of formal ML evaluation.

Exports a CSV you fill in by hand to create ground truth for the anomaly
detector. The model's own prediction is deliberately NOT shown, so your
labels stay unbiased (blind labeling).

Usage
-----
    python make_labeling_template.py [path_to_dataset.xlsx] [n]

Then open anomaly_labeling_template.csv and, for each row, put:
    1  in the `true_anomaly` column if the transaction really is unusual
    0  if it is normal

Save it (keep the name) and run:  python evaluate_anomaly.py
"""

import sys
import pandas as pd

from modules.file_parser    import _standardize
from modules.data_processor import process_data

DATASET = sys.argv[1] if len(sys.argv) > 1 else "personal finance data.xlsx"
N       = int(sys.argv[2]) if len(sys.argv) > 2 else 200
OUT     = "anomaly_labeling_template.csv"


def main() -> None:
    df = process_data(_standardize(pd.read_excel(DATASET)))["df"]

    # Label expenses only — the detector runs on expenses.
    exp = df[df["transaction_type"] == "Expense"].copy()

    # Sample up to N. random_state fixed so the label set is reproducible.
    sample = exp.sample(n=min(N, len(exp)), random_state=42).sort_values("date")

    template = pd.DataFrame({
        "txn_id":       sample["txn_id"],                        # stable join key
        "date":         sample["date"].dt.strftime("%Y-%m-%d"),
        "category":     sample["category"],
        "amount":       sample["abs_amount"].round(2),
        "true_anomaly": "",                                      # ← you fill this (0/1)
    })
    template.to_csv(OUT, index=False)

    print(f"✅ Wrote {len(template)} rows to {OUT}")
    print(f"   Expenses available: {len(exp)}  |  requested: {N}")
    print("   Fill the `true_anomaly` column with 1 (anomaly) or 0 (normal),")
    print("   then run:  python evaluate_anomaly.py")


if __name__ == "__main__":
    main()

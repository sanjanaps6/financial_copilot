"""
demo.py  ·  GenAI Financial Analyst Copilot
===========================================
7.5 — Headless demo of the full analysis pipeline (no Streamlit / Ollama).

Runs the parse → process → detect flow on the demo dataset and prints the key
metrics, category breakdown, and ML-flagged anomalies. Useful for submission
evaluation where a grader wants to see the core logic run in one command.

Usage:
    python demo.py [path_to_dataset.xlsx]
"""

import sys
import pandas as pd

from modules.file_parser     import _standardize
from modules.data_processor   import process_data
from modules.anomaly_detector import detect_anomalies, get_anomaly_summary

DATASET = sys.argv[1] if len(sys.argv) > 1 else "personal finance data.xlsx"


def main() -> None:
    print(f"📂 Loading {DATASET}\n")
    result  = process_data(_standardize(pd.read_excel(DATASET)))
    df      = detect_anomalies(result["df"])
    m       = result["metrics"]
    cat     = result["category_summary"]
    anom    = get_anomaly_summary(df)

    print("─ KEY METRICS " + "─" * 40)
    print(f"  Period          : {m['date_range'][0]} → {m['date_range'][1]}")
    print(f"  Transactions    : {m['num_transactions']}")
    print(f"  Total income    : ₹{m['total_income']:,.0f}")
    print(f"  Total expenses  : ₹{m['total_expenses']:,.0f}")
    print(f"  Net savings     : ₹{m['net_savings']:,.0f}")
    print(f"  Savings rate    : {m['savings_rate']:.1f}%")
    print(f"  Top expense cat : {m['top_expense_category']}")

    print("\n─ TOP EXPENSE CATEGORIES " + "─" * 29)
    for _, r in cat.head(6).iterrows():
        print(f"  {r['category']:<18} ₹{r['total']:>10,.0f}  ({r['pct']:>4.1f}%)")

    print(f"\n─ ANOMALIES ({anom['count']} flagged) " + "─" * 30)
    for _, r in anom["anomaly_df"].head(12).iterrows():
        print(f"  {r['date'].strftime('%d %b %Y')}  {r['category']:<16} "
              f"₹{r['abs_amount']:>9,.0f}  score={r['anomaly_score']:.3f}  "
              f"[{r['anomaly_reason']}]")

    print("\n✅ Demo complete.")


if __name__ == "__main__":
    main()

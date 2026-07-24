# Testing Guide

Two layers: automated tests for the logic, and a manual checklist for the
Streamlit UI and Ollama-dependent features (which can't be unit-tested).

---

## 1. Automated tests (no Ollama needed)

```bash
cd financial_copilot
python -m venv .venv && source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
pip install -r requirements-dev.txt                   # brings in pytest
pytest -q
```

Expected: **17 passed**. Coverage:

| File | Covers |
|------|--------|
| `test_file_parser.py`      | standardisation, 7.1 multi-file dedup, one-bad-file resilience, 7.2 multi-sheet merge |
| `test_data_processor.py`   | metric values, category summary, stable/unique `txn_id` |
| `test_anomaly_detector.py` | flag count, biggest outlier flagged, summary schema, expenses-only |
| `test_feedback_store.py`   | 7.3 dismiss / persist-across-reprocess / undismiss / reset / idempotent |
| `test_eval_harness.py`     | 7.4 template → label → evaluate pipeline end-to-end |

Quick pipeline sanity check (prints metrics + anomalies):
```bash
python demo.py
```

---

## 2. Manual UI checklist (`streamlit run app.py`)

Start Ollama in one terminal (`ollama serve`, model pulled with
`ollama pull llama3.2`), then `streamlit run app.py` in another.

### A. Startup
- [ ] App loads with no `ModuleNotFoundError` (confirms `pdfplumber` fix).
- [ ] Sidebar shows 🟢 if Ollama is running, 🔴 if not.

### B. 7.1 Multiple file upload
- [ ] Split `personal finance data.xlsx` into 2 files and upload both at once.
- [ ] Success banner reads "from 2 file(s)" and the transaction count is the
      combined total.
- [ ] Upload the **same** file twice → an ℹ️ note reports duplicates removed and
      the count does **not** double.

### C. 7.2 Multi-sheet Excel
- [ ] Upload a single workbook with several sheets (e.g. one per quarter).
- [ ] Transaction count reflects **all** sheets, not just the first.

### D. 7.3 Anomaly dismissal (persistence)
- [ ] In the "Anomalous Transactions" table, tick **Not an Anomaly?** on one row.
- [ ] The 🔍 Anomalies KPI card, the scatter chart, and the header count all
      drop by one.
- [ ] The header shows both "active" and "ML-flagged" counts.
- [ ] **Reload the browser tab** → the dismissal is still applied (SQLite).
- [ ] Re-upload the same data → the same transaction is still dismissed.
- [ ] Untick it → it returns as an anomaly everywhere.
- [ ] **Reset all** clears every dismissal.

### E. Chatbot (needs Ollama)
- [ ] Ask "How many anomalies were detected?" → the number matches the KPI card
      (this is the bug that previously answered "N/A / none").
- [ ] Dismiss one anomaly, ask again → the answer reflects the reduced count.
- [ ] Ask "Which month had the highest expenses?" → answer is **Dec 2021**
      (was previously wrong).

### F. Insight report (needs Ollama)
- [ ] Click **Generate Insight Report** → the Risk Alerts section reflects the
      current (post-dismissal) anomaly count.

---

## 3. Formal ML evaluation (7.4)

```bash
python make_labeling_template.py          # writes anomaly_labeling_template.csv
#   open it, fill true_anomaly with 0/1 for each row, save
python evaluate_anomaly.py                # prints + saves Precision / Recall / F1
```

## 4. LLM evaluation (RAGAS, optional — needs Ollama + dev deps)

```bash
pip install -r requirements-dev.txt
python evaluate_llm.py
```

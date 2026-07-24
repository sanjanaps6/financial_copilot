# Remaining-Work Implementation Notes (Sections 7.1–7.5)

This document records how each planned improvement was implemented and verified.
It is written to drop straight into the final project report.

## 7.1 — Multiple File Upload Support

- `app.py`: the file uploader now uses `accept_multiple_files=True`; the
  processing block builds a stable batch key from the sorted file names so the
  app only re-parses when the *set* of files changes.
- `modules/file_parser.py`: new `parse_files(uploaded_files)` parses each file
  independently, merges with `pd.concat()`, and removes cross-file duplicates
  with `drop_duplicates()` on `[date, category, amount, transaction_type]`.
  A failed file is collected as a note rather than aborting the batch, and a
  `source_file` column records provenance.

## 7.2 — Multi-Sheet Excel Support

- `modules/file_parser._parse_excel()`: removed the `break` that stopped at the
  first valid sheet. Every sheet that standardises to a valid table is now
  collected, concatenated, and de-duplicated — so a one-file annual workbook
  with a sheet per month is read in full.
- Verified: a synthetic two-sheet workbook (Jan–Jun / Jul–Dec) returns all 225
  rows, vs ~112 under the old first-sheet-only behaviour.

## 7.3 — User Feedback for False Positives (persisted)

The "Not an Anomaly?" review UI already existed but stored decisions in a
volatile in-session set keyed by pandas row index — lost on every new upload.
This was replaced with durable, content-addressed storage:

- `modules/data_processor.py`: adds a stable `txn_id` (SHA-1 of
  `date|category|amount|type`) so a dismissal maps to the same transaction on
  any future upload, independent of row order.
- `modules/feedback_store.py` (new): SQLite store (`feedback.db`) with
  `dismiss()`, `undismiss()`, `get_dismissed_ids()`, `apply_dismissals(df)`,
  `list_dismissed()`, and `reset_all()`.
- `app.py`: dismissals are applied in the dashboard, the chatbot context, and
  the insight report, so a dismissed transaction is excluded everywhere and
  *stays* excluded across sessions. The review table is built from the original
  ML flags so dismissed rows remain visible and can be toggled back on.
- Verified: dismissing one of 12 flagged anomalies drops the active count to 11
  and the dismissal persists across a fresh re-upload of the same data.

## 7.4 — Formal ML Evaluation

The detector is unsupervised, so evaluation needs ground truth:

- `make_labeling_template.py`: exports `anomaly_labeling_template.csv` — a blind
  labeling sheet (model prediction hidden to avoid bias) keyed by `txn_id`,
  with a `true_anomaly` column to fill with 0/1. Sample size and dataset path
  are CLI args; `random_state=42` makes the sample reproducible.
- `evaluate_anomaly.py`: joins the filled labels to detector predictions on
  `txn_id` and reports Precision, Recall, F1-score, a confusion matrix, and a
  per-class `classification_report`. Output saved to `anomaly_eval_report.txt`.
- Note: the dataset contains 182 expense transactions (the detector only runs on
  expenses), so the template caps at 182 rather than 200.

Workflow:
```bash
python make_labeling_template.py            # 1. generate template
#   ... fill true_anomaly (0/1) by hand ...
python evaluate_anomaly.py                  # 2. compute P / R / F1
```

## 7.5 — Documentation & Report

- `requirements.txt`: added the missing `pdfplumber` (the app imported it but it
  was absent, causing a startup crash on a clean install). The import is now
  also lazy inside `_parse_pdf()` as a second safety net.
- `requirements-dev.txt` (new): RAGAS / datasets / langchain-ollama, so the
  runtime `pip install` inside `evaluate_llm.py` is no longer needed.
- `.gitignore` (new): excludes `__pycache__`, `.DS_Store`, `feedback.db`, and
  generated evaluation artifacts.
- Also fixed along the way: `pd.to_datetime(..., infer_datetime_format=True)`
  was removed in pandas 2.x and raised a `TypeError` that the Excel parser
  silently swallowed as "no valid table" — the argument was removed.

### Demo assets
- Demo dataset: `personal finance data.xlsx` (225 transactions, 2021).
- Demo script: `demo.py` (headless walkthrough of the full pipeline).

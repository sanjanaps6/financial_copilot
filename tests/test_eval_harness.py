"""7.4 — end-to-end test of the labeling + evaluation scripts.

Runs the two scripts exactly as a grader would (subprocess), using the
detector's own predictions as 'perfect' labels so the metrics must come back
at 1.000. This validates the whole template → label → evaluate pipeline,
including the txn_id join.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "personal finance data.xlsx"


def _run(script, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run(
        [sys.executable, str(ROOT / script), str(cwd / DATASET.name)],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=180,
    )


def test_labeling_and_eval_pipeline(tmp_path):
    shutil.copy(DATASET, tmp_path / DATASET.name)

    # 1. generate the blank template
    r1 = _run("make_labeling_template.py", tmp_path)
    assert r1.returncode == 0, r1.stderr
    template = tmp_path / "anomaly_labeling_template.csv"
    assert template.exists()

    # 2. "label" it perfectly using the detector's own predictions
    from modules.file_parser import _standardize
    from modules.data_processor import process_data
    from modules.anomaly_detector import detect_anomalies

    det = detect_anomalies(process_data(_standardize(pd.read_excel(DATASET)))["df"])
    truth = dict(zip(det["txn_id"], det["is_anomaly"].astype(int)))

    t = pd.read_csv(template, dtype={"txn_id": str})
    t["true_anomaly"] = t["txn_id"].map(truth).fillna(0).astype(int)
    t.to_csv(template, index=False)

    # 3. evaluate — perfect labels ⇒ precision = recall = 1.0
    r2 = _run("evaluate_anomaly.py", tmp_path)
    assert r2.returncode == 0, r2.stderr
    assert "Precision :  1.000" in r2.stdout
    assert "Recall    :  1.000" in r2.stdout
    assert (tmp_path / "anomaly_eval_report.txt").exists()

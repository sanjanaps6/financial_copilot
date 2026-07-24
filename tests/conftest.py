"""
Shared pytest fixtures.

These tests exercise the pure data/logic layer (parse → process → detect →
feedback → eval). They do NOT require Streamlit or Ollama. The Streamlit UI
and the LLM chat/insight paths are covered by the manual checklist in
docs/MANUAL_TESTS.md instead.
"""

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

# Make the project root importable (so `import modules...` works)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Keep the API's startup init_db() out of the repo — tests override get_db with
# their own temp engine anyway (see test_api.py).
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(tempfile.gettempdir(), "fc_api_startup.db"))
os.environ.setdefault("JWT_SECRET", "test-secret")

DATASET = ROOT / "personal finance data.xlsx"


@pytest.fixture(scope="session")
def data_path() -> Path:
    assert DATASET.exists(), f"Demo dataset not found at {DATASET}"
    return DATASET


@pytest.fixture(scope="session")
def raw_df(data_path):
    from modules.file_parser import _standardize
    return _standardize(pd.read_excel(data_path))


@pytest.fixture(scope="session")
def processed(raw_df):
    from modules.data_processor import process_data
    return process_data(raw_df)


@pytest.fixture(scope="session")
def detected(processed):
    from modules.anomaly_detector import detect_anomalies
    return detect_anomalies(processed["df"])


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    """Point feedback_store at a throwaway DB so tests never touch feedback.db."""
    from modules import feedback_store
    monkeypatch.setattr(feedback_store, "DB_PATH", str(tmp_path / "test_feedback.db"))
    return feedback_store


class FakeUpload:
    """Mimics a Streamlit UploadedFile: has .name and read/seek."""
    def __init__(self, path):
        import io
        self.name = Path(path).name
        self._io = io.BytesIO(Path(path).read_bytes())

    def read(self, *a):
        return self._io.read(*a)

    def seek(self, *a):
        return self._io.seek(*a)

    def __getattr__(self, name):
        # Delegate tell(), readable(), etc. to the underlying buffer so the
        # object behaves like a real file for pandas / openpyxl.
        return getattr(self._io, name)


@pytest.fixture
def fake_upload():
    return FakeUpload

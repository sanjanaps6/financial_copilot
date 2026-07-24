"""File parsing, 7.1 (multi-file), and 7.2 (multi-sheet) tests."""

import pandas as pd


def test_standardize_fills_blank_category_values():
    """Real bank statements often have blank descriptions on some rows. The
    category column is NOT NULL in the DB, so blanks/NaN must become 'General'
    rather than propagating and failing the insert."""
    import numpy as np
    import pandas as pd
    from modules.file_parser import _standardize
    df = pd.DataFrame({
        "valueDate": ["2023-06-27", "2023-11-16", "2023-12-21", "2023-07-01"],
        "narration": ["GAS FILLING STATION", np.nan, "", "   "],
        "amount": [100.0, 400.0, 300.0, 250.0],
        "type": ["DEBIT", "CREDIT", "CREDIT", "DEBIT"],
    })
    out = _standardize(df)
    assert len(out) == 4
    assert out["category"].isna().sum() == 0          # no NaN survives
    assert (out["category"] == "General").sum() == 3  # NaN, "", "   " all filled
    assert out.loc[out["category"] != "General", "category"].iloc[0] == "Gas Filling Station" \
        or "GAS" in out.loc[out["category"] != "General", "category"].iloc[0].upper()


def test_standardize_cleans_comma_string_amounts():
    """Comma/currency string amounts must not be dropped (pandas str dtype bug)."""
    import pandas as pd
    from modules.file_parser import _standardize
    df = pd.DataFrame({
        "Date": ["03 Jan 2026", "01 Jan 2026", "06 Jan 2026"],
        "Category": ["Salary", "Food", "Household"],
        "Amount": ["41,932.00", "476.00", "1,015.00"],   # commas + str dtype
        "Type": ["Income", "Expense", "Expense"],
    })
    out = _standardize(df)
    assert len(out) == 3                       # none dropped
    assert out["amount"].max() == 41932.0      # comma value preserved


def test_standardize_maps_columns(raw_df):
    # Canonical schema after standardisation
    assert list(raw_df.columns) == ["date", "category", "amount", "transaction_type"]
    assert len(raw_df) == 225
    assert set(raw_df["transaction_type"].unique()) <= {"Income", "Expense"}


def test_single_file_parse(fake_upload, data_path):
    from modules.file_parser import parse_file
    df = parse_file(fake_upload(data_path))
    assert len(df) == 225


# ── 7.1 — Multiple file upload ───────────────────────────────────────────────

def test_multifile_dedup(fake_upload, data_path):
    """Same file uploaded twice must de-duplicate back to the original count."""
    from modules.file_parser import parse_files
    merged, notes = parse_files([fake_upload(data_path), fake_upload(data_path)])
    assert len(merged) == 225, "cross-file duplicates were not removed"
    assert "source_file" in merged.columns
    assert any("duplicate" in n.lower() for n in notes)


def test_multifile_one_bad_file_survives(fake_upload, data_path, tmp_path):
    """A broken file is skipped with a note, not fatal to the batch."""
    from modules.file_parser import parse_files
    bad = tmp_path / "garbage.csv"
    bad.write_text("not,a,financial\nfile,at,all\n")

    class Bad:
        name = "garbage.csv"
        def read(self, *a): return b""
        def seek(self, *a): return 0

    merged, notes = parse_files([fake_upload(data_path), Bad()])
    assert len(merged) == 225
    assert any("garbage.csv" in n for n in notes)


# ── 7.2 — Multi-sheet Excel ──────────────────────────────────────────────────

def test_multisheet_merges_all_sheets(raw_df, data_path, tmp_path):
    """A workbook split across two sheets must yield ALL rows, not just sheet 1."""
    from modules.file_parser import _parse_excel
    full = pd.read_excel(data_path)
    two = tmp_path / "two_sheet.xlsx"
    with pd.ExcelWriter(two) as w:
        full.iloc[:120].to_excel(w, sheet_name="H1", index=False)
        full.iloc[120:].to_excel(w, sheet_name="H2", index=False)

    parsed = _parse_excel(str(two))
    assert len(parsed) == 225, "multi-sheet merge lost rows (old first-sheet-only bug)"
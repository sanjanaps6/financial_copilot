"""Metrics and txn_id (7.3 foundation) tests."""

import pandas as pd


def test_metrics_match_known_values(processed):
    import pytest
    m = processed["metrics"]
    assert m["total_income"] == 698147.0
    assert m["total_expenses"] == pytest.approx(149853.28, abs=0.01)
    assert m["net_savings"] == pytest.approx(548293.72, abs=0.01)
    assert round(m["savings_rate"], 1) == 78.5
    assert m["num_transactions"] == 225
    assert m["top_expense_category"] == "Household"


def test_category_summary_sorted_desc(processed):
    cat = processed["category_summary"]
    assert cat.iloc[0]["category"] == "Household"
    assert cat["total"].is_monotonic_decreasing
    assert abs(cat["pct"].sum() - 100.0) < 0.5


def test_txn_id_is_stable_and_unique(raw_df):
    """Same input → same ids (stable), and ids are unique per transaction."""
    from modules.data_processor import process_data
    a = process_data(raw_df)["df"]
    b = process_data(raw_df)["df"]
    assert a["txn_id"].tolist() == b["txn_id"].tolist()          # stable
    assert a["txn_id"].is_unique                                 # unique
    assert a["txn_id"].str.len().eq(16).all()                    # 16-char hash

"""Anomaly detector tests (deterministic — random_state is fixed)."""


def test_flags_a_reasonable_number(detected):
    n = int(detected["is_anomaly"].sum())
    # Z-score + Isolation Forest on this dataset flags a handful of outliers.
    # Bounded (not exact) so it survives minor scikit-learn version drift.
    assert 8 <= n <= 20, f"unexpected anomaly count: {n}"


def test_biggest_outlier_is_flagged(detected):
    """The ₹14,000 Education spike is a clear global z-score outlier."""
    exp = detected[detected["transaction_type"] == "Expense"]
    big = exp.loc[exp["abs_amount"].idxmax()]
    assert big["is_anomaly"] == True
    assert "Z-score" in big["anomaly_reason"]


def test_summary_carries_txn_id(detected):
    from modules.anomaly_detector import get_anomaly_summary
    s = get_anomaly_summary(detected)
    assert s["count"] == int(detected["is_anomaly"].sum())
    assert "txn_id" in s["anomaly_df"].columns
    assert s["total_value"] > 0


def test_only_expenses_flagged(detected):
    flagged = detected[detected["is_anomaly"]]
    assert (flagged["transaction_type"] == "Expense").all()

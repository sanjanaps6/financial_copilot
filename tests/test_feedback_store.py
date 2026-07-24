"""7.3 — persisted false-positive feedback tests (isolated DB)."""


def _first_anomaly(detected):
    from modules.anomaly_detector import get_anomaly_summary
    return get_anomaly_summary(detected)["anomaly_df"].iloc[0]


def test_dismiss_reduces_active_count(isolated_store, detected):
    from modules.anomaly_detector import get_anomaly_summary
    fs = isolated_store
    before = get_anomaly_summary(detected)["count"]

    fs.dismiss(_first_anomaly(detected))
    after = get_anomaly_summary(fs.apply_dismissals(detected))["count"]

    assert after == before - 1
    assert len(fs.get_dismissed_ids()) == 1


def test_dismissal_persists_across_reprocess(isolated_store, raw_df, detected):
    """A dismissal must re-apply to a freshly processed copy of the same data."""
    from modules.data_processor import process_data
    from modules.anomaly_detector import detect_anomalies, get_anomaly_summary
    fs = isolated_store

    fs.dismiss(_first_anomaly(detected))

    fresh = detect_anomalies(process_data(raw_df)["df"])   # simulate a re-upload
    reapplied = get_anomaly_summary(fs.apply_dismissals(fresh))["count"]
    original  = get_anomaly_summary(fresh)["count"]
    assert reapplied == original - 1


def test_undismiss_and_reset(isolated_store, detected):
    fs = isolated_store
    row = _first_anomaly(detected)

    fs.dismiss(row)
    assert len(fs.get_dismissed_ids()) == 1

    fs.undismiss(row["txn_id"])
    assert len(fs.get_dismissed_ids()) == 0

    fs.dismiss(row)
    fs.reset_all()
    assert fs.get_dismissed_ids() == set()


def test_dismiss_is_idempotent(isolated_store, detected):
    fs = isolated_store
    row = _first_anomaly(detected)
    fs.dismiss(row)
    fs.dismiss(row)          # INSERT OR IGNORE — no duplicate
    assert len(fs.get_dismissed_ids()) == 1

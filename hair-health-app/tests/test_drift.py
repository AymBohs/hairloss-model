import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hair-health-app" / "drift_monitor"))

from drift import compute_drift, load_reference  # noqa: E402


@pytest.fixture(scope="module")
def reference():
    return load_reference(ROOT / "hair_health_dataset.csv")


def test_normal_data_no_drift(reference):
    current = reference.sample(n=200, random_state=42)
    result = compute_drift(reference, current)

    assert result["dataset_drift"] == 0.0
    assert result["share_of_drifted_columns"] < 0.25


def test_injected_drift_detected(reference):
    current = reference.sample(n=200, random_state=42).copy()

    for col in current.columns:
        if col in reference.select_dtypes("number").columns:
            current[col] = reference[col].max() + 100
        else:
            current[col] = reference[col].mode().iloc[0]

    result = compute_drift(reference, current)

    assert result["dataset_drift"] == 1.0
    assert result["share_of_drifted_columns"] >= 0.25

def test_drift_retrain_trigger_has_one_hour_cooldown():
    import monitor

    assert monitor.retrain_trigger_due(1.0, None, 100.0)
    assert not monitor.retrain_trigger_due(1.0, 100.0, 3699.0)
    assert monitor.retrain_trigger_due(1.0, 100.0, 3700.0)
    assert not monitor.retrain_trigger_due(0.0, None, 100.0)

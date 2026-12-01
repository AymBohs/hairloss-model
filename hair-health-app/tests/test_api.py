"""Fast smoke tests for the FastAPI service, run in CI with no MLflow or Docker.

These are minimal: health, one valid prediction, the 0-3 -> label mapping, and
one invalid-input case. They are not the full test suite the project rubric
asks for (data validation, preprocessing, model-vs-baseline, drift detection,
and a real container integration test) -- those still need to be added.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
import main as api_main  # noqa: E402


class FakeModel:
    """Stands in for the real MLflow/joblib model so tests don't need either."""

    feature_names_in_ = [
        name for name in (["age", *api_main.CATEGORIES.keys()] + [
            "wash_frequency_per_week", "sleep_hours", "protein_frequency_per_week",
            "water_intake_liters", "exercise_frequency_per_week", "bmi",
        ])
        if name not in api_main.EXCLUDED
    ]

    def __init__(self, class_id: int = 0):
        self.class_id = class_id

    def predict(self, frame):
        return [self.class_id]


def _valid_payload(client: TestClient) -> dict:
    fields = client.get("/schema").json()["fields"]
    return {f["name"]: (f["options"][0] if f["type"] == "select" else 1) for f in fields}


@pytest.fixture
def client():
    api_main.model = FakeModel()
    api_main.load_error = None
    return TestClient(api_main.app)


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "detail": None}


def test_valid_predict_returns_a_label(client):
    response = client.post("/predict", json={"features": _valid_payload(client)})
    assert response.status_code == 200
    assert response.json() == {"class_id": 0, "label": "No_Hair_Loss"}


@pytest.mark.parametrize("class_id,label", list(enumerate(api_main.LABELS)))
def test_class_id_to_label_mapping(class_id, label):
    api_main.model = FakeModel(class_id)
    api_main.load_error = None
    client = TestClient(api_main.app)
    response = client.post("/predict", json={"features": _valid_payload(client)})
    assert response.json() == {"class_id": class_id, "label": label}


def test_missing_fields_return_422(client):
    response = client.post("/predict", json={"features": {"age": 30}})
    assert response.status_code == 422
    assert "missing" in response.json()["detail"]

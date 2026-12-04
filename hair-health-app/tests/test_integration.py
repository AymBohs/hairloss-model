"""Integration test for the running Docker API."""

import os

import httpx
import pytest

API_URL = os.getenv("INTEGRATION_API_URL", "http://localhost:8000")

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION_TESTS") != "1",
    reason="Requires a running Docker API with a trained model",
)


def test_container_integration():
    with httpx.Client(base_url=API_URL, timeout=30.0) as client:
        # Check that the API and trained model are available.
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["model_loaded"] is True
        assert response.json()["detail"] is None

        # Build a valid request using the API schema.
        response = client.get("/schema")
        assert response.status_code == 200
        fields = response.json()["fields"]
        assert fields

        features = {
            field["name"]: (
                field["options"][0]
                if field["type"] == "select"
                else 30 if field["name"] == "age" else 1
            )
            for field in fields
        }

        # Check that a valid request returns a prediction.
        response = client.post(
            "/predict", json={"features": features}
        )
        assert response.status_code == 200

        result = response.json()
        labels = ["No_Hair_Loss", "Mild", "Moderate", "Severe"]
        assert result["class_id"] in range(4)
        assert result["label"] == labels[result["class_id"]]

        # Check that incomplete input is rejected.
        response = client.post(
            "/predict", json={"features": {"age": 30}}
        )
        assert response.status_code == 422

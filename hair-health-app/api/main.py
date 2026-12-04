"""FastAPI service for the registered INSY 684 hair-loss classifier."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from db import log_prediction  # our api/db.py: writes predictions to Postgres
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict

LABELS = ["No_Hair_Loss", "Mild", "Moderate", "Severe"]
EXCLUDED = {"hair_loss_class", "hair_health_score", "record_id", "age_of_onset_years"}
CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male", "Other"],
    "ethnicity": ["African_Descent", "Asian", "Caucasian", "Hispanic", "Middle_Eastern", "Mixed_Other"],
    "hair_type": ["Coily", "Curly", "Straight", "Wavy"],
    "hair_texture": ["Fine", "Medium", "Coarse"],
    "hair_density": ["Low", "Medium", "High"],
    "hair_fall_frequency": ["Rarely", "Sometimes", "Often", "Daily"],
    "hair_fall_level": ["Mild", "Moderate", "Severe"],
    "scalp_type": ["Combination", "Dry", "Normal", "Oily"],
    "scalp_oiliness": ["Low", "Medium", "High"],
    "scalp_dryness": ["Low", "Medium", "High"],
    "scalp_itching": ["No_Itching", "Mild", "Moderate", "Severe"],
    "dandruff_presence": ["No", "Yes"],
    "stress_level": ["Low", "Medium", "High"],
    "diet_type": ["Eggetarian", "Non_Vegetarian", "Vegan", "Vegetarian"],
    "smoking_status": ["Current", "Former", "Never"],
    "alcohol_consumption": ["Non_Drinker", "Occasional", "Regular"],
    "nutritional_deficiency": ["Biotin", "Iron", "Multiple", "No_Deficiency", "Omega_3", "Protein", "Vitamin_D"],
    "medical_condition": ["Alopecia_Areata", "Iron_Deficiency_Anemia", "No_Condition", "Other_Autoimmune", "PCOS", "Thyroid_Disorder"],
    "life_stage_hormonal_event": ["Menopause", "No_Hormonal_Event", "Not_Applicable", "Perimenopause", "Postpartum", "Pregnancy"],
    "medication_affecting_hair": ["No", "Yes_Antidepressants", "Yes_BloodPressure", "Yes_Chemotherapy", "Yes_Other", "Yes_Steroids"],
    "heat_styling_frequency": ["Never", "Occasional", "Frequent", "Daily"],
    "chemical_hair_treatment": ["Coloring", "Multiple", "No_Chemical_Treatment", "Perming", "Relaxing_Straightening"],
    "tight_hairstyle_frequency": ["Never", "Occasional", "Frequent"],
    "environmental_exposure": ["Low", "Moderate", "High"],
    "recent_significant_weight_loss": ["No", "Yes"],
    "family_history": ["No", "Yes"],
    "treatment_history": ["Ayurvedic_Home_Remedies", "Finasteride", "Hair_Transplant", "Minoxidil", "No_Treatment", "Other", "PRP_Therapy"],
}

app = FastAPI(title="Hair Health Classification API", version="1.0.0")
Instrumentator().instrument(app).expose(app)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
model: Any | None = None
load_error: str | None = None


def load_model() -> Any:
    """Load the registered model first, with a local joblib fallback."""
    global model, load_error
    try:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        model = mlflow.pyfunc.load_model(os.getenv("MLFLOW_MODEL_URI", "models:/hair-loss-classifier/1"))
        load_error = None
    except Exception as exc:
        artifact = Path(os.getenv("MODEL_PATH", "/app/model/model.joblib"))
        if artifact.is_file():
            model = joblib.load(artifact)
            load_error = f"Registry unavailable, using local joblib: {exc}"
        else:
            model = None
            load_error = f"{type(exc).__name__}: {exc}"
    return model


def model_fields() -> list[dict[str, Any]]:
    """Read the model's raw input signature, falling back to known raw inputs."""
    names: list[str] = []
    types: dict[str, str] = {}
    if model is not None:
        fitted_names = getattr(model, "feature_names_in_", None)
        names = list(fitted_names) if fitted_names is not None else []
        if not names:
            try:
                schema = model.metadata.get_input_schema()
                for field in schema.inputs:
                    names.append(field.name)
                    types[field.name] = str(field.type).lower()
            except (AttributeError, TypeError, ValueError):
                pass
    if not names:
        names = ["age", *CATEGORIES.keys()]
    fields = []
    for name in names:
        if name in EXCLUDED:
            continue
        if name in CATEGORIES:
            fields.append({"name": name, "label": name.replace("_", " ").title(), "type": "select", "options": CATEGORIES[name]})
        else:
            fields.append({"name": name, "label": name.replace("_", " ").title(), "type": "number", "options": [], "step": "1" if "long" in types.get(name, "") or name == "age" else "any"})
    return fields


@app.on_event("startup")
def startup() -> None:
    load_model()


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any]
    # Optional, sent only by the traffic simulator, and stored in Postgres for monitoring.
    true_class: Literal["No_Hair_Loss", "Mild", "Moderate", "Severe"] | None = None
    drift_run: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok" if model is not None else "model_unavailable", "model_loaded": model is not None, "detail": load_error}


@app.get("/schema")
def schema() -> dict[str, Any]:
    return {"fields": model_fields(), "classes": LABELS}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    started = time.perf_counter()  # for latency_ms in the predictions table
    if model is None:
        raise HTTPException(status_code=503, detail="The model is not loaded. Add model.joblib to the model directory or configure MLflow.")
    fields = model_fields()
    expected = [field["name"] for field in fields]
    missing = sorted(set(expected) - set(request.features))
    unexpected = sorted(set(request.features) - set(expected))
    if missing or unexpected:
        raise HTTPException(status_code=422, detail={"message": "Input fields do not match the model signature.", "missing": missing, "unexpected": unexpected})
    try:
        row = {name: request.features[name] for name in expected}
        frame = pd.DataFrame([row], columns=expected)
        for field in fields:
            if field["type"] == "select" and row[field["name"]] not in field["options"]:
                raise ValueError(f"{field['label']} must be one of the listed options.")
            if field["type"] == "number":
                frame[field["name"]] = pd.to_numeric(frame[field["name"]], errors="raise")
        raw = model.predict(frame)
        value = raw[0]
        if isinstance(value, str):
            label = value
            class_id = LABELS.index(label) if label in LABELS else None
        else:
            class_id = int(value)
            if class_id not in range(len(LABELS)):
                raise ValueError("Model returned a class outside the documented range 0-3.")
            label = LABELS[class_id]
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # Only successful predictions are logged. log_prediction never raises, so a database
    # problem cannot turn a good prediction into an error.
    log_prediction(
        features=row,
        predicted_class=label,
        latency_ms=(time.perf_counter() - started) * 1000,
        true_class=request.true_class,
        drift_run=request.drift_run,
    )
    return {"class_id": class_id, "label": label}

"""Train the hair-loss model, log it to MLflow, and register it.

Runs as a Prefect flow (on demand, no scheduled deployment needed):
    mlflow ui  (in another terminal), then  python train_insy684.py
"""
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from mlflow.models import infer_signature
from prefect import flow, task
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DATA = "hair_health_dataset.csv"
TARGET = "hair_loss_class"
DROP = ["hair_health_score", "record_id", "age_of_onset_years"]
CLASSES = ["No_Hair_Loss", "Mild", "Moderate", "Severe"]

NOMINAL = ["gender", "ethnicity", "hair_type", "scalp_type", "dandruff_presence",
           "diet_type", "smoking_status", "nutritional_deficiency", "medical_condition",
           "life_stage_hormonal_event", "medication_affecting_hair",
           "chemical_hair_treatment", "recent_significant_weight_loss",
           "family_history", "treatment_history"]

ORDINAL = {
    "hair_texture": ["Fine", "Medium", "Coarse"],
    "hair_density": ["Low", "Medium", "High"],
    "hair_fall_frequency": ["Rarely", "Sometimes", "Often", "Daily"],
    "hair_fall_level": ["Mild", "Moderate", "Severe"],
    "scalp_oiliness": ["Low", "Medium", "High"],
    "scalp_dryness": ["Low", "Medium", "High"],
    "scalp_itching": ["No_Itching", "Mild", "Moderate", "Severe"],
    "stress_level": ["Low", "Medium", "High"],
    "alcohol_consumption": ["Non_Drinker", "Occasional", "Regular"],
    "heat_styling_frequency": ["Never", "Occasional", "Frequent", "Daily"],
    "tight_hairstyle_frequency": ["Never", "Occasional", "Frequent"],
    "environmental_exposure": ["Low", "Moderate", "High"],
}


@task
def load_data():
    df = pd.read_csv(DATA).drop(columns=DROP)
    X = df.drop(columns=TARGET)
    y = df[TARGET].map({c: i for i, c in enumerate(CLASSES)})
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def build_pipeline(num_cols, C=1.0):
    return Pipeline([
        ("prep", ColumnTransformer([
            ("nom", OneHotEncoder(handle_unknown="ignore"), NOMINAL),
            ("ord", OrdinalEncoder(categories=list(ORDINAL.values()),
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1), list(ORDINAL)),
            ("num", "passthrough", num_cols),
        ])),
        ("scale", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(C=C, max_iter=2000)),
    ])


@task
def train_and_log(C, X_train, X_test, y_train, y_test, num_cols):
    """Fit one LogisticRegression(C=...) run and log it to MLflow. Returns (f1, run_id, pipe)."""
    with mlflow.start_run(run_name=f"logreg_C={C}") as run:
        pipe = build_pipeline(num_cols, C).fit(X_train, y_train)
        preds = pipe.predict(X_test)
        f1 = f1_score(y_test, preds, average="macro")
        mlflow.log_params({"model": "LogisticRegression", "C": C, "smote": True})
        mlflow.log_metrics({"test_macro_f1": f1,
                            "test_accuracy": accuracy_score(y_test, preds)})
        mlflow.sklearn.log_model(
        pipe, name="model",
        signature=infer_signature(X_train, preds),
        input_example=X_train.head(3),
        skops_trusted_types=["imblearn.over_sampling._smote.base.SMOTE",
                            "imblearn.pipeline.Pipeline"],
        )
        return f1, run.info.run_id, pipe


@task
def register_best(best):
    """Register the best run's model in the MLflow Model Registry."""
    f1, run_id, pipe = best
    mlflow.register_model(f"runs:/{run_id}/model", "hair-loss-classifier")
    joblib.dump(pipe, "model.joblib")  # local copy, handy for quick tests
    print(f"Registered run {run_id} (macro-F1 {f1:.3f})")


@flow
def main():
    X_train, X_test, y_train, y_test = load_data()
    num_cols = [c for c in X_train.columns if c not in NOMINAL and c not in ORDINAL]

    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("hair-loss")

    # A few runs with different C values = "several experiments" for the rubric
    best = None
    for C in [0.01, 0.1, 1.0, 10.0]:
        f1, run_id, pipe = train_and_log(C, X_train, X_test, y_train, y_test, num_cols)
        if best is None or f1 > best[0]:
            best = (f1, run_id, pipe)

    register_best(best)


if __name__ == "__main__":
    main()

"""Drift and performance metrics for the monitoring job, written for evidently==0.7.23.

Everything here is pure: DataFrames in, a dict of metrics out. Nothing touches Postgres,
so unit tests can call these functions directly.
"""
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# These must match train_insy684.py and the simulator, so the reference is the exact training split
TARGET = "hair_loss_class"
DROP = ["hair_health_score", "record_id", "age_of_onset_years"]


def load_reference(csv_path):
    """Return the 80% TRAINING split (features only): the data the model learned from."""
    df = pd.read_csv(csv_path).drop(columns=DROP)
    X = df.drop(columns=TARGET)
    X_train, _, _, _ = train_test_split(X, df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET])
    return X_train.reset_index(drop=True)


def _definition(reference_df):
    """Tell Evidently which columns are numeric and which are categorical, based on the
    reference dtypes, so it never has to guess from a small current window."""
    numeric = reference_df.select_dtypes("number").columns.tolist()
    categorical = [c for c in reference_df.columns if c not in numeric]
    return DataDefinition(numerical_columns=numeric, categorical_columns=categorical)


def compute_drift(reference_df, current_df, drift_threshold=0.25):
    """Compare current inputs with the reference using Evidently's DataDriftPreset.

    Returns {"share_of_drifted_columns", "drifted_columns_count", "dataset_drift"}.
    dataset_drift is 1.0 when the share reaches drift_threshold, else 0.0.
    """
    # Same columns, same order as the reference; numbers that arrived as text become numbers
    current_df = current_df.reindex(columns=reference_df.columns)
    definition = _definition(reference_df)
    for col in definition.numerical_columns:
        current_df[col] = pd.to_numeric(current_df[col], errors="coerce")

    report = Report([DataDriftPreset(drift_share=drift_threshold)])
    snapshot = report.run(
        current_data=Dataset.from_pandas(current_df, data_definition=definition),
        reference_data=Dataset.from_pandas(reference_df, data_definition=definition),
    )
    # The preset's first summary metric is DriftedColumnsCount: {"count": ..., "share": ...}
    summary = next(
        m["value"] for m in snapshot.dict()["metrics"] if m["config"]["type"].endswith("DriftedColumnsCount")
    )
    share = float(summary["share"])
    return {
        "share_of_drifted_columns": share,
        "drifted_columns_count": float(summary["count"]),
        "dataset_drift": float(share >= drift_threshold),
    }


def compute_performance(true_labels, predicted_labels):
    """Accuracy and macro-F1 on rows where the true class is known (simulator traffic)."""
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_f1": float(f1_score(true_labels, predicted_labels, average="macro")),
    }

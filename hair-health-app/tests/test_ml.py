"""ML-focused tests for the hair-loss classification pipeline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from train_insy684 import (  # noqa: E402
    CLASSES,
    DROP,
    NOMINAL,
    ORDINAL,
    TARGET,
    build_pipeline,
    load_data,
)


@pytest.fixture(scope="module")
def dataset():
    return pd.read_csv(ROOT / "hair_health_dataset.csv")


@pytest.fixture(scope="module")
def trained_model():
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(ROOT)
        X_train, X_test, y_train, y_test = load_data.fn()

    num_cols = [
        c for c in X_train.columns
        if c not in NOMINAL and c not in ORDINAL
    ]

    model = build_pipeline(num_cols, C=10.0)
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def test_data_validation(dataset, trained_model):
    """Check required columns, target labels and data leakage."""
    required = set(NOMINAL) | set(ORDINAL) | set(DROP) | {TARGET}

    assert required.issubset(dataset.columns)
    assert not dataset[TARGET].isna().any()
    assert set(dataset[TARGET].unique()) == set(CLASSES)

    _, X_train, X_test, _, _ = trained_model

    assert len(X_train.columns) == 34
    assert not set(DROP).intersection(X_train.columns)
    assert TARGET not in X_train.columns
    assert list(X_train.columns) == list(X_test.columns)


def test_preprocessing(trained_model):
    """Check feature transformation and ordinal encoding."""
    model, X_train, X_test, _, _ = trained_model
    prep = model.named_steps["prep"]

    transformed = prep.transform(X_test.head(5))

    assert transformed.shape[0] == 5
    assert transformed.shape[1] == len(prep.get_feature_names_out())

    values = (
        transformed.toarray()
        if hasattr(transformed, "toarray")
        else transformed
    )
    assert np.isfinite(values).all()

    row = X_train.iloc[[0]].copy()
    row["stress_level"] = "High"

    ordinal = prep.named_transformers_["ord"]
    encoded = ordinal.transform(row[list(ORDINAL)])

    stress_index = list(ORDINAL).index("stress_level")
    assert encoded[0, stress_index] == 2


def test_model_beats_baseline(trained_model):
    """Check that the trained model beats a stratified baseline."""
    model, X_train, X_test, y_train, y_test = trained_model

    baseline = DummyClassifier(
        strategy="stratified",
        random_state=42,
    )
    baseline.fit(X_train, y_train)

    model_f1 = f1_score(
        y_test,
        model.predict(X_test),
        average="macro",
    )

    baseline_f1 = f1_score(
        y_test,
        baseline.predict(X_test),
        average="macro",
    )

    assert model_f1 > baseline_f1


def test_sensible_predictions(trained_model):
    """Check valid classes and probability distributions."""
    model, _, X_test, _, _ = trained_model

    sample = X_test.head(20)
    predictions = model.predict(sample)
    probabilities = model.predict_proba(sample)

    assert len(predictions) == len(sample)
    assert set(predictions).issubset(range(len(CLASSES)))
    assert probabilities.shape == (len(sample), len(CLASSES))
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_family_history_effect(trained_model):
    """Check that family history increases predicted hair-loss risk."""
    model, _, X_test, _, _ = trained_model

    without_history = X_test.copy()
    with_history = X_test.copy()

    without_history["family_history"] = "No"
    with_history["family_history"] = "Yes"

    risk_without = model.predict_proba(without_history)[:, 2:].sum(axis=1)
    risk_with = model.predict_proba(with_history)[:, 2:].sum(axis=1)

    assert risk_with.mean() > risk_without.mean()

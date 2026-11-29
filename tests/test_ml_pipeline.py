import pytest

from telco_churn.artifacts import load_model, save_model
from telco_churn.pipeline import build_pipeline


def test_missing_required_feature(synthetic_data):
    """The pipeline must reject input when a required feature is missing."""

    X, y = synthetic_data

    # Train the pipeline with all required features
    model = build_pipeline()
    model.fit(X, y)

    # Remove one required feature
    X_missing = X.drop(columns=["tenure"])

    # Prediction must fail because the feature is missing
    with pytest.raises(ValueError, match="columns are missing"):
        model.predict(X_missing)


def test_missing_values_and_unknown_categories(synthetic_data):
    """The pipeline must handle missing values and unseen categories."""

    X, y = synthetic_data

    model = build_pipeline()
    model.fit(X, y)

    # Create new observations with missing and unknown values
    X_new = X.iloc[:2].copy()

    X_new.loc[X_new.index[0], "TotalCharges"] = float("nan")
    X_new.loc[X_new.index[1], "Contract"] = "Special Contract"

    # Prediction must complete without errors
    predictions = model.predict(X_new)

    assert len(predictions) == 2
    assert set(predictions).issubset({0, 1})


import numpy as np


def test_probability_contract(synthetic_data):
    """Predicted probabilities must satisfy the binary classification contract."""

    X, y = synthetic_data

    model = build_pipeline()
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    # Check probability matrix shape
    assert probabilities.shape == (len(X), 2)

    # Check that all probabilities are finite
    assert np.isfinite(probabilities).all()

    # Check probability range
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    # Check that each row sums to 1
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    # Locate the positive class (Churn = 1)
    positive_index = list(model.classes_).index(1)
    positive_probabilities = probabilities[:, positive_index]

    assert len(positive_probabilities) == len(X)


def test_serialization_preserves_predictions(synthetic_data, tmp_path):
    """Saving and loading must preserve predictions and probabilities."""

    X, y = synthetic_data

    model = build_pipeline()
    model.fit(X, y)

    # Predictions before serialization
    predictions_before = model.predict(X)
    probabilities_before = model.predict_proba(X)

    # Save the model in a temporary directory
    model_path = tmp_path / "test_model.joblib"
    save_model(model, model_path)

    # Reload the saved model
    loaded_model = load_model(model_path)

    # Predictions after serialization
    predictions_after = loaded_model.predict(X)
    probabilities_after = loaded_model.predict_proba(X)

    # Compare predictions and probabilities
    np.testing.assert_array_equal(predictions_before, predictions_after)

    np.testing.assert_allclose(probabilities_before, probabilities_after)

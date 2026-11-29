
import json
import subprocess
import tempfile
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from telco_churn.data import load_data, split_data
from telco_churn.pipeline import (
    build_pipeline,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)
from telco_churn.metadata import calculate_file_hash


# ==========================================
# 1. CONFIGURATION
# ==========================================

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "telco-churn-tp03"

RANDOM_STATE = 42
DATA_PATH = "data/raw/telco.csv"
THRESHOLD = 0.5

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODELS = {
    "logistic-regression": LogisticRegression(max_iter=1000),

    "decision-tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=RANDOM_STATE,
    ),

    "random-forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}


# ==========================================
# 2. EVALUATION
# ==========================================

def evaluate_model(model, X_valid, y_valid):

    positive_index = list(model.classes_).index(1)

    positive_scores = model.predict_proba(X_valid)[:, positive_index]

    predictions = (positive_scores >= THRESHOLD).astype(int)

    metrics = {
        "val_average_precision": average_precision_score(
            y_valid, positive_scores
        ),
        "val_precision": precision_score(
            y_valid, predictions, zero_division=0
        ),
        "val_recall": recall_score(
            y_valid, predictions, zero_division=0
        ),
        "val_f1": f1_score(
            y_valid, predictions, zero_division=0
        ),
    }

    matrix = confusion_matrix(
        y_valid,
        predictions,
        labels=[0, 1],
    )

    return metrics, matrix


# ==========================================
# 3. MAIN WORKFLOW
# ==========================================

def main():

    # Connect to MLflow
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load and split data
    df = load_data(DATA_PATH)

    train_df, valid_df, test_df = split_data(df)

    X_train = train_df[FEATURES].copy()
    y_train = train_df["Churn"].map({"No": 0, "Yes": 1})

    X_valid = valid_df[FEATURES].copy()
    y_valid = valid_df["Churn"].map({"No": 0, "Yes": 1})

    print("Train size:", len(X_train))
    print("Validation size:", len(X_valid))
    print("Test size:", len(test_df))
    print("Test set is reserved and will not be evaluated.")

    # Dataset tracking
    train_tracking_df = X_train.copy()
    train_tracking_df["Churn"] = y_train

    valid_tracking_df = X_valid.copy()
    valid_tracking_df["Churn"] = y_valid

    train_dataset = mlflow.data.from_pandas(
        train_tracking_df,
        name="telco_train",
        targets="Churn",
    )

    valid_dataset = mlflow.data.from_pandas(
        valid_tracking_df,
        name="telco_validation",
        targets="Churn",
    )

    # Provenance
    data_hash = calculate_file_hash(DATA_PATH)

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    provenance = {
        "dataset": {
            "path": DATA_PATH,
            "sha256": data_hash,
        },
        "git_commit": git_commit,
        "features": FEATURES,
        "target": "Churn",
        "class_mapping": {
            "No": 0,
            "Yes": 1,
        },
        "split": {
            "random_state": RANDOM_STATE,
            "strategy": "stratified",
            "train_size": len(train_df),
            "validation_size": len(valid_df),
            "test_size": len(test_df),
            "train_customer_ids": train_df["customerID"].tolist(),
            "validation_customer_ids": valid_df["customerID"].tolist(),
            "test_customer_ids": test_df["customerID"].tolist(),
        },
        "evaluation": {
            "primary_metric": "Average Precision",
            "threshold": THRESHOLD,
            "positive_class": 1,
            "test_set_used": False,
        },
    }

    # ==========================================
    # 4. TRAIN AND REGISTER RANDOM FOREST
    # ==========================================

    for run_name, classifier in MODELS.items():

        # Reuse the previous comparison:
        # only Random Forest needs to be trained and registered.
        if run_name != "random-forest":
            continue

        print(f"\nTraining and tracking: {run_name}")

        pipeline = build_pipeline(classifier)

        with mlflow.start_run(run_name=f"{run_name}-registered") as run:

            # Parameters
            params = {
                "model_type": classifier.__class__.__name__,
                "random_state": RANDOM_STATE,
                "threshold": THRESHOLD,
            }

            params.update({
                f"model_{key}": str(value)
                for key, value in classifier.get_params().items()
            })

            mlflow.log_params(params)

            # Provenance tags
            mlflow.set_tags({
                "git_commit": git_commit,
                "data_sha256": data_hash,
            })

            # Dataset inputs
            mlflow.log_input(
                train_dataset,
                context="training",
            )

            mlflow.log_input(
                valid_dataset,
                context="validation",
            )

            # Train complete preprocessing + classifier pipeline
            start_time = time.perf_counter()

            pipeline.fit(X_train, y_train)

            fit_time = time.perf_counter() - start_time

            # Evaluate on validation set
            metrics, matrix = evaluate_model(
                pipeline,
                X_valid,
                y_valid,
            )

            metrics["fit_time_seconds"] = fit_time

            mlflow.log_metrics(metrics)

            # Save confusion matrix
            with tempfile.TemporaryDirectory() as temp_dir:

                matrix_path = Path(temp_dir) / "confusion_matrix.csv"

                matrix_df = pd.DataFrame(
                    matrix,
                    index=["Actual_No", "Actual_Yes"],
                    columns=["Predicted_No", "Predicted_Yes"],
                )

                matrix_df.to_csv(matrix_path)

                mlflow.log_artifact(str(matrix_path))

            # Save provenance
            mlflow.log_dict(
                provenance,
                "provenance.json",
            )

            # ==========================================
            # 5. LOG AND REGISTER THE COMPLETE PIPELINE
            # ==========================================

            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="churn_pipeline",
                input_example=X_train.head(3),
                registered_model_name="telco-churn",
                serialization_format="cloudpickle",
                                                  )
            print("Run ID:", run.info.run_id)
            print("Metrics:", metrics)
            print("Model URI:", model_info.model_uri)

            # Assign candidate alias
            client = mlflow.MlflowClient()

            version = model_info.registered_model_version

            client.set_registered_model_alias(
                name="telco-churn",
                alias="candidate",
                version=version,
            )

            print("Registered model: telco-churn")
            print("Model version:", version)
            print("Alias: candidate")

    print("\nRandom Forest model successfully registered.")


if __name__ == "__main__":
    main()

# Telco Churn Prediction — MLOps TP02 & TP03

## Project description

This project predicts customer churn using a reusable Scikit-learn training pipeline and MLflow experiment tracking.

The target variable is `Churn`:

- `0`: No churn
- `1`: Churn

## Installation

Install dependencies with:

```bash
uv sync
```

## Data

Place the original dataset at:

`data/raw/telco.csv`

The dataset is split into:

- 60% training
- 20% validation
- 20% testing

The split is stratified and uses random state 42.

`customerID` is used only for identification and split verification. It is not used as a model feature.

## Features

Numeric:

- tenure
- MonthlyCharges
- TotalCharges

Categorical:

- Contract
- InternetService
- PaymentMethod

## TP02 — Training

Run the complete training workflow:

```bash
uv run python -m telco_churn.workflow
```

The workflow trains the selected Random Forest pipeline, evaluates it on the validation set, and saves the model and metadata.

## TP02 — Saved artifacts

- `models/churn_pipeline.joblib`: fitted preprocessing and classification pipeline.
- `models/metadata.json`: model parameters, validation metrics, split information, data hash, and environment information.
- `reports/comparison_results.csv`: model comparison results.
- `reports/selection_note.txt`: model selection rationale.

## TP03 — MLflow experiment tracking

### Start the MLflow tracking server

From the project root:

```bash
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

Open the MLflow UI:

`http://127.0.0.1:5000`

### Track and compare experiments

In another terminal:

```bash
PYTHONIOENCODING=utf-8 uv run python scripts/track_experiments.py
```

The script records:

- Model parameters
- Validation metrics
- Training duration
- Git commit and dataset SHA256 hash
- Training and validation dataset inputs
- Confusion matrix
- Provenance information

Three candidate models were compared:

- Logistic Regression
- Decision Tree
- Random Forest

Average Precision is the primary selection metric. The test set is reserved and is not used for model selection.

### Selected model

The selected model is Random Forest:

- `n_estimators=100`
- `max_depth=8`
- `random_state=42`
- `n_jobs=-1`

Validation Average Precision: approximately `0.6696`.

### Model Registry

The complete fitted preprocessing and classification pipeline is registered in MLflow.

- Registered model name: `telco-churn`
- Registered version: `1`
- Alias: `candidate`

The model is logged using the cloudpickle serialization format.

### Load the registered model and make predictions

Run the inference script:

```bash
uv run python scripts/predict_registered.py
```

The script loads the model using:

```python
model = mlflow.sklearn.load_model("models:/telco-churn@candidate")
```

It retrieves the registered model through its alias and performs predictions without retraining.

### MLflow storage

- `mlflow.db`: experiment metadata, runs, parameters, metrics, and model registry information.
- `mlartifacts/`: model files, artifacts, and associated files.

Both must be preserved to retain the complete local MLflow tracking history and registered model.

The tracking server must be running when executing the tracking and inference scripts.

## Prediction example

```python
import pandas as pd
from telco_churn.artifacts import load_model

model = load_model()

X_new = pd.DataFrame(
    [
        {
            "tenure": 12,
            "MonthlyCharges": 70,
            "TotalCharges": 840,
            "Contract": "Month-to-month",
            "InternetService": "DSL",
            "PaymentMethod": "Electronic check",
        }
    ]
)

prediction = model.predict(X_new)
probability = model.predict_proba(X_new)[:, 1]

print(prediction)
print(probability)
```

## Preprocessing

- Missing numeric values are replaced with the training median.
- Numeric features are standardized.
- Missing categorical values are replaced with the most frequent training value.
- Categorical features are one-hot encoded.
- Unknown categories are ignored during prediction.

The fitted preprocessing steps are saved together with the classifier.

## TP04 — Testing and Code Quality

### Run automated tests

Run the four focused tests:

```bash
uv run pytest -v

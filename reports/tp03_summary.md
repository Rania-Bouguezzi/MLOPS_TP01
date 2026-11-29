# TP03 — Track, Compare and Recover ML Experiments with MLflow

## 1. Experiment comparison

Three candidate models were evaluated using the same training and validation split. Average Precision (AP) was the primary selection metric.

| Model               | Validation AP | Precision |   Recall | F1-score | Fit time (s) | Run ID                             |
| ------------------- | ------------: | --------: | -------: | -------: | -----------: | ---------------------------------- |
| Logistic Regression |      0.647466 |  0.664430 | 0.529412 | 0.589286 |       0.0469 | `0297b239b4a9486cbfc6d94edad0666d` |
| Decision Tree       |      0.603324 |  0.630252 | 0.601604 | 0.615595 |       0.0452 | `27083837558b4105ac07b1669f011b75` |
| Random Forest       |  **0.669613** |  0.647458 | 0.510695 | 0.571001 |       0.3954 | `be0a8770e92b472b89eb7e520b6f8fef` |

### Model selection

Random Forest was selected because it achieved the highest validation Average Precision (0.669613), which was the primary evaluation criterion.

The Decision Tree achieved higher recall and F1-score, but the selection was based on Average Precision.

All three models used the same data split and evaluation procedure. The test set was not used for model selection.

**Evidence:** Add a screenshot of the MLflow experiment comparison to `reports/figures/tp03_model_comparison.png`.

## 2. Selected model and provenance

The selected model was trained and logged in MLflow as a separate registered run.

- Model: Random Forest
- Run ID: `8a279c85a9b84f9ba842873999ddb476`
- Validation Average Precision: `0.669613`
- Validation Precision: `0.647458`
- Validation Recall: `0.510695`
- Validation F1-score: `0.571001`
- Fit time: `0.365736` seconds
- Model URI: `models:/m-2db5f56852fc48be8f75c825b52984ae`

### Dataset and Git provenance

- Dataset path: `data/raw/telco.csv`
- Dataset SHA256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- Git commit: `91271c30f44cbd4f4aa02c8ceeed611074901208`

### Data preparation

The dataset was divided into three stratified subsets:

| Subset     | Number of rows |
| ---------- | -------------: |
| Training   |          4,225 |
| Validation |          1,409 |
| Test       |          1,409 |

The model used six input features:

- Numeric: `tenure`, `MonthlyCharges`, `TotalCharges`
- Categorical: `Contract`, `InternetService`, `PaymentMethod`

The target was `Churn`, encoded as 1 for Yes and 0 for No. The `customerID` column was excluded from the model features.

The preprocessing pipeline includes median imputation and standardization for numeric features, and most-frequent imputation and one-hot encoding for categorical features.

**Evidence:** Add a screenshot of the selected MLflow run showing its parameters, metrics, tags and dataset inputs to `reports/figures/tp03_selected_run.png`.

## 3. Model Registry

The selected Random Forest pipeline was registered in MLflow.

- Registered model name: `telco-churn`
- Model version: `1`
- Alias: `candidate`
- Source run ID: `8a279c85a9b84f9ba842873999ddb476`
- Serialization format: `cloudpickle`

The `candidate` alias points to version 1 of the registered model.

**Evidence:** Add a screenshot of the MLflow Model Registry showing the model name, version and alias to `reports/figures/tp03_model_registry.png`.

## 4. Model recovery and inference

The registered model was loaded using its alias, without retraining it.

Command:

```bash
uv run python scripts/predict_registered.py
```

The script loads `models:/telco-churn@candidate` and generates predictions for five validation examples.

Observed predictions:

| Customer | Prediction | Churn probability |
| -------- | ---------- | ----------------: |
| 1        | No Churn   |            0.4332 |
| 2        | No Churn   |            0.3773 |
| 3        | No Churn   |            0.3643 |
| 4        | Churn      |            0.6501 |
| 5        | No Churn   |            0.3304 |

The model was successfully loaded from the Registry and inference completed successfully.

## 5. Persistence test

The MLflow tracking server was stopped and restarted using the same backend database and artifact directory.

Server command:

```bash
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

After restarting the server, the inference script was executed again.

The registered model version, source run ID, predictions and probabilities remained identical.

This confirms that the experiment metadata, model Registry information and model artifacts persisted across a server restart.

## 6. Storage and portability

This project uses two local storage locations:

- `mlflow.db`: SQLite backend store containing experiment metadata, runs, parameters, metrics, tags and Registry information.
- `mlartifacts/`: artifact store containing logged model files and other experiment artifacts.

Both locations are required to preserve the complete local MLflow history and recover the registered model.

The local tracking URI (`http://127.0.0.1:5000`) is only accessible from the machine running the server. Another machine would need access to a shared MLflow tracking server and an accessible artifact store, or a properly transferred database and artifact directory with the server configured accordingly.

The model uses cloudpickle serialization. Such serialized models should only be loaded from trusted sources.

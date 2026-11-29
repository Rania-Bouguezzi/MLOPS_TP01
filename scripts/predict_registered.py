
import mlflow
import mlflow.sklearn

from telco_churn.data import load_data, split_data
from telco_churn.pipeline import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

TRACKING_URI = "http://127.0.0.1:5000"
MODEL_URI = "models:/telco-churn@candidate"
DATA_PATH = "data/raw/telco.csv"

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ==========================================
# 2. CONNECT TO MLFLOW
# ==========================================

mlflow.set_tracking_uri(TRACKING_URI)

client = mlflow.MlflowClient()

version = client.get_model_version_by_alias(
    name="telco-churn",
    alias="candidate",
)

print("Registered model: telco-churn")
print("Model version:", version.version)
print("Source run ID:", version.run_id)


# ==========================================
# 3. LOAD MODEL WITHOUT TRAINING
# ==========================================

print("\nLoading registered model...")

model = mlflow.sklearn.load_model(MODEL_URI)

print("Model successfully loaded.")


# ==========================================
# 4. PREPARE NEW INPUT DATA
# ==========================================

df = load_data(DATA_PATH)

train_df, valid_df, test_df = split_data(df)

# Use five validation records as inference examples.
# This script does not fit or retrain the model.
X_new = valid_df[FEATURES].head(5).copy()


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

predictions = model.predict(X_new)

positive_index = list(model.classes_).index(1)

probabilities = model.predict_proba(X_new)[:, positive_index]


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\nPredictions:")

for i, (prediction, probability) in enumerate(
    zip(predictions, probabilities)
):
    label = "Churn" if prediction == 1 else "No Churn"

    print(
        f"Customer {i + 1}: "
        f"{label} | "
        f"Churn probability: {probability:.4f}"
    )

print("\nInference completed successfully.")

import pandas as pd
import pytest


@pytest.fixture
def synthetic_data():
    """Create a small synthetic Telco dataset for unit tests."""

    data = {
        "tenure": [1, 5, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 3, 15, 27, 72],
        "MonthlyCharges": [
            29.5,
            45.2,
            55.0,
            65.3,
            75.0,
            80.5,
            90.0,
            95.2,
            100.0,
            85.5,
            70.0,
            60.5,
            35.0,
            50.0,
            78.0,
            105.0,
        ],
        "TotalCharges": [
            29.5,
            226.0,
            660.0,
            1175.4,
            1800.0,
            2415.0,
            3240.0,
            3998.4,
            4800.0,
            4617.0,
            4200.0,
            3993.0,
            105.0,
            750.0,
            2106.0,
            7560.0,
        ],
        "Contract": [
            "Month-to-month",
            "Month-to-month",
            "One year",
            "Month-to-month",
            "Two year",
            "One year",
            "Two year",
            "Month-to-month",
            "Two year",
            "One year",
            "Two year",
            "Two year",
            "Month-to-month",
            "One year",
            "Month-to-month",
            "Two year",
        ],
        "InternetService": [
            "DSL",
            "Fiber optic",
            "DSL",
            "Fiber optic",
            "No",
            "DSL",
            "Fiber optic",
            "DSL",
            "No",
            "Fiber optic",
            "DSL",
            "No",
            "Fiber optic",
            "DSL",
            "Fiber optic",
            "No",
        ],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer",
            "Electronic check",
            "Credit card",
            "Mailed check",
            "Bank transfer",
            "Electronic check",
            "Credit card",
            "Bank transfer",
            "Mailed check",
            "Credit card",
            "Electronic check",
            "Bank transfer",
            "Mailed check",
            "Credit card",
        ],
        "Churn": [1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0],
    }

    df = pd.DataFrame(data)

    X = df.drop(columns="Churn")
    y = df["Churn"]

    return X, y

from pathlib import Path
import joblib
import pandas as pd
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
SALES_FEATURES = [
    "Category",
    "Product",
    "Quantity",
    "Unit_Price_INR",
    "Discount_Pct",
    "Order_Year",
    "Order_Month",
    "Order_DayOfWeek",
    "Is_Weekend",
    "Payment_Method",
    "Fulfillment",
    "Ship_State",
]

WEEKLY_FEATURES = [
    "Week",
    "Year",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_4",
]

RETURN_FEATURES = [
    "Category",
    "Product",
    "Quantity",
    "Unit_Price_INR",
    "Discount_Pct",
    "Payment_Method",
    "Fulfillment",
    "Ship_State",
]


def load_model(model_name):
    """Load a trained model."""

    model_path = MODEL_DIR / model_name

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    return joblib.load(model_path)


def create_input(values, features):
    """Convert input dictionary into a DataFrame."""

    missing = [
        feature for feature in features
        if feature not in values
    ]

    if missing:
        raise ValueError(f"Missing input features: {missing}")

    return pd.DataFrame([
        {
            feature: values[feature]
            for feature in features
        }
    ])


def predict_order_sales(values):
    """Predict sales for an individual order."""

    model = load_model("random_forest_sales.pkl")

    input_data = create_input(
        values,
        SALES_FEATURES,
    )

    prediction = model.predict(input_data)

    return float(prediction[0])


def predict_weekly_sales(values):
    """Predict weekly sales using the previous four weeks."""

    model = load_model("weekly_sales_model.pkl")

    input_data = create_input(
        values,
        WEEKLY_FEATURES,
    )

    prediction = model.predict(input_data)

    return float(prediction[0])


def predict_return_outcome(values):
    """
    Classify an order as Returned (1) or Not Returned (0).

    This is completed-order outcome classification,
    not validated pre-delivery return prediction.
    """

    model = load_model("random_forest_return_model.pkl")

    input_data = create_input(
        values,
        RETURN_FEATURES,
    )
    prediction = model.predict(input_data)
    return int(prediction[0])
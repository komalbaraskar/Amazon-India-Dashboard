from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_sales.csv"
FEATURE_FILE = BASE_DIR / "data" / "processed" / "sales_features.csv"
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
def load_sales_data():
    """Load dataset and prepare date-based features."""

    if FEATURE_FILE.exists():
        df = pd.read_csv(FEATURE_FILE, parse_dates=["Order_Date"])
    elif DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE, parse_dates=["Order_Date"])
    else:
        raise FileNotFoundError("Cleaned sales dataset not found.")

    date_features = [
        "Order_Year",
        "Order_Month",
        "Order_DayOfWeek",
        "Is_Weekend",
    ]

    if not all(col in df.columns for col in date_features):
        df["Order_Year"] = df["Order_Date"].dt.year
        df["Order_Month"] = df["Order_Date"].dt.month
        df["Order_DayOfWeek"] = df["Order_Date"].dt.dayofweek
        df["Is_Weekend"] = (
            df["Order_DayOfWeek"] >= 5
        ).astype(int)
    return df
def train_order_sales_model(df):
    """Train and save the Random Forest sales prediction model."""
    required_columns = SALES_FEATURES + ["Total_Sales_INR"]
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    training_df = df[required_columns].dropna()
    X = training_df[SALES_FEATURES]
    y = training_df["Total_Sales_INR"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    categorical_features = [
        "Category",
        "Product",
        "Payment_Method",
        "Fulfillment",
        "Ship_State",
    ]

    numerical_features = [
        "Quantity",
        "Unit_Price_INR",
        "Discount_Pct",
        "Order_Year",
        "Order_Month",
        "Order_DayOfWeek",
        "Is_Weekend",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            (
                "numerical",
                "passthrough",
                numerical_features,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "random_forest_sales.pkl"
    joblib.dump(model, model_path)

    print("\nOrder-Level Sales Model")
    print("-----------------------")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))
    print("Model saved:", model_path)

def train_weekly_sales_model(df):
    """Train and save the weekly sales forecasting model."""

    weekly_sales = (
        df.groupby(df["Order_Date"].dt.to_period("W"))
        .agg(Total_Sales=("Total_Sales_INR", "sum"))
        .reset_index()
    )

    weekly_sales["Order_Date"] = (
        weekly_sales["Order_Date"].dt.to_timestamp()
    )

    weekly_sales = weekly_sales.sort_values(
        "Order_Date"
    ).reset_index(drop=True)

    weekly_sales["Week"] = (
        weekly_sales["Order_Date"]
        .dt.isocalendar()
        .week.astype(int)
    )

    weekly_sales["Year"] = weekly_sales["Order_Date"].dt.year

    for lag in range(1, 5):
        weekly_sales[f"Lag_{lag}"] = (
            weekly_sales["Total_Sales"].shift(lag)
        )

    forecast_df = weekly_sales.dropna().copy()

    features = [
        "Week",
        "Year",
        "Lag_1",
        "Lag_2",
        "Lag_3",
        "Lag_4",
    ]

    X = forecast_df[features]
    y = forecast_df["Total_Sales"]

    train_size = int(len(forecast_df) * 0.80)

    X_train = X.iloc[:train_size]
    X_test = X.iloc[train_size:]

    y_train = y.iloc[:train_size]
    y_test = y.iloc[train_size:]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "weekly_sales_model.pkl"
    joblib.dump(model, model_path)

    print("\nWeekly Sales Forecasting Model")
    print("-------------------------------")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))
    print("Model saved:", model_path)
def main():
    df = load_sales_data()

    train_order_sales_model(df)
    train_weekly_sales_model(df)
if __name__ == "__main__":
    main()
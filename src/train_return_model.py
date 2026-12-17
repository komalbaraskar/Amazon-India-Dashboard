from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_sales.csv"
MODEL_DIR = BASE_DIR / "models"

FEATURES = [
    "Category",
    "Product",
    "Quantity",
    "Unit_Price_INR",
    "Discount_Pct",
    "Payment_Method",
    "Fulfillment",
    "Ship_State",
]
def load_return_data():
    """Load data and create the return target."""
    if not DATA_FILE.exists():
        raise FileNotFoundError("Cleaned sales dataset not found.")
    df = pd.read_csv(DATA_FILE)
    return_df = df[
        df["Order_Status"].isin(["Delivered", "Returned"])
    ].copy()
    return_df["Is_Returned"] = (
        return_df["Order_Status"] == "Returned"
    ).astype(int)
    return return_df[FEATURES + ["Is_Returned"]].dropna()
def create_preprocessor():
    """Prepare categorical and numerical features."""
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
    ]
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_features,
            ),
        ]
    )
def main():
    return_df = load_return_data()
    X = return_df[FEATURES]
    y = return_df["Is_Returned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=42,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_files = {
        "Logistic Regression": "logistic_return_model.pkl",
        "Random Forest": "random_forest_return_model.pkl",
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        print(f"\n{name} Performance")
        print("-------------------------")
        print(
            "Accuracy:",
            round(accuracy_score(y_test, predictions), 4),
        )
        print(
            "Precision:",
            round(
                precision_score(
                    y_test, predictions, zero_division=0
                ),
                4,
            ),
        )
        print(
            "Recall:",
            round(
                recall_score(
                    y_test, predictions, zero_division=0
                ),
                4,
            ),
        )
        print(
            "F1 Score:",
            round(
                f1_score(
                    y_test, predictions, zero_division=0
                ),
                4,
            ),
        )
        print(
            classification_report(
                y_test,
                predictions,
                target_names=["Not Returned", "Returned"],
                zero_division=0,
            )
        )
        model_path = MODEL_DIR / model_files[name]
        joblib.dump(model, model_path)
        print("Model saved:", model_path)
if __name__ == "__main__":
    main()
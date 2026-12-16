
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "amazon_sales.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "cleaned_sales.csv"


def load_data():
    print("Loading Amazon sales dataset...")
    df = pd.read_csv(RAW_FILE)
    print("Dataset loaded successfully!")
    print("Original shape:", df.shape)
    return df


def clean_data(df):
    print("\nStarting data cleaning...")
    df = df.copy()

    # 1. Remove completely duplicated rows
    df = df.drop_duplicates()

    # 2. Convert order date into datetime
    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"],
        errors="coerce"
    )

    # 3. Convert numerical columns
    numeric_columns = [
        "Quantity",
        "Unit_Price_INR",
        "Total_Sales_INR",
        "Profit_INR"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # 4. Convert discount percentage
    df["Discount_Pct"] = pd.to_numeric(
        df["Discount_Pct"]
        .astype(str)
        .str.replace("%", "", regex=False),
        errors="coerce"
    )

    # 5. Clean text columns
    text_columns = [
        "Order_ID",
        "Category",
        "Product",
        "Payment_Method",
        "Fulfillment",
        "Order_Status",
        "Ship_State"
    ]

    for col in text_columns:
        df[col] = df[col].astype("string").str.strip()

    # 6. Handle missing values in essential columns
    essential_columns = [
        "Order_ID",
        "Order_Date",
        "Category",
        "Product",
        "Quantity",
        "Unit_Price_INR",
        "Discount_Pct",
        "Total_Sales_INR",
        "Profit_INR",
        "Payment_Method",
        "Fulfillment",
        "Order_Status",
        "Ship_State"
    ]
    df = df.dropna(subset=essential_columns)

    # 7. Remove invalid quantities and prices
    df = df[
        (df["Quantity"] > 0) &
        (df["Unit_Price_INR"] >= 0) &
        (df["Total_Sales_INR"] >= 0)
    ]

    # 8. Validate discount percentage
    df = df[
        df["Discount_Pct"].between(0, 100)
    ]

    # 9. Sort by order date
    df = df.sort_values("Order_Date")
    df = df.reset_index(drop=True)
    print("\nData cleaning completed!")
    print("Final shape:", df.shape)
    return df


def save_data(df):
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nCleaned dataset saved successfully!")
    print("Saved at:", OUTPUT_FILE)


def main():
    df = load_data()
    cleaned_df = clean_data(df)
    save_data(cleaned_df)

if __name__ == "__main__":
    main()
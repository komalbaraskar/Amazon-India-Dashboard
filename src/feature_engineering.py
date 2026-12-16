# Feature engineering means creating new useful columns from existing data so that machine learning models can learn patterns more effectively.

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "cleaned_sales.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" / "sales_features.csv"
)

def create_features(df):
    df = df.copy()

    # Extract date features
    df["Order_Year"] = df["Order_Date"].dt.year
    df["Order_Month"] = df["Order_Date"].dt.month
    df["Order_Day"] = df["Order_Date"].dt.day

    df["Order_DayOfWeek"] = (
        df["Order_Date"].dt.dayofweek
    )

    df["Order_Month_Name"] = (
        df["Order_Date"].dt.month_name()
    )

    df["Order_Quarter"] = (
        df["Order_Date"].dt.quarter
    )

    # Weekend indicator
    df["Is_Weekend"] = (
        df["Order_DayOfWeek"] >= 5
    ).astype(int)

    # Discount as decimal
    df["Discount_Rate"] = (
        df["Discount_Pct"] / 100
    )
    return df

def main():
    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["Order_Date"]
    )
    df = create_features(df)
    df.to_csv(
        OUTPUT_FILE,
        index=False
    )
    print("Feature engineering completed!")
    print("New dataset shape:", df.shape)
    print("Saved to:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
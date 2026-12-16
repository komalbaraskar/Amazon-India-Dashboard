
import streamlit as st
import pandas as pd
from pathlib import Path

# Import dashboard modules
from dashboard.overview import show_overview
from dashboard.products import show_products
from dashboard.orders import show_orders
from dashboard.geography import show_geography
from dashboard.ml_predictions import show_ml_predictions

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_sales.csv"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Amazon India AI Dashboard",
    page_icon="📊",
    layout="wide"
)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"],
        errors="coerce"
    )
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found. Please check the cleaned_sales.csv path.")
    st.stop()

except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()
st.title("Amazon India Sales & Profit Dashboard")
st.caption(
    "Interactive business analytics and machine learning insights"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Products",
        "Orders",
        "Geographic Analysis",
        "ML Predictions"
    ]
)
st.sidebar.success("Dashboard loaded successfully!")

if page == "Overview":
    show_overview(df)
elif page == "Products":
    show_products(df)
elif page == "Orders":
    show_orders(df)
elif page == "Geographic Analysis":
    show_geography(df)
elif page == "ML Predictions":
    show_ml_predictions(df, MODEL_DIR)

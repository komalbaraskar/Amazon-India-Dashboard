import streamlit as st
import pandas as pd
import joblib
def load_model(model_path):
    try:
        if not model_path.exists():
            return None

        return joblib.load(model_path)

    except Exception as error:
        st.error(f"Could not load model: {error}")
        return None
def show_ml_predictions(df, model_dir):

    st.header("Machine Learning Predictions")

    st.caption(
        "Explore sales estimation, weekly forecasting "
        "and experimental return classification."
    )

    tab1, tab2, tab3 = st.tabs([
        "Sales Prediction",
        "Weekly Forecasting",
        "Return Classification"
    ])
    with tab1:
        st.subheader("Order-level Sales Estimation")
        model = load_model(
            model_dir / "random_forest_sales.pkl"
        )
        if model is None:
            st.warning("Sales model file not found or could not be loaded.")
        else:
            category = st.selectbox(
                "Category",
                sorted(df["Category"].dropna().unique())
            )

            product = st.selectbox(
                "Product",
                sorted(df["Product"].dropna().unique())
            )

            quantity = st.number_input(
                "Quantity",
                min_value=1,
                value=1
            )

            unit_price = st.number_input(
                "Unit Price (INR)",
                min_value=0.0,
                value=1000.0
            )

            discount = st.number_input(
                "Discount (%)",
                min_value=0.0,
                max_value=100.0,
                value=0.0
            )

            order_year = st.number_input(
                "Order Year",
                min_value=2024,
                max_value=2035,
                value=2026
            )

            order_month = st.selectbox(
                "Order Month",
                list(range(1, 13))
            )

            day_of_week = st.selectbox(
                "Day of Week (Monday=0)",
                list(range(7))
            )

            is_weekend = day_of_week in [5, 6]

            payment = st.selectbox(
                "Payment Method",
                sorted(df["Payment_Method"].dropna().unique())
            )

            fulfillment = st.selectbox(
                "Fulfillment",
                sorted(df["Fulfillment"].dropna().unique())
            )

            state = st.selectbox(
                "Shipping State",
                sorted(df["Ship_State"].dropna().unique())
            )

            if st.button("Predict Order Sales"):

                input_data = pd.DataFrame([{
                    "Category": category,
                    "Product": product,
                    "Quantity": quantity,
                    "Unit_Price_INR": unit_price,
                    "Discount_Pct": discount,
                    "Order_Year": order_year,
                    "Order_Month": order_month,
                    "Order_DayOfWeek": day_of_week,
                    "Is_Weekend": is_weekend,
                    "Payment_Method": payment,
                    "Fulfillment": fulfillment,
                    "Ship_State": state
                }])

                try:
                    prediction = model.predict(input_data)[0]

                    st.success(
                        f"Estimated Order Sales: ₹{prediction:,.2f}"
                    )

                except Exception as error:
                    st.error(f"Prediction failed: {error}")
    with tab2:
        st.subheader("Weekly Sales Forecasting")
        st.warning(
            "Experimental model: current test R² is negative. "
            "Forecasts are not reliable and should not be used "
            "for business decisions."
        )

        model = load_model(
            model_dir / "weekly_sales_model.pkl"
        )

        if model is None:
            st.warning("Weekly sales model file not found or could not be loaded.")

        else:

            week = st.number_input(
                "Week Number",
                min_value=1,
                max_value=53,
                value=20,
                key="weekly_number"
            )

            year = st.number_input(
                "Year",
                min_value=2024,
                max_value=2035,
                value=2026,
                key="weekly_year"
            )

            lag_1 = st.number_input(
                "Previous Week Sales",
                min_value=0.0,
                value=1000000.0
            )

            lag_2 = st.number_input(
                "Sales Two Weeks Ago",
                min_value=0.0,
                value=1000000.0
            )

            lag_3 = st.number_input(
                "Sales Three Weeks Ago",
                min_value=0.0,
                value=1000000.0
            )

            lag_4 = st.number_input(
                "Sales Four Weeks Ago",
                min_value=0.0,
                value=1000000.0
            )

            if st.button("Predict Weekly Sales"):

                input_data = pd.DataFrame([{
                    "Week": week,
                    "Year": year,
                    "Lag_1": lag_1,
                    "Lag_2": lag_2,
                    "Lag_3": lag_3,
                    "Lag_4": lag_4
                }])

                try:
                    prediction = model.predict(input_data)[0]

                    st.info(
                        f"Experimental Weekly Estimate: ₹{prediction:,.2f}"
                    )

                except Exception as error:
                    st.error(f"Prediction failed: {error}")
    with tab3:

        st.subheader("Experimental Return Classification")

        st.info(
            "This model classifies completed orders as Returned "
            "or Delivered using the supplied dataset. It has not "
            "been validated for predicting returns before delivery."
        )

        st.warning(
            "The current Random Forest model has zero recall "
            "for returned orders. Its predictions are not reliable."
        )

        model = load_model(
            model_dir / "random_forest_return_model.pkl"
        )

        if model is None:
            st.warning("Return model file not found or could not be loaded.")

        else:

            category = st.selectbox(
                "Return Category",
                sorted(df["Category"].dropna().unique()),
                key="return_category"
            )

            product = st.selectbox(
                "Return Product",
                sorted(df["Product"].dropna().unique()),
                key="return_product"
            )

            quantity = st.number_input(
                "Return Quantity",
                min_value=1,
                value=1,
                key="return_quantity"
            )

            price = st.number_input(
                "Return Unit Price",
                min_value=0.0,
                value=1000.0,
                key="return_price"
            )

            discount = st.number_input(
                "Return Discount (%)",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                key="return_discount"
            )

            payment = st.selectbox(
                "Return Payment Method",
                sorted(df["Payment_Method"].dropna().unique()),
                key="return_payment"
            )

            fulfillment = st.selectbox(
                "Return Fulfillment",
                sorted(df["Fulfillment"].dropna().unique()),
                key="return_fulfillment"
            )

            state = st.selectbox(
                "Return Shipping State",
                sorted(df["Ship_State"].dropna().unique()),
                key="return_state"
            )

            if st.button("Classify Return Outcome"):

                input_data = pd.DataFrame([{
                    "Category": category,
                    "Product": product,
                    "Quantity": quantity,
                    "Unit_Price_INR": price,
                    "Discount_Pct": discount,
                    "Payment_Method": payment,
                    "Fulfillment": fulfillment,
                    "Ship_State": state
                }])

                try:
                    prediction = model.predict(input_data)[0]

                    if prediction == 1:
                        st.warning("Model classification: Returned")
                    else:
                        st.success("Model classification: Delivered")

                except Exception as error:
                    st.error(f"Classification failed: {error}")

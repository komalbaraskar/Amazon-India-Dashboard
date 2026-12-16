import streamlit as st
import plotly.express as px


def show_geography(df):

    st.header("Geographic Performance")

    state_sales = (
        df.groupby("Ship_State")
        .agg(
            Total_Sales=("Total_Sales_INR", "sum"),
            Total_Profit=("Profit_INR", "sum"),
            Total_Orders=("Order_ID", "nunique")
        )
        .reset_index()
        .sort_values("Total_Sales", ascending=False)
    )

    # State-wise sales
    fig = px.bar(
        state_sales,
        x="Ship_State",
        y="Total_Sales",
        title="State-wise Sales Performance"
    )

    st.plotly_chart(fig, use_container_width=True)

    # State-wise profit
    fig2 = px.bar(
        state_sales,
        x="Ship_State",
        y="Total_Profit",
        title="State-wise Profit Performance"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # State performance table
    st.subheader("State Performance Details")

    st.dataframe(
        state_sales,
        use_container_width=True
    )
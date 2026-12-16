
import streamlit as st
import pandas as pd
import plotly.express as px


def show_overview(df):

    st.header("Business Overview")

    # Calculate KPIs
    total_sales = df["Total_Sales_INR"].sum()
    total_profit = df["Profit_INR"].sum()
    total_orders = df["Order_ID"].nunique()
    total_units = df["Quantity"].sum()

    profit_margin = (
        total_profit / total_sales * 100
        if total_sales > 0 else 0
    )

    aov = (
        total_sales / total_orders
        if total_orders > 0 else 0
    )

    # KPI cards
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Sales", f"₹{total_sales:,.2f}")
    col2.metric("Total Profit", f"₹{total_profit:,.2f}")
    col3.metric("Total Orders", f"{total_orders:,}")

    col4, col5, col6 = st.columns(3)

    col4.metric("Units Sold", f"{total_units:,}")
    col5.metric("Average Order Value", f"₹{aov:,.2f}")
    col6.metric("Profit Margin", f"{profit_margin:.2f}%")

    st.divider()

    # Monthly sales
    st.subheader("Monthly Sales Trend")

    monthly_sales = (
        df.groupby(df["Order_Date"].dt.to_period("M"))
        ["Total_Sales_INR"]
        .sum()
        .reset_index()
    )

    monthly_sales["Order_Date"] = (
        monthly_sales["Order_Date"].astype(str)
    )

    fig = px.line(
        monthly_sales,
        x="Order_Date",
        y="Total_Sales_INR",
        title="Monthly Sales",
        markers=True
    )

    st.plotly_chart(fig, use_container_width=True)

    # Monthly profit
    monthly_profit = (
        df.groupby(df["Order_Date"].dt.to_period("M"))
        ["Profit_INR"]
        .sum()
        .reset_index()
    )

    monthly_profit["Order_Date"] = (
        monthly_profit["Order_Date"].astype(str)
    )

    fig2 = px.bar(
        monthly_profit,
        x="Order_Date",
        y="Profit_INR",
        title="Monthly Profit"
    )

    st.plotly_chart(fig2, use_container_width=True)

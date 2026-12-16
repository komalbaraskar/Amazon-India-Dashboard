
import streamlit as st
import plotly.express as px


def show_products(df):

    st.header("Product Performance Analysis")

    # Category sales
    st.subheader("Sales by Category")

    category_sales = (
        df.groupby("Category")["Total_Sales_INR"]
        .sum()
        .reset_index()
        .sort_values("Total_Sales_INR", ascending=False)
    )

    fig = px.bar(
        category_sales,
        x="Category",
        y="Total_Sales_INR",
        color="Category",
        title="Category-wise Sales"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Category profit
    category_profit = (
        df.groupby("Category")["Profit_INR"]
        .sum()
        .reset_index()
        .sort_values("Profit_INR", ascending=False)
    )

    fig2 = px.bar(
        category_profit,
        x="Category",
        y="Profit_INR",
        color="Category",
        title="Category-wise Profit"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Top 10 products
    st.subheader("Top 10 Products")

    top_products = (
        df.groupby("Product")["Total_Sales_INR"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig3 = px.bar(
        top_products,
        x="Total_Sales_INR",
        y="Product",
        orientation="h",
        title="Top 10 Products by Sales"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Product Sales Details")

    st.dataframe(
        top_products,
        use_container_width=True
    )

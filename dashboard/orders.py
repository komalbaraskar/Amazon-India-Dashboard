
import streamlit as st
import plotly.express as px


def show_orders(df):

    st.header("Order Analysis")

    # Order status distribution
    st.subheader("Order Status Distribution")

    status_counts = (
        df["Order_Status"]
        .value_counts()
        .reset_index()
    )

    status_counts.columns = ["Order_Status", "Count"]

    fig = px.pie(
        status_counts,
        names="Order_Status",
        values="Count",
        title="Orders by Status",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)

    # Payment method
    st.subheader("Payment Method Analysis")

    payment_data = (
        df.groupby("Payment_Method")["Total_Sales_INR"]
        .sum()
        .reset_index()
    )

    fig2 = px.bar(
        payment_data,
        x="Payment_Method",
        y="Total_Sales_INR",
        color="Payment_Method",
        title="Sales by Payment Method"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Fulfillment analysis
    st.subheader("Fulfillment Analysis")

    fulfillment_data = (
        df["Fulfillment"]
        .value_counts()
        .reset_index()
    )

    fulfillment_data.columns = ["Fulfillment", "Orders"]

    fig3 = px.bar(
        fulfillment_data,
        x="Fulfillment",
        y="Orders",
        color="Fulfillment",
        title="Orders by Fulfillment"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.dataframe(
        fulfillment_data,
        use_container_width=True
    )

    # Return and cancellation rates
    total_orders = len(df)

    returned = (df["Order_Status"] == "Returned").sum()
    cancelled = (df["Order_Status"] == "Cancelled").sum()

    return_rate = returned / total_orders * 100 if total_orders else 0
    cancellation_rate = cancelled / total_orders * 100 if total_orders else 0

    col1, col2 = st.columns(2)

    col1.metric("Return Rate", f"{return_rate:.2f}%")
    col2.metric("Cancellation Rate", f"{cancellation_rate:.2f}%")

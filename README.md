# Amazon India AI Sales & Profit Dashboard

An interactive sales analytics and machine learning dashboard built using **Python, Streamlit, Pandas, Plotly and Scikit-learn**.

This project explores a supplied Amazon India sales sample dataset and presents business insights into sales, profit, product performance, order outcomes, payment methods, fulfilment and geographic performance.

> **Dataset note:** The dataset was supplied for this project. Its provenance has not been independently verified. The results should not be interpreted as official Amazon business data.

## 1. Project Overview

The objective of this project is to transform sales records into meaningful business insights through an interactive dashboard.

The dashboard helps users:
- Monitor overall sales and profitability.
- Identify top-performing products and categories.
- Understand order status and payment trends.
- Analyze fulfilment and state-wise performance.
- Explore machine learning predictions and forecasting.

## 2. Dataset

The supplied dataset contains **10,000 rows and 13 columns**, covering **1 January 2024 to 30 August 2026**.

The dataset includes:

- **Order information:** Order ID, Order Date and Order Status.
- **Product information:** Category, Product and Quantity.
- **Financial information:** Unit Price, Discount, Total Sales and Profit.
- **Operational information:** Payment Method, Fulfilment and Shipping State.

It contains 5 product categories, 25 products and 10 shipping states.

## 3. Data Preparation

The original dataset is stored separately in `data/raw/amazon_sales.csv`.

The processed files are:
- `data/processed/cleaned_sales.csv`
- `data/processed/sales_features.csv`

Data preparation included:
- Checking missing values and duplicate records.
- Checking duplicate order IDs.
- Checking data types.
- Converting Order Date into datetime format.
- Checking invalid quantities and negative financial values.
- Verifying the sales calculation against quantity, unit price and discount.

Additional features created include:
- Order Year
- Order Month
- Order Day
- Order Day of Week
- Order Month Name
- Order Quarter
- Is Weekend
- Discount Rate

The original dataset is kept unchanged. Cleaning and feature engineering are performed on separate processed copies.

## 4. KPI Definitions

| KPI | Formula |
|---|---|
| Total Sales | Sum of Total_Sales_INR |
| Total Profit | Sum of Profit_INR |
| Total Orders | Count of unique Order_ID |
| Units Sold | Sum of Quantity |
| Average Order Value | Total Sales / Total Orders |
| Profit Margin | (Total Profit / Total Sales) × 100 |
| Return Rate | (Returned Orders / Total Orders) × 100 |
| Cancellation Rate | (Cancelled Orders / Total Orders) × 100 |

Return and cancellation rates use all records in the supplied dataset as the denominator.

## 5. Dashboard Pages

### Overview
- Total Sales
- Total Profit
- Total Orders
- Units Sold
- Average Order Value
- Profit Margin
- Monthly Sales Trend
- Monthly Profit Trend

### Products
- Category-wise Sales
- Category-wise Profit
- Top 10 Products by Sales
- Product Sales Details

### Orders
- Order Status Distribution
- Payment Method Analysis
- Fulfilment Analysis
- Return Rate
- Cancellation Rate

### Geographic Analysis
- State-wise Sales
- State-wise Profit
- State Performance Details

### ML Predictions
- Order-level Sales Estimation
- Weekly Sales Forecasting
- Experimental Return Outcome Classification

## 6. Machine Learning Models

### 6.1 Order-level Sales Estimation

Models evaluated:
- Linear Regression
- Random Forest Regressor

Target variable: `Total_Sales_INR`

Reported test-set results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 6,254.85 | 9,219.53 | 0.8478 |
| Random Forest | 234.13 | 591.51 | 0.9994 |

The Random Forest model performed better on this test split.

**Important:** Sales in this dataset are calculated from quantity, unit price and discount. Therefore, the high R² score should be understood in the context of this formula relationship. It does not demonstrate real-world Amazon sales forecasting accuracy.

### 6.2 Weekly Sales Forecasting

A Random Forest model uses:
- Week
- Year
- Previous week's sales (Lag_1)
- Sales two weeks ago (Lag_2)
- Sales three weeks ago (Lag_3)
- Sales four weeks ago (Lag_4)

This is an exploratory forecasting task based on the limited time span and weekly observations available in the supplied dataset. Forecasts should be treated as indicative rather than validated business forecasts.

### 6.3 Return Outcome Classification

The classification task distinguishes completed orders labelled **Returned** from those labelled **Delivered**.

Models explored:
- Logistic Regression
- Random Forest Classifier

This is an experimental completed-order outcome classification task. It has not been validated as a system for predicting returns before delivery.

## 7. Key Findings

The following findings are based on the supplied sample dataset:

1. Total sales are approximately **₹15.58 crore**, across 10,000 orders.
2. Total profit is approximately **₹3.32 crore**.
3. Overall profit margin is approximately **21.29%**.
4. Delivered orders account for **81.47%**, while shipped orders account for **8.68%**.
5. Returned orders account for **4.85%**, and cancelled orders account for **5.00%**.

## 8. Business Recommendations

Based on the sample-data observations:

1. **Review cancellations:** Investigate cancellation reasons and compare patterns across products, payment methods and shipping states.
2. **Monitor fulfilment:** Track orders in Shipped status and review fulfilment performance to identify possible delivery delays.
3. **Analyze returns:** Investigate products and categories with higher return proportions to identify potential quality, product-description or fulfilment issues.

These are recommendations based on the supplied dataset, not conclusions about Amazon's actual operations.

## 9. Project Structure

```text
Amazon-India-Dashboard/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   │   └── amazon_sales.csv
│   └── processed/
│       ├── cleaned_sales.csv
│       └── sales_features.csv
│
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_sales_prediction.ipynb
│   ├── 05_sales_forecasting.ipynb
│   └── 06_return_prediction.ipynb
│
├── src/
│   ├── preprocessing.py
│   └── feature_engineering.py
│
├── dashboard/
│   ├── overview.py
│   ├── products.py
│   ├── orders.py
│   ├── geography.py
│   └── ml_predictions.py
│
└── models/
    ├── random_forest_sales.pkl
    ├── weekly_sales_model.pkl
    ├── logistic_return_model.pkl
    └── random_forest_return_model.pkl
```

Large model files are managed using Git LFS. Confirm that all required model files are present and downloadable before running the prediction pages.

## 10. Installation and Usage

### Requirements

- Python 3.10 or later
- Git
- Git LFS

### Clone the repository

```bash
git clone https://github.com/komalbaraskar/Amazon-India-Dashboard.git

cd Amazon-India-Dashboard
```

### Download Git LFS files

```bash
git lfs install
git lfs pull
```

### Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the dashboard

```bash
streamlit run app.py
```

The dashboard opens in your browser. Use the sidebar to navigate between the five pages.

## 11. Dashboard Preview

The final submission should include:

- `screenshots/dashboard.png` – a clear, full-page screenshot of the completed dashboard.
- `screenshots/dashboard.pdf` – a PDF export of the dashboard.

These should be added after capturing and exporting the finished dashboard.

## 12. Limitations

- The dataset is a supplied sample whose provenance has not been independently verified.
- Findings describe only the supplied records and should not be generalized to Amazon's actual business.
- The sales prediction target is formula-derived from transaction inputs.
- Weekly forecasting is exploratory because the available time series is limited.
- Return classification is not validated for pre-delivery return prediction.
- The dataset does not provide complete customer history or product-condition information.

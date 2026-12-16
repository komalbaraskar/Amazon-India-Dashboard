# Amazon India AI Sales & Profit Dashboard

## Project Overview
An interactive AI-powered sales and profit analytics dashboard built using Python, Machine Learning, and Streamlit.

The project analyzes a supplied Amazon India sales sample dataset and provides business insights into sales, profit, products, orders, payments, fulfillment, and geographic performance.

## Objectives
- Analyze sales and profit performance.
- Identify top-performing products and categories.
- Understand order status and payment trends.
- Analyze state-wise business performance.
- Build machine learning models for sales estimation, weekly sales forecasting, and return classification.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models
1. Linear Regression
2. Random Forest Regressor
3. Logistic Regression
4. Random Forest Classifier

## Project Structure
- data/: Raw and processed datasets
- notebooks/: Data analysis and model development
- models/: Saved machine learning models
- dashboard/: Dashboard modules
- app.py: Main Streamlit application

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run app.py
```

## Dataset Note
The project uses a supplied sample dataset. Its provenance has not been independently verified, and the results should not be interpreted as official Amazon business data.
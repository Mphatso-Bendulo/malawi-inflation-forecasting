<p align="center">
  <img src="outputs/rmse_comparison_chart.png" alt="RMSE Comparison of Forecasting Models" width="900">
</p>

# Malawi Inflation Forecasting Lab

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Models](https://img.shields.io/badge/Models-SARIMA%20%7C%20XGBoost%20%7C%20Hybrid-2ea44f)](#results)
[![Data Source](https://img.shields.io/badge/Data-Reserve%20Bank%20of%20Malawi-d73a4a)](https://www.rbm.mw/)

A learning project that systematically compares four approaches to forecasting **Malawi’s monthly inflation** one month ahead.

| Model              | Approach                                                                 |
|--------------------|--------------------------------------------------------------------------|
| **Seasonal Naive** | Baseline — uses the value from the same month in the previous year      |
| **SARIMA**         | Classical statistical model with yearly seasonal pattern                |
| **XGBoost**        | Gradient boosting using lags, rolling statistics and calendar features  |
| **Hybrid**         | SARIMA forecast + XGBoost model of SARIMA residuals                     |

We forecast three series — **headline**, **food**, and **non-food** inflation — using official data from the Reserve Bank of Malawi (RBM).

> **Disclaimer:** This is an exploratory learning project, not a published academic study. Results should be interpreted with caution.

---

## Project Structure

```text
malawi-inflation-forecasting/
├── data/
│   ├── Malawi_rbm_data.csv                     # Raw RBM data (long format)
│   ├── cleaned_malawi_inflation_2003_2026.csv  # Earlier cleaned series (reference)
│   └── cleaned_inflation_prepped.csv           # Wide monthly dataset used for modelling
├── notebooks/
│   ├── 01_data_inspection.ipynb                # Initial data checks
│   └── 01_data.ipynb                           # Main notebook (EDA + all models)
├── outputs/
│   ├── forecasts/                              # Forecast CSVs per model
│   ├── tables/                                 # model_comparison.csv
│   └── figures/                                # PNG + interactive Plotly charts
├── prepare_data.py                             # Standalone data preparation script
├── requirements.txt
└── README.md

# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

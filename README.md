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
| **Seasonal Naive** | Baseline; uses the value from the same month in the previous year      |
| **SARIMA**         | Classical statistical model with yearly seasonal pattern                |
| **XGBoost**        | Gradient boosting using lags, rolling statistics and calendar features  |
| **Hybrid**         | SARIMA forecast + XGBoost model of SARIMA residuals                     |

We forecast three series; **headline**, **food**, and **non-food** inflation, using official data from the Reserve Bank of Malawi (RBM).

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

# Malawi Inflation Forecasting (SARIMA, XGBoost & Hybrid)

## Setup

```bash
# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
python -m ipykernel install --user --name malawi-inflation --display-name "Python (malawi-inflation)"
pytest
```

**Required packages:**
`pandas`, `numpy`, `matplotlib`, `seaborn`, `plotly`, `statsmodels`, `scikit-learn`, `xgboost`, `nbformat`

> If a package is missing inside the notebook, run `%pip install <package>` in a cell and restart the kernel.

---

## How to Run

Open `notebooks/01_data.ipynb` and run all cells in order:

| Cell | Purpose |
| :--- | :--- |
| **1** | Imports, helpers, and output folder creation |
| **2** | Load raw RBM data |
| **3** | Pivot to wide format, create complete monthly index, add CPI rebase flag |
| **4** | Exploratory data analysis (plots, ACF/PACF, stationarity tests, etc.) |
| **5** | Seasonal naïve forecasts |
| **6** | SARIMA forecasts |
| **7** | XGBoost forecasts |
| **8** | Hybrid (SARIMA + residual XGBoost) forecasts |
| **9** | Model comparison, metrics table and charts |

`prepare_data.py` does the same job as cell 3 from the command line (`python prepare_data.py`). It also prints duplicate rows, missing values per indicator and the years where a CPI rebase was flagged. Paths are resolved relative to the repository, so it can be run from another working directory.

You can also run the data preparation step from the command line:

```bash
python prepare_data.py
```

> **Note on runtime:** The SARIMA cell is the slowest (grid search over 144 configurations + repeated refitting). On a low-spec machine it can take a significant amount of time. All other cells finish relatively quickly. Results are saved to CSV, so you only need to run the slow cell once.

---

## Methodology

### Evaluation Scheme
* Expanding-window, one-step-ahead forecasts
* **Estimation period:** January 2003 – December 2022
* **Evaluation period:** January 2023 – October 2026
* At each step, models only see data up to the previous month

### Models
* **SARIMA:** Order `(p,d,q)(P,D,Q,12)` selected once per series by lowest AIC on data up to Dec 2022. The model is then refit at every evaluation month with the fixed order.
* **XGBoost:** Refit every month using:
  * Previous 12 lagged values
  * 12-month rolling mean and standard deviation (shifted)
  * Month-of-year dummies
  * CPI rebase flag (shifted)
* **Hybrid:** SARIMA forecast + XGBoost prediction of SARIMA’s one-step residuals. Falls back to pure SARIMA when residual history is insufficient.

### Metrics
* **RMSE & MAE:** Lower is better
* **MAPE:** Lower is better (less reliable near zero)
* **Directional accuracy:** Higher is better
* **Bias:** Closer to zero is better

*All models are evaluated on the exact same set of months.*

---

## Results

RMSE on the evaluation period (Jan 2023 – Oct 2026). Exact values are available in `outputs/tables/model_comparison.csv`.

| Series | Seasonal Naive | SARIMA | XGBoost | Hybrid |
| :--- | :---: | :---: | :---: | :---: |
| **Headline inflation** | ~6.8 | ~1.8 | ~2.4 | ~1.9 |
| **Food inflation** | ~11.5 | ~2.6 | ~3.4 | ~2.7 |
| **Non-food inflation** | ~7.0 | ~1.3 | ~1.9 | ~1.35 |

### Key Takeaways
* All three advanced models substantially outperform the seasonal naïve baseline (errors roughly 3–4× smaller).
* SARIMA is the strongest or joint-strongest performer across all series.
* The hybrid model does not meaningfully improve on pure SARIMA, suggesting limited non-linear structure in the residuals.
* Food inflation is consistently the hardest series to forecast.
* With only ~46 evaluation months, small differences between SARIMA and the hybrid should be interpreted cautiously.
* Seasonal naïve is a relatively weak baseline for highly persistent series such as inflation. A stronger benchmark would be a pure random-walk (last value) forecast.

---

## Data Notes & Limitations

* A small number of months are missing for each series (kept as `NaN`).
* Large month-to-month CPI jumps (>15%) are flagged as possible rebases (`cpi_rebase_flag`).
* XGBoost hyperparameters are fixed (not tuned).
* Tree-based models cannot extrapolate beyond the range seen in training data.
* The evaluation window is relatively short (~46 months).
* This remains an exploratory project.

---

## Data Source

Data compiled from Reserve Bank of Malawi (RBM) statistics via [AfriQuant](https://afriquant-app.vercel.app/), a SADC and Malawian macroeconomic data platform.

*Original figures belong to the RBM. This repository uses them solely for educational and exploratory purposes. Always refer to official RBM publications for authoritative numbers.*

---

## Possible Extensions

* Forecast the change in inflation rather than the level
* Multi-step ahead forecasts (3, 6, 12 months)
* Prediction intervals / uncertainty quantification
* Incorporate exogenous variables (exchange rate, policy rate, etc.)
* Focused evaluation on high-inflation episodes
* Modularise the codebase (`src/` + separate notebooks per stage)

---

**Author:** Mphatso Bendulo  
**Focus:** Macroeconomic forecasting • Applied econometrics • Machine learning for economics
nomic forecasting • Applied econometrics • Machine learning for economics

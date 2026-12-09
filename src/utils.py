"""
Utility functions shared across notebooks.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_prepared_data(path: str | Path = REPO_ROOT / "data" / "cleaned_inflation_prepped.csv") -> pd.DataFrame:
    """Load the wide-format, pre-processed dataset."""
    path = Path(path)
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df


def expanding_window_split(
    series: pd.Series, train_end: pd.Timestamp, forecast_horizon: int = 1
) -> Tuple[pd.Series, pd.Series]:
    """Return training slice up to `train_end` (inclusive) and the next `forecast_horizon` observations."""
    train = series.loc[:train_end]
    test = series.loc[train_end + pd.offsets.MonthBegin(): train_end + pd.DateOffset(months=forecast_horizon)]
    return train, test


def rolling_forecast(
    series: pd.Series,
    model_func,
    train_end_dates: List[pd.Timestamp],
    **model_kwargs,
) -> pd.DataFrame:
    """Generic expanding‑window forecast driver.
    `model_func` must accept a training series and return a fitted model with a `.forecast(steps)` method.
    Returns a DataFrame with columns `forecast` and `actual`.
    """
    forecasts = []
    actuals = []
    for end_date in train_end_dates:
        train, test = expanding_window_split(series, end_date)
        model = model_func(train, **model_kwargs)
        pred = model.forecast(1).iloc[0]
        forecasts.append(pred)
        actuals.append(test.iloc[0] if not test.empty else np.nan)
    return pd.DataFrame({"forecast": forecasts, "actual": actuals}, index=train_end_dates)


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, MAPE, directional accuracy, and bias.

    Non-finite paired observations are ignored. MAPE excludes actual values that
    are zero because percentage error is undefined at a zero baseline.
    """
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if y_true.size == 0:
        raise ValueError("No finite actual/predicted pairs")

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    mape_mask = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[mape_mask] - y_pred[mape_mask]) / y_true[mape_mask])) * 100)
        if np.any(mape_mask)
        else float("nan")
    )

    if y_true.size < 2:
        dir_acc = float("nan")
    else:
        true_change = np.diff(y_true)
        pred_change = np.diff(y_pred)
        dir_acc = float(np.mean(np.sign(true_change) == np.sign(pred_change)) * 100)

    bias = np.mean(y_pred - y_true)
    return {
        "RMSE": float(rmse),
        "MAE": float(mae),
        "MAPE": mape,
        "DirectionalAccuracy": dir_acc,
        "Bias": float(bias),
    }

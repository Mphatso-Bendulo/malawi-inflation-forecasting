import math

import numpy as np
import pytest

from src.utils import evaluate_metrics


def test_evaluate_metrics_handles_nan_pairs_and_zero_actual():
    y_true = np.array([10.0, 12.0, 0.0, 20.0, np.nan])
    y_pred = np.array([11.0, 10.0, 1.0, 18.0, 20.0])

    result = evaluate_metrics(y_true, y_pred)

    assert math.isclose(result["RMSE"], math.sqrt(2.5), rel_tol=1e-9)
    assert math.isclose(result["MAE"], 1.5, rel_tol=1e-9)
    assert math.isclose(result["MAPE"], 12.22222222222222, rel_tol=1e-9)
    assert math.isclose(result["DirectionalAccuracy"], 66.66666666666667, rel_tol=1e-9)
    assert math.isclose(result["Bias"], -0.5, rel_tol=1e-9)


def test_evaluate_metrics_rejects_different_shapes():
    with pytest.raises(ValueError, match="same shape"):
        evaluate_metrics([1.0, 2.0], [1.0])


def test_evaluate_metrics_rejects_no_valid_pairs():
    with pytest.raises(ValueError, match="No finite"):
        evaluate_metrics([np.nan, np.inf], [1.0, np.nan])

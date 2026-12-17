"""Per-series evaluation for forecasting models."""

import numpy as np
import pandas as pd

from deepts.evaluation.metrics import mae, mase, rmse, smape


def evaluate_per_series(
    actuals: np.ndarray,
    predictions: np.ndarray,
    training_data: pd.DataFrame,
    seasonality: int = 24,
) -> pd.DataFrame:
    """Calculate forecasting metrics for each time series."""
    actuals = np.asarray(actuals, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)

    if actuals.ndim != 3:
        raise ValueError("Actuals must be three-dimensional.")

    if actuals.shape != predictions.shape:
        raise ValueError("Input shapes must match.")

    if actuals.size == 0:
        raise ValueError("Forecast arrays must not be empty.")

    if training_data.empty:
        raise ValueError("Training data must not be empty.")

    if training_data.columns.has_duplicates:
        raise ValueError("Series columns must be unique.")

    if actuals.shape[1] != training_data.shape[1]:
        raise ValueError("Number of series must match.")

    results = []

    for series_idx, series_name in enumerate(
        training_data.columns
    ):
        y_true = actuals[:, series_idx, :].ravel()
        y_pred = predictions[:, series_idx, :].ravel()

        y_train = training_data[series_name].to_numpy(
            dtype=np.float64
        )

        results.append({
            "Series": series_name,
            "MAE": mae(y_true, y_pred),
            "RMSE": rmse(y_true, y_pred),
            "sMAPE": smape(y_true, y_pred),
            "MASE": mase(
                y_true,
                y_pred,
                y_train,
                seasonality=seasonality,
            ),
        })

    return pd.DataFrame(results).set_index("Series")

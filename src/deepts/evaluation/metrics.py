"""Evaluation metrics for time series forecasting."""

import numpy as np


def _validate_inputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate forecasting metric inputs."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.shape != y_pred.shape:
        raise ValueError("Input shapes must match.")

    if y_true.size == 0:
        raise ValueError("Inputs must not be empty.")

    if not np.isfinite(y_true).all():
        raise ValueError("Actual values must be finite.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Predicted values must be finite.")

    return y_true, y_pred


def mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Calculate mean absolute error."""
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Calculate root mean squared error."""
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return float(
        np.sqrt(np.mean((y_true - y_pred) ** 2))
    )


def smape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Calculate symmetric mean absolute percentage error."""
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    numerator = 2.0 * np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)

    errors = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0,
    )

    return float(100.0 * np.mean(errors))


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 24,
) -> float:
    """Calculate mean absolute scaled error."""
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    y_train = np.asarray(y_train, dtype=np.float64)

    if y_train.ndim != 1:
        raise ValueError("Training series must be one-dimensional.")

    if not np.isfinite(y_train).all():
        raise ValueError("Training values must be finite.")

    if seasonality <= 0:
        raise ValueError("Seasonality must be positive.")

    if len(y_train) <= seasonality:
        raise ValueError("Insufficient training observations.")

    scale = np.mean(
        np.abs(
            y_train[seasonality:] - y_train[:-seasonality]
        )
    )

    if scale == 0:
        raise ValueError("MASE scaling denominator is zero.")

    return float(mae(y_true, y_pred) / scale)

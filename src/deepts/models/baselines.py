"""Baseline models for time series forecasting."""

import numpy as np


def _validate_history(
    history: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Validate historical observations and forecast horizon."""
    history = np.asarray(history, dtype=np.float64)

    if history.ndim != 1:
        raise ValueError("History must be one-dimensional.")

    if history.size == 0:
        raise ValueError("History must not be empty.")

    if not np.isfinite(history).all():
        raise ValueError("History must contain finite values.")

    if not isinstance(horizon, (int, np.integer)) or isinstance(
        horizon, (bool, np.bool_)
    ):
        raise ValueError("Horizon must be an integer.")

    if horizon <= 0:
        raise ValueError("Horizon must be positive.")

    return history


def naive_forecast(
    history: np.ndarray,
    horizon: int = 24,
) -> np.ndarray:
    """Forecast using the last observed value."""
    history = _validate_history(history, horizon)

    return np.full(
        shape=horizon,
        fill_value=history[-1],
        dtype=np.float64,
    )

def seasonal_naive_forecast(
    history: np.ndarray,
    horizon: int = 24,
    seasonality: int = 24,
) -> np.ndarray:
    """Forecast by repeating the most recent seasonal pattern."""
    history = _validate_history(history, horizon)

    if not isinstance(seasonality, (int, np.integer)) or isinstance(
        seasonality, (bool, np.bool_)
    ):
        raise ValueError("Seasonality must be an integer.")

    if seasonality <= 0:
        raise ValueError("Seasonality must be positive.")

    if len(history) < seasonality:
        raise ValueError("Insufficient seasonal history.")

    seasonal_pattern = history[-seasonality:]

    repetitions = (horizon + seasonality - 1) // seasonality

    return np.tile(
        seasonal_pattern,
        repetitions,
    )[:horizon]

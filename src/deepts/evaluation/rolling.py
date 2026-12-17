"""Rolling-origin evaluation for forecasting models."""

from collections.abc import Callable

import numpy as np
import pandas as pd


def rolling_origin_forecast(
    history: pd.DataFrame,
    evaluation: pd.DataFrame,
    forecast_fn: Callable[..., np.ndarray],
    lookback: int = 168,
    horizon: int = 24,
    stride: int = 24,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Generate rolling forecasts using observed historical context."""
    if history.empty or evaluation.empty:
        raise ValueError("Input data must not be empty.")

    if not history.columns.equals(evaluation.columns):
        raise ValueError("Series columns must match.")

    if history.columns.has_duplicates:
        raise ValueError("Series columns must be unique.")

    if lookback <= 0 or horizon <= 0 or stride <= 0:
        raise ValueError("Window parameters must be positive.")

    if len(history) < lookback:
        raise ValueError("Insufficient historical context.")

    if len(evaluation) < horizon:
        raise ValueError("Insufficient evaluation observations.")

    context = pd.concat([
        history.iloc[-lookback:],
        evaluation,
    ])

    if not isinstance(context.index, pd.DatetimeIndex):
        raise ValueError("A DatetimeIndex is required.")

    if context.index.hasnans:
        raise ValueError("Timestamps must not be missing.")

    if not context.index.is_monotonic_increasing:
        raise ValueError("Timestamps must be sorted.")

    if not context.index.is_unique:
        raise ValueError("Timestamps must be unique.")

    intervals = context.index[1:] - context.index[:-1]

    if not (intervals == pd.Timedelta(hours=1)).all():
        raise ValueError("Timestamps must be consecutive hours.")

    values = context.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    if not np.isfinite(values).all():
        raise ValueError("Observations must be finite.")

    target_starts = range(
        lookback,
        len(context) - horizon + 1,
        stride,
    )

    num_windows = len(target_starts)
    num_series = context.shape[1]

    actuals = np.empty(
        (num_windows, num_series, horizon),
        dtype=np.float64,
    )

    predictions = np.empty_like(actuals)

    for window_idx, target_start in enumerate(target_starts):
        input_start = target_start - lookback
        target_end = target_start + horizon

        for series_idx in range(num_series):
            series_history = values[
                input_start:target_start,
                series_idx,
            ].copy()

            forecast = np.asarray(
                forecast_fn(
                    series_history,
                    horizon=horizon,
                ),
                dtype=np.float64,
            )

            if forecast.shape != (horizon,):
                raise ValueError("Invalid forecast shape.")

            if not np.isfinite(forecast).all():
                raise ValueError("Forecast must be finite.")

            predictions[window_idx, series_idx] = forecast

            actuals[window_idx, series_idx] = values[
                target_start:target_end,
                series_idx,
            ]

    timestamps = context.index[list(target_starts)]

    return actuals, predictions, timestamps

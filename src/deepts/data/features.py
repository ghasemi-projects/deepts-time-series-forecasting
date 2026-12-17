"""Calendar features for time series forecasting."""

import numpy as np
import pandas as pd


def create_calendar_features(
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Generate cyclical hourly and weekly features."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Index must be a DatetimeIndex.")

    if index.empty:
        raise ValueError("Index must not be empty.")

    if index.hasnans:
        raise ValueError("Timestamps must not contain missing values.")

    hour = index.hour.to_numpy()
    weekday = index.day_of_week.to_numpy()

    features = pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "weekday_sin": np.sin(2 * np.pi * weekday / 7),
            "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        },
        index=index,
        dtype=np.float32,
    )

    return features

"""Chronological splitting for time series data."""

import pandas as pd


def chronological_split(
    data: pd.DataFrame,
    validation_start: str | pd.Timestamp,
    test_start: str | pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time series into train, validation, and test sets."""
    if data.empty:
        raise ValueError("Data must not be empty.")

    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Data must have a DatetimeIndex.")

    if data.index.hasnans:
        raise ValueError("Timestamps must not contain missing values.")

    if not data.index.is_monotonic_increasing:
        raise ValueError("Timestamps must be sorted.")

    if data.index.has_duplicates:
        raise ValueError("Timestamps must be unique.")

    validation_start = pd.Timestamp(validation_start)
    test_start = pd.Timestamp(test_start)

    if pd.isna(validation_start) or pd.isna(test_start):
        raise ValueError("Split boundaries must be valid timestamps.")

    if validation_start >= test_start:
        raise ValueError(
            "Validation start must precede test start."
        )

    train = data.loc[data.index < validation_start]

    validation = data.loc[
        (data.index >= validation_start)
        & (data.index < test_start)
    ]

    test = data.loc[data.index >= test_start]

    if train.empty or validation.empty or test.empty:
        raise ValueError("All splits must contain observations.")

    return train.copy(), validation.copy(), test.copy()

"""PyTorch dataset for global time series forecasting."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ElectricityDataset(Dataset):
    """Generate forecasting windows on demand."""

    def __init__(
        self,
        consumption: pd.DataFrame,
        calendar: pd.DataFrame,
        lookback: int = 168,
        horizon: int = 24,
        stride: int = 1,
        target_start: int | None = None,
    ) -> None:
        if consumption.empty or calendar.empty:
            raise ValueError("Input data must not be empty.")

        if not consumption.index.equals(calendar.index):
            raise ValueError("Input timestamps must match.")

        if consumption.columns.has_duplicates:
            raise ValueError("Series names must be unique.")

        if lookback <= 0 or horizon <= 0 or stride <= 0:
            raise ValueError("Window parameters must be positive.")

        self.lookback = lookback
        self.horizon = horizon
        self.stride = stride

        self.consumption = consumption.to_numpy(
            dtype=np.float32,
            copy=True,
        )

        self.calendar = calendar.to_numpy(
            dtype=np.float32,
            copy=True,
        )

        if not np.isfinite(self.consumption).all():
            raise ValueError("Consumption must be finite.")

        if not np.isfinite(self.calendar).all():
            raise ValueError("Calendar features must be finite.")

        self.num_series = self.consumption.shape[1]
        self.num_features = 1 + self.calendar.shape[1]

        first_target = (
            lookback if target_start is None else target_start
        )

        if first_target < lookback:
            raise ValueError("Insufficient historical context.")

        last_target = len(consumption) - horizon

        if first_target > last_target:
            raise ValueError("Insufficient data for forecasting.")

        self.target_starts = range(
            first_target,
            last_target + 1,
            stride,
        )

        self.num_windows = len(self.target_starts)

    def __len__(self) -> int:
        """Return the total number of forecasting samples."""
        return self.num_windows * self.num_series

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return one historical window and its target."""
        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range.")

        window_idx, series_idx = divmod(
            index,
            self.num_series,
        )

        target_start = self.target_starts[window_idx]
        input_start = target_start - self.lookback
        target_end = target_start + self.horizon

        history = self.consumption[
            input_start:target_start,
            series_idx,
        ]

        calendar = self.calendar[
            input_start:target_start
        ]

        x = np.concatenate(
            [history[:, None], calendar],
            axis=1,
        )

        y = self.consumption[
            target_start:target_end,
            series_idx,
        ].copy()

        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            series_idx,
        )

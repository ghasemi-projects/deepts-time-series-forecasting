"""Multilayer perceptron for time series forecasting."""

import torch
from torch import nn


class MLPForecaster(nn.Module):
    """Direct multi-step forecasting using an MLP."""

    def __init__(
        self,
        input_size: int = 5,
        lookback: int = 168,
        horizon: int = 24,
        hidden_sizes: tuple[int, ...] = (256, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if input_size <= 0 or lookback <= 0 or horizon <= 0:
            raise ValueError("Model dimensions must be positive.")

        if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
            raise ValueError("Hidden sizes must be positive.")

        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")

        self.input_size = input_size
        self.lookback = lookback
        self.horizon = horizon

        layers: list[nn.Module] = [nn.Flatten(start_dim=1)]

        previous_size = lookback * input_size

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(previous_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])

            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, horizon))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate forecasts from historical input windows."""
        if x.ndim != 3:
            raise ValueError("Input must be a three-dimensional tensor.")

        if x.shape[1:] != (self.lookback, self.input_size):
            raise ValueError("Invalid input shape.")

        return self.network(x)

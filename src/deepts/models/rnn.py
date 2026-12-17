"""Recurrent neural network for time series forecasting."""

import torch
from torch import nn


class RNNForecaster(nn.Module):
    """Direct multi-step forecasting using a simple RNN."""

    def __init__(
        self,
        input_size: int = 5,
        lookback: int = 168,
        horizon: int = 24,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if input_size <= 0 or lookback <= 0 or horizon <= 0:
            raise ValueError("Model dimensions must be positive.")

        if hidden_size <= 0 or num_layers <= 0:
            raise ValueError("RNN dimensions must be positive.")

        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")

        self.input_size = input_size
        self.lookback = lookback
        self.horizon = horizon

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.output_layer = nn.Linear(
            hidden_size,
            horizon,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate forecasts from the final recurrent output."""
        if x.ndim != 3:
            raise ValueError("Input must be a three-dimensional tensor.")

        if x.shape[1:] != (self.lookback, self.input_size):
            raise ValueError("Invalid input shape.")

        output, _ = self.rnn(x)

        last_output = output[:, -1, :]

        return self.output_layer(last_output)

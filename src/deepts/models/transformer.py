"""Transformer encoder for time series forecasting."""

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Add sinusoidal positional information to input embeddings."""

    def __init__(
        self,
        d_model: int,
        max_length: int,
    ) -> None:
        super().__init__()

        if d_model <= 0 or max_length <= 0:
            raise ValueError("Encoding dimensions must be positive.")

        if d_model % 2 != 0:
            raise ValueError("Model dimension must be even.")

        positions = torch.arange(
            max_length,
            dtype=torch.float32,
        ).unsqueeze(1)

        frequencies = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32,
            )
            * (-math.log(10000.0) / d_model)
        )

        encoding = torch.zeros(max_length, d_model)

        encoding[:, 0::2] = torch.sin(
            positions * frequencies
        )

        encoding[:, 1::2] = torch.cos(
            positions * frequencies
        )

        self.register_buffer(
            "encoding",
            encoding.unsqueeze(0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encodings to a batch of sequences."""
        if x.ndim != 3:
            raise ValueError("Input must be three-dimensional.")

        if x.shape[1] > self.encoding.shape[1]:
            raise ValueError("Sequence exceeds maximum length.")

        if x.shape[2] != self.encoding.shape[2]:
            raise ValueError("Invalid embedding dimension.")

        return x + self.encoding[:, :x.shape[1], :].to(
            dtype=x.dtype
        )


class TransformerForecaster(nn.Module):
    """Direct multi-step forecasting using a Transformer encoder."""

    def __init__(
        self,
        input_size: int = 5,
        lookback: int = 168,
        horizon: int = 24,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if input_size <= 0 or lookback <= 0 or horizon <= 0:
            raise ValueError("Model dimensions must be positive.")

        if (
            d_model <= 0
            or nhead <= 0
            or num_layers <= 0
            or dim_feedforward <= 0
        ):
            raise ValueError(
                "Transformer dimensions must be positive."
            )

        if d_model % nhead != 0:
            raise ValueError(
                "Model dimension must be divisible by attention heads."
            )

        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")

        self.input_size = input_size
        self.lookback = lookback
        self.horizon = horizon

        self.input_projection = nn.Linear(
            input_size,
            d_model,
        )

        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_length=lookback,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )

        self.output_layer = nn.Linear(
            d_model,
            horizon,
        )

        self._initialize_encoder()

    def _initialize_encoder(self) -> None:
        """Initialize encoder layer weights independently."""
        for parameter in self.encoder.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate forecasts from encoded historical windows."""
        if x.ndim != 3:
            raise ValueError(
                "Input must be a three-dimensional tensor."
            )

        if x.shape[1:] != (self.lookback, self.input_size):
            raise ValueError("Invalid input shape.")

        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)

        last_output = x[:, -1, :]

        return self.output_layer(last_output)

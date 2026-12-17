"""Loss functions for neural forecasting models."""

import math

from torch import nn


def create_loss(
    name: str = "huber",
    delta: float = 1.0,
) -> nn.Module:
    """Create a loss function from its configuration."""

    name = name.strip().lower()

    if name == "mse":
        return nn.MSELoss()

    if name == "mae":
        return nn.L1Loss()

    if name == "huber":
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError(
                "Huber delta must be finite and positive."
            )

        return nn.HuberLoss(delta=delta)

    raise ValueError(
        f"Unsupported loss function: {name}"
    )

"""Learning rate scheduling for neural forecasting models."""

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau


def create_scheduler(
    optimizer: Optimizer,
    factor: float = 0.5,
    patience: int = 2,
    min_lr: float = 0.000001,
) -> ReduceLROnPlateau:
    """Create a validation-based learning rate scheduler."""

    if not math.isfinite(factor) or not 0 < factor < 1:
        raise ValueError("Factor must be between 0 and 1.")

    if patience < 0:
        raise ValueError("Patience must be non-negative.")

    if not math.isfinite(min_lr) or min_lr < 0:
        raise ValueError(
            "Minimum learning rate must be finite and non-negative."
        )

    if any(
        min_lr > group["lr"]
        for group in optimizer.param_groups
    ):
        raise ValueError(
            "Minimum learning rate exceeds the initial learning rate."
        )

    return ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=factor,
        patience=patience,
        min_lr=min_lr,
    )

"""Optimizer configuration for neural forecasting models."""

import math

import torch
from torch import nn


def create_optimizer(
    model: nn.Module,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
) -> torch.optim.AdamW:
    """Create an AdamW optimizer for trainable parameters."""

    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            "Learning rate must be finite and positive."
        )

    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError(
            "Weight decay must be finite and non-negative."
        )

    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not parameters:
        raise ValueError(
            "Model must have trainable parameters."
        )

    return torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )

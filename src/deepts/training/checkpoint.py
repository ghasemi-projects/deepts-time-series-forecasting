"""Checkpoint management for neural forecasting models."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    validation_loss: float,
    model_name: str,
    scheduler: ReduceLROnPlateau | None = None,
) -> Path:
    """Save model weights and training state."""

    if epoch <= 0:
        raise ValueError("Epoch must be positive.")

    if not math.isfinite(validation_loss):
        raise ValueError("Validation loss must be finite.")

    if not model_name.strip():
        raise ValueError("Model name must not be empty.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_name": model_name,
        "epoch": epoch,
        "validation_loss": validation_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict()
            if scheduler is not None
            else None
        ),
    }

    torch.save(checkpoint, path)

    return path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: ReduceLROnPlateau | None = None,
    device: str | torch.device = "cpu",
) -> dict:
    """Restore model weights and optional training state."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    if optimizer is not None:
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if (
        scheduler is not None
        and checkpoint["scheduler_state_dict"] is not None
    ):
        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    return checkpoint

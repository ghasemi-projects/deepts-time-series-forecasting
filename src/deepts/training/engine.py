"""Training and validation loops for neural forecasting models."""

import math

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    gradient_clip: float = 1.0,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Train a forecasting model for one epoch."""

    if not math.isfinite(gradient_clip) or gradient_clip <= 0:
        raise ValueError("Gradient clip must be finite and positive.")

    model.train()

    total_loss = 0.0
    total_samples = 0

    use_amp = (
        device.type == "cuda"
        and scaler is not None
        and scaler.is_enabled()
    )

    for inputs, targets, _ in dataloader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):
            predictions = model(inputs)
            loss = criterion(predictions, targets)

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss.")

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip,
            )

            scaler.step(optimizer)
            scaler.update()

        else:
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip,
            )

            optimizer.step()

        batch_size = inputs.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training dataloader is empty.")

    return total_loss / total_samples


@torch.inference_mode()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate a forecasting model for one epoch."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    for inputs, targets, _ in dataloader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        predictions = model(inputs)
        loss = criterion(predictions, targets)

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss.")

        batch_size = inputs.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Validation dataloader is empty.")

    return total_loss / total_samples

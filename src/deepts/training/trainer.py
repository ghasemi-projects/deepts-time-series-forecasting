"""Training orchestration for neural forecasting models."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from deepts.training.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)
from deepts.training.early_stopping import EarlyStopping
from deepts.training.engine import (
    train_one_epoch,
    validate_one_epoch,
)
from deepts.training.losses import create_loss
from deepts.training.optimizer import create_optimizer
from deepts.training.scheduler import create_scheduler


class Trainer:
    """Manage the complete model training lifecycle."""

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        training_config: dict,
        device: torch.device,
        checkpoint_dir: str | Path,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Model name must not be empty.")

        if training_config["epochs"] <= 0:
            raise ValueError("Epochs must be positive.")

        self.model = model.to(device)
        self.model_name = model_name
        self.config = training_config
        self.device = device

        self.checkpoint_path = (
            Path(checkpoint_dir)
            / f"{model_name.lower()}_best.pt"
        )

        self.criterion = create_loss(
            name=training_config["loss"],
            delta=training_config["huber_delta"],
        )

        self.optimizer = create_optimizer(
            model=self.model,
            learning_rate=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"],
        )

        self.scheduler = create_scheduler(
            optimizer=self.optimizer,
            **training_config["scheduler"],
        )

        self.early_stopping = EarlyStopping(
            **training_config["early_stopping"],
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(
                device.type == "cuda"
                and training_config["mixed_precision"]
            ),
        )

        self.history: list[dict[str, int | float]] = []
        self.best_loss = math.inf
        self.best_epoch = 0

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        verbose: bool = True,
    ) -> list[dict[str, int | float]]:
        """Train the model and restore its best weights."""

        if self.history:
            raise RuntimeError(
                "Create a new Trainer for another training run."
            )

        for epoch in range(
            1,
            self.config["epochs"] + 1,
        ):
            learning_rate = self.optimizer.param_groups[0]["lr"]

            train_loss = train_one_epoch(
                model=self.model,
                dataloader=train_loader,
                criterion=self.criterion,
                optimizer=self.optimizer,
                device=self.device,
                gradient_clip=self.config["gradient_clip"],
                scaler=self.scaler,
            )

            val_loss = validate_one_epoch(
                model=self.model,
                dataloader=val_loader,
                criterion=self.criterion,
                device=self.device,
            )

            self.scheduler.step(val_loss)

            self.history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": learning_rate,
            })

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.best_epoch = epoch

                save_checkpoint(
                    path=self.checkpoint_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    validation_loss=val_loss,
                    model_name=self.model_name,
                    scheduler=self.scheduler,
                )

            if verbose:
                print(
                    f"Epoch {epoch:03d} | "
                    f"Train: {train_loss:.6f} | "
                    f"Val: {val_loss:.6f} | "
                    f"LR: {learning_rate:.2e}"
                )

            if self.early_stopping.step(val_loss):
                if verbose:
                    print(
                        f"Early stopping at epoch {epoch}."
                    )

                break

        load_checkpoint(
            path=self.checkpoint_path,
            model=self.model,
            device=self.device,
        )

        self.model.eval()

        if verbose:
            print(
                f"Best epoch: {self.best_epoch} | "
                f"Best validation loss: {self.best_loss:.6f}"
            )

        return self.history

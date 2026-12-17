"""Early stopping for neural forecasting models."""

import math


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0001,
    ) -> None:
        if patience <= 0:
            raise ValueError("Patience must be positive.")

        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError(
                "Minimum delta must be finite and non-negative."
            )

        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = math.inf
        self.counter = 0
        self.should_stop = False

    def step(self, validation_loss: float) -> bool:
        """Update the stopping state using validation loss."""

        if not math.isfinite(validation_loss):
            raise ValueError(
                "Validation loss must be finite."
            )

        if self.should_stop:
            return True

        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss = validation_loss
            self.counter = 0
        else:
            self.counter += 1

            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop

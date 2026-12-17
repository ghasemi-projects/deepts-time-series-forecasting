"""Reproducibility utilities for model training."""

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible experiments."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Seed must be an integer.")

    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be between 0 and 2**32 - 1.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

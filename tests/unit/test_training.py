"""Tests for the neural forecasting training pipeline."""

import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from deepts.models.mlp import MLPForecaster
from deepts.training.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)
from deepts.training.device import get_device, get_device_info
from deepts.training.early_stopping import EarlyStopping
from deepts.training.engine import (
    train_one_epoch,
    validate_one_epoch,
)
from deepts.training.losses import create_loss
from deepts.training.optimizer import create_optimizer
from deepts.training.reproducibility import set_seed
from deepts.training.scheduler import create_scheduler
from deepts.training.trainer import Trainer


@pytest.fixture
def model():
    set_seed(42)

    return MLPForecaster(
        input_size=5,
        lookback=12,
        horizon=3,
        hidden_sizes=(16, 8),
        dropout=0.0,
    )


@pytest.fixture
def loaders():
    set_seed(42)

    inputs = torch.randn(32, 12, 5)
    targets = inputs[:, -3:, 0].clone()
    series = torch.zeros(32, dtype=torch.long)

    train_dataset = TensorDataset(
        inputs[:24],
        targets[:24],
        series[:24],
    )

    val_dataset = TensorDataset(
        inputs[24:],
        targets[24:],
        series[24:],
    )

    return (
        DataLoader(train_dataset, batch_size=8),
        DataLoader(val_dataset, batch_size=8),
    )


@pytest.fixture
def training_config():
    return {
        "epochs": 3,
        "loss": "huber",
        "huber_delta": 1.0,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip": 1.0,
        "mixed_precision": False,
        "scheduler": {
            "factor": 0.5,
            "patience": 2,
            "min_lr": 0.000001,
        },
        "early_stopping": {
            "patience": 5,
            "min_delta": 0.0001,
        },
    }


# Reproducibility


def test_seed_reproducibility():
    set_seed(42)

    python_value = random.random()
    numpy_values = np.random.rand(5)
    torch_values = torch.rand(5)

    set_seed(42)

    assert random.random() == python_value

    np.testing.assert_array_equal(
        numpy_values,
        np.random.rand(5),
    )

    torch.testing.assert_close(
        torch_values,
        torch.rand(5),
    )


@pytest.mark.parametrize(
    "seed",
    [-1, 2**32, 1.5, True],
)
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        set_seed(seed)


# Device


def test_cpu_device(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    assert get_device().type == "cpu"
    assert get_device_info()["device"] == "cpu"


def test_cuda_device_selection(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: True,
    )

    assert get_device().type == "cuda"


# Loss functions


@pytest.mark.parametrize(
    ("name", "expected_type", "expected_value"),
    [
        ("mse", nn.MSELoss, 10 / 3),
        ("mae", nn.L1Loss, 4 / 3),
        ("huber", nn.HuberLoss, 1.0),
    ],
)
def test_loss_functions(
    name,
    expected_type,
    expected_value,
):
    criterion = create_loss(name)

    predictions = torch.tensor([1.0, 3.0, 5.0])
    targets = torch.tensor([1.0, 2.0, 2.0])

    assert isinstance(criterion, expected_type)

    assert criterion(
        predictions,
        targets,
    ).item() == pytest.approx(expected_value)


def test_invalid_loss_name():
    with pytest.raises(ValueError):
        create_loss("unknown")


@pytest.mark.parametrize(
    "delta",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_huber_delta(delta):
    with pytest.raises(ValueError):
        create_loss("huber", delta=delta)


# Optimizer


def test_optimizer_configuration(model):
    optimizer = create_optimizer(
        model,
        learning_rate=0.002,
        weight_decay=0.001,
    )

    assert isinstance(optimizer, torch.optim.AdamW)

    group = optimizer.param_groups[0]

    assert group["lr"] == pytest.approx(0.002)
    assert group["weight_decay"] == pytest.approx(0.001)


@pytest.mark.parametrize(
    "learning_rate",
    [0.0, -0.001, float("nan")],
)
def test_invalid_learning_rate(model, learning_rate):
    with pytest.raises(ValueError):
        create_optimizer(
            model,
            learning_rate=learning_rate,
        )


def test_invalid_weight_decay(model):
    with pytest.raises(ValueError):
        create_optimizer(
            model,
            weight_decay=-0.1,
        )


def test_frozen_model_optimizer(model):
    model.requires_grad_(False)

    with pytest.raises(ValueError):
        create_optimizer(model)


# Scheduler


def test_scheduler_reduces_learning_rate(model):
    optimizer = create_optimizer(model)

    scheduler = create_scheduler(
        optimizer,
        factor=0.5,
        patience=2,
    )

    for loss in [0.5, 0.6, 0.7, 0.8]:
        scheduler.step(loss)

    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        0.0005
    )


@pytest.mark.parametrize("factor", [0.0, 1.0, -0.5])
def test_invalid_scheduler_factor(model, factor):
    optimizer = create_optimizer(model)

    with pytest.raises(ValueError):
        create_scheduler(
            optimizer,
            factor=factor,
        )


# Early stopping


def test_early_stopping():
    stopper = EarlyStopping(
        patience=3,
        min_delta=0.0001,
    )

    assert not stopper.step(0.5)
    assert not stopper.step(0.6)
    assert not stopper.step(0.7)
    assert stopper.step(0.8)

    assert stopper.should_stop
    assert stopper.counter == 3
    assert stopper.best_loss == pytest.approx(0.5)


def test_early_stopping_counter_reset():
    stopper = EarlyStopping(patience=3)

    stopper.step(0.5)
    stopper.step(0.6)

    assert stopper.counter == 1

    stopper.step(0.4)

    assert stopper.counter == 0
    assert stopper.best_loss == pytest.approx(0.4)


def test_invalid_early_stopping_patience():
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)


def test_non_finite_validation_loss():
    stopper = EarlyStopping()

    with pytest.raises(ValueError):
        stopper.step(float("nan"))


# Checkpoint


def test_checkpoint_roundtrip(model, tmp_path):
    optimizer = create_optimizer(model)
    scheduler = create_scheduler(optimizer)

    model.eval()
    inputs = torch.randn(4, 12, 5)

    with torch.inference_mode():
        original_predictions = model(inputs)

    path = save_checkpoint(
        path=tmp_path / "model.pt",
        model=model,
        optimizer=optimizer,
        epoch=2,
        validation_loss=0.3,
        model_name="MLP",
        scheduler=scheduler,
    )

    assert path.is_file()

    restored_model = MLPForecaster(
        input_size=5,
        lookback=12,
        horizon=3,
        hidden_sizes=(16, 8),
        dropout=0.0,
    )

    checkpoint = load_checkpoint(
        path,
        restored_model,
    )

    restored_model.eval()

    with torch.inference_mode():
        restored_predictions = restored_model(inputs)

    torch.testing.assert_close(
        original_predictions,
        restored_predictions,
    )

    assert checkpoint["epoch"] == 2
    assert checkpoint["model_name"] == "MLP"
    assert checkpoint["validation_loss"] == pytest.approx(0.3)


def test_missing_checkpoint(model, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            tmp_path / "missing.pt",
            model,
        )


# Training and validation engine


def test_training_updates_parameters(model, loaders):
    train_loader, _ = loaders

    optimizer = create_optimizer(model)
    criterion = create_loss()

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    loss = train_one_epoch(
        model=model,
        dataloader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    assert np.isfinite(loss)
    assert model.training

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            model.parameters(),
            strict=True,
        )
    )


def test_validation_preserves_parameters(model, loaders):
    _, val_loader = loaders

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    loss = validate_one_epoch(
        model=model,
        dataloader=val_loader,
        criterion=create_loss(),
        device=torch.device("cpu"),
    )

    assert np.isfinite(loss)
    assert not model.training

    assert all(
        torch.equal(old, new)
        for old, new in zip(
            before,
            model.parameters(),
            strict=True,
        )
    )


# Trainer


def test_trainer_workflow(
    model,
    loaders,
    training_config,
    tmp_path,
):
    train_loader, val_loader = loaders

    trainer = Trainer(
        model=model,
        model_name="MLP",
        training_config=training_config,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path,
    )

    history = trainer.fit(
        train_loader,
        val_loader,
        verbose=False,
    )

    assert len(history) == 3
    assert trainer.checkpoint_path.is_file()
    assert not trainer.model.training

    assert trainer.best_loss == pytest.approx(
        min(row["val_loss"] for row in history)
    )

    restored_loss = validate_one_epoch(
        model=trainer.model,
        dataloader=val_loader,
        criterion=trainer.criterion,
        device=torch.device("cpu"),
    )

    assert restored_loss == pytest.approx(
        trainer.best_loss
    )

    with pytest.raises(RuntimeError):
        trainer.fit(
            train_loader,
            val_loader,
            verbose=False,
        )

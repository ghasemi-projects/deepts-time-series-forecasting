"""Unit tests for PyTorch DataLoader utilities."""

import pytest
import torch
from torch.utils.data import (
    RandomSampler,
    SequentialSampler,
    TensorDataset,
)

from deepts.data.dataloader import create_dataloader


@pytest.fixture
def sample_dataset() -> TensorDataset:
    """Create a small synthetic forecasting dataset."""
    x = torch.arange(
        20 * 12 * 5,
        dtype=torch.float32,
    ).reshape(20, 12, 5)

    y = torch.arange(
        20 * 6,
        dtype=torch.float32,
    ).reshape(20, 6)

    series = torch.arange(20, dtype=torch.int64)

    return TensorDataset(x, y, series)


def test_batch_shapes(sample_dataset) -> None:
    loader = create_dataloader(
        sample_dataset,
        batch_size=4,
    )

    x, y, series = next(iter(loader))

    assert x.shape == (4, 12, 5)
    assert y.shape == (4, 6)
    assert series.shape == (4,)


def test_batch_dtypes(sample_dataset) -> None:
    loader = create_dataloader(
        sample_dataset,
        batch_size=4,
    )

    x, y, series = next(iter(loader))

    assert x.dtype == torch.float32
    assert y.dtype == torch.float32
    assert series.dtype == torch.int64


def test_number_of_batches(sample_dataset) -> None:
    loader = create_dataloader(
        sample_dataset,
        batch_size=4,
    )

    assert len(loader) == 5


def test_preserves_incomplete_batch(
    sample_dataset,
) -> None:
    loader = create_dataloader(
        sample_dataset,
        batch_size=6,
    )

    batches = list(loader)

    assert len(batches) == 4
    assert batches[-1][0].shape[0] == 2
    assert not loader.drop_last


@pytest.mark.parametrize("shuffle", [True, False])
def test_preserves_all_samples(
    sample_dataset,
    shuffle,
) -> None:
    loader = create_dataloader(
        sample_dataset,
        batch_size=6,
        shuffle=shuffle,
    )

    indices = torch.cat([
        series for _, _, series in loader
    ])

    assert len(indices) == len(sample_dataset)

    torch.testing.assert_close(
        indices.sort().values,
        torch.arange(20),
    )


def test_sequential_sampler(sample_dataset) -> None:
    loader = create_dataloader(
        sample_dataset,
        shuffle=False,
    )

    assert isinstance(
        loader.sampler,
        SequentialSampler,
    )


def test_random_sampler(sample_dataset) -> None:
    loader = create_dataloader(
        sample_dataset,
        shuffle=True,
    )

    assert isinstance(
        loader.sampler,
        RandomSampler,
    )


def test_sequential_order(sample_dataset) -> None:
    loader = create_dataloader(
        sample_dataset,
        batch_size=4,
        shuffle=False,
    )

    indices = torch.cat([
        series for _, _, series in loader
    ])

    torch.testing.assert_close(
        indices,
        torch.arange(20),
    )


def test_same_seed_reproducibility(
    sample_dataset,
) -> None:
    loader_a = create_dataloader(
        sample_dataset,
        batch_size=4,
        shuffle=True,
        seed=42,
    )

    loader_b = create_dataloader(
        sample_dataset,
        batch_size=4,
        shuffle=True,
        seed=42,
    )

    order_a = torch.cat([
        series for _, _, series in loader_a
    ])

    order_b = torch.cat([
        series for _, _, series in loader_b
    ])

    assert torch.equal(order_a, order_b)


def test_different_seeds(sample_dataset) -> None:
    loader_a = create_dataloader(
        sample_dataset,
        shuffle=True,
        seed=42,
    )

    loader_b = create_dataloader(
        sample_dataset,
        shuffle=True,
        seed=123,
    )

    order_a = torch.cat([
        series for _, _, series in loader_a
    ])

    order_b = torch.cat([
        series for _, _, series in loader_b
    ])

    assert not torch.equal(order_a, order_b)


def test_worker_configuration(
    sample_dataset,
) -> None:
    loader = create_dataloader(
        sample_dataset,
        num_workers=0,
    )

    assert loader.num_workers == 0


@pytest.mark.parametrize("pin_memory", [True, False])
def test_pin_memory_configuration(
    sample_dataset,
    pin_memory,
) -> None:
    loader = create_dataloader(
        sample_dataset,
        pin_memory=pin_memory,
    )

    assert loader.pin_memory == pin_memory


@pytest.mark.parametrize("batch_size", [0, -1])
def test_rejects_invalid_batch_size(
    sample_dataset,
    batch_size,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        create_dataloader(
            sample_dataset,
            batch_size=batch_size,
        )


def test_rejects_negative_workers(
    sample_dataset,
) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        create_dataloader(
            sample_dataset,
            num_workers=-1,
        )


def test_rejects_empty_dataset() -> None:
    dataset = TensorDataset(
        torch.empty(0, 12, 5),
        torch.empty(0, 6),
        torch.empty(0, dtype=torch.int64),
    )

    with pytest.raises(ValueError, match="empty"):
        create_dataloader(dataset)

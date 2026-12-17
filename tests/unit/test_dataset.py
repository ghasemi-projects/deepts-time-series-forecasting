"""Unit tests for the electricity forecasting dataset."""

import numpy as np
import pandas as pd
import pytest
import torch

from deepts.data.dataset import ElectricityDataset
from deepts.data.features import create_calendar_features


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create two synthetic hourly time series."""
    index = pd.date_range(
        start="2024-01-01",
        periods=48,
        freq="h",
    )

    consumption = pd.DataFrame(
        {
            "T1": np.arange(48, dtype=np.float32),
            "T2": np.arange(100, 148, dtype=np.float32),
        },
        index=index,
    )

    calendar = create_calendar_features(index)

    return consumption, calendar


@pytest.fixture
def dataset(sample_data) -> ElectricityDataset:
    consumption, calendar = sample_data

    return ElectricityDataset(
        consumption=consumption,
        calendar=calendar,
        lookback=12,
        horizon=6,
        stride=1,
    )


def test_dataset_length(dataset) -> None:
    assert dataset.num_series == 2
    assert dataset.num_windows == 31
    assert len(dataset) == 62


def test_sample_shapes(dataset) -> None:
    x, y, _ = dataset[0]

    assert x.shape == (12, 5)
    assert y.shape == (6,)


def test_tensor_types(dataset) -> None:
    x, y, series_idx = dataset[0]

    assert isinstance(x, torch.Tensor)
    assert isinstance(y, torch.Tensor)
    assert isinstance(series_idx, int)


def test_tensor_dtypes(dataset) -> None:
    x, y, _ = dataset[0]

    assert x.dtype == torch.float32
    assert y.dtype == torch.float32


def test_first_sample_values(dataset) -> None:
    x, y, series_idx = dataset[0]

    torch.testing.assert_close(
        x[:, 0],
        torch.arange(12, dtype=torch.float32),
    )

    torch.testing.assert_close(
        y,
        torch.arange(12, 18, dtype=torch.float32),
    )

    assert series_idx == 0


def test_second_series_values(dataset) -> None:
    x, y, series_idx = dataset[1]

    torch.testing.assert_close(
        x[:, 0],
        torch.arange(100, 112, dtype=torch.float32),
    )

    torch.testing.assert_close(
        y,
        torch.arange(112, 118, dtype=torch.float32),
    )

    assert series_idx == 1


def test_next_window(dataset) -> None:
    x, y, series_idx = dataset[2]

    torch.testing.assert_close(
        x[:, 0],
        torch.arange(1, 13, dtype=torch.float32),
    )

    torch.testing.assert_close(
        y,
        torch.arange(13, 19, dtype=torch.float32),
    )

    assert series_idx == 0


def test_last_sample(dataset) -> None:
    x, y, series_idx = dataset[len(dataset) - 1]

    torch.testing.assert_close(
        x[:, 0],
        torch.arange(130, 142, dtype=torch.float32),
    )

    torch.testing.assert_close(
        y,
        torch.arange(142, 148, dtype=torch.float32),
    )

    assert series_idx == 1


def test_calendar_alignment(dataset, sample_data) -> None:
    _, calendar = sample_data
    x, _, _ = dataset[0]

    expected = torch.from_numpy(
        calendar.iloc[:12].to_numpy(
            dtype=np.float32,
            copy=True,
        )
    )

    torch.testing.assert_close(x[:, 1:], expected)


def test_stride(sample_data) -> None:
    consumption, calendar = sample_data

    dataset = ElectricityDataset(
        consumption,
        calendar,
        lookback=12,
        horizon=6,
        stride=6,
    )

    assert dataset.num_windows == 6
    assert len(dataset) == 12

    assert list(dataset.target_starts) == [
        12, 18, 24, 30, 36, 42,
    ]


def test_custom_target_start(sample_data) -> None:
    consumption, calendar = sample_data

    dataset = ElectricityDataset(
        consumption,
        calendar,
        lookback=12,
        horizon=6,
        stride=6,
        target_start=24,
    )

    x, y, _ = dataset[0]

    torch.testing.assert_close(
        x[:, 0],
        torch.arange(12, 24, dtype=torch.float32),
    )

    torch.testing.assert_close(
        y,
        torch.arange(24, 30, dtype=torch.float32),
    )

    assert dataset.num_windows == 4


def test_input_target_separation(dataset) -> None:
    for idx in range(len(dataset)):
        x, y, _ = dataset[idx]

        assert x[-1, 0].item() + 1 == y[0].item()


def test_sample_is_finite(dataset) -> None:
    x, y, _ = dataset[0]

    assert torch.isfinite(x).all()
    assert torch.isfinite(y).all()


def test_sample_mutation_does_not_modify_dataset(
    dataset,
) -> None:
    x, y, _ = dataset[0]

    x.fill_(-999)
    y.fill_(-999)

    new_x, new_y, _ = dataset[0]

    assert not (new_x == -999).any()
    assert not (new_y == -999).any()


@pytest.mark.parametrize("index", [-1, 62, 100])
def test_rejects_invalid_sample_index(
    dataset,
    index,
) -> None:
    with pytest.raises(IndexError, match="out of range"):
        dataset[index]


@pytest.mark.parametrize(
    ("lookback", "horizon", "stride"),
    [
        (0, 6, 1),
        (-1, 6, 1),
        (12, 0, 1),
        (12, -1, 1),
        (12, 6, 0),
        (12, 6, -1),
    ],
)
def test_rejects_invalid_window_parameters(
    sample_data,
    lookback,
    horizon,
    stride,
) -> None:
    consumption, calendar = sample_data

    with pytest.raises(ValueError, match="positive"):
        ElectricityDataset(
            consumption,
            calendar,
            lookback=lookback,
            horizon=horizon,
            stride=stride,
        )


def test_rejects_empty_data(sample_data) -> None:
    consumption, calendar = sample_data

    with pytest.raises(ValueError, match="empty"):
        ElectricityDataset(
            consumption.iloc[:0],
            calendar.iloc[:0],
        )


def test_rejects_misaligned_timestamps(
    sample_data,
) -> None:
    consumption, calendar = sample_data

    calendar = calendar.copy()
    calendar.index += pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match="timestamps"):
        ElectricityDataset(consumption, calendar)


def test_rejects_duplicate_series(sample_data) -> None:
    consumption, calendar = sample_data

    consumption = consumption.copy()
    consumption.columns = ["T1", "T1"]

    with pytest.raises(ValueError, match="unique"):
        ElectricityDataset(consumption, calendar)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_rejects_non_finite_consumption(
    sample_data,
    value,
) -> None:
    consumption, calendar = sample_data

    consumption.iloc[0, 0] = value

    with pytest.raises(ValueError, match="finite"):
        ElectricityDataset(consumption, calendar)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_rejects_non_finite_calendar(
    sample_data,
    value,
) -> None:
    consumption, calendar = sample_data

    calendar.iloc[0, 0] = value

    with pytest.raises(ValueError, match="finite"):
        ElectricityDataset(consumption, calendar)


def test_rejects_insufficient_history(
    sample_data,
) -> None:
    consumption, calendar = sample_data

    with pytest.raises(ValueError, match="historical"):
        ElectricityDataset(
            consumption,
            calendar,
            lookback=12,
            horizon=6,
            target_start=5,
        )


def test_rejects_insufficient_data(sample_data) -> None:
    consumption, calendar = sample_data

    with pytest.raises(ValueError, match="forecasting"):
        ElectricityDataset(
            consumption,
            calendar,
            lookback=40,
            horizon=12,
        )

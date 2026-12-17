"""Unit tests for chronological data splitting."""

import pandas as pd
import pytest

from deepts.data.splitting import chronological_split


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create a small hourly time series dataset."""
    index = pd.date_range(
        start="2024-01-01",
        periods=72,
        freq="h",
    )

    return pd.DataFrame(
        {
            "T1": range(72),
            "T2": range(100, 172),
        },
        index=index,
    )


def test_split_shapes(sample_data: pd.DataFrame) -> None:
    train, val, test = chronological_split(
        sample_data,
        "2024-01-02",
        "2024-01-03",
    )

    assert train.shape == (24, 2)
    assert val.shape == (24, 2)
    assert test.shape == (24, 2)


def test_split_has_no_overlap(
    sample_data: pd.DataFrame,
) -> None:
    train, val, test = chronological_split(
        sample_data,
        "2024-01-02",
        "2024-01-03",
    )

    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()

    assert train.index.intersection(val.index).empty
    assert train.index.intersection(test.index).empty
    assert val.index.intersection(test.index).empty


def test_split_preserves_data(
    sample_data: pd.DataFrame,
) -> None:
    splits = chronological_split(
        sample_data,
        "2024-01-02",
        "2024-01-03",
    )

    reconstructed = pd.concat(splits)

    pd.testing.assert_frame_equal(
        reconstructed,
        sample_data,
    )


def test_split_returns_independent_data(
    sample_data: pd.DataFrame,
) -> None:
    original = sample_data.copy()

    train, _, _ = chronological_split(
        sample_data,
        "2024-01-02",
        "2024-01-03",
    )

    train.iloc[0, 0] = -999

    pd.testing.assert_frame_equal(
        sample_data,
        original,
    )


def test_rejects_empty_data() -> None:
    with pytest.raises(ValueError, match="empty"):
        chronological_split(
            pd.DataFrame(),
            "2024-01-02",
            "2024-01-03",
        )


def test_rejects_invalid_index(
    sample_data: pd.DataFrame,
) -> None:
    data = sample_data.reset_index(drop=True)

    with pytest.raises(TypeError, match="DatetimeIndex"):
        chronological_split(
            data,
            "2024-01-02",
            "2024-01-03",
        )


def test_rejects_unsorted_timestamps(
    sample_data: pd.DataFrame,
) -> None:
    data = sample_data.iloc[::-1]

    with pytest.raises(ValueError, match="sorted"):
        chronological_split(
            data,
            "2024-01-02",
            "2024-01-03",
        )


def test_rejects_duplicate_timestamps(
    sample_data: pd.DataFrame,
) -> None:
    data = pd.concat([
        sample_data.iloc[:1],
        sample_data,
    ])

    with pytest.raises(ValueError, match="unique"):
        chronological_split(
            data,
            "2024-01-02",
            "2024-01-03",
        )


def test_rejects_missing_timestamps(
    sample_data: pd.DataFrame,
) -> None:
    data = sample_data.copy()

    index = data.index.to_list()
    index[0] = pd.NaT
    data.index = pd.DatetimeIndex(index)

    with pytest.raises(ValueError, match="missing"):
        chronological_split(
            data,
            "2024-01-02",
            "2024-01-03",
        )


@pytest.mark.parametrize(
    ("validation_start", "test_start"),
    [
        ("2024-01-03", "2024-01-02"),
        ("2024-01-02", "2024-01-02"),
    ],
)
def test_rejects_invalid_boundaries(
    sample_data: pd.DataFrame,
    validation_start: str,
    test_start: str,
) -> None:
    with pytest.raises(ValueError, match="precede"):
        chronological_split(
            sample_data,
            validation_start,
            test_start,
        )


def test_rejects_nat_boundary(
    sample_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="valid timestamps"):
        chronological_split(
            sample_data,
            "NaT",
            "2024-01-03",
        )


@pytest.mark.parametrize(
    ("validation_start", "test_start"),
    [
        ("2024-01-01", "2024-01-02"),
        ("2024-01-04", "2024-01-05"),
        ("2024-01-02", "2024-01-04"),
    ],
)
def test_rejects_empty_splits(
    sample_data: pd.DataFrame,
    validation_start: str,
    test_start: str,
) -> None:
    with pytest.raises(ValueError, match="observations"):
        chronological_split(
            sample_data,
            validation_start,
            test_start,
        )

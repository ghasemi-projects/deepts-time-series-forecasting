"""Unit tests for per-series standardization."""

import numpy as np
import pandas as pd
import pytest

from deepts.data.scaling import PerSeriesScaler


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create time series with different consumption scales."""
    return pd.DataFrame({
        "T1": [10.0, 20.0, 30.0, 40.0],
        "T2": [100.0, 200.0, 300.0, 400.0],
        "T3": [1.0, 2.0, 3.0, 4.0],
    })


def test_fit_returns_self(
    sample_data: pd.DataFrame,
) -> None:
    scaler = PerSeriesScaler()

    assert scaler.fit(sample_data) is scaler


def test_standardization_mean(
    sample_data: pd.DataFrame,
) -> None:
    scaled = PerSeriesScaler().fit_transform(sample_data)

    np.testing.assert_allclose(
        scaled.mean().to_numpy(),
        0,
        atol=1e-7,
    )


def test_standardization_std(
    sample_data: pd.DataFrame,
) -> None:
    scaled = PerSeriesScaler().fit_transform(sample_data)

    np.testing.assert_allclose(
        scaled.std(ddof=0).to_numpy(),
        1,
        atol=1e-7,
    )


def test_preserves_shape_and_labels(
    sample_data: pd.DataFrame,
) -> None:
    scaled = PerSeriesScaler().fit_transform(sample_data)

    assert scaled.shape == sample_data.shape
    assert scaled.index.equals(sample_data.index)
    assert scaled.columns.equals(sample_data.columns)


def test_inverse_transform(
    sample_data: pd.DataFrame,
) -> None:
    scaler = PerSeriesScaler()

    scaled = scaler.fit_transform(sample_data)
    restored = scaler.inverse_transform(scaled)

    np.testing.assert_allclose(
        restored.to_numpy(),
        sample_data.to_numpy(),
        atol=1e-7,
    )

    assert restored.index.equals(sample_data.index)
    assert restored.columns.equals(sample_data.columns)


def test_uses_training_statistics_only() -> None:
    train = pd.DataFrame({
        "T1": [10.0, 20.0, 30.0],
    })

    validation = pd.DataFrame({
        "T1": [100.0, 200.0, 300.0],
    })

    scaler = PerSeriesScaler()
    scaler.fit(train)

    scaled = scaler.transform(validation)

    expected = (
        validation.to_numpy()
        - train.mean().to_numpy()
    ) / train.std(ddof=0).to_numpy()

    np.testing.assert_allclose(
        scaled.to_numpy(),
        expected,
    )


def test_transform_does_not_refit(
    sample_data: pd.DataFrame,
) -> None:
    scaler = PerSeriesScaler()
    original = scaler.fit_transform(sample_data)

    scaler.transform(sample_data * 100)

    transformed = scaler.transform(sample_data)

    pd.testing.assert_frame_equal(
        original,
        transformed,
    )


def test_does_not_modify_input(
    sample_data: pd.DataFrame,
) -> None:
    original = sample_data.copy(deep=True)

    PerSeriesScaler().fit_transform(sample_data)

    pd.testing.assert_frame_equal(
        sample_data,
        original,
    )


def test_handles_constant_series() -> None:
    data = pd.DataFrame({
        "T1": [10.0, 10.0, 10.0],
    })

    scaler = PerSeriesScaler()
    scaled = scaler.fit_transform(data)

    np.testing.assert_allclose(
        scaled.to_numpy(),
        0,
    )

    restored = scaler.inverse_transform(scaled)

    np.testing.assert_allclose(
        restored.to_numpy(),
        data.to_numpy(),
    )


@pytest.mark.parametrize(
    "method",
    ["transform", "inverse_transform"],
)
def test_rejects_unfitted_scaler(
    sample_data: pd.DataFrame,
    method: str,
) -> None:
    scaler = PerSeriesScaler()

    with pytest.raises(RuntimeError, match="fitted"):
        getattr(scaler, method)(sample_data)


def test_rejects_empty_data() -> None:
    with pytest.raises(ValueError, match="empty"):
        PerSeriesScaler().fit(pd.DataFrame())


def test_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        PerSeriesScaler().fit(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_rejects_non_finite_values(
    value: float,
) -> None:
    data = pd.DataFrame({
        "T1": [1.0, value, 3.0],
    })

    with pytest.raises(ValueError, match="finite"):
        PerSeriesScaler().fit(data)


def test_rejects_duplicate_columns() -> None:
    data = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0]],
        columns=["T1", "T1"],
    )

    with pytest.raises(ValueError, match="unique"):
        PerSeriesScaler().fit(data)


def test_rejects_missing_columns(
    sample_data: pd.DataFrame,
) -> None:
    scaler = PerSeriesScaler().fit(sample_data)

    with pytest.raises(ValueError, match="columns"):
        scaler.transform(
            sample_data.drop(columns=["T3"])
        )


def test_rejects_reordered_columns(
    sample_data: pd.DataFrame,
) -> None:
    scaler = PerSeriesScaler().fit(sample_data)

    with pytest.raises(ValueError, match="columns"):
        scaler.transform(
            sample_data[["T3", "T2", "T1"]]
        )

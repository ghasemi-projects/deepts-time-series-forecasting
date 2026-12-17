"""Unit tests for calendar feature engineering."""

import numpy as np
import pandas as pd
import pytest

from deepts.data.features import create_calendar_features


@pytest.fixture
def sample_index() -> pd.DatetimeIndex:
    """Create one week of hourly timestamps."""
    return pd.date_range(
        start="2024-01-01",
        periods=168,
        freq="h",
    )


def test_feature_shape(
    sample_index: pd.DatetimeIndex,
) -> None:
    features = create_calendar_features(sample_index)

    assert features.shape == (168, 4)


def test_feature_names(
    sample_index: pd.DatetimeIndex,
) -> None:
    features = create_calendar_features(sample_index)

    assert features.columns.tolist() == [
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
    ]


def test_preserves_index(
    sample_index: pd.DatetimeIndex,
) -> None:
    features = create_calendar_features(sample_index)

    assert features.index.equals(sample_index)


def test_feature_dtype(
    sample_index: pd.DatetimeIndex,
) -> None:
    features = create_calendar_features(sample_index)

    assert features.to_numpy().dtype == np.float32


def test_features_are_finite(
    sample_index: pd.DatetimeIndex,
) -> None:
    features = create_calendar_features(sample_index)

    assert np.isfinite(features.to_numpy()).all()


def test_feature_range(
    sample_index: pd.DatetimeIndex,
) -> None:
    values = create_calendar_features(
        sample_index
    ).to_numpy()

    assert (values >= -1).all()
    assert (values <= 1).all()


@pytest.mark.parametrize(
    ("hour", "expected_sin", "expected_cos"),
    [
        (0, 0.0, 1.0),
        (6, 1.0, 0.0),
        (12, 0.0, -1.0),
        (18, -1.0, 0.0),
    ],
)
def test_hour_encoding(
    hour: int,
    expected_sin: float,
    expected_cos: float,
) -> None:
    index = pd.DatetimeIndex([
        pd.Timestamp("2024-01-01")
        + pd.Timedelta(hours=hour)
    ])

    features = create_calendar_features(index)

    np.testing.assert_allclose(
        features.iloc[0][["hour_sin", "hour_cos"]],
        [expected_sin, expected_cos],
        atol=1e-6,
    )


def test_monday_encoding() -> None:
    index = pd.DatetimeIndex(["2024-01-01"])

    features = create_calendar_features(index)

    np.testing.assert_allclose(
        features.iloc[0][
            ["weekday_sin", "weekday_cos"]
        ],
        [0.0, 1.0],
        atol=1e-6,
    )


def test_hour_unit_circle(
    sample_index: pd.DatetimeIndex,
) -> None:
    features = create_calendar_features(sample_index)

    np.testing.assert_allclose(
        features["hour_sin"] ** 2
        + features["hour_cos"] ** 2,
        1,
        atol=1e-6,
    )


def test_weekday_unit_circle(
    sample_index: pd.DatetimeIndex,
) -> None:
    features = create_calendar_features(sample_index)

    np.testing.assert_allclose(
        features["weekday_sin"] ** 2
        + features["weekday_cos"] ** 2,
        1,
        atol=1e-6,
    )


def test_daily_periodicity(
    sample_index: pd.DatetimeIndex,
) -> None:
    features = create_calendar_features(sample_index)

    hourly = features[
        ["hour_sin", "hour_cos"]
    ].to_numpy()

    np.testing.assert_allclose(
        hourly[:-24],
        hourly[24:],
        atol=1e-6,
    )


def test_weekly_periodicity() -> None:
    index = pd.date_range(
        start="2024-01-01",
        periods=336,
        freq="h",
    )

    features = create_calendar_features(index)

    weekly = features[
        ["weekday_sin", "weekday_cos"]
    ].to_numpy()

    np.testing.assert_allclose(
        weekly[:168],
        weekly[168:],
        atol=1e-6,
    )


def test_rejects_invalid_index() -> None:
    with pytest.raises(TypeError, match="DatetimeIndex"):
        create_calendar_features(pd.RangeIndex(24))


def test_rejects_empty_index() -> None:
    with pytest.raises(ValueError, match="empty"):
        create_calendar_features(pd.DatetimeIndex([]))


def test_rejects_missing_timestamps() -> None:
    index = pd.DatetimeIndex([
        pd.Timestamp("2024-01-01"),
        pd.NaT,
    ])

    with pytest.raises(ValueError, match="missing"):
        create_calendar_features(index)

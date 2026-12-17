"""Unit tests for baseline forecasting models."""

import numpy as np
import pytest

from deepts.models.baselines import (
    naive_forecast,
    seasonal_naive_forecast,
)


@pytest.fixture
def history() -> np.ndarray:
    return np.arange(1, 169, dtype=np.float64)


def test_naive_forecast_values(history) -> None:
    forecast = naive_forecast(history, horizon=24)

    np.testing.assert_array_equal(
        forecast,
        np.full(24, 168.0),
    )


def test_naive_forecast_shape(history) -> None:
    forecast = naive_forecast(history, horizon=24)

    assert forecast.shape == (24,)


def test_naive_forecast_dtype(history) -> None:
    forecast = naive_forecast(history)

    assert forecast.dtype == np.float64


@pytest.mark.parametrize("horizon", [1, 12, 24, 48, 168])
def test_naive_variable_horizon(history, horizon) -> None:
    forecast = naive_forecast(history, horizon=horizon)

    assert forecast.shape == (horizon,)
    assert np.all(forecast == history[-1])


def test_naive_single_observation() -> None:
    forecast = naive_forecast(
        np.array([15.0]),
        horizon=24,
    )

    np.testing.assert_array_equal(
        forecast,
        np.full(24, 15.0),
    )


def test_naive_zero_value() -> None:
    forecast = naive_forecast(
        np.array([10.0, 5.0, 0.0]),
        horizon=24,
    )

    assert np.all(forecast == 0)


def test_daily_seasonal_naive(history) -> None:
    forecast = seasonal_naive_forecast(
        history,
        horizon=24,
        seasonality=24,
    )

    np.testing.assert_array_equal(
        forecast,
        history[-24:],
    )


def test_weekly_seasonal_naive(history) -> None:
    forecast = seasonal_naive_forecast(
        history,
        horizon=24,
        seasonality=168,
    )

    np.testing.assert_array_equal(
        forecast,
        history[:24],
    )


def test_seasonal_forecast_shape(history) -> None:
    forecast = seasonal_naive_forecast(history)

    assert forecast.shape == (24,)


def test_seasonal_forecast_dtype(history) -> None:
    forecast = seasonal_naive_forecast(history)

    assert forecast.dtype == np.float64


def test_seasonal_horizon_shorter_than_period(
    history,
) -> None:
    forecast = seasonal_naive_forecast(
        history,
        horizon=12,
        seasonality=24,
    )

    np.testing.assert_array_equal(
        forecast,
        history[-24:-12],
    )


def test_seasonal_horizon_longer_than_period(
    history,
) -> None:
    forecast = seasonal_naive_forecast(
        history,
        horizon=48,
        seasonality=24,
    )

    expected = np.tile(history[-24:], 2)

    np.testing.assert_array_equal(forecast, expected)


def test_seasonal_partial_repetition(history) -> None:
    forecast = seasonal_naive_forecast(
        history,
        horizon=30,
        seasonality=24,
    )

    expected = np.concatenate([
        history[-24:],
        history[-24:-18],
    ])

    np.testing.assert_array_equal(forecast, expected)


def test_seasonal_exact_history_length() -> None:
    history = np.arange(24, dtype=np.float64)

    forecast = seasonal_naive_forecast(
        history,
        horizon=24,
        seasonality=24,
    )

    np.testing.assert_array_equal(forecast, history)


def test_seasonality_one_matches_naive(history) -> None:
    forecast = seasonal_naive_forecast(
        history,
        horizon=24,
        seasonality=1,
    )

    np.testing.assert_array_equal(
        forecast,
        naive_forecast(history),
    )


@pytest.mark.parametrize(
    "model",
    [naive_forecast, seasonal_naive_forecast],
)
def test_forecast_does_not_modify_history(
    model,
    history,
) -> None:
    original = history.copy()

    forecast = model(history)
    forecast[:] = -999

    np.testing.assert_array_equal(history, original)


@pytest.mark.parametrize(
    "model",
    [naive_forecast, seasonal_naive_forecast],
)
def test_rejects_empty_history(model) -> None:
    with pytest.raises(ValueError, match="empty"):
        model(np.array([]))


@pytest.mark.parametrize(
    "model",
    [naive_forecast, seasonal_naive_forecast],
)
def test_rejects_multidimensional_history(model) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        model(np.ones((24, 2)))


@pytest.mark.parametrize(
    "model",
    [naive_forecast, seasonal_naive_forecast],
)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_history(
    model,
    history,
    value,
) -> None:
    history[0] = value

    with pytest.raises(ValueError, match="finite"):
        model(history)


@pytest.mark.parametrize(
    "model",
    [naive_forecast, seasonal_naive_forecast],
)
@pytest.mark.parametrize("horizon", [0, -1])
def test_rejects_non_positive_horizon(
    model,
    history,
    horizon,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        model(history, horizon=horizon)


@pytest.mark.parametrize(
    "model",
    [naive_forecast, seasonal_naive_forecast],
)
@pytest.mark.parametrize("horizon", [1.5, "24", True])
def test_rejects_invalid_horizon_type(
    model,
    history,
    horizon,
) -> None:
    with pytest.raises(ValueError, match="integer"):
        model(history, horizon=horizon)


@pytest.mark.parametrize("seasonality", [0, -1])
def test_rejects_non_positive_seasonality(
    history,
    seasonality,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        seasonal_naive_forecast(
            history,
            seasonality=seasonality,
        )


@pytest.mark.parametrize("seasonality", [1.5, "24", True])
def test_rejects_invalid_seasonality_type(
    history,
    seasonality,
) -> None:
    with pytest.raises(ValueError, match="integer"):
        seasonal_naive_forecast(
            history,
            seasonality=seasonality,
        )


def test_rejects_insufficient_seasonal_history() -> None:
    history = np.arange(10, dtype=np.float64)

    with pytest.raises(ValueError, match="Insufficient"):
        seasonal_naive_forecast(
            history,
            seasonality=24,
        )

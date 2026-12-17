"""Unit tests for forecasting evaluation metrics."""

import numpy as np
import pytest

from deepts.evaluation.metrics import mae, mase, rmse, smape


@pytest.fixture
def actual() -> np.ndarray:
    return np.array([100, 200, 300, 400])


@pytest.fixture
def predicted() -> np.ndarray:
    return np.array([110, 190, 280, 420])


def test_mae(actual, predicted) -> None:
    assert mae(actual, predicted) == pytest.approx(15.0)


def test_rmse(actual, predicted) -> None:
    assert rmse(actual, predicted) == pytest.approx(
        np.sqrt(250)
    )


def test_smape(actual, predicted) -> None:
    expected = 100 * np.mean([
        20 / 210,
        20 / 390,
        40 / 580,
        40 / 820,
    ])

    assert smape(actual, predicted) == pytest.approx(expected)


def test_mase(actual, predicted) -> None:
    train = np.arange(1, 101, dtype=np.float64)

    result = mase(
        actual,
        predicted,
        train,
        seasonality=24,
    )

    assert result == pytest.approx(0.625)


@pytest.mark.parametrize("metric", [mae, rmse, smape])
def test_perfect_forecast(metric, actual) -> None:
    assert metric(actual, actual) == pytest.approx(0.0)


def test_perfect_mase(actual) -> None:
    train = np.arange(100, dtype=np.float64)

    assert mase(actual, actual, train) == pytest.approx(0.0)


def test_smape_both_zero() -> None:
    actual = np.zeros(5)
    predicted = np.zeros(5)

    assert smape(actual, predicted) == pytest.approx(0.0)


def test_smape_actual_zero() -> None:
    actual = np.array([0, 0])
    predicted = np.array([10, 20])

    assert smape(actual, predicted) == pytest.approx(200.0)


def test_smape_prediction_zero() -> None:
    actual = np.array([10, 20])
    predicted = np.array([0, 0])

    assert smape(actual, predicted) == pytest.approx(200.0)


def test_smape_mixed_zeros() -> None:
    actual = np.array([0, 10])
    predicted = np.array([0, 0])

    assert smape(actual, predicted) == pytest.approx(100.0)


def test_smape_symmetry(actual, predicted) -> None:
    assert smape(actual, predicted) == pytest.approx(
        smape(predicted, actual)
    )


@pytest.mark.parametrize("metric", [mae, rmse, smape])
def test_multidimensional_inputs(metric) -> None:
    actual = np.array([[10, 20], [30, 40]])
    predicted = actual + 5

    assert metric(actual, predicted) == pytest.approx(
        metric(actual.ravel(), predicted.ravel())
    )


@pytest.mark.parametrize("metric", [mae, rmse, smape])
def test_rejects_mismatched_shapes(metric) -> None:
    with pytest.raises(ValueError, match="shapes"):
        metric(np.ones(3), np.ones(4))


@pytest.mark.parametrize("metric", [mae, rmse, smape])
def test_rejects_empty_inputs(metric) -> None:
    with pytest.raises(ValueError, match="empty"):
        metric(np.array([]), np.array([]))


@pytest.mark.parametrize("metric", [mae, rmse, smape])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_actual(metric, value) -> None:
    actual = np.array([1.0, value])
    predicted = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="Actual"):
        metric(actual, predicted)


@pytest.mark.parametrize("metric", [mae, rmse, smape])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_predictions(metric, value) -> None:
    actual = np.array([1.0, 2.0])
    predicted = np.array([1.0, value])

    with pytest.raises(ValueError, match="Predicted"):
        metric(actual, predicted)


def test_mase_rejects_multidimensional_training(
    actual,
    predicted,
) -> None:
    train = np.ones((100, 2))

    with pytest.raises(ValueError, match="one-dimensional"):
        mase(actual, predicted, train)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_mase_rejects_non_finite_training(
    actual,
    predicted,
    value,
) -> None:
    train = np.arange(100, dtype=np.float64)
    train[0] = value

    with pytest.raises(ValueError, match="finite"):
        mase(actual, predicted, train)


@pytest.mark.parametrize("seasonality", [0, -1])
def test_mase_rejects_invalid_seasonality(
    actual,
    predicted,
    seasonality,
) -> None:
    train = np.arange(100)

    with pytest.raises(ValueError, match="positive"):
        mase(actual, predicted, train, seasonality)


@pytest.mark.parametrize("length", [10, 24])
def test_mase_rejects_insufficient_training(
    actual,
    predicted,
    length,
) -> None:
    train = np.arange(length)

    with pytest.raises(ValueError, match="Insufficient"):
        mase(actual, predicted, train, seasonality=24)


def test_mase_rejects_zero_denominator(
    actual,
    predicted,
) -> None:
    train = np.ones(100)

    with pytest.raises(ValueError, match="denominator"):
        mase(actual, predicted, train)


def test_mase_scale_invariance(actual, predicted) -> None:
    train = np.arange(100, dtype=np.float64)

    original = mase(actual, predicted, train)

    scaled = mase(
        actual * 10,
        predicted * 10,
        train * 10,
    )

    assert scaled == pytest.approx(original)

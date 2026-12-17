"""Unit tests for per-series forecasting evaluation."""

import numpy as np
import pandas as pd
import pytest

from deepts.evaluation.evaluator import evaluate_per_series


@pytest.fixture
def sample_data():
    training_data = pd.DataFrame({
        "T1": np.arange(1, 49, dtype=np.float64),
        "T2": np.arange(101, 149, dtype=np.float64),
    })

    actuals = np.array([
        [[10.0, 20.0], [100.0, 200.0]],
        [[30.0, 40.0], [300.0, 400.0]],
    ])

    predictions = actuals + 2.0

    return actuals, predictions, training_data


def test_output_shape(sample_data) -> None:
    result = evaluate_per_series(*sample_data)

    assert result.shape == (2, 4)


def test_output_columns(sample_data) -> None:
    result = evaluate_per_series(*sample_data)

    assert list(result.columns) == [
        "MAE",
        "RMSE",
        "sMAPE",
        "MASE",
    ]


def test_series_index(sample_data) -> None:
    result = evaluate_per_series(*sample_data)

    assert list(result.index) == ["T1", "T2"]
    assert result.index.name == "Series"


def test_mae_values(sample_data) -> None:
    result = evaluate_per_series(*sample_data)

    np.testing.assert_allclose(
        result["MAE"],
        [2.0, 2.0],
    )


def test_rmse_values(sample_data) -> None:
    result = evaluate_per_series(*sample_data)

    np.testing.assert_allclose(
        result["RMSE"],
        [2.0, 2.0],
    )


def test_smape_values(sample_data) -> None:
    actuals, predictions, training_data = sample_data

    result = evaluate_per_series(
        actuals,
        predictions,
        training_data,
    )

    expected = (
        200
        * np.abs(actuals - predictions)
        / (np.abs(actuals) + np.abs(predictions))
    ).mean(axis=(0, 2))

    np.testing.assert_allclose(
        result["sMAPE"],
        expected,
    )


def test_mase_values(sample_data) -> None:
    result = evaluate_per_series(*sample_data)

    np.testing.assert_allclose(
        result["MASE"],
        [2.0 / 24.0, 2.0 / 24.0],
    )


def test_custom_seasonality(sample_data) -> None:
    result = evaluate_per_series(
        *sample_data,
        seasonality=12,
    )

    np.testing.assert_allclose(
        result["MASE"],
        [2.0 / 12.0, 2.0 / 12.0],
    )


def test_perfect_forecasts(sample_data) -> None:
    actuals, _, training_data = sample_data

    result = evaluate_per_series(
        actuals,
        actuals.copy(),
        training_data,
    )

    assert (result == 0).all().all()


def test_zero_actuals_and_predictions(sample_data) -> None:
    actuals, _, training_data = sample_data

    zeros = np.zeros_like(actuals)

    result = evaluate_per_series(
        zeros,
        zeros,
        training_data,
    )

    assert (result == 0).all().all()


def test_independent_series_evaluation(sample_data) -> None:
    actuals, predictions, training_data = sample_data

    predictions[:, 0, :] = actuals[:, 0, :]

    result = evaluate_per_series(
        actuals,
        predictions,
        training_data,
    )

    assert result.loc["T1", "MAE"] == 0
    assert result.loc["T2", "MAE"] == 2


def test_inputs_are_not_modified(sample_data) -> None:
    actuals, predictions, training_data = sample_data

    original_actuals = actuals.copy()
    original_predictions = predictions.copy()
    original_training = training_data.copy()

    evaluate_per_series(
        actuals,
        predictions,
        training_data,
    )

    np.testing.assert_array_equal(
        actuals,
        original_actuals,
    )

    np.testing.assert_array_equal(
        predictions,
        original_predictions,
    )

    pd.testing.assert_frame_equal(
        training_data,
        original_training,
    )


@pytest.mark.parametrize(
    "shape",
    [(4,), (2, 2), (2, 2, 2, 2)],
)
def test_rejects_invalid_dimensions(
    sample_data,
    shape,
) -> None:
    _, _, training_data = sample_data

    actuals = np.ones(shape)

    with pytest.raises(
        ValueError,
        match="three-dimensional",
    ):
        evaluate_per_series(
            actuals,
            actuals,
            training_data,
        )


def test_rejects_mismatched_shapes(sample_data) -> None:
    actuals, predictions, training_data = sample_data

    with pytest.raises(ValueError, match="shapes"):
        evaluate_per_series(
            actuals,
            predictions[:, :, :1],
            training_data,
        )


def test_rejects_empty_forecasts(sample_data) -> None:
    _, _, training_data = sample_data

    empty = np.empty((0, 2, 2))

    with pytest.raises(ValueError, match="empty"):
        evaluate_per_series(
            empty,
            empty,
            training_data,
        )


def test_rejects_empty_training_data(sample_data) -> None:
    actuals, predictions, training_data = sample_data

    with pytest.raises(ValueError, match="empty"):
        evaluate_per_series(
            actuals,
            predictions,
            training_data.iloc[:0],
        )


def test_rejects_duplicate_series(sample_data) -> None:
    actuals, predictions, training_data = sample_data

    training_data.columns = ["T1", "T1"]

    with pytest.raises(ValueError, match="unique"):
        evaluate_per_series(
            actuals,
            predictions,
            training_data,
        )


def test_rejects_series_count_mismatch(sample_data) -> None:
    actuals, predictions, training_data = sample_data

    with pytest.raises(ValueError, match="Number of series"):
        evaluate_per_series(
            actuals,
            predictions,
            training_data[["T1"]],
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_rejects_non_finite_actuals(
    sample_data,
    value,
) -> None:
    actuals, predictions, training_data = sample_data

    actuals[0, 0, 0] = value

    with pytest.raises(ValueError, match="finite"):
        evaluate_per_series(
            actuals,
            predictions,
            training_data,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_rejects_non_finite_predictions(
    sample_data,
    value,
) -> None:
    actuals, predictions, training_data = sample_data

    predictions[0, 0, 0] = value

    with pytest.raises(ValueError, match="finite"):
        evaluate_per_series(
            actuals,
            predictions,
            training_data,
        )


def test_rejects_zero_mase_scale(sample_data) -> None:
    actuals, predictions, training_data = sample_data

    training_data["T1"] = 10.0

    with pytest.raises(ValueError, match="denominator"):
        evaluate_per_series(
            actuals,
            predictions,
            training_data,
        )


def test_rejects_insufficient_training_data(
    sample_data,
) -> None:
    actuals, predictions, training_data = sample_data

    with pytest.raises(ValueError, match="Insufficient"):
        evaluate_per_series(
            actuals,
            predictions,
            training_data.iloc[:12],
        )

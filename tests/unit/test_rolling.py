"""Unit tests for rolling-origin forecasting."""

import numpy as np
import pandas as pd
import pytest

from deepts.evaluation.rolling import rolling_origin_forecast
from deepts.models.baselines import naive_forecast


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.date_range(
        "2024-01-01",
        periods=48,
        freq="h",
    )

    data = pd.DataFrame(
        {
            "T1": np.arange(48, dtype=np.float64),
            "T2": np.arange(100, 148, dtype=np.float64),
        },
        index=index,
    )

    return data.iloc[:24].copy(), data.iloc[24:].copy()


def run_forecast(history, evaluation, **kwargs):
    options = {
        "forecast_fn": naive_forecast,
        "lookback": 12,
        "horizon": 6,
        "stride": 6,
    }

    options.update(kwargs)

    return rolling_origin_forecast(
        history,
        evaluation,
        **options,
    )


def test_output_shapes(sample_data) -> None:
    history, evaluation = sample_data

    actuals, predictions, timestamps = run_forecast(
        history, evaluation
    )

    assert actuals.shape == (4, 2, 6)
    assert predictions.shape == (4, 2, 6)
    assert len(timestamps) == 4


def test_output_dtypes(sample_data) -> None:
    history, evaluation = sample_data

    actuals, predictions, _ = run_forecast(
        history, evaluation
    )

    assert actuals.dtype == np.float64
    assert predictions.dtype == np.float64


def test_first_actual_values(sample_data) -> None:
    history, evaluation = sample_data

    actuals, _, _ = run_forecast(history, evaluation)

    np.testing.assert_array_equal(
        actuals[0, 0],
        np.arange(24, 30),
    )

    np.testing.assert_array_equal(
        actuals[0, 1],
        np.arange(124, 130),
    )


def test_first_predictions(sample_data) -> None:
    history, evaluation = sample_data

    _, predictions, _ = run_forecast(
        history, evaluation
    )

    np.testing.assert_array_equal(
        predictions[0, 0],
        np.full(6, 23.0),
    )

    np.testing.assert_array_equal(
        predictions[0, 1],
        np.full(6, 123.0),
    )


def test_last_actual_values(sample_data) -> None:
    history, evaluation = sample_data

    actuals, _, _ = run_forecast(history, evaluation)

    np.testing.assert_array_equal(
        actuals[-1, 0],
        np.arange(42, 48),
    )


def test_rolling_context_updates(sample_data) -> None:
    history, evaluation = sample_data

    _, predictions, _ = run_forecast(
        history, evaluation
    )

    np.testing.assert_array_equal(
        predictions[:, 0, 0],
        np.array([23, 29, 35, 41]),
    )


def test_timestamp_alignment(sample_data) -> None:
    history, evaluation = sample_data

    _, _, timestamps = run_forecast(
        history, evaluation
    )

    assert timestamps.equals(evaluation.index[::6])


def test_all_actual_values_preserved(sample_data) -> None:
    history, evaluation = sample_data

    actuals, _, _ = run_forecast(history, evaluation)

    reconstructed = actuals.transpose(
        0, 2, 1
    ).reshape(-1, 2)

    np.testing.assert_array_equal(
        reconstructed,
        evaluation.to_numpy(),
    )


def test_overlapping_forecast_windows(sample_data) -> None:
    history, evaluation = sample_data

    actuals, predictions, timestamps = run_forecast(
        history,
        evaluation,
        stride=3,
    )

    assert actuals.shape == (7, 2, 6)
    assert predictions.shape == (7, 2, 6)
    assert len(timestamps) == 7


def test_future_changes_do_not_affect_forecast(
    sample_data,
) -> None:
    history, evaluation = sample_data

    _, original, _ = run_forecast(
        history, evaluation
    )

    modified = evaluation.copy()
    modified.iloc[:6] += 1000

    _, updated, _ = run_forecast(
        history, modified
    )

    np.testing.assert_array_equal(
        original[0],
        updated[0],
    )

    assert not np.array_equal(
        original[1],
        updated[1],
    )


def test_inputs_are_not_modified(sample_data) -> None:
    history, evaluation = sample_data

    original_history = history.copy()
    original_evaluation = evaluation.copy()

    run_forecast(history, evaluation)

    pd.testing.assert_frame_equal(
        history,
        original_history,
    )

    pd.testing.assert_frame_equal(
        evaluation,
        original_evaluation,
    )


@pytest.mark.parametrize("empty_input", ["history", "evaluation"])
def test_rejects_empty_inputs(
    sample_data,
    empty_input,
) -> None:
    history, evaluation = sample_data

    if empty_input == "history":
        history = history.iloc[:0]
    else:
        evaluation = evaluation.iloc[:0]

    with pytest.raises(ValueError, match="empty"):
        run_forecast(history, evaluation)


def test_rejects_mismatched_columns(sample_data) -> None:
    history, evaluation = sample_data

    evaluation = evaluation[["T2", "T1"]]

    with pytest.raises(ValueError, match="columns must match"):
        run_forecast(history, evaluation)


def test_rejects_duplicate_columns(sample_data) -> None:
    history, evaluation = sample_data

    history.columns = ["T1", "T1"]
    evaluation.columns = ["T1", "T1"]

    with pytest.raises(ValueError, match="unique"):
        run_forecast(history, evaluation)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("lookback", 0),
        ("lookback", -1),
        ("horizon", 0),
        ("horizon", -1),
        ("stride", 0),
        ("stride", -1),
    ],
)
def test_rejects_invalid_window_parameters(
    sample_data,
    parameter,
    value,
) -> None:
    history, evaluation = sample_data

    with pytest.raises(ValueError, match="positive"):
        run_forecast(
            history,
            evaluation,
            **{parameter: value},
        )


def test_rejects_insufficient_history(sample_data) -> None:
    history, evaluation = sample_data

    with pytest.raises(ValueError, match="historical"):
        run_forecast(
            history.iloc[-5:],
            evaluation,
        )


def test_rejects_insufficient_evaluation(sample_data) -> None:
    history, evaluation = sample_data

    with pytest.raises(ValueError, match="evaluation"):
        run_forecast(
            history,
            evaluation.iloc[:3],
        )


def test_rejects_invalid_index(sample_data) -> None:
    history, evaluation = sample_data

    history = history.reset_index(drop=True)
    evaluation = evaluation.reset_index(drop=True)

    with pytest.raises(ValueError, match="DatetimeIndex"):
        run_forecast(history, evaluation)


def test_rejects_missing_timestamps(sample_data) -> None:
    history, evaluation = sample_data

    index = evaluation.index.to_list()
    index[0] = pd.NaT
    evaluation.index = pd.DatetimeIndex(index)

    with pytest.raises(ValueError, match="missing"):
        run_forecast(history, evaluation)


def test_rejects_unsorted_timestamps(sample_data) -> None:
    history, evaluation = sample_data

    evaluation = evaluation.iloc[::-1]

    with pytest.raises(ValueError, match="sorted"):
        run_forecast(history, evaluation)


def test_rejects_duplicate_timestamps(sample_data) -> None:
    history, evaluation = sample_data

    index = evaluation.index.to_list()
    index[1] = index[0]
    evaluation.index = pd.DatetimeIndex(index)

    with pytest.raises(ValueError, match="unique"):
        run_forecast(history, evaluation)


def test_rejects_nonconsecutive_timestamps(
    sample_data,
) -> None:
    history, evaluation = sample_data

    evaluation.index += pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match="consecutive"):
        run_forecast(history, evaluation)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_observations(
    sample_data,
    value,
) -> None:
    history, evaluation = sample_data

    evaluation.iloc[0, 0] = value

    with pytest.raises(ValueError, match="finite"):
        run_forecast(history, evaluation)


def test_rejects_invalid_forecast_shape(sample_data) -> None:
    history, evaluation = sample_data

    def invalid_forecast(history, horizon):
        return np.zeros(horizon + 1)

    with pytest.raises(ValueError, match="forecast shape"):
        run_forecast(
            history,
            evaluation,
            forecast_fn=invalid_forecast,
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_forecasts(
    sample_data,
    value,
) -> None:
    history, evaluation = sample_data

    def invalid_forecast(history, horizon):
        return np.full(horizon, value)

    with pytest.raises(ValueError, match="Forecast must be finite"):
        run_forecast(
            history,
            evaluation,
            forecast_fn=invalid_forecast,
        )

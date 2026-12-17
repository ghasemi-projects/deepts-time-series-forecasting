"""Unit tests for neural forecasting models."""

import io

import pytest
import torch
from torch import nn

from deepts.models.gru import GRUForecaster
from deepts.models.lstm import LSTMForecaster
from deepts.models.mlp import MLPForecaster
from deepts.models.rnn import RNNForecaster
from deepts.models.transformer import (
    PositionalEncoding,
    TransformerForecaster,
)

MODEL_CLASSES = [
    MLPForecaster,
    RNNForecaster,
    GRUForecaster,
    LSTMForecaster,
    TransformerForecaster,
]


@pytest.fixture(params=MODEL_CLASSES, ids=[
    "MLP",
    "RNN",
    "GRU",
    "LSTM",
    "Transformer",
])
def model_class(request):
    return request.param


@pytest.fixture
def model(model_class):
    torch.manual_seed(42)

    return model_class(
        input_size=5,
        lookback=24,
        horizon=6,
    )


@pytest.fixture
def sample_input():
    return torch.randn(4, 24, 5)


def test_model_initialization(model):
    assert isinstance(model, nn.Module)
    assert model.input_size == 5
    assert model.lookback == 24
    assert model.horizon == 6


@pytest.mark.parametrize("batch_size", [1, 4, 8])
def test_forward_output_shape(model, batch_size):
    x = torch.randn(batch_size, 24, 5)

    model.eval()

    with torch.inference_mode():
        output = model(x)

    assert output.shape == (batch_size, 6)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    "shape",
    [
        (24, 5),
        (4, 23, 5),
        (4, 24, 4),
    ],
)
def test_invalid_input_shape(model, shape):
    x = torch.randn(*shape)

    with pytest.raises(ValueError):
        model(x)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_size": 0},
        {"lookback": 0},
        {"horizon": 0},
        {"dropout": -0.1},
        {"dropout": 1.0},
    ],
)
def test_invalid_configuration(model_class, kwargs):
    with pytest.raises(ValueError):
        model_class(**kwargs)


def test_backward_pass(model, sample_input):
    model.train()

    target = torch.randn(4, 6)

    prediction = model(sample_input)
    loss = nn.HuberLoss()(prediction, target)

    assert torch.isfinite(loss)

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_optimizer_updates_parameters(model, sample_input):
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    target = torch.randn(4, 6)

    optimizer.zero_grad()

    loss = nn.HuberLoss()(
        model(sample_input),
        target,
    )

    loss.backward()
    optimizer.step()

    assert any(
        not torch.equal(previous, current)
        for previous, current in zip(
            before,
            model.parameters(),
            strict=True,
        )
    )


def test_eval_mode_is_deterministic(model, sample_input):
    model.eval()

    with torch.inference_mode():
        output_a = model(sample_input)
        output_b = model(sample_input)

    torch.testing.assert_close(output_a, output_b)


def test_model_serialization(
    model,
    model_class,
    sample_input,
):
    model.eval()

    with torch.inference_mode():
        expected = model(sample_input)

    buffer = io.BytesIO()

    torch.save(model.state_dict(), buffer)

    buffer.seek(0)

    restored_model = model_class(
        input_size=5,
        lookback=24,
        horizon=6,
    )

    restored_model.load_state_dict(
        torch.load(
            buffer,
            map_location="cpu",
            weights_only=True,
        )
    )

    restored_model.eval()

    with torch.inference_mode():
        actual = restored_model(sample_input)

    torch.testing.assert_close(actual, expected)


def test_positional_encoding_shape():
    encoding = PositionalEncoding(
        d_model=64,
        max_length=24,
    )

    x = torch.zeros(4, 24, 64)

    output = encoding(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_positional_encoding_distinguishes_positions():
    encoding = PositionalEncoding(
        d_model=64,
        max_length=24,
    )

    x = torch.zeros(1, 24, 64)

    output = encoding(x)

    assert not torch.equal(
        output[:, 0, :],
        output[:, 1, :],
    )


def test_positional_encoding_is_not_trainable():
    encoding = PositionalEncoding(
        d_model=64,
        max_length=24,
    )

    assert len(list(encoding.parameters())) == 0
    assert "encoding" in dict(encoding.named_buffers())
    assert not encoding.encoding.requires_grad


def test_invalid_attention_configuration():
    with pytest.raises(ValueError):
        TransformerForecaster(
            d_model=64,
            nhead=3,
        )

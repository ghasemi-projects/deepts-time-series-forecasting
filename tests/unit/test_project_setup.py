import torch

import deepts


def test_package_import():
    assert deepts.__name__ == "deepts"


def test_pytorch_tensor_operations():
    x = torch.tensor([1.0, 2.0, 3.0])
    result = x * 2

    torch.testing.assert_close(
        result,
        torch.tensor([2.0, 4.0, 6.0]),
    )


def test_pytorch_autograd():
    x = torch.tensor(3.0, requires_grad=True)
    y = x**2

    y.backward()

    torch.testing.assert_close(x.grad, torch.tensor(6.0))

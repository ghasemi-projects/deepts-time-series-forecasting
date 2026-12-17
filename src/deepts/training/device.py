"""Device selection utilities for PyTorch training."""

import torch


def get_device() -> torch.device:
    """Select CUDA when available, otherwise use CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def get_device_info() -> dict[str, str | int | float]:
    """Return information about the selected device."""
    device = get_device()

    info = {
        "device": device.type,
        "pytorch_version": str(torch.__version__),
        "cuda_available": str(torch.cuda.is_available()),
    }

    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)

        info.update({
            "gpu_name": properties.name,
            "gpu_memory_gb": round(
                properties.total_memory / 1024**3,
                2,
            ),
            "gpu_count": torch.cuda.device_count(),
            "cuda_version": str(torch.version.cuda),
        })

    return info

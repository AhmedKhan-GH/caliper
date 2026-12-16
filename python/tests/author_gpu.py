"""Device selection for the GPU author tests."""

import os
import sys
from pathlib import Path
from typing import NoReturn

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "acceptance"))
from desktop_gpu import GPU, RENDERER  # noqa: E402, F401


def skip_gpu(reason: str) -> NoReturn:
    if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


def require_gpu() -> torch.device:
    if GPU == "mps" and torch.backends.mps.is_available():
        return torch.device(GPU)
    if GPU == "cuda" and torch.cuda.is_available():
        return torch.device(GPU)
    if GPU is None:
        skip_gpu("The author suite has no GPU backend on this platform.")
    skip_gpu(f"The author suite requires an available {GPU} device.")


def cuda_only(test):
    """Collect this test on the CUDA lane, even when its device is unavailable."""
    test.__test__ = GPU == "cuda"
    return test


@pytest.fixture
def native_device():
    device = require_gpu()
    from caliper import _producer, _programs
    assert _producer.ABI_VERSION == _programs.PRODUCER_ABI
    return device


def device_tensor(value, device):
    """Use storage the native producer can import without a host copy."""
    value = torch.as_tensor(value)
    device = torch.device(device)
    if device.type == "cuda":
        from caliper import _programs
        return _programs._cuda_empty(tuple(value.shape), dtype=value.dtype, device=device).copy_(value)
    return value.to(device)

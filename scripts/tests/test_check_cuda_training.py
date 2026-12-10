from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from check_cuda_training import inspect_cuda


def fake_torch(*, available=True, build="13.0", free=2 * 1024 ** 3):
    return SimpleNamespace(
        device=torch.device, __version__="fixture", version=SimpleNamespace(cuda=build),
        cuda=SimpleNamespace(
            is_available=lambda: available, current_device=lambda: 0,
            device_count=lambda: 1, mem_get_info=lambda device: (free, 16 * 1024 ** 3),
            get_device_name=lambda device: "fixture GPU",
            get_device_capability=lambda device: (12, 0),
        ),
        random=Mock(),
    )

@pytest.mark.parametrize("device", ["cpu", "mps", "cuda:3"])
def test_refuses_wrong_or_missing_device(device):
    with pytest.raises(ValueError):
        inspect_cuda(fake_torch(), device)

@pytest.mark.parametrize("available,build", [(False, "13.0"), (True, None)])
def test_no_cpu_fallback(available, build):
    with pytest.raises(RuntimeError, match="CUDA-enabled"):
        inspect_cuda(fake_torch(available=available, build=build), "cuda:0")

def test_inspection_does_not_run_optimizer():
    fake = fake_torch()
    result = inspect_cuda(fake, "cuda:0")
    assert result["smoke"] == "not_requested"
    assert result["production_fit_established"] is False
    fake.random.fork_rng.assert_not_called()

def test_smoke_refuses_low_memory_before_allocating():
    fake = fake_torch(free=1024)
    with pytest.raises(RuntimeError, match="Insufficient"):
        inspect_cuda(fake, "cuda:0", smoke=True)
    fake.random.fork_rng.assert_not_called()

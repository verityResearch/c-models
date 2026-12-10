"""Device-selection regressions for generic gem training."""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as gem_main  # noqa: E402


def test_default_training_device_prefers_cuda_then_mps_then_cpu(monkeypatch):
    monkeypatch.delenv("C_MODELS_DEVICE", raising=False)
    monkeypatch.setattr(gem_main.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gem_main.torch.backends, "mps",
                        SimpleNamespace(is_available=lambda: True), raising=False)
    assert gem_main._default_training_device().type == "cuda"

    monkeypatch.setattr(gem_main.torch.cuda, "is_available", lambda: False)
    assert gem_main._default_training_device().type == "mps"

    monkeypatch.setattr(gem_main.torch.backends, "mps",
                        SimpleNamespace(is_available=lambda: False), raising=False)
    assert gem_main._default_training_device().type == "cpu"


def test_default_training_device_honors_cpu_override(monkeypatch):
    monkeypatch.setenv("C_MODELS_DEVICE", "cpu")
    monkeypatch.setattr(gem_main.torch.cuda, "is_available", lambda: True)

    assert gem_main._default_training_device() == gem_main.torch.device("cpu")


def test_default_training_device_refuses_unavailable_accelerator_override(
        monkeypatch):
    monkeypatch.setenv("C_MODELS_DEVICE", "mps")
    monkeypatch.setattr(gem_main.torch.backends, "mps",
                        SimpleNamespace(is_built=lambda: False,
                                        is_available=lambda: True),
                        raising=False)

    with pytest.raises(RuntimeError, match="MPS is not available"):
        gem_main._default_training_device()


def test_default_training_device_requires_built_mps(monkeypatch):
    monkeypatch.delenv("C_MODELS_DEVICE", raising=False)
    monkeypatch.setattr(gem_main.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(gem_main.torch.backends, "mps",
                        SimpleNamespace(is_built=lambda: False,
                                        is_available=lambda: True),
                        raising=False)

    assert gem_main._default_training_device().type == "cpu"


def test_create_train_from_scratch_trainer_honors_explicit_device():
    cfg = gem_main.TrainingRunConfig(
        mode="scratch", vocab_size=64, d_model=16, num_heads=4)
    device = gem_main.torch.device("cpu")

    trainer = gem_main.create_train_from_scratch_trainer(
        cfg, with_reference=False, device=device)

    assert trainer.device == device
    assert next(trainer.model.parameters()).device == device

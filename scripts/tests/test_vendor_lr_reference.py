"""Diagnostic references do not replace production scheduling."""
import importlib.util
from pathlib import Path
import pytest

PATH = Path(__file__).resolve().parents[1] / "vendor/transformers/lr_reference.py"
spec = importlib.util.spec_from_file_location("vendor_lr_reference", PATH)
assert spec is not None and spec.loader is not None
lr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lr)


@pytest.mark.parametrize("step,expected", [(0, 0), (1, .5), (2, 1), (10, 1)])
def test_constant(step, expected):
    assert lr._get_constant_schedule_with_warmup_lr_lambda(
        step, num_warmup_steps=2) == expected


@pytest.mark.parametrize("step,expected", [(0, 0), (2, 1), (6, .5), (10, 0), (11, 0)])
def test_linear(step, expected):
    assert lr._get_linear_schedule_with_warmup_lr_lambda(
        step, num_warmup_steps=2, num_training_steps=10) == expected


@pytest.mark.parametrize("step,expected", [(0, 0), (2, 1), (6, .55), (10, .1)])
def test_cosine_floor(step, expected):
    assert lr._get_cosine_schedule_with_warmup_lr_lambda(
        step, num_warmup_steps=2, num_training_steps=10,
        num_cycles=.5, min_lr_rate=.1) == pytest.approx(expected)


def test_zero_warmup():
    assert lr._get_linear_schedule_with_warmup_lr_lambda(
        0, num_warmup_steps=0, num_training_steps=10) == 1

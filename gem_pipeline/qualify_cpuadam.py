"""Explicit trusted CPU fixtures for the private CPUAdam state repair, not training."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import patch

from private_5b_profile import DEEPSPEED_VERSION


def qualify(*, unpatched_control: bool = False) -> dict:
    """Compare resume bit-for-bit; emit trajectory hashes for the upstream control."""
    deepspeed = importlib.import_module("deepspeed")
    get_accelerator = importlib.import_module("deepspeed.accelerator").get_accelerator
    DeepSpeedCPUAdam = importlib.import_module("deepspeed.ops.adam").DeepSpeedCPUAdam
    adam_module = importlib.import_module("deepspeed.ops.adam.cpu_adam")
    import torch

    expected = "0.19.6" if unpatched_control else DEEPSPEED_VERSION
    if deepspeed.__version__ != expected:
        raise RuntimeError(f"qualification requires DeepSpeed {expected}")
    if get_accelerator().device_name() != "cpu" or torch.cuda.is_available():
        raise RuntimeError("qualification requires an isolated CPU-only environment")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    def normalize(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous()
            return {"dtype": str(value.dtype), "shape": list(value.shape),
                    "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest()}
        if isinstance(value, dict):
            return {str(key): normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        return value

    def fingerprint(value):
        return hashlib.sha256(json.dumps(normalize(value), sort_keys=True).encode()).hexdigest()

    def create():
        params = [torch.nn.Parameter(torch.linspace(-0.01, 0.01, count)) for count in (4096, 17)]
        optimizer = DeepSpeedCPUAdam([
            {"params": [params[0]], "betas": (0.9, 0.999)},
            {"params": [params[1]], "betas": (0.8, 0.95)}],
            lr=1e-4, eps=1e-8, weight_decay=0.01)
        return params, optimizer

    def step(params, optimizer, index):
        if index in (10, 64):
            optimizer.param_groups[0]["betas"] = (0.85, 0.98) if index == 10 else (0.9, 0.999)
        for group_index, param in enumerate(params):
            param.grad = (None if group_index == 1 and index % 3 == 0 else
                          torch.linspace(-0.1, 0.1, param.numel()) * (1 + index % 5))
        optimizer.step()

    params, optimizer = create()
    trajectory = []
    for index in range(128):
        step(params, optimizer, index)
        state = copy.deepcopy(optimizer.state_dict())
        state.pop("cpu_adam_native_state", None)
        trajectory.append(fingerprint([params, state]))
    result = {"deepspeed_version": deepspeed.__version__, "torch_version": torch.__version__,
        "pid": os.getpid(), "device": "cpu", "parameters": 4113,
        "unpatched_control": unpatched_control, "trajectory": trajectory,
        "native_resume_save_points": [], "malformed_states_rejected": 0,
        "gpu_tested": False, "training_authorized": False}
    if unpatched_control:
        return result

    for completed in (0, 1, 2, 3, 7, 10, 31, 64, 127):
        params, optimizer = create()
        for index in range(completed):
            step(params, optimizer, index)
        checkpoint = io.BytesIO()
        torch.save({"params": [param.detach().clone() for param in params],
                    "optimizer": optimizer.state_dict()}, checkpoint)
        checkpoint.seek(0)
        saved = torch.load(checkpoint, weights_only=True)
        restored, resumed = create()
        with torch.no_grad():
            for param, value in zip(restored, saved["params"]):
                param.copy_(value)
        resumed.load_state_dict(saved["optimizer"])
        for index in range(completed, completed + 2):
            step(params, optimizer, index)
            step(restored, resumed, index)
            if fingerprint([params, optimizer.state_dict()]) != fingerprint([restored, resumed.state_dict()]):
                raise AssertionError(f"native resume differs after save {completed}, update {index}")
        result["native_resume_save_points"].append(completed)

    params, optimizer = create()
    step(params, optimizer, 0)
    good = copy.deepcopy(optimizer.state_dict())
    native = good["cpu_adam_native_state"]
    invalid = [None, {}, {**native, "extra": 0}, {**native, "version": True},
        {**native, "version": 2}, {**native, "step": True}, {**native, "step": -1},
        {**native, "step": 2**(8 * struct.calcsize("P"))}, {**native, "betas": (0.5, 0.5)},
        {**native, "betas": [0.5]}, {**native, "betas": [True, 0.5]},
        {**native, "betas": [1.0, 0.5]}, {**native, "betas": [0.9, 0.5]},
        {**native, "beta_powers": [float("nan"), 0.5]},
        {**native, "beta_powers": [float("inf"), 0.5]},
        {**native, "beta_powers": [-0.5, 0.5]},
        {**native, "step": 0, "beta_powers": [0.5, 0.5]}]
    for bad_native in invalid:
        candidate = copy.deepcopy(good)
        candidate["param_groups"][0]["lr"] = 99.0
        if bad_native is None:
            del candidate["cpu_adam_native_state"]
        else:
            candidate["cpu_adam_native_state"] = bad_native
        try:
            optimizer.load_state_dict(candidate)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed native state accepted")
        if fingerprint(optimizer.state_dict()) != fingerprint(good):
            raise AssertionError("rejected native state changed the optimizer")
        result["malformed_states_rejected"] += 1

    old_extension = SimpleNamespace(destroy_adam=lambda _: None)
    with patch.object(adam_module.CPUAdamBuilder, "load", return_value=old_extension):
        try:
            create()
        except RuntimeError as exc:
            if "native-state ABI" not in str(exc):
                raise
        else:
            raise AssertionError("old native extension accepted")
    result["old_extension_rejected"] = True
    result["native_state_abi"] = optimizer.ds_opt_adam.cpu_adam_native_state_version()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unpatched-control", action="store_true")
    args = parser.parse_args()
    # Reserve the result path before any native work; failure leaves an empty diagnostic file.
    with args.output.open("x") as handle:
        result = qualify(unpatched_control=args.unpatched_control)
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "trajectory"}, indent=2))


if __name__ == "__main__":
    main()

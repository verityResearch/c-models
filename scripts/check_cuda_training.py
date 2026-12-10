#!/usr/bin/env python3
"""Read CUDA readiness; optional tiny synthetic update, never production training."""
import argparse
import json


def inspect_cuda(torch, device_name, *, smoke=False, min_free_gib=1.0):
    device = torch.device(device_name)
    if device.type != "cuda":
        raise ValueError("An explicit CUDA device is required; no CPU fallback")
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and an available CUDA device are required")
    index = device.index if device.index is not None else torch.cuda.current_device()
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError("CUDA device index is unavailable")
    device = torch.device(f"cuda:{index}")
    free, total = torch.cuda.mem_get_info(device)
    result = {
        "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
        "device": str(device), "name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "free_bytes": free, "total_bytes": total,
        "smoke": "not_requested", "production_fit_established": False,
    }
    if smoke:
        if min_free_gib < 1 or not min_free_gib < float("inf"):
            raise ValueError("Smoke reserve must be finite and at least 1 GiB")
        if free < min_free_gib * 1024 ** 3:
            raise RuntimeError("Insufficient free VRAM for the requested smoke reserve")
        with torch.random.fork_rng(devices=[index]):
            torch.manual_seed(0)
            model = torch.nn.Linear(8, 8).to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            before = model.weight.detach().clone()
            inputs = torch.ones((2, 8), device=device)
            loss = model(inputs).square().mean()
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite CUDA smoke loss")
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            if torch.equal(before, model.weight.detach()):
                raise RuntimeError("CUDA optimizer smoke did not change weights")
            result.update(smoke="passed", loss=float(loss.detach().cpu()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=1.0)
    args = parser.parse_args()
    try:
        import torch
        result = inspect_cuda(torch, args.device, smoke=args.smoke,
                              min_free_gib=args.min_free_gib)
    except (ImportError, ValueError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1
    print(json.dumps({"status": "passed", **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

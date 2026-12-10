#!/usr/bin/env python3
"""Build and run the closed CPU-only English-judge GGUF converter image."""

from __future__ import annotations

import argparse
import errno
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import selectors
import signal
import stat
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence


RUNTIME_SCHEMA = "english-judge-gguf-conversion-runtime-v1"
EVIDENCE_SCHEMA = "english-judge-gguf-conversion-worker-evidence-v1"
EXPECTED_PYTHON_VERSION = "3.12.8"
MAX_ID = 2_147_483_647
INSTALL_ROOT = Path("/opt/cmodels")
INPUT_ROOT = Path("/input")
OUTPUT_ROOT = Path("/output")
CONVERTER_ROOT = INSTALL_ROOT / "llama.cpp"
RUNTIME_MANIFEST = INSTALL_ROOT / "runtime-manifest.json"
PACKAGE_INVENTORY = INSTALL_ROOT / "package-inventory.json"
SHARED_LIBRARY_INVENTORY = INSTALL_ROOT / "shared-library-inventory.json"
LLAMA_CPP_INVENTORY = INSTALL_ROOT / "llama-cpp-inventory.json"
REQUIREMENTS_LOCK = INSTALL_ROOT / "requirements-cpu.lock"
WORKER_PATH = INSTALL_ROOT / "conversion_worker.py"
MAX_LOG_LIMIT = 16 * 1024 * 1024
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
GIT_SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
CGROUP_NAMESPACE_RE = re.compile(r"cgroup:\[([1-9][0-9]*)\]\Z")
CAPABILITY_STATUS_FIELDS = {
    "inheritable": "CapInh",
    "permitted": "CapPrm",
    "effective": "CapEff",
    "bounding": "CapBnd",
    "ambient": "CapAmb",
}
CPU_THREAD_ENVIRONMENT = {
    "BLIS_NUM_THREADS": "1",
    "GOTO_NUM_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "VECLIB_MAXIMUM_THREADS": "1",
}
EXPECTED_PROCESS_ENVIRONMENT = {
    **CPU_THREAD_ENVIRONMENT,
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "HOME": "/nonexistent",
    "HOSTNAME": "cmodels-judge-convert",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONNOUSERSITE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
EXPECTED_DEVICE_NODES = (
    {"path": "/dev/full", "type": "character", "major": 1, "minor": 7},
    {"path": "/dev/null", "type": "character", "major": 1, "minor": 3},
    {"path": "/dev/pts/ptmx", "type": "character", "major": 5, "minor": 2},
    {"path": "/dev/random", "type": "character", "major": 1, "minor": 8},
    {"path": "/dev/tty", "type": "character", "major": 5, "minor": 0},
    {"path": "/dev/urandom", "type": "character", "major": 1, "minor": 9},
    {"path": "/dev/zero", "type": "character", "major": 1, "minor": 5},
)
ALLOWED_WRITABLE_PSEUDO_MOUNTS = {
    "/dev": "tmpfs",
    "/dev/mqueue": "mqueue",
    "/dev/pts": "devpts",
    "/proc": "proc",
    "/proc/interrupts": "tmpfs",
    "/proc/kcore": "tmpfs",
    "/proc/keys": "tmpfs",
    "/proc/latency_stats": "tmpfs",
    "/proc/timer_list": "tmpfs",
    "/proc/timer_stats": "tmpfs",
}
SHARED_LIBRARY_ROOTS = (
    Path("/usr/local/lib"),
    Path("/usr/lib"),
    Path("/opt"),
)
ELF_SCAN_ROOTS = (
    Path("/usr/local"),
    Path("/usr/lib"),
    Path("/opt"),
)
GPU_LIBRARY_NAME_TOKENS = (
    "libcuda",
    "libcudart",
    "libcublas",
    "libcufft",
    "libcurand",
    "libcusolver",
    "libcusparse",
    "libcudnn",
    "libnccl",
    "libnvidia",
    "libnvrtc",
    "libnvjitlink",
    "libcupti",
    "libnvtoolsext",
    "libnvoptix",
    "libcufile",
    "libnvinfer",
    "libnvonnxparser",
    "libtensorrt",
    "libtriton",
)
GPU_ELF_TOKENS = tuple(token.encode("ascii") for token in (
    "libcuda.so",
    "libcudart.so",
    "libcublas.so",
    "libcufft.so",
    "libcurand.so",
    "libcusolver.so",
    "libcusparse.so",
    "libcudnn.so",
    "libnccl.so",
    "libnvidia-",
    "libnvrtc.so",
    "libnvJitLink.so",
    "libcupti.so",
    "libnvToolsExt.so",
    "libnvoptix.so",
    "libcufile.so",
    "libnvinfer.so",
    "libnvonnxparser.so",
    "libtensorrt.so",
    "libtriton.so",
))
GPU_PACKAGE_TOKENS = (
    "nvidia",
    "cuda",
    "cudnn",
    "nccl",
    "cupy",
    "nvrtc",
    "nvjitlink",
    "cupti",
    "nvtoolsext",
    "nvtx",
    "nvoptix",
    "cufile",
    "tensorrt",
    "triton",
)
FALSE_FIELDS = (
    "protected_fixture_consumed",
    "scored_failure_rows_consumed",
    "failed_row_body_consumed",
    "emitted_failure_identifier_consumed",
    "training_run_authority",
    "historical_execution_authority",
    "conversion_provenance_reviewed",
    "independent_review_completed",
    "calibration_digest_eligible",
    "calibration_authority",
    "deployment_authority",
    "judge_authority",
    "model_authority",
    "lineage_authority",
    "certificate_authority",
    "capability_authority",
    "benchmark_authority",
    "promotion_authority",
    "service_authority",
    "mapping_authority",
)


def canonical_bytes(value: Any, *, pretty: bool = False) -> bytes:
    """Return deterministic strict-JSON bytes."""
    options: dict[str, Any] = {
        "sort_keys": True,
        "ensure_ascii": False,
        "allow_nan": False,
    }
    if pretty:
        options["indent"] = 2
        return (json.dumps(value, **options) + "\n").encode("utf-8")
    options["separators"] = (",", ":")
    return json.dumps(value, **options).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _sha256_text(value: str, label: str) -> str:
    if SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _git_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or GIT_SHA_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase 40-character Git SHA")
    return value


def _identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _read_descriptor(descriptor: int, byte_length: int) -> bytes:
    chunks: list[bytes] = []
    offset = 0
    while offset < byte_length:
        chunk = os.pread(
            descriptor, min(8 * 1024 * 1024, byte_length - offset), offset)
        if not chunk:
            raise ValueError("file ended while being read")
        chunks.append(chunk)
        offset += len(chunk)
    return b"".join(chunks)


def _hash_descriptor(descriptor: int, byte_length: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while offset < byte_length:
        chunk = os.pread(
            descriptor, min(8 * 1024 * 1024, byte_length - offset), offset)
        if not chunk:
            raise ValueError("file ended while being hashed")
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


def _read_held_regular(path: Path, label: str) \
        -> tuple[bytes, dict[str, Any]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        identity = _identity(before)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError(f"{label} must be a direct singly linked file")
        path_before = os.lstat(path)
        if _identity(path_before) != identity:
            raise ValueError(f"{label} path does not name the held file")
        payload = _read_descriptor(descriptor, before.st_size)
        after = os.fstat(descriptor)
        path_after = os.lstat(path)
        if _identity(after) != identity or _identity(path_after) != identity:
            raise ValueError(f"{label} changed while held")
        return payload, {
            "path": str(path),
            "byte_length": before.st_size,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    finally:
        os.close(descriptor)


def _regular_binding(path: Path, label: str) -> dict[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        held = os.fstat(descriptor)
        identity = _identity(held)
        if not stat.S_ISREG(held.st_mode) or held.st_nlink != 1 \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} must be a direct singly linked file")
        digest = _hash_descriptor(descriptor, held.st_size)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} changed while held")
        return {
            "path": str(path),
            "byte_length": held.st_size,
            "sha256": digest,
        }
    finally:
        os.close(descriptor)


def _seal_regular_binding(path: Path, label: str) -> dict[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        held = os.fstat(descriptor)
        identity = _identity(held)
        if not stat.S_ISREG(held.st_mode) or held.st_nlink != 1 \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} must be a direct singly linked file")
        os.fchmod(descriptor, 0o444)
        os.fsync(descriptor)
        sealed = os.fstat(descriptor)
        path_after = os.lstat(path)
        if (sealed.st_dev, sealed.st_ino, sealed.st_nlink, sealed.st_size,
                sealed.st_mtime_ns) != (
                held.st_dev, held.st_ino, held.st_nlink, held.st_size,
                held.st_mtime_ns) \
                or _identity(path_after) != _identity(sealed) \
                or stat.S_IMODE(sealed.st_mode) != 0o444:
            raise ValueError(f"{label} changed while being sealed")
        digest = _hash_descriptor(descriptor, sealed.st_size)
        if _identity(os.fstat(descriptor)) != _identity(sealed) \
                or _identity(os.lstat(path)) != _identity(sealed):
            raise ValueError(f"{label} changed while being rebound")
        return {
            "path": str(path),
            "byte_length": sealed.st_size,
            "sha256": digest,
        }
    finally:
        os.close(descriptor)


def _json_binding(path: Path, label: str) \
        -> tuple[dict[str, Any], dict[str, Any]]:
    payload, binding = _read_held_regular(path, label)
    value = json.loads(payload)
    if not isinstance(value, dict) or payload != canonical_bytes(value, pretty=True):
        raise ValueError(f"{label} must be canonical pretty JSON")
    return value, binding


def _walk_descriptor_tree(
    root: Path,
    visit: Callable[[int, str, str, os.stat_result], None],
) -> None:
    """Walk a direct tree without following or reopening path components."""
    root_path = os.lstat(root)
    descriptor = os.open(
        root, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0))
    try:
        root_held = os.fstat(descriptor)
        root_identity = _identity(root_held)
        if not stat.S_ISDIR(root_held.st_mode) \
                or _identity(root_path) != root_identity:
            raise ValueError(f"tree root must be a direct directory: {root}")

        def walk(directory: int, prefix: str) -> None:
            directory_identity = _identity(os.fstat(directory))
            for name in sorted(os.listdir(directory)):
                if name in {".", ".."} or "/" in name or "\x00" in name:
                    raise ValueError("tree contains an invalid name")
                relative = f"{prefix}/{name}" if prefix else name
                observed = os.stat(
                    name, dir_fd=directory, follow_symlinks=False)
                visit(directory, name, relative, observed)
                if stat.S_ISDIR(observed.st_mode):
                    child = os.open(
                        name,
                        os.O_RDONLY | os.O_DIRECTORY
                        | getattr(os, "O_NOFOLLOW", 0),
                        dir_fd=directory,
                    )
                    try:
                        if _identity(os.fstat(child)) != _identity(observed):
                            raise ValueError("tree directory changed identity")
                        walk(child, relative)
                    finally:
                        os.close(child)
            if _identity(os.fstat(directory)) != directory_identity:
                raise ValueError("tree directory changed while held")

        walk(descriptor, "")
        if _identity(os.fstat(descriptor)) != root_identity \
                or _identity(os.lstat(root)) != root_identity:
            raise ValueError("tree root changed while held")
    finally:
        os.close(descriptor)


def _held_regular_at(
    directory: int,
    name: str,
    observed: os.stat_result,
    *,
    require_single_link: bool,
) -> tuple[int, os.stat_result]:
    descriptor = os.open(
        name,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=directory,
    )
    held = os.fstat(descriptor)
    if not stat.S_ISREG(held.st_mode) \
            or require_single_link and held.st_nlink != 1 \
            or _identity(held) != _identity(observed):
        os.close(descriptor)
        raise ValueError("tree file changed identity")
    return descriptor, held


def _descriptor_tree_inventory(root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    def visit(
        directory: int,
        name: str,
        relative: str,
        observed: os.stat_result,
    ) -> None:
        if stat.S_ISDIR(observed.st_mode):
            entries.append({"path": relative, "type": "directory"})
            return
        if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1:
            raise ValueError(
                f"inventory tree contains unsupported object: {relative}")
        descriptor, held = _held_regular_at(
            directory, name, observed, require_single_link=True)
        try:
            digest = _hash_descriptor(descriptor, held.st_size)
            path_after = os.stat(
                name, dir_fd=directory, follow_symlinks=False)
            if _identity(os.fstat(descriptor)) != _identity(held) \
                    or _identity(path_after) != _identity(held):
                raise ValueError("inventory file changed while held")
            entries.append({
                "path": relative,
                "type": "file",
                "byte_length": held.st_size,
                "sha256": digest,
            })
        finally:
            os.close(descriptor)

    _walk_descriptor_tree(root, visit)
    return entries


def _tree_inventory(root: Path) -> list[dict[str, Any]]:
    return _descriptor_tree_inventory(root)


def _canonical_write(path: Path, value: Any, *, seal: bool = True) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    created = os.fstat(descriptor)
    try:
        handle = os.fdopen(descriptor, "wb")
        descriptor = -1
        with handle:
            handle.write(canonical_bytes(value, pretty=True))
            handle.flush()
            if seal:
                os.fchmod(handle.fileno(), 0o444)
            os.fsync(handle.fileno())
            observed = os.lstat(path)
            if (observed.st_dev, observed.st_ino) != (
                    created.st_dev, created.st_ino) \
                    or not stat.S_ISREG(observed.st_mode) \
                    or observed.st_nlink != 1 \
                    or seal and stat.S_IMODE(observed.st_mode) != 0o444:
                raise ValueError("canonical output changed identity or posture")
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            observed = os.lstat(path)
        except FileNotFoundError:
            pass
        else:
            if (observed.st_dev, observed.st_ino) == (
                    created.st_dev, created.st_ino):
                path.unlink()
        raise




def _package_rows() -> list[dict[str, str]]:
    rows = [
        {
            "name": distribution.metadata["Name"],
            "version": distribution.version,
        }
        for distribution in importlib.metadata.distributions()
    ]
    if any(not row["name"] or not row["version"] for row in rows):
        raise ValueError("installed package metadata is incomplete")
    return sorted(rows, key=lambda row: (row["name"].casefold(), row["version"]))


def _shared_library_rows(roots: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root in roots:
        if not root.exists():
            continue

        def visit(
            directory: int,
            name: str,
            relative: str,
            observed: os.stat_result,
        ) -> None:
            if ".so" not in name:
                return
            path_text = str(root / relative)
            if stat.S_ISLNK(observed.st_mode):
                target = os.readlink(name, dir_fd=directory)
                after = os.stat(
                    name, dir_fd=directory, follow_symlinks=False)
                if _identity(after) != _identity(observed) \
                        or target != os.readlink(name, dir_fd=directory):
                    raise ValueError("shared-library symlink changed while held")
                rows.append({
                    "path": path_text,
                    "type": "symlink",
                    "target": target,
                })
            elif stat.S_ISREG(observed.st_mode):
                descriptor, held = _held_regular_at(
                    directory, name, observed, require_single_link=False)
                try:
                    digest = _hash_descriptor(descriptor, held.st_size)
                    after = os.stat(
                        name, dir_fd=directory, follow_symlinks=False)
                    if _identity(os.fstat(descriptor)) != _identity(held) \
                            or _identity(after) != _identity(held):
                        raise ValueError(
                            "shared-library file changed while held")
                    rows.append({
                        "path": path_text,
                        "type": "file",
                        "byte_length": held.st_size,
                        "sha256": digest,
                    })
                finally:
                    os.close(descriptor)

        _walk_descriptor_tree(root, visit)
    return sorted(rows, key=lambda row: row["path"])


def _gpu_elf_findings(roots: Sequence[Path]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    longest_token = max(map(len, GPU_ELF_TOKENS))
    for root in roots:
        if not root.exists():
            continue

        def visit(
            directory: int,
            name: str,
            relative: str,
            observed: os.stat_result,
        ) -> None:
            if not stat.S_ISREG(observed.st_mode):
                return
            descriptor, held = _held_regular_at(
                directory, name, observed, require_single_link=False)
            try:
                if os.pread(descriptor, 4, 0) != b"\x7fELF":
                    return
                matched: set[str] = set()
                offset = 0
                overlap = b""
                while offset < held.st_size:
                    chunk = os.pread(
                        descriptor,
                        min(1024 * 1024, held.st_size - offset),
                        offset,
                    )
                    if not chunk:
                        raise ValueError("ELF file ended while being scanned")
                    window = overlap + chunk
                    matched.update(
                        token.decode("ascii") for token in GPU_ELF_TOKENS
                        if token in window
                    )
                    overlap = window[-(longest_token - 1):]
                    offset += len(chunk)
                after = os.stat(
                    name, dir_fd=directory, follow_symlinks=False)
                if _identity(os.fstat(descriptor)) != _identity(held) \
                        or _identity(after) != _identity(held):
                    raise ValueError("ELF file changed while held")
                if matched:
                    findings.append({
                        "path": str(root / relative),
                        "tokens": sorted(matched),
                    })
            finally:
                os.close(descriptor)

        _walk_descriptor_tree(root, visit)
    return sorted(findings, key=lambda row: row["path"])


def _torch_cpu_state() -> dict[str, Any]:
    import torch

    cuda_built = bool(
        getattr(getattr(torch, "backends", object()), "cuda", None)
        and torch.backends.cuda.is_built()
    )
    package_names = [row["name"].casefold().replace("_", "-")
                     for row in _package_rows()]
    rejected_packages = sorted(name for name in package_names if any(
        token in name for token in GPU_PACKAGE_TOKENS
    ))
    state = {
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_built": cuda_built,
        "rejected_packages": rejected_packages,
    }
    if (
        not state["torch_version"]
        or state["torch_cuda_version"] is not None
        or state["torch_cuda_available"]
        or state["torch_cuda_built"]
        or rejected_packages
    ):
        raise ValueError("installed torch/dependency closure is not CPU-only")
    return state


def _runtime_inventory_values() -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]
]:
    packages = {
        "schema": "python-package-inventory-v1",
        "packages": _package_rows(),
    }
    shared_rows = _shared_library_rows(SHARED_LIBRARY_ROOTS)
    rejected_libraries = sorted({
        row["path"] for row in shared_rows
        if any(
            token in (
                row["path"] + str(row.get("target", ""))
            ).casefold()
            for token in GPU_LIBRARY_NAME_TOKENS
        )
    })
    rejected_elf_references = _gpu_elf_findings(ELF_SCAN_ROOTS)
    if rejected_libraries or rejected_elf_references:
        raise ValueError("runtime closure contains a GPU library or ELF reference")
    libraries = {
        "schema": "shared-library-inventory-v1",
        "libraries": shared_rows,
    }
    llama_inventory = {
        "schema": "llama-cpp-conversion-closure-inventory-v1",
        "root": str(CONVERTER_ROOT),
        "entries": _tree_inventory(CONVERTER_ROOT),
    }
    cpu_state = {
        **_torch_cpu_state(),
        "rejected_libraries": rejected_libraries,
        "rejected_elf_gpu_references": rejected_elf_references,
    }
    return packages, libraries, llama_inventory, cpu_state


def build_runtime_manifest(*, output: Path) -> dict[str, Any]:
    """Generate the embedded inventories and self-digested runtime manifest."""
    if sys.version.split()[0] != EXPECTED_PYTHON_VERSION:
        raise ValueError(f"Python must be exactly {EXPECTED_PYTHON_VERSION}")
    for path in (
        output,
        PACKAGE_INVENTORY,
        SHARED_LIBRARY_INVENTORY,
        LLAMA_CPP_INVENTORY,
    ):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    packages, libraries, llama_inventory, cpu_state = \
        _runtime_inventory_values()
    _canonical_write(PACKAGE_INVENTORY, packages)
    _canonical_write(SHARED_LIBRARY_INVENTORY, libraries)
    _canonical_write(LLAMA_CPP_INVENTORY, llama_inventory)

    python_path = Path(sys.executable).resolve(strict=True)
    body = {
        "schema": RUNTIME_SCHEMA,
        "non_authoritative": True,
        "python": {
            "version": EXPECTED_PYTHON_VERSION,
            "executable": _regular_binding(python_path, "Python executable"),
        },
        "worker": _regular_binding(WORKER_PATH, "conversion worker"),
        "requirements_lock": _regular_binding(
            REQUIREMENTS_LOCK, "CPU requirements lock"),
        "llama_cpp_inventory": _json_binding(
            LLAMA_CPP_INVENTORY, "llama.cpp inventory")[1],
        "package_inventory": _json_binding(
            PACKAGE_INVENTORY, "package inventory")[1],
        "shared_library_inventory": _json_binding(
            SHARED_LIBRARY_INVENTORY, "shared-library inventory")[1],
        "cpu_only": cpu_state,
        **{field: False for field in FALSE_FIELDS},
    }
    manifest = {**body, "manifest_sha256": canonical_sha256(body)}
    _canonical_write(output, manifest)
    return manifest


def _load_runtime_manifest(
    path: Path,
    expected_file_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = _sha256_text(
        expected_file_sha256, "expected runtime manifest file digest")
    payload, binding = _json_binding(path, "runtime manifest")
    if binding["sha256"] != expected:
        raise ValueError("runtime manifest file digest mismatch")
    expected_keys = {
        "schema", "non_authoritative", "python", "worker",
        "requirements_lock", "llama_cpp_inventory", "package_inventory",
        "shared_library_inventory", "cpu_only", *FALSE_FIELDS,
        "manifest_sha256",
    }
    if set(payload) != expected_keys or payload.get("schema") != RUNTIME_SCHEMA:
        raise ValueError("runtime manifest schema mismatch")
    if payload.get("non_authoritative") is not True:
        raise ValueError("runtime manifest must be non-authoritative")
    for field in FALSE_FIELDS:
        if payload.get(field) is not False:
            raise ValueError(f"runtime manifest {field} must be false")
    body = dict(payload)
    manifest_sha256 = body.pop("manifest_sha256", None)
    if manifest_sha256 != canonical_sha256(body):
        raise ValueError("runtime manifest self-digest mismatch")

    expected_bindings: dict[str, Path] = {
        "worker": WORKER_PATH,
        "requirements_lock": REQUIREMENTS_LOCK,
    }
    for field, asset_path in expected_bindings.items():
        if payload.get(field) != _regular_binding(asset_path, field):
            raise ValueError(f"embedded {field} binding mismatch")
    observed_inventories = {
        "package_inventory": _json_binding(
            PACKAGE_INVENTORY, "package inventory"),
        "shared_library_inventory": _json_binding(
            SHARED_LIBRARY_INVENTORY, "shared-library inventory"),
        "llama_cpp_inventory": _json_binding(
            LLAMA_CPP_INVENTORY, "llama.cpp inventory"),
    }
    packages, libraries, llama_inventory, observed_cpu = \
        _runtime_inventory_values()
    expected_inventory_values = {
        "package_inventory": packages,
        "shared_library_inventory": libraries,
        "llama_cpp_inventory": llama_inventory,
    }
    for field, (inventory_value, inventory_binding) in \
            observed_inventories.items():
        if payload.get(field) != inventory_binding:
            raise ValueError(f"embedded {field} binding mismatch")
        if inventory_value != expected_inventory_values[field]:
            raise ValueError(f"embedded {field} content drifted")
    python = payload.get("python")
    python_path = Path(sys.executable).resolve(strict=True)
    if python != {
        "version": EXPECTED_PYTHON_VERSION,
        "executable": _regular_binding(python_path, "Python executable"),
    } or sys.version.split()[0] != EXPECTED_PYTHON_VERSION:
        raise ValueError("embedded Python binding mismatch")

    recorded_cpu = payload.get("cpu_only")
    if recorded_cpu != observed_cpu:
        raise ValueError("runtime manifest CPU-only state drifted")
    return payload, binding


def _read_kernel_text(path: Path, *, max_bytes: int = 1024 * 1024) -> str:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        held = os.fstat(descriptor)
        path_before = os.lstat(path)
        if not stat.S_ISREG(held.st_mode) \
                or (held.st_dev, held.st_ino, held.st_mode) != (
                    path_before.st_dev, path_before.st_ino, path_before.st_mode):
            raise ValueError(f"kernel path is not a held regular file: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, min(64 * 1024, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"kernel file exceeds read cap: {path}")
        after = os.fstat(descriptor)
        path_after = os.lstat(path)
        if (after.st_dev, after.st_ino, after.st_mode) != (
                held.st_dev, held.st_ino, held.st_mode) or (
                path_after.st_dev, path_after.st_ino, path_after.st_mode) != (
                held.st_dev, held.st_ino, held.st_mode):
            raise ValueError(f"kernel file changed identity while held: {path}")
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(descriptor)


def _proc_status() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in _read_kernel_text(Path("/proc/self/status")).splitlines():
        key, separator, value = line.partition(":")
        if separator:
            values[key] = value.strip()
    return values


def _decode_mount_path(value: str) -> str:
    return (value.replace("\\040", " ").replace("\\011", "\t")
            .replace("\\012", "\n").replace("\\134", "\\"))


def _mount_observations() -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in _read_kernel_text(Path("/proc/self/mountinfo")).splitlines():
        before, separator, after = line.partition(" - ")
        if not separator:
            raise ValueError("mountinfo record is malformed")
        left = before.split()
        right = after.split()
        if len(left) < 6 or len(right) < 3:
            raise ValueError("mountinfo record is incomplete")
        mount = _decode_mount_path(left[4])
        if not mount.startswith("/") or mount in seen:
            raise ValueError("mountinfo contains a repeated or relative mount")
        seen.add(mount)
        options = set(left[5].split(","))
        if ("ro" in options) == ("rw" in options):
            raise ValueError("mount has ambiguous read/write posture")
        observations.append({
            "path": mount,
            "filesystem": right[0],
            "read_only": "ro" in options,
        })
    return sorted(observations, key=lambda row: row["path"])


def _mount_read_only(
    path: Path,
    observations: Sequence[Mapping[str, Any]],
) -> bool:
    target = path.resolve(strict=True)
    candidates: list[tuple[int, bool]] = []
    for row in observations:
        mount = Path(str(row["path"]))
        if target == mount or target.is_relative_to(mount):
            candidates.append((len(mount.parts), bool(row["read_only"])))
    if not candidates:
        raise ValueError(f"mount information missing for {target}")
    return max(candidates, key=lambda item: item[0])[1]


def _assert_write_refused(directory: Path, name: str) -> None:
    probe = directory / name
    try:
        descriptor = os.open(
            probe,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
    except OSError as error:
        if error.errno in {errno.EACCES, errno.EROFS, errno.EPERM}:
            return
        raise ValueError(f"write-refusal probe failed unexpectedly: {directory}") from error
    else:
        os.close(descriptor)
        probe.unlink(missing_ok=True)
        raise ValueError(f"write unexpectedly succeeded: {directory}")


def _assert_output_writable(directory: Path) -> None:
    probe = directory / ".cmodels-output-write-probe"
    descriptor = os.open(
        probe,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        os.write(descriptor, b"closed-runtime-write-probe\n")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
        probe.unlink(missing_ok=True)


def _assert_symlink_free(root: Path) -> None:
    def visit(
        _directory: int,
        _name: str,
        relative: str,
        observed: os.stat_result,
    ) -> None:
        if not (stat.S_ISDIR(observed.st_mode)
                or stat.S_ISREG(observed.st_mode)):
            raise ValueError(f"input contains an unsupported object: {relative}")

    _walk_descriptor_tree(root, visit)


def _gpu_device_paths() -> list[str]:
    candidates = [Path("/dev/kfd"), Path("/dev/dri")]
    candidates.extend(sorted(Path("/dev").glob("nvidia*")))
    return sorted(str(path) for path in candidates
                  if path.exists() or path.is_symlink())


def _device_node_records(root: Path = Path("/dev")) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []

    def visit(
        _directory: int,
        _name: str,
        relative: str,
        observed: os.stat_result,
    ) -> None:
        if stat.S_ISCHR(observed.st_mode) or stat.S_ISBLK(observed.st_mode):
            devices.append({
                "path": str(root / relative),
                "type": "character" if stat.S_ISCHR(observed.st_mode)
                else "block",
                "major": os.major(observed.st_rdev),
                "minor": os.minor(observed.st_rdev),
            })

    _walk_descriptor_tree(root, visit)
    return sorted(devices, key=lambda row: row["path"])


def _network_interfaces() -> list[str]:
    return sorted(path.name for path in Path("/sys/class/net").iterdir())


def _namespace_link(path: Path) -> tuple[str, int]:
    before = os.lstat(path)
    if not stat.S_ISLNK(before.st_mode):
        raise ValueError("cgroup namespace handle is not a symlink")
    link = os.readlink(path)
    after = os.lstat(path)
    if _identity(after) != _identity(before) or link != os.readlink(path):
        raise ValueError("cgroup namespace handle changed while read")
    match = CGROUP_NAMESPACE_RE.fullmatch(link)
    if match is None or os.stat(path).st_ino != int(match.group(1)):
        raise ValueError("cgroup namespace link is malformed")
    return link, int(match.group(1))


def runtime_preflight(
    *,
    input_root: Path,
    output_root: Path,
    host_cgroup_namespace_inode: int,
    expected_pids_max: int,
    expected_uid: int,
    expected_gid: int,
) -> dict[str, Any]:
    """Independently observe the required in-container confinement."""
    if isinstance(host_cgroup_namespace_inode, bool) \
            or not isinstance(host_cgroup_namespace_inode, int) \
            or host_cgroup_namespace_inode <= 0:
        raise ValueError("host cgroup namespace inode must be positive")
    if isinstance(expected_pids_max, bool) \
            or not isinstance(expected_pids_max, int) \
            or not 1 <= expected_pids_max <= 4096:
        raise ValueError("expected pids.max must be finite and bounded")
    if isinstance(expected_uid, bool) or not isinstance(expected_uid, int) \
            or not 1 <= expected_uid <= MAX_ID \
            or isinstance(expected_gid, bool) or not isinstance(expected_gid, int) \
            or not 1 <= expected_gid <= MAX_ID:
        raise ValueError("expected uid/gid must be positive bounded non-root IDs")
    if os.getuid() != expected_uid or os.getgid() != expected_gid:
        raise ValueError("conversion worker uid/gid mismatch")
    status = _proc_status()
    capability_sets: dict[str, str] = {}
    for label, field in CAPABILITY_STATUS_FIELDS.items():
        raw = status.get(field, "")
        if re.fullmatch(r"[0-9A-Fa-f]{16}", raw) is None \
                or int(raw, 16) != 0:
            raise ValueError(f"capability set is not empty: {field}")
        capability_sets[label] = raw.casefold()
    seccomp = int(status.get("Seccomp", "-1"))
    no_new_privs = int(status.get("NoNewPrivs", "-1"))
    if seccomp != 2 or no_new_privs != 1:
        raise ValueError("capability/seccomp/no-new-privileges preflight failed")

    environment = dict(os.environ)
    if environment != EXPECTED_PROCESS_ENVIRONMENT:
        raise ValueError("conversion worker environment is not the closed set")

    namespace_link, namespace_inode = _namespace_link(
        Path("/proc/self/ns/cgroup"))
    host_namespace_link = f"cgroup:[{host_cgroup_namespace_inode}]"
    if namespace_inode == host_cgroup_namespace_inode:
        raise ValueError("conversion worker shares the host cgroup namespace")
    cgroup_record = _read_kernel_text(Path("/proc/self/cgroup")).strip()
    if cgroup_record != "0::/":
        raise ValueError("conversion worker cgroup path is not private root")
    cgroup_path = "/"
    pids_text = _read_kernel_text(Path("/sys/fs/cgroup/pids.max")).strip()
    if not pids_text.isascii() or not pids_text.isdecimal():
        raise ValueError("pids.max is absent, unlimited, or malformed")
    pids_max = int(pids_text)
    if pids_max != expected_pids_max:
        raise ValueError("pids.max differs from the governed limit")

    mount_observations = _mount_observations()
    root_read_only = _mount_read_only(Path("/"), mount_observations)
    input_read_only = _mount_read_only(input_root, mount_observations)
    sys_read_only = _mount_read_only(Path("/sys"), mount_observations)
    cgroup_read_only = _mount_read_only(
        Path("/sys/fs/cgroup"), mount_observations)
    output_read_only = _mount_read_only(output_root, mount_observations)
    if not all((root_read_only, input_read_only, sys_read_only,
                cgroup_read_only)) or output_read_only:
        raise ValueError("mount posture preflight failed")
    output_mount = str(output_root.resolve(strict=True))
    writable_pseudo: list[dict[str, str]] = []
    unexpected_writable: list[dict[str, str]] = []
    output_mount_seen = False
    for row in mount_observations:
        if row["read_only"]:
            continue
        record = {
            "path": str(row["path"]),
            "filesystem": str(row["filesystem"]),
        }
        if record["path"] == output_mount:
            output_mount_seen = True
        elif ALLOWED_WRITABLE_PSEUDO_MOUNTS.get(record["path"]) \
                == record["filesystem"]:
            writable_pseudo.append(record)
        else:
            unexpected_writable.append(record)
    if not output_mount_seen or unexpected_writable:
        raise ValueError("writable mount closure preflight failed")
    _assert_write_refused(Path("/"), ".cmodels-root-write-probe")
    _assert_write_refused(input_root, ".cmodels-input-write-probe")
    _assert_output_writable(output_root)
    _assert_symlink_free(input_root)
    interfaces = _network_interfaces()
    if interfaces != ["lo"]:
        raise ValueError("container has a non-loopback network interface")
    gpu_paths = _gpu_device_paths()
    if gpu_paths:
        raise ValueError("container exposes a GPU device")
    observed_devices = _device_node_records()
    expected_devices = [dict(record) for record in EXPECTED_DEVICE_NODES]
    unexpected_devices = [
        record for record in observed_devices if record not in expected_devices]
    missing_devices = [
        record for record in expected_devices if record not in observed_devices]
    if unexpected_devices or missing_devices:
        raise ValueError("container device-node closure drifted")
    cpu = _torch_cpu_state()
    return {
        "uid": os.getuid(),
        "gid": os.getgid(),
        "capability_sets": capability_sets,
        "seccomp": seccomp,
        "no_new_privs": no_new_privs,
        "environment": environment,
        "cgroup": {
            "namespace_inode": namespace_inode,
            "host_namespace_inode": host_cgroup_namespace_inode,
            "namespace_link": namespace_link,
            "host_namespace_link": host_namespace_link,
            "private": True,
            "path": cgroup_path,
            "pids_max": pids_max,
        },
        "mounts": {
            "root_read_only": root_read_only,
            "input_read_only": input_read_only,
            "sys_read_only": sys_read_only,
            "cgroup_read_only": cgroup_read_only,
            "output_writable": not output_read_only,
            "writable_pseudo_mounts": sorted(
                writable_pseudo, key=lambda row: row["path"]),
            "unexpected_writable_mounts": unexpected_writable,
        },
        "devices": {
            "observed": observed_devices,
            "unexpected": unexpected_devices,
            "gpu": gpu_paths,
        },
        "input_symlink_free": True,
        "network_interfaces": interfaces,
        "torch_version": cpu["torch_version"],
        "torch_cuda_version": cpu["torch_cuda_version"],
        "torch_cuda_available": cpu["torch_cuda_available"],
        "torch_cuda_built": cpu["torch_cuda_built"],
    }


def _terminate(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if process.poll() is None:
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("converter leader could not be reaped") from error


def _run_bounded(
    *,
    label: str,
    command: Sequence[str],
    cwd: Path,
    environment: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
    max_log_bytes: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Run one argv command while failing at the first over-cap output byte."""
    if not command or any(not isinstance(item, str) or not item for item in command):
        raise ValueError("converter command must be a nonempty string argv")
    stdout_handle = stdout_path.open("xb")
    stderr_handle = stderr_path.open("xb")
    process: subprocess.Popen[bytes] | None = None
    selector = selectors.DefaultSelector()
    counts = {"stdout": 0, "stderr": 0}
    handles = {"stdout": stdout_handle, "stderr": stderr_handle}
    try:
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
            start_new_session=True,
        )
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("converter pipes were not created")
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        deadline = time.monotonic() + timeout_seconds
        while selector.get_map() or process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate(process)
                raise TimeoutError(f"{label} converter exceeded timeout")
            if not selector.get_map():
                try:
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    _terminate(process)
                    raise TimeoutError(
                        f"{label} converter exceeded timeout") from None
                continue
            events = selector.select(min(remaining, 1.0))
            if not events:
                continue
            for key, _ in events:
                stream = key.data
                chunk = os.read(key.fd, 64 * 1024)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                available = max_log_bytes - counts[stream]
                if available > 0:
                    handles[stream].write(chunk[:available])
                    counts[stream] += min(len(chunk), available)
                if len(chunk) > available:
                    _terminate(process)
                    raise ValueError(
                        f"{label} {stream} exceeded {max_log_bytes} bytes")
        remaining = deadline - time.monotonic()
        if remaining <= 0 and process.poll() is None:
            _terminate(process)
            raise TimeoutError(f"{label} converter exceeded timeout")
        try:
            return_code = process.wait(timeout=max(0.001, remaining))
        except subprocess.TimeoutExpired:
            _terminate(process)
            raise TimeoutError(f"{label} converter exceeded timeout") from None
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o444)
        if return_code != 0:
            raise ValueError(f"{label} converter exited {return_code}")
    except BaseException:
        if process is not None:
            _terminate(process)
        raise
    finally:
        selector.close()
        stdout_handle.close()
        stderr_handle.close()
    return {
        "command": list(command),
        "command_sha256": canonical_sha256(list(command)),
        "exit_code": 0,
        "stdout": _seal_regular_binding(stdout_path, f"{label} stdout"),
        "stderr": _seal_regular_binding(stderr_path, f"{label} stderr"),
    }


def _conversion_environment(output_root: Path) -> dict[str, str]:
    return {
        **CPU_THREAD_ENVIRONMENT,
        "HOME": "/nonexistent",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "TMPDIR": str(output_root / "runtime-tmp"),
        "TORCHINDUCTOR_CACHE_DIR": str(output_root / "runtime-tmp"),
        "TRANSFORMERS_OFFLINE": "1",
    }


def _base_input_directory(input_root: Path, base_revision: str) -> Path:
    revision = _git_sha(base_revision, "base revision")
    base_parent = input_root / "base"
    base_dir = base_parent / revision
    if not base_parent.is_dir() or base_parent.is_symlink() \
            or not base_dir.is_dir() or base_dir.is_symlink() \
            or tuple(base_parent.iterdir()) != (base_dir,):
        raise ValueError("fixed /input/base/<base-revision> directory is required")
    _assert_symlink_free(base_parent)
    return base_dir


def _validate_output_root(output_root: Path) -> None:
    if not output_root.is_dir() or output_root.is_symlink():
        raise ValueError("output root must be a direct directory")
    if any(output_root.iterdir()):
        raise ValueError("output root must start empty")


def run_worker(
    *,
    base_revision: str,
    expected_runtime_manifest_file_sha256: str,
    max_log_bytes: int,
    conversion_timeout_seconds: int,
    host_cgroup_namespace_inode: int,
    expected_pids_max: int,
    expected_uid: int,
    expected_gid: int,
    input_root: Path = INPUT_ROOT,
    output_root: Path = OUTPUT_ROOT,
    converter_root: Path = CONVERTER_ROOT,
    runtime_manifest_path: Path = RUNTIME_MANIFEST,
) -> dict[str, Any]:
    """Preflight confinement, run both exact converters, and seal evidence."""
    revision = _git_sha(base_revision, "base revision")
    if not 1 <= max_log_bytes <= MAX_LOG_LIMIT:
        raise ValueError(f"max log bytes must be between 1 and {MAX_LOG_LIMIT}")
    if not 1 <= conversion_timeout_seconds <= 86_400:
        raise ValueError("conversion timeout must be between 1 and 86400 seconds")
    _validate_output_root(output_root)
    manifest, manifest_binding = _load_runtime_manifest(
        runtime_manifest_path,
        expected_runtime_manifest_file_sha256,
    )
    python_executable = manifest["python"]["executable"]["path"]
    preflight = runtime_preflight(
        input_root=input_root,
        output_root=output_root,
        host_cgroup_namespace_inode=host_cgroup_namespace_inode,
        expected_pids_max=expected_pids_max,
        expected_uid=expected_uid,
        expected_gid=expected_gid,
    )
    base_dir = _base_input_directory(input_root, revision)
    adapter_dir = input_root / "adapter"
    if not adapter_dir.is_dir() or adapter_dir.is_symlink():
        raise ValueError("fixed /input/adapter directory is required")
    _assert_symlink_free(adapter_dir)
    if not converter_root.is_dir() or converter_root.is_symlink():
        raise ValueError("embedded llama.cpp closure is unavailable")

    base_output = output_root / "base-q8_0.gguf"
    adapter_output = output_root / "adapter-bf16.gguf"
    paths = {
        "base_stdout": output_root / "base.stdout.log",
        "base_stderr": output_root / "base.stderr.log",
        "adapter_stdout": output_root / "adapter.stdout.log",
        "adapter_stderr": output_root / "adapter.stderr.log",
    }
    temporary = output_root / "runtime-tmp"
    temporary.mkdir(mode=0o700)
    environment = _conversion_environment(output_root)
    base_command = [
        python_executable,
        str(converter_root / "convert_hf_to_gguf.py"),
        str(base_dir),
        "--outfile",
        str(base_output),
        "--outtype",
        "q8_0",
    ]
    adapter_command = [
        python_executable,
        str(converter_root / "convert_lora_to_gguf.py"),
        str(adapter_dir),
        "--base",
        str(base_dir),
        "--outfile",
        str(adapter_output),
        "--outtype",
        "bf16",
    ]
    base = _run_bounded(
        label="base",
        command=base_command,
        cwd=converter_root,
        environment=environment,
        stdout_path=paths["base_stdout"],
        stderr_path=paths["base_stderr"],
        max_log_bytes=max_log_bytes,
        timeout_seconds=conversion_timeout_seconds,
    )
    adapter = _run_bounded(
        label="adapter",
        command=adapter_command,
        cwd=converter_root,
        environment=environment,
        stdout_path=paths["adapter_stdout"],
        stderr_path=paths["adapter_stderr"],
        max_log_bytes=max_log_bytes,
        timeout_seconds=conversion_timeout_seconds,
    )
    if any(temporary.iterdir()):
        raise ValueError("converter left unexpected temporary output")
    temporary.rmdir()

    expected_names = {
        "base-q8_0.gguf",
        "adapter-bf16.gguf",
        "base.stdout.log",
        "base.stderr.log",
        "adapter.stdout.log",
        "adapter.stderr.log",
    }
    if {path.name for path in output_root.iterdir()} != expected_names:
        raise ValueError("conversion output inventory is not closed")
    final_bindings = {
        "base_generated": _seal_regular_binding(
            base_output, "generated base GGUF"),
        "adapter_generated": _seal_regular_binding(
            adapter_output, "generated adapter GGUF"),
        "base_stdout": _seal_regular_binding(
            paths["base_stdout"], "base stdout"),
        "base_stderr": _seal_regular_binding(
            paths["base_stderr"], "base stderr"),
        "adapter_stdout": _seal_regular_binding(
            paths["adapter_stdout"], "adapter stdout"),
        "adapter_stderr": _seal_regular_binding(
            paths["adapter_stderr"], "adapter stderr"),
    }
    base["generated"] = final_bindings["base_generated"]
    base["stdout"] = final_bindings["base_stdout"]
    base["stderr"] = final_bindings["base_stderr"]
    adapter["generated"] = final_bindings["adapter_generated"]
    adapter["stdout"] = final_bindings["adapter_stdout"]
    adapter["stderr"] = final_bindings["adapter_stderr"]
    body = {
        "schema": EVIDENCE_SCHEMA,
        "mode": "closed_cpu_conversion_runtime",
        "non_authoritative": True,
        "runtime_preflight_passed": True,
        "conversion_outputs_created": True,
        "conversion_runtime_closed_observed": True,
        "runtime_manifest": {
            **manifest_binding,
            "manifest_sha256": manifest["manifest_sha256"],
        },
        "preflight": preflight,
        "limits": {
            "max_log_bytes_per_stream": max_log_bytes,
            "conversion_timeout_seconds_per_command": conversion_timeout_seconds,
        },
        "conversions": {"base": base, "adapter": adapter},
        **{field: False for field in FALSE_FIELDS},
    }
    evidence = {**body, "evidence_sha256": canonical_sha256(body)}
    _canonical_write(output_root / "worker-evidence.json", evidence)
    return evidence


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-manifest")
    build.add_argument("--output", default=str(RUNTIME_MANIFEST))
    run = commands.add_parser("run")
    run.add_argument("--base-revision", required=True)
    run.add_argument("--expected-runtime-manifest-file-sha256", required=True)
    run.add_argument("--max-log-bytes", required=True, type=int)
    run.add_argument("--conversion-timeout-seconds", required=True, type=int)
    run.add_argument("--host-cgroup-namespace-inode", required=True, type=int)
    run.add_argument("--expected-pids-max", required=True, type=int)
    run.add_argument("--expected-uid", required=True, type=int)
    run.add_argument("--expected-gid", required=True, type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "build-manifest":
        build_runtime_manifest(output=Path(args.output))
    else:
        run_worker(
            base_revision=args.base_revision,
            expected_runtime_manifest_file_sha256=(
                args.expected_runtime_manifest_file_sha256),
            max_log_bytes=args.max_log_bytes,
            conversion_timeout_seconds=args.conversion_timeout_seconds,
            host_cgroup_namespace_inode=args.host_cgroup_namespace_inode,
            expected_pids_max=args.expected_pids_max,
            expected_uid=args.expected_uid,
            expected_gid=args.expected_gid,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

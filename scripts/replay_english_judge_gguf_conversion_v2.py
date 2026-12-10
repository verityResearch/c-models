#!/usr/bin/env python3
"""Replay an English-judge GGUF conversion in a closed container runtime.

Schema v2 stages every manifest-bound model byte through held descriptors,
mounts only that sealed tree into an exact local image, inspects the complete
container boundary before start, and accepts only the worker's closed output
and confinement evidence.  Success remains non-authoritative.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import selectors
import shlex
import signal
import stat
import subprocess
import tempfile
import time
from typing import Any, Iterator, Mapping, Sequence


SCRIPTS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_ROOT.parent

import replay_english_judge_gguf_conversion as v1
import validate_english_judge_qlora_training_packet as validator


RUNNING_SOURCE_PATH = Path(__file__).resolve()
V1_SOURCE_PATH = Path(v1.__file__).resolve()
VALIDATOR_SOURCE_PATH = Path(validator.__file__).resolve()
REPORT_SCHEMA = "english-judge-gguf-conversion-replay-v2"
RUNTIME_SCHEMA = "english-judge-gguf-conversion-runtime-v1"
WORKER_EVIDENCE_SCHEMA = "english-judge-gguf-conversion-worker-evidence-v1"
IMAGE_BUILD_REPORT_SCHEMA = "english-judge-gguf-conversion-image-build-v1"
CONVERSION_RUNTIME_SCHEMA = "english-judge-gguf-conversion-runtime-binding-v1"
DEPLOYMENT_SCHEMA = v1.DEPLOYMENT_SCHEMA
ROLES = v1.ROLES
REPORT_FALSE_FIELDS = (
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
IMPLEMENTATION_SOURCES = (
    "scripts/replay_english_judge_gguf_conversion_v2.py",
    "scripts/replay_english_judge_gguf_conversion.py",
    "scripts/validate_english_judge_qlora_training_packet.py",
)
IMAGE_BUILD_SOURCES = (
    "scripts/containers/english_judge_gguf_conversion/Dockerfile",
    "scripts/containers/english_judge_gguf_conversion/conversion_worker.py",
    "scripts/containers/english_judge_gguf_conversion/requirements-cpu.lock",
    "scripts/build_english_judge_gguf_conversion_image.py",
)
IMAGE_BUILD_WORKER_SOURCE = IMAGE_BUILD_SOURCES[1]
IMAGE_BUILD_LOCK_SOURCE = IMAGE_BUILD_SOURCES[2]
LLAMA_CLOSURE_ROOTS = (
    "convert_hf_to_gguf.py",
    "convert_lora_to_gguf.py",
    "conversion",
    "gguf-py/gguf",
    "models/templates",
)
LLAMA_EXCLUDED_PATH_COMPONENTS = (
    ".pytest_cache", "__pycache__", "test", "tests")
RUNTIME_BINDING_FIELDS = (
    "worker",
    "requirements_lock",
    "llama_cpp_inventory",
    "package_inventory",
    "shared_library_inventory",
)
RUNTIME_BINDING_PATHS = {
    "worker": "/opt/cmodels/conversion_worker.py",
    "requirements_lock": "/opt/cmodels/requirements-cpu.lock",
    "llama_cpp_inventory": "/opt/cmodels/llama-cpp-inventory.json",
    "package_inventory": "/opt/cmodels/package-inventory.json",
    "shared_library_inventory": "/opt/cmodels/shared-library-inventory.json",
}
WORKER_PATH = "/opt/cmodels/conversion_worker.py"
RUNTIME_MANIFEST_PATH = "/opt/cmodels/runtime-manifest.json"
CONVERTER_ROOT = "/opt/cmodels/llama.cpp"
CONTAINER_INPUT = "/input"
CONTAINER_OUTPUT = "/output"
CONTAINER_ENTRYPOINT = "/usr/local/bin/python3"
CONTAINER_HOSTNAME = "cmodels-judge-convert"
MAX_OPERATOR_ID = 2_147_483_647
HOST_COMMAND_CAPTURE_LIMIT_BYTES = 1_048_576
HOST_COMMAND_ENVIRONMENT = {
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_PAGER": "cat",
    "GIT_TERMINAL_PROMPT": "0",
    "HOME": "/nonexistent",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/bin:/bin",
}
GIT_GLOBAL_ARGUMENTS = (
    "--no-replace-objects",
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
)
HOST_CGROUP_NAMESPACE_PATH = Path("/proc/self/ns/cgroup")
DEFAULT_DOCKER_SOCKET = "/run/docker.sock"
DEFAULT_RUNC_EXECUTABLE = "/usr/bin/runc"
GOVERNED_DOCKER_EXECUTABLE = Path("/usr/bin/docker")
GOVERNED_RUNC_EXECUTABLE = Path("/usr/bin/runc")
GOVERNED_DOCKER_SOCKET = Path("/run/docker.sock")
GOVERNED_GIT_EXECUTABLE = Path("/usr/bin/git")
DOCKER_RUNTIME = "runc"
OWNER_LABEL = "org.cmodels.english-judge-conversion.owner"
OUTPUT_NAMES = frozenset({
    "base-q8_0.gguf",
    "adapter-bf16.gguf",
    "base.stdout.log",
    "base.stderr.log",
    "adapter.stdout.log",
    "adapter.stderr.log",
    "worker-evidence.json",
})
STAGED_ADAPTER_PATHS = (
    "adapter/README.md",
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
)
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
CONTAINER_ENVIRONMENT = {
    **CPU_THREAD_ENVIRONMENT,
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "HOME": "/nonexistent",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONNOUSERSITE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}\Z")
_CONTAINER_NAME = re.compile(r"cmodels-judge-convert-v2-[0-9a-f]{24}\Z")
_CGROUP_NAMESPACE_LINK = re.compile(r"cgroup:\[([1-9][0-9]*)\]\Z")
_ZERO_CAPABILITY_SET = "0000000000000000"
EXPECTED_DEVICE_NODES = [
    {"path": "/dev/full", "type": "character", "major": 1, "minor": 7},
    {"path": "/dev/null", "type": "character", "major": 1, "minor": 3},
    {"path": "/dev/pts/ptmx", "type": "character", "major": 5, "minor": 2},
    {"path": "/dev/random", "type": "character", "major": 1, "minor": 8},
    {"path": "/dev/tty", "type": "character", "major": 5, "minor": 0},
    {"path": "/dev/urandom", "type": "character", "major": 1, "minor": 9},
    {"path": "/dev/zero", "type": "character", "major": 1, "minor": 5},
]
EXPECTED_WRITABLE_PSEUDO_MOUNTS = [
    {"path": "/dev", "filesystem": "tmpfs"},
    {"path": "/dev/mqueue", "filesystem": "mqueue"},
    {"path": "/dev/pts", "filesystem": "devpts"},
    {"path": "/proc", "filesystem": "proc"},
    {"path": "/proc/interrupts", "filesystem": "tmpfs"},
    {"path": "/proc/kcore", "filesystem": "tmpfs"},
    {"path": "/proc/keys", "filesystem": "tmpfs"},
    {"path": "/proc/latency_stats", "filesystem": "tmpfs"},
    {"path": "/proc/timer_list", "filesystem": "tmpfs"},
]
OPTIONAL_WRITABLE_PSEUDO_MOUNT = {
    "path": "/proc/timer_stats",
    "filesystem": "tmpfs",
}


def canonical_bytes(value: Any, *, pretty: bool = False) -> bytes:
    """Return deterministic strict-JSON bytes."""
    return v1.canonical_bytes(value, pretty=pretty)


def canonical_sha256(value: Any) -> str:
    """Hash deterministic strict JSON."""
    return v1.canonical_sha256(value)


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _positive_int(value: Any, label: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 1 <= value <= maximum:
        raise ValueError(f"{label} must be between 1 and {maximum}")
    return value


def _operator_id(value: Any, label: str) -> int:
    """Require a finite non-root host operator UID or GID."""
    return _positive_int(value, f"host operator {label}", MAX_OPERATOR_ID)


def _require_root_owned_posture(
    path: Path,
    *,
    label: str,
    socket_leaf: bool,
) -> None:
    """Require a root-owned, non-writable parent chain and governed leaf."""
    parents = [path.parent, *path.parent.parents]
    for parent in parents:
        observed = os.lstat(parent)
        if not stat.S_ISDIR(observed.st_mode):
            raise ValueError(f"{label} parent chain contains a non-directory")
        if observed.st_uid != 0:
            raise ValueError(f"{label} parent chain is not root-owned")
        if observed.st_mode & 0o022:
            raise ValueError(f"{label} parent chain is group/other-writable")
    leaf = os.lstat(path)
    expected_type = stat.S_ISSOCK if socket_leaf else stat.S_ISREG
    if not expected_type(leaf.st_mode):
        raise ValueError(f"{label} leaf has the wrong type")
    if leaf.st_uid != 0:
        raise ValueError(f"{label} leaf is not root-owned")
    if (not socket_leaf and leaf.st_mode & 0o022) \
            or (socket_leaf and leaf.st_mode & 0o002):
        raise ValueError(f"{label} leaf is group/other-writable")


def _governed_runtime_path(
    value: str | os.PathLike[str],
    *,
    expected: Path,
    label: str,
    socket_leaf: bool = False,
) -> Path:
    path = v1._absolute_direct_path(value, label)
    if path != expected:
        raise ValueError(f"{label} must be {expected}")
    _require_root_owned_posture(
        path, label=label, socket_leaf=socket_leaf)
    return path


def _require_nonoverlap(
    path: Path,
    roots: Sequence[Path],
    *,
    label: str,
) -> None:
    for root in roots:
        if path == root or path.is_relative_to(root) \
                or root.is_relative_to(path):
            raise ValueError(f"{label} overlaps protected path {root}")


def _cgroup_namespace_binding() -> dict[str, Any]:
    """Bind this runner's current cgroup namespace by link and inode."""
    link = os.readlink(HOST_CGROUP_NAMESPACE_PATH)
    match = _CGROUP_NAMESPACE_LINK.fullmatch(link)
    observed = os.stat(HOST_CGROUP_NAMESPACE_PATH)
    if match is None or int(match.group(1)) != observed.st_ino:
        raise ValueError("host cgroup namespace identity is invalid")
    return {
        "path": str(HOST_CGROUP_NAMESPACE_PATH),
        "link": link,
        "inode": observed.st_ino,
    }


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


@dataclass(frozen=True)
class HeldExecutable:
    descriptor: int
    path: Path
    identity: tuple[int, ...]
    binding: dict[str, Any]

    @property
    def execution_path(self) -> str:
        return f"/proc/self/fd/{self.descriptor}"


@dataclass(frozen=True)
class BoundSocket:
    path: Path
    identity: tuple[int, ...]
    binding: dict[str, Any]

    @property
    def uri(self) -> str:
        return f"unix://{self.path}"


@contextmanager
def _hold_executable(path: Path, *, label: str) -> Iterator[HeldExecutable]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    error: BaseException | None = None
    try:
        observed = os.fstat(descriptor)
        identity = _identity(observed)
        if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 \
                or not observed.st_mode & 0o111 \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} must be a direct executable regular file")
        binding = {
            "path": str(path),
            "device": observed.st_dev,
            "inode": observed.st_ino,
            "byte_length": observed.st_size,
            "sha256": v1._hash_descriptor(descriptor, observed.st_size),
            "mode": f"{stat.S_IMODE(observed.st_mode):04o}",
            "uid": observed.st_uid,
            "gid": observed.st_gid,
        }
        yield HeldExecutable(descriptor, path, identity, binding)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} changed while held")
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            os.close(descriptor)
        except BaseException as close_error:
            if error is not None:
                error.add_note(f"{label} descriptor close also failed: {close_error}")
            else:
                raise


def _bind_socket(path: Path) -> BoundSocket:
    observed = os.lstat(path)
    if not stat.S_ISSOCK(observed.st_mode) or observed.st_nlink != 1:
        raise ValueError("Docker endpoint must be a direct Unix socket")
    return BoundSocket(
        path=path,
        identity=_identity(observed),
        binding={
            "path": str(path),
            "device": observed.st_dev,
            "inode": observed.st_ino,
            "mode": f"{stat.S_IMODE(observed.st_mode):04o}",
            "uid": observed.st_uid,
            "gid": observed.st_gid,
        },
    )


def _require_bound_socket(value: BoundSocket) -> None:
    if _identity(os.lstat(value.path)) != value.identity:
        raise ValueError("Docker Unix socket changed during replay")


def _relative_manifest_path(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value \
            or "\\" in value:
        raise ValueError(f"{label} is not a canonical relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts) \
            or path.as_posix() != value:
        raise ValueError(f"{label} is not a canonical relative POSIX path")
    return value


def _binding(value: Any, label: str, *, expected_path: str | None = None) \
        -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
            "path", "byte_length", "sha256"}:
        raise ValueError(f"{label} binding is invalid")
    path = value.get("path")
    length = value.get("byte_length")
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"{label} path is invalid")
    if expected_path is not None and path != expected_path:
        raise ValueError(f"{label} path drifted")
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError(f"{label} byte length is invalid")
    return {
        "path": path,
        "byte_length": length,
        "sha256": _sha256(value.get("sha256"), f"{label} digest"),
    }


def _file_binding(path: Path, *, label: str, sealed: bool) -> dict[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        observed = os.fstat(descriptor)
        identity = _identity(observed)
        if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} must be a direct singly linked file")
        if sealed and stat.S_IMODE(observed.st_mode) != 0o444:
            raise ValueError(f"{label} must have mode 0444")
        digest = hashlib.sha256()
        offset = 0
        while offset < observed.st_size:
            chunk = os.pread(
                descriptor, min(8 * 1024 * 1024, observed.st_size - offset),
                offset)
            if not chunk:
                raise ValueError(f"{label} ended while being hashed")
            digest.update(chunk)
            offset += len(chunk)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} changed while being hashed")
        return {
            "path": str(path),
            "byte_length": observed.st_size,
            "sha256": digest.hexdigest(),
        }
    finally:
        os.close(descriptor)


def _unlink_created_file(path: Path, created: os.stat_result) -> None:
    try:
        observed = os.lstat(path)
    except FileNotFoundError:
        return
    if (observed.st_dev, observed.st_ino) == (created.st_dev, created.st_ino):
        path.unlink()


def _require_created_file(path: Path, created: os.stat_result, label: str) -> None:
    observed = os.lstat(path)
    if (observed.st_dev, observed.st_ino) != (created.st_dev, created.st_ino) \
            or not stat.S_ISREG(observed.st_mode) \
            or observed.st_nlink != 1 \
            or stat.S_IMODE(observed.st_mode) != 0o444:
        raise ValueError(f"staged {label} changed pathname identity")


def _open_source(path: Path, *, label: str, allow_symlink: bool) \
        -> tuple[int, os.stat_result]:
    entry = os.lstat(path)
    if stat.S_ISLNK(entry.st_mode):
        if not allow_symlink:
            raise ValueError(f"{label} must not be a symlink")
        target = path.resolve(strict=True)
        descriptor = os.open(
            target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    else:
        descriptor = os.open(
            path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    observed = os.fstat(descriptor)
    if not stat.S_ISREG(observed.st_mode):
        os.close(descriptor)
        raise ValueError(f"{label} does not resolve to a regular file")
    return descriptor, observed


def _copy_held_descriptor(
    source_descriptor: int,
    source_status: os.stat_result,
    destination: Path,
    *,
    expected: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    """Copy and authenticate an already-open source object."""
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination_descriptor = os.open(
        destination,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    destination_status = os.fstat(destination_descriptor)
    digest = hashlib.sha256()
    offset = 0
    try:
        while offset < source_status.st_size:
            chunk = os.pread(
                source_descriptor,
                min(8 * 1024 * 1024, source_status.st_size - offset),
                offset,
            )
            if not chunk:
                raise ValueError(f"{label} ended while being staged")
            view = memoryview(chunk)
            while view:
                written = os.write(destination_descriptor, view)
                if written <= 0:
                    raise OSError(f"short write while staging {label}")
                view = view[written:]
            digest.update(chunk)
            offset += len(chunk)
        source_after = os.fstat(source_descriptor)
        if (source_after.st_dev, source_after.st_ino) != (
                source_status.st_dev, source_status.st_ino):
            raise ValueError(f"{label} source descriptor changed identity")
        observed = {
            "path": expected["path"],
            "byte_length": offset,
            "sha256": digest.hexdigest(),
        }
        if observed != dict(expected):
            raise ValueError(f"{label} bytes do not match the manifest")
        os.fchmod(destination_descriptor, 0o444)
        os.fsync(destination_descriptor)
        sealed = os.fstat(destination_descriptor)
        if (sealed.st_dev, sealed.st_ino) != (
                destination_status.st_dev, destination_status.st_ino):
            raise ValueError(f"{label} staged object changed identity")
        _require_created_file(destination, destination_status, label)
        result = _file_binding(
            destination, label=f"staged {label}", sealed=True)
        _require_created_file(destination, destination_status, label)
        if result["byte_length"] != expected["byte_length"] \
                or result["sha256"] != expected["sha256"]:
            raise ValueError(f"staged {label} changed after copy")
        os.close(destination_descriptor)
        destination_descriptor = -1
    except BaseException as error:
        if destination_descriptor >= 0:
            created_at_failure = os.fstat(destination_descriptor)
            try:
                _unlink_created_file(destination, created_at_failure)
            except BaseException as cleanup_error:
                error.add_note(
                    "created staged-file cleanup also failed: "
                    f"{cleanup_error}")
            finally:
                os.close(destination_descriptor)
        raise
    return observed


def _stage_one(
    source: Path,
    destination: Path,
    *,
    expected: Mapping[str, Any],
    label: str,
    allow_symlink: bool,
) -> dict[str, Any]:
    descriptor, observed = _open_source(
        source, label=label, allow_symlink=allow_symlink)
    try:
        return _copy_held_descriptor(
            descriptor,
            observed,
            destination,
            expected=expected,
            label=label,
        )
    finally:
        os.close(descriptor)


def _manifest_file_bindings(
    value: Any,
    *,
    label: str,
) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} inventory must be nonempty")
    result: list[dict[str, Any]] = []
    paths: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping) or set(item) != {
                "path", "byte_length", "sha256"}:
            raise ValueError(f"{label} item {index} is invalid")
        relative = _relative_manifest_path(item.get("path"), f"{label} path")
        if relative in paths:
            raise ValueError(f"{label} repeats path: {relative}")
        paths.add(relative)
        length = item.get("byte_length")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError(f"{label} byte length is invalid")
        result.append({
            "path": relative,
            "byte_length": length,
            "sha256": _sha256(item.get("sha256"), f"{label} digest"),
        })
    if result != sorted(result, key=lambda item: item["path"]):
        raise ValueError(f"{label} inventory must be path-sorted")
    return result


def _adapter_bindings(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError("training artifact binding is missing")
    inventory = _manifest_file_bindings(
        artifacts.get("files"), label="training artifact")
    wanted = set(STAGED_ADAPTER_PATHS)
    selected = [item for item in inventory if item["path"] in wanted]
    if {item["path"] for item in selected} != wanted:
        raise ValueError("training artifact inventory lacks required adapter files")
    config = next(item for item in selected
                  if item["path"] == "adapter/adapter_config.json")
    if config["sha256"] != manifest["artifacts"]["adapter_config_sha256"]:
        raise ValueError("adapter config artifact digest drifted")
    return selected


def _seal_directories(root: Path) -> None:
    directories = [path for path in root.rglob("*") if path.is_dir()]
    for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        if stat.S_ISLNK(os.lstat(path).st_mode):
            raise ValueError(f"staging tree contains a symlink: {path}")
        os.chmod(path, 0o555, follow_symlinks=False)
    os.chmod(root, 0o555, follow_symlinks=False)


def _sealed_inventory(root: Path) -> list[dict[str, Any]]:
    if stat.S_IMODE(os.lstat(root).st_mode) != 0o555:
        raise ValueError("staged input root must have mode 0555")
    result: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        observed = os.lstat(path)
        if stat.S_ISLNK(observed.st_mode):
            raise ValueError(f"staged input contains a symlink: {relative}")
        if stat.S_ISDIR(observed.st_mode):
            if stat.S_IMODE(observed.st_mode) != 0o555:
                raise ValueError(f"staged directory is not sealed: {relative}")
            continue
        if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 \
                or stat.S_IMODE(observed.st_mode) != 0o444:
            raise ValueError(f"staged input is not sealed regular data: {relative}")
        binding = _file_binding(path, label=f"staged input {relative}", sealed=True)
        result.append({
            "path": relative,
            "byte_length": binding["byte_length"],
            "sha256": binding["sha256"],
        })
    return result


def _validate_staged_base(
    input_root: Path,
    expected: Mapping[str, Any],
    *,
    base_revision: str,
) -> dict[str, int]:
    revision = v1._git_sha(base_revision, "base revision")
    base_parent = input_root / "base"
    root = base_parent / revision
    if not base_parent.is_dir() or base_parent.is_symlink() \
            or not root.is_dir() or root.is_symlink() \
            or tuple(base_parent.iterdir()) != (root,):
        raise ValueError("staged base revision directory drifted")
    inventory = _sealed_inventory(input_root)
    prefix = f"base/{revision}/"
    base_inventory = [
        {**item, "path": item["path"].removeprefix(prefix)}
        for item in inventory if item["path"].startswith(prefix)
    ]
    expected_inventory = _manifest_file_bindings(
        expected.get("files"), label="base snapshot")
    if base_inventory != expected_inventory \
            or canonical_sha256(base_inventory) != expected.get("files_sha256"):
        raise ValueError("staged base snapshot inventory drifted")
    if (root / "consolidated.safetensors").exists():
        raise ValueError("staged base contains duplicate consolidated weights")
    shards = sorted(root.glob("model-*.safetensors"))
    if not shards or not (root / "model.safetensors.index.json").is_file():
        raise ValueError("staged base lacks indexed safetensor shards")
    if len(shards) != expected.get("weight_shards") \
            or sum(item["byte_length"] for item in base_inventory) != \
            expected.get("total_bytes"):
        raise ValueError("staged base size or shard count drifted")
    return {"files": len(base_inventory), "weight_shards": len(shards)}


def _stage_inputs(
    *,
    input_root: Path,
    source_base: Path,
    packet_root: Path,
    manifest: Mapping[str, Any],
    base_repository: str,
    base_revision: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    revision = v1._git_sha(base_revision, "base revision")
    base_bindings = _manifest_file_bindings(
        manifest["base_model"].get("files"), label="base snapshot")
    adapter_bindings = _adapter_bindings(manifest)
    base_parent = input_root / "base"
    base_root = base_parent / revision
    adapter_root = input_root / "adapter"
    base_root.mkdir(parents=True, mode=0o700)
    adapter_root.mkdir(mode=0o700)
    for binding in base_bindings:
        relative = Path(*PurePosixPath(binding["path"]).parts)
        _stage_one(
            source_base / relative,
            base_root / relative,
            expected=binding,
            label=f"base snapshot {binding['path']}",
            allow_symlink=True,
        )
    for binding in adapter_bindings:
        relative_text = binding["path"].removeprefix("adapter/")
        relative = Path(*PurePosixPath(relative_text).parts)
        _stage_one(
            packet_root / "adapter" / relative,
            adapter_root / relative,
            expected={**binding, "path": binding["path"]},
            label=f"adapter {relative_text}",
            allow_symlink=False,
        )
    _seal_directories(input_root)
    inventory = _sealed_inventory(input_root)
    expected_inventory = sorted(
        [{**item, "path": f"base/{revision}/{item['path']}"}
         for item in base_bindings]
        + adapter_bindings,
        key=lambda item: item["path"],
    )
    if inventory != expected_inventory:
        raise ValueError("complete staged input inventory drifted")
    base_validation = _validate_staged_base(
        input_root,
        manifest["base_model"],
        base_revision=revision,
    )
    adapter_validation = validator.validate_adapter(
        adapter_root,
        base_repository=base_repository,
        base_revision=base_revision,
        expected_config_sha256=manifest["artifacts"]["adapter_config_sha256"],
        expected_trainable_parameters=manifest["qlora"]["trainable_parameters"],
    )
    return inventory, {
        "base_snapshot": base_validation,
        "adapter": adapter_validation,
    }


def _strict_pretty_json(
    path: Path,
    *,
    label: str,
    immutable: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, binding = v1._read_regular(path, label=label, immutable=immutable)
    value = validator.strict_loads(raw)
    if not isinstance(value, dict) or raw != canonical_bytes(value, pretty=True):
        raise ValueError(f"{label} must be canonical pretty JSON")
    return value, dict(binding)


def _validate_runtime_manifest(
    path: Path,
    *,
    expected_file_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest, binding = _strict_pretty_json(
        path, label="runtime manifest", immutable=True)
    expected_digest = _sha256(
        expected_file_sha256, "expected runtime manifest file digest")
    if binding["sha256"] != expected_digest:
        raise ValueError("runtime manifest file digest mismatch")
    expected_keys = {
        "schema", "non_authoritative", "python", *RUNTIME_BINDING_FIELDS,
        "cpu_only", *REPORT_FALSE_FIELDS, "manifest_sha256",
    }
    if set(manifest) != expected_keys \
            or manifest.get("schema") != RUNTIME_SCHEMA \
            or manifest.get("non_authoritative") is not True:
        raise ValueError("runtime manifest schema or field set drifted")
    v1._false(manifest, REPORT_FALSE_FIELDS, "runtime manifest")
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != canonical_sha256(body):
        raise ValueError("runtime manifest self-digest mismatch")
    python = manifest.get("python")
    if not isinstance(python, Mapping) or set(python) != {
            "version", "executable"} or python.get("version") != "3.12.8":
        raise ValueError("runtime Python identity drifted")
    executable = _binding(python.get("executable"), "runtime Python executable")
    if not executable["path"].startswith("/usr/local/bin/python3"):
        raise ValueError("runtime Python executable path drifted")
    for field in RUNTIME_BINDING_FIELDS:
        _binding(
            manifest.get(field),
            f"runtime {field}",
            expected_path=RUNTIME_BINDING_PATHS[field],
        )
    cpu = manifest.get("cpu_only")
    if not isinstance(cpu, Mapping) or set(cpu) != {
        "torch_version",
        "torch_cuda_version",
        "torch_cuda_available",
        "torch_cuda_built",
        "rejected_packages",
        "rejected_libraries",
        "rejected_elf_gpu_references",
    } or not isinstance(cpu.get("torch_version"), str) \
            or not cpu["torch_version"] \
            or cpu.get("torch_cuda_version") is not None \
            or cpu.get("torch_cuda_available") is not False \
            or cpu.get("torch_cuda_built") is not False \
            or cpu.get("rejected_packages") != [] \
            or cpu.get("rejected_libraries") != [] \
            or cpu.get("rejected_elf_gpu_references") != []:
        raise ValueError("runtime CPU-only closure drifted")
    return manifest, binding


def _git_command(
    git_client: HeldExecutable,
    repo: Path,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    result = _run_host_command(
        [
            git_client.execution_path,
            *GIT_GLOBAL_ARGUMENTS,
            "-C", str(repo),
            *arguments,
        ],
        timeout=30,
        pass_fds=(git_client.descriptor,),
    )
    if _identity(os.fstat(git_client.descriptor)) != git_client.identity:
        raise ValueError("held Git executable changed during execution")
    return result


def _git_output(
    git_client: HeldExecutable,
    repo: Path,
    *arguments: str,
) -> str:
    result = _git_command(git_client, repo, *arguments)
    if result.returncode != 0:
        raise ValueError("implementation Git inspection failed: "
                         + result.stderr.strip())
    return result.stdout.strip()


def _implementation_binding(
    implementation_repo: str | os.PathLike[str],
    *,
    expected_commit: str,
    git_client: HeldExecutable,
) -> dict[str, Any]:
    root = v1._absolute_direct_path(
        implementation_repo, "implementation repository")
    if not root.is_dir():
        raise ValueError("implementation repository must be a directory")
    commit = v1._git_sha(expected_commit, "implementation commit")
    if _git_output(git_client, root, "rev-parse", "HEAD") != commit:
        raise ValueError("implementation checkout is not at the expected commit")
    if _git_output(
            git_client, root, "status", "--porcelain=v1",
            "--untracked-files=all"):
        raise ValueError("implementation worktree must be clean")
    actual_sources = (
        RUNNING_SOURCE_PATH.resolve(strict=False),
        V1_SOURCE_PATH.resolve(strict=False),
        VALIDATOR_SOURCE_PATH.resolve(strict=False),
    )
    expected_sources = tuple(
        (root / relative).resolve(strict=False) for relative in IMPLEMENTATION_SOURCES)
    if actual_sources != expected_sources:
        raise ValueError("running implementation sources are outside the bound tree")
    sources: dict[str, Any] = {}
    for relative in IMPLEMENTATION_SOURCES:
        raw, binding = v1._read_regular(
            root / relative,
            label=f"implementation source {relative}",
            immutable=False,
        )
        committed = _git_command(
            git_client, root, "show", f"{commit}:{relative}")
        try:
            committed_bytes = committed.stdout.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("committed implementation source is invalid") \
                from error
        if committed.returncode != 0 or committed_bytes != raw:
            raise ValueError(f"implementation source {relative} differs from Git")
        sources[relative] = {
            "byte_length": binding["byte_length"],
            "sha256": binding["sha256"],
        }
    return {
        "commit": commit,
        "tree": v1._git_sha(
            _git_output(git_client, root, "rev-parse", "HEAD^{tree}"),
            "implementation tree"),
        "sources": sources,
        "git_executable": dict(git_client.binding),
    }


def _committed_source_binding(
    root: Path,
    *,
    commit: str,
    relative: str,
    git_client: HeldExecutable,
) -> dict[str, Any]:
    blob = v1._git_sha(
        _git_output(
            git_client, root, "rev-parse", f"{commit}:{relative}"),
        f"Git blob for {relative}",
    )
    result = _git_command(
        git_client, root, "show", f"{commit}:{relative}")
    if result.returncode != 0:
        raise ValueError(f"cannot read committed image-build source {relative}")
    payload = result.stdout.encode("utf-8")
    return {
        "git_blob": blob,
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _committed_source_payload(
    root: Path,
    *,
    commit: str,
    relative: str,
    git_client: HeldExecutable,
) -> bytes:
    result = _git_command(
        git_client, root, "show", f"{commit}:{relative}")
    if result.returncode != 0:
        raise ValueError(f"cannot read committed image-build source {relative}")
    return result.stdout.encode("utf-8")


def _requirements_lock_count(payload: bytes) -> int:
    """Count and minimally revalidate exact one-hash requirement records."""
    if b"\x00" in payload or b"\r" in payload or not payload.endswith(b"\n"):
        raise ValueError("committed requirements lock is not canonical text")
    pending = ""
    records: list[str] = []
    for raw in payload.decode("utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        pending = f"{pending} {stripped}".strip()
        if pending.endswith("\\"):
            pending = pending[:-1].rstrip()
            continue
        records.append(pending)
        pending = ""
    if pending or not records:
        raise ValueError("committed requirements lock is incomplete")
    seen: set[tuple[str, str]] = set()
    for record in records:
        tokens = shlex.split(record, comments=False, posix=True)
        pin = re.fullmatch(
            r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s=]+)",
            tokens[0] if len(tokens) == 2 else "",
        )
        digest = re.fullmatch(
            r"--hash=sha256:([0-9a-f]{64})",
            tokens[1] if len(tokens) == 2 else "",
        )
        if pin is None or digest is None:
            raise ValueError("committed requirements lock record drifted")
        name = re.sub(r"[-_.]+", "-", pin.group(1)).lower()
        key = (name, pin.group(2))
        if key in seen:
            raise ValueError("committed requirements lock repeats a pin")
        seen.add(key)
    return len(records)


def _expected_image_build_argv(base_image_id: str) -> list[str]:
    return [
        "docker",
        "--host", f"unix://{GOVERNED_DOCKER_SOCKET}",
        "build",
        "--force-rm",
        "--network=none",
        "--pull=false",
        "--no-cache",
        "--platform=linux/amd64",
        "--build-arg", f"PYTHON_BASE_IMAGE={base_image_id}",
        "--iidfile", "<scratch>/image-id.txt",
        "--file", "<context>/Dockerfile",
        "<context>",
    ]


def _build_report_executable_binding(
    value: Any,
    *,
    expected_path: Path,
    label: str,
) -> dict[str, Any]:
    keys = {
        "path", "device", "inode", "byte_length", "sha256", "mode", "uid",
        "gid",
    }
    if not isinstance(value, Mapping) or set(value) != keys \
            or value.get("path") != str(expected_path) \
            or any(isinstance(value.get(key), bool) or not isinstance(
                value.get(key), int) or value[key] < lower
                for key, lower in (
                    ("device", 0), ("inode", 1), ("byte_length", 1),
                    ("uid", 0), ("gid", 0))) \
            or _SHA256.fullmatch(str(value.get("sha256"))) is None \
            or not isinstance(value.get("mode"), str) \
            or re.fullmatch(r"[0-7]{4}", value["mode"]) is None \
            or int(value["mode"], 8) & 0o022 \
            or not int(value["mode"], 8) & 0o111:
        raise ValueError(f"image-build {label} binding drifted")
    return dict(value)


def _build_report_host_runtime(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
            "git_client", "docker_client", "docker_socket", "docker_server",
            "runc"}:
        raise ValueError("image-build host runtime schema drifted")
    git_client = _build_report_executable_binding(
        value.get("git_client"),
        expected_path=GOVERNED_GIT_EXECUTABLE,
        label="Git client",
    )
    client = _build_report_executable_binding(
        value.get("docker_client"),
        expected_path=GOVERNED_DOCKER_EXECUTABLE,
        label="Docker client",
    )
    runc = value.get("runc")
    if not isinstance(runc, Mapping) or set(runc) != {
            "executable", "version", "commit", "version_output_sha256"}:
        raise ValueError("image-build runc binding drifted")
    runc_executable = _build_report_executable_binding(
        runc.get("executable"),
        expected_path=GOVERNED_RUNC_EXECUTABLE,
        label="runc executable",
    )
    if not isinstance(runc.get("version"), str) \
            or re.fullmatch(r"[^\s]+", runc["version"]) is None \
            or not isinstance(runc.get("commit"), str) \
            or re.fullmatch(r"[^\s]+", runc["commit"]) is None \
            or runc["commit"].casefold() in {"unknown", "none"} \
            or _SHA256.fullmatch(
                str(runc.get("version_output_sha256"))) is None:
        raise ValueError("image-build runc version binding drifted")
    socket = value.get("docker_socket")
    socket_keys = {"path", "device", "inode", "mode", "uid", "gid"}
    if not isinstance(socket, Mapping) or set(socket) != socket_keys \
            or socket.get("path") != str(GOVERNED_DOCKER_SOCKET) \
            or any(isinstance(socket.get(key), bool) or not isinstance(
                socket.get(key), int) or socket[key] < lower
                for key, lower in (
                    ("device", 0), ("inode", 1), ("uid", 0), ("gid", 0))) \
            or not isinstance(socket.get("mode"), str) \
            or re.fullmatch(r"[0-7]{4}", socket["mode"]) is None \
            or int(socket["mode"], 8) & 0o002:
        raise ValueError("image-build Docker socket binding drifted")
    server = value.get("docker_server")
    server_keys = {
        "client_version", "client_api_version", "server_id",
        "server_version", "os", "architecture", "default_runtime",
        "runc_path", "pids_limit", "cgroup_driver", "cgroup_version",
        "runc_commit", "security_options",
    }
    security = server.get("security_options") \
        if isinstance(server, Mapping) else None
    cgroup_driver = server.get("cgroup_driver") \
        if isinstance(server, Mapping) else None
    cgroup_version = server.get("cgroup_version") \
        if isinstance(server, Mapping) else None
    daemon_runc = server.get("runc_commit") \
        if isinstance(server, Mapping) else None
    daemon_runc_expected = daemon_runc.get("expected") \
        if isinstance(daemon_runc, Mapping) else None
    required_security = {
        "name=seccomp,profile=builtin",
        "name=cgroupns",
    }
    if not isinstance(server, Mapping) or set(server) != server_keys \
            or not isinstance(server.get("client_version"), str) \
            or not server["client_version"] \
            or server.get("client_api_version") is not None and (
                not isinstance(server.get("client_api_version"), str)
                or not server["client_api_version"]) \
            or not isinstance(server.get("server_id"), str) \
            or not server["server_id"] \
            or not isinstance(server.get("server_version"), str) \
            or not server["server_version"] \
            or server.get("os") != "linux" \
            or server.get("architecture") != "x86_64" \
            or server.get("default_runtime") != DOCKER_RUNTIME \
            or server.get("runc_path") != "runc" \
            or not isinstance(daemon_runc, Mapping) \
            or set(daemon_runc) != {"id", "expected"} \
            or daemon_runc.get("id") != runc["commit"] \
            or daemon_runc_expected is not None and (
                not isinstance(daemon_runc_expected, str)
                or re.fullmatch(r"[^\s]+", daemon_runc_expected) is None
                or daemon_runc_expected not in {
                    runc["commit"], runc["version"], f"v{runc['version']}"}) \
            or server.get("pids_limit") is not True \
            or cgroup_driver is not None and (
                not isinstance(cgroup_driver, str) or not cgroup_driver) \
            or cgroup_version is not None and (
                isinstance(cgroup_version, bool)
                or not isinstance(cgroup_version, (str, int))
                or isinstance(cgroup_version, str) and not cgroup_version
                or isinstance(cgroup_version, int) and cgroup_version < 1) \
            or not isinstance(security, list) \
            or len(security) > 64 \
            or security != sorted(security) \
            or len(security) != len(set(security)) \
            or not all(isinstance(item, str) and 0 < len(item) <= 1_024
                       for item in security) \
            or not required_security.issubset(set(security)):
        raise ValueError("image-build Docker server binding drifted")
    return {
        "git_client": git_client,
        "docker_client": client,
        "runc": {
            "executable": runc_executable,
            "version": runc["version"],
            "commit": runc["commit"],
            "version_output_sha256": runc["version_output_sha256"],
        },
        "docker_socket": dict(socket),
        "docker_server": dict(server),
    }


def _cross_bind_image_build_host_runtime(
    image_build: Mapping[str, Any],
    live: Mapping[str, Any],
) -> None:
    built = image_build.get("host_runtime")
    if not isinstance(built, Mapping) \
            or built.get("git_client") != live.get("git_client") \
            or built.get("docker_client") != live.get("docker_client") \
            or built.get("runc") != live.get("runc") \
            or built.get("docker_socket") != live.get("docker_socket"):
        raise ValueError("image-build host objects differ from live runtime")
    observed = live.get("docker_server")
    if not isinstance(observed, Mapping):
        raise ValueError("live Docker server evidence is missing")
    expected_server = {
        "client_version": observed.get("client_version"),
        "client_api_version": observed.get("client_api_version"),
        "server_id": observed.get("id"),
        "server_version": observed.get("server_version"),
        "os": observed.get("os"),
        "architecture": observed.get("architecture"),
        "default_runtime": observed.get("default_runtime"),
        "runc_path": observed.get("runc_path"),
        "runc_commit": observed.get("runc_commit"),
        "pids_limit": observed.get("pids_limit"),
        "cgroup_driver": observed.get("cgroup_driver"),
        "cgroup_version": observed.get("cgroup_version"),
        "security_options": observed.get("security_options"),
    }
    if built.get("docker_server") != expected_server:
        raise ValueError("image-build Docker server differs from live runtime")


def _validate_image_build_report(
    path: Path,
    *,
    expected_file_sha256: str,
    runtime_image_id: str,
    runtime_manifest_path: Path,
    runtime_manifest: Mapping[str, Any],
    runtime_manifest_binding: Mapping[str, Any],
    implementation_root: Path,
    implementation: Mapping[str, Any],
    git_client: HeldExecutable,
) -> dict[str, Any]:
    report, binding = _strict_pretty_json(
        path, label="image-build report", immutable=True)
    expected_digest = _sha256(
        expected_file_sha256, "expected image-build report file digest")
    if binding["sha256"] != expected_digest:
        raise ValueError("image-build report file digest mismatch")
    expected_keys = {
        "schema", "mode", "created_at_utc", "non_authoritative",
        "implementation", "converter", "requirements_lock", "wheelhouse",
        "build_context", "base_image", "host_runtime", "build", "image",
        "runtime_manifest", "runtime_manifest_companion",
        "embedded_llama_inventory", *REPORT_FALSE_FIELDS, "report_sha256",
    }
    if set(report) != expected_keys \
            or report.get("schema") != IMAGE_BUILD_REPORT_SCHEMA \
            or report.get("mode") != \
            "protected_free_closed_conversion_image_build" \
            or report.get("non_authoritative") is not True \
            or not isinstance(report.get("created_at_utc"), str) \
            or not report["created_at_utc"]:
        raise ValueError("image-build report schema or identity drifted")
    v1._false(report, REPORT_FALSE_FIELDS, "image-build report")
    body = {key: value for key, value in report.items()
            if key != "report_sha256"}
    if report.get("report_sha256") != canonical_sha256(body):
        raise ValueError("image-build report self-digest mismatch")

    build_implementation = report.get("implementation")
    expected_sources = {
        relative: _committed_source_binding(
            implementation_root,
            commit=str(implementation["commit"]),
            relative=relative,
            git_client=git_client,
        )
        for relative in IMAGE_BUILD_SOURCES
    }
    if not isinstance(build_implementation, Mapping) \
            or set(build_implementation) != {"commit", "tree", "sources"} \
            or build_implementation.get("commit") != implementation["commit"] \
            or build_implementation.get("tree") != implementation["tree"] \
            or build_implementation.get("sources") != expected_sources:
        raise ValueError("image-build implementation lineage drifted")

    converter = report.get("converter")
    closure = converter.get("closure") \
        if isinstance(converter, Mapping) else None
    if not isinstance(converter, Mapping) \
            or set(converter) != {"commit", "tree", "closure"} \
            or not isinstance(closure, Mapping) \
            or set(closure) != {
                "roots", "excluded_path_components", "file_count",
                "byte_length", "inventory_sha256",
            } \
            or closure.get("roots") != list(LLAMA_CLOSURE_ROOTS) \
            or closure.get("excluded_path_components") != \
            list(LLAMA_EXCLUDED_PATH_COMPONENTS):
        raise ValueError("image-build converter lineage drifted")
    converter_commit = v1._git_sha(
        converter.get("commit"), "image-build converter commit")
    converter_tree = v1._git_sha(
        converter.get("tree"), "image-build converter tree")
    closure_file_count = _positive_int(
        closure.get("file_count"), "converter closure file count", 10_000)
    closure_byte_length = _positive_int(
        closure.get("byte_length"), "converter closure byte length",
        1_000_000_000)
    closure_inventory_sha256 = _sha256(
        closure.get("inventory_sha256"), "converter closure inventory digest")

    lock = report.get("requirements_lock")
    expected_lock = expected_sources[IMAGE_BUILD_LOCK_SOURCE]
    if not isinstance(lock, Mapping) or set(lock) != {
            "path", "byte_length", "sha256", "requirement_count"} \
            or lock.get("path") != IMAGE_BUILD_LOCK_SOURCE \
            or lock.get("byte_length") != expected_lock["byte_length"] \
            or lock.get("sha256") != expected_lock["sha256"] \
            or isinstance(lock.get("requirement_count"), bool) \
            or not isinstance(lock.get("requirement_count"), int) \
            or lock["requirement_count"] <= 0:
        raise ValueError("image-build requirements-lock lineage drifted")
    requirement_count = _positive_int(
        lock["requirement_count"], "requirements-lock count", 10_000)
    committed_lock_count = _requirements_lock_count(
        _committed_source_payload(
            implementation_root,
            commit=str(implementation["commit"]),
            relative=IMAGE_BUILD_LOCK_SOURCE,
            git_client=git_client,
        )
    )
    if requirement_count != committed_lock_count:
        raise ValueError("image-build requirements-lock count drifted")
    wheelhouse = report.get("wheelhouse")
    if not isinstance(wheelhouse, Mapping) or set(wheelhouse) != {
            "wheel_count", "byte_length", "inventory_sha256"}:
        raise ValueError("image-build wheelhouse schema drifted")
    wheel_count = _positive_int(
        wheelhouse.get("wheel_count"), "wheelhouse count", 10_000)
    wheel_byte_length = _positive_int(
        wheelhouse.get("byte_length"), "wheelhouse byte length",
        100 * 1024 * 1024 * 1024)
    wheel_inventory_sha256 = _sha256(
        wheelhouse.get("inventory_sha256"), "wheelhouse inventory digest")
    if wheel_count != requirement_count:
        raise ValueError("image-build wheelhouse count differs from lock")

    context = report.get("build_context")
    if not isinstance(context, Mapping) or set(context) != {
            "file_count", "byte_length", "inventory_sha256"}:
        raise ValueError("image-build context schema drifted")
    context_file_count = _positive_int(
        context.get("file_count"), "build-context file count", 100_000)
    context_byte_length = _positive_int(
        context.get("byte_length"), "build-context byte length",
        200 * 1024 * 1024 * 1024)
    context_inventory_sha256 = _sha256(
        context.get("inventory_sha256"), "build-context inventory digest")
    expected_context_file_count = 3 + wheel_count + closure_file_count
    expected_context_byte_length = (
        expected_sources[IMAGE_BUILD_SOURCES[0]]["byte_length"]
        + expected_sources[IMAGE_BUILD_WORKER_SOURCE]["byte_length"]
        + expected_sources[IMAGE_BUILD_LOCK_SOURCE]["byte_length"]
        + wheel_byte_length
        + closure_byte_length
    )
    if context_file_count != expected_context_file_count \
            or context_byte_length != expected_context_byte_length:
        raise ValueError("image-build context totals drifted")

    base_image = report.get("base_image")
    if not isinstance(base_image, Mapping) or set(base_image) != {
            "image_id", "os", "architecture", "inspect_sha256"} \
            or _IMAGE_ID.fullmatch(str(base_image.get("image_id"))) is None \
            or base_image.get("os") != "linux" \
            or base_image.get("architecture") != "amd64" \
            or _SHA256.fullmatch(str(base_image.get("inspect_sha256"))) is None:
        raise ValueError("image-build base-image binding drifted")
    base_image_id = str(base_image["image_id"])
    build_host_runtime = _build_report_host_runtime(
        report.get("host_runtime"))

    worker_source = expected_sources[IMAGE_BUILD_WORKER_SOURCE]
    runtime_worker = _binding(
        runtime_manifest.get("worker"), "runtime worker",
        expected_path=RUNTIME_BINDING_PATHS["worker"])
    runtime_lock = _binding(
        runtime_manifest.get("requirements_lock"), "runtime requirements lock",
        expected_path=RUNTIME_BINDING_PATHS["requirements_lock"])
    if runtime_worker["byte_length"] != worker_source["byte_length"] \
            or runtime_worker["sha256"] != worker_source["sha256"] \
            or runtime_lock["byte_length"] != expected_lock["byte_length"] \
            or runtime_lock["sha256"] != expected_lock["sha256"]:
        raise ValueError("runtime manifest build-source lineage drifted")

    image = report.get("image")
    if not isinstance(image, Mapping) or set(image) != {
            "image_id", "absent_before_build", "os", "architecture",
            "inspect_sha256", "size", "rootfs_layers"} \
            or image.get("image_id") != runtime_image_id \
            or image.get("absent_before_build") is not True \
            or image.get("os") != "linux" \
            or image.get("architecture") != "amd64" \
            or _SHA256.fullmatch(str(image.get("inspect_sha256"))) is None \
            or isinstance(image.get("size"), bool) \
            or not isinstance(image.get("size"), int) \
            or not 1 <= image["size"] <= 2 * 1024 * 1024 * 1024 * 1024 \
            or not isinstance(image.get("rootfs_layers"), list) \
            or not image["rootfs_layers"] \
            or len(image["rootfs_layers"]) > 4_096 \
            or any(_IMAGE_ID.fullmatch(str(item)) is None
                   for item in image["rootfs_layers"]):
        raise ValueError("image-build image binding drifted")

    manifest_record = report.get("runtime_manifest")
    expected_manifest_record = {
        "path": RUNTIME_MANIFEST_PATH,
        "byte_length": runtime_manifest_binding["byte_length"],
        "sha256": runtime_manifest_binding["sha256"],
        "schema": runtime_manifest["schema"],
        "manifest_sha256": runtime_manifest["manifest_sha256"],
    }
    companion = report.get("runtime_manifest_companion")
    expected_companion = {
        "basename": runtime_manifest_path.name,
        "byte_length": runtime_manifest_binding["byte_length"],
        "sha256": runtime_manifest_binding["sha256"],
    }
    if manifest_record != expected_manifest_record \
            or companion != expected_companion:
        raise ValueError("image-build runtime-manifest companion drifted")

    embedded = report.get("embedded_llama_inventory")
    runtime_llama = _binding(
        runtime_manifest.get("llama_cpp_inventory"),
        "runtime llama.cpp inventory",
        expected_path=RUNTIME_BINDING_PATHS["llama_cpp_inventory"],
    )
    if not isinstance(embedded, Mapping) or set(embedded) != {
            "path", "byte_length", "sha256", "file_inventory_sha256"} \
            or embedded.get("path") != \
            RUNTIME_BINDING_PATHS["llama_cpp_inventory"] \
            or embedded.get("byte_length") != runtime_llama["byte_length"] \
            or embedded.get("sha256") != runtime_llama["sha256"] \
            or embedded.get("file_inventory_sha256") != \
            closure_inventory_sha256:
        raise ValueError("image-build llama.cpp inventory lineage drifted")

    build = report.get("build")
    expected_build_keys = {
        "argv", "argv_sha256", "exit_code", "network", "pull", "cache",
        "buildkit", "force_remove_intermediate_containers", "platform",
        "max_log_bytes_per_stream",
        "timeout_seconds", "stdout", "stderr",
    }
    argv = build.get("argv") if isinstance(build, Mapping) else None
    expected_argv = _expected_image_build_argv(base_image_id)
    if not isinstance(build, Mapping) or set(build) != expected_build_keys \
            or argv != expected_argv \
            or build.get("argv_sha256") != canonical_sha256(argv) \
            or isinstance(build.get("exit_code"), bool) \
            or not isinstance(build.get("exit_code"), int) \
            or build["exit_code"] != 0 \
            or build.get("network") != "none" \
            or build.get("pull") is not False \
            or build.get("cache") is not False \
            or build.get("buildkit") is not False \
            or build.get("force_remove_intermediate_containers") is not True \
            or build.get("platform") != "linux/amd64" \
            or isinstance(build.get("max_log_bytes_per_stream"), bool) \
            or not isinstance(build.get("max_log_bytes_per_stream"), int) \
            or not 1 <= build["max_log_bytes_per_stream"] <= \
            256 * 1024 * 1024 \
            or isinstance(build.get("timeout_seconds"), bool) \
            or not isinstance(build.get("timeout_seconds"), int) \
            or not 1 <= build["timeout_seconds"] <= 86_400:
        raise ValueError("image-build execution evidence drifted")
    build_stdout = _binding(
        build.get("stdout"), "image-build stdout",
        expected_path="build.stdout.log")
    build_stderr = _binding(
        build.get("stderr"), "image-build stderr",
        expected_path="build.stderr.log")
    if build_stdout["byte_length"] > build["max_log_bytes_per_stream"] \
            or build_stderr["byte_length"] > \
            build["max_log_bytes_per_stream"]:
        raise ValueError("image-build log binding exceeds its cap")

    return {
        "path": binding["path"],
        "byte_length": binding["byte_length"],
        "sha256": binding["sha256"],
        "report_sha256": report["report_sha256"],
        "implementation": {
            "commit": implementation["commit"],
            "tree": implementation["tree"],
            "sources": expected_sources,
        },
        "converter": {
            "commit": converter_commit,
            "tree": converter_tree,
            "closure": {
                "file_count": closure_file_count,
                "byte_length": closure_byte_length,
                "inventory_sha256": closure_inventory_sha256,
            },
        },
        "wheelhouse": {
            "wheel_count": wheel_count,
            "byte_length": wheel_byte_length,
            "inventory_sha256": wheel_inventory_sha256,
        },
        "build_context": {
            "file_count": context_file_count,
            "byte_length": context_byte_length,
            "inventory_sha256": context_inventory_sha256,
        },
        "base_image": dict(base_image),
        "host_runtime": build_host_runtime,
        "build": {
            "argv": expected_argv,
            "argv_sha256": canonical_sha256(expected_argv),
            "network": "none",
            "pull": False,
            "cache": False,
            "buildkit": False,
            "force_remove_intermediate_containers": True,
            "platform": "linux/amd64",
        },
        "image": dict(image),
        "runtime_manifest": expected_manifest_record,
        "runtime_manifest_companion": expected_companion,
    }


def _run_host_command(
    command: Sequence[str],
    *,
    timeout: int | None = None,
    pass_fds: Sequence[int] = (),
    max_output_bytes: int = HOST_COMMAND_CAPTURE_LIMIT_BYTES,
) -> subprocess.CompletedProcess[str]:
    """Capture a host command while failing at the first over-cap byte."""
    limit = _positive_int(
        max_output_bytes, "host command capture limit", 64 * 1024 * 1024)
    process = subprocess.Popen(
        list(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=HOST_COMMAND_ENVIRONMENT,
        close_fds=True,
        pass_fds=tuple(pass_fds),
        start_new_session=True,
    )
    if process.stdout is None or process.stderr is None:
        process.kill()
        process.wait()
        raise RuntimeError("host command pipes were not created")
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    deadline = None if timeout is None else time.monotonic() + timeout

    def terminate() -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()

    try:
        while selector.get_map() or process.poll() is None:
            wait = None if deadline is None else max(
                0.0, deadline - time.monotonic())
            if not selector.get_map():
                try:
                    process.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    terminate()
                    raise subprocess.TimeoutExpired(list(command), timeout)
                continue
            events = selector.select(wait)
            if not events:
                if deadline is not None and time.monotonic() >= deadline:
                    terminate()
                    raise subprocess.TimeoutExpired(list(command), timeout)
                continue
            for key, _ in events:
                chunk = os.read(key.fd, 65_536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                stream = str(key.data)
                if len(buffers[stream]) + len(chunk) > limit:
                    terminate()
                    raise ValueError(
                        f"host command {stream} exceeded capture limit")
                buffers[stream].extend(chunk)
        returncode = process.wait()
        try:
            stdout = bytes(buffers["stdout"]).decode("utf-8")
            stderr = bytes(buffers["stderr"]).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("host command emitted non-UTF-8 output") from error
        return subprocess.CompletedProcess(
            list(command), returncode, stdout, stderr)
    except BaseException:
        terminate()
        raise
    finally:
        selector.close()
        process.stdout.close()
        process.stderr.close()


def _docker_command(
    docker_client: HeldExecutable,
    docker_socket: BoundSocket,
    arguments: Sequence[str],
) -> list[str]:
    return [
        docker_client.execution_path,
        "--host",
        docker_socket.uri,
        *arguments,
    ]


def _docker(
    docker_client: HeldExecutable,
    docker_socket: BoundSocket,
    arguments: Sequence[str],
    *,
    label: str,
    timeout: int | None = 300,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    _require_bound_socket(docker_socket)
    result = _run_host_command(
        _docker_command(docker_client, docker_socket, arguments),
        timeout=timeout,
        pass_fds=(docker_client.descriptor,),
    )
    _require_bound_socket(docker_socket)
    if _identity(os.fstat(docker_client.descriptor)) != docker_client.identity:
        raise ValueError("held Docker client changed during execution")
    if not isinstance(result.stdout, str) or not isinstance(result.stderr, str) \
            or len(result.stdout.encode("utf-8")) > \
            HOST_COMMAND_CAPTURE_LIMIT_BYTES \
            or len(result.stderr.encode("utf-8")) > \
            HOST_COMMAND_CAPTURE_LIMIT_BYTES:
        raise ValueError(f"{label} exceeded host capture limit")
    if check and result.returncode != 0:
        raise ValueError(f"{label} failed with exit {result.returncode}")
    return result


def _json_result(result: subprocess.CompletedProcess[str], label: str) -> Any:
    try:
        return validator.strict_loads(result.stdout)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} returned invalid JSON") from error


def _probe_runc(runc: HeldExecutable) -> dict[str, str]:
    result = _run_host_command(
        [runc.execution_path, "--version"],
        timeout=30,
        pass_fds=(runc.descriptor,),
    )
    if result.returncode != 0 or result.stderr \
            or "\x00" in result.stdout or not result.stdout.endswith("\n"):
        raise ValueError("held runc version probe failed")
    if _identity(os.fstat(runc.descriptor)) != runc.identity:
        raise ValueError("held runc executable changed during probe")
    lines = result.stdout.splitlines()
    version_match = re.fullmatch(r"runc version ([^\s]+)", lines[0]) \
        if lines else None
    commits = [
        match.group(1)
        for line in lines[1:]
        if (match := re.fullmatch(r"commit: ([^\s]+)", line)) is not None
    ]
    if version_match is None or len(commits) != 1 \
            or commits[0].casefold() in {"unknown", "none"}:
        raise ValueError("held runc version evidence is incomplete")
    return {
        "version": version_match.group(1),
        "commit": commits[0],
        "version_output_sha256": hashlib.sha256(
            result.stdout.encode("utf-8")).hexdigest(),
    }


def _inspect_docker_server(
    docker_client: HeldExecutable,
    docker_socket: BoundSocket,
    *,
    runc_probe: Mapping[str, str],
) -> dict[str, Any]:
    client_result = _docker(
        docker_client,
        docker_socket,
        ["version", "--format", "{{json .Client}}"],
        label="Docker client inspection",
        timeout=30,
    )
    result = _docker(
        docker_client,
        docker_socket,
        ["info", "--format", "{{json .}}"],
        label="Docker server inspection",
        timeout=30,
    )
    value = _json_result(result, "Docker server inspection")
    client = _json_result(client_result, "Docker client inspection")
    if not isinstance(value, Mapping) or not isinstance(client, Mapping):
        raise ValueError("Docker server inspection is not an object")
    runtimes = value.get("Runtimes")
    runc_runtime = runtimes.get(DOCKER_RUNTIME) \
        if isinstance(runtimes, Mapping) else None
    runc_commit = value.get("RuncCommit")
    runc_id = runc_commit.get("ID") \
        if isinstance(runc_commit, Mapping) else None
    runc_expected = runc_commit.get("Expected") \
        if isinstance(runc_commit, Mapping) else None
    if runc_expected == "":
        runc_expected = None
    security = value.get("SecurityOptions")
    required_security = {
        "name=seccomp,profile=builtin",
        "name=cgroupns",
    }
    if not isinstance(client.get("Version"), str) or not client["Version"] \
            or not isinstance(client.get("ApiVersion"), str) \
            or not client["ApiVersion"] \
            or not isinstance(value.get("ID"), str) or not value["ID"] \
            or not isinstance(value.get("ServerVersion"), str) \
            or not value["ServerVersion"] \
            or value.get("OSType") != "linux" \
            or value.get("Architecture") != "x86_64" \
            or value.get("DefaultRuntime") != DOCKER_RUNTIME \
            or not isinstance(runc_runtime, Mapping) \
            or runc_runtime.get("path") != "runc" \
            or not isinstance(runc_commit, Mapping) \
            or runc_id != runc_probe.get("commit") \
            or runc_expected is not None and (
                not isinstance(runc_expected, str)
                or re.fullmatch(r"[^\s]+", runc_expected) is None
                or runc_expected not in {
                    runc_probe.get("commit"), runc_probe.get("version"),
                    f"v{runc_probe.get('version')}"}) \
            or value.get("PidsLimit") is not True \
            or value.get("CgroupVersion") != "2" \
            or not isinstance(security, list) \
            or len(security) > 64 \
            or not all(isinstance(item, str) and 0 < len(item) <= 1_024
                       for item in security) \
            or not required_security.issubset(set(security)):
        raise ValueError("Docker server/runtime boundary drifted")
    return {
        "client_version": client["Version"],
        "client_api_version": client["ApiVersion"],
        "id": value["ID"],
        "server_version": value["ServerVersion"],
        "os": "linux",
        "architecture": "x86_64",
        "default_runtime": DOCKER_RUNTIME,
        "runc_path": "runc",
        "runc_commit": {"id": runc_id, "expected": runc_expected},
        "pids_limit": True,
        "cgroup_driver": value.get("CgroupDriver"),
        "cgroup_version": value["CgroupVersion"],
        "security_options": sorted(security),
    }


def _validate_image(
    docker_client: HeldExecutable,
    docker_socket: BoundSocket,
    image_id: str,
    *,
    expected: Mapping[str, Any] | None = None,
    label: str = "runtime image",
) -> dict[str, str]:
    if _IMAGE_ID.fullmatch(image_id) is None:
        raise ValueError("runtime image ID must be an exact sha256 ID")
    result = _docker(
        docker_client,
        docker_socket,
        ["image", "inspect", image_id],
        label=f"{label} inspection",
    )
    values = _json_result(result, f"{label} inspection")
    if not isinstance(values, list) or len(values) != 1 \
            or not isinstance(values[0], Mapping):
        raise ValueError(f"{label} inspection returned the wrong cardinality")
    image = values[0]
    if image.get("Id") != image_id \
            or image.get("Os") != "linux" \
            or image.get("Architecture") != "amd64":
        raise ValueError(f"{label} identity or platform drifted")
    inspect_sha256 = canonical_sha256(image)
    if expected is not None:
        if expected.get("image_id") != image_id \
                or expected.get("os") != "linux" \
                or expected.get("architecture") != "amd64" \
                or expected.get("inspect_sha256") != inspect_sha256:
            raise ValueError(f"{label} differs from image-build evidence")
        if "size" in expected and expected.get("size") != image.get("Size"):
            raise ValueError(f"{label} size differs from image-build evidence")
        rootfs = image.get("RootFS")
        layers = rootfs.get("Layers") if isinstance(rootfs, Mapping) else None
        if "rootfs_layers" in expected \
                and expected.get("rootfs_layers") != layers:
            raise ValueError(f"{label} layers differ from image-build evidence")
    return {
        "id": image_id,
        "os": "linux",
        "architecture": "amd64",
        "inspect_sha256": inspect_sha256,
    }


def _environment_from_inspect(value: Any) -> dict[str, str]:
    if not isinstance(value, list):
        raise ValueError("container environment is invalid")
    result: dict[str, str] = {}
    for item in value:
        if not isinstance(item, str) or "=" not in item:
            raise ValueError("container environment entry is invalid")
        key, content = item.split("=", 1)
        if not key or key in result:
            raise ValueError("container environment repeats a key")
        result[key] = content
    return result


def _expected_worker_argv(
    *,
    base_revision: str,
    runtime_manifest_file_sha256: str,
    max_log_bytes: int,
    conversion_timeout_seconds: int,
    host_cgroup_namespace_inode: int,
    pids_limit: int,
    operator_uid: int,
    operator_gid: int,
) -> list[str]:
    revision = v1._git_sha(base_revision, "base revision")
    return [
        WORKER_PATH,
        "run",
        "--base-revision",
        revision,
        "--expected-runtime-manifest-file-sha256",
        runtime_manifest_file_sha256,
        "--max-log-bytes",
        str(max_log_bytes),
        "--conversion-timeout-seconds",
        str(conversion_timeout_seconds),
        "--host-cgroup-namespace-inode",
        str(host_cgroup_namespace_inode),
        "--expected-pids-max",
        str(pids_limit),
        "--expected-uid",
        str(operator_uid),
        "--expected-gid",
        str(operator_gid),
    ]


def _create_arguments(
    *,
    name: str,
    image_id: str,
    input_root: Path,
    output_root: Path,
    pids_limit: int,
    operator_uid: int,
    operator_gid: int,
    worker_argv: Sequence[str],
) -> list[str]:
    result = [
        "create",
        "--name", name,
        "--pull=never",
        "--runtime", DOCKER_RUNTIME,
        "--network", "none",
        "--ipc", "none",
        "--hostname", CONTAINER_HOSTNAME,
        "--workdir", CONVERTER_ROOT,
        "--restart", "no",
        "--read-only",
        "--user", f"{operator_uid}:{operator_gid}",
        "--cgroupns", "private",
        "--pids-limit", str(pids_limit),
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges=true",
        "--label", f"{OWNER_LABEL}={name}",
        "--entrypoint", CONTAINER_ENTRYPOINT,
        "--mount",
        f"type=bind,src={input_root},dst={CONTAINER_INPUT},readonly,"
        "bind-propagation=rprivate",
        "--mount",
        f"type=bind,src={output_root},dst={CONTAINER_OUTPUT},"
        "bind-propagation=rprivate",
    ]
    for key, value in sorted(CONTAINER_ENVIRONMENT.items()):
        result.extend(("--env", f"{key}={value}"))
    result.extend((image_id, *worker_argv))
    return result


def _validate_mounts(value: Any, input_root: Path, output_root: Path) -> None:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("container mount inventory drifted")
    expected = {
        CONTAINER_INPUT: (str(input_root), False),
        CONTAINER_OUTPUT: (str(output_root), True),
    }
    seen: set[str] = set()
    for mount in value:
        if not isinstance(mount, Mapping):
            raise ValueError("container mount is invalid")
        destination = mount.get("Destination")
        if destination not in expected or destination in seen:
            raise ValueError("container mount destination drifted")
        seen.add(destination)
        source, writable = expected[destination]
        if mount.get("Type") != "bind" or mount.get("Source") != source \
                or mount.get("RW") is not writable \
                or mount.get("Propagation") != "rprivate":
            raise ValueError("container mount configuration drifted")
    if seen != set(expected):
        raise ValueError("container mount inventory is incomplete")


def _none_or_empty(value: Any) -> bool:
    return value is None or value == [] or value == {}


def _none_or_false(value: Any) -> bool:
    return value is None or value is False


def _validate_container_inspect(
    value: Any,
    *,
    container_id: str,
    name: str,
    image_id: str,
    input_root: Path,
    output_root: Path,
    pids_limit: int,
    operator_uid: int,
    operator_gid: int,
    worker_argv: Sequence[str],
) -> dict[str, Any]:
    if not isinstance(value, list) or len(value) != 1 \
            or not isinstance(value[0], Mapping):
        raise ValueError("container inspection returned the wrong cardinality")
    inspect = value[0]
    config = inspect.get("Config")
    host = inspect.get("HostConfig")
    state = inspect.get("State")
    if not isinstance(config, Mapping) or not isinstance(host, Mapping) \
            or not isinstance(state, Mapping):
        raise ValueError("container inspection lacks required sections")
    if inspect.get("Id") != container_id or inspect.get("Name") != f"/{name}" \
            or inspect.get("Image") != image_id:
        raise ValueError("container identity drifted")
    if state.get("Running") is not False or state.get("Status") != "created":
        raise ValueError("container was not inspected before start")
    container_user = f"{operator_uid}:{operator_gid}"
    if config.get("Image") != image_id \
            or config.get("User") != container_user \
            or config.get("Entrypoint") != [CONTAINER_ENTRYPOINT] \
            or config.get("Cmd") != list(worker_argv) \
            or config.get("Hostname") != CONTAINER_HOSTNAME \
            or config.get("WorkingDir") != CONVERTER_ROOT \
            or config.get("Tty") is not False \
            or config.get("OpenStdin") is not False \
            or config.get("AttachStdin") is not False \
            or config.get("StdinOnce") is not False \
            or config.get("Labels") != {OWNER_LABEL: name} \
            or not _none_or_empty(config.get("ExposedPorts")) \
            or not _none_or_empty(config.get("Volumes")) \
            or not _none_or_empty(config.get("Healthcheck")):
        raise ValueError("container process configuration drifted")
    if _environment_from_inspect(config.get("Env")) != CONTAINER_ENVIRONMENT:
        raise ValueError("container environment drifted")
    if host.get("Runtime") != DOCKER_RUNTIME \
            or host.get("NetworkMode") != "none" \
            or host.get("IpcMode") != "none" \
            or host.get("ReadonlyRootfs") is not True \
            or host.get("Privileged") is not False \
            or host.get("AutoRemove") is not False \
            or host.get("PublishAllPorts") is not False \
            or host.get("CgroupnsMode") != "private" \
            or host.get("PidsLimit") != pids_limit \
            or host.get("CapDrop") != ["ALL"] \
            or host.get("SecurityOpt") != ["no-new-privileges=true"] \
            or not _none_or_empty(host.get("Devices")) \
            or not _none_or_empty(host.get("DeviceRequests")) \
            or not _none_or_empty(host.get("DeviceCgroupRules")) \
            or not _none_or_empty(host.get("Binds")) \
            or not _none_or_empty(host.get("VolumesFrom")) \
            or not _none_or_empty(host.get("PortBindings")) \
            or not _none_or_empty(host.get("Links")) \
            or not _none_or_empty(host.get("ExtraHosts")) \
            or not _none_or_empty(host.get("CapAdd")) \
            or not _none_or_empty(host.get("GroupAdd")) \
            or not _none_or_empty(host.get("Dns")) \
            or not _none_or_empty(host.get("DnsOptions")) \
            or not _none_or_empty(host.get("DnsSearch")) \
            or not _none_or_empty(host.get("Sysctls")) \
            or not _none_or_empty(host.get("Ulimits")) \
            or not _none_or_false(host.get("OomKillDisable")) \
            or not _none_or_false(host.get("Init")) \
            or host.get("RestartPolicy") != {
                "Name": "no", "MaximumRetryCount": 0} \
            or host.get("UsernsMode", "") != "" \
            or host.get("CgroupParent", "") != "" \
            or host.get("PidMode", "") != "" \
            or host.get("UTSMode", "") != "":
        raise ValueError("container host configuration drifted")
    _validate_mounts(inspect.get("Mounts"), input_root, output_root)
    return {
        "image_id": image_id,
        "runtime": DOCKER_RUNTIME,
        "network": "none",
        "ipc": "none",
        "entrypoint": CONTAINER_ENTRYPOINT,
        "read_only_root": True,
        "input_read_only": True,
        "output_writable": True,
        "user": container_user,
        "cgroup_namespace": "private",
        "pids_limit": pids_limit,
        "cap_drop": ["ALL"],
        "no_new_privileges": True,
        "environment": dict(sorted(CONTAINER_ENVIRONMENT.items())),
        "worker_argv": list(worker_argv),
        "devices": [],
    }


def _exact_container_absence(
    result: subprocess.CompletedProcess[str],
    target: str,
) -> bool:
    if result.returncode != 1 or result.stdout not in ("", "[]\n"):
        return False
    escaped = re.escape(target)
    return re.fullmatch(
        rf"(?:Error: No such object|"
        rf"Error response from daemon: No such (?:container|object)): "
        rf"{escaped}\n?",
        result.stderr,
    ) is not None


def _remove_container(
    docker_client: HeldExecutable,
    docker_socket: BoundSocket,
    *,
    name: str,
    container_id: str | None,
    creation_completion_known: bool,
) -> None:
    ownership_target = container_id if container_id is not None else name
    ownership = _docker(
        docker_client,
        docker_socket,
        ["container", "inspect", ownership_target],
        label="container ownership inspection",
        timeout=30,
        check=False,
    )
    if ownership.returncode != 0:
        if not _exact_container_absence(ownership, ownership_target):
            raise RuntimeError("conversion container absence cannot be proven")
        if container_id is None:
            if creation_completion_known:
                return
            for _ in range(20):
                time.sleep(0.05)
                ownership = _docker(
                    docker_client,
                    docker_socket,
                    ["container", "inspect", name],
                    label="unknown creation reconciliation",
                    timeout=30,
                    check=False,
                )
                if ownership.returncode == 0:
                    break
                if not _exact_container_absence(ownership, name):
                    raise RuntimeError(
                        "unknown container creation cannot be reconciled")
            else:
                raise RuntimeError(
                    "container creation completion is unresolved; "
                    f"quarantine name {name}")
        else:
            name_check = _docker(
                docker_client,
                docker_socket,
                ["container", "inspect", name],
                label="container name reconciliation",
                timeout=30,
                check=False,
            )
            if _exact_container_absence(name_check, name):
                return
            if name_check.returncode == 0:
                raise RuntimeError("conversion container name was replaced")
            raise RuntimeError("conversion container absence cannot be proven")
    values = _json_result(ownership, "container ownership inspection")
    ownership_config = values[0].get("Config") \
        if isinstance(values, list) and len(values) == 1 \
        and isinstance(values[0], Mapping) else None
    ownership_labels = ownership_config.get("Labels") \
        if isinstance(ownership_config, Mapping) else None
    inspected_id = values[0].get("Id") \
        if isinstance(values, list) and len(values) == 1 \
        and isinstance(values[0], Mapping) else None
    if not isinstance(values, list) or len(values) != 1 \
            or not isinstance(values[0], Mapping) \
            or not isinstance(ownership_labels, Mapping) \
            or ownership_labels.get(OWNER_LABEL) != name \
            or values[0].get("Name") != f"/{name}" \
            or _CONTAINER_ID.fullmatch(str(inspected_id)) is None:
        raise RuntimeError("refusing to remove an unowned conversion container")
    if container_id is not None and inspected_id != container_id:
        raise RuntimeError("refusing to remove a replaced conversion container")
    removal_error: BaseException | None = None
    try:
        result = _docker(
            docker_client,
            docker_socket,
            ["rm", "--force", str(inspected_id)],
            label="container removal",
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            removal_error = RuntimeError(
                "owned conversion container removal failed")
    except BaseException as error:
        removal_error = error
    try:
        id_absence = _docker(
            docker_client,
            docker_socket,
            ["container", "inspect", str(inspected_id)],
            label="container ID absence proof",
            timeout=30,
            check=False,
        )
        name_absence = _docker(
            docker_client,
            docker_socket,
            ["container", "inspect", name],
            label="container name absence proof",
            timeout=30,
            check=False,
        )
    except BaseException as error:
        if removal_error is not None:
            error.add_note(f"container removal also failed: {removal_error}")
        raise
    if id_absence.returncode == 0:
        error = RuntimeError("owned conversion container residue remains")
        if removal_error is not None:
            error.add_note(f"container removal also failed: {removal_error}")
        raise error
    if not _exact_container_absence(id_absence, str(inspected_id)):
        error = RuntimeError("container absence could not be proven")
        if removal_error is not None:
            error.add_note(f"container removal also failed: {removal_error}")
        raise error
    if name_absence.returncode == 0:
        error = RuntimeError("conversion container name was replaced")
        if removal_error is not None:
            error.add_note(f"container removal also failed: {removal_error}")
        raise error
    if not _exact_container_absence(name_absence, name):
        error = RuntimeError("container name absence could not be proven")
        if removal_error is not None:
            error.add_note(f"container removal also failed: {removal_error}")
        raise error


def _expected_conversion_commands(
    runtime_manifest: Mapping[str, Any],
    *,
    base_revision: str,
) \
        -> dict[str, list[str]]:
    revision = v1._git_sha(base_revision, "base revision")
    python = runtime_manifest["python"]["executable"]["path"]
    base_directory = f"{CONTAINER_INPUT}/base/{revision}"
    return {
        "base": [
            python,
            f"{CONVERTER_ROOT}/convert_hf_to_gguf.py",
            base_directory,
            "--outfile",
            f"{CONTAINER_OUTPUT}/base-q8_0.gguf",
            "--outtype",
            "q8_0",
        ],
        "adapter": [
            python,
            f"{CONVERTER_ROOT}/convert_lora_to_gguf.py",
            f"{CONTAINER_INPUT}/adapter",
            "--base",
            base_directory,
            "--outfile",
            f"{CONTAINER_OUTPUT}/adapter-bf16.gguf",
            "--outtype",
            "bf16",
        ],
    }


def _validate_evidence_file_binding(
    value: Any,
    *,
    expected_container_path: str,
    host_path: Path,
    label: str,
) -> dict[str, Any]:
    expected = _binding(value, label, expected_path=expected_container_path)
    observed = _file_binding(host_path, label=label, sealed=True)
    if expected["byte_length"] != observed["byte_length"] \
            or expected["sha256"] != observed["sha256"]:
        raise ValueError(f"{label} binding does not match the output file")
    return {
        "path": host_path.name,
        "byte_length": observed["byte_length"],
        "sha256": observed["sha256"],
    }


def _validate_worker_evidence(
    output_root: Path,
    *,
    runtime_manifest: Mapping[str, Any],
    runtime_manifest_binding: Mapping[str, Any],
    max_log_bytes: int,
    conversion_timeout_seconds: int,
    pids_limit: int,
    host_cgroup_namespace: Mapping[str, Any],
    operator_uid: int,
    operator_gid: int,
    base_revision: str,
    expected_base: Mapping[str, Any],
    expected_adapter: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    observed_names = {path.name for path in output_root.iterdir()}
    if observed_names != OUTPUT_NAMES:
        raise ValueError("worker output inventory drifted")
    for name in OUTPUT_NAMES:
        _file_binding(
            output_root / name,
            label=f"worker output {name}",
            sealed=True,
        )
    evidence, evidence_binding = _strict_pretty_json(
        output_root / "worker-evidence.json",
        label="worker evidence",
        immutable=True,
    )
    expected_keys = {
        "schema", "mode", "non_authoritative",
        "runtime_preflight_passed", "conversion_outputs_created",
        "conversion_runtime_closed_observed", "runtime_manifest", "preflight",
        "limits", "conversions", *REPORT_FALSE_FIELDS, "evidence_sha256",
    }
    if set(evidence) != expected_keys \
            or evidence.get("schema") != WORKER_EVIDENCE_SCHEMA \
            or evidence.get("mode") != "closed_cpu_conversion_runtime" \
            or evidence.get("non_authoritative") is not True \
            or evidence.get("runtime_preflight_passed") is not True \
            or evidence.get("conversion_outputs_created") is not True \
            or evidence.get("conversion_runtime_closed_observed") is not True:
        raise ValueError("worker evidence identity drifted")
    v1._false(evidence, REPORT_FALSE_FIELDS, "worker evidence")
    body = {key: value for key, value in evidence.items()
            if key != "evidence_sha256"}
    if evidence.get("evidence_sha256") != canonical_sha256(body):
        raise ValueError("worker evidence self-digest mismatch")
    runtime_manifest_value = evidence.get("runtime_manifest")
    if not isinstance(runtime_manifest_value, Mapping) or \
            set(runtime_manifest_value) != {
                "path", "byte_length", "sha256", "manifest_sha256"}:
        raise ValueError("worker runtime-manifest evidence fields drifted")
    runtime = _binding(
        {key: runtime_manifest_value[key]
         for key in ("path", "byte_length", "sha256")},
        "worker runtime manifest",
        expected_path=RUNTIME_MANIFEST_PATH,
    )
    if runtime["byte_length"] != runtime_manifest_binding["byte_length"] \
            or runtime["sha256"] != runtime_manifest_binding["sha256"] \
            or runtime_manifest_value.get("manifest_sha256") != \
            runtime_manifest["manifest_sha256"]:
        raise ValueError("worker runtime-manifest evidence drifted")
    revision = v1._git_sha(base_revision, "base revision")
    preflight = evidence.get("preflight")
    expected_preflight_keys = {
        "uid", "gid", "capability_sets", "seccomp", "no_new_privs",
        "environment", "cgroup", "mounts", "devices",
        "input_symlink_free", "network_interfaces", "torch_version",
        "torch_cuda_version", "torch_cuda_available", "torch_cuda_built",
    }
    if not isinstance(preflight, Mapping) or set(preflight) != \
            expected_preflight_keys:
        raise ValueError("worker runtime preflight drifted")
    expected_environment = {
        **CONTAINER_ENVIRONMENT,
        "HOSTNAME": CONTAINER_HOSTNAME,
    }
    expected_capabilities = {
        field: _ZERO_CAPABILITY_SET
        for field in ("inheritable", "permitted", "effective", "bounding",
                      "ambient")
    }
    expected_mount_posture = {
        "root_read_only": True,
        "input_read_only": True,
        "sys_read_only": True,
        "cgroup_read_only": True,
        "output_writable": True,
        "unexpected_writable_mounts": [],
    }
    observed_mounts = preflight.get("mounts")
    expected_mount_keys = {
        *expected_mount_posture,
        "writable_pseudo_mounts",
    }
    accepted_pseudo_mounts = (
        EXPECTED_WRITABLE_PSEUDO_MOUNTS,
        sorted(
            [*EXPECTED_WRITABLE_PSEUDO_MOUNTS,
             OPTIONAL_WRITABLE_PSEUDO_MOUNT],
            key=lambda item: item["path"],
        ),
    )
    mount_posture_valid = isinstance(observed_mounts, Mapping) \
        and set(observed_mounts) == expected_mount_keys \
        and all(observed_mounts.get(key) == value
                for key, value in expected_mount_posture.items()) \
        and observed_mounts.get("writable_pseudo_mounts") in \
        accepted_pseudo_mounts
    expected_devices = {
        "observed": EXPECTED_DEVICE_NODES,
        "unexpected": [],
        "gpu": [],
    }
    if any((
        preflight.get("uid") != operator_uid,
        preflight.get("gid") != operator_gid,
        preflight.get("capability_sets") != expected_capabilities,
        preflight.get("seccomp") != 2,
        preflight.get("no_new_privs") != 1,
        preflight.get("environment") != expected_environment,
        not mount_posture_valid,
        preflight.get("devices") != expected_devices,
        preflight.get("input_symlink_free") is not True,
        preflight.get("network_interfaces") != ["lo"],
        preflight.get("torch_version") !=
            runtime_manifest["cpu_only"]["torch_version"],
        preflight.get("torch_cuda_version") is not None,
        preflight.get("torch_cuda_available") is not False,
        preflight.get("torch_cuda_built") is not False,
    )):
        raise ValueError("worker runtime preflight drifted")
    cgroup = preflight.get("cgroup")
    expected_cgroup_keys = {
        "namespace_inode", "namespace_link", "host_namespace_inode",
        "host_namespace_link", "private", "path", "pids_max",
    }
    host_inode = host_cgroup_namespace.get("inode")
    host_link = host_cgroup_namespace.get("link")
    if not isinstance(cgroup, Mapping) or set(cgroup) != expected_cgroup_keys \
            or isinstance(cgroup.get("namespace_inode"), bool) \
            or not isinstance(cgroup.get("namespace_inode"), int) \
            or cgroup["namespace_inode"] <= 0 \
            or cgroup["namespace_inode"] == host_inode \
            or cgroup.get("namespace_link") != \
            f"cgroup:[{cgroup.get('namespace_inode')}]" \
            or cgroup.get("host_namespace_inode") != host_inode \
            or cgroup.get("host_namespace_link") != host_link \
            or cgroup.get("private") is not True \
            or cgroup.get("path") != "/" \
            or cgroup.get("pids_max") != pids_limit:
        raise ValueError("worker cgroup preflight drifted")
    if evidence.get("limits") != {
        "max_log_bytes_per_stream": max_log_bytes,
        "conversion_timeout_seconds_per_command": conversion_timeout_seconds,
    }:
        raise ValueError("worker execution limits drifted")
    conversions = evidence.get("conversions")
    if not isinstance(conversions, Mapping) or set(conversions) != {
            "base", "adapter"}:
        raise ValueError("worker conversion evidence is invalid")
    expected_commands = _expected_conversion_commands(
        runtime_manifest,
        base_revision=revision,
    )
    result: dict[str, Any] = {}
    for label, expected_deployment in (
        ("base", expected_base),
        ("adapter", expected_adapter),
    ):
        conversion = conversions.get(label)
        if not isinstance(conversion, Mapping) or set(conversion) != {
                "command", "command_sha256", "exit_code", "stdout", "stderr",
                "generated"}:
            raise ValueError(f"worker {label} conversion evidence drifted")
        command = expected_commands[label]
        if conversion.get("command") != command \
                or conversion.get("command_sha256") != canonical_sha256(command) \
                or conversion.get("exit_code") != 0:
            raise ValueError(f"worker {label} command evidence drifted")
        stdout = _validate_evidence_file_binding(
            conversion.get("stdout"),
            expected_container_path=f"{CONTAINER_OUTPUT}/{label}.stdout.log",
            host_path=output_root / f"{label}.stdout.log",
            label=f"worker {label} stdout",
        )
        stderr = _validate_evidence_file_binding(
            conversion.get("stderr"),
            expected_container_path=f"{CONTAINER_OUTPUT}/{label}.stderr.log",
            host_path=output_root / f"{label}.stderr.log",
            label=f"worker {label} stderr",
        )
        generated_name = (
            "base-q8_0.gguf" if label == "base" else "adapter-bf16.gguf")
        generated = _validate_evidence_file_binding(
            conversion.get("generated"),
            expected_container_path=f"{CONTAINER_OUTPUT}/{generated_name}",
            host_path=output_root / generated_name,
            label=f"worker generated {label} GGUF",
        )
        if generated["byte_length"] != expected_deployment["byte_length"] \
                or generated["sha256"] != expected_deployment["sha256"]:
            raise ValueError(f"{label} GGUF replay mismatch")
        result[label] = {
            "command": command,
            "command_sha256": canonical_sha256(command),
            "exit_code": 0,
            "stdout": stdout,
            "stderr": stderr,
            "generated": generated,
            "exact_match": True,
        }
    normalized_preflight = validator.strict_loads(canonical_bytes(preflight))
    if not isinstance(normalized_preflight, dict):
        raise ValueError("worker preflight normalization failed")
    return result, {
        "path": "worker-evidence.json",
        "byte_length": evidence_binding["byte_length"],
        "sha256": evidence_binding["sha256"],
        "evidence_sha256": evidence["evidence_sha256"],
        "preflight": normalized_preflight,
    }


def _remove_private_tree(root: Path, expected_parent: Path) -> None:
    if root.parent != expected_parent \
            or not root.name.startswith("english-judge-gguf-replay-v2-"):
        raise RuntimeError("refusing unexpected scratch cleanup target")

    def remove(directory: Path) -> None:
        os.chmod(directory, 0o700, follow_symlinks=False)
        with os.scandir(directory) as entries:
            children = list(entries)
        for entry in children:
            path = Path(entry.path)
            observed = os.lstat(path)
            if stat.S_ISDIR(observed.st_mode) and not stat.S_ISLNK(observed.st_mode):
                remove(path)
                path.rmdir()
            else:
                path.unlink()

    remove(root)
    root.rmdir()


@contextmanager
def _expected_deployment_bindings(
    base_path: str | os.PathLike[str],
    adapter_path: str | os.PathLike[str],
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    with (
        v1._hold_regular(
            base_path, label="expected base GGUF", immutable=True) as base,
        v1._hold_regular(
            adapter_path, label="expected adapter GGUF", immutable=True) as adapter,
    ):
        yield dict(base), dict(adapter)


def run_conversion_replay(
    *,
    packet_dir: str | os.PathLike[str],
    expected_manifest_sha256: str,
    base_snapshot_dir: str | os.PathLike[str],
    role: str,
    base_repository: str,
    base_revision: str,
    runtime_image_id: str,
    image_build_report: str | os.PathLike[str],
    expected_image_build_report_sha256: str,
    runtime_manifest: str | os.PathLike[str],
    expected_runtime_manifest_file_sha256: str,
    implementation_repo: str | os.PathLike[str],
    expected_implementation_commit: str,
    expected_base_gguf: str | os.PathLike[str],
    expected_adapter_gguf: str | os.PathLike[str],
    runtime_lora_scale: str,
    scratch_root: str | os.PathLike[str],
    output: str | os.PathLike[str],
    git_executable: str | os.PathLike[str] = "/usr/bin/git",
    docker_executable: str | os.PathLike[str] = "/usr/bin/docker",
    docker_socket: str | os.PathLike[str] = DEFAULT_DOCKER_SOCKET,
    runc_executable: str | os.PathLike[str] = DEFAULT_RUNC_EXECUTABLE,
    pids_limit: int = 64,
    max_log_bytes: int = 1_048_576,
    conversion_timeout_seconds: int = 7_200,
    container_timeout_seconds: int = 14_460,
) -> dict[str, Any]:
    """Run one exact staged/containerized conversion and seal its report."""
    operator_uid = _operator_id(os.getuid(), "UID")
    operator_gid = _operator_id(os.getgid(), "GID")
    if role not in ROLES:
        raise ValueError("role is invalid")
    revision = v1._git_sha(base_revision, "base revision")
    scale = v1._canonical_scale(runtime_lora_scale)
    pids = _positive_int(pids_limit, "pids limit", 4096)
    log_limit = _positive_int(max_log_bytes, "max log bytes", 16 * 1024 * 1024)
    conversion_timeout = _positive_int(
        conversion_timeout_seconds, "conversion timeout", 86_400)
    container_timeout = _positive_int(
        container_timeout_seconds, "container timeout", 172_800)
    if container_timeout < 2 * conversion_timeout + 30:
        raise ValueError("container timeout cannot cover both conversion timeouts")
    output_path = Path(os.path.abspath(output))
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    output_parent = v1._absolute_direct_path(
        output_path.parent, "report output parent")
    if not output_parent.is_dir():
        raise ValueError("report output parent must be a directory")
    packet_root, manifest, training_binding = v1._load_training_manifest(
        packet_dir,
        expected_manifest_sha256=expected_manifest_sha256,
        role=role,
        base_repository=base_repository,
        base_revision=base_revision,
    )
    snapshot_root = v1._absolute_direct_path(
        base_snapshot_dir, "base snapshot")
    if not snapshot_root.is_dir():
        raise ValueError("base snapshot must be a directory")
    if snapshot_root.name != revision:
        raise ValueError(
            "base snapshot directory basename must equal the authenticated "
            "base revision")
    scratch_parent = v1._absolute_direct_path(scratch_root, "scratch root")
    if not scratch_parent.is_dir():
        raise ValueError("scratch root must be a directory")
    git_path = _governed_runtime_path(
        git_executable,
        expected=GOVERNED_GIT_EXECUTABLE,
        label="Git executable",
    )
    docker_path = _governed_runtime_path(
        docker_executable,
        expected=GOVERNED_DOCKER_EXECUTABLE,
        label="Docker executable",
    )
    runc_path = _governed_runtime_path(
        runc_executable,
        expected=GOVERNED_RUNC_EXECUTABLE,
        label="runc executable",
    )
    docker_socket_path = _governed_runtime_path(
        docker_socket,
        expected=GOVERNED_DOCKER_SOCKET,
        label="Docker Unix socket",
        socket_leaf=True,
    )
    runtime_manifest_path = v1._absolute_direct_path(
        runtime_manifest, "runtime manifest")
    image_build_report_path = v1._absolute_direct_path(
        image_build_report, "image-build report")
    implementation_root = v1._absolute_direct_path(
        implementation_repo, "implementation repository")
    expected_base_path = v1._absolute_direct_path(
        expected_base_gguf, "expected base GGUF")
    expected_adapter_path = v1._absolute_direct_path(
        expected_adapter_gguf, "expected adapter GGUF")
    runtime_manifest_value, runtime_manifest_binding = \
        _validate_runtime_manifest(
            runtime_manifest_path,
            expected_file_sha256=expected_runtime_manifest_file_sha256,
        )
    protected_paths = (
        packet_root,
        snapshot_root,
        implementation_root,
        runtime_manifest_path,
        image_build_report_path,
        expected_base_path,
        expected_adapter_path,
    )
    _require_nonoverlap(
        scratch_parent, protected_paths, label="scratch parent")
    _require_nonoverlap(
        output_path, protected_paths, label="report output")
    host_stack = ExitStack()
    try:
        git_client = host_stack.enter_context(_hold_executable(
            git_path, label="Git client"))
        docker_client = host_stack.enter_context(_hold_executable(
            docker_path, label="Docker client"))
        runc = host_stack.enter_context(_hold_executable(
            runc_path, label="runc executable"))
        bound_socket = _bind_socket(docker_socket_path)
        implementation = _implementation_binding(
            implementation_root,
            expected_commit=expected_implementation_commit,
            git_client=git_client,
        )
        image_build_binding = _validate_image_build_report(
            image_build_report_path,
            expected_file_sha256=expected_image_build_report_sha256,
            runtime_image_id=runtime_image_id,
            runtime_manifest_path=runtime_manifest_path,
            runtime_manifest=runtime_manifest_value,
            runtime_manifest_binding=runtime_manifest_binding,
            implementation_root=implementation_root,
            implementation=implementation,
            git_client=git_client,
        )
        host_cgroup_namespace = _cgroup_namespace_binding()
        runc_probe = _probe_runc(runc)
        docker_server = _inspect_docker_server(
            docker_client,
            bound_socket,
            runc_probe=runc_probe,
        )
        _validate_image(
            docker_client,
            bound_socket,
            image_build_binding["base_image"]["image_id"],
            expected=image_build_binding["base_image"],
            label="base image",
        )
        image = _validate_image(
            docker_client,
            bound_socket,
            runtime_image_id,
            expected=image_build_binding["image"],
        )
        source_validation = v1._validate_training_inputs(
            packet_root,
            manifest,
            base_snapshot_dir=snapshot_root,
            base_repository=base_repository,
            base_revision=base_revision,
        )
    except BaseException as error:
        try:
            host_stack.close()
        except BaseException as close_error:
            error.add_note(f"host-runtime cleanup also failed: {close_error}")
        raise
    host_runtime = {
        "host_command_capture_limit_bytes_per_stream":
            HOST_COMMAND_CAPTURE_LIMIT_BYTES,
        "host_command_environment": dict(HOST_COMMAND_ENVIRONMENT),
        "git_global_arguments": list(GIT_GLOBAL_ARGUMENTS),
        "invoking_operator": {"uid": operator_uid, "gid": operator_gid},
        "git_client": dict(git_client.binding),
        "docker_client": dict(docker_client.binding),
        "docker_socket": dict(bound_socket.binding),
        "docker_server": docker_server,
        "runc": {
            "executable": dict(runc.binding),
            **runc_probe,
        },
        "cgroup_namespace": host_cgroup_namespace,
    }
    scratch: Path | None = None
    try:
        _cross_bind_image_build_host_runtime(
            image_build_binding, host_runtime)
        scratch = Path(tempfile.mkdtemp(
            prefix="english-judge-gguf-replay-v2-", dir=scratch_parent))
        os.chmod(scratch, 0o700)
        input_root = scratch / "input"
        output_root = scratch / "output"
        input_root.mkdir(mode=0o700)
        output_root.mkdir(mode=0o777)
        os.chmod(output_root, 0o777)
        container_name = f"cmodels-judge-convert-v2-{secrets.token_hex(12)}"
        if _CONTAINER_NAME.fullmatch(container_name) is None:
            raise RuntimeError("generated invalid conversion container name")
    except BaseException as error:
        if scratch is not None:
            try:
                _remove_private_tree(scratch, scratch_parent)
            except BaseException as cleanup_error:
                error.add_note(f"scratch setup cleanup also failed: {cleanup_error}")
        try:
            host_stack.close()
        except BaseException as cleanup_error:
            error.add_note(f"host-runtime cleanup also failed: {cleanup_error}")
        raise
    create_attempted = False
    create_completion_known = False
    container_id: str | None = None
    report: dict[str, Any] | None = None
    primary_error: BaseException | None = None
    try:
        _require_nonoverlap(
            scratch, (*protected_paths, output_path),
            label="scratch directory")
        if output_path == scratch or output_path.is_relative_to(scratch):
            raise ValueError("report output must be outside the scratch directory")
        staged_inventory, staged_validation = _stage_inputs(
            input_root=input_root,
            source_base=snapshot_root,
            packet_root=packet_root,
            manifest=manifest,
            base_repository=base_repository,
            base_revision=revision,
        )
        worker_argv = _expected_worker_argv(
            base_revision=revision,
            runtime_manifest_file_sha256=expected_runtime_manifest_file_sha256,
            max_log_bytes=log_limit,
            conversion_timeout_seconds=conversion_timeout,
            host_cgroup_namespace_inode=host_cgroup_namespace["inode"],
            pids_limit=pids,
            operator_uid=operator_uid,
            operator_gid=operator_gid,
        )
        create_attempted = True
        create = _docker(
            docker_client,
            bound_socket,
            _create_arguments(
                name=container_name,
                image_id=runtime_image_id,
                input_root=input_root,
                output_root=output_root,
                pids_limit=pids,
                operator_uid=operator_uid,
                operator_gid=operator_gid,
                worker_argv=worker_argv,
            ),
            label="container creation",
            check=False,
        )
        if create.returncode != 0:
            raise ValueError(
                f"container creation failed with exit {create.returncode}")
        container_id = create.stdout.strip()
        if _CONTAINER_ID.fullmatch(container_id) is None:
            container_id = None
            raise ValueError("container creation returned an invalid ID")
        create_completion_known = True
        inspect_result = _docker(
            docker_client,
            bound_socket,
            ["container", "inspect", container_name],
            label="container configuration inspection",
        )
        normalized_config = _validate_container_inspect(
            _json_result(inspect_result, "container configuration inspection"),
            container_id=container_id,
            name=container_name,
            image_id=runtime_image_id,
            input_root=input_root,
            output_root=output_root,
            pids_limit=pids,
            operator_uid=operator_uid,
            operator_gid=operator_gid,
            worker_argv=worker_argv,
        )
        conversion_runtime = {
            "schema": CONVERSION_RUNTIME_SCHEMA,
            "host_runtime": host_runtime,
            "image": image,
            "runtime_manifest": {
                "byte_length": runtime_manifest_binding["byte_length"],
                "sha256": runtime_manifest_binding["sha256"],
                "manifest_sha256": runtime_manifest_value["manifest_sha256"],
            },
            "image_build_report": image_build_binding,
            "container": normalized_config,
        }
        with _expected_deployment_bindings(
                expected_base_path, expected_adapter_path) as (
                    expected_base, expected_adapter):
            start = _docker(
                docker_client,
                bound_socket,
                ["start", "--attach", container_id],
                label="conversion container execution",
                timeout=container_timeout,
            )
            if start.stdout or start.stderr:
                raise ValueError("conversion worker emitted unexpected daemon streams")
            replay, worker_evidence = _validate_worker_evidence(
                output_root,
                runtime_manifest=runtime_manifest_value,
                runtime_manifest_binding=runtime_manifest_binding,
                max_log_bytes=log_limit,
                conversion_timeout_seconds=conversion_timeout,
                pids_limit=pids,
                host_cgroup_namespace=host_cgroup_namespace,
                operator_uid=operator_uid,
                operator_gid=operator_gid,
                base_revision=revision,
                expected_base=expected_base,
                expected_adapter=expected_adapter,
            )
            staged_after = _sealed_inventory(input_root)
            if staged_after != staged_inventory:
                raise ValueError("staged input inventory changed during conversion")
            staged_validation_after = {
                "base_snapshot": _validate_staged_base(
                    input_root,
                    manifest["base_model"],
                    base_revision=revision,
                ),
                "adapter": validator.validate_adapter(
                    input_root / "adapter",
                    base_repository=base_repository,
                    base_revision=base_revision,
                    expected_config_sha256=(
                        manifest["artifacts"]["adapter_config_sha256"]),
                    expected_trainable_parameters=(
                        manifest["qlora"]["trainable_parameters"]),
                ),
            }
            if staged_validation_after != staged_validation:
                raise ValueError("staged validation changed during conversion")
            if _inspect_docker_server(
                    docker_client,
                    bound_socket,
                    runc_probe=runc_probe) != docker_server:
                raise ValueError("Docker server/runtime changed during conversion")
            if _cgroup_namespace_binding() != host_cgroup_namespace:
                raise ValueError("host cgroup namespace changed during conversion")
            deployment = {
                "schema": DEPLOYMENT_SCHEMA,
                "role": role,
                "training_manifest_sha256": expected_manifest_sha256,
                "base_repository": base_repository,
                "base_revision": base_revision,
                "base_gguf": {
                    "outtype": "q8_0",
                    "byte_length": expected_base["byte_length"],
                    "sha256": expected_base["sha256"],
                },
                "adapter_gguf": {
                    "outtype": "bf16",
                    "byte_length": expected_adapter["byte_length"],
                    "sha256": expected_adapter["sha256"],
                },
                "runtime_lora_scale": scale,
            }
            report_body = {
                "schema": REPORT_SCHEMA,
                "mode": "protected_free_staged_closed_conversion_replay",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "non_authoritative": True,
                "role": role,
                "conversion_reproduced": True,
                "staged_inputs_authenticated": True,
                "conversion_runtime_closed_observed": True,
                "training_packet": training_binding,
                "source_training_validation": source_validation,
                "staged_inputs": {
                    "inventory": staged_inventory,
                    "inventory_sha256": canonical_sha256(staged_inventory),
                    "validation": staged_validation,
                    "files_mode": "0444",
                    "directories_mode": "0555",
                    "symlink_free": True,
                },
                "implementation": implementation,
                "conversion_runtime": conversion_runtime,
                "conversion_runtime_sha256": canonical_sha256(
                    conversion_runtime),
                "worker_evidence": worker_evidence,
                "expected_deployment_artifacts": {
                    "base": dict(expected_base),
                    "adapter": dict(expected_adapter),
                },
                "replay": replay,
                "deployment": deployment,
                "deployment_sha256": canonical_sha256(deployment),
                **{field: False for field in REPORT_FALSE_FIELDS},
            }
            report = {
                **report_body,
                "report_sha256": canonical_sha256(report_body),
            }
    except BaseException as error:
        primary_error = error
    cleanup_errors: list[BaseException] = []
    if create_attempted:
        try:
            _remove_container(
                docker_client,
                bound_socket,
                name=container_name,
                container_id=container_id,
                creation_completion_known=create_completion_known,
            )
        except BaseException as error:
            cleanup_errors.append(error)
    try:
        _remove_private_tree(scratch, scratch_parent)
    except BaseException as error:
        cleanup_errors.append(error)
    try:
        _require_bound_socket(bound_socket)
        host_stack.close()
    except BaseException as error:
        cleanup_errors.append(error)
    if primary_error is not None:
        for cleanup_error in cleanup_errors:
            primary_error.add_note(f"cleanup also failed: {cleanup_error}")
        raise primary_error
    if cleanup_errors:
        first = cleanup_errors[0]
        for error in cleanup_errors[1:]:
            first.add_note(f"additional cleanup failure: {error}")
        raise first
    if report is None:
        raise RuntimeError("conversion replay produced no report")
    if v1._absolute_direct_path(
            output_path.parent, "report output parent") != output_parent:
        raise ValueError("report output parent changed before publication")
    _require_nonoverlap(
        scratch_parent, protected_paths, label="scratch parent")
    _require_nonoverlap(
        output_path, protected_paths, label="report output")
    v1._publish_sealed(output_path, report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--base-snapshot-dir", required=True)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--base-repository", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--runtime-image-id", required=True)
    parser.add_argument("--image-build-report", required=True)
    parser.add_argument("--expected-image-build-report-sha256", required=True)
    parser.add_argument("--runtime-manifest", required=True)
    parser.add_argument("--expected-runtime-manifest-file-sha256", required=True)
    parser.add_argument("--implementation-repo", default=str(REPO_ROOT))
    parser.add_argument("--expected-implementation-commit", required=True)
    parser.add_argument("--expected-base-gguf", required=True)
    parser.add_argument("--expected-adapter-gguf", required=True)
    parser.add_argument("--runtime-lora-scale", required=True)
    parser.add_argument("--scratch-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--git-executable", default="/usr/bin/git")
    parser.add_argument("--docker-executable", default="/usr/bin/docker")
    parser.add_argument("--docker-socket", default=DEFAULT_DOCKER_SOCKET)
    parser.add_argument("--runc-executable", default=DEFAULT_RUNC_EXECUTABLE)
    parser.add_argument("--pids-limit", type=int, default=64)
    parser.add_argument("--max-log-bytes", type=int, default=1_048_576)
    parser.add_argument("--conversion-timeout-seconds", type=int, default=7_200)
    parser.add_argument("--container-timeout-seconds", type=int, default=14_460)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_conversion_replay(**vars(args))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build and attest the closed English-judge GGUF conversion image.

This host-side tool handles only public conversion sources and CPU wheels. It
does not read evaluation fixtures, scored rows, model inputs, or GGUF outputs.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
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
import sys
import tempfile
import time
from typing import Any, Iterator, Mapping, Sequence


SCRIPTS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_ROOT.parent
RUNNING_SOURCE = Path(__file__).resolve()
ASSET_ROOT_REL = "scripts/containers/english_judge_gguf_conversion"
DOCKERFILE_REL = f"{ASSET_ROOT_REL}/Dockerfile"
WORKER_REL = f"{ASSET_ROOT_REL}/conversion_worker.py"
DEFAULT_LOCK_REL = f"{ASSET_ROOT_REL}/requirements-cpu.lock"
BUILDER_REL = "scripts/build_english_judge_gguf_conversion_image.py"
TRUSTED_DOCKER_EXECUTABLE = Path("/usr/bin/docker")
TRUSTED_DOCKER_SOCKET = Path("/run/docker.sock")
TRUSTED_GIT_EXECUTABLE = Path("/usr/bin/git")
TRUSTED_RUNC_EXECUTABLE = Path("/usr/bin/runc")
GIT_ENVIRONMENT = {
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/bin:/bin",
}
RUNC_ENVIRONMENT = dict(GIT_ENVIRONMENT)
LLAMA_ROOTS = (
    "convert_hf_to_gguf.py",
    "convert_lora_to_gguf.py",
    "conversion",
    "gguf-py/gguf",
    "models/templates",
)
EXCLUDED_LLAMA_PARTS = frozenset({
    "__pycache__", ".pytest_cache", "test", "tests",
})
REPORT_SCHEMA = "english-judge-gguf-conversion-image-build-v1"
RUNTIME_SCHEMA = "english-judge-gguf-conversion-runtime-v1"
RUNTIME_MANIFEST_PATH = "/opt/cmodels/runtime-manifest.json"
LLAMA_INVENTORY_PATH = "/opt/cmodels/llama-cpp-inventory.json"
EXTRACTION_OWNER_LABEL = "com.cmodels.english-judge-conversion.owner"
UNKNOWN_CREATE_OBSERVATION_SECONDS = 1.0
UNKNOWN_CREATE_POLL_SECONDS = 0.05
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
EXPECTED_IMAGE_ENVIRONMENT = {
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
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
GIT_SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
IMAGE_ID_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
CONTAINER_ID_RE = re.compile(r"[0-9a-f]{64}\Z")
REQUIREMENT_RE = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9._+!-]*)\Z")
HASH_TOKEN_RE = re.compile(r"--hash=sha256:([0-9a-f]{64})\Z")
GPU_TOKENS = (
    "nvidia", "cuda", "cudnn", "nccl", "cupy", "nvrtc", "nvjitlink",
    "cupti", "nvtoolsext", "nvtx", "nvoptix", "cufile", "tensorrt", "triton",
)
MAX_CAPTURE_BYTES = 16 * 1024 * 1024


def canonical_bytes(value: Any, *, pretty: bool = False) -> bytes:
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


def _sha256(value: str, label: str) -> str:
    if SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _git_sha(value: str, label: str) -> str:
    if GIT_SHA_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase 40-character Git SHA")
    return value


def _image_id(value: str, label: str) -> str:
    if IMAGE_ID_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be an exact local sha256 image ID")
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


@dataclass(frozen=True)
class PublishedFile:
    path: Path
    inode_identity: tuple[int, int]
    binding: dict[str, Any]
    descriptor: int | None


def _require_held_executable(executable: HeldExecutable, *, label: str) -> None:
    if _identity(os.fstat(executable.descriptor)) != executable.identity \
            or _identity(os.lstat(executable.path)) != executable.identity:
        raise ValueError(f"held {label} changed during use")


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
            "sha256": _hash_descriptor(descriptor, observed.st_size),
            "mode": f"{stat.S_IMODE(observed.st_mode):04o}",
            "uid": observed.st_uid,
            "gid": observed.st_gid,
        }
        yield HeldExecutable(descriptor, path, identity, binding)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} changed while held")
    except BaseException as caught:
        error = caught
        raise
    finally:
        try:
            os.close(descriptor)
        except BaseException as close_error:
            if error is not None:
                error.add_note(f"{label} close also failed: {close_error}")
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


def _require_bound_socket(socket: BoundSocket) -> None:
    if _identity(os.lstat(socket.path)) != socket.identity:
        raise ValueError("Docker Unix socket changed while bound")


def _require_root_owned_parent_chain(path: Path, *, label: str) -> None:
    current = path
    while True:
        observed = os.lstat(current)
        if not stat.S_ISDIR(observed.st_mode) or observed.st_uid != 0 \
                or stat.S_IMODE(observed.st_mode) & 0o022:
            raise ValueError(f"{label} parent is not a root-owned safe directory: "
                             f"{current}")
        if current == Path("/"):
            return
        current = current.parent


def _validate_docker_trust_roots(
    docker: Path,
    socket: Path,
) -> None:
    if docker != TRUSTED_DOCKER_EXECUTABLE:
        raise ValueError("Docker executable must be exactly /usr/bin/docker")
    if socket != TRUSTED_DOCKER_SOCKET:
        raise ValueError("Docker socket must be exactly /run/docker.sock")
    _require_root_owned_parent_chain(docker.parent, label="Docker executable")
    _require_root_owned_parent_chain(socket.parent, label="Docker socket")
    docker_status = os.lstat(docker)
    if not stat.S_ISREG(docker_status.st_mode) or docker_status.st_uid != 0 \
            or stat.S_IMODE(docker_status.st_mode) & 0o022 \
            or not stat.S_IMODE(docker_status.st_mode) & 0o111:
        raise ValueError("Docker executable trust root is unsafe")
    socket_status = os.lstat(socket)
    if not stat.S_ISSOCK(socket_status.st_mode) or socket_status.st_uid != 0 \
            or stat.S_IMODE(socket_status.st_mode) & 0o002:
        raise ValueError("Docker socket trust root is unsafe")


def _validate_git_trust_root(path: Path) -> None:
    if path != TRUSTED_GIT_EXECUTABLE:
        raise ValueError("Git executable must be exactly /usr/bin/git")
    _require_root_owned_parent_chain(path.parent, label="Git executable")
    observed = os.lstat(path)
    if not stat.S_ISREG(observed.st_mode) or observed.st_uid != 0 \
            or stat.S_IMODE(observed.st_mode) & 0o022 \
            or not stat.S_IMODE(observed.st_mode) & 0o111:
        raise ValueError("Git executable trust root is unsafe")


def _validate_runc_trust_root(path: Path) -> None:
    if path != TRUSTED_RUNC_EXECUTABLE:
        raise ValueError("runc executable must be exactly /usr/bin/runc")
    _require_root_owned_parent_chain(path.parent, label="runc executable")
    observed = os.lstat(path)
    if not stat.S_ISREG(observed.st_mode) or observed.st_uid != 0 \
            or stat.S_IMODE(observed.st_mode) & 0o022 \
            or not stat.S_IMODE(observed.st_mode) & 0o111:
        raise ValueError("runc executable trust root is unsafe")


@contextmanager
def _trusted_git() -> Iterator[HeldExecutable]:
    _validate_git_trust_root(TRUSTED_GIT_EXECUTABLE)
    with _hold_executable(TRUSTED_GIT_EXECUTABLE, label="Git client") as git:
        yield git


@contextmanager
def _trusted_runc(path: Path) -> Iterator[HeldExecutable]:
    _validate_runc_trust_root(path)
    with _hold_executable(path, label="runc executable") as runc:
        yield runc


def _probe_runc(runc: HeldExecutable) -> dict[str, Any]:
    _require_held_executable(runc, label="runc executable")
    result = _capture(
        [runc.execution_path, "--version"],
        environment=RUNC_ENVIRONMENT,
        timeout=30,
        pass_fds=(runc.descriptor,),
    )
    _require_held_executable(runc, label="runc executable")
    if result.stderr:
        raise ValueError("runc version probe wrote to stderr")
    try:
        text = result.stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("runc version output is not UTF-8") from error
    if "\x00" in text or not text.endswith("\n"):
        raise ValueError("runc version output is malformed")
    lines = text.splitlines()
    version_match = re.fullmatch(r"runc version ([^\s]+)", lines[0]) \
        if lines else None
    commits = [
        match.group(1)
        for line in lines[1:]
        if (match := re.fullmatch(r"commit: ([^\s]+)", line)) is not None
    ]
    if version_match is None or len(commits) != 1 \
            or commits[0].casefold() in {"unknown", "none"}:
        raise ValueError("runc version/commit identity is unavailable")
    return {
        "executable": dict(runc.binding),
        "version": version_match.group(1),
        "commit": commits[0],
        "version_output_sha256": hashlib.sha256(result.stdout).hexdigest(),
    }


def _direct_path(value: str | os.PathLike[str], label: str) -> Path:
    path = Path(os.path.abspath(value))
    if path.resolve(strict=True) != path:
        raise ValueError(f"{label} traverses a symlink: {path}")
    return path


def _hash_descriptor(descriptor: int, byte_length: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while offset < byte_length:
        chunk = os.pread(
            descriptor, min(8 * 1024 * 1024, byte_length - offset), offset)
        if not chunk:
            raise ValueError("file ended while hashing")
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


def _regular_binding(
    path: Path,
    *,
    label: str,
    reported_path: str | None = None,
    sealed: bool = False,
) -> dict[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        observed = os.fstat(descriptor)
        identity = _identity(observed)
        if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} must be a direct singly linked file")
        if sealed and stat.S_IMODE(observed.st_mode) != 0o444:
            raise ValueError(f"{label} must have mode 0444")
        digest = _hash_descriptor(descriptor, observed.st_size)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} changed while being hashed")
        return {
            "path": reported_path if reported_path is not None else str(path),
            "byte_length": observed.st_size,
            "sha256": digest,
        }
    finally:
        os.close(descriptor)


def _read_held_regular(
    path: Path,
    *,
    label: str,
    reported_path: str | None = None,
    sealed: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        observed = os.fstat(descriptor)
        identity = _identity(observed)
        if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} must be a direct singly linked file")
        if sealed and stat.S_IMODE(observed.st_mode) != 0o444:
            raise ValueError(f"{label} must have mode 0444")
        chunks: list[bytes] = []
        offset = 0
        while offset < observed.st_size:
            chunk = os.pread(
                descriptor,
                min(8 * 1024 * 1024, observed.st_size - offset),
                offset,
            )
            if not chunk:
                raise ValueError(f"{label} ended while being read")
            chunks.append(chunk)
            offset += len(chunk)
        payload = b"".join(chunks)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(path)) != identity:
            raise ValueError(f"{label} changed while being read")
        return payload, {
            "path": reported_path if reported_path is not None else str(path),
            "byte_length": observed.st_size,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    finally:
        os.close(descriptor)


def _publish_sealed_bytes(
    path: Path,
    payload: bytes,
    *,
    label: str,
    hold_descriptor: bool = False,
) -> PublishedFile:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if path.parent.resolve(strict=True) != path.parent:
        raise ValueError(f"{label} parent traverses a symlink")
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    created = os.fstat(descriptor)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError(f"short write while publishing {label}")
            view = view[written:]
        os.fchmod(descriptor, 0o444)
        os.fsync(descriptor)
        observed = os.lstat(path)
        held = os.fstat(descriptor)
        inode_identity = (created.st_dev, created.st_ino)
        if (observed.st_dev, observed.st_ino) != inode_identity \
                or (held.st_dev, held.st_ino) != inode_identity \
                or not stat.S_ISREG(observed.st_mode) \
                or observed.st_nlink != 1 \
                or stat.S_IMODE(observed.st_mode) != 0o444 \
                or observed.st_size != len(payload):
            raise ValueError(f"published {label} changed identity or posture")
        binding = {
            "basename": path.name,
            "byte_length": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
        result = PublishedFile(
            path,
            inode_identity,
            binding,
            descriptor if hold_descriptor else None,
        )
        if hold_descriptor:
            descriptor = -1
        return result
    except BaseException as error:
        try:
            observed = os.lstat(path)
        except FileNotFoundError:
            pass
        else:
            if (observed.st_dev, observed.st_ino) == (
                    created.st_dev, created.st_ino):
                path.unlink()
            else:
                error.add_note(
                    f"refused to remove replacement at failed {label} path")
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _publish_sealed(
    path: Path,
    value: Any,
    *,
    hold_descriptor: bool = False,
) -> PublishedFile:
    return _publish_sealed_bytes(
        path,
        canonical_bytes(value, pretty=True),
        label="build evidence",
        hold_descriptor=hold_descriptor,
    )


def _require_published(created: PublishedFile) -> None:
    if created.descriptor is None:
        raise RuntimeError("published-file descriptor was not retained")
    held = os.fstat(created.descriptor)
    observed = os.lstat(created.path)
    if (held.st_dev, held.st_ino) != created.inode_identity \
            or (observed.st_dev, observed.st_ino) != created.inode_identity \
            or not stat.S_ISREG(held.st_mode) or held.st_nlink != 1 \
            or stat.S_IMODE(held.st_mode) != 0o444 \
            or observed.st_mode != held.st_mode \
            or observed.st_size != held.st_size:
        raise RuntimeError("published file changed before publication completed")


def _rollback_published(created: PublishedFile) -> None:
    try:
        held_identity = created.inode_identity
        if created.descriptor is not None:
            held = os.fstat(created.descriptor)
            held_identity = (held.st_dev, held.st_ino)
            if held_identity != created.inode_identity:
                raise RuntimeError("held published file changed identity")
        try:
            observed = os.lstat(created.path)
        except FileNotFoundError:
            return
        if (observed.st_dev, observed.st_ino) != held_identity:
            raise RuntimeError("refusing to remove a replacement published file")
        created.path.unlink()
        parent = os.open(created.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        if created.descriptor is not None:
            os.close(created.descriptor)


def _publish_build_outputs(
    *,
    report_path: Path,
    report: Mapping[str, Any],
    runtime_manifest_path: Path,
    runtime_manifest_payload: bytes,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if report_path == runtime_manifest_path:
        raise ValueError("build report and runtime manifest outputs must differ")
    expected_companion = {
        "basename": runtime_manifest_path.name,
        "byte_length": len(runtime_manifest_payload),
        "sha256": hashlib.sha256(runtime_manifest_payload).hexdigest(),
    }
    if report.get("runtime_manifest_companion") != expected_companion:
        raise ValueError("runtime manifest companion binding drifted")
    if report_path.exists() or report_path.is_symlink():
        raise FileExistsError(report_path)
    if runtime_manifest_path.exists() or runtime_manifest_path.is_symlink():
        raise FileExistsError(runtime_manifest_path)
    manifest_created = _publish_sealed_bytes(
        runtime_manifest_path,
        runtime_manifest_payload,
        label="runtime manifest companion",
        hold_descriptor=True,
    )
    try:
        report_created = _publish_sealed(
            report_path, report, hold_descriptor=True)
    except BaseException as error:
        try:
            _rollback_published(manifest_created)
        except BaseException as rollback_error:
            error.add_note(
                f"runtime manifest companion rollback failed: {rollback_error}")
        raise
    try:
        _require_published(manifest_created)
        _require_published(report_created)
    except BaseException as error:
        for label, created in (
            ("build report", report_created),
            ("runtime manifest companion", manifest_created),
        ):
            try:
                _rollback_published(created)
            except BaseException as rollback_error:
                error.add_note(f"{label} rollback failed: {rollback_error}")
        raise
    for created in (manifest_created, report_created):
        if created.descriptor is not None:
            os.close(created.descriptor)
    return report_created.binding, manifest_created.binding


def _capture(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    environment: Mapping[str, str] | None = None,
    check: bool = True,
    timeout: int = 120,
    pass_fds: Sequence[int] = (),
) -> subprocess.CompletedProcess[bytes]:
    process = subprocess.Popen(
        list(command),
        cwd=cwd,
        env=None if environment is None else dict(environment),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        pass_fds=tuple(pass_fds),
        shell=False,
        start_new_session=True,
    )
    if process.stdout is None or process.stderr is None:
        _terminate(process)
        raise RuntimeError("control-plane command pipes were not created")
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    deadline = time.monotonic() + timeout
    try:
        while selector.get_map() or process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate(process)
                raise TimeoutError("control-plane command exceeded its timeout")
            if not selector.get_map():
                try:
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    _terminate(process)
                    raise TimeoutError(
                        "control-plane command exceeded its timeout") from None
                continue
            events = selector.select(min(remaining, 1.0))
            if not events:
                continue
            for key, _ in events:
                chunk = os.read(key.fd, 64 * 1024)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                stream = str(key.data)
                if len(buffers[stream]) + len(chunk) > MAX_CAPTURE_BYTES:
                    _terminate(process)
                    raise ValueError(
                        f"control-plane {stream} exceeded the capture limit")
                buffers[stream].extend(chunk)
        remaining = deadline - time.monotonic()
        if remaining <= 0 and process.poll() is None:
            _terminate(process)
            raise TimeoutError("control-plane command exceeded its timeout")
        try:
            return_code = process.wait(timeout=max(0.001, remaining))
        except subprocess.TimeoutExpired:
            _terminate(process)
            raise TimeoutError(
                "control-plane command exceeded its timeout") from None
    except BaseException:
        _terminate(process)
        raise
    finally:
        selector.close()
        process.stdout.close()
        process.stderr.close()
    result = subprocess.CompletedProcess(
        list(command),
        return_code,
        bytes(buffers["stdout"]),
        bytes(buffers["stderr"]),
    )
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout)[-4096:].decode(
            "utf-8", errors="replace").strip()
        raise ValueError(f"command failed ({result.returncode}): {detail}")
    return result


def _git(git: HeldExecutable, repo: Path, *arguments: str, check: bool = True) \
        -> subprocess.CompletedProcess[bytes]:
    _require_held_executable(git, label="Git client")
    result = _capture(
        [
            git.execution_path,
            "--no-replace-objects",
            "-c", "core.fsmonitor=false",
            "-c", "core.hooksPath=/dev/null",
            "-C", str(repo),
            *arguments,
        ],
        check=check,
        timeout=300,
        environment=GIT_ENVIRONMENT,
        pass_fds=(git.descriptor,),
    )
    _require_held_executable(git, label="Git client")
    return result


def _validate_git_repo(
    git: HeldExecutable,
    repo_value: str | os.PathLike[str],
    *,
    expected_commit: str,
    expected_tree: str | None,
    label: str,
) -> tuple[Path, dict[str, str]]:
    repo = _direct_path(repo_value, label)
    if not repo.is_dir():
        raise ValueError(f"{label} is not a directory")
    commit = _git_sha(expected_commit, f"{label} commit")
    head = _git(git, repo, "rev-parse", "HEAD").stdout.decode().strip()
    tree = _git(git, repo, "rev-parse", "HEAD^{tree}").stdout.decode().strip()
    if head != commit:
        raise ValueError(f"{label} HEAD differs from the expected commit")
    _git_sha(tree, f"{label} tree")
    if expected_tree is not None and tree != _git_sha(
            expected_tree, f"expected {label} tree"):
        raise ValueError(f"{label} tree differs from the expected tree")
    if _git(
            git, repo, "status", "--porcelain=v1", "--untracked-files=all",
    ).stdout:
        raise ValueError(f"{label} must be clean")
    return repo, {"commit": commit, "tree": tree}


def _git_blob(
    git: HeldExecutable,
    repo: Path,
    commit: str,
    relative: str,
) -> tuple[bytes, str]:
    blob = _git(
        git, repo, "rev-parse", f"{commit}:{relative}").stdout.decode().strip()
    _git_sha(blob, f"Git blob for {relative}")
    payload = _git(git, repo, "show", f"{commit}:{relative}").stdout
    return payload, blob


def _copy_held(
    source: Path,
    destination: Path,
    *,
    label: str,
    expected_payload: bytes | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    source = _direct_path(source, label)
    descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        identity = _identity(before)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 \
                or _identity(os.lstat(source)) != identity:
            raise ValueError(f"{label} must be a direct singly linked file")
        digest = _hash_descriptor(descriptor, before.st_size)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"{label} digest differs from the hash lock")
        if expected_payload is not None:
            if len(expected_payload) != before.st_size \
                    or hashlib.sha256(expected_payload).hexdigest() != digest:
                raise ValueError(f"{label} differs from its committed Git blob")
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        output = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        try:
            offset = 0
            while offset < before.st_size:
                chunk = os.pread(
                    descriptor,
                    min(8 * 1024 * 1024, before.st_size - offset),
                    offset,
                )
                if not chunk:
                    raise ValueError(f"{label} ended while being copied")
                view = memoryview(chunk)
                while view:
                    written = os.write(output, view)
                    if written <= 0:
                        raise OSError(f"short write while copying {label}")
                    view = view[written:]
                offset += len(chunk)
            os.fchmod(output, 0o444)
            os.fsync(output)
        finally:
            os.close(output)
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(os.lstat(source)) != identity:
            raise ValueError(f"{label} changed while being copied")
        copied = _regular_binding(
            destination,
            label=f"staged {label}",
            reported_path=destination.name,
            sealed=True,
        )
        if copied["byte_length"] != before.st_size \
                or copied["sha256"] != digest:
            raise ValueError(f"staged {label} differs from its source")
        return copied
    finally:
        os.close(descriptor)


def _normalize_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).casefold()


def parse_hash_lock(payload: bytes) -> dict[tuple[str, str], str]:
    """Parse an exact one-wheel-per-pin pip --require-hashes lock."""
    if b"\x00" in payload or b"\r" in payload or not payload.endswith(b"\n"):
        raise ValueError("requirements lock must be LF-terminated UTF-8 text")
    text = payload.decode("utf-8")
    logical: list[str] = []
    pending = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        pending = f"{pending} {stripped}".strip()
        if pending.endswith("\\"):
            pending = pending[:-1].rstrip()
            continue
        logical.append(pending)
        pending = ""
    if pending:
        raise ValueError("requirements lock has an unterminated continuation")
    if not logical:
        raise ValueError("requirements lock is empty")
    result: dict[tuple[str, str], str] = {}
    for line in logical:
        tokens = shlex.split(line, comments=False, posix=True)
        if len(tokens) != 2:
            raise ValueError("each lock entry must contain one pin and one hash")
        match = REQUIREMENT_RE.fullmatch(tokens[0])
        hash_match = HASH_TOKEN_RE.fullmatch(tokens[1])
        if match is None or hash_match is None:
            raise ValueError("requirements must be exact pins with one SHA-256 hash")
        name = _normalize_name(match.group(1))
        version = match.group(2)
        if any(token in name for token in GPU_TOKENS):
            raise ValueError(f"GPU package is forbidden in the CPU lock: {name}")
        key = (name, version)
        if key in result:
            raise ValueError(f"requirements lock repeats {name}=={version}")
        result[key] = hash_match.group(1)
    return result


def _wheel_identity(filename: str) -> tuple[str, str]:
    if not filename.endswith(".whl") or "/" in filename or "\\" in filename:
        raise ValueError(f"invalid wheel filename: {filename}")
    parts = filename[:-4].split("-")
    if len(parts) < 5 or not parts[0] or not parts[1]:
        raise ValueError(f"invalid wheel filename: {filename}")
    return _normalize_name(parts[0]), parts[1]


def validate_wheelhouse(
    wheelhouse_value: str | os.PathLike[str],
    lock: Mapping[tuple[str, str], str],
) -> tuple[Path, list[dict[str, Any]]]:
    wheelhouse = _direct_path(wheelhouse_value, "wheelhouse")
    if not wheelhouse.is_dir():
        raise ValueError("wheelhouse is not a directory")
    before = _identity(os.lstat(wheelhouse))
    entries = sorted(wheelhouse.iterdir(), key=lambda path: path.name)
    if not entries:
        raise ValueError("wheelhouse is empty")
    inventory: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for path in entries:
        if path.parent != wheelhouse or path.name in {".", ".."}:
            raise ValueError("wheelhouse entry is not direct")
        key = _wheel_identity(path.name)
        if key not in lock:
            raise ValueError(f"wheel is not authorized by the hash lock: {path.name}")
        if key in seen:
            raise ValueError(f"wheelhouse repeats a locked distribution: {path.name}")
        seen.add(key)
        binding = _regular_binding(path, label=f"wheel {path.name}")
        if binding["sha256"] != lock[key]:
            raise ValueError(f"wheel digest differs from the lock: {path.name}")
        inventory.append({
            "filename": path.name,
            "name": key[0],
            "version": key[1],
            "byte_length": binding["byte_length"],
            "sha256": binding["sha256"],
        })
    if seen != set(lock):
        missing = sorted(set(lock) - seen)
        raise ValueError(f"wheelhouse is missing locked distributions: {missing}")
    if _identity(os.lstat(wheelhouse)) != before \
            or sorted(path.name for path in wheelhouse.iterdir()) != \
            [path.name for path in entries]:
        raise ValueError("wheelhouse changed during validation")
    return wheelhouse, inventory


def _llama_tree_entries(
    git: HeldExecutable,
    repo: Path,
    commit: str,
) -> list[dict[str, str]]:
    raw = _git(
        git, repo, "ls-tree", "-r", "-z", "--full-tree", commit, "--",
        *LLAMA_ROOTS,
    ).stdout
    entries: list[dict[str, str]] = []
    for record in raw.split(b"\x00"):
        if not record:
            continue
        metadata, separator, path_raw = record.partition(b"\t")
        if not separator:
            raise ValueError("llama.cpp tree record is malformed")
        mode, kind, blob = metadata.decode("ascii").split()
        relative = path_raw.decode("utf-8")
        pure = PurePosixPath(relative)
        if pure.as_posix() != relative or pure.is_absolute() \
                or any(part in {"", ".", ".."} for part in pure.parts):
            raise ValueError("llama.cpp tree contains a non-canonical path")
        if any(part in EXCLUDED_LLAMA_PARTS for part in pure.parts):
            continue
        if kind != "blob" or mode not in {"100644", "100755"}:
            raise ValueError(f"llama.cpp closure contains a non-file: {relative}")
        _git_sha(blob, f"llama.cpp blob for {relative}")
        entries.append({"path": relative, "mode": mode, "blob": blob})
    paths = {entry["path"] for entry in entries}
    for root in LLAMA_ROOTS:
        if root.endswith(".py"):
            present = root in paths
        else:
            present = any(path.startswith(f"{root}/") for path in paths)
        if not present:
            raise ValueError(f"llama.cpp closure root is empty: {root}")
    if len(paths) != len(entries):
        raise ValueError("llama.cpp closure repeats a path")
    return sorted(entries, key=lambda entry: entry["path"])


def stage_llama_closure(
    git: HeldExecutable,
    repo: Path,
    *,
    commit: str,
    destination: Path,
    expected_file_count: int,
    expected_byte_length: int,
) -> dict[str, Any]:
    entries = _llama_tree_entries(git, repo, commit)
    if len(entries) != expected_file_count:
        raise ValueError("llama.cpp closure file count differs from expectation")
    inventory: list[dict[str, Any]] = []
    total = 0
    for entry in entries:
        relative = entry["path"]
        payload, blob = _git_blob(git, repo, commit, relative)
        if blob != entry["blob"]:
            raise ValueError(f"llama.cpp blob identity drifted: {relative}")
        source = _direct_path(repo / relative, f"llama.cpp source {relative}")
        copied = _copy_held(
            source,
            destination / relative,
            label=f"llama.cpp source {relative}",
            expected_payload=payload,
        )
        total += copied["byte_length"]
        inventory.append({
            "path": relative,
            "git_blob": blob,
            "byte_length": copied["byte_length"],
            "sha256": copied["sha256"],
        })
    if total != expected_byte_length:
        raise ValueError("llama.cpp closure byte length differs from expectation")
    return {
        "roots": list(LLAMA_ROOTS),
        "excluded_path_components": sorted(EXCLUDED_LLAMA_PARTS),
        "file_count": len(inventory),
        "byte_length": total,
        "inventory_sha256": canonical_sha256(inventory),
        "_files": inventory,
    }


def _stage_implementation_source(
    git: HeldExecutable,
    repo: Path,
    *,
    commit: str,
    relative: str,
    destination: Path,
) -> dict[str, Any]:
    payload, blob = _git_blob(git, repo, commit, relative)
    source = _direct_path(repo / relative, f"implementation source {relative}")
    copied = _copy_held(
        source,
        destination,
        label=f"implementation source {relative}",
        expected_payload=payload,
    )
    return {
        "git_blob": blob,
        "byte_length": copied["byte_length"],
        "sha256": copied["sha256"],
    }


def _seal_directories(root: Path) -> None:
    directories = [root, *(path for path in root.rglob("*") if path.is_dir())]
    for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        observed = os.lstat(path)
        if not stat.S_ISDIR(observed.st_mode):
            raise ValueError(f"build context contains a non-directory: {path}")
        os.chmod(path, 0o555)


def _context_inventory(root: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        observed = os.lstat(path)
        relative = path.relative_to(root).as_posix()
        if stat.S_ISDIR(observed.st_mode):
            if stat.S_IMODE(observed.st_mode) != 0o555:
                raise ValueError("build-context directory is not sealed")
            continue
        if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 \
                or stat.S_IMODE(observed.st_mode) != 0o444:
            raise ValueError(f"build context contains an unsealed object: {relative}")
        result.append({
            "path": relative,
            "byte_length": observed.st_size,
            "sha256": _regular_binding(path, label=relative)["sha256"],
        })
    return result


def build_docker_arguments(
    *,
    docker_executable: Path,
    docker_host: str,
    base_image_id: str,
    context: Path,
    iidfile: Path,
) -> list[str]:
    return [
        str(docker_executable),
        "--host", docker_host,
        "build",
        "--force-rm",
        "--network=none",
        "--pull=false",
        "--no-cache",
        "--platform=linux/amd64",
        "--build-arg", f"PYTHON_BASE_IMAGE={base_image_id}",
        "--iidfile", str(iidfile),
        "--file", str(context / "Dockerfile"),
        str(context),
    ]


def _terminate(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if process.poll() is None:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("process leader could not be reaped") from error


def _run_bounded_build(
    command: Sequence[str],
    *,
    environment: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
    max_log_bytes: int,
    timeout_seconds: int,
    pass_fds: Sequence[int] = (),
) -> int:
    stdout_handle = stdout_path.open("xb")
    stderr_handle = stderr_path.open("xb")
    handles = {"stdout": stdout_handle, "stderr": stderr_handle}
    counts = {"stdout": 0, "stderr": 0}
    selector = selectors.DefaultSelector()
    process: subprocess.Popen[bytes] | None = None
    try:
        process = subprocess.Popen(
            list(command),
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
            pass_fds=tuple(pass_fds),
            start_new_session=True,
        )
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("Docker build pipes were not created")
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        deadline = time.monotonic() + timeout_seconds
        while selector.get_map() or process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate(process)
                raise TimeoutError("Docker build exceeded its timeout")
            if not selector.get_map():
                try:
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    _terminate(process)
                    raise TimeoutError(
                        "Docker build exceeded its timeout") from None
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
                    counts[stream] += min(available, len(chunk))
                if len(chunk) > available:
                    _terminate(process)
                    raise ValueError(f"Docker build {stream} exceeded its log cap")
        remaining = deadline - time.monotonic()
        if remaining <= 0 and process.poll() is None:
            _terminate(process)
            raise TimeoutError("Docker build exceeded its timeout")
        try:
            return_code = process.wait(timeout=max(0.001, remaining))
        except subprocess.TimeoutExpired:
            _terminate(process)
            raise TimeoutError("Docker build exceeded its timeout") from None
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o444)
        if return_code != 0:
            details: list[str] = []
            for path in (stderr_path, stdout_path):
                with path.open("rb") as handle:
                    handle.seek(max(0, path.stat().st_size - 4096))
                    detail = handle.read().decode("utf-8", errors="replace").strip()
                    if detail:
                        details.append(detail)
                        break
            suffix = f": {details[0]}" if details else ""
            raise ValueError(f"Docker build exited {return_code}{suffix}")
        return return_code
    except BaseException:
        if process is not None:
            _terminate(process)
        raise
    finally:
        selector.close()
        stdout_handle.close()
        stderr_handle.close()


def _docker_environment(scratch: Path) -> dict[str, str]:
    config = scratch / "docker-config"
    config.mkdir(mode=0o700)
    return {
        "DOCKER_BUILDKIT": "0",
        "DOCKER_CONFIG": str(config),
        "HOME": "/nonexistent",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
    }


def _docker(
    docker: HeldExecutable,
    socket: BoundSocket,
    arguments: Sequence[str],
    *,
    environment: Mapping[str, str],
    check: bool = True,
    timeout: int = 300,
) -> subprocess.CompletedProcess[bytes]:
    _require_bound_socket(socket)
    result = _capture(
        [docker.execution_path, "--host", socket.uri, *arguments],
        environment=environment,
        check=check,
        timeout=timeout,
        pass_fds=(docker.descriptor,),
    )
    _require_bound_socket(socket)
    if _identity(os.fstat(docker.descriptor)) != docker.identity:
        raise ValueError("held Docker client changed during execution")
    return result


def _inspect_docker_runtime(
    docker: HeldExecutable,
    socket: BoundSocket,
    *,
    environment: Mapping[str, str],
    expected_runc: Mapping[str, Any],
) -> dict[str, Any]:
    client_result = _docker(
        docker,
        socket,
        ["version", "--format", "{{json .Client}}"],
        environment=environment,
        timeout=30,
    )
    info_result = _docker(
        docker,
        socket,
        ["info", "--format", "{{json .}}"],
        environment=environment,
        timeout=30,
    )
    client = json.loads(client_result.stdout)
    server = json.loads(info_result.stdout)
    if not isinstance(client, Mapping) or not isinstance(server, Mapping):
        raise ValueError("Docker client/server inspection is invalid")
    runtimes = server.get("Runtimes")
    runc = runtimes.get("runc") if isinstance(runtimes, Mapping) else None
    security = server.get("SecurityOptions")
    runc_commit = server.get("RuncCommit")
    runc_id = runc_commit.get("ID") \
        if isinstance(runc_commit, Mapping) else None
    runc_expected = runc_commit.get("Expected") \
        if isinstance(runc_commit, Mapping) else None
    if runc_expected == "":
        runc_expected = None
    held_runc_version = expected_runc.get("version")
    held_runc_commit = expected_runc.get("commit")
    required_security = {
        "name=seccomp,profile=builtin",
        "name=cgroupns",
    }
    if not isinstance(client.get("Version"), str) or not client["Version"] \
            or not isinstance(server.get("ID"), str) or not server["ID"] \
            or not isinstance(server.get("ServerVersion"), str) \
            or not server["ServerVersion"] \
            or server.get("OSType") != "linux" \
            or server.get("Architecture") != "x86_64" \
            or server.get("DefaultRuntime") != "runc" \
            or not isinstance(runc, Mapping) or runc.get("path") != "runc" \
            or not isinstance(held_runc_version, str) \
            or not held_runc_version \
            or not isinstance(held_runc_commit, str) \
            or not held_runc_commit \
            or runc_id != held_runc_commit \
            or runc_expected is not None and runc_expected not in {
                held_runc_commit,
                held_runc_version,
                f"v{held_runc_version}",
            } \
            or server.get("PidsLimit") is not True \
            or not isinstance(security, list) \
            or not all(isinstance(item, str) for item in security) \
            or not required_security.issubset(set(security)):
        raise ValueError("Docker server/runtime boundary drifted")
    return {
        "client_version": client["Version"],
        "client_api_version": client.get("ApiVersion"),
        "server_id": server["ID"],
        "server_version": server["ServerVersion"],
        "os": "linux",
        "architecture": "x86_64",
        "default_runtime": "runc",
        "runc_path": "runc",
        "runc_commit": {
            "id": runc_id,
            "expected": runc_expected,
        },
        "pids_limit": True,
        "cgroup_driver": server.get("CgroupDriver"),
        "cgroup_version": server.get("CgroupVersion"),
        "security_options": sorted(security),
    }


def _inspect_image(
    docker: HeldExecutable,
    socket: BoundSocket,
    image_id: str,
    *,
    environment: Mapping[str, str],
    final: bool,
) -> tuple[dict[str, Any], str]:
    result = _docker(
        docker,
        socket,
        ["image", "inspect", image_id],
        environment=environment,
    )
    value = json.loads(result.stdout)
    if not isinstance(value, list) or len(value) != 1 \
            or not isinstance(value[0], dict):
        raise ValueError("Docker image inspection returned invalid JSON")
    inspect = value[0]
    if inspect.get("Id") != image_id or inspect.get("Os") != "linux" \
            or inspect.get("Architecture") != "amd64":
        raise ValueError("Docker image identity/platform drifted")
    if final:
        config = inspect.get("Config")
        if not isinstance(config, Mapping):
            raise ValueError("conversion image configuration is absent")
        environment_value = config.get("Env")
        observed_environment: dict[str, str] = {}
        if not isinstance(environment_value, list):
            raise ValueError("conversion image environment is invalid")
        for item in environment_value:
            if not isinstance(item, str) or "=" not in item:
                raise ValueError("conversion image environment entry is invalid")
            key, content = item.split("=", 1)
            if not key or key in observed_environment:
                raise ValueError("conversion image environment repeats a key")
            observed_environment[key] = content
        if observed_environment != EXPECTED_IMAGE_ENVIRONMENT \
                or config.get("User") != "65532:65532" \
                or config.get("WorkingDir") != "/opt/cmodels/llama.cpp" \
                or config.get("Entrypoint") != [
                    "/usr/local/bin/python3",
                    "/opt/cmodels/conversion_worker.py",
                ] \
                or config.get("Cmd") not in (None, []):
            raise ValueError("conversion image configuration drifted")
    return inspect, canonical_sha256(inspect)


def _local_image_ids(
    docker: HeldExecutable,
    socket: BoundSocket,
    *,
    environment: Mapping[str, str],
) -> set[str]:
    result = _docker(
        docker,
        socket,
        ["image", "ls", "--all", "--no-trunc", "--quiet"],
        environment=environment,
    )
    image_ids: set[str] = set()
    for raw in result.stdout.decode("ascii").splitlines():
        image_id = raw.strip()
        if not image_id:
            continue
        image_ids.add(_image_id(image_id, "local image inventory entry"))
    return image_ids


def _seal_image_id_file(path: Path) -> str:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        held = os.fstat(descriptor)
        if not stat.S_ISREG(held.st_mode) or held.st_nlink != 1 \
                or _identity(os.lstat(path)) != _identity(held) \
                or not 1 <= held.st_size <= 256:
            raise ValueError("Docker iidfile is not a direct bounded regular file")
        os.fchmod(descriptor, 0o444)
        os.fsync(descriptor)
        sealed = os.fstat(descriptor)
        if stat.S_IMODE(sealed.st_mode) != 0o444 \
                or _identity(os.lstat(path)) != _identity(sealed):
            raise ValueError("Docker iidfile could not be sealed")
        payload = os.pread(descriptor, sealed.st_size, 0)
        if len(payload) != sealed.st_size:
            raise ValueError("Docker iidfile ended while held")
        if _identity(os.fstat(descriptor)) != _identity(sealed) \
                or _identity(os.lstat(path)) != _identity(sealed):
            raise ValueError("Docker iidfile changed while held")
    finally:
        os.close(descriptor)
    try:
        text = payload.decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError("Docker iidfile is not ASCII") from error
    if text.endswith("\n"):
        text = text[:-1]
    if IMAGE_ID_RE.fullmatch(text) is None:
        raise ValueError("Docker iidfile contains an invalid image ID")
    return text


def _remove_exact_unpublished_image_held(
    docker: HeldExecutable,
    socket: BoundSocket,
    *,
    environment: Mapping[str, str],
    image_id: str,
    expected_inspect_sha256: str | None,
    expected_server: Mapping[str, Any],
    expected_runc: Mapping[str, Any],
) -> bool:
    """Remove an untagged exact image only while every held binding is stable."""
    exact_id = _image_id(image_id, "unpublished image")
    if _inspect_docker_runtime(
            docker,
            socket,
            environment=environment,
            expected_runc=expected_runc,
    ) != expected_server:
        raise RuntimeError("Docker server changed before image cleanup")
    if exact_id not in _local_image_ids(
            docker, socket, environment=environment):
        return False
    inspect, inspect_sha256 = _inspect_image(
        docker,
        socket,
        exact_id,
        environment=environment,
        final=False,
    )
    if expected_inspect_sha256 is not None \
            and inspect_sha256 != _sha256(
                expected_inspect_sha256, "expected unpublished image inspect"):
        raise RuntimeError("unpublished image identity changed before cleanup")
    if inspect.get("RepoTags") not in (None, []) \
            or inspect.get("RepoDigests") not in (None, []):
        raise RuntimeError("refusing to remove a tagged unpublished image")
    containers = _docker(
        docker,
        socket,
        [
            "container", "ls", "--all", "--no-trunc", "--quiet",
            "--filter", f"ancestor={exact_id}",
        ],
        environment=environment,
    ).stdout.decode("ascii").splitlines()
    if containers or any(CONTAINER_ID_RE.fullmatch(item.strip()) is None
                         for item in containers):
        raise RuntimeError("refusing to remove an image used by a container")
    removal_error: BaseException | None = None
    try:
        _docker(
            docker,
            socket,
            ["image", "rm", exact_id],
            environment=environment,
        )
    except BaseException as error:
        removal_error = error
    try:
        remaining = _local_image_ids(
            docker, socket, environment=environment)
    except BaseException as reconcile_error:
        if removal_error is not None:
            removal_error.add_note(
                f"image absence reconciliation also failed: {reconcile_error}")
            raise removal_error
        raise RuntimeError(
            "unpublished image absence could not be proven") from reconcile_error
    if exact_id in remaining:
        if removal_error is not None:
            removal_error.add_note("unpublished image residue remains")
            raise removal_error
        raise RuntimeError("unpublished image remains after cleanup")
    if _inspect_docker_runtime(
            docker,
            socket,
            environment=environment,
            expected_runc=expected_runc,
    ) != expected_server:
        raise RuntimeError("Docker server changed during image cleanup")
    return True


def _remove_exact_unpublished_image(
    *,
    docker_path: Path,
    socket_path: Path,
    environment: Mapping[str, str],
    image_id: str,
    expected_inspect_sha256: str | None,
    expected_server: Mapping[str, Any],
    runc: HeldExecutable,
    expected_runc: Mapping[str, Any],
) -> bool:
    _validate_docker_trust_roots(docker_path, socket_path)
    _require_held_executable(runc, label="runc executable")
    with _hold_executable(docker_path, label="Docker cleanup client") as docker:
        socket = _bind_socket(socket_path)
        return _remove_exact_unpublished_image_held(
            docker,
            socket,
            environment=environment,
            image_id=image_id,
            expected_inspect_sha256=expected_inspect_sha256,
            expected_server=expected_server,
            expected_runc=expected_runc,
        )


def _inspect_named_container(
    docker: HeldExecutable,
    socket: BoundSocket,
    name: str,
    *,
    environment: Mapping[str, str],
) -> dict[str, Any] | None:
    inspected = _docker(
        docker,
        socket,
        ["container", "inspect", name],
        environment=environment,
        check=False,
    )
    if inspected.returncode == 0:
        value = json.loads(inspected.stdout)
        if not isinstance(value, list) or len(value) != 1 \
                or not isinstance(value[0], dict) \
                or value[0].get("Name") != f"/{name}" \
                or CONTAINER_ID_RE.fullmatch(str(value[0].get("Id"))) is None:
            raise RuntimeError("named container inspection is malformed")
        return value[0]
    listed = _docker(
        docker,
        socket,
        [
            "container", "ls", "--all", "--no-trunc", "--quiet",
            "--filter", f"name=^/{name}$",
        ],
        environment=environment,
    )
    ids = [line.strip() for line in listed.stdout.decode("ascii").splitlines()
           if line.strip()]
    if ids:
        raise RuntimeError("named container absence could not be proven")
    return None


def _inspect_container_id(
    docker: HeldExecutable,
    socket: BoundSocket,
    container_id: str,
    *,
    environment: Mapping[str, str],
) -> dict[str, Any] | None:
    if CONTAINER_ID_RE.fullmatch(container_id) is None:
        raise ValueError("container ID must be exact and full-length")
    inspected = _docker(
        docker,
        socket,
        ["container", "inspect", container_id],
        environment=environment,
        check=False,
    )
    if inspected.returncode == 0:
        value = json.loads(inspected.stdout)
        if not isinstance(value, list) or len(value) != 1 \
                or not isinstance(value[0], dict) \
                or value[0].get("Id") != container_id:
            raise RuntimeError("exact container inspection is malformed")
        return value[0]
    listed = _docker(
        docker,
        socket,
        [
            "container", "ls", "--all", "--no-trunc", "--quiet",
            "--filter", f"id={container_id}",
        ],
        environment=environment,
    )
    ids = [line.strip() for line in listed.stdout.decode("ascii").splitlines()
           if line.strip()]
    if ids:
        raise RuntimeError("exact container absence could not be proven")
    return None


def _require_owned_extraction_container(
    inspected: Mapping[str, Any],
    *,
    name: str,
    owner: str,
    image_id: str,
    known_id: str | None,
) -> str:
    container_id = str(inspected.get("Id"))
    labels = inspected.get("Config", {}).get("Labels") \
        if isinstance(inspected.get("Config"), Mapping) else None
    state = inspected.get("State")
    if inspected.get("Name") != f"/{name}" \
            or CONTAINER_ID_RE.fullmatch(container_id) is None \
            or known_id is not None and container_id != known_id \
            or inspected.get("Image") != image_id \
            or not isinstance(labels, Mapping) \
            or labels.get(EXTRACTION_OWNER_LABEL) != owner \
            or not isinstance(state, Mapping) \
            or state.get("Status") != "created":
        raise RuntimeError("refusing to remove a replacement extraction container")
    return container_id


def _reconcile_extraction_container(
    docker: HeldExecutable,
    socket: BoundSocket,
    *,
    environment: Mapping[str, str],
    name: str,
    owner: str,
    image_id: str,
    known_id: str | None,
    completion_known: bool,
) -> None:
    deadline = time.monotonic() + UNKNOWN_CREATE_OBSERVATION_SECONDS
    while True:
        inspected = _inspect_named_container(
            docker, socket, name, environment=environment)
        if inspected is not None:
            break
        if completion_known:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                "Docker create completion is unreconciled; a delayed "
                f"extraction container may remain under reserved name {name} "
                f"with expected label {EXTRACTION_OWNER_LABEL}={owner}")
        time.sleep(min(UNKNOWN_CREATE_POLL_SECONDS, remaining))
    container_id = _require_owned_extraction_container(
        inspected,
        name=name,
        owner=owner,
        image_id=image_id,
        known_id=known_id,
    )
    removal_error: BaseException | None = None
    try:
        _docker(
            docker,
            socket,
            ["rm", "--force", container_id],
            environment=environment,
        )
    except BaseException as error:
        removal_error = error
    try:
        remaining_id = _inspect_container_id(
            docker, socket, container_id, environment=environment)
        remaining_name = _inspect_named_container(
            docker, socket, name, environment=environment)
    except BaseException as reconcile_error:
        if removal_error is not None:
            removal_error.add_note(
                f"container absence reconciliation also failed: {reconcile_error}")
            raise removal_error
        raise RuntimeError(
            "extraction container absence could not be proven") from reconcile_error
    if remaining_id is None and remaining_name is None:
        return
    if removal_error is not None:
        removal_error.add_note("owned extraction container residue remains")
        raise removal_error
    raise RuntimeError("owned extraction container residue remains")


def _extract_runtime_manifest(
    docker: HeldExecutable,
    socket: BoundSocket,
    image_id: str,
    destination: Path,
    llama_inventory_destination: Path,
    *,
    environment: Mapping[str, str],
) -> None:
    name = f"cmodels-conversion-image-inspect-{secrets.token_hex(12)}"
    owner = secrets.token_hex(24)
    if _inspect_named_container(
            docker, socket, name, environment=environment) is not None:
        raise RuntimeError("random extraction container name is already in use")
    created_id: str | None = None
    create_attempted = False
    create_completion_known = False
    primary_error: BaseException | None = None
    try:
        create_attempted = True
        created = _docker(
            docker,
            socket,
            [
                "create", "--name", name,
                "--label", f"{EXTRACTION_OWNER_LABEL}={owner}",
                "--pull=never", "--network", "none",
                "--entrypoint", "/bin/false", image_id,
            ],
            environment=environment,
        )
        create_completion_known = True
        created_id_text = created.stdout.decode("ascii").strip()
        if CONTAINER_ID_RE.fullmatch(created_id_text) is None:
            raise ValueError("Docker create returned an invalid container ID")
        created_id = created_id_text
        inspected = _inspect_named_container(
            docker, socket, name, environment=environment)
        if inspected is None:
            raise RuntimeError("manifest extraction container disappeared")
        _require_owned_extraction_container(
            inspected,
            name=name,
            owner=owner,
            image_id=image_id,
            known_id=created_id,
        )
        _docker(
            docker,
            socket,
            ["cp", f"{created_id}:{RUNTIME_MANIFEST_PATH}", str(destination)],
            environment=environment,
        )
        _docker(
            docker,
            socket,
            [
                "cp",
                f"{created_id}:{LLAMA_INVENTORY_PATH}",
                str(llama_inventory_destination),
            ],
            environment=environment,
        )
    except BaseException as error:
        primary_error = error
    cleanup_error: BaseException | None = None
    if create_attempted:
        try:
            _reconcile_extraction_container(
                docker,
                socket,
                environment=environment,
                name=name,
                owner=owner,
                image_id=image_id,
                known_id=created_id,
                completion_known=create_completion_known,
            )
        except BaseException as error:
            cleanup_error = error
    if primary_error is not None:
        if cleanup_error is not None:
            primary_error.add_note(
                f"manifest extraction cleanup also failed: {cleanup_error}")
        raise primary_error
    if cleanup_error is not None:
        raise cleanup_error


def _validate_runtime_manifest(
    path: Path,
    *,
    staged_worker: Mapping[str, Any],
    staged_lock: Mapping[str, Any],
    llama_inventory_binding: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    raw, binding = _read_held_regular(
        path,
        label="extracted runtime manifest",
        reported_path=RUNTIME_MANIFEST_PATH,
        sealed=True,
    )
    value = json.loads(raw)
    if not isinstance(value, dict) or raw != canonical_bytes(value, pretty=True):
        raise ValueError("runtime manifest is not canonical pretty JSON")
    expected_keys = {
        "schema", "non_authoritative", "python", "worker",
        "requirements_lock", "llama_cpp_inventory", "package_inventory",
        "shared_library_inventory", "cpu_only", *FALSE_FIELDS,
        "manifest_sha256",
    }
    if set(value) != expected_keys or value.get("schema") != RUNTIME_SCHEMA \
            or value.get("non_authoritative") is not True:
        raise ValueError("runtime manifest schema or fields drifted")
    for field in FALSE_FIELDS:
        if value.get(field) is not False:
            raise ValueError(f"runtime manifest {field} must be false")
    body = dict(value)
    self_digest = body.pop("manifest_sha256", None)
    if self_digest != canonical_sha256(body):
        raise ValueError("runtime manifest self-digest mismatch")
    worker = value.get("worker")
    lock = value.get("requirements_lock")
    llama_inventory = value.get("llama_cpp_inventory")
    if not isinstance(worker, Mapping) or not isinstance(lock, Mapping) \
            or not isinstance(llama_inventory, Mapping) \
            or worker.get("path") != "/opt/cmodels/conversion_worker.py" \
            or lock.get("path") != "/opt/cmodels/requirements-cpu.lock" \
            or worker.get("byte_length") != staged_worker["byte_length"] \
            or worker.get("sha256") != staged_worker["sha256"] \
            or lock.get("byte_length") != staged_lock["byte_length"] \
            or lock.get("sha256") != staged_lock["sha256"] \
            or llama_inventory.get("path") != LLAMA_INVENTORY_PATH \
            or llama_inventory.get("byte_length") != \
            llama_inventory_binding["byte_length"] \
            or llama_inventory.get("sha256") != \
            llama_inventory_binding["sha256"]:
        raise ValueError("runtime manifest source bindings drifted")
    cpu = value.get("cpu_only")
    if not isinstance(cpu, Mapping) or set(cpu) != {
            "torch_version", "torch_cuda_version", "torch_cuda_available",
            "torch_cuda_built", "rejected_packages", "rejected_libraries",
            "rejected_elf_gpu_references",
    } \
            or cpu.get("torch_cuda_version") is not None \
            or cpu.get("torch_cuda_available") is not False \
            or cpu.get("torch_cuda_built") is not False \
            or cpu.get("rejected_packages") != [] \
            or cpu.get("rejected_libraries") != [] \
            or cpu.get("rejected_elf_gpu_references") != []:
        raise ValueError("runtime manifest is not CPU-only")
    return value, binding, raw


def _validate_embedded_llama_inventory(
    path: Path,
    *,
    expected_files: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    raw, binding = _read_held_regular(
        path,
        label="embedded llama.cpp inventory",
        reported_path=LLAMA_INVENTORY_PATH,
        sealed=True,
    )
    value = json.loads(raw)
    if not isinstance(value, Mapping) or raw != canonical_bytes(value, pretty=True) \
            or set(value) != {"schema", "root", "entries"} \
            or value.get("schema") != \
            "llama-cpp-conversion-closure-inventory-v1" \
            or value.get("root") != "/opt/cmodels/llama.cpp" \
            or not isinstance(value.get("entries"), list):
        raise ValueError("embedded llama.cpp inventory is invalid")
    observed_files: list[dict[str, Any]] = []
    observed_paths: set[str] = set()
    for entry in value["entries"]:
        if not isinstance(entry, Mapping) or not isinstance(
                entry.get("path"), str) or entry["path"] in observed_paths:
            raise ValueError("embedded llama.cpp inventory repeats a path")
        observed_paths.add(entry["path"])
        if entry.get("type") == "directory":
            if set(entry) != {"path", "type"}:
                raise ValueError("embedded llama.cpp directory entry drifted")
            continue
        if entry.get("type") != "file" or set(entry) != {
                "path", "type", "byte_length", "sha256"}:
            raise ValueError("embedded llama.cpp file entry drifted")
        observed_files.append(dict(entry))
    expected = [{
        "path": entry["path"],
        "type": "file",
        "byte_length": entry["byte_length"],
        "sha256": entry["sha256"],
    } for entry in expected_files]
    if observed_files != expected:
        raise ValueError("embedded llama.cpp inventory differs from staged closure")
    return binding


def _perform_docker_build(
    *,
    runc: HeldExecutable,
    expected_runc: Mapping[str, Any],
    docker_path: Path,
    socket_path: Path,
    docker_environment: Mapping[str, str],
    base_image_id: str,
    context: Path,
    iidfile: Path,
    stdout_path: Path,
    stderr_path: Path,
    extracted_manifest: Path,
    extracted_llama_inventory: Path,
    expected_llama_files: Sequence[Mapping[str, Any]],
    staged_worker: Mapping[str, Any],
    staged_lock: Mapping[str, Any],
    max_build_log_bytes: int,
    build_timeout_seconds: int,
) -> dict[str, Any]:
    _require_held_executable(runc, label="runc executable")
    with _hold_executable(docker_path, label="Docker client") as docker:
        socket = _bind_socket(socket_path)
        runtime_before = _inspect_docker_runtime(
            docker,
            socket,
            environment=docker_environment,
            expected_runc=expected_runc,
        )
        base_inspect, base_inspect_sha = _inspect_image(
            docker,
            socket,
            base_image_id,
            environment=docker_environment,
            final=False,
        )
        image_ids_before = _local_image_ids(
            docker, socket, environment=docker_environment)
        build_command = build_docker_arguments(
            docker_executable=Path(docker.execution_path),
            docker_host=socket.uri,
            base_image_id=base_image_id,
            context=context,
            iidfile=iidfile,
        )
        image_id: str | None = None
        image_inspect_sha: str | None = None
        image_created_by_build = False
        try:
            _require_bound_socket(socket)
            _run_bounded_build(
                build_command,
                environment=docker_environment,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                max_log_bytes=max_build_log_bytes,
                timeout_seconds=build_timeout_seconds,
                pass_fds=(docker.descriptor,),
            )
            _require_bound_socket(socket)
            if _identity(os.fstat(docker.descriptor)) != docker.identity:
                raise ValueError("held Docker client changed during image build")
            image_id = _seal_image_id_file(iidfile)
            image_created_by_build = image_id not in image_ids_before
            if not image_created_by_build:
                raise ValueError("built image ID existed before this build")
            image_inspect, image_inspect_sha = _inspect_image(
                docker,
                socket,
                image_id,
                environment=docker_environment,
                final=True,
            )
            _extract_runtime_manifest(
                docker,
                socket,
                image_id,
                extracted_manifest,
                extracted_llama_inventory,
                environment=docker_environment,
            )
            llama_inventory_binding = _validate_embedded_llama_inventory(
                extracted_llama_inventory,
                expected_files=expected_llama_files,
            )
            runtime_manifest, runtime_binding, runtime_manifest_payload = \
                _validate_runtime_manifest(
                extracted_manifest,
                staged_worker=staged_worker,
                staged_lock=staged_lock,
                llama_inventory_binding=llama_inventory_binding,
            )
            runtime_after = _inspect_docker_runtime(
                docker,
                socket,
                environment=docker_environment,
                expected_runc=expected_runc,
            )
            if runtime_after != runtime_before:
                raise ValueError("Docker server/runtime changed during image build")
            _require_held_executable(runc, label="runc executable")
            return {
                "docker_client": dict(docker.binding),
                "docker_socket": dict(socket.binding),
                "docker_server": runtime_before,
                "build_command": build_command,
                "base_inspect": base_inspect,
                "base_inspect_sha256": base_inspect_sha,
                "image_id": image_id,
                "image_absent_before_build": True,
                "image_inspect": image_inspect,
                "image_inspect_sha256": image_inspect_sha,
                "runtime_manifest": runtime_manifest,
                "runtime_manifest_binding": runtime_binding,
                "runtime_manifest_payload": runtime_manifest_payload,
                "llama_inventory_binding": llama_inventory_binding,
            }
        except BaseException as error:
            error_to_raise: BaseException = error
            if image_id is None:
                try:
                    image_id = _seal_image_id_file(iidfile)
                    image_created_by_build = image_id not in image_ids_before
                    if not image_created_by_build:
                        raise RuntimeError(
                            "reconciled build image predates this invocation")
                except BaseException as reconcile_error:
                    unresolved = RuntimeError(
                        "Docker build completion has unreconciled image residue")
                    unresolved.add_note(f"build command error: {error}")
                    unresolved.add_note(
                        f"iidfile reconciliation failed: {reconcile_error}")
                    inventory = sorted(image_ids_before)
                    unresolved.add_note(
                        "pre-build image inventory: "
                        + canonical_bytes({
                            "image_ids": inventory,
                            "inventory_sha256": canonical_sha256(inventory),
                        }).decode("utf-8"))
                    error_to_raise = unresolved
            if image_created_by_build and image_id is not None:
                try:
                    _remove_exact_unpublished_image_held(
                        docker,
                        socket,
                        environment=docker_environment,
                        image_id=image_id,
                        expected_inspect_sha256=image_inspect_sha,
                        expected_server=runtime_before,
                        expected_runc=expected_runc,
                    )
                except BaseException as cleanup_error:
                    error_to_raise.add_note(
                        f"unpublished image cleanup also failed: {cleanup_error}")
            if error_to_raise is error:
                raise
            raise error_to_raise from error


def _remove_private_tree(root: Path, parent: Path) -> None:
    if root.parent != parent or not root.name.startswith(
            "english-judge-conversion-image-build-"):
        raise RuntimeError("refusing to remove an unowned scratch tree")
    root_status = os.lstat(root)
    if not stat.S_ISDIR(root_status.st_mode):
        raise RuntimeError("owned scratch root changed type")
    directories: list[tuple[Path, tuple[int, int]]] = []
    files: list[tuple[Path, tuple[int, ...]]] = []
    pending = [(root, (root_status.st_dev, root_status.st_ino))]
    while pending:
        directory, expected_identity = pending.pop()
        before = os.lstat(directory)
        if not stat.S_ISDIR(before.st_mode) or (
                before.st_dev, before.st_ino) != expected_identity:
            raise RuntimeError("scratch directory changed during cleanup")
        os.chmod(directory, 0o700, follow_symlinks=False)
        writable = os.lstat(directory)
        if not stat.S_ISDIR(writable.st_mode) or (
                writable.st_dev, writable.st_ino) != expected_identity \
                or stat.S_IMODE(writable.st_mode) != 0o700:
            raise RuntimeError("scratch directory could not be made private")
        directories.append((directory, expected_identity))
        for path in directory.iterdir():
            observed = os.lstat(path)
            if stat.S_ISREG(observed.st_mode) and observed.st_nlink == 1:
                files.append((path, _identity(observed)))
            elif stat.S_ISDIR(observed.st_mode):
                pending.append((path, (observed.st_dev, observed.st_ino)))
            else:
                raise RuntimeError(
                    f"scratch contains an unsupported object: {path}")
    for path, identity in reversed(files):
        if _identity(os.lstat(path)) != identity:
            raise RuntimeError("scratch file changed during cleanup")
        path.unlink()
    for directory, identity in sorted(
            directories[1:], key=lambda item: len(item[0].parts), reverse=True):
        observed = os.lstat(directory)
        if not stat.S_ISDIR(observed.st_mode) or (
                observed.st_dev, observed.st_ino) != identity:
            raise RuntimeError("scratch directory changed before removal")
        directory.rmdir()
    root.rmdir()


def _nonoverlap(path: Path, roots: Sequence[Path], label: str) -> None:
    for root in roots:
        if path == root or path.is_relative_to(root) or root.is_relative_to(path):
            raise ValueError(f"{label} overlaps protected source path {root}")


def _build_conversion_image_with_git(
    *,
    git: HeldExecutable,
    runc: HeldExecutable,
    expected_runc: Mapping[str, Any],
    implementation_repo: str | os.PathLike[str],
    expected_implementation_commit: str,
    requirements_lock: str | os.PathLike[str],
    llama_repo: str | os.PathLike[str],
    expected_llama_commit: str,
    expected_llama_tree: str,
    expected_llama_closure_file_count: int,
    expected_llama_closure_byte_length: int,
    wheelhouse: str | os.PathLike[str],
    base_image_id: str,
    docker_executable: str | os.PathLike[str],
    docker_socket: str | os.PathLike[str],
    scratch_root: str | os.PathLike[str],
    output: str | os.PathLike[str],
    runtime_manifest_output: str | os.PathLike[str],
    max_build_log_bytes: int = 16 * 1024 * 1024,
    build_timeout_seconds: int = 3_600,
) -> dict[str, Any]:
    """Build one exact runtime image and publish non-authoritative evidence."""
    if not 1 <= expected_llama_closure_file_count <= 10_000:
        raise ValueError("expected llama.cpp closure count is invalid")
    if not 1 <= expected_llama_closure_byte_length <= 1_000_000_000:
        raise ValueError("expected llama.cpp closure size is invalid")
    if not 1 <= max_build_log_bytes <= 256 * 1024 * 1024:
        raise ValueError("Docker build log cap is invalid")
    if not 1 <= build_timeout_seconds <= 86_400:
        raise ValueError("Docker build timeout is invalid")
    image_base = _image_id(base_image_id, "base image")
    implementation, implementation_identity = _validate_git_repo(
        git,
        implementation_repo,
        expected_commit=expected_implementation_commit,
        expected_tree=None,
        label="implementation repository",
    )
    if RUNNING_SOURCE != (implementation / BUILDER_REL).resolve(strict=False):
        raise ValueError("running builder is outside the bound implementation tree")
    llama, llama_identity = _validate_git_repo(
        git,
        llama_repo,
        expected_commit=expected_llama_commit,
        expected_tree=expected_llama_tree,
        label="llama.cpp repository",
    )
    lock_path = _direct_path(requirements_lock, "requirements lock")
    if not lock_path.is_relative_to(implementation) \
            or lock_path.relative_to(implementation).as_posix() != DEFAULT_LOCK_REL:
        raise ValueError(f"requirements lock must be tracked at {DEFAULT_LOCK_REL}")
    lock_payload, _ = _git_blob(
        git,
        implementation,
        implementation_identity["commit"],
        DEFAULT_LOCK_REL,
    )
    lock_binding_source = _regular_binding(lock_path, label="requirements lock")
    if lock_binding_source["byte_length"] != len(lock_payload) \
            or lock_binding_source["sha256"] != hashlib.sha256(
                lock_payload).hexdigest():
        raise ValueError("requirements lock differs from the expected Git commit")
    lock = parse_hash_lock(lock_payload)
    wheelhouse_path, wheel_inventory = validate_wheelhouse(wheelhouse, lock)
    docker = _direct_path(docker_executable, "Docker executable")
    if not docker.is_file() or not os.access(docker, os.X_OK):
        raise ValueError("Docker executable is unavailable")
    socket_path = _direct_path(docker_socket, "Docker Unix socket")
    _validate_docker_trust_roots(docker, socket_path)
    _bind_socket(socket_path)
    scratch_parent = _direct_path(scratch_root, "scratch root")
    if not scratch_parent.is_dir():
        raise ValueError("scratch root is not a directory")
    output_path = Path(os.path.abspath(output))
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    _direct_path(output_path.parent, "output parent")
    runtime_manifest_output_path = Path(
        os.path.abspath(runtime_manifest_output))
    if runtime_manifest_output_path == output_path:
        raise ValueError("build report and runtime manifest outputs must differ")
    if runtime_manifest_output_path.exists() \
            or runtime_manifest_output_path.is_symlink():
        raise FileExistsError(runtime_manifest_output_path)
    _direct_path(
        runtime_manifest_output_path.parent,
        "runtime manifest output parent",
    )
    if any(scratch_parent == root or scratch_parent.is_relative_to(root)
           for root in (implementation, llama, wheelhouse_path)):
        raise ValueError("scratch root is inside a protected source tree")
    if any(output_path.is_relative_to(root)
           for root in (implementation, llama, wheelhouse_path)):
        raise ValueError("output is inside a protected source tree")
    if any(runtime_manifest_output_path.is_relative_to(root)
           for root in (implementation, llama, wheelhouse_path)):
        raise ValueError("runtime manifest output is inside a protected source tree")
    _nonoverlap(output_path, (
        implementation, llama, wheelhouse_path,
    ), "output")
    _nonoverlap(runtime_manifest_output_path, (
        implementation, llama, wheelhouse_path,
    ), "runtime manifest output")

    scratch = Path(tempfile.mkdtemp(
        prefix="english-judge-conversion-image-build-", dir=scratch_parent))
    _nonoverlap(scratch, (
        implementation, llama, wheelhouse_path, output_path,
        runtime_manifest_output_path,
    ), "scratch directory")
    context = scratch / "context"
    context.mkdir(mode=0o700)
    iidfile = scratch / "image-id.txt"
    stdout_path = scratch / "build.stdout.log"
    stderr_path = scratch / "build.stderr.log"
    extracted_manifest = scratch / "runtime-manifest.json"
    extracted_llama_inventory = scratch / "llama-cpp-inventory.json"
    docker_environment = _docker_environment(scratch)
    report: dict[str, Any] | None = None
    docker_result: dict[str, Any] | None = None
    runtime_manifest_payload: bytes | None = None
    primary_error: BaseException | None = None
    try:
        implementation_sources: dict[str, Any] = {}
        for relative, destination in (
            (DOCKERFILE_REL, context / "Dockerfile"),
            (WORKER_REL, context / "conversion_worker.py"),
            (DEFAULT_LOCK_REL, context / "requirements-cpu.lock"),
            (BUILDER_REL, scratch / "bound-builder-source.py"),
        ):
            implementation_sources[relative] = _stage_implementation_source(
                git,
                implementation,
                commit=implementation_identity["commit"],
                relative=relative,
                destination=destination,
            )
        staged_lock = _regular_binding(
            context / "requirements-cpu.lock",
            label="staged requirements lock",
            reported_path="requirements-cpu.lock",
            sealed=True,
        )
        if staged_lock["sha256"] != lock_binding_source["sha256"]:
            raise ValueError("staged requirements lock digest drifted")
        staged_worker = _regular_binding(
            context / "conversion_worker.py",
            label="staged conversion worker",
            reported_path="conversion_worker.py",
            sealed=True,
        )
        for wheel in wheel_inventory:
            _copy_held(
                wheelhouse_path / wheel["filename"],
                context / "wheelhouse" / wheel["filename"],
                label=f"wheel {wheel['filename']}",
                expected_sha256=wheel["sha256"],
            )
        closure = stage_llama_closure(
            git,
            llama,
            commit=llama_identity["commit"],
            destination=context / "llama.cpp",
            expected_file_count=expected_llama_closure_file_count,
            expected_byte_length=expected_llama_closure_byte_length,
        )
        closure_files = closure.pop("_files")
        _seal_directories(context)
        context_inventory = _context_inventory(context)
        docker_result = _perform_docker_build(
            runc=runc,
            expected_runc=expected_runc,
            docker_path=docker,
            socket_path=socket_path,
            docker_environment=docker_environment,
            base_image_id=image_base,
            context=context,
            iidfile=iidfile,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            extracted_manifest=extracted_manifest,
            extracted_llama_inventory=extracted_llama_inventory,
            expected_llama_files=closure_files,
            staged_worker=staged_worker,
            staged_lock=staged_lock,
            max_build_log_bytes=max_build_log_bytes,
            build_timeout_seconds=build_timeout_seconds,
        )
        context_inventory_after = _context_inventory(context)
        if context_inventory_after != context_inventory:
            raise ValueError("sealed build context changed during image build")
        build_command = docker_result["build_command"]
        base_inspect = docker_result["base_inspect"]
        base_inspect_sha = docker_result["base_inspect_sha256"]
        image_id = docker_result["image_id"]
        image_inspect = docker_result["image_inspect"]
        image_inspect_sha = docker_result["image_inspect_sha256"]
        runtime_manifest = docker_result["runtime_manifest"]
        runtime_binding = docker_result["runtime_manifest_binding"]
        runtime_manifest_payload = docker_result["runtime_manifest_payload"]
        implementation_after, implementation_identity_after = _validate_git_repo(
            git,
            implementation,
            expected_commit=implementation_identity["commit"],
            expected_tree=implementation_identity["tree"],
            label="implementation repository",
        )
        llama_after, llama_identity_after = _validate_git_repo(
            git,
            llama,
            expected_commit=llama_identity["commit"],
            expected_tree=llama_identity["tree"],
            label="llama.cpp repository",
        )
        if implementation_after != implementation or llama_after != llama \
                or implementation_identity_after != implementation_identity \
                or llama_identity_after != llama_identity:
            raise ValueError("source repository identity changed during build")
        _, wheel_inventory_after = validate_wheelhouse(wheelhouse_path, lock)
        if wheel_inventory_after != wheel_inventory:
            raise ValueError("wheelhouse changed during build")

        normalized_build_command = [
            "docker" if item.startswith("/proc/self/fd/") else
            "<context>" if item == str(context) else
            "<context>/Dockerfile" if item == str(context / "Dockerfile") else
            "<scratch>/image-id.txt" if item == str(iidfile) else item
            for item in build_command
        ]
        body = {
            "schema": REPORT_SCHEMA,
            "mode": "protected_free_closed_conversion_image_build",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "non_authoritative": True,
            "implementation": {
                **implementation_identity,
                "sources": implementation_sources,
            },
            "converter": {
                **llama_identity,
                "closure": closure,
            },
            "requirements_lock": {
                "path": DEFAULT_LOCK_REL,
                "byte_length": lock_binding_source["byte_length"],
                "sha256": lock_binding_source["sha256"],
                "requirement_count": len(lock),
            },
            "wheelhouse": {
                "wheel_count": len(wheel_inventory),
                "byte_length": sum(
                    wheel["byte_length"] for wheel in wheel_inventory),
                "inventory_sha256": canonical_sha256(wheel_inventory),
            },
            "build_context": {
                "file_count": len(context_inventory),
                "byte_length": sum(
                    entry["byte_length"] for entry in context_inventory),
                "inventory_sha256": canonical_sha256(context_inventory),
            },
            "base_image": {
                "image_id": image_base,
                "os": base_inspect["Os"],
                "architecture": base_inspect["Architecture"],
                "inspect_sha256": base_inspect_sha,
            },
            "host_runtime": {
                "git_client": dict(git.binding),
                "runc": dict(expected_runc),
                "docker_client": docker_result["docker_client"],
                "docker_socket": docker_result["docker_socket"],
                "docker_server": docker_result["docker_server"],
            },
            "build": {
                "argv": normalized_build_command,
                "argv_sha256": canonical_sha256(normalized_build_command),
                "exit_code": 0,
                "network": "none",
                "pull": False,
                "cache": False,
                "buildkit": False,
                "force_remove_intermediate_containers": True,
                "platform": "linux/amd64",
                "max_log_bytes_per_stream": max_build_log_bytes,
                "timeout_seconds": build_timeout_seconds,
                "stdout": _regular_binding(
                    stdout_path,
                    label="Docker build stdout",
                    reported_path="build.stdout.log",
                    sealed=True,
                ),
                "stderr": _regular_binding(
                    stderr_path,
                    label="Docker build stderr",
                    reported_path="build.stderr.log",
                    sealed=True,
                ),
            },
            "image": {
                "image_id": image_id,
                "absent_before_build": docker_result[
                    "image_absent_before_build"],
                "os": image_inspect["Os"],
                "architecture": image_inspect["Architecture"],
                "inspect_sha256": image_inspect_sha,
                "size": image_inspect.get("Size"),
                "rootfs_layers": image_inspect.get("RootFS", {}).get("Layers"),
            },
            "runtime_manifest": {
                **runtime_binding,
                "schema": runtime_manifest["schema"],
                "manifest_sha256": runtime_manifest["manifest_sha256"],
            },
            "runtime_manifest_companion": {
                "basename": runtime_manifest_output_path.name,
                "byte_length": runtime_binding["byte_length"],
                "sha256": runtime_binding["sha256"],
            },
            "embedded_llama_inventory": {
                **docker_result["llama_inventory_binding"],
                "file_inventory_sha256": canonical_sha256(closure_files),
            },
            **{field: False for field in FALSE_FIELDS},
        }
        report = {**body, "report_sha256": canonical_sha256(body)}
    except BaseException as error:
        primary_error = error

    unpublished_image_cleanup_attempted = False

    def clean_unpublished_image(error: BaseException) -> None:
        nonlocal unpublished_image_cleanup_attempted
        if docker_result is None or unpublished_image_cleanup_attempted:
            return
        unpublished_image_cleanup_attempted = True
        try:
            _remove_exact_unpublished_image(
                docker_path=docker,
                socket_path=socket_path,
                environment=docker_environment,
                image_id=docker_result["image_id"],
                expected_inspect_sha256=(
                    docker_result["image_inspect_sha256"]),
                expected_server=docker_result["docker_server"],
                runc=runc,
                expected_runc=expected_runc,
            )
        except BaseException as image_cleanup_error:
            error.add_note(
                f"unpublished image cleanup also failed: {image_cleanup_error}")

    if primary_error is not None:
        clean_unpublished_image(primary_error)

    cleanup_error: BaseException | None = None
    try:
        _remove_private_tree(scratch, scratch_parent)
    except BaseException as error:
        cleanup_error = error
    if primary_error is not None:
        if cleanup_error is not None:
            primary_error.add_note(f"scratch cleanup also failed: {cleanup_error}")
        raise primary_error
    if cleanup_error is not None:
        clean_unpublished_image(cleanup_error)
        raise cleanup_error
    if report is None or runtime_manifest_payload is None:
        missing = RuntimeError("image build produced no evidence")
        clean_unpublished_image(missing)
        raise missing
    try:
        _publish_build_outputs(
            report_path=output_path,
            report=report,
            runtime_manifest_path=runtime_manifest_output_path,
            runtime_manifest_payload=runtime_manifest_payload,
        )
    except BaseException as error:
        clean_unpublished_image(error)
        raise
    return report


def build_conversion_image(
    *,
    implementation_repo: str | os.PathLike[str],
    expected_implementation_commit: str,
    requirements_lock: str | os.PathLike[str],
    llama_repo: str | os.PathLike[str],
    expected_llama_commit: str,
    expected_llama_tree: str,
    expected_llama_closure_file_count: int,
    expected_llama_closure_byte_length: int,
    wheelhouse: str | os.PathLike[str],
    base_image_id: str,
    docker_executable: str | os.PathLike[str],
    docker_socket: str | os.PathLike[str],
    runc_executable: str | os.PathLike[str],
    scratch_root: str | os.PathLike[str],
    output: str | os.PathLike[str],
    runtime_manifest_output: str | os.PathLike[str],
    max_build_log_bytes: int = 16 * 1024 * 1024,
    build_timeout_seconds: int = 3_600,
) -> dict[str, Any]:
    """Hold the governed Git trust root for the complete build transaction."""
    runc_path = _direct_path(runc_executable, "runc executable")
    with _trusted_git() as git, _trusted_runc(runc_path) as runc:
        expected_runc = _probe_runc(runc)
        return _build_conversion_image_with_git(
            git=git,
            runc=runc,
            expected_runc=expected_runc,
            implementation_repo=implementation_repo,
            expected_implementation_commit=expected_implementation_commit,
            requirements_lock=requirements_lock,
            llama_repo=llama_repo,
            expected_llama_commit=expected_llama_commit,
            expected_llama_tree=expected_llama_tree,
            expected_llama_closure_file_count=(
                expected_llama_closure_file_count),
            expected_llama_closure_byte_length=(
                expected_llama_closure_byte_length),
            wheelhouse=wheelhouse,
            base_image_id=base_image_id,
            docker_executable=docker_executable,
            docker_socket=docker_socket,
            scratch_root=scratch_root,
            output=output,
            runtime_manifest_output=runtime_manifest_output,
            max_build_log_bytes=max_build_log_bytes,
            build_timeout_seconds=build_timeout_seconds,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation-repo", default=str(REPO_ROOT))
    parser.add_argument("--expected-implementation-commit", required=True)
    parser.add_argument(
        "--requirements-lock",
        default=str(REPO_ROOT / DEFAULT_LOCK_REL),
    )
    parser.add_argument("--llama-repo", required=True)
    parser.add_argument("--expected-llama-commit", required=True)
    parser.add_argument("--expected-llama-tree", required=True)
    parser.add_argument(
        "--expected-llama-closure-file-count", required=True, type=int)
    parser.add_argument(
        "--expected-llama-closure-byte-length", required=True, type=int)
    parser.add_argument("--wheelhouse", required=True)
    parser.add_argument("--base-image-id", required=True)
    parser.add_argument("--docker-executable", default="/usr/bin/docker")
    parser.add_argument("--docker-socket", default="/run/docker.sock")
    parser.add_argument("--runc-executable", default="/usr/bin/runc")
    parser.add_argument("--scratch-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runtime-manifest-output", required=True)
    parser.add_argument(
        "--max-build-log-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--build-timeout-seconds", type=int, default=3_600)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = build_conversion_image(
        implementation_repo=args.implementation_repo,
        expected_implementation_commit=args.expected_implementation_commit,
        requirements_lock=args.requirements_lock,
        llama_repo=args.llama_repo,
        expected_llama_commit=args.expected_llama_commit,
        expected_llama_tree=args.expected_llama_tree,
        expected_llama_closure_file_count=(
            args.expected_llama_closure_file_count),
        expected_llama_closure_byte_length=(
            args.expected_llama_closure_byte_length),
        wheelhouse=args.wheelhouse,
        base_image_id=args.base_image_id,
        docker_executable=args.docker_executable,
        docker_socket=args.docker_socket,
        runc_executable=args.runc_executable,
        scratch_root=args.scratch_root,
        output=args.output,
        runtime_manifest_output=args.runtime_manifest_output,
        max_build_log_bytes=args.max_build_log_bytes,
        build_timeout_seconds=args.build_timeout_seconds,
    )
    print(json.dumps({
        "image_id": report["image"]["image_id"],
        "runtime_manifest_file_sha256": report["runtime_manifest"]["sha256"],
        "runtime_manifest_companion_basename": (
            report["runtime_manifest_companion"]["basename"]),
        "report_sha256": report["report_sha256"],
        "report_file_sha256": _regular_binding(
            Path(os.path.abspath(args.output)),
            label="published build evidence",
            sealed=True,
        )["sha256"],
    }, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

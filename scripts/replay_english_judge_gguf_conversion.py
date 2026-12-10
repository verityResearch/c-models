#!/usr/bin/env python3
"""Reproduce one deployed English-judge GGUF pair without granting authority.

The replay authenticates a terminal QLoRA packet, its pinned base snapshot, the
saved adapter, a clean llama.cpp commit, and the already deployed GGUF files.
It then rebuilds the Q8_0 base and BF16 adapter in a private scratch directory
and publishes an immutable aggregate report only when both byte digests match.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from typing import Any, Iterator, Mapping, Sequence


SCRIPTS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_ROOT.parent

import validate_english_judge_qlora_training_packet as validator


RUNNING_SOURCE_PATH = Path(__file__).resolve()
VALIDATOR_SOURCE_PATH = Path(validator.__file__).resolve()
REPORT_SCHEMA = "english-judge-gguf-conversion-replay-v1"
DEPLOYMENT_SCHEMA = "english-judge-gguf-deployment-binding-v1"
TRAINING_SCHEMA = validator.SCHEMA
SEMANTIC_ROLE = validator.SEMANTIC_ROLE
THOUGHT_ROLE = validator.THOUGHT_ROLE
ROLES = validator.ROLES
CONVERTER_SCRIPTS = (
    "convert_hf_to_gguf.py",
    "convert_lora_to_gguf.py",
)
IMPLEMENTATION_SOURCES = (
    "scripts/replay_english_judge_gguf_conversion.py",
    "scripts/validate_english_judge_qlora_training_packet.py",
)
TRAINING_FALSE_FIELDS = (
    *validator.AUTHORITY_FIELDS,
    "protected_fixture_consumed",
    "scored_failure_rows_consumed",
)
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
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_GIT_SHA = re.compile(r"[0-9a-f]{40}\Z")


def canonical_bytes(value: Any, *, pretty: bool = False) -> bytes:
    """Encode deterministic strict JSON."""
    if pretty:
        return (json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n").encode("utf-8")
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    """Hash canonical strict JSON bytes."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _git_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or _GIT_SHA.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase 40-character Git SHA")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError(f"{label} must be nonempty text without NUL")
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


def _absolute_direct_path(value: str | os.PathLike[str], label: str) -> Path:
    path = Path(os.path.abspath(value))
    if path.resolve(strict=False) != path:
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


@contextmanager
def _hold_regular(
    value: str | os.PathLike[str],
    *,
    label: str,
    immutable: bool,
) -> Iterator[dict[str, Any]]:
    """Hash and hold one direct singly linked file against path substitution."""
    path = _absolute_direct_path(value, label)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        identity = _identity(before)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or _identity(os.lstat(path)) != identity
        ):
            raise ValueError(f"{label} must be a direct singly linked file")
        if immutable and stat.S_IMODE(before.st_mode) != 0o444:
            raise ValueError(f"{label} must have mode 0444")
        binding = {
            "path": str(path),
            "byte_length": before.st_size,
            "sha256": _hash_descriptor(descriptor, before.st_size),
        }
        yield binding
        if (
            _identity(os.fstat(descriptor)) != identity
            or _identity(os.lstat(path)) != identity
        ):
            raise ValueError(f"{label} changed while held")
    finally:
        os.close(descriptor)


def _read_regular(
    value: str | os.PathLike[str],
    *,
    label: str,
    immutable: bool,
) -> tuple[bytes, dict[str, Any]]:
    path = _absolute_direct_path(value, label)
    with _hold_regular(path, label=label, immutable=immutable) as binding:
        payload = path.read_bytes()
        if len(payload) != binding["byte_length"] \
                or hashlib.sha256(payload).hexdigest() != binding["sha256"]:
            raise ValueError(f"{label} changed while being read")
        return payload, dict(binding)


def _false(value: Mapping[str, Any], fields: Sequence[str], label: str) -> None:
    for field in fields:
        if value.get(field) is not False:
            raise ValueError(f"{label} {field} must be false")


def _canonical_scale(value: str) -> str:
    text = _text(value, "runtime LoRA scale")
    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("runtime LoRA scale must be a canonical decimal") from exc
    if not number.is_finite() or number <= 0:
        raise ValueError("runtime LoRA scale must be positive and finite")
    canonical = format(number, "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    canonical = f"{canonical}.0" if "." not in canonical else canonical
    if text != canonical:
        raise ValueError("runtime LoRA scale must be a canonical decimal")
    return canonical


def _load_training_manifest(
    packet_dir: str | os.PathLike[str],
    *,
    expected_manifest_sha256: str,
    role: str,
    base_repository: str,
    base_revision: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    root = _absolute_direct_path(packet_dir, "training packet")
    if not root.is_dir():
        raise ValueError("training packet must be a directory")
    raw, file_binding = _read_regular(
        root / "manifest.json", label="training manifest", immutable=True)
    manifest = validator.strict_loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError("training manifest must be an object")
    if raw != canonical_bytes(manifest, pretty=True):
        raise ValueError("training manifest bytes are not canonical pretty JSON")
    expected = _sha256(
        expected_manifest_sha256, "expected training manifest digest")
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != expected \
            or canonical_sha256(body) != expected:
        raise ValueError("training manifest self-digest mismatch")
    if (
        manifest.get("schema") != TRAINING_SCHEMA
        or manifest.get("mode") != "full_role_qlora_training"
        or manifest.get("non_authoritative") is not True
        or manifest.get("role") != role
    ):
        raise ValueError("training manifest identity is invalid")
    _false(manifest, TRAINING_FALSE_FIELDS, "training manifest")
    base = manifest.get("base_model")
    if not isinstance(base, Mapping) \
            or base.get("repository") != base_repository \
            or base.get("revision") != base_revision:
        raise ValueError("training manifest base identity drifted")
    _sha256(base.get("files_sha256"), "base snapshot inventory digest")
    qlora = manifest.get("qlora")
    artifacts = manifest.get("artifacts")
    if not isinstance(qlora, Mapping) \
            or isinstance(qlora.get("trainable_parameters"), bool) \
            or not isinstance(qlora.get("trainable_parameters"), int) \
            or qlora["trainable_parameters"] < 1 \
            or not isinstance(artifacts, Mapping):
        raise ValueError("training manifest adapter binding is invalid")
    _sha256(
        artifacts.get("adapter_config_sha256"),
        "training adapter-config digest",
    )
    return root, manifest, {
        "path": str(root),
        "manifest": file_binding,
        "manifest_sha256": expected,
        "role": role,
        "base_repository": base_repository,
        "base_revision": base_revision,
        "base_files_sha256": base["files_sha256"],
    }


def _validate_training_inputs(
    packet_root: Path,
    manifest: Mapping[str, Any],
    *,
    base_snapshot_dir: str | os.PathLike[str],
    base_repository: str,
    base_revision: str,
) -> dict[str, Any]:
    base = manifest["base_model"]
    qlora = manifest["qlora"]
    artifacts = manifest["artifacts"]
    base_result = validator.validate_base_snapshot(
        base_snapshot_dir,
        expected_binding=base,
        base_repository=base_repository,
        base_revision=base_revision,
    )
    adapter_result = validator.validate_adapter(
        packet_root / "adapter",
        base_repository=base_repository,
        base_revision=base_revision,
        expected_config_sha256=artifacts["adapter_config_sha256"],
        expected_trainable_parameters=qlora["trainable_parameters"],
    )
    return {"base_snapshot": base_result, "adapter": adapter_result}


def _git_output(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(
            "converter Git inspection failed: " + result.stderr.strip())
    return result.stdout.strip()


def _converter_binding(
    converter_repo: str | os.PathLike[str],
    *,
    converter_repository: str,
    converter_commit: str,
) -> tuple[Path, dict[str, Any]]:
    root = _absolute_direct_path(converter_repo, "converter repository")
    if not root.is_dir():
        raise ValueError("converter repository must be a directory")
    expected_commit = _git_sha(converter_commit, "converter commit")
    observed_commit = _git_output(root, "rev-parse", "HEAD")
    if observed_commit != expected_commit:
        raise ValueError("converter checkout is not at the expected commit")
    if _git_output(root, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("converter worktree must be clean")
    tree = _git_sha(
        _git_output(root, "rev-parse", "HEAD^{tree}"), "converter tree")
    scripts: dict[str, Any] = {}
    for name in CONVERTER_SCRIPTS:
        raw, binding = _read_regular(
            root / name, label=f"converter script {name}", immutable=False)
        committed = subprocess.run(
            ["git", "-C", str(root), "show", f"{expected_commit}:{name}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if committed.returncode != 0 or committed.stdout != raw:
            raise ValueError(f"converter script {name} differs from Git")
        scripts[name] = {
            "path": name,
            "byte_length": binding["byte_length"],
            "sha256": binding["sha256"],
        }
    return root, {
        "repository": _text(converter_repository, "converter repository name"),
        "commit": expected_commit,
        "tree": tree,
        "scripts": scripts,
    }


def _implementation_binding(
    implementation_repo: str | os.PathLike[str],
    *,
    expected_implementation_commit: str,
) -> tuple[Path, dict[str, Any]]:
    root = _absolute_direct_path(
        implementation_repo, "implementation repository")
    if not root.is_dir():
        raise ValueError("implementation repository must be a directory")
    expected_commit = _git_sha(
        expected_implementation_commit, "implementation commit")
    if _git_output(root, "rev-parse", "HEAD") != expected_commit:
        raise ValueError("implementation checkout is not at the expected commit")
    if _git_output(root, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("implementation worktree must be clean")
    expected_running = (root / IMPLEMENTATION_SOURCES[0]).resolve(strict=False)
    expected_validator = (root / IMPLEMENTATION_SOURCES[1]).resolve(strict=False)
    if RUNNING_SOURCE_PATH.resolve(strict=False) != expected_running:
        raise ValueError("running replay source is outside the bound implementation")
    if VALIDATOR_SOURCE_PATH.resolve(strict=False) != expected_validator:
        raise ValueError("running validator source is outside the bound implementation")
    tree = _git_sha(
        _git_output(root, "rev-parse", "HEAD^{tree}"), "implementation tree")
    sources: dict[str, Any] = {}
    for relative in IMPLEMENTATION_SOURCES:
        raw, binding = _read_regular(
            root / relative,
            label=f"implementation source {relative}",
            immutable=False,
        )
        committed = subprocess.run(
            ["git", "-C", str(root), "show", f"{expected_commit}:{relative}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if committed.returncode != 0 or committed.stdout != raw:
            raise ValueError(f"implementation source {relative} differs from Git")
        sources[relative] = {
            "byte_length": binding["byte_length"],
            "sha256": binding["sha256"],
        }
    return root, {
        "commit": expected_commit,
        "tree": tree,
        "sources": sources,
    }


def _python_binding(value: str | os.PathLike[str]) -> tuple[Path, dict[str, Any]]:
    requested = Path(os.path.abspath(value))
    resolved = requested.resolve(strict=True)
    observed = resolved.stat()
    if not stat.S_ISREG(observed.st_mode) or not os.access(resolved, os.X_OK):
        raise ValueError("Python executable does not resolve to an executable file")
    with resolved.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    version = subprocess.run(
        [str(requested), "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        text=True,
    )
    if version.returncode != 0:
        raise ValueError("Python executable version probe failed")
    return requested, {
        "requested_path": str(requested),
        "resolved_path": str(resolved),
        "byte_length": observed.st_size,
        "sha256": digest,
        "version": version.stdout.strip(),
    }


def _conversion_environment(scratch: Path) -> dict[str, str]:
    environment = {
        key: value for key, value in os.environ.items()
        if key in {"HOME", "LANG", "LC_ALL", "PATH", "USER"}
    }
    environment.update({
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "TORCHINDUCTOR_CACHE_DIR": str(scratch / "torchinductor-cache"),
        "TMPDIR": str(scratch),
        "TRANSFORMERS_OFFLINE": "1",
    })
    return environment


def _tail(path: Path, limit: int = 4096) -> str:
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - limit))
        return handle.read(limit).decode("utf-8", errors="replace").strip()


def _run_conversion(
    *,
    label: str,
    command: Sequence[str],
    normalized_command: Sequence[str],
    converter_root: Path,
    environment: Mapping[str, str],
    output: Path,
    stdout_path: Path,
    stderr_path: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        result = subprocess.run(
            list(command),
            cwd=converter_root,
            env=dict(environment),
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
        stdout.flush()
        stderr.flush()
        os.fsync(stdout.fileno())
        os.fsync(stderr.fileno())
    stdout_binding = _read_regular(
        stdout_path, label=f"{label} stdout", immutable=False)[1]
    stderr_binding = _read_regular(
        stderr_path, label=f"{label} stderr", immutable=False)[1]
    if result.returncode != 0:
        detail = _tail(stderr_path) or _tail(stdout_path)
        raise ValueError(
            f"{label} converter exited {result.returncode}: {detail}")
    with _hold_regular(
            output, label=f"generated {label} GGUF", immutable=False) as generated:
        generated_binding = dict(generated)
    exact = (
        generated_binding["sha256"] == expected["sha256"]
        and generated_binding["byte_length"] == expected["byte_length"]
    )
    if not exact:
        raise ValueError(f"{label} GGUF replay mismatch")
    return {
        "command": list(normalized_command),
        "command_sha256": canonical_sha256(list(normalized_command)),
        "exit_code": result.returncode,
        "stdout": {
            "byte_length": stdout_binding["byte_length"],
            "sha256": stdout_binding["sha256"],
        },
        "stderr": {
            "byte_length": stderr_binding["byte_length"],
            "sha256": stderr_binding["sha256"],
        },
        "generated": {
            "byte_length": generated_binding["byte_length"],
            "sha256": generated_binding["sha256"],
        },
        "exact_match": True,
    }


def _cleanup_known_tree(root: Path, tree: Path) -> None:
    if not tree.exists() and not tree.is_symlink():
        return
    if tree.parent != root or tree.name != "torchinductor-cache":
        raise RuntimeError(f"unexpected scratch cleanup tree: {tree}")
    if not stat.S_ISDIR(os.lstat(tree).st_mode):
        raise RuntimeError(f"runtime cache root is not a directory: {tree}")
    entries = sorted(
        tree.rglob("*"), key=lambda path: len(path.parts), reverse=True)
    for path in entries:
        observed = os.lstat(path)
        if stat.S_ISREG(observed.st_mode) and observed.st_nlink == 1:
            path.unlink()
        elif stat.S_ISDIR(observed.st_mode):
            path.rmdir()
        else:
            raise RuntimeError(f"unexpected runtime cache object: {path}")
    tree.rmdir()


def _cleanup_scratch(
    root: Path,
    known_files: Sequence[Path],
    known_trees: Sequence[Path],
) -> None:
    for path in known_files:
        if path.exists():
            observed = os.lstat(path)
            if not stat.S_ISREG(observed.st_mode) or path.parent != root:
                raise RuntimeError(f"unexpected scratch object: {path}")
            path.unlink()
    for tree in known_trees:
        _cleanup_known_tree(root, tree)
    remaining = list(root.iterdir())
    if remaining:
        raise RuntimeError(f"converter left unexpected scratch objects: {remaining}")
    root.rmdir()


def _validate_sealed_publication(path: Path, created: os.stat_result) -> None:
    observed = os.lstat(path)
    if (observed.st_dev, observed.st_ino) != (created.st_dev, created.st_ino):
        raise ValueError("published conversion report changed identity")
    if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 \
            or stat.S_IMODE(observed.st_mode) != 0o444:
        raise ValueError("published conversion report is not sealed mode 0444")


def _unlink_created_publication(path: Path, created: os.stat_result) -> None:
    try:
        observed = os.lstat(path)
    except FileNotFoundError:
        return
    if (observed.st_dev, observed.st_ino) == (created.st_dev, created.st_ino):
        path.unlink()


def _publish_sealed(path_value: str | os.PathLike[str], value: Any) -> Path:
    path = Path(os.path.abspath(path_value))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.resolve(strict=True) != path.parent:
        raise ValueError("report parent traverses a symlink")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL \
        | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o444)
    created = os.fstat(descriptor)
    try:
        handle = os.fdopen(descriptor, "wb")
        descriptor = -1
        with handle:
            handle.write(canonical_bytes(value, pretty=True))
            handle.flush()
            os.fchmod(handle.fileno(), 0o444)
            os.fsync(handle.fileno())
            _validate_sealed_publication(path, created)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except BaseException as error:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            _unlink_created_publication(path, created)
        except BaseException as cleanup_error:
            error.add_note(
                f"created publication cleanup also failed: {cleanup_error}")
        raise
    return path


def _nonoverlap(scratch: Path, roots: Sequence[Path]) -> None:
    for root in roots:
        if scratch == root or scratch.is_relative_to(root) \
                or root.is_relative_to(scratch):
            raise ValueError(f"scratch root overlaps an input root: {root}")


def run_conversion_replay(
    *,
    packet_dir: str | os.PathLike[str],
    expected_manifest_sha256: str,
    base_snapshot_dir: str | os.PathLike[str],
    role: str,
    base_repository: str,
    base_revision: str,
    converter_repo: str | os.PathLike[str],
    converter_repository: str,
    converter_commit: str,
    implementation_repo: str | os.PathLike[str],
    expected_implementation_commit: str,
    python_executable: str | os.PathLike[str],
    expected_base_gguf: str | os.PathLike[str],
    expected_adapter_gguf: str | os.PathLike[str],
    runtime_lora_scale: str,
    scratch_root: str | os.PathLike[str],
    output: str | os.PathLike[str],
) -> dict[str, Any]:
    """Run one exact base/adapter conversion replay and seal its report."""
    if role not in ROLES:
        raise ValueError("role is invalid")
    _git_sha(base_revision, "base revision")
    scale = _canonical_scale(runtime_lora_scale)
    output_path = Path(os.path.abspath(output))
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    packet_root, manifest, training_binding = _load_training_manifest(
        packet_dir,
        expected_manifest_sha256=expected_manifest_sha256,
        role=role,
        base_repository=base_repository,
        base_revision=base_revision,
    )
    snapshot_root = _absolute_direct_path(base_snapshot_dir, "base snapshot")
    if not snapshot_root.is_dir():
        raise ValueError("base snapshot must be a directory")
    converter_root, converter_binding = _converter_binding(
        converter_repo,
        converter_repository=converter_repository,
        converter_commit=converter_commit,
    )
    implementation_root, implementation_binding = _implementation_binding(
        implementation_repo,
        expected_implementation_commit=expected_implementation_commit,
    )
    python_path, python_binding = _python_binding(python_executable)
    scratch_parent = _absolute_direct_path(scratch_root, "scratch root")
    if not scratch_parent.is_dir():
        raise ValueError("scratch root must be a directory")

    input_validation = _validate_training_inputs(
        packet_root,
        manifest,
        base_snapshot_dir=snapshot_root,
        base_repository=base_repository,
        base_revision=base_revision,
    )
    adapter_config = packet_root / "adapter" / "adapter_config.json"
    adapter_weights = packet_root / "adapter" / "adapter_model.safetensors"
    scratch = Path(tempfile.mkdtemp(
        prefix="english-judge-gguf-replay-", dir=scratch_parent))
    base_output = scratch / "base-q8_0.gguf"
    adapter_output = scratch / "adapter-bf16.gguf"
    base_stdout = scratch / "base.stdout.log"
    base_stderr = scratch / "base.stderr.log"
    adapter_stdout = scratch / "adapter.stdout.log"
    adapter_stderr = scratch / "adapter.stderr.log"
    torchinductor_cache = scratch / "torchinductor-cache"
    known_files = (
        base_output,
        adapter_output,
        base_stdout,
        base_stderr,
        adapter_stdout,
        adapter_stderr,
    )
    report: dict[str, Any] | None = None
    replay_error: BaseException | None = None
    try:
        _nonoverlap(scratch, (
            packet_root,
            snapshot_root,
            converter_root,
            implementation_root,
        ))
        if output_path == scratch or output_path.is_relative_to(scratch):
            raise ValueError("report output must be outside the scratch directory")
        environment = _conversion_environment(scratch)
        with (
            _hold_regular(
                expected_base_gguf,
                label="expected base GGUF",
                immutable=True,
            ) as expected_base,
            _hold_regular(
                expected_adapter_gguf,
                label="expected adapter GGUF",
                immutable=True,
            ) as expected_adapter,
            _hold_regular(
                adapter_config,
                label="source adapter config",
                immutable=True,
            ) as source_adapter_config,
            _hold_regular(
                adapter_weights,
                label="source adapter weights",
                immutable=True,
            ) as source_adapter_weights,
        ):
            if source_adapter_config["sha256"] != \
                    manifest["artifacts"]["adapter_config_sha256"]:
                raise ValueError("source adapter config digest drifted")
            base_command = [
                str(python_path),
                str(converter_root / "convert_hf_to_gguf.py"),
                str(snapshot_root),
                "--outfile",
                str(base_output),
                "--outtype",
                "q8_0",
            ]
            base_normalized = [
                str(python_path),
                "convert_hf_to_gguf.py",
                str(snapshot_root),
                "--outfile",
                "<scratch>/base-q8_0.gguf",
                "--outtype",
                "q8_0",
            ]
            base_replay = _run_conversion(
                label="base",
                command=base_command,
                normalized_command=base_normalized,
                converter_root=converter_root,
                environment=environment,
                output=base_output,
                stdout_path=base_stdout,
                stderr_path=base_stderr,
                expected=expected_base,
            )
            adapter_command = [
                str(python_path),
                str(converter_root / "convert_lora_to_gguf.py"),
                str(packet_root / "adapter"),
                "--base",
                str(snapshot_root),
                "--outfile",
                str(adapter_output),
                "--outtype",
                "bf16",
            ]
            adapter_normalized = [
                str(python_path),
                "convert_lora_to_gguf.py",
                str(packet_root / "adapter"),
                "--base",
                str(snapshot_root),
                "--outfile",
                "<scratch>/adapter-bf16.gguf",
                "--outtype",
                "bf16",
            ]
            adapter_replay = _run_conversion(
                label="adapter",
                command=adapter_command,
                normalized_command=adapter_normalized,
                converter_root=converter_root,
                environment=environment,
                output=adapter_output,
                stdout_path=adapter_stdout,
                stderr_path=adapter_stderr,
                expected=expected_adapter,
            )
            input_validation_after = _validate_training_inputs(
                packet_root,
                manifest,
                base_snapshot_dir=snapshot_root,
                base_repository=base_repository,
                base_revision=base_revision,
            )
            if input_validation_after != input_validation:
                raise ValueError("training input validation changed during replay")
            _, converter_binding_after = _converter_binding(
                converter_root,
                converter_repository=converter_repository,
                converter_commit=converter_commit,
            )
            if converter_binding_after != converter_binding:
                raise ValueError("converter binding changed during replay")
            _, implementation_binding_after = _implementation_binding(
                implementation_root,
                expected_implementation_commit=expected_implementation_commit,
            )
            if implementation_binding_after != implementation_binding:
                raise ValueError("implementation binding changed during replay")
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
                "mode": "protected_free_exact_conversion_replay",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "non_authoritative": True,
                "role": role,
                "conversion_reproduced": True,
                "training_packet": training_binding,
                "training_input_validation": input_validation,
                "source_adapter": {
                    "config": dict(source_adapter_config),
                    "weights": dict(source_adapter_weights),
                },
                "converter": converter_binding,
                "implementation": implementation_binding,
                "python": python_binding,
                "environment": {
                    "cuda_visible_devices": "",
                    "hf_hub_offline": "1",
                    "python_dont_write_bytecode": "1",
                    "python_hash_seed": "0",
                    "torchinductor_cache_dir": "<scratch>/torchinductor-cache",
                    "tmpdir": "<scratch>",
                    "transformers_offline": "1",
                },
                "expected_deployment_artifacts": {
                    "base": dict(expected_base),
                    "adapter": dict(expected_adapter),
                },
                "replay": {
                    "base": base_replay,
                    "adapter": adapter_replay,
                },
                "deployment": deployment,
                "deployment_sha256": canonical_sha256(deployment),
                **{field: False for field in REPORT_FALSE_FIELDS},
            }
            report = {
                **report_body,
                "report_sha256": canonical_sha256(report_body),
            }
    except BaseException as exc:
        replay_error = exc
    cleanup_error: BaseException | None = None
    try:
        _cleanup_scratch(scratch, known_files, (torchinductor_cache,))
    except BaseException as exc:
        cleanup_error = exc
    if replay_error is not None:
        if cleanup_error is not None:
            replay_error.add_note(
                f"scratch cleanup also failed: {cleanup_error}")
        raise replay_error
    if cleanup_error is not None:
        raise cleanup_error
    if report is None:
        raise RuntimeError("conversion replay produced no report")
    _publish_sealed(output_path, report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--base-snapshot-dir", required=True)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--base-repository", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--converter-repo", required=True)
    parser.add_argument("--converter-repository", required=True)
    parser.add_argument("--converter-commit", required=True)
    parser.add_argument("--implementation-repo", default=str(REPO_ROOT))
    parser.add_argument("--expected-implementation-commit", required=True)
    parser.add_argument("--python-executable", required=True)
    parser.add_argument("--expected-base-gguf", required=True)
    parser.add_argument("--expected-adapter-gguf", required=True)
    parser.add_argument("--runtime-lora-scale", required=True)
    parser.add_argument("--scratch-root", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_conversion_replay(
        packet_dir=args.packet_dir,
        expected_manifest_sha256=args.expected_manifest_sha256,
        base_snapshot_dir=args.base_snapshot_dir,
        role=args.role,
        base_repository=args.base_repository,
        base_revision=args.base_revision,
        converter_repo=args.converter_repo,
        converter_repository=args.converter_repository,
        converter_commit=args.converter_commit,
        implementation_repo=args.implementation_repo,
        expected_implementation_commit=args.expected_implementation_commit,
        python_executable=args.python_executable,
        expected_base_gguf=args.expected_base_gguf,
        expected_adapter_gguf=args.expected_adapter_gguf,
        runtime_lora_scale=args.runtime_lora_scale,
        scratch_root=args.scratch_root,
        output=args.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

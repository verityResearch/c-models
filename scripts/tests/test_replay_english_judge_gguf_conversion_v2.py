"""Tests for staged, closed-runtime English-judge GGUF conversion replay."""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import replay_english_judge_gguf_conversion_v2 as replay  # noqa: E402

EXPECTED_CPU_THREAD_ENVIRONMENT = {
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
ADAPTER_README_PAYLOAD = (
    b"---\n"
    b"base_model: example/base\n"
    b"tags:\n"
    b"- lora\n"
    b"---\n"
    b"# Fixture adapter\n"
)


def test_container_environment_closes_cpu_thread_pools(
    tmp_path: Path,
) -> None:
    assert replay.CPU_THREAD_ENVIRONMENT == EXPECTED_CPU_THREAD_ENVIRONMENT
    assert {
        key: replay.CONTAINER_ENVIRONMENT[key]
        for key in EXPECTED_CPU_THREAD_ENVIRONMENT
    } == EXPECTED_CPU_THREAD_ENVIRONMENT
    arguments = replay._create_arguments(
        name="cmodels-judge-convert-v2-" + "a" * 24,
        image_id="sha256:" + "b" * 64,
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        pids_limit=64,
        operator_uid=12_345,
        operator_gid=23_456,
        worker_argv=[replay.WORKER_PATH, "run"],
    )
    environment = {
        arguments[index + 1].split("=", 1)[0]:
            arguments[index + 1].split("=", 1)[1]
        for index, value in enumerate(arguments)
        if value == "--env"
    }
    assert environment == replay.CONTAINER_ENVIRONMENT
    assert arguments[arguments.index("--pids-limit") + 1] == "64"


@pytest.mark.parametrize("stdout", ["", "[]\n"])
def test_exact_container_absence_accepts_documented_stdout(
    stdout: str,
) -> None:
    target = "cmodels-judge-convert-v2-" + "a" * 24
    result = subprocess.CompletedProcess(
        ["docker", "container", "inspect", target],
        1,
        stdout,
        f"Error: No such object: {target}\n",
    )
    assert replay._exact_container_absence(result, target) is True


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr"),
    [
        (0, "[]\n", "Error: No such object: {target}\n"),
        (1, "[]", "Error: No such object: {target}\n"),
        (1, "[]\n", "Error: No such object: wrong-target\n"),
        (1, "[]\n", "Error: No such object: {target}\ntrailing\n"),
    ],
)
def test_exact_container_absence_rejects_noncanonical_tuple(
    returncode: int,
    stdout: str,
    stderr: str,
) -> None:
    target = "cmodels-judge-convert-v2-" + "a" * 24
    result = subprocess.CompletedProcess(
        ["docker", "container", "inspect", target],
        returncode,
        stdout,
        stderr.format(target=target),
    )
    assert replay._exact_container_absence(result, target) is False


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _publish(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    path.chmod(0o444)


def _binding(relative: str, payload: bytes) -> dict[str, Any]:
    return {
        "path": relative,
        "byte_length": len(payload),
        "sha256": _sha(payload),
    }


def _image_inspect(image_id: str, *, final: bool) -> dict[str, Any]:
    value: dict[str, Any] = {
        "Id": image_id,
        "Os": "linux",
        "Architecture": "amd64",
    }
    if final:
        value.update({
            "Size": 1234,
            "RootFS": {"Layers": ["sha256:" + "5" * 64]},
        })
    return value


def _runc_version_output() -> str:
    return (
        "runc version 1.4.3\n"
        "commit: v1.4.3-test\n"
        "spec: 1.3.0\n"
        "go: go1.26.5\n"
        "libseccomp: 2.6.0\n"
    )


def _git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def _implementation_repo(root: Path) -> tuple[Path, str, tuple[Path, Path, Path]]:
    paths = tuple(root / relative for relative in replay.IMPLEMENTATION_SOURCES)
    for relative in (*replay.IMPLEMENTATION_SOURCES,
                     *replay.IMAGE_BUILD_SOURCES):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((replay.REPO_ROOT / relative).read_bytes())
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "test implementation")
    return root, _git(root, "rev-parse", "HEAD"), paths


def _training_packet(
    root: Path,
    snapshot: Path,
    *,
    role: str,
    repository: str,
    revision: str,
) -> tuple[str, list[dict[str, Any]]]:
    base_payloads = {
        "config.json": b"{\"model\":\"fixture\"}\n",
        "model-00001-of-00001.safetensors": b"base fixture weights\n",
        "model.safetensors.index.json": b"{\"weight_map\":{}}\n",
    }
    for relative, payload in base_payloads.items():
        _publish(snapshot / relative, payload)
    base_inventory = [
        _binding(relative, payload)
        for relative, payload in sorted(base_payloads.items())
    ]
    adapter_payloads = {
        "README.md": ADAPTER_README_PAYLOAD,
        "adapter_config.json": b"{\"fixture\":true}\n",
        "adapter_model.safetensors": b"adapter fixture weights\n",
    }
    for relative, payload in adapter_payloads.items():
        _publish(root / "adapter" / relative, payload)
    artifact_inventory = [
        _binding(f"adapter/{relative}", payload)
        for relative, payload in sorted(adapter_payloads.items())
    ]
    body = {
        "schema": replay.v1.TRAINING_SCHEMA,
        "mode": "full_role_qlora_training",
        "non_authoritative": True,
        "role": role,
        "base_model": {
            "repository": repository,
            "revision": revision,
            "files": base_inventory,
            "files_sha256": replay.canonical_sha256(base_inventory),
            "total_bytes": sum(item["byte_length"] for item in base_inventory),
            "weight_shards": 1,
        },
        "qlora": {"trainable_parameters": 7},
        "artifacts": {
            "files": artifact_inventory,
            "files_sha256": replay.canonical_sha256(artifact_inventory),
            "adapter_config_sha256": next(
                item["sha256"] for item in artifact_inventory
                if item["path"] == "adapter/adapter_config.json"
            ),
        },
        **{field: False for field in replay.v1.TRAINING_FALSE_FIELDS},
    }
    manifest = {**body, "manifest_sha256": replay.canonical_sha256(body)}
    _publish(root / "manifest.json", replay.canonical_bytes(manifest, pretty=True))
    return manifest["manifest_sha256"], base_inventory


def _runtime_manifest(
    path: Path,
    *,
    worker_payload: bytes,
    lock_payload: bytes,
) -> tuple[dict[str, Any], str]:
    empty = b"fixture\n"
    body: dict[str, Any] = {
        "schema": replay.RUNTIME_SCHEMA,
        "non_authoritative": True,
        "python": {
            "version": "3.12.8",
            "executable": _binding("/usr/local/bin/python3.12", empty),
        },
        "worker": _binding(
            replay.RUNTIME_BINDING_PATHS["worker"], worker_payload),
        "requirements_lock": _binding(
            replay.RUNTIME_BINDING_PATHS["requirements_lock"], lock_payload),
        "llama_cpp_inventory": _binding(
            replay.RUNTIME_BINDING_PATHS["llama_cpp_inventory"], empty),
        "package_inventory": _binding(
            replay.RUNTIME_BINDING_PATHS["package_inventory"], empty),
        "shared_library_inventory": _binding(
            replay.RUNTIME_BINDING_PATHS["shared_library_inventory"], empty),
        "cpu_only": {
            "torch_version": "2.13.0+cpu",
            "torch_cuda_version": None,
            "torch_cuda_available": False,
            "torch_cuda_built": False,
            "rejected_packages": [],
            "rejected_libraries": [],
            "rejected_elf_gpu_references": [],
        },
        **{field: False for field in replay.REPORT_FALSE_FIELDS},
    }
    manifest = {**body, "manifest_sha256": replay.canonical_sha256(body)}
    payload = replay.canonical_bytes(manifest, pretty=True)
    _publish(path, payload)
    return manifest, _sha(payload)


def _image_build_report(
    path: Path,
    *,
    implementation: Path,
    commit: str,
    image_id: str,
    git_path: Path,
    docker_path: Path,
    runc_path: Path,
    docker_socket_path: Path,
    runtime_manifest_path: Path,
    runtime_manifest: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    tree = _git(implementation, "rev-parse", "HEAD^{tree}")
    sources: dict[str, Any] = {}
    for relative in replay.IMAGE_BUILD_SOURCES:
        payload = (implementation / relative).read_bytes()
        sources[relative] = {
            "git_blob": _git(
                implementation, "rev-parse", f"{commit}:{relative}"),
            "byte_length": len(payload),
            "sha256": _sha(payload),
        }
    runtime_payload = runtime_manifest_path.read_bytes()
    runtime_binding = {
        "path": replay.RUNTIME_MANIFEST_PATH,
        "byte_length": len(runtime_payload),
        "sha256": _sha(runtime_payload),
        "schema": runtime_manifest["schema"],
        "manifest_sha256": runtime_manifest["manifest_sha256"],
    }
    closure_inventory = "9" * 64
    base_image_id = "sha256:" + "a" * 64
    build_argv = replay._expected_image_build_argv(base_image_id)
    requirement_count = replay._requirements_lock_count(
        (implementation / replay.IMAGE_BUILD_LOCK_SOURCE).read_bytes())
    wheel_byte_length = 100
    closure_byte_length = 700
    context_byte_length = (
        sources[replay.IMAGE_BUILD_SOURCES[0]]["byte_length"]
        + sources[replay.IMAGE_BUILD_WORKER_SOURCE]["byte_length"]
        + sources[replay.IMAGE_BUILD_LOCK_SOURCE]["byte_length"]
        + wheel_byte_length
        + closure_byte_length
    )
    docker_status = os.lstat(docker_path)
    git_status = os.lstat(git_path)
    runc_status = os.lstat(runc_path)
    socket_status = os.lstat(docker_socket_path)
    body = {
        "schema": replay.IMAGE_BUILD_REPORT_SCHEMA,
        "mode": "protected_free_closed_conversion_image_build",
        "created_at_utc": "2026-08-29T00:00:00+00:00",
        "non_authoritative": True,
        "implementation": {
            "commit": commit,
            "tree": tree,
            "sources": sources,
        },
        "converter": {
            "commit": "2" * 40,
            "tree": "3" * 40,
            "closure": {
                "roots": list(replay.LLAMA_CLOSURE_ROOTS),
                "excluded_path_components":
                    list(replay.LLAMA_EXCLUDED_PATH_COMPONENTS),
                "file_count": 7,
                "byte_length": closure_byte_length,
                "inventory_sha256": closure_inventory,
            },
        },
        "requirements_lock": {
            "path": replay.IMAGE_BUILD_LOCK_SOURCE,
            "byte_length": sources[replay.IMAGE_BUILD_LOCK_SOURCE][
                "byte_length"],
            "sha256": sources[replay.IMAGE_BUILD_LOCK_SOURCE]["sha256"],
            "requirement_count": requirement_count,
        },
        "wheelhouse": {
            "wheel_count": requirement_count,
            "byte_length": wheel_byte_length,
            "inventory_sha256": "6" * 64,
        },
        "build_context": {
            "file_count": 3 + requirement_count + 7,
            "byte_length": context_byte_length,
            "inventory_sha256": "7" * 64,
        },
        "base_image": {
            "image_id": base_image_id,
            "os": "linux",
            "architecture": "amd64",
            "inspect_sha256": replay.canonical_sha256(
                _image_inspect(base_image_id, final=False)),
        },
        "host_runtime": {
            "git_client": {
                "path": str(git_path),
                "device": git_status.st_dev,
                "inode": git_status.st_ino,
                "byte_length": git_status.st_size,
                "sha256": _sha(git_path.read_bytes()),
                "mode": f"{stat.S_IMODE(git_status.st_mode):04o}",
                "uid": git_status.st_uid,
                "gid": git_status.st_gid,
            },
            "docker_client": {
                "path": str(docker_path),
                "device": docker_status.st_dev,
                "inode": docker_status.st_ino,
                "byte_length": docker_status.st_size,
                "sha256": _sha(docker_path.read_bytes()),
                "mode": f"{stat.S_IMODE(docker_status.st_mode):04o}",
                "uid": docker_status.st_uid,
                "gid": docker_status.st_gid,
            },
            "runc": {
                "executable": {
                    "path": str(runc_path),
                    "device": runc_status.st_dev,
                    "inode": runc_status.st_ino,
                    "byte_length": runc_status.st_size,
                    "sha256": _sha(runc_path.read_bytes()),
                    "mode": f"{stat.S_IMODE(runc_status.st_mode):04o}",
                    "uid": runc_status.st_uid,
                    "gid": runc_status.st_gid,
                },
                "version": "1.4.3",
                "commit": "v1.4.3-test",
                "version_output_sha256": _sha(
                    _runc_version_output().encode("utf-8")),
            },
            "docker_socket": {
                "path": str(docker_socket_path),
                "device": socket_status.st_dev,
                "inode": socket_status.st_ino,
                "mode": f"{stat.S_IMODE(socket_status.st_mode):04o}",
                "uid": socket_status.st_uid,
                "gid": socket_status.st_gid,
            },
            "docker_server": {
                "client_version": "29.7.2",
                "client_api_version": "1.52",
                "server_id": "test-daemon-id",
                "server_version": "29.7.2",
                "os": "linux",
                "architecture": "x86_64",
                "default_runtime": replay.DOCKER_RUNTIME,
                "runc_path": "runc",
                "runc_commit": {
                    "id": "v1.4.3-test",
                    "expected": None,
                },
                "pids_limit": True,
                "cgroup_driver": "systemd",
                "cgroup_version": "2",
                "security_options": [
                    "name=apparmor",
                    "name=cgroupns",
                    "name=seccomp,profile=builtin",
                ],
            },
        },
        "build": {
            "argv": build_argv,
            "argv_sha256": replay.canonical_sha256(build_argv),
            "exit_code": 0,
            "network": "none",
            "pull": False,
            "cache": False,
            "buildkit": False,
            "force_remove_intermediate_containers": True,
            "platform": "linux/amd64",
            "max_log_bytes_per_stream": 4096,
            "timeout_seconds": 60,
            "stdout": _binding("build.stdout.log", b""),
            "stderr": _binding("build.stderr.log", b""),
        },
        "image": {
            "image_id": image_id,
            "absent_before_build": True,
            "os": "linux",
            "architecture": "amd64",
            "inspect_sha256": replay.canonical_sha256(
                _image_inspect(image_id, final=True)),
            "size": 1234,
            "rootfs_layers": ["sha256:" + "5" * 64],
        },
        "runtime_manifest": runtime_binding,
        "runtime_manifest_companion": {
            "basename": runtime_manifest_path.name,
            "byte_length": len(runtime_payload),
            "sha256": _sha(runtime_payload),
        },
        "embedded_llama_inventory": {
            **runtime_manifest["llama_cpp_inventory"],
            "file_inventory_sha256": closure_inventory,
        },
        **{field: False for field in replay.REPORT_FALSE_FIELDS},
    }
    report = {**body, "report_sha256": replay.canonical_sha256(body)}
    payload = replay.canonical_bytes(report, pretty=True)
    _publish(path, payload)
    return report, _sha(payload)


def _rewrite_build_report(
    kwargs: dict[str, Any],
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    path = kwargs["image_build_report"]
    report = json.loads(path.read_text(encoding="utf-8"))
    mutate(report)
    body = {key: value for key, value in report.items()
            if key != "report_sha256"}
    report["report_sha256"] = replay.canonical_sha256(body)
    payload = replay.canonical_bytes(report, pretty=True)
    path.chmod(0o600)
    path.write_bytes(payload)
    path.chmod(0o444)
    kwargs["expected_image_build_report_sha256"] = _sha(payload)


class DockerLifecycle:
    def __init__(
        self,
        *,
        image_id: str,
        runtime_manifest: dict[str, Any],
        runtime_manifest_path: Path,
        runtime_manifest_file_sha256: str,
        base_payload: bytes,
        adapter_payload: bytes,
        max_log_bytes: int,
        conversion_timeout: int,
        pids_limit: int,
        config_drift: str | None = None,
        image_drift: bool = False,
        timeout: bool = False,
        leave_residue: bool = False,
        authority_drift: bool = False,
        cgroup_drift: bool = False,
        optional_pseudo_mount: bool = False,
        attach_flood: bool = False,
        create_timeout_after_side_effect: bool = False,
        create_timeout_delayed_side_effect: bool = False,
        create_nonzero_delayed_side_effect: bool = False,
        create_nonzero_without_side_effect: bool = False,
        create_timeout_without_side_effect: bool = False,
        remove_timeout_after_side_effect: bool = False,
        replace_name_before_remove: bool = False,
        socket_handle: socket.socket | None = None,
        client_path: Path | None = None,
        swap_client: bool = False,
    ) -> None:
        self.image_id = image_id
        self.runtime_manifest = runtime_manifest
        self.runtime_manifest_path = runtime_manifest_path
        self.runtime_manifest_file_sha256 = runtime_manifest_file_sha256
        self.base_payload = base_payload
        self.adapter_payload = adapter_payload
        self.max_log_bytes = max_log_bytes
        self.conversion_timeout = conversion_timeout
        self.pids_limit = pids_limit
        self.config_drift = config_drift
        self.image_drift = image_drift
        self.timeout = timeout
        self.leave_residue = leave_residue
        self.authority_drift = authority_drift
        self.cgroup_drift = cgroup_drift
        self.optional_pseudo_mount = optional_pseudo_mount
        self.attach_flood = attach_flood
        self.create_timeout_after_side_effect = create_timeout_after_side_effect
        self.create_timeout_delayed_side_effect = \
            create_timeout_delayed_side_effect
        self.create_nonzero_delayed_side_effect = \
            create_nonzero_delayed_side_effect
        self.create_nonzero_without_side_effect = \
            create_nonzero_without_side_effect
        self.create_timeout_without_side_effect = \
            create_timeout_without_side_effect
        self.remove_timeout_after_side_effect = remove_timeout_after_side_effect
        self.replace_name_before_remove = replace_name_before_remove
        self.socket_handle = socket_handle
        self.client_path = client_path
        self.swap_client = swap_client
        self.client_swapped = False
        self.container_id = "a" * 64
        self.name = ""
        self.input_root: Path | None = None
        self.output_root: Path | None = None
        self.worker_argv: list[str] = []
        self.container_user = ""
        self.removed = False
        self.started = False
        self.start_target = ""
        self.name_replaced = False
        self.removal_targets: list[str] = []
        self.inspection_targets: list[str] = []
        self.creation_visibility_checks = 0
        self.commands: list[list[str]] = []

    @staticmethod
    def _completed(
        command: list[str],
        *,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    def __call__(
        self,
        command: list[str],
        *,
        timeout: int | None = None,
        pass_fds: tuple[int, ...] = (),
    ) -> subprocess.CompletedProcess[str]:
        del pass_fds
        command = list(command)
        self.commands.append(command)
        if "-C" in command and "--host" not in command:
            result = subprocess.run(
                ["/usr/bin/git", *command[1:]],
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=dict(replay.HOST_COMMAND_ENVIRONMENT),
            )
            return self._completed(
                command,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        if command[1:] == ["--version"]:
            return self._completed(command, stdout=_runc_version_output())
        arguments = command[3:]
        if arguments[:2] == ["version", "--format"]:
            return self._completed(command, stdout=json.dumps({
                "Version": "29.7.2",
                "ApiVersion": "1.52",
            }))
        if arguments[:2] == ["info", "--format"]:
            if self.swap_client and not self.client_swapped:
                assert self.client_path is not None
                replacement = self.client_path.with_name("docker-replacement")
                replacement.write_bytes(b"#!/bin/false\nreplacement\n")
                replacement.chmod(0o755)
                os.replace(replacement, self.client_path)
                self.client_swapped = True
            return self._completed(command, stdout=json.dumps({
                "ID": "test-daemon-id",
                "ServerVersion": "29.7.2",
                "OSType": "linux",
                "Architecture": "x86_64",
                "DefaultRuntime": replay.DOCKER_RUNTIME,
                "Runtimes": {replay.DOCKER_RUNTIME: {"path": "runc"}},
                "RuncCommit": {"ID": "v1.4.3-test"},
                "PidsLimit": True,
                "CgroupDriver": "systemd",
                "CgroupVersion": "2",
                "SecurityOptions": [
                    "name=apparmor",
                    "name=seccomp,profile=builtin",
                    "name=cgroupns",
                ],
            }))
        if arguments[:2] == ["image", "inspect"]:
            requested_id = arguments[2]
            is_final = requested_id == self.image_id
            observed_id = ("sha256:" + "f" * 64
                           if self.image_drift and is_final else requested_id)
            return self._completed(
                command,
                stdout=json.dumps([
                    _image_inspect(observed_id, final=is_final)
                ]),
            )
        if arguments and arguments[0] == "create":
            self.name = arguments[arguments.index("--name") + 1]
            self.container_user = arguments[arguments.index("--user") + 1]
            image_index = arguments.index(self.image_id)
            self.worker_argv = arguments[image_index + 1:]
            for mount in (
                    arguments[index + 1]
                    for index, value in enumerate(arguments) if value == "--mount"):
                fields = dict(
                    item.split("=", 1) for item in mount.split(",") if "=" in item)
                if fields["dst"] == replay.CONTAINER_INPUT:
                    self.input_root = Path(fields["src"])
                else:
                    self.output_root = Path(fields["src"])
            if self.create_timeout_after_side_effect \
                    or self.create_timeout_delayed_side_effect \
                    or self.create_timeout_without_side_effect:
                raise subprocess.TimeoutExpired(command, timeout or 1)
            if self.create_nonzero_delayed_side_effect \
                    or self.create_nonzero_without_side_effect:
                return self._completed(
                    command,
                    returncode=1,
                    stderr="connection reset after request submission\n",
                )
            return self._completed(command, stdout=self.container_id + "\n")
        if arguments[:2] == ["container", "inspect"]:
            target = arguments[2]
            self.inspection_targets.append(target)
            if self.create_timeout_without_side_effect \
                    or self.create_nonzero_without_side_effect:
                self.creation_visibility_checks += 1
                return self._completed(
                    command,
                    returncode=1,
                    stdout="[]\n",
                    stderr=f"Error: No such object: {target}\n",
                )
            if (self.create_timeout_delayed_side_effect
                    or self.create_nonzero_delayed_side_effect) \
                    and self.creation_visibility_checks == 0:
                self.creation_visibility_checks += 1
                return self._completed(
                    command,
                    returncode=1,
                    stdout="[]\n",
                    stderr=f"Error: No such object: {target}\n",
                )
            if self.name_replaced and target != self.container_id:
                replacement = self._inspect()
                replacement["Id"] = "b" * 64
                replacement["Config"]["Labels"] = {
                    replay.OWNER_LABEL: "foreign-owner"
                }
                return self._completed(
                    command, stdout=json.dumps([replacement]))
            if self.removed and not self.leave_residue:
                return self._completed(
                    command,
                    returncode=1,
                    stdout="[]\n",
                    stderr=f"Error: No such object: {target}\n",
                )
            return self._completed(command, stdout=json.dumps([self._inspect()]))
        if arguments[:2] == ["start", "--attach"]:
            self.started = True
            self.start_target = arguments[2]
            if self.timeout:
                raise subprocess.TimeoutExpired(command, timeout or 1)
            if self.attach_flood:
                return self._completed(
                    command,
                    stdout="x" * (replay.HOST_COMMAND_CAPTURE_LIMIT_BYTES + 1),
                )
            self._write_worker_outputs()
            return self._completed(command)
        if arguments[:2] == ["rm", "--force"]:
            self.removal_targets.append(arguments[2])
            self.removed = True
            if self.replace_name_before_remove:
                self.name_replaced = True
            if self.remove_timeout_after_side_effect:
                raise subprocess.TimeoutExpired(command, timeout or 1)
            return self._completed(command)
        raise AssertionError(f"unexpected Docker command: {arguments}")

    def _inspect(self) -> dict[str, Any]:
        assert self.input_root is not None and self.output_root is not None
        network = "bridge" if self.config_drift == "network" else "none"
        env = [f"{key}={value}" for key, value in replay.CONTAINER_ENVIRONMENT.items()]
        if self.config_drift == "environment":
            env.append("SECRET=unexpected")
        return {
            "Id": self.container_id,
            "Name": f"/{self.name}",
            "Image": self.image_id,
            "State": {"Running": False, "Status": "created"},
            "Config": {
                "Image": self.image_id,
                "User": self.container_user,
                "Entrypoint": [replay.CONTAINER_ENTRYPOINT],
                "Cmd": self.worker_argv,
                "Env": env,
                "Hostname": replay.CONTAINER_HOSTNAME,
                "WorkingDir": replay.CONVERTER_ROOT,
                "NetworkDisabled": False,
                "Tty": False,
                "OpenStdin": False,
                "AttachStdin": False,
                "StdinOnce": False,
                "Labels": {replay.OWNER_LABEL: self.name},
                "ExposedPorts": None,
                "Volumes": None,
                "Healthcheck": None,
            },
            "HostConfig": {
                "Runtime": replay.DOCKER_RUNTIME,
                "NetworkMode": network,
                "IpcMode": "none",
                "ReadonlyRootfs": True,
                "Privileged": False,
                "AutoRemove": False,
                "PublishAllPorts": False,
                "CgroupnsMode": "private",
                "PidsLimit": self.pids_limit,
                "CapDrop": ["ALL"],
                "SecurityOpt": ["no-new-privileges=true"],
                "Devices": [],
                "DeviceRequests": None,
                "DeviceCgroupRules": None,
                "Binds": None,
                "VolumesFrom": None,
                "PortBindings": {},
                "Links": None,
                "ExtraHosts": None,
                "CapAdd": None,
                "GroupAdd": None,
                "Dns": None,
                "DnsOptions": None,
                "DnsSearch": None,
                "Sysctls": None,
                "Ulimits": None,
                "OomKillDisable": False,
                "Init": None,
                "RestartPolicy": {"Name": "no", "MaximumRetryCount": 0},
                "UsernsMode": "",
                "CgroupParent": "",
                "PidMode": "",
                "UTSMode": "",
            },
            "Mounts": [
                {
                    "Type": "bind",
                    "Source": str(self.input_root),
                    "Destination": replay.CONTAINER_INPUT,
                    "RW": False,
                    "Propagation": "rprivate",
                },
                {
                    "Type": "bind",
                    "Source": str(self.output_root),
                    "Destination": replay.CONTAINER_OUTPUT,
                    "RW": True,
                    "Propagation": "rprivate",
                },
            ],
        }

    def _output_binding(self, name: str, payload: bytes) -> dict[str, Any]:
        assert self.output_root is not None
        path = self.output_root / name
        _publish(path, payload)
        return {
            "path": f"{replay.CONTAINER_OUTPUT}/{name}",
            "byte_length": len(payload),
            "sha256": _sha(payload),
        }

    def _write_worker_outputs(self) -> None:
        assert self.output_root is not None
        base_stdout = self._output_binding("base.stdout.log", b"")
        base_stderr = self._output_binding("base.stderr.log", b"")
        adapter_stdout = self._output_binding("adapter.stdout.log", b"")
        adapter_stderr = self._output_binding("adapter.stderr.log", b"")
        base = self._output_binding("base-q8_0.gguf", self.base_payload)
        adapter = self._output_binding("adapter-bf16.gguf", self.adapter_payload)
        base_revision = self.worker_argv[
            self.worker_argv.index("--base-revision") + 1]
        commands = replay._expected_conversion_commands(
            self.runtime_manifest,
            base_revision=base_revision,
        )
        manifest_payload = self.runtime_manifest_path.read_bytes()
        host_namespace_inode = int(self.worker_argv[
            self.worker_argv.index("--host-cgroup-namespace-inode") + 1])
        expected_pids_max = int(self.worker_argv[
            self.worker_argv.index("--expected-pids-max") + 1])
        expected_uid = int(self.worker_argv[
            self.worker_argv.index("--expected-uid") + 1])
        expected_gid = int(self.worker_argv[
            self.worker_argv.index("--expected-gid") + 1])
        namespace_inode = (host_namespace_inode if self.cgroup_drift
                           else host_namespace_inode + 1)
        body = {
            "schema": replay.WORKER_EVIDENCE_SCHEMA,
            "mode": "closed_cpu_conversion_runtime",
            "non_authoritative": True,
            "runtime_preflight_passed": True,
            "conversion_outputs_created": True,
            "conversion_runtime_closed_observed": True,
            "runtime_manifest": {
                "path": replay.RUNTIME_MANIFEST_PATH,
                "byte_length": len(manifest_payload),
                "sha256": self.runtime_manifest_file_sha256,
                "manifest_sha256": self.runtime_manifest["manifest_sha256"],
            },
            "preflight": {
                "uid": expected_uid,
                "gid": expected_gid,
                "capability_sets": {
                    field: replay._ZERO_CAPABILITY_SET
                    for field in (
                        "inheritable", "permitted", "effective", "bounding",
                        "ambient",
                    )
                },
                "seccomp": 2,
                "no_new_privs": 1,
                "environment": {
                    **replay.CONTAINER_ENVIRONMENT,
                    "HOSTNAME": replay.CONTAINER_HOSTNAME,
                },
                "cgroup": {
                    "namespace_inode": namespace_inode,
                    "namespace_link": f"cgroup:[{namespace_inode}]",
                    "host_namespace_inode": host_namespace_inode,
                    "host_namespace_link":
                        f"cgroup:[{host_namespace_inode}]",
                    "private": True,
                    "path": "/",
                    "pids_max": expected_pids_max,
                },
                "mounts": {
                    "root_read_only": True,
                    "input_read_only": True,
                    "sys_read_only": True,
                    "cgroup_read_only": True,
                    "output_writable": True,
                    "writable_pseudo_mounts":
                        sorted([
                            *replay.EXPECTED_WRITABLE_PSEUDO_MOUNTS,
                            *([replay.OPTIONAL_WRITABLE_PSEUDO_MOUNT]
                              if self.optional_pseudo_mount else []),
                        ], key=lambda item: item["path"]),
                    "unexpected_writable_mounts": [],
                },
                "devices": {
                    "observed": replay.EXPECTED_DEVICE_NODES,
                    "unexpected": [],
                    "gpu": [],
                },
                "input_symlink_free": True,
                "network_interfaces": ["lo"],
                "torch_version": self.runtime_manifest["cpu_only"]["torch_version"],
                "torch_cuda_version": None,
                "torch_cuda_available": False,
                "torch_cuda_built": False,
            },
            "limits": {
                "max_log_bytes_per_stream": self.max_log_bytes,
                "conversion_timeout_seconds_per_command": self.conversion_timeout,
            },
            "conversions": {
                "base": {
                    "command": commands["base"],
                    "command_sha256": replay.canonical_sha256(commands["base"]),
                    "exit_code": 0,
                    "stdout": base_stdout,
                    "stderr": base_stderr,
                    "generated": base,
                },
                "adapter": {
                    "command": commands["adapter"],
                    "command_sha256": replay.canonical_sha256(commands["adapter"]),
                    "exit_code": 0,
                    "stdout": adapter_stdout,
                    "stderr": adapter_stderr,
                    "generated": adapter,
                },
            },
            **{field: False for field in replay.REPORT_FALSE_FIELDS},
        }
        evidence = {**body, "evidence_sha256": replay.canonical_sha256(body)}
        if self.authority_drift:
            body["model_authority"] = True
            evidence = {**body, "evidence_sha256": replay.canonical_sha256(body)}
        _publish(
            self.output_root / "worker-evidence.json",
            replay.canonical_bytes(evidence, pretty=True),
        )


def _fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    config_drift: str | None = None,
    image_drift: bool = False,
    timeout: bool = False,
    leave_residue: bool = False,
    authority_drift: bool = False,
    cgroup_drift: bool = False,
    optional_pseudo_mount: bool = False,
    attach_flood: bool = False,
    create_timeout_after_side_effect: bool = False,
    create_timeout_delayed_side_effect: bool = False,
    create_nonzero_delayed_side_effect: bool = False,
    create_nonzero_without_side_effect: bool = False,
    create_timeout_without_side_effect: bool = False,
    remove_timeout_after_side_effect: bool = False,
    replace_name_before_remove: bool = False,
    swap_client: bool = False,
    revision: str = "1a0fc698cf883c4f5c325f026ca79f0ebd9955a5",
) -> tuple[dict[str, Any], DockerLifecycle]:
    monkeypatch.setattr(replay.os, "getuid", lambda: 12_345)
    monkeypatch.setattr(replay.os, "getgid", lambda: 23_456)
    sources_root = tmp_path / "sources"
    scratch_root = tmp_path / "scratch"
    report_root = tmp_path / "reports"
    sources_root.mkdir()
    scratch_root.mkdir()
    report_root.mkdir()
    role = replay.v1.SEMANTIC_ROLE
    repository = "example/base"
    packet = sources_root / "packet"
    snapshot = sources_root / revision
    snapshot.mkdir()
    manifest_sha, _ = _training_packet(
        packet,
        snapshot,
        role=role,
        repository=repository,
        revision=revision,
    )
    implementation, commit, sources = _implementation_repo(
        sources_root / "implementation")
    runtime_path = sources_root / "runtime-manifest.json"
    runtime_value, runtime_file_sha = _runtime_manifest(
        runtime_path,
        worker_payload=(implementation / replay.IMAGE_BUILD_WORKER_SOURCE).read_bytes(),
        lock_payload=(implementation / replay.IMAGE_BUILD_LOCK_SOURCE).read_bytes(),
    )
    monkeypatch.setattr(replay, "RUNNING_SOURCE_PATH", sources[0])
    monkeypatch.setattr(replay, "V1_SOURCE_PATH", sources[1])
    monkeypatch.setattr(replay, "VALIDATOR_SOURCE_PATH", sources[2])
    monkeypatch.setattr(
        replay.v1,
        "_validate_training_inputs",
        lambda *args, **kwargs: {
            "base_snapshot": {"files": 3, "weight_shards": 1},
            "adapter": {"tensor_count": 2, "tensor_elements": 7},
        },
    )
    monkeypatch.setattr(
        replay.validator,
        "validate_adapter",
        lambda *args, **kwargs: {"tensor_count": 2, "tensor_elements": 7},
    )
    base_payload = b"deployed base q8_0\n"
    adapter_payload = b"deployed adapter bf16\n"
    expected_base = sources_root / "expected-base.gguf"
    expected_adapter = sources_root / "expected-adapter.gguf"
    _publish(expected_base, base_payload)
    _publish(expected_adapter, adapter_payload)
    git_path = tmp_path / "git"
    git_path.write_bytes(b"#!/bin/false\n")
    git_path.chmod(0o755)
    docker_path = tmp_path / "docker"
    docker_path.write_bytes(b"#!/bin/false\n")
    docker_path.chmod(0o755)
    runc_path = tmp_path / "runc"
    runc_path.write_bytes(b"#!/bin/false\n")
    runc_path.chmod(0o755)
    docker_socket_path = tmp_path / "docker.sock"
    socket_handle = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    socket_handle.bind(str(docker_socket_path))
    monkeypatch.setattr(replay, "GOVERNED_GIT_EXECUTABLE", git_path)
    monkeypatch.setattr(replay, "GOVERNED_DOCKER_EXECUTABLE", docker_path)
    monkeypatch.setattr(replay, "GOVERNED_RUNC_EXECUTABLE", runc_path)
    monkeypatch.setattr(replay, "GOVERNED_DOCKER_SOCKET", docker_socket_path)
    monkeypatch.setattr(
        replay, "_require_root_owned_posture", lambda *args, **kwargs: None)
    image_id = "sha256:" + "e" * 64
    image_build_report = sources_root / "image-build-report.json"
    _, image_build_report_file_sha = _image_build_report(
        image_build_report,
        implementation=implementation,
        commit=commit,
        image_id=image_id,
        git_path=git_path,
        docker_path=docker_path,
        runc_path=runc_path,
        docker_socket_path=docker_socket_path,
        runtime_manifest_path=runtime_path,
        runtime_manifest=runtime_value,
    )
    max_log_bytes = 4096
    conversion_timeout = 1
    pids_limit = 64
    lifecycle = DockerLifecycle(
        image_id=image_id,
        runtime_manifest=runtime_value,
        runtime_manifest_path=runtime_path,
        runtime_manifest_file_sha256=runtime_file_sha,
        base_payload=base_payload,
        adapter_payload=adapter_payload,
        max_log_bytes=max_log_bytes,
        conversion_timeout=conversion_timeout,
        pids_limit=pids_limit,
        config_drift=config_drift,
        image_drift=image_drift,
        timeout=timeout,
        leave_residue=leave_residue,
        authority_drift=authority_drift,
        cgroup_drift=cgroup_drift,
        optional_pseudo_mount=optional_pseudo_mount,
        attach_flood=attach_flood,
        create_timeout_after_side_effect=create_timeout_after_side_effect,
        create_timeout_delayed_side_effect=create_timeout_delayed_side_effect,
        create_nonzero_delayed_side_effect=create_nonzero_delayed_side_effect,
        create_nonzero_without_side_effect=create_nonzero_without_side_effect,
        create_timeout_without_side_effect=create_timeout_without_side_effect,
        remove_timeout_after_side_effect=remove_timeout_after_side_effect,
        replace_name_before_remove=replace_name_before_remove,
        socket_handle=socket_handle,
        client_path=docker_path,
        swap_client=swap_client,
    )
    monkeypatch.setattr(replay, "_run_host_command", lifecycle)
    kwargs = {
        "packet_dir": packet,
        "expected_manifest_sha256": manifest_sha,
        "base_snapshot_dir": snapshot,
        "role": role,
        "base_repository": repository,
        "base_revision": revision,
        "runtime_image_id": image_id,
        "image_build_report": image_build_report,
        "expected_image_build_report_sha256": image_build_report_file_sha,
        "runtime_manifest": runtime_path,
        "expected_runtime_manifest_file_sha256": runtime_file_sha,
        "implementation_repo": implementation,
        "expected_implementation_commit": commit,
        "expected_base_gguf": expected_base,
        "expected_adapter_gguf": expected_adapter,
        "runtime_lora_scale": "4.0",
        "scratch_root": scratch_root,
        "output": report_root / "report.json",
        "git_executable": git_path,
        "docker_executable": docker_path,
        "docker_socket": docker_socket_path,
        "runc_executable": runc_path,
        "pids_limit": pids_limit,
        "max_log_bytes": max_log_bytes,
        "conversion_timeout_seconds": conversion_timeout,
        "container_timeout_seconds": 32,
    }
    return kwargs, lifecycle


@pytest.mark.parametrize("revision", [
    "1a0fc698cf883c4f5c325f026ca79f0ebd9955a5",
    "b968826d9c46dd6066d109eabc6255188de91218",
])
def test_closed_replay_stages_inputs_and_keeps_all_authority_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    revision: str,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch, revision=revision)
    original_write = lifecycle._write_worker_outputs

    def authenticate_staged_readme() -> None:
        assert lifecycle.input_root is not None
        readme = lifecycle.input_root / "adapter" / "README.md"
        assert readme.read_bytes() == ADAPTER_README_PAYLOAD
        assert stat.S_IMODE(os.lstat(readme).st_mode) == 0o444
        original_write()

    lifecycle._write_worker_outputs = authenticate_staged_readme

    report = replay.run_conversion_replay(**kwargs)

    assert json.loads(kwargs["output"].read_text(encoding="utf-8")) == report
    assert stat.S_IMODE(os.lstat(kwargs["output"]).st_mode) == 0o444
    assert report["conversion_reproduced"] is True
    assert report["staged_inputs_authenticated"] is True
    assert report["conversion_runtime_closed_observed"] is True
    assert all(report[field] is False for field in replay.REPORT_FALSE_FIELDS)
    assert report["conversion_provenance_reviewed"] is False
    assert report["independent_review_completed"] is False
    assert report["deployment_sha256"] == replay.canonical_sha256(
        report["deployment"])
    assert report["conversion_runtime_sha256"] == replay.canonical_sha256(
        report["conversion_runtime"])
    build_binding = report["conversion_runtime"]["image_build_report"]
    assert build_binding["sha256"] == \
        kwargs["expected_image_build_report_sha256"]
    assert build_binding["runtime_manifest_companion"]["basename"] == \
        kwargs["runtime_manifest"].name
    assert build_binding["build"]["argv"] == replay._expected_image_build_argv(
        build_binding["base_image"]["image_id"])
    assert build_binding["build"]["force_remove_intermediate_containers"] \
        is True
    host_runtime = report["conversion_runtime"]["host_runtime"]
    assert host_runtime["invoking_operator"] == {"uid": 12_345, "gid": 23_456}
    assert host_runtime["host_command_environment"] == \
        replay.HOST_COMMAND_ENVIRONMENT
    assert host_runtime["git_global_arguments"] == \
        list(replay.GIT_GLOBAL_ARGUMENTS)
    assert host_runtime["docker_client"]["sha256"] == _sha(
        kwargs["docker_executable"].read_bytes())
    assert host_runtime["git_client"]["sha256"] == _sha(
        kwargs["git_executable"].read_bytes())
    assert build_binding["host_runtime"]["git_client"] == \
        host_runtime["git_client"]
    assert host_runtime["docker_socket"]["path"] == str(
        kwargs["docker_socket"])
    assert host_runtime["runc"]["commit"] == "v1.4.3-test"
    assert build_binding["host_runtime"]["runc"] == host_runtime["runc"]
    assert host_runtime["docker_server"]["default_runtime"] == "runc"
    host_cgroup = host_runtime["cgroup_namespace"]
    assert host_cgroup["link"] == f"cgroup:[{host_cgroup['inode']}]"
    assert lifecycle.worker_argv[2:4] == ["--base-revision", revision]
    assert lifecycle.worker_argv[-8:] == [
        "--host-cgroup-namespace-inode", str(host_cgroup["inode"]),
        "--expected-pids-max", "64",
        "--expected-uid", "12345",
        "--expected-gid", "23456",
    ]
    assert report["conversion_runtime"]["container"]["user"] == "12345:23456"
    preflight = report["worker_evidence"]["preflight"]
    assert preflight["uid"] == 12_345
    assert preflight["gid"] == 23_456
    assert preflight["environment"]["HOSTNAME"] == replay.CONTAINER_HOSTNAME
    assert preflight["devices"]["observed"] == replay.EXPECTED_DEVICE_NODES
    base_directory = f"{replay.CONTAINER_INPUT}/base/{revision}"
    assert report["replay"]["base"]["command"][2] == base_directory
    adapter_command = report["replay"]["adapter"]["command"]
    assert adapter_command[adapter_command.index("--base") + 1] == \
        base_directory
    assert any(
        item["path"] == f"base/{revision}/config.json"
        for item in report["staged_inputs"]["inventory"]
    )
    assert [
        item["path"] for item in report["staged_inputs"]["inventory"]
        if item["path"].startswith("adapter/")
    ] == list(replay.STAGED_ADAPTER_PATHS)
    assert _binding("adapter/README.md", ADAPTER_README_PAYLOAD) in \
        report["staged_inputs"]["inventory"]
    assert all(command[0].startswith("/proc/self/fd/")
               for command in lifecycle.commands)
    assert report["report_sha256"] == replay.canonical_sha256({
        key: value for key, value in report.items() if key != "report_sha256"
    })
    assert lifecycle.started and lifecycle.removed
    assert lifecycle.start_target == lifecycle.container_id
    assert lifecycle.removal_targets == [lifecycle.container_id]
    assert lifecycle.inspection_targets[-3:] == [
        lifecycle.container_id,
        lifecycle.container_id,
        lifecycle.name,
    ]
    assert not list(kwargs["scratch_root"].glob(
        "english-judge-gguf-replay-v2-*"))


def test_source_path_swap_after_open_cannot_change_staged_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, _ = _fixture(tmp_path, monkeypatch)
    source = kwargs["base_snapshot_dir"] / "config.json"
    expected_sha = _sha(source.read_bytes())
    original_copy = replay._copy_held_descriptor
    swapped = False

    def swap_then_copy(*args, **inner_kwargs):
        nonlocal swapped
        if not swapped and inner_kwargs.get("label") == "base snapshot config.json":
            replacement = source.with_name("replacement")
            replacement.write_bytes(b"hostile replacement\n")
            os.replace(replacement, source)
            swapped = True
        return original_copy(*args, **inner_kwargs)

    monkeypatch.setattr(replay, "_copy_held_descriptor", swap_then_copy)
    report = replay.run_conversion_replay(**kwargs)

    staged = next(
        item for item in report["staged_inputs"]["inventory"]
        if item["path"] == f"base/{kwargs['base_revision']}/config.json"
    )
    assert swapped
    assert staged["sha256"] == expected_sha
    assert source.read_bytes() == b"hostile replacement\n"


def test_staged_copy_failure_never_unlinks_replacement_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    payload = b"held source bytes\n"
    source.write_bytes(payload)
    destination = tmp_path / "stage" / "source"
    descriptor = os.open(source, os.O_RDONLY)
    status = os.fstat(descriptor)

    def replace_and_fail(path: Path, *, label: str, sealed: bool):
        del label, sealed
        path.unlink()
        path.write_bytes(b"replacement survives\n")
        raise ValueError("forced post-copy failure")

    monkeypatch.setattr(replay, "_file_binding", replace_and_fail)
    try:
        with pytest.raises(ValueError, match="forced post-copy failure"):
            replay._copy_held_descriptor(
                descriptor,
                status,
                destination,
                expected=_binding("source", payload),
                label="test source",
            )
    finally:
        os.close(descriptor)

    assert destination.read_bytes() == b"replacement survives\n"


def test_staged_copy_rejects_matching_byte_replacement_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    payload = b"same bytes do not mean same inode\n"
    source.write_bytes(payload)
    destination = tmp_path / "stage" / "source"
    descriptor = os.open(source, os.O_RDONLY)
    status = os.fstat(descriptor)
    original_binding = replay._file_binding

    def replace_then_bind(path: Path, *, label: str, sealed: bool):
        path.unlink()
        path.write_bytes(payload)
        path.chmod(0o444)
        return original_binding(path, label=label, sealed=sealed)

    monkeypatch.setattr(replay, "_file_binding", replace_then_bind)
    try:
        with pytest.raises(ValueError, match="changed pathname identity"):
            replay._copy_held_descriptor(
                descriptor,
                status,
                destination,
                expected=_binding("source", payload),
                label="test source",
            )
    finally:
        os.close(descriptor)

    assert destination.read_bytes() == payload


def test_huggingface_snapshot_symlink_is_dereferenced_into_regular_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    source = kwargs["base_snapshot_dir"] / "config.json"
    payload = source.read_bytes()
    source.unlink()
    blob = tmp_path / "blobs" / "config"
    _publish(blob, payload)
    source.symlink_to(blob)
    observed_modes: list[int] = []
    original_write = lifecycle._write_worker_outputs

    def inspect_then_write() -> None:
        assert lifecycle.input_root is not None
        staged = (
            lifecycle.input_root / "base" / kwargs["base_revision"] /
            "config.json"
        )
        observed_modes.append(os.lstat(staged).st_mode)
        assert not staged.is_symlink()
        original_write()

    lifecycle._write_worker_outputs = inspect_then_write
    replay.run_conversion_replay(**kwargs)

    assert len(observed_modes) == 1
    assert stat.S_ISREG(observed_modes[0])
    assert stat.S_IMODE(observed_modes[0]) == 0o444


def test_manifest_must_bind_adapter_readme_before_container_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    manifest_path = kwargs["packet_dir"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    body["artifacts"]["files"] = [
        item for item in body["artifacts"]["files"]
        if item["path"] != "adapter/README.md"
    ]
    body["artifacts"]["files_sha256"] = replay.canonical_sha256(
        body["artifacts"]["files"])
    manifest = {**body, "manifest_sha256": replay.canonical_sha256(body)}
    manifest_path.chmod(0o644)
    _publish(manifest_path, replay.canonical_bytes(manifest, pretty=True))
    kwargs["expected_manifest_sha256"] = manifest["manifest_sha256"]

    with pytest.raises(ValueError, match="lacks required adapter files"):
        replay.run_conversion_replay(**kwargs)

    assert not any(command[3:4] == ["create"] for command in lifecycle.commands)
    assert not kwargs["output"].exists()


def test_bound_adapter_readme_must_exist_before_container_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    readme = kwargs["packet_dir"] / "adapter" / "README.md"
    readme.unlink()

    with pytest.raises(FileNotFoundError):
        replay.run_conversion_replay(**kwargs)

    assert not any(command[3:4] == ["create"] for command in lifecycle.commands)
    assert not kwargs["output"].exists()


def test_adapter_readme_content_drift_fails_before_container_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    readme = kwargs["packet_dir"] / "adapter" / "README.md"
    readme.chmod(0o644)
    _publish(readme, b"# Hostile replacement model card\n")

    with pytest.raises(ValueError, match="README.md bytes do not match"):
        replay.run_conversion_replay(**kwargs)

    assert not any(command[3:4] == ["create"] for command in lifecycle.commands)
    assert not kwargs["output"].exists()


def test_manifest_traversal_is_rejected_before_container_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    manifest_path = kwargs["packet_dir"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    body["base_model"]["files"][0]["path"] = "../escape"
    body["base_model"]["files_sha256"] = replay.canonical_sha256(
        body["base_model"]["files"])
    manifest = {**body, "manifest_sha256": replay.canonical_sha256(body)}
    manifest_path.chmod(0o644)
    _publish(manifest_path, replay.canonical_bytes(manifest, pretty=True))
    kwargs["expected_manifest_sha256"] = manifest["manifest_sha256"]

    with pytest.raises(ValueError, match="canonical relative POSIX path"):
        replay.run_conversion_replay(**kwargs)

    assert not any(command[3:4] == ["create"] for command in lifecycle.commands)
    assert not kwargs["output"].exists()


def test_base_revision_traversal_is_rejected_before_container_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    kwargs["base_revision"] = "../base"

    with pytest.raises(ValueError, match="lowercase 40-character Git SHA"):
        replay.run_conversion_replay(**kwargs)

    assert not any(command[3:4] == ["create"] for command in lifecycle.commands)
    assert not kwargs["output"].exists()


def test_snapshot_basename_must_match_authenticated_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    mismatched = kwargs["base_snapshot_dir"].with_name("a" * 40)
    kwargs["base_snapshot_dir"].rename(mismatched)
    kwargs["base_snapshot_dir"] = mismatched

    with pytest.raises(ValueError, match="basename must equal"):
        replay.run_conversion_replay(**kwargs)

    assert not any(command[3:4] == ["create"] for command in lifecycle.commands)
    assert not kwargs["output"].exists()


def test_duplicate_manifest_path_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    manifest_path = kwargs["packet_dir"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    body["base_model"]["files"].insert(
        1, dict(body["base_model"]["files"][0]))
    body["base_model"]["files_sha256"] = replay.canonical_sha256(
        body["base_model"]["files"])
    manifest = {**body, "manifest_sha256": replay.canonical_sha256(body)}
    manifest_path.chmod(0o644)
    _publish(manifest_path, replay.canonical_bytes(manifest, pretty=True))
    kwargs["expected_manifest_sha256"] = manifest["manifest_sha256"]

    with pytest.raises(ValueError, match="repeats path"):
        replay.run_conversion_replay(**kwargs)

    assert not any(command[3:4] == ["create"] for command in lifecycle.commands)


def test_nonregular_manifest_source_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    source = kwargs["base_snapshot_dir"] / "config.json"
    source.unlink()
    source.mkdir()

    with pytest.raises(ValueError, match="does not resolve to a regular file"):
        replay.run_conversion_replay(**kwargs)

    assert not any(command[3:4] == ["create"] for command in lifecycle.commands)


@pytest.mark.parametrize(
    ("image_drift", "config_drift", "message"),
    [
        (True, None, "runtime image identity"),
        (False, "network", "container host configuration"),
        (False, "environment", "container environment drifted"),
    ],
)
def test_image_and_inspected_config_drift_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    image_drift: bool,
    config_drift: str | None,
    message: str,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path,
        monkeypatch,
        image_drift=image_drift,
        config_drift=config_drift,
    )

    with pytest.raises(ValueError, match=message):
        replay.run_conversion_replay(**kwargs)

    assert not lifecycle.started
    if not image_drift:
        assert lifecycle.removed
    assert not kwargs["output"].exists()


def test_held_docker_client_path_swap_blocks_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path, monkeypatch, swap_client=True)

    with pytest.raises(ValueError, match="Docker client changed while held"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.client_swapped
    assert not lifecycle.started
    assert not lifecycle.removed
    assert not kwargs["output"].exists()


def test_execution_timeout_forces_removal_and_cleans_scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch, timeout=True)

    with pytest.raises(subprocess.TimeoutExpired):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.started and lifecycle.removed
    assert not kwargs["output"].exists()
    assert not list(kwargs["scratch_root"].glob(
        "english-judge-gguf-replay-v2-*"))


def test_create_timeout_after_daemon_side_effect_reconciles_and_removes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path,
        monkeypatch,
        create_timeout_after_side_effect=True,
    )

    with pytest.raises(subprocess.TimeoutExpired):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.name
    assert not lifecycle.started
    assert lifecycle.removed
    assert not kwargs["output"].exists()
    assert not list(kwargs["scratch_root"].glob(
        "english-judge-gguf-replay-v2-*"))


def test_create_timeout_rechecks_delayed_daemon_side_effect_and_removes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path,
        monkeypatch,
        create_timeout_delayed_side_effect=True,
    )

    with pytest.raises(subprocess.TimeoutExpired):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.creation_visibility_checks == 1
    assert lifecycle.removed
    assert lifecycle.removal_targets == [lifecycle.container_id]
    assert not kwargs["output"].exists()


def test_create_nonzero_rechecks_delayed_daemon_side_effect_and_removes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path,
        monkeypatch,
        create_nonzero_delayed_side_effect=True,
    )

    with pytest.raises(
        ValueError, match="container creation failed with exit 1"
    ):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.creation_visibility_checks == 1
    assert lifecycle.removed
    assert lifecycle.removal_targets == [lifecycle.container_id]
    assert not kwargs["output"].exists()


def test_create_nonzero_with_persistent_absence_stays_unresolved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path,
        monkeypatch,
        create_nonzero_without_side_effect=True,
    )

    with pytest.raises(
        ValueError, match="container creation failed with exit 1"
    ) as captured:
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.creation_visibility_checks == 21
    assert not lifecycle.removed
    assert any(
        "creation completion is unresolved" in note
        and lifecycle.name in note
        for note in getattr(captured.value, "__notes__", [])
    )
    assert not kwargs["output"].exists()


def test_create_timeout_with_instant_absence_stays_explicitly_unresolved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path,
        monkeypatch,
        create_timeout_without_side_effect=True,
    )

    with pytest.raises(subprocess.TimeoutExpired) as captured:
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.creation_visibility_checks == 21
    assert not lifecycle.removed
    assert any(
        "creation completion is unresolved" in note
        and lifecycle.name in note
        for note in getattr(captured.value, "__notes__", [])
    )
    assert not kwargs["output"].exists()


def test_remove_timeout_after_daemon_side_effect_accepts_exact_absence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path,
        monkeypatch,
        remove_timeout_after_side_effect=True,
    )

    report = replay.run_conversion_replay(**kwargs)

    assert report["conversion_reproduced"] is True
    assert lifecycle.started and lifecycle.removed
    assert kwargs["output"].exists()


def test_cleanup_never_removes_same_name_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path,
        monkeypatch,
        replace_name_before_remove=True,
    )

    with pytest.raises(RuntimeError, match="name was replaced"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.started
    assert lifecycle.name_replaced
    assert lifecycle.removal_targets == [lifecycle.container_id]
    assert not kwargs["output"].exists()


def test_container_residue_blocks_report_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch, leave_residue=True)

    with pytest.raises(RuntimeError, match="container residue"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.started and lifecycle.removed
    assert not kwargs["output"].exists()
    assert not list(kwargs["scratch_root"].glob(
        "english-judge-gguf-replay-v2-*"))


def test_output_mismatch_fails_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    lifecycle.adapter_payload = b"different adapter\n"

    with pytest.raises(ValueError, match="adapter GGUF replay mismatch"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.removed
    assert not kwargs["output"].exists()


def test_worker_cannot_assert_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path, monkeypatch, authority_drift=True)

    with pytest.raises(ValueError, match="model_authority must be false"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.removed
    assert not kwargs["output"].exists()


def test_worker_must_observe_private_cgroup_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path, monkeypatch, cgroup_drift=True)

    with pytest.raises(ValueError, match="worker cgroup preflight drifted"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.removed
    assert not kwargs["output"].exists()


def test_known_optional_masked_proc_mount_is_accepted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(
        tmp_path, monkeypatch, optional_pseudo_mount=True)

    report = replay.run_conversion_replay(**kwargs)

    assert report["conversion_runtime_closed_observed"] is True
    assert lifecycle.removed


def test_root_invoking_identity_is_rejected_before_runtime_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(replay.os, "getuid", lambda: 0)

    with pytest.raises(ValueError, match="host operator UID"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.commands == []


@pytest.mark.parametrize(
    ("argument", "label"),
    [
        ("docker_executable", "Docker executable"),
        ("runc_executable", "runc executable"),
        ("docker_socket", "Docker Unix socket"),
        ("git_executable", "Git executable"),
    ],
)
def test_non_governed_host_runtime_paths_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argument: str,
    label: str,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    kwargs[argument] = tmp_path / f"alternate-{argument}"

    with pytest.raises(ValueError, match=rf"{label} must be"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.commands == []


def test_group_writable_runtime_parent_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsafe = tmp_path / "unsafe-runtime"
    unsafe.mkdir()
    unsafe.chmod(0o777)
    executable = unsafe / "docker"
    executable.write_bytes(b"#!/bin/false\n")
    executable.chmod(0o755)
    real_lstat = os.lstat

    def root_owned_lstat(path: str | os.PathLike[str]):
        observed = real_lstat(path)
        return SimpleNamespace(st_mode=observed.st_mode, st_uid=0)

    monkeypatch.setattr(replay.os, "lstat", root_owned_lstat)
    with pytest.raises(ValueError, match="parent chain is group/other-writable"):
        replay._require_root_owned_posture(
            executable, label="Docker executable", socket_leaf=False)


def test_other_writable_docker_socket_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket_path = tmp_path / "docker.sock"
    handle = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    handle.bind(str(socket_path))
    socket_path.chmod(0o666)
    real_lstat = os.lstat

    def root_owned_lstat(path: str | os.PathLike[str]):
        observed = real_lstat(path)
        mode = observed.st_mode if Path(path) == socket_path \
            else observed.st_mode & ~0o022
        return SimpleNamespace(st_mode=mode, st_uid=0)

    monkeypatch.setattr(replay.os, "lstat", root_owned_lstat)
    try:
        with pytest.raises(ValueError, match="leaf is group/other-writable"):
            replay._require_root_owned_posture(
                socket_path, label="Docker Unix socket", socket_leaf=True)
    finally:
        handle.close()


def test_scratch_parent_cannot_contain_protected_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    kwargs["scratch_root"] = kwargs["packet_dir"].parent

    with pytest.raises(ValueError, match="scratch parent overlaps protected"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.commands == []
    assert not list(kwargs["scratch_root"].glob(
        "english-judge-gguf-replay-v2-*"))


@pytest.mark.parametrize(
    "source_argument",
    ["packet_dir", "base_snapshot_dir", "implementation_repo"],
)
def test_report_output_cannot_be_nested_in_protected_source_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_argument: str,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    kwargs["output"] = kwargs[source_argument] / "nested-report.json"

    with pytest.raises(ValueError, match="report output overlaps protected"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.commands == []
    assert not kwargs["output"].exists()


@pytest.mark.parametrize(
    "source_argument",
    [
        "runtime_manifest", "image_build_report", "expected_base_gguf",
        "expected_adapter_gguf",
    ],
)
def test_report_cannot_overwrite_protected_bound_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_argument: str,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    kwargs["output"] = kwargs[source_argument]

    with pytest.raises(FileExistsError):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.commands == []


def test_image_build_report_file_digest_is_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    kwargs["expected_image_build_report_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="report file digest mismatch"):
        replay.run_conversion_replay(**kwargs)

    assert all(
        command[1:1 + len(replay.GIT_GLOBAL_ARGUMENTS)] ==
        list(replay.GIT_GLOBAL_ARGUMENTS)
        for command in lifecycle.commands
    )


@pytest.mark.parametrize(
    ("drift", "message"),
    [
        ("image", "image-build image binding drifted"),
        ("image_absence", "image-build image binding drifted"),
        ("source", "image-build implementation lineage drifted"),
        ("companion", "runtime-manifest companion drifted"),
        ("wheelhouse", "wheelhouse count differs from lock"),
        ("context", "context totals drifted"),
        ("base_image", "base image differs from image-build evidence"),
        ("host_runtime", "Docker server differs from live runtime"),
        ("git_runtime", "host objects differ from live runtime"),
        ("runc_runtime", "host objects differ from live runtime"),
        ("runc_daemon", "Docker server binding drifted"),
        ("argv", "execution evidence drifted"),
    ],
)
def test_image_build_report_internal_bindings_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
    message: str,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)

    def mutate(report: dict[str, Any]) -> None:
        if drift == "image":
            report["image"]["image_id"] = "sha256:" + "f" * 64
        elif drift == "image_absence":
            report["image"]["absent_before_build"] = False
        elif drift == "source":
            report["implementation"]["sources"][
                replay.IMAGE_BUILD_WORKER_SOURCE]["sha256"] = "0" * 64
        elif drift == "companion":
            report["runtime_manifest_companion"]["basename"] = "other.json"
        elif drift == "wheelhouse":
            report["wheelhouse"]["wheel_count"] = 2
        elif drift == "context":
            report["build_context"]["byte_length"] += 1
        elif drift == "base_image":
            report["base_image"]["inspect_sha256"] = "0" * 64
        elif drift == "host_runtime":
            report["host_runtime"]["docker_server"]["server_id"] = "other"
        elif drift == "git_runtime":
            report["host_runtime"]["git_client"]["sha256"] = "0" * 64
        elif drift == "runc_runtime":
            report["host_runtime"]["runc"]["version_output_sha256"] = \
                "0" * 64
        elif drift == "runc_daemon":
            report["host_runtime"]["docker_server"]["runc_commit"]["id"] = \
                "other"
        else:
            report["build"]["argv"][5] = "--no-rm"
            report["build"]["argv_sha256"] = replay.canonical_sha256(
                report["build"]["argv"])

    _rewrite_build_report(kwargs, mutate)
    with pytest.raises(ValueError, match=message):
        replay.run_conversion_replay(**kwargs)

    assert not any("create" in command for command in lifecycle.commands)


def test_host_command_environment_ignores_ambient_path_and_git_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", "/malicious")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/malicious/config")
    monkeypatch.setenv("GIT_DIR", "/malicious/repository")
    monkeypatch.setenv("GIT_REPLACE_REF_BASE", "refs/evil/")
    script = (
        "import json,os; print(json.dumps({"
        "'PATH':os.environ.get('PATH'),"
        "'GIT_CONFIG_GLOBAL':os.environ.get('GIT_CONFIG_GLOBAL'),"
        "'GIT_DIR':os.environ.get('GIT_DIR'),"
        "'GIT_REPLACE_REF_BASE':os.environ.get('GIT_REPLACE_REF_BASE')}))"
    )

    result = replay._run_host_command(
        [sys.executable, "-c", script], timeout=5)

    assert json.loads(result.stdout) == {
        "PATH": "/usr/bin:/bin",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_DIR": None,
        "GIT_REPLACE_REF_BASE": None,
    }


def test_git_lineage_ignores_replace_refs_and_repo_fsmonitor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch)
    repository = kwargs["implementation_repo"]
    marker = tmp_path / "fsmonitor-ran"
    monitor = tmp_path / "hostile-fsmonitor.sh"
    monitor.write_text(
        f"#!/bin/sh\ntouch '{marker}'\nexit 0\n", encoding="utf-8")
    monitor.chmod(0o755)
    _git(repository, "config", "core.fsmonitor", str(monitor))
    relative = replay.IMPLEMENTATION_SOURCES[0]
    original_blob = _git(
        repository, "rev-parse", f"HEAD:{relative}")
    replacement = subprocess.run(
        ["/usr/bin/git", "-C", str(repository), "hash-object", "-w", "--stdin"],
        check=True,
        input="hostile replacement\n",
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()
    _git(repository, "replace", original_blob, replacement)

    report = replay.run_conversion_replay(**kwargs)

    assert not marker.exists()
    assert report["implementation"]["commit"] == \
        kwargs["expected_implementation_commit"]
    git_commands = [
        command for command in lifecycle.commands
        if "-C" in command and "--host" not in command
    ]
    assert git_commands
    assert all(
        command[1:1 + len(replay.GIT_GLOBAL_ARGUMENTS)] ==
        list(replay.GIT_GLOBAL_ARGUMENTS)
        for command in git_commands
    )


def test_streaming_host_capture_fails_at_first_over_cap_byte() -> None:
    with pytest.raises(ValueError, match="stdout exceeded capture limit"):
        replay._run_host_command(
            [sys.executable, "-c", "import os; os.write(1, b'x' * 65)"],
            timeout=5,
            max_output_bytes=64,
        )


def test_host_capture_deadline_survives_early_pipe_close() -> None:
    command = (
        "import os,time; os.close(1); os.close(2); time.sleep(10)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        replay._run_host_command(
            [sys.executable, "-c", command],
            timeout=0.05,
            max_output_bytes=64,
        )


def test_host_capture_kills_pipe_holding_descendant_after_leader_exit(
    tmp_path: Path,
) -> None:
    pid_path = tmp_path / "descendant.pid"
    script = (
        "import os,signal,time; child=os.fork(); "
        f"fd=os.open({str(pid_path)!r},os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600) "
        "if child else -1; "
        "os.write(fd,str(child).encode()) if child else None; "
        "os.close(fd) if child else None; "
        "os._exit(0) if child else None; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)"
    )
    descendant = -1

    try:
        with pytest.raises(subprocess.TimeoutExpired):
            replay._run_host_command(
                [sys.executable, "-c", script],
                timeout=0.2,
                max_output_bytes=64,
            )
        descendant = int(pid_path.read_text(encoding="utf-8"))
        proc_status = Path(f"/proc/{descendant}/stat")

        def read_state() -> str | None:
            try:
                return proc_status.read_text(encoding="utf-8").rsplit(
                    ")", 1)[1].split()[0]
            except (FileNotFoundError, ProcessLookupError):
                return None
            except OSError as error:
                if error.errno == errno.ENOENT:
                    return None
                raise

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            state = read_state()
            if state is None or state == "Z":
                break
            time.sleep(0.02)
        state = read_state()
        assert state is None or state == "Z"
    finally:
        if descendant > 0:
            try:
                os.kill(descendant, 9)
            except ProcessLookupError:
                pass


def test_attach_flood_is_bounded_and_container_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, lifecycle = _fixture(tmp_path, monkeypatch, attach_flood=True)

    with pytest.raises(ValueError, match="execution exceeded host capture limit"):
        replay.run_conversion_replay(**kwargs)

    assert lifecycle.started and lifecycle.removed
    assert not kwargs["output"].exists()


def test_no_overwrite_and_restrictive_umask_still_publish_0444(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs, _ = _fixture(tmp_path, monkeypatch)
    previous = os.umask(0o077)
    try:
        replay.run_conversion_replay(**kwargs)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(os.lstat(kwargs["output"]).st_mode) == 0o444

    with pytest.raises(FileExistsError):
        replay.run_conversion_replay(**kwargs)

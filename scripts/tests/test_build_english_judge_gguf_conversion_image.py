from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import time

import pytest


SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = SCRIPTS_ROOT / "build_english_judge_gguf_conversion_image.py"
SPEC = importlib.util.spec_from_file_location(
    "build_english_judge_gguf_conversion_image", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
builder = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = builder
SPEC.loader.exec_module(builder)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def _commit(repo: Path) -> tuple[str, str]:
    _git(repo, "add", "--all")
    _git(
        repo,
        "-c", "user.name=Test",
        "-c", "user.email=test@example.invalid",
        "commit", "-m", "fixture",
    )
    return _git(repo, "rev-parse", "HEAD"), _git(
        repo, "rev-parse", "HEAD^{tree}")


def _llama_repo(tmp_path: Path, *, symlink: bool = False) \
        -> tuple[Path, str, str, int, int]:
    repo = tmp_path / "llama.cpp"
    repo.mkdir()
    _git(repo, "init", "-q")
    files = {
        "convert_hf_to_gguf.py": b"print('base')\n",
        "convert_lora_to_gguf.py": b"print('adapter')\n",
        "conversion/convert.py": b"VALUE = 1\n",
        "gguf-py/gguf/__init__.py": b"VERSION = 1\n",
        "models/templates/model.jinja": b"{{ value }}\n",
        "conversion/tests/ignored.py": b"raise AssertionError\n",
    }
    for relative, payload in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    if symlink:
        (repo / "conversion" / "escape.py").symlink_to("convert.py")
    commit, tree = _commit(repo)
    included = {
        relative: payload for relative, payload in files.items()
        if "/tests/" not in relative
    }
    if symlink:
        count = len(included) + 1
    else:
        count = len(included)
    return repo, commit, tree, count, sum(map(len, included.values()))


def _wheel_fixture(tmp_path: Path) -> tuple[Path, bytes, bytes]:
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    payload = b"synthetic wheel bytes\n"
    wheel = wheelhouse / "demo_pkg-1.2.3-py3-none-any.whl"
    wheel.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    lock = f"demo-pkg==1.2.3 --hash=sha256:{digest}\n".encode()
    return wheelhouse, payload, lock


def _extraction_container_record(
    *,
    name: str,
    owner: str,
    image_id: str,
    container_id: str,
) -> dict[str, object]:
    return {
        "Id": container_id,
        "Name": f"/{name}",
        "Image": image_id,
        "Config": {"Labels": {builder.EXTRACTION_OWNER_LABEL: owner}},
        "State": {"Status": "created"},
    }


def test_hash_lock_and_wheelhouse_are_exact(tmp_path: Path) -> None:
    wheelhouse, payload, lock_payload = _wheel_fixture(tmp_path)
    lock = builder.parse_hash_lock(lock_payload)
    root, inventory = builder.validate_wheelhouse(wheelhouse, lock)
    assert root == wheelhouse
    assert inventory == [{
        "filename": "demo_pkg-1.2.3-py3-none-any.whl",
        "name": "demo-pkg",
        "version": "1.2.3",
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }]


def test_control_plane_capture_fails_on_first_over_cap_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(builder, "MAX_CAPTURE_BYTES", 1024)
    with pytest.raises(ValueError, match="stdout exceeded the capture limit"):
        builder._capture([
            sys.executable,
            "-c",
            "import os; os.write(1, b'x' * 1025)",
        ])


def test_control_plane_capture_keeps_deadline_after_pipes_close() -> None:
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="exceeded its timeout"):
        builder._capture([
            sys.executable,
            "-c",
            "import os,time; os.close(1); os.close(2); time.sleep(5)",
        ], timeout=1)
    assert time.monotonic() - started < 4


def test_control_plane_timeout_kills_pipe_holding_descendant(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "process-group.txt"
    script = (
        "import os,signal,sys,time\n"
        "child=os.fork()\n"
        "if child:\n"
        " os._exit(0)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1],'w').write(str(os.getpid()))\n"
        "while True: time.sleep(1)\n"
    )
    with pytest.raises(TimeoutError, match="exceeded its timeout"):
        builder._capture(
            [sys.executable, "-c", script, str(marker)], timeout=1)
    descendant = int(marker.read_text(encoding="ascii"))
    proc_stat = Path(f"/proc/{descendant}/stat")
    deadline = time.monotonic() + 2
    while proc_stat.exists() and time.monotonic() < deadline:
        try:
            state = proc_stat.read_text(encoding="ascii").rsplit(")", 1)[
                1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return
        if state == "Z":
            return
        time.sleep(0.02)
    try:
        final_state = proc_stat.read_text(encoding="ascii").rsplit(")", 1)[
            1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return
    if final_state == "Z":
        return
    try:
        os.kill(descendant, signal.SIGKILL)
    except ProcessLookupError:
        return
    pytest.fail("pipe-holding descendant remained live after timeout")


def test_hash_lock_rejects_unpinned_and_gpu_dependencies() -> None:
    with pytest.raises(ValueError, match="one pin and one hash"):
        builder.parse_hash_lock(b"demo==1.0\n")
    with pytest.raises(ValueError, match="GPU package"):
        builder.parse_hash_lock(
            b"nvidia-cuda-runtime==1.0 --hash=sha256:" + b"a" * 64 + b"\n")
    with pytest.raises(ValueError, match="GPU package"):
        builder.parse_hash_lock(
            b"triton==1.0 --hash=sha256:" + b"a" * 64 + b"\n")


def test_wheelhouse_rejects_extra_and_mismatched_wheels(tmp_path: Path) -> None:
    wheelhouse, _payload, lock_payload = _wheel_fixture(tmp_path)
    lock = builder.parse_hash_lock(lock_payload)
    (wheelhouse / "extra-1.0-py3-none-any.whl").write_bytes(b"extra")
    with pytest.raises(ValueError, match="not authorized"):
        builder.validate_wheelhouse(wheelhouse, lock)
    (wheelhouse / "extra-1.0-py3-none-any.whl").unlink()
    (wheelhouse / "demo_pkg-1.2.3-py3-none-any.whl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the lock"):
        builder.validate_wheelhouse(wheelhouse, lock)


def test_llama_closure_is_commit_bound_filtered_and_sealed(
    tmp_path: Path,
) -> None:
    repo, commit, _tree, count, byte_length = _llama_repo(tmp_path)
    destination = tmp_path / "context" / "llama.cpp"
    with builder._trusted_git() as git:
        result = builder.stage_llama_closure(
            git,
            repo,
            commit=commit,
            destination=destination,
            expected_file_count=count,
            expected_byte_length=byte_length,
        )
    assert result["file_count"] == 5
    assert result["byte_length"] == byte_length
    assert not (destination / "conversion/tests/ignored.py").exists()
    files = [path for path in destination.rglob("*") if path.is_file()]
    assert len(files) == 5
    assert all(stat.S_IMODE(os.lstat(path).st_mode) == 0o444 for path in files)


def test_llama_closure_rejects_committed_symlink(tmp_path: Path) -> None:
    repo, commit, _tree, count, byte_length = _llama_repo(
        tmp_path, symlink=True)
    with pytest.raises(ValueError, match="non-file"):
        with builder._trusted_git() as git:
            builder.stage_llama_closure(
                git,
                repo,
                commit=commit,
                destination=tmp_path / "output",
                expected_file_count=count,
                expected_byte_length=byte_length,
            )


def test_llama_closure_rejects_worktree_blob_drift(tmp_path: Path) -> None:
    repo, commit, _tree, count, byte_length = _llama_repo(tmp_path)
    (repo / "conversion/convert.py").write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="committed Git blob"):
        with builder._trusted_git() as git:
            builder.stage_llama_closure(
                git,
                repo,
                commit=commit,
                destination=tmp_path / "output",
                expected_file_count=count,
                expected_byte_length=byte_length,
            )


def test_docker_build_argv_is_closed_and_exact(tmp_path: Path) -> None:
    command = builder.build_docker_arguments(
        docker_executable=Path("/usr/bin/docker"),
        docker_host="unix:///var/run/docker.sock",
        base_image_id="sha256:" + "a" * 64,
        context=tmp_path / "context",
        iidfile=tmp_path / "image-id.txt",
    )
    assert command[:6] == [
        "/usr/bin/docker", "--host", "unix:///var/run/docker.sock",
        "build", "--force-rm", "--network=none",
    ]
    assert "--pull=false" in command
    assert "--no-cache" in command
    assert "--platform=linux/amd64" in command
    assert "PYTHON_BASE_IMAGE=sha256:" + "a" * 64 in command
    assert command[-1] == str(tmp_path / "context")


def test_docker_environment_forces_builtin_legacy_builder(tmp_path: Path) -> None:
    environment = builder._docker_environment(tmp_path)
    assert environment["DOCKER_BUILDKIT"] == "0"
    assert environment["DOCKER_CONFIG"] == str(tmp_path / "docker-config")


def test_final_image_closes_cpu_thread_pools() -> None:
    expected = {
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
    assert builder.CPU_THREAD_ENVIRONMENT == expected
    assert {
        key: builder.EXPECTED_IMAGE_ENVIRONMENT[key] for key in expected
    } == expected
    dockerfile = (
        SCRIPTS_ROOT.parent / builder.DOCKERFILE_REL).read_text(encoding="utf-8")
    for key, value in expected.items():
        assert f"{key}={value}" in dockerfile


def test_image_identity_rejects_named_or_tagged_references() -> None:
    digest = "sha256:" + "a" * 64
    assert builder._image_id(digest, "image") == digest
    for reference in (f"python@{digest}", "python:3.12.8", "a" * 64):
        with pytest.raises(ValueError, match="exact local sha256 image ID"):
            builder._image_id(reference, "image")


def test_docker_socket_binding_detects_replacement(tmp_path: Path) -> None:
    endpoint = tmp_path / "docker.sock"
    first = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        first.bind(str(endpoint))
        binding = builder._bind_socket(endpoint)
        first.close()
        endpoint.unlink()
        replacement.bind(str(endpoint))
        with pytest.raises(ValueError, match="changed while bound"):
            builder._require_bound_socket(binding)
    finally:
        first.close()
        replacement.close()


def test_unpublished_image_cleanup_reconciles_remove_timeout_after_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_id = "sha256:" + "a" * 64
    server = {"server_id": "stable"}
    docker = builder.HeldExecutable(9, Path("/usr/bin/docker"), (), {})
    endpoint = builder.BoundSocket(Path("/run/docker.sock"), (), {})
    inventories = iter(({image_id}, set()))
    calls: list[list[str]] = []
    monkeypatch.setattr(
        builder,
        "_inspect_docker_runtime",
        lambda *_args, **_kwargs: server,
    )
    monkeypatch.setattr(
        builder,
        "_local_image_ids",
        lambda *_args, **_kwargs: next(inventories),
    )
    monkeypatch.setattr(
        builder,
        "_inspect_image",
        lambda *_args, **_kwargs: ({
            "Id": image_id,
            "RepoTags": [],
            "RepoDigests": [],
        }, "b" * 64),
    )

    def fake_docker(
        _docker: object,
        _socket: object,
        arguments: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(arguments)
        if arguments[:2] == ["image", "rm"]:
            raise TimeoutError("client timed out after daemon removed image")
        return subprocess.CompletedProcess(arguments, 0, b"", b"")

    monkeypatch.setattr(builder, "_docker", fake_docker)

    assert builder._remove_exact_unpublished_image_held(
        docker,
        endpoint,
        environment={},
        image_id=image_id,
        expected_inspect_sha256="b" * 64,
        expected_server=server,
        expected_runc={"version": "1.2.3", "commit": "v1.2.3"},
    ) is True
    assert ["image", "rm", image_id] in calls
    assert all("--force" not in call for call in calls)


def test_unpublished_image_cleanup_refuses_tagged_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_id = "sha256:" + "a" * 64
    server = {"server_id": "stable"}
    docker = builder.HeldExecutable(9, Path("/usr/bin/docker"), (), {})
    endpoint = builder.BoundSocket(Path("/run/docker.sock"), (), {})
    monkeypatch.setattr(
        builder,
        "_inspect_docker_runtime",
        lambda *_args, **_kwargs: server,
    )
    monkeypatch.setattr(
        builder,
        "_local_image_ids",
        lambda *_args, **_kwargs: {image_id},
    )
    monkeypatch.setattr(
        builder,
        "_inspect_image",
        lambda *_args, **_kwargs: ({
            "Id": image_id,
            "RepoTags": ["foreign:latest"],
            "RepoDigests": [],
        }, "b" * 64),
    )

    with pytest.raises(RuntimeError, match="tagged"):
        builder._remove_exact_unpublished_image_held(
            docker,
            endpoint,
            environment={},
            image_id=image_id,
            expected_inspect_sha256="b" * 64,
            expected_server=server,
            expected_runc={"version": "1.2.3", "commit": "v1.2.3"},
        )


def test_build_timeout_reconciles_side_effect_iidfile_and_exact_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_id = "sha256:" + "b" * 64
    base_id = "sha256:" + "a" * 64
    iidfile = tmp_path / "image-id.txt"
    cleanup: list[str] = []
    expected_runc = {"version": "1.3.3", "commit": "v1.3.3"}
    monkeypatch.setattr(
        builder,
        "_inspect_docker_runtime",
        lambda *_args, **_kwargs: {"server_id": "stable"},
    )
    monkeypatch.setattr(
        builder,
        "_inspect_image",
        lambda *_args, **_kwargs: ({
            "Id": base_id,
            "Os": "linux",
            "Architecture": "amd64",
        }, "c" * 64),
    )
    monkeypatch.setattr(
        builder,
        "_local_image_ids",
        lambda *_args, **_kwargs: {base_id},
    )

    def timeout_after_iid(_command: object, **_kwargs: object) -> int:
        iidfile.write_text(image_id, encoding="ascii")
        raise TimeoutError("build client timed out after iid write")

    monkeypatch.setattr(builder, "_run_bounded_build", timeout_after_iid)

    def cleanup_image(*_args: object, **kwargs: object) -> bool:
        cleanup.append(str(kwargs["image_id"]))
        return True

    monkeypatch.setattr(
        builder, "_remove_exact_unpublished_image_held", cleanup_image)

    with builder._trusted_runc(builder.TRUSTED_RUNC_EXECUTABLE) as runc:
        with pytest.raises(TimeoutError, match="timed out after iid"):
            builder._perform_docker_build(
                runc=runc,
                expected_runc=expected_runc,
                docker_path=builder.TRUSTED_DOCKER_EXECUTABLE,
                socket_path=builder.TRUSTED_DOCKER_SOCKET,
                docker_environment={},
                base_image_id=base_id,
                context=tmp_path / "context",
                iidfile=iidfile,
                stdout_path=tmp_path / "stdout.log",
                stderr_path=tmp_path / "stderr.log",
                extracted_manifest=tmp_path / "manifest.json",
                extracted_llama_inventory=tmp_path / "llama.json",
                expected_llama_files=[],
                staged_worker={},
                staged_lock={},
                max_build_log_bytes=1024,
                build_timeout_seconds=1,
            )

    assert cleanup == [image_id]
    assert stat.S_IMODE(os.lstat(iidfile).st_mode) == 0o444


def test_build_nonzero_without_iidfile_is_explicitly_unreconciled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_id = "sha256:" + "a" * 64
    expected_runc = {"version": "1.3.3", "commit": "v1.3.3"}
    monkeypatch.setattr(
        builder,
        "_inspect_docker_runtime",
        lambda *_args, **_kwargs: {"server_id": "stable"},
    )
    monkeypatch.setattr(
        builder,
        "_inspect_image",
        lambda *_args, **_kwargs: ({
            "Id": base_id,
            "Os": "linux",
            "Architecture": "amd64",
        }, "c" * 64),
    )
    monkeypatch.setattr(
        builder,
        "_local_image_ids",
        lambda *_args, **_kwargs: {base_id},
    )
    monkeypatch.setattr(
        builder,
        "_run_bounded_build",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("Docker build exited 1: transport reset")),
    )

    with builder._trusted_runc(builder.TRUSTED_RUNC_EXECUTABLE) as runc:
        with pytest.raises(
                RuntimeError, match="unreconciled image residue") as caught:
            builder._perform_docker_build(
                runc=runc,
                expected_runc=expected_runc,
                docker_path=builder.TRUSTED_DOCKER_EXECUTABLE,
                socket_path=builder.TRUSTED_DOCKER_SOCKET,
                docker_environment={},
                base_image_id=base_id,
                context=tmp_path / "context",
                iidfile=tmp_path / "missing-image-id.txt",
                stdout_path=tmp_path / "stdout.log",
                stderr_path=tmp_path / "stderr.log",
                extracted_manifest=tmp_path / "manifest.json",
                extracted_llama_inventory=tmp_path / "llama.json",
                expected_llama_files=[],
                staged_worker={},
                staged_lock={},
                max_build_log_bytes=1024,
                build_timeout_seconds=1,
            )

    notes = getattr(caught.value, "__notes__", [])
    assert any("Docker build exited 1" in note for note in notes)
    assert any("pre-build image inventory" in note and base_id in note
               for note in notes)


@pytest.mark.parametrize(
    ("create_mode", "error_type", "message"),
    [
        ("timeout", TimeoutError, "create timed out"),
        ("invalid", ValueError, "invalid container ID"),
    ],
)
def test_extraction_reconciles_unknown_create_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    create_mode: str,
    error_type: type[BaseException],
    message: str,
) -> None:
    name_token = "1" * 24
    owner = "2" * 48
    name = f"cmodels-conversion-image-inspect-{name_token}"
    image_id = "sha256:" + "a" * 64
    container_id = "b" * 64
    values = iter((name_token, owner))
    monkeypatch.setattr(builder.secrets, "token_hex", lambda _size: next(values))
    state: dict[str, dict[str, object] | None] = {"record": None}
    calls: list[list[str]] = []

    def fake_docker(
        _docker: object,
        _socket: object,
        arguments: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(arguments)
        record = state["record"]
        if arguments[:2] == ["container", "inspect"]:
            reference = arguments[2]
            if record is not None and reference in {name, record["Id"]}:
                return subprocess.CompletedProcess(
                    arguments, 0, json.dumps([record]).encode(), b"")
            return subprocess.CompletedProcess(arguments, 1, b"", b"missing")
        if arguments[:2] == ["container", "ls"]:
            filter_value = arguments[-1]
            if record is not None and (
                    name in filter_value or str(record["Id"]) in filter_value):
                return subprocess.CompletedProcess(
                    arguments, 0, f"{record['Id']}\n".encode(), b"")
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        if arguments[0] == "create":
            assert f"{builder.EXTRACTION_OWNER_LABEL}={owner}" in arguments
            state["record"] = _extraction_container_record(
                name=name,
                owner=owner,
                image_id=image_id,
                container_id=container_id,
            )
            if create_mode == "timeout":
                raise TimeoutError("create timed out after daemon side effect")
            return subprocess.CompletedProcess(arguments, 0, b"truncated\n", b"")
        if arguments[:2] == ["rm", "--force"]:
            assert arguments[2] == container_id
            state["record"] = None
            if create_mode == "timeout":
                raise TimeoutError("remove timed out after daemon side effect")
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        raise AssertionError(arguments)

    monkeypatch.setattr(builder, "_docker", fake_docker)
    docker = builder.HeldExecutable(9, Path("/usr/bin/docker"), (), {})
    endpoint = builder.BoundSocket(Path("/run/docker.sock"), (), {})
    with pytest.raises(error_type, match=message):
        builder._extract_runtime_manifest(
            docker,
            endpoint,
            image_id,
            tmp_path / "manifest.json",
            tmp_path / "llama.json",
            environment={},
        )

    assert state["record"] is None
    assert ["rm", "--force", container_id] in calls


def test_extraction_reconciles_delayed_create_side_effect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name_token = "1" * 24
    owner = "2" * 48
    name = f"cmodels-conversion-image-inspect-{name_token}"
    image_id = "sha256:" + "a" * 64
    container_id = "b" * 64
    values = iter((name_token, owner))
    monkeypatch.setattr(builder.secrets, "token_hex", lambda _size: next(values))
    state: dict[str, object] = {
        "record": None,
        "pending": False,
        "name_inspections": 0,
    }
    removed: list[str] = []

    def fake_docker(
        _docker: object,
        _socket: object,
        arguments: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        if arguments[:2] == ["container", "inspect"]:
            reference = arguments[2]
            if reference == name:
                state["name_inspections"] = int(state["name_inspections"]) + 1
                if state["pending"] and state["name_inspections"] == 3:
                    state["record"] = _extraction_container_record(
                        name=name,
                        owner=owner,
                        image_id=image_id,
                        container_id=container_id,
                    )
                    state["pending"] = False
            record = state["record"]
            if isinstance(record, dict) and reference in {name, record["Id"]}:
                return subprocess.CompletedProcess(
                    arguments, 0, json.dumps([record]).encode(), b"")
            return subprocess.CompletedProcess(arguments, 1, b"", b"missing")
        if arguments[:2] == ["container", "ls"]:
            record = state["record"]
            filter_value = arguments[-1]
            if isinstance(record, dict) and (
                    name in filter_value or str(record["Id"]) in filter_value):
                return subprocess.CompletedProcess(
                    arguments, 0, f"{record['Id']}\n".encode(), b"")
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        if arguments[0] == "create":
            state["pending"] = True
            raise TimeoutError("create timed out before delayed daemon side effect")
        if arguments[:2] == ["rm", "--force"]:
            assert arguments[2] == container_id
            removed.append(arguments[2])
            state["record"] = None
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        raise AssertionError(arguments)

    monkeypatch.setattr(builder, "_docker", fake_docker)
    docker = builder.HeldExecutable(9, Path("/usr/bin/docker"), (), {})
    endpoint = builder.BoundSocket(Path("/run/docker.sock"), (), {})
    with pytest.raises(TimeoutError, match="delayed daemon side effect"):
        builder._extract_runtime_manifest(
            docker,
            endpoint,
            image_id,
            tmp_path / "manifest.json",
            tmp_path / "llama.json",
            environment={},
        )

    assert removed == [container_id]
    assert state["record"] is None


def test_extraction_unknown_absence_is_explicitly_unreconciled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name_token = "1" * 24
    owner = "2" * 48
    name = f"cmodels-conversion-image-inspect-{name_token}"
    values = iter((name_token, owner))
    monkeypatch.setattr(builder.secrets, "token_hex", lambda _size: next(values))
    monkeypatch.setattr(builder, "UNKNOWN_CREATE_OBSERVATION_SECONDS", 0.0)

    def fake_docker(
        _docker: object,
        _socket: object,
        arguments: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        if arguments[:2] == ["container", "inspect"]:
            return subprocess.CompletedProcess(arguments, 1, b"", b"missing")
        if arguments[:2] == ["container", "ls"]:
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        if arguments[0] == "create":
            raise TimeoutError("create timed out with unknown completion")
        raise AssertionError(arguments)

    monkeypatch.setattr(builder, "_docker", fake_docker)
    docker = builder.HeldExecutable(9, Path("/usr/bin/docker"), (), {})
    endpoint = builder.BoundSocket(Path("/run/docker.sock"), (), {})
    with pytest.raises(TimeoutError, match="unknown completion") as caught:
        builder._extract_runtime_manifest(
            docker,
            endpoint,
            "sha256:" + "a" * 64,
            tmp_path / "manifest.json",
            tmp_path / "llama.json",
            environment={},
        )

    notes = getattr(caught.value, "__notes__", [])
    assert any("unreconciled" in note and name in note for note in notes)


def test_extraction_copies_from_exact_validated_container_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name_token = "1" * 24
    owner = "2" * 48
    name = f"cmodels-conversion-image-inspect-{name_token}"
    image_id = "sha256:" + "a" * 64
    container_id = "b" * 64
    values = iter((name_token, owner))
    monkeypatch.setattr(builder.secrets, "token_hex", lambda _size: next(values))
    state: dict[str, dict[str, object] | None] = {"record": None}
    copy_sources: list[str] = []

    def fake_docker(
        _docker: object,
        _socket: object,
        arguments: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        record = state["record"]
        if arguments[:2] == ["container", "inspect"]:
            if record is not None and arguments[2] in {name, record["Id"]}:
                return subprocess.CompletedProcess(
                    arguments, 0, json.dumps([record]).encode(), b"")
            return subprocess.CompletedProcess(arguments, 1, b"", b"missing")
        if arguments[:2] == ["container", "ls"]:
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        if arguments[0] == "create":
            state["record"] = _extraction_container_record(
                name=name,
                owner=owner,
                image_id=image_id,
                container_id=container_id,
            )
            return subprocess.CompletedProcess(
                arguments, 0, f"{container_id}\n".encode(), b"")
        if arguments[0] == "cp":
            copy_sources.append(arguments[1])
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        if arguments[:2] == ["rm", "--force"]:
            assert arguments[2] == container_id
            state["record"] = None
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        raise AssertionError(arguments)

    monkeypatch.setattr(builder, "_docker", fake_docker)
    docker = builder.HeldExecutable(9, Path("/usr/bin/docker"), (), {})
    endpoint = builder.BoundSocket(Path("/run/docker.sock"), (), {})
    builder._extract_runtime_manifest(
        docker,
        endpoint,
        image_id,
        tmp_path / "manifest.json",
        tmp_path / "llama.json",
        environment={},
    )

    assert copy_sources == [
        f"{container_id}:{builder.RUNTIME_MANIFEST_PATH}",
        f"{container_id}:{builder.LLAMA_INVENTORY_PATH}",
    ]


def test_extraction_cleanup_never_removes_same_name_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "cmodels-conversion-image-inspect-owned"
    owner = "1" * 48
    image_id = "sha256:" + "a" * 64
    owned_id = "b" * 64
    replacement_id = "c" * 64
    state: dict[str, dict[str, object] | None] = {
        "record": _extraction_container_record(
            name=name,
            owner=owner,
            image_id=image_id,
            container_id=owned_id,
        ),
    }
    removed: list[str] = []

    def fake_docker(
        _docker: object,
        _socket: object,
        arguments: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        record = state["record"]
        if arguments[:2] == ["container", "inspect"]:
            reference = arguments[2]
            if record is not None and reference in {name, record["Id"]}:
                return subprocess.CompletedProcess(
                    arguments, 0, json.dumps([record]).encode(), b"")
            return subprocess.CompletedProcess(arguments, 1, b"", b"missing")
        if arguments[:2] == ["container", "ls"]:
            filter_value = arguments[-1]
            if record is not None and (
                    name in filter_value or str(record["Id"]) in filter_value):
                return subprocess.CompletedProcess(
                    arguments, 0, f"{record['Id']}\n".encode(), b"")
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        if arguments[:2] == ["rm", "--force"]:
            removed.append(arguments[2])
            state["record"] = _extraction_container_record(
                name=name,
                owner="foreign",
                image_id=image_id,
                container_id=replacement_id,
            )
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        raise AssertionError(arguments)

    monkeypatch.setattr(builder, "_docker", fake_docker)
    docker = builder.HeldExecutable(9, Path("/usr/bin/docker"), (), {})
    endpoint = builder.BoundSocket(Path("/run/docker.sock"), (), {})
    with pytest.raises(RuntimeError, match="residue remains"):
        builder._reconcile_extraction_container(
            docker,
            endpoint,
            environment={},
            name=name,
            owner=owner,
            image_id=image_id,
            known_id=owned_id,
            completion_known=True,
        )

    assert removed == [owned_id]
    assert state["record"] is not None
    assert state["record"]["Id"] == replacement_id


def test_docker_trust_roots_reject_alternate_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly /usr/bin/docker"):
        builder._validate_docker_trust_roots(
            tmp_path / "docker", builder.TRUSTED_DOCKER_SOCKET)
    with pytest.raises(ValueError, match="exactly /run/docker.sock"):
        builder._validate_docker_trust_roots(
            builder.TRUSTED_DOCKER_EXECUTABLE, tmp_path / "docker.sock")


def test_root_owned_parent_chain_rejects_writable_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir()
    real_lstat = builder.os.lstat

    def synthetic_root_owned(path: str | os.PathLike[str]) -> os.stat_result:
        observed = real_lstat(path)
        values = list(observed)
        values[0] = (observed.st_mode & ~0o7777) | (
            0o777 if Path(path) == unsafe else 0o755)
        values[4] = 0
        return os.stat_result(values)

    monkeypatch.setattr(builder.os, "lstat", synthetic_root_owned)
    with pytest.raises(ValueError, match=str(unsafe)):
        builder._require_root_owned_parent_chain(
            unsafe, label="hostile trust root")


def test_git_trust_root_rejects_alternate_executable(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly /usr/bin/git"):
        builder._validate_git_trust_root(tmp_path / "git")


def test_runc_trust_root_rejects_alternate_executable(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly /usr/bin/runc"):
        builder._validate_runc_trust_root(tmp_path / "runc")


def test_runc_probe_binds_version_commit_and_closed_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_capture(command: list[str], **kwargs: object) \
            -> subprocess.CompletedProcess[bytes]:
        captured["command"] = command
        captured["environment"] = kwargs.get("environment")
        return subprocess.CompletedProcess(
            command,
            0,
            b"runc version 1.3.3\ncommit: v1.3.3-0-gabc\nspec: 1.2.1\n",
            b"",
        )

    monkeypatch.setattr(builder, "_capture", fake_capture)
    with builder._trusted_runc(builder.TRUSTED_RUNC_EXECUTABLE) as runc:
        observed = builder._probe_runc(runc)

    assert observed["version"] == "1.3.3"
    assert observed["commit"] == "v1.3.3-0-gabc"
    assert observed["executable"]["path"] == "/usr/bin/runc"
    assert captured["environment"] == builder.RUNC_ENVIRONMENT


def test_docker_runtime_rejects_daemon_runc_commit_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = {"Version": "29.1.3", "ApiVersion": "1.52"}
    server = {
        "ID": "daemon",
        "ServerVersion": "29.1.3",
        "OSType": "linux",
        "Architecture": "x86_64",
        "DefaultRuntime": "runc",
        "Runtimes": {"runc": {"path": "runc"}},
        "RuncCommit": {"ID": "different", "Expected": "different"},
        "PidsLimit": True,
        "SecurityOptions": [
            "name=cgroupns",
            "name=seccomp,profile=builtin",
        ],
    }
    results = iter((client, server))
    monkeypatch.setattr(
        builder,
        "_docker",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            [], 0, json.dumps(next(results)).encode("utf-8"), b""),
    )
    docker = builder.HeldExecutable(9, Path("/usr/bin/docker"), (), {})
    endpoint = builder.BoundSocket(Path("/run/docker.sock"), (), {})

    with pytest.raises(ValueError, match="runtime boundary drifted"):
        builder._inspect_docker_runtime(
            docker,
            endpoint,
            environment={},
            expected_runc={"version": "1.3.3", "commit": "v1.3.3"},
        )


def test_git_calls_ignore_hostile_path_and_git_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, commit, _tree, _count, _byte_length = _llama_repo(tmp_path)
    hostile = tmp_path / "hostile-bin"
    hostile.mkdir()
    fake_git = hostile / "git"
    fake_git.write_text("#!/bin/sh\nexit 91\n", encoding="utf-8")
    fake_git.chmod(0o755)
    monkeypatch.setenv("PATH", str(hostile))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "wrong-git-dir"))

    with builder._trusted_git() as git:
        result = builder._git(git, repo, "rev-parse", "HEAD")

    assert result.stdout.decode("ascii").strip() == commit


def test_git_calls_disable_replacements_fsmonitor_and_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, _commit_sha, _tree, _count, _byte_length = _llama_repo(tmp_path)
    captured: dict[str, object] = {}

    def fake_capture(command: list[str], **kwargs: object) \
            -> subprocess.CompletedProcess[bytes]:
        captured["command"] = command
        captured["environment"] = kwargs.get("environment")
        return subprocess.CompletedProcess(command, 0, b"ok\n", b"")

    monkeypatch.setattr(builder, "_capture", fake_capture)
    with builder._trusted_git() as git:
        builder._git(git, repo, "status", "--porcelain=v1")

    command = captured["command"]
    assert isinstance(command, list)
    assert command[1:6] == [
        "--no-replace-objects",
        "-c", "core.fsmonitor=false",
        "-c", "core.hooksPath=/dev/null",
    ]
    assert captured["environment"] == {
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": "/usr/bin:/bin",
    }


def test_runtime_manifest_validation_binds_sources_and_false_authority(
    tmp_path: Path,
) -> None:
    staged_worker = {"byte_length": 7, "sha256": "a" * 64}
    staged_lock = {"byte_length": 11, "sha256": "b" * 64}
    body = {
        "schema": builder.RUNTIME_SCHEMA,
        "non_authoritative": True,
        "python": {
            "version": "3.12.8",
            "executable": {
                "path": "/usr/local/bin/python3.12",
                "byte_length": 1,
                "sha256": "c" * 64,
            },
        },
        "worker": {
            "path": "/opt/cmodels/conversion_worker.py",
            **staged_worker,
        },
        "requirements_lock": {
            "path": "/opt/cmodels/requirements-cpu.lock",
            **staged_lock,
        },
        "llama_cpp_inventory": {
            "path": "/opt/cmodels/llama-cpp-inventory.json",
            "byte_length": 1,
            "sha256": "d" * 64,
        },
        "package_inventory": {
            "path": "/opt/cmodels/package-inventory.json",
            "byte_length": 1,
            "sha256": "e" * 64,
        },
        "shared_library_inventory": {
            "path": "/opt/cmodels/shared-library-inventory.json",
            "byte_length": 1,
            "sha256": "f" * 64,
        },
        "cpu_only": {
            "torch_version": "test+cpu",
            "torch_cuda_version": None,
            "torch_cuda_available": False,
            "torch_cuda_built": False,
            "rejected_packages": [],
            "rejected_libraries": [],
            "rejected_elf_gpu_references": [],
        },
        **{field: False for field in builder.FALSE_FIELDS},
    }
    value = {**body, "manifest_sha256": builder.canonical_sha256(body)}
    manifest = tmp_path / "runtime-manifest.json"
    manifest.write_bytes(builder.canonical_bytes(value, pretty=True))
    manifest.chmod(0o444)
    observed, binding, raw = builder._validate_runtime_manifest(
        manifest,
        staged_worker=staged_worker,
        staged_lock=staged_lock,
        llama_inventory_binding={"byte_length": 1, "sha256": "d" * 64},
    )
    assert observed == value
    assert binding["sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert raw == manifest.read_bytes()


def test_sealed_report_ignores_umask_and_has_self_digest(tmp_path: Path) -> None:
    body = {
        "schema": builder.REPORT_SCHEMA,
        "non_authoritative": True,
        **{field: False for field in builder.FALSE_FIELDS},
    }
    value = {**body, "report_sha256": builder.canonical_sha256(body)}
    output = tmp_path / "build-evidence.json"
    previous = os.umask(0o077)
    try:
        builder._publish_sealed(output, value)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o444
    assert output.read_bytes() == builder.canonical_bytes(value, pretty=True)


def test_build_outputs_publish_exact_manifest_under_restrictive_umask(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "build-evidence.json"
    manifest_path = tmp_path / "runtime-manifest.json"
    manifest_payload = b'{\n  "schema": "runtime"\n}\n'
    companion = {
        "basename": manifest_path.name,
        "byte_length": len(manifest_payload),
        "sha256": hashlib.sha256(manifest_payload).hexdigest(),
    }
    report = {"runtime_manifest_companion": companion}
    previous = os.umask(0o077)
    try:
        report_binding, manifest_binding = builder._publish_build_outputs(
            report_path=report_path,
            report=report,
            runtime_manifest_path=manifest_path,
            runtime_manifest_payload=manifest_payload,
        )
    finally:
        os.umask(previous)

    assert report_binding["basename"] == report_path.name
    assert manifest_binding == companion
    assert manifest_path.read_bytes() == manifest_payload
    assert report_path.read_bytes() == builder.canonical_bytes(
        report, pretty=True)
    for path in (report_path, manifest_path):
        observed = os.lstat(path)
        assert stat.S_IMODE(observed.st_mode) == 0o444
        assert observed.st_nlink == 1


def test_build_output_partial_failure_rolls_back_created_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "build-evidence.json"
    manifest_path = tmp_path / "runtime-manifest.json"
    payload = b"manifest\n"
    report = {"runtime_manifest_companion": {
        "basename": manifest_path.name,
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }}
    monkeypatch.setattr(
        builder,
        "_publish_sealed",
        lambda _path, _value, **_kwargs: (
            _ for _ in ()).throw(OSError("report failure")),
    )

    with pytest.raises(OSError, match="report failure"):
        builder._publish_build_outputs(
            report_path=report_path,
            report=report,
            runtime_manifest_path=manifest_path,
            runtime_manifest_payload=payload,
        )

    assert not manifest_path.exists()
    assert not report_path.exists()


def test_build_outputs_refuse_overwrite_before_publishing_peer(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "build-evidence.json"
    manifest_path = tmp_path / "runtime-manifest.json"
    payload = b"manifest\n"
    report = {"runtime_manifest_companion": {
        "basename": manifest_path.name,
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }}
    manifest_path.write_bytes(b"preserve\n")

    with pytest.raises(FileExistsError):
        builder._publish_build_outputs(
            report_path=report_path,
            report=report,
            runtime_manifest_path=manifest_path,
            runtime_manifest_payload=payload,
        )

    assert manifest_path.read_bytes() == b"preserve\n"
    assert not report_path.exists()


def test_build_output_rollback_preserves_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "build-evidence.json"
    manifest_path = tmp_path / "runtime-manifest.json"
    payload = b"manifest\n"
    replacement = b"replacement\n"
    report = {"runtime_manifest_companion": {
        "basename": manifest_path.name,
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }}

    def replace_then_fail(
        _path: Path,
        _value: object,
        **_kwargs: object,
    ) -> None:
        manifest_path.unlink()
        manifest_path.write_bytes(replacement)
        raise OSError("report failure")

    monkeypatch.setattr(builder, "_publish_sealed", replace_then_fail)
    with pytest.raises(OSError, match="report failure") as caught:
        builder._publish_build_outputs(
            report_path=report_path,
            report=report,
            runtime_manifest_path=manifest_path,
            runtime_manifest_payload=payload,
        )

    assert manifest_path.read_bytes() == replacement
    assert any("refusing to remove a replacement" in note
               for note in getattr(caught.value, "__notes__", []))


def test_private_cleanup_refuses_symlink(tmp_path: Path) -> None:
    scratch = tmp_path / "english-judge-conversion-image-build-fixture"
    scratch.mkdir()
    target = tmp_path / "outside"
    target.write_text("preserve", encoding="utf-8")
    (scratch / "escape").symlink_to(target)
    with pytest.raises(RuntimeError, match="unsupported object"):
        builder._remove_private_tree(scratch, tmp_path)
    assert target.read_text(encoding="utf-8") == "preserve"


def test_private_cleanup_removes_nested_sealed_context(tmp_path: Path) -> None:
    scratch = tmp_path / "english-judge-conversion-image-build-sealed"
    nested = scratch / "context" / "llama.cpp" / "conversion"
    nested.mkdir(parents=True)
    payload = nested / "convert.py"
    payload.write_text("VALUE = 1\n", encoding="utf-8")
    payload.chmod(0o444)
    for directory in (nested, nested.parent, nested.parent.parent, scratch):
        directory.chmod(0o555)

    builder._remove_private_tree(scratch, tmp_path)

    assert not scratch.exists()


def test_cli_requires_exact_source_and_closure_identities() -> None:
    parser = builder.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])

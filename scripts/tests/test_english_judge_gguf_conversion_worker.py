from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time

import pytest


SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = SCRIPTS_ROOT / "containers" / "english_judge_gguf_conversion"
WORKER_PATH = ASSET_ROOT / "conversion_worker.py"
DOCKERFILE_PATH = ASSET_ROOT / "Dockerfile"

SPEC = importlib.util.spec_from_file_location(
    "english_judge_gguf_conversion_worker", WORKER_PATH)
assert SPEC is not None and SPEC.loader is not None
worker = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = worker
SPEC.loader.exec_module(worker)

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


def test_cpu_thread_environment_is_closed_for_worker_and_converters(
    tmp_path: Path,
) -> None:
    assert worker.CPU_THREAD_ENVIRONMENT == EXPECTED_CPU_THREAD_ENVIRONMENT
    assert {
        key: worker.EXPECTED_PROCESS_ENVIRONMENT[key]
        for key in EXPECTED_CPU_THREAD_ENVIRONMENT
    } == EXPECTED_CPU_THREAD_ENVIRONMENT

    conversion_environment = worker._conversion_environment(tmp_path)
    assert {
        key: conversion_environment[key]
        for key in EXPECTED_CPU_THREAD_ENVIRONMENT
    } == EXPECTED_CPU_THREAD_ENVIRONMENT


def _successful_preflight() -> dict[str, object]:
    return {
        "uid": 65532,
        "gid": 65532,
        "capability_sets": {
            "inheritable": "0000000000000000",
            "permitted": "0000000000000000",
            "effective": "0000000000000000",
            "bounding": "0000000000000000",
            "ambient": "0000000000000000",
        },
        "seccomp": 2,
        "no_new_privs": 1,
        "environment": dict(worker.EXPECTED_PROCESS_ENVIRONMENT),
        "cgroup": {
            "namespace_inode": 222,
            "host_namespace_inode": 111,
            "namespace_link": "cgroup:[222]",
            "host_namespace_link": "cgroup:[111]",
            "private": True,
            "path": "/",
            "pids_max": 64,
        },
        "mounts": {
            "root_read_only": True,
            "input_read_only": True,
            "sys_read_only": True,
            "cgroup_read_only": True,
            "output_writable": True,
            "writable_pseudo_mounts": [
                {"path": path, "filesystem": filesystem}
                for path, filesystem in
                worker.ALLOWED_WRITABLE_PSEUDO_MOUNTS.items()
                if path != "/proc/timer_stats"
            ],
            "unexpected_writable_mounts": [],
        },
        "devices": {
            "observed": [dict(record) for record in worker.EXPECTED_DEVICE_NODES],
            "unexpected": [],
            "gpu": [],
        },
        "input_symlink_free": True,
        "network_interfaces": ["lo"],
        "torch_version": "test+cpu",
        "torch_cuda_version": None,
        "torch_cuda_available": False,
        "torch_cuda_built": False,
    }


def _write_converters(root: Path) -> None:
    root.mkdir()
    (root / "convert_hf_to_gguf.py").write_text(
        """import argparse
import os
p = argparse.ArgumentParser()
p.add_argument('source')
p.add_argument('--outfile', required=True)
p.add_argument('--outtype', required=True)
a = p.parse_args()
assert a.outtype == 'q8_0'
assert os.environ['OMP_NUM_THREADS'] == '1'
assert os.environ['OPENBLAS_NUM_THREADS'] == '1'
assert os.environ['MKL_NUM_THREADS'] == '1'
open(a.outfile, 'wb').write(b'base-gguf\\n')
print('base aggregate log')
""",
        encoding="utf-8",
    )
    (root / "convert_lora_to_gguf.py").write_text(
        """import argparse
import os
p = argparse.ArgumentParser()
p.add_argument('source')
p.add_argument('--base', required=True)
p.add_argument('--outfile', required=True)
p.add_argument('--outtype', required=True)
a = p.parse_args()
assert a.outtype == 'bf16'
assert os.environ['OMP_NUM_THREADS'] == '1'
assert os.environ['OPENBLAS_NUM_THREADS'] == '1'
assert os.environ['MKL_NUM_THREADS'] == '1'
open(a.outfile, 'wb').write(b'adapter-gguf\\n')
print('adapter aggregate log')
""",
        encoding="utf-8",
    )


def test_worker_runs_fixed_argv_and_seals_false_authority_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = "1a0fc698cf883c4f5c325f026ca79f0ebd9955a5"
    input_root = tmp_path / "input"
    base_dir = input_root / "base" / revision
    base_dir.mkdir(parents=True)
    (input_root / "adapter").mkdir()
    (base_dir / "config.json").write_text("{}\n", encoding="utf-8")
    (input_root / "adapter" / "adapter_config.json").write_text(
        "{}\n", encoding="utf-8")
    output_root = tmp_path / "output"
    output_root.mkdir()
    converter_root = tmp_path / "llama.cpp"
    _write_converters(converter_root)
    manifest_digest = "a" * 64
    monkeypatch.setattr(
        worker,
        "_load_runtime_manifest",
        lambda path, digest: (
            {
                "manifest_sha256": "b" * 64,
                "python": {"executable": {"path": sys.executable}},
            },
            {"path": str(path), "byte_length": 123, "sha256": digest},
        ),
    )
    monkeypatch.setattr(
        worker,
        "runtime_preflight",
        lambda **_kwargs: _successful_preflight(),
    )

    evidence = worker.run_worker(
        base_revision=revision,
        expected_runtime_manifest_file_sha256=manifest_digest,
        max_log_bytes=4096,
        conversion_timeout_seconds=10,
        host_cgroup_namespace_inode=111,
        expected_pids_max=64,
        expected_uid=65532,
        expected_gid=65532,
        input_root=input_root,
        output_root=output_root,
        converter_root=converter_root,
        runtime_manifest_path=tmp_path / "runtime-manifest.json",
    )

    assert evidence["schema"] == worker.EVIDENCE_SCHEMA
    assert evidence["runtime_preflight_passed"] is True
    assert evidence["conversion_outputs_created"] is True
    assert evidence["conversion_runtime_closed_observed"] is True
    assert evidence["preflight"] == _successful_preflight()
    assert all(evidence[field] is False for field in worker.FALSE_FIELDS)
    body = dict(evidence)
    assert body.pop("evidence_sha256") == worker.canonical_sha256(body)
    assert evidence["conversions"]["base"]["command"] == [
        sys.executable,
        str(converter_root / "convert_hf_to_gguf.py"),
        str(base_dir),
        "--outfile",
        str(output_root / "base-q8_0.gguf"),
        "--outtype",
        "q8_0",
    ]
    assert evidence["conversions"]["adapter"]["command"][
        evidence["conversions"]["adapter"]["command"].index("--base") + 1
    ] == str(base_dir)
    assert evidence["conversions"]["adapter"]["command"][-2:] == [
        "--outtype", "bf16"]

    expected_names = {
        "base-q8_0.gguf",
        "adapter-bf16.gguf",
        "base.stdout.log",
        "base.stderr.log",
        "adapter.stdout.log",
        "adapter.stderr.log",
        "worker-evidence.json",
    }
    assert {path.name for path in output_root.iterdir()} == expected_names
    for path in output_root.iterdir():
        observed = os.lstat(path)
        assert stat.S_ISREG(observed.st_mode)
        assert observed.st_nlink == 1
        assert stat.S_IMODE(observed.st_mode) == 0o444
    payload = (output_root / "worker-evidence.json").read_bytes()
    assert payload == worker.canonical_bytes(json.loads(payload), pretty=True)


def test_bounded_runner_fails_at_first_over_cap_byte(tmp_path: Path) -> None:
    script = tmp_path / "noisy.py"
    script.write_text(
        "import sys\nsys.stdout.buffer.write(b'x' * 4097)\nsys.stdout.flush()\n",
        encoding="utf-8",
    )
    stdout = tmp_path / "stdout.log"
    stderr = tmp_path / "stderr.log"
    with pytest.raises(ValueError, match="stdout exceeded 4096 bytes"):
        worker._run_bounded(
            label="noisy",
            command=[sys.executable, str(script)],
            cwd=tmp_path,
            environment={"PATH": os.environ.get("PATH", "")},
            stdout_path=stdout,
            stderr_path=stderr,
            max_log_bytes=4096,
            timeout_seconds=10,
        )
    assert stdout.stat().st_size == 4096
    assert stderr.stat().st_size <= 4096


def test_bounded_runner_timeout_kills_pipe_holding_descendant(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "process-group.txt"
    script = tmp_path / "forked.py"
    script.write_text(
        "import os,signal,sys,time\n"
        "child=os.fork()\n"
        "if child:\n"
        " os._exit(0)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1],'w').write(str(os.getpid()))\n"
        "while True: time.sleep(1)\n",
        encoding="utf-8",
    )
    with pytest.raises(TimeoutError, match="converter exceeded timeout"):
        worker._run_bounded(
            label="forked",
            command=[sys.executable, str(script), str(marker)],
            cwd=tmp_path,
            environment={"PATH": os.environ.get("PATH", "")},
            stdout_path=tmp_path / "stdout.log",
            stderr_path=tmp_path / "stderr.log",
            max_log_bytes=4096,
            timeout_seconds=1,
        )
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
    pytest.fail("pipe-holding converter descendant remained live after timeout")


def test_runtime_preflight_requires_closed_observations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    input_root.mkdir()
    output_root.mkdir()
    monkeypatch.setattr(worker.os, "getuid", lambda: 65532)
    monkeypatch.setattr(worker.os, "getgid", lambda: 65532)
    closed_status = {
        "CapInh": "0000000000000000",
        "CapPrm": "0000000000000000",
        "CapEff": "0000000000000000",
        "CapBnd": "0000000000000000",
        "CapAmb": "0000000000000000",
        "Seccomp": "2",
        "NoNewPrivs": "1",
    }
    monkeypatch.setattr(
        worker,
        "_proc_status",
        lambda: closed_status,
    )
    monkeypatch.setattr(
        worker.os, "environ", dict(worker.EXPECTED_PROCESS_ENVIRONMENT))
    monkeypatch.setattr(
        worker,
        "_namespace_link",
        lambda _path: ("cgroup:[222]", 222),
    )
    monkeypatch.setattr(
        worker,
        "_read_kernel_text",
        lambda path: "0::/\n" if path.name == "cgroup" else "64\n",
    )
    writable_pseudo = [
        {
            "path": path,
            "filesystem": filesystem,
            "read_only": False,
        }
        for path, filesystem in worker.ALLOWED_WRITABLE_PSEUDO_MOUNTS.items()
        if path != "/proc/timer_stats"
    ]
    monkeypatch.setattr(
        worker,
        "_mount_observations",
        lambda: [
            *writable_pseudo,
            {
                "path": str(output_root.resolve()),
                "filesystem": "ext4",
                "read_only": False,
            },
        ],
    )
    monkeypatch.setattr(
        worker,
        "_mount_read_only",
        lambda path, _observations: path != output_root,
    )
    monkeypatch.setattr(worker, "_assert_write_refused", lambda *_args: None)
    monkeypatch.setattr(worker, "_assert_output_writable", lambda *_args: None)
    monkeypatch.setattr(worker, "_network_interfaces", lambda: ["lo"])
    monkeypatch.setattr(worker, "_gpu_device_paths", lambda: [])
    monkeypatch.setattr(
        worker,
        "_device_node_records",
        lambda: [dict(record) for record in worker.EXPECTED_DEVICE_NODES],
    )
    monkeypatch.setattr(
        worker,
        "_torch_cpu_state",
        lambda: {
            "torch_version": "test+cpu",
            "torch_cuda_version": None,
            "torch_cuda_available": False,
            "torch_cuda_built": False,
            "rejected_packages": [],
        },
    )

    assert worker.runtime_preflight(
        input_root=input_root,
        output_root=output_root,
        host_cgroup_namespace_inode=111,
        expected_pids_max=64,
        expected_uid=65532,
        expected_gid=65532,
    ) == _successful_preflight()

    with pytest.raises(ValueError, match="positive bounded non-root"):
        worker.runtime_preflight(
            input_root=input_root,
            output_root=output_root,
            host_cgroup_namespace_inode=111,
            expected_pids_max=64,
            expected_uid=0,
            expected_gid=65532,
        )

    monkeypatch.setattr(
        worker,
        "_proc_status",
        lambda: {**closed_status, "CapBnd": "0000000000000001"},
    )
    with pytest.raises(ValueError, match="CapBnd"):
        worker.runtime_preflight(
            input_root=input_root,
            output_root=output_root,
            host_cgroup_namespace_inode=111,
            expected_pids_max=64,
            expected_uid=65532,
            expected_gid=65532,
        )
    monkeypatch.setattr(worker, "_proc_status", lambda: closed_status)

    monkeypatch.setattr(
        worker.os,
        "environ",
        {**worker.EXPECTED_PROCESS_ENVIRONMENT, "UNEXPECTED": "1"},
    )
    with pytest.raises(ValueError, match="environment"):
        worker.runtime_preflight(
            input_root=input_root,
            output_root=output_root,
            host_cgroup_namespace_inode=111,
            expected_pids_max=64,
            expected_uid=65532,
            expected_gid=65532,
        )
    monkeypatch.setattr(
        worker.os, "environ", dict(worker.EXPECTED_PROCESS_ENVIRONMENT))

    monkeypatch.setattr(
        worker, "_namespace_link", lambda _path: ("cgroup:[111]", 111))
    with pytest.raises(ValueError, match="shares the host"):
        worker.runtime_preflight(
            input_root=input_root,
            output_root=output_root,
            host_cgroup_namespace_inode=111,
            expected_pids_max=64,
            expected_uid=65532,
            expected_gid=65532,
        )
    monkeypatch.setattr(
        worker, "_namespace_link", lambda _path: ("cgroup:[222]", 222))

    monkeypatch.setattr(
        worker,
        "_read_kernel_text",
        lambda path: "0::/\n" if path.name == "cgroup" else "max\n",
    )
    with pytest.raises(ValueError, match="unlimited"):
        worker.runtime_preflight(
            input_root=input_root,
            output_root=output_root,
            host_cgroup_namespace_inode=111,
            expected_pids_max=64,
            expected_uid=65532,
            expected_gid=65532,
        )
    monkeypatch.setattr(
        worker,
        "_read_kernel_text",
        lambda path: "0::/\n" if path.name == "cgroup" else "64\n",
    )

    monkeypatch.setattr(
        worker,
        "_mount_observations",
        lambda: [
            *writable_pseudo,
            {
                "path": str(output_root.resolve()),
                "filesystem": "ext4",
                "read_only": False,
            },
            {"path": "/unexpected", "filesystem": "tmpfs", "read_only": False},
        ],
    )
    with pytest.raises(ValueError, match="writable mount closure"):
        worker.runtime_preflight(
            input_root=input_root,
            output_root=output_root,
            host_cgroup_namespace_inode=111,
            expected_pids_max=64,
            expected_uid=65532,
            expected_gid=65532,
        )
    monkeypatch.setattr(
        worker,
        "_mount_observations",
        lambda: [
            *writable_pseudo,
            {
                "path": str(output_root.resolve()),
                "filesystem": "ext4",
                "read_only": False,
            },
        ],
    )

    monkeypatch.setattr(
        worker,
        "_device_node_records",
        lambda: [
            *(dict(record) for record in worker.EXPECTED_DEVICE_NODES),
            {"path": "/dev/sda", "type": "block", "major": 8, "minor": 0},
        ],
    )
    with pytest.raises(ValueError, match="device-node closure"):
        worker.runtime_preflight(
            input_root=input_root,
            output_root=output_root,
            host_cgroup_namespace_inode=111,
            expected_pids_max=64,
            expected_uid=65532,
            expected_gid=65532,
        )
    monkeypatch.setattr(
        worker,
        "_device_node_records",
        lambda: [dict(record) for record in worker.EXPECTED_DEVICE_NODES],
    )

    monkeypatch.setattr(worker, "_network_interfaces", lambda: ["eth0", "lo"])
    with pytest.raises(ValueError, match="non-loopback"):
        worker.runtime_preflight(
            input_root=input_root,
            output_root=output_root,
            host_cgroup_namespace_inode=111,
            expected_pids_max=64,
            expected_uid=65532,
            expected_gid=65532,
        )


def test_input_symlink_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    target = tmp_path / "target"
    target.write_text("x", encoding="utf-8")
    (root / "escape").symlink_to(target)
    with pytest.raises(ValueError, match="unsupported object"):
        worker._assert_symlink_free(root)


def test_base_input_directory_requires_exact_sha40_leaf(tmp_path: Path) -> None:
    revision = "b968826d9c46dd6066d109eabc6255188de91218"
    input_root = tmp_path / "input"
    expected = input_root / "base" / revision
    expected.mkdir(parents=True)
    assert worker._base_input_directory(input_root, revision) == expected

    with pytest.raises(ValueError, match="lowercase 40-character Git SHA"):
        worker._base_input_directory(input_root, "../base")

    other = input_root / "base" / ("a" * 40)
    expected.rename(other)
    with pytest.raises(ValueError, match="base-revision"):
        worker._base_input_directory(input_root, revision)


def test_canonical_write_seals_despite_restrictive_umask(tmp_path: Path) -> None:
    output = tmp_path / "evidence.json"
    previous = os.umask(0o077)
    try:
        worker._canonical_write(output, {"value": 1})
    finally:
        os.umask(previous)
    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o444
    assert output.read_bytes() == worker.canonical_bytes({"value": 1}, pretty=True)


def test_argument_parser_exposes_only_closed_runtime_controls() -> None:
    args = worker.build_arg_parser().parse_args([
        "run",
        "--base-revision", "b968826d9c46dd6066d109eabc6255188de91218",
        "--expected-runtime-manifest-file-sha256", "a" * 64,
        "--max-log-bytes", "4096",
        "--conversion-timeout-seconds", "60",
        "--host-cgroup-namespace-inode", "111",
        "--expected-pids-max", "64",
        "--expected-uid", "65532",
        "--expected-gid", "65532",
    ])
    assert args.command == "run"
    assert args.base_revision == "b968826d9c46dd6066d109eabc6255188de91218"
    assert args.max_log_bytes == 4096
    assert args.host_cgroup_namespace_inode == 111
    assert args.expected_pids_max == 64
    assert args.expected_uid == 65532
    assert args.expected_gid == 65532
    assert not hasattr(args, "input_root")
    assert not hasattr(args, "converter_root")


def test_dockerfile_is_offline_hash_locked_and_resets_image_config() -> None:
    source = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert "# syntax=" not in source
    assert "ARG PYTHON_BASE_IMAGE" in source
    assert "FROM ${PYTHON_BASE_IMAGE} AS assemble" in source
    assert 'r"sha256:[0-9a-f]{64}"' in source
    assert "TARGETARCH" not in source
    assert "--no-index" in source
    assert "--require-hashes" in source
    assert "--only-binary=:all:" in source
    assert '"3.12.8"' in source
    assert "FROM scratch" in source
    assert "COPY --from=assemble / /" in source
    assert "USER 65532:65532" in source
    assert "PYTHONNOUSERSITE=1" in source
    assert "ENTRYPOINT" in source
    assert "curl " not in source
    assert "git clone" not in source


def test_worker_subprocess_is_explicitly_shell_free() -> None:
    source = WORKER_PATH.read_text(encoding="utf-8")
    assert "shell=False" in source
    assert "shell=True" not in source
    assert "os.system" not in source
    assert "subprocess.run(" not in source


def test_held_binding_rejects_path_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "asset.json"
    target.write_text('{\n  "value": "original"\n}\n', encoding="utf-8")
    replacement = tmp_path / "replacement.json"
    replacement.write_text("replacement\n", encoding="utf-8")
    displaced = tmp_path / "displaced.json"
    real_lstat = worker.os.lstat
    swapped = False

    def hostile_lstat(path: str | os.PathLike[str]) -> os.stat_result:
        nonlocal swapped
        if Path(path) == target and not swapped:
            swapped = True
            target.rename(displaced)
            replacement.rename(target)
        return real_lstat(path)

    monkeypatch.setattr(worker.os, "lstat", hostile_lstat)
    with pytest.raises(ValueError, match="does not name the held file"):
        worker._json_binding(target, "hostile asset")


def test_tree_inventory_rejects_file_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    target = root / "entry.bin"
    target.write_bytes(b"original")
    replacement = root / "replacement.bin"
    replacement.write_bytes(b"replacement")
    displaced = root / "displaced.bin"
    real_open = worker.os.open
    swapped = False

    def hostile_open(
        path: object,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal swapped
        if path == "entry.bin" and dir_fd is not None and not swapped:
            swapped = True
            target.rename(displaced)
            replacement.rename(target)
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(worker.os, "open", hostile_open)
    with pytest.raises(ValueError, match="changed identity"):
        worker._tree_inventory(root)


def test_bounded_runner_timeout_survives_closed_pipes(tmp_path: Path) -> None:
    script = tmp_path / "close-and-sleep.py"
    script.write_text(
        "import os, time\nos.close(1)\nos.close(2)\ntime.sleep(5)\n",
        encoding="utf-8",
    )
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="exceeded timeout"):
        worker._run_bounded(
            label="sleeper",
            command=[sys.executable, str(script)],
            cwd=tmp_path,
            environment={"PATH": os.environ.get("PATH", "")},
            stdout_path=tmp_path / "stdout.log",
            stderr_path=tmp_path / "stderr.log",
            max_log_bytes=4096,
            timeout_seconds=1,
        )
    assert time.monotonic() - started < 4


def test_gpu_elf_scan_is_specific_and_covers_opt(tmp_path: Path) -> None:
    clean = tmp_path / "clean.so"
    clean.write_bytes(b"\x7fELF ordinary cpu library\n")
    text = tmp_path / "documentation.txt"
    text.write_bytes(b"libcuda.so in non-ELF documentation\n")
    assert worker._gpu_elf_findings([tmp_path]) == []
    suspect = tmp_path / "plugin.so"
    suspect.write_bytes(
        b"\x7fELF prefix libcuda.so.1 libnvJitLink.so.1 libtriton.so suffix\n")
    assert worker._gpu_elf_findings([tmp_path]) == [{
        "path": str(suspect),
        "tokens": ["libcuda.so", "libnvJitLink.so", "libtriton.so"],
    }]


def test_seal_binding_rejects_hardlinks(tmp_path: Path) -> None:
    output = tmp_path / "output.bin"
    output.write_bytes(b"bytes")
    os.link(output, tmp_path / "second-name.bin")
    with pytest.raises(ValueError, match="singly linked"):
        worker._seal_regular_binding(output, "output")


def test_runtime_manifest_recomputes_all_embedded_inventories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_path = tmp_path / "conversion_worker.py"
    lock_path = tmp_path / "requirements-cpu.lock"
    package_path = tmp_path / "package-inventory.json"
    library_path = tmp_path / "shared-library-inventory.json"
    llama_path = tmp_path / "llama-cpp-inventory.json"
    manifest_path = tmp_path / "runtime-manifest.json"
    worker_path.write_text("worker\n", encoding="utf-8")
    lock_path.write_text("lock\n", encoding="utf-8")
    packages = {"schema": "python-package-inventory-v1", "packages": []}
    libraries = {"schema": "shared-library-inventory-v1", "libraries": []}
    llama = {
        "schema": "llama-cpp-conversion-closure-inventory-v1",
        "root": str(tmp_path / "llama.cpp"),
        "entries": [],
    }
    cpu = {
        "torch_version": "test+cpu",
        "torch_cuda_version": None,
        "torch_cuda_available": False,
        "torch_cuda_built": False,
        "rejected_packages": [],
        "rejected_libraries": [],
        "rejected_elf_gpu_references": [],
    }
    for path, value in (
        (package_path, packages),
        (library_path, libraries),
        (llama_path, llama),
    ):
        worker._canonical_write(path, value)
    monkeypatch.setattr(worker, "WORKER_PATH", worker_path)
    monkeypatch.setattr(worker, "REQUIREMENTS_LOCK", lock_path)
    monkeypatch.setattr(worker, "PACKAGE_INVENTORY", package_path)
    monkeypatch.setattr(worker, "SHARED_LIBRARY_INVENTORY", library_path)
    monkeypatch.setattr(worker, "LLAMA_CPP_INVENTORY", llama_path)
    monkeypatch.setattr(
        worker,
        "EXPECTED_PYTHON_VERSION",
        sys.version.split()[0],
    )
    monkeypatch.setattr(
        worker,
        "_runtime_inventory_values",
        lambda: (packages, libraries, llama, cpu),
    )
    python_path = Path(sys.executable).resolve(strict=True)
    body = {
        "schema": worker.RUNTIME_SCHEMA,
        "non_authoritative": True,
        "python": {
            "version": sys.version.split()[0],
            "executable": worker._regular_binding(
                python_path, "Python executable"),
        },
        "worker": worker._regular_binding(worker_path, "worker"),
        "requirements_lock": worker._regular_binding(lock_path, "lock"),
        "llama_cpp_inventory": worker._json_binding(llama_path, "llama")[1],
        "package_inventory": worker._json_binding(package_path, "packages")[1],
        "shared_library_inventory": worker._json_binding(
            library_path, "libraries")[1],
        "cpu_only": cpu,
        **{field: False for field in worker.FALSE_FIELDS},
    }
    manifest = {**body, "manifest_sha256": worker.canonical_sha256(body)}
    worker._canonical_write(manifest_path, manifest)
    digest = worker._regular_binding(manifest_path, "manifest")["sha256"]
    loaded, binding = worker._load_runtime_manifest(manifest_path, digest)
    assert loaded == manifest
    assert binding["sha256"] == digest

    drifted_packages = {
        "schema": "python-package-inventory-v1",
        "packages": [{"name": "unexpected", "version": "1"}],
    }
    monkeypatch.setattr(
        worker,
        "_runtime_inventory_values",
        lambda: (drifted_packages, libraries, llama, cpu),
    )
    with pytest.raises(ValueError, match="package_inventory content drifted"):
        worker._load_runtime_manifest(manifest_path, digest)

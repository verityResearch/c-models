"""Offline source/wheel contract fixtures; no DeepSpeed or native compilation."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile

import pytest

import private_deepspeed as builder
from private_5b_profile import DEEPSPEED_VERSION


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    archive = tmp_path / "deepspeed-0.19.6.tar.gz"
    before, after = b"old\n", b"new\n"
    root = "deepspeed-0.19.6"
    name = "deepspeed/ops/adam/cpu_adam.py"
    with tarfile.open(archive, "w:gz") as handle:
        for path, data in ((name, before), ("LICENSE", b"fixture license\n")):
            member = tarfile.TarInfo(root + "/" + path)
            member.size = len(data)
            handle.addfile(member, io.BytesIO(data))
    patch = tmp_path / "native.patch"
    patch.write_text(f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-old\n+new\n")
    lock = {"schema_version": 1, "package": "deepspeed", "native_state_abi": 1,
        "patched_version": DEEPSPEED_VERSION, "build_string": "+cmodels.1",
        "upstream_archive": {"root": root, "sha256": digest(archive.read_bytes())},
        "patch": {"filename": patch.name, "sha256": digest(patch.read_bytes())},
        "files": [{"path": name, "before_sha256": digest(before), "after_sha256": digest(after)}]}
    lock_file = tmp_path / "lock.json"
    lock_file.write_text(json.dumps(lock))
    monkeypatch.setattr(builder, "LOCK", lock_file)
    return archive, tmp_path / "output", lock_file, lock


def make_wheel(path, lock, *, payload=b"new\n", version=None, license_data=b"fixture license\n"):
    version = version or DEEPSPEED_VERSION
    dist = f"deepspeed-{DEEPSPEED_VERSION}.dist-info"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr(lock["files"][0]["path"], payload)
        wheel.writestr(dist + "/METADATA", f"Name: deepspeed\nVersion: {version}\n")
        wheel.writestr(dist + "/licenses/LICENSE", license_data)


def test_prepare_exact_sources_and_keep_existing_output(bundle):
    archive, output, _, lock = bundle
    source = builder.prepare_source(archive, output)
    assert (source / lock["files"][0]["path"]).read_bytes() == b"new\n"
    with pytest.raises(FileExistsError):
        builder.prepare_source(archive, output)
    assert (source / "LICENSE").read_bytes() == b"fixture license\n"


@pytest.mark.parametrize("fault", ["archive", "patch", "version", "preimage", "postimage"])
def test_changed_input_or_source_refused(bundle, fault):
    archive, output, lock_file, lock = bundle
    if fault == "archive":
        archive.write_bytes(b"wrong archive")
    elif fault == "patch":
        (lock_file.parent / "native.patch").write_text("wrong patch")
    elif fault == "version":
        lock["patched_version"] = "0.19.6"
    else:
        key = "before_sha256" if fault == "preimage" else "after_sha256"
        lock["files"][0][key] = "0" * 64
    lock_file.write_text(json.dumps(lock))
    with pytest.raises(ValueError):
        builder.prepare_source(archive, output)
    if fault in ("archive", "patch", "version"):
        assert not output.exists()


@pytest.mark.parametrize("path,kind", [("../escape", "file"), ("other/file", "file"),
    ("deepspeed-0.19.6/link", "symlink"), ("deepspeed-0.19.6/fifo", "fifo")])
def test_extraction_refuses_escape_and_special_members(bundle, path, kind):
    archive, output, lock_file, lock = bundle
    with tarfile.open(archive, "w:gz") as handle:
        member = tarfile.TarInfo(path)
        if kind == "symlink":
            member.type, member.linkname = tarfile.SYMTYPE, "/tmp"
        elif kind == "fifo":
            member.type = tarfile.FIFOTYPE
        handle.addfile(member)
    lock["upstream_archive"]["sha256"] = digest(archive.read_bytes())
    lock_file.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="archive member"):
        builder.prepare_source(archive, output)
    assert not (output / lock["upstream_archive"]["root"]).exists()


@pytest.mark.parametrize("fault", [None, "payload", "version", "license", "filename", "duplicate"])
def test_verify_wheel_binds_metadata_payload_and_license(bundle, fault):
    _, output, _, lock = bundle
    output.mkdir()
    version = "0.19.6" if fault == "filename" else DEEPSPEED_VERSION
    wheel = output / f"deepspeed-{version}-py3-none-any.whl"
    make_wheel(wheel, lock, payload=b"old\n" if fault == "payload" else b"new\n",
               version="0.19.6" if fault == "version" else None,
               license_data=b"changed" if fault == "license" else b"fixture license\n")
    if fault == "duplicate":
        with pytest.warns(UserWarning), zipfile.ZipFile(wheel, "a") as handle:
            handle.writestr(lock["files"][0]["path"], b"new\n")
    if fault:
        with pytest.raises(ValueError):
            builder.verify_wheel(wheel, lock, digest(b"fixture license\n"))
    else:
        assert builder.verify_wheel(wheel, lock, digest(b"fixture license\n")) == digest(wheel.read_bytes())


def test_offline_build_uses_current_interpreter_and_records_non_acceptance(bundle, monkeypatch):
    archive, output, _, lock = bundle
    real_run = subprocess.run
    calls = []
    def run(argv, **kwargs):
        if "pip" not in argv:
            return real_run(argv, **kwargs)
        calls.append((argv, kwargs))
        wheels = Path(argv[argv.index("--wheel-dir") + 1])
        wheels.mkdir(exist_ok=True)
        make_wheel(wheels / f"deepspeed-{DEEPSPEED_VERSION}-py3-none-any.whl", lock)
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(builder.subprocess, "run", run)
    monkeypatch.setenv("DS_BUILD_CPU_ADAM", "1")
    receipt = builder.build_wheel(archive, output)
    argv, kwargs = calls[0]
    assert argv[0] == builder.sys.executable
    assert {"--no-index", "--no-deps", "--no-build-isolation"} <= set(argv)
    assert kwargs["env"]["DS_BUILD_OPS"] == "0"
    assert "DS_BUILD_CPU_ADAM" not in kwargs["env"]
    assert kwargs["env"]["DS_BUILD_STRING"] == "+cmodels.1"
    assert kwargs["env"]["PYTHONHASHSEED"] == "0"
    assert kwargs["env"]["SOURCE_DATE_EPOCH"] == "315532800"
    assert receipt["native_accepted"] is False and receipt["training_authorized"] is False
    assert json.loads((output / "build-receipt.json").read_text()) == receipt


def test_build_failure_leaves_logs_but_no_success_receipt(bundle, monkeypatch):
    archive, output, _, _ = bundle
    real_run = subprocess.run
    def run(argv, **kwargs):
        if "pip" in argv:
            raise subprocess.CalledProcessError(1, argv)
        return real_run(argv, **kwargs)
    monkeypatch.setattr(builder.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        builder.build_wheel(archive, output)
    assert (output / "wheel-build.log").exists()
    assert not (output / "build-receipt.json").exists()

"""Assembly tests use inert artifacts and a mocked installer, never native code."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

from standalone_runtime import assemble_runtime as subject


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def table(columns, rows):
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return out.getvalue().encode()


def archive(path, files, *, link=None):
    with tarfile.open(path, "w") as tar:
        for name, raw in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            member.mode = 0o755 if name.endswith("python3.12") else 0o644
            tar.addfile(member, io.BytesIO(raw))
        if link:
            member = tarfile.TarInfo(link[0])
            member.type = tarfile.SYMTYPE
            member.linkname = link[1]
            tar.addfile(member)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    python_archive = tmp_path / "python.tar"
    archive(python_archive, {"python/bin/python3.12": b"inert fixture"})
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "example.whl").write_bytes(b"inert wheel")
    python_notices = tmp_path / "python-notices"
    python_notices.mkdir()
    (python_notices / "LICENSE").write_bytes(b"python notice")
    token_notices = tmp_path / "token-notices"
    token_notices.mkdir()
    (token_notices / "LICENSE").write_bytes(b"token notice")
    lock = b"example==1 --hash=sha256:" + digest(b"inert wheel").encode() + b"\n"
    pin = {
        "interpreter": "python/bin/python3.12",
        "runtime_archive": {"bytes": python_archive.stat().st_size,
                            "sha256": digest(python_archive.read_bytes())},
        "dependency_lock": {"path": "requirements-linux-x86_64-cpu.lock", "sha256": digest(lock)},
    }
    files = {
        "README.md": b"fixture",
        "scripts/standalone_runtime/verifier-linux-amd64.json": json.dumps({
            "archive": {"bytes": 11, "sha256": digest(b"inert image")},
            "oci_manifest": {"digest": "sha256:" + "a" * 64},
            "native_acceptance": False, "license_clearance": False,
        }).encode(),
        "scripts/standalone_runtime/python-linux-x86_64.json": json.dumps(pin).encode(),
        "scripts/standalone_runtime/requirements-linux-x86_64-cpu.lock": lock,
        "scripts/standalone_runtime/wheelhouse-inventory.tsv": table(
            ["filename", "bytes", "sha256"], [["example.whl", 11, digest(b"inert wheel")]]),
        "scripts/standalone_runtime/python-notice-files.tsv": table(
            ["path", "bytes", "sha256"], [["LICENSE", 13, digest(b"python notice")]]),
        "scripts/standalone_runtime/tokenizers-notice-files.tsv": table(
            ["path", "source", "member", "bytes", "sha256"],
            [["LICENSE", "fixture", "LICENSE", 12, digest(b"token notice")]]),
    }
    manifest = {"schema_version": 1, "source_commit": "1" * 40,
                "release_model": None, "release_ready": False,
                "files": [{"path": p, "mode": "100755" if p == "README.md" else "100644",
                           "bytes": len(raw), "sha256": digest(raw)}
                          for p, raw in files.items()]}
    files["SOURCE_MANIFEST.json"] = json.dumps(manifest).encode()
    source = tmp_path / "source.tar"
    archive(source, files)
    calls = []
    monkeypatch.setattr(subject, "_install", lambda root: calls.append(root))
    return dict(source=source, source_sha256=digest(source.read_bytes()),
                python_archive=python_archive, wheelhouse=wheels,
                python_notices=python_notices, tokenizer_notices=token_notices,
                output=tmp_path / "assembled runtime"), calls


def test_assembly_keeps_all_inputs_and_explicit_nonrelease_state(inputs):
    args, calls = inputs
    result = subject.assemble_runtime(**args)
    root = args["output"]
    assert calls == [root]
    assert not (root / "INCOMPLETE").exists()
    assert result["release_model"] is None and result["release_ready"] is False
    assert result["license_clearance"] is False
    assert result["verifier_image"] is None
    assert (root / "payload/wheels/example.whl").read_bytes() == b"inert wheel"
    assert (root / "notices/python/LICENSE").read_bytes() == b"python notice"
    assert (root / "notices/tokenizers/LICENSE").read_bytes() == b"token notice"
    assert (root / "app/README.md").read_bytes() == b"fixture"
    assert (root / "app/README.md").stat().st_mode & 0o777 == 0o755
    assert json.loads((root / "RUNTIME_MANIFEST.json").read_text()) == result


def test_optional_verifier_archive_is_copied_before_interpreter_execution(inputs, monkeypatch):
    args, _ = inputs
    image = args["output"].parent / "image.tar.zst"
    image.write_bytes(b"inert image")
    def install(root):
        assert (root / "payload/verifier-image.tar.zst").read_bytes() == b"inert image"
    monkeypatch.setattr(subject, "_install", install)
    result = subject.assemble_runtime(**args, verifier_archive=image)
    assert result["verifier_image"]["oci_manifest"]["digest"] == "sha256:" + "a" * 64
    assert result["native_acceptance"] is False
    row = next(r for r in result["files"] if r["path"] == "payload/verifier-image.tar.zst")
    assert row["sha256"] == digest(b"inert image") and row["bytes"] == 11


def test_assembly_cli_accepts_optional_verifier_archive(inputs, monkeypatch, capsys):
    args, _ = inputs
    image = args["output"].parent / "image.tar.zst"
    image.write_bytes(b"inert image")
    argv = ["assemble_runtime.py"]
    for name, value in {**args, "verifier_archive": image}.items():
        argv.extend(["--" + name.replace("_", "-"), str(value)])
    monkeypatch.setattr(sys, "argv", argv)
    assert subject.main() == 0
    assert json.loads(capsys.readouterr().out)["verifier_image"]["archive"]["bytes"] == 11


@pytest.mark.parametrize("fault", ["missing", "changed", "symlink"])
def test_bad_verifier_archive_refuses_before_interpreter_execution(inputs, fault):
    args, calls = inputs
    image = args["output"].parent / "image.tar.zst"
    if fault == "changed":
        image.write_bytes(b"wrong image")
    elif fault == "symlink":
        target = image.with_suffix(".real")
        target.write_bytes(b"inert image")
        image.symlink_to(target)
    with pytest.raises((ValueError, OSError)):
        subject.assemble_runtime(**args, verifier_archive=image)
    assert calls == []
    assert (args["output"] / "INCOMPLETE").exists()
    assert not (args["output"] / "RUNTIME_MANIFEST.json").exists()


@pytest.mark.parametrize("asset", ["source", "python_archive", "wheel", "python_notice", "token_notice"])
def test_changed_inputs_refuse_before_install(inputs, asset):
    args, calls = inputs
    paths = {"source": args["source"], "python_archive": args["python_archive"],
             "wheel": args["wheelhouse"] / "example.whl",
             "python_notice": args["python_notices"] / "LICENSE",
             "token_notice": args["tokenizer_notices"] / "LICENSE"}
    paths[asset].write_bytes(b"changed")
    with pytest.raises((ValueError, OSError)):
        subject.assemble_runtime(**args)
    assert not calls
    assert not (args["output"] / "RUNTIME_MANIFEST.json").exists()


def test_existing_destination_refuses_without_changes(inputs):
    args, calls = inputs
    args["output"].mkdir()
    (args["output"] / "keep").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        subject.assemble_runtime(**args)
    assert list(args["output"].iterdir()) == [args["output"] / "keep"]
    assert not calls


def test_failed_install_retains_incomplete_marker(inputs, monkeypatch):
    args, _ = inputs
    def fail(root):
        raise RuntimeError("injected installer failure")
    monkeypatch.setattr(subject, "_install", fail)
    with pytest.raises(RuntimeError, match="injected"):
        subject.assemble_runtime(**args)
    assert (args["output"] / "INCOMPLETE").is_file()
    assert not (args["output"] / "RUNTIME_MANIFEST.json").exists()


@pytest.mark.parametrize("name,link", [
    ("../escape", None), ("/absolute", None),
    ("python/bin/link", "/etc/passwd"), ("python/bin/link", "../../escape"),
])
def test_archive_escape_refuses_before_extraction(tmp_path, name, link):
    tar_path = tmp_path / "bad.tar"
    if link:
        archive(tar_path, {}, link=(name, link))
    else:
        archive(tar_path, {name: b"bad"})
    target = tmp_path / "target"
    target.mkdir()
    with pytest.raises(ValueError):
        subject._extract_python(tar_path, target)
    assert not (tmp_path / "escape").exists()


def test_internal_python_symlink_is_preserved(tmp_path):
    path = tmp_path / "python.tar"
    archive(path, {"python/bin/python3.12": b"inert"},
            link=("python/bin/python", "python3.12"))
    target = tmp_path / "target"
    target.mkdir()
    subject._extract_python(path, target)
    assert (target / "python/bin/python").is_symlink()
    assert (target / "python/bin/python").read_bytes() == b"inert"


def test_symlink_input_is_not_consumed(inputs):
    args, calls = inputs
    wheel = args["wheelhouse"] / "example.whl"
    original = wheel.with_suffix(".saved")
    wheel.rename(original)
    wheel.symlink_to(original)
    with pytest.raises((ValueError, OSError)):
        subject.assemble_runtime(**args)
    assert not calls


def test_tree_inventory_records_directory_links_and_modes(tmp_path):
    (tmp_path / "directory").mkdir()
    (tmp_path / "link").symlink_to("directory", target_is_directory=True)
    (tmp_path / "executable").write_bytes(b"fixture")
    (tmp_path / "executable").chmod(0o755)
    records = {row["path"]: row for row in subject._inventory_tree(tmp_path)}
    assert records["link"]["symlink"] == "directory"
    assert records["executable"]["mode"] == 0o755

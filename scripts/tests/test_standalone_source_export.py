"""Committed-source export controls; no release artifacts or native execution."""

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from standalone_runtime import export_source as subject


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null",
         "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         *args], stderr=subprocess.PIPE).decode().strip()


def commit(repo):
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "fixture")
    return git(repo, "rev-parse", "HEAD")


def inventory(rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(["role", "source", "path"])
    writer.writerows(rows)
    return buffer.getvalue()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repository"
    root.mkdir()
    git(root, "init", "-q")
    (root / "scripts/standalone_runtime").mkdir(parents=True)
    (root / "runtime.py").write_text("original = True\n")
    (root / "guide.md").write_text("# Fixture\n")
    (root / subject.INVENTORY_PATH).write_text(inventory([
        ("maintenance", "guide.md", "README.md"),
        ("runtime", "runtime.py", "runtime.py"),
    ]))
    commit(root)
    return root


def read_archive(path):
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        assert all(member.isfile() for member in members)
        assert len({m.name for m in members}) == len(members)
        result = {}
        for member in members:
            with archive.extractfile(member) as handle:
                result[member.name] = handle.read()
        return result


def test_export_is_exact_deterministic_and_ignores_live_edits(repo, tmp_path, monkeypatch):
    revision = git(repo, "rev-parse", "HEAD")
    (repo / "runtime.py").write_text("dirty = True\n")
    (repo / ".env").write_text("PRIVATE=never-export\n")
    (repo / subject.INVENTORY_PATH).write_text("dirty inventory")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "nonexistent"))
    first, second = tmp_path / "one.tar", tmp_path / "two.tar"
    receipt = subject.export_source(repo, revision, first)
    subject.export_source(repo, revision, second)
    assert first.read_bytes() == second.read_bytes()
    assert receipt["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    files = read_archive(first)
    manifest = json.loads(files.pop("SOURCE_MANIFEST.json"))
    assert files == {"README.md": b"# Fixture\n", "runtime.py": b"original = True\n"}
    assert manifest["source_commit"] == revision
    assert manifest["release_ready"] is False
    assert manifest["release_model"] is None
    for row in manifest["files"]:
        assert row["bytes"] == len(files[row["path"]])
        assert row["sha256"] == hashlib.sha256(files[row["path"]]).hexdigest()
    assert (repo / "runtime.py").read_text() == "dirty = True\n"


@pytest.mark.parametrize("revision", ["HEAD", "main", "--help", "a" * 7, "a" * 40])
def test_revision_must_be_an_existing_exact_commit(repo, tmp_path, revision):
    output = tmp_path / "rejected.tar"
    with pytest.raises((ValueError, RuntimeError)):
        subject.export_source(repo, revision, output)
    assert not output.exists()


@pytest.mark.parametrize("change", ["missing", "symlink", "directory"])
def test_non_regular_or_missing_committed_source_refuses(repo, tmp_path, change):
    source = repo / "runtime.py"
    source.unlink()
    if change == "symlink":
        source.symlink_to("guide.md")
    elif change == "directory":
        source.mkdir()
        (source / "child").write_text("not a blob")
    revision = commit(repo)
    output = tmp_path / "refused.tar"
    with pytest.raises(ValueError):
        subject.export_source(repo, revision, output)
    assert not output.exists()


@pytest.mark.parametrize("target", [
    "../escape", "/absolute", "a//b", "a/./b", "a/../b", "a\\b",
    "", "SOURCE_MANIFEST.json", "runtime.py/child",
])
def test_unsafe_reserved_or_colliding_paths_refuse(repo, tmp_path, target):
    (repo / subject.INVENTORY_PATH).write_text(inventory([
        ("runtime", "runtime.py", "runtime.py"),
        ("maintenance", "guide.md", target),
    ]))
    revision = commit(repo)
    with pytest.raises(ValueError):
        subject.export_source(repo, revision, tmp_path / "rejected.tar")


def test_duplicate_destination_refuses(repo, tmp_path):
    (repo / subject.INVENTORY_PATH).write_text(inventory([
        ("runtime", "runtime.py", "same.py"), ("maintenance", "guide.md", "same.py"),
    ]))
    with pytest.raises(ValueError):
        subject.export_source(repo, commit(repo), tmp_path / "rejected.tar")


def test_existing_output_is_never_replaced(repo, tmp_path):
    output = tmp_path / "existing.tar"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        subject.export_source(repo, git(repo, "rev-parse", "HEAD"), output)
    assert output.read_bytes() == b"keep"


def test_executable_mode_and_blob_identity_are_recorded(repo, tmp_path):
    (repo / "runtime.py").chmod(0o755)
    revision = commit(repo)
    output = tmp_path / "modes.tar"
    subject.export_source(repo, revision, output)
    with tarfile.open(output) as archive:
        assert archive.getmember("runtime.py").mode == 0o755
    manifest = json.loads(read_archive(output)["SOURCE_MANIFEST.json"])
    record = next(r for r in manifest["files"] if r["path"] == "runtime.py")
    assert record["git_blob"] == git(repo, "rev-parse", revision + ":runtime.py")


@pytest.mark.parametrize("raw", ["", "wrong\theader\n", "role\tsource\tpath\n",
    "role\tsource\tpath\nunknown\truntime.py\truntime.py\n"])
def test_invalid_or_empty_inventory_refuses(repo, tmp_path, raw):
    (repo / subject.INVENTORY_PATH).write_text(raw)
    with pytest.raises(ValueError):
        subject.export_source(repo, commit(repo), tmp_path / "bad.tar")

def test_inventory_itself_must_be_a_regular_committed_file(repo, tmp_path):
    path = repo / subject.INVENTORY_PATH
    raw = path.read_text()
    path.unlink()
    path.symlink_to(raw)
    with pytest.raises(ValueError):
        subject.export_source(repo, commit(repo), tmp_path / "bad-inventory.tar")


def test_failed_tar_write_leaves_no_partial_destination(repo, tmp_path, monkeypatch):
    output = tmp_path / "failed.tar"
    def fail(*args, **kwargs):
        raise OSError("injected write failure")
    monkeypatch.setattr(tarfile.TarFile, "addfile", fail)
    with pytest.raises(OSError, match="injected"):
        subject.export_source(repo, git(repo, "rev-parse", "HEAD"), output)
    assert not output.exists()
    assert not list(tmp_path.glob(".failed.tar.*"))


def test_attributes_do_not_filter_or_hide_allowlisted_blobs(repo, tmp_path):
    (repo / ".gitattributes").write_text("runtime.py export-ignore\n")
    output = tmp_path / "unfiltered.tar"
    subject.export_source(repo, commit(repo), output)
    assert read_archive(output)["runtime.py"] == b"original = True\n"

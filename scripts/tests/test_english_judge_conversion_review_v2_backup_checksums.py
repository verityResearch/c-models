"""Synthetic checksum syntax; not backup durability evidence."""

import pytest
import hashlib
import os
from types import SimpleNamespace

import english_judge_conversion_review_v2_backup_checksums as checksums

from english_judge_conversion_review_v2_backup_checksums import parse_backup_checksums


def test_existing_checksum_line_shape():
    assert parse_backup_checksums(b"a" * 64 + b"  checkpoints/model.bin\n") == (("checkpoints/model.bin", "a" * 64),)


@pytest.mark.parametrize("payload", [b"", b"a" * 64 + b"  ../escape\n", b"a" * 64 + b"  /absolute\n",
                                     b"a" * 64 + b"  a//b\n", b"A" * 64 + b"  file\n",
                                     b"a" * 64 + b"  file", (b"a" * 64 + b"  file\n") * 2,
                                     b"a" * 64 + b"  z\n" + b"b" * 64 + b"  a\n"])
def test_ambiguous_or_unsafe_inventory_rejects(payload):
    with pytest.raises(ValueError):
        parse_backup_checksums(payload)


@pytest.mark.parametrize("fault", [None, "digest", "inventory", "link"])
def test_actual_files_match_explicit_inventory(tmp_path, fault):
    data = b"checkpoint fixture"
    (tmp_path / "artifact").write_bytes(data)
    if fault == "link":
        (tmp_path / "alias").symlink_to(tmp_path / "artifact")
    name = "alias" if fault == "link" else "artifact"
    digest = "0" * 64 if fault == "digest" else hashlib.sha256(data).hexdigest()
    manifest = f"{digest}  {name}\n".encode()
    if fault:
        with pytest.raises((ValueError, OSError)):
            checksums.verify_backup_files(str(tmp_path), manifest, required_names=("missing",) if fault == "inventory" else (name,))
    else:
        assert checksums.verify_backup_files(str(tmp_path), manifest, required_names=(name,)) == ((name, len(data), digest),)


@pytest.mark.parametrize("mutation", ["grow", "truncate", "replace", "rewrite", "hardlink"])
def test_changes_during_stream_reject(tmp_path, monkeypatch, mutation):
    artifact = tmp_path / "artifact"
    original = b"checkpoint fixture"
    artifact.write_bytes(original)
    manifest = f"{hashlib.sha256(original).hexdigest()}  artifact\n".encode()
    real_read = os.read
    changed = False

    def mutate_after_read(descriptor, size):
        nonlocal changed
        block = real_read(descriptor, size)
        if not changed:
            changed = True
            if mutation == "grow":
                with artifact.open("ab") as stream:
                    stream.write(b"extra")
            elif mutation == "truncate":
                artifact.write_bytes(b"")
            elif mutation == "replace":
                replacement = tmp_path / "replacement"
                replacement.write_bytes(original)
                replacement.replace(artifact)
            elif mutation == "rewrite":
                artifact.write_bytes(b"X" * len(original))
            else:
                os.link(artifact, tmp_path / "alias")
        return block

    monkeypatch.setattr(checksums.os, "read", mutate_after_read)
    with pytest.raises(ValueError, match="grew|changed"):
        checksums.verify_backup_files(str(tmp_path), manifest, required_names=("artifact",))


def test_existing_hardlink_rejects_before_read(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact"
    artifact.write_bytes(b"fixture")
    os.link(artifact, tmp_path / "alias")
    manifest = f"{hashlib.sha256(b'fixture').hexdigest()}  artifact\n".encode()

    def forbidden_read(*args):
        pytest.fail("hardlinked artifact must be rejected before reading")

    monkeypatch.setattr(checksums.os, "read", forbidden_read)
    with pytest.raises(ValueError, match="independent regular"):
        checksums.verify_backup_files(str(tmp_path), manifest, required_names=("artifact",))


def test_oversized_file_rejects_without_reading(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact"
    artifact.write_bytes(b"fixture")
    manifest = f"{hashlib.sha256(b'fixture').hexdigest()}  artifact\n".encode()
    real_fstat = os.fstat

    def oversized(descriptor):
        result = real_fstat(descriptor)
        if checksums.stat.S_ISREG(result.st_mode):
            return SimpleNamespace(st_mode=result.st_mode, st_nlink=1,
                                   st_size=64 * 1024**3 + 1)
        return result

    def forbidden_read(*args):
        pytest.fail("oversized artifact must be rejected before reading")

    monkeypatch.setattr(checksums.os, "fstat", oversized)
    monkeypatch.setattr(checksums.os, "read", forbidden_read)
    with pytest.raises(ValueError, match="bounded independent"):
        checksums.verify_backup_files(str(tmp_path), manifest, required_names=("artifact",))


def test_read_failure_closes_file_and_parent(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact"
    artifact.write_bytes(b"fixture")
    manifest = f"{hashlib.sha256(b'fixture').hexdigest()}  artifact\n".encode()
    real_parent = checksums._open_direct_parent
    held = []

    def record_parent(*args, **kwargs):
        result = real_parent(*args, **kwargs)
        held.append(result[1])
        return result

    def failed_read(descriptor, size):
        held.append(descriptor)
        raise OSError("injected read failure")

    monkeypatch.setattr(checksums, "_open_direct_parent", record_parent)
    monkeypatch.setattr(checksums.os, "read", failed_read)
    with pytest.raises(OSError, match="injected read failure"):
        checksums.verify_backup_files(str(tmp_path), manifest, required_names=("artifact",))
    assert len(held) == 2
    for descriptor in held:
        with pytest.raises(OSError):
            os.fstat(descriptor)


@pytest.mark.parametrize("change", ["rewrite", "remove", "replace", "symlink"])
def test_earlier_member_change_during_later_read_rejects(tmp_path, monkeypatch, change):
    first = tmp_path / "a"
    first.write_bytes(b"first")
    (tmp_path / "b").write_bytes(b"second")
    manifest = (f"{hashlib.sha256(b'first').hexdigest()}  a\n"
                f"{hashlib.sha256(b'second').hexdigest()}  b\n").encode()
    real_read = os.read

    def mutate_first(descriptor, size):
        block = real_read(descriptor, size)
        if block == b"second":
            if change == "rewrite":
                first.write_bytes(b"other")
            elif change == "remove":
                first.unlink()
            elif change == "replace":
                replacement = tmp_path / "replacement"
                replacement.write_bytes(b"first")
                replacement.replace(first)
            else:
                first.unlink()
                first.symlink_to(tmp_path / "b")
        return block

    monkeypatch.setattr(checksums.os, "read", mutate_first)
    with pytest.raises((ValueError, FileNotFoundError)):
        checksums.verify_backup_files(str(tmp_path), manifest, required_names=("a", "b"))

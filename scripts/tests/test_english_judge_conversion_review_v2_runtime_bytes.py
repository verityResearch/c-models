"""Synthetic regular-file acquisition tests; no runtime execution."""

import hashlib
import errno
import os

import pytest

import english_judge_conversion_review_v2_runtime_bytes as runtime
from english_judge_conversion_review_v2_runtime_bytes import read_runtime_file_bytes
from validate_english_judge_conversion_review import ConversionReviewValidationError


@pytest.mark.parametrize("bad_digest", [False, True])
def test_empty_member_requires_exact_digest(tmp_path, bad_digest):
    path = tmp_path / "__init__.py"
    path.write_bytes(b"")
    digest = hashlib.sha256(b"wrong" if bad_digest else b"").hexdigest()
    if bad_digest:
        with pytest.raises(ConversionReviewValidationError):
            read_runtime_file_bytes(str(path), expected_length=0, expected_sha256=digest)
    else:
        assert read_runtime_file_bytes(str(path), expected_length=0, expected_sha256=digest) == b""


@pytest.mark.parametrize("failure", ["none", "read", "digest", "missing"])
def test_descriptors_closed_on_all_outcomes(tmp_path, monkeypatch, failure):
    path = tmp_path / "runtime"
    if failure != "missing":
        path.write_bytes(b"x")
    held = []
    original_parent = runtime._open_direct_parent
    original_read = runtime._read_exact_descriptor_bytes

    def record_parent(*args, **kwargs):
        result = original_parent(*args, **kwargs)
        held.append(result[1])
        return result

    def record_read(descriptor, *args, **kwargs):
        held.append(descriptor)
        if failure == "read":
            raise OSError(errno.EIO, "synthetic read failure")
        return original_read(descriptor, *args, **kwargs)

    monkeypatch.setattr(runtime, "_open_direct_parent", record_parent)
    monkeypatch.setattr(runtime, "_read_exact_descriptor_bytes", record_read)
    arguments = dict(expected_length=1, expected_sha256=(
        "0" * 64 if failure == "digest" else hashlib.sha256(b"x").hexdigest()))
    if failure == "none":
        assert read_runtime_file_bytes(str(path), **arguments) == b"x"
    else:
        with pytest.raises(ConversionReviewValidationError):
            read_runtime_file_bytes(str(path), **arguments)
    assert len(held) == (1 if failure == "missing" else 2)
    for descriptor in held:
        with pytest.raises(OSError) as raised:
            os.fstat(descriptor)
        assert raised.value.errno == errno.EBADF


@pytest.mark.parametrize("mutation", ["none", "hash", "length", "symlink", "hardlink"])
def test_binary_runtime_acquisition(tmp_path, mutation):
    data = b"\x00synthetic\xffbinary"
    path = tmp_path / "runtime"
    path.write_bytes(data)
    selected = path
    if mutation == "symlink":
        selected = tmp_path / "alias"
        selected.symlink_to(path)
    elif mutation == "hardlink":
        os.link(path, tmp_path / "alias")
    args = dict(expected_length=len(data) + (mutation == "length"),
                expected_sha256="0" * 64 if mutation == "hash" else hashlib.sha256(data).hexdigest())
    if mutation == "none":
        assert read_runtime_file_bytes(str(selected), **args) == data
    else:
        with pytest.raises(ConversionReviewValidationError):
            read_runtime_file_bytes(str(selected), **args)


@pytest.mark.parametrize("mutation", ["replace", "rewrite"])
def test_change_during_read_is_rejected(tmp_path, monkeypatch, mutation):
    data = b"original bytes"
    path = tmp_path / "runtime"
    path.write_bytes(data)
    original_read = runtime._read_exact_descriptor_bytes

    def changed_read(*args, **kwargs):
        result = original_read(*args, **kwargs)
        if mutation == "replace":
            replacement = tmp_path / "replacement"
            replacement.write_bytes(data)
            replacement.replace(path)
        else:
            path.write_bytes(b"changed bytes and length")
        return result

    monkeypatch.setattr(runtime, "_read_exact_descriptor_bytes", changed_read)
    with pytest.raises(ConversionReviewValidationError):
        read_runtime_file_bytes(str(path), expected_length=len(data),
                                expected_sha256=hashlib.sha256(data).hexdigest())


def test_parent_symlink_is_rejected(tmp_path):
    direct = tmp_path / "direct"
    direct.mkdir()
    (direct / "runtime").write_bytes(b"x")
    alias = tmp_path / "alias"
    alias.symlink_to(direct, target_is_directory=True)
    with pytest.raises(ConversionReviewValidationError):
        read_runtime_file_bytes(str(alias / "runtime"), expected_length=1,
                                expected_sha256=hashlib.sha256(b"x").hexdigest())


@pytest.mark.parametrize("field,value", [
    ("path", None), ("expected_length", True), ("expected_length", -1),
    ("expected_length", 64 * 1024 * 1024 + 1),
    ("expected_sha256", "A" * 64), ("expected_sha256", None),
])
def test_bad_expectations_rejected_before_open(monkeypatch, field, value):
    def unexpected_open(*args, **kwargs):
        pytest.fail("invalid expectations reached filesystem")

    monkeypatch.setattr(runtime, "_open_direct_parent", unexpected_open)
    arguments = dict(path="unused", expected_length=1, expected_sha256="0" * 64)
    arguments[field] = value
    with pytest.raises(ConversionReviewValidationError):
        read_runtime_file_bytes(**arguments)

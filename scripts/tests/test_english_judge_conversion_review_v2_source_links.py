"""Synthetic source-link acquisition; no code execution or sealing."""

import hashlib

import pytest

import english_judge_conversion_review_v2_source_links as links
from english_judge_conversion_review_v2_source_links import read_release_member
from validate_english_judge_conversion_review import ConversionReviewValidationError


@pytest.mark.parametrize("kind", ["direct", "relative", "absolute", "directory", "escape", "cycle", "dangling"])
def test_release_links(tmp_path, kind):
    root = tmp_path / "release"
    root.mkdir()
    (root / "lib").mkdir()
    (root / "lib" / "file").write_bytes(b"synthetic")
    member = "lib/file"
    if kind != "direct":
        target = {"relative": "lib/file", "absolute": str(root / "lib/file"),
                  "directory": "lib", "escape": "../outside", "cycle": "alias",
                  "dangling": "missing"}[kind]
        (root / "alias").symlink_to(target)
        member = "alias/file" if kind == "directory" else "alias"
    (tmp_path / "outside").write_bytes(b"synthetic")
    args = dict(expected_length=9, expected_sha256=hashlib.sha256(b"synthetic").hexdigest())
    if kind in {"escape", "cycle", "dangling"}:
        with pytest.raises(ConversionReviewValidationError):
            read_release_member(str(root), member, **args)
    else:
        assert read_release_member(str(root), member, **args) == b"synthetic"


@pytest.mark.parametrize("mutation", ["link", "directory"])
def test_post_read_namespace_mutation_rejected(tmp_path, monkeypatch, mutation):
    root = tmp_path / "release"
    root.mkdir()
    (root / "lib").mkdir()
    (root / "lib/file").write_bytes(b"x")
    (root / "alias").symlink_to("lib/file")
    original = links.read_runtime_file_bytes

    def changing_read(*args, **kwargs):
        result = original(*args, **kwargs)
        if mutation == "link":
            (root / "alias").unlink()
            (root / "alias").symlink_to("lib/file")
        else:
            (root / "lib").rename(root / "old")
            (root / "lib").mkdir()
            (root / "lib/file").write_bytes(b"x")
        return result

    monkeypatch.setattr(links, "read_runtime_file_bytes", changing_read)
    with pytest.raises(ConversionReviewValidationError):
        read_release_member(str(root), "alias", expected_length=1,
                            expected_sha256=hashlib.sha256(b"x").hexdigest())


def test_oversized_member_rejected_before_io(monkeypatch):
    def no_io(*args, **kwargs):
        pytest.fail("oversized member reached filesystem")

    monkeypatch.setattr(links, "_open_direct_parent", no_io)
    with pytest.raises(ConversionReviewValidationError):
        read_release_member("/synthetic", "x" * 4097, expected_length=1,
                            expected_sha256="0" * 64)

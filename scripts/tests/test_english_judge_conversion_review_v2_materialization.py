"""Private-copy tests; no executable or production runtime is launched."""

import hashlib
import os

import pytest

import english_judge_conversion_review_v2_materialization as materialization
from english_judge_conversion_review_v2_materialization import stage_release_members, _verify_staged_tree
from validate_english_judge_conversion_review import ConversionReviewValidationError


def test_inventory_walk_errors_reject_even_after_expected_files(tmp_path, monkeypatch):
    (tmp_path / "a").write_bytes(b"x")
    (tmp_path / "a").chmod(0o444)
    members = (("a", 1, hashlib.sha256(b"x").hexdigest(), False),)
    def walk(path, **kwargs):
        yield str(tmp_path), ["unreadable-extra"], ["a"]
        if kwargs.get("onerror"):
            kwargs["onerror"](PermissionError("cannot enumerate extra subtree"))
    monkeypatch.setattr(materialization.os, "walk", walk)
    with pytest.raises((OSError, ConversionReviewValidationError)):
        _verify_staged_tree(tmp_path, members)


def test_owned_copy_retains_tree_for_storage_disposal(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    (root / "a.py").write_bytes(b"pass")
    destination = tmp_path / "owned"
    destination.mkdir(mode=0o700)
    members = (("a.py", 4, hashlib.sha256(b"pass").hexdigest(), False),)
    identities = materialization.populate_release_members(str(root), members, destination=str(destination))
    assert identities == _verify_staged_tree(destination, members, directory_mode=0o555)
    assert (destination / "a.py").read_bytes() == b"pass"
    assert (destination / "a.py").stat().st_ino != (root / "a.py").stat().st_ino


def test_owned_copy_rejects_nonempty_destination(tmp_path):
    (tmp_path / "keep").write_bytes(b"keep")
    with pytest.raises(ConversionReviewValidationError):
        materialization.populate_release_members("/unused", (("a", 0, hashlib.sha256(b"").hexdigest(), False),),
                                                 destination=str(tmp_path))
    assert (tmp_path / "keep").read_bytes() == b"keep"


def test_empty_package_member_stages_and_cleans(tmp_path):
    root = tmp_path / "release"
    (root / "package").mkdir(parents=True)
    source = root / "package" / "__init__.py"
    source.write_bytes(b"")
    members = (("package/__init__.py", 0, hashlib.sha256(b"").hexdigest(), False),)
    with stage_release_members(str(root), members, scratch_parent=str(tmp_path)) as staged:
        target = staged / "package" / "__init__.py"
        assert target.read_bytes() == b""
        assert target.stat().st_ino != source.stat().st_ino
        assert target.stat().st_mode & 0o777 == 0o444
    assert not staged.exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_traversal_mode_is_explicit_and_cleans(tmp_path, enabled):
    root = tmp_path / "release"
    (root / "package" / "nested").mkdir(parents=True)
    (root / "package" / "nested" / "a.py").write_bytes(b"pass")
    members = (("package/nested/a.py", 4, hashlib.sha256(b"pass").hexdigest(), False),)
    with stage_release_members(str(root), members, scratch_parent=str(tmp_path),
                               read_only_traversal=enabled) as staged:
        for path in (staged, staged / "package", staged / "package" / "nested"):
            assert path.stat().st_mode & 0o777 == (0o555 if enabled else 0o700)
        assert tmp_path.stat().st_mode & 0o077 == 0
    assert not staged.exists()


@pytest.mark.parametrize("bad", [1, 0, None, "yes"])
def test_traversal_flag_requires_exact_boolean(tmp_path, bad):
    with pytest.raises(ConversionReviewValidationError):
        with stage_release_members("/unused", (("x", 0, hashlib.sha256(b"").hexdigest(), False),),
                                   scratch_parent=str(tmp_path), read_only_traversal=bad):
            pytest.fail("invalid traversal flag accepted")
    assert not list(tmp_path.iterdir())


def test_traversal_mode_drift_rejects_and_cleans(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    (root / "a.py").write_bytes(b"pass")
    members = (("a.py", 4, hashlib.sha256(b"pass").hexdigest(), False),)
    with pytest.raises(ConversionReviewValidationError):
        with stage_release_members(str(root), members, scratch_parent=str(tmp_path),
                                   read_only_traversal=True) as staged:
            staged.chmod(0o700)
    assert not staged.exists()


def test_inventory_above_old_synthetic_limit(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    digest = hashlib.sha256(b"x").hexdigest()
    members = tuple((f"module_{i}.py", 1, digest, False) for i in range(129))
    for name, *_ in members:
        (root / name).write_bytes(b"x")
    with stage_release_members(str(root), members, scratch_parent=str(tmp_path)) as staged:
        assert len(list(staged.iterdir())) == 129


def test_inventory_count_limit_before_io(tmp_path):
    with pytest.raises(ConversionReviewValidationError, match="bounded"):
        with stage_release_members("/unused", (("x", 1, "0" * 64, False),) * 4097,
                                   scratch_parent=str(tmp_path)):
            pytest.fail("oversized inventory staged")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["shared", "symlink", "relative"])
@pytest.mark.parametrize("traversal", [False, True])
def test_unsafe_scratch_rejected(tmp_path, kind, traversal):
    parent = tmp_path / "scratch"
    parent.mkdir(mode=0o700)
    chosen = str(parent)
    if kind == "shared":
        parent.chmod(0o750)
    elif kind == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(parent, target_is_directory=True)
        chosen = str(alias)
    else:
        chosen = "relative"
    with pytest.raises(ConversionReviewValidationError):
        with stage_release_members("/unused", (("x", 1, "0" * 64, False),),
                                   scratch_parent=chosen, read_only_traversal=traversal):
            pytest.fail("unsafe scratch accepted")
    assert not list(parent.iterdir())


def test_partial_directory_finalization_failure_cleans(tmp_path, monkeypatch):
    root = tmp_path / "release"
    (root / "package" / "nested").mkdir(parents=True)
    (root / "package" / "nested" / "a.py").write_bytes(b"pass")
    original = os.chmod
    failed = False
    def fail_once(path, mode, *args, **kwargs):
        nonlocal failed
        if str(path).endswith("/package") and mode == 0o555 and not failed:
            failed = True
            raise OSError("synthetic finalization failure")
        return original(path, mode, *args, **kwargs)
    monkeypatch.setattr(materialization.os, "chmod", fail_once)
    members = (("package/nested/a.py", 4, hashlib.sha256(b"pass").hexdigest(), False),)
    with pytest.raises(OSError, match="finalization failure"):
        with stage_release_members(str(root), members, scratch_parent=str(tmp_path),
                                   read_only_traversal=True):
            pytest.fail("failed chmod yielded a tree")
    assert failed
    assert sorted(path.name for path in tmp_path.iterdir()) == ["release"]


def test_link_copies_are_independent_and_cleaned(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    (root / "file").write_bytes(b"x")
    (root / "alias").symlink_to("file")
    digest = hashlib.sha256(b"x").hexdigest()
    with stage_release_members(str(root), (("file", 1, digest, False),
                              ("alias", 1, digest, True)), scratch_parent=str(tmp_path)) as staged:
        first, second = staged / "file", staged / "alias"
        assert first.read_bytes() == second.read_bytes() == b"x"
        assert not second.is_symlink()
        assert first.stat().st_nlink == second.stat().st_nlink == 1
        assert first.stat().st_ino != second.stat().st_ino
        assert first.stat().st_mode & 0o777 == 0o444
        assert second.stat().st_mode & 0o777 == 0o555
        assert not os.path.samefile(first, root / "file")
    assert not staged.exists()


def test_failure_cleans_partial_copy(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    (root / "file").write_bytes(b"x")
    with pytest.raises(ConversionReviewValidationError):
        with stage_release_members(str(root), (("file", 1, "0" * 64, False),),
                                   scratch_parent=str(tmp_path)):
            pytest.fail("bad digest exposed staging path")
    assert list(tmp_path.iterdir()) == [root]


@pytest.mark.parametrize("operation", ["fsync", "fchmod"])
def test_write_failure_cleans_tree(tmp_path, monkeypatch, operation):
    root = tmp_path / "release"
    root.mkdir()
    (root / "file").write_bytes(b"x")

    def fail(*args, **kwargs):
        raise OSError("synthetic write failure")

    monkeypatch.setattr(materialization.os, operation, fail)
    with pytest.raises(OSError, match="synthetic write failure"):
        with stage_release_members(str(root), (("file", 1, hashlib.sha256(b"x").hexdigest(), False),),
                                   scratch_parent=str(tmp_path)):
            pytest.fail("failed write exposed tree")
    assert list(tmp_path.iterdir()) == [root]


def test_nested_directories_and_caller_failure(tmp_path):
    root = tmp_path / "release"
    (root / "a/b").mkdir(parents=True)
    (root / "a/b/file").write_bytes(b"x")
    members = (("a/b/file", 1, hashlib.sha256(b"x").hexdigest(), False),)
    with pytest.raises(RuntimeError, match="caller failed"):
        with stage_release_members(str(root), members, scratch_parent=str(tmp_path)) as staged:
            assert (staged / "a").stat().st_mode & 0o777 == 0o700
            assert (staged / "a/b").stat().st_mode & 0o777 == 0o700
            raise RuntimeError("caller failed")
    assert list(tmp_path.iterdir()) == [root]


@pytest.mark.parametrize("mutation", ["extra_file", "extra_dir", "mode", "hardlink", "symlink"])
def test_layout_mutations_reject(tmp_path, mutation):
    root = tmp_path / "release"
    root.mkdir()
    (root / "file").write_bytes(b"x")
    members = (("file", 1, hashlib.sha256(b"x").hexdigest(), False),)
    with pytest.raises(ConversionReviewValidationError), \
            stage_release_members(str(root), members, scratch_parent=str(tmp_path)) as staged:
        if mutation == "extra_file":
            (staged / "extra").write_bytes(b"x")
        elif mutation == "extra_dir":
            (staged / "extra").mkdir(mode=0o700)
        elif mutation == "mode":
            (staged / "file").chmod(0o644)
        elif mutation == "hardlink":
            os.link(staged / "file", staged / "extra")
        else:
            (staged / "extra").symlink_to(root, target_is_directory=True)
        with pytest.raises(ConversionReviewValidationError):
            _verify_staged_tree(staged, members)
        # Restored contents still leave identity drift for independent postflight.
        if mutation in {"extra_file", "hardlink", "symlink"}:
            (staged / "extra").unlink()
        elif mutation == "extra_dir":
            (staged / "extra").rmdir()
        else:
            (staged / "file").chmod(0o444)


@pytest.mark.parametrize("mutation", ["bytes", "mode", "extra", "replace"])
def test_context_postflight_rejects_drift_and_cleans(tmp_path, mutation):
    root = tmp_path / "release"
    root.mkdir()
    (root / "file").write_bytes(b"x")
    members = (("file", 1, hashlib.sha256(b"x").hexdigest(), False),)
    with pytest.raises(ConversionReviewValidationError):
        with stage_release_members(str(root), members, scratch_parent=str(tmp_path)) as staged:
            if mutation == "extra":
                (staged / "unexpected").write_bytes(b"x")
            elif mutation == "replace":
                replacement = staged / "replacement"
                replacement.write_bytes(b"x")
                replacement.chmod(0o444)
                replacement.replace(staged / "file")
            else:
                (staged / "file").chmod(0o644)
                if mutation == "bytes":
                    (staged / "file").write_bytes(b"y")
                    (staged / "file").chmod(0o444)
    assert not staged.exists()
    assert list(tmp_path.iterdir()) == [root]


@pytest.mark.parametrize("names", [("file", "file"), ("file", "file/child"), ("../escape",)])
def test_bad_inventory_rejected_without_staging(tmp_path, names):
    with pytest.raises(ConversionReviewValidationError):
        with stage_release_members("/unused", tuple((n, 1, "0" * 64, False) for n in names),
                                   scratch_parent=str(tmp_path)):
            pytest.fail("bad inventory exposed staging path")
    assert not list(tmp_path.iterdir())

"""Candidate layout tests use synthetic bytes/metadata, not a live runner."""

from dataclasses import FrozenInstanceError
import errno
import json
import os
import stat
import sys
from types import SimpleNamespace

import pytest

import swan_fleet_policy as policy
import swan_fleet_runtime as runtime
from test_swan_fleet_archive_binding import bound, scripts  # noqa: F401
from test_swan_fleet_policy import change_file, digest, raw_policy, tree  # noqa: F401


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux descriptor/ACL layout")


@pytest.fixture
def candidate(bound, monkeypatch):
    scripts(bound)
    bound.doc["schema"] = runtime.SCHEMA
    bound.root.chmod(0o1770)
    (bound.root / "_diag").mkdir(mode=0o770)
    (bound.root / "_diag").chmod(0o770)
    for name in (".runner", ".credentials"):
        (bound.root / name).write_bytes(b"synthetic private configuration\n")
        (bound.root / name).chmod(0o600)

    def metadata(fd):
        info = bound.root_metadata(fd)
        values = vars(info).copy()
        path = os.readlink(f"/proc/self/fd/{fd}")
        if path == str(bound.root) or path.startswith(str(bound.root) + "/"):
            values["st_gid"] = bound.role["gid"]
            if path.rsplit("/", 1)[-1] in runtime.MUTABLE_FILES:
                values["st_uid"] = bound.role["uid"]
        return SimpleNamespace(**values)

    bound.live_metadata = metadata
    monkeypatch.setattr(policy, "_stat_fd", metadata)
    return bound


def inspect(candidate):
    raw = raw_policy(candidate.doc)
    candidate.path.write_bytes(raw)
    return runtime.inspect_runtime_layout(candidate.path, expected_sha256=digest(raw),
                                          archive_path=candidate.root.parent / "archive.tar.gz")


def fault_metadata(candidate, monkeypatch, path, **changes):
    def metadata(fd):
        values = vars(candidate.live_metadata(fd)).copy()
        if os.readlink(f"/proc/self/fd/{fd}") == str(path):
            values.update(changes)
        return SimpleNamespace(**values)
    monkeypatch.setattr(policy, "_stat_fd", metadata)


def test_candidate_returns_only_frozen_layout_observation(candidate):
    result = inspect(candidate)
    assert result.authority == "runtime_layout_observation_not_readiness"
    assert result.archive_sha256 == candidate.inventory.sha256
    role = result.roles[0]
    assert role.mutable_files == (".credentials", ".runner")
    assert role.immutable_members == len(candidate.role["entries"])
    assert role.immutable_bytes == sum(item.get("size", 0) for item in candidate.role["entries"])
    assert not hasattr(result, "ready") and not hasattr(result, "launch")
    with pytest.raises(FrozenInstanceError):
        result.authority = "ready"


def test_credentials_and_diagnostic_contents_are_never_read(candidate, monkeypatch):
    original = os.read
    def read(fd, count):
        path = os.readlink(f"/proc/self/fd/{fd}")
        assert not any(path == str(candidate.root / name) for name in runtime.MUTABLE_FILES)
        assert not path.startswith(str(candidate.root / "_diag") + "/")
        return original(fd, count)
    monkeypatch.setattr(os, "read", read)
    (candidate.root / "_diag" / "secret.log").write_bytes(b"not inspection input")
    inspect(candidate)


@pytest.mark.parametrize("schema", [policy.SCHEMA, "unknown", None, True])
def test_distinct_runtime_schema_required(candidate, schema):
    candidate.doc["schema"] = schema
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


def test_offline_api_still_rejects_runtime_schema_and_sticky_root(candidate):
    raw = raw_policy(candidate.doc)
    candidate.path.write_bytes(raw)
    with pytest.raises(policy.PolicyUnavailable):
        policy.diagnose_policy(candidate.path, expected_sha256=digest(raw))
    candidate.doc["schema"] = policy.SCHEMA
    raw = raw_policy(candidate.doc)
    candidate.path.write_bytes(raw)
    with pytest.raises(policy.PolicyUnavailable):
        policy.diagnose_policy(candidate.path, expected_sha256=digest(raw))


@pytest.mark.parametrize("mode", [0o770, 0o2770, 0o3770, 0o750, 0o1777])
def test_exact_sticky_anchor_required(candidate, mode):
    candidate.root.chmod(mode)
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


@pytest.mark.parametrize("field,value", [("st_uid", 1003), ("st_gid", 0)])
def test_anchor_owner_and_primary_group_are_bound(candidate, monkeypatch, field, value):
    fault_metadata(candidate, monkeypatch, candidate.root, **{field: value})
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


@pytest.mark.parametrize("name", [".runner", ".credentials", "_diag", "runsvc.sh"])
def test_required_names_cannot_be_missing(candidate, name):
    target = candidate.root / name
    target.rmdir() if target.is_dir() else target.unlink()
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


@pytest.mark.parametrize("name", ["node_modules", "_work", "extra.dll", ".env.new", "unknown"])
def test_extra_top_level_names_deny(candidate, name):
    (candidate.root / name).mkdir()
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


@pytest.mark.parametrize("name", sorted(runtime.MUTABLE_FILES))
def test_optional_fixed_mutable_names_are_explicit(candidate, name):
    (candidate.root / name).write_bytes(b"opaque synthetic data")
    (candidate.root / name).chmod(0o600)
    assert name in inspect(candidate).roles[0].mutable_files


@pytest.mark.parametrize("name", sorted(runtime.MUTABLE_FILES) + ["_diag"])
def test_mutable_members_cannot_enter_immutable_inventory(candidate, name):
    candidate.role["entries"].append({"path": name, "kind": "file", "mode": "0600",
                                      "size": 0, "sha256": digest(b"")})
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


@pytest.mark.parametrize("mode", [0o640, 0o644, 0o700, 0o400, 0o1600])
def test_mutable_files_require_exact_private_mode(candidate, mode):
    (candidate.root / ".credentials").chmod(mode)
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


@pytest.mark.parametrize("fault", ["owner", "group", "symlink", "hardlink", "fifo", "oversized"])
def test_mutable_metadata_refusals(candidate, monkeypatch, fault):
    path = candidate.root / ".credentials"
    if fault in {"owner", "group"}:
        fault_metadata(candidate, monkeypatch, path, **{"st_uid" if fault == "owner" else "st_gid": 0})
    elif fault == "hardlink":
        os.link(path, candidate.root.parent / "alias")
    elif fault == "oversized":
        path.write_bytes(b"x" * 65537)
    else:
        path.unlink()
        if fault == "symlink":
            path.symlink_to(candidate.root / ".runner")
        else:
            os.mkfifo(path, 0o600)
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


@pytest.mark.parametrize("changes", [{"st_uid": 1003}, {"st_gid": 0}, {"st_mode": stat.S_IFDIR | 0o777}])
def test_diag_name_requires_root_protection(candidate, monkeypatch, changes):
    fault_metadata(candidate, monkeypatch, candidate.root / "_diag", **changes)
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


@pytest.mark.parametrize("name", [".credentials", "_diag", ""])
@pytest.mark.parametrize("acl", [b"opaque ACL", "unavailable"])
def test_mutable_and_anchor_acl_fail_closed(candidate, monkeypatch, name, acl):
    original = policy._getxattr
    def get(fd, key):
        if os.readlink(f"/proc/self/fd/{fd}") == str(candidate.root / name):
            if acl == "unavailable":
                raise OSError(errno.ENOTSUP, "no ACL view")
            return acl
        return original(fd, key)
    monkeypatch.setattr(policy, "_getxattr", get)
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


def test_root_read_is_not_role_readability(candidate, monkeypatch):
    fault_metadata(candidate, monkeypatch, candidate.root / "bin", st_gid=0)
    with pytest.raises(policy.PolicyUnavailable, match="access"):
        inspect(candidate)


def test_matching_policy_hash_cannot_authorize_modified_archive(candidate):
    change_file(candidate, "bin/Runner.Worker.dll", b"wrong pinned code")
    with pytest.raises(policy.PolicyUnavailable, match="archive"):
        inspect(candidate)


def test_protected_environment_cannot_inject_loader_settings(candidate):
    change_file(candidate, ".env", b"LD_PRELOAD=/tmp/untrusted.so\n")
    with pytest.raises(policy.PolicyUnavailable, match="environment"):
        inspect(candidate)


@pytest.mark.parametrize("target", ["bin/Runner.Worker.dll", ".credentials"])
def test_changes_during_immutable_hashing_deny(candidate, monkeypatch, target):
    original = policy._hash_file
    changed = False
    def hashing(fd, item, paths):
        nonlocal changed
        original(fd, item, paths)
        if not changed and item.path == "bin/Runner.Worker.dll":
            changed = True
            (candidate.root / target).write_bytes(b"changed during census")
    monkeypatch.setattr(policy, "_hash_file", hashing)
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


def test_diag_log_creation_does_not_claim_content_inventory(candidate, monkeypatch):
    original = policy._hash_file
    def hashing(fd, item, paths):
        original(fd, item, paths)
        (candidate.root / "_diag" / "live.log").write_bytes(b"synthetic log growth")
    monkeypatch.setattr(policy, "_hash_file", hashing)
    inspect(candidate)


def test_diag_timestamps_may_change_during_acl_read(candidate, monkeypatch):
    original = policy._getxattr
    def get(fd, key):
        if os.readlink(f"/proc/self/fd/{fd}") == str(candidate.root / "_diag"):
            path = candidate.root / "_diag" / "during-acl.log"
            if not path.exists():
                path.write_bytes(b"ordinary synthetic log creation")
        return original(fd, key)
    monkeypatch.setattr(policy, "_getxattr", get)
    inspect(candidate)


@pytest.mark.parametrize("fault", ["pin", "duplicate", "float", "constant", "unknown", "oversized"])
def test_bad_policy_fails_before_archive_read(candidate, monkeypatch, fault):
    import swan_runner_archive
    raw = raw_policy(candidate.doc)
    if fault == "duplicate":
        raw = raw.replace(b'"schema":', b'"schema":"duplicated","schema":', 1)
    elif fault == "float":
        raw = raw.replace(b'"uid":1003', b'"uid":1003.0')
    elif fault == "constant":
        raw = raw.replace(b'"uid":1003', b'"uid":NaN')
    elif fault == "unknown":
        raw = raw.replace(b'"schema":', b'"unknown":false,"schema":', 1)
    elif fault == "oversized":
        monkeypatch.setattr(policy, "MAX_POLICY_BYTES", len(raw) - 1)
    candidate.path.write_bytes(raw)
    def forbidden(_path):
        raise AssertionError("rejected policy must not touch archive")
    monkeypatch.setattr(swan_runner_archive, "read_approved_archive", forbidden)
    with pytest.raises(policy.PolicyUnavailable):
        runtime.inspect_runtime_layout(candidate.path, expected_sha256="0" * 64 if fault == "pin" else digest(raw),
                                       archive_path=candidate.root.parent / "archive.tar.gz")


@pytest.mark.parametrize("field,value", [("uid", True), ("gid", 0), ("uid", -1), ("gid", "1003")])
def test_role_ids_are_typed_and_nonroot(candidate, field, value):
    candidate.role[field] = value
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


def test_other_platform_is_denied_before_filesystem_read(monkeypatch):
    monkeypatch.setattr(runtime.sys, "platform", "darwin")
    with pytest.raises(policy.PolicyUnavailable, match="Linux"):
        runtime.inspect_runtime_layout(None, expected_sha256="0" * 64, archive_path=None)


def test_protected_file_owner_cannot_be_the_role(candidate, monkeypatch):
    fault_metadata(candidate, monkeypatch, candidate.root / ".env", st_uid=1003)
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


def test_mutable_replacement_during_hashing_denies(candidate, monkeypatch):
    original = policy._hash_file
    replaced = False
    def hashing(fd, item, paths):
        nonlocal replaced
        original(fd, item, paths)
        if not replaced:
            replaced = True
            replacement = candidate.root.parent / "replacement"
            replacement.write_bytes(b"opaque refreshed configuration")
            replacement.chmod(0o600)
            os.replace(replacement, candidate.root / ".credentials")
    monkeypatch.setattr(policy, "_hash_file", hashing)
    with pytest.raises(policy.PolicyUnavailable):
        inspect(candidate)


def test_broken_mutable_metadata_does_not_expose_private_contents(candidate):
    secret = b"synthetic-secret-must-not-appear-in-exception"
    (candidate.root / ".credentials").write_bytes(secret)
    (candidate.root / ".credentials").chmod(0o644)
    with pytest.raises(policy.PolicyUnavailable) as error:
        inspect(candidate)
    assert secret.decode() not in str(error.value)

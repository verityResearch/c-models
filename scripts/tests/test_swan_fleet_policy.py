"""Offline inventory diagnostics; metadata injection is not a root deployment."""

from dataclasses import FrozenInstanceError
import errno
import hashlib
import json
import os
from pathlib import Path
import posixpath
import stat
import shutil
import subprocess
import sys
import traceback
from types import SimpleNamespace
from typing import Any, cast

import pytest

import swan_fleet_policy as policy
from swan_fleet_policy import PolicyUnavailable, diagnose_policy


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux descriptor/ACL diagnostic")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw_policy(document):
    return json.dumps(document, separators=(",", ":")).encode()


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "runner"
    root.mkdir(mode=0o750)
    for name in sorted(policy.REQUIRED_FILES):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
        data = b"trusted offline fixture\n"
        if name == ".env":
            data = b"LANG=C.UTF-8\nDOTNET_EnableDiagnostics=0\n"
        elif name == ".path":
            data = b"/usr/bin\n"
        path.write_bytes(data)
        path.chmod(0o750 if name in policy.REQUIRED_EXECUTABLES else 0o640)
    for path in root.rglob("*"):
        if path.is_dir():
            path.chmod(0o750)
    entries = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        mode = f"{stat.S_IMODE(path.stat().st_mode):04o}"
        if path.is_dir():
            entries.append({"path": relative, "kind": "directory", "mode": mode})
        else:
            data = path.read_bytes()
            entries.append({"path": relative, "kind": "file", "mode": mode,
                            "size": len(data), "sha256": digest(data)})
    role = {"name": "oracle-a", "uid": 1003, "gid": 1003, "unit": "runner-a.service",
            "cgroup": "/runner.slice/a.service", "install_root": str(root), "entries": entries}
    document = {"schema": "c-models.swan-fleet-policy.v1", "roles": [role]}
    location = tmp_path / "policy.json"
    location.write_bytes(raw_policy(document))
    location.chmod(0o600)
    original = policy._stat_fd
    # Shared pytest bookkeeping outside this fixture is not protected payload.
    # Freeze only incidental size/link/time fields; identity, mode and ACLs
    # remain live. The owned tmp_path and everything inside it stay native.
    shared_ancestors = {str(path): path.stat() for path in tmp_path.parents
                        if str(path) != "/"}

    def root_metadata(fd):
        actual = original(fd)
        values = {name: getattr(actual, name) for name in
                  ("st_dev", "st_ino", "st_mode", "st_uid", "st_gid", "st_nlink", "st_size",
                   "st_mtime_ns", "st_ctime_ns")}
        values["st_uid"] = 0
        path = os.readlink(f"/proc/self/fd/{fd}")
        if path == "/tmp":
            values["st_mode"] = stat.S_IFDIR | 0o755
        if path in shared_ancestors:
            for field in ('st_size', 'st_nlink', 'st_mtime_ns', 'st_ctime_ns'):
                values[field] = getattr(shared_ancestors[path], field)
        return SimpleNamespace(**values)

    monkeypatch.setattr(policy, "_stat_fd", root_metadata)
    return SimpleNamespace(root=root, path=location, doc=document, role=role,
                           original_stat=original, root_metadata=root_metadata)


def inspect(tree):
    data = raw_policy(tree.doc)
    tree.path.write_bytes(data)
    return diagnose_policy(tree.path, expected_sha256=digest(data))


@pytest.mark.parametrize('replace_inode', [False, True])
def test_shared_tmp_metadata_isolated_but_inode_remains_real(tree, monkeypatch, replace_inode):
    original_fstat = os.fstat
    fd = os.open('/tmp', os.O_RDONLY | os.O_DIRECTORY)
    fields = ('st_size', 'st_nlink', 'st_mtime_ns', 'st_ctime_ns')
    try:
        before = tree.root_metadata(fd)
        def ambient_change(handle):
            actual = original_fstat(handle)
            names = ('st_dev', 'st_ino', 'st_mode', 'st_uid', 'st_gid', 'st_nlink',
                     'st_size', 'st_mtime_ns', 'st_ctime_ns')
            values = {name: getattr(actual, name) for name in names}
            if handle == fd:
                for name in fields:
                    values[name] += 1
                if replace_inode:
                    values['st_ino'] += 1
            return SimpleNamespace(**values)
        monkeypatch.setattr(os, 'fstat', ambient_change)
        after = tree.root_metadata(fd)
        assert all(getattr(before, name) == getattr(after, name) for name in fields)
        assert (before.st_ino != after.st_ino) is replace_inode
    finally:
        os.close(fd)


def test_other_fixture_sibling_churn_preserves_owned_policy(tree, tmp_path_factory):
    parent = tree.root.parent.parent
    before = parent.stat()
    with policy._anchored(str(tree.path), "file"):
        sibling = tmp_path_factory.mktemp("unrelated-protected-fixture")
        assert sibling.parent == parent and sibling != tree.root.parent
        after = parent.stat()
        assert (before.st_dev, before.st_ino) == (after.st_dev, after.st_ino)
        assert before.st_ctime_ns != after.st_ctime_ns


def test_owned_fixture_ancestor_churn_remains_a_policy_failure(tree):
    with pytest.raises(PolicyUnavailable, match="protected path changed"):
        with policy._anchored(str(tree.path), "file"):
            (tree.root.parent / "owned-extra-directory").mkdir()


@pytest.mark.parametrize("field", ["st_dev", "st_ino", "st_gid", "st_mode"])
def test_shared_pytest_ancestor_identity_and_permission_changes_stay_live(tree, monkeypatch, field):
    target = tree.root.parent.parent
    original = os.fstat
    changed = False
    def metadata(fd):
        actual = original(fd)
        values = {key:getattr(actual, key) for key in
            ("st_dev", "st_ino", "st_mode", "st_uid", "st_gid", "st_nlink", "st_size",
             "st_mtime_ns", "st_ctime_ns")}
        if changed and os.readlink(f"/proc/self/fd/{fd}") == str(target):
            values[field] = (stat.S_IFDIR | 0o777) if field == "st_mode" else values[field] + 1
        return SimpleNamespace(**values)
    monkeypatch.setattr(os, "fstat", metadata)
    with pytest.raises(PolicyUnavailable):
        with policy._anchored(str(tree.path), "file"):
            changed = True


def entry(tree, name):
    return next(value for value in tree.role["entries"] if value["path"] == name)


def change_file(tree, name, data):
    (tree.root / name).write_bytes(data)
    target = entry(tree, name)
    target.update(size=len(data), sha256=digest(data))


def test_complete_inventory_is_only_an_immutable_observation(tree):
    result = inspect(tree)
    assert result.authority == "observations_not_readiness"
    assert result.policy_sha256 == digest(tree.path.read_bytes())
    assert result.roles[0].name == "oracle-a"
    assert result.roles[0].members == len(tree.role["entries"])
    assert not hasattr(result, "ready")
    assert not hasattr(result.roles[0], "identity")
    with pytest.raises(FrozenInstanceError):
        cast(Any, result).authority = "ready"


def test_raw_external_policy_pin_is_required_and_checked(tree):
    with pytest.raises(PolicyUnavailable, match="pin"):
        diagnose_policy(tree.path, expected_sha256="0" * 64)
    with pytest.raises(TypeError):
        cast(Any, diagnose_policy)(tree.path)


@pytest.mark.parametrize("payload", [
    b'{"schema":"x","schema":"y","roles":[]}',
    b'{"schema":"c-models.swan-fleet-policy.v1","roles":[],"trusted":true}',
    b'{"schema":"c-models.swan-fleet-policy.v1","roles":[],"owner_uid":0}',
    b'{"schema":"c-models.swan-fleet-policy.v1","roles":[],"sha256":"self"}',
    b'[]', b'{"roles":NaN}', b'{"roles":1.1}', b'{',
])
def test_malformed_duplicate_unknown_and_self_certifying_policy_rejects(tree, payload):
    tree.path.write_bytes(payload)
    with pytest.raises(PolicyUnavailable):
        diagnose_policy(tree.path, expected_sha256=digest(payload))


@pytest.mark.parametrize("field,value", [("uid", True), ("gid", False), ("uid", 0),
                                       ("gid", -1), ("unit", "--all.service"),
                                       ("cgroup", "/x/../y"), ("name", "../escape")])
def test_invalid_role_bindings_reject(tree, field, value):
    tree.role[field] = value
    with pytest.raises(PolicyUnavailable):
        inspect(tree)


@pytest.mark.parametrize("field", ["name", "uid", "gid", "unit", "cgroup", "install_root"])
def test_duplicate_role_bindings_reject(tree, field):
    other = json.loads(json.dumps(tree.role))
    other.update(name="oracle-b", uid=1004, gid=1004, unit="runner-b.service",
                 cgroup="/runner.slice/b.service", install_root=str(tree.root.parent / "other"))
    other[field] = tree.role[field]
    tree.doc["roles"].append(other)
    with pytest.raises(PolicyUnavailable, match="unique|overlap"):
        inspect(tree)


def test_nested_roots_and_policy_within_payload_cannot_self_certify(tree):
    tree.role["install_root"] = str(tree.path.parent)
    with pytest.raises(PolicyUnavailable, match="outside"):
        inspect(tree)


@pytest.mark.parametrize("fault", ["missing", "extra", "hidden_extra", "digest", "size",
                                   "directory_missing", "duplicate", "unknown", "boolean_size"])
def test_manifest_membership_and_bytes_fail_closed(tree, fault):
    member = entry(tree, "bin/Runner.Worker.dll")
    if fault == "missing":
        (tree.root / member["path"]).unlink()
    elif fault in {"extra", "hidden_extra"}:
        (tree.root / (".hidden" if fault == "hidden_extra" else "extra")).write_text("extra")
    elif fault == "digest":
        (tree.root / member["path"]).write_bytes(b"replacement")
    elif fault == "size":
        member["size"] += 1
    elif fault == "directory_missing":
        tree.role["entries"] = [value for value in tree.role["entries"] if value["path"] != "bin"]
    elif fault == "duplicate":
        tree.role["entries"].append(dict(member))
    elif fault == "unknown":
        member["trusted"] = True
    else:
        member["size"] = True
    with pytest.raises(PolicyUnavailable):
        inspect(tree)


@pytest.mark.parametrize("target", ["root", "ancestor", "file", "directory", "policy"])
@pytest.mark.parametrize("fault", ["nonroot", "writable", "sticky", "setid"])
def test_untrusted_ownership_modes_and_ancestors_reject(tree, monkeypatch, target, fault):
    chosen = {"root": tree.root, "ancestor": tree.root.parent,
              "file": tree.root / "bin/Runner.Worker.dll", "directory": tree.root / "bin",
              "policy": tree.path}[target]

    def untrusted(fd):
        actual = tree.root_metadata(fd)
        if os.readlink(f"/proc/self/fd/{fd}") == str(chosen):
            if fault == "nonroot":
                actual.st_uid = 1000
            else:
                actual.st_mode |= {"writable": 0o020, "sticky": 0o1000, "setid": 0o4000}[fault]
        return actual

    monkeypatch.setattr(policy, "_stat_fd", untrusted)
    with pytest.raises(PolicyUnavailable):
        inspect(tree)


@pytest.mark.parametrize("fault", ["symlink", "hardlink", "fifo"])
def test_payload_aliases_and_special_files_reject(tree, fault):
    path = tree.root / "bin/Runner.Worker.dll"
    if fault == "hardlink":
        os.link(path, tree.root.parent / "alias")
    else:
        path.unlink()
        if fault == "symlink":
            path.symlink_to("Runner.Listener.dll")
        else:
            os.mkfifo(path)
    with pytest.raises(PolicyUnavailable):
        inspect(tree)


@pytest.mark.parametrize("fault", ["access", "default", "unreadable", "unsupported"])
def test_acl_presence_or_unknown_visibility_rejects(tree, monkeypatch, fault):
    original = policy._getxattr

    def acl(fd, name):
        if os.readlink(f"/proc/self/fd/{fd}") == str(tree.root):
            if fault == "access" and name.endswith("access"):
                return b"acl"
            if fault == "default" and name.endswith("default"):
                return b"acl"
            if fault in {"unreadable", "unsupported"}:
                raise OSError(errno.EACCES if fault == "unreadable" else errno.ENOTSUP, fault)
        return original(fd, name)

    monkeypatch.setattr(policy, "_getxattr", acl)
    with pytest.raises(PolicyUnavailable, match="ACL"):
        inspect(tree)


@pytest.mark.parametrize("data", [b"LD_PRELOAD=/tmp/inject.so\n", b"NODE_OPTIONS=--inspect\n",
                                  b"DOTNET_STARTUP_HOOKS=/tmp/hook.dll\n",
                                  b"DOTNET_EnableDiagnostics=1\n", b"LANG=C\nLANG=C\n",
                                  b"LANG=$(id)\n", b"# comment\n", b"LANG=C\x00\n"])
def test_unsafe_env_is_rejected_even_when_manifest_pins_it(tree, data):
    change_file(tree, ".env", data)
    with pytest.raises(PolicyUnavailable, match="environment"):
        inspect(tree)


@pytest.mark.parametrize("data", [b"/bin\n", b"/usr/bin:\n", b".:/usr/bin\n",
                                  b"/usr/bin:/usr/bin\n", b"/usr/bin\n/injected\n"])
def test_unsafe_path_is_rejected_even_when_manifest_pins_it(tree, data):
    change_file(tree, ".path", data)
    with pytest.raises(PolicyUnavailable):
        inspect(tree)


def test_mandatory_executable_cannot_be_declared_nonexecutable(tree):
    entry(tree, "bin/Runner.Worker")["mode"] = "0644"
    (tree.root / "bin/Runner.Worker").chmod(0o644)
    with pytest.raises(PolicyUnavailable, match="executable"):
        inspect(tree)


def test_nonlinux_rejects_before_opening_policy(tree, monkeypatch):
    monkeypatch.setattr(policy.sys, "platform", "darwin")
    with pytest.raises(PolicyUnavailable, match="Linux"):
        diagnose_policy(Path("/does-not-exist"), expected_sha256="a" * 64)


def add_shipped_link(tree, version="node20", executable="npm"):
    relative = f"externals/{version}/bin/{executable}"
    targets = {"npm": "../lib/node_modules/npm/bin/npm-cli.js",
               "npx": "../lib/node_modules/npm/bin/npx-cli.js",
               "corepack": "../lib/node_modules/corepack/dist/corepack.js"}
    target = targets[executable]
    actual_target = tree.root / posixpath.normpath(f"externals/{version}/bin/{target}")
    actual_target.parent.mkdir(parents=True, exist_ok=True)
    actual_target.write_bytes(b"trusted fixture JS\n")
    actual_target.chmod(0o744)
    path = tree.root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)
    known = {item["path"] for item in tree.role["entries"]}
    for created in sorted(tree.root.rglob("*")):
        name = created.relative_to(tree.root).as_posix()
        if created.is_dir():
            created.chmod(0o750)
        if name in known:
            continue
        if created.is_symlink():
            value = {"path": name, "kind": "symlink", "mode": "0777", "target": os.readlink(created)}
        elif created.is_dir():
            value = {"path": name, "kind": "directory", "mode": "0750"}
        else:
            data = created.read_bytes()
            value = {"path": name, "kind": "file", "mode": "0744", "size": len(data), "sha256": digest(data)}
        tree.role["entries"].append(value)
    return path, actual_target


@pytest.mark.parametrize("version", ["node20", "node24"])
@pytest.mark.parametrize("executable", ["npm", "npx", "corepack"])
def test_exact_shipped_leaf_link_and_0744_regular_target_are_supported(tree, version, executable):
    add_shipped_link(tree, version, executable)
    assert inspect(tree).authority == "observations_not_readiness"


@pytest.mark.parametrize("fault", ["other_name", "other_target", "target_link", "missing_target",
                                   "writable_parent", "mode", "target_changed"])
def test_shipped_leaf_exception_does_not_allow_arbitrary_links(tree, fault):
    path, target = add_shipped_link(tree)
    link = entry(tree, "externals/node20/bin/npm")
    if fault == "other_name":
        renamed = path.with_name("other")
        path.rename(renamed)
        link["path"] = renamed.relative_to(tree.root).as_posix()
    elif fault in {"other_target", "target_changed"}:
        path.unlink()
        path.symlink_to("../../../outside")
        if fault == "other_target":
            link["target"] = "../../../outside"
    elif fault == "target_link":
        target.unlink()
        target.symlink_to("other.js")
    elif fault == "missing_target":
        tree.role["entries"] = [item for item in tree.role["entries"] if item["path"] != target.relative_to(tree.root).as_posix()]
    elif fault == "writable_parent":
        path.parent.chmod(0o770)
    else:
        link["mode"] = "0755"
    with pytest.raises(PolicyUnavailable):
        inspect(tree)


@pytest.mark.parametrize("fault", ["writable", "replaced"])
def test_path_directory_remains_bound_until_all_payload_hashes_finish(tree, monkeypatch, tmp_path_factory, fault):
    directory = tmp_path_factory.mktemp("external-path") / "trusted-path"
    directory.mkdir(mode=0o750)
    change_file(tree, ".path", (str(directory) + "\n").encode())
    original = policy._hash_file
    changed = False

    def mutate(fd, item, *args):
        nonlocal changed
        original(fd, item, *args)
        if item.path == "bin/Runner.Worker.dll" and not changed:
            changed = True
            if fault == "writable":
                directory.chmod(0o770)
            else:
                directory.rename(directory.with_name("old-path"))
                directory.mkdir(mode=0o750)

    monkeypatch.setattr(policy, "_hash_file", mutate)
    with pytest.raises(PolicyUnavailable):
        inspect(tree)
    assert changed


@pytest.mark.parametrize("target", ["root", "member"])
def test_disjoint_role_names_cannot_alias_filesystem_identities(tree, monkeypatch, target):
    other_root = tree.root.parent / "other"
    shutil.copytree(tree.root, other_root)
    other = json.loads(json.dumps(tree.role))
    other.update(name="oracle-b", uid=1004, gid=1004, unit="runner-b.service",
                 cgroup="/runner.slice/b.service", install_root=str(other_root))
    tree.doc["roles"].append(other)
    relative = "" if target == "root" else "bin/Runner.Worker.dll"
    original_info = (tree.root / relative).stat()

    def alias(fd):
        info = tree.root_metadata(fd)
        if os.readlink(f"/proc/self/fd/{fd}") == str(other_root / relative):
            info.st_dev, info.st_ino = original_info.st_dev, original_info.st_ino
        return info

    monkeypatch.setattr(policy, "_stat_fd", alias)
    with pytest.raises(PolicyUnavailable, match="alias"):
        inspect(tree)


@pytest.mark.parametrize("constant", ["MAX_POLICY_BYTES", "MAX_ROLES", "MAX_ENTRIES",
                                      "MAX_FILE_BYTES", "MAX_TOTAL_BYTES", "MAX_ENV_BYTES"])
def test_declared_and_actual_size_budgets_reject(tree, monkeypatch, constant):
    monkeypatch.setattr(policy, constant, 0)
    with pytest.raises(PolicyUnavailable, match="bound|count"):
        inspect(tree)


def test_entry_depth_is_bounded_before_filesystem_traversal(tree):
    tree.role["entries"].append({"path": "x/" * policy.MAX_DEPTH + "file", "kind": "file",
                                 "mode": "0644", "size": 0, "sha256": digest(b"")})
    with pytest.raises(PolicyUnavailable, match="depth"):
        inspect(tree)


@pytest.mark.parametrize("fault", ["policy", "root", "directory", "earlier_file", "while_hashing"])
def test_same_bytes_replacements_and_mid_hash_changes_are_rejected(tree, monkeypatch, fault):
    original = policy._hash_file
    triggered = False

    def mutate(fd, item, paths):
        nonlocal triggered
        if item.path == "bin/Runner.Worker.dll" and not triggered and fault == "while_hashing":
            triggered = True
            (tree.root / item.path).write_bytes(b"different fixture bytes\n")
        original(fd, item, paths)
        if item.path != "bin/Runner.Worker.dll" or triggered:
            return
        triggered = True
        if fault in {"policy", "earlier_file"}:
            target = tree.path if fault == "policy" else tree.root / ".env"
            replacement = tree.root.parent / "replacement"
            replacement.write_bytes(target.read_bytes())
            replacement.chmod(stat.S_IMODE(target.stat().st_mode))
            replacement.replace(target)
        else:
            target = tree.root if fault == "root" else tree.root / "bin"
            old = target.with_name(target.name + "-old")
            target.rename(old)
            shutil.copytree(old, target)

    monkeypatch.setattr(policy, "_hash_file", mutate)
    with pytest.raises(PolicyUnavailable):
        inspect(tree)
    assert triggered


def test_policy_symlink_or_hardlink_is_not_an_external_trust_anchor(tree):
    data = tree.path.read_bytes()
    target = tree.path.with_name("actual-policy.json")
    tree.path.rename(target)
    tree.path.symlink_to(target.name)
    with pytest.raises(PolicyUnavailable):
        diagnose_policy(tree.path, expected_sha256=digest(data))
    tree.path.unlink()
    os.link(target, tree.path)
    with pytest.raises(PolicyUnavailable):
        diagnose_policy(tree.path, expected_sha256=digest(data))


def test_nested_installation_roots_are_rejected(tree):
    other = dict(tree.role)
    other.update(name="b", uid=1004, gid=1004, unit="b.service", cgroup="/b.service",
                 install_root=str(tree.root / "nested"))
    tree.doc["roles"].append(other)
    with pytest.raises(PolicyUnavailable, match="overlap"):
        inspect(tree)


def test_credentials_if_present_are_accounted_without_exposing_contents(tree):
    secret = b"fixture-secret-do-not-print"
    path = tree.root / ".credentials"
    path.write_bytes(secret)
    path.chmod(0o600)
    with pytest.raises(PolicyUnavailable) as caught:
        inspect(tree)
    assert secret.decode() not in "".join(traceback.format_exception(caught.value))
    tree.role["entries"].append({"path": ".credentials", "kind": "file", "mode": "0600",
                                 "size": len(secret), "sha256": digest(secret)})
    assert inspect(tree).roles[0].members == len(tree.role["entries"])


def test_unsafe_environment_error_never_displays_value(tree):
    marker = "fixture-sensitive-environment-value"
    change_file(tree, ".env", f"LD_PRELOAD={marker}\n".encode())
    with pytest.raises(PolicyUnavailable) as caught:
        inspect(tree)
    assert marker not in "".join(traceback.format_exception(caught.value))


def test_observation_constructor_cannot_claim_readiness():
    with pytest.raises(TypeError):
        cast(Any, policy.PolicyObservation)("a" * 64, (), authority="ready")


def test_unprivileged_real_metadata_is_not_promoted_by_policy_claim(tree, monkeypatch):
    monkeypatch.setattr(policy, "_stat_fd", tree.original_stat)
    with pytest.raises(PolicyUnavailable):
        inspect(tree)


def test_many_members_fit_low_fd_limit_without_per_member_handles(tree):
    """Only this fresh child lowers its limit; ownership is explicitly injected."""
    for index in range(1300):
        name = f"bin/fixture-{index:04d}"
        (tree.root / name).write_bytes(b"")
        (tree.root / name).chmod(0o600)
        tree.role["entries"].append({"path": name, "kind": "file", "mode": "0600",
                                     "size": 0, "sha256": digest(b"")})
    data = raw_policy(tree.doc)
    tree.path.write_bytes(data)
    program = r'''
import os, resource, stat, sys
from pathlib import Path
from types import SimpleNamespace
import swan_fleet_policy as policy
original = policy._stat_fd
shared_tmp = os.stat('/tmp')
def metadata(fd):
    actual = original(fd)
    values = {name: getattr(actual, name) for name in
              ("st_dev", "st_ino", "st_mode", "st_uid", "st_gid", "st_nlink", "st_size",
               "st_mtime_ns", "st_ctime_ns")}
    values["st_uid"] = 0
    if os.readlink(f"/proc/self/fd/{fd}") == "/tmp":
        values["st_mode"] = stat.S_IFDIR | 0o755
        for field in ('st_size', 'st_nlink', 'st_mtime_ns', 'st_ctime_ns'):
            values[field] = getattr(shared_tmp, field)
    return SimpleNamespace(**values)
policy._stat_fd = metadata
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(64, soft), hard))
result = policy.diagnose_policy(Path(sys.argv[1]), expected_sha256=sys.argv[2])
assert result.authority == "observations_not_readiness"
print(result.roles[0].members)
'''
    result = subprocess.run([sys.executable, "-c", program, str(tree.path), digest(data)],
                            capture_output=True, text=True, timeout=20, check=True)
    assert result.stdout.strip() == str(len(tree.role["entries"]))


@pytest.mark.parametrize("timing", ["readlink", "later_hash"])
def test_same_literal_symlink_replacement_during_inspection_rejects(tree, monkeypatch, timing):
    link, target = add_shipped_link(tree)
    literal = os.readlink(link)
    replaced = False

    def replace_link():
        nonlocal replaced
        replaced = True
        link.unlink()
        link.symlink_to(literal)

    if timing == "readlink":
        original_readlink = policy.os.readlink

        def swapping_readlink(path, **kwargs):
            value = original_readlink(path, **kwargs)
            if path == "npm" and kwargs.get("dir_fd") is not None and not replaced:
                replace_link()
            return value

        monkeypatch.setattr(policy.os, "readlink", swapping_readlink)
    else:
        original_hash = policy._hash_file

        def swapping_hash(fd, item, paths):
            original_hash(fd, item, paths)
            if item.path == target.relative_to(tree.root).as_posix() and not replaced:
                replace_link()

        monkeypatch.setattr(policy, "_hash_file", swapping_hash)
    with pytest.raises(PolicyUnavailable):
        inspect(tree)
    assert replaced


def test_entry_parent_validation_has_linear_ancestor_work(tree, monkeypatch):
    """A complete inventory validates each edge, not every repeated ancestor."""
    prefix = "/".join(f"level{index}" for index in range(24))
    raw = list(tree.role["entries"])
    for count in range(1, 25):
        raw.append({"path": "/".join(prefix.split("/")[:count]),
                    "kind": "directory", "mode": "0750"})
    for index in range(256):
        raw.append({"path": f"{prefix}/leaf{index}", "kind": "file", "mode": "0640",
                    "size": 0, "sha256": digest(b"")})
    original_path = policy.PurePosixPath
    visits = []

    class CountedPath(original_path):
        @property
        def parents(self):
            for parent in super().parents:
                visits.append(str(parent))
                yield parent

    monkeypatch.setattr(policy, "PurePosixPath", CountedPath)
    result = policy._entries(list(reversed(raw)))
    assert [item.path for item in result] == sorted(item["path"] for item in raw)
    assert len(visits) <= len(raw), "ancestor work must scale with entries, not depth times entries"


@pytest.mark.parametrize("ancestor", ["deep", "deep/a", "deep/a/b"])
@pytest.mark.parametrize("fault", ["missing", "file"])
def test_entry_parent_validation_checks_every_level_in_any_order(tree, ancestor, fault):
    raw = list(tree.role["entries"])
    for name in ("deep", "deep/a", "deep/a/b"):
        raw.append({"path": name, "kind": "directory", "mode": "0750"})
    raw.append({"path": "deep/a/b/leaf", "kind": "file", "mode": "0640",
                "size": 0, "sha256": digest(b"")})
    raw = [item for item in raw if item["path"] != ancestor]
    if fault == "file":
        raw.append({"path": ancestor, "kind": "file", "mode": "0640",
                    "size": 0, "sha256": digest(b"")})
    with pytest.raises(PolicyUnavailable, match="missing explicit intermediate directory"):
        policy._entries(list(reversed(raw)))

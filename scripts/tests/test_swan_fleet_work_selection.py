"""Real Git/files; privileged ownership/access positives are explicit seams."""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

import pytest

from swan_fleet_gate import FleetUnavailable
import swan_fleet_work_selection as selection

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux work selection")


def git(root, *args):
    return subprocess.check_output(["/usr/bin/git", "-c", "core.hooksPath=/dev/null", "-C", str(root), *args],
        stderr=subprocess.PIPE).decode().strip()


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def policy(tmp_path, monkeypatch):
    root = tmp_path / "c-models"
    root.mkdir()
    root.chmod(0o755)
    (root / "main.py").write_text("print('reviewed fixture')\n")
    (root / "main.py").chmod(0o644)
    git(root, "init", "-qb", "main")
    git(root, "config", "user.name", "Work Fixture")
    git(root, "config", "user.email", "fixture@example.invalid")
    git(root, "add", "main.py")
    git(root, "commit", "-qm", "reviewed source")
    source = git(root, "rev-parse", "HEAD")
    data = tmp_path / "input.jsonl"
    data.write_bytes(b'{"fixture":true}\n')
    data.chmod(0o644)
    output = tmp_path / "output"
    output.mkdir(mode=0o700)
    # Select an actual ELF, not a distro command alias: production rejects symlinks.
    executable = Path("/usr/bin/true").resolve(strict=True)
    command = selection.WorkCommand((str(executable),), digest(executable),
        ("main.py",), (selection.InputPin(str(data), data.stat().st_size, digest(data)),), (str(output),))
    value = selection.SelectionPolicy(str(root), source, source, os.getuid(),
        digest(Path("/usr/bin/git")), (command,))
    # Root/parent protection and output ownership are seams. All descriptor,
    # pathname, source/input bytes, Git objects and later drift observations are real.
    parent_ids = {(p.stat().st_dev, p.stat().st_ino) for p in (tmp_path, *tmp_path.parents)}
    ambient = {(p.stat().st_dev, p.stat().st_ino): p.stat() for p in tmp_path.parents}
    output_id = (output.stat().st_dev, output.stat().st_ino)
    class Info:
        def __init__(self, native):
            identity = native.st_dev, native.st_ino
            # Only shared outer ancestors use fixed protected-metadata seams.
            # All private source/input/output identities and later drift stay real.
            native = ambient.get(identity, native)
            self.native = native
            self.st_uid = 2100 if identity == output_id else native.st_uid
            self.st_gid = 2100 if identity == output_id else native.st_gid
            self.st_mode = (native.st_mode & ~0o7777) | 0o755 if identity in parent_ids else native.st_mode
        def __getattr__(self, key): return getattr(self.native, key)
    monkeypatch.setattr(selection, "_stat", lambda fd: Info(os.fstat(fd)))
    return value


def choose(policy, args=None):
    if args is None:
        args = list(policy.commands[0].argv) if policy.commands else []
    return selection.SelectedWork(policy, args, uid=2100, gid=2100)


def test_exact_policy_selects_and_retains_real_source_input_and_output(policy):
    before = len(os.listdir("/proc/thread-self/fd"))
    with choose(policy) as selected:
        assert selected.command is policy.commands[0]
        assert selected.argv == policy.commands[0].argv
        selected.check()
    assert len(os.listdir("/proc/thread-self/fd")) == before


def test_executable_alias_is_denied_even_with_the_exact_target_digest(policy, tmp_path):
    command = policy.commands[0]
    alias = tmp_path / "true-alias"
    alias.symlink_to(command.argv[0])
    assert digest(alias) == command.executable_sha256
    linked = replace(policy, commands=(replace(command, argv=(str(alias),)),))
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(FleetUnavailable): choose(linked)
    assert len(os.listdir("/proc/thread-self/fd")) == before
    assert alias.is_symlink() and Path(command.argv[0]).is_file()


@pytest.mark.parametrize("args", [["/usr/bin/false"], ["/usr/bin/true", "--extra"], [], ["true"]])
def test_unlisted_or_malformed_command_denies(policy, args):
    with pytest.raises(FleetUnavailable): choose(policy, args)


@pytest.mark.parametrize("fault", ["source", "source_link", "source_writable", "input", "input_pin",
    "input_size", "output_overlap", "executable", "unpublished"])
def test_bad_selection_cannot_return_ready_observers(policy, fault):
    command = policy.commands[0]
    root = Path(policy.repo_root)
    if fault == "source": (root / "main.py").write_text("print('unreviewed')\n")
    elif fault == "source_link":
        (root / "main.py").rename(root / "elsewhere.py")
        (root / "main.py").symlink_to("elsewhere.py")
    elif fault == "source_writable": (root / "main.py").chmod(0o666)
    elif fault == "input": Path(command.inputs[0].path).write_text("changed")
    elif fault in {"input_pin", "input_size"}:
        pin = replace(command.inputs[0], **({"sha256":"f" * 64} if fault == "input_pin" else {"size":1}))
        command = replace(command, inputs=(pin,))
    elif fault == "output_overlap": command = replace(command, outputs=(policy.repo_root,))
    elif fault == "executable": command = replace(command, executable_sha256="f" * 64)
    else:
        git(root, "commit", "--allow-empty", "-qm", "unpublished descendant")
        policy = replace(policy, source_commit=git(root, "rev-parse", "HEAD"))
    policy = replace(policy, commands=(command,))
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(FleetUnavailable): choose(policy)
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("fault", ["source", "input", "output", "argv", "closed"])
def test_late_drift_never_becomes_success_or_deletes_user_data(policy, fault):
    source = Path(policy.repo_root) / "main.py"
    data = Path(policy.commands[0].inputs[0].path)
    output = Path(policy.commands[0].outputs[0])
    with choose(policy) as selected:
        if fault == "source": source.write_text("changed source")
        elif fault == "input": data.write_text("changed input")
        elif fault == "output": output.rename(output.with_name("retained-output"))
        elif fault == "argv": selected.argv = ("/usr/bin/false",)
        else: selected.close()
        with pytest.raises(FleetUnavailable): selected.check()
    assert source.exists() and data.exists()


def test_work_can_create_output_without_invalidating_directory_custody(policy):
    with choose(policy) as selected:
        target = Path(policy.commands[0].outputs[0]) / "result.json"
        target.write_text('{"fixture":true}')
        selected.check()
    assert target.exists()


def test_fixture_shared_parent_activity_is_not_protected_source_drift(policy):
    # The actual shared pytest ancestors are not deployable protected directories.
    # Their injected protected identities must not follow unrelated test activity.
    with choose(policy) as selected:
        with tempfile.TemporaryDirectory(prefix="selection-sibling-", dir=Path(policy.repo_root).parent.parent):
            selected.check()


@pytest.mark.parametrize("fault", ["empty", "duplicate", "self_owned", "bad_commit", "source_escape"])
def test_incomplete_approval_is_rejected(policy, fault):
    if fault == "empty": policy = replace(policy, commands=())
    elif fault == "duplicate": policy = replace(policy, commands=policy.commands * 2)
    elif fault == "self_owned": policy = replace(policy, source_owner_uid=2100)
    elif fault == "bad_commit": policy = replace(policy, source_commit="HEAD")
    else: policy = replace(policy, commands=(replace(policy.commands[0], source_files=("../other.py",)),))
    with pytest.raises(FleetUnavailable): choose(policy)


def test_declared_output_inside_checkout_does_not_make_source_writable(policy):
    output = Path(policy.commands[0].outputs[0])
    relocated = Path(policy.repo_root) / "results"
    output.rename(relocated)
    command = replace(policy.commands[0], outputs=(str(relocated),))
    with choose(replace(policy, commands=(command,))) as selected:
        (relocated / "checkpoint.json").write_text("fixture")
        selected.check()
    assert (Path(policy.repo_root) / "main.py").read_text() == "print('reviewed fixture')\n"


@pytest.mark.parametrize("target", ["main.py", ".git", ".git/objects", "."])
def test_checkout_outputs_cannot_overwrite_source_or_git(policy, target):
    path = str(Path(policy.repo_root) / target)
    command = replace(policy.commands[0], outputs=(path,))
    with pytest.raises(FleetUnavailable): selection.validate_policy(replace(policy, commands=(command,)))


def test_output_cannot_cover_another_catalogued_commands_input(policy):
    first = policy.commands[0]
    second = replace(first, argv=("/usr/bin/true", "second"),
        inputs=(replace(first.inputs[0], path=first.outputs[0] + "/retained.jsonl"),),
        outputs=(first.outputs[0] + "-second",))
    with pytest.raises(FleetUnavailable): selection.validate_policy(replace(policy, commands=(first, second)))


@pytest.mark.parametrize("changes", [
    {"argv":("/usr/bin/true", "\ud800")}, {"source_files":([], )},
    {"source_files":(True,)}, {"outputs":([], )}, {"outputs":("\ud800",)},
    {"source_files":("main.py", "main.py")},
])
def test_malformed_catalog_values_deny_with_typed_unavailability(policy, changes):
    with pytest.raises(FleetUnavailable):
        selection.validate_policy(replace(policy, commands=(replace(policy.commands[0], **changes),)))


@pytest.mark.parametrize("bound", ["MAX_GIT_BYTES", "MAX_FILE_BYTES", "MAX_SOURCE_BYTES",
    "MAX_BINARY_BYTES", "MAX_COMMITS", "SELECTION_SECONDS"])
def test_selection_bounds_deny_without_leaking_observers(policy, monkeypatch, bound):
    monkeypatch.setattr(selection, bound, 0)
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(FleetUnavailable): choose(policy)
    assert len(os.listdir("/proc/thread-self/fd")) == before


def test_reviewed_mainline_descendant_authenticates_original_source(policy):
    root = Path(policy.repo_root)
    git(root, "commit", "--allow-empty", "-qm", "reviewed descendant")
    policy = replace(policy, mainline_commit=git(root, "rev-parse", "HEAD"))
    with choose(policy) as selected: selected.check()


@pytest.mark.parametrize("fault", ["acl", "acl_unknown", "input_hardlink", "input_private", "source_mode"])
def test_unreviewed_access_cannot_become_a_ready_selection(policy, monkeypatch, fault):
    data = Path(policy.commands[0].inputs[0].path)
    if fault == "acl": monkeypatch.setattr(os, "getxattr", lambda *args: b"present")
    elif fault == "acl_unknown":
        def unavailable(*args): raise PermissionError("ACL unavailable")
        monkeypatch.setattr(os, "getxattr", unavailable)
    elif fault == "input_hardlink": os.link(data, data.with_suffix(".second"))
    elif fault == "input_private": data.chmod(0o600)
    else: (Path(policy.repo_root) / "main.py").chmod(0o4644)
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(FleetUnavailable): choose(policy)
    assert len(os.listdir("/proc/thread-self/fd")) == before

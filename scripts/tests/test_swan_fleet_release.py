"""Real Git objects/artifacts; GitHub observations and root positives are seams."""

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

import swan_fleet_broker as broker
import swan_fleet_release as release

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux release authoring")
REPO = Path(__file__).resolve().parents[2]
PUBLISHED_MAINLINE = release._published_mainline


def git(root, *args):
    return subprocess.check_output(["/usr/bin/git", "-c", "core.hooksPath=/dev/null", "-C", str(root), *args],
        stderr=subprocess.PIPE).decode().strip()


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source with spaces"
    root.mkdir()
    scripts = root / "scripts"
    scripts.mkdir()
    for name in broker.FILES: shutil.copyfile(REPO / "scripts" / name, scripts / name)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Release Fixture")
    git(root, "config", "user.email", "fixture@example.invalid")
    git(root, "add", "scripts")
    git(root, "commit", "-qm", "source")
    state = SimpleNamespace(root=root, sha=git(root, "rev-parse", "HEAD"), observations=0)
    state.main = state.sha
    def observed():
        state.observations += 1
        return state.main
    monkeypatch.setattr(release, "_published_mainline", observed)
    return state


def build(source, **changes):
    args = dict(source_commit=source.sha, mainline_commit=source.main,
        policy_sha256="a" * 64, python_sha256="b" * 64, python_profile="system-usr-3.12")
    args.update(changes)
    return release.build_release(source.root, **args)


def members(artifact):
    with tarfile.open(fileobj=io.BytesIO(artifact.archive), mode="r:") as archive:
        rows = archive.getmembers()
        assert all(row.isfile() and row.uid == row.gid == row.mtime == 0 for row in rows)
        assert all(row.uname == row.gname == "" for row in rows)
        return {row.name: archive.extractfile(row).read() for row in rows}


def test_exact_git_bytes_and_manifest_are_deterministic_and_closed(source):
    first, second = build(source), build(source)
    assert first.archive == second.archive and first.manifest == second.manifest
    assert source.observations == 4
    files = members(first)
    prefix = broker.BROKER_ROOT.lstrip("/") + "/"
    assert set(files) == {prefix + name for name in broker.FILES} | {broker.MANIFEST_PATH.lstrip("/")}
    manifest = json.loads(first.manifest)
    assert manifest == {"schema_version": 2, "source_commit": source.sha,
        "policy_sha256": "a" * 64, "python_sha256": "b" * 64, "python_profile": "system-usr-3.12",
        "files": {name: hashlib.sha256(files[prefix + name]).hexdigest() for name in broker.FILES}}
    assert files[broker.MANIFEST_PATH.lstrip("/")] == first.manifest
    for name in broker.FILES:
        assert files[prefix + name] == subprocess.check_output(["git", "-C", str(source.root),
            "show", source.sha + ":scripts/" + name])


def test_dirty_worktree_index_untracked_files_and_filters_never_enter_release(source):
    before = build(source).archive
    (source.root / "scripts/swan_fleet_gate.py").write_text("raise RuntimeError('do not execute')")
    (source.root / "scripts/unreviewed.py").write_text("secret scratch")
    git(source.root, "add", "scripts")
    (source.root / ".gitattributes").write_text("*.py export-ignore\n")
    status = git(source.root, "status", "--porcelain")
    assert build(source).archive == before
    assert git(source.root, "status", "--porcelain") == status


@pytest.mark.parametrize("profile", ["system-usr-3.12", "cmodels-opt-3.12", "cmodels-opt-3.12.14"])
def test_release_manifest_binds_explicit_runtime_profile(source, profile):
    result = build(source, python_profile=profile)
    value = json.loads(result.manifest)
    assert value["schema_version"] == 2 and value["python_profile"] == profile
    assert result.python_profile == profile


@pytest.mark.parametrize("profile", [None, True, "", "auto", "/usr/bin/python3.12", []])
def test_unreviewed_runtime_profile_denies_before_network(source, profile):
    with pytest.raises(release.ReleaseUnavailable): build(source, python_profile=profile)
    assert source.observations == 0


def test_exact_source_can_be_ancestor_but_not_unpublished_child(source):
    (source.root / "readme").write_text("next mainline")
    git(source.root, "add", "readme")
    git(source.root, "commit", "-qm", "descendant")
    child = git(source.root, "rev-parse", "HEAD")
    source.main = child
    assert build(source).source_commit == source.sha
    source.main = source.sha
    with pytest.raises(release.ReleaseUnavailable): build(source, source_commit=child)


@pytest.mark.parametrize("field,value", [("source_commit", "HEAD"), ("mainline_commit", "main"),
    ("policy_sha256", ""), ("python_sha256", "B" * 64), ("source_commit", True)])
def test_malformed_pins_fail_before_publication_query(source, field, value):
    with pytest.raises(release.ReleaseUnavailable): build(source, **{field: value})
    assert source.observations == 0


@pytest.mark.parametrize("point", [1, 2])
def test_remote_mainline_mismatch_never_returns_artifact(source, monkeypatch, point):
    calls = []
    def observed():
        calls.append(None)
        return "f" * 40 if len(calls) == point else source.main
    monkeypatch.setattr(release, "_published_mainline", observed)
    with pytest.raises(release.ReleaseUnavailable): build(source)
    assert len(calls) == point


@pytest.mark.parametrize("fault", ["missing", "symlink", "profile", "syntax"])
def test_invalid_committed_profile_cannot_be_packaged(source, fault):
    target = source.root / "scripts/swan_fleet_gate.py"
    if fault == "missing": target.unlink()
    elif fault == "symlink":
        target.unlink()
        target.symlink_to("swan_fleet_policy.py")
    elif fault == "syntax": target.write_text("def broken(:")
    else:
        target = source.root / "scripts/swan_fleet_broker.py"
        target.write_text(target.read_text().replace('BROKER_ROOT = "', 'BROKER_ROOT = "/wrong'))
    git(source.root, "add", "scripts")
    git(source.root, "commit", "-qm", "invalid source")
    source.sha = source.main = git(source.root, "rev-parse", "HEAD")
    with pytest.raises(release.ReleaseUnavailable): build(source)


def test_new_artifact_publication_never_overwrites_existing_or_symlink(source, tmp_path):
    artifact = build(source)
    output = tmp_path / "release.tar"
    release.publish_release(artifact, output)
    assert output.read_bytes() == artifact.archive and output.stat().st_mode & 0o777 == 0o600
    with pytest.raises(release.ReleaseUnavailable): release.publish_release(artifact, output)
    alias = tmp_path / "alias.tar"
    alias.symlink_to(output)
    with pytest.raises(release.ReleaseUnavailable): release.publish_release(artifact, alias)
    assert alias.is_symlink() and output.read_bytes() == artifact.archive
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("fault", ["output_after_fsync", "cleanup", "parent", "ancestor_alias", "temporary", "directory_fsync"])
def test_publication_faults_preserve_unowned_names_and_close_fds(tmp_path, monkeypatch, fault):
    # Publication itself does not interpret/approve a caller's artifact.
    artifact = release.Release(b"bounded fixture", b"", "a" * 40, "b" * 40, 0, "system-usr-3.12")
    ancestor = tmp_path / "scope"
    ancestor.mkdir()
    directory = ancestor / "output"
    directory.mkdir()
    output = directory / "release.tar"
    fsync, unlink = os.fsync, os.unlink
    changed = False
    def sync(fd):
        nonlocal changed
        fsync(fd)
        is_directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if changed: return
        if fault == "output_after_fsync" and is_directory and output.exists():
            output.rename(directory / "retained.tar")
            output.write_bytes(b"replacement")
            changed = True
        elif fault == "parent" and not is_directory:
            directory.rename(tmp_path / "retained-directory")
            directory.mkdir()
            changed = True
        elif fault == "ancestor_alias" and not is_directory:
            retained = tmp_path / "retained-ancestor"
            ancestor.rename(retained)
            ancestor.symlink_to(retained, target_is_directory=True)
            changed = True
        elif fault == "temporary" and not is_directory:
            temporary = next(directory.glob(".fleet-release-*.tmp"))
            temporary.rename(directory / "retained.tar")
            temporary.write_bytes(b"replacement")
            changed = True
        elif fault == "directory_fsync" and is_directory:
            raise OSError("private failure detail")
    def remove(path, **kwargs):
        if fault == "cleanup": raise OSError("private cleanup detail")
        return unlink(path, **kwargs)
    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "unlink", remove)
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(release.ReleaseUnavailable, match="preserve and inspect") as error:
        release.publish_release(artifact, output)
    assert "private" not in str(error.value)
    assert len(os.listdir("/proc/thread-self/fd")) == before
    if fault == "output_after_fsync":
        assert output.read_bytes() == b"replacement"
        assert (directory / "retained.tar").read_bytes() == artifact.archive
    elif fault in {"cleanup", "directory_fsync"}:
        assert output.read_bytes() == artifact.archive
    elif fault == "temporary":
        assert next(directory.glob(".fleet-release-*.tmp")).read_bytes() == b"replacement"
        assert not output.exists()
    elif fault == "ancestor_alias":
        assert ancestor.is_symlink() and not output.exists()
        assert not list(directory.glob(".fleet-release-*.tmp"))
    else:
        assert not output.exists()
        assert not list((tmp_path / "retained-directory").glob("*.tmp"))


def test_short_writes_complete_and_output_remains_single_link(tmp_path, monkeypatch):
    artifact = release.Release(b"bounded fixture", b"", "a" * 40, "b" * 40, 0, "system-usr-3.12")
    write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: write(fd, data[:3]))
    output = tmp_path / "release.tar"
    release.publish_release(artifact, output)
    assert output.read_bytes() == artifact.archive and output.stat().st_nlink == 1


def test_merge_second_parent_is_authenticated(source):
    git(source.root, "checkout", "-qb", "topic")
    (source.root / "topic").write_text("source branch")
    git(source.root, "add", "topic")
    git(source.root, "commit", "-qm", "topic")
    source.sha = git(source.root, "rev-parse", "HEAD")
    git(source.root, "checkout", "-q", "main")
    git(source.root, "merge", "--no-ff", "-qm", "merge", "topic")
    source.main = git(source.root, "rev-parse", "HEAD")
    assert build(source).source_commit == source.sha


@pytest.mark.parametrize("spoof", ["replace", "graft"])
def test_raw_ancestry_ignores_local_parent_spoof(source, spoof):
    tree = git(source.root, "rev-parse", source.sha + "^{tree}")
    orphan = git(source.root, "commit-tree", tree, "-m", "unrelated source")
    if spoof == "replace":
        replacement = git(source.root, "commit-tree", tree, "-p", orphan, "-m", "false ancestry")
        git(source.root, "replace", source.main, replacement)
    else:
        (source.root / ".git/info/grafts").write_text(source.main + " " + orphan + "\n")
    with pytest.raises(release.ReleaseUnavailable): build(source, source_commit=orphan)


@pytest.mark.parametrize("fault", ["missing", "wrong_oid_bytes"])
def test_missing_or_changed_git_objects_deny(source, fault):
    oid = git(source.root, "rev-parse", source.sha + ":scripts/swan_fleet_gate.py")
    object_file = source.root / ".git/objects" / oid[:2] / oid[2:]
    if fault == "missing": object_file.unlink()
    else:
        other = git(source.root, "rev-parse", source.sha + ":scripts/swan_fleet_policy.py")
        object_file.chmod(0o600)
        shutil.copyfile(source.root / ".git/objects" / other[:2] / other[2:], object_file)
    with pytest.raises(release.ReleaseUnavailable): build(source)


@pytest.mark.parametrize("limit", ["MAX_COMMITS", "MAX_COMMIT_BYTES", "MAX_TREE_BYTES", "MAX_GIT_BYTES",
    "MAX_ARCHIVE_BYTES", "MAX_FILE_BYTES", "MAX_SOURCE_BYTES", "MAX_MANIFEST_BYTES"])
def test_actual_inclusive_release_budgets(source, monkeypatch, limit):
    sizes = []
    original = release.OfflineGitObjects.object_bytes
    def observed(reader, oid, kind, maximum):
        raw = original(reader, oid, kind, maximum)
        sizes.append((kind, len(raw)))
        return raw
    monkeypatch.setattr(release.OfflineGitObjects, "object_bytes", observed)
    try:
        artifact = build(source)
    except release.ReleaseUnavailable as error:
        # Production errors stay opaque; fixture-only diagnostics retain the
        # underlying failed observation instead of mislabelling a setup failure.
        raise AssertionError(f"fixture build failed: {error.__context__!r}") from error
    bounds = {"MAX_COMMITS": 1, "MAX_COMMIT_BYTES": max(size for kind, size in sizes if kind == "commit"),
        "MAX_TREE_BYTES": max(size for kind, size in sizes if kind == "tree"),
        "MAX_GIT_BYTES": sum(size for _, size in sizes), "MAX_ARCHIVE_BYTES": len(artifact.archive),
        "MAX_FILE_BYTES": max(size for kind, size in sizes if kind == "blob"),
        "MAX_SOURCE_BYTES": artifact.source_bytes, "MAX_MANIFEST_BYTES": len(artifact.manifest)}
    owner = broker if limit in {"MAX_FILE_BYTES", "MAX_SOURCE_BYTES", "MAX_MANIFEST_BYTES"} else release
    monkeypatch.setattr(owner, limit, bounds[limit])
    assert build(source).archive == artifact.archive
    monkeypatch.setattr(owner, limit, bounds[limit] - 1)
    with pytest.raises(release.ReleaseUnavailable): build(source)


def test_expired_build_fails_before_network(source, monkeypatch):
    monkeypatch.setattr(release, "BUILD_SECONDS", 0)
    with pytest.raises(release.ReleaseUnavailable): build(source)
    assert source.observations == 0


@pytest.mark.parametrize("fault", ["ok", "ref", "type", "sha", "duplicate", "stderr", "exit", "transport"])
def test_fixed_bounded_authenticated_mainline_query(source, monkeypatch, fault):
    monkeypatch.setattr(release, "_published_mainline", PUBLISHED_MAINLINE)
    monkeypatch.setenv("GH_TOKEN", "fixture-secret")
    monkeypatch.setenv("GH_HOST", "untrusted.invalid")
    monkeypatch.setenv("GH_DEBUG", "api")
    calls = []
    def query(command, *, timeout, env):
        calls.append(command)
        assert command == ["/usr/bin/gh", "api", "--hostname", "github.com", "--method", "GET",
            "-H", "X-GitHub-Api-Version: 2022-11-28", "repos/TonyRHouston/c-models/git/ref/heads/main"]
        assert timeout == 15 and env["GH_TOKEN"] == "fixture-secret"
        assert "GH_HOST" not in env and "GH_DEBUG" not in env
        value = {"ref": "refs/heads/main", "object": {"type": "commit", "sha": source.main}}
        if fault == "ref": value["ref"] = "refs/heads/topic"
        elif fault == "type": value["object"]["type"] = "tag"
        elif fault == "sha": value["object"]["sha"] = True
        elif fault == "transport": raise RuntimeError("fixture-secret")
        raw = json.dumps(value)
        if fault == "duplicate": raw = raw.replace('"ref":', '"ref":"refs/heads/main","ref":')
        return SimpleNamespace(returncode=int(fault == "exit"), stdout=raw,
            stderr="fixture-secret" if fault == "stderr" else "")
    monkeypatch.setattr(release, "run_bounded_diagnostic", query)
    if fault == "ok":
        assert build(source).mainline_commit == source.main
        assert len(calls) == 2
    else:
        with pytest.raises(release.ReleaseUnavailable) as error: build(source)
        assert "fixture-secret" not in str(error.value) and len(calls) == 1


def test_generated_manifest_and_bytes_are_consumed_by_actual_bundle(source, tmp_path, monkeypatch):
    python = Path("/proc/thread-self/exe").resolve()
    artifact = build(source, python_sha256=hashlib.sha256(python.read_bytes()).hexdigest())
    files = members(artifact)
    root = tmp_path / "broker"
    root.mkdir(mode=0o700)
    prefix = broker.BROKER_ROOT.lstrip("/") + "/"
    for name in broker.FILES:
        target = root / name
        target.write_bytes(files[prefix + name])
        target.chmod(0o644)
    manifest = tmp_path / "bootstrap.json"
    manifest.write_bytes(artifact.manifest)
    manifest.chmod(0o600)
    # Actual file descriptors, ELF identity, manifest codec, byte pins and custody;
    # installed root/path and cold process observations remain explicit seams.
    monkeypatch.setattr(broker, "BROKER_ROOT", str(root))
    monkeypatch.setattr(broker, "MANIFEST_PATH", str(manifest))
    monkeypatch.setattr(broker, "PYTHON_PATH", str(python))
    monkeypatch.setattr(broker, "_runtime", lambda *args: None)
    monkeypatch.setattr(broker, "_cold_cache", lambda: None)
    ambient = os.stat("/tmp")
    class RootInfo:
        st_uid = st_gid = 0
        def __init__(self, info):
            shared = (info.st_dev, info.st_ino) == (ambient.st_dev, ambient.st_ino)
            self.info = ambient if shared else info
            self.st_mode = (info.st_mode & ~0o7777) | 0o755 if shared else info.st_mode
        def __getattr__(self, key): return getattr(self.info, key)
    monkeypatch.setattr(broker, "_stat", lambda fd: RootInfo(os.fstat(fd)))
    before = len(os.listdir("/proc/thread-self/fd"))
    with broker.Bundle() as bundle:
        assert bundle.source_commit == source.sha and bundle.policy_sha256 == "a" * 64
        assert dict(bundle.sources) == {name: files[prefix + name + ".py"] for name in broker.MODULES}
        bundle.check()
    manifest.write_bytes(artifact.manifest.replace(b'"policy_sha256":"a', b'"policy_sha256":"z'))
    with pytest.raises(broker.BootstrapUnavailable): broker.Bundle()
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("fault", ["ok", "build", "publish"])
def test_cli_reports_only_after_success_and_never_leaks_errors(source, tmp_path, monkeypatch, capsys, fault):
    output = tmp_path / "release.tar"
    monkeypatch.setattr(sys, "argv", ["swan_fleet_release.py", "--repo", str(source.root),
        "--source-commit", source.sha, "--mainline-commit", source.main,
        "--policy-sha256", "a" * 64, "--python-sha256", "b" * 64,
        "--python-profile", "system-usr-3.12", "--output", str(output)])
    def fail(*args, **kwargs): raise RuntimeError("fixture-secret")
    if fault != "ok": monkeypatch.setattr(release, fault + "_release", fail)
    code = release.main()
    captured = capsys.readouterr()
    if fault == "ok":
        assert code == 0 and captured.err == ""
        value = json.loads(captured.out)
        assert value == {"source_commit": source.sha, "mainline_commit": source.main,
            "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "archive_bytes": output.stat().st_size, "source_files": 29,
            "source_bytes": sum((source.root / "scripts" / name).stat().st_size for name in broker.FILES),
            "python_profile": "system-usr-3.12",
            "native_installed": False, "production_authority": False}
    else:
        assert code == 78 and captured.out == "" and not output.exists()
        assert captured.err == "c-models: release unavailable; preserve and inspect any output\n"


@pytest.mark.parametrize("change", ["modules", "files", "duplicate", "stdlib", "prefix"])
def test_profile_changes_need_explicit_source_review(source, change):
    target = source.root / "scripts/swan_fleet_broker.py"
    raw = target.read_text()
    if change == "modules": raw = raw.replace('"swan_fleet_gate",', '"unreviewed_module",')
    elif change == "files": raw = raw.replace('*(name + ".py" for name in MODULES)', '"extra.py"')
    elif change == "stdlib": raw = raw.replace('"/usr/lib/python312.zip"', '"/unreviewed/python312.zip"')
    elif change == "prefix": raw = raw.replace('"/opt/cmodels-python-3.12"', '"/unreviewed/python3.12"')
    else: raw += '\nBROKER_ROOT = "/unreviewed"\n'
    assert raw != target.read_text()
    target.write_text(raw)
    git(source.root, "add", "scripts")
    git(source.root, "commit", "-qm", "changed declared profile")
    source.sha = source.main = git(source.root, "rev-parse", "HEAD")
    with pytest.raises(release.ReleaseUnavailable): build(source)


def test_candidate_code_is_never_executed_and_packaging_is_not_code_approval(source):
    target = source.root / "scripts/swan_fleet_gate.py"
    raw = b"raise RuntimeError('never execute candidate code')\n"
    target.write_bytes(raw)
    git(source.root, "add", "scripts")
    git(source.root, "commit", "-qm", "syntactically valid nonfunctional source")
    source.sha = source.main = git(source.root, "rev-parse", "HEAD")
    artifact = build(source)
    assert members(artifact)[broker.BROKER_ROOT.lstrip("/") + "/" + target.name] == raw


@pytest.mark.parametrize("profile_args", [[], ["--python-profile", "auto"]])
def test_cli_requires_explicit_supported_profile_before_build(tmp_path, monkeypatch, capsys, profile_args):
    output = tmp_path / "must-not-exist.tar"
    args = ["release", "--source-commit", "a" * 40, "--mainline-commit", "b" * 40,
        "--policy-sha256", "c" * 64, "--python-sha256", "d" * 64, "--output", str(output)]
    monkeypatch.setattr(sys, "argv", [*args, *profile_args])
    def unexpected(*args, **kwargs): pytest.fail("build called before explicit profile")
    monkeypatch.setattr(release, "build_release", unexpected)
    with pytest.raises(SystemExit) as error: release.main()
    assert error.value.code == 2 and not output.exists()
    result = capsys.readouterr()
    assert result.out == "" and "--python-profile" in result.err


@pytest.mark.parametrize("platform,version", [("darwin", (3, 12)), ("linux", (3, 14))])
def test_unsupported_authoring_context_denies_before_network(source, monkeypatch, platform, version):
    monkeypatch.setattr(release.sys, "platform", platform)
    monkeypatch.setattr(release.sys, "version_info", version)
    with pytest.raises(release.ReleaseUnavailable): build(source)
    assert source.observations == 0

"""Pinned operator transport; native children are owned fixture processes only."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pytest

import swan_fleet_label_api as api
from swan_fleet_gate import FleetUnavailable

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux held executable transport")


@pytest.mark.parametrize("method,suffix", [
    ("GET", "?per_page=100&page=1"), ("GET", "?per_page=100&page=8"),
    ("GET", "/31"), ("DELETE", "/31/labels/on"), ("POST", "/31/labels"),
])
def test_requests_use_fixed_host_repo_and_only_literal_on_mutations(method, suffix):
    command = api.request_command(method, api.PREFIX + suffix)
    assert command[:6] == (api.GH, "api", "--hostname", "github.com", "--method", method)
    assert "X-GitHub-Api-Version: 2022-11-28" in command
    assert "--paginate" not in command and "--verbose" not in command
    if method == "POST": assert command[-2:] == ("--raw-field", "labels[]=on")
    else: assert "--raw-field" not in command


@pytest.mark.parametrize("method,endpoint", [
    ("PUT", api.PREFIX + "/31/labels"), ("DELETE", api.PREFIX + "/31/labels"),
    ("DELETE", api.PREFIX + "/31/labels/trusted-push"), ("POST", api.PREFIX + "/31"),
    ("GET", api.PREFIX + "?per_page=100&page=9"), ("GET", api.PREFIX + "?per_page=100&page=0"),
    ("GET", api.PREFIX + "?per_page=100&page=1&evil=1"), ("GET", api.PREFIX + "/031"),
    ("GET", api.PREFIX + "/-1"), ("GET", api.PREFIX + "/31\n"),
    ("GET", "https://evil.invalid/" + api.PREFIX), ("GET", "repos/other/project/actions/runners/31"),
    ("GET", None), ("GET", []), ([], api.PREFIX + "/31"),
])
def test_unreviewed_request_shapes_are_denied(method, endpoint):
    with pytest.raises(FleetUnavailable): api.request_command(method, endpoint)


@pytest.fixture
def transport(tmp_path, monkeypatch):
    """Root/path protection injected; file modes, pins, descriptors and parser are real."""
    directory = tmp_path / "operator-config"
    directory.mkdir(mode=0o700)
    (directory / "hosts.yml").write_bytes(b"github.com:\n  oauth_token: synthetic-test-only\n")
    (directory / "config.yml").write_bytes(b"")
    for name in ("hosts.yml", "config.yml"):
        (directory / name).chmod(0o600)
    executable = tmp_path / "gh-fixture"
    executable.write_bytes(b"\x7fELFfixture-not-executed")
    executable.chmod(0o555)
    monkeypatch.setattr(api, "GH", str(executable))
    monkeypatch.setattr(api.os, "getresuid", lambda: (0, 0, 0))
    monkeypatch.setattr(api.os, "getresgid", lambda: (0, 0, 0))
    @contextmanager
    def anchored(path, kind):
        flags = os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if kind == "directory" else 0)
        fd = os.open(path, flags)
        try: yield fd
        finally: os.close(fd)
    monkeypatch.setattr(api.protected, "_anchored", anchored)
    monkeypatch.setattr(api.protected, "_metadata", lambda fd, kind: os.fstat(fd))
    calls = []
    def run(fd, argv, config, budget):
        calls.append((fd, argv, config))
        assert os.pread(fd, 4, 0) == b"\x7fELF"
        return b'{"total_count":1,"labels":[]}'
    monkeypatch.setattr(api, "_run", run)
    subject = api.GhLabelAPI(str(directory), hashlib.sha256(executable.read_bytes()).hexdigest())
    return subject, directory, executable, calls


def test_transport_checks_actual_pinned_bytes_and_closes_held_descriptor(transport):
    subject, directory, _, calls = transport
    assert subject.request("GET", api.PREFIX + "/31", api.account._Budget()) == {"total_count": 1, "labels": []}
    assert len(calls) == 1 and calls[0][2] == str(directory)
    with pytest.raises(OSError): os.fstat(calls[0][0])


def test_repeated_large_native_pins_do_not_exhaust_api_reply_budget(transport):
    subject, directory, executable, calls = transport
    # The installed operator gh is about45MB. Keep actual descriptor reads and
    # hashes here; the fixture file is sparse and is never executed.
    executable.chmod(0o755)
    with executable.open("wb") as stream:
        stream.write(b"\x7fELF")
        stream.truncate(45 * 1024 * 1024)
    executable.chmod(0o555)
    with executable.open("rb") as stream:
        pin = hashlib.file_digest(stream, "sha256").hexdigest()
    subject = api.GhLabelAPI(str(directory), pin)
    budget = api.account._Budget()
    deadline = budget.deadline
    for _ in range(3):
        subject.request("GET", api.PREFIX + "/31", budget)
    assert len(calls) == 3 and budget.deadline == deadline
    assert budget.bytes < 1024 * 1024


@pytest.mark.parametrize("fault", ["directory_mode", "hosts_mode", "empty_hosts", "large_hosts",
    "config_mode", "extra_file", "missing_hosts", "host_symlink", "pin", "not_elf",
    "not_executable", "directory_binding", "pin_binding", "uid", "gid"])
def test_unsafe_operator_configuration_fails_before_client_spawn(transport, monkeypatch, fault):
    subject, directory, executable, calls = transport
    if fault == "directory_mode": directory.chmod(0o755)
    elif fault == "hosts_mode": (directory / "hosts.yml").chmod(0o644)
    elif fault == "empty_hosts": (directory / "hosts.yml").write_bytes(b"")
    elif fault == "large_hosts": (directory / "hosts.yml").write_bytes(b"x" * 65537)
    elif fault == "config_mode": (directory / "config.yml").chmod(0o666)
    elif fault == "extra_file": (directory / "extra").touch()
    elif fault == "missing_hosts": (directory / "hosts.yml").rename(directory / ".preserved-hosts")
    elif fault == "host_symlink":
        (directory / "hosts.yml").rename(directory.parent / "preserved-hosts")
        (directory / "hosts.yml").symlink_to(directory.parent / "preserved-hosts")
    elif fault in {"pin", "not_elf"}:
        executable.chmod(0o755)
        executable.write_bytes(b"\x7fELFchanged" if fault == "pin" else b"text")
        executable.chmod(0o555)
    elif fault == "not_executable": executable.chmod(0o444)
    elif fault == "directory_binding": subject.directory = str(directory.parent)
    elif fault == "pin_binding": subject.pin = "b" * 64
    elif fault == "uid": monkeypatch.setattr(api.os, "getresuid", lambda: (0, 1, 0))
    else: monkeypatch.setattr(api.os, "getresgid", lambda: (0, 1, 0))
    with pytest.raises(FleetUnavailable): subject.request("GET", api.PREFIX + "/31", api.account._Budget())
    assert not calls


@pytest.mark.parametrize("raw", [b"", b"[]", b"null", b'{"x":NaN}', b'{"x":1,"x":2}', b"\xff",
    b"[" * 1100 + b"]" * 1100])
def test_malformed_api_json_is_rejected_without_echoing_response(transport, monkeypatch, raw):
    subject, _, _, _ = transport
    monkeypatch.setattr(api, "_run", lambda *args: raw)
    with pytest.raises(FleetUnavailable, match="operator"):
        subject.request("GET", api.PREFIX + "/31", api.account._Budget())


def test_changed_executable_after_request_does_not_yield_a_receipt(transport, monkeypatch):
    subject, _, executable, _ = transport
    def run(*args):
        executable.chmod(0o755)
        executable.write_bytes(b"\x7fELFchanged")
        executable.chmod(0o555)
        return b'{"ok":true}'
    monkeypatch.setattr(api, "_run", run)
    with pytest.raises(FleetUnavailable, match="pin"):
        subject.request("GET", api.PREFIX + "/31", api.account._Budget())


@pytest.mark.parametrize("fault", ["directory", "uid", "gid"])
def test_operator_context_drift_during_query_cannot_yield_a_receipt(transport, monkeypatch, fault):
    subject, directory, _, _ = transport
    def run(*args):
        if fault == "directory": subject.directory = str(directory.parent)
        elif fault == "uid": monkeypatch.setattr(api.os, "getresuid", lambda: (0, 1, 0))
        else: monkeypatch.setattr(api.os, "getresgid", lambda: (0, 1, 0))
        return b'{"ok":true}'
    monkeypatch.setattr(api, "_run", run)
    with pytest.raises(FleetUnavailable):
        subject.request("GET", api.PREFIX + "/31", api.account._Budget())


def native_query(tmp_path, code, budget):
    executable = str(Path(sys.executable).resolve())
    fd = os.open(executable, os.O_RDONLY | os.O_CLOEXEC)
    try:
        return api._run(fd, (executable, "-I", "-c", code), str(tmp_path), budget)
    finally:
        os.close(fd)


def test_native_client_environment_does_not_inherit_credentials_or_debug_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "synthetic-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-secret")
    monkeypatch.setenv("GH_DEBUG", "api")
    raw = native_query(tmp_path, "import json, os; print(json.dumps(dict(os.environ)))", api.account._Budget())
    env = json.loads(raw)
    assert not {"GH_TOKEN", "GITHUB_TOKEN", "GH_DEBUG", "SSH_AUTH_SOCK"} & env.keys()
    assert env["GH_CONFIG_DIR"] == str(tmp_path)
    assert env["HOME"] == "/nonexistent" and env["GH_PROMPT_DISABLED"] == "1"


@pytest.mark.parametrize("failure", ["timeout", "output", "nonzero"])
def test_native_query_bounds_and_reaps_only_owned_child(tmp_path, monkeypatch, failure):
    original = api.subprocess.Popen
    children = []
    def spawn(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(api.subprocess, "Popen", spawn)
    budget = api.account._Budget()
    if failure == "timeout":
        budget.deadline = time.monotonic() + 0.15
        code = "import time; time.sleep(30)"
    elif failure == "output":
        monkeypatch.setattr(api, "MAX_REPLY", 128)
        code = "import sys; sys.stdout.write('x' * 129); sys.stdout.flush()"
    else:
        code = "import sys; sys.stdout.write('synthetic-secret'); sys.exit(7)"
    start = time.monotonic()
    with pytest.raises(FleetUnavailable) as raised: native_query(tmp_path, code, budget)
    assert "synthetic-secret" not in str(raised.value)
    assert time.monotonic() - start < 3
    assert len(children) == 1 and children[0].poll() is not None
    with pytest.raises(ChildProcessError): os.waitpid(children[0].pid, os.WNOHANG)

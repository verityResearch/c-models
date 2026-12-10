"""Protected-launch fixtures are not production service acceptance."""

import json
from dataclasses import FrozenInstanceError
import hashlib
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

import swan_fleet_launch as launch
import swan_fleet_policy as policy
from test_swan_fleet_runtime import candidate  # noqa: F401
from test_swan_fleet_archive_binding import bound  # noqa: F401
from test_swan_fleet_policy import tree  # noqa: F401


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux protected Listener launch")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def launch_document():
    pin = lambda path: {"path": path, "sha256": "a" * 64}
    return {
        "schema": "c-models.fleet-launch.v2",
        "role": "oracle-a",
        "agent_name": "swan-oracle-a",
        "runtime_policy": pin("/etc/c-models-fleet/runtime.json"),
        "archive_path": "/var/lib/c-models-fleet/runner.tar.gz",
        "python": pin("/opt/cmodels-python-3.12/bin/python3.12"),
        "startup_hook": pin("/usr/local/libexec/c-models-fleet/FleetStartupHook.dll"),
        "helpers": {name: "b" * 64 for name in (
            "swan_fleet_launch.py", "swan_fleet_policy.py", "swan_fleet_runtime.py",
            "swan_fleet_gate.py", "swan_runner_archive.py", "swan_fleet_identity.py",
            "swan_fleet_account_census.py", "swan_fleet_cgroups.py")},
        "settings": {".runner": "c" * 64},
        "home": "/var/lib/c-models-fleet/oracle-a/home",
        "temporary_root": "/var/lib/c-models-fleet/oracle-a/tmp",
        "work_root": "/var/lib/c-models-fleet/oracle-a/work",
        "docker_socket": "/run/c-models-fleet/oracle-a/docker.sock",
        "host_context": {
            "boot_id": "00000000-b2fe-47ec-88c2-6fbf9bbafc56",
            "namespaces": {name: [4, 4026531836 + number]
                           for number, name in enumerate(("pid", "user", "cgroup"))},
        },
    }



@pytest.mark.parametrize("host", ["swan", "maple"])
def test_registration_name_is_separate_from_internal_role(launcher, host):
    role = launcher.doc["role"]
    launcher.doc["agent_name"] = host + "-" + role
    launcher.settings["agentName"] = launcher.doc["agent_name"]
    raw = encoded(launcher.settings)
    (launcher.candidate.root / ".runner").write_bytes(raw)
    launcher.doc["settings"][".runner"] = digest(raw)
    assert prepare(launcher).role.name == role
    assert launch.parse_launch_policy(encoded(launcher.doc)).agent_name == host + "-" + role

@pytest.mark.parametrize("name", [None, True, "", "family", "onyx-oracle-a", "maple-wrong"])
def test_registration_name_rejects_unbound_values(name):
    doc = launch_document()
    doc["agent_name"] = name
    with pytest.raises(launch.LaunchUnavailable):
        launch.parse_launch_policy(encoded(doc))

def test_registration_name_requires_new_explicit_policy():
    doc = launch_document()
    doc["schema"] = "c-models.fleet-launch.v1"
    doc.pop("agent_name")
    with pytest.raises(launch.LaunchUnavailable):
        launch.parse_launch_policy(encoded(doc))

def test_settings_reject_other_host_even_with_valid_raw_pin(launcher):
    launcher.settings["agentName"] = "maple-" + launcher.doc["role"]
    raw = encoded(launcher.settings)
    (launcher.candidate.root / ".runner").write_bytes(raw)
    launcher.doc["settings"][".runner"] = digest(raw)
    with pytest.raises(launch.LaunchUnavailable):
        prepare(launcher)

def test_launch_policy_preserves_exact_role_and_context():
    result = launch.parse_launch_policy(json.dumps(launch_document()).encode())
    assert result.role == "oracle-a"
    assert result.host_boot_id == "00000000-b2fe-47ec-88c2-6fbf9bbafc56"
    assert result.startup_hook.path.endswith("/FleetStartupHook.dll")


def test_launch_policy_rejects_ambient_environment_configuration():
    value = launch_document()
    value["environment"] = {"DOTNET_STARTUP_HOOKS": ""}
    with pytest.raises(launch.LaunchUnavailable):
        launch.parse_launch_policy(json.dumps(value).encode())


@pytest.mark.parametrize("fault", [
    "schema", "role", "missing", "extra", "helper_missing", "helper_extra", "helper_pin", "settings_missing",
    "settings_extra", "settings_pin", "runtime_pin", "pin_extra", "namespace_missing", "namespace_extra",
    "namespace_bool", "namespace_zero", "namespace_float", "namespace_length", "boot_zero", "boot_upper",
    "boot_null", "relative", "dotdot", "root", "newline", "colon", "dollar", "space", "storage_overlap",
])
def test_launch_policy_rejects_invalid_contract(fault):
    value = launch_document()
    if fault == "schema": value["schema"] = "old"
    elif fault == "role": value["role"] = "../worker"
    elif fault == "missing": value.pop("startup_hook")
    elif fault == "extra": value["execute"] = True
    elif fault == "helper_missing": value["helpers"].pop("swan_fleet_gate.py")
    elif fault == "helper_extra": value["helpers"]["sitecustomize.py"] = "b" * 64
    elif fault == "helper_pin": value["helpers"]["swan_fleet_gate.py"] = "B" * 64
    elif fault == "settings_missing": value["settings"] = {}
    elif fault == "settings_extra": value["settings"][".credentials"] = "c" * 64
    elif fault == "settings_pin": value["settings"][".runner"] = True
    elif fault == "runtime_pin": value["runtime_policy"]["sha256"] = ""
    elif fault == "pin_extra": value["python"]["argv"] = ["--evil"]
    elif fault == "namespace_missing": value["host_context"]["namespaces"].pop("user")
    elif fault == "namespace_extra": value["host_context"]["namespaces"]["mnt"] = [4, 10]
    elif fault == "namespace_bool": value["host_context"]["namespaces"]["pid"][0] = True
    elif fault == "namespace_zero": value["host_context"]["namespaces"]["pid"][0] = 0
    elif fault == "namespace_float": value["host_context"]["namespaces"]["pid"][0] = 4.0
    elif fault == "namespace_length": value["host_context"]["namespaces"]["pid"] = [4]
    elif fault == "boot_zero": value["host_context"]["boot_id"] = "00000000-b7d1-4fb3-8897-7e5ed14229ce"
    elif fault == "boot_upper": value["host_context"]["boot_id"] = value["host_context"]["boot_id"].upper()
    elif fault == "boot_null": value["host_context"]["boot_id"] = None
    elif fault == "relative": value["home"] = "home"
    elif fault == "dotdot": value["home"] = "/safe/../home"
    elif fault == "root": value["home"] = "/"
    elif fault == "newline": value["home"] += "\nUser=root"
    elif fault == "colon": value["startup_hook"]["path"] += ":/evil.dll"
    elif fault == "dollar": value["work_root"] += "/$INJECT"
    elif fault == "space": value["work_root"] += " word"
    elif fault == "storage_overlap": value["temporary_root"] = value["home"] + "/tmp"
    with pytest.raises(launch.LaunchUnavailable):
        launch.parse_launch_policy(encoded(value))


@pytest.mark.parametrize("raw", [b"", b"x" * 65537, b"[]", b"null", b"{", b"\xff", b'{"x":1,"x":2}', b'{"x":NaN}'])
def test_launch_policy_rejects_malformed_bytes(raw):
    with pytest.raises(launch.LaunchUnavailable):
        launch.parse_launch_policy(raw)


@pytest.fixture
def launcher(candidate, monkeypatch):
    base = candidate.root.parent
    helper = base / "helpers"
    helper.mkdir(mode=0o755)
    monkeypatch.setattr(launch, "HELPER_ROOT", str(helper))
    doc = launch_document()
    doc["role"] = candidate.role["name"]
    doc["agent_name"] = "swan-" + candidate.role["name"]
    candidate.role["cgroup"] = "/system.slice/" + candidate.role["unit"]
    for name in launch.HELPERS:
        source = b"synthetic protected helper: " + name.encode()
        (helper / name).write_bytes(source)
        (helper / name).chmod(0o644)
        doc["helpers"][name] = digest(source)
    for key, path in (("python", base / "python3.12"), ("startup_hook", helper / "FleetStartupHook.dll")):
        data = b"synthetic " + key.encode()
        path.write_bytes(data)
        path.chmod(0o755 if key == "python" else 0o644)
        doc[key] = {"path": str(path), "sha256": digest(data)}
    private = []
    for key in ("home", "temporary_root", "work_root"):
        path = base / key
        path.mkdir(mode=0o700)
        private.append(str(path))
        doc[key] = str(path)
    archive = base / "runner.tar.gz"
    archive.write_bytes(b"synthetic archive seam")
    archive.chmod(0o644)
    doc["archive_path"] = str(archive)
    doc["runtime_policy"] = {"path": str(candidate.path), "sha256": "a" * 64}
    settings = {"agentName": doc["agent_name"], "workFolder": doc["work_root"], "disableUpdate": True}
    (candidate.root / ".runner").write_bytes(encoded(settings))
    doc["settings"] = {".runner": digest(encoded(settings))}
    candidate.path.write_bytes(encoded(candidate.doc))
    candidate.path.chmod(0o644)
    doc["runtime_policy"]["sha256"] = digest(encoded(candidate.doc))
    doc["docker_socket"] = str(base / "docker.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(doc["docker_socket"])
    os.chmod(doc["docker_socket"], 0o660)
    original = policy._stat_fd

    def metadata(fd):
        info = original(fd)
        values = vars(info).copy()
        path = os.readlink(f"/proc/thread-self/fd/{fd}")
        if path in private:
            values["st_uid"] = candidate.role["uid"]
            values["st_gid"] = candidate.role["gid"]
        if stat.S_ISSOCK(info.st_mode):
            values["st_uid"] = 0
            values["st_gid"] = candidate.role["gid"]
        return SimpleNamespace(**values)

    monkeypatch.setattr(policy, "_stat_fd", metadata)
    result = SimpleNamespace(candidate=candidate, base=base, helper=helper, doc=doc,
                             settings=settings, path=base / "launch.json", socket=listener)
    try:
        yield result
    finally:
        listener.close()


def prepare(launcher):
    raw = encoded(launcher.doc)
    launcher.path.write_bytes(raw)
    launcher.path.chmod(0o644)
    return launch.prepare_listener(launcher.path, expected_sha256=digest(raw))


def test_prepared_launch_is_frozen_and_not_readiness(launcher):
    result = prepare(launcher)
    assert result.authority == "launch_plan_not_readiness"
    assert result.argv == (str(launcher.candidate.root / "bin/Runner.Listener"), "run", "--startuptype", "service")
    assert not hasattr(result, "launch")
    with pytest.raises(FrozenInstanceError):
        setattr(result, "authority", "ready")


def test_environment_ignores_all_ambient_loader_and_authority_inputs(launcher, monkeypatch):
    for key in ("LD_PRELOAD", "LD_LIBRARY_PATH", "NODE_OPTIONS", "NODE_PATH", "PYTHONPATH", "DOCKER_CONTEXT",
                "DOCKER_TLS_VERIFY", "ACTIONS_RUNNER_HOOK_JOB_STARTED", "GITHUB_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "sentinel-never-inherit")
    monkeypatch.setenv("DOTNET_STARTUP_HOOKS", "/tmp/evil.dll")
    env = dict(prepare(launcher).environment)
    assert env == {"PATH": "/usr/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
                   "DOTNET_EnableDiagnostics": "0", "DOTNET_STARTUP_HOOKS": launcher.doc["startup_hook"]["path"],
                   "CORECLR_ENABLE_PROFILING": "0", "COMPlus_DbgEnableMiniDump": "0", "DOTNET_DbgEnableMiniDump": "0",
                   "HOME": launcher.doc["home"], "TMPDIR": launcher.doc["temporary_root"],
                   "DOCKER_HOST": "unix://" + launcher.doc["docker_socket"]}


def test_credential_and_log_bodies_are_not_read(launcher, monkeypatch):
    original = os.read
    def read(fd, size):
        path = os.readlink(f"/proc/thread-self/fd/{fd}")
        assert not path.endswith("/.credentials") and "/_diag/" not in path
        return original(fd, size)
    monkeypatch.setattr(os, "read", read)
    prepare(launcher)


@pytest.mark.parametrize("fault", ["helper", "hook", "python", "settings", "runtime", "unknown_helper", "private_mode", "socket_mode", "socket_missing", "extra_settings", "role", "overlap"])
def test_preparation_refuses_unbound_or_unsafe_inputs(launcher, fault):
    if fault == "helper": (launcher.helper / "swan_fleet_gate.py").write_bytes(b"changed")
    elif fault in {"hook", "python"}:
        Path(launcher.doc["startup_hook" if fault == "hook" else "python"]["path"]).write_bytes(b"changed")
    elif fault == "settings": (launcher.candidate.root / ".runner").write_bytes(b"changed")
    elif fault == "runtime": launcher.doc["runtime_policy"]["sha256"] = "0" * 64
    elif fault == "unknown_helper": (launcher.helper / "sitecustomize.py").write_bytes(b"changed")
    elif fault == "private_mode": Path(launcher.doc["home"]).chmod(0o770)
    elif fault == "socket_mode": os.chmod(launcher.doc["docker_socket"], 0o666)
    elif fault == "socket_missing": os.unlink(launcher.doc["docker_socket"])
    elif fault == "extra_settings": (launcher.candidate.root / ".runner_migrated").write_bytes(b"extra")
    elif fault == "role": launcher.doc["role"] = "wrong-role"
    elif fault == "overlap": launcher.doc["work_root"] = str(launcher.helper / "work")
    with pytest.raises(launch.LaunchUnavailable):
        prepare(launcher)


@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf"])
@pytest.mark.parametrize("field,value", [("disableUpdate", False), ("disableUpdate", "true"), ("disableUpdate", 1),
                                         ("agentName", "wrong"), ("workFolder", "_work")])
def test_root_pin_cannot_override_settings_requirements(launcher, field, value, prefix):
    launcher.settings[field] = value
    raw = prefix + encoded(launcher.settings)
    (launcher.candidate.root / ".runner").write_bytes(raw)
    launcher.doc["settings"][".runner"] = digest(raw)
    with pytest.raises(launch.LaunchUnavailable, match="auto-update/name/work-root"):
        prepare(launcher)


@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf"])
def test_case_insensitive_duplicate_settings_rejected(launcher, prefix):
    raw = prefix + encoded({**launcher.settings, "DisableUpdate": False})
    (launcher.candidate.root / ".runner").write_bytes(raw)
    launcher.doc["settings"][".runner"] = digest(raw)
    with pytest.raises(launch.LaunchUnavailable, match="ambiguous"):
        prepare(launcher)


@pytest.mark.parametrize("name", [".runner", ".runner_migrated"])
@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf"])
def test_native_utf8_settings_prefix_is_supported(launcher, name, prefix):
    raw = prefix + json.dumps(launcher.settings, indent=2).encode("utf-8")
    target = launcher.candidate.root / name
    target.write_bytes(raw)
    target.chmod(0o600)
    launcher.doc["settings"][name] = digest(raw)
    assert prepare(launcher).role.name == launcher.doc["role"]
    assert target.read_bytes() == raw  # Compatibility must not rewrite settings.


@pytest.mark.parametrize("name", [".runner", ".runner_migrated"])
@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf"])
def test_settings_pin_covers_original_encoding_bytes(launcher, name, prefix):
    data = encoded(launcher.settings)
    target = launcher.candidate.root / name
    target.write_bytes(prefix + data)
    target.chmod(0o600)
    other_prefix = b"\xef\xbb\xbf" if not prefix else b""
    launcher.doc["settings"][name] = digest(other_prefix + data)
    with pytest.raises(launch.LaunchUnavailable, match="settings pin mismatch"):
        prepare(launcher)


@pytest.mark.parametrize("name", [".runner", ".runner_migrated"])
@pytest.mark.parametrize("fault", ["double", "after_space", "trailing", "only", "utf16le", "utf16be",
                                  "utf32le", "utf32be", "invalid_utf8"])
def test_settings_reject_other_encoding_forms(launcher, name, fault):
    data = encoded(launcher.settings)
    bom = b"\xef\xbb\xbf"
    if fault == "double": raw = bom + bom + data
    elif fault == "after_space": raw = b" " + bom + data
    elif fault == "trailing": raw = bom + data + bom
    elif fault == "only": raw = bom
    elif fault == "utf16le": raw = b"\xff\xfe" + data.decode().encode("utf-16-le")
    elif fault == "utf16be": raw = b"\xfe\xff" + data.decode().encode("utf-16-be")
    elif fault == "utf32le": raw = b"\xff\xfe\x00\x00" + data.decode().encode("utf-32-le")
    elif fault == "utf32be": raw = b"\x00\x00\xfe\xff" + data.decode().encode("utf-32-be")
    else: raw = bom + data + b"\xff"
    target = launcher.candidate.root / name
    target.write_bytes(raw)
    target.chmod(0o600)
    launcher.doc["settings"][name] = digest(raw)
    with pytest.raises(launch.LaunchUnavailable):
        prepare(launcher)


def test_launch_policy_does_not_accept_settings_encoding_prefix():
    with pytest.raises(launch.LaunchUnavailable):
        launch.parse_launch_policy(b"\xef\xbb\xbf" + encoded(launch_document()))


def test_exact_systemd_recipe_keeps_tracing_and_has_no_shell_or_node(launcher):
    result = prepare(launcher)
    assert " -I -B -S " in result.unit_text
    assert "Type=exec\n" in result.unit_text
    assert "NoNewPrivileges=yes\nCapabilityBoundingSet=\nAmbientCapabilities=\n" in result.unit_text
    assert "KillSignal=SIGINT\n" in result.unit_text
    assert "RestartPreventExitStatus=1 5 78\n" in result.unit_text
    assert "ExecStart=/bin/bash" not in result.unit_text and "node" not in result.unit_text
    assert "@debug" not in result.unit_text and "SystemCallFilter=" not in result.unit_text


class ExecObserved(BaseException):
    pass


def test_service_recipe_prepares_invocation_as_root_before_role_launch(launcher):
    text = prepare(launcher).unit_text
    assert "ExecStartPre=+" in text
    assert "--prepare-start\nExecStart=" in text


def test_launcher_cannot_exec_without_broker_launch_record(launcher, monkeypatch):
    prepare(launcher)
    monkeypatch.setattr(launch, "_native_context", lambda *args: ("synthetic context",))
    def deny(*args):
        raise launch.LaunchUnavailable("launch record denied")
    monkeypatch.setattr(launch, "_broker_handshake", deny, raising=False)
    monkeypatch.setattr(os, "execve", lambda *args: (_ for _ in ()).throw(ExecObserved()))
    with pytest.raises(launch.LaunchUnavailable, match="launch record denied"):
        launch.launch_listener(launcher.path, expected_sha256=digest(encoded(launcher.doc)))


def _isolated_exec_handoff():
    """Keep pytest/CI-owned descriptors outside a dedicated-launcher fixture.

    Rebind only the child test entry to its fixture body to avoid recursive
    pytest launches. The production FD census remains real, including a second
    selected case that deliberately injects an inheritable FD and must reject.
    """
    path = Path(__file__).resolve()
    program = (
        "import sys; sys.path[:0]=sys.argv[1:4]; import pytest; "
        "import test_swan_fleet_launch as suite; "
        "suite.test_exec_handoff_is_exact_and_restores_failed_callers_state="
        "suite._exec_handoff_body; "
        "raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','-W','error']+sys.argv[4:]))"
    )
    result = subprocess.run([sys.executable, "-I", "-c", program, str(path.parents[1]), str(path.parent),
        str(Path(pytest.__file__).resolve().parent.parent),
        str(path) + "::test_exec_handoff_is_exact_and_restores_failed_callers_state",
        str(path) + "::test_failures_cannot_reach_exec[inherited_fd]"],
        cwd=path.parents[1], capture_output=True, text=True, timeout=20, close_fds=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout and result.stderr == ""


def test_exec_handoff_is_exact_and_restores_failed_callers_state():
    _isolated_exec_handoff()


def test_exec_handoff_fixture_preserves_inherited_parent_descriptors():
    fd = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    os.set_inheritable(fd, True)
    before = os.fstat(fd)
    try:
        _isolated_exec_handoff()
        after = os.fstat(fd)
        assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
        assert os.get_inheritable(fd)
    finally:
        os.close(fd)


def _exec_handoff_body(launcher, monkeypatch):
    result = prepare(launcher)
    old_cwd = os.getcwd()
    old_umask = os.umask(0o022)
    observed = []
    native_calls = []
    def native(*args):
        native_calls.append(args)
        return ("explicit injected service identity",)
    def execute(fd, argv, env):
        assert isinstance(fd, int) and not os.get_inheritable(fd)
        assert os.readlink(f"/proc/thread-self/fd/{fd}") == result.argv[0]
        assert os.getcwd() == str(launcher.candidate.root)
        assert tuple(argv) == result.argv and env == dict(result.environment)
        observed.append(fd)
        raise ExecObserved()
    monkeypatch.setattr(launch, "_native_context", native)
    handshakes = []
    monkeypatch.setattr(launch, "_broker_handshake", lambda *args: handshakes.append(args))
    monkeypatch.setattr(os, "execve", execute)
    try:
        with pytest.raises(ExecObserved):
            launch.launch_listener(launcher.path, expected_sha256=digest(encoded(launcher.doc)))
        assert os.getcwd() == old_cwd
        assert os.umask(0o022) == 0o022
        assert len(native_calls) == 2 and len(observed) == 1
        assert handshakes == [("listener-launch",)]
        with pytest.raises(OSError): os.fstat(observed[0])
    finally:
        os.umask(old_umask)


@pytest.mark.parametrize("fault", ["context", "first_settings_change", "second_settings_change", "second_hook_change", "helper_parent_renamed", "inherited_fd", "native_denied"])
def test_failures_cannot_reach_exec(launcher, monkeypatch, fault):
    prepare(launcher)
    calls = 0
    leaked = None
    def native(*args):
        nonlocal calls
        calls += 1
        if fault == "native_denied": raise launch.LaunchUnavailable("denied")
        if (fault == "first_settings_change" and calls == 1) or (fault == "second_settings_change" and calls == 2):
            (launcher.candidate.root / ".runner").write_bytes(b"changed after binding")
        if fault == "second_hook_change" and calls == 2:
            Path(launcher.doc["startup_hook"]["path"]).write_bytes(b"changed after binding")
        if fault == "helper_parent_renamed" and calls == 2:
            launcher.helper.rename(launcher.base / "old-helpers")
            launcher.helper.mkdir(mode=0o755)
        return (calls,) if fault == "context" else ("injected service",)
    monkeypatch.setattr(launch, "_native_context", native)
    monkeypatch.setattr(launch, "_broker_handshake", lambda *args: None)
    monkeypatch.setattr(os, "execve", lambda *args: pytest.fail("exec reached after refusal"))
    if fault == "inherited_fd":
        leaked = os.open("/dev/null", os.O_RDONLY)
        os.set_inheritable(leaked, True)
    try:
        with pytest.raises(launch.LaunchUnavailable):
            launch.launch_listener(launcher.path, expected_sha256=digest(encoded(launcher.doc)))
        if leaked is not None: os.fstat(leaked)  # The caller still owns it.
    finally:
        if leaked is not None: os.close(leaked)


def test_real_current_process_is_not_an_installed_service(launcher):
    result = prepare(launcher)
    cfg = launch.parse_launch_policy(encoded(launcher.doc))
    with pytest.raises(launch.LaunchUnavailable, match="service role context"):
        launch._native_context(cfg, result.role, result.unit_text)


def test_worktree_cli_refuses_before_local_import_or_policy_read():
    result = subprocess.run([sys.executable, "-I", "-S", str(Path(launch.__file__).resolve()),
                             "--policy", "/nonexistent-must-not-be-read", "--sha256", "a" * 64],
                            capture_output=True, text=True, timeout=5, check=False,
                            env={"PATH": "/usr/bin", "LC_ALL": "C"})
    assert result.returncode == 78 and result.stdout == ""
    assert result.stderr == "c-models: protected launch bootstrap denied\n"


@pytest.fixture
def native_fixture(launcher, monkeypatch):
    result = prepare(launcher)
    cfg = launch.parse_launch_policy(encoded(launcher.doc))
    unit_root = launcher.base / "units"
    unit_root.mkdir(mode=0o755)
    unit_file = unit_root / result.role.unit
    unit_file.write_text(result.unit_text)
    unit_file.chmod(0o644)
    monkeypatch.setattr(launch, "UNIT_ROOT", str(unit_root))
    flags = {name: getattr(sys.flags, name) for name in dir(sys.flags)
             if not name.startswith("_") and isinstance(getattr(sys.flags, name), int)}
    monkeypatch.setattr(sys, "flags", SimpleNamespace(**{**flags, "isolated": 1, "no_site": 1}))
    monkeypatch.setattr(os, "getppid", lambda: 1)
    monkeypatch.setattr(os, "getresuid", lambda: (result.role.uid,) * 3)
    monkeypatch.setattr(os, "getresgid", lambda: (result.role.gid,) * 3)
    monkeypatch.setattr(os, "getgroups", lambda: [result.role.gid])
    status = {"Uid": "\t".join([str(result.role.uid)] * 4), "Gid": "\t".join([str(result.role.gid)] * 4),
              "NoNewPrivs": "1", "TracerPid": "0", "Seccomp": "2", "Threads": "1",
              **{key: "0" * 16 for key in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")}}
    kernel = {"/proc/thread-self/children": "", "/proc/sys/kernel/yama/ptrace_scope": "1\n",
              "/proc/sys/kernel/random/boot_id": cfg.host_boot_id + "\n"}
    reads = []
    def kernel_text(path):
        reads.append(path)
        return "".join(f"{key}:\t{value}\n" for key, value in status.items()) if path.endswith("/status") else kernel[path]
    monkeypatch.setattr(launch, "_kernel_text", kernel_text)
    namespaces = {name: (dev, ino) for name, dev, ino in cfg.host_namespaces}
    namespaces["mnt"] = (4, 123456)
    monkeypatch.setattr(launch, "_namespace", namespaces.__getitem__)
    executable = launch.identity.ExecutableIdentity(cfg.python.path, 1, 2, 3, 4, 5)
    uid, gid = result.role.uid, result.role.gid
    process = launch.identity.ProcessIdentity(os.getpid(), 1, 123, (uid, uid, uid, uid),
                                             (gid, gid, gid, gid), result.role.cgroup, executable)
    current = {"process": process, "digest": cfg.python.sha256}
    probe = SimpleNamespace(process=lambda pid: current["process"], worker_digest=lambda *args: current["digest"])
    monkeypatch.setattr(launch.identity, "LinuxIdentityProbe", lambda: probe)
    properties = {"Id": result.role.unit, "LoadState": "loaded", "ActiveState": "active", "MainPID": str(process.pid),
                  "SubState": "running", "ControlPID": "0",
                  "ControlGroup": result.role.cgroup, "InvocationID": "a" * 32, "FragmentPath": str(unit_file),
                  "DropInPaths": "", "NeedDaemonReload": "no", "User": str(result.role.uid), "Group": str(result.role.gid),
                  "NoNewPrivileges": "yes", "CapabilityBoundingSet": "", "AmbientCapabilities": "",
                  "ProtectSystem": "strict", "ProtectControlGroups": "yes"}
    query = {"returncode": 0, "prefix": "", "suffix": ""}
    commands = []
    def run(argv, **kwargs):
        commands.append((argv, kwargs))
        body = "".join(f"{key}={value}\n" for key, value in properties.items())
        return subprocess.CompletedProcess(argv, query["returncode"], query["prefix"] + body + query["suffix"], "")
    monkeypatch.setattr(subprocess, "run", run)
    reconciled = []
    monkeypatch.setattr(launch.account, "require_account_baseline", lambda *args, **kwargs: reconciled.append((args, kwargs)))
    return SimpleNamespace(launcher=launcher, result=result, cfg=cfg, unit_file=unit_file, status=status,
                           kernel=kernel, reads=reads, namespaces=namespaces, process=process, current=current,
                           probe=probe, properties=properties, query=query, commands=commands, reconciled=reconciled)


def native_check(fixture):
    return launch._native_context(fixture.cfg, fixture.result.role, fixture.result.unit_text)


def test_injected_native_context_binds_exact_bootstrap_then_reconciles_account(native_fixture):
    f = native_fixture
    observed = native_check(f)
    assert observed == (f.process, "a" * 32, (f.cfg.host_boot_id, f.namespaces["mnt"], f.namespaces["pid"]))
    assert f.reconciled == [((f.result.role.uid, [f.process]), {"expected_context": observed[2], "probe": f.probe})]
    argv, options = f.commands[0]
    assert argv[:3] == ["/usr/bin/systemctl", "show", f.result.role.unit]
    assert options["env"] == {"PATH": "/usr/bin", "LC_ALL": "C"} and options["timeout"] == 5
    assert "/proc/thread-self/status" in f.reads


@pytest.mark.parametrize("scope", ["2", "3"])
def test_yama_modes_that_disable_unprivileged_tracing_are_not_launch_eligible(native_fixture, scope):
    native_fixture.kernel["/proc/sys/kernel/yama/ptrace_scope"] = scope + "\n"
    with pytest.raises(launch.LaunchUnavailable, match="Yama"):
        native_check(native_fixture)
    assert not native_fixture.reconciled


@pytest.mark.parametrize("field,value", [("Uid", "0 0 0 0"), ("Gid", "0 0 0 0"), ("NoNewPrivs", "0"),
    ("TracerPid", "42"), ("Seccomp", "0"), ("Seccomp", "1"), ("Threads", "2"),
    *[(key, "0000000000000001") for key in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")]])
def test_native_kernel_credential_security_failures_deny(native_fixture, field, value):
    native_fixture.status[field] = value
    with pytest.raises(launch.LaunchUnavailable): native_check(native_fixture)
    assert not native_fixture.reconciled


@pytest.mark.parametrize("fault", ["children", "yama_zero", "yama_unknown", "boot", "pid_ns", "user_ns", "cgroup_ns",
    "ppid", "uid", "gid", "groups", "python_hash", "unit_bytes", "query_exit", "query_size", "query_duplicate", "query_extra"])
def test_native_context_faults_cannot_become_idle(native_fixture, monkeypatch, fault):
    f = native_fixture
    if fault == "children": f.kernel["/proc/thread-self/children"] = "456"
    elif fault == "yama_zero": f.kernel["/proc/sys/kernel/yama/ptrace_scope"] = "0\n"
    elif fault == "yama_unknown": f.kernel["/proc/sys/kernel/yama/ptrace_scope"] = "4\n"
    elif fault == "boot": f.kernel["/proc/sys/kernel/random/boot_id"] = "different\n"
    elif fault.endswith("_ns"): f.namespaces[fault[:-3]] = (4, 999999999)
    elif fault == "ppid": monkeypatch.setattr(os, "getppid", lambda: 123)
    elif fault == "uid": monkeypatch.setattr(os, "getresuid", lambda: (0, 0, 0))
    elif fault == "gid": monkeypatch.setattr(os, "getresgid", lambda: (0, 0, 0))
    elif fault == "groups": monkeypatch.setattr(os, "getgroups", lambda: [0])
    elif fault == "python_hash": f.current["digest"] = "f" * 64
    elif fault == "unit_bytes": f.unit_file.write_text(f.result.unit_text + "\nEnvironment=EVIL=yes\n")
    elif fault == "query_exit": f.query["returncode"] = 1
    elif fault == "query_size": f.query["prefix"] = "x" * 65537
    elif fault == "query_duplicate": f.query["suffix"] = "MainPID=1\n"
    elif fault == "query_extra": f.query["suffix"] = "Extra=yes\n"
    with pytest.raises(launch.LaunchUnavailable): native_check(f)
    assert not f.reconciled


@pytest.mark.parametrize("field,value", [("Id", "other.service"), ("LoadState", "not-found"), ("ActiveState", "inactive"),
    ("MainPID", "1"), ("ControlGroup", "/wrong"), ("InvocationID", "0" * 32), ("InvocationID", "unknown"),
    ("FragmentPath", "/run/transient/unit.service"), ("DropInPaths", "/tmp/override.conf"), ("NeedDaemonReload", "yes"),
    ("User", "0"), ("Group", "0"), ("NoNewPrivileges", "no"), ("CapabilityBoundingSet", "cap_sys_ptrace"),
    ("AmbientCapabilities", "cap_dac_override"), ("ProtectSystem", "no"), ("ProtectControlGroups", "no")])
def test_effective_service_mismatch_refuses_before_account_claim(native_fixture, field, value):
    native_fixture.properties[field] = value
    with pytest.raises(launch.LaunchUnavailable): native_check(native_fixture)
    assert not native_fixture.reconciled


def test_unreconciled_account_cannot_launch(native_fixture, monkeypatch):
    def residue(*args, **kwargs):
        raise launch.account.FleetBusy("unreconciled role process")
    monkeypatch.setattr(launch.account, "require_account_baseline", residue)
    with pytest.raises(launch.account.FleetBusy): native_check(native_fixture)


@pytest.mark.parametrize("path", ["home", "temporary_root", "work_root"])
def test_private_storage_link_is_rejected(launcher, path):
    target = Path(launcher.doc[path])
    target.rmdir()
    target.symlink_to(launcher.base, target_is_directory=True)
    with pytest.raises(launch.LaunchUnavailable): prepare(launcher)


def test_migrated_settings_are_also_bound(launcher):
    raw = encoded(launcher.settings)
    migrated = launcher.candidate.root / ".runner_migrated"
    migrated.write_bytes(raw)
    migrated.chmod(0o600)
    launcher.doc["settings"][".runner_migrated"] = digest(raw)
    assert prepare(launcher).role.name == launcher.doc["role"]
    migrated.write_bytes(encoded({**launcher.settings, "disableUpdate": False}))
    with pytest.raises(launch.LaunchUnavailable): prepare(launcher)


def test_empty_protected_env_remains_supported(launcher):
    from test_swan_fleet_policy import change_file
    change_file(launcher.candidate, ".env", b"")
    raw = encoded(launcher.candidate.doc)
    launcher.candidate.path.write_bytes(raw)
    launcher.doc["runtime_policy"]["sha256"] = digest(raw)
    assert dict(prepare(launcher).environment)["DOTNET_EnableDiagnostics"] == "0"

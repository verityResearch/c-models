"""Recovery custody fixtures; privileged runtime positives are explicit seams."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

import swan_fleet_broker as broker

REPO = Path(__file__).resolve().parents[2]
ENTRY = REPO / "scripts/swan_fleet_recovery.py"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux recovery custody")
EXTRA = {"swan_fleet_install.py", "swan_fleet_commissioning.py", "swan_fleet_recovery.py"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def protected_recovery(tmp_path):
    root = tmp_path / "recovery"
    source = root / "source"
    source.mkdir(parents=True, mode=0o700)
    root.chmod(0o700)
    files = {}
    for name in broker.FILES | EXTRA:
        target = source / name
        shutil.copyfile(REPO / "scripts" / name, target)
        target.chmod(0o600)
        files[name] = digest(target.read_bytes())
    python = root / "python"
    python.write_bytes(b"\x7fELFfixture")
    python.chmod(0o755)
    scope = {
        "schema_version": 1, "recovery_source_commit": "1" * 40,
        "python_profile": "cmodels-opt-3.12", "python_sha256": digest(python.read_bytes()),
        "files": files, "expires_at": 9999999999, "commissioning": {"fixture_only": True},
    }
    raw = json.dumps(scope, sort_keys=True, separators=(",", ":")).encode()
    (root / "scope.json").write_bytes(raw)
    (root / "scope.json").chmod(0o600)
    exchange = tmp_path / "installed"
    exchange.mkdir(mode=0o700)
    for name in ("source", "staged"):
        (exchange / name).mkdir(mode=0o700)
    for name, payload in (("policy", b"old"), ("policy.next", b"new"),
                      ("manifest", b"old"), ("manifest.next", b"new")):
        (exchange / name).write_bytes(payload)
        (exchange / name).chmod(0o600)
    return root, digest(raw)


# Real retained-file checks and real repo module imports execute in a cold child.
# Only installed/root/interpreter facts are synthetic; never bypass cold-cache or
# importer checking. No native service, provider, Docker or gate action occurs.
COLD_BOOTSTRAP = r'''
import errno, importlib, importlib.util, json, os, sys, types
entry, root, pin, fault = sys.argv[1:]
spec = importlib.util.spec_from_file_location("recovery_fixture", entry)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
m.RECOVERY_ROOT = root
m.SOURCE_ROOT = root + "/source"
m.SCOPE_PATH = root + "/scope.json"
m._runtime = lambda *args: None
m._python_layout = lambda profile: (root + "/python", root, tuple(sys.path))
m._interpreter = lambda fd: None
original_stat = os.fstat
ambient = os.stat("/tmp")
class RootInfo:
    st_uid = st_gid = 0
    def __init__(self, info):
        shared = (info.st_dev, info.st_ino) == (ambient.st_dev, ambient.st_ino)
        self.info = ambient if shared else info
        self.st_mode = (info.st_mode & ~0o7777) | 0o755 if shared else info.st_mode
    def __getattr__(self, key):
        return getattr(self.info, key)
m._stat = lambda fd: RootInfo(original_stat(fd))
'''
CHILD = COLD_BOOTSTRAP + r'''
before = len(os.listdir("/proc/thread-self/fd"))
if fault == "wrong_pin": pin = "f" * 64
elif fault == "missing": os.unlink(root + "/source/swan_fleet_labels.py")
elif fault == "extra":
    with open(root + "/source/unreviewed.py", "w") as f: f.write("raise AssertionError")
elif fault == "expired_before": m.time.time = lambda: 9999999999
elif fault == "clock_nan": m.time.time = lambda: float("nan")
elif fault == "clock_mono_nan": m.time.monotonic = lambda: float("nan")
elif fault == "cached":
    sys.modules["swan_runner_archive.child"] = types.ModuleType("swan_runner_archive.child")
try:
    with m.RecoveryBundle(pin, expires_at=9999999999) as bundle:
        assert bundle.scope_sha256 == pin
        assert json.loads(bundle.scope)["commissioning"] == {"fixture_only": True}
        if fault == "no_import":
            bundle.check()
        else:
            if fault == "read_once":
                bundle._read = lambda *args: (_ for _ in ()).throw(AssertionError("source reread"))
            with bundle.imports() as modules:
                assert set(modules) == m.MODULES
                assert tuple(sys.path) == bundle._path
                assert modules["swan_fleet_install"].FILES == broker_files == m.BROKER_FILES
                if fault == "reload": importlib.reload(modules["swan_fleet_install"])
                elif fault == "fallback": importlib.import_module("swan_runner_archive.child")
                elif fault == "unlisted": importlib.import_module("swan_fleet_unreviewed")
                elif fault == "path": sys.path.append("/unreviewed")
                elif fault == "source":
                    with open(root + "/source/swan_fleet_labels.py", "ab") as f: f.write(b"\n")
                elif fault == "scope":
                    with open(root + "/scope.json", "ab") as f: f.write(b" ")
                elif fault == "python":
                    with open(root + "/python", "ab") as f: f.write(b"x")
                elif fault == "loader":
                    modules["swan_fleet_install"].__spec__.origin = "/unreviewed"
                elif fault == "module":
                    sys.modules["swan_fleet_install"] = types.ModuleType("swan_fleet_install")
                elif fault == "finder":
                    sys.meta_path.append(object())
                elif fault == "ancestor":
                    os.rename(root, root + ".held")
                    os.mkdir(root, 0o700)
                elif fault == "expired_after": m.time.time = lambda: 9999999999
                elif fault == "clock_rollback":
                    m.time.time = lambda: 1
                    m.time.monotonic = lambda: bundle._expiry_deadline
                elif fault == "read_once": pass
                elif fault == "exchange":
                    install = modules["swan_fleet_install"]
                    commissioning = modules["swan_fleet_commissioning"]
                    exchange = os.path.dirname(root) + "/installed"
                    install._root_handle = lambda: (os.open(exchange,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW), exchange)
                    install._root_owned = lambda info: info.st_uid == os.getuid() and info.st_gid == os.getgid()
                    tree = install._Tree(bundle.check)
                    try:
                        tree.directory("/source")
                        tree.directory("/staged")
                        for left, right in (("/policy", "/policy.next"), ("/manifest", "/manifest.next")):
                            tree.compare(left, b"old", 0o600)
                            tree.compare(right, b"new", 0o600)
                        for left, right in (("/source", "/staged"), ("/policy", "/policy.next"),
                                            ("/manifest", "/manifest.next")):
                            commissioning._exchange_nodes(tree, left, right)
                            bundle.check()
                        tree.compare("/policy", b"new", 0o600)
                        tree.compare("/manifest", b"new", 0o600)
                        tree.compare("/policy.next", b"old", 0o600)
                        tree.compare("/manifest.next", b"old", 0o600)
                    finally:
                        tree.close()
                elif fault == "single_use": pass
                elif fault not in {"none", "late_close"}: raise AssertionError(fault)
                bundle.check()
            if fault == "single_use":
                with bundle.imports(): raise AssertionError("second import reached body")
            if fault == "late_close":
                bundle._stack.callback(lambda: (_ for _ in ()).throw(OSError("late close")))
except (m.RecoveryUnavailable, OSError, ModuleNotFoundError):
    assert fault not in {"none", "no_import", "read_once", "exchange"}, fault
else:
    assert fault in {"none", "no_import", "read_once", "exchange"}, fault
assert len(os.listdir("/proc/thread-self/fd")) == before
assert not any(m._repository_name(name) for name in sys.modules
    if not (fault == "cached" and name == "swan_runner_archive.child")
    and not (fault == "module" and name == "swan_fleet_install"))
'''
# Independently known broker profile; not inferred from the recovery's own set.
CHILD = CHILD.replace(
    'before = len(os.listdir("/proc/thread-self/fd"))',
    "broker_files = frozenset(" + repr(sorted(broker.FILES)) + ")\n"
    'before = len(os.listdir("/proc/thread-self/fd"))',
)


@pytest.mark.parametrize("fault", [
    "none", "no_import", "wrong_pin", "missing", "extra", "cached", "reload",
    "fallback", "unlisted", "path", "source", "scope", "python", "loader",
    "module", "finder", "ancestor", "single_use", "late_close", "expired_before",
    "expired_after", "clock_rollback", "clock_nan", "clock_mono_nan", "read_once", "exchange",
])
def test_cold_recovery_custody_preserves_exact_imports_and_closes(protected_recovery, fault):
    root, pin = protected_recovery
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", CHILD, str(ENTRY), str(root), pin, fault],
        capture_output=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(root / "unreviewed")},
    )
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize("isolated", [False, True])
def test_shared_pytest_ancestor_churn_requires_separate_root(protected_recovery, isolated):
    root, pin = protected_recovery
    churn = root.parent.parent / (root.parent.name + "-other-runner")
    child = COLD_BOOTSTRAP + r'''
churn, expect_denial = json.loads(fault)
before = len(os.listdir("/proc/thread-self/fd"))
denied = False
try:
    with m.RecoveryBundle(pin, expires_at=9999999999) as bundle:
        bundle.check()
        os.mkdir(churn, 0o700)
        os.rmdir(churn)
        try:
            bundle.check()
        except m.RecoveryUnavailable:
            denied = True
            raise
except m.RecoveryUnavailable:
    assert denied, "failed before the controlled ancestor change"
assert denied == expect_denial
assert len(os.listdir("/proc/thread-self/fd")) == before
'''
    with tempfile.TemporaryDirectory(prefix="cm-recovery-", dir="/tmp") as temporary:
        selected = root
        if isolated:
            selected = Path(temporary) / "recovery"
            shutil.copytree(root, selected)
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-S", "-c", child, str(ENTRY),
             str(selected), pin, json.dumps([str(churn), not isolated])],
            capture_output=True, timeout=30,
        )
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize("fault", [
    "none", "path", "argv", "uid", "gid", "namespace", "thread",
    "prefix", "version", "profile",
])
def test_recovery_fixed_runtime_in_cold_child(fault):
    child = r'''
import importlib.util, os, sys, types
entry, fault = sys.argv[1:]
spec = importlib.util.spec_from_file_location("runtime_fixture", entry)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
sys.executable, sys.prefix, paths = m._python_layout("cmodels-opt-3.12")
sys.base_prefix = sys.prefix
sys.path[:] = paths
m.__file__ = m.SOURCE_ROOT + "/swan_fleet_recovery.py"
sys.argv = [m.__file__, "apply", "1" * 64, "9999999999"]
m.os.getresuid = m.os.getresgid = lambda: (0, 0, 0)
original_stat = os.stat
m.os.stat = lambda p: original_stat(p.replace("/proc/1/", "/proc/thread-self/"))
profile = "cmodels-opt-3.12"
if fault == "path": sys.path.append("/unreviewed")
elif fault == "argv": sys.argv[0] = "-c"
elif fault == "uid": m.os.getresuid = lambda: (1000, 0, 0)
elif fault == "gid": m.os.getresgid = lambda: (0, 0, 1000)
elif fault == "namespace":
    m.os.stat = lambda p: types.SimpleNamespace(st_dev=-1, st_ino=-1) if p == "/proc/1/ns/mnt" else original_stat(p.replace("/proc/1/", "/proc/thread-self/"))
elif fault == "thread": m.threading.current_thread = lambda: object()
elif fault == "prefix": sys.base_prefix += "/unreviewed"
elif fault == "version": sys.version_info = (3, 14)
elif fault == "profile": profile = "unreviewed"
try: m._runtime(profile)
except m.RecoveryUnavailable: assert fault != "none", fault
else: assert fault == "none", fault
'''
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", child, str(ENTRY), fault],
        capture_output=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize("mode", ["apply", "recover", "prepare-launch", "recover-launch"])
def test_recovery_explicit_modes(mode, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("entry_modes_fixture", ENTRY)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module._arguments([mode, "1" * 64, "9999999999"]) == (mode, "1" * 64, 9999999999)
    for invalid in ("prepare", "launch", "start", "resume", "recover-all", mode + " "):
        with pytest.raises(module.RecoveryUnavailable):
            module._arguments([invalid, "1" * 64, "9999999999"])


def test_recovery_entry_remains_stdlib_only_before_authenticated_imports():
    import ast

    tree = ast.parse(ENTRY.read_bytes())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.partition(".")[0])
    assert roots <= sys.stdlib_module_names | {"__future__"}


def test_source_checkout_cannot_run_protected_recovery():
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", str(ENTRY), "apply", "1" * 64, "9999999999"],
        capture_output=True, timeout=5,
    )
    assert result.returncode == 78
    assert result.stdout == b""
    assert result.stderr == b"c-models: protected recovery unavailable; preserve all artifacts\n"


@pytest.mark.parametrize("name", ["old.tar", "old-launch.json", "new-launch.json",
    "old-launch.service", "new-launch.service"])
@pytest.mark.parametrize("fault", ["none", "bad_pin", "missing", "changed", "name"])
def test_recovery_holds_pinned_delivery_inputs(protected_recovery, fault, name):
    root, pin = protected_recovery
    inputs = root / "inputs"
    inputs.mkdir(mode=0o700)
    payload = b"retained delivery fixture"
    (inputs / name).write_bytes(payload)
    (inputs / name).chmod(0o600)
    child = CHILD[:CHILD.index('if fault == "wrong_pin"')] + r'''
fault, name = json.loads(fault)
m.INPUT_ROOT = root + "/inputs"
payload = b"retained delivery fixture"
expected = m.hashlib.sha256(payload).hexdigest()
if fault == "missing": os.unlink(root + "/inputs/" + name)
try:
    with m.RecoveryBundle(pin, expires_at=9999999999) as bundle:
        bundle.hold_input("unreviewed" if fault == "name" else name,
            "a" * 64 if fault == "bad_pin" else expected)
        if fault == "changed":
            with open(root + "/inputs/" + name, "wb") as stream: stream.write(b"changed")
        bundle.check()
except (m.RecoveryUnavailable, OSError):
    assert fault != "none"
else:
    assert fault == "none", fault
assert len(os.listdir("/proc/thread-self/fd")) == before
'''
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", child, str(ENTRY), str(root), pin, json.dumps([fault, name])],
        capture_output=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize(("schema", "mode"), [
    (1, "apply"), (1, "recover"), (1, "prepare-launch"), (1, "recover-launch"),
    (2, "apply"), (2, "recover"),
    (2, "prepare-launch"), (2, "recover-launch"),
])
@pytest.mark.parametrize("fault", ["none", "scope", "inputs", "execution", "import_exit", "source_exit"])
def test_entry_publishes_only_after_every_custody_exit(monkeypatch, capsys, fault, mode, schema):
    # Ordering proof only: actual custody/import/Assembly/transaction objects have
    # their own real-filesystem and kernel-lease integration cases.
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("entry_order_fixture", ENTRY)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    events = []
    pins = {"archive_sha256": "a" * 64, "policy_sha256": "b" * 64}
    expected = {name: pins[kind] for name, kind in (
        ("old.tar", "archive_sha256"), ("new.tar", "archive_sha256"),
        ("old-policy.json", "policy_sha256"), ("new-policy.json", "policy_sha256"))}
    launcher = {}
    if schema == 2:
        for generation, char in (("old", "c"), ("new", "d")):
            launcher[generation + "_policy_sha256"] = char * 64
            launcher[generation + "_unit_sha256"] = ("e" if generation == "old" else "f") * 64
            expected[generation + "-launch.json"] = launcher[generation + "_policy_sha256"]
            expected[generation + "-launch.service"] = launcher[generation + "_unit_sha256"]
    held = []
    def fail(point):
        events.append(point)
        if fault == point:
            raise ValueError(point)
    def scope(raw):
        fail("scope")
        result = {"schema_version": schema, "old": pins, "new": pins}
        if schema == 2:
            result["launcher"] = launcher
        return {}, result
    def execute(raw, *, source_check, recover, preparation):
        assert preparation is (mode in {"prepare-launch", "recover-launch"})
        assert recover is (mode in {"recover", "recover-launch"})
        assert set(held) == set(expected) and len(held) == len(expected)
        source_check()
        fail("execution")
        return {"files_replaced": True, "production_authority": False}
    def commission(raw, *, source_check, recover):
        return execute(raw, source_check=source_check, recover=recover, preparation=False)
    def prepare_launch(raw, *, source_check, recover):
        return execute(raw, source_check=source_check, recover=recover, preparation=True)
    class Imported:
        def __enter__(self):
            events.append("import_enter")
            return {"swan_fleet_commissioning": SimpleNamespace(_scope=scope, commission=commission, prepare_launch=prepare_launch)}
        def __exit__(self, *_args):
            fail("import_exit")
    class Bundle:
        scope = b"fixture scope"
        def __init__(self, pin, *, expires_at):
            assert pin == "1" * 64 and expires_at == 9999999999
        def __enter__(self):
            events.append("source_enter")
            return self
        def __exit__(self, *_args):
            fail("source_exit")
        def imports(self):
            return Imported()
        def hold_input(self, name, pin):
            assert name in expected and pin == expected[name]
            held.append(name)
            fail("inputs")
        def check(self):
            events.append("source_check")
    monkeypatch.setattr(module, "RecoveryBundle", Bundle)
    monkeypatch.setattr(sys, "argv", [str(ENTRY), mode, "1" * 64, "9999999999"])
    result = module.main()
    captured = capsys.readouterr()
    assert events[-1] == "source_exit"
    legacy_preparation = schema == 1 and mode in {"prepare-launch", "recover-launch"}
    if legacy_preparation:
        assert "execution" not in events
    if fault == "none" and not legacy_preparation:
        assert result == 0 and captured.err == ""
        assert json.loads(captured.out) == {"files_replaced": True, "production_authority": False}
        assert events.index("execution") < events.index("import_exit") < events.index("source_exit")
    else:
        assert result == 78 and captured.out == ""
        assert "protected recovery unavailable" in captured.err


# The combined fixture reuses only the stdlib bootstrap. Its observations stand
# in for privileged host/provider facts, never the bundle, owner or transaction.
COMPOSITION_CHILD = COLD_BOOTSTRAP + r'''
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
facts = json.loads(fault)
native, cgroup = facts["native"], Path(facts["cgroup"])
mode, late = facts["mode"], facts.get("late", "")
preparation = mode in {"prepare-launch", "recover-launch"}
m.INPUT_ROOT = facts["inputs"]
events, exchanges, calls, publications = [], [], [], []
if facts.get("expired"):
    m.time.time = lambda: facts["expires_at"]
before = len(os.listdir("/proc/thread-self/fd"))
initial_path = tuple(sys.path)
original_imports = m.RecoveryBundle.imports
original_close = m.RecoveryBundle.close
original_hold = m.RecoveryBundle.hold_input

def finish(name):
    events.append(name)
    if late == name:
        raise OSError("fixture late failure: " + name)

def held(self, name, pin):
    original_hold(self, name, pin)
    events.append("input:" + name)
m.RecoveryBundle.hold_input = held

def source_close(self):
    original_close(self)
    assert self._closed
    finish("source_exit")
m.RecoveryBundle.close = source_close

@contextmanager
def imports(self):
    assert m.AUTH_SECONDS == 10.0 and self._deadline is not None
    with original_imports(self) as modules:
        assert set(modules) == m.MODULES and self._deadline is None
        events.append("cold_imports")
        a = modules["swan_fleet_assembly"]
        work = modules["swan_fleet_work"]
        install = modules["swan_fleet_install"]
        commission = modules["swan_fleet_commissioning"]
        groups = modules["swan_fleet_cgroups"]
        # This read only configures fixture observations. main still retains and
        # authenticates every schema-required input before the real operation.
        p = modules["swan_fleet_config"].decode_policy(
            Path(m.INPUT_ROOT, "new-policy.json").read_bytes())
        commission.INPUT_ROOT, commission.GATE_ROOT = m.INPUT_ROOT, p.state_root
        install._root_handle = lambda: (os.open(native,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW), native)
        install._root_owned = lambda info: info.st_uid == os.getuid() and info.st_gid == os.getgid()
        install._runtime = lambda profile: None
        install._current_interpreter = lambda fd: None
        a.ROOT_UID = os.getuid()
        a._root = lambda: None
        groups._ROOT = cgroup
        groups._open_anchor = lambda: os.open(cgroup,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
        groups._mount_id = lambda fd: 7
        groups._validate_mount = lambda fd: None
        groups._context = lambda: p.resources.context
        def group_stat(fd):
            info = os.fstat(fd)
            return os.stat_result((*info[:4], 0, 0, *info[6:]))
        groups._stat = group_stat
        a.resources.host_resources = lambda: a.resources.HostResources(
            p.resources.online_cpus, p.resources.siblings, p.resources.memory_bytes)
        os.getresuid = os.getresgid = lambda: (0, 0, 0)
        work.account._validate_proc = lambda fd: p.work.host_context
        work.service._namespace = lambda pid, name: {
            "mnt": p.work.host_context[1], "pid": p.work.host_context[2],
            "cgroup": p.work.cgroup_namespace, "user": (2, 3)}[name]
        work.service.launch._namespace = lambda name: (2, 3)
        work.pwd.getpwuid = lambda uid: SimpleNamespace(pw_name="u" + str(uid), pw_uid=uid, pw_gid=uid)
        os.getgrouplist = lambda name, gid: [gid]
        work.account.require_account_baseline = lambda *args, **kwargs: None
        work.subtree.require_subtree_baseline = lambda *args, **kwargs: None
        a.service.ListenerRegistry.require_idle = lambda *args: None
        a.service.ListenerRegistry.require_stopped = lambda *args: None
        a.activity.HostActivityGuard.require_idle = lambda *args: None
        a.default_daemon.DefaultDaemonGuard.require_idle = lambda *args: None

        def tool(subject, name, argv):
            subject._check()
            calls.append((name, argv))
            assert name == "ctl" and "show" in argv
            assert not any(arg in {"start", "stop", "restart"} for arg in argv)
            unit = argv[argv.index("show") + 1]
            if unit == commission.STAGED_UNIT:
                row = facts["unit_row"]
            elif unit in {role.unit for role in p.roles}:
                row = {"Id": unit, "LoadState": "loaded", "ActiveState": "inactive",
                    "SubState": "dead", "MainPID": "0", "ControlPID": "0",
                    "Job": "", "NeedDaemonReload": "no"}
            else:
                assert unit == work.UNIT, unit
                row = dict.fromkeys(work._FIELDS, "")
                row.update(Id=work.UNIT, LoadState="not-found", ActiveState="inactive",
                    SubState="dead", MainPID="0", ExecMainPID="0", Transient="no", NeedDaemonReload="no")
            return "".join(key + "=" + value + "\n" for key, value in row.items()).encode()
        work.WorkController._tool = tool

        def request(subject, method, endpoint, budget):
            budget.check()
            assert method == "GET", method
            calls.append((method, endpoint))
            row = facts["runner"]
            suffix = endpoint.removeprefix(a.labels_module.PREFIX)
            if suffix.startswith("?"):
                assert suffix.endswith("page=1"), suffix
                return {"total_count": 1, "runners": [json.loads(json.dumps(row))]}
            assert suffix == "/36", suffix
            return json.loads(json.dumps(row))
        a.GhLabelAPI.request = request

        if preparation:
            a.service._host_context = lambda cfg: p.work.host_context
            loaded_unit = facts["loaded_unit"].encode()
            def launch_tool(policy, argv, check, deadline):
                nonlocal loaded_unit
                check()
                calls.append(("launch", argv))
                assert argv[:3] == ("/usr/bin/systemctl", "--system", "--no-ask-password")
                installed = Path(native, commission.LAUNCH_UNIT_PATH.lstrip("/"))
                if argv[3:] == ("daemon-reload",):
                    if facts.get("reload_error"):
                        raise a.FleetUnavailable("fixture reload failure")
                    loaded_unit = installed.read_bytes()
                    check()
                    return b""
                assert argv[3] == "show"
                if argv[4] == commission.STAGED_UNIT:
                    row = facts["unit_row"]
                else:
                    assert argv[4] == commission.LAUNCH_UNIT
                    row = dict(facts["family_row"])
                    for key in ("ExecStartPre", "ExecStart"):
                        command = next(line.partition("=")[2].lstrip("+")
                            for line in loaded_unit.decode().splitlines() if line.startswith(key + "="))
                        row[key] = ("{ path=" + command.split()[0] + " ; argv[]=" + command
                            + " ; ignore_errors=no ; start_time=[n/a] ; stop_time=[n/a] ; "
                            "pid=0 ; code=(null) ; status=0/0 }")
                    if loaded_unit != installed.read_bytes():
                        row["NeedDaemonReload"] = "yes"
                fields = argv[-1].removeprefix("--property=").split(",")
                check()
                return "".join(key + "=" + row[key] + "\n" for key in fields).encode()
            commission._launch_tool = launch_tool
            def no_assembly(*args, **kwargs):
                raise AssertionError("narrow preparation constructed FleetAssembly")
            a.FleetAssembly.__init__ = no_assembly
            original_preparation = commission._launch_custody
            @contextmanager
            def launch_custody(*args, **kwargs):
                with original_preparation(*args, **kwargs) as custody:
                    events.append("preparation_enter")
                    yield custody
                finish("preparation_exit")
            commission._launch_custody = launch_custody

        required_inputs = {"old.tar", "old-policy.json", "new.tar", "new-policy.json"}
        if json.loads(self.scope)["commissioning"]["schema_version"] == 2:
            required_inputs |= {"old-launch.json", "new-launch.json",
                "old-launch.service", "new-launch.service"}
        original_exchange = commission._exchange_nodes
        def exchange(tree, left, right):
            assert all("input:" + name in events for name in required_inputs)
            # Actual kernel locks, not observations returned by a fake owner.
            with a.FleetGate(Path(p.state_root), owner_uid=os.getuid(),
                    transition_timeout=0.01) as other:
                try:
                    lease = other._lease(exclusive=False)
                except a.FleetBusy:
                    pass
                else:
                    lease.close()
                    raise AssertionError("maintenance did not exclude shared work")
                try:
                    reservation = a.lifecycle.CoordinatorOwnership(other)
                except a.FleetUnavailable:
                    pass
                else:
                    reservation.close()
                    raise AssertionError("coordinator ownership not retained")
            original_exchange(tree, left, right)
            exchanges.append(left)
            if len(exchanges) == facts.get("stop_after"):
                sys.stderr.write("fixture interrupted after exchange " + str(len(exchanges)) + "\n")
                sys.stderr.flush()
                os._exit(91)
        commission._exchange_nodes = exchange

        original_compare = install.verify_installation
        def compare(*args, **kwargs):
            result = original_compare(*args, **kwargs)
            assert result["installed_files_match"] is True
            finish("comparison")
            return result
        install.verify_installation = compare
        original_maintenance = a.FleetAssembly.maintenance
        @contextmanager
        def maintenance(owner, **kwargs):
            with original_maintenance(owner, **kwargs) as window:
                assert 0 < window._deadline - window._mono <= 180
                events.append("maintenance_enter")
                yield window
            assert window._closed and owner._maintenance is None
            finish("maintenance_exit")
        a.FleetAssembly.maintenance = maintenance
        original_owner_close = a.FleetAssembly.close
        def owner_close(owner):
            original_owner_close(owner)
            assert owner._closed
            finish("owner_exit")
        a.FleetAssembly.close = owner_close
        yield modules
    assert not m._local_names()
    finish("import_exit")
@contextmanager
def diagnosed_imports(self):
    import traceback
    try:
        with imports(self) as modules:
            yield modules
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise
m.RecoveryBundle.imports = diagnosed_imports

class Output:
    def write(self, raw):
        # Observe, never prevent, attempted publication: main catches exceptions.
        publications.append((list(events), len(os.listdir("/proc/thread-self/fd")),
            m._local_names(), tuple(sys.path)))
        events.append("publish")
        return original_stdout.write(raw)
    def flush(self):
        original_stdout.flush()

original_stdout = sys.stdout
sys.stdout = Output()
sys.argv = [entry, mode, pin, str(facts["expires_at"])]
result = m.main()
sys.stdout = original_stdout
# Assert outside main's exception handler, so the observer cannot manufacture a
# successful denial by throwing before forwarding premature output.
expected = (["preparation_exit", "import_exit", "source_exit"] if preparation else
    ["comparison", "maintenance_exit", "owner_exit", "import_exit", "source_exit"])
for at_write, descriptor_count, local_names, path in publications:
    assert [name for name in at_write if name in expected] == expected, at_write
    assert descriptor_count == before and not local_names and path == initial_path
assert len(os.listdir("/proc/thread-self/fd")) == before
assert not m._local_names() and tuple(sys.path) == initial_path
sys.stderr.write("fixture receipt: " + json.dumps({
    "events": events, "exchanges": exchanges, "calls": len(calls), "pid": os.getpid()}) + "\n")
sys.stderr.flush()
raise SystemExit(result)
'''

"""Cold bootstrap and owned file fixtures; privileged positives remain seams."""

import hashlib
import errno
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import swan_fleet_broker as broker

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux broker bootstrap")
REPO = Path(__file__).resolve().parents[2]


def digest(raw): return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / "broker"
    root.mkdir(mode=0o700)
    files = {}
    for name in broker.FILES:
        target = root / name
        shutil.copyfile(REPO / "scripts" / name, target)
        target.chmod(0o600)
        files[name] = digest(target.read_bytes())
    python = tmp_path / "python"
    python.write_bytes(b"\x7fELFsynthetic-reviewed-interpreter")
    python.chmod(0o755)
    manifest = tmp_path / "bootstrap.json"
    value = {"schema_version": 2, "source_commit": "1" * 40,
        "policy_sha256": "a" * 64, "python_sha256": digest(python.read_bytes()),
        "python_profile": "system-usr-3.12", "files": files}
    manifest.write_text(json.dumps(value))
    manifest.chmod(0o600)
    monkeypatch.setattr(broker, "BROKER_ROOT", str(root))
    monkeypatch.setattr(broker, "MANIFEST_PATH", str(manifest))
    monkeypatch.setattr(broker, "PYTHON_PATH", str(python))
    monkeypatch.setattr(broker, "_runtime", lambda *args: None)
    monkeypatch.setattr(broker, "_cold_cache", lambda: None)
    monkeypatch.setattr(broker, "_interpreter", lambda fd: None)
    original = os.fstat
    ambient = os.stat("/tmp")
    class RootInfo:
        st_uid = st_gid = 0
        def __init__(self, info):
            shared = (info.st_dev, info.st_ino) == (ambient.st_dev, ambient.st_ino)
            self.info = ambient if shared else info
            self.st_mode = (info.st_mode & ~0o7777) | 0o755 if shared else info.st_mode
        def __getattr__(self, key): return getattr(self.info, key)
    monkeypatch.setattr(broker, "_stat", lambda fd: RootInfo(original(fd)))
    return root, manifest, value


def test_source_entry_is_denied_before_any_fleet_import():
    result = subprocess.run([sys.executable, "-I", "-B", "-S",
        str(REPO / "scripts/swan_fleet_broker.py")], capture_output=True, timeout=5)
    assert result.returncode == 78 and result.stdout == b""
    assert json.loads(result.stderr) == {
        "ok": False, "error": "BrokerUnavailable", "phase": "bootstrap"}


@pytest.mark.parametrize("fault,phase", [
    ("enter", "bootstrap"), ("imports", "bootstrap"),
    ("policy", "policy"), ("custody", "policy"),
    ("server_enter", "server"), ("run", "server"),
    ("server_exit", "server"), ("cleanup", "cleanup"),
    ("imports_exit", "cleanup"), ("bundle_exit", "cleanup"),
    (None, None),
])
def test_service_failure_phase_is_bounded_and_cleanup_retained(
    monkeypatch, capsys, fault, phase,
):
    events = []
    def fail(where):
        events.append(where)
        if fault == where:
            raise RuntimeError("private-policy secret-token /private/path")
    class Bundle:
        policy_sha256 = "a" * 64
        checks = 0
        def __enter__(self):
            fail("enter")
            return self
        def __exit__(self, *args):
            fail("bundle_exit")
        @contextmanager
        def imports(self):
            fail("imports")
            try:
                yield {
                    "swan_fleet_config": SimpleNamespace(load_policy=load),
                    "swan_fleet_server": SimpleNamespace(FleetServer=Owner),
                }
            finally:
                fail("imports_exit")
        def check(self):
            self.checks += 1
            fail("custody" if self.checks == 1 else "cleanup")
    class Owner:
        def __init__(self, policy, *, source_check):
            pass
        def __enter__(self):
            fail("server_enter")
            return self
        def __exit__(self, *args):
            fail("server_exit")
        def request_stop(self):
            pass
        def run(self):
            fail("run")
    def load(pin):
        fail("policy")
        return object()
    monkeypatch.setattr(broker, "Bundle", Bundle)
    monkeypatch.setattr(broker.sys, "argv", [broker.BROKER_ROOT + "/swan_fleet_broker.py"])
    monkeypatch.setattr(broker.signal, "signal", lambda *args: None)
    assert broker.main() == (0 if fault is None else 78)
    captured = capsys.readouterr()
    assert captured.out == ""
    if fault is None:
        assert captured.err == ""
    else:
        assert json.loads(captured.err) == {
            "ok": False, "error": "BrokerUnavailable", "phase": phase}
        assert "private-policy" not in captured.err
    if fault != "enter":
        assert events[-1] == "bundle_exit"
    if fault in {"run", "server_exit", "cleanup", "imports_exit", "bundle_exit", None}:
        assert "server_exit" in events


def test_service_failed_diagnostic_does_not_change_denial(monkeypatch):
    class BrokenStderr:
        def write(self, value):
            raise OSError("unavailable diagnostic sink")
    def denied_bundle():
        raise RuntimeError("private bootstrap detail")
    monkeypatch.setattr(broker, "Bundle", denied_bundle)
    monkeypatch.setattr(broker.sys, "argv", [broker.BROKER_ROOT + "/swan_fleet_broker.py"])
    monkeypatch.setattr(broker.sys, "stderr", BrokenStderr())
    assert broker.main() == 78


@pytest.mark.parametrize("change", ["none", "operator_status", "operator_work", "path", "argv", "uid", "gid", "namespace", "thread"])
def test_fixed_runtime_context_in_isolated_child(change):
    child = r'''
import importlib.util, os, sys, types
source, change = sys.argv[1:]
spec = importlib.util.spec_from_file_location("runtime_bootstrap", source)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
# Installed/root/init namespace and interpreter layout are explicit synthetic positives.
# The fixture launcher is the test interpreter, not an installed broker claim.
sys.executable, sys.prefix, reviewed_path = m._python_layout("system-usr-3.12")
sys.base_prefix = sys.prefix
sys.path[:] = reviewed_path
m.__file__ = m.BROKER_ROOT + "/swan_fleet_broker.py"
sys.argv = [m.__file__]
m.os.getresuid = m.os.getresgid = lambda: (0, 0, 0)
original_stat = os.stat
m.os.stat = lambda p: original_stat(p.replace("/proc/1/", "/proc/thread-self/"))
if change == "operator_status": sys.argv.extend(["operator", "status"])
elif change == "operator_work": sys.argv.extend(["operator", "work", "--", "/usr/bin/true"])
elif change == "path": sys.path.append("/unreviewed")
elif change == "argv": sys.argv[0] = "-c"
elif change == "uid": m.os.getresuid = lambda: (1000, 0, 0)
elif change == "gid": m.os.getresgid = lambda: (0, 0, 1000)
elif change == "namespace":
    m.os.stat = lambda p: types.SimpleNamespace(st_dev=-1, st_ino=-1) if p == "/proc/1/ns/mnt" else original_stat(p.replace("/proc/1/", "/proc/thread-self/"))
elif change == "thread": m.threading.current_thread = lambda: object()
try:
    m._runtime()
except m.BootstrapUnavailable:
    assert change not in {"none", "operator_status", "operator_work"}
else:
    assert change in {"none", "operator_status", "operator_work"}, change
'''
    result = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", child,
        str(REPO / "scripts/swan_fleet_broker.py"), change], capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize("profile,prefix", [("system-usr-3.12", "/usr"),
    ("cmodels-opt-3.12", "/opt/cmodels-python-3.12"),
    ("cmodels-opt-3.12.14", "/opt/cmodels-python-3.12.14")])
@pytest.mark.parametrize("fault", ["none", "mismatch", "alias", "base_prefix", "path", "minor"])
def test_explicit_runtime_profiles_in_isolated_child(profile, prefix, fault):
    child = r'''
import importlib.util, os, sys
source, profile, prefix, fault = sys.argv[1:]
spec = importlib.util.spec_from_file_location("runtime_profiles", source)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
# Root/installed/context positives are seams; profile matching executes real code.
m.__file__ = m.BROKER_ROOT + "/swan_fleet_broker.py"
sys.argv = [m.__file__]
sys.executable = prefix + "/bin/python3.12"
sys.prefix = sys.base_prefix = prefix
sys.path[:] = [prefix + "/lib/python312.zip", prefix + "/lib/python3.12", prefix + "/lib/python3.12/lib-dynload"]
m.os.getresuid = m.os.getresgid = lambda: (0, 0, 0)
original_stat = os.stat
m.os.stat = lambda p: original_stat(p.replace("/proc/1/", "/proc/thread-self/"))
selected = profile
if fault == "mismatch": selected = "system-usr-3.12" if profile != "system-usr-3.12" else "cmodels-opt-3.12"
elif fault == "alias": sys.executable = prefix + "/bin/python3"
elif fault == "base_prefix": sys.base_prefix += "/unreviewed"
elif fault == "path": sys.path.append("/unreviewed")
elif fault == "minor": sys.version_info = (3, 14)
try:
    m._runtime(selected)
    m._runtime()
except m.BootstrapUnavailable:
    assert fault != "none", (profile, fault)
else:
    assert fault == "none", (profile, fault)
'''
    result = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", child,
        str(REPO / "scripts/swan_fleet_broker.py"), profile, prefix, fault], capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr.decode()


def test_exact_file_set_matches_current_static_closure_and_keeps_runner_directory_separate():
    from python_source_closure import resolve_python_source_closure
    import swan_fleet_launch as launch
    paths = resolve_python_source_closure(REPO, ["scripts/swan_fleet_config.py",
        "scripts/swan_fleet_server.py", "scripts/swan_fleet_operator.py"])
    assert broker.MODULES == frozenset(path.stem for path in paths)
    assert broker.FILES == {"swan_fleet_broker.py", *(path.name for path in paths)}
    assert broker.BROKER_ROOT != launch.HELPER_ROOT and len(launch.HELPERS) == 8
    assert "swan_fleet_broker.py" not in launch.HELPERS


def test_complete_protected_bundle_retains_checked_bytes_and_closes_descriptors(release):
    before = len(os.listdir("/proc/thread-self/fd"))
    with broker.Bundle() as bundle:
        assert bundle.policy_sha256 == "a" * 64 and bundle.source_commit == "1" * 40
        assert set(bundle.sources) == broker.MODULES
        bundle.check()
        for name, data in bundle.sources.items():
            assert data == (release[0] / (name + ".py")).read_bytes()
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("profile", ["system-usr-3.12", "cmodels-opt-3.12", "cmodels-opt-3.12.14"])
def test_bundle_rechecks_the_selected_profile_after_manifest_read(release, monkeypatch, profile):
    _root, manifest, value = release
    value["python_profile"] = profile
    manifest.write_text(json.dumps(value))
    original = broker._python_layout
    # Storage/privilege positives use the same real held fixture executable.
    monkeypatch.setattr(broker, "_python_layout", lambda name: (broker.PYTHON_PATH, *original(name)[1:]))
    calls = []
    monkeypatch.setattr(broker, "_runtime", lambda selected=None: calls.append(selected))
    with broker.Bundle() as bundle:
        assert bundle.python_profile == profile
        bundle.check()
    assert calls[0] is None and len(calls) >= 4 and set(calls[1:]) == {profile}


@pytest.mark.parametrize("fault", ["legacy", "missing", "unknown", "null", "bool", "array"])
def test_bad_manifest_profile_is_not_implicitly_upgraded(release, fault):
    _root, manifest, value = release
    if fault == "legacy": value["schema_version"] = 1
    elif fault == "missing": del value["python_profile"]
    else: value["python_profile"] = {"unknown":"auto", "null":None, "bool":True, "array":[]}[fault]
    manifest.write_text(json.dumps(value))
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(broker.BootstrapUnavailable): broker.Bundle()
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("change", ["extra", "missing", "symlink", "hardlink", "mode", "digest", "policy_pin", "version"])
def test_bad_bundle_never_imports_source_or_leaks_descriptors(release, change):
    root, manifest, value = release
    target = root / "swan_fleet_gate.py"
    if change == "extra": (root / "unreviewed.py").write_text("raise RuntimeError('must not run')")
    elif change == "missing": target.unlink()
    elif change == "symlink":
        moved = root.parent / "gate.py"
        target.rename(moved)
        target.symlink_to(moved)
    elif change == "hardlink": os.link(target, root.parent / "alias.py")
    elif change == "mode": target.chmod(0o666)
    elif change == "digest": value["files"][target.name] = "f" * 64
    elif change == "policy_pin": value["policy_sha256"] = "invalid"
    else: value["schema_version"] = True
    manifest.write_text(json.dumps(value))
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(broker.BootstrapUnavailable): broker.Bundle()
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("change", ["source", "manifest", "replace", "directory", "inheritable"])
def test_late_custody_loss_denies_without_reloading(release, change):
    root, manifest, _ = release
    with broker.Bundle() as bundle:
        target = root / "swan_fleet_gate.py"
        if change == "source": target.write_bytes(target.read_bytes() + b"\n")
        elif change == "manifest": manifest.write_bytes(manifest.read_bytes() + b" ")
        elif change == "replace":
            replacement = root.parent / "replacement"
            replacement.write_bytes(target.read_bytes())
            replacement.chmod(0o600)
            os.replace(replacement, target)
        elif change == "directory": root.rename(root.with_name("moved"))
        else: os.set_inheritable(bundle._nodes[str(target)].fd, True)
        with pytest.raises(broker.BootstrapUnavailable): bundle.check()


@pytest.mark.parametrize("limit", ["MAX_MANIFEST_BYTES", "MAX_FILE_BYTES", "MAX_SOURCE_BYTES", "MAX_PYTHON_BYTES"])
def test_actual_inclusive_byte_limits(release, monkeypatch, limit):
    root, manifest, _ = release
    sizes = [path.stat().st_size for path in root.iterdir()]
    bound = {"MAX_MANIFEST_BYTES": manifest.stat().st_size, "MAX_FILE_BYTES": max(sizes),
        "MAX_SOURCE_BYTES": sum(sizes), "MAX_PYTHON_BYTES": Path(broker.PYTHON_PATH).stat().st_size}[limit]
    monkeypatch.setattr(broker, limit, bound)
    with broker.Bundle() as bundle: bundle.check()
    monkeypatch.setattr(broker, limit, bound - 1)
    with pytest.raises(broker.BootstrapUnavailable): broker.Bundle()


@pytest.mark.parametrize("raw", [b"", b"[]", b"null", b"\xff", b'{"schema_version":1,"schema_version":1}',
    b'{"schema_version":1.0}', b'{"schema_version":NaN}', b'{"schema_version":Infinity}',
    b"[" * 1100 + b"]" * 1100])
def test_malformed_manifest_denies_without_descriptor_leaks(release, raw):
    release[1].write_bytes(raw)
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(broker.BootstrapUnavailable): broker.Bundle()
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("failure", ["acl", "acl_unknown", "uid", "gid", "clock", "python_digest"])
def test_unknown_protection_and_expired_startup_deny(release, monkeypatch, failure):
    original = broker._stat
    if failure in {"acl", "acl_unknown"}:
        def acl(*args):
            if failure == "acl_unknown": raise OSError(errno.EACCES, "unreadable")
            return b"present"
        monkeypatch.setattr(os, "getxattr", acl)
    elif failure in {"uid", "gid"}:
        class Changed:
            def __init__(self, info): self.info = info
            def __getattr__(self, key):
                return 1000 if key == "st_" + failure else getattr(self.info, key)
        monkeypatch.setattr(broker, "_stat", lambda fd: Changed(original(fd)))
    elif failure == "clock": monkeypatch.setattr(broker, "STARTUP_SECONDS", 0)
    else:
        value = release[2]
        value["python_sha256"] = "f" * 64
        release[1].write_text(json.dumps(value))
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(broker.BootstrapUnavailable): broker.Bundle()
    assert len(os.listdir("/proc/thread-self/fd")) == before


def test_actual_current_elf_identity_is_not_a_digest_only_check(tmp_path):
    with open("/proc/thread-self/exe", "rb") as current:
        broker._interpreter(current.fileno())
    other = tmp_path / "other"
    other.write_bytes(b"\x7fELFdifferent-file")
    with other.open("rb") as held, pytest.raises(broker.BootstrapUnavailable):
        broker._interpreter(held.fileno())


@pytest.mark.parametrize("change", ["python", "pid", "pin", "sources", "hooks", "finder", "closed", "argv",
    "python_profile", "prefix"])
def test_retained_process_and_source_context_must_remain_original(release, monkeypatch, change):
    with broker.Bundle() as bundle:
        if change == "python": Path(broker.PYTHON_PATH).write_bytes(b"\x7fELFchanged")
        elif change == "pid": monkeypatch.setattr(os, "getpid", lambda: -1)
        elif change == "pin": bundle.policy_sha256 = "b" * 64
        elif change == "sources": bundle.sources = dict(bundle.sources)
        elif change == "hooks": monkeypatch.setattr(sys, "path_hooks", [])
        elif change == "finder": monkeypatch.setattr(sys, "meta_path", [])
        elif change == "argv": monkeypatch.setattr(sys, "argv", ["changed", "operator", "status"])
        elif change == "python_profile": bundle.python_profile = "cmodels-opt-3.12"
        elif change == "prefix": monkeypatch.setitem(broker.PYTHON_PREFIXES, "system-usr-3.12", "/unreviewed")
        else: bundle.close()
        with pytest.raises(broker.BootstrapUnavailable): bundle.check()


@pytest.mark.parametrize("mode", ["success", "no_reread", "preloaded", "preloaded_reader",
    "reload", "sys_path", "module", "reader_module", "reader_cached_child", "source", "unknown"])
def test_real_closure_in_a_fresh_isolated_process(release, tmp_path, mode):
    root, manifest, _ = release
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "swan_fleet_gate.py").write_text("raise RuntimeError('shadow executed')")
    (shadow / "json.py").write_text("raise RuntimeError('stdlib shadow executed')")
    child = r'''
import importlib, importlib.util, os, pathlib, sys, types
source, root, manifest, python, mode = sys.argv[1:]
spec = importlib.util.spec_from_file_location("checked_bootstrap", source)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
m.BROKER_ROOT, m.MANIFEST_PATH, m.PYTHON_PATH = root, manifest, python
# Explicit root/interpreter/metadata seams; cache/import/source checks are real.
m._runtime = lambda *args: None
m._interpreter = lambda fd: None
original, ambient = os.fstat, os.stat("/tmp")
class RootInfo:
    st_uid = st_gid = 0
    def __init__(self, info):
        shared = (info.st_dev, info.st_ino) == (ambient.st_dev, ambient.st_ino)
        self.info = ambient if shared else info
        self.st_mode = (info.st_mode & ~0o7777) | 0o755 if shared else info.st_mode
    def __getattr__(self, key): return getattr(self.info, key)
m._stat = lambda fd: RootInfo(original(fd))
assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
assert root not in sys.path
before = len(os.listdir("/proc/thread-self/fd"))
original_meta = tuple(sys.meta_path)
denied = reached = False
reader_name = "build_english_judge_conversion_review_source_closure"
preloaded = mode in {"preloaded", "preloaded_reader"}
if preloaded:
    imposter_name = reader_name if mode == "preloaded_reader" else "swan_fleet_gate"
    imposter = types.ModuleType(imposter_name)
    sys.modules[imposter_name] = imposter
try:
    with m.Bundle() as b:
        if mode == "no_reread":
            def reread(*a): raise AssertionError("source bytes reread after snapshot")
            b._read = reread
        with b.imports() as modules:
            reached = True
            assert len(modules) == 28 and set(modules) == m.MODULES
            assert modules["swan_fleet_server"].FleetServer.__module__ == "swan_fleet_server"
            assert modules["swan_fleet_config"].assembly is modules["swan_fleet_assembly"]
            for name, module in modules.items():
                assert isinstance(module.__loader__, m._Loader)
                assert module.__file__ == root + "/" + name + ".py"
            if mode == "reload": importlib.reload(modules["swan_fleet_gate"])
            elif mode == "sys_path": sys.path.append(root)
            elif mode == "module": sys.modules["swan_fleet_gate"] = types.ModuleType("foreign")
            elif mode == "reader_module": sys.modules[reader_name] = types.ModuleType("foreign")
            elif mode == "reader_cached_child": sys.modules[reader_name + ".unreviewed"] = types.ModuleType("foreign")
            elif mode == "source":
                path = pathlib.Path(root) / "swan_fleet_gate.py"
                path.write_bytes(path.read_bytes() + b"\n")
            elif mode == "unknown": importlib.import_module("swan_fleet_unreviewed")
            b.check()
except m.BootstrapUnavailable:
    denied = True
assert denied == (mode not in {"success", "no_reread"}), (mode, denied)
assert reached == (not preloaded), (mode, reached)
assert tuple(sys.meta_path) == original_meta
assert len(os.listdir("/proc/thread-self/fd")) == before
if preloaded: assert sys.modules[imposter_name] is imposter
elif mode == "module": assert sys.modules["swan_fleet_gate"].__name__ == "foreign"
elif mode == "reader_module": assert sys.modules[reader_name].__name__ == "foreign"
elif mode == "reader_cached_child": assert sys.modules[reader_name + ".unreviewed"].__name__ == "foreign"
else: assert not (set(m.MODULES) & set(sys.modules))
assert not list(pathlib.Path(root).glob("__pycache__"))
print("cold closure check passed", mode)
'''
    result = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", child,
        str(REPO / "scripts/swan_fleet_broker.py"), str(root), str(manifest),
        broker.PYTHON_PATH, mode], cwd=shadow, env={**os.environ, "PYTHONPATH": str(shadow)},
        capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr.decode()
    assert result.stdout == f"cold closure check passed {mode}\n".encode()

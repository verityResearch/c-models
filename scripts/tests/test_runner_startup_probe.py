"""Trusted small subprocess fixtures; no root execution or payload extraction."""

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest


SOURCE = Path(__file__).parents[1] / "audits/probe_runner_startup.py"
spec = importlib.util.spec_from_file_location("runner_startup_probe", SOURCE)
assert spec and spec.loader
probe = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = probe
spec.loader.exec_module(probe)


ROOT = Path("/var/lib/c-models-runner-probe.fixture")
TOP = (".env", ".path", "bin", "config.sh", "externals", "run.sh")


def test_private_profile_plan_is_inert(monkeypatch, capsys):
    monkeypatch.setattr(probe, 'execute_probe', lambda *_a, **_k: pytest.fail('runtime'))
    assert probe.main(['--private-diagnostics']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['private_diagnostics'] is True
    assert plan['runtime_file_bytes'] == 2199023255552
    assert plan['private_diagnostic_tmpfs_bytes'] == 4 * 1024**2


@pytest.mark.parametrize('value', [1, None, 'true'])
def test_private_profile_flag_is_typed_before_host_reads(monkeypatch, value):
    monkeypatch.setattr(probe, 'host_identity', lambda: pytest.fail('host'))
    with pytest.raises(probe.ProbeUnavailable):
        probe.execute_probe('a' * 40, Path('/unused'), execute=True, private_diagnostics=value)


def test_private_profile_refuses_trace_before_host_reads(monkeypatch):
    monkeypatch.setattr(probe, 'host_identity', lambda: pytest.fail('host'))
    with pytest.raises(probe.ProbeUnavailable):
        probe.execute_probe('a' * 40, Path('/unused'), execute=True,
                            private_diagnostics=True, trace_listener=True)


@pytest.mark.parametrize('phase', ['inspect', 'node-version', 'listener-version'])
def test_private_runtime_has_no_host_writable_diagnostics(phase):
    command = probe.runtime_command(ROOT, TOP, phase, private_diagnostics=True)
    assert str(ROOT / 'diagnostics') not in command
    at = command.index('/runner/_diag')
    assert command[at - 5:at + 1] == ['--size', '4194304', '--perms', '1777', '--tmpfs', '/runner/_diag']
    assert '--bind' not in command
    for name in probe.PRIVATE_HELPERS:
        assert ['--ro-bind', str(ROOT / (name + '.py')), '/fixture/' + name + '.py'] == command[command.index(str(ROOT / (name + '.py'))) - 1:command.index(str(ROOT / (name + '.py'))) + 2]
    if phase == 'listener-version':
        assert command[-6:-1] == ['/usr/bin/python3.12', '-I', '-B', '-S', '-c']
        assert command[-1] == probe.PRIVATE_SUPERVISOR_LOADER


def test_private_limits_do_not_change_default(monkeypatch):
    observed = []
    monkeypatch.setattr(probe.resource, 'setrlimit', lambda kind, bound: observed.append((kind, bound)))
    probe._private_limits()
    assert (probe.resource.RLIMIT_FSIZE, (2199023255552, 2199023255552)) in observed
    observed.clear()
    probe._limits()
    assert (probe.resource.RLIMIT_FSIZE, (536870912, 536870912)) in observed


def private_envelope():
    import base64
    data = b'Runner diagnostic\n'
    return {'authority': 'listener_supervision_and_export_not_startup',
            'observation': {'authority': 'listener_supervision_not_startup', 'returncode': 0,
                'observation_error': None, 'cleanup_error': None, 'cleanup_passed': True,
                'adopted_children_reaped': 0, 'output_bytes': 8,
                'output_base64': base64.b64encode(b'2.337.0\n').decode()},
            'diagnostics': {'authority': 'diagnostic_export_not_startup', 'total_bytes': len(data),
                'files': [{'name': 'Runner_test.log', 'bytes': len(data),
                    'base64': base64.b64encode(data).decode(), 'sha256': hashlib.sha256(data).hexdigest()}]},
            'export_error': None}


def test_private_supervisor_envelope_accepts_exact_evidence():
    probe.validate_private_envelope(private_envelope())


@pytest.mark.parametrize('fault', ['exit', 'bool_exit', 'cleanup', 'observation', 'export', 'empty', 'hash', 'base64', 'size', 'name', 'extra', 'duplicate'])
def test_private_supervisor_envelope_refuses_bad_evidence(fault):
    value = private_envelope()
    if fault == 'exit': value['observation']['returncode'] = 153
    elif fault == 'bool_exit': value['observation']['returncode'] = False
    elif fault == 'cleanup': value['observation']['cleanup_passed'] = False
    elif fault == 'observation': value['observation']['observation_error'] = 'timeout'
    elif fault == 'export': value['export_error'] = 'ExportRejected'
    elif fault == 'empty': value['diagnostics']['files'] = []
    elif fault == 'hash': value['diagnostics']['files'][0]['sha256'] = '0' * 64
    elif fault == 'base64': value['diagnostics']['files'][0]['base64'] += '\n'
    elif fault == 'size': value['diagnostics']['total_bytes'] += 1
    elif fault == 'name': value['diagnostics']['files'][0]['name'] = '../Runner_test.log'
    elif fault == 'extra': value['extra'] = True
    else: value['diagnostics']['files'] *= 2
    with pytest.raises(probe.ProbeUnavailable):
        probe.validate_private_envelope(value)


@pytest.mark.parametrize('phase,private', [('extract', False), ('inspect', False), ('node-version', False),
    ('listener-version', False), ('listener-trace', False), ('private-inspect', True),
    ('private-node-version', True), ('private-listener-version', True)])
def test_private_file_allowance_routes_only_selected_runtime(tmp_path, monkeypatch, phase, private):
    def run(command, **kwargs):
        assert kwargs.get('private_runtime', False) is private
        assert kwargs['trace_pipe'] is (phase == 'listener-trace')
        return subprocess.CompletedProcess(command, 0, b'')
    monkeypatch.setattr(probe, 'run_bounded', run)
    probe.Commands(tmp_path).run(phase, ['/unused'])


def test_private_helper_copy_is_exact_exclusive_and_readable(tmp_path):
    blobs = {'scripts/' + name + '.py': b'# reviewed\n' for name in probe.PRIVATE_HELPERS}
    identities = probe._prepare_private_helpers(tmp_path, blobs)
    for name in probe.PRIVATE_HELPERS:
        path = tmp_path / (name + '.py')
        assert path.read_bytes() == b'# reviewed\n'
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
        assert identities[name]['ino'] == path.stat().st_ino
    with pytest.raises(FileExistsError):
        probe._prepare_private_helpers(tmp_path, blobs)


@pytest.mark.parametrize('raw', [b'{"x":0,"x":1}', b'{"x":NaN}', b'[]', b' ' * (512 * 1024 + 2)])
def test_private_json_refuses_ambiguous_or_oversized_output(raw):
    with pytest.raises(probe.ProbeUnavailable):
        probe._private_envelope_json(raw)


def private_inspection():
    host, value = observation()
    value['limits'] = value['limits'].replace('536870912', str(probe.PRIVATE_FILE_BYTES))
    value['diag_identity'] = {'dev': 90, 'ino': 1, 'uid': 0, 'gid': 0, 'mode': 0o1777}
    host['helper_identities'] = {name: {'dev': 1, 'ino': index + 100, 'uid': 0, 'gid': 0, 'mode': 0o644}
                                 for index, name in enumerate(probe.PRIVATE_HELPERS)}
    value['helper_identities'] = dict(host['helper_identities'])
    value['tmpfs'].update({'/runner/_diag': {'type': 0x01021994, 'bytes': 4 * 1024**2},
                           '/fixture': {'type': 0x01021994, 'bytes': 1024**2}})
    value['mountinfo'] = value['mountinfo'].replace('/runner/_diag rw - ext4 /dev/fixture rw', '/runner/_diag rw - tmpfs tmpfs rw')
    value['mountinfo'] += '\n200 0 0:4 / /fixture ro - tmpfs tmpfs ro'
    for number, name in enumerate(probe.PRIVATE_HELPERS):
        value['mountinfo'] += f'\n{201 + number} 0 0:5 / /fixture/{name}.py ro - ext4 /dev/fixture ro'
    return host, value


def test_private_inspection_requires_new_storage_and_same_old_guards():
    host, value = private_inspection()
    probe.validate_inspection(value, host, TOP, private_diagnostics=True)


@pytest.mark.parametrize('fault', ['limit', 'diag_mode', 'diag_uid', 'diag_size', 'diag_type',
    'helper_identity', 'helper_rw', 'helper_missing', 'fixture_type', 'fixture_size', 'network'])
def test_private_inspection_refuses_storage_or_baseline_drift(fault):
    host, value = private_inspection()
    if fault == 'limit': value['limits'] = value['limits'].replace(str(probe.PRIVATE_FILE_BYTES), '536870912')
    elif fault == 'diag_mode': value['diag_identity']['mode'] = 0o777
    elif fault == 'diag_uid': value['diag_identity']['uid'] = 65534
    elif fault == 'diag_size': value['tmpfs']['/runner/_diag']['bytes'] += 4096
    elif fault == 'diag_type': value['mountinfo'] = value['mountinfo'].replace('/runner/_diag rw - tmpfs', '/runner/_diag rw - ext4')
    elif fault == 'helper_identity': value['helper_identities'] = {}
    elif fault == 'helper_rw': value['mountinfo'] = value['mountinfo'].replace('/fixture/runner_diagnostic_export.py ro', '/fixture/runner_diagnostic_export.py rw')
    elif fault == 'helper_missing': value['mountinfo'] = value['mountinfo'].split('\n201 ')[0]
    elif fault == 'fixture_type': value['tmpfs']['/fixture']['type'] = 0
    elif fault == 'fixture_size': value['tmpfs']['/fixture']['bytes'] += 4096
    else: value['net_route'] += '\nroute'
    with pytest.raises(probe.ProbeUnavailable):
        probe.validate_inspection(value, host, TOP, private_diagnostics=True)


@pytest.mark.parametrize('fault', [None, 'helper', 'inspect', 'node', 'listener', 'envelope', 'postflight'])
def test_private_lifecycle_keeps_postflight_and_original_envelope(lifecycle, monkeypatch, fault):
    monkeypatch.setattr(probe, '_private_tool', lambda: None)
    monkeypatch.setattr(probe, 'verified_sources', lambda _sha: {
        'scripts/' + name + '.py': b'# verified test helper\n' for name in probe.PRIVATE_HELPERS})
    monkeypatch.setattr(probe, 'validate_inspection', lambda *_args, **_kwargs: None)
    base_run = probe.Commands.run
    envelope = private_envelope()
    if fault == 'envelope':
        envelope['observation']['returncode'] = 153
    if fault == 'helper':
        monkeypatch.setattr(probe, '_prepare_private_helpers', lambda *_a: (_ for _ in ()).throw(ValueError('helper')))
    if fault == 'postflight':
        lifecycle.fail_postflight = True
    def run(self, phase, command, **kwargs):
        if phase.startswith('private-'):
            lifecycle.calls.append(phase)
            if phase == {'inspect': 'private-inspect', 'node': 'private-node-version', 'listener': 'private-listener-version'}.get(fault):
                raise probe.CommandFailure('private runtime fault', b'partial')
            return {'private-inspect': b'{}', 'private-node-version': b'v20.20.2\n',
                    'private-listener-version': json.dumps(envelope).encode()}[phase]
        return base_run(self, phase, command, **kwargs)
    monkeypatch.setattr(probe.Commands, 'run', run)
    report = probe.execute_probe('a' * 40, lifecycle.archive, execute=True, private_diagnostics=True)
    assert report['passed'] is (fault is None)
    assert report['postflight_passed'] is (fault != 'postflight')
    assert lifecycle.calls.count('diagnose') == 2
    assert not (lifecycle.root / 'diagnostics').exists()
    if fault == 'envelope':
        assert report['supervisor']['observation']['returncode'] == 153
        assert json.loads((lifecycle.root / 'private-supervisor-envelope.json').read_text()) == envelope


def test_private_runtime_actual_child_limit_without_host_writes():
    command = [sys.executable, '-I', '-S', '-c', 'import resource; print(resource.getrlimit(resource.RLIMIT_FSIZE))']
    result = probe.run_bounded(command, env={}, timeout=2, private_runtime=True)
    assert result.stdout == b'(2199023255552, 2199023255552)\n'


@pytest.mark.parametrize('fault', [None, 'owner', 'mode', 'hardlink', 'oversize'])
def test_private_loader_bounded_explicit_modules_synthetic_metadata(tmp_path, monkeypatch, fault):
    import io
    helpers = tmp_path / 'helpers'
    helpers.mkdir()
    diagnostics = tmp_path / 'diag'
    diagnostics.mkdir()
    (helpers / 'runner_diagnostic_export.py').write_bytes(b'MARKER = 42\n')
    (helpers / 'runner_startup_supervisor.py').write_bytes(
        b'from runner_diagnostic_export import MARKER\ndef supervise_and_export(fd):\n    return {"marker": MARKER}\n')
    original_open, original_stat = os.open, os.fstat
    def opened(path, flags, *args, **kwargs):
        if str(path).startswith('/fixture/'):
            assert flags & os.O_NOFOLLOW and flags & os.O_CLOEXEC and flags & os.O_NONBLOCK
            path = helpers / str(path).split('/')[-1]
        elif path == '/runner/_diag':
            path = diagnostics
        return original_open(path, flags, *args, **kwargs)
    def metadata(fd):
        value = original_stat(fd)
        fields = ('st_dev', 'st_ino', 'st_mode', 'st_nlink', 'st_uid', 'st_gid', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        result = SimpleNamespace(**{key: getattr(value, key) for key in fields})
        result.st_uid = 1 if fault == 'owner' else 0
        result.st_gid = 0
        result.st_mode = stat.S_IFREG | (0o600 if fault == 'mode' else 0o644)
        if fault == 'hardlink': result.st_nlink = 2
        if fault == 'oversize': result.st_size = 65537
        return result
    output = io.BytesIO()
    monkeypatch.setattr(os, 'open', opened)
    monkeypatch.setattr(os, 'fstat', metadata)
    monkeypatch.setattr(sys, 'stdout', SimpleNamespace(buffer=output))
    for name in probe.PRIVATE_HELPERS:
        monkeypatch.setitem(sys.modules, name, None)
    if fault is None:
        exec(compile(probe.PRIVATE_SUPERVISOR_LOADER, 'fixed-loader-test', 'exec'), {})
        assert json.loads(output.getvalue()) == {'marker': 42}
    else:
        with pytest.raises(ValueError, match='unsafe helper'):
            exec(compile(probe.PRIVATE_SUPERVISOR_LOADER, 'fixed-loader-test', 'exec'), {})
        assert output.getvalue() == b''


def test_private_and_trace_command_bounds_are_exclusive_before_spawn(monkeypatch):
    monkeypatch.setattr(probe.subprocess, 'Popen', lambda *_a, **_k: pytest.fail('spawn'))
    with pytest.raises(probe.ProbeUnavailable):
        probe.run_bounded(['/unused'], env={}, trace_pipe=True, private_runtime=True)


def test_default_plan_never_calls_runtime(monkeypatch, capsys):
    monkeypatch.setattr(probe, "execute_probe", lambda *_a, **_k: pytest.fail("runtime"))
    assert probe.main([]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["authority"] == "plan_not_execution"
    assert value["archive_sha256"] == probe.ARCHIVE_SHA256


def test_execute_function_requires_explicit_authority_before_any_work(monkeypatch):
    monkeypatch.setattr(probe, "host_identity", lambda: pytest.fail("host read"))
    with pytest.raises(probe.ProbeUnavailable, match="execute"):
        probe.execute_probe("a" * 40, Path("/archive"))


def test_runtime_environment_is_exact_not_caller_derived(monkeypatch):
    monkeypatch.setenv("LD_PRELOAD", "/evil")
    monkeypatch.setenv("NODE_OPTIONS", "--require=/evil")
    monkeypatch.setenv("PWD", "/evil")
    assert probe.runtime_environment() == {
        "PATH": "/usr/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
        "HOME": "/tmp", "TMPDIR": "/tmp", "DOTNET_EnableDiagnostics": "0"}


@pytest.mark.parametrize("phase", ["inspect", "node-version", "listener-version"])
def test_fixed_env_wrapper_follows_drop_and_removes_tool_pwd(phase):
    command = probe.runtime_command(ROOT, TOP, phase)
    index = command.index("/usr/bin/env")
    expected = ["/usr/bin/env", "-i", "PATH=/usr/bin", "LANG=C.UTF-8", "LC_ALL=C.UTF-8",
                "HOME=/tmp", "TMPDIR=/tmp", "DOTNET_EnableDiagnostics=0"]
    assert command[index:index + len(expected)] == expected
    assert command[index - 1] == "--pdeathsig=KILL"
    assert command[index + len(expected)].startswith("/runner/")
    assert command.index("/usr/bin/setpriv") < index
    result = probe.run_bounded(expected + [sys.executable, "-I", "-S", "-c",
        "import os,json;print(json.dumps(dict(os.environ),sort_keys=True))"],
        env={"PWD": "/runner", "NODE_OPTIONS": "--require=/evil", "LD_LIBRARY_PATH": "/evil"}, timeout=5)
    assert json.loads(result.stdout) == probe.runtime_environment()


@pytest.mark.parametrize("phase,tail", [
    ("node-version", ["/runner/externals/node20/bin/node", "--version"]),
    ("listener-version", ["/runner/bin/Runner.Listener", "--version"])])
def test_version_commands_are_fixed_and_privilege_dropped(phase, tail):
    command = probe.runtime_command(ROOT, TOP, phase)
    assert command[-len(tail):] == tail
    assert command[0] == "/usr/bin/bwrap"
    for namespace in ("pid", "net", "ipc", "uts", "cgroup"):
        assert "--unshare-" + namespace in command
    assert not any("unshare-user" in item or "unshare-all" in item or "-try" in item for item in command)
    assert "--clearenv" in command
    assert command.count("--setenv") == 6
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert {command[index+1] for index,item in enumerate(command) if item=="--cap-add"} == {
        "CAP_SETUID", "CAP_SETGID", "CAP_SETPCAP"}
    for flag in ("--reuid=65534", "--regid=65534", "--clear-groups", "--bounding-set=-all",
                 "--inh-caps=-all", "--ambient-caps=-all", "--no-new-privs", "--pdeathsig=KILL"):
        assert flag in command
    assert "--die-with-parent" in command
    assert not any("runsvc.sh" in item for item in command)


def test_runtime_separate_root_mounts_each_top_level_readonly():
    command = probe.runtime_command(ROOT, TOP, "inspect")
    for name in TOP:
        index = command.index(str(ROOT / "payload" / name))
        assert command[index-1:index+2] == ["--ro-bind", str(ROOT / "payload" / name), "/runner/" + name]
    diag = command.index(str(ROOT / "diagnostics"))
    assert command[diag-1:diag+2] == ["--bind", str(ROOT / "diagnostics"), "/runner/_diag"]
    remount = command.index("--remount-ro", diag)
    assert command[remount+1] == "/runner"
    assert str(ROOT / "payload") not in command
    assert "--tmpfs" in command and command.count("--size") >= 2
    assert "--chdir" in command and command[command.index("--chdir")+1] == "/runner"


@pytest.mark.parametrize("phase", ["extract", "inspect", "node-version", "listener-version"])
def test_private_etc_is_explicitly_traversable_before_cache_bind(phase):
    command = probe.extraction_command(ROOT) if phase == "extract" else probe.runtime_command(ROOT, TOP, phase)
    cache = command.index("/etc/ld.so.cache")
    required = ["--perms", "0755", "--dir", "/etc"]
    assert any(command[index:index + 4] == required for index in range(cache))
    assert command.count("/etc") == 1
    assert "/etc/ssl" not in command and "OPENSSL_CONF" not in command
    assert command[cache - 1:cache + 2] == ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]


@pytest.mark.parametrize("phase", ["run", "service", "--version", "config", "shell"])
def test_unknown_runtime_phase_rejected(phase):
    with pytest.raises(probe.ProbeUnavailable):
        probe.runtime_command(ROOT, TOP, phase)


@pytest.mark.parametrize("names", [("../escape",), ("bin/child",), ("_diag",), ("bin", "bin"), (".",)])
def test_unsafe_top_level_mounts_rejected(names):
    with pytest.raises(probe.ProbeUnavailable):
        probe.runtime_command(ROOT, names, "inspect")


def test_extraction_fixed_root_cap_zero_and_only_payload_host_write():
    command = probe.extraction_command(ROOT)
    assert command[0] == "/usr/bin/bwrap"
    assert "--cap-drop" in command and "--cap-add" not in command
    assert "--unshare-user" not in command and "--unshare-all" not in command
    binds = [command[index+1:index+3] for index,item in enumerate(command) if item=="--bind"]
    assert binds == [[str(ROOT / "payload"), "/payload"]]
    assert command[-1] == "--delay-directory-restore"
    assert "/usr/bin/tar" in command and "--no-same-owner" in command and "--same-permissions" in command


def observation():
    namespaces = {name:f'{name}:[100]' for name in probe.PRIVATE_NAMESPACES}
    namespaces["user"] = "user:[1]"
    host = {"namespaces": namespaces, "uid_map": "0 0 4294967295", "gid_map": "0 0 4294967295",
            "diag_identity":{"dev":1,"ino":99,"uid":65534,"gid":65534,"mode":0o700},
            "top_identities":{name:{"dev":1,"ino":index,"uid":0,"gid":0,"mode":0o755} for index,name in enumerate(TOP)}}
    result = {
        "uid":65534,"euid":65534,"gid":65534,"egid":65534,"groups":[65534],
        "status":{"Uid":"65534\t65534\t65534\t65534", "Gid":"65534\t65534\t65534\t65534", "Groups":"",
                  **{key:"0000000000000000" for key in probe.CAP_FIELDS},"NoNewPrivs":"1"},
        "namespaces":{**{name:f'{name}:[200]' for name in probe.PRIVATE_NAMESPACES},"user":"user:[1]"},
        "uid_map":"0 0 4294967295","gid_map":"0 0 4294967295",
        "environment":probe.runtime_environment(),"denied":{name:"EROFS" for name in probe.DENIED_PATHS},
        "etc":{"uid":0,"gid":0,"mode":0o755,"entries":["ld.so.cache"],"openssl_lookup":"ENOENT"},
        "limits":"Limit                     Soft Limit           Hard Limit           Units\n"
                 "Max cpu time              60                   60                   seconds\n"
                 "Max file size             536870912            536870912            bytes\n"
                 "Max open files            128                  128                  files\n"
                 "Max core file size        0                    0                    bytes\n",
        "diagnostics_write":True,
        "diag_identity":dict(host["diag_identity"]),"top_identities":dict(host["top_identities"]),
        "tmpfs":{"/runner":{"type":0x01021994,"bytes":16*1024**2},"/tmp":{"type":0x01021994,"bytes":64*1024**2}},
        "net_dev":"Inter-| Receive | Transmit\n face | bytes | bytes\n lo: 0 0 0 0\n",
        "net_route":"Iface Destination Gateway Flags RefCnt Use Metric Mask\n",
        "mountinfo":"\n".join(f'{i+1} 0 0:1 / {name} ro - tmpfs tmpfs rw' for i,name in enumerate(
            ["/runner", "/usr", *["/runner/"+part for part in TOP]])) +
            "\n100 0 0:2 / /runner/_diag rw - ext4 /dev/fixture rw\n101 0 0:3 / /tmp rw - tmpfs tmpfs rw"}
    return host,result


def test_actual_observation_requires_all_kernel_and_mount_properties():
    host,value=observation()
    probe.validate_inspection(value, host, TOP)


@pytest.mark.parametrize("fault", ["missing", "uid", "gid", "bool_uid", "float_gid", "mode", "float_mode",
                                  "empty", "ssl", "extra", "denied", "present", "unknown"])
def test_private_etc_observation_rejects_unknown_or_inaccessible_state(fault):
    host, value = observation()
    if fault == "missing": del value["etc"]
    elif fault == "uid": value["etc"]["uid"] = 65534
    elif fault == "gid": value["etc"]["gid"] = 65534
    elif fault == "bool_uid": value["etc"]["uid"] = False
    elif fault == "float_gid": value["etc"]["gid"] = 0.0
    elif fault == "mode": value["etc"]["mode"] = 0o700
    elif fault == "float_mode": value["etc"]["mode"] = float(0o755)
    elif fault == "empty": value["etc"]["entries"] = []
    elif fault == "ssl": value["etc"]["entries"] = ["ld.so.cache", "ssl"]
    elif fault == "extra": value["etc"]["entries"] = ["ld.so.cache", "unknown"]
    elif fault == "denied": value["etc"]["openssl_lookup"] = "EACCES"
    elif fault == "present": value["etc"]["openssl_lookup"] = "PRESENT"
    else: value["etc"]["openssl_lookup"] = "EIO"
    with pytest.raises(probe.ProbeUnavailable): probe.validate_inspection(value, host, TOP)


@pytest.mark.parametrize("groups", [[], [0], [65534, 0], [65534, 65534], [65534.0]])
def test_node_groups_must_contain_exactly_effective_gid(groups):
    host, value = observation()
    value["groups"] = groups
    with pytest.raises(probe.ProbeUnavailable): probe.validate_inspection(value, host, TOP)


@pytest.mark.parametrize("pwd", ["/runner", "/evil"])
def test_target_environment_rejects_even_tool_derived_pwd(pwd):
    host, value = observation()
    value["environment"]["PWD"] = pwd
    with pytest.raises(probe.ProbeUnavailable): probe.validate_inspection(value, host, TOP)


@pytest.mark.parametrize("fault", ["uid", "saved_uid", "fs_gid", "groups", "caps", "nnp", "userns", "uidmap", "pidns", "env", "write", "diag", "mount", "diag_mount", "diag_alias", "top_alias", "tmp_size", "tmp_type", "interface", "route"])
def test_observation_unknown_or_weakened_fields_rejected(fault):
    host,value=observation()
    if fault=="uid": value["uid"]=0
    elif fault=="saved_uid": value["status"]["Uid"]="65534 65534 0 65534"
    elif fault=="fs_gid": value["status"]["Gid"]="65534 65534 65534 0"
    elif fault=="groups": value["status"]["Groups"]="0"
    elif fault=="caps": value["status"]["CapBnd"]="1"
    elif fault=="nnp": value["status"]["NoNewPrivs"]="0"
    elif fault=="userns": value["namespaces"]["user"]="user:[2]"
    elif fault=="uidmap": value["uid_map"]="0 65534 1"
    elif fault=="pidns": value["namespaces"]["pid"]=host["namespaces"]["pid"]
    elif fault=="env": value["environment"]["NODE_OPTIONS"]="bad"
    elif fault=="write": value["denied"][probe.DENIED_PATHS[0]]="ENOENT"
    elif fault=="diag": value["diagnostics_write"]=False
    elif fault=="mount": value["mountinfo"]=value["mountinfo"].replace("/runner ro ","/runner rw ")
    elif fault=="diag_mount": value["mountinfo"]=value["mountinfo"].replace("/runner/_diag rw ","/runner/_diag ro ")
    elif fault=="diag_alias": value["diag_identity"]["ino"]=100
    elif fault=="top_alias": value["top_identities"]["bin"]={"ino":999}
    elif fault=="tmp_size": value["tmpfs"]["/tmp"]["bytes"]+=4096
    elif fault=="tmp_type": value["mountinfo"]=value["mountinfo"].replace("/tmp rw - tmpfs", "/tmp rw - ext4")
    elif fault=="interface": value["net_dev"]+=" eth0: 0 0 0\n"
    else: value["net_route"]+="eth0 00000000 00000000\n"
    with pytest.raises(probe.ProbeUnavailable): probe.validate_inspection(value,host,TOP)


def test_receipt_is_exclusive_private_and_fsyncs(tmp_path,monkeypatch):
    observed=[]
    original=os.fsync
    monkeypatch.setattr(probe.os,"fsync",lambda fd:(observed.append(stat.S_ISDIR(os.fstat(fd).st_mode)),original(fd))[1])
    probe.receipt(tmp_path,"phase",{"passed":True})
    assert json.loads((tmp_path/"phase.json").read_text())=={"passed":True}
    assert stat.S_IMODE((tmp_path/"phase.json").stat().st_mode)==0o600
    assert observed==[False,True]
    with pytest.raises(FileExistsError): probe.receipt(tmp_path,"phase",{})


@pytest.mark.parametrize("name", ["../outside", "a/b", "", ".hidden"])
def test_receipt_name_cannot_escape(tmp_path,name):
    with pytest.raises(probe.ProbeUnavailable): probe.receipt(tmp_path,name,{})


def test_bounded_command_preserves_exact_clean_env_and_output():
    command=[sys.executable,"-I","-c","import os; print(os.environ.get('NODE_OPTIONS','absent'))"]
    result=probe.run_bounded(command,env={"PATH":"/usr/bin"},timeout=5,output_limit=1024)
    assert result.returncode==0 and result.stdout==b"absent\n"


def test_bounded_command_rejects_output_flood():
    with pytest.raises(probe.CommandFailure,match="output") as caught:
        probe.run_bounded([sys.executable,"-I","-c","import os; os.write(1,b'x'*10000)"],env={},timeout=5,output_limit=1024)
    assert len(caught.value.output)<=1024


def test_bounded_command_timeout():
    with pytest.raises(probe.CommandFailure,match="deadline"):
        probe.run_bounded([sys.executable,"-I","-c","import time;time.sleep(5)"],env={},timeout=.1,output_limit=1024)


def test_leader_exit_with_child_pipe_open_is_cleaned_without_waiting_deadline():
    child="import os,time;pid=os.fork();time.sleep(5) if pid==0 else os._exit(0)"
    with pytest.raises(probe.CommandFailure,match="descendant"):
        probe.run_bounded([sys.executable,"-I","-c",child],env={},timeout=2,output_limit=1024)


@pytest.mark.parametrize("closed",[False,True])
def test_owned_descendant_is_dead_after_leader_exit(closed):
    code=("import os,time\npid=os.fork()\nif pid:\n os.write(1,(str(pid)+'\\n').encode());os._exit(0)\n"
          + ("os.close(0);os.close(1);os.close(2)\n" if closed else "") + "time.sleep(10)\n")
    try:
        output=probe.run_bounded([sys.executable,"-I","-c",code],env={},timeout=2,output_limit=1024).stdout
    except probe.CommandFailure as exc:
        output=exc.output
    pid=int(output.strip())
    status=Path(f"/proc/{pid}/status")
    # Kernel may expose the adopted child's zombie briefly; it cannot run.
    deadline=__import__('time').monotonic()+1
    while True:
        try:
            if "\nState:\tZ" in status.read_text(): break
        except (FileNotFoundError, ProcessLookupError):
            break
        assert __import__('time').monotonic()<deadline
        __import__('time').sleep(.01)


@pytest.mark.parametrize("fault",["setup","read","selector_close","pipe_close","nonzero"])
def test_command_faults_still_reap_owned_leader(monkeypatch,fault):
    original=probe.subprocess.Popen
    children=[]
    def spawn(*args,**kwargs):
        child=original(*args,**kwargs)
        if fault=="pipe_close":
            pipe=child.stdout
            class BrokenPipe:
                def fileno(self): return pipe.fileno()
                def close(self):
                    pipe.close()
                    raise OSError("pipe close fault")
            child.stdout=BrokenPipe()
        children.append(child)
        return child
    monkeypatch.setattr(probe.subprocess,"Popen",spawn)
    if fault=="read":
        monkeypatch.setattr(probe,"_read_output",lambda *_:(_ for _ in ()).throw(OSError("persistent read fault")))
    elif fault in {"setup","selector_close"}:
        selector=probe.selectors.DefaultSelector
        class Broken:
            def __init__(self): self.inner=selector()
            def register(self,*args):
                if fault=="setup": raise OSError("register fault")
                return self.inner.register(*args)
            def select(self,*args): return self.inner.select(*args)
            def close(self):
                self.inner.close()
                if fault=="selector_close": raise OSError("close fault")
        monkeypatch.setattr(probe.selectors,"DefaultSelector",Broken)
    command=[sys.executable,"-I","-c","import os;os.write(1,b'proof');raise SystemExit(3)" if fault=="nonzero" else "print('proof')"]
    with pytest.raises(probe.CommandFailure): probe.run_bounded(command,env={},timeout=2,output_limit=1024)
    assert len(children)==1 and children[0].returncode is not None
    with pytest.raises(ChildProcessError): os.waitpid(children[0].pid,os.WNOHANG)


def test_receipt_exact_mode_survives_restrictive_umask(tmp_path):
    previous=os.umask(0o777)
    try: probe.receipt(tmp_path,"mode",{})
    finally: os.umask(previous)
    assert stat.S_IMODE((tmp_path/"mode.json").stat().st_mode)==0o600


def test_receipt_fsync_failure_is_not_success(tmp_path,monkeypatch):
    monkeypatch.setattr(probe.os,"fsync",lambda *_:(_ for _ in ()).throw(OSError("fsync denied")))
    with pytest.raises(OSError): probe.receipt(tmp_path,"failed",{})
    assert (tmp_path/"failed.json").exists()


def host_fixture(monkeypatch):
    monkeypatch.setattr(probe.socket,"gethostname",lambda:"user")
    monkeypatch.setattr(probe.os,"getresuid",lambda:(0,0,0))
    monkeypatch.setattr(probe.os,"getresgid",lambda:(0,0,0))
    monkeypatch.setattr(probe.sys,"flags",SimpleNamespace(isolated=True,no_site=True))
    monkeypatch.setattr(probe.sys,"dont_write_bytecode",True)
    monkeypatch.setattr(probe.os,"readlink",lambda path:"user:[1]" if path.endswith('/user') else path.split('/')[-1]+':[100]')
    monkeypatch.setattr(probe.Path,"read_text",lambda *_a,**_k:"0 0 4294967295\n")


def test_host_root_identity_guard_fixture(monkeypatch):
    host_fixture(monkeypatch)
    assert probe.host_identity()["uids"]==[0,0,0]


@pytest.mark.parametrize("fault",["host","uid","gid","isolated","site","bytecode","namespace","map"])
def test_host_guard_rejects_before_any_mutation(monkeypatch,fault):
    host_fixture(monkeypatch)
    if fault=="host": monkeypatch.setattr(probe.socket,"gethostname",lambda:"maple")
    elif fault=="uid": monkeypatch.setattr(probe.os,"getresuid",lambda:(1000,0,0))
    elif fault=="gid": monkeypatch.setattr(probe.os,"getresgid",lambda:(0,0,1000))
    elif fault=="isolated": probe.sys.flags.isolated=False
    elif fault=="site": probe.sys.flags.no_site=False
    elif fault=="bytecode": monkeypatch.setattr(probe.sys,"dont_write_bytecode",False)
    elif fault=="namespace": monkeypatch.setattr(probe.os,"readlink",lambda path:"user:[2]" if path=="/proc/1/ns/user" else "user:[1]")
    else: monkeypatch.setattr(probe.Path,"read_text",lambda *_a,**_k:"0 1000 1\n")
    with pytest.raises(probe.ProbeUnavailable): probe.host_identity()


def test_source_check_git_contract_and_exact_blobs(tmp_path,monkeypatch):
    repo=tmp_path/"repo";repo.mkdir()
    paths=[probe.HARNESS,*['scripts/'+name+'.py' for name in (*probe.HELPERS, *probe.PRIVATE_HELPERS)]]
    for name in paths:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture\n')
    monkeypatch.setattr(probe,"REPO",repo)
    monkeypatch.setattr(probe,"__file__",str(repo/probe.HARNESS))
    commands=[]
    def run(command,*,env,**kwargs):
        commands.append((command,env))
        assert "safe.directory="+str(repo) in command
        assert "--no-replace-objects" in command
        for key in ("GIT_CONFIG_NOSYSTEM","GIT_NO_REPLACE_OBJECTS","GIT_NO_LAZY_FETCH"):
            assert env[key]=="1"
        assert env["GIT_TERMINAL_PROMPT"]=="0"
        args=command[command.index("-C")+2:]
        if args==['rev-parse','--show-toplevel']: data=str(repo).encode()+b'\n'
        elif args==['branch','--show-current']: data=b'main\n'
        elif args[0]=='rev-parse': data=b'a'*40+b'\n'
        elif args[0]=='status': data=b''
        else: data=b'fixture\n'
        return subprocess.CompletedProcess(command,0,data)
    monkeypatch.setattr(probe,"run_bounded",run)
    assert set(probe.verified_sources('a'*40))==set(paths)
    (repo/paths[-1]).write_bytes(b'changed')
    with pytest.raises(probe.ProbeUnavailable,match='differs'): probe.verified_sources('a'*40)


@pytest.mark.parametrize('kind',['symlink','hardlink','oversize'])
def test_archive_source_read_refuses_alias_or_bounds(tmp_path,kind):
    path=tmp_path/'file';path.write_bytes(b'body')
    if kind=='symlink':
        target=tmp_path/'alias';target.symlink_to(path);path=target
    elif kind=='hardlink': os.link(path,tmp_path/'alias')
    with pytest.raises((probe.ProbeUnavailable,OSError)):
        probe._read_regular(path,2 if kind=='oversize' else 100)


def test_helper_loading_uses_exact_buffers_and_restores_modules():
    prior={name:sys.modules.get(name) for name in probe.HELPERS}
    blobs={'scripts/'+name+'.py':b'VALUE=42\n' for name in probe.HELPERS}
    with probe.loaded_helpers(blobs) as loaded:
        assert all(module.VALUE==42 and module.__file__.startswith('verified-main/') for module in loaded.values())
    assert all(sys.modules.get(name) is value for name,value in prior.items())


@dataclass
class FakeObservation:
    authority:str='mocked_lifecycle_not_readiness'


@pytest.fixture
def lifecycle(tmp_path,monkeypatch):
    root=tmp_path/'retained'
    archive_path=tmp_path/'archive';archive_path.write_bytes(b'fixture archive')
    monkeypatch.setattr(probe,'ARCHIVE_SHA256',hashlib.sha256(archive_path.read_bytes()).hexdigest())
    monkeypatch.setattr(probe,'host_identity',lambda:{})
    monkeypatch.setattr(probe,'verified_sources',lambda *_:{})
    monkeypatch.setattr(probe,'_host_tools',lambda:None)
    def fresh(**kwargs): root.mkdir(mode=0o700);return str(root)
    monkeypatch.setattr(probe.tempfile,'mkdtemp',fresh)
    monkeypatch.setattr(probe.os,'chown',lambda *_a,**_k:None)
    calls=[]
    state=SimpleNamespace(root=root,archive=archive_path,calls=calls,failure=None,fail_postflight=False,trace_code=153)
    state.original_commands_run=probe.Commands.run
    inventory=SimpleNamespace(entries=(),sha256=probe.ARCHIVE_SHA256,regular_bytes=0)
    def diagnose(*_a,**_k):
        calls.append('diagnose')
        if state.failure=='preflight' and calls.count('diagnose')==1: raise RuntimeError('preflight failure')
        if (state.failure=='postflight' or state.fail_postflight) and calls.count('diagnose')==2:
            raise RuntimeError('postflight failure')
        return FakeObservation()
    def read_archive(_path):
        if state.failure=='copied-archive': raise RuntimeError('copied archive inventory failure')
        return inventory
    @contextmanager
    def helpers(_blobs):
        yield {'swan_runner_archive':SimpleNamespace(MAX_COMPRESSED_BYTES=1024,read_approved_archive=read_archive),
               'swan_fleet_policy':SimpleNamespace(diagnose_bound_policy=diagnose)}
    monkeypatch.setattr(probe,'loaded_helpers',helpers)
    monkeypatch.setattr(probe,'_trace_tool',lambda:None)
    def run(self,phase,command,**kwargs):
        calls.append(phase)
        if state.failure==phase: raise probe.CommandFailure('phase failure')
        if phase=='strace-version': return b'strace -- version 6.8\n'
        if phase=='listener-trace':
            if state.trace_code==0: return b'2.337.0\n'
            raise probe.CommandFailure('command exited 153',trace_fixture(),returncode=state.trace_code)
        if phase=='inspect': return b'{}'
        if phase=='node-version': return b'v20.20.2\n'
        if phase=='listener-version':
            if state.failure=='missing-log': return b'2.337.0\n'
            (root/'diagnostics'/'Runner_fixture.log').write_bytes(b'trusted fixture log')
            return b'2.337.0\n'
        return b''
    monkeypatch.setattr(probe.Commands,'run',run)
    monkeypatch.setattr(probe,'validate_inspection',lambda *_a:None)
    return state


@pytest.mark.parametrize('failure',[None,'copied-archive','extract','preflight','inspect','node-version','listener-version','missing-log','postflight'])
def test_mocked_lifecycle_preserves_sealed_payload_and_postflight(lifecycle,failure):
    lifecycle.failure=failure
    result=probe.execute_probe('a'*40,lifecycle.archive,execute=True)
    assert result['passed'] is (failure is None)
    expected=0 if failure in {'copied-archive','extract'} else 1 if failure=='preflight' else 2
    assert lifecycle.calls.count('diagnose')==expected
    assert not (lifecycle.root/'payload'/'_diag').exists()
    assert (lifecycle.root/'final.json').exists()
    if expected:
        assert (lifecycle.root/'payload'/'.env').read_bytes()==probe.ENV_FILE
        assert stat.S_IMODE((lifecycle.root/'payload'/'.env').stat().st_mode)==0o644
    if failure=='copied-archive': assert 'extract' not in lifecycle.calls


def test_runtime_and_postflight_failures_are_both_retained(lifecycle):
    lifecycle.failure='inspect'
    lifecycle.fail_postflight=True
    result=probe.execute_probe('a'*40,lifecycle.archive,execute=True)
    assert not result['passed'] and not result['postflight_passed']
    assert 'phase failure' in result['error'] and 'phase failure' in result['runtime_error']
    assert 'postflight failure' in result['postflight_error']
    assert lifecycle.calls.count('diagnose')==2


@pytest.mark.parametrize('phase,count',[('initial',0),('archive',0),('offline-before',2),('offline-after',2)])
def test_receipt_failure_never_skips_required_postflight(lifecycle,monkeypatch,phase,count):
    original=probe.receipt
    def fail(root,name,value):
        if name==phase: raise OSError('receipt failure '+phase)
        original(root,name,value)
    monkeypatch.setattr(probe,'receipt',fail)
    result=probe.execute_probe('a'*40,lifecycle.archive,execute=True)
    assert not result['passed'] and 'receipt failure '+phase in result['error']
    assert lifecycle.calls.count('diagnose')==count
    assert (lifecycle.root/'final.json').exists()


def test_wrong_archive_pin_prevents_extraction(lifecycle,monkeypatch):
    monkeypatch.setattr(probe,'ARCHIVE_SHA256','0'*64)
    result=probe.execute_probe('a'*40,lifecycle.archive,execute=True)
    assert not result['passed'] and 'extract' not in lifecycle.calls
    assert 'pin mismatch' in result['error']


def test_final_receipt_failure_reports_retained_root(lifecycle,monkeypatch):
    original=probe.receipt
    def fail(root,name,value):
        if name=='final': raise OSError('fsync unavailable')
        original(root,name,value)
    monkeypatch.setattr(probe,'receipt',fail)
    with pytest.raises(probe.ProbeUnavailable,match=str(lifecycle.root)):
        probe.execute_probe('a'*40,lifecycle.archive,execute=True)


def test_fresh_directory_modes_survive_restrictive_umask(lifecycle):
    lifecycle.failure='inspect'
    previous=os.umask(0o777)
    try:
        probe.execute_probe('a'*40,lifecycle.archive,execute=True)
    finally:
        os.umask(previous)
        root_mode=stat.S_IMODE(lifecycle.root.stat().st_mode)
        # Test cleanup may need access even when the red implementation failed.
        lifecycle.root.chmod(0o700)
    assert (lifecycle.root/'diagnostics').exists()
    assert root_mode==0o700
    assert stat.S_IMODE((lifecycle.root/'payload').stat().st_mode)==0o755
    assert stat.S_IMODE((lifecycle.root/'diagnostics').stat().st_mode)==0o700


def test_new_directory_never_chmods_existing_path(tmp_path,monkeypatch):
    existing=tmp_path/'existing';existing.mkdir(mode=0o755)
    monkeypatch.setattr(probe.os,'chmod',lambda *_a,**_k:pytest.fail('existing path chmod'))
    with pytest.raises(FileExistsError): probe._new_directory(existing,0o700)


def test_host_tools_requires_safe_absolute_env_tool(monkeypatch):
    seen=[]
    monkeypatch.setattr(probe.os,'readlink',lambda path:'usr/'+path.removeprefix('/'))
    def checked(path,**kwargs):
        seen.append(path)
        return SimpleNamespace(st_uid=1000 if path=='/usr/bin/env' else 0,st_mode=0o100755)
    monkeypatch.setattr(probe.os,'stat',checked)
    with pytest.raises(probe.ProbeUnavailable): probe._host_tools()
    assert '/usr/bin/env' in seen


def test_trace_plan_is_default_off_and_inert(monkeypatch,capsys):
    monkeypatch.setattr(probe,'execute_probe',lambda *_a,**_k:pytest.fail('execute'))
    assert probe.main(['--trace-listener'])==0
    assert json.loads(capsys.readouterr().out)['trace_listener'] is True


@pytest.mark.parametrize('flag',[None,0,1,'true',[]])
def test_trace_flag_requires_literal_bool_before_host_work(monkeypatch,flag):
    monkeypatch.setattr(probe,'host_identity',lambda:pytest.fail('host'))
    with pytest.raises(probe.ProbeUnavailable):
        probe.execute_probe('a'*40,Path('/archive'),execute=True,trace_listener=flag)


def test_trace_command_is_fixed_after_drop_with_private_output_only():
    command=probe.runtime_command(ROOT,TOP,'listener-trace')
    index=command.index('/usr/bin/strace')
    assert command[index:]==['/usr/bin/strace','--kill-on-exit','-f','-q','-s','128','-y',
        '-e','trace=execve,memfd_create,ftruncate,close,prlimit64,setrlimit,exit,exit_group',
        '-e','signal=SIGXFSZ','-o','/proc/self/fd/2','--','/runner/bin/Runner.Listener','--version']
    assert command[index-6:index]==[key+'='+value for key,value in probe.runtime_environment().items()]
    assert command.index('/usr/bin/setpriv')<command.index('/usr/bin/env')<index
    assert not any(item in command for item in ['-qq','-p','-u','-D','--seccomp-bpf','CAP_SYS_PTRACE'])


@pytest.mark.parametrize('fault',['missing','duplicate','soft','hard','unit','unknown','oversize'])
def test_actual_limit_observation_fails_closed(fault):
    host,value=observation()
    if fault=='missing': del value['limits']
    elif fault=='duplicate': value['limits']+='Max file size 536870912 536870912 bytes\n'
    elif fault=='soft': value['limits']=value['limits'].replace('536870912            536870912','536870911            536870912')
    elif fault=='hard': value['limits']=value['limits'].replace('536870912            536870912','536870912            unlimited')
    elif fault=='unit': value['limits']=value['limits'].replace('seconds','bytes')
    elif fault=='unknown': value['limits']='unknown'
    else: value['limits']='x'*65537
    with pytest.raises(probe.ProbeUnavailable): probe.validate_inspection(value,host,TOP)


def trace_fixture():
    return ('71 execve("/runner/bin/Runner.Listener", ["/runner/bin/Runner.Listener", "--version"], 0x7ffc1234 /* 6 vars */) = 0\n'
            '71 prlimit64(0, RLIMIT_STACK, NULL, {rlim_cur=8388608, rlim_max=RLIM64_INFINITY}) = 0\n'
            '71 close(3</runner/bin/libhostfxr.so>) = 0\n'
            '71 memfd_create("doublemapper", MFD_CLOEXEC) = 8</memfd:doublemapper>(deleted)\n'
            '71 ftruncate(8</memfd:doublemapper>(deleted), 2199023255552) = -1 EFBIG (File too large)\n'
            '71 --- SIGXFSZ {si_signo=SIGXFSZ, si_code=SI_USER, si_pid=71, si_uid=65534} ---\n'
            '71 +++ killed by SIGXFSZ +++\n').encode()


def test_trace_classifies_only_joined_same_pid_memfd_limit_signal():
    result=probe.classify_listener_trace(trace_fixture(),153)
    assert result['cause']=='memfd_fsize_sigxfsz'
    assert result['pid']==71 and result['fd']==8
    assert result['output_sha256']==hashlib.sha256(trace_fixture()).hexdigest()
    assert [item['index'] for item in result['matched']]==[0,3,4,5,6]


@pytest.mark.parametrize('fault',['ordinary153','status','boolstatus','nostatus','utf8','bytes','lines','longline',
    'missingexec','wrongargv','execfailed','missingcreate','flags','fd','pid','reorder','size','errno','signal',
    'nokilled','exit','doubleexec','doublecreate','unfinished','resumed','close','reuse','limit','unknownline'])
def test_trace_rejects_unjoined_or_ambiguous_evidence(fault):
    raw=trace_fixture();code=153
    if fault=='ordinary153': raw=b'71 exit_group(153) = ?\n71 +++ exited with 153 +++\n'
    elif fault=='status': code=1
    elif fault=='boolstatus': code=True
    elif fault=='nostatus': code=None
    elif fault=='utf8': raw+=b'\xff'
    elif fault=='bytes': raw=b'x'*(probe.MAX_OUTPUT+1)
    elif fault=='lines': raw=b'\n'*8193
    elif fault=='longline': raw=b'x'*4097+b'\n'
    elif fault=='missingexec': raw=b'\n'.join(raw.split(b'\n')[1:])
    elif fault=='wrongargv': raw=raw.replace(b'"--version"',b'"run"')
    elif fault=='execfailed': raw=raw.replace(b'/* 6 vars */) = 0',b'/* 6 vars */) = -1 ENOENT')
    elif fault=='missingcreate': raw=b'\n'.join(line for line in raw.split(b'\n') if b'memfd_create' not in line)
    elif fault=='flags': raw=raw.replace(b'MFD_CLOEXEC)',b'MFD_CLOEXEC|MFD_ALLOW_SEALING)')
    elif fault=='fd': raw=raw.replace(b'ftruncate(8<',b'ftruncate(9<')
    elif fault=='pid': raw=raw.replace(b'71 ftruncate',b'72 ftruncate')
    elif fault=='reorder':
        lines=raw.splitlines(keepends=True);lines[3],lines[4]=lines[4],lines[3];raw=b''.join(lines)
    elif fault=='size': raw=raw.replace(b'2199023255552',b'536870913')
    elif fault=='errno': raw=raw.replace(b'EFBIG',b'EIO')
    elif fault=='signal': raw=raw.replace(b'si_signo=SIGXFSZ',b'si_signo=SIGKILL')
    elif fault=='nokilled': raw=b'\n'.join(raw.split(b'\n')[:-2])+b'\n'
    elif fault=='exit': raw=raw.replace(b'+++ killed by SIGXFSZ +++',b'+++ exited with 153 +++')
    elif fault=='doubleexec': raw=raw.splitlines(keepends=True)[0]+raw
    elif fault=='doublecreate': raw=raw.replace(b'71 ftruncate',raw.splitlines(keepends=True)[3]+b'71 ftruncate')
    elif fault=='unfinished': raw=raw.replace(b'= -1 EFBIG (File too large)',b'<unfinished ...>')
    elif fault=='resumed': raw+=b'71 <... close resumed>) = 0\n'
    elif fault=='close': raw=raw.replace(b'71 ftruncate',b'71 close(8</memfd:doublemapper>(deleted)) = 0\n71 ftruncate')
    elif fault=='reuse': raw=raw.replace(b'71 ftruncate',b'71 memfd_create("other", MFD_CLOEXEC) = 8</memfd:other>(deleted)\n71 ftruncate')
    elif fault=='limit': raw=raw.replace(b'71 ftruncate',b'71 prlimit64(0, RLIMIT_FSIZE, {rlim_cur=2199023255552, rlim_max=2199023255552}, NULL) = 0\n71 ftruncate')
    else: raw+=b'arbitrary output\n'
    assert probe.classify_listener_trace(raw,code)['cause']=='unclassified'


def test_trace_rejects_observed_limit_contradicting_unchanged_profile():
    raw=trace_fixture().replace(b'71 close(3',b'71 prlimit64(0, RLIMIT_FSIZE, NULL, {rlim_cur=1, rlim_max=1}) = 0\n71 close(3')
    assert probe.classify_listener_trace(raw,153)['cause']=='unclassified'


@pytest.mark.parametrize('limit',['536870912','512*1024*1024'])
def test_trace_accepts_matching_observed_file_limit(limit):
    query=f'71 prlimit64(0, RLIMIT_FSIZE, NULL, {{rlim_cur={limit}, rlim_max={limit}}}) = 0\n'.encode()
    assert probe.classify_listener_trace(trace_fixture().replace(b'71 close(3',query+b'71 close(3'),153)['cause']=='memfd_fsize_sigxfsz'


def test_trace_rejects_even_unchanged_limit_setter():
    raw=trace_fixture().replace(b'71 close(3',b'71 setrlimit(RLIMIT_FSIZE, {rlim_cur=536870912, rlim_max=536870912}) = 0\n71 close(3')
    assert probe.classify_listener_trace(raw,153)['cause']=='unclassified'


@pytest.mark.parametrize('sender',[
    'si_code=SI_USER',
    'si_code=SI_USER, si_pid=72, si_uid=65534',
    'si_code=SI_USER, si_pid=71, si_uid=0',
    'si_code=SI_TKILL, si_pid=71, si_uid=65534',
    'si_code=SI_KERNEL',
    'si_code=SI_KERNEL, si_pid=71, si_uid=65534'])
def test_trace_requires_exact_linux_self_signal_sender(sender):
    raw=trace_fixture().replace(b'si_code=SI_USER, si_pid=71, si_uid=65534',sender.encode())
    assert probe.classify_listener_trace(raw,153)['cause']=='unclassified'


@pytest.fixture
def pipe_custody(monkeypatch):
    state=SimpleNamespace(uid=(0,0,0),gid=(0,0,0),owner=0,group=0,mode=stat.S_IFIFO|0o600,ino=42,
                          other_ino=42,link='pipe:[42]',calls=[],fail=None)
    monkeypatch.setattr(probe.os,'getresuid',lambda:state.uid)
    monkeypatch.setattr(probe.os,'getresgid',lambda:state.gid)
    monkeypatch.setattr(probe.os,'fstat',lambda fd:SimpleNamespace(st_dev=1,st_ino=state.ino if fd==1 else state.other_ino,
        st_uid=state.owner,st_gid=state.group,st_mode=state.mode))
    monkeypatch.setattr(probe.os,'readlink',lambda path:state.link)
    def chown(fd,uid,gid):
        state.calls.append(('chown',fd,uid,gid))
        if state.fail=='chown': raise OSError('custody chown')
        state.owner=uid;state.group=gid
        if state.fail=='rebind': state.other_ino=999
    def chmod(fd,mode):
        state.calls.append(('chmod',fd,mode))
        if state.fail=='chmod': raise OSError('custody chmod')
        state.mode=stat.S_IFIFO|mode
        if state.fail=='post_type': state.mode=stat.S_IFREG|mode
        elif state.fail=='post_mode': state.mode=stat.S_IFIFO|0o666
        elif state.fail=='post_owner': state.owner=0
        elif state.fail=='post_link': state.link='/changed'
    monkeypatch.setattr(probe.os,'fchown',chown)
    monkeypatch.setattr(probe.os,'fchmod',chmod)
    def limits():
        state.calls.append('limits')
        if state.fail=='limits': raise OSError('limits unavailable')
    monkeypatch.setattr(probe,'_limits',limits)
    return state


def test_trace_pipe_custody_only_changes_verified_fresh_pipe(pipe_custody):
    probe._trace_pipe_limits()
    assert pipe_custody.calls==[('chown',1,65534,65534),('chmod',1,0o600),'limits']


@pytest.mark.parametrize('fault',['uid','gid','file','socket','distinct','owner','group','mode','link','chown','chmod','rebind',
                                'post_type','post_mode','post_owner','post_link','limits'])
def test_trace_pipe_custody_fails_before_exec_without_fallback(pipe_custody,fault):
    state=pipe_custody
    if fault=='uid': state.uid=(0,65534,0)
    elif fault=='gid': state.gid=(0,0,65534)
    elif fault=='file': state.mode=stat.S_IFREG|0o600
    elif fault=='socket': state.mode=stat.S_IFSOCK|0o600
    elif fault=='distinct': state.other_ino=43
    elif fault=='owner': state.owner=65534
    elif fault=='group': state.group=65534
    elif fault=='mode': state.mode=stat.S_IFIFO|0o666
    elif fault=='link': state.link='/a/file'
    else: state.fail=fault
    with pytest.raises((probe.ProbeUnavailable,OSError)): probe._trace_pipe_limits()
    assert ('limits' in state.calls) is (fault=='limits')
    if fault not in {'chown','chmod','rebind','post_type','post_mode','post_owner','post_link','limits'}: assert state.calls==[]


@pytest.mark.parametrize('code',[0,153])
def test_trace_lifecycle_always_false_and_keeps_postflight(lifecycle,code):
    lifecycle.trace_code=code
    result=probe.execute_probe('a'*40,lifecycle.archive,execute=True,trace_listener=True)
    assert not result['passed'] and result['postflight_passed']
    assert lifecycle.calls==['strace-version','extract','diagnose','inspect','node-version','listener-trace','diagnose']
    assert result['trace_cause']['cause']==('memfd_fsize_sigxfsz' if code==153 else 'unclassified')


@pytest.mark.parametrize('fault',['classifier','receipt'])
def test_trace_cause_fault_preserves_original_error_and_postflight(lifecycle,monkeypatch,fault):
    if fault=='classifier':
        monkeypatch.setattr(probe,'classify_listener_trace',lambda *_:(_ for _ in ()).throw(RuntimeError('classifier fault')))
    else:
        original=probe.receipt
        def fail(root,name,value):
            if name=='listener-trace-cause': raise OSError('cause receipt fault')
            return original(root,name,value)
        monkeypatch.setattr(probe,'receipt',fail)
    result=probe.execute_probe('a'*40,lifecycle.archive,execute=True,trace_listener=True)
    assert not result['passed'] and result['postflight_passed']
    assert result['error']=='CommandFailure: command exited 153'
    assert 'fault' in result['trace_cause_error']
    assert lifecycle.calls.count('diagnose')==2


@pytest.mark.parametrize('fault',['log','receipt'])
def test_command_evidence_failure_preserves_original_status_and_bytes(tmp_path,monkeypatch,fault):
    failure=probe.CommandFailure('native failure',trace_fixture(),returncode=153)
    monkeypatch.setattr(probe,'run_bounded',lambda *_a,**_k:(_ for _ in ()).throw(failure))
    if fault=='log':
        (tmp_path/'listener-trace.log').write_bytes(b'prior evidence')
    else:
        monkeypatch.setattr(probe,'receipt',lambda *_:(_ for _ in ()).throw(OSError('receipt fault')))
    with pytest.raises(probe.CommandFailure) as caught:
        probe.Commands(tmp_path).run('listener-trace',['fixed'])
    assert caught.value is failure and caught.value.returncode==153
    assert caught.value.output==trace_fixture() and caught.value.evidence_error
    assert (tmp_path/'listener-trace.log').read_bytes()==(b'prior evidence' if fault=='log' else trace_fixture())


def test_normally_completed_nonzero_has_typed_status():
    with pytest.raises(probe.CommandFailure) as caught:
        probe.run_bounded([sys.executable,'-I','-c','raise SystemExit(153)'],env={},timeout=2)
    assert caught.value.returncode==153


@pytest.mark.parametrize('fault',['timeout','output','cleanup'])
def test_abnormal_observation_never_manufactures_completed_status(monkeypatch,fault):
    code='import time;time.sleep(1)' if fault=='timeout' else 'print("x"*100)'
    if fault=='cleanup':
        monkeypatch.setattr(probe.os,'killpg',lambda *_:(_ for _ in ()).throw(OSError('cleanup fault')))
    with pytest.raises(probe.CommandFailure) as caught:
        probe.run_bounded([sys.executable,'-I','-c',code],env={},timeout=.1,output_limit=10 if fault=='output' else 1024)
    assert caught.value.returncode is None


@pytest.mark.parametrize('trace',[False,True])
def test_only_trace_uses_custody_with_literal_fresh_popen_pipe(monkeypatch,trace):
    original=probe.subprocess.Popen
    custody=lambda:None
    monkeypatch.setattr(probe,'_trace_pipe_limits',custody)
    def spawn(*args,**kwargs):
        assert kwargs['stdout'] is subprocess.PIPE and kwargs['stderr'] is subprocess.STDOUT
        assert kwargs['close_fds'] is True
        assert kwargs['preexec_fn'] is (custody if trace else probe._limits)
        return original(*args,**kwargs)
    monkeypatch.setattr(probe.subprocess,'Popen',spawn)
    assert probe.run_bounded([sys.executable,'-I','-c','print("fixture")'],env={},timeout=2,trace_pipe=trace).stdout==b'fixture\n'


def test_preexec_custody_fault_aborts_without_fallback(monkeypatch):
    def unavailable(): raise probe.ProbeUnavailable('custody unavailable')
    monkeypatch.setattr(probe,'_trace_pipe_limits',unavailable)
    with pytest.raises(subprocess.SubprocessError):
        probe.run_bounded([sys.executable,'-I','-c','print("must not execute")'],env={},timeout=2,trace_pipe=True)


@pytest.mark.parametrize('fault',['owner','mode','symlink','nonexec','missing'])
def test_trace_tool_metadata_fails_closed(monkeypatch,fault):
    def metadata(*_a,**_k):
        if fault=='missing': raise FileNotFoundError('strace absent')
        mode=stat.S_IFLNK|0o755 if fault=='symlink' else stat.S_IFREG|(0o644 if fault=='nonexec' else 0o777 if fault=='mode' else 0o755)
        return SimpleNamespace(st_uid=1000 if fault=='owner' else 0,st_mode=mode)
    monkeypatch.setattr(probe.os,'stat',metadata)
    with pytest.raises((probe.ProbeUnavailable,OSError)): probe._trace_tool()


@pytest.mark.parametrize('output',[b'',b'strace -- version 6.7\n',b'strace -- version 6.80\n',b'error\nstrace -- version 6.8\n'])
def test_trace_tool_version_fails_closed(output):
    with pytest.raises(probe.ProbeUnavailable): probe._trace_version(output)


def test_normal_mode_never_requires_tracer(lifecycle,monkeypatch):
    monkeypatch.setattr(probe,'_trace_tool',lambda:pytest.fail('tracer dependency'))
    assert probe.execute_probe('a'*40,lifecycle.archive,execute=True)['passed']
    assert 'strace-version' not in lifecycle.calls and 'listener-trace' not in lifecycle.calls


def test_completed_status_is_saved_in_phase_receipt(tmp_path):
    with pytest.raises(probe.CommandFailure):
        probe.Commands(tmp_path).run('native-fixture',[sys.executable,'-I','-c','print("native fixture");raise SystemExit(153)'])
    value=json.loads((tmp_path/'native-fixture.json').read_text())
    assert value['returncode']==153
    assert (tmp_path/'native-fixture.log').read_bytes()==b'native fixture\n'


def test_trace_log_failure_still_classifies_original_and_runs_postflight(lifecycle,monkeypatch):
    ordinary=probe.Commands.run
    failure=probe.CommandFailure('original native failure',trace_fixture(),returncode=153)
    def run(self,phase,command,**kwargs):
        if phase!='listener-trace': return ordinary(self,phase,command,**kwargs)
        lifecycle.calls.append(phase)
        (self.root/'listener-trace.log').write_bytes(b'preserved earlier evidence')
        return lifecycle.original_commands_run(self,phase,command,**kwargs)
    monkeypatch.setattr(probe.Commands,'run',run)
    monkeypatch.setattr(probe,'run_bounded',lambda *_a,**_k:(_ for _ in ()).throw(failure))
    result=probe.execute_probe('a'*40,lifecycle.archive,execute=True,trace_listener=True)
    assert result['error']=='CommandFailure: original native failure'
    assert result['trace_evidence_error'] and result['postflight_passed']
    assert result['trace_cause']['cause']=='memfd_fsize_sigxfsz'
    assert (lifecycle.root/'listener-trace.log').read_bytes()==b'preserved earlier evidence'


def test_tracer_version_failure_stops_before_payload(lifecycle):
    lifecycle.failure='strace-version'
    result=probe.execute_probe('a'*40,lifecycle.archive,execute=True,trace_listener=True)
    assert not result['passed'] and lifecycle.calls==['strace-version']

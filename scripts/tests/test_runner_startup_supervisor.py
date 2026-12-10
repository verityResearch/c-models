"""Run only trusted short Python fixtures in disposable supervisor processes."""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import runner_startup_supervisor as supervisor


def isolated_observation(source, *, timeout=2, output_limit=65536, setup=''):
    if sys.platform != 'linux':
        pytest.skip('actual Linux subreaper lifecycle; no portable fallback')
    script = f'''
import json, sys
sys.path.insert(0, {str(Path(supervisor.__file__).parent)!r})
import runner_startup_supervisor as s
{setup}
print(json.dumps(s._observe([sys.executable, '-I', '-S', '-c', {source!r}], timeout={timeout!r}, output_limit={output_limit!r})))
'''
    result = subprocess.run([sys.executable, '-I', '-S', '-c', script],
                            capture_output=True, check=True, timeout=10)
    return json.loads(result.stdout)


@pytest.mark.parametrize('exitcode', [0, 7, 153])
def test_completed_child_preserves_status(exitcode):
    result = isolated_observation(f'import sys; print("version"); sys.exit({exitcode})')
    assert result['returncode'] == exitcode
    assert result['cleanup_passed'] is True
    assert result['observation_error'] is None
    assert result['cleanup_error'] is None
    assert base64.b64decode(result['output_base64']) == b'version\n'


def test_timeout_does_not_invent_exitcode():
    result = isolated_observation('import time; time.sleep(30)', timeout=0.1)
    assert result['returncode'] is None
    assert result['observation_error'] == 'deadline exceeded'
    assert result['cleanup_passed'] is True


def test_output_overflow_is_bounded():
    result = isolated_observation('import os; os.write(1, b"x" * 10000)', output_limit=1024)
    assert result['returncode'] is None
    assert result['observation_error'] == 'output bound exceeded'
    assert result['output_bytes'] == 1024
    assert len(base64.b64decode(result['output_base64'])) == 1024
    assert result['cleanup_passed'] is True


def test_orphan_with_open_pipe_is_killed_and_reaped():
    result = isolated_observation('''import os, time
if os.fork() == 0:
    time.sleep(30)
else:
    os._exit(0)
''')
    assert result['returncode'] is None
    assert result['observation_error'] == 'exited child left descendant output pipe'
    assert result['cleanup_passed'] is True
    assert result['adopted_children_reaped'] == 1


def test_closed_pipe_orphan_is_still_killed_and_reaped():
    result = isolated_observation('''import os, time
if os.fork() == 0:
    os.close(1)
    os.close(2)
    time.sleep(30)
else:
    os._exit(0)
''')
    assert result['returncode'] == 0
    assert result['cleanup_passed'] is True
    assert result['adopted_children_reaped'] == 1


def test_signal_exit_preserved():
    result = isolated_observation('import os, signal; os.kill(os.getpid(), signal.SIGTERM)')
    assert result['returncode'] == -15
    assert result['cleanup_passed'] is True


def test_exact_output_boundary():
    result = isolated_observation('import os; os.write(1, b"x" * 65536)')
    assert result['returncode'] == 0
    assert result['output_bytes'] == 65536


def test_cleanup_failure_never_keeps_success_code():
    result = isolated_observation('pass', setup='''
def fail_reap(deadline):
    raise RuntimeError('simulated failure after leader reap')
s._reap_adopted = fail_reap
''')
    assert result['returncode'] is None
    assert result['observation_error'] is None
    assert result['cleanup_passed'] is False
    assert result['cleanup_error'] == 'reap: RuntimeError'


def test_observation_error_survives_cleanup_failure():
    result = isolated_observation('import time; time.sleep(30)', timeout=.1, setup='''
def fail_reap(deadline):
    raise RuntimeError('simulated failure after leader reap')
s._reap_adopted = fail_reap
''')
    assert result['returncode'] is None
    assert result['observation_error'] == 'deadline exceeded'
    assert result['cleanup_error'] == 'reap: RuntimeError'


def test_actual_child_environment_and_umask():
    result = isolated_observation('import os,json; print(json.dumps(dict(os.environ))); print(oct(os.umask(0o077)))')
    rows = base64.b64decode(result['output_base64']).decode().splitlines()
    assert json.loads(rows[0]) == supervisor.runtime_environment()
    assert rows[1] == '0o77'


def test_fixed_public_command_and_environment(monkeypatch):
    captured = {}
    def observe(command, **kwargs):
        captured.update(command=command, **kwargs)
        return {'sentinel': True}
    monkeypatch.setattr(supervisor, '_observe', observe)
    monkeypatch.setenv('LD_PRELOAD', '/untrusted')
    assert supervisor.observe_listener() == {'sentinel': True}
    assert captured == {'command': ['/runner/bin/Runner.Listener', '--version']}
    assert supervisor.runtime_environment() == {
        'PATH': '/usr/bin', 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
        'HOME': '/tmp', 'TMPDIR': '/tmp', 'DOTNET_EnableDiagnostics': '0'}


def test_failed_cleanup_never_exports(monkeypatch):
    observed = {'cleanup_passed': False, 'returncode': None, 'cleanup_error': 'reap'}
    monkeypatch.setattr(supervisor, 'observe_listener', lambda: observed)
    monkeypatch.setattr(supervisor, 'collect_diagnostics', lambda _fd: pytest.fail('exported'))
    result = supervisor.supervise_and_export(42)
    assert result['observation'] == observed
    assert result['diagnostics'] is None
    assert result['export_error'] == 'cleanup incomplete; export withheld'


@pytest.mark.parametrize('code', [0, 153, None])
def test_export_preserves_original_status(monkeypatch, code):
    observed = {'cleanup_passed': True, 'returncode': code}
    monkeypatch.setattr(supervisor, 'observe_listener', lambda: observed)
    monkeypatch.setattr(supervisor, 'collect_diagnostics', lambda fd: {'test_fd': fd})
    result = supervisor.supervise_and_export(42)
    assert result['observation'] == observed
    assert result['diagnostics'] == {'test_fd': 42}
    assert result['export_error'] is None
    assert 'passed' not in result


def test_export_error_preserves_nonzero_exit(monkeypatch):
    observed = {'cleanup_passed': True, 'returncode': 153}
    monkeypatch.setattr(supervisor, 'observe_listener', lambda: observed)
    def fail(_fd):
        raise ValueError('diagnostic changed')
    monkeypatch.setattr(supervisor, 'collect_diagnostics', fail)
    result = supervisor.supervise_and_export(42)
    assert result['observation']['returncode'] == 153
    assert result['diagnostics'] is None
    assert result['export_error'] == 'ValueError'


@pytest.mark.parametrize('code', [0, 7])
@pytest.mark.skipif(sys.platform != 'linux', reason='actual Linux subreaper lifecycle')
def test_real_child_log_export_after_reaping(tmp_path, code):
    child_source = f'''import os, sys
with open({str(tmp_path / 'Runner_test.log')!r}, 'wb') as stream:
    stream.write(b'trusted log\\n')
print('version')
sys.exit({code})
'''
    script = f'''
import json, os, sys
sys.path.insert(0, {str(Path(supervisor.__file__).parent)!r})
import runner_startup_supervisor as s
s.observe_listener = lambda: s._observe([sys.executable, '-I', '-S', '-c', {child_source!r}])
fd = os.open({str(tmp_path)!r}, os.O_RDONLY | os.O_DIRECTORY)
try:
    result = s.supervise_and_export(fd)
    os.fstat(fd)
    print(json.dumps(result))
finally:
    os.close(fd)
'''
    completed = subprocess.run([sys.executable, '-I', '-S', '-c', script],
                               capture_output=True, check=True, timeout=10)
    result = json.loads(completed.stdout)
    assert result['observation']['returncode'] == code
    assert result['observation']['cleanup_passed'] is True
    assert result['export_error'] is None
    assert base64.b64decode(result['diagnostics']['files'][0]['base64']) == b'trusted log\n'


def test_import_does_not_enable_subreaper_or_start_child(monkeypatch):
    import importlib
    monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: pytest.fail('child'))
    monkeypatch.setattr(supervisor.ctypes, 'CDLL', lambda *_a, **_k: pytest.fail('subreaper'))
    importlib.reload(supervisor)


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux child census')
def test_existing_child_refused_without_reaping_or_signalling():
    child = subprocess.Popen([sys.executable, '-I', '-S', '-c', 'import time; time.sleep(30)'])
    try:
        with pytest.raises(supervisor.SupervisorRejected, match='existing children'):
            supervisor._require_childless()
        assert child.poll() is None
    finally:
        child.kill()
        child.wait(timeout=5)


@pytest.mark.parametrize('timeout,limit', [(0, 1), (21, 1), (1, 0), (1, 65537), (True, 1)])
def test_bad_bounds_refuse_before_subreaper(monkeypatch, timeout, limit):
    monkeypatch.setattr(supervisor, '_enable_subreaper', lambda: pytest.fail('changed process'))
    with pytest.raises(supervisor.SupervisorRejected, match='bound'):
        supervisor._observe(['/unused'], timeout=timeout, output_limit=limit)


def test_non_linux_refuses_before_child_census(monkeypatch):
    monkeypatch.setattr(supervisor.sys, 'platform', 'darwin')
    monkeypatch.setattr(supervisor, '_require_childless', lambda: pytest.fail('child census'))
    with pytest.raises(supervisor.SupervisorRejected, match='Linux'):
        supervisor._enable_subreaper()

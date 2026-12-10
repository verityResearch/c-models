"""Dedicated-process Listener observer prerequisite; no executing CLI.

Not integrated with the root fixture. The future caller must provide reviewed
private namespaces/storage and inspect actual credentials and limits. This
module never raises resource limits, mounts storage or grants startup success.
"""

from __future__ import annotations

import base64
import ctypes
import os
import selectors
import signal
import subprocess
import sys
import time

from runner_diagnostic_export import collect_diagnostics


MAX_OUTPUT = 64 * 1024
CLEANUP_SECONDS = 5


class SupervisorRejected(ValueError):
    """Observation cannot start safely in this process."""


def runtime_environment() -> dict[str, str]:
    """The existing fixed six-entry Listener environment."""
    return {'PATH': '/usr/bin', 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
            'HOME': '/tmp', 'TMPDIR': '/tmp', 'DOTNET_EnableDiagnostics': '0'}


def _require_childless() -> None:
    try:
        os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return
    raise SupervisorRejected('dedicated supervisor has existing children')


def _enable_subreaper() -> None:
    if sys.platform != 'linux':
        raise SupervisorRejected('Linux subreaper required')
    _require_childless()
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.restype = ctypes.c_int
    # prctl is variadic: explicitly supply full-width optional arguments.
    zero = ctypes.c_ulong(0)
    if prctl(ctypes.c_int(36), ctypes.c_ulong(1), zero, zero, zero) != 0:
        raise SupervisorRejected('subreaper setup failed')
    enabled = ctypes.c_int(0)
    if prctl(ctypes.c_int(37), ctypes.byref(enabled), zero, zero, zero) != 0 or enabled.value != 1:
        raise SupervisorRejected('subreaper readback failed')


def _reap_adopted(deadline: float) -> int:
    count = 0
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return count
        if pid:
            count += 1
            if time.monotonic() >= deadline:
                raise SupervisorRejected('descendant cleanup deadline exceeded')
        elif time.monotonic() >= deadline:
            raise SupervisorRejected('descendant cleanup deadline exceeded')
        else:
            time.sleep(.01)


def _observe(command: list[str], *, timeout: float = 20, output_limit: int = MAX_OUTPUT) -> dict:
    """Private test seam; production entry fixes argv and all bounds below.

    Must run in a dedicated process: subreaper state is process-wide. Only its
    new child group is signalled. Escaped live descendants deny export rather
    than authorizing wider host signalling; the outer PID namespace is needed.
    """
    if (type(timeout) not in (int, float) or not 0 < timeout <= 20
            or type(output_limit) is not int or not 0 < output_limit <= MAX_OUTPUT):
        raise SupervisorRejected('invalid observation bound')
    _enable_subreaper()
    output = bytearray()
    result = {'authority': 'listener_supervision_not_startup', 'returncode': None,
              'observation_error': None, 'cleanup_error': None, 'cleanup_passed': False,
              'adopted_children_reaped': 0}
    selector = selectors.DefaultSelector()
    try:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, close_fds=True, start_new_session=True,
                                 env=runtime_environment(), umask=0o077)
    except BaseException:
        selector.close()
        raise
    observed = False
    try:
        assert child.stdout is not None
        os.set_blocking(child.stdout.fileno(), False)
        selector.register(child.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SupervisorRejected('deadline exceeded')
            if selector.select(min(remaining, .05)):
                data = os.read(child.stdout.fileno(), min(65536, output_limit + 1 - len(output)))
                if not data:
                    break
                available = output_limit - len(output)
                output.extend(data[:available])
                if len(data) > available:
                    raise SupervisorRejected('output bound exceeded')
            elif os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                raise SupervisorRejected('exited child left descendant output pipe')
        while os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
            if time.monotonic() >= deadline:
                raise SupervisorRejected('deadline exceeded')
            time.sleep(.01)
        observed = True
    except SupervisorRejected as error:
        result['observation_error'] = str(error)
    except BaseException as error:
        result['observation_error'] = 'observation failed: ' + type(error).__name__
    finally:
        errors = []
        deadline = time.monotonic() + CLEANUP_SECONDS
        # WNOWAIT keeps the leader PID reserved until this group signal.
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except BaseException as error:
            errors.append('kill: ' + type(error).__name__)
        try:
            selector.close()
            if child.stdout is not None:
                child.stdout.close()
        except BaseException as error:
            errors.append('close: ' + type(error).__name__)
        try:
            child.wait(timeout=max(.001, deadline - time.monotonic()))
            result['adopted_children_reaped'] = _reap_adopted(deadline)
        except BaseException as error:
            errors.append('reap: ' + type(error).__name__)
        result['cleanup_passed'] = not errors
        result['cleanup_error'] = '; '.join(errors) if errors else None
        if observed and not errors:
            result['returncode'] = child.returncode
    result.update(output_bytes=len(output), output_base64=base64.b64encode(output).decode('ascii'))
    return result


def observe_listener() -> dict:
    """Observe only the fixed trusted Listener version child, without export."""
    return _observe(['/runner/bin/Runner.Listener', '--version'])


def supervise_and_export(directory_fd: int) -> dict:
    """Compose observation and export without converting either to startup.

    The caller validates and pins private diagnostic storage before invocation.
    This function must run in the same dedicated process as the observer.
    """
    observation = observe_listener()
    result = {'authority': 'listener_supervision_and_export_not_startup',
              'observation': observation, 'diagnostics': None, 'export_error': None}
    if observation['cleanup_passed'] is not True:
        result['export_error'] = 'cleanup incomplete; export withheld'
        return result
    try:
        result['diagnostics'] = collect_diagnostics(directory_fd)
    except Exception as error:
        # Retain original runtime evidence; do not serialize arbitrary exception
        # text or claim an incomplete diagnostic collection is complete.
        result['export_error'] = type(error).__name__
    return result

"""Linux-only external lifetime owner for bounded Docker acceptance workers."""
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def _processes():
    rows = {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
            rows[int(entry.name)] = (int(fields[1]), int(fields[19]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return rows


def _descendants(parent, rows):
    found = set()
    pending = {parent}
    while pending:
        following = {pid for pid, (ppid, _) in rows.items() if ppid in pending} - found
        found.update(following)
        pending = following
    return {pid: rows[pid][1] for pid in found}


def _kill_owned(identities):
    current = _processes()
    for pid, started in identities.items():
        if current.get(pid, (None, None))[1] == started:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def cleanup_containers(label):
    """Bounded removal and independent absence check for only this run label."""
    if re.fullmatch(r'com\.cmodels\.strict-c\.owner=[0-9a-f]{32}', label) is None:
        raise ValueError('Invalid validation owner label')
    removed = []
    for _ in range(3):
        result = subprocess.run(['docker', 'ps', '-aq', '--filter', 'label='+label],
                                capture_output=True, text=True, timeout=15)
        if result.returncode != 0:
            return {'verified': False, 'error': 'container-list-failed', 'removed': removed}
        ids = result.stdout.split()
        if len(ids) > 512 or any(re.fullmatch(r'[0-9a-f]{12,64}', value) is None for value in ids):
            return {'verified': False, 'error': 'invalid-container-list', 'removed': removed}
        if not ids:
            return {'verified': True, 'removed': removed}
        result = subprocess.run(['docker', 'rm', '-f', *ids],
                                capture_output=True, text=True, timeout=15)
        removed.extend(ids)
        if result.returncode != 0:
            return {'verified': False, 'error': 'container-removal-failed', 'removed': removed}
    return {'verified': False, 'error': 'container-cleanup-unconfirmed', 'removed': removed}


def supervise(argv, label, seconds, receipt_path, *, cleanup=cleanup_containers):
    """Run in a dedicated process; reap even descendants that create sessions.

    SIGTERM/SIGINT/SIGHUP and the deadline produce failed/incomplete receipts. SIGKILL
    or host loss cannot be recovered in-process; the initial label receipt is
    deliberately written before launch for external recovery.
    """
    if not 0 < seconds <= 900:
        raise ValueError('Invalid validation deadline')
    if re.fullmatch(r'com\.cmodels\.strict-c\.owner=[0-9a-f]{32}', label) is None:
        raise ValueError('Invalid validation owner label')
    if _descendants(os.getpid(), _processes()):
        raise RuntimeError('Supervisor requires its own process without existing children')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'Cannot establish child subreaper')
    interrupted = []
    previous = {}
    def on_signal(number, frame):
        if number not in interrupted:
            interrupted.append(number)
    report = {'owner_label': label, 'status': 'incomplete', 'passed': False,
              'worker_returncode': None, 'cleanup': {'verified': False}}
    with Path(receipt_path).open('x', encoding='utf-8') as output:
        def save():
            output.seek(0)
            json.dump(report, output, indent=2)
            output.write('\n')
            output.truncate()
            output.flush()
            os.fsync(output.fileno())
        save()
        process = None
        try:
            for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                previous[number] = signal.signal(number, on_signal)
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, start_new_session=True,
                                       env={'PATH': '/usr/bin:/bin'})
            deadline = time.monotonic()+seconds
            while process.poll() is None and not interrupted and time.monotonic() < deadline:
                time.sleep(min(.1, max(0, deadline-time.monotonic())))
            report['status'] = ('signal' if interrupted else
                'timeout' if process.poll() is None else 'completed' if process.returncode == 0 else 'worker_failed')
        except Exception as error:
            report['error'] = f'{type(error).__name__}: {error}'
        finally:
            try:
                # Once the worker is killed it cannot spawn more. Its detached
                # children become ours through subreaper adoption and are killed
                # on subsequent scans, using PID/start-time identity checks.
                for _ in range(20):
                    owned = _descendants(os.getpid(), _processes())
                    _kill_owned(owned)
                    if process is not None:
                        process.poll()
                    for pid in owned:
                        if process is not None and pid == process.pid:
                            continue
                        try:
                            os.waitpid(pid, os.WNOHANG)
                        except ChildProcessError:
                            pass
                    if not _descendants(os.getpid(), _processes()):
                        break
                    time.sleep(.05)
                report['process_cleanup_verified'] = not _descendants(os.getpid(), _processes())
                if process is not None:
                    report['worker_returncode'] = process.poll()
                report['cleanup'] = cleanup(label)
                report['passed'] = (report['status'] == 'completed'
                    and report['worker_returncode'] == 0 and report['process_cleanup_verified']
                    and report['cleanup'].get('verified') is True and not interrupted)
            except Exception as error:
                report['cleanup_error'] = f'{type(error).__name__}: {error}'
            finally:
                report['signals'] = interrupted
                save()
                for number, handler in previous.items():
                    signal.signal(number, handler)
    return report

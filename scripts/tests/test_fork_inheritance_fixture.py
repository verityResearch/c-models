"""An isolated fork fixture must prove execution and fail closed on child faults."""

import io
import os
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace

import pytest

import _fork_inheritance_fixture as isolation
from _fork_inheritance_fixture import FORK_TEST_NODES, isolated_fork_inheritance_test


def _fixture(tmp_path: Path, body: str) -> str:
    nodeid = FORK_TEST_NODES[0]
    filename, name = nodeid.split("::")
    source = tmp_path / filename
    source.parent.mkdir(parents=True)
    source.write_text(
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "from _fork_inheritance_fixture import isolated_fork_inheritance_test\n"
        f"def {name}(request):\n"
        "    if isolated_fork_inheritance_test(request.node.nodeid):\n"
        "        return\n"
        + "".join("    " + line + "\n" for line in body.splitlines()),
        encoding="utf-8",
    )
    return nodeid


def test_threaded_parent_never_forks_but_exact_child_does(tmp_path, monkeypatch):
    proof = tmp_path / "fork-proof"
    nodeid = _fixture(tmp_path, f"""
assert os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] == '1'
assert os.environ['OPENBLAS_NUM_THREADS'] == '1'
pid = os.fork()
if pid == 0:
    os._exit(0)
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0
Path({str(proof)!r}).write_text(str(os.getpid()))
""".strip())
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait, name="fork-fixture-parent-thread")
    thread.start()

    def forbidden_parent_fork():
        raise AssertionError("fork attempted in multithreaded pytest parent")

    monkeypatch.setattr(os, "fork", forbidden_parent_fork)
    try:
        assert isolated_fork_inheritance_test(nodeid, root=tmp_path)
    finally:
        stop.set()
        thread.join(timeout=2)
    assert not thread.is_alive()
    assert int(proof.read_text()) != os.getpid()


@pytest.mark.parametrize("body, expected", [
    ("assert False, 'inherited assertion failed'", "inherited assertion failed"),
    ("pytest.skip('cannot execute fixture')", "exactly one passing test"),
    ("os._exit(0)", "result report"),
])
def test_child_failure_or_nonexecution_never_becomes_success(tmp_path, body, expected):
    nodeid = _fixture(tmp_path, body)
    with pytest.raises(AssertionError, match=expected):
        isolated_fork_inheritance_test(nodeid, root=tmp_path)


@pytest.mark.parametrize("ignore_term", [False, True])
def test_timeout_terminates_and_reaps_fixture_process(tmp_path, monkeypatch, ignore_term):
    proof = tmp_path / "child-pid"
    nodeid = _fixture(tmp_path, f"""
if {ignore_term!r}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(proof)!r}).write_text(str(os.getpid()))
time.sleep(60)
""".strip())
    monkeypatch.setattr(isolation, "_TERM_GRACE_SECONDS", 0.2)
    start = time.monotonic()
    with pytest.raises(AssertionError, match="timed out"):
        isolated_fork_inheritance_test(nodeid, root=tmp_path, timeout=2)
    assert time.monotonic() - start < 8
    child_pid = int(proof.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_timeout_also_terminates_inherited_process_group_child(tmp_path):
    proof = tmp_path / "child-pids"
    nodeid = _fixture(tmp_path, f"""
worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
def reap_worker(signum, frame):
    worker.wait(timeout=1)
    raise SystemExit(128 + signum)
signal.signal(signal.SIGTERM, reap_worker)
Path({str(proof)!r}).write_text(str(os.getpid()) + ':' + str(worker.pid))
time.sleep(60)
""".strip())
    with pytest.raises(AssertionError, match="timed out"):
        isolated_fork_inheritance_test(nodeid, root=tmp_path, timeout=2)
    for raw_pid in proof.read_text().split(":"):
        with pytest.raises(ProcessLookupError):
            os.kill(int(raw_pid), 0)


@pytest.mark.parametrize("guard", ["", "0:wrong-node", "123:" + FORK_TEST_NODES[0]])
def test_invalid_recursion_guard_is_not_a_fallback(monkeypatch, guard):
    monkeypatch.setenv(isolation._CHILD_MARKER, guard)
    with pytest.raises(AssertionError, match="recursion guard"):
        isolated_fork_inheritance_test(FORK_TEST_NODES[0])


def test_exact_child_guard_runs_original_body_without_respawning(monkeypatch):
    nodeid = FORK_TEST_NODES[0]
    monkeypatch.setenv(isolation._CHILD_MARKER, f"{os.getppid()}:{nodeid}")
    assert isolated_fork_inheritance_test(nodeid) is False


def test_helper_refuses_unscoped_test_selection():
    with pytest.raises(AssertionError, match="not a scoped"):
        isolated_fork_inheritance_test("tests/test_verified_dataset_io.py")


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), 31, True])
def test_helper_refuses_unbounded_or_invalid_deadline(timeout):
    with pytest.raises(AssertionError, match="positive bounded timeout"):
        isolated_fork_inheritance_test(FORK_TEST_NODES[0], timeout=timeout)


@pytest.mark.parametrize("abort", ["timeout", "interrupt", "read_error"])
def test_exited_leader_does_not_hide_descendant_held_pipe(tmp_path, monkeypatch, abort):
    proof = tmp_path / "pipe-owner"
    nodeid = _fixture(tmp_path, f"""
worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
Path({str(proof)!r}).write_text(str(worker.pid))
os._exit(0)
""".strip())
    original = isolation.subprocess.Popen.communicate
    injected = False

    def interrupted_communication(process, *args, **kwargs):
        nonlocal injected
        if not injected:
            injected = True
            deadline = time.monotonic() + 2
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert process.poll() is not None
            assert proof.exists()
            if abort == "interrupt":
                raise KeyboardInterrupt
            raise OSError("injected pipe read failure")
        return original(process, *args, **kwargs)

    if abort != "timeout":
        monkeypatch.setattr(isolation.subprocess.Popen, "communicate", interrupted_communication)
    exception = {"timeout": AssertionError, "interrupt": KeyboardInterrupt,
                 "read_error": OSError}[abort]
    try:
        with pytest.raises(exception, match="timed out" if abort == "timeout" else None):
            isolated_fork_inheritance_test(nodeid, root=tmp_path, timeout=2)
        worker_pid = int(proof.read_text())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(worker_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            pytest.fail("descendant survived its isolated fixture")
    finally:
        # Keep this regression's own deliberate sleeper bounded if cleanup is
        # broken by a future change. This PID was created by this fixture.
        if proof.exists():
            try:
                os.kill(int(proof.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("body_fails", [False, True])
def test_closed_stdio_descendant_is_killed_even_after_leader_exit(
        tmp_path, monkeypatch, body_fails):
    proof = tmp_path / "closed-stdio-child"
    ready = tmp_path / "worker-ready"
    worker_code = (
        "import signal, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(ready)!r}).write_text('ready'); time.sleep(60)"
    )
    nodeid = _fixture(tmp_path, f"""
worker_pid = os.fork()
if worker_pid == 0:
    descriptor = os.open(os.devnull, os.O_RDWR)
    for target in (0, 1, 2):
        os.dup2(descriptor, target)
    if descriptor > 2:
        os.close(descriptor)
    os.execl(sys.executable, sys.executable, '-c', {worker_code!r})
Path({str(proof)!r}).write_text(str(worker_pid))
deadline = time.monotonic() + 2
while not Path({str(ready)!r}).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
assert Path({str(ready)!r}).exists()
assert not {body_fails!r}, 'deliberate fixture failure'
""".strip())
    monkeypatch.setattr(isolation, "_TERM_GRACE_SECONDS", 0.3)
    expected = "deliberate fixture failure" if body_fails else "left a descendant"
    try:
        with pytest.raises(AssertionError, match=expected):
            isolated_fork_inheritance_test(nodeid, root=tmp_path)
        with pytest.raises(ProcessLookupError):
            os.kill(int(proof.read_text()), 0)
    finally:
        if proof.exists():
            try:
                os.kill(int(proof.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_unresolved_group_is_explicit_failure_not_success(monkeypatch):
    signals = []
    reaped = []
    output = io.StringIO("child output")
    process = SimpleNamespace(
        pid=12345, stdout=output,
        poll=lambda: 0,
        communicate=lambda **_: ("child output", None),
        wait=lambda **_: reaped.append(True),
    )
    monkeypatch.setattr(isolation.os, "killpg", lambda pid, sig: signals.append(sig))
    monkeypatch.setattr(isolation, "_group_exists", lambda _: True)
    monkeypatch.setattr(isolation, "_TERM_GRACE_SECONDS", 0.01)
    with pytest.raises(AssertionError, match="group or output pipe remained"):
        isolation._stop_group(process)
    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert reaped == [True]
    assert output.closed


def test_persistent_output_failure_cannot_prevent_group_kill(tmp_path, monkeypatch):
    proof = tmp_path / "read-fault-pids"
    nodeid = _fixture(tmp_path, f"""
signal.signal(signal.SIGTERM, signal.SIG_IGN)
worker_pid = os.fork()
if worker_pid == 0:
    time.sleep(60)
    os._exit(0)
Path({str(proof)!r}).write_text(str(os.getpid()) + ':' + str(worker_pid))
time.sleep(60)
""".strip())
    processes = []

    def broken_output(process, *args, **kwargs):
        if process not in processes:
            processes.append(process)
        deadline = time.monotonic() + 2
        while not proof.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert proof.exists()
        raise OSError("persistent output read fault")

    monkeypatch.setattr(isolation.subprocess.Popen, "communicate", broken_output)
    monkeypatch.setattr(isolation, "_TERM_GRACE_SECONDS", 0.3)
    try:
        with pytest.raises(OSError, match="persistent output read fault"):
            isolated_fork_inheritance_test(nodeid, root=tmp_path)
        for raw_pid in proof.read_text().split(":"):
            with pytest.raises(ProcessLookupError):
                os.kill(int(raw_pid), 0)
    finally:
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)
            if process.stdout is not None:
                process.stdout.close()


@pytest.mark.parametrize("classname", [
    "tests.test_strict_c_composite_admission", "tests.test_unrelated", None,
])
def test_receipt_requires_exact_module_classname(tmp_path, classname):
    nodeid = FORK_TEST_NODES[0]
    report = tmp_path / "result.xml"
    module_attribute = "" if classname is None else f' classname="{classname}"'
    report.write_text(
        '<testsuites><testsuite tests="1" errors="0" failures="0" skipped="0">'
        f'<testcase name="{nodeid.split("::")[-1]}"{module_attribute}/>'
        '</testsuite></testsuites>', encoding="utf-8",
    )
    if classname == "tests.test_strict_c_composite_admission":
        isolation._check_report(report, nodeid)
    else:
        with pytest.raises(AssertionError, match="exactly one passing test"):
            isolation._check_report(report, nodeid)

"""Run only the fork-inheritance fixtures in a fresh, bounded pytest process."""

import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET


FORK_TEST_NODES = (
    "tests/test_strict_c_composite_admission.py::"
    "test_forked_child_loses_capabilities_without_unlocking_parent",
    "tests/test_strict_c_generation_admission.py::"
    "test_forked_context_exit_does_not_close_reused_child_descriptors",
    "tests/test_verified_dataset_io.py::"
    "test_forked_child_drops_inherited_reentrant_lock_state",
)
_CHILD_MARKER = "C_MODELS_FORK_FIXTURE_CHILD"
_TERM_GRACE_SECONDS = 2.0
_MAX_TIMEOUT_SECONDS = 30.0


def _group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _stopped_output(process: subprocess.Popen[str]) -> str:
    """Collect diagnostics after termination; read faults cannot inhibit signals."""
    try:
        output, _ = process.communicate(timeout=_TERM_GRACE_SECONDS)
        return output
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        if process.stdout is not None:
            process.stdout.close()
        process.wait(timeout=_TERM_GRACE_SECONDS)
        return f"terminated fixture output unavailable: {exc}"


def _stop_group(process: subprocess.Popen[str]) -> str:
    """Stop/reap only the process group created for this fixture invocation."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + _TERM_GRACE_SECONDS
        while time.monotonic() < deadline:
            process.poll()  # Reap the leader without depending on pipe reads.
            if not _group_exists(process.pid):
                return _stopped_output(process)
            # EOF/leader exit does not prove descendants with closed stdio died.
            time.sleep(0.01)
    # No success is possible here. Reap the leader, but do not claim cleanup of
    # an unreaped group or a pipe held by a child that escaped this session.
    if process.stdout is not None:
        process.stdout.close()
    process.wait(timeout=_TERM_GRACE_SECONDS)
    raise AssertionError("isolated fixture group or output pipe remained after termination")


def _check_report(report: Path, nodeid: str) -> None:
    try:
        root = ET.parse(report).getroot()
        suites = list(root.iter("testsuite"))
        cases = list(root.iter("testcase"))
        module = nodeid.split("::", 1)[0].removesuffix(".py").replace("/", ".")
        passed = (
            sum(int(suite.attrib["tests"]) for suite in suites) == 1
            and all(int(suite.attrib[field]) == 0 for suite in suites
                    for field in ("errors", "failures", "skipped"))
            and len(cases) == 1
            and cases[0].get("name") == nodeid.split("::")[-1]
            and cases[0].get("classname") == module
            and not any(list(root.iter(tag)) for tag in ("error", "failure", "skipped"))
        )
    except (OSError, ET.ParseError, KeyError, ValueError) as exc:
        raise AssertionError(f"isolated fork fixture has no valid result report: {exc}") from exc
    if not passed:
        raise AssertionError("isolated fork fixture must report exactly one passing test")


def isolated_fork_inheritance_test(
        nodeid: str, *, root: Path = Path(__file__).resolve().parents[1],
        timeout: float = 30.0) -> bool:
    """Return true after a checked child run, false only inside that child."""
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or not 0 < timeout <= _MAX_TIMEOUT_SECONDS):
        raise AssertionError("isolated fork fixture requires a positive bounded timeout")
    if nodeid not in FORK_TEST_NODES:
        raise AssertionError(f"not a scoped fork-inheritance node: {nodeid}")
    guard = os.environ.get(_CHILD_MARKER)
    if guard is not None:
        if guard != f"{os.getppid()}:{nodeid}":
            raise AssertionError("invalid isolated fork fixture recursion guard")
        return False

    env = dict(os.environ)
    env.update({
        _CHILD_MARKER: f"{os.getpid()}:{nodeid}",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "PYTHONWARNINGS": "error",
        "PYTHONPATH": os.pathsep.join(
            (str(root), str(root.parent), str(Path(__file__).resolve().parent))),
    })
    for key in ("PYTEST_CURRENT_TEST", "PYTEST_PLUGINS"):
        env.pop(key, None)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    with tempfile.TemporaryDirectory(prefix="c-models-fork-fixture-") as directory:
        report = Path(directory) / "result.xml"
        command = [
            sys.executable, "-m", "pytest", "-q", "-s", "-W", "error",
            "-p", "no:cacheprovider", "-o", "addopts=", f"--rootdir={root}",
            f"--junitxml={report}", nodeid,
        ]
        process = subprocess.Popen(
            command, cwd=root, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            output = _stop_group(process)
            raise AssertionError(
                f"isolated fork fixture timed out after {timeout}s:\n{output[-8000:]}"
            ) from exc
        except BaseException:
            # The leader can already have exited while a descendant still owns
            # stdout. Its exit does not establish that this group is finished.
            _stop_group(process)
            raise
        try:
            if process.returncode != 0:
                raise AssertionError(
                    f"isolated fork fixture failed (exit {process.returncode}):\n{output[-8000:]}"
                )
            _check_report(report, nodeid)
            if _group_exists(process.pid):
                raise AssertionError("passing isolated fixture left a descendant process group")
        except BaseException:
            _stop_group(process)
            raise
    return True

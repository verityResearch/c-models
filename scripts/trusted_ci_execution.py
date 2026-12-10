"""Staged portable-CI process execution and observations, not native admission.

The complete host profile, extra-gate driver and Actions aggregate are separate
requirements. Only explicitly approved trusted jobs may use this executor;
its fixture API and self-reported receipts do not authorize production work.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
import re
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import time
from typing import Any, cast

import pytest

from pytest_collection_capture import CollectionCapture, _source_observation
import trusted_ci_shards as planning

MAX_BYTES = 128 * 1024 * 1024
MAX_NODES = 200_000
MAX_SECONDS = 10_800
REQUEST_KEYS = {"schema_version", "repo", "manifest", "source_commit", "manifest_sha256",
                "half", "group", "mode", "run_id", "attempt", "component", "cwd",
                "env", "files", "argv"}
RESULT_KEYS = {"schema_version", "request", "status", "returncode", "timed_out",
               "output_limit_exceeded", "wall_seconds", "pytest", "source_after",
               "logs", "errors", "accepted_ci"}
CHILD_KEYS = {"schema_version", "request_sha256", "observation", "phases", "host"}
OBSERVATION_KEYS = {"exit_code", "selected", "deselected", "collection_reports", "test_reports",
                    "argv", "python_version", "python_executable", "pytest_version", "plugins",
                    "rootdir", "collection_only", "source_start", "source_finish",
                    "source_head_unchanged", "source_authenticated", "production_authority"}
BOOTSTRAP = (
    "import sys; sys.path.insert(0,sys.argv[1]); "
    "from trusted_ci_execution import child_main; sys.path.pop(0); "
    "raise SystemExit(child_main(sys.argv[2],sys.argv[3]))"
)


class ExecutionError(ValueError):
    """Missing, changed or incomplete execution evidence."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ExecutionError(message)


def _integer(value: Any, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _mapping(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    _require(type(value) is dict and set(value) == keys, label)
    return cast(dict[str, Any], value)


def _sequence(value: Any, label: str) -> list[Any]:
    _require(type(value) is list, label)
    return cast(list[Any], value)


def _bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                          separators=(",", ":")).encode("ascii")
    except (ValueError, TypeError, RecursionError) as exc:
        raise ExecutionError(f"receipt is not finite JSON: {exc}") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_bytes(value)).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Read a bounded regular receipt without following a final symlink or FIFO."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            _require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "receipt is not regular")
            raw = stream.read(MAX_BYTES + 1)
        _require(len(raw) <= MAX_BYTES, "receipt exceeds byte limit")
        value = json.loads(raw, object_pairs_hook=planning._object, parse_constant=planning._constant)
        _require(type(value) is dict, "receipt must be an object")
        return value
    except (OSError, ValueError, UnicodeError, RecursionError) as exc:
        raise ExecutionError(f"receipt unavailable: {exc}") from exc


def _write(path: Path, value: Any) -> None:
    """Publish once in the newly owned private output directory; never overwrite."""
    raw = _bytes(value)
    _require(len(raw) + 1 <= MAX_BYTES, "receipt exceeds byte limit")
    temporary = path.with_name("." + path.name + ".partial")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path, follow_symlinks=False)
    finally:
        temporary.unlink()
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _source_matches(observation: Any, request: dict[str, Any]) -> bool:
    return (type(observation) is dict and observation.get("status") == "observed"
            and observation.get("head") == request["source_commit"]
            and observation.get("git_toplevel") == request["repo"]
            and observation.get("worktree_clean") is True)


def make_request(repo: Path, manifest: Path, half: str, group: str, mode: str,
                 *, run_id: int, attempt: int,
                 cstrict_dir: Path | None = None) -> dict[str, Any]:
    """Derive one nonempty component operation from the actual staged plan.

    Run/attempt values are declared context, not authenticated GitHub evidence.
    Collection always uses the complete unsharded group, not only this half.
    """
    _require(sys.platform == "linux", "Linux execution context required")
    _require(type(half) is str and type(group) is str
             and half in planning.HALF_IDS and group in planning.GROUPS, "unknown half or group")
    _require(type(mode) is str and mode in {"collect", "execute", "parity-collect", "parity"}, "unknown operation")
    _require(_integer(run_id, 1, 2**63 - 1) and _integer(attempt, 1, 2**31 - 1),
             "positive run and attempt required")
    repo, manifest = repo.resolve(strict=True), manifest.absolute()
    _require(manifest.is_relative_to(repo), "manifest must belong to source checkout")
    try:
        plan = planning.build_plan(manifest, repo)
        data = planning.validate_manifest(manifest, repo)
        planning._git(repo, "ls-files", "--error-unmatch", "--", str(manifest.relative_to(repo)))
        index = planning._git(repo, "ls-files", "-v", "-z").split("\0")
    except planning.ShardPlanError as exc:
        raise ExecutionError(str(exc)) from exc
    _require(not plan["worktree_dirty"], "clean committed source required")
    _require(all(row.startswith("H ") for row in index if row),
             "hidden or nonstandard Git index flags deny source observation")
    files = [row["path"] for row in data["files"]
             if planning._group(row["path"]) == group
             and (mode == "collect" or row["half"] == half)]
    parity = mode in {"parity-collect", "parity"}
    if parity:
        _require(group == "gem_pipeline" and data["extra_gates"]["strict-parity"]["half"] == half,
                 "strict parity belongs only to its assigned GEM gate")
        _require(cstrict_dir is not None, "strict parity build directory required")
        assert cstrict_dir is not None
        _require(cstrict_dir.is_absolute() and cstrict_dir.is_dir()
                 and cstrict_dir.resolve(strict=True) == cstrict_dir,
                 "strict parity directory must be real and absolute")
        files = ["gem_pipeline/tests/test_cstrict_verify.py"]
    else:
        _require(cstrict_dir is None, "unexpected parity directory")
    _require(bool(files), "empty group selection")
    component = "scripts" if group.startswith("scripts-") else group
    cwd = str(repo / component)
    arguments = ["-q", "--durations=0", "--durations-min=0", "--rootdir", cwd]
    if mode in {"collect", "parity-collect"}:
        arguments.append("--collect-only")
    result = {
        "schema_version": 1, "repo": str(repo), "manifest": str(manifest),
        "source_commit": plan["source_commit"], "manifest_sha256": plan["manifest_sha256"],
        "half": half, "group": group, "mode": mode, "run_id": run_id, "attempt": attempt,
        "component": component, "cwd": cwd,
        "env": {"PYTHONPATH": ".:.." if component == "scripts" else ".." if component == "tests" else "."},
        "files": files, "argv": arguments + ["--", *[path[len(component) + 1:] for path in files]],
    }
    if parity:
        result["env"].update(CSTRICT_DIR=str(cstrict_dir),
                             CSTRICT_PARITY_STRICT="1", CSTRICT_PARITY_ALLOW_SKIP="0")
    _require(_source_matches(_source_observation(str(repo)), result),
             "independent clean Git observation differs")
    return result


def _verify_request(request: dict[str, Any]) -> None:
    _require(type(request) is dict and set(request) == REQUEST_KEYS, "request keys mismatch")
    _require(type(request["schema_version"]) is int and request["schema_version"] == 1,
             "request schema mismatch")
    _require(type(request["env"]) is dict, "request environment must be an object")
    try:
        parity_dir = request["env"].get("CSTRICT_DIR")
        actual = make_request(Path(request["repo"]), Path(request["manifest"]),
                              request["half"], request["group"], request["mode"],
                              run_id=request["run_id"], attempt=request["attempt"],
                              cstrict_dir=None if parity_dir is None else Path(parity_dir))
        _require(_bytes(actual) == _bytes(request), "request differs from current source plan")
    except (TypeError, OSError, KeyError) as exc:
        raise ExecutionError(f"malformed request: {exc}") from exc


class _Capture(CollectionCapture):
    """Keep the legacy observer unchanged; add exact phase observations separately."""

    def __init__(self) -> None:
        super().__init__()
        self.phases: list[dict[str, Any]] = []

    def pytest_runtest_logreport(self, report: Any) -> None:
        super().pytest_runtest_logreport(report)
        duration = report.duration
        _require(type(duration) in (float, int) and math.isfinite(duration)
                 and 0 <= duration <= 86_400, "invalid pytest duration")
        # Pytest's built-in and older pytest-subtests reports carry context.
        # They supplement, not replace, the parent item's terminal protocol.
        context = getattr(report, "context", None)
        self.phases.append({
            "nodeid": report.nodeid, "phase": report.when, "outcome": report.outcome,
            "duration_ns": round(duration * 1_000_000_000),
            "wasxfail": getattr(report, "wasxfail", None),
            "subtest": None if context is None else repr(context),
        })


def child_main(request_path: str, receipt_path: str) -> int:
    """Run exactly one fresh pytest invocation, then publish its terminal observation."""
    request = read_json(Path(request_path))
    _verify_request(request)
    _require(str(Path.cwd().resolve()) == request["cwd"], "wrong child cwd")
    _require(all(os.environ.get(key) == value for key, value in request["env"].items()),
             "wrong child request environment")
    _require(not os.environ.get("PYTEST_ADDOPTS") and not os.environ.get("PYTEST_PLUGINS"),
             "ambient pytest argument/plugin injection denied")
    capture = _Capture()
    code = int(pytest.main(request["argv"], plugins=[capture]))
    observation = capture.result(code)
    _write(Path(receipt_path), {
        "schema_version": 1, "request_sha256": _digest(request),
        "observation": observation, "phases": capture.phases, "host": socket.gethostname(),
    })
    return code


def _node_file(nodeid: Any, request: dict[str, Any]) -> str:
    _require(type(nodeid) is str and 0 < len(nodeid) <= MAX_BYTES, "invalid node identity")
    filename = request["component"] + "/" + nodeid.split("::", 1)[0]
    _require(filename in request["files"], "node outside requested files")
    return filename


def validate_result(result: dict[str, Any], expected: dict[str, Any]) -> None:
    """Check a complete successful process observation against independent request data.

    This does not authenticate the host, Actions context, stored log bytes or
    producer. The aggregate must bind those independently before accepting CI.
    """
    _require(type(result) is dict and set(result) == RESULT_KEYS, "result keys mismatch")
    _require(type(result["schema_version"]) is int and result["schema_version"] == 1,
             "result schema mismatch")
    _require(type(expected) is dict and set(expected) == REQUEST_KEYS, "expected request mismatch")
    _require(_bytes(result["request"]) == _bytes(expected), "request binding mismatch")
    _require(result["status"] == "passed" and result["accepted_ci"] is False
             and result["timed_out"] is False and result["output_limit_exceeded"] is False
             and result["errors"] == [] and type(result["returncode"]) is int
             and result["returncode"] == 0, "process did not complete successfully")
    _require(type(result["wall_seconds"]) in (int, float)
             and math.isfinite(result["wall_seconds"]) and result["wall_seconds"] >= 0,
             "invalid wall time")
    _require(_source_matches(result["source_after"], expected), "source changed after process")
    logs = _mapping(result["logs"], {"stdout", "stderr"}, "missing diagnostic log bindings")
    for raw_log in logs.values():
        log = _mapping(raw_log, {"sha256", "bytes"}, "invalid diagnostic log keys")
        _require(type(log["sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}", log["sha256"]) is not None
                 and _integer(log["bytes"], 0, MAX_BYTES), "invalid diagnostic log binding")
    child = _mapping(result["pytest"], CHILD_KEYS, "missing or malformed pytest receipt")
    _require(type(child["schema_version"]) is int and child["schema_version"] == 1
             and child["request_sha256"] == _digest(expected), "pytest request binding mismatch")
    _require(type(child["host"]) is str and 0 < len(child["host"]) <= 255, "host observation absent")
    obs = _mapping(child["observation"], OBSERVATION_KEYS, "missing or unknown pytest observations")
    _require(all(type(obs[key]) is str and bool(obs[key]) for key in
                 ("python_version", "python_executable", "pytest_version")), "runtime observations absent")
    _require(type(obs["plugins"]) is list and bool(obs["plugins"])
             and all(type(name) is str for name in obs["plugins"])
             and len(obs["plugins"]) == len(set(obs["plugins"])), "invalid plugin census")
    _require(type(obs.get("exit_code")) is int and obs["exit_code"] == result["returncode"],
             "pytest/process exits differ")
    _require(obs.get("source_authenticated") is False and obs.get("production_authority") is False,
             "unsupported source authority claim")
    _require(_source_matches(obs.get("source_start"), expected)
             and _source_matches(obs.get("source_finish"), expected)
             and obs.get("source_head_unchanged") is True, "pytest source binding differs")
    _require(obs.get("rootdir") == expected["cwd"] and obs.get("argv") == expected["argv"],
             "pytest root or arguments differ")
    _require(obs.get("collection_only") is (expected["mode"] in {"collect", "parity-collect"}), "wrong operation mode")
    _require(obs.get("deselected") == [], "deselected tests cannot count as coverage")
    nodes = _sequence(obs.get("selected"), "selected node array missing")
    _require(0 < len(nodes) <= MAX_NODES, "empty or oversized collection")
    _require(all(type(node) is str for node in nodes) and len(nodes) == len(set(nodes)),
             "duplicate or malformed nodes")
    covered = {_node_file(node, expected) for node in nodes}
    collection = _sequence(obs.get("collection_reports"), "missing collection reports")
    _require(len(collection) <= MAX_NODES, "oversized collection reports")
    for raw_row in collection:
        row = _mapping(raw_row, {"nodeid", "phase", "outcome", "detail"}, "collection report keys mismatch")
        _require(all(type(value) is str for value in row.values()) and row["phase"] == "collect"
                 and row["outcome"] in {"passed", "skipped"}, "collection failed or malformed")
        if row["nodeid"].split("::", 1)[0].endswith(".py"):
            covered.add(_node_file(row["nodeid"], expected))
        if expected["mode"] in {"parity", "parity-collect"}:
            _require(row["outcome"] == "passed", "strict parity collection cannot skip")
        if row["outcome"] == "skipped":
            _require(bool(row["detail"]), "collection skip reason missing")
    _require(covered == set(expected["files"]), "requested files absent from collection")
    phases = _sequence(child["phases"], "phase array missing")
    reports = _sequence(obs.get("test_reports"), "test report array missing")
    _require(len(phases) == len(reports)
             and len(phases) <= MAX_NODES * 20, "phase observations missing or oversized")
    if expected["mode"] in {"collect", "parity-collect"}:
        _require(phases == [], "collection operation executed tests")
        return
    regular: dict[str, list[dict[str, Any]]] = {node: [] for node in nodes}
    for raw_phase, raw_original in zip(phases, reports, strict=True):
        phase = _mapping(raw_phase, {
            "nodeid", "phase", "outcome", "duration_ns", "wasxfail", "subtest"}, "phase keys mismatch")
        original = _mapping(raw_original, {"nodeid", "phase", "outcome", "detail"}, "legacy phase keys mismatch")
        _require(all(type(value) is str for value in original.values()), "legacy phase shape mismatch")
        _require(all(phase[key] == original[key] for key in ("nodeid", "phase", "outcome")),
                 "phase observations disagree")
        _require(phase["nodeid"] in regular and phase["phase"] in {"setup", "call", "teardown"}
                 and phase["outcome"] in {"passed", "skipped"}, "unknown or failed phase")
        _require(_integer(phase["duration_ns"], 0, 86_400_000_000_000), "invalid phase duration")
        _require(phase["wasxfail"] is None or type(phase["wasxfail"]) is str, "invalid xfail reason")
        if expected["mode"] == "parity":
            _require(phase["outcome"] == "passed" and phase["wasxfail"] is None,
                     "strict parity cannot skip or xfail")
        if phase["outcome"] == "skipped":
            _require(bool(original["detail"]) or bool(phase["wasxfail"]), "skip reason missing")
        if phase["subtest"] is not None:
            _require(type(phase["subtest"]) is str and bool(phase["subtest"])
                     and phase["phase"] == "call", "invalid subtest observation")
        else:
            regular[phase["nodeid"]].append(phase)
    for rows in regular.values():
        names = [row["phase"] for row in rows]
        _require(names in (["setup", "call", "teardown"], ["setup", "teardown"]),
                 "missing, duplicate or unordered terminal test phases")
        _require((names == ["setup", "teardown"]) == (rows[0]["outcome"] == "skipped"),
                 "missing call without setup skip")


def _launch(argv: list[str], cwd: str, env: dict[str, str], output: Path,
            timeout: float) -> tuple[int, bool, bool, float]:
    """Own one new process group; native job-descendant cleanup is a separate gate."""
    started = time.monotonic()
    timed_out = exceeded = False
    with (output / "stdout.log").open("xb") as stdout, (output / "stderr.log").open("xb") as stderr:
        child = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            while child.poll() is None:
                timed_out = time.monotonic() - started >= timeout
                exceeded = any(os.fstat(stream.fileno()).st_size > MAX_BYTES for stream in (stdout, stderr))
                if timed_out or exceeded:
                    break
                time.sleep(0.05)
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait(timeout=5)
        exceeded = exceeded or any(os.fstat(stream.fileno()).st_size > MAX_BYTES for stream in (stdout, stderr))
        code = child.wait(timeout=5)
        return code, timed_out, exceeded, time.monotonic() - started


def execute(request: dict[str, Any], output: Path, *, python: str | None = None,
            timeout: float = MAX_SECONDS,
            environment: dict[str, str] | None = None) -> dict[str, Any]:
    """Execute one approved component request with private, no-overwrite diagnostics.

    Native use still requires published source, complete profile and host
    admission. This library performs no installation or runner activation.
    """
    _verify_request(request)
    parent_env = dict(os.environ) if environment is None else dict(environment)
    _require(not parent_env.get("PYTEST_ADDOPTS") and not parent_env.get("PYTEST_PLUGINS"),
             "supplied pytest argument/plugin injection denied")
    _require(not os.environ.get("PYTEST_ADDOPTS") and not os.environ.get("PYTEST_PLUGINS"),
             "ambient pytest argument/plugin injection denied")
    _require(type(timeout) in (int, float) and math.isfinite(timeout) and 0 < timeout <= MAX_SECONDS,
             "invalid process deadline")
    output = output.absolute()
    try:
        output.mkdir(mode=0o700)
    except OSError as exc:
        raise ExecutionError(f"fresh private output required: {exc}") from exc
    _write(output / "request.json", request)
    executable = python or str(Path(request["repo"]) / ".ci-venv/bin/python")
    argv = [executable, "-B", "-c", BOOTSTRAP, str(Path(request["repo"]) / "scripts"),
            str(output / "request.json"), str(output / "pytest.json")]
    result: dict[str, Any] = {
        "schema_version": 1, "request": json.loads(_bytes(request)), "status": "passed",
        "returncode": None, "timed_out": False, "output_limit_exceeded": False,
        "wall_seconds": 0.0, "pytest": None, "source_after": None,
        "logs": {}, "errors": [], "accepted_ci": False,
    }
    try:
        env = dict(parent_env, **request["env"])
        code, timed_out, exceeded, elapsed = _launch(argv, request["cwd"], env, output, timeout)
        result.update(returncode=code, timed_out=timed_out, output_limit_exceeded=exceeded,
                      wall_seconds=elapsed)
        result["pytest"] = read_json(output / "pytest.json")
    except (OSError, ExecutionError, subprocess.SubprocessError) as exc:
        result["errors"].append(str(exc))
    result["source_after"] = _source_observation(request["repo"])
    for name in ("stdout", "stderr"):
        path = output / (name + ".log")
        if path.is_file():
            with path.open("rb") as stream:
                result["logs"][name] = {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                                        "bytes": path.stat().st_size}
    try:
        _verify_request(request)
        validate_result(result, request)
    except (ExecutionError, KeyError, TypeError) as exc:
        result["status"] = "failed"
        result["errors"].append(str(exc))
    _write(output / "result.json", result)
    return result


def compare_group(baseline: dict[str, Any], executions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare a full collection and disjoint executions; never accept a CI run.

    A future aggregate must independently bind this comparison to the approved
    manifest/Actions attempt and complete profile and extra-gate observations.
    """
    validate_result(baseline, baseline["request"])
    request = baseline["request"]
    _require(request["mode"] == "collect", "unsharded collection receipt required")
    _require(type(executions) is list and 0 < len(executions) <= 2, "execution halves missing or duplicated")
    nodes: list[str] = []
    files: list[str] = []
    halves: set[str] = set()
    skips: list[tuple[str, str]] = []
    def collection_skips(row: dict[str, Any]) -> list[tuple[str, str]]:
        return [(item["nodeid"], item["detail"].replace(row["request"]["repo"], "<repo>"))
                for item in row["pytest"]["observation"]["collection_reports"]
                if item["outcome"] == "skipped"]
    for row in executions:
        validate_result(row, row["request"])
        current = row["request"]
        _require(current["mode"] == "execute" and current["half"] in planning.HALF_IDS
                 and current["half"] not in halves, "duplicate or wrong execution half")
        _require(all(current[key] == request[key] for key in
                     ("source_commit", "manifest_sha256", "run_id", "attempt", "group", "component")),
                 "mixed source, plan, group or attempt")
        halves.add(current["half"])
        nodes.extend(row["pytest"]["observation"]["selected"])
        files.extend(current["files"])
        skips.extend(collection_skips(row))
    _require(len(files) == len(set(files)) and set(files) == set(request["files"]),
             "file coverage missing or overlapping")
    _require(Counter(nodes) == Counter(baseline["pytest"]["observation"]["selected"]),
             "unsharded node collection differs from execution")
    _require(Counter(skips) == Counter(collection_skips(baseline)), "collection skip coverage differs")
    return {"collection_matches": True, "nodes": len(nodes), "files": len(files),
            "accepted_ci": False, "source_authenticated": False}

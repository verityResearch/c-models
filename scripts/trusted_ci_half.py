"""Complete staged CI half execution; native admission and Actions trust are external.

This library installs nothing and grants no production authority. Invoke it only
inside an independently admitted, published-source job. Source development tests
replace native profile/build operations and run owned literal Python fixtures.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import shutil
import subprocess
import sys
import time
from typing import Any

import yaml

import trusted_ci_execution as execution
import trusted_ci_shards as planning

PINS = {
    "STRICT_C_GCC_MAJOR": "13",
    "STRICT_C_VERIFIER_IMAGE_ID": "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db",
    "THINK_V1_TOKENIZER_SHA256": "642f5854907ac758e47db9003e4f8bf460896eecf1d0edb8a90ca469f4205cf0",
    "CSTRICT_FORK_REF": "afa60b4e0ec083d0592817e54dbda1e24c4b17aa",
}
CSTRICT_URL = "https://github.com/TonyRHouston/llama.cpp.git"
IMAGE_TAG = "cmodels-strict-c-verifier:ubuntu24"
DOCKER_PROFILE_FORMAT = (
    '{"ID":{{json .ID}},"ServerVersion":{{json .ServerVersion}},'
    '"DockerRootDir":{{json .DockerRootDir}},"Driver":{{json .Driver}}}'
)
DPKG_STATUS = Path("/var/lib/dpkg/status")
PYTHON_PROBE = (
    "import json,sys; print(json.dumps({'version':list(sys.version_info[:3]),"
    "'executable':sys.executable,'prefix':sys.prefix}))"
)
RESOLVER_PROBE = (
    "from src.verification import engine; "
    "engine._GCC_RESOLVED=False; engine._GCC_BINARY_CACHE=None; "
    "print(engine._resolve_gcc())"
)
_require = execution._require


def _read(path: Path) -> bytes:
    """Read one bounded regular file without following its final component."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        _require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "nonregular profile/log file")
        raw = stream.read(execution.MAX_BYTES + 1)
    _require(len(raw) <= execution.MAX_BYTES, "profile/log file exceeds limit")
    return raw


def _hash(path: Path) -> str:
    return hashlib.sha256(_read(path)).hexdigest()


def _json(raw: str) -> Any:
    return json.loads(raw, object_pairs_hook=planning._object, parse_constant=planning._constant)


def _environment(repo: Path) -> dict[str, str]:
    raw = _read(repo / ".github/workflows/ci.yml").decode("utf-8")
    workflow = yaml.safe_load(raw)
    _require(type(workflow) is dict and workflow.get("env") == PINS, "workflow profile pins differ")
    for key in PINS:
        _require(len(re.findall(r"^  " + key + r":", raw, re.MULTILINE)) == 1,
                 "duplicate or absent workflow pin")
    env = dict(os.environ)
    # Actions API/upload credentials belong to the adapter, not test/build children.
    for key in ("GH_TOKEN", "GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN", "ACTIONS_ID_TOKEN_REQUEST_TOKEN"):
        env.pop(key, None)
    for key, expected in PINS.items():
        _require(env.get(key, expected) == expected, "ambient profile pin differs: " + key)
        env[key] = expected
    _require(env.get("STRICT_C_SANDBOX", "").lower() not in {"0", "off", "false", "no", "host"},
             "host verifier fallback denied")
    _require(env.get("CSTRICT_PARITY_ALLOW_SKIP", "0") == "0", "parity outage skip denied")
    _require(env.get("CSTRICT_PARITY_STRICT", "0") == "0", "ordinary and strict parity modes must stay separate")
    _require(not env.get("PYTEST_ADDOPTS") and not env.get("PYTEST_PLUGINS"),
             "ambient pytest injection denied")
    _require(not env.get("CSTRICT_DIR"), "ambient c-strict build override denied")
    _require(env.get("CSTRICT_FORK_URL", CSTRICT_URL) == CSTRICT_URL, "private source override denied")
    _require(env.get("STRICT_C_SANDBOX_IMAGE", IMAGE_TAG) in {IMAGE_TAG, PINS["STRICT_C_VERIFIER_IMAGE_ID"]},
             "sandbox image override denied")
    _require(not env.get("PYTHONHOME"), "ambient Python home override denied")
    env.pop("PYTHONPATH", None)
    env["PATH"] = str(repo / ".ci-venv/bin") + os.pathsep + env.get("PATH", os.defpath)
    env["VIRTUAL_ENV"] = str(repo / ".ci-venv")
    env.update(STRICT_C_SANDBOX="on", STRICT_C_SANDBOX_IMAGE=PINS["STRICT_C_VERIFIER_IMAGE_ID"],
               CSTRICT_PARITY_ALLOW_SKIP="0", CSTRICT_PARITY_STRICT="0", GIT_TERMINAL_PROMPT="0")
    return env


class _Runner:
    """One private diagnostic tree and a finite total deadline, not host admission."""

    def __init__(self, repo: Path, output: Path, python: str,
                 env: dict[str, str], timeout: float) -> None:
        self.repo, self.output, self.python, self.env = repo, output, python, env
        self.deadline = time.monotonic() + timeout
        self.commands: dict[str, Any] = {}
        (output / "commands").mkdir(mode=0o700)
        self.cstrict = output / "cstrict-source"
        self.half = ""
        self.manifest = repo / ".github/ci/trusted-two-host-shards.json"
        self.run_id = self.attempt = 0

    def remaining(self) -> float:
        value = self.deadline - time.monotonic()
        _require(value > 0, "whole-half deadline expired")
        return min(value, execution.MAX_SECONDS)

    def command(self, name: str, argv: list[str], cwd: Path,
                *, env: dict[str, str] | None = None) -> str:
        _require(re.fullmatch(r"[a-z0-9-]+", name) is not None and name not in self.commands,
                 "duplicate or unsafe command identity")
        directory = self.output / "commands" / name
        directory.mkdir(mode=0o700)
        result: dict[str, Any] = {
            "argv": argv, "cwd": str(cwd), "returncode": None, "timed_out": False,
            "output_limit_exceeded": False, "wall_seconds": 0.0, "logs": {},
            "status": "failed", "errors": [],
        }
        stdout = ""
        try:
            code, timed_out, exceeded, seconds = execution._launch(
                argv, str(cwd), self.env if env is None else env, directory, self.remaining())
            result.update(returncode=code, timed_out=timed_out, output_limit_exceeded=exceeded,
                          wall_seconds=seconds)
            for key in ("stdout", "stderr"):
                raw = _read(directory / (key + ".log"))
                result["logs"][key] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                if key == "stdout":
                    stdout = raw.decode("utf-8", errors="strict").strip()
            _require(code == 0 and not timed_out and not exceeded, "command did not complete: " + name)
            result["status"] = "passed"
        except BaseException as exc:
            result["errors"].append(type(exc).__name__ + ": " + str(exc))
            if not isinstance(exc, Exception):
                raise
        finally:
            self.commands[name] = result
            execution._write(directory / "command.json", result)
        _require(result["status"] == "passed", "command failed; see retained diagnostics: " + name)
        return stdout


def _prepare_cstrict(runner: _Runner) -> None:
    root = runner.cstrict
    root.mkdir(mode=0o700)
    runner.command("cstrict-init", ["git", "init", "--quiet", str(root)], runner.repo)
    runner.command("cstrict-remote", ["git", "-C", str(root), "remote", "add", "origin", CSTRICT_URL], runner.repo)
    runner.command("cstrict-fetch", ["git", "-C", str(root), "fetch", "--depth", "1", "origin",
                                     PINS["CSTRICT_FORK_REF"]], runner.repo)
    actual = runner.command("cstrict-fetch-head", ["git", "-C", str(root), "rev-parse", "FETCH_HEAD"], runner.repo)
    _require(actual == PINS["CSTRICT_FORK_REF"], "fetched c-strict ref differs")
    runner.command("cstrict-checkout", ["git", "-C", str(root), "checkout", "--detach", "FETCH_HEAD"], runner.repo)
    directory = root / "c-strict"
    _require(directory.is_dir() and directory.resolve() == directory, "c-strict source directory absent or aliased")


def _profile(runner: _Runner, *, prepare: bool) -> dict[str, Any]:
    prefix = "pre" if prepare else "post"
    package_digest = _hash(DPKG_STATUS)
    runtime = execution._mapping(
        _json(runner.command(prefix + "-python", [runner.python, "-c", PYTHON_PROBE], runner.repo)),
        {"version", "executable", "prefix"}, "Python observation malformed")
    _require(type(runtime["version"]) is list and len(runtime["version"]) == 3
             and all(type(value) is int for value in runtime["version"])
             and runtime["version"][:2] == [3, 12], "Python 3.12 required")
    _require(type(runtime["executable"]) is str and type(runtime["prefix"]) is str,
             "Python identity missing")
    _require(Path(runtime["prefix"]).resolve() == (runner.repo / ".ci-venv").resolve(),
             "job-local .ci-venv required")
    interpreter_digest = _hash(Path(runtime["executable"]).resolve(strict=True))
    gcc_path = shutil.which("gcc-13", path=runner.env.get("PATH"))
    _require(gcc_path is not None, "gcc-13 executable absent")
    assert gcc_path is not None
    gcc_digest = _hash(Path(gcc_path).resolve(strict=True))
    gcc = runner.command(prefix + "-gcc", ["gcc-13", "-dumpfullversion"], runner.repo)
    _require(re.fullmatch(r"13\.[0-9]+(?:\.[0-9]+)?", gcc) is not None, "GCC 13 required")
    resolver_env = dict(runner.env, PYTHONPATH=".")
    resolved = runner.command(prefix + "-resolver", [runner.python, "-c", RESOLVER_PROBE],
                              runner.repo / "strict_c_pipeline", env=resolver_env)
    _require(resolved == "gcc-13", "engine selected a different GCC")
    docker = _json(runner.command(prefix + "-docker", ["docker", "info", "--format", DOCKER_PROFILE_FORMAT], runner.repo))
    _require(type(docker) is dict and all(type(docker.get(key)) is str and docker[key]
             for key in ("ID", "ServerVersion", "DockerRootDir", "Driver")), "Docker identity absent")
    identity = {key: docker[key] for key in ("ID", "ServerVersion", "DockerRootDir", "Driver")}
    image = runner.command(prefix + "-image", ["docker", "image", "inspect", IMAGE_TAG,
                                              "--format", "{{.Id}}"], runner.repo)
    _require(image == PINS["STRICT_C_VERIFIER_IMAGE_ID"], "immutable Docker image differs")
    tokenizer = _hash(runner.repo / "gem_pipeline/artifacts/tokenizer.think-v1.json")
    _require(tokenizer == PINS["THINK_V1_TOKENIZER_SHA256"], "tokenizer pin differs")
    runner.command(prefix + "-pip-check", [runner.python, "-m", "pip", "check"], runner.repo)
    packages = execution._sequence(_json(runner.command(
        prefix + "-packages", [runner.python, "-m", "pip", "list", "--format=json"], runner.repo)),
        "venv package census absent")
    _require(bool(packages), "venv package census empty")
    packages = [execution._mapping(row, {"name", "version"}, "invalid package census") for row in packages]
    for row in packages:
        _require(all(type(value) is str and value for value in row.values()), "invalid package census")
    _require(len({row["name"].casefold() for row in packages}) == len(packages), "duplicate packages")
    packages = sorted(packages, key=lambda row: row["name"].casefold())
    if prepare:
        _prepare_cstrict(runner)
    cstrict = runner.command(prefix + "-cstrict-head",
                             ["git", "-C", str(runner.cstrict), "rev-parse", "HEAD"], runner.repo)
    _require(cstrict == PINS["CSTRICT_FORK_REF"], "c-strict checkout pin differs")
    dirty = runner.command(prefix + "-cstrict-state",
                            ["git", "-C", str(runner.cstrict), "status", "--porcelain", "--untracked-files=no"], runner.repo)
    _require(not dirty, "tracked private c-strict source changed")
    index = runner.command(prefix + "-cstrict-index",
                           ["git", "-C", str(runner.cstrict), "ls-files", "-v", "-z"], runner.repo)
    _require(bool(index) and all(row.startswith("H ") for row in index.split("\0") if row),
             "hidden private source index flags denied")
    return {"dpkg_sha256": package_digest, "python": runtime, "interpreter_sha256": interpreter_digest,
            "gcc": gcc, "gcc_sha256": gcc_digest, "resolver": resolved, "docker": identity, "image": image,
            "tokenizer_sha256": tokenizer, "packages": packages, "cstrict_commit": cstrict}


def _extra_gate(runner: _Runner, name: str) -> dict[str, Any]:
    if name == "pyright":
        runner.command("pyright", [runner.python, "scripts/check_typecheck.py"], runner.repo)
        return {"status": "passed", "command": "pyright"}
    if name == "gem-smoke":
        runner.command("gem-smoke", [runner.python, "main.py"], runner.repo / "gem_pipeline",
                       env=dict(runner.env, PYTHONPATH="."))
        return {"status": "passed", "command": "gem-smoke"}
    _require(name == "strict-parity", "unknown extra gate")
    source = runner.cstrict / "c-strict"
    build = source / "build"
    _require(not build.exists() and not build.is_symlink(), "fresh c-strict build directory required")
    runner.command("parity-configure", ["cmake", "-S", str(source), "-B", str(build),
                                       "-DCMAKE_BUILD_TYPE=Release"], runner.repo)
    runner.command("parity-build", ["cmake", "--build", str(build), "--target", "llamachat", "-j1"], runner.repo)
    library = _hash(build / "libllamachat.a")
    rows = {}
    for mode in ("parity-collect", "parity"):
        request = execution.make_request(runner.repo, runner.manifest, runner.half, "gem_pipeline", mode,
                                         run_id=runner.run_id, attempt=runner.attempt, cstrict_dir=source)
        result = execution.execute(request, runner.output / mode, python=runner.python,
                                   timeout=runner.remaining(), environment=runner.env)
        execution.validate_result(result, request)
        rows[mode] = result
    _require(Counter(rows["parity-collect"]["pytest"]["observation"]["selected"])
             == Counter(rows["parity"]["pytest"]["observation"]["selected"]), "strict parity collection differs")
    _require(_hash(build / "libllamachat.a") == library, "parity library changed during test")
    return {"status": "passed", "library_sha256": library, "operations": rows}


def run_half(repo: Path, manifest: Path, half: str, output: Path, *,
             run_id: int, attempt: int, python: str | None = None,
             timeout: float = execution.MAX_SECONDS) -> dict[str, Any]:
    """Run the complete staged half inside a separately admitted native job.

    No activation or authenticated Actions acceptance is provided by this API.
    Existing output is preserved; partial results and command logs are retained.
    """
    repo, manifest = repo.resolve(strict=True), manifest.absolute()
    anchor = execution.make_request(repo, manifest, half, "scripts-core", "collect", run_id=run_id, attempt=attempt)
    plan = planning.build_plan(manifest, repo)
    env = _environment(repo)
    _require(type(timeout) in (int, float) and math.isfinite(timeout)
             and 0 < timeout <= execution.MAX_SECONDS, "invalid whole-half deadline")
    output = output.absolute()
    _require(output.parent.resolve(strict=True) == output.parent, "real output parent required")
    try:
        output.mkdir(mode=0o700)
    except OSError as exc:
        raise execution.ExecutionError("fresh half output required") from exc
    runner = _Runner(repo, output, python or str(repo / ".ci-venv/bin/python"), env, timeout)
    runner.half, runner.manifest, runner.run_id, runner.attempt = half, manifest, run_id, attempt
    result: dict[str, Any] = {
        "schema_version": 1, "request": anchor, "plan": plan, "pins": dict(PINS),
        "status": "failed", "accepted_ci": False, "profiles": {}, "collections": {},
        "executions": {}, "extra_gates": {}, "commands": runner.commands, "errors": [],
        "wall_seconds": 0.0,
    }
    started = time.monotonic()
    execution._write(output / "half-request.json", {"request": anchor, "plan": plan, "pins": PINS})
    try:
        result["profiles"]["pre"] = _profile(runner, prepare=True)
        gates = plan["halves"][half]["extra_gates"]
        # Keep cheap type failures ahead of every expensive component process.
        # Ownership still comes from the complete manifest, not a second gate.
        if "pyright" in gates:
            result["extra_gates"]["pyright"] = _extra_gate(runner, "pyright")
            _require(result["extra_gates"]["pyright"].get("status") == "passed", "extra gate failed")
        assigned = {row["group"] for row in plan["halves"][half]["pytest"]}
        for group in planning.GROUPS:
            for mode in ("collect", "execute"):
                if mode == "execute" and group not in assigned:
                    continue
                request = execution.make_request(repo, manifest, half, group, mode,
                                                 run_id=run_id, attempt=attempt)
                operation = execution.execute(request, output / (group + "-" + mode),
                                              python=runner.python, timeout=runner.remaining(),
                                              environment=env)
                target = result["collections"] if mode == "collect" else result["executions"]
                target[group] = operation
                _require(operation.get("status") == "passed", "component operation failed")
                execution.validate_result(operation, request)
                if mode == "execute":
                    baseline = result["collections"][group]["pytest"]["observation"]
                    selected = {path for path in request["files"]}
                    wanted_nodes = [node for node in baseline["selected"]
                                    if request["component"] + "/" + node.split("::", 1)[0] in selected]
                    _require(Counter(wanted_nodes) == Counter(operation["pytest"]["observation"]["selected"]),
                             "assigned execution differs from baseline nodes")
        for gate in gates:
            if gate == "pyright":
                continue
            result["extra_gates"][gate] = _extra_gate(runner, gate)
            _require(result["extra_gates"][gate].get("status") == "passed", "extra gate failed")
        _require(set(result["collections"]) == set(planning.GROUPS)
                 and set(result["executions"]) == assigned
                 and set(result["extra_gates"]) == set(plan["halves"][half]["extra_gates"]),
                 "whole-half operations incomplete")
    except BaseException as exc:
        result["errors"].append(type(exc).__name__ + ": " + str(exc))
        if not isinstance(exc, Exception):
            raise
    finally:
        try:
            result["profiles"]["post"] = _profile(runner, prepare=False)
            _require(result["profiles"].get("pre") == result["profiles"]["post"],
                     "host, package or toolchain state changed")
            execution._verify_request(anchor)
            _require(planning.build_plan(manifest, repo) == plan, "half plan changed")
            runner.remaining()
        except BaseException as exc:
            result["errors"].append(type(exc).__name__ + ": " + str(exc))
            if not isinstance(exc, Exception):
                raise
        finally:
            result["wall_seconds"] = time.monotonic() - started
            result["status"] = "passed" if not result["errors"] else "failed"
            execution._write(output / "half.json", result)
    return result

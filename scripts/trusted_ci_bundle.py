"""Strict portable CI bundles; provider/job authentication is a separate layer."""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Any
import zipfile

import trusted_ci_accepted_base as identity
import trusted_ci_execution as execution
import trusted_ci_half as driver
import trusted_ci_shards as planning

MAX_TOTAL = 256 * 1024 * 1024
MAX_ENTRIES = 1024
PRODUCER_KEYS = {"schema_version", "run_id", "attempt", "head_sha", "repository_id",
                 "repository", "workflow_id", "workflow_path", "job_id", "job_name",
                 "runner_id", "runner_name", "host", "repo", "output"}
HALF_KEYS = {"schema_version", "request", "plan", "pins", "status", "accepted_ci", "profiles",
             "collections", "executions", "extra_gates", "commands", "errors", "wall_seconds"}
COMMAND_KEYS = {"argv", "cwd", "returncode", "timed_out", "output_limit_exceeded", "wall_seconds",
                "logs", "status", "errors"}
PROFILE_KEYS = {"dpkg_sha256", "python", "interpreter_sha256", "gcc", "gcc_sha256", "resolver",
                "docker", "image", "tokenizer_sha256", "packages", "cstrict_commit"}


class BundleError(ValueError):
    """Malformed or incomplete observations cannot count as portable CI."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise BundleError(message)


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _mapping(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    try:
        return execution._mapping(value, keys, label)
    except execution.ExecutionError as exc:
        raise BundleError(str(exc)) from exc


def _json(raw: bytes) -> dict[str, Any]:
    require(len(raw) <= execution.MAX_BYTES, "JSON member exceeds limit")
    try:
        return identity.decode_object(raw)
    except (ValueError, RecursionError) as exc:
        raise BundleError("invalid receipt JSON") from exc


def _name(name: str) -> None:
    require(bool(name) and len(name) <= 256 and all(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", part) is not None
        and part not in {".", ".."} for part in name.split("/")), "unsafe archive name")


def decode_zip(raw: bytes) -> dict[str, bytes]:
    """Decode bounded regular members in memory; never extract filesystem paths."""
    require(type(raw) is bytes and 0 < len(raw) <= MAX_TOTAL, "archive byte limit")
    result: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            require(0 < len(members) <= MAX_ENTRIES, "archive member count")
            require(sum(row.file_size for row in members) <= MAX_TOTAL, "inflated archive limit")
            for row in members:
                _name(row.filename)
                mode = (row.external_attr >> 16) & 0o170000
                require(row.orig_filename == row.filename and row.filename not in result
                        and not row.is_dir() and mode in {0, stat.S_IFREG}
                        and not row.flag_bits & 1 and row.compress_type in {
                            zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                        and 0 <= row.file_size <= MAX_TOTAL, "duplicate or nonregular archive member")
                with archive.open(row) as stream:
                    value = stream.read(min(row.file_size, MAX_TOTAL) + 1)
                require(len(value) == row.file_size, "archive member length differs")
                result[row.filename] = value
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise BundleError("archive unavailable or malformed: " + str(exc)) from exc
    return result


def artifact_files(raw: bytes, metadata: dict[str, Any]) -> dict[str, bytes]:
    """Require the exact provider archive digest before decoding its one bundle."""
    require(type(metadata.get("size_in_bytes")) is int and metadata["size_in_bytes"] == len(raw),
            "artifact size differs")
    require(metadata.get("digest") == "sha256:" + sha256(raw), "artifact digest differs")
    outer = decode_zip(raw)
    require(set(outer) == {"bundle.zip"}, "artifact must contain exactly bundle.zip")
    return decode_zip(outer["bundle.zip"])


def _file(output: Path, relative: str) -> bytes:
    _name(relative)
    path = output / relative
    require(path.resolve(strict=True) == path and path.is_relative_to(output), "aliased bundle input")
    return driver._read(path)


def write_bundle(output: Path, producer: dict[str, Any], destination: Path) -> None:
    """Publish only explicit diagnostics; never include private source or build trees."""
    output = output.resolve(strict=True)
    half = _json(_file(output, "half.json"))
    candidates = {"half.json", "half-request.json"}
    for group in planning.GROUPS:
        for mode in ("collect", "execute"):
            candidates.update(group + "-" + mode + "/" + leaf for leaf in (
                "request.json", "result.json", "pytest.json", "stdout.log", "stderr.log"))
    for mode in ("parity", "parity-collect"):
        candidates.update(mode + "/" + leaf for leaf in (
            "request.json", "result.json", "pytest.json", "stdout.log", "stderr.log"))
    require(type(half.get("commands")) is dict, "command census missing")
    for name in half["commands"]:
        require(type(name) is str and re.fullmatch(r"[a-z0-9-]+", name) is not None, "unsafe command")
        candidates.update("commands/" + name + "/" + leaf for leaf in ("command.json", "stdout.log", "stderr.log"))
    files = {"producer.json": execution._bytes(producer)}
    for name in sorted(candidates):
        if (output / name).exists() or (output / name).is_symlink():
            files[name] = _file(output, name)
    require(len(files) <= MAX_ENTRIES and sum(map(len, files.values())) <= MAX_TOTAL, "bundle too large")
    temporary = io.BytesIO()
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in sorted(files.items()):
            archive.writestr(name, value)
    raw = temporary.getvalue()
    require(len(raw) <= MAX_TOTAL, "compressed bundle too large")
    # Exclusive publication only; a partial archive cannot count as accepted CI.
    with destination.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _absolute(value: Any) -> str:
    require(type(value) is str and value.startswith("/") and len(value) <= 4096
            and "\0" not in value and "\\" not in value
            and str(PurePosixPath(value)) == value
            and all(part not in {"..", "."} for part in PurePosixPath(value).parts), "unsafe remote root")
    return value


def _relocate(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return new + value[len(old):] if value == old or value.startswith(old + "/") else value
    if isinstance(value, list):
        return [_relocate(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: _relocate(item, old, new) for key, item in value.items()}
    return value


def context(repo: Path, run_id: int, attempt: int) -> dict[str, Any]:
    """Derive the complete validator-owned expected source, not producer selections."""
    manifest = repo / ".github/ci/trusted-two-host-shards.json"
    anchor = execution.make_request(repo, manifest, "half-a", "scripts-core", "collect",
                                    run_id=run_id, attempt=attempt)
    return {"repo": str(repo.resolve()), "anchor": anchor,
            "plan": planning.build_plan(manifest, repo),
            "manifest": planning.validate_manifest(manifest, repo)}


def expected_request(ctx: dict[str, Any], producer: dict[str, Any], half: str,
                     group: str, mode: str) -> dict[str, Any]:
    remote = producer["repo"]
    parity = mode in {"parity", "parity-collect"}
    component = "scripts" if group.startswith("scripts-") else group
    files = [row["path"] for row in ctx["manifest"]["files"] if planning._group(row["path"]) == group
             and (mode == "collect" or row["half"] == half)]
    if parity:
        require(group == "gem_pipeline" and ctx["manifest"]["extra_gates"]["strict-parity"]["half"] == half,
                "parity gate ownership differs")
        files = ["gem_pipeline/tests/test_cstrict_verify.py"]
    require(bool(files), "nonempty assigned operation required")
    cwd = remote + "/" + component
    argv = ["-q", "--durations=0", "--durations-min=0", "--rootdir", cwd]
    if mode in {"collect", "parity-collect"}:
        argv.append("--collect-only")
    env = {"PYTHONPATH": ".:.." if component == "scripts" else ".." if component == "tests" else "."}
    if parity:
        env.update(CSTRICT_DIR=producer["output"] + "/cstrict-source/c-strict",
                   CSTRICT_PARITY_STRICT="1", CSTRICT_PARITY_ALLOW_SKIP="0")
    return {
        "schema_version": 1, "repo": remote, "manifest": remote + "/.github/ci/trusted-two-host-shards.json",
        "source_commit": ctx["anchor"]["source_commit"], "manifest_sha256": ctx["anchor"]["manifest_sha256"],
        "half": half, "group": group, "mode": mode, "run_id": producer["run_id"], "attempt": producer["attempt"],
        "component": component, "cwd": cwd, "env": env, "files": files,
        "argv": argv + ["--", *[path[len(component)+1:] for path in files]],
    }


def _digest(value: Any) -> None:
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "invalid digest")


def _success(row: dict[str, Any]) -> None:
    require(row.get("status") == "passed" and row.get("errors") == []
            and type(row.get("returncode")) is int and row["returncode"] == 0
            and row.get("timed_out") is False and row.get("output_limit_exceeded") is False,
            "nonterminal or failed command")
    elapsed = row.get("wall_seconds")
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool):
        raise BundleError("invalid command duration")
    require(math.isfinite(elapsed) and 0 <= elapsed <= 10810,
            "invalid command duration")


def expected_commands(producer: dict[str, Any], gates: list[str]) -> dict[str, tuple[list[str], str]]:
    root, output = producer["repo"], producer["output"]
    python = root + "/.ci-venv/bin/python"
    private = output + "/cstrict-source"
    result = {}
    for prefix in ("pre", "post"):
        result.update({
            prefix+"-python": ([python, "-c", driver.PYTHON_PROBE], root),
            prefix+"-gcc": (["gcc-13", "-dumpfullversion"], root),
            prefix+"-resolver": ([python, "-c", driver.RESOLVER_PROBE], root+"/strict_c_pipeline"),
            prefix+"-docker": (["docker", "info", "--format", driver.DOCKER_PROFILE_FORMAT], root),
            prefix+"-image": (["docker", "image", "inspect", driver.IMAGE_TAG, "--format", "{{.Id}}"], root),
            prefix+"-pip-check": ([python, "-m", "pip", "check"], root),
            prefix+"-packages": ([python, "-m", "pip", "list", "--format=json"], root),
            prefix+"-cstrict-head": (["git", "-C", private, "rev-parse", "HEAD"], root),
            prefix+"-cstrict-state": (["git", "-C", private, "status", "--porcelain", "--untracked-files=no"], root),
            prefix+"-cstrict-index": (["git", "-C", private, "ls-files", "-v", "-z"], root),
        })
    result.update({
        "cstrict-init": (["git", "init", "--quiet", private], root),
        "cstrict-remote": (["git", "-C", private, "remote", "add", "origin", driver.CSTRICT_URL], root),
        "cstrict-fetch": (["git", "-C", private, "fetch", "--depth", "1", "origin", driver.PINS["CSTRICT_FORK_REF"]], root),
        "cstrict-fetch-head": (["git", "-C", private, "rev-parse", "FETCH_HEAD"], root),
        "cstrict-checkout": (["git", "-C", private, "checkout", "--detach", "FETCH_HEAD"], root),
    })
    if "pyright" in gates:
        result["pyright"] = ([python, "scripts/check_typecheck.py"], root)
    if "gem-smoke" in gates:
        result["gem-smoke"] = ([python, "main.py"], root+"/gem_pipeline")
    if "strict-parity" in gates:
        source = private+"/c-strict"
        result["parity-configure"] = (["cmake", "-S", source, "-B", source+"/build", "-DCMAKE_BUILD_TYPE=Release"], root)
        result["parity-build"] = (["cmake", "--build", source+"/build", "--target", "llamachat", "-j1"], root)
    return result


def _profiles(half: dict[str, Any], producer: dict[str, Any], stdout: dict[str, bytes]) -> None:
    profiles = _mapping(half["profiles"], {"pre", "post"}, "profile boundaries missing")
    require(execution._bytes(profiles["pre"]) == execution._bytes(profiles["post"]), "profile drift")
    for prefix, raw in profiles.items():
        profile = _mapping(raw, PROFILE_KEYS, "profile fields differ")
        for key in ("dpkg_sha256", "interpreter_sha256", "gcc_sha256", "tokenizer_sha256"):
            _digest(profile[key])
        python = _mapping(profile["python"], {"version", "executable", "prefix"}, "Python identity missing")
        version = python["version"]
        require(type(version) is list and len(version) == 3 and all(type(v) is int and v >= 0 for v in version)
                and version[:2] == [3, 12] and python["prefix"] == producer["repo"]+"/.ci-venv"
                and python["executable"] == producer["repo"]+"/.ci-venv/bin/python", "Python profile differs")
        require(_json(stdout[prefix+"-python"]) == python, "Python command observation differs")
        require(type(profile["gcc"]) is str and re.fullmatch(r"13\.[0-9]+(?:\.[0-9]+)?", profile["gcc"]) is not None
                and profile["resolver"] == "gcc-13", "GCC profile differs")
        require(stdout[prefix+"-gcc"].decode().strip() == profile["gcc"]
                and stdout[prefix+"-resolver"].decode().strip() == "gcc-13", "GCC command differs")
        docker = _mapping(profile["docker"], {"ID", "ServerVersion", "DockerRootDir", "Driver"}, "Docker identity absent")
        require(all(type(v) is str and v for v in docker.values()), "Docker identity malformed")
        observation = _json(stdout[prefix+"-docker"])
        require({k: observation.get(k) for k in docker} == docker, "Docker command differs")
        require(profile["image"] == driver.PINS["STRICT_C_VERIFIER_IMAGE_ID"]
                and stdout[prefix+"-image"].decode().strip() == profile["image"]
                and profile["tokenizer_sha256"] == driver.PINS["THINK_V1_TOKENIZER_SHA256"]
                and profile["cstrict_commit"] == driver.PINS["CSTRICT_FORK_REF"], "immutable profile pin differs")
        require(stdout[prefix+"-cstrict-head"].decode().strip() == profile["cstrict_commit"]
                and not stdout[prefix+"-cstrict-state"].strip(), "private source observation differs")
        index = stdout[prefix+"-cstrict-index"].decode().strip()
        require(bool(index) and all(row.startswith("H ") for row in index.split("\0") if row), "private index flags")
        packages = execution._sequence(profile["packages"], "package census missing")
        require(bool(packages), "package census empty")
        packages = [_mapping(row, {"name", "version"}, "package shape") for row in packages]
        for row in packages:
            require(all(type(v) is str and v for v in row.values()), "package values")
        require(len({row["name"].casefold() for row in packages}) == len(packages), "duplicate package")
        require(packages == sorted(packages, key=lambda row: row["name"].casefold()), "package census order")
        observed_packages = json.loads(stdout[prefix+"-packages"], object_pairs_hook=planning._object,
                                       parse_constant=planning._constant)
        require(execution._bytes(sorted(observed_packages, key=lambda row: row["name"].casefold()))
                == execution._bytes(packages), "package command differs")
    require(stdout["cstrict-fetch-head"].decode().strip() == driver.PINS["CSTRICT_FORK_REF"], "fetched source differs")


def validate_half(files: dict[str, bytes], ctx: dict[str, Any], half_id: str) -> dict[str, Any]:
    """Validate every result, command and raw-log binding against independent source."""
    require(half_id in planning.HALF_IDS, "unknown half")
    required_files: set[str] = set()
    def get(name: str) -> bytes:
        required_files.add(name)
        require(name in files, "missing bundle member: "+name)
        return files[name]
    producer = _mapping(_json(get("producer.json")), PRODUCER_KEYS, "producer shape")
    for key in ("run_id", "attempt", "job_id", "runner_id"):
        require(identity._positive(producer[key]), "invalid producer identity")
    require(type(producer["schema_version"]) is int and producer["schema_version"] == 1, "producer schema")
    require(producer["repository"] == identity.REPOSITORY and producer["repository_id"] == identity.REPOSITORY_ID
            and producer["workflow_id"] == identity.WORKFLOW_ID and producer["workflow_path"] == identity.WORKFLOW_PATH
            and producer["head_sha"] == ctx["anchor"]["source_commit"]
            and producer["run_id"] == ctx["anchor"]["run_id"] and producer["attempt"] == ctx["anchor"]["attempt"]
            and producer["job_name"] == "trusted-shard ("+half_id+")", "producer context differs")
    for key in ("runner_name", "host"):
        require(type(producer[key]) is str and 0 < len(producer[key]) <= 255, "missing producer host")
    _absolute(producer["repo"])
    _absolute(producer["output"])
    half = _mapping(_json(get("half.json")), HALF_KEYS, "half shape")
    require(type(half["schema_version"]) is int and half["schema_version"] == 1
            and half["status"] == "passed" and half["errors"] == [] and half["accepted_ci"] is False,
            "half did not complete")
    require(type(half["wall_seconds"]) in {int,float} and math.isfinite(half["wall_seconds"])
            and 0 <= half["wall_seconds"] <= execution.MAX_SECONDS+10, "half deadline exceeded")
    plan = _relocate(ctx["plan"], ctx["repo"], producer["repo"])
    require(execution._bytes(half["plan"]) == execution._bytes(plan)
            and half["pins"] == driver.PINS, "half plan or pins differ")
    anchor = expected_request(ctx, producer, half_id, "scripts-core", "collect")
    require(execution._bytes(half["request"]) == execution._bytes(anchor), "half request differs")
    require(_json(get("half-request.json")) == {"request":anchor,"plan":plan,"pins":driver.PINS}, "starting half differs")
    assigned = {row["group"] for row in plan["halves"][half_id]["pytest"]}
    collections = _mapping(half["collections"], set(planning.GROUPS), "baseline collections incomplete")
    executions = _mapping(half["executions"], assigned, "assigned executions incomplete")
    gates = plan["halves"][half_id]["extra_gates"]
    extra = _mapping(half["extra_gates"], set(gates), "extra gates incomplete")
    def logs(row: dict[str, Any], directory: str) -> dict[str, bytes]:
        bindings = _mapping(row["logs"], {"stdout","stderr"}, "log bindings missing")
        result = {}
        for name, binding in bindings.items():
            raw = get(directory+"/"+name+".log")
            require(binding == {"sha256":sha256(raw),"bytes":len(raw)}, "raw log bytes differ")
            result[name] = raw
        return result
    def operation(row: dict[str, Any], group: str, mode: str, directory: str) -> None:
        expected = expected_request(ctx, producer, half_id, group, mode)
        try:
            execution.validate_result(row, expected)
        except (ValueError, KeyError, TypeError) as exc:
            raise BundleError("invalid component receipt: "+str(exc)) from exc
        require(row["pytest"]["host"] == producer["host"], "child host observation differs")
        require(row["pytest"]["observation"]["python_executable"] == producer["repo"]+"/.ci-venv/bin/python",
                "child interpreter differs")
        require(execution._bytes(_json(get(directory+"/request.json"))) == execution._bytes(expected)
                and execution._bytes(_json(get(directory+"/result.json"))) == execution._bytes(row)
                and execution._bytes(_json(get(directory+"/pytest.json"))) == execution._bytes(row["pytest"]),
                "child receipt files differ")
        logs(row, directory)
    for group, row in collections.items():
        operation(row, group, "collect", group+"-collect")
    for group, row in executions.items():
        operation(row, group, "execute", group+"-execute")
    for gate, value in extra.items():
        if gate == "strict-parity":
            value = _mapping(value, {"status","library_sha256","operations"}, "parity gate shape")
            require(value["status"] == "passed", "parity failed")
            _digest(value["library_sha256"])
            rows = _mapping(value["operations"], {"parity","parity-collect"}, "parity operations missing")
            for mode, row in rows.items():
                operation(row, "gem_pipeline", mode, mode)
            require(Counter(rows["parity"]["pytest"]["observation"]["selected"])
                    == Counter(rows["parity-collect"]["pytest"]["observation"]["selected"]), "parity nodes differ")
        else:
            require(value == {"status":"passed","command":gate}, "extra gate result differs")
    expected = expected_commands(producer, gates)
    commands = _mapping(half["commands"], set(expected), "command census differs")
    stdout = {}
    for name, raw in commands.items():
        row = _mapping(raw, COMMAND_KEYS, "command shape")
        _success(row)
        require((row["argv"],row["cwd"]) == expected[name], "command selection differs")
        directory = "commands/"+name
        require(execution._bytes(_json(get(directory+"/command.json"))) == execution._bytes(row), "command file differs")
        stdout[name] = logs(row,directory)["stdout"]
    _profiles(half,producer,stdout)
    require(set(files) == required_files, "unexpected bundle members")
    return {"producer":producer,"half":half}


def validate_pair(halves: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Complete disjoint ordinary coverage; the named strict repeat stays separate."""
    require(set(halves) == set(planning.HALF_IDS), "both halves required")
    for group in planning.GROUPS:
        left = halves["half-a"]["half"]["collections"][group]
        right = halves["half-b"]["half"]["collections"][group]
        require(Counter(left["pytest"]["observation"]["selected"]) ==
                Counter(right["pytest"]["observation"]["selected"]), "host baselines differ")
        rows = [value["half"]["executions"][group] for value in halves.values()
                if group in value["half"]["executions"]]
        try:
            execution.compare_group(left,rows)
            execution.compare_group(right,rows)
        except (ValueError,KeyError,TypeError) as exc:
            raise BundleError("combined group differs: "+str(exc)) from exc
    return {"complete_coverage":True,"accepted_ci":False}

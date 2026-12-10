#!/usr/bin/env python3
"""
Deterministic, stdlib-only generator for strict-C quadruplet CANDIDATE samples.

This is the PRIMARY, UNIFIED generator: it covers EVERY topic in one place. Each
candidate is produced by a verified template *family* from the unified registry
(``all_families.ALL_FAMILIES`` = phase-1 ad-hoc + per-topic families AND the
phase-2 complex/tiered families) chosen round-robin by a global, monotonically-
increasing index. The C function is named ``f_{index}`` with a never-repeating
index, so every candidate has a globally-unique (instruction, code, testbench)
fingerprint -- there are no duplicate bodies (the previous templated generator
produced ~96% dupes). ``--auto-complexity`` escalates the phase-2 tiered families
as their structural variety saturates (phase-1 families ignore it).

The families were empirically forged against the codebase's REAL admission gate
(``admit_c_quad``): self-complete warning-clean C11, a scalar (probeable) return, and
a DISCRIMINATING testbench (>=2 distinct expected values, so a constant-return stub
fails it), F6-overflow-safe, with topics that avoid the other developer's space. So
these candidates are designed to PASS the codebase's validation, not merely to be
well-formed JSON.

Usage:
  python3 scripts/generate_candidates.py [--out OUT] [--per-file N] [--max-files M] [--sleep S] [--max-mib MIB]

Generates files: output/candidates_0001.jsonl, output/candidates_0002.jsonl, ...
Each ordinary file is JSONL with exactly --per-file objects, one bare JSON
object per line. An explicitly enabled single-family saturation run may publish
a terminal partial file plus bound telemetry. Runs indefinitely or for
--max-files files, stopping on KeyboardInterrupt.
"""

import argparse
import contextlib
import errno
import fcntl
import hashlib
import inspect
import json
import math
import os
import re
import sys
import tempfile
import time
import types
from collections import Counter, deque

# The verified template families live alongside this script. This is the PRIMARY,
# UNIFIED generator: ALL_FAMILIES covers every topic -- the phase-1 families
# (ad-hoc + per-topic) AND the phase-2 complex/tiered families -- in one stable
# ordering, so a single run (or one --family-index sweep) spans all topics.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from all_families import ALL_FAMILIES as FAMILIES


_ACCEPTS_CX = {}
_BUILD_CANDIDATE_ACCEPTS_DISPATCH = {}
_HAS_GEN_TESTS = {}
_GEN_TESTS_ACCEPTS_CX = {}
_CALLABLE_CAPABILITY_CACHE_LIMIT = 1024
_CALLABLE_CAPABILITY_CACHE_MISS = object()
TARGET_STOP_MARKER_SUFFIX = ".target_stop.json"
STRUCTURAL_SATURATION_MARKER_SUFFIX = ".structural_saturation.json"
GENERATION_REQUEST_SCHEMA = "strict-c-generation-request-v1"
GENERATION_MANIFEST_NAME = ".generation_request.json"
GENERATION_STATE_NAME = ".generation_state.json"
LEGACY_AUTO_COMPLEXITY_STATE_NAME = ".auto_complexity_state.json"
GENERATION_PUBLICATION_JOURNAL_NAME = ".generation_publications.json"
GENERATION_PUBLICATION_LOCK_NAME = ".generation_publications.lock.tmp"


class ExternalDupeRootDrift(RuntimeError):
    """An explicit duplicate root changed after its generation snapshot."""


class GenerationDispatchDrift(RuntimeError):
    """The family registry or testpoint policy changed during generation."""


@contextlib.contextmanager
def generation_output_lock(output_dir):
    """Hold exclusive process-lifetime ownership of one output root."""
    output_real = os.path.realpath(os.path.abspath(output_dir))
    os.makedirs(output_real, exist_ok=True)
    lock_path = os.path.join(output_real, GENERATION_PUBLICATION_LOCK_NAME)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(lock_path, flags, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "another strict-C generator owns the output root; refusing "
                f"concurrent mutation: {output_real}"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _fsync_directory(path):
    """Sync directory metadata; ignore only filesystems lacking this feature."""
    try:
        dir_fd = os.open(path or ".", os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError as exc:
        unsupported = {errno.EINVAL}
        if hasattr(errno, "ENOTSUP"):
            unsupported.add(errno.ENOTSUP)
        if hasattr(errno, "EOPNOTSUPP"):
            unsupported.add(errno.EOPNOTSUPP)
        if exc.errno not in unsupported:
            raise


def _atomic_write_text(path, text):
    """Durably replace ``path``; never hide a marker-persistence failure."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_directory(os.path.dirname(path) or ".")
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _atomic_write_json(path, payload):
    _atomic_write_text(
        path,
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
    )


def _target_stop_marker(path):
    return path + TARGET_STOP_MARKER_SUFFIX


def _write_target_stop_marker(
        path, line_count, target_unique_skeletons, *, generation_request,
        structural_state_sha256, unique_skeletons):
    """Publish a target stop bound to its exact shard, request, and state."""
    if not _valid_generation_request(generation_request):
        raise ValueError("target stop requires a valid generation request")
    candidate_file = os.path.basename(path)
    file_match = re.fullmatch(r"candidates_(\d+)\.jsonl", candidate_file)
    if file_match is None:
        raise ValueError("target stop requires a canonical candidate filename")
    payload = {
        "schema_version": 2,
        "kind": "target_unique_skeletons_stop",
        "candidate_file": candidate_file,
        "file_index": int(file_match.group(1)),
        "line_count": int(line_count),
        "target_unique_skeletons": int(target_unique_skeletons),
        "unique_skeletons": int(unique_skeletons),
        "file_size_bytes": os.path.getsize(path),
        "file_sha256": _file_sha256(path),
        "generation_request": generation_request,
        "generation_request_sha256": _canonical_json_sha256(generation_request),
        "structural_state_sha256": structural_state_sha256,
    }
    payload["marker_sha256"] = _canonical_json_sha256(payload)
    _atomic_write_json(_target_stop_marker(path), payload)
    return payload


def _remove_target_stop_marker(path):
    try:
        os.remove(_target_stop_marker(path))
    except FileNotFoundError:
        pass


def _structural_saturation_marker(path):
    return path + STRUCTURAL_SATURATION_MARKER_SUFFIX


def _remove_structural_saturation_marker(path):
    try:
        os.remove(_structural_saturation_marker(path))
    except FileNotFoundError:
        pass


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _structural_state_sha256(skeletons):
    """Hash a structural set with length framing and stable ordering."""
    digest = hashlib.sha256()
    for skeleton in sorted(set(skeletons)):
        encoded = skeleton.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _digest_framed(digest, value):
    if isinstance(value, str):
        value = value.encode("utf-8")
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


def _update_semantic_constant(digest, value):
    """Hash code constants without filenames, addresses, or source locations."""
    if isinstance(value, types.CodeType):
        _digest_framed(digest, b"code")
        _update_code_semantics(digest, value)
    elif isinstance(value, tuple):
        _digest_framed(digest, b"tuple")
        _digest_framed(digest, str(len(value)))
        for item in value:
            _update_semantic_constant(digest, item)
    elif isinstance(value, frozenset):
        _digest_framed(digest, b"frozenset")
        encoded = []
        for item in value:
            item_digest = hashlib.sha256()
            _update_semantic_constant(item_digest, item)
            encoded.append(item_digest.digest())
        for item in sorted(encoded):
            _digest_framed(digest, item)
    elif value is None:
        _digest_framed(digest, b"none")
    elif value is Ellipsis:
        _digest_framed(digest, b"ellipsis")
    elif isinstance(value, bool):
        _digest_framed(digest, b"bool:1" if value else b"bool:0")
    elif isinstance(value, int):
        _digest_framed(digest, f"int:{value}")
    elif isinstance(value, float):
        _digest_framed(digest, f"float:{value.hex()}")
    elif isinstance(value, complex):
        _digest_framed(
            digest, f"complex:{value.real.hex()}:{value.imag.hex()}"
        )
    elif isinstance(value, str):
        _digest_framed(digest, b"str")
        _digest_framed(digest, value)
    elif isinstance(value, bytes):
        _digest_framed(digest, b"bytes")
        _digest_framed(digest, value)
    else:
        raise TypeError(
            f"unsupported code constant for source identity: {type(value).__name__}"
        )


def _update_stable_value(digest, value):
    """Hash defaults without address-bearing ``repr`` fallbacks."""
    if isinstance(value, dict):
        _digest_framed(digest, b"dict")
        entries = []
        for key, item in value.items():
            entry = hashlib.sha256()
            _update_stable_value(entry, key)
            _update_stable_value(entry, item)
            entries.append(entry.digest())
        for entry in sorted(entries):
            _digest_framed(digest, entry)
    elif isinstance(value, list):
        _digest_framed(digest, b"list")
        for item in value:
            _update_stable_value(digest, item)
    elif isinstance(value, set):
        _digest_framed(digest, b"set")
        entries = []
        for item in value:
            entry = hashlib.sha256()
            _update_stable_value(entry, item)
            entries.append(entry.digest())
        for entry in sorted(entries):
            _digest_framed(digest, entry)
    else:
        _update_semantic_constant(digest, value)


def _update_code_semantics(digest, code):
    """Recursively hash executable semantics while excluding ``co_filename``."""
    for value in (
            code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_nlocals, code.co_stacksize, code.co_flags):
        _digest_framed(digest, str(value))
    _digest_framed(digest, code.co_code)
    _digest_framed(digest, getattr(code, "co_exceptiontable", b""))
    for sequence in (
            code.co_names, code.co_varnames, code.co_cellvars, code.co_freevars):
        _digest_framed(digest, str(len(sequence)))
        for item in sequence:
            _digest_framed(digest, item)
    _digest_framed(digest, str(len(code.co_consts)))
    for constant in code.co_consts:
        _update_semantic_constant(digest, constant)


def _semantic_code_sha256(code):
    digest = hashlib.sha256()
    _update_code_semantics(digest, code)
    return digest.hexdigest()


def _reachable_project_source_files(callable_obj):
    """Find repo-local source modules reachable from a family implementation."""
    project_root = os.path.realpath(os.path.dirname(__file__))
    pending = [callable_obj]
    seen_objects = set()
    paths = set()
    while pending:
        current = pending.pop()
        object_id = id(current)
        if object_id in seen_objects:
            continue
        seen_objects.add(object_id)
        try:
            source_path = inspect.getsourcefile(current)
        except (TypeError, OSError):
            source_path = None
        if source_path and os.path.isfile(source_path):
            real = os.path.realpath(source_path)
            try:
                within_project = os.path.commonpath([project_root, real]) == project_root
            except ValueError:
                within_project = False
            if within_project:
                paths.add(real)
        if inspect.ismodule(current):
            module_name = getattr(current, "__name__", "")
            for value in vars(current).values():
                if ((inspect.isfunction(value) or inspect.isclass(value))
                        and getattr(value, "__module__", None) == module_name):
                    pending.append(value)
            continue
        if inspect.isclass(current):
            pending.extend(
                value for value in vars(current).values()
                if inspect.isfunction(value) or inspect.isclass(value)
            )
            continue
        code = getattr(current, "__code__", None)
        globals_map = getattr(current, "__globals__", {})
        if code is not None and isinstance(globals_map, dict):
            for name in code.co_names:
                value = globals_map.get(name)
                if (inspect.isfunction(value) or inspect.isclass(value)
                        or inspect.ismodule(value)):
                    pending.append(value)
    return sorted(paths)


def _callable_source_record(callable_obj):
    """Return an exact-enough deterministic identity for a family callable.

    Module bytes catch helper edits in normal repository families; a recursive,
    path-neutral code digest also distinguishes dynamically replaced callables
    that deliberately retain the same module/name metadata.
    """
    digest = hashlib.sha256()
    for value in (
            str(getattr(callable_obj, "__module__", "<unknown>")),
            str(getattr(callable_obj, "__qualname__", "<unknown>")),
            str(getattr(callable_obj, "__name__", "<unknown>"))):
        _digest_framed(digest, value)
    code = getattr(callable_obj, "__code__", None)
    if code is not None:
        _digest_framed(digest, _semantic_code_sha256(code))
    for value in (
            getattr(callable_obj, "__defaults__", None),
            getattr(callable_obj, "__kwdefaults__", None)):
        _update_stable_value(digest, value)
    for source_path in _reachable_project_source_files(callable_obj):
        with open(source_path, "rb") as fh:
            _digest_framed(digest, fh.read())
    gen_tests = getattr(callable_obj, "gen_tests", None)
    if callable(gen_tests):
        gen_code = getattr(gen_tests, "__code__", None)
        if gen_code is not None:
            _digest_framed(digest, _semantic_code_sha256(gen_code))
        for gen_path in _reachable_project_source_files(gen_tests):
            with open(gen_path, "rb") as fh:
                _digest_framed(digest, fh.read())
    return digest.hexdigest()


def _normalize_testpoint_fallback_policy(policy):
    """Accept only the empty legacy binding; fallback routing has been removed."""
    if isinstance(policy, (str, bytes)):
        raise ValueError("testpoint fallback routing has been removed")
    try:
        names = tuple(policy)
    except TypeError as exc:
        raise ValueError("testpoint fallback routing has been removed") from exc
    if names:
        raise ValueError("testpoint fallback routing has been removed")
    return ()


def capture_testpoint_fallback_policy():
    """Compatibility binding only; no policy file or external reader exists."""
    return ()


def capture_generation_dispatch():
    """Snapshot the exact family objects and normalized fallback membership."""
    return tuple(FAMILIES), capture_testpoint_fallback_policy()


def generation_source_sha256(
        family_index, *, family_registry=None, fallback_policy=None):
    """Bind generator semantics, family registry, and fallback membership."""
    families = FAMILIES if family_registry is None else family_registry
    normalized_fallback_policy = (
        None
        if fallback_policy is None
        else _normalize_testpoint_fallback_policy(fallback_policy)
    )
    fallback = (
        capture_testpoint_fallback_policy()
        if normalized_fallback_policy is None
        else normalized_fallback_policy
    )
    digest = hashlib.sha256()
    with open(os.path.realpath(__file__), "rb") as fh:
        _digest_framed(digest, fh.read())
    selected = (
        list(enumerate(families))
        if family_index is None
        else [(family_index, families[family_index])]
    )
    for index, family in selected:
        _digest_framed(digest, str(index))
        _digest_framed(digest, _callable_source_record(family))
    _digest_framed(digest, "testpoint-dispatch-no-fallback-v2")
    for family_name in fallback:
        _digest_framed(digest, family_name)
    return digest.hexdigest()


def assert_generation_dispatch_snapshot(
        family_index, family_registry, fallback_policy,
        expected_source_sha256, boundary):
    """Fail when live generation dispatch differs from one captured snapshot."""
    captured_registry = tuple(family_registry)
    captured_fallback = _normalize_testpoint_fallback_policy(fallback_policy)
    try:
        current_registry, current_fallback = capture_generation_dispatch()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise GenerationDispatchDrift(
            "generation dispatch cannot be revalidated "
            f"({boundary}): {exc}"
        ) from exc
    same_registry = (
        len(current_registry) == len(captured_registry)
        and all(
            current is captured
            for current, captured in zip(current_registry, captured_registry)
        )
    )
    if not same_registry or current_fallback != captured_fallback:
        raise GenerationDispatchDrift(
            "family registry or testpoint fallback policy changed during "
            f"generation ({boundary})"
        )
    try:
        current_source_sha256 = generation_source_sha256(
            family_index,
            family_registry=current_registry,
            fallback_policy=current_fallback,
        )
    except (IndexError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise GenerationDispatchDrift(
            "generation source cannot be revalidated "
            f"({boundary}): {exc}"
        ) from exc
    if current_source_sha256 != expected_source_sha256:
        raise GenerationDispatchDrift(
            f"generation source changed during generation ({boundary})"
        )
    return True


def _resolve_generation_dispatch_snapshot(
        generation_request, *, family_registry=None, fallback_policy=None,
        boundary="bound generation replay"):
    """Resolve one dispatch snapshot and bind it to a generation request."""
    if not _valid_generation_request(generation_request):
        raise ValueError("generation dispatch requires a valid generation request")
    if family_registry is None and fallback_policy is None:
        families, fallback = capture_generation_dispatch()
    else:
        families = (
            tuple(FAMILIES)
            if family_registry is None else tuple(family_registry)
        )
        fallback = (
            capture_testpoint_fallback_policy()
            if fallback_policy is None
            else _normalize_testpoint_fallback_policy(fallback_policy)
        )
    source_sha256 = generation_source_sha256(
        generation_request["family_index"],
        family_registry=families,
        fallback_policy=fallback,
    )
    if source_sha256 != generation_request["generation_source_sha256"]:
        raise GenerationDispatchDrift(
            "generation request no longer matches the captured family registry, "
            f"fallback policy, or source ({boundary})"
        )
    return families, fallback, source_sha256


_GENERATION_REQUEST_KEYS = {
    "schema",
    "family_index",
    "family_module",
    "family_name",
    "generation_source_sha256",
    "per_file",
    "configured_max_candidate_attempts",
    "effective_attempt_stride",
    "allow_structural_saturation",
    "auto_complexity",
    "starting_complexity",
    "max_complexity",
    "complexity_window",
    "complexity_threshold",
    "target_unique_skeletons",
    "max_topic_fraction",
    "external_dupe_roots",
    "external_skeletons_sha256",
}


def _valid_generation_request(request):
    if not isinstance(request, dict) or set(request) != _GENERATION_REQUEST_KEYS:
        return False
    integer_fields = (
        "per_file", "configured_max_candidate_attempts",
        "effective_attempt_stride", "starting_complexity", "max_complexity",
        "complexity_window", "target_unique_skeletons",
    )
    if not all(
            isinstance(request.get(field), int)
            and not isinstance(request.get(field), bool)
            and request[field] >= 0
            for field in integer_fields):
        return False
    threshold = request.get("complexity_threshold")
    max_topic_fraction = request.get("max_topic_fraction")
    if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not isinstance(max_topic_fraction, (int, float))
            or isinstance(max_topic_fraction, bool)):
        return False
    try:
        threshold_value = float(threshold)
        max_topic_fraction_value = float(max_topic_fraction)
    except (OverflowError, TypeError, ValueError):
        return False
    if not (
            math.isfinite(threshold_value)
            and 0.0 <= threshold_value <= 1.0
            and math.isfinite(max_topic_fraction_value)
            and 0.0 <= max_topic_fraction_value <= 1.0):
        return False
    family_index = request.get("family_index")
    return (
        request.get("schema") == GENERATION_REQUEST_SCHEMA
        and (family_index is None or (
            isinstance(family_index, int)
            and not isinstance(family_index, bool)
            and family_index >= 0
        ))
        and isinstance(request.get("family_module"), str)
        and bool(request["family_module"])
        and isinstance(request.get("family_name"), str)
        and bool(request["family_name"])
        and isinstance(request.get("generation_source_sha256"), str)
        and re.fullmatch(
            r"[0-9a-f]{64}", request["generation_source_sha256"]
        ) is not None
        and request["per_file"] > 0
        and request["effective_attempt_stride"] >= request["per_file"]
        and isinstance(request.get("allow_structural_saturation"), bool)
        and isinstance(request.get("auto_complexity"), bool)
        and request["complexity_window"] > 0
        and isinstance(request.get("external_dupe_roots"), list)
        and all(isinstance(item, str) and item
                for item in request["external_dupe_roots"])
        and request["external_dupe_roots"]
            == sorted(set(request["external_dupe_roots"]))
        and isinstance(request.get("external_skeletons_sha256"), str)
        and re.fullmatch(
            r"[0-9a-f]{64}", request["external_skeletons_sha256"]
        ) is not None
    )


def _write_structural_saturation_marker(
        path, *, line_count, requested_line_count, attempts,
        max_candidate_attempts, unique_skeletons, complexity, reason,
        generation_request, structural_state_sha256, starting_complexity,
        starting_novelty_window):
    """Atomically bind controlled-saturation telemetry to an exact partial shard."""
    if not _valid_generation_request(generation_request):
        raise ValueError("structural saturation requires a valid generation request")
    if not (isinstance(structural_state_sha256, str)
            and re.fullmatch(r"[0-9a-f]{64}", structural_state_sha256)):
        raise ValueError("structural saturation requires a structural-state SHA-256")
    marker = _structural_saturation_marker(path)
    tmp = marker + ".tmp"
    candidate_file = os.path.basename(path)
    file_match = re.fullmatch(r"candidates_(\d+)\.jsonl", candidate_file)
    if file_match is None:
        raise ValueError(
            "structural saturation requires a canonical candidate filename"
        )
    payload = {
        "schema_version": 1,
        "kind": "structural_saturation",
        "candidate_file": candidate_file,
        "file_index": int(file_match.group(1)),
        "reason": reason,
        "line_count": int(line_count),
        "requested_line_count": int(requested_line_count),
        "attempts": int(attempts),
        "max_candidate_attempts": int(max_candidate_attempts),
        "unique_skeletons": int(unique_skeletons),
        "complexity": int(complexity),
        "starting_complexity": int(starting_complexity),
        "starting_novelty_window": list(starting_novelty_window),
        "file_size_bytes": os.path.getsize(path),
        "file_sha256": _file_sha256(path),
        "generation_request": generation_request,
        "generation_request_sha256": _canonical_json_sha256(generation_request),
        "structural_state_sha256": structural_state_sha256,
    }
    payload["marker_sha256"] = _canonical_json_sha256(payload)
    _atomic_write_json(marker, payload)
    return payload


def _read_structural_saturation_marker(
        path, line_count=None, expected_generation_request=None,
        expected_structural_state_sha256=None,
        expected_unique_skeletons=None):
    """Return validated, exact-file-bound saturation telemetry, or ``None``."""
    try:
        with open(_structural_saturation_marker(path), encoding="utf-8") as fh:
            payload = json.load(fh)
        actual_size = os.path.getsize(path)
        actual_sha256 = _file_sha256(path)
    except (OSError, ValueError, TypeError):
        return None
    expected_keys = {
        "schema_version", "kind", "candidate_file", "file_index", "reason",
        "line_count", "requested_line_count", "attempts", "max_candidate_attempts",
        "unique_skeletons", "complexity", "file_size_bytes", "file_sha256",
        "starting_complexity", "starting_novelty_window",
        "generation_request", "generation_request_sha256",
        "structural_state_sha256", "marker_sha256",
    }
    integer_fields = (
        "file_index", "line_count", "requested_line_count", "attempts",
        "max_candidate_attempts", "unique_skeletons", "complexity",
        "starting_complexity", "file_size_bytes",
    )
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        return None
    unsigned = dict(payload)
    marker_sha256 = unsigned.pop("marker_sha256", None)
    if not all(
            isinstance(payload.get(field), int)
            and not isinstance(payload.get(field), bool)
            and payload[field] >= 0
            for field in integer_fields):
        return None
    if (not isinstance(payload["starting_novelty_window"], list)
            or not all(
                item in (0, 1) and not isinstance(item, bool)
                for item in payload["starting_novelty_window"]
            )):
        return None
    candidate_file = os.path.basename(path)
    file_match = re.fullmatch(r"candidates_(\d+)\.jsonl", candidate_file)
    if not (
            payload["schema_version"] == 1
            and payload["kind"] == "structural_saturation"
            and file_match is not None
            and payload["candidate_file"] == candidate_file
            and payload["file_index"] == int(file_match.group(1))
            and payload["reason"] in {
                "max_candidate_attempts", "novelty_window_exhausted"
            }
            and payload["line_count"] < payload["requested_line_count"]
            and payload["max_candidate_attempts"] > 0
            and payload["attempts"] <= payload["max_candidate_attempts"]
            and (payload["reason"] != "max_candidate_attempts"
                 or payload["attempts"] == payload["max_candidate_attempts"])
            and payload["file_size_bytes"] == actual_size
            and isinstance(payload["file_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", payload["file_sha256"])
            and payload["file_sha256"] == actual_sha256):
        return None
    request = payload["generation_request"]
    if not _valid_generation_request(request):
        return None
    configured_attempts = request.get("configured_max_candidate_attempts", 0)
    effective_attempt_limit = (
        configured_attempts if configured_attempts > 0
        else max(request.get("per_file", 0) * 100,
                 request.get("per_file", 0) + 100)
    )
    if not (
            request["allow_structural_saturation"]
            and request["effective_attempt_stride"]
                == max(request["per_file"], effective_attempt_limit)
            and payload["requested_line_count"] == request["per_file"]
            and payload["max_candidate_attempts"] == effective_attempt_limit
            and (payload["reason"] != "novelty_window_exhausted"
                 or payload["attempts"] >= request["complexity_window"])
            and payload["unique_skeletons"] >= payload["line_count"]
            and isinstance(marker_sha256, str)
            and marker_sha256 == _canonical_json_sha256(unsigned)
            and isinstance(payload["generation_request_sha256"], str)
            and payload["generation_request_sha256"]
                == _canonical_json_sha256(request)
            and isinstance(payload["structural_state_sha256"], str)
            and re.fullmatch(
                r"[0-9a-f]{64}", payload["structural_state_sha256"]
            )):
        return None
    final_complexity = payload["complexity"]
    if request["auto_complexity"]:
        if not (
                request["starting_complexity"]
                    <= payload["starting_complexity"] <= final_complexity
                    <= max(request["starting_complexity"], request["max_complexity"])
                and len(payload["starting_novelty_window"])
                    <= request["complexity_window"]):
            return None
    elif (final_complexity != request["starting_complexity"]
          or payload["starting_complexity"] != request["starting_complexity"]
          or payload["starting_novelty_window"]):
        return None
    if expected_generation_request is not None:
        if (not _valid_generation_request(expected_generation_request)
                or payload["generation_request_sha256"]
                    != _canonical_json_sha256(expected_generation_request)):
            return None
    if (expected_structural_state_sha256 is not None
            and payload["structural_state_sha256"]
                != expected_structural_state_sha256):
        return None
    if (expected_unique_skeletons is not None
            and payload["unique_skeletons"]
                != int(expected_unique_skeletons)):
        return None
    if line_count is not None and payload["line_count"] != int(line_count):
        return None
    return payload


def latest_structural_saturation(
        output_dir, expected_generation_request=None,
        expected_structural_state_sha256=None,
        expected_unique_skeletons=None):
    """Return the valid terminal saturation marker for the trailing shard.

    A marker on any non-trailing shard, multiple markers, or an orphan marker is
    inconsistent with terminal semantics and fails closed.
    """
    if not os.path.isdir(output_dir):
        return None
    indexed = []
    marker_paths = []
    for name in os.listdir(output_dir):
        if name.startswith("candidates_") and name.endswith(".jsonl"):
            try:
                indexed.append((int(name[11:-6]), os.path.join(output_dir, name)))
            except ValueError:
                continue
        elif (name.startswith("candidates_")
              and name.endswith(".jsonl" + STRUCTURAL_SATURATION_MARKER_SUFFIX)):
            marker_paths.append(os.path.join(output_dir, name))
    if not marker_paths:
        return None
    indexed.sort()
    if not indexed or len(marker_paths) != 1:
        raise RuntimeError(
            f"inconsistent structural-saturation markers in {output_dir}: "
            f"expected exactly one marker bound to the trailing candidate shard"
        )
    candidate_path = marker_paths[0][:-len(STRUCTURAL_SATURATION_MARKER_SUFFIX)]
    if candidate_path != indexed[-1][1]:
        raise RuntimeError(
            "structural-saturation marker is not attached to the trailing "
            f"candidate shard: {marker_paths[0]}"
        )
    line_count = _candidate_file_line_count(candidate_path)
    payload = _read_structural_saturation_marker(
        candidate_path,
        line_count,
        expected_generation_request=expected_generation_request,
        expected_structural_state_sha256=expected_structural_state_sha256,
        expected_unique_skeletons=expected_unique_skeletons,
    )
    if payload is None:
        raise RuntimeError(
            "structural-saturation marker is malformed or does not bind the "
            f"exact candidate shard: {marker_paths[0]}"
        )
    return candidate_path, payload


def _generation_contract(request):
    """Return the immutable run contract; target growth remains resumable."""
    contract = dict(request)
    contract["target_unique_skeletons"] = 0
    return contract


def _requests_share_generation_contract(left, right):
    return (
        _valid_generation_request(left)
        and _valid_generation_request(right)
        and _canonical_json_sha256(_generation_contract(left))
            == _canonical_json_sha256(_generation_contract(right))
    )


def _read_target_stop_marker(
        path, line_count=None, expected_generation_request=None,
        expected_structural_state_sha256=None,
        expected_unique_skeletons=None):
    try:
        with open(_target_stop_marker(path), encoding="utf-8") as fh:
            payload = json.load(fh)
        actual_size = os.path.getsize(path)
        actual_sha256 = _file_sha256(path)
    except (OSError, ValueError, TypeError):
        return None
    expected_keys = {
        "schema_version", "kind", "candidate_file", "file_index",
        "line_count", "target_unique_skeletons", "unique_skeletons",
        "file_size_bytes", "file_sha256", "generation_request",
        "generation_request_sha256", "structural_state_sha256",
        "marker_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        return None
    unsigned = dict(payload)
    marker_sha256 = unsigned.pop("marker_sha256", None)
    request = payload.get("generation_request")
    candidate_file = os.path.basename(path)
    file_match = re.fullmatch(r"candidates_(\d+)\.jsonl", candidate_file)
    integer_fields = (
        "file_index", "line_count", "target_unique_skeletons",
        "unique_skeletons", "file_size_bytes",
    )
    if not all(
            isinstance(payload.get(field), int)
            and not isinstance(payload.get(field), bool)
            and payload[field] >= 0
            for field in integer_fields):
        return None
    if not (
            payload["schema_version"] == 2
            and payload["kind"] == "target_unique_skeletons_stop"
            and file_match is not None
            and payload["candidate_file"] == candidate_file
            and payload["file_index"] == int(file_match.group(1))
            and payload["line_count"] > 0
            and payload["target_unique_skeletons"] > 0
            and payload["unique_skeletons"] >= payload["target_unique_skeletons"]
            and payload["unique_skeletons"] >= payload["line_count"]
            and payload["file_size_bytes"] == actual_size
            and isinstance(payload["file_sha256"], str)
            and payload["file_sha256"] == actual_sha256
            and isinstance(marker_sha256, str)
            and marker_sha256 == _canonical_json_sha256(unsigned)
            and _valid_generation_request(request)
            and request["target_unique_skeletons"]
                == payload["target_unique_skeletons"]
            and payload["generation_request_sha256"]
                == _canonical_json_sha256(request)
            and isinstance(payload["structural_state_sha256"], str)
            and re.fullmatch(
                r"[0-9a-f]{64}", payload["structural_state_sha256"]
            )):
        return None
    if (line_count is not None
            and payload["line_count"] != int(line_count)):
        return None
    if (expected_generation_request is not None
            and not _requests_share_generation_contract(
                request, expected_generation_request
            )):
        return None
    if (expected_structural_state_sha256 is not None
            and payload["structural_state_sha256"]
                != expected_structural_state_sha256):
        return None
    if (expected_unique_skeletons is not None
            and payload["unique_skeletons"]
                != int(expected_unique_skeletons)):
        return None
    return payload


def _has_target_stop_marker(path, line_count):
    return _read_target_stop_marker(path, line_count) is not None


def _replay_target_prefix_shard(
        path, shard_index, persisted_rows, request, seen_skeletons,
        topic_counts, auto, target_unique_skeletons=0,
        family_registry=None, fallback_policy=None):
    """Replay every proposal owned by one shard through its exact stop point."""
    per_file = request["per_file"]
    configured_attempts = request["configured_max_candidate_attempts"]
    max_attempts = (
        configured_attempts if configured_attempts > 0
        else max(per_file * 100, per_file + 100)
    )
    fixed_window = (
        deque(maxlen=request["complexity_window"])
        if request["allow_structural_saturation"] and auto is None else None
    )
    persisted = iter(persisted_rows)
    emitted_count = 0
    rows_match = True
    attempts = 0
    stop_reason = None
    base = shard_index * request["effective_attempt_stride"]

    while emitted_count < per_file:
        if (target_unique_skeletons > 0
                and len(seen_skeletons) >= target_unique_skeletons):
            stop_reason = "target_unique_skeletons"
            break
        if attempts >= max_attempts:
            stop_reason = "max_candidate_attempts"
            break

        candidate_index = base + attempts
        attempts += 1
        complexity = (
            auto["complexity"]
            if auto is not None else request["starting_complexity"]
        )
        candidate = _build_candidate_with_dispatch(
            candidate_index,
            request["family_index"],
            complexity,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
        )
        skeleton = code_skeleton(candidate.get("code", ""))
        if skeleton in seen_skeletons:
            novelty_exhausted = _auto_record_skeleton(
                auto, skeleton, False
            )
            fixed_exhausted = _fixed_tier_novelty_exhausted(
                fixed_window, False
            )
            if (request["allow_structural_saturation"]
                    and (novelty_exhausted or fixed_exhausted)):
                stop_reason = "novelty_window_exhausted"
                break
            continue

        fixed_exhausted = _fixed_tier_novelty_exhausted(
            fixed_window, True
        )
        bucket = topic_bucket(candidate)
        if not _topic_bucket_allowed(
                topic_counts, bucket, request["max_topic_fraction"]):
            continue
        if auto is None:
            seen_skeletons.add(skeleton)
            novelty_exhausted = False
        else:
            novelty_exhausted = _auto_record_skeleton(
                auto, skeleton, True
            )
        try:
            persisted_candidate = next(persisted)
        except StopIteration:
            rows_match = False
        else:
            if (
                canonical_candidate_bytes(candidate)
                != canonical_candidate_bytes(persisted_candidate)
            ):
                rows_match = False
        emitted_count += 1
        topic_counts[bucket] += 1

        if (target_unique_skeletons > 0
                and len(seen_skeletons) >= target_unique_skeletons):
            stop_reason = "target_unique_skeletons"
            break
        if (request["allow_structural_saturation"]
                and (novelty_exhausted or fixed_exhausted)):
            stop_reason = "novelty_window_exhausted"
            break

    if emitted_count == per_file:
        stop_reason = "full_shard"
    try:
        next(persisted)
    except StopIteration:
        pass
    else:
        rows_match = False
    if not rows_match:
        raise RuntimeError(
            "target-stop deterministic replay mismatch: accepted proposal "
            f"prefix differs at {path}"
        )
    return stop_reason, attempts


def validate_target_stop_markers(
        output_dir, expected_generation_request, external_skeletons=(),
        expected_generation_state=None, *, family_registry=None,
        fallback_policy=None):
    """Replay target history and authenticate any mutable auto scheduler."""
    if not _valid_generation_request(expected_generation_request):
        raise ValueError("target-stop validation requires a valid request")
    family_registry, fallback_policy, _ = (
        _resolve_generation_dispatch_snapshot(
            expected_generation_request,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
            boundary="target-stop replay",
        )
    )
    markers = []
    for name in os.listdir(output_dir):
        if not name.endswith(TARGET_STOP_MARKER_SUFFIX):
            continue
        candidate_name = name[:-len(TARGET_STOP_MARKER_SUFFIX)]
        match = re.fullmatch(r"candidates_(\d+)\.jsonl", candidate_name)
        if match is None:
            raise RuntimeError(f"invalid target-stop marker filename: {name}")
        markers.append((int(match.group(1)), os.path.join(output_dir, candidate_name)))
    markers.sort()
    # Fixed generation has no mutable scheduler to authenticate when there is
    # no target history. Auto generation must still replay ordinary full shards
    # so a self-hashed but forged complexity/window cannot steer the next shard.
    if (not markers
            and not expected_generation_request["auto_complexity"]):
        return markers
    for _, candidate_path in markers:
        if not os.path.isfile(candidate_path):
            raise RuntimeError(
                f"target-stop marker is orphaned: "
                f"{_target_stop_marker(candidate_path)}"
            )

    marker_by_index = dict(markers)
    seen_skeletons = set(external_skeletons)
    topic_counts = Counter()
    auto = None
    if expected_generation_request["auto_complexity"]:
        auto = {
            "complexity": expected_generation_request["starting_complexity"],
            "configured_starting_complexity": (
                expected_generation_request["starting_complexity"]
            ),
            "max_complexity": expected_generation_request["max_complexity"],
            "window_size": expected_generation_request["complexity_window"],
            "threshold": expected_generation_request["complexity_threshold"],
            "seen": seen_skeletons,
            "window": deque(
                maxlen=expected_generation_request["complexity_window"]
            ),
            "silent": True,
        }

    previous_target = 0
    for shard_index, path in _candidate_indexed_paths(output_dir):
        persisted_rows = [row for _, row in _iter_valid_candidate_rows(path)]
        payload = None
        saturation = None
        target = 0
        if shard_index in marker_by_index:
            candidate_path = marker_by_index[shard_index]
            if candidate_path != path or not os.path.isfile(candidate_path):
                raise RuntimeError(
                    "target-stop marker is orphaned: "
                    f"{_target_stop_marker(candidate_path)}"
                )
            payload = _read_target_stop_marker(
                candidate_path,
                len(persisted_rows),
                expected_generation_request=expected_generation_request,
            )
            if payload is None:
                raise RuntimeError(
                    "target-stop marker is malformed or does not bind its exact "
                    "shard/request/prefix state: "
                    f"{_target_stop_marker(candidate_path)}"
                )
            target = payload["target_unique_skeletons"]
            if target <= previous_target:
                raise RuntimeError(
                    "target-stop marker targets must increase with shard order"
                )
        elif os.path.exists(_structural_saturation_marker(path)):
            saturation = _read_structural_saturation_marker(
                path,
                len(persisted_rows),
                expected_generation_request=expected_generation_request,
            )
            if saturation is None:
                raise RuntimeError(
                    "structural-saturation marker is malformed or does not "
                    f"bind its exact replay prefix: "
                    f"{_structural_saturation_marker(path)}"
                )
            target = saturation["generation_request"][
                "target_unique_skeletons"
            ]

        starting_complexity = (
            auto["complexity"]
            if auto is not None
            else expected_generation_request["starting_complexity"]
        )
        starting_window = list(auto["window"]) if auto is not None else []

        stop_reason, attempts = _replay_target_prefix_shard(
            path,
            shard_index,
            persisted_rows,
            expected_generation_request,
            seen_skeletons,
            topic_counts,
            auto,
            target_unique_skeletons=target,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
        )
        if payload is None:
            if saturation is not None:
                final_complexity = (
                    auto["complexity"]
                    if auto is not None
                    else expected_generation_request["starting_complexity"]
                )
                saturation_matches_replay = (
                    stop_reason == saturation["reason"]
                    and attempts == saturation["attempts"]
                    and starting_complexity
                        == saturation["starting_complexity"]
                    and starting_window
                        == saturation["starting_novelty_window"]
                    and final_complexity == saturation["complexity"]
                )
                if not saturation_matches_replay:
                    raise RuntimeError(
                        "target-stop deterministic replay mismatch: trailing "
                        f"saturation state differs at {path}"
                    )
                continue
            if (len(persisted_rows)
                    != expected_generation_request["per_file"]):
                raise RuntimeError(
                    "target-stop deterministic replay mismatch: unmarked "
                    f"prefix shard is short at {path}"
                )
            continue

        marker_matches_replay = (
            stop_reason == "target_unique_skeletons"
            and len(persisted_rows) < expected_generation_request["per_file"]
            and len(seen_skeletons) == target
            and payload["unique_skeletons"] == len(seen_skeletons)
            and payload["structural_state_sha256"]
                == _structural_state_sha256(seen_skeletons)
        )
        if not marker_matches_replay:
            raise RuntimeError(
                "target-stop deterministic replay mismatch: marker does not "
                f"bind the exact stop boundary at {path}"
            )
        previous_target = target

    if expected_generation_state is not None:
        replay_complexity = (
            auto["complexity"]
            if auto is not None
            else expected_generation_request["starting_complexity"]
        )
        replay_window = list(auto["window"]) if auto is not None else []
        if not (
                expected_generation_state.get("complexity")
                    == replay_complexity
                and expected_generation_state.get("window") == replay_window):
            raise RuntimeError(
                "generation state scheduler does not bind deterministic "
                "generation replay"
            )
    return markers


def _cached_callable_capability(cache, subject):
    """Return an identity-bound cached verdict, or the cache-miss sentinel.

    Keeping the callable in each bounded entry prevents CPython from reusing its
    ``id`` for a different callable while the verdict remains cached.  The
    explicit identity check also makes manually replaced or legacy entries fail
    safe by forcing reinspection.
    """
    entry = cache.get(id(subject), _CALLABLE_CAPABILITY_CACHE_MISS)
    if (isinstance(entry, tuple) and len(entry) == 2
            and entry[0] is subject):
        return entry[1]
    return _CALLABLE_CAPABILITY_CACHE_MISS


def _store_callable_capability(cache, subject, verdict):
    """Store one identity-bound bool while keeping dynamic callers bounded."""
    key = id(subject)
    if key not in cache and len(cache) >= _CALLABLE_CAPABILITY_CACHE_LIMIT:
        cache.clear()
    cache[key] = (subject, bool(verdict))
    return bool(verdict)


def _accepts_complexity(family):
    """True if the family takes a ``complexity`` parameter (phase-2 tiered families)."""
    cached = _cached_callable_capability(_ACCEPTS_CX, family)
    if cached is not _CALLABLE_CAPABILITY_CACHE_MISS:
        return cached
    try:
        verdict = "complexity" in inspect.signature(family).parameters
    except (TypeError, ValueError):
        verdict = False
    return _store_callable_capability(_ACCEPTS_CX, family, verdict)


def _gen_tests_accepts_complexity(gen):
    """True if the gen_tests callable accepts a ``complexity`` parameter — mirror
    of _accepts_complexity but keyed on gen_tests, since gen_tests is a separate
    function from the family callable (a family with complexity does not imply
    its gen_tests takes complexity; check independently)."""
    cached = _cached_callable_capability(_GEN_TESTS_ACCEPTS_CX, gen)
    if cached is not _CALLABLE_CAPABILITY_CACHE_MISS:
        return cached
    try:
        verdict = "complexity" in inspect.signature(gen).parameters
    except (TypeError, ValueError):
        verdict = False
    return _store_callable_capability(
        _GEN_TESTS_ACCEPTS_CX, gen, verdict
    )


def _has_gen_tests(family):
    """True if the family has been upgraded for axis A multi-test (gen-PR iter-1):
    it carries a callable ``gen_tests`` attribute that returns ``list[TestEntry]``
    for a given idx. The adoption pattern (spec.md §5.1): each upgraded family
    file defines both ``family_X(idx)`` AND ``gen_X_tests(idx)``, then attaches
    the latter: ``family_X.gen_tests = gen_X_tests``. Discoverable here.

    Backward compat: families WITHOUT gen_tests get unchanged behavior — no
    ``tests`` field in the quad, admit path uses the single existing testbench
    exactly as before. The multi-test discrimination tightening kicks in only
    for opted-in families."""
    cached = _cached_callable_capability(_HAS_GEN_TESTS, family)
    if cached is not _CALLABLE_CAPABILITY_CACHE_MISS:
        return cached
    return _store_callable_capability(
        _HAS_GEN_TESTS,
        family,
        callable(getattr(family, "gen_tests", None)),
    )


def _uses_gen_tests(family, fallback_policy=None):
    if fallback_policy is not None:
        _normalize_testpoint_fallback_policy(fallback_policy)
    return _has_gen_tests(family)


_SKEL_FN = re.compile(r"f_\d+")
_SKEL_NUM = re.compile(r"-?\d+")
_SKEL_WS = re.compile(r"\s+")
_RESERVED_REASONING_ENVELOPE = re.compile(
    r"</?(?:think|thought)>", re.IGNORECASE)


def _reasoning_contains_reserved_envelope(value):
    """Return whether a JSON-shaped reasoning value embeds output wrappers."""
    pending = [value]
    seen = set()
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if _RESERVED_REASONING_ENVELOPE.search(item):
                return True
            continue
        if isinstance(item, (list, tuple, dict)):
            identity = id(item)
            if identity in seen:
                continue
            seen.add(identity)
            pending.extend(item.values() if isinstance(item, dict) else item)
    return False


def code_skeleton(code):
    """Structural skeleton of a candidate's C code: strip the ``f_N`` name and every
    integer constant, collapse whitespace. Two candidates with the same skeleton are
    structurally identical (differ only in constants) -- the auto-complexity knob uses
    this to detect when a complexity level's structural variety is exhausted."""
    s = _SKEL_FN.sub("f", code or "")
    s = _SKEL_NUM.sub("N", s)
    return _SKEL_WS.sub(" ", s).strip()


def build_candidate(
        index, family_index=None, complexity=0, *, family_registry=None,
        fallback_policy=None):
    """Build one unverified candidate for the global ``index``.

    Default (``family_index is None``): round-robin across all families by
    ``index``. Single-topic mode (``family_index`` set): use only that family,
    offset so the C function name ``f_{...}`` never collides with other topics
    while staying unique within this topic. ``complexity`` is forwarded only to
    families that accept it (phase-2 tiered families); phase-1 families ignore it.
    """
    families = FAMILIES if family_registry is None else family_registry
    normalized_fallback_policy = (
        None
        if fallback_policy is None
        else _normalize_testpoint_fallback_policy(fallback_policy)
    )
    if family_index is None:
        resolved_family_index = index % len(families)
        family = families[resolved_family_index]
        fam_idx = index
        generation_mode = "global"
    else:
        resolved_family_index = family_index
        family = families[family_index]
        fam_idx = family_index * 1_000_000_000 + index
        generation_mode = "per_family"
    accepts_complexity = _accepts_complexity(family)
    effective_complexity = max(0, complexity) if accepts_complexity else 0
    if accepts_complexity:
        candidate = family(fam_idx, effective_complexity)
    else:
        candidate = family(fam_idx)
    if not isinstance(candidate, dict):
        raise TypeError(
            f"family {getattr(family, '__name__', family)!r} returned "
            f"{type(candidate).__name__}; expected a candidate object"
        )
    if _reasoning_contains_reserved_envelope(candidate.get("reasoning")):
        raise ValueError(
            f"family {getattr(family, '__name__', family)!r} returned a "
            "reserved reasoning envelope; deterministic families must emit "
            "body-only reasoning because the converter owns output wrappers"
        )
    # Axis A (gen-PR iter-1): if the family has been upgraded with a gen_tests
    # attribute, attach the spec-derived testpoints to the candidate. The admit
    # path uses this list to tighten the S1 discrimination floor (union-cardinality
    # check + 4-bucket verdict aggregation per spec.md §2.2). Families without
    # gen_tests get unchanged behavior (no ``tests`` field, single-testbench
    # admit path). Per-family adoption is incremental.
    #
    # Complexity threading: if gen_tests accepts a ``complexity`` parameter (same
    # inspection pattern as the family callable itself), forward it. This keeps
    # testpoint expected values aligned with the family's tier-specific oracle —
    # tier 0 vs tier 3 typically have different oracles for the same idx, and
    # gen_tests must produce expecteds matching the tier that was BUILT, not a
    # default tier 0.
    if _uses_gen_tests(
            family, fallback_policy=normalized_fallback_policy):
        gen = family.gen_tests
        try:
            tests = (list(gen(fam_idx, effective_complexity))
                     if _gen_tests_accepts_complexity(gen) else list(gen(fam_idx)))
        except Exception as e:
            # gen_tests is producer-side discipline; a crash here is a family bug
            # the family-author should see, not silent fallback. Surface clearly.
            raise RuntimeError(
                f"family {getattr(family, '__name__', repr(family))}.gen_tests"
                f"({fam_idx}) raised {type(e).__name__}: {e}. "
                f"Producer-side bug — fix the gen_tests function; "
                f"automatic downgrade is not permitted."
            ) from e
        # Serialize TestEntry instances to dict form so the JSONL output stays
        # plain-dict (no dataclass-class dependency at admit/converter time).
        candidate["tests"] = [
            tp.to_dict() if hasattr(tp, "to_dict") else dict(tp)
            for tp in tests
        ]
    if "generation_provenance" in candidate:
        raise ValueError(
            f"family {getattr(family, '__name__', family)!r} returned the reserved "
            "generation_provenance field"
        )
    candidate["generation_provenance"] = {
        "schema": "strict-c-candidate-provenance-v1",
        "mode": generation_mode,
        "family_index": resolved_family_index,
        "local_index": index,
        "complexity": effective_complexity,
    }
    candidate["candidate"] = True
    candidate["verified"] = False
    return candidate


def _build_candidate_with_dispatch(
        index, family_index=None, complexity=0, *, family_registry=None,
        fallback_policy=None):
    """Build from a snapshot when supplied; preserve legacy direct-call shape."""
    if family_registry is None and fallback_policy is None:
        return build_candidate(index, family_index, complexity)
    normalized_fallback_policy = (
        None
        if fallback_policy is None
        else _normalize_testpoint_fallback_policy(fallback_policy)
    )
    accepts_dispatch = _cached_callable_capability(
        _BUILD_CANDIDATE_ACCEPTS_DISPATCH, build_candidate
    )
    if accepts_dispatch is _CALLABLE_CAPABILITY_CACHE_MISS:
        try:
            parameters = inspect.signature(build_candidate).parameters.values()
            names = {parameter.name for parameter in parameters}
            accepts_keywords = any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            )
            accepts_dispatch = (
                accepts_keywords
                or {"family_registry", "fallback_policy"}.issubset(names)
            )
        except (TypeError, ValueError):
            accepts_dispatch = False
        accepts_dispatch = _store_callable_capability(
            _BUILD_CANDIDATE_ACCEPTS_DISPATCH,
            build_candidate,
            accepts_dispatch,
        )
    if not accepts_dispatch:
        return build_candidate(index, family_index, complexity)
    families = tuple(FAMILIES) if family_registry is None else family_registry
    fallback = (
        capture_testpoint_fallback_policy()
        if normalized_fallback_policy is None
        else normalized_fallback_policy
    )
    return build_candidate(
        index,
        family_index,
        complexity,
        family_registry=families,
        fallback_policy=fallback,
    )


def canonical_candidate_bytes(candidate):
    """Return the stable JSON representation used by certification."""
    return json.dumps(
        candidate,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


_EMPTY_CANDIDATE_CHAIN_SHA256 = (b"\0" * 32).hex()


def _candidate_shard_semantic_sha256(rows):
    digest = hashlib.sha256()
    for row in rows:
        encoded = canonical_candidate_bytes(row)
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _extend_candidate_chain(chain_sha256, shard_sha256):
    if not (isinstance(chain_sha256, str)
            and re.fullmatch(r"[0-9a-f]{64}", chain_sha256)
            and isinstance(shard_sha256, str)
            and re.fullmatch(r"[0-9a-f]{64}", shard_sha256)):
        raise ValueError("candidate-chain extension requires SHA-256 digests")
    return hashlib.sha256(
        bytes.fromhex(chain_sha256) + bytes.fromhex(shard_sha256)
    ).hexdigest()


def update_candidate_domain_digest(hasher, candidate):
    """Add one canonical generator output to an exhaustive-domain digest."""
    encoded = canonical_candidate_bytes(candidate)
    hasher.update(len(encoded).to_bytes(8, "big"))
    hasher.update(encoded)


def candidate_domain_sha256(family_index, idx_range, complexities):
    """Hash every deterministic candidate in a certified family domain."""
    hasher = hashlib.sha256()
    for complexity in complexities:
        for index in range(idx_range + 1):
            update_candidate_domain_digest(
                hasher,
                build_candidate(index, family_index, complexity),
            )
    return hasher.hexdigest()


def get_next_index(output_dir):
    """Determine the next output file index."""
    if not os.path.exists(output_dir):
        return 1

    max_idx = 0
    for fname in os.listdir(output_dir):
        if fname.startswith("candidates_") and fname.endswith(".jsonl"):
            try:
                idx = int(fname.replace("candidates_", "").replace(".jsonl", ""))
                max_idx = max(max_idx, idx)
            except ValueError:
                pass

    return max_idx + 1


def output_size_mib(output_dir):
    """Return current output directory size in MiB."""
    total = 0
    if not os.path.isdir(output_dir):
        return 0.0
    for root, _, files in os.walk(output_dir):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return total / (1024 * 1024)


def estimate_candidates_file_mib(index, num_candidates, family_index=None,
                                 complexity=0, max_candidate_attempts=0, *,
                                 family_registry=None, fallback_policy=None):
    """Estimate the next JSONL file size without materialising the file.

    The estimate samples first/middle/last rows. Per-topic generation already
    leaves 20% headroom, so this is enough to prevent writing a second file that
    would obviously exceed a directory size cap.
    """
    if num_candidates <= 0:
        return 0.0
    base = index * _effective_attempt_stride(
        num_candidates, max_candidate_attempts
    )
    offsets = sorted({0, num_candidates // 2, num_candidates - 1})
    row_bytes = []
    for offset in offsets:
        candidate = _build_candidate_with_dispatch(
            base + offset,
            family_index,
            complexity,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
        )
        row_bytes.append(len(json.dumps(candidate).encode("utf-8")) + 1)
    return (sum(row_bytes) / len(row_bytes) * num_candidates) / (1024 * 1024)


def next_file_exceeds_max_mib(output_dir, index, num_candidates, family_index,
                              max_mib, current_mib=None, complexity=0,
                              max_candidate_attempts=0, *,
                              family_registry=None, fallback_policy=None):
    """Return ``(exceeds, current_mib, next_mib)`` for the next JSONL write.

    ``current_mib`` may be passed in to avoid re-walking the directory (the main
    loop tracks it incrementally); it is computed on demand when omitted.
    """
    if current_mib is None:
        current_mib = output_size_mib(output_dir)
    if max_mib <= 0:
        return False, current_mib, 0.0
    next_mib = estimate_candidates_file_mib(
        index, num_candidates, family_index, complexity,
        max_candidate_attempts=max_candidate_attempts,
        family_registry=family_registry,
        fallback_policy=fallback_policy)
    return current_mib + next_mib > max_mib, current_mib, next_mib


def load_code_skeleton_state(output_dir):
    """Recover normalized code skeletons from existing candidate JSONL files."""
    seen = set()
    if not os.path.isdir(output_dir):
        return seen
    for fname in sorted(os.listdir(output_dir)):
        if not (fname.startswith("candidates_") and fname.endswith(".jsonl")):
            continue
        path = os.path.join(output_dir, fname)
        for _, row in _iter_valid_candidate_rows(path):
            seen.add(code_skeleton(row["code"]))
    return seen


def _iter_valid_candidate_rows(path):
    """Yield strict candidate rows, failing at the exact corrupt input line."""
    try:
        fh = open(path, encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"cannot read candidate file {path}: {exc}") from exc
    with fh:
        for line_number, line in enumerate(fh, 1):
            if not line.strip():
                raise RuntimeError(
                    f"invalid candidate blank line at {path}:{line_number}"
                )
            try:
                row = json.loads(line)
            except (ValueError, TypeError) as exc:
                raise RuntimeError(
                    f"invalid candidate JSON at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise RuntimeError(
                    f"invalid candidate object at {path}:{line_number}: expected object"
                )
            code = row.get("code")
            if not isinstance(code, str) or not code.strip():
                raise RuntimeError(
                    f"invalid candidate code at {path}:{line_number}: expected "
                    "a non-empty string"
                )
            yield line_number, row


def iter_candidate_files_recursive(root):
    """Yield strict-C candidate JSONL files below ``root`` in stable order."""
    if os.path.isfile(root):
        # An explicit --dupe-root may be any JSONL filename. Directory roots
        # retain the candidates_*.jsonl filter to avoid unrelated JSONL data.
        yield root
        return
    if not os.path.isdir(root):
        return
    def raise_walk_error(exc):
        raise RuntimeError(
            f"cannot traverse explicit duplicate root {root}: {exc}"
        ) from exc

    for dirpath, dirnames, files in os.walk(root, onerror=raise_walk_error):
        dirnames.sort()
        for fname in sorted(files):
            if fname.startswith("candidates_") and fname.endswith(".jsonl"):
                yield os.path.join(dirpath, fname)


def load_corpus_code_skeleton_state(roots, *, require_roots=False):
    """Recover normalized code skeletons from one or more candidate roots."""
    seen = set()
    seen_paths = set()
    for root in roots:
        if require_roots and not os.path.exists(root):
            raise RuntimeError(f"explicit duplicate root does not exist: {root}")
        found = False
        for path in iter_candidate_files_recursive(root):
            found = True
            try:
                real = os.path.realpath(path)
            except OSError:
                real = path
            if real in seen_paths:
                continue
            seen_paths.add(real)
            for _, row in _iter_valid_candidate_rows(path):
                seen.add(code_skeleton(row["code"]))
        if require_roots and os.path.isfile(root) and not found:
            raise RuntimeError(f"explicit duplicate root is not readable: {root}")
    return seen


def _external_dupe_root_inventory_unchecked(roots, *, require_roots=False):
    """Capture root kind, candidate topology, and mutation-sensitive identity.

    Content is parsed separately into the semantic skeleton set.  Device/inode,
    size, mtime, and ctime make later checks O(number of files), rather than
    rereading a potentially multi-gigabyte historical corpus before every
    candidate shard.  The before/after inventories around the initial parse
    prove that the semantic set came from one stable filesystem snapshot.
    """
    topology = []
    identities = []
    for root in roots:
        if not os.path.exists(root):
            if require_roots:
                raise ExternalDupeRootDrift(
                    f"explicit duplicate root disappeared: {root}"
                )
            continue
        try:
            root_stat = os.stat(root)
        except OSError as exc:
            raise ExternalDupeRootDrift(
                f"explicit duplicate root disappeared: {root}"
            ) from exc
        if os.path.isfile(root):
            kind = "file"
            paths = [root]
        elif os.path.isdir(root):
            kind = "directory"
            paths = sorted(iter_candidate_files_recursive(root))
        else:
            raise ExternalDupeRootDrift(
                f"explicit duplicate root has unsupported type: {root}"
            )

        logical_paths = []
        for path in paths:
            try:
                stat_result = os.stat(path)
            except OSError as exc:
                raise ExternalDupeRootDrift(
                    f"explicit duplicate candidate disappeared: {path}"
                ) from exc
            logical = os.path.abspath(path)
            logical_paths.append(logical)
            identities.append((
                logical,
                os.path.realpath(path),
                int(stat_result.st_dev),
                int(stat_result.st_ino),
                int(stat_result.st_mode),
                int(stat_result.st_size),
                int(stat_result.st_mtime_ns),
                int(stat_result.st_ctime_ns),
            ))
        topology.append((
            root,
            kind,
            int(root_stat.st_dev),
            int(root_stat.st_ino),
            int(root_stat.st_mode),
            tuple(logical_paths),
        ))
    return tuple(topology), tuple(identities)


def _external_dupe_root_inventory(roots, *, require_roots=False):
    """Translate every traversal/metadata failure into snapshot drift."""
    try:
        return _external_dupe_root_inventory_unchecked(
            roots, require_roots=require_roots
        )
    except ExternalDupeRootDrift:
        raise
    except (OSError, RuntimeError) as exc:
        raise ExternalDupeRootDrift(
            "cannot prove explicit duplicate-root topology and identity: "
            f"{exc}"
        ) from exc


def capture_external_dupe_snapshot(roots, *, require_roots=False):
    """Return a stable semantic/filesystem snapshot for explicit dupe roots."""
    before = _external_dupe_root_inventory(
        roots, require_roots=require_roots
    )
    try:
        skeletons = load_corpus_code_skeleton_state(
            roots, require_roots=require_roots
        )
    except ExternalDupeRootDrift:
        raise
    except (OSError, RuntimeError) as exc:
        raise ExternalDupeRootDrift(
            "cannot read a stable explicit duplicate-root semantic snapshot: "
            f"{exc}"
        ) from exc
    after = _external_dupe_root_inventory(
        roots, require_roots=require_roots
    )
    if before != after:
        raise ExternalDupeRootDrift(
            "explicit duplicate roots changed while their initial snapshot "
            "was being read"
        )
    snapshot = {
        "roots": tuple(roots),
        "topology": before[0],
        "identities": before[1],
        "skeletons_sha256": _structural_state_sha256(skeletons),
    }
    return skeletons, snapshot


def assert_external_dupe_snapshot(snapshot, boundary):
    """Fail when an explicit root drifts from the snapshot used for dedupe."""
    try:
        current = _external_dupe_root_inventory(
            snapshot["roots"], require_roots=True
        )
    except ExternalDupeRootDrift as exc:
        raise ExternalDupeRootDrift(
            "explicit duplicate roots could not be revalidated after the "
            f"generation snapshot ({boundary}): {exc}"
        ) from exc
    if (current[0] != snapshot["topology"]
            or current[1] != snapshot["identities"]):
        raise ExternalDupeRootDrift(
            "explicit duplicate roots changed after the generation snapshot "
            f"({boundary}); refusing mixed-snapshot output"
        )


def validate_explicit_dupe_roots(output_dir, roots):
    """Resolve explicit roots and reject typos or overlap with active output."""
    output_real = os.path.realpath(os.path.abspath(output_dir))
    normalized = []
    for root in roots:
        real = os.path.realpath(os.path.abspath(os.fspath(root)))
        if not os.path.exists(real):
            raise RuntimeError(f"explicit duplicate root does not exist: {root}")
        try:
            common = os.path.commonpath([output_real, real])
        except ValueError:
            common = None
        if common in {output_real, real}:
            raise RuntimeError(
                f"explicit duplicate root overlaps active output directory: {root}"
            )
        normalized.append(real)
    return sorted(set(normalized))


def _validate_candidate_provenance_row(
        row, path, line_number, shard_index, previous_local_index,
        generation_request, *, family_registry=None, fallback_policy=None):
    families = FAMILIES if family_registry is None else family_registry
    stride = generation_request["effective_attempt_stride"]
    requested_family = generation_request["family_index"]
    expected_mode = "global" if requested_family is None else "per_family"
    lower = shard_index * stride
    upper = lower + stride
    provenance = row.get("generation_provenance")
    expected_keys = {
        "schema", "mode", "family_index", "local_index", "complexity"
    }
    if (not isinstance(provenance, dict)
            or set(provenance) != expected_keys):
        raise RuntimeError(
            f"candidate provenance is missing or malformed at {path}:{line_number}"
        )
    local_index = provenance.get("local_index")
    complexity = provenance.get("complexity")
    family_index = provenance.get("family_index")
    if not (
            provenance.get("schema") == "strict-c-candidate-provenance-v1"
            and provenance.get("mode") == expected_mode
            and isinstance(local_index, int)
            and not isinstance(local_index, bool)
            and lower <= local_index < upper
            and local_index > previous_local_index
            and isinstance(complexity, int)
            and not isinstance(complexity, bool)
            and complexity >= 0):
        raise RuntimeError(
            f"candidate provenance does not bind shard {shard_index} at "
            f"{path}:{line_number}"
        )
    expected_family = (
        local_index % len(families)
        if requested_family is None else requested_family
    )
    if family_index != expected_family:
        raise RuntimeError(
            f"candidate family provenance mismatch at {path}:{line_number}"
        )
    family_accepts_complexity = _accepts_complexity(families[expected_family])
    if not family_accepts_complexity:
        complexity_valid = complexity == 0
    elif not generation_request["auto_complexity"]:
        complexity_valid = complexity == generation_request["starting_complexity"]
    else:
        complexity_valid = (
            generation_request["starting_complexity"] <= complexity
            <= max(
                generation_request["starting_complexity"],
                generation_request["max_complexity"],
            )
        )
    if not complexity_valid:
        raise RuntimeError(
            f"candidate complexity provenance does not bind the active request "
            f"at {path}:{line_number}"
        )
    expected = _build_candidate_with_dispatch(
        local_index,
        requested_family,
        complexity,
        family_registry=(families if family_registry is not None else None),
        fallback_policy=fallback_policy,
    )
    expected = json.loads(json.dumps(expected))
    if row != expected:
        raise RuntimeError(
            f"candidate deterministic provenance replay mismatch at "
            f"{path}:{line_number}"
        )
    return local_index


def validate_candidate_row_provenance(
        output_dir, generation_request, *, family_registry=None,
        fallback_policy=None):
    """Bind every retained row to its owning shard and deterministic generator."""
    if not _valid_generation_request(generation_request):
        raise ValueError("candidate provenance validation requires a valid request")
    family_registry, fallback_policy, _ = (
        _resolve_generation_dispatch_snapshot(
            generation_request,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
            boundary="candidate provenance replay",
        )
    )
    for shard_index, path in _candidate_indexed_paths(output_dir):
        previous_local_index = (
            shard_index * generation_request["effective_attempt_stride"] - 1
        )
        for line_number, row in _iter_valid_candidate_rows(path):
            previous_local_index = _validate_candidate_provenance_row(
                row, path, line_number, shard_index, previous_local_index,
                generation_request,
                family_registry=family_registry,
                fallback_policy=fallback_policy,
            )
    return True


def topic_bucket(candidate):
    """Bucket used for producer-side diversity balancing.

    For now the emitted ``topic`` is the right granularity: the skew we need to
    prevent is an exact-topic bucket such as
    ``Compositional Pipelines: depth-5 primitive composition``. Keeping this as a
    helper makes future normalisation explicit instead of scattering string
    access through the writer.
    """
    topic = candidate.get("topic", "")
    if not isinstance(topic, str) or not topic.strip():
        return "<missing-topic>"
    return topic.strip()


def load_topic_state(output_dir):
    """Recover accepted topic-bucket counts from existing candidate JSONL files."""
    counts = Counter()
    if not os.path.isdir(output_dir):
        return counts
    for fname in sorted(os.listdir(output_dir)):
        if not (fname.startswith("candidates_") and fname.endswith(".jsonl")):
            continue
        path = os.path.join(output_dir, fname)
        try:
            with open(path) as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if isinstance(row, dict):
                        counts[topic_bucket(row)] += 1
        except (OSError, ValueError, TypeError):
            continue
    return counts


def _topic_bucket_allowed(topic_counts, bucket, max_topic_fraction):
    """Return True when accepting ``bucket`` keeps topic skew under the cap."""
    if topic_counts is None or max_topic_fraction <= 0:
        return True
    accepted = sum(topic_counts.values())
    limit = max(1, int((accepted + 1) * max_topic_fraction + 0.999999))
    return topic_counts[bucket] < limit


def _auto_record_skeleton(auto, skeleton, is_new):
    """Record one skeleton observation and maybe bump complexity.

    Low novelty may escalate complexity, but terminal saturation at the maximum
    tier requires a complete zero-novelty window. A sparse productive family is
    not exhausted merely because its rate is below the escalation threshold.
    """
    if auto is None:
        return False
    if is_new:
        auto["seen"].add(skeleton)
    auto["window"].append(1 if is_new else 0)
    while len(auto["window"]) > auto["window_size"]:
        auto["window"].popleft()
    if len(auto["window"]) == auto["window_size"]:
        rate = sum(auto["window"]) / len(auto["window"])
        if rate < auto["threshold"] and auto["complexity"] < auto["max_complexity"]:
            auto["complexity"] += 1
            auto["window"].clear()
            if not auto.get("silent", False):
                print(f"auto-complexity: new-skeleton rate {rate:.4f} < "
                      f"{auto['threshold']} -> complexity {auto['complexity']} "
                      f"({len(auto['seen'])} distinct skeletons so far)")
            return False
        if rate < auto["threshold"]:
            return not any(auto["window"])
    return False


def _fixed_tier_novelty_exhausted(window, is_new):
    """Record fixed-tier novelty and prove a full zero-novelty window.

    Unlike auto-complexity, fixed-tier generation must not use a low-rate
    threshold: a sparse but still productive family may remain fillable. Only a
    complete window containing no new skeleton at all is terminal evidence.
    """
    if window is None:
        return False
    window.append(1 if is_new else 0)
    return len(window) == window.maxlen and not any(window)


def _candidate_publication_identity(path):
    """Return the inode/content identity owned by one candidate publication."""
    stat_result = os.stat(path, follow_symlinks=False)
    return {
        "device": int(stat_result.st_dev),
        "inode": int(stat_result.st_ino),
        "size": int(stat_result.st_size),
        "mtime_ns": int(stat_result.st_mtime_ns),
        "ctime_ns": int(stat_result.st_ctime_ns),
        "sha256": _file_sha256(path),
    }


def _publication_identity_matches(path, identity):
    try:
        stat_result = os.stat(path, follow_symlinks=False)
        return (
            int(stat_result.st_dev) == identity["device"]
            and int(stat_result.st_ino) == identity["inode"]
            and int(stat_result.st_size) == identity["size"]
            and _file_sha256(path) == identity["sha256"]
        )
    except OSError:
        return False


def _publication_inode_matches(path, identity):
    try:
        stat_result = os.stat(path, follow_symlinks=False)
    except OSError:
        return False
    return (
        int(stat_result.st_dev) == identity["device"]
        and int(stat_result.st_ino) == identity["inode"]
    )


def _publication_staging_metadata_matches(path, identity):
    try:
        stat_result = os.stat(path, follow_symlinks=False)
    except OSError:
        return False
    return (
        int(stat_result.st_dev) == identity["device"]
        and int(stat_result.st_ino) == identity["inode"]
        and int(stat_result.st_size) == identity["size"]
        and int(stat_result.st_mtime_ns) == identity["mtime_ns"]
        and int(stat_result.st_ctime_ns) == identity["ctime_ns"]
    )


def _publish_candidate_no_clobber(
        tmp, destination, expected_identity=None):
    """Atomically publish ``tmp`` without replacing a competing destination."""
    # Bind ownership before publication. A peer that somehow mutates the linked
    # inode after publication cannot redefine what this process is allowed to
    # remove during rollback.
    identity = (
        _candidate_publication_identity(tmp)
        if expected_identity is None else expected_identity
    )
    if not _publication_staging_metadata_matches(tmp, identity):
        raise RuntimeError(
            f"candidate staging file changed before publication: {tmp}"
        )
    try:
        os.link(tmp, destination, follow_symlinks=False)
    except FileExistsError as exc:
        raise RuntimeError(
            "candidate destination appeared during generation; refusing to "
            f"overwrite preexisting data: {destination}"
        ) from exc
    try:
        linked_identity_stable = (
            _publication_inode_matches(tmp, identity)
            and _publication_inode_matches(destination, identity)
            and os.path.getsize(tmp) == identity["size"]
            and os.path.getsize(destination) == identity["size"]
        )
    except OSError:
        linked_identity_stable = False
    if not linked_identity_stable:
        if _publication_inode_matches(destination, identity):
            os.remove(destination)
            _fsync_directory(os.path.dirname(destination) or ".")
        raise RuntimeError(
            "candidate publication changed during atomic linking; refusing "
            f"the unstable destination: {destination}"
        )
    _fsync_directory(os.path.dirname(destination) or ".")
    try:
        os.remove(tmp)
    except BaseException:
        if _publication_inode_matches(destination, identity):
            os.remove(destination)
            _fsync_directory(os.path.dirname(destination) or ".")
        raise
    _fsync_directory(os.path.dirname(destination) or ".")
    if not _publication_identity_matches(destination, identity):
        if _publication_inode_matches(destination, identity):
            os.remove(destination)
            _fsync_directory(os.path.dirname(destination) or ".")
        raise RuntimeError(
            "candidate destination changed before publication completed; "
            f"refusing the unstable destination: {destination}"
        )
    return identity


def _remove_owned_candidate_publication(path, identity):
    """Remove only the exact inode/content published by this process."""
    if not _publication_identity_matches(path, identity):
        raise RuntimeError(
            "candidate publication changed ownership during rollback; "
            f"refusing to delete preexisting or competing data: {path}"
        )
    for marker_path in (
            _target_stop_marker(path), _structural_saturation_marker(path)):
        try:
            os.remove(marker_path)
        except FileNotFoundError:
            pass
    output_dir = os.path.dirname(path) or "."
    _fsync_directory(output_dir)
    if not _publication_identity_matches(path, identity):
        raise RuntimeError(
            "candidate publication changed ownership during rollback; "
            f"refusing to delete preexisting or competing data: {path}"
        )
    os.remove(path)
    _fsync_directory(output_dir)


def _rollback_generation_publications(
        output_dir, initial_state_text, publications,
        publication_journal=None):
    """Restore the pre-run commit, then remove only this run's new shards."""
    journal = _read_generation_publication_journal(output_dir)
    if not publications and journal is None:
        return
    if publication_journal is not None and journal is not None and any(
            journal[field] != publication_journal[field]
            for field in (
                "generation_contract_sha256", "initial_state_sha256",
                "initial_last_file_index",
            )):
        raise RuntimeError(
            "refusing to roll back another generation run's publication journal"
        )
    # State must move backward first. A crash after this write leaves new shards
    # visibly ahead of state, so normal transaction recovery remains fail-closed.
    _atomic_write_text(_generation_state_path(output_dir), initial_state_text)
    if journal is not None:
        try:
            initial_state = json.loads(initial_state_text)
        except (ValueError, TypeError) as exc:
            raise RuntimeError(
                "initial generation state bytes became unparsable during rollback"
            ) from exc
        recover_generation_transaction(output_dir, initial_state)
        return
    cleanup_errors = []
    for path, identity in reversed(publications):
        try:
            _remove_owned_candidate_publication(path, identity)
        except (OSError, RuntimeError) as exc:
            cleanup_errors.append(str(exc))
    if cleanup_errors:
        raise RuntimeError(
            "generation rollback preserved a non-owned candidate publication: "
            + "; ".join(cleanup_errors)
        )
    _remove_generation_publication_journal(
        output_dir, expected_context=publication_journal
    )


def write_candidates_file(output_dir, index, num_candidates, family_index=None,
                          auto=None, max_candidate_attempts=0,
                          seen_skeletons=None, topic_counts=None,
                          max_topic_fraction=0.0,
                          target_unique_skeletons=0, complexity=0,
                          allow_structural_saturation=False,
                          structural_saturation_window=2000,
                          generation_request=None, before_publish=None,
                          publication_out=None, publication_journal=None, *,
                          family_registry=None, fallback_policy=None):
    """Write one file of candidates atomically without clobbering a peer.

    Writing to a temp file then hard-linking it into place means an interrupt
    cannot leave a half-written JSONL or overwrite a destination created by a
    competing writer. Resume picks up cleanly at the next index.
    Each file owns ``max_candidate_attempts`` candidate IDs, not just
    ``num_candidates`` written rows. Duplicate/over-quota skips consume IDs, so
    attempt-striding prevents one file from replaying another file's skipped
    candidates.

    When ``auto`` (the complexity-knob state dict) is given, each row is generated at
    the current ``auto['complexity']``; its code skeleton is tracked, and when the new-
    skeleton rate over a sliding window falls below ``auto['threshold']`` the complexity
    is bumped (capped at ``auto['max_complexity']``) -- i.e. complexity rises as unique
    results drop. State persists across files (the dict is owned by main()).
    """
    if (isinstance(num_candidates, bool) or not isinstance(num_candidates, int)
            or num_candidates <= 0):
        raise ValueError("num_candidates must be a positive integer")
    dispatch_snapshot_supplied = (
        family_registry is not None or fallback_policy is not None
    )
    if dispatch_snapshot_supplied:
        captured_family_registry = (
            tuple(FAMILIES)
            if family_registry is None else tuple(family_registry)
        )
        captured_fallback_policy = (
            capture_testpoint_fallback_policy()
            if fallback_policy is None
            else _normalize_testpoint_fallback_policy(fallback_policy)
        )
        captured_source_sha256 = generation_source_sha256(
            family_index,
            family_registry=captured_family_registry,
            fallback_policy=captured_fallback_policy,
        )
    else:
        captured_family_registry = None
        captured_fallback_policy = None
        captured_source_sha256 = None
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, f"candidates_{index:04d}.jsonl")
    if os.path.lexists(fname):
        raise RuntimeError(
            f"candidate destination already exists; refusing to overwrite: {fname}"
        )

    if auto is not None:
        seen_skeletons = auto["seen"]
    elif seen_skeletons is None:
        seen_skeletons = set()
    initial_seen_skeletons = set(seen_skeletons)
    initial_topic_counts = (
        Counter(topic_counts) if topic_counts is not None else None
    )
    configured_max_candidate_attempts = max(0, int(max_candidate_attempts))
    starting_complexity = (
        int(auto["complexity"]) if auto is not None else max(0, int(complexity))
    )
    configured_starting_complexity = (
        int(auto.get("configured_starting_complexity", starting_complexity))
        if auto is not None else starting_complexity
    )
    starting_novelty_window = (
        list(auto["window"]) if auto is not None else []
    )
    attempts = 0
    written = 0
    target_stop = False
    structural_saturated = False
    saturation_reason = None
    fixed_tier_window = (
        deque(maxlen=max(1, int(structural_saturation_window)))
        if allow_structural_saturation and auto is None else None
    )
    if max_candidate_attempts <= 0:
        max_candidate_attempts = max(num_candidates * 100, num_candidates + 100)
    attempt_stride = _effective_attempt_stride(
        num_candidates, max_candidate_attempts)
    base = index * attempt_stride
    if generation_request is None and (
            allow_structural_saturation or target_unique_skeletons > 0):
        generation_request = build_generation_request(
            family_index=family_index,
            per_file=num_candidates,
            max_candidate_attempts=configured_max_candidate_attempts,
            allow_structural_saturation=allow_structural_saturation,
            auto_complexity=auto is not None,
            starting_complexity=configured_starting_complexity,
            max_complexity=(
                int(auto["max_complexity"])
                if auto is not None else configured_starting_complexity
            ),
            complexity_window=(
                int(auto["window_size"])
                if auto is not None else structural_saturation_window
            ),
            complexity_threshold=(
                float(auto["threshold"]) if auto is not None else 0.0
            ),
            target_unique_skeletons=target_unique_skeletons,
            max_topic_fraction=max_topic_fraction,
            external_skeletons=initial_seen_skeletons,
            family_registry=captured_family_registry,
            fallback_policy=captured_fallback_policy,
        )
    if generation_request is not None:
        (
            captured_family_registry,
            captured_fallback_policy,
            captured_source_sha256,
        ) = _resolve_generation_dispatch_snapshot(
            generation_request,
            family_registry=captured_family_registry,
            fallback_policy=captured_fallback_policy,
            boundary="before candidate generation",
        )
        dispatch_snapshot_supplied = True
    if allow_structural_saturation:
        if family_index is None:
            raise ValueError(
                "controlled structural saturation requires a single family_index"
            )
        if not _valid_generation_request(generation_request):
            raise ValueError("invalid generation_request for structural saturation")
        core_binding = {
            "family_index": family_index,
            "per_file": int(num_candidates),
            "configured_max_candidate_attempts": configured_max_candidate_attempts,
            "effective_attempt_stride": attempt_stride,
            "allow_structural_saturation": True,
            "auto_complexity": auto is not None,
            "starting_complexity": configured_starting_complexity,
            "complexity_window": (
                int(auto["window_size"])
                if auto is not None else max(1, int(structural_saturation_window))
            ),
            "target_unique_skeletons": max(0, int(target_unique_skeletons)),
            "max_topic_fraction": max(0.0, float(max_topic_fraction)),
        }
        if any(generation_request[key] != value
               for key, value in core_binding.items()):
            raise ValueError(
                "generation_request does not match the active writer configuration"
            )
        if auto is not None and (
                generation_request["max_complexity"]
                    != max(0, int(auto["max_complexity"]))
                or generation_request["complexity_threshold"]
                    != float(auto["threshold"])):
            raise ValueError(
                "generation_request does not match auto-complexity configuration"
            )
    if target_unique_skeletons > 0:
        target_binding = {
            "family_index": family_index,
            "per_file": int(num_candidates),
            "configured_max_candidate_attempts": configured_max_candidate_attempts,
            "effective_attempt_stride": attempt_stride,
            "allow_structural_saturation": bool(allow_structural_saturation),
            "auto_complexity": auto is not None,
            "starting_complexity": configured_starting_complexity,
            "target_unique_skeletons": max(0, int(target_unique_skeletons)),
            "max_topic_fraction": max(0.0, float(max_topic_fraction)),
        }
        if (not _valid_generation_request(generation_request)
                or any(generation_request[key] != value
                       for key, value in target_binding.items())):
            raise ValueError(
                "generation_request does not match the active target-stop configuration"
            )

    # STREAM JSONL: one bare JSON object per line, so a ~1GB file never holds the
    # whole candidate list (or its serialized string) in memory -- peak memory is a
    # single candidate. Publication is atomic and no-clobber.
    publication_identity = None
    published = False
    tmp_fd = None
    tmp = None
    try:
        tmp_fd, tmp = tempfile.mkstemp(
            prefix=f".{os.path.basename(fname)}.",
            suffix=".tmp",
            dir=output_dir,
            text=True,
        )
        with os.fdopen(tmp_fd, "w") as f:
            tmp_fd = None
            offset = 0
            while written < num_candidates:
                if (target_unique_skeletons > 0
                        and len(seen_skeletons) >= target_unique_skeletons):
                    target_stop = written < num_candidates
                    break
                if attempts >= max_candidate_attempts:
                    if allow_structural_saturation:
                        structural_saturated = True
                        saturation_reason = "max_candidate_attempts"
                        break
                    raise RuntimeError(
                        f"stopped after {attempts} candidate attempts while writing "
                        f"{fname}: wrote {written}/{num_candidates}; normalized code "
                        f"skeleton space appears exhausted"
                    )
                attempts += 1
                cx = (
                    auto["complexity"]
                    if auto is not None else max(0, complexity)
                )
                cand = _build_candidate_with_dispatch(
                    base + offset,
                    family_index,
                    cx,
                    family_registry=captured_family_registry,
                    fallback_policy=captured_fallback_policy,
                )
                offset += 1
                sk = code_skeleton(cand.get("code", ""))
                if sk in seen_skeletons:
                    novelty_exhausted = _auto_record_skeleton(auto, sk, False)
                    fixed_tier_exhausted = _fixed_tier_novelty_exhausted(
                        fixed_tier_window, False
                    )
                    if (allow_structural_saturation
                            and (novelty_exhausted or fixed_tier_exhausted)):
                        structural_saturated = True
                        saturation_reason = "novelty_window_exhausted"
                        break
                    continue
                fixed_tier_exhausted = _fixed_tier_novelty_exhausted(
                    fixed_tier_window, True
                )
                bucket = topic_bucket(cand)
                if not _topic_bucket_allowed(
                        topic_counts, bucket, max_topic_fraction):
                    continue
                if auto is None:
                    seen_skeletons.add(sk)
                    novelty_exhausted = False
                else:
                    novelty_exhausted = _auto_record_skeleton(auto, sk, True)
                f.write(json.dumps(cand))
                f.write("\n")
                if topic_counts is not None:
                    topic_counts[bucket] += 1
                written += 1
                if (target_unique_skeletons > 0
                        and len(seen_skeletons) >= target_unique_skeletons):
                    target_stop = written < num_candidates
                    break
                if (allow_structural_saturation and novelty_exhausted
                        and written < num_candidates):
                    structural_saturated = True
                    saturation_reason = "novelty_window_exhausted"
                    break
                if (allow_structural_saturation and fixed_tier_exhausted
                        and written < num_candidates):
                    structural_saturated = True
                    saturation_reason = "novelty_window_exhausted"
                    break
            # Every shard is durable before its no-clobber publication. Partial
            # shards additionally receive an exact-file terminal marker below.
            f.flush()
            os.fsync(f.fileno())
        if before_publish is not None:
            before_publish()
        if dispatch_snapshot_supplied:
            expected_source_sha256 = (
                generation_request["generation_source_sha256"]
                if _valid_generation_request(generation_request)
                else captured_source_sha256
            )
            assert_generation_dispatch_snapshot(
                family_index,
                captured_family_registry,
                captured_fallback_policy,
                expected_source_sha256,
                "immediately before candidate publication",
            )
        publication_identity = _candidate_publication_identity(tmp)
        if publication_journal is not None:
            _append_generation_publication_intent(
                publication_journal, fname, tmp, publication_identity
            )
        try:
            publication_identity = _publish_candidate_no_clobber(
                tmp, fname, expected_identity=publication_identity
            )
            published = True
            if dispatch_snapshot_supplied:
                try:
                    assert_generation_dispatch_snapshot(
                        family_index,
                        captured_family_registry,
                        captured_fallback_policy,
                        expected_source_sha256,
                        "immediately after candidate publication",
                    )
                except GenerationDispatchDrift as drift:
                    publication_removed = False
                    try:
                        _remove_owned_candidate_publication(
                            fname, publication_identity
                        )
                        publication_removed = True
                        if publication_journal is not None:
                            _discard_generation_publication_intent(
                                publication_journal,
                                fname,
                                tmp,
                                publication_identity,
                            )
                    except (OSError, RuntimeError) as rollback_exc:
                        if (
                            publication_removed
                            or not _publication_inode_matches(
                                fname, publication_identity
                            )
                        ):
                            published = False
                        raise GenerationDispatchDrift(
                            f"{drift}; post-link dispatch rollback could not "
                            f"remove its owned publication: {rollback_exc}"
                        ) from rollback_exc
                    published = False
                    raise
        except BaseException:
            if (publication_journal is not None
                    and not _publication_inode_matches(
                        fname, publication_identity
                    )):
                _discard_generation_publication_intent(
                    publication_journal, fname, tmp, publication_identity
                )
            raise
    except BaseException:
        if tmp_fd is not None:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        try:
            if tmp is not None:
                os.remove(tmp)
        except OSError:
            pass
        if not published:
            seen_skeletons.clear()
            seen_skeletons.update(initial_seen_skeletons)
            if topic_counts is not None:
                topic_counts.clear()
                topic_counts.update(initial_topic_counts)
            if auto is not None:
                auto["complexity"] = starting_complexity
                auto["window"] = deque(
                    starting_novelty_window, maxlen=auto["window_size"]
                )
        raise
    if publication_out is not None:
        publication_out["path"] = fname
        publication_out["identity"] = publication_identity
    if target_stop:
        _remove_structural_saturation_marker(fname)
        _write_target_stop_marker(
            fname,
            written,
            target_unique_skeletons,
            generation_request=generation_request,
            structural_state_sha256=_structural_state_sha256(seen_skeletons),
            unique_skeletons=len(seen_skeletons),
        )
    elif structural_saturated:
        _remove_target_stop_marker(fname)
        _write_structural_saturation_marker(
            fname,
            line_count=written,
            requested_line_count=num_candidates,
            attempts=attempts,
            max_candidate_attempts=max_candidate_attempts,
            unique_skeletons=len(seen_skeletons),
            complexity=(auto["complexity"] if auto is not None else max(0, complexity)),
            reason=saturation_reason,
            generation_request=generation_request,
            structural_state_sha256=_structural_state_sha256(seen_skeletons),
            starting_complexity=starting_complexity,
            starting_novelty_window=starting_novelty_window,
        )
    else:
        _remove_target_stop_marker(fname)
        _remove_structural_saturation_marker(fname)

    return fname


def replay_structural_saturation(
        path, payload, current_seen_skeletons, *, family_registry=None,
        fallback_policy=None):
    """Deterministically reproduce a terminal shard and its stop telemetry."""
    request = payload["generation_request"]
    if (not _valid_generation_request(request)
            or request["family_index"] is None
            or request["max_topic_fraction"] != 0.0):
        raise RuntimeError(
            "structural-saturation deterministic replay requires a bound "
            "single-family request"
        )
    family_registry, fallback_policy, _ = (
        _resolve_generation_dispatch_snapshot(
            request,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
            boundary="structural-saturation replay",
        )
    )
    persisted_rows = [row for _, row in _iter_valid_candidate_rows(path)]
    shard_skeletons = {code_skeleton(row["code"]) for row in persisted_rows}
    if len(shard_skeletons) != len(persisted_rows):
        raise RuntimeError(
            "structural-saturation shard contains duplicate normalized skeletons"
        )
    seen = set(current_seen_skeletons)
    if not shard_skeletons.issubset(seen):
        raise RuntimeError(
            "structural-saturation replay state omits a persisted shard skeleton"
        )
    seen.difference_update(shard_skeletons)

    auto = None
    fixed_window = None
    if request["auto_complexity"]:
        auto = {
            "complexity": payload["starting_complexity"],
            "configured_starting_complexity": request["starting_complexity"],
            "max_complexity": request["max_complexity"],
            "window_size": request["complexity_window"],
            "threshold": request["complexity_threshold"],
            "seen": seen,
            "window": deque(
                payload["starting_novelty_window"],
                maxlen=request["complexity_window"],
            ),
            "silent": True,
        }
    else:
        fixed_window = deque(maxlen=request["complexity_window"])

    attempts = 0
    emitted = []
    reason = None
    base = payload["file_index"] * request["effective_attempt_stride"]
    while len(emitted) < request["per_file"]:
        if (request["target_unique_skeletons"] > 0
                and len(seen) >= request["target_unique_skeletons"]):
            reason = "target_unique_skeletons"
            break
        if attempts >= payload["max_candidate_attempts"]:
            reason = "max_candidate_attempts"
            break
        candidate_index = base + attempts
        attempts += 1
        complexity = (
            auto["complexity"] if auto is not None
            else request["starting_complexity"]
        )
        candidate = _build_candidate_with_dispatch(
            candidate_index,
            request["family_index"],
            complexity,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
        )
        skeleton = code_skeleton(candidate.get("code", ""))
        if skeleton in seen:
            novelty_exhausted = _auto_record_skeleton(
                auto, skeleton, False
            )
            fixed_exhausted = _fixed_tier_novelty_exhausted(
                fixed_window, False
            )
            if novelty_exhausted or fixed_exhausted:
                reason = "novelty_window_exhausted"
                break
            continue
        fixed_exhausted = _fixed_tier_novelty_exhausted(
            fixed_window, True
        )
        if auto is None:
            seen.add(skeleton)
            novelty_exhausted = False
        else:
            novelty_exhausted = _auto_record_skeleton(
                auto, skeleton, True
            )
        emitted.append(candidate)
        if (request["target_unique_skeletons"] > 0
                and len(seen) >= request["target_unique_skeletons"]):
            reason = "target_unique_skeletons"
            break
        if novelty_exhausted or fixed_exhausted:
            reason = "novelty_window_exhausted"
            break

    final_complexity = (
        auto["complexity"] if auto is not None
        else request["starting_complexity"]
    )
    mismatches = []
    if emitted != persisted_rows:
        mismatches.append("persisted rows")
    if attempts != payload["attempts"]:
        mismatches.append("attempt count")
    if reason != payload["reason"]:
        mismatches.append("stop reason")
    if final_complexity != payload["complexity"]:
        mismatches.append("final complexity")
    if len(seen) != payload["unique_skeletons"]:
        mismatches.append("unique-skeleton count")
    if _structural_state_sha256(seen) != payload["structural_state_sha256"]:
        mismatches.append("structural state")
    if mismatches:
        raise RuntimeError(
            "structural-saturation deterministic replay mismatch: "
            + ", ".join(mismatches)
        )
    return True


def clean_incomplete_files(
        output_dir, per_file, generation_request=None,
        committed_last_file_index=None, *, family_registry=None,
        fallback_policy=None):
    """Validate retained rows once and return their skeleton/topic state.

    When durable generation state is available, recovery has already removed
    the sole shard that may be ahead of that state.  A short unmarked shard at
    or below the committed index is therefore corruption (for example, a
    deleted terminal marker or valid-line truncation), not disposable crash
    debris.  Preserve it and fail closed so the evidence remains inspectable.
    """
    if (isinstance(per_file, bool) or not isinstance(per_file, int)
            or per_file <= 0):
        raise ValueError("per_file must be a positive integer")
    if (committed_last_file_index is not None
            and (isinstance(committed_last_file_index, bool)
                 or not isinstance(committed_last_file_index, int)
                 or committed_last_file_index < 0)):
        raise ValueError("committed_last_file_index must be a non-negative integer")
    if generation_request is not None:
        family_registry, fallback_policy, _ = (
            _resolve_generation_dispatch_snapshot(
                generation_request,
                family_registry=family_registry,
                fallback_policy=fallback_policy,
                boundary="candidate recovery provenance replay",
            )
        )
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    # 1. stray temp files from an interrupted candidate or terminal-marker write
    publication_journal = _read_generation_publication_journal(output_dir)
    journal_temps = (
        {entry["temp_file"] for entry in publication_journal["entries"]}
        if publication_journal is not None else set()
    )
    removed_temp = False
    try:
        for fname in os.listdir(output_dir):
            fixed_temp = (
                fname.startswith("candidates_")
                and fname.endswith((
                        ".jsonl.tmp",
                        ".jsonl" + TARGET_STOP_MARKER_SUFFIX + ".tmp",
                        ".jsonl" + STRUCTURAL_SATURATION_MARKER_SUFFIX + ".tmp",
                    ))
            )
            hidden_candidate_temp = (
                re.fullmatch(
                    r"\.candidates_\d+\.jsonl\.[^.]+\.tmp", fname
                ) is not None
                and fname not in journal_temps
            )
            if fixed_temp or hidden_candidate_temp:
                try:
                    os.remove(os.path.join(output_dir, fname))
                    removed_temp = True
                except FileNotFoundError:
                    continue
    finally:
        if removed_temp:
            _fsync_directory(output_dir)
    # 2. validate topology and every JSON row. Mutation can affect an older
    #    shard after publication, so "only inspect the last file" is unsafe.
    indexed = _candidate_indexed_paths(output_dir)
    if not indexed:
        orphan_markers = [
            name for name in os.listdir(output_dir)
            if name.endswith((TARGET_STOP_MARKER_SUFFIX,
                              STRUCTURAL_SATURATION_MARKER_SUFFIX))
        ]
        if orphan_markers:
            raise RuntimeError(
                f"orphan terminal marker(s) without candidate shard: {orphan_markers}"
            )
        return set(), Counter(), _EMPTY_CANDIDATE_CHAIN_SHA256
    indices = [index for index, _ in indexed]
    if (indices[0] != 1
            or indices != list(range(indices[0], indices[-1] + 1))):
        raise RuntimeError(
            "candidate shard topology must start at index 1 and remain "
            f"contiguous: {indices}"
        )
    candidate_paths = {path for _, path in indexed}
    for name in os.listdir(output_dir):
        if name.endswith(TARGET_STOP_MARKER_SUFFIX):
            candidate = os.path.join(
                output_dir, name[:-len(TARGET_STOP_MARKER_SUFFIX)]
            )
        elif name.endswith(STRUCTURAL_SATURATION_MARKER_SUFFIX):
            candidate = os.path.join(
                output_dir, name[:-len(STRUCTURAL_SATURATION_MARKER_SUFFIX)]
            )
        else:
            continue
        if candidate not in candidate_paths:
            raise RuntimeError(f"orphan terminal marker: {os.path.join(output_dir, name)}")

    last_index = indices[-1]
    output_skeletons = set()
    output_topics = Counter()
    candidate_chain_sha256 = _EMPTY_CANDIDATE_CHAIN_SHA256
    track_candidate_chain = bool(
        generation_request is not None
    )
    for index, path in indexed:
        saturation_marker = _structural_saturation_marker(path)
        target_marker = _target_stop_marker(path)
        if os.path.exists(saturation_marker) and os.path.exists(target_marker):
            raise RuntimeError(
                f"candidate shard has conflicting terminal markers: {path}"
            )
        try:
            file_skeletons = set()
            file_topics = Counter()
            file_digest = hashlib.sha256() if track_candidate_chain else None
            valid_rows = 0
            previous_local_index = (
                index * generation_request["effective_attempt_stride"] - 1
                if generation_request is not None else -1
            )
            for line_number, row in _iter_valid_candidate_rows(path):
                valid_rows += 1
                if generation_request is not None:
                    previous_local_index = _validate_candidate_provenance_row(
                        row, path, line_number, index, previous_local_index,
                        generation_request,
                        family_registry=family_registry,
                        fallback_policy=fallback_policy,
                    )
                file_skeletons.add(code_skeleton(row["code"]))
                file_topics[topic_bucket(row)] += 1
                if file_digest is not None:
                    encoded = canonical_candidate_bytes(row)
                    file_digest.update(len(encoded).to_bytes(8, "big"))
                    file_digest.update(encoded)
        except RuntimeError as exc:
            if os.path.exists(saturation_marker):
                raise RuntimeError(
                    "structural-saturation marker is malformed or does not bind "
                    f"the exact candidate shard: {saturation_marker}"
                ) from exc
            if (os.path.exists(target_marker)
                    and "provenance replay mismatch" in str(exc)):
                raise RuntimeError(
                    "target-stop marker does not bind the exact deterministic "
                    f"candidate shard: {target_marker}"
                ) from exc
            # For target markers, malformed JSON reports its exact line; a valid
            # post-publication JSON mutation is caught by the exact file digest.
            raise
        n = valid_rows
        saturation = None
        if os.path.exists(saturation_marker):
            saturation = _read_structural_saturation_marker(path, n)
            if saturation is None:
                raise RuntimeError(
                    "structural-saturation marker is malformed or does not bind "
                    f"the exact candidate shard: {saturation_marker}"
                )
        target = None
        if os.path.exists(target_marker):
            target = _read_target_stop_marker(path, n)
            if target is None:
                raise RuntimeError(
                    "target-stop marker is malformed or does not bind the exact "
                    f"candidate shard: {target_marker}"
                )
        complete = (
            n == per_file
            or (n < per_file and target is not None)
            or (n < per_file and saturation is not None)
        )
        if complete:
            output_skeletons.update(file_skeletons)
            output_topics.update(file_topics)
            if file_digest is not None:
                candidate_chain_sha256 = _extend_candidate_chain(
                    candidate_chain_sha256, file_digest.hexdigest()
                )
            continue
        if index != last_index:
            raise RuntimeError(
                f"candidate shard {path} is short ({n}/{per_file}) but is not trailing"
            )
        if (committed_last_file_index is not None
                and index <= committed_last_file_index):
            raise RuntimeError(
                f"candidate shard {path} is committed by durable generation "
                f"state but is short ({n}/{per_file}) without a valid terminal "
                "marker; refusing to delete committed data"
            )
        try:
            os.remove(path)
            _remove_target_stop_marker(path)
            _remove_structural_saturation_marker(path)
            print(f"resume: removed incomplete {path}; it will be regenerated")
        except OSError as exc:
            raise RuntimeError(f"failed to remove incomplete candidate shard: {path}") from exc
    return output_skeletons, output_topics, candidate_chain_sha256


def _candidate_indexed_paths(output_dir):
    """Return canonical candidate shard paths in numeric order without scanning."""
    indexed = []
    for fname in os.listdir(output_dir):
        if not (fname.startswith("candidates_") and fname.endswith(".jsonl")):
            continue
        digits = fname[len("candidates_"):-len(".jsonl")]
        if not digits.isascii() or not digits.isdigit():
            raise RuntimeError(f"malformed candidate shard filename: {fname}")
        file_index = int(digits)
        if file_index < 1 or digits != f"{file_index:04d}":
            raise RuntimeError(f"noncanonical candidate shard filename: {fname}")
        indexed.append((file_index, os.path.join(output_dir, fname)))
    indexed.sort()
    return indexed


def _candidate_indexed_line_counts(output_dir):
    """Return ``(index, line_count)`` pairs in canonical index order."""
    return [
        (index, _candidate_file_line_count(path))
        for index, path in _candidate_indexed_paths(output_dir)
    ]


def _candidate_line_counts(output_dir):
    """Line counts of each ``candidates_*.jsonl`` in the dir, ordered by file index."""
    return [count for _, count in _candidate_indexed_line_counts(output_dir)]


def _candidate_file_line_count(path):
    count = 0
    try:
        with open(path, encoding="utf-8") as fh:
            for _ in fh:
                count += 1
    except OSError:
        return 0
    return count


def _infer_per_file(indexed_counts):
    """Infer a markerless directory's established ``per_file`` from file line counts.

    Every *complete* file has exactly ``per_file`` lines; only the trailing file may be
    partial (fewer lines). So the established value is ``max(counts)`` and the layout is
    consistent iff at most one file is short. Returns ``(inferred, ok)``; ``ok`` is False
    when more than one file is short (cannot be trusted) -- callers fail closed.
    """
    if not indexed_counts:
        return None, True
    indices = [index for index, _ in indexed_counts]
    counts = [count for _, count in indexed_counts]
    if (indices[0] != 1
            or len(indices) != len(set(indices))
            or indices != list(range(indices[0], indices[-1] + 1))):
        return None, False
    established = max(counts)
    short = [(index, count) for index, count in indexed_counts
             if count < established]
    return established, (
        len(short) <= 1
        and (not short or short[0][0] == indices[-1])
    )


def _effective_attempt_stride(per_file, max_candidate_attempts=0):
    """Return the global-index stride owned by each output file."""
    if max_candidate_attempts <= 0:
        max_candidate_attempts = max(per_file * 100, per_file + 100)
    return max(per_file, max_candidate_attempts)


def build_generation_request(
        *, family_index, per_file, max_candidate_attempts,
        allow_structural_saturation, auto_complexity, starting_complexity,
        max_complexity, complexity_window, complexity_threshold,
        target_unique_skeletons, max_topic_fraction=0.0,
        external_dupe_roots=(), external_skeletons=(), family_registry=None,
        fallback_policy=None):
    """Canonicalize every generation-shaping input bound by a terminal marker."""
    if family_registry is None and fallback_policy is None:
        families, fallback = capture_generation_dispatch()
    else:
        families = (
            tuple(FAMILIES)
            if family_registry is None else tuple(family_registry)
        )
        fallback = (
            capture_testpoint_fallback_policy()
            if fallback_policy is None
            else _normalize_testpoint_fallback_policy(fallback_policy)
        )
    if family_index is not None and (
            isinstance(family_index, bool) or not isinstance(family_index, int)
            or not 0 <= family_index < len(families)):
        raise ValueError("generation request requires a valid family_index")
    family = families[family_index] if family_index is not None else None
    configured_attempts = max(0, int(max_candidate_attempts))
    try:
        normalized_complexity_threshold = float(complexity_threshold)
        normalized_max_topic_fraction = float(max_topic_fraction)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            "generation request fractions must be finite values in [0, 1]"
        ) from exc
    if not (
            math.isfinite(normalized_complexity_threshold)
            and 0.0 <= normalized_complexity_threshold <= 1.0
            and math.isfinite(normalized_max_topic_fraction)
            and 0.0 <= normalized_max_topic_fraction <= 1.0):
        raise ValueError(
            "generation request fractions must be finite values in [0, 1]"
        )
    normalized_roots = sorted({
        os.path.realpath(os.path.abspath(os.fspath(root)))
        for root in external_dupe_roots
    })
    request = {
        "schema": GENERATION_REQUEST_SCHEMA,
        "family_index": family_index,
        "family_module": (
            str(getattr(family, "__module__", "<unknown>"))
            if family is not None else "<mixed-registry>"
        ),
        "family_name": (
            str(getattr(family, "__name__", repr(family)))
            if family is not None else "<all-families>"
        ),
        "generation_source_sha256": generation_source_sha256(
            family_index,
            family_registry=families,
            fallback_policy=fallback,
        ),
        "per_file": int(per_file),
        "configured_max_candidate_attempts": configured_attempts,
        "effective_attempt_stride": _effective_attempt_stride(
            int(per_file), configured_attempts
        ),
        "allow_structural_saturation": bool(allow_structural_saturation),
        "auto_complexity": bool(auto_complexity),
        "starting_complexity": max(0, int(starting_complexity)),
        "max_complexity": max(0, int(max_complexity)),
        "complexity_window": max(1, int(complexity_window)),
        "complexity_threshold": normalized_complexity_threshold,
        "target_unique_skeletons": max(0, int(target_unique_skeletons)),
        "max_topic_fraction": normalized_max_topic_fraction,
        "external_dupe_roots": normalized_roots,
        "external_skeletons_sha256": _structural_state_sha256(
            external_skeletons
        ),
    }
    if not _valid_generation_request(request):
        raise ValueError("generation request contains invalid or non-finite values")
    return request


def _generation_manifest_path(output_dir):
    return os.path.join(output_dir, GENERATION_MANIFEST_NAME)


def ensure_generation_manifest(output_dir, generation_request):
    """Create or validate the immutable, source-bound run contract."""
    if not _valid_generation_request(generation_request):
        raise ValueError("cannot persist an invalid generation request")
    os.makedirs(output_dir, exist_ok=True)
    path = _generation_manifest_path(output_dir)
    contract = _generation_contract(generation_request)
    payload = {
        "schema_version": 1,
        "kind": "strict_c_generation_run",
        "generation_contract": contract,
        "generation_contract_sha256": _canonical_json_sha256(contract),
    }
    payload["manifest_sha256"] = _canonical_json_sha256(payload)
    has_files = any(
        name.startswith("candidates_") and name.endswith(".jsonl")
        for name in os.listdir(output_dir)
    )
    if not os.path.exists(path):
        if has_files:
            raise RuntimeError(
                f"{output_dir} contains candidate shards but has no exact "
                f"{GENERATION_MANIFEST_NAME}; refusing to infer family/config/source"
            )
        _atomic_write_json(path, payload)
        return payload
    try:
        with open(path, encoding="utf-8") as fh:
            stored = json.load(fh)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(f"generation request manifest is unreadable: {path}") from exc
    if stored != payload:
        marker_prefix = (
            "target-stop marker "
            if any(name.endswith(TARGET_STOP_MARKER_SUFFIX)
                   for name in os.listdir(output_dir))
            else "generation request "
        )
        raise RuntimeError(
            f"{marker_prefix}does not bind the active family/config/source/"
            f"duplicate-root contract: {path}"
        )
    return stored


def _generation_state_path(output_dir):
    return os.path.join(output_dir, GENERATION_STATE_NAME)


def _valid_generation_state_payload(payload):
    expected = {
        "schema_version", "kind", "generation_contract_sha256",
        "last_file_index", "last_file_sha256", "complexity", "window",
        "unique_skeletons", "structural_state_sha256",
        "candidate_chain_sha256", "state_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        return False
    unsigned = dict(payload)
    state_sha256 = unsigned.pop("state_sha256", None)
    integer_fields = (
        "last_file_index", "complexity", "unique_skeletons",
    )
    return (
        payload.get("schema_version") == 1
        and payload.get("kind") == "strict_c_generation_state"
        and all(
            isinstance(payload.get(field), int)
            and not isinstance(payload.get(field), bool)
            and payload[field] >= 0
            for field in integer_fields
        )
        and isinstance(payload.get("window"), list)
        and all(item in (0, 1) and not isinstance(item, bool)
                for item in payload["window"])
        and isinstance(payload.get("last_file_sha256"), str)
        and (payload["last_file_index"] > 0
             or payload["last_file_sha256"] == "")
        and isinstance(payload.get("generation_contract_sha256"), str)
        and re.fullmatch(
            r"[0-9a-f]{64}", payload["generation_contract_sha256"]
        ) is not None
        and isinstance(payload.get("structural_state_sha256"), str)
        and re.fullmatch(
            r"[0-9a-f]{64}", payload["structural_state_sha256"]
        ) is not None
        and isinstance(payload.get("candidate_chain_sha256"), str)
        and re.fullmatch(
            r"[0-9a-f]{64}", payload["candidate_chain_sha256"]
        ) is not None
        and isinstance(state_sha256, str)
        and state_sha256 == _canonical_json_sha256(unsigned)
    )


def read_generation_state(output_dir, generation_request):
    path = _generation_state_path(output_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(f"generation state is unreadable: {path}") from exc
    expected_contract_sha = _canonical_json_sha256(
        _generation_contract(generation_request)
    )
    if (not _valid_generation_state_payload(payload)
            or payload["generation_contract_sha256"] != expected_contract_sha):
        raise RuntimeError(
            f"generation state does not bind the active generation request: {path}"
        )
    return payload


def write_generation_state(
        output_dir, generation_request, auto, seen_skeletons, last_file_index,
        candidate_chain_sha256):
    last_file_sha256 = ""
    if last_file_index > 0:
        last_path = os.path.join(
            output_dir, f"candidates_{last_file_index:04d}.jsonl"
        )
        last_file_sha256 = _file_sha256(last_path)
    payload = {
        "schema_version": 1,
        "kind": "strict_c_generation_state",
        "generation_contract_sha256": _canonical_json_sha256(
            _generation_contract(generation_request)
        ),
        "last_file_index": int(last_file_index),
        "last_file_sha256": last_file_sha256,
        "complexity": int(
            auto["complexity"]
            if auto is not None else generation_request["starting_complexity"]
        ),
        "window": list(auto["window"]) if auto is not None else [],
        "unique_skeletons": len(seen_skeletons),
        "structural_state_sha256": _structural_state_sha256(seen_skeletons),
        "candidate_chain_sha256": candidate_chain_sha256,
    }
    payload["state_sha256"] = _canonical_json_sha256(payload)
    _atomic_write_json(_generation_state_path(output_dir), payload)
    return payload


def _generation_publication_journal_path(output_dir):
    return os.path.join(output_dir, GENERATION_PUBLICATION_JOURNAL_NAME)


def _text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _generation_publication_journal_context(
        output_dir, generation_state, initial_state_text):
    return {
        "output_dir": output_dir,
        "generation_contract_sha256": generation_state[
            "generation_contract_sha256"
        ],
        "initial_state_sha256": _text_sha256(initial_state_text),
        "initial_last_file_index": generation_state["last_file_index"],
    }


def _valid_generation_publication_entry(entry):
    expected = {
        "candidate_file", "file_index", "temp_file",
        "device", "inode", "size", "mtime_ns", "ctime_ns", "sha256",
    }
    candidate_match = (
        re.fullmatch(r"candidates_(\d+)\.jsonl", entry.get("candidate_file", ""))
        if isinstance(entry, dict) else None
    )
    return (
        isinstance(entry, dict)
        and set(entry) == expected
        and candidate_match is not None
        and isinstance(entry["file_index"], int)
        and not isinstance(entry["file_index"], bool)
        and entry["file_index"] == int(candidate_match.group(1))
        and isinstance(entry["temp_file"], str)
        and os.path.basename(entry["temp_file"]) == entry["temp_file"]
        and entry["temp_file"].startswith(
            f".{entry['candidate_file']}."
        )
        and entry["temp_file"].endswith(".tmp")
        and all(
            isinstance(entry[field], int)
            and not isinstance(entry[field], bool)
            and entry[field] >= 0
            for field in ("device", "inode", "size", "mtime_ns", "ctime_ns")
        )
        and isinstance(entry["sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is not None
    )


def _valid_generation_publication_journal(payload):
    expected = {
        "schema_version", "kind", "generation_contract_sha256",
        "initial_state_sha256", "initial_last_file_index", "entries",
        "journal_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        return False
    unsigned = dict(payload)
    journal_sha256 = unsigned.pop("journal_sha256", None)
    entries = payload["entries"]
    if not (
            payload["schema_version"] == 1
            and payload["kind"] == "strict_c_generation_publications"
            and isinstance(payload["generation_contract_sha256"], str)
            and re.fullmatch(
                r"[0-9a-f]{64}", payload["generation_contract_sha256"]
            ) is not None
            and isinstance(payload["initial_state_sha256"], str)
            and re.fullmatch(
                r"[0-9a-f]{64}", payload["initial_state_sha256"]
            ) is not None
            and isinstance(payload["initial_last_file_index"], int)
            and not isinstance(payload["initial_last_file_index"], bool)
            and payload["initial_last_file_index"] >= 0
            and isinstance(entries, list)
            and entries
            and all(_valid_generation_publication_entry(item) for item in entries)
            and isinstance(journal_sha256, str)
            and journal_sha256 == _canonical_json_sha256(unsigned)):
        return False
    indices = [entry["file_index"] for entry in entries]
    return indices == list(range(
        payload["initial_last_file_index"] + 1,
        payload["initial_last_file_index"] + 1 + len(indices),
    ))


def _read_generation_publication_journal(output_dir):
    path = _generation_publication_journal_path(output_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(
            f"generation publication journal is unreadable: {path}"
        ) from exc
    if not _valid_generation_publication_journal(payload):
        raise RuntimeError(
            f"generation publication journal is malformed: {path}"
        )
    return payload


def _write_generation_publication_journal(context, entries):
    payload = {
        "schema_version": 1,
        "kind": "strict_c_generation_publications",
        "generation_contract_sha256": context[
            "generation_contract_sha256"
        ],
        "initial_state_sha256": context["initial_state_sha256"],
        "initial_last_file_index": context["initial_last_file_index"],
        "entries": entries,
    }
    payload["journal_sha256"] = _canonical_json_sha256(payload)
    if not _valid_generation_publication_journal(payload):
        raise ValueError("invalid generation publication journal")
    _atomic_write_json(
        _generation_publication_journal_path(context["output_dir"]), payload
    )
    return payload


def _append_generation_publication_intent(
        context, candidate_path, temp_path, identity):
    output_dir = context["output_dir"]
    journal = _read_generation_publication_journal(output_dir)
    entries = [] if journal is None else list(journal["entries"])
    if journal is not None and any(
            journal[field] != context[field]
            for field in (
                "generation_contract_sha256", "initial_state_sha256",
                "initial_last_file_index",
            )):
        raise RuntimeError(
            "generation publication journal belongs to a different run"
        )
    candidate_file = os.path.basename(candidate_path)
    match = re.fullmatch(r"candidates_(\d+)\.jsonl", candidate_file)
    if match is None:
        raise ValueError("publication intent requires a canonical candidate file")
    if os.path.dirname(os.path.abspath(candidate_path)) != os.path.abspath(output_dir):
        raise ValueError("publication intent candidate escaped its output directory")
    if os.path.dirname(os.path.abspath(temp_path)) != os.path.abspath(output_dir):
        raise ValueError("publication intent temp escaped its output directory")
    entry = {
        "candidate_file": candidate_file,
        "file_index": int(match.group(1)),
        "temp_file": os.path.basename(temp_path),
        "device": identity["device"],
        "inode": identity["inode"],
        "size": identity["size"],
        "mtime_ns": identity["mtime_ns"],
        "ctime_ns": identity["ctime_ns"],
        "sha256": identity["sha256"],
    }
    if entries and entries[-1]["file_index"] >= entry["file_index"]:
        raise RuntimeError(
            "generation publication journal candidate order is not monotonic"
        )
    entries.append(entry)
    return _write_generation_publication_journal(context, entries)


def _discard_generation_publication_intent(
        context, candidate_path, temp_path, identity):
    output_dir = context["output_dir"]
    journal = _read_generation_publication_journal(output_dir)
    if journal is None:
        return
    if any(
            journal[field] != context[field]
            for field in (
                "generation_contract_sha256", "initial_state_sha256",
                "initial_last_file_index",
            )):
        raise RuntimeError(
            "refusing to discard another generation run's publication journal"
        )
    candidate_file = os.path.basename(candidate_path)
    candidate_match = re.fullmatch(
        r"candidates_(\d+)\.jsonl", candidate_file
    )
    if candidate_match is None:
        raise ValueError("discard intent requires a canonical candidate file")
    expected_entry = {
        "candidate_file": candidate_file,
        "file_index": int(candidate_match.group(1)),
        "temp_file": os.path.basename(temp_path),
        "device": identity["device"],
        "inode": identity["inode"],
        "size": identity["size"],
        "mtime_ns": identity["mtime_ns"],
        "ctime_ns": identity["ctime_ns"],
        "sha256": identity["sha256"],
    }
    matching = [
        entry for entry in journal["entries"]
        if entry["candidate_file"] == candidate_file
    ]
    if matching and matching != [expected_entry]:
        raise RuntimeError(
            "refusing to discard a publication intent with different temp or "
            "inode/content ownership"
        )
    entries = [
        entry for entry in journal["entries"]
        if entry["candidate_file"] != candidate_file
    ]
    if len(entries) == len(journal["entries"]):
        return
    if not entries:
        _remove_generation_publication_journal(
            output_dir, expected_context=context
        )
        return
    context = {
        "output_dir": output_dir,
        "generation_contract_sha256": journal["generation_contract_sha256"],
        "initial_state_sha256": journal["initial_state_sha256"],
        "initial_last_file_index": journal["initial_last_file_index"],
    }
    _write_generation_publication_journal(context, entries)


def _remove_generation_publication_journal(
        output_dir, expected_context=None):
    if expected_context is not None:
        journal = _read_generation_publication_journal(output_dir)
        if journal is None:
            return
        if any(
                journal[field] != expected_context[field]
                for field in (
                    "generation_contract_sha256", "initial_state_sha256",
                    "initial_last_file_index",
                )):
            raise RuntimeError(
                "refusing to remove another generation run's publication journal"
            )
    try:
        os.remove(_generation_publication_journal_path(output_dir))
    except FileNotFoundError:
        return
    _fsync_directory(output_dir)


def recover_generation_transaction(output_dir, state):
    """Recover only journal-owned publications; never delete an unknown shard."""
    indexed = _candidate_indexed_paths(output_dir)
    indices = [index for index, _ in indexed]
    last_committed = state["last_file_index"] if state is not None else 0
    journal = _read_generation_publication_journal(output_dir)
    if state is None and (indices or journal is not None):
        raise RuntimeError(
            "candidate publication exists without durable generation state"
        )
    if last_committed and (
            not indices or max(indices) < last_committed):
        raise RuntimeError("generation state references a missing candidate shard")
    ahead_indices = [index for index in indices if index > last_committed]
    if journal is None:
        if ahead_indices:
            raise RuntimeError(
                "candidate shard is ahead of durable generation state but has "
                "no valid publication ownership journal; refusing to delete "
                "preexisting or competing data"
            )
        return

    if (journal["generation_contract_sha256"]
            != state["generation_contract_sha256"]):
        raise RuntimeError(
            "generation publication journal does not bind durable state"
        )
    if last_committed < journal["initial_last_file_index"]:
        raise RuntimeError(
            "generation state predates its publication journal"
        )
    with open(_generation_state_path(output_dir), encoding="utf-8") as fh:
        current_state_text = fh.read()
    if (last_committed == journal["initial_last_file_index"]
            and _text_sha256(current_state_text)
                != journal["initial_state_sha256"]):
        raise RuntimeError(
            "generation state at the journal rollback boundary changed bytes"
        )

    entries = {entry["file_index"]: entry for entry in journal["entries"]}
    unowned_ahead = [index for index in ahead_indices if index not in entries]
    if unowned_ahead:
        raise RuntimeError(
            "candidate shard topology is ahead of durable generation state "
            "without matching journal ownership; refusing to delete: "
            f"{unowned_ahead}"
        )
    uncommitted_entries = [
        entry for entry in journal["entries"]
        if entry["file_index"] > last_committed
    ]
    if (last_committed > journal["initial_last_file_index"]
            and len(uncommitted_entries) > 1):
        raise RuntimeError(
            "publication journal has multiple uncommitted shards without a "
            "restored initial state"
        )

    # Prove every path before deleting anything. A replaced inode or modified
    # owned inode is preserved as evidence rather than mistaken for crash debris.
    for entry in journal["entries"]:
        identity = {
            "device": entry["device"],
            "inode": entry["inode"],
            "size": entry["size"],
            "mtime_ns": entry["mtime_ns"],
            "ctime_ns": entry["ctime_ns"],
            "sha256": entry["sha256"],
        }
        candidate_path = os.path.join(output_dir, entry["candidate_file"])
        temp_path = os.path.join(output_dir, entry["temp_file"])
        candidate_exists = os.path.lexists(candidate_path)
        temp_exists = os.path.lexists(temp_path)
        if entry["file_index"] <= last_committed and not candidate_exists:
            raise RuntimeError(
                "committed journal-owned candidate shard disappeared: "
                f"{candidate_path}"
            )
        for path, exists in (
                (candidate_path, candidate_exists), (temp_path, temp_exists)):
            if exists and not _publication_identity_matches(path, identity):
                raise RuntimeError(
                    "journal-owned publication path changed identity; refusing "
                    f"to delete or clear ownership evidence: {path}"
                )

    removed = []
    for entry in reversed(uncommitted_entries):
        candidate_path = os.path.join(output_dir, entry["candidate_file"])
        temp_path = os.path.join(output_dir, entry["temp_file"])
        if os.path.lexists(candidate_path):
            for marker_path in (
                    _target_stop_marker(candidate_path),
                    _structural_saturation_marker(candidate_path)):
                try:
                    os.remove(marker_path)
                except FileNotFoundError:
                    pass
            _fsync_directory(output_dir)
            os.remove(candidate_path)
            _fsync_directory(output_dir)
            removed.append(candidate_path)
        if os.path.lexists(temp_path):
            os.remove(temp_path)
            _fsync_directory(output_dir)

    # A crash may leave a temp hard-link for an already committed shard. Its
    # candidate path is durable state; only the journal-owned hidden link goes.
    for entry in journal["entries"]:
        if entry["file_index"] > last_committed:
            continue
        temp_path = os.path.join(output_dir, entry["temp_file"])
        if os.path.lexists(temp_path):
            os.remove(temp_path)
            _fsync_directory(output_dir)
    _remove_generation_publication_journal(output_dir)
    for path in reversed(removed):
        print(
            f"resume: rolled back journal-owned uncommitted candidate shard "
            f"{path}; it will be regenerated"
        )


def enforce_per_file_consistency(output_dir, per_file, max_candidate_attempts=0):
    """Guard against duplicate-global-index resume bugs.

    Legacy/global candidate index layout was tied to ``per_file``, so resuming a
    directory whose existing files used a *different* ``per_file`` silently
    re-emits indices already used (duplicate fingerprints). A ``.per_file``
    marker records the value. Current generation also consumes skipped candidate
    IDs while searching for unique skeletons, so each file owns an
    ``attempt_stride`` of ``max(per_file, max_candidate_attempts_effective)``;
    ``.attempt_stride`` records that value. This function:
      * refuses a resume whose marker disagrees with the requested ``per_file``;
      * refuses a resume whose attempt-stride marker disagrees with the requested
        effective stride;
      * for a NON-EMPTY directory with no (or an unreadable) marker, does **not** blindly
        bless the requested value -- it infers the established ``per_file`` from the
        existing complete files and refuses unless it matches (fails closed);
      * refuses a NON-EMPTY directory with no ``.attempt_stride`` marker, because
        skipped attempts make the original stride impossible to prove from line
        counts alone;
      * only writes/refreshes markers once consistency is proven (or the dir is fresh).
    """
    if (isinstance(per_file, bool) or not isinstance(per_file, int)
            or per_file <= 0):
        raise ValueError("per_file must be a positive integer")
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    marker = os.path.join(output_dir, ".per_file")
    stride_marker = os.path.join(output_dir, ".attempt_stride")
    attempt_stride = _effective_attempt_stride(per_file, max_candidate_attempts)
    has_files = any(
        f.startswith("candidates_") and f.endswith(".jsonl")
        for f in os.listdir(output_dir)
    )

    if os.path.exists(marker):
        stored = None
        try:
            with open(marker) as fh:
                stored = int(fh.read().strip())
        except (ValueError, OSError):
            stored = None
        if stored is None:
            if has_files:
                sys.exit(
                    f"ERROR: {output_dir} has an unreadable .per_file marker but contains "
                    f"candidate files; refusing to resume blindly. Verify the directory "
                    f"and rewrite the marker, or clear it for a fresh run."
                )
            # empty dir + junk marker: safe to overwrite below.
        elif stored != per_file and has_files:
            sys.exit(
                f"ERROR: {output_dir} was generated with --per-file {stored}, but this "
                f"run uses {per_file}. Resuming would duplicate global candidate indices "
                f"(index = file*stride+i, where stride depends on --per-file and "
                f"--max-candidate-attempts). Re-run with --per-file {stored}, or "
                f"clear the directory for a fresh run."
            )
    elif has_files:
        # Markerless but non-empty (legacy dir): prove the existing files match the
        # requested per_file before writing a marker -- never fail open.
        indexed_counts = _candidate_indexed_line_counts(output_dir)
        established, ok = _infer_per_file(indexed_counts)
        counts = [count for _, count in indexed_counts]
        if not ok:
            sys.exit(
                f"ERROR: {output_dir} contains candidate files with inconsistent line "
                f"counts ({sorted(set(counts))}) and no .per_file marker; cannot infer the "
                f"original --per-file. Pass the original value or clear the directory."
            )
        if established is not None and established != per_file:
            sys.exit(
                f"ERROR: {output_dir} has candidate files but no .per_file marker; the "
                f"existing files indicate --per-file {established}, not {per_file}. "
                f"Resuming would duplicate global candidate indices. Re-run with "
                f"--per-file {established}, or clear the directory for a fresh run."
            )

    if os.path.exists(stride_marker):
        stored_stride = None
        try:
            with open(stride_marker) as fh:
                stored_stride = int(fh.read().strip())
        except (ValueError, OSError):
            stored_stride = None
        if stored_stride is None:
            if has_files:
                sys.exit(
                    f"ERROR: {output_dir} has an unreadable .attempt_stride marker "
                    f"but contains candidate files; refusing to resume blindly. "
                    f"Verify the directory and rewrite the marker, or clear it for "
                    f"a fresh run."
                )
        elif stored_stride != attempt_stride and has_files:
            sys.exit(
                f"ERROR: {output_dir} was generated with attempt stride "
                f"{stored_stride}, but this run would use {attempt_stride} "
                f"(--per-file {per_file}, --max-candidate-attempts "
                f"{max_candidate_attempts}). Resuming would skip or duplicate "
                f"global candidate IDs. Re-run with the original "
                f"--max-candidate-attempts value, or clear the directory for a "
                f"fresh run."
            )
    elif has_files:
        sys.exit(
            f"ERROR: {output_dir} has candidate files but no .attempt_stride "
            f"marker. Existing rows may have consumed skipped candidate attempts, "
            f"so the original global-index stride cannot be proven from line "
            f"counts. Verify the original --max-candidate-attempts value and "
            f"write {stride_marker}, or clear the directory for a fresh run."
        )

    indexed_paths = _candidate_indexed_paths(output_dir)
    if indexed_paths:
        indices = [index for index, _ in indexed_paths]
        if (indices[0] != 1
                or len(indices) != len(set(indices))
                or indices != list(range(indices[0], indices[-1] + 1))):
            raise RuntimeError(
                f"ERROR: {output_dir} candidate shards must start at index 1; "
                f"non-contiguous or duplicate indexes are invalid: {indices}"
            )

    # Record markers durably before any candidate shard may be published.
    if not os.path.isfile(marker) or open(marker, encoding="utf-8").read() != str(per_file):
        _atomic_write_text(marker, str(per_file))
    if (not os.path.isfile(stride_marker)
            or open(stride_marker, encoding="utf-8").read() != str(attempt_stride)):
        _atomic_write_text(stride_marker, str(attempt_stride))


def main(argv=None, _generation_lock_held=False):
    if argv is not None and not isinstance(argv, (list, tuple)):
        argv = list(argv)
    parser = argparse.ArgumentParser(
        description="Generate unverified strict-C quadruplet candidates as JSON."
    )
    parser.add_argument(
        "--out", default="output", help="Output directory (default: output)"
    )
    parser.add_argument(
        "--per-file",
        type=_positive_int,
        default=1000,
        help="Candidates per file (default: 1000)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Max files to generate; 0=unlimited (default: 0)",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Sleep between files in seconds (default: 0.2)",
    )
    parser.add_argument(
        "--max-mib",
        type=float,
        default=0.0,
        help="Stop once output directory reaches this many MiB; 0=unlimited (TEMP cap).",
    )
    parser.add_argument(
        "--family-index",
        type=int,
        default=-1,
        help="Single-topic mode: generate ONLY from FAMILIES[N] (per-topic 10GB runs). "
             "-1 (default) = round-robin across all families.",
    )
    parser.add_argument(
        "--auto-complexity",
        action="store_true",
        help="Escalate per-candidate complexity as the new-skeleton rate drops "
             "(for phase-2 tiered families). Combats per-topic structural redundancy.",
    )
    parser.add_argument(
        "--complexity", type=int, default=0,
        help="Starting complexity level passed to tiered families (default: 0).",
    )
    parser.add_argument(
        "--max-complexity", type=int, default=3,
        help="Max complexity the auto-knob escalates to (default: 3).",
    )
    parser.add_argument(
        "--complexity-window", type=int, default=2000,
        help="Sliding proposal window for auto-complexity and opt-in fixed-tier "
             "structural-saturation detection.",
    )
    parser.add_argument(
        "--complexity-threshold", type=float, default=0.02,
        help="Escalate when the window's new-skeleton fraction drops below this.",
    )
    parser.add_argument(
        "--max-candidate-attempts", type=int, default=0,
        help="Maximum candidate attempts per output file before failing closed "
             "when normalized code skeletons are exhausted. 0 = per-file*100 "
             "with a small floor.",
    )
    parser.add_argument(
        "--allow-structural-saturation",
        action="store_true",
        help="Single-family sweeps only: when bounded novelty attempts are "
             "exhausted, atomically finalize a terminal partial shard with "
             "structural-saturation telemetry and exit successfully. Ordinary "
             "fixed-row generation keeps the default hard failure.",
    )
    parser.add_argument(
        "--max-topic-fraction", type=float, default=0.37,
        help="In mixed-family mode, reject candidates from a topic bucket once "
             "that topic would exceed this fraction of accepted rows. 0 disables "
             "the cap. Default: 0.37.",
    )
    parser.add_argument(
        "--target-unique-skeletons",
        "--target-skeletons",
        dest="target_unique_skeletons",
        type=int,
        default=0,
        help="Stop once this many normalized code skeletons exist; 0=unlimited.",
    )
    parser.add_argument(
        "--dupe-root",
        action="append",
        default=[],
        help="Additional file or directory of existing strict-C candidates whose "
             "normalized code skeletons must be treated as already used. May be "
             "passed more than once.",
    )
    args = parser.parse_args(argv)

    for option, value in (("--max-files", args.max_files),
                          ("--max-candidate-attempts", args.max_candidate_attempts)):
        if value < 0:
            parser.error(f"{option} must be a non-negative integer")
    for option, value in (("--sleep", args.sleep), ("--max-mib", args.max_mib)):
        if not math.isfinite(value) or value < 0:
            parser.error(f"{option} must be finite and non-negative")

    output_dir = args.out
    per_file = args.per_file
    max_files = args.max_files
    sleep_interval = args.sleep
    max_mib = args.max_mib
    target_unique_skeletons = max(0, args.target_unique_skeletons)
    family_index = None if args.family_index < 0 else args.family_index
    if args.family_index < -1:
        parser.error("--family-index must be -1 or a registered non-negative index")
    if family_index is not None and family_index >= len(FAMILIES):
        sys.exit(
            f"ERROR: --family-index {family_index} is out of range; only "
            f"{len(FAMILIES)} families are registered (valid 0..{len(FAMILIES) - 1})."
        )
    if args.allow_structural_saturation and family_index is None:
        sys.exit(
            "ERROR: --allow-structural-saturation requires --family-index; "
            "mixed-family fixed-row generation must keep its hard completion bar."
        )
    if not math.isfinite(args.complexity_threshold) or not (
            0.0 <= args.complexity_threshold <= 1.0):
        parser.error("--complexity-threshold must be a finite fraction in [0, 1]")
    if not math.isfinite(args.max_topic_fraction) or not (
            0.0 <= args.max_topic_fraction <= 1.0):
        parser.error("--max-topic-fraction must be a finite fraction in [0, 1]")

    # Parse and reject invalid CLI values before taking ownership, then rerun
    # the mutation path entirely under one process-lifetime output-root lock.
    # Read-only root validation happens first, so an invalid dupe root still
    # cannot create the requested output directory as a side effect.
    if not _generation_lock_held:
        locked_argv = list(argv) if argv is not None else None
        # Explicit roots are trust inputs. Reject missing/overlapping roots
        # read-only before creating the output directory that owns the lock;
        # the locked invocation validates and snapshots them again.
        validate_explicit_dupe_roots(output_dir, list(args.dupe_root))
        with generation_output_lock(output_dir):
            return main(locked_argv, _generation_lock_held=True)

    auto = None
    if args.auto_complexity:
        auto = {
            "complexity": max(0, args.complexity),
            "configured_starting_complexity": max(0, args.complexity),
            "max_complexity": max(0, args.max_complexity),
            "window_size": max(1, args.complexity_window),
            "threshold": args.complexity_threshold,
            "seen": set(),
        }
        auto["window"] = deque(maxlen=auto["window_size"])
        print(f"auto-complexity ON: start={auto['complexity']} max={auto['max_complexity']} "
              f"window={auto['window_size']} threshold={auto['threshold']}")

    # Explicit duplicate inputs are trust boundaries. Validate them before
    # creating or refreshing anything in the output root.
    external_dupe_roots = validate_explicit_dupe_roots(
        output_dir, list(args.dupe_root)
    )
    external_skeletons, external_dupe_snapshot = capture_external_dupe_snapshot(
        external_dupe_roots, require_roots=True
    )
    max_topic_fraction = max(0.0, args.max_topic_fraction)
    if family_index is not None:
        max_topic_fraction = 0.0
    active_family_registry, active_fallback_policy = (
        capture_generation_dispatch()
    )
    active_generation_request = build_generation_request(
        family_index=family_index,
        per_file=per_file,
        max_candidate_attempts=args.max_candidate_attempts,
        allow_structural_saturation=args.allow_structural_saturation,
        auto_complexity=args.auto_complexity,
        starting_complexity=args.complexity,
        max_complexity=args.max_complexity,
        complexity_window=args.complexity_window,
        complexity_threshold=args.complexity_threshold,
        target_unique_skeletons=target_unique_skeletons,
        max_topic_fraction=max_topic_fraction,
        external_dupe_roots=external_dupe_roots,
        external_skeletons=external_skeletons,
        family_registry=active_family_registry,
        fallback_policy=active_fallback_policy,
    )

    def assert_active_generation_dispatch(boundary):
        return assert_generation_dispatch_snapshot(
            family_index,
            active_family_registry,
            active_fallback_policy,
            active_generation_request["generation_source_sha256"],
            boundary,
        )

    assert_active_generation_dispatch("after generation request capture")
    legacy_state_path = os.path.join(
        output_dir, LEGACY_AUTO_COMPLEXITY_STATE_NAME
    )
    if os.path.exists(legacy_state_path):
        raise RuntimeError(
            "obsolete auto-complexity state cannot be silently migrated; "
            f"regenerate the output root: {legacy_state_path}"
        )
    ensure_generation_manifest(output_dir, active_generation_request)

    # Refuse incompatible index arithmetic before cleaning. Marker writes are
    # atomic and fail loud, so no shard can publish without durable layout state.
    enforce_per_file_consistency(
        output_dir, per_file, args.max_candidate_attempts)
    generation_state = read_generation_state(
        output_dir, active_generation_request
    )
    recover_generation_transaction(output_dir, generation_state)

    # Recovery has removed the only shard allowed ahead of durable state. Parse
    # every retained row before any state-derived early exit, and preserve any
    # committed short shard as corruption evidence instead of deleting it.
    output_skeletons, topic_counts, candidate_chain_sha256 = clean_incomplete_files(
        output_dir,
        per_file,
        active_generation_request,
        committed_last_file_index=(
            generation_state["last_file_index"]
            if generation_state is not None else 0
        ),
        family_registry=active_family_registry,
        fallback_policy=active_fallback_policy,
    )
    seen_skeletons = set(external_skeletons)
    seen_skeletons.update(output_skeletons)
    if generation_state is None:
        if output_skeletons:
            raise RuntimeError(
                "candidate output exists without durable generation state"
            )
        if auto is not None:
            auto["seen"] = seen_skeletons
        write_generation_state(
            output_dir, active_generation_request, auto, seen_skeletons, 0,
            candidate_chain_sha256,
        )
        generation_state = read_generation_state(
            output_dir, active_generation_request
        )
    state_last_file_valid = (
        generation_state["last_file_index"] == 0
        and generation_state["last_file_sha256"] == ""
    )
    if generation_state["last_file_index"] > 0:
        state_last_path = os.path.join(
            output_dir,
            f"candidates_{generation_state['last_file_index']:04d}.jsonl",
        )
        state_last_file_valid = (
            os.path.isfile(state_last_path)
            and _file_sha256(state_last_path)
                == generation_state["last_file_sha256"]
        )
    common_state_valid = (
        generation_state["unique_skeletons"] == len(seen_skeletons)
        and generation_state["structural_state_sha256"]
            == _structural_state_sha256(seen_skeletons)
        and generation_state["candidate_chain_sha256"]
            == candidate_chain_sha256
        and state_last_file_valid
    )
    if auto is not None:
        scheduler_state_valid = (
            active_generation_request["starting_complexity"]
                <= generation_state["complexity"]
                <= max(
                    active_generation_request["starting_complexity"],
                    active_generation_request["max_complexity"],
                )
            and len(generation_state["window"]) <= auto["window_size"]
        )
    else:
        scheduler_state_valid = (
            generation_state["complexity"]
                == active_generation_request["starting_complexity"]
            and generation_state["window"] == []
        )
    if not (common_state_valid and scheduler_state_valid):
        raise RuntimeError(
            "generation state does not bind the recovered candidate state"
        )

    # Deterministic proposal replay reconstructs the exact scheduler result,
    # rather than trusting a merely self-hashed in-range state. Authenticate it
    # before installing that state into the live writer.
    validate_target_stop_markers(
        output_dir,
        active_generation_request,
        external_skeletons,
        expected_generation_state=generation_state,
        family_registry=active_family_registry,
        fallback_policy=active_fallback_policy,
    )
    assert_active_generation_dispatch("after recovered generation replay")
    if auto is not None:
        auto["complexity"] = generation_state["complexity"]
        auto["window"] = deque(
            generation_state["window"], maxlen=auto["window_size"]
        )
        auto["seen"] = seen_skeletons
    if family_index is not None:
        prior_saturation = latest_structural_saturation(
            output_dir,
            expected_generation_request=active_generation_request,
            expected_structural_state_sha256=_structural_state_sha256(
                seen_skeletons
            ),
            expected_unique_skeletons=len(seen_skeletons),
        )
    else:
        prior_saturation = latest_structural_saturation(
            output_dir,
            expected_generation_request=active_generation_request,
            expected_structural_state_sha256=_structural_state_sha256(
                seen_skeletons
            ),
            expected_unique_skeletons=len(seen_skeletons),
        )
        if prior_saturation is not None:
            raise RuntimeError(
                "existing structural saturation belongs to a single-family "
                "request; mixed-family generation cannot resume it"
            )
    if prior_saturation is not None:
        saturated_path, saturation = prior_saturation
        replay_structural_saturation(
            saturated_path,
            saturation,
            seen_skeletons,
            family_registry=active_family_registry,
            fallback_policy=active_fallback_policy,
        )
        assert_active_generation_dispatch(
            "before existing structural saturation return"
        )
        assert_external_dupe_snapshot(
            external_dupe_snapshot, "before existing saturation return"
        )
        print(
            "stopped: existing structural saturation result is terminal "
            f"({saturated_path}; wrote {saturation['line_count']}/"
            f"{saturation['requested_line_count']} after "
            f"{saturation['attempts']} attempts; "
            f"reason={saturation['reason']}). Remove its "
            f"{STRUCTURAL_SATURATION_MARKER_SUFFIX} marker only when you "
            "intentionally want to regenerate that terminal shard."
        )
        return 0
    # Target completion is checked only after a structural terminal marker has
    # passed exact-file, request, and structural-state validation. A corrupt or
    # stale marker must never hide behind an already-met target.
    if (target_unique_skeletons > 0
            and len(seen_skeletons) >= target_unique_skeletons):
        assert_active_generation_dispatch("before existing target return")
        assert_external_dupe_snapshot(
            external_dupe_snapshot, "before existing target return"
        )
        print(
            f"stopped: target unique skeletons reached "
            f"({len(seen_skeletons)}/{target_unique_skeletons})"
        )
        return 0
    if family_index is None and max_topic_fraction > 0:
        print(f"topic diversity cap ON: max_topic_fraction={max_topic_fraction:.3f} "
              f"({sum(topic_counts.values())} accepted rows loaded)")

    # Determine starting index
    start_index = get_next_index(output_dir)
    if start_index > 1:
        print(f"resume: continuing from index {start_index} "
              f"({start_index - 1} complete file(s) already in {output_dir})")

    file_count = 0
    index = start_index
    state_path = _generation_state_path(output_dir)
    with open(state_path, encoding="utf-8") as fh:
        initial_state_text = fh.read()
    publication_journal = _generation_publication_journal_context(
        output_dir, generation_state, initial_state_text
    )
    run_publications = []

    def validate_run_snapshot(boundary):
        """Validate run inputs, rolling this invocation back on drift."""
        try:
            assert_external_dupe_snapshot(external_dupe_snapshot, boundary)
            assert_active_generation_dispatch(boundary)
        except (ExternalDupeRootDrift, GenerationDispatchDrift) as drift:
            try:
                _rollback_generation_publications(
                    output_dir, initial_state_text, run_publications,
                    publication_journal,
                )
            except (OSError, RuntimeError) as rollback_exc:
                raise RuntimeError(
                    f"{drift}; rollback could not remove every owned shard: "
                    f"{rollback_exc}"
                ) from rollback_exc
            raise
    # Track directory size incrementally: one walk up front, then O(1) per file,
    # instead of re-walking the tree several times every iteration (O(N^2) over a
    # long run). Single-writer per dir, so the running total stays accurate.
    current_mib = output_size_mib(output_dir)

    try:
        while True:
            if (target_unique_skeletons > 0
                    and len(seen_skeletons) >= target_unique_skeletons):
                print(
                    f"stopped: target unique skeletons reached "
                    f"({len(seen_skeletons)}/{target_unique_skeletons})"
                )
                break
            if max_mib > 0 and current_mib >= max_mib:
                print(f"stopped: {output_dir} reached {current_mib:.1f} MiB "
                      f"(limit {max_mib:.1f} MiB)")
                break
            if max_mib > 0:
                would_exceed, _, next_mib = next_file_exceeds_max_mib(
                    output_dir, index, per_file, family_index, max_mib,
                    current_mib, complexity=max(0, args.complexity),
                    max_candidate_attempts=args.max_candidate_attempts,
                    family_registry=active_family_registry,
                    fallback_policy=active_fallback_policy)
                # Never stop before a single file exists: a max-mib smaller than one
                # file would otherwise yield an empty run. Always emit at least one
                # file, then respect the cap.
                have_output = file_count > 0 or start_index > 1
                if would_exceed and have_output:
                    print(
                        f"stopped: next file estimated at {next_mib:.1f} MiB "
                        f"would put {output_dir} at "
                        f"{current_mib + next_mib:.1f} MiB "
                        f"(limit {max_mib:.1f} MiB)"
                    )
                    break
                if would_exceed and not have_output:
                    print(
                        f"warning: --max-mib {max_mib:.1f} is smaller than one file "
                        f"(~{next_mib:.1f} MiB); writing one file anyway so the run "
                        f"is not empty."
                    )

            # Bind expensive generation and atomic publication to the same
            # duplicate-root and generation-dispatch snapshots.
            validate_run_snapshot("before candidate generation")
            publication = {}
            try:
                fname = write_candidates_file(
                    output_dir, index, per_file, family_index, auto,
                    max_candidate_attempts=args.max_candidate_attempts,
                    seen_skeletons=seen_skeletons,
                    topic_counts=topic_counts,
                    max_topic_fraction=max_topic_fraction,
                    target_unique_skeletons=target_unique_skeletons,
                    complexity=max(0, args.complexity),
                    allow_structural_saturation=args.allow_structural_saturation,
                    structural_saturation_window=max(1, args.complexity_window),
                    generation_request=active_generation_request,
                    before_publish=lambda: assert_external_dupe_snapshot(
                        external_dupe_snapshot,
                        "immediately before candidate publication",
                    ),
                    publication_out=publication,
                    publication_journal=publication_journal,
                    family_registry=active_family_registry,
                    fallback_policy=active_fallback_policy,
                )
            except (ExternalDupeRootDrift, GenerationDispatchDrift):
                # A pre-publication guard owns no new shard, but earlier shards
                # from this invocation must not survive a mixed-input run.
                _rollback_generation_publications(
                    output_dir, initial_state_text, run_publications,
                    publication_journal,
                )
                raise
            run_publications.append(
                (publication["path"], publication["identity"])
            )
            validate_run_snapshot("after candidate publication")
            file_count += 1
            wrote = _candidate_file_line_count(fname)
            print(f"wrote {fname} ({wrote} candidates)")
            try:
                current_mib += os.path.getsize(fname) / (1024 * 1024)
            except OSError:
                current_mib = output_size_mib(output_dir)  # fallback: re-walk

            shard_rows = (
                row for _, row in _iter_valid_candidate_rows(fname)
            )
            candidate_chain_sha256 = _extend_candidate_chain(
                candidate_chain_sha256,
                _candidate_shard_semantic_sha256(shard_rows),
            )
            generation_state = write_generation_state(
                output_dir,
                active_generation_request,
                auto,
                seen_skeletons,
                index,
                candidate_chain_sha256,
            )
            validate_run_snapshot("after generation state commit")

            target_marker = _target_stop_marker(fname)
            target_stop = _read_target_stop_marker(
                fname,
                wrote,
                expected_generation_request=active_generation_request,
                expected_structural_state_sha256=_structural_state_sha256(
                    seen_skeletons
                ),
                expected_unique_skeletons=len(seen_skeletons),
            )
            if os.path.exists(target_marker) and target_stop is None:
                raise RuntimeError(
                    "new target-stop marker failed exact request/state validation: "
                    f"{target_marker}"
                )

            saturation_marker = _structural_saturation_marker(fname)
            saturation = _read_structural_saturation_marker(
                fname,
                wrote,
                expected_generation_request=active_generation_request,
                expected_structural_state_sha256=_structural_state_sha256(
                    seen_skeletons
                ),
                expected_unique_skeletons=len(seen_skeletons),
            )
            if os.path.exists(saturation_marker) and saturation is None:
                raise RuntimeError(
                    "new structural-saturation marker failed exact request/state "
                    f"validation: {saturation_marker}"
                )
            if saturation is not None:
                replay_structural_saturation(
                    fname,
                    saturation,
                    seen_skeletons,
                    family_registry=active_family_registry,
                    fallback_policy=active_fallback_policy,
                )
                print(
                    "stopped: structural saturation is terminal "
                    f"({fname}; wrote {saturation['line_count']}/"
                    f"{saturation['requested_line_count']} after "
                    f"{saturation['attempts']} attempts; "
                    f"reason={saturation['reason']}; "
                    f"unique_skeletons={saturation['unique_skeletons']}; "
                    f"telemetry={_structural_saturation_marker(fname)})"
                )
                break

            if max_mib > 0 and current_mib >= max_mib:
                print(f"stopped: {output_dir} reached {current_mib:.1f} MiB "
                      f"(limit {max_mib:.1f} MiB)")
                break

            # Check if we've hit the limit
            if max_files > 0 and file_count >= max_files:
                break

            # Sleep before next iteration
            time.sleep(sleep_interval)
            index += 1

    except KeyboardInterrupt:
        # Interrupt may land after a shard link but before its state commit.
        # Re-read durable state and let the ownership journal distinguish
        # committed shards from the one uncommitted publication; never clear
        # the only ownership proof blindly.
        durable_state = read_generation_state(
            output_dir, active_generation_request
        )
        recover_generation_transaction(output_dir, durable_state)
        validate_run_snapshot("before interrupted successful return")
        print(f"\nstopped after {file_count} files")
        sys.exit(0)
    validate_run_snapshot("before successful return")
    _remove_generation_publication_journal(
        output_dir, expected_context=publication_journal
    )
    return 0


if __name__ == "__main__":
    main()

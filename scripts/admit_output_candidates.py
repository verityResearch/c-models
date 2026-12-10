#!/usr/bin/env python3
"""Admit raw JSONL candidates from output/ into a verified worker dataset.

This is intentionally a separate worker path. It never mutates the main dataset
directly; it starts empty or from a seed verified JSON array, appends only
candidates that pass the real strict-C admission gate, and writes an isolated
dataset that can be merged with scripts/merge_verified_samples.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import glob
import hashlib
import json
import locale
import multiprocessing
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    NoReturn,
    Optional,
    Tuple,
)

# Make the strict-C pipeline root importable when run from the repo root: Python puts
# scripts/ on sys.path (this file's dir), but ``src.verification`` lives under
# strict_c_pipeline/. Without this, repo-root invocation fails at import before argparse
# can even show --help (audit 2026-06-15 integration regression, Finding 3).
_STRICT_C_ROOT = Path(__file__).resolve().parents[1] / "strict_c_pipeline"
if str(_STRICT_C_ROOT) not in sys.path:
    sys.path.insert(0, str(_STRICT_C_ROOT))

from src.verification.engine import (
    DEFAULT_CONTAINER_IMAGE,
    VerificationEngine,
    admit_c_quad,
)
from src.verification.spec_markers import carry_spec_markers

# Phase 1c axis-A admission-routing helpers (gen-PR iter-1; see
# docs/roadmap/tracks/gen_pr_iter_1_20260628/spec.md §2.2 + joint sign-off
# threads 59335d43 / 48298416). admit_merge handles the merged-testbench
# construction per c-strict's binding -Werror-clean caveat; bucket_counters
# is sp's augmentation for empirical bucket-frequency telemetry.
from admit_merge import merge_tests_into_testbench
from bucket_counters import emit_summary_to, record_admit_outcome

# Phase 1b axis-C admission-stamping helper (iter-3 axis C). Per I-5
# (c-strict T22:54Z): difficulty is DERIVED from sample's verified properties
# at admission (SSOT), NOT a free producer-supplied field. stamp_sample is
# the only path to a difficulty-stamped sample in the verified dataset.
from compute_difficulty import stamp_sample_with_difficulty


FINGERPRINT_FIELDS = ("instruction", "code", "testbench")
COMPOSITE_ADMISSION_MANIFEST_SCHEMA = "strict-c-composite-admission-manifest-v1"
COMPOSITE_ADMISSION_RUN_SCHEMA = "strict-c-composite-admission-run-v4"
COMPOSITE_ADMISSION_CHECKPOINT_SCHEMA = (
    "strict-c-composite-admission-checkpoint-v1"
)
COMPOSITE_SAMPLE_BINDING_SCHEMA = "strict-c-composite-sample-binding-v1"
COMPOSITE_MANIFEST_FIELDS = frozenset(
    {
        "schema",
        "run_contract",
        "checkpoint",
        "samples_sha256",
        "envelope_sha256",
    }
)
COMPOSITE_CHECKPOINT_FIELDS = frozenset(
    {
        "schema",
        "sequence",
        "status",
        "next_source_ordinal",
        "processed_prefix_sha256",
        "final_count",
        "counters",
        "checkpoint_sha256",
    }
)
COMPOSITE_SAMPLE_FIELDS = frozenset(
    {
        "quadruplet",
        "verified",
        "verification",
        "attempts",
        "admission_source",
        "difficulty",
    }
)
COMPOSITE_SAMPLE_BINDING_FIELDS = frozenset(
    {
        "schema",
        "run_contract_sha256",
        "source_ordinal",
        "source_row_sha256",
        "source_sample_key",
        "post_merge_sample_key",
        "origin",
    }
)
COMPOSITE_FORBIDDEN_CANDIDATE_FIELDS = frozenset(
    {
        "verification",
        "spec_evidence",
        "spec_judge_verdict",
        "thought_verdict",
        "difficulty",
        "admission_source",
        "attempts",
        "negatives",
    }
)
EMPTY_SOURCE_PREFIX_SHA256 = hashlib.sha256(b"").hexdigest()
MAX_COMPOSITE_CHECKPOINTS_PER_INVOCATION = 64
COMPOSITE_VERDICT_ENV_KEYS = (
    "DOCKER_API_VERSION",
    "DOCKER_CERT_PATH",
    "DOCKER_CONFIG",
    "DOCKER_CONTEXT",
    "DOCKER_DEFAULT_PLATFORM",
    "DOCKER_HOST",
    "DOCKER_TLS_VERIFY",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "PATH",
    "STRICT_C_EXEC_CPUS",
    "STRICT_C_EXEC_MEMORY",
    "STRICT_C_F6_EXTERNAL_TRACER",
    "STRICT_C_F6_FIFO",
    "STRICT_C_GCC_MAJOR",
    "STRICT_C_SANDBOX",
    "STRICT_C_SANDBOX_IMAGE",
    "STRICT_C_SPEC_EVIDENCE_LOG_DIR",
    "STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED",
    "STRICT_C_SPEC_JUDGE_URL",
    "STRICT_C_TEACHER_URL",
    "STRICT_C_TEST_EVOLUTION",
    "STRICT_C_TEST_EVOLUTION_ROUNDS",
    "STRICT_C_THOUGHT_JUDGE_URL",
    "STRICT_C_THOUGHT_TRACE",
    "TEMP",
    "TMP",
    "TMPDIR",
    "XDG_CONFIG_HOME",
)
COMPOSITE_FORBIDDEN_ROLLOUT_ENV_KEYS = (
    "STRICT_C_F6_EXTERNAL_TRACER",
    "STRICT_C_TEST_EVOLUTION",
    "STRICT_C_THOUGHT_TRACE",
)
COMPOSITE_SCHEDULER_SCHEMA = "strict-c-ordered-admission-scheduler-v1"
COMPOSITE_SERIAL_SCHEDULER_POLICY = "serial-inline-ordinal-commit-v1"
COMPOSITE_PARALLEL_SCHEDULER_POLICY = (
    "bounded-spawn-process-pool-ordinal-commit-v1"
)
COMPOSITE_WORKER_CONFIG_SCHEMA = "strict-c-composite-worker-config-v1"
COMPOSITE_WORKER_TASK_SCHEMA = "strict-c-composite-worker-task-v1"
COMPOSITE_WORKER_RESULT_SCHEMA = "strict-c-composite-worker-result-v1"
MAX_COMPOSITE_WORKERS = 16
COMPOSITE_TERMINATION_GRACE_SECONDS = 25

_COMPOSITE_WORKER_STATE: Optional[Dict[str, Any]] = None


class VerifierWorkerTermination(BaseException):
    """Internal signal used to unwind sandbox cleanup before worker exit."""


def _interrupt_verifier_worker(_signum: int, _frame: Any) -> None:
    """Unwind verifier cleanup before a parent-requested hard pool stop."""
    raise VerifierWorkerTermination("verifier worker termination requested")


def sample_key_from_quad(quad: Dict[str, Any]) -> str:
    # Per codex T01:30Z via lead T01:30Z relay: pre-fix `str(quad.get(field, ""))`
    # stringified malformed non-string fields (dict/list) into Python repr text
    # ("{'body': 'int...'}") into the fingerprint → same non-string class as the
    # converter findings (agent a08cc54), now on the dedup key. Fail-loud at
    # boundary so malformed sample fields surface as the malformed admission
    # they are, not as deduplication-key collisions.
    parts = []
    for field in FINGERPRINT_FIELDS:
        v = quad.get(field, "")
        if not isinstance(v, str):
            raise ValueError(
                f"sample_key_from_quad: field {field!r} must be str (per codex "
                f"T01:30Z via lead relay), got {type(v).__name__}={v!r}. "
                f"Producer/consumer non-string contract extends to dedup key.")
        parts.append(v.strip())
    joined = "\x1f".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def item_quad(item: Dict[str, Any]) -> Dict[str, Any]:
    # Per sp T09:50Z 58th-pass Pass E C1 CRITICAL (Tier 1b): pre-fix returned
    # empty dict `{}` silently when quad isn't a dict. Two malformed items both
    # hashed to `sample_key_from_quad({})` → DEDUPLICATION FAILS SILENTLY +
    # duplicates admitted. Fail-loud at boundary instead.
    quad = item.get("quadruplet", item)
    if not isinstance(quad, dict):
        raise ValueError(
            f"item_quad: quadruplet must be dict, got {type(quad).__name__}. "
            f"Pre-fix returned silent empty-dict → fingerprint collision (sp 58th "
            f"Pass E C1 CRITICAL Tier 1b). Surface the malformed item explicitly.")
    return quad


# Phase 1d axis-C schema-version per I-8 (c-strict T22:54Z) — MIGRATED to the
# shared SSOT (lead's df1f00d) per codex F2 escalation. The local
# load_dataset + write_dataset_atomic + EXPECTED_SCHEMA_VERSION definitions
# this file used to carry are now retired; thin wrappers re-export the SSOT
# names with the same call-shape so main()'s call-sites are unchanged.
#
# Why centralized: my Phase 1d shipped without auditing downstream consumers
# (merge_verified_samples + the strict_c/english generators still wrote bare
# arrays + merge's reader rejected v2 dicts → worker→merge broken on v2
# admission output). Lead's shared SSOT (scripts/verified_dataset_io.py)
# is the single read/write path so the schema contract can't drift across
# tools. Adopting the SSOT here ALSO picks up its stricter bool-version
# rejection (the SSOT rejects bool as schema_version; my old loader accepted
# it as int via `isinstance(v, int)` — bool is an int subclass; codex flagged
# the divergence; SSOT resolves stricter).
from verified_dataset_io import (
    EXPECTED_SCHEMA_VERSION,
    load_verified_dataset,
    open_disjoint_append_log,
    verified_dataset_path_key,
    verified_dataset_paths_alias,
    verified_dataset_transaction_lock,
    write_verified_dataset_atomic,
)


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    """Thin wrapper around the SSOT load_verified_dataset for back-compat with
    callers that pass a Path object + preserve the existing "missing file →
    empty corpus" convention (existing call-site behavior unchanged)."""
    if not path.exists():
        return []
    return load_verified_dataset(str(path))


def write_dataset_atomic(path: Path, data: List[Dict[str, Any]]) -> None:
    """Thin wrapper around the SSOT write_verified_dataset_atomic for
    back-compat with Path-typed call-sites in this file's main()."""
    write_verified_dataset_atomic(str(path), data)


def expand_sources(patterns: Iterable[str]) -> List[Path]:
    paths = []
    for pattern in patterns:
        matches = [Path(path) for path in glob.glob(pattern)]
        if not matches and Path(pattern).is_file():
            matches = [Path(pattern)]
        paths.extend(matches)
    unique = sorted({path.resolve() for path in paths})
    if not unique:
        raise ValueError("no source JSONL files matched")
    return unique


def apply_excludes(paths: List[Path], patterns: Iterable[str]) -> List[Path]:
    excludes = list(patterns)
    if not excludes:
        return paths
    kept = []
    for path in paths:
        text = str(path)
        if any(fnmatch.fnmatch(text, pattern) for pattern in excludes):
            continue
        kept.append(path)
    if not kept:
        raise ValueError("all source JSONL files were excluded")
    return kept


def expand_optional_logs(patterns: Iterable[str]) -> List[Path]:
    paths = []
    for pattern in patterns:
        matches = [Path(path) for path in glob.glob(pattern)]
        if not matches and Path(pattern).is_file():
            matches = [Path(pattern)]
        paths.extend(matches)
    return sorted({path.resolve() for path in paths})


def load_jsonl_row(path: Path, lineno: int) -> Optional[Dict[str, Any]]:
    if lineno < 1:
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            for current, line in enumerate(handle, 1):
                if current == lineno:
                    if not line.strip():
                        return None
                    row = json.loads(line)
                    return row if isinstance(row, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
    return None


def load_rejected_keys(patterns: Iterable[str]) -> set[str]:
    rejected_keys: set[str] = set()
    for log_path in expand_optional_logs(patterns):
        try:
            lines = log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("admitted"):
                continue
            cached_key = event.get("sample_key")
            if isinstance(cached_key, str) and cached_key:
                rejected_keys.add(cached_key)
                continue
            source_path = event.get("path")
            lineno = event.get("line")
            if not isinstance(source_path, str) or not isinstance(lineno, int):
                continue
            row = load_jsonl_row(Path(source_path), lineno)
            if row is not None:
                rejected_keys.add(sample_key_from_quad(clean_candidate(row)))
    return rejected_keys


def iter_round_robin_jsonl(paths: List[Path]) -> Iterator[Tuple[Path, int, Dict[str, Any]]]:
    handles = []
    try:
        for path in paths:
            handles.append([path, path.open("r", encoding="utf-8"), 0, False])
        remaining = len(handles)
        while remaining:
            for state in handles:
                path, handle, lineno, done = state
                if done:
                    continue
                line = handle.readline()
                if not line:
                    state[3] = True
                    remaining -= 1
                    continue
                state[2] = lineno + 1
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield path, state[2], row
    finally:
        for _, handle, _, _ in handles:
            handle.close()


def clean_candidate(row: Dict[str, Any]) -> Dict[str, Any]:
    quad = dict(row)
    quad.pop("candidate", None)
    quad.pop("verified", None)
    return quad


def failure_kind(admission: Dict[str, Any]) -> Optional[str]:
    # Per sp T09:50Z 58th-pass Pass E H1 (Tier 1b): pre-fix `verification.get(
    # "failure_kind")` was not type-checked; non-string values (int / dict /
    # list / bool) would silently propagate into telemetry buckets corrupting
    # bucket-counter histograms. Defensive type-check at producer boundary.
    if not isinstance(admission, dict):
        return None  # Defensive: malformed admission → no kind to report
    verification = admission.get("verification") or {}
    if not isinstance(verification, dict):
        return None
    kind = verification.get("failure_kind")
    if kind is None or isinstance(kind, str):
        return kind
    # Non-str failure_kind → telemetry-corruption gap; surface as diagnostic
    # rather than silently propagating. Convert to str repr for histogram safety.
    return f"<non-str failure_kind: {type(kind).__name__}>"


def _validate_admission_result(
    admission: Any,
    *,
    sample_key: str,
) -> Tuple[bool, Dict[str, Any]]:
    """Require one internally consistent verdict before publishing or logging it."""
    if not isinstance(admission, dict):
        raise ValueError(
            "admit_c_quad return must be an object; "
            f"got {type(admission).__name__}; sample_key={sample_key[:12]}"
        )

    admitted = admission.get("admitted")
    if not isinstance(admitted, bool):
        raise ValueError(
            "admit_c_quad return field 'admitted' must be boolean; "
            f"got {type(admitted).__name__}={admitted!r}; "
            f"sample_key={sample_key[:12]}"
        )

    verification = admission.get("verification")
    if not isinstance(verification, dict):
        raise ValueError(
            "admit_c_quad return field 'verification' must be an object; "
            f"got {type(verification).__name__}; sample_key={sample_key[:12]}"
        )
    success = verification.get("success")
    if not isinstance(success, bool):
        raise ValueError(
            "admit_c_quad verification.success must be boolean; "
            f"got {type(success).__name__}={success!r}; "
            f"sample_key={sample_key[:12]}"
        )
    if success is not admitted:
        raise ValueError(
            "admit_c_quad verdict is contradictory: admitted and "
            f"verification.success differ; sample_key={sample_key[:12]}"
        )
    errors = verification.get("errors")
    if not isinstance(errors, list) or any(
        not isinstance(error, str) for error in errors
    ):
        raise ValueError(
            "admit_c_quad verification.errors must be a list of strings; "
            f"sample_key={sample_key[:12]}"
        )
    kind = verification.get("failure_kind")
    if admitted:
        if kind is not None or errors:
            raise ValueError(
                "admit_c_quad admitted verdict must have failure_kind=None "
                f"and no errors; sample_key={sample_key[:12]}"
            )
    elif not isinstance(kind, str) or not kind.strip():
        raise ValueError(
            "admit_c_quad rejected verdict must have a nonempty failure_kind; "
            f"sample_key={sample_key[:12]}"
        )
    return admitted, verification


def _validate_existing_verified_samples(
    samples: Any,
    *,
    source_label: str,
) -> List[Dict[str, Any]]:
    """Reject any starting row that lacks a coherent successful verdict.

    Seed and resume data are already inside the trusted-output boundary.  They
    must therefore satisfy the same load-bearing verdict invariants as rows
    admitted in this process; a top-level ``verified`` marker alone is not
    oracle evidence.
    """
    if not isinstance(samples, list):
        raise ValueError(f"{source_label} samples must be a list")

    seen: set[str] = set()
    for index, sample in enumerate(samples):
        prefix = f"{source_label} sample[{index}]"
        if not isinstance(sample, dict):
            raise ValueError(
                f"{prefix} must be an object, got {type(sample).__name__}"
            )
        if sample.get("verified") is not True:
            raise ValueError(f"{prefix} must have verified=true")
        verification = sample.get("verification")
        if not isinstance(verification, dict):
            raise ValueError(f"{prefix} verification must be an object")
        if verification.get("success") is not True:
            raise ValueError(f"{prefix} must have verification.success=true")
        failure = verification.get("failure_kind")
        if failure is not None:
            raise ValueError(
                f"{prefix} successful verdict has failure_kind={failure!r}"
            )
        errors = verification.get("errors")
        if not isinstance(errors, list) or errors:
            raise ValueError(f"{prefix} successful verdict must have no errors")

        try:
            key = sample_key_from_quad(item_quad(sample))
        except ValueError as exc:
            raise ValueError(f"{prefix} is malformed: {exc}") from exc
        if key in seen:
            raise ValueError(f"{prefix} duplicates an earlier verified sample")
        seen.add(key)
    return samples


def _validate_transaction_paths(
    seed_path: Optional[Path],
    out_path: Path,
    sources: Iterable[Path],
    audit_log: Optional[str],
) -> None:
    """Reject aliases that could turn an append log/write into input damage."""
    source_paths = list(sources)
    if seed_path is not None and verified_dataset_paths_alias(
        out_path, seed_path
    ):
        raise ValueError(
            "--out aliases --seed; verified admission requires disjoint "
            "input and publication paths"
        )
    for source in source_paths:
        if verified_dataset_paths_alias(out_path, source):
            raise ValueError(f"--out aliases candidate source {source}")
        if seed_path is not None and verified_dataset_paths_alias(
            seed_path, source
        ):
            raise ValueError(f"--seed aliases candidate source {source}")
    if audit_log is None:
        return
    protected = [(out_path, "--out")]
    if seed_path is not None:
        protected.append((seed_path, "--seed"))
    protected.extend(
        (path, f"candidate source {path}") for path in source_paths
    )
    for path, label in protected:
        if verified_dataset_paths_alias(audit_log, path):
            raise ValueError(
                f"--audit-log aliases {label}; refusing to append JSONL "
                "into a verified dataset or candidate input"
            )


def _require_new_output_absent(out_path: Path, *, mode: str) -> None:
    """Fail closed when a new-output mode names an existing directory entry."""
    try:
        os.lstat(out_path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValueError(
            f"{mode} could not safely inspect --out {out_path}: {exc}"
        ) from exc
    raise ValueError(
        f"{mode} requires a new --out path; existing files, directories, "
        f"and symlinks are refused: {out_path}"
    )


def _canonical_future_path(path: Path | str) -> Path:
    """Resolve an existing parent without following a future final entry."""
    absolute = os.path.abspath(os.fspath(path))
    name = os.path.basename(os.path.normpath(absolute))
    if name in {"", ".", ".."}:
        raise ValueError(f"path must name a child entry: {path}")
    parent = os.path.realpath(os.path.dirname(absolute) or ".")
    candidate = os.path.join(parent, name)
    if os.path.lexists(candidate):
        candidate = os.path.realpath(candidate)
    return Path(candidate)


def _exact_future_path(path: Path | str) -> str:
    """Resolve only the parent while preserving exact final-component spelling."""
    absolute = os.path.abspath(os.fspath(path))
    name = os.path.basename(os.path.normpath(absolute))
    if name in {"", ".", ".."}:
        raise ValueError(f"path must name a child entry: {path}")
    return os.path.join(
        os.path.realpath(os.path.dirname(absolute) or "."), name
    )


def _normalized_path_parts(path: Path) -> tuple[str, ...]:
    return tuple(
        unicodedata.normalize("NFC", part).casefold() for part in path.parts
    )


def _generation_control_sibling_names(root: Path) -> tuple[set[str], tuple[str, ...]]:
    """Return exact and prefix-based gen_per_topic control names for one root."""
    canonical = os.path.join(
        os.path.realpath(os.path.dirname(os.path.abspath(os.fspath(root))) or "."),
        os.path.basename(os.path.abspath(os.fspath(root))),
    )
    name = os.path.basename(canonical)
    topic_lock = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    exact = {
        f".{name}.publication.json",
        f".{name}.previous",
        f".gen-per-topic-{topic_lock}.lock.tmp",
    }
    prefixes = (
        f".{name}.stage-",
        f".{name}.retired-",
        f".{name}.rejected-",
    )
    return exact, prefixes


def _validate_generation_transaction_paths(
    roots: Iterable[Path | str],
    out_path: Path,
    audit_log: Optional[str],
) -> None:
    """Keep every destination-side mutation outside all source roots."""
    canonical_roots = [Path(os.path.realpath(os.fspath(root))) for root in roots]
    protected: list[tuple[str, Path]] = [
        ("--out", _canonical_future_path(out_path)),
    ]
    if audit_log is not None:
        audit = _canonical_future_path(audit_log)
        protected.append(("--audit-log", audit))

    for root in canonical_roots:
        root_parts = _normalized_path_parts(root)
        root_parent_parts = _normalized_path_parts(root.parent)
        exact_controls, control_prefixes = _generation_control_sibling_names(root)
        normalized_exact = {
            unicodedata.normalize("NFC", name).casefold()
            for name in exact_controls
        }
        normalized_prefixes = tuple(
            unicodedata.normalize("NFC", prefix).casefold()
            for prefix in control_prefixes
        )
        for label, path in protected:
            path_parts = _normalized_path_parts(path)
            shared = min(len(root_parts), len(path_parts))
            if root_parts[:shared] == path_parts[:shared]:
                raise ValueError(
                    f"{label} must be outside and not an ancestor of generation "
                    f"root {root}"
                )
            control_component = None
            if (
                len(path_parts) > len(root_parent_parts)
                and path_parts[: len(root_parent_parts)] == root_parent_parts
            ):
                control_component = path_parts[len(root_parent_parts)]
            if (
                control_component is not None
                and (
                    control_component in normalized_exact
                    or any(
                        control_component.startswith(prefix)
                        for prefix in normalized_prefixes
                    )
                )
            ):
                raise ValueError(
                    f"{label} aliases gen_per_topic control state for generation "
                    f"root {root}"
                )


def _validate_composite_scratch_path(
    roots: Iterable[Path | str], out_path: Path
) -> str:
    """Bind host scratch and keep verifier temp files out of source roots."""
    scratch = Path(os.path.realpath(tempfile.gettempdir()))
    scratch_parts = _normalized_path_parts(scratch)
    for root_value in roots:
        root = Path(os.path.realpath(os.fspath(root_value)))
        root_parts = _normalized_path_parts(root)
        if (
            len(scratch_parts) >= len(root_parts)
            and scratch_parts[: len(root_parts)] == root_parts
        ):
            raise ValueError(
                f"effective temporary directory {scratch} must be outside "
                f"generation root {root}"
            )
        parent_parts = _normalized_path_parts(root.parent)
        if (
            len(scratch_parts) > len(parent_parts)
            and scratch_parts[: len(parent_parts)] == parent_parts
        ):
            component = scratch_parts[len(parent_parts)]
            exact, prefixes = _generation_control_sibling_names(root)
            normalized_exact = {
                unicodedata.normalize("NFC", name).casefold()
                for name in exact
            }
            normalized_prefixes = tuple(
                unicodedata.normalize("NFC", prefix).casefold()
                for prefix in prefixes
            )
            if component in normalized_exact or any(
                component.startswith(prefix) for prefix in normalized_prefixes
            ):
                raise ValueError(
                    f"effective temporary directory {scratch} aliases "
                    f"gen_per_topic control state for generation root {root}"
                )
    destination = _canonical_future_path(out_path)
    if _normalized_path_parts(destination) == scratch_parts:
        raise ValueError("effective temporary directory aliases --out")
    return os.fspath(scratch)


def _parse_expected_family_row(value: str) -> tuple[int, int]:
    """Parse one strict ASCII ``INDEX=ROWS`` completeness-plan entry."""
    if type(value) is not str:
        raise argparse.ArgumentTypeError(
            "expected family rows must use ASCII INDEX=ROWS"
        )
    parts = value.split("=")
    if (
        len(parts) != 2
        or not parts[0]
        or not parts[1]
        or len(parts[0]) > 10
        or len(parts[1]) > 10
        or (len(parts[0]) > 1 and parts[0].startswith("0"))
        or parts[1].startswith("0")
        or any(character < "0" or character > "9" for character in parts[0])
        or any(character < "0" or character > "9" for character in parts[1])
    ):
        raise argparse.ArgumentTypeError(
            "expected family rows must use ASCII INDEX=ROWS"
        )
    try:
        family_index = int(parts[0], 10)
        rows = int(parts[1], 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected family rows must use ASCII INDEX=ROWS"
        ) from exc
    if rows < 1:
        raise argparse.ArgumentTypeError(
            "expected family rows must be greater than zero"
        )
    return family_index, rows


def _current_composite_family_count() -> int:
    """Read current strict-C family registry size for mapped CLI validation."""
    import generate_candidates

    try:
        registry = tuple(generate_candidates.FAMILIES)
    except (RecursionError, TypeError, ValueError) as exc:
        raise ValueError("current strict-C family registry cannot be read safely") from exc
    if not registry:
        raise ValueError("current strict-C family registry must be nonempty")
    return len(registry)


def _canonicalize_expected_family_rows(
    entries: Any, *, family_count: int
) -> Dict[int, int]:
    """Return one exact, ordered current-family completeness mapping."""
    if type(family_count) is not int or family_count < 1:
        raise ValueError("current strict-C family count must be a positive integer")
    if type(entries) not in (list, tuple) or not entries:
        raise ValueError(
            "--expected-family-rows requires one INDEX=ROWS entry per current family"
        )

    rows_by_family: Dict[int, int] = {}
    for entry in entries:
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError(
                "--expected-family-rows entries must be parsed INDEX=ROWS pairs"
            )
        family_index, rows = entry
        if type(family_index) is not int or family_index < 0:
            raise ValueError(
                "--expected-family-rows indices must be non-negative integers"
            )
        if type(rows) is not int or rows < 1:
            raise ValueError(
                "--expected-family-rows values must be positive integers"
            )
        if family_index in rows_by_family:
            raise ValueError(
                f"--expected-family-rows repeats family index {family_index}"
            )
        rows_by_family[family_index] = rows

    expected_indices = set(range(family_count))
    if set(rows_by_family) != expected_indices:
        raise ValueError(
            "--expected-family-rows must cover every current family exactly"
        )
    from strict_c_generation_admission import MAX_COMPOSITE_CANDIDATE_ROWS

    if sum(rows_by_family.values()) > MAX_COMPOSITE_CANDIDATE_ROWS:
        raise ValueError(
            "--expected-family-rows exceeds composite candidate-row cap "
            f"{MAX_COMPOSITE_CANDIDATE_ROWS}"
        )
    return {
        family_index: rows_by_family[family_index]
        for family_index in range(family_count)
    }


def _expected_rows_by_family_from_args(args: Any) -> int | Dict[int, int]:
    """Derive canonical uniform or mapped composite completeness plan."""
    uniform = getattr(args, "expected_rows_per_family", None)
    mapped = getattr(args, "expected_family_rows", None)
    if uniform is not None and mapped is not None:
        raise ValueError(
            "--expected-rows-per-family and --expected-family-rows are mutually exclusive"
        )
    if uniform is not None:
        if type(uniform) is not int or uniform < 1:
            raise ValueError(
                "--expected-rows-per-family must be greater than zero"
            )
        return uniform
    if mapped is None:
        raise ValueError(
            "--generation-root requires --expected-rows-per-family or "
            "--expected-family-rows"
        )
    return _canonicalize_expected_family_rows(
        mapped,
        family_count=_current_composite_family_count(),
    )


def _validate_composite_cli_args(args: Any) -> int | Dict[int, int]:
    """Enforce fail-closed replacement-admission CLI semantics."""
    if getattr(args, "seed", None) is not None:
        raise ValueError("--generation-root does not permit --seed")
    if not (bool(getattr(args, "fresh", False)) ^ bool(getattr(args, "resume", False))):
        raise ValueError("--generation-root requires exactly one of --fresh or --resume")
    if getattr(args, "host", False):
        raise ValueError("--generation-root forbids --host")
    if getattr(args, "exclude", []):
        raise ValueError("--generation-root forbids --exclude")
    if getattr(args, "skip_reject_log", []):
        raise ValueError("--generation-root forbids --skip-reject-log")
    if not getattr(args, "require_target", False) or getattr(args, "target", 0) <= 0:
        raise ValueError(
            "--generation-root requires --require-target and --target greater than zero"
        )
    expected_rows = _expected_rows_by_family_from_args(args)
    workers = getattr(args, "workers", 1)
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or not 1 <= workers <= MAX_COMPOSITE_WORKERS
    ):
        raise ValueError(
            f"--workers must be an integer from 1 through {MAX_COMPOSITE_WORKERS}"
        )
    for name in ("exec_timeout", "docker_timeout"):
        value = getattr(args, name, None)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be a positive integer")
    max_new = getattr(args, "max_new", None)
    if (
        max_new is not None
        and (isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 0)
    ):
        raise ValueError("--max-new must be a non-negative integer")
    forbidden = [
        name for name in COMPOSITE_FORBIDDEN_ROLLOUT_ENV_KEYS
        if name in os.environ
    ]
    if forbidden:
        raise ValueError(
            "--generation-root replacement admission requires rollout-blocked "
            "optional gates to be unset: " + ", ".join(forbidden)
        )
    fifo = os.getenv("STRICT_C_F6_FIFO", "").strip().lower()
    if fifo in {"0", "false", "no", "off"}:
        raise ValueError(
            "--generation-root replacement admission requires effective "
            "STRICT_C_F6_FIFO=true"
        )
    return expected_rows


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _self_hashed(payload: Mapping[str, Any], field: str) -> Dict[str, Any]:
    unsigned = dict(payload)
    unsigned.pop(field, None)
    result = dict(unsigned)
    result[field] = hashlib.sha256(_canonical_json_bytes(unsigned)).hexdigest()
    return result


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _extend_source_prefix(previous: str, origin: Mapping[str, Any]) -> str:
    if not _valid_sha256(previous):
        raise ValueError("processed source-prefix digest is malformed")
    payload = _canonical_json_bytes(origin)
    hasher = hashlib.sha256()
    hasher.update(bytes.fromhex(previous))
    hasher.update(len(payload).to_bytes(8, "big"))
    hasher.update(payload)
    return hasher.hexdigest()


def _admission_source_sha256() -> str:
    repo_root = Path(__file__).resolve().parents[1]
    paths = (
        Path(__file__).resolve(),
        repo_root / "scripts" / "admit_merge.py",
        repo_root / "scripts" / "bucket_counters.py",
        repo_root / "scripts" / "compute_difficulty.py",
        repo_root / "scripts" / "family_certificate_policy.py",
        repo_root / "scripts" / "strict_c_admission_envelope.py",
        repo_root / "scripts" / "strict_c_generation_admission.py",
        repo_root / "scripts" / "verified_dataset_io.py",
    )
    hasher = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(repo_root).as_posix().encode("utf-8")
        content = path.read_bytes()
        hasher.update(len(relative).to_bytes(8, "big"))
        hasher.update(relative)
        hasher.update(len(content).to_bytes(8, "big"))
        hasher.update(content)
    return hasher.hexdigest()


def _runtime_path_record(path: str, *, hash_regular: bool = False) -> Dict[str, Any]:
    """Capture path target identity and optionally bounded regular-file bytes."""
    absolute = os.path.abspath(os.path.expanduser(path))
    record: Dict[str, Any] = {
        "requested": absolute,
        "resolved": os.path.realpath(absolute),
    }
    try:
        info = os.stat(absolute)
    except OSError as exc:
        record["error"] = f"{type(exc).__name__}:{exc.errno}"
        return record
    record.update(
        {
            "device": int(info.st_dev),
            "inode": int(info.st_ino),
            "mode": int(stat.S_IFMT(info.st_mode)),
            "uid": int(info.st_uid),
        }
    )
    if stat.S_ISREG(info.st_mode):
        record.update(
            {
                "size": int(info.st_size),
                "mtime_ns": int(info.st_mtime_ns),
                "ctime_ns": int(info.st_ctime_ns),
            }
        )
    if hash_regular and stat.S_ISREG(info.st_mode):
        if info.st_size > 4 * 1024 * 1024:
            record["content_sha256"] = "oversize"
        else:
            try:
                with open(absolute, "rb") as handle:
                    record["content_sha256"] = hashlib.sha256(
                        handle.read(4 * 1024 * 1024 + 1)
                    ).hexdigest()
            except OSError as exc:
                record["content_error"] = f"{type(exc).__name__}:{exc.errno}"
    return record


def _verdict_environment_payload() -> Dict[str, Any]:
    captured = {name: os.environ.get(name) for name in COMPOSITE_VERDICT_ENV_KEYS}
    docker_config_dir = os.environ.get("DOCKER_CONFIG")
    if not docker_config_dir:
        home = os.environ.get("HOME") or os.path.expanduser("~")
        docker_config_dir = os.path.join(home, ".docker")
    docker_host = os.environ.get("DOCKER_HOST") or "unix:///var/run/docker.sock"
    docker_socket = (
        docker_host.removeprefix("unix://")
        if docker_host.startswith("unix://")
        else docker_host
    )
    return {
        "environment": captured,
        "effective_locale": locale.setlocale(locale.LC_ALL, None),
        "effective_tempdir": _runtime_path_record(tempfile.gettempdir()),
        "docker_config": _runtime_path_record(
            os.path.join(docker_config_dir, "config.json"),
            hash_regular=True,
        ),
        "docker_socket": _runtime_path_record(docker_socket),
    }


def _verdict_environment_sha256() -> str:
    return hashlib.sha256(
        _canonical_json_bytes(_verdict_environment_payload())
    ).hexdigest()


def _assert_verdict_environment_current(expected_sha256: str) -> None:
    if (
        not _valid_sha256(expected_sha256)
        or _verdict_environment_sha256() != expected_sha256
    ):
        raise RuntimeError("strict-C verdict environment changed during admission")


def _assert_admission_source_current(run_contract: Mapping[str, Any]) -> None:
    expected = run_contract.get("admission_source_sha256")
    if not _valid_sha256(expected) or _admission_source_sha256() != expected:
        raise RuntimeError("strict-C admission source changed during admission")


def _run_text(command: List[str]) -> Optional[str]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _resolve_local_docker_authority() -> Dict[str, Any]:
    """Resolve and attest the local Unix Docker daemon used for verdicts."""
    configured_context = os.getenv("DOCKER_CONTEXT")
    configured_host = os.getenv("DOCKER_HOST")
    if configured_context and configured_context != "default":
        raise RuntimeError(
            "composite admission requires Docker context 'default'"
        )
    if configured_context and configured_host:
        raise RuntimeError(
            "composite admission forbids simultaneous DOCKER_CONTEXT and DOCKER_HOST"
        )
    remote_tls = [
        name for name in ("DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH")
        if os.getenv(name)
    ]
    if remote_tls:
        raise RuntimeError(
            "composite admission forbids Docker TLS endpoint configuration: "
            + ", ".join(remote_tls)
        )
    effective_context = _run_text(["docker", "context", "show"])
    if effective_context != "default":
        raise RuntimeError(
            "composite admission requires effective local Docker context 'default'"
        )
    endpoint = configured_host or _run_text(
        [
            "docker",
            "context",
            "inspect",
            "default",
            "--format",
            "{{.Endpoints.docker.Host}}",
        ]
    )
    if not isinstance(endpoint, str) or not endpoint.startswith("unix://"):
        raise RuntimeError(
            "composite admission requires an attested local Unix Docker endpoint"
        )
    socket_path = endpoint.removeprefix("unix://")
    if not os.path.isabs(socket_path):
        raise RuntimeError("Docker Unix socket path must be absolute")
    try:
        socket_info = os.stat(socket_path)
    except OSError as exc:
        raise RuntimeError(
            f"cannot attest Docker Unix socket {socket_path}: {exc}"
        ) from exc
    if not stat.S_ISSOCK(socket_info.st_mode):
        raise RuntimeError("Docker endpoint is not a Unix socket")
    return {
        "context": effective_context,
        "endpoint": endpoint,
        "socket_path": os.path.realpath(socket_path),
        "socket_device": int(socket_info.st_dev),
        "socket_inode": int(socket_info.st_ino),
        "socket_uid": int(socket_info.st_uid),
        "socket_mode": int(stat.S_IMODE(socket_info.st_mode)),
    }


def _assert_bound_local_docker_authority_current(
    expected: Mapping[str, Any],
    *,
    socket_fd: Optional[int] = None,
) -> None:
    """Reattest one already-resolved local authority without Docker CLI calls.

    Composite worker initialization resolves the effective Docker context through
    the CLI and binds the resulting authority.  Per-row checks can then derive the
    only permitted effective endpoint (an explicit local ``DOCKER_HOST`` or the
    in-memory ``default`` context endpoint) and compare the bound Unix socket's
    identity directly.  The adjacent verdict-environment check binds Docker env
    and ``config.json`` content/metadata, so configuration drift still fails
    closed.
    """
    expected_fields = {
        "context",
        "endpoint",
        "socket_path",
        "socket_device",
        "socket_inode",
        "socket_uid",
        "socket_mode",
    }

    def changed() -> NoReturn:
        raise RuntimeError(
            "local Docker verdict authority changed in verifier worker"
        )

    if not isinstance(expected, Mapping) or set(expected) != expected_fields:
        changed()
    configured_context = os.getenv("DOCKER_CONTEXT")
    configured_host = os.getenv("DOCKER_HOST")
    if configured_context and configured_context != "default":
        changed()
    if configured_context and configured_host:
        changed()
    if any(os.getenv(name) for name in ("DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH")):
        changed()

    # Startup already resolved and authenticated the effective default-context
    # endpoint.  Without an explicit DOCKER_HOST, reuse that bound value; the
    # adjacent environment digest binds config.json and catches context drift.
    endpoint = configured_host or expected.get("endpoint")
    if not isinstance(endpoint, str) or not endpoint.startswith("unix://"):
        changed()
    socket_path = endpoint.removeprefix("unix://")
    if not os.path.isabs(socket_path):
        changed()
    try:
        socket_info = os.stat(socket_path)
    except OSError:
        changed()
    if not stat.S_ISSOCK(socket_info.st_mode):
        changed()
    current = {
        "context": "default",
        "endpoint": endpoint,
        "socket_path": os.path.realpath(socket_path),
        "socket_device": int(socket_info.st_dev),
        "socket_inode": int(socket_info.st_ino),
        "socket_uid": int(socket_info.st_uid),
        "socket_mode": int(stat.S_IMODE(socket_info.st_mode)),
    }
    if current != dict(expected):
        changed()
    if socket_fd is not None:
        if isinstance(socket_fd, bool) or not isinstance(socket_fd, int):
            changed()
        try:
            pinned_info = os.fstat(socket_fd)
        except OSError:
            changed()
        if (
            not stat.S_ISSOCK(pinned_info.st_mode)
            or int(pinned_info.st_dev) != current["socket_device"]
            or int(pinned_info.st_ino) != current["socket_inode"]
            or int(pinned_info.st_uid) != current["socket_uid"]
            or int(stat.S_IMODE(pinned_info.st_mode)) != current["socket_mode"]
        ):
            changed()


def _pin_bound_local_docker_socket(expected: Mapping[str, Any]) -> int:
    """Hold the bound socket inode so pathname replacement cannot reuse it."""
    if not hasattr(os, "O_PATH"):
        raise RuntimeError("local Docker authority pinning requires Linux O_PATH")
    _assert_bound_local_docker_authority_current(expected)
    try:
        socket_fd = os.open(
            str(expected["socket_path"]),
            os.O_PATH | getattr(os, "O_CLOEXEC", 0),
        )
    except (KeyError, OSError) as exc:
        raise RuntimeError(
            "cannot pin local Docker verdict authority in verifier worker"
        ) from exc
    try:
        _assert_bound_local_docker_authority_current(
            expected, socket_fd=socket_fd
        )
    except Exception:
        os.close(socket_fd)
        raise
    return socket_fd


def _validate_composite_policy_payload(payload: Mapping[str, Any]) -> None:
    gates = payload.get("optional_gates")
    if not isinstance(gates, dict):
        raise RuntimeError("strict-C verifier policy lacks optional-gate binding")
    if gates.get("forced_edge_fifo") is not True:
        raise RuntimeError(
            "replacement admission requires harness-owned F6 FIFO protection"
        )
    forbidden = {
        "forced_edge_external_tracer": gates.get("forced_edge_external_tracer"),
        "thought_trace": gates.get("thought_trace"),
        "test_evolution": gates.get("test_evolution"),
    }
    active = [name for name, enabled in forbidden.items() if enabled is not False]
    if active:
        raise RuntimeError(
            "replacement admission forbids rollout-blocked optional gates: "
            + ", ".join(active)
        )


def _build_composite_verifier(
    args: Any,
) -> tuple[Any, Dict[str, Any], str, str]:
    """Resolve one immutable Linux/GCC-13 verifier and bind its policy."""
    from family_certificate_policy import (
        policy_payload,
        validate_exhaustive_environment,
    )

    docker_authority = _resolve_local_docker_authority()
    environment_sha256 = _verdict_environment_sha256()
    image_ref = getattr(args, "container_image", None)
    if not isinstance(image_ref, str) or not image_ref.strip():
        raise ValueError("--container-image must be a nonempty image reference")
    image_id = _run_text(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image_ref]
    )
    if not (
        isinstance(image_id, str)
        and image_id.startswith("sha256:")
        and _valid_sha256(image_id.removeprefix("sha256:"))
    ):
        raise RuntimeError(
            "--container-image must resolve locally to a content-addressed image"
        )
    verifier = VerificationEngine(
        container_mode=True,
        container_image=image_id,
        exec_timeout=args.exec_timeout,
        docker_timeout=args.docker_timeout,
        exec_cpus=args.exec_cpus,
        exec_memory=args.exec_memory,
        require_distinct_outputs=True,
    )
    verifier.certification_image_ref = image_ref
    verifier.certification_docker_authority = docker_authority
    validate_exhaustive_environment(verifier)
    payload = policy_payload(verifier)
    _validate_composite_policy_payload(payload)
    digest = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    _assert_verdict_environment_current(environment_sha256)
    return verifier, payload, digest, environment_sha256


def _assert_composite_policy_current(
    verifier: Any,
    *,
    expected_payload: Mapping[str, Any],
    expected_sha256: str,
) -> None:
    from family_certificate_policy import policy_payload

    expected_authority = getattr(
        verifier, "certification_docker_authority", None
    )
    if (
        not isinstance(expected_authority, dict)
        or _resolve_local_docker_authority() != expected_authority
    ):
        raise RuntimeError("local Docker verdict authority changed during admission")
    current = policy_payload(verifier)
    _validate_composite_policy_payload(current)
    current_sha256 = hashlib.sha256(_canonical_json_bytes(current)).hexdigest()
    if current != expected_payload or current_sha256 != expected_sha256:
        raise RuntimeError("strict-C verifier policy changed during admission")


def _build_composite_run_contract(
    *,
    args: Any,
    out_path: Path,
    composite_provenance: Mapping[str, Any],
    policy_payload: Mapping[str, Any],
    policy_sha256: str,
    verdict_environment_sha256: str,
) -> Dict[str, Any]:
    expected_rows = composite_provenance.get("expected_rows")
    expected_rows_sha256 = composite_provenance.get("expected_rows_sha256")
    if not isinstance(expected_rows, Mapping):
        raise ValueError("composite provenance lacks its expected-row plan")
    if (
        type(expected_rows_sha256) is not str
        or len(expected_rows_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_rows_sha256)
        or hashlib.sha256(_canonical_json_bytes(expected_rows)).hexdigest()
        != expected_rows_sha256
    ):
        raise ValueError("composite provenance expected-row plan digest is invalid")
    workers = getattr(args, "workers", 1)
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or not 1 <= workers <= MAX_COMPOSITE_WORKERS
    ):
        raise ValueError(
            f"--workers must be an integer from 1 through {MAX_COMPOSITE_WORKERS}"
        )
    contract = {
        "schema": COMPOSITE_ADMISSION_RUN_SCHEMA,
        "destination_key": verified_dataset_path_key(out_path),
        "destination_path": _exact_future_path(out_path),
        "scratch_path": os.path.realpath(tempfile.gettempdir()),
        "target": args.target,
        "expected_rows": dict(expected_rows),
        "expected_rows_sha256": expected_rows_sha256,
        "source_scheduler": composite_provenance.get("scheduler"),
        "composite_provenance": dict(composite_provenance),
        "composite_provenance_sha256": composite_provenance.get(
            "composite_provenance_sha256"
        ),
        "verifier_policy": dict(policy_payload),
        "verifier_policy_sha256": policy_sha256,
        "verdict_environment_sha256": verdict_environment_sha256,
        "admission_source_sha256": _admission_source_sha256(),
        "require_citation": True,
        "require_distinct_outputs": True,
        "dedupe_policy": "pre-and-post-merge-sample-key-v1",
        "merge_policy": "merge-tests-into-testbench-v1",
        "difficulty_policy": "derived-at-admission-v1",
        "checkpoint_policy": "bounded-64-full-envelope-v1",
        "admission_scheduler": {
            "schema": COMPOSITE_SCHEDULER_SCHEMA,
            "policy": (
                COMPOSITE_SERIAL_SCHEDULER_POLICY
                if workers == 1
                else COMPOSITE_PARALLEL_SCHEDULER_POLICY
            ),
            "worker_count": workers,
            "ordinal_window": workers,
        },
    }
    return _self_hashed(contract, "run_contract_sha256")


def _prepare_composite_candidate(
    row: Mapping[str, Any],
) -> tuple[Dict[str, Any], str, str, bool]:
    forbidden = sorted(set(row) & COMPOSITE_FORBIDDEN_CANDIDATE_FIELDS)
    if forbidden:
        raise RuntimeError(
            "composite candidate contains producer-controlled admission or "
            "training fields: " + ", ".join(forbidden)
        )
    quad = clean_candidate(dict(row))
    source_key = sample_key_from_quad(quad)
    tests = quad.get("tests")
    if tests is not None and not isinstance(tests, list):
        raise ValueError(
            f"malformed 'tests' payload type={type(tests).__name__}"
        )
    is_multi_test = bool(tests)
    if is_multi_test:
        base_testbench = quad.get("testbench")
        if base_testbench is None:
            raise ValueError("missing 'testbench' field")
        merged = merge_tests_into_testbench(base_testbench, tests)
        if not isinstance(merged, str):
            raise ValueError(
                "merge_tests_into_testbench must return a string"
            )
        quad = {**quad, "testbench": merged}
    canonical_key = sample_key_from_quad(quad)
    return quad, source_key, canonical_key, is_multi_test


def _composite_worker_config(
    args: Any,
    *,
    verifier: Any,
    policy_payload: Mapping[str, Any],
    policy_sha256: str,
    verdict_environment_sha256: str,
    run_contract: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build canonical spawn-worker verifier/authority configuration."""
    authority = getattr(verifier, "certification_docker_authority", None)
    if not isinstance(authority, dict):
        raise RuntimeError("composite verifier lacks bound Docker authority")
    payload = {
        "schema": COMPOSITE_WORKER_CONFIG_SCHEMA,
        "verifier_args": {
            "container_image": args.container_image,
            "exec_timeout": args.exec_timeout,
            "docker_timeout": args.docker_timeout,
            "exec_cpus": args.exec_cpus,
            "exec_memory": args.exec_memory,
        },
        "verifier_policy": dict(policy_payload),
        "verifier_policy_sha256": policy_sha256,
        "verdict_environment_sha256": verdict_environment_sha256,
        "admission_source_sha256": run_contract["admission_source_sha256"],
        "docker_authority": dict(authority),
        "run_contract_sha256": run_contract["run_contract_sha256"],
    }
    return _self_hashed(payload, "worker_config_sha256")


def _attest_composite_worker_state(
    state: Mapping[str, Any], *, full_policy: bool = False
) -> None:
    verifier = state["verifier"]
    if full_policy:
        _assert_composite_policy_current(
            verifier,
            expected_payload=state["verifier_policy"],
            expected_sha256=state["verifier_policy_sha256"],
        )
    else:
        socket_fd = state.get("docker_socket_fd")
        if isinstance(socket_fd, bool) or not isinstance(socket_fd, int):
            raise RuntimeError(
                "local Docker verdict authority changed in verifier worker"
            )
        _assert_bound_local_docker_authority_current(
            state["docker_authority"], socket_fd=socket_fd
        )
    _assert_verdict_environment_current(state["verdict_environment_sha256"])
    if _admission_source_sha256() != state["admission_source_sha256"]:
        raise RuntimeError("strict-C admission source changed in verifier worker")


def _initialize_composite_worker(config: Mapping[str, Any]) -> None:
    """Spawn initializer: construct, compare, then retain one exact verifier."""
    global _COMPOSITE_WORKER_STATE
    # Parent handles Ctrl-C. SIGTERM must unwind the active verifier stack so
    # named Docker compile/probe cleanup runs before the parent escalates.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _interrupt_verifier_worker)
    if not isinstance(config, dict):
        raise RuntimeError("composite worker config must be an object")
    expected_fields = {
        "schema",
        "verifier_args",
        "verifier_policy",
        "verifier_policy_sha256",
        "verdict_environment_sha256",
        "admission_source_sha256",
        "docker_authority",
        "run_contract_sha256",
        "worker_config_sha256",
    }
    if set(config) != expected_fields:
        raise RuntimeError("composite worker config fields are incompatible")
    _validate_self_hash(config, "worker_config_sha256", "composite worker config")
    if config.get("schema") != COMPOSITE_WORKER_CONFIG_SCHEMA:
        raise RuntimeError("composite worker config schema is incompatible")
    raw_args = config.get("verifier_args")
    if not isinstance(raw_args, dict) or set(raw_args) != {
        "container_image",
        "exec_timeout",
        "docker_timeout",
        "exec_cpus",
        "exec_memory",
    }:
        raise RuntimeError("composite worker verifier args are incompatible")
    verifier, policy, policy_sha256, environment_sha256 = (
        _build_composite_verifier(argparse.Namespace(**raw_args))
    )
    if (
        policy != config.get("verifier_policy")
        or policy_sha256 != config.get("verifier_policy_sha256")
        or environment_sha256 != config.get("verdict_environment_sha256")
        or getattr(verifier, "certification_docker_authority", None)
        != config.get("docker_authority")
        or _admission_source_sha256() != config.get("admission_source_sha256")
    ):
        raise RuntimeError("composite worker verifier binding differs from parent")
    socket_fd = _pin_bound_local_docker_socket(config["docker_authority"])
    worker_state = {
        "verifier": verifier,
        "verifier_policy": policy,
        "verifier_policy_sha256": policy_sha256,
        "verdict_environment_sha256": environment_sha256,
        "admission_source_sha256": config["admission_source_sha256"],
        "docker_authority": dict(config["docker_authority"]),
        "docker_socket_fd": socket_fd,
        "run_contract_sha256": config["run_contract_sha256"],
    }
    try:
        _attest_composite_worker_state(worker_state, full_policy=True)
    except Exception:
        os.close(socket_fd)
        raise
    _COMPOSITE_WORKER_STATE = worker_state


def _build_composite_worker_task(
    *,
    ordinal: int,
    origin: Mapping[str, Any],
    quad: Mapping[str, Any],
    source_key: str,
    canonical_key: str,
    is_multi_test: bool,
    run_contract_sha256: str,
) -> Dict[str, Any]:
    payload = {
        "schema": COMPOSITE_WORKER_TASK_SCHEMA,
        "source_ordinal": ordinal,
        "source_row_sha256": origin.get("row_sha256"),
        "source_sample_key": source_key,
        "post_merge_sample_key": canonical_key,
        "is_multi_test": is_multi_test,
        "quadruplet": json.loads(_canonical_json_bytes(quad).decode("utf-8")),
        "run_contract_sha256": run_contract_sha256,
    }
    return _self_hashed(payload, "worker_task_sha256")


def _validate_composite_worker_task(task: Any, *, expected_run: str) -> None:
    fields = {
        "schema",
        "source_ordinal",
        "source_row_sha256",
        "source_sample_key",
        "post_merge_sample_key",
        "is_multi_test",
        "quadruplet",
        "run_contract_sha256",
        "worker_task_sha256",
    }
    if not isinstance(task, dict) or set(task) != fields:
        raise RuntimeError("composite worker task fields are incompatible")
    _validate_self_hash(task, "worker_task_sha256", "composite worker task")
    if task.get("schema") != COMPOSITE_WORKER_TASK_SCHEMA:
        raise RuntimeError("composite worker task schema is incompatible")
    ordinal = task.get("source_ordinal")
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise RuntimeError("composite worker task ordinal is invalid")
    if (
        task.get("run_contract_sha256") != expected_run
        or not _valid_sha256(task.get("source_row_sha256"))
        or not _valid_sha256(task.get("source_sample_key"))
        or not _valid_sha256(task.get("post_merge_sample_key"))
        or not isinstance(task.get("is_multi_test"), bool)
        or not isinstance(task.get("quadruplet"), dict)
        or sample_key_from_quad(task["quadruplet"])
        != task.get("post_merge_sample_key")
    ):
        raise RuntimeError("composite worker task identity is invalid")


def _run_composite_worker_task(task: Dict[str, Any]) -> Dict[str, Any]:
    state = _COMPOSITE_WORKER_STATE
    if not isinstance(state, dict):
        raise RuntimeError("composite worker is not initialized")
    _validate_composite_worker_task(task, expected_run=state["run_contract_sha256"])
    _attest_composite_worker_state(state)
    try:
        admission = admit_c_quad(
            state["verifier"], task["quadruplet"], require_citation=True
        )
    except VerifierWorkerTermination:
        # Sandbox stack already reaped its named containers while unwinding.
        # Avoid spending up to two more Docker-command timeouts reattesting a
        # worker the parent has explicitly ordered to exit.
        raise
    except Exception:
        _attest_composite_worker_state(state)
        raise
    else:
        _attest_composite_worker_state(state)
    payload = {
        "schema": COMPOSITE_WORKER_RESULT_SCHEMA,
        "worker_task_sha256": task["worker_task_sha256"],
        "admission": admission,
    }
    return _self_hashed(payload, "worker_result_sha256")


def _validate_composite_worker_result(
    result: Any, *, task: Mapping[str, Any]
) -> Dict[str, Any]:
    if not isinstance(result, dict) or set(result) != {
        "schema",
        "worker_task_sha256",
        "admission",
        "worker_result_sha256",
    }:
        raise RuntimeError("composite worker returned malformed result")
    _validate_self_hash(result, "worker_result_sha256", "composite worker result")
    if (
        result.get("schema") != COMPOSITE_WORKER_RESULT_SCHEMA
        or result.get("worker_task_sha256") != task.get("worker_task_sha256")
    ):
        raise RuntimeError("composite worker returned result for wrong task")
    admission = result.get("admission")
    _validate_admission_result(admission, sample_key=task["source_sample_key"])
    return admission


def _create_composite_executor(workers: int, config: Mapping[str, Any]) -> Any:
    return concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_composite_worker,
        initargs=(dict(config),),
    )


def _terminate_composite_executor(executor: Any) -> None:
    """Cancel queued work and force-reap spawn workers on interruption/error."""
    process_map = getattr(executor, "_processes", None) or {}
    processes = list(process_map.values())
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic() + COMPOSITE_TERMINATION_GRACE_SECONDS
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def _ordered_composite_batches(
    *,
    snapshot: Any,
    handles: Tuple[Any, ...],
    start: int,
    stop: int,
    seen: set[str],
    workers: int,
    run_contract_sha256: str,
    verifier: Any,
    verdict_environment_sha256: str,
    executor: Any,
) -> Iterator[List[Dict[str, Any]]]:
    """Yield fully drained W-sized decisions in strict source order."""
    from strict_c_generation_admission import materialize_composite_candidate_row

    next_ordinal = start
    while next_ordinal < stop:
        batch: List[Dict[str, Any]] = []
        unresolved_keys: set[str] = set()
        while next_ordinal < stop and len(batch) < workers:
            handle = handles[next_ordinal]
            origin, row = materialize_composite_candidate_row(snapshot, handle)
            if origin.get("ordinal") != next_ordinal:
                raise ValueError("composite row ordering is not contiguous")
            decision: Dict[str, Any] = {
                "ordinal": next_ordinal,
                "origin": origin,
                "row": row,
            }
            try:
                quad, source_key, canonical_key, is_multi_test = (
                    _prepare_composite_candidate(row)
                )
            except (TypeError, ValueError) as exc:
                decision.update({"decision": "merge_failure", "error": exc})
            else:
                decision.update(
                    {
                        "quad": quad,
                        "source_key": source_key,
                        "canonical_key": canonical_key,
                        "is_multi_test": is_multi_test,
                    }
                )
                keys = {source_key, canonical_key}
                if keys & seen:
                    decision["decision"] = "skip"
                elif keys & unresolved_keys:
                    break
                else:
                    decision["decision"] = "verify"
                    unresolved_keys.update(keys)
                    decision["task"] = _build_composite_worker_task(
                        ordinal=next_ordinal,
                        origin=origin,
                        quad=quad,
                        source_key=source_key,
                        canonical_key=canonical_key,
                        is_multi_test=is_multi_test,
                        run_contract_sha256=run_contract_sha256,
                    )
            batch.append(decision)
            next_ordinal += 1
        if not batch:
            raise RuntimeError("composite scheduler made no progress")

        verify_decisions = [
            decision for decision in batch if decision["decision"] == "verify"
        ]
        if executor is None:
            for decision in verify_decisions:
                task = decision["task"]
                _assert_verdict_environment_current(verdict_environment_sha256)
                try:
                    admission = admit_c_quad(
                        verifier, task["quadruplet"], require_citation=True
                    )
                finally:
                    _assert_verdict_environment_current(
                        verdict_environment_sha256
                    )
                payload = _self_hashed(
                    {
                        "schema": COMPOSITE_WORKER_RESULT_SCHEMA,
                        "worker_task_sha256": task["worker_task_sha256"],
                        "admission": admission,
                    },
                    "worker_result_sha256",
                )
                decision["admission"] = _validate_composite_worker_result(
                    payload, task=task
                )
        else:
            futures = [
                (decision, executor.submit(_run_composite_worker_task, decision["task"]))
                for decision in verify_decisions
            ]
            try:
                # Fetch by source order, not completion order.  Every future in
                # this bounded batch is drained before parent state can advance.
                for decision, future in futures:
                    try:
                        result = future.result()
                    except Exception as exc:
                        raise RuntimeError(
                            "composite verifier worker failed for source_ordinal="
                            f"{decision['ordinal']}: {type(exc).__name__}: {exc}"
                        ) from exc
                    decision["admission"] = _validate_composite_worker_result(
                        result, task=decision["task"]
                    )
            except BaseException:
                for _decision, future in futures:
                    future.cancel()
                for _decision, future in futures:
                    if not future.cancelled() and future.done():
                        try:
                            future.result()
                        except BaseException:
                            pass
                raise
        yield batch


def _validate_self_hash(payload: Mapping[str, Any], field: str, label: str) -> None:
    claimed = payload.get(field)
    expected = _self_hashed(payload, field).get(field)
    if not _valid_sha256(claimed) or claimed != expected:
        raise ValueError(f"{label} {field} is invalid")


def _new_composite_counters() -> Dict[str, Any]:
    return {
        "processed": 0,
        "checked": 0,
        "admitted": 0,
        "rejected": {},
        "skipped_existing": 0,
        "merge_failures": 0,
        "difficulty_stamped": 0,
        "difficulty_stamp_errors": 0,
    }


def _effective_composite_save_every(requested: int, target: int) -> int:
    if isinstance(requested, bool) or not isinstance(requested, int):
        raise ValueError("--save-every must be an integer")
    if requested <= 0:
        return 0
    minimum = max(
        1,
        (target + MAX_COMPOSITE_CHECKPOINTS_PER_INVOCATION - 1)
        // MAX_COMPOSITE_CHECKPOINTS_PER_INVOCATION,
    )
    return max(requested, minimum)


def _validate_composite_checkpoint(
    checkpoint: Any,
    *,
    sample_count: int,
    target: int,
    source_row_count: int,
) -> tuple[int, str, int, Dict[str, Any], str]:
    if not isinstance(checkpoint, dict):
        raise ValueError("admission checkpoint must be an object")
    if set(checkpoint) != COMPOSITE_CHECKPOINT_FIELDS:
        raise ValueError(
            "admission checkpoint fields must be exactly "
            + ", ".join(sorted(COMPOSITE_CHECKPOINT_FIELDS))
        )
    _validate_self_hash(
        checkpoint, "checkpoint_sha256", "admission checkpoint"
    )
    if checkpoint.get("schema") != COMPOSITE_ADMISSION_CHECKPOINT_SCHEMA:
        raise ValueError("admission checkpoint schema is incompatible")
    sequence = checkpoint.get("sequence")
    cursor = checkpoint.get("next_source_ordinal")
    status = checkpoint.get("status")
    prefix_sha256 = checkpoint.get("processed_prefix_sha256")
    counters = checkpoint.get("counters")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise ValueError("admission checkpoint sequence must be positive")
    if (
        isinstance(cursor, bool)
        or not isinstance(cursor, int)
        or not 0 <= cursor <= source_row_count
    ):
        raise ValueError("admission checkpoint source cursor is out of range")
    if not _valid_sha256(prefix_sha256):
        raise ValueError("admission checkpoint source-prefix digest is malformed")
    if checkpoint.get("final_count") != sample_count:
        raise ValueError("admission checkpoint sample count is inconsistent")
    if status not in {
        "active",
        "target_reached",
        "source_exhausted_below_target",
    }:
        raise ValueError("admission checkpoint status is invalid")
    if not isinstance(counters, dict):
        raise ValueError("admission checkpoint counters must be an object")
    expected_counter_keys = set(_new_composite_counters())
    if set(counters) != expected_counter_keys:
        raise ValueError("admission checkpoint counter fields are incompatible")
    scalar_names = expected_counter_keys - {"rejected"}
    for name in scalar_names:
        value = counters[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"admission checkpoint counter {name!r} is invalid")
    rejected = counters["rejected"]
    if not isinstance(rejected, dict) or any(
        not isinstance(kind, str)
        or not kind
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
        for kind, count in rejected.items()
    ):
        raise ValueError("admission checkpoint rejection counters are invalid")
    rejected_count = sum(rejected.values())
    if not (
        counters["admitted"] == sample_count
        and counters["checked"] == counters["admitted"] + rejected_count
        and counters["processed"]
        == counters["checked"]
        + counters["skipped_existing"]
        + counters["merge_failures"]
        and counters["processed"] == cursor
        and counters["difficulty_stamped"] == counters["admitted"]
        and counters["difficulty_stamp_errors"] == 0
    ):
        raise ValueError("admission checkpoint counters are contradictory")
    expected_status = (
        "target_reached"
        if sample_count >= target
        else (
            "source_exhausted_below_target"
            if cursor == source_row_count
            else "active"
        )
    )
    if status != expected_status or sample_count > target:
        raise ValueError("admission checkpoint terminal status is contradictory")
    return sequence, status, cursor, dict(counters), prefix_sha256


def _restore_composite_resume(
    *,
    bound: Any,
    snapshot: Any,
    handles: Tuple[Any, ...],
    run_contract: Mapping[str, Any],
) -> tuple[List[Dict[str, Any]], int, str, int, Dict[str, Any], str]:
    from strict_c_generation_admission import materialize_composite_candidate_row

    manifest = bound.admission_manifest
    if not isinstance(manifest, dict):
        raise ValueError("--resume admission_manifest must be an object")
    if set(manifest) != COMPOSITE_MANIFEST_FIELDS:
        raise ValueError(
            "--resume admission manifest fields must be exactly "
            + ", ".join(sorted(COMPOSITE_MANIFEST_FIELDS))
        )
    if manifest.get("schema") != COMPOSITE_ADMISSION_MANIFEST_SCHEMA:
        raise ValueError("--resume admission manifest schema is incompatible")
    persisted_contract = manifest.get("run_contract")
    if persisted_contract != run_contract:
        raise ValueError("--resume run contract differs from current admission")
    if not isinstance(persisted_contract, dict):
        raise ValueError("--resume run contract must be an object")
    _validate_self_hash(
        persisted_contract, "run_contract_sha256", "--resume run contract"
    )
    data = _validate_existing_verified_samples(
        list(bound.samples), source_label="--resume"
    )
    sequence, status, cursor, counters, prefix_sha256 = (
        _validate_composite_checkpoint(
            manifest.get("checkpoint"),
            sample_count=len(data),
            target=run_contract["target"],
            source_row_count=len(handles),
        )
    )
    run_sha256 = run_contract["run_contract_sha256"]
    samples_by_ordinal: Dict[int, tuple[Dict[str, Any], Dict[str, Any]]] = {}
    bound_dedupe_keys: set[str] = set()
    previous_ordinal = -1
    for index, sample in enumerate(data):
        if set(sample) != COMPOSITE_SAMPLE_FIELDS:
            raise ValueError(
                f"--resume sample[{index}] fields must be exactly "
                + ", ".join(sorted(COMPOSITE_SAMPLE_FIELDS))
            )
        attempts = sample.get("attempts")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts != 1:
            raise ValueError(f"--resume sample[{index}] attempts must be integer 1")
        binding = sample.get("admission_source")
        if not isinstance(binding, dict):
            raise ValueError(
                f"--resume sample[{index}] lacks composite source binding"
            )
        if set(binding) != COMPOSITE_SAMPLE_BINDING_FIELDS:
            raise ValueError(
                f"--resume sample[{index}] source-binding fields must be exactly "
                + ", ".join(sorted(COMPOSITE_SAMPLE_BINDING_FIELDS))
            )
        if binding.get("schema") != COMPOSITE_SAMPLE_BINDING_SCHEMA:
            raise ValueError(
                f"--resume sample[{index}] source-binding schema is incompatible"
            )
        if binding.get("run_contract_sha256") != run_sha256:
            raise ValueError(
                f"--resume sample[{index}] source binding has wrong run contract"
            )
        ordinal = binding.get("source_ordinal")
        if (
            isinstance(ordinal, bool)
            or not isinstance(ordinal, int)
            or not 0 <= ordinal < cursor
            or ordinal in samples_by_ordinal
            or ordinal <= previous_ordinal
        ):
            raise ValueError(
                f"--resume sample[{index}] source ordinal is invalid or duplicated"
            )
        source_key = binding.get("source_sample_key")
        post_merge_key = binding.get("post_merge_sample_key")
        if (
            not _valid_sha256(source_key)
            or not _valid_sha256(post_merge_key)
            or source_key in bound_dedupe_keys
            or post_merge_key in bound_dedupe_keys
        ):
            raise ValueError(
                f"--resume sample[{index}] source keys are invalid or duplicated"
            )
        bound_dedupe_keys.update((source_key, post_merge_key))
        samples_by_ordinal[ordinal] = (sample, binding)
        previous_ordinal = ordinal

    observed_prefix = EMPTY_SOURCE_PREFIX_SHA256
    matched = 0
    for expected_ordinal, handle in enumerate(handles[:cursor]):
        origin, row = materialize_composite_candidate_row(snapshot, handle)
        if origin.get("ordinal") != expected_ordinal:
            raise ValueError("composite row ordering is not contiguous")
        observed_prefix = _extend_source_prefix(observed_prefix, origin)
        admitted = samples_by_ordinal.get(expected_ordinal)
        if admitted is None:
            continue
        sample, binding = admitted
        quad, source_key, canonical_key, _ = _prepare_composite_candidate(row)
        if not (
            binding.get("origin") == origin
            and binding.get("source_row_sha256") == origin.get("row_sha256")
            and binding.get("source_sample_key") == source_key
            and binding.get("post_merge_sample_key") == canonical_key
            and item_quad(sample) == quad
        ):
            raise ValueError(
                f"--resume sample at source ordinal {expected_ordinal} "
                "does not match its sealed candidate"
            )
        matched += 1
    if matched != len(data) or observed_prefix != prefix_sha256:
        raise ValueError("--resume source prefix or admitted-row mapping is invalid")
    return data, sequence, status, cursor, counters, prefix_sha256


def _replay_composite_resume_prefix(
    samples: Iterable[Mapping[str, Any]],
    *,
    snapshot: Any,
    handles: Tuple[Any, ...],
    cursor: int,
    expected_counters: Mapping[str, Any],
    expected_prefix_sha256: str,
    verifier: Any,
    verdict_environment_sha256: str,
    workers: int = 1,
    run_contract_sha256: Optional[str] = None,
    executor: Any = None,
) -> int:
    """Rebuild every processed resume decision under the bound current oracle.

    Envelope hashes are unkeyed.  A same-user rewrite could otherwise advance
    the cursor and counters over candidates that were never checked.  Replay
    reconstructs merge failures, dedupe skips, admits, rejects, counters, and
    the source-prefix digest before terminal return or any new admission.
    """
    samples_by_ordinal: Dict[int, tuple[int, Mapping[str, Any]]] = {}
    for index, persisted in enumerate(samples):
        binding = persisted["admission_source"]
        samples_by_ordinal[binding["source_ordinal"]] = (index, persisted)

    replay_counters = _new_composite_counters()
    replay_prefix = EMPTY_SOURCE_PREFIX_SHA256
    seen: set[str] = set()
    replayed_sample_ordinals: set[int] = set()

    if run_contract_sha256 is None:
        # Compatibility for focused direct-call tests; production always binds it.
        run_contract_sha256 = "0" * 64

    batches = _ordered_composite_batches(
        snapshot=snapshot,
        handles=handles,
        start=0,
        stop=cursor,
        seen=seen,
        workers=workers,
        run_contract_sha256=run_contract_sha256,
        verifier=verifier,
        verdict_environment_sha256=verdict_environment_sha256,
        executor=executor,
    )
    for decision in (
        decision
        for batch in batches
        for decision in batch
    ):
        expected_ordinal = decision["ordinal"]
        origin = decision["origin"]
        replay_prefix = _extend_source_prefix(replay_prefix, origin)
        replay_counters["processed"] += 1
        persisted_entry = samples_by_ordinal.get(expected_ordinal)

        if decision["decision"] == "merge_failure":
            replay_counters["merge_failures"] += 1
            if persisted_entry is not None:
                raise ValueError(
                    f"--resume source ordinal {expected_ordinal} is now a merge "
                    "failure but has a persisted admitted sample"
                )
            continue

        if decision["decision"] == "skip":
            replay_counters["skipped_existing"] += 1
            if persisted_entry is not None:
                raise ValueError(
                    f"--resume source ordinal {expected_ordinal} is now a dedupe "
                    "skip but has a persisted admitted sample"
                )
            continue

        quad = decision["quad"]
        source_key = decision["source_key"]
        canonical_key = decision["canonical_key"]
        replay_counters["checked"] += 1
        admission = decision["admission"]
        admitted, verification = _validate_admission_result(
            admission, sample_key=source_key
        )

        if not admitted:
            if persisted_entry is not None:
                raise ValueError(
                    f"--resume source ordinal {expected_ordinal} failed current "
                    "oracle revalidation but has a persisted admitted sample"
                )
            kind = failure_kind(admission) or "rejected_unknown"
            rejected = replay_counters["rejected"]
            rejected[kind] = rejected.get(kind, 0) + 1
            continue

        if persisted_entry is None:
            raise ValueError(
                f"--resume replay admits unpersisted source ordinal "
                f"{expected_ordinal}"
            )
        index, persisted = persisted_entry
        replayed_sample_ordinals.add(expected_ordinal)
        replay_counters["admitted"] += 1
        replay_counters["difficulty_stamped"] += 1
        seen.update((source_key, canonical_key))

        current_verification = carry_spec_markers(verification, admission)
        persisted_evidence = _normalized_composite_verification(
            persisted.get("verification"),
            label=f"--resume sample[{index}] persisted verification",
        )
        current_verification = _normalized_composite_verification(
            current_verification,
            label=f"--resume sample[{index}] current verification",
        )
        if persisted_evidence != current_verification:
            raise ValueError(
                f"--resume sample[{index}] verification differs from current "
                "oracle evidence"
            )

        derived = {
            "quadruplet": json.loads(
                _canonical_json_bytes(quad).decode("utf-8")
            ),
            "verified": True,
            "verification": current_verification,
            "attempts": 1,
        }
        try:
            stamp_sample_with_difficulty(derived)
        except Exception as exc:
            raise RuntimeError(
                f"--resume sample[{index}] difficulty derivation failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if persisted.get("difficulty") != derived.get("difficulty"):
            raise ValueError(
                f"--resume sample[{index}] difficulty differs from current "
                "oracle-derived stamp"
            )

    if replayed_sample_ordinals != set(samples_by_ordinal):
        raise ValueError("--resume persisted admitted sample was not replayed")
    if replay_prefix != expected_prefix_sha256:
        raise ValueError("--resume replayed source-prefix digest differs")
    if replay_counters != expected_counters:
        raise ValueError("--resume replayed checkpoint counters differ")
    return cursor


def _normalized_composite_verification(
    verification: Any,
    *,
    label: str,
) -> Dict[str, Any]:
    """Return deterministic evidence after validating per-run proof fields."""
    if not isinstance(verification, dict):
        raise ValueError(f"{label} must be an object")
    nonce = verification.get("_completion_nonce")
    if not (
        isinstance(nonce, str)
        and len(nonce) == 32
        and all(character in "0123456789abcdef" for character in nonce)
    ):
        raise ValueError(
            f"{label} _completion_nonce must be 32 lowercase hex characters"
        )
    deterministic = dict(verification)
    deterministic.pop("_completion_nonce")
    return json.loads(_canonical_json_bytes(deterministic).decode("utf-8"))


def _composite_seen_keys(samples: Iterable[Mapping[str, Any]]) -> set[str]:
    """Rebuild both pre-merge and persisted dedupe domains on resume."""
    seen: set[str] = set()
    for sample in samples:
        seen.add(sample_key_from_quad(item_quad(dict(sample))))
        binding = sample.get("admission_source")
        if isinstance(binding, dict):
            for field in ("source_sample_key", "post_merge_sample_key"):
                value = binding.get(field)
                if _valid_sha256(value):
                    seen.add(value)
    return seen


def _build_composite_checkpoint(
    *,
    sequence: int,
    status: str,
    cursor: int,
    prefix_sha256: str,
    counters: Mapping[str, Any],
    sample_count: int,
) -> Dict[str, Any]:
    return _self_hashed(
        {
            "schema": COMPOSITE_ADMISSION_CHECKPOINT_SCHEMA,
            "sequence": sequence,
            "status": status,
            "next_source_ordinal": cursor,
            "processed_prefix_sha256": prefix_sha256,
            "final_count": sample_count,
            "counters": dict(counters),
        },
        "checkpoint_sha256",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate raw output/*.jsonl candidates into a worker dataset."
    )
    start_mode = parser.add_mutually_exclusive_group(required=True)
    start_mode.add_argument(
        "--seed",
        help="Existing verified JSON array used as the starting dataset.",
    )
    start_mode.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "Start from an empty dataset. --out must not already exist, "
            "including as a symlink."
        ),
    )
    start_mode.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the existing --out dataset; --out must be a real file.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Worker verified JSON array to write.",
    )
    source_mode = parser.add_mutually_exclusive_group(required=True)
    source_mode.add_argument(
        "--source",
        action="append",
        help=(
            "Legacy JSONL source file or glob. Repeatable; not valid for "
            "manifest-bound replacement admission."
        ),
    )
    source_mode.add_argument(
        "--generation-root",
        action="append",
        help=(
            "Complete per-family generation root. Repeat for every current "
            "strict-C family; enables manifest-bound fresh/resume admission."
        ),
    )
    expected_rows_mode = parser.add_mutually_exclusive_group()
    expected_rows_mode.add_argument(
        "--expected-rows-per-family",
        type=int,
        help=(
            "Required completed-row count for every --generation-root; "
            "binds the all-family sweep completeness contract."
        ),
    )
    expected_rows_mode.add_argument(
        "--expected-family-rows",
        action="append",
        type=_parse_expected_family_row,
        metavar="INDEX=ROWS",
        help=(
            "Exact completed-row count for one current family. Repeat once "
            "per family; mutually exclusive with --expected-rows-per-family."
        ),
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="fnmatch pattern for source paths to skip. Repeatable.",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=0,
        help="Stop once the output dataset reaches this count. 0 = no target.",
    )
    parser.add_argument(
        "--require-target",
        action="store_true",
        help=(
            "Require --target > 0 and return nonzero if the run ends below "
            "that final dataset count."
        ),
    )
    parser.add_argument(
        "--max-new",
        type=int,
        default=None,
        help=(
            "Maximum newly admitted samples this run. Legacy mode defaults "
            "to 100; composite mode defaults to the full required target so "
            "routine resumes do not re-oracle prefixes quadratically."
        ),
    )
    parser.add_argument(
        "--container-image",
        default=os.getenv("STRICT_C_SANDBOX_IMAGE", DEFAULT_CONTAINER_IMAGE),
    )
    parser.add_argument("--exec-timeout", type=int, default=5)
    parser.add_argument("--docker-timeout", type=int, default=60)
    parser.add_argument("--exec-cpus", default="1")
    parser.add_argument("--exec-memory", default="256m")
    parser.add_argument("--audit-log", help="Append JSONL admission events here.")
    parser.add_argument(
        "--skip-reject-log",
        action="append",
        default=[],
        help=(
            "Previous audit JSONL file or glob whose rejected candidate "
            "fingerprints should be skipped. Repeatable."
        ),
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Atomically save after this many new admissions.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Composite-only verifier process count. Results always commit in "
            "source order; default 1 preserves serial admission."
        ),
    )
    parser.add_argument(
        "--host",
        action="store_true",
        help=(
            "Run the gate on the HOST (container_mode=False) instead of Docker. Use ONLY "
            "for TRUSTED, deterministic candidates (e.g. the forged output/ families): the "
            "verdict is identical to the container by policy, but host avoids per-exec "
            "container startup. Untrusted LLM output must keep the Docker sandbox "
            "(omit this flag)."
        ),
    )
    args = parser.parse_args()
    if args.require_target and args.target <= 0:
        parser.error("--require-target requires --target greater than zero")

    seed_path = Path(args.seed) if args.seed is not None else None
    out_path = Path(args.out)
    if args.generation_root:
        try:
            _validate_composite_cli_args(args)
            generation_roots = [Path(root) for root in args.generation_root]
            _validate_generation_transaction_paths(
                generation_roots, out_path, args.audit_log
            )
            _validate_composite_scratch_path(generation_roots, out_path)
        except ValueError as exc:
            parser.error(str(exc))
        from strict_c_admission_envelope import admission_destination_transaction

        with admission_destination_transaction(out_path) as destination:
            return _main_composite_locked(
                args,
                out_path,
                generation_roots=generation_roots,
                destination=destination,
            )

    if args.expected_rows_per_family is not None or args.expected_family_rows is not None:
        parser.error(
            "--expected-rows-per-family/--expected-family-rows require "
            "--generation-root"
        )
    if args.workers != 1:
        parser.error("--workers values other than 1 require --generation-root")

    sources = apply_excludes(expand_sources(args.source), args.exclude)
    _validate_transaction_paths(
        seed_path, out_path, sources, args.audit_log
    )
    with verified_dataset_transaction_lock(out_path):
        return _main_locked(args, seed_path, out_path, sources=sources)


def _main_composite_locked(
    args: Any,
    out_path: Path,
    *,
    generation_roots: List[Path],
    destination: Any,
) -> int:
    """Admit one exact all-family generation snapshot into a bound envelope."""
    from strict_c_admission_envelope import build_admission_envelope
    from strict_c_generation_admission import (
        assert_composite_snapshot_current,
        composite_generation_admission_snapshot,
        composite_snapshot_provenance,
        iter_composite_candidate_rows,
    )

    expected_rows_by_family = _validate_composite_cli_args(args)
    _validate_generation_transaction_paths(
        generation_roots, out_path, getattr(args, "audit_log", None)
    )
    _validate_composite_scratch_path(generation_roots, out_path)
    fresh = bool(args.fresh)
    if fresh:
        _require_new_output_absent(out_path, mode="--fresh")
        bound = None
    else:
        bound = destination.load_existing()

    with composite_generation_admission_snapshot(
        generation_roots,
        expected_rows_by_family=expected_rows_by_family,
    ) as snapshot:
        provenance = composite_snapshot_provenance(snapshot)
        handles = tuple(iter_composite_candidate_rows(snapshot))
        if provenance.get("row_count") != len(handles):
            raise ValueError("composite provenance row count is inconsistent")
        (
            verifier,
            verifier_policy,
            verifier_policy_sha256,
            verdict_environment_sha256,
        ) = _build_composite_verifier(args)
        run_contract = _build_composite_run_contract(
            args=args,
            out_path=out_path,
            composite_provenance=provenance,
            policy_payload=verifier_policy,
            policy_sha256=verifier_policy_sha256,
            verdict_environment_sha256=verdict_environment_sha256,
        )
        if fresh:
            data: List[Dict[str, Any]] = []
            sequence = 0
            status = "active" if handles else "source_exhausted_below_target"
            cursor = 0
            counters = _new_composite_counters()
            prefix_sha256 = EMPTY_SOURCE_PREFIX_SHA256
            resume_reverified = 0
        else:
            (
                data,
                sequence,
                status,
                cursor,
                counters,
                prefix_sha256,
            ) = _restore_composite_resume(
                bound=bound,
                snapshot=snapshot,
                handles=handles,
                run_contract=run_contract,
            )
            resume_reverified = 0

        assert_composite_snapshot_current(snapshot, boundary="before admission")
        _assert_composite_policy_current(
            verifier,
            expected_payload=verifier_policy,
            expected_sha256=verifier_policy_sha256,
        )
        _assert_verdict_environment_current(verdict_environment_sha256)
        _assert_admission_source_current(run_contract)
        workers = getattr(args, "workers", 1)
        worker_config = None
        if workers > 1:
            worker_config = _composite_worker_config(
                args,
                verifier=verifier,
                policy_payload=verifier_policy,
                policy_sha256=verifier_policy_sha256,
                verdict_environment_sha256=verdict_environment_sha256,
                run_contract=run_contract,
            )
        if not fresh:
            resume_executor = (
                _create_composite_executor(workers, worker_config)
                if worker_config is not None
                else None
            )
            replay_failed = True
            try:
                resume_reverified = _replay_composite_resume_prefix(
                    data,
                    snapshot=snapshot,
                    handles=handles,
                    cursor=cursor,
                    expected_counters=counters,
                    expected_prefix_sha256=prefix_sha256,
                    verifier=verifier,
                    verdict_environment_sha256=verdict_environment_sha256,
                    workers=workers,
                    run_contract_sha256=run_contract["run_contract_sha256"],
                    executor=resume_executor,
                )
                replay_failed = False
            finally:
                if resume_executor is not None:
                    if replay_failed:
                        _terminate_composite_executor(resume_executor)
                    else:
                        resume_executor.shutdown(wait=True, cancel_futures=True)
            assert_composite_snapshot_current(
                snapshot, boundary="after resume revalidation"
            )
            _assert_composite_policy_current(
                verifier,
                expected_payload=verifier_policy,
                expected_sha256=verifier_policy_sha256,
            )
            _assert_admission_source_current(run_contract)

        if not fresh and status in {
            "target_reached",
            "source_exhausted_below_target",
        }:
            if bound is None:
                raise RuntimeError("resume terminal state lacks destination binding")
            destination.assert_existing_current(bound)
            summary = {
                "out": str(out_path),
                "source": "composite_generation_snapshot",
                "source_rows": len(handles),
                "final_count": len(data),
                "new_admitted": 0,
                "required_target": args.target,
                "status": status,
                "target_reached": status == "target_reached",
                "resume_reverified": resume_reverified,
            }
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0 if status == "target_reached" else 2

        seen = _composite_seen_keys(data)
        requested_max_new = getattr(args, "max_new", None)
        max_new = (
            0
            if requested_max_new is None
            else max(int(requested_max_new), 0)
        )
        save_every = _effective_composite_save_every(
            getattr(args, "save_every", 0), args.target
        )
        new_admitted = 0
        invocation_checked = 0
        invocation_skipped = 0
        invocation_merge_failures = 0
        last_published_cursor = cursor
        last_published_status = status if bound is not None else None
        audit_handle = None
        if getattr(args, "audit_log", None):
            audit_handle = open_disjoint_append_log(
                args.audit_log,
                protected_paths=[out_path, *generation_roots],
            )

        def current_status() -> str:
            if len(data) >= args.target:
                return "target_reached"
            if cursor == len(handles):
                return "source_exhausted_below_target"
            return "active"

        def publish_checkpoint(checkpoint_status: str) -> None:
            nonlocal bound, sequence
            nonlocal last_published_cursor, last_published_status
            assert_composite_snapshot_current(
                snapshot, boundary="before destination publication"
            )
            _assert_composite_policy_current(
                verifier,
                expected_payload=verifier_policy,
                expected_sha256=verifier_policy_sha256,
            )
            _assert_verdict_environment_current(verdict_environment_sha256)
            _assert_admission_source_current(run_contract)
            next_sequence = sequence + 1
            checkpoint = _build_composite_checkpoint(
                sequence=next_sequence,
                status=checkpoint_status,
                cursor=cursor,
                prefix_sha256=prefix_sha256,
                counters=counters,
                sample_count=len(data),
            )
            manifest = {
                "schema": COMPOSITE_ADMISSION_MANIFEST_SCHEMA,
                "run_contract": run_contract,
                "checkpoint": checkpoint,
            }
            envelope = build_admission_envelope(data, manifest)
            if bound is None:
                destination.publish_fresh(envelope)
            else:
                destination.publish_resume(envelope, expected=bound)
            bound = destination.load_existing()
            sequence = next_sequence
            last_published_cursor = cursor
            last_published_status = checkpoint_status

        admission_executor = (
            _create_composite_executor(workers, worker_config)
            if worker_config is not None
            else None
        )
        admission_failed = True
        try:
            batches = _ordered_composite_batches(
                snapshot=snapshot,
                handles=handles,
                start=cursor,
                stop=len(handles),
                seen=seen,
                workers=workers,
                run_contract_sha256=run_contract["run_contract_sha256"],
                verifier=verifier,
                verdict_environment_sha256=verdict_environment_sha256,
                executor=admission_executor,
            )
            for batch in batches:
                stop_after_batch = False
                for decision in batch:
                    if len(data) >= args.target or (
                        max_new and new_admitted >= max_new
                    ):
                        stop_after_batch = True
                        break
                    expected_ordinal = decision["ordinal"]
                    origin = decision["origin"]
                    prefix_sha256 = _extend_source_prefix(prefix_sha256, origin)
                    cursor = expected_ordinal + 1
                    counters["processed"] += 1

                    if decision["decision"] == "merge_failure":
                        counters["merge_failures"] += 1
                        invocation_merge_failures += 1
                        record_admit_outcome(
                            is_multi_test=True,
                            admitted=False,
                            failure_kind="merge_failure",
                        )
                        print(
                            f"[MERGE_FAIL] source_ordinal={expected_ordinal}: "
                            f"{decision['error']}",
                            file=sys.stderr,
                        )
                        continue
                    if decision["decision"] == "skip":
                        counters["skipped_existing"] += 1
                        invocation_skipped += 1
                        continue

                    quad = decision["quad"]
                    source_key = decision["source_key"]
                    canonical_key = decision["canonical_key"]
                    is_multi_test = decision["is_multi_test"]
                    counters["checked"] += 1
                    invocation_checked += 1
                    admission = decision["admission"]
                    admitted_verdict, admission_verification = (
                        _validate_admission_result(
                            admission, sample_key=source_key
                        )
                    )
                    kind = failure_kind(admission)
                    record_admit_outcome(
                        is_multi_test=is_multi_test,
                        admitted=admitted_verdict,
                        failure_kind=kind,
                    )
                    event = {
                        "source": origin,
                        "sample_key": source_key,
                        "post_merge_sample_key": canonical_key,
                        "admitted": admitted_verdict,
                        "failure_kind": kind,
                        "topic": quad.get("topic"),
                    }
                    if admitted_verdict:
                        row_sha256 = origin.get("row_sha256")
                        if not _valid_sha256(row_sha256):
                            raise ValueError("composite row origin has malformed SHA-256")
                        persisted_verification = carry_spec_markers(
                            admission_verification, admission
                        )
                        _normalized_composite_verification(
                            persisted_verification,
                            label=(
                                "composite admitted verification for "
                                f"source_ordinal={expected_ordinal}"
                            ),
                        )
                        sample = {
                            "quadruplet": quad,
                            "verified": True,
                            "verification": persisted_verification,
                            "attempts": 1,
                            "admission_source": {
                                "schema": COMPOSITE_SAMPLE_BINDING_SCHEMA,
                                "run_contract_sha256": run_contract[
                                    "run_contract_sha256"
                                ],
                                "source_ordinal": expected_ordinal,
                                "source_row_sha256": row_sha256,
                                "source_sample_key": source_key,
                                "post_merge_sample_key": canonical_key,
                                "origin": origin,
                            },
                        }
                        try:
                            stamp_sample_with_difficulty(sample)
                        except Exception as exc:
                            raise RuntimeError(
                                "composite difficulty derivation failed closed for "
                                f"source_ordinal={expected_ordinal}: "
                                f"{type(exc).__name__}: {exc}"
                            ) from exc
                        counters["difficulty_stamped"] += 1
                        data.append(sample)
                        seen.add(source_key)
                        seen.add(canonical_key)
                        counters["admitted"] += 1
                        new_admitted += 1
                        print(
                            f"[ADMITTED] {len(data)} total (+{new_admitted}) "
                            f"source_ordinal={expected_ordinal} "
                            f"{str(quad.get('topic'))[:80]}",
                            flush=True,
                        )
                    else:
                        rejected_kind = kind or "rejected_unknown"
                        rejected = counters["rejected"]
                        rejected[rejected_kind] = rejected.get(rejected_kind, 0) + 1
                        print(
                            f"[rejected:{rejected_kind}] "
                            f"source_ordinal={expected_ordinal} "
                            f"{str(quad.get('topic'))[:80]}",
                            flush=True,
                        )
                    if audit_handle is not None:
                        audit_handle.write(json.dumps(event, sort_keys=True) + "\n")
                        audit_handle.flush()
                    if (
                        save_every
                        and admitted_verdict
                        and new_admitted
                        and new_admitted % save_every == 0
                    ):
                        # Whole speculative window drained before this loop;
                        # retain serial per-admit checkpoint cadence exactly.
                        publish_checkpoint(current_status())
                if stop_after_batch or len(data) >= args.target or (
                    max_new and new_admitted >= max_new
                ):
                    break
            admission_failed = False
        finally:
            if audit_handle is not None:
                audit_handle.close()
            if admission_executor is not None:
                if admission_failed:
                    _terminate_composite_executor(admission_executor)
                else:
                    admission_executor.shutdown(wait=True, cancel_futures=True)

        status = current_status()
        if (
            bound is None
            or last_published_cursor != cursor
            or last_published_status != status
        ):
            publish_checkpoint(status)
        emit_summary_to(sys.stderr)
        summary = {
            "out": str(out_path),
            "source": "composite_generation_snapshot",
            "source_rows": len(handles),
            "next_source_ordinal": cursor,
            "final_count": len(data),
            "new_admitted": new_admitted,
            "resume_reverified": resume_reverified,
            "checked": invocation_checked,
            "skipped_existing": invocation_skipped,
            "merge_failures": invocation_merge_failures,
            "effective_save_every": save_every,
            "required_target": args.target,
            "status": status,
            "target_reached": status == "target_reached",
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        if status != "target_reached":
            print(
                f"ERROR: required target {args.target} not reached; "
                f"final dataset count is {len(data)}",
                file=sys.stderr,
            )
            return 2
        return 0


def _main_locked(
    args,
    seed_path: Optional[Path],
    out_path: Path,
    *,
    sources: Optional[List[Path]] = None,
) -> int:
    """Run one complete admission transaction while the destination is locked."""
    if sources is None:
        sources = apply_excludes(expand_sources(args.source), args.exclude)
    _validate_transaction_paths(
        seed_path, out_path, sources, args.audit_log
    )
    fresh = bool(getattr(args, "fresh", False))
    resume = bool(getattr(args, "resume", False))
    if fresh and resume:
        raise ValueError("--fresh and --resume are mutually exclusive")
    if fresh:
        if seed_path is not None:
            raise ValueError("--fresh and --seed are mutually exclusive")
        _require_new_output_absent(out_path, mode="--fresh")
        data: List[Dict[str, Any]] = []
    elif resume:
        if seed_path is not None:
            raise ValueError("--resume and --seed are mutually exclusive")
        try:
            output_stat = os.lstat(out_path)
        except FileNotFoundError as exc:
            raise ValueError(
                f"--resume requires an existing --out dataset: {out_path}"
            ) from exc
        if not stat.S_ISREG(output_stat.st_mode):
            raise ValueError(
                f"--resume requires --out to be a real regular file: {out_path}"
            )
        data = _validate_existing_verified_samples(
            load_dataset(out_path), source_label="--resume"
        )
    else:
        if seed_path is None:
            raise ValueError("one of --seed, --fresh, or --resume is required")
        if not seed_path.is_file():
            raise ValueError(
                f"--seed must name an existing verified dataset: {seed_path}"
            )
        _require_new_output_absent(out_path, mode="--seed")
        data = _validate_existing_verified_samples(
            load_dataset(seed_path), source_label="--seed"
        )

    require_target = bool(getattr(args, "require_target", False))
    if require_target and args.target <= 0:
        raise ValueError("--require-target requires --target greater than zero")
    seen = {sample_key_from_quad(item_quad(item)) for item in data}
    known_bad = load_rejected_keys(args.skip_reject_log)

    target = args.target if args.target > 0 else None
    max_new = max(100 if args.max_new is None else args.max_new, 0)
    verifier = VerificationEngine(
        container_mode=not args.host,
        container_image=args.container_image,
        exec_memory=args.exec_memory,
        require_distinct_outputs=True,
    )
    if args.host:
        print("WARNING: --host runs candidates on the host toolchain, where F6 forced-edge "
              "detection is log-suppression-defeatable (the sample can unlink/chmod its own "
              "UBSan log). Safe only for trusted, deterministic candidates; model-generated "
              "output/*.jsonl under --host voids the F6 soundness guarantee.", flush=True)

    admitted = 0
    checked = 0
    skipped = 0
    skipped_known_bad = 0
    rejected: Dict[str, int] = {}
    # Phase 1b axis-C admission-stamping telemetry (per never-silent discipline +
    # feedback_empirical_pin_per_adoption: track stamping success-vs-failure rates
    # so a silently-broken stamp doesn't degrade the curriculum signal undetected).
    difficulty_stamped = 0
    difficulty_stamp_errors = 0
    audit_handle = None
    if args.audit_log:
        protected_paths = [out_path, *sources]
        if seed_path is not None:
            protected_paths.insert(0, seed_path)
        audit_handle = open_disjoint_append_log(
            args.audit_log, protected_paths=protected_paths
        )

    try:
        for path, lineno, row in iter_round_robin_jsonl(sources):
            if target is not None and len(data) >= target:
                break
            if max_new and admitted >= max_new:
                break
            quad = clean_candidate(row)
            key = sample_key_from_quad(quad)
            if key in seen:
                skipped += 1
                continue
            if key in known_bad:
                skipped_known_bad += 1
                continue
            checked += 1
            # Phase 1c axis-A multi-test routing: if the family emitted tests[]
            # (gen_tests attribute attached), merge the spec-derived testpoints
            # into the testbench BEFORE admit_c_quad sees it. Engine sees one
            # testbench either way (Option A — no engine change); merged path
            # just exposes more discrimination signal to the existing S1 floor.
            # Per c-strict's binding: merge is -Werror-clean by construction
            # (assert lines only, no local declarations). Per sp's contract:
            # negatives are skipped at merge time (axis B storage gate).
            tests = quad.get("tests")
            # Per codex T01:30Z via lead T01:30Z relay: pre-fix `bool(tests)`
            # accepted ANY truthy `tests` payload (dict/str/int), then
            # merge_tests_into_testbench(base_tb, tests) could CRASH (mid-run)
            # on a non-list rather than counting as a merge_failure drop.
            # Validate tests is list (or None) before merge attempt — non-list
            # malformed payloads become merge_failure drops.
            if tests is not None and not isinstance(tests, list):
                print(
                    f"[MERGE_FAIL] sample_key={key[:12]} family={quad.get('topic', '?')!r}: "
                    f"malformed 'tests' payload type={type(tests).__name__} "
                    f"(per codex T01:30Z via lead relay; non-list tests must not "
                    f"crash admission)",
                    file=sys.stderr,
                )
                record_admit_outcome(is_multi_test=True, admitted=False,
                                     failure_kind="merge_failure")
                skipped += 1
                continue
            is_multi_test = bool(tests)
            if is_multi_test:
                try:
                    # Per sp T09:50Z 58th-pass Pass E C3 CRITICAL (Tier 1b):
                    # pre-fix `quad["testbench"]` bracket-access KeyErrored on
                    # JSONL rows omitting the field. Defensive .get() then
                    # validate non-None before merge.
                    base_tb = quad.get("testbench")
                    if base_tb is None:
                        raise ValueError(
                            f"sample_key={key[:12]}: missing 'testbench' field "
                            f"(Pass E C3 CRITICAL Tier 1b; sp 58th)")
                    merged_tb = merge_tests_into_testbench(base_tb, tests)
                    # Per sp T09:50Z 58th-pass Pass E H2 (Tier 1c): pre-fix
                    # merged_tb assignment had no return-shape validation;
                    # corrupted return would flow to admit_c_quad as a bad
                    # testbench. Validate non-None + str type at boundary.
                    if merged_tb is None or not isinstance(merged_tb, str):
                        raise ValueError(
                            f"merge_tests_into_testbench returned "
                            f"{type(merged_tb).__name__}; expected str "
                            f"(Pass E H2 Tier 1c; sp 58th)")
                    quad = {**quad, "testbench": merged_tb}
                except (ValueError, TypeError) as merge_err:
                    # Merge failure is producer-side bug — surface clearly + skip
                    # this sample. Counts as "rejected_other" in bucket telemetry
                    # so the operator can see merge failures separately from
                    # admission rejections.
                    print(
                        f"[MERGE_FAIL] sample_key={key[:12]} family={quad.get('topic', '?')!r}: {merge_err}",
                        file=sys.stderr,
                    )
                    record_admit_outcome(is_multi_test=True, admitted=False,
                                         failure_kind="merge_failure")
                    skipped += 1
                    continue
            # codex sample-gen audit (net-new MED): dedupe on the POST-merge (canonical) key too. The
            # pre-merge `key` check above cannot catch a resumed multi-test row, because `seen` is seeded
            # (main) from PERSISTED samples whose testbench is already merged -> their key is the canonical
            # (post-merge) key, which the pre-merge key never equals. Without this, the same multi-test
            # source row is re-admitted on every resume. For single-test rows canonical_key == key (no-op).
            canonical_key = sample_key_from_quad(quad)
            if canonical_key != key and canonical_key in seen:
                skipped += 1
                continue
            adm = admit_c_quad(verifier, quad, require_citation=True)
            admitted_verdict, adm_verification = _validate_admission_result(
                adm, sample_key=key
            )
            record_admit_outcome(
                is_multi_test=is_multi_test,
                admitted=admitted_verdict,
                failure_kind=failure_kind(adm),
            )
            event = {
                "path": str(path),
                "line": lineno,
                "sample_key": key,
                "admitted": admitted_verdict,
                "failure_kind": failure_kind(adm),
                "topic": quad.get("topic"),
            }
            if admitted_verdict:
                sample = {
                    "quadruplet": quad,
                    "verified": True,
                    # H6 seam-fix: carry spec_evidence + spec_judge_verdict into the persisted verification.
                    "verification": carry_spec_markers(adm_verification, adm),
                    "attempts": 1,
                }
                # Phase 1b axis-C admission stamping per I-5 (c-strict T22:54Z):
                # difficulty derived from sample's verified properties at admission
                # (SSOT, not producer-claimed). Per I-4 (lead T22:55Z): difficulty
                # is training-CONTROL channel, never CONTENT — stamp_sample_with_
                # difficulty MUST NOT modify the quadruplet (verified by
                # test_difficulty_stamp_does_not_modify_quadruplet).
                # LOUD-counted on failure per the never-silent discipline; an admit
                # that succeeds but difficulty-stamping fails is still admitted
                # (difficulty defaults to alpha_diff=0 = no curriculum signal lost).
                try:
                    stamp_sample_with_difficulty(sample)
                    difficulty_stamped += 1
                except Exception as exc:
                    difficulty_stamp_errors += 1
                    print(
                        f"[DIFFICULTY_STAMP_ERROR] sample_key={key[:12]}: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                data.append(sample)
                seen.add(key)
                seen.add(canonical_key)   # codex net-new MED: also register the post-merge key (resume dedup)
                admitted += 1
                print(
                    f"[ADMITTED] {len(data)} total (+{admitted}) "
                    f"{path.name}:{lineno} {str(quad.get('topic'))[:80]}",
                    flush=True,
                )
                if args.save_every > 0 and admitted % args.save_every == 0:
                    write_dataset_atomic(out_path, data)
            else:
                kind = event["failure_kind"] or "rejected_unknown"
                rejected[kind] = rejected.get(kind, 0) + 1
                print(
                    f"[rejected:{kind}] {path.name}:{lineno} "
                    f"{str(quad.get('topic'))[:80]}",
                    flush=True,
                )
            if audit_handle is not None:
                audit_handle.write(json.dumps(event, sort_keys=True) + "\n")
                audit_handle.flush()
    finally:
        if audit_handle is not None:
            audit_handle.close()

    # Phase 1c sp's augmentation: emit bucket-counter summary at end-of-run so
    # operator sees the multi-test vs single-test routing's empirical behavior
    # (admit rates per route + inconclusive-rejection rate as iter-2 partial-
    # admit signal). Stderr per the divergence_alarm convention.
    emit_summary_to(sys.stderr)

    # Phase 1b axis-C admission-stamping telemetry. LOUD per the never-silent
    # discipline + feedback_empirical_pin_per_adoption: a silent stamping
    # failure would degrade the curriculum signal (alpha_diff=0 default
    # currently masks this; future enabling would expose unstamped samples
    # as no-signal contributions). The operator should see the rate.
    if difficulty_stamped or difficulty_stamp_errors:
        total = difficulty_stamped + difficulty_stamp_errors
        error_pct = (difficulty_stamp_errors / total * 100) if total else 0
        print(
            f"[axis-C] difficulty-stamped: {difficulty_stamped} OK, "
            f"{difficulty_stamp_errors} errored ({error_pct:.1f}%); "
            f"per I-5 derive-from-properties SSOT at admission.",
            file=sys.stderr,
        )

    write_dataset_atomic(out_path, data)
    summary = {
        "out": str(out_path),
        "sources": len(sources),
        "final_count": len(data),
        "new_admitted": admitted,
        "checked": checked,
        "skipped_existing": skipped,
        "skipped_known_bad": skipped_known_bad,
        "rejected": rejected,
        "difficulty_stamped": difficulty_stamped,
        "difficulty_stamp_errors": difficulty_stamp_errors,
    }
    target_reached = target is not None and len(data) >= target
    if require_target:
        summary.update(
            {
                "required_target": target,
                "status": (
                    "target_reached" if target_reached else "target_not_reached"
                ),
                "target_reached": target_reached,
            }
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if require_target and not target_reached:
        print(
            f"ERROR: required target {target} not reached; "
            f"final dataset count is {len(data)}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

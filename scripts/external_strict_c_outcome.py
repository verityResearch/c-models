"""Pre-treatment selection contract for the fresh Strict-C outcome packet."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Any

from external_strict_c_benchmark import (
    canonical_json_bytes,
    canonical_sha256,
    extract_upstream_vectors,
    publish_json_exclusive,
    read_json_file,
    read_training_corpus,
    snapshot_repo_file,
)


SCHEMA_VERSION = 1
PACKET_ID = "humaneval-strict-c-outcome-v2"
SOURCE_KIND = "humaneval_outcome_source_projection"
SELECTION_KIND = "external_strict_c_outcome_selection_seal"
SELECTION_POLICY = "sha256-stratified-v1-vector-disjoint-literal-shape-v1"
SELECTION_SEED = "reasoning-exit-interface-outcome-v2"
CASES_PER_STRATUM = 2
EXTERNAL_V1_CERTIFICATE_SHA256 = (
    "4967461e5312f003ff9a30b6f42dd3050fc2b1f2064eb152569e9fbb02f0a34b"
)
EXPECTED_UPSTREAM = {
    "repository": "https://github.com/openai/human-eval",
    "revision": "6d43fb980f9fee3c892a914eda09951f772ad10d",
    "archive_path": "data/HumanEval.jsonl.gz",
    "archive_sha256": (
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
    ),
    "archive_byte_length": 44877,
    "license_spdx": "MIT",
    "license_sha256": (
        "bcba3de214851cce46ed5af42d6698044616eeace887c3231bc7a20474ab639e"
    ),
}
STRATA = (
    "one_int_to_int",
    "multi_int_to_int",
    "one_int_to_bool",
    "one_str_to_bool",
    "one_str_to_int",
    "one_int_list_to_int",
    "one_int_list_to_bool",
    "one_str_to_str",
)
EXPECTED_SELECTED_TASK_IDS = (
    "HumanEval/46",
    "HumanEval/83",
    "HumanEval/150",
    "HumanEval/102",
    "HumanEval/75",
    "HumanEval/77",
    "HumanEval/124",
    "HumanEval/132",
    "HumanEval/91",
    "HumanEval/64",
    "HumanEval/94",
    "HumanEval/121",
    "HumanEval/109",
    "HumanEval/126",
    "HumanEval/93",
    "HumanEval/118",
)
V1_TASK_IDS = frozenset({
    "HumanEval/3",
    "HumanEval/8",
    "HumanEval/13",
    "HumanEval/18",
    "HumanEval/24",
    "HumanEval/31",
    "HumanEval/40",
    "HumanEval/43",
    "HumanEval/49",
    "HumanEval/56",
    "HumanEval/57",
    "HumanEval/59",
    "HumanEval/66",
    "HumanEval/76",
    "HumanEval/97",
    "HumanEval/127",
})
TREATMENT_ARTIFACT_PREFIXES = (
    "gem_pipeline/data/reasoning_exit_interface_repair_20260818/",
    "docs/reports/reasoning_exit_interface_repair_20260818/treatment/",
    "docs/reports/reasoning_exit_interface_repair_20260818/checkpoints/",
)
SEALED_SOURCE_RELATIVE_PATH = (
    "docs/reports/external_strict_c_outcome_20260818/humaneval-selected.json"
)
SEALED_SELECTION_RELATIVE_PATH = (
    "docs/reports/external_strict_c_outcome_20260818/selection-seal.json"
)
SEALED_SOURCE_SHA256 = (
    "af523bd931f70c50547b038cd36f1ff5e686f846884e394cdd1a8cee8df17e64"
)
SEALED_SELECTION_SHA256 = (
    "208627596e823bd92d4c130e5a4c487853ec49434abfa4ccf91327d187f0c8dc"
)
SEALED_SELECTION_PARENT_REVISION = (
    "30431727f922a5598e423cad7c44964fc49dc6f5"
)
SEALED_SELECTION_ARTIFACT_REVISION = (
    "a31c622047283d215709ddd399473be11c6d6643"
)
SEALED_EXTERNAL_V1_SNAPSHOT = {
    "path": "docs/reports/external_strict_c_benchmark_20260818/certificate.json",
    "byte_length": 76482,
    "sha256": EXTERNAL_V1_CERTIFICATE_SHA256,
}
SEALED_TRAINING_CORPORA = ({
    "sha256": "05beafd60c042a53bccd6eb896f49be8077ba7429439dc3c0d66b3200d44a905",
    "byte_length": 17851521,
    "row_count": 7000,
},)

_SOURCE_ROW_KEYS = {
    "task_id", "prompt", "entry_point", "canonical_solution", "test",
}
_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
_VECTOR_MARKER_RE = re.compile(r"upstream-vector\s+\d{3}\s+([0-9a-f]{64})")


def _duplicate_safe_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> Any:
    raise ValueError(f"non-finite JSON number: {value}")


def _file_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_nlink),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _read_singly_linked_file(path: Path) -> bytes:
    before = os.lstat(path)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError(f"outcome input must be a singly linked regular file: {path}")
    identity = _file_identity(before)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if _file_identity(os.fstat(descriptor)) != identity:
            raise ValueError(f"outcome input changed before read: {path}")
        chunks = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        if (
            _file_identity(os.fstat(descriptor)) != identity
            or _file_identity(os.lstat(path)) != identity
        ):
            raise ValueError(f"outcome input changed during read: {path}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def read_pinned_humaneval_archive(
    path: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    """Read the exact 164-row upstream archive without executing Python."""
    source = Path(path)
    payload = _read_singly_linked_file(source)
    if len(payload) != EXPECTED_UPSTREAM["archive_byte_length"]:
        raise ValueError("HumanEval archive byte length differs from the pin")
    if hashlib.sha256(payload).hexdigest() != EXPECTED_UPSTREAM["archive_sha256"]:
        raise ValueError("HumanEval archive digest differs from the pin")
    try:
        decompressed = gzip.decompress(payload)
    except (OSError, EOFError) as exc:
        raise ValueError("HumanEval archive is not valid gzip") from exc
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(decompressed.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            value = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_duplicate_safe_pairs,
                parse_constant=_reject_nonfinite,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"HumanEval archive row {line_number} is invalid JSON"
            ) from exc
        if not isinstance(value, dict) or set(value) != _SOURCE_ROW_KEYS:
            raise ValueError(f"HumanEval archive row {line_number} schema is invalid")
        if any(not isinstance(value[field], str) for field in _SOURCE_ROW_KEYS):
            raise ValueError(f"HumanEval archive row {line_number} has non-text fields")
        rows.append(value)
    expected_ids = [f"HumanEval/{index}" for index in range(164)]
    if [row["task_id"] for row in rows] != expected_ids:
        raise ValueError("HumanEval archive does not contain the exact ordered task set")
    return rows


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_bool(value: Any) -> bool:
    return type(value) is bool


def _is_str(value: Any) -> bool:
    return type(value) is str


def _is_int_list(value: Any) -> bool:
    return type(value) is list and all(type(item) is int for item in value)


def vector_stratum(vectors: Sequence[Mapping[str, Any]]) -> str | None:
    """Classify one complete vector set into the closed literal grammar."""
    if not vectors:
        return None

    def every(predicate: Callable[[list[Any], Any], bool]) -> bool:
        for vector in vectors:
            if set(vector) != {"args", "expected"}:
                return False
            args = vector["args"]
            if not isinstance(args, list) or not predicate(args, vector["expected"]):
                return False
        return True

    predicates: tuple[
        tuple[str, Callable[[list[Any], Any], bool]], ...
    ] = (
        (
            "one_int_to_int",
            lambda args, expected: len(args) == 1
            and _is_int(args[0])
            and _is_int(expected),
        ),
        (
            "multi_int_to_int",
            lambda args, expected: len(args) >= 2
            and all(_is_int(item) for item in args)
            and _is_int(expected),
        ),
        (
            "one_int_to_bool",
            lambda args, expected: len(args) == 1
            and _is_int(args[0])
            and _is_bool(expected),
        ),
        (
            "one_str_to_bool",
            lambda args, expected: len(args) == 1
            and _is_str(args[0])
            and _is_bool(expected),
        ),
        (
            "one_str_to_int",
            lambda args, expected: len(args) == 1
            and _is_str(args[0])
            and _is_int(expected),
        ),
        (
            "one_int_list_to_int",
            lambda args, expected: len(args) == 1
            and _is_int_list(args[0])
            and _is_int(expected),
        ),
        (
            "one_int_list_to_bool",
            lambda args, expected: len(args) == 1
            and _is_int_list(args[0])
            and _is_bool(expected),
        ),
        (
            "one_str_to_str",
            lambda args, expected: len(args) == 1
            and _is_str(args[0])
            and _is_str(expected),
        ),
    )
    matches = [name for name, predicate in predicates if every(predicate)]
    return matches[0] if len(matches) == 1 else None


def _rank(task_id: str) -> str:
    return hashlib.sha256(
        f"{SELECTION_SEED}\0{task_id}".encode("utf-8")
    ).hexdigest()


def _candidate_census(
    rows: Sequence[Mapping[str, Any]],
    *,
    forbidden_vector_digests: set[str] | frozenset[str] = frozenset(),
    vector_extractor: Callable[[str], list[dict[str, Any]]] = extract_upstream_vectors,
) -> tuple[
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    list[dict[str, Any]],
]:
    census = []
    by_stratum = {name: [] for name in STRATA}
    exclusions = []
    for row in rows:
        task_id = str(row.get("task_id", ""))
        if task_id in V1_TASK_IDS:
            continue
        try:
            vectors = vector_extractor(str(row.get("test", "")))
        except ValueError:
            continue
        stratum = vector_stratum(vectors)
        if stratum is None:
            continue
        vector_digests = {canonical_sha256(vector) for vector in vectors}
        v1_hits = sorted(vector_digests & forbidden_vector_digests)
        if v1_hits:
            exclusions.append({
                "task_id": task_id,
                "stratum": stratum,
                "source_vector_hit_count": len(v1_hits),
                "source_vector_hits_sha256": canonical_sha256(v1_hits),
            })
            continue
        item = {
            "task_id": task_id,
            "entry_point": str(row.get("entry_point", "")),
            "stratum": stratum,
            "rank_sha256": _rank(task_id),
            "source_row_sha256": canonical_sha256(row),
            "source_vector_count": len(vectors),
            "source_vectors_sha256": canonical_sha256(vectors),
        }
        census.append(item)
        by_stratum[stratum].append(item)
    census.sort(key=lambda item: (STRATA.index(item["stratum"]), item["rank_sha256"]))
    for values in by_stratum.values():
        values.sort(key=lambda item: item["rank_sha256"])
    exclusions.sort(key=lambda item: (STRATA.index(item["stratum"]), item["task_id"]))
    return census, by_stratum, exclusions


def _nested_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        result = []
        for key, item in value.items():
            result.extend(_nested_strings(key))
            result.extend(_nested_strings(item))
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        result = []
        for item in value:
            result.extend(_nested_strings(item))
        return result
    return []


def _training_scan(
    selected_rows: Sequence[Mapping[str, Any]],
    vectors_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    strings = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"training record {index} must be an object")
        strings.extend(_nested_strings(record))
    raw = "\n".join(strings)
    normalized = raw.casefold()
    hit_counts = {
        "task_id_hits": 0,
        "source_prompt_hits": 0,
        "source_solution_hits": 0,
        "source_test_hits": 0,
        "source_row_digest_hits": 0,
        "source_vector_digest_hits": 0,
    }
    for row in selected_rows:
        task_id = str(row["task_id"])
        probes = (
            ("task_id_hits", task_id.casefold(), normalized),
            ("source_prompt_hits", str(row["prompt"]), raw),
            ("source_solution_hits", str(row["canonical_solution"]), raw),
            ("source_test_hits", str(row["test"]), raw),
            ("source_row_digest_hits", canonical_sha256(row), raw),
            (
                "source_vector_digest_hits",
                canonical_sha256(vectors_by_task[task_id]),
                raw,
            ),
        )
        for label, needle, haystack in probes:
            if needle and needle in haystack:
                hit_counts[label] += 1
    if any(hit_counts.values()):
        raise ValueError(f"selected outcome source overlaps training: {hit_counts}")
    return {
        "row_count": len(records),
        "scanned_string_count": len(strings),
        **hit_counts,
    }


def _v1_inventory(certificate: Any) -> dict[str, Any]:
    if not isinstance(certificate, dict):
        raise ValueError("external-v1 certificate must be an object")
    entries = certificate.get("entries")
    if (
        certificate.get("benchmark_id") != "humaneval-strict-c-v1"
        or certificate.get("case_count") != 16
        or not isinstance(entries, list)
        or len(entries) != 16
    ):
        raise ValueError("external-v1 certificate identity is invalid")
    task_ids = set()
    row_digests = set()
    vector_set_digests = set()
    vector_digests = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"external-v1 entry {index} is invalid")
        task_ids.add(str(entry.get("upstream_task_id", "")))
        row_digests.add(str(entry.get("source_row_sha256", "")))
        vector_set_digests.add(str(entry.get("source_vectors_sha256", "")))
        quadruplet = entry.get("quadruplet")
        if not isinstance(quadruplet, Mapping):
            raise ValueError(f"external-v1 entry {index} lacks a quadruplet")
        vector_digests.update(_VECTOR_MARKER_RE.findall(str(quadruplet.get("testbench", ""))))
    if task_ids != V1_TASK_IDS:
        raise ValueError("external-v1 task inventory differs from the pin")
    return {
        "task_ids": task_ids,
        "source_row_digests": row_digests,
        "vector_set_digests": vector_set_digests,
        "vector_digests": vector_digests,
    }


def validate_source_projection(document: Any) -> dict[str, Any]:
    """Validate the exact selected source rows and their closed strata."""
    expected_keys = {
        "schema_version",
        "kind",
        "packet_id",
        "selection_policy",
        "selection_seed",
        "upstream",
        "rows",
    }
    if not isinstance(document, dict) or set(document) != expected_keys:
        raise ValueError("outcome source projection schema is invalid")
    if (
        document.get("schema_version") != SCHEMA_VERSION
        or document.get("kind") != SOURCE_KIND
        or document.get("packet_id") != PACKET_ID
        or document.get("selection_policy") != SELECTION_POLICY
        or document.get("selection_seed") != SELECTION_SEED
        or document.get("upstream") != EXPECTED_UPSTREAM
    ):
        raise ValueError("outcome source projection identity is invalid")
    rows = document.get("rows")
    if not isinstance(rows, list) or len(rows) != len(EXPECTED_SELECTED_TASK_IDS):
        raise ValueError("outcome source projection row count is invalid")
    if [row.get("task_id") for row in rows if isinstance(row, dict)] != list(
        EXPECTED_SELECTED_TASK_IDS
    ):
        raise ValueError("outcome source projection task order differs from the seal")
    for index, (row, stratum) in enumerate(zip(
        rows,
        (name for name in STRATA for _ in range(CASES_PER_STRATUM)),
    )):
        if not isinstance(row, dict) or set(row) != _SOURCE_ROW_KEYS:
            raise ValueError(f"outcome source row {index} schema is invalid")
        if any(not isinstance(row[field], str) for field in _SOURCE_ROW_KEYS):
            raise ValueError(f"outcome source row {index} has non-text fields")
        vectors = extract_upstream_vectors(row["test"])
        if vector_stratum(vectors) != stratum:
            raise ValueError(f"outcome source row {index} stratum differs from the seal")
    return document


def validate_selection_documents(
    source_document: Any,
    seal_document: Any,
    *,
    upstream_rows: Sequence[Mapping[str, Any]],
    external_v1_certificate: Mapping[str, Any],
    external_v1_snapshot: Mapping[str, Any],
    training_corpora: Sequence[
        tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]
    ],
    selection_parent_revision: str,
    source_relative_path: str,
) -> dict[str, Any]:
    """Reconstruct and compare every selection field from bound inputs."""
    expected_source, expected_seal = build_selection_documents(
        upstream_rows,
        external_v1_certificate=external_v1_certificate,
        external_v1_snapshot=external_v1_snapshot,
        training_corpora=training_corpora,
        selection_parent_revision=selection_parent_revision,
        source_relative_path=source_relative_path,
    )
    if source_document != expected_source:
        raise ValueError("outcome source differs from deterministic replay")
    if seal_document != expected_seal:
        raise ValueError("outcome selection seal differs from deterministic replay")
    return {
        "case_count": expected_seal["case_count"],
        "eligible_count": expected_seal["eligible_count"],
        "external_v1_vector_exclusion_count": expected_seal[
            "external_v1_vector_exclusion_count"
        ],
        "selection_parent_revision": selection_parent_revision,
        "selected_task_ids_sha256": expected_seal["selected_task_ids_sha256"],
        "training_corpus_count": len(training_corpora),
    }


def _validate_selection_git_lineage(repo_root: Path) -> dict[str, Any]:
    try:
        parent = subprocess.check_output(
            ["git", "rev-parse", f"{SEALED_SELECTION_ARTIFACT_REVISION}^"],
            cwd=repo_root,
            text=True,
        ).strip()
        descendant = subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                SEALED_SELECTION_ARTIFACT_REVISION,
                "HEAD",
            ],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        changed = subprocess.check_output(
            [
                "git",
                "diff-tree",
                "--no-commit-id",
                "--name-status",
                "-r",
                SEALED_SELECTION_ARTIFACT_REVISION,
            ],
            cwd=repo_root,
            text=True,
        ).splitlines()
        parent_paths = subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "--name-only",
                SEALED_SELECTION_PARENT_REVISION,
            ],
            cwd=repo_root,
            text=True,
        ).splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("outcome selection Git lineage is unavailable") from exc
    if parent != SEALED_SELECTION_PARENT_REVISION:
        raise ValueError("outcome selection artifact parent differs from the pin")
    if descendant.returncode != 0:
        raise ValueError("outcome selection artifact revision is not in HEAD")
    expected_changes = sorted((
        f"A\t{SEALED_SELECTION_RELATIVE_PATH}",
        f"A\t{SEALED_SOURCE_RELATIVE_PATH}",
    ))
    if sorted(changed) != expected_changes:
        raise ValueError("outcome selection artifact commit is not isolated")
    forbidden_parent_paths = [
        path
        for path in parent_paths
        if path in {
            SEALED_SOURCE_RELATIVE_PATH,
            SEALED_SELECTION_RELATIVE_PATH,
        }
        or any(path.startswith(prefix) for prefix in TREATMENT_ARTIFACT_PREFIXES)
    ]
    if forbidden_parent_paths:
        raise ValueError("outcome selection parent already contains sealed outputs")
    for relative_path, expected_sha256 in (
        (SEALED_SOURCE_RELATIVE_PATH, SEALED_SOURCE_SHA256),
        (SEALED_SELECTION_RELATIVE_PATH, SEALED_SELECTION_SHA256),
    ):
        try:
            payload = subprocess.check_output(
                [
                    "git",
                    "show",
                    f"{SEALED_SELECTION_ARTIFACT_REVISION}:{relative_path}",
                ],
                cwd=repo_root,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError("outcome selection artifact bytes are unavailable") from exc
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ValueError("outcome selection artifact bytes differ from the pin")
    return {
        "artifact_revision": SEALED_SELECTION_ARTIFACT_REVISION,
        "parent_revision": SEALED_SELECTION_PARENT_REVISION,
        "isolated_additions": [
            SEALED_SOURCE_RELATIVE_PATH,
            SEALED_SELECTION_RELATIVE_PATH,
        ],
        "treatment_artifacts_at_parent": 0,
    }


def load_sealed_selection_artifacts(
    repo_root: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load the exact tracked source/seal bytes and authenticate their lineage."""
    root = Path(repo_root).resolve(strict=True)
    source_path = root / SEALED_SOURCE_RELATIVE_PATH
    seal_path = root / SEALED_SELECTION_RELATIVE_PATH
    source_snapshot = snapshot_repo_file(source_path, root)
    seal_snapshot = snapshot_repo_file(seal_path, root)
    if source_snapshot != {
        "path": SEALED_SOURCE_RELATIVE_PATH,
        "byte_length": 24618,
        "sha256": SEALED_SOURCE_SHA256,
    }:
        raise ValueError("tracked outcome source differs from the byte pin")
    if seal_snapshot != {
        "path": SEALED_SELECTION_RELATIVE_PATH,
        "byte_length": 4948,
        "sha256": SEALED_SELECTION_SHA256,
    }:
        raise ValueError("tracked outcome selection seal differs from the byte pin")
    source = validate_source_projection(read_json_file(source_path))
    seal = read_json_file(seal_path)
    if not isinstance(seal, dict):
        raise ValueError("tracked outcome selection seal must be an object")
    if seal.get("source") != source_snapshot:
        raise ValueError("tracked outcome source snapshot differs from the seal")
    if (
        seal.get("selection_parent_revision")
        != SEALED_SELECTION_PARENT_REVISION
        or seal.get("external_v1", {}).get("certificate")
        != SEALED_EXTERNAL_V1_SNAPSHOT
        or seal.get("training_corpora") != list(SEALED_TRAINING_CORPORA)
        or seal.get("tracked_treatment_artifacts") != []
        or seal.get("treatment_artifact_prefixes")
        != list(TREATMENT_ARTIFACT_PREFIXES)
    ):
        raise ValueError("tracked outcome selection bindings differ from the pins")
    lineage = _validate_selection_git_lineage(root)
    return source, seal, {
        "source": source_snapshot,
        "selection_seal": seal_snapshot,
        "git_lineage": lineage,
    }


def load_external_strict_c_outcome_selection(
    archive_path: str | os.PathLike[str],
    training_corpus_paths: Sequence[str | os.PathLike[str]],
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and fully replay the sealed selection from every external input."""
    root = (
        Path(repo_root).resolve(strict=True)
        if repo_root is not None
        else Path(__file__).resolve().parent.parent
    )
    source, seal, artifact_evidence = load_sealed_selection_artifacts(root)
    v1_path = root / SEALED_EXTERNAL_V1_SNAPSHOT["path"]
    v1_snapshot = snapshot_repo_file(v1_path, root)
    if v1_snapshot != SEALED_EXTERNAL_V1_SNAPSHOT:
        raise ValueError("external-v1 certificate differs from the selection pin")
    external_v1 = read_json_file(v1_path)
    if not isinstance(external_v1, dict):
        raise ValueError("external-v1 certificate must be an object")
    training = [read_training_corpus(path) for path in training_corpus_paths]
    if [descriptor for _records, descriptor in training] != list(
        SEALED_TRAINING_CORPORA
    ):
        raise ValueError("supplied training corpora differ from the selection pin")
    upstream_rows = read_pinned_humaneval_archive(archive_path)
    replay = validate_selection_documents(
        source,
        seal,
        upstream_rows=upstream_rows,
        external_v1_certificate=external_v1,
        external_v1_snapshot=v1_snapshot,
        training_corpora=training,
        selection_parent_revision=SEALED_SELECTION_PARENT_REVISION,
        source_relative_path=SEALED_SOURCE_RELATIVE_PATH,
    )
    return [dict(row) for row in source["rows"]], {
        **artifact_evidence,
        "full_selection_replay": replay,
        "external_v1": v1_snapshot,
        "training_corpora": list(SEALED_TRAINING_CORPORA),
    }


def build_selection_documents(
    upstream_rows: Sequence[Mapping[str, Any]],
    *,
    external_v1_certificate: Mapping[str, Any],
    external_v1_snapshot: Mapping[str, Any],
    training_corpora: Sequence[
        tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]
    ],
    selection_parent_revision: str,
    source_relative_path: str,
    tracked_treatment_artifacts: Sequence[str] = (),
    vector_extractor: Callable[[str], list[dict[str, Any]]] = extract_upstream_vectors,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select and bind the complete source projection before translation."""
    if _REVISION_RE.fullmatch(selection_parent_revision) is None:
        raise ValueError("selection parent revision is invalid")
    if not source_relative_path or Path(source_relative_path).is_absolute():
        raise ValueError("source projection path must be repository-relative")
    if tracked_treatment_artifacts:
        raise ValueError("treatment artifacts already exist before source selection")
    if not training_corpora:
        raise ValueError("selection requires at least one exact training corpus")
    v1 = _v1_inventory(external_v1_certificate)
    census, by_stratum, v1_vector_exclusions = _candidate_census(
        upstream_rows,
        forbidden_vector_digests=v1["vector_digests"],
        vector_extractor=vector_extractor,
    )
    selected_items = []
    strata_evidence = []
    for stratum in STRATA:
        candidates = by_stratum[stratum]
        if len(candidates) < CASES_PER_STRATUM:
            raise ValueError(f"outcome source stratum {stratum} lacks candidates")
        chosen = candidates[:CASES_PER_STRATUM]
        excluded_count = sum(
            item["stratum"] == stratum for item in v1_vector_exclusions
        )
        selected_items.extend(chosen)
        strata_evidence.append({
            "name": stratum,
            "literal_shape_count": len(candidates) + excluded_count,
            "external_v1_vector_excluded_count": excluded_count,
            "eligible_count": len(candidates),
            "eligible_candidates_sha256": canonical_sha256(candidates),
            "selected_task_ids": [item["task_id"] for item in chosen],
        })
    selected_task_ids = tuple(item["task_id"] for item in selected_items)
    if selected_task_ids != EXPECTED_SELECTED_TASK_IDS:
        raise ValueError(
            "deterministic outcome selection differs from the precommitted task set"
        )
    row_by_id = {str(row["task_id"]): dict(row) for row in upstream_rows}
    selected_rows = [row_by_id[task_id] for task_id in selected_task_ids]
    vectors_by_task = {
        task_id: vector_extractor(str(row_by_id[task_id]["test"]))
        for task_id in selected_task_ids
    }
    selected_row_digests = {canonical_sha256(row) for row in selected_rows}
    selected_vector_sets = {
        canonical_sha256(vectors_by_task[task_id]) for task_id in selected_task_ids
    }
    selected_vectors = {
        canonical_sha256(vector)
        for task_id in selected_task_ids
        for vector in vectors_by_task[task_id]
    }
    overlap = {
        "task_id_hits": len(set(selected_task_ids) & v1["task_ids"]),
        "source_row_hits": len(selected_row_digests & v1["source_row_digests"]),
        "source_vector_set_hits": len(
            selected_vector_sets & v1["vector_set_digests"]
        ),
        "source_vector_hits": len(selected_vectors & v1["vector_digests"]),
    }
    if any(overlap.values()):
        raise ValueError(f"outcome source overlaps external-v1: {overlap}")
    training_descriptors = []
    training_scans = []
    seen_training = set()
    for index, (records, descriptor) in enumerate(training_corpora):
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"training corpus {index} descriptor is invalid")
        expected_keys = {"sha256", "byte_length", "row_count"}
        if set(descriptor) != expected_keys or descriptor["row_count"] != len(records):
            raise ValueError(f"training corpus {index} descriptor is invalid")
        digest = descriptor["sha256"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"training corpus {index} digest is invalid")
        if digest in seen_training:
            raise ValueError("training corpus descriptors must be unique")
        seen_training.add(digest)
        training_descriptors.append(dict(descriptor))
        training_scans.append(_training_scan(selected_rows, vectors_by_task, records))
    source = {
        "schema_version": SCHEMA_VERSION,
        "kind": SOURCE_KIND,
        "packet_id": PACKET_ID,
        "selection_policy": SELECTION_POLICY,
        "selection_seed": SELECTION_SEED,
        "upstream": dict(EXPECTED_UPSTREAM),
        "rows": selected_rows,
    }
    validate_source_projection(source)
    source_bytes = canonical_json_bytes(source)
    v1_snapshot = dict(external_v1_snapshot)
    if (
        set(v1_snapshot) != {"path", "byte_length", "sha256"}
        or v1_snapshot.get("sha256") != EXTERNAL_V1_CERTIFICATE_SHA256
    ):
        raise ValueError("external-v1 snapshot differs from the pin")
    seal = {
        "schema_version": SCHEMA_VERSION,
        "kind": SELECTION_KIND,
        "packet_id": PACKET_ID,
        "selection_policy": SELECTION_POLICY,
        "selection_seed": SELECTION_SEED,
        "selection_parent_revision": selection_parent_revision,
        "selected_before_treatment": True,
        "model_outputs_used": False,
        "treatment_artifacts_used": False,
        "disjoint_from_external_v1": True,
        "disjoint_from_training": True,
        "upstream": dict(EXPECTED_UPSTREAM),
        "source": {
            "path": source_relative_path,
            "byte_length": len(source_bytes),
            "sha256": hashlib.sha256(source_bytes).hexdigest(),
        },
        "external_v1": {
            "certificate": v1_snapshot,
            "benchmark_id": "humaneval-strict-c-v1",
            "case_count": 16,
            "disjointness_scan": overlap,
        },
        "training_corpora": training_descriptors,
        "training_disjointness_scans": training_scans,
        "treatment_artifact_prefixes": list(TREATMENT_ARTIFACT_PREFIXES),
        "tracked_treatment_artifacts": [],
        "eligible_count": len(census),
        "eligible_census_sha256": canonical_sha256(census),
        "external_v1_vector_exclusion_count": len(v1_vector_exclusions),
        "external_v1_vector_exclusions_sha256": canonical_sha256(
            v1_vector_exclusions
        ),
        "strata": strata_evidence,
        "case_count": len(selected_rows),
        "selected_task_ids": list(selected_task_ids),
        "selected_task_ids_sha256": canonical_sha256(list(selected_task_ids)),
        "selected_source_rows_sha256": canonical_sha256(selected_rows),
        "selected_source_vector_sets_sha256": canonical_sha256([
            {
                "task_id": task_id,
                "source_vectors_sha256": canonical_sha256(vectors_by_task[task_id]),
            }
            for task_id in selected_task_ids
        ]),
    }
    canonical_json_bytes(seal)
    return source, seal


def tracked_treatment_artifacts(
    repo_root: str | os.PathLike[str],
) -> list[str]:
    """Return any tracked output under the predeclared treatment prefixes."""
    import subprocess

    root = Path(repo_root).resolve(strict=True)
    output = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"],
        cwd=root,
        text=True,
    )
    return [
        path
        for path in output.splitlines()
        if any(path.startswith(prefix) for prefix in TREATMENT_ARTIFACT_PREFIXES)
    ]


def publish_selection_artifacts(
    source_path: str | os.PathLike[str],
    seal_path: str | os.PathLike[str],
    source: Mapping[str, Any],
    seal: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Publish both files without overwrite and roll back only owned bytes."""
    source_output = Path(source_path).absolute()
    seal_output = Path(seal_path).absolute()
    if source_output == seal_output:
        raise ValueError("selection source and seal outputs must be distinct")
    for output in (source_output, seal_output):
        if os.path.lexists(output):
            raise FileExistsError(f"refusing to overwrite outcome selection: {output}")
    published_source: Path | None = None
    source_identity: tuple[int, ...] | None = None
    source_bytes = canonical_json_bytes(source)
    try:
        published_source = publish_json_exclusive(source_output, source)
        source_identity = _file_identity(os.lstat(published_source))
        publish_json_exclusive(seal_output, seal)
    except Exception:
        if published_source is not None and source_identity is not None:
            try:
                current = os.lstat(published_source)
                if (
                    _file_identity(current) == source_identity
                    and _read_singly_linked_file(published_source) == source_bytes
                ):
                    published_source.unlink()
            except (FileNotFoundError, ValueError, OSError):
                pass
        raise
    if _read_singly_linked_file(source_output) != source_bytes:
        raise ValueError("published outcome source bytes differ from the seal")
    if _read_singly_linked_file(seal_output) != canonical_json_bytes(seal):
        raise ValueError("published outcome seal bytes differ from memory")
    return source_output, seal_output

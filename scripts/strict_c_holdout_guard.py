"""Fail-closed ongoing disjointness guard for the canonical Strict-C holdout.

Holdout-v2 proves that its cases were disjoint from the training corpora bound
when the certificate was minted.  This module preserves that property after
construction: code-bearing verified-dataset writes, authenticated admission
envelopes, and converter inputs reject a protected exact quadruplet or code
skeleton before publication.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from types import MappingProxyType
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_HOLDOUT_DATASET = (
    REPO_ROOT
    / "docs/reports/capability_holdout_v2_20260808/strict_c.json"
)
CANONICAL_HOLDOUT_CERTIFICATE = (
    REPO_ROOT
    / "docs/reports/capability_holdout_v2_20260808/strict_c.cert.json"
)
PINNED_HOLDOUT_DATASET_SHA256 = (
    "2f9a8f4a5de36af57c3154d4a26c171cdd8866a1882263b0c9c79e83f8d66c4d"
)
PINNED_HOLDOUT_CERTIFICATE_SHA256 = (
    "58a37bede8f636cbc141bdfe5303fde7246f476a9a4f74653080ec7b4291ea26"
)
PINNED_HOLDOUT_ROWS = 100

_CODE_FIELD_RE = re.compile(r"(?:^|_)code$")
_RENDERED_CODE_FIELDS = frozenset({
    "chosen",
    "instruction",
    "prompt",
    "rejected",
    "response",
})
_C_LIKE_TEXT_RE = re.compile(
    r"(?:^[ \t]*\#\s*include\b|\bf_\d+\s*\()",
    re.MULTILINE,
)
_SKELETON_FUNCTION_RE = re.compile(r"f_\d+")
_SKELETON_NUMBER_RE = re.compile(r"-?\d+")
_SKELETON_WHITESPACE_RE = re.compile(r"\s+")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EMBEDDED_PREFIX_CHARS = 256
_MAX_SCAN_NODES = 1_000_000


class StrictCHoldoutCatalogError(ValueError):
    """The pinned holdout identity catalog cannot be trusted."""


class StrictCHoldoutOverlapError(ValueError):
    """Training-visible Strict-C content overlaps a protected holdout case."""


@dataclass(frozen=True)
class StrictCHoldoutCatalog:
    """Authenticated protected identities keyed to non-secret case ids."""

    dataset_sha256: str
    certificate_sha256: str
    row_count: int
    exact_case_ids: Mapping[str, str]
    skeleton_case_ids: Mapping[str, str]
    embedded_prefix_case_ids: Mapping[
        str,
        tuple[tuple[str, str], ...],
    ]


@dataclass(frozen=True)
class StrictCHoldoutScan:
    """Small non-content telemetry returned after a successful scan."""

    scanned_rows: int
    scanned_code_fields: int
    catalog_rows: int


def canonical_sha256(value: Any) -> str:
    """Match holdout-v2's canonical JSON SHA-256 definition."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_quadruplet_sha256(
    instruction: str,
    code: str,
    testbench: str,
) -> str:
    """Return the exact identity used by holdout-v2 certification."""
    return canonical_sha256({
        "instruction": instruction,
        "code": code,
        "testbench": testbench,
    })


def code_skeleton(code: str) -> str:
    """Match holdout-v2's function/number/whitespace normalization."""
    value = _SKELETON_FUNCTION_RE.sub("f", code)
    value = _SKELETON_NUMBER_RE.sub("N", value)
    return _SKELETON_WHITESPACE_RE.sub(" ", value).strip()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise StrictCHoldoutCatalogError(
                f"holdout catalog contains duplicate JSON key: {key}"
            )
        value[key] = item
    return value


def _reject_nonfinite(value: str) -> Any:
    raise StrictCHoldoutCatalogError(
        f"holdout catalog contains non-finite JSON number: {value}"
    )


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise StrictCHoldoutCatalogError(
            f"holdout catalog contains non-finite JSON number: {value}"
        )
    return parsed


def _snapshot_pinned_json(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    label: str,
) -> tuple[Any, str]:
    if _SHA256_RE.fullmatch(expected_sha256) is None:
        raise StrictCHoldoutCatalogError(
            f"{label} expected SHA-256 is malformed"
        )
    absolute = os.path.abspath(os.fspath(path))
    try:
        path_before = os.lstat(absolute)
    except OSError as exc:
        raise StrictCHoldoutCatalogError(
            f"{label} could not be inspected: {exc}"
        ) from exc
    if not stat.S_ISREG(path_before.st_mode) or path_before.st_nlink != 1:
        raise StrictCHoldoutCatalogError(
            f"{label} must be a direct singly linked regular file"
        )
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(absolute, flags)
    except OSError as exc:
        raise StrictCHoldoutCatalogError(
            f"{label} could not be opened without following links: {exc}"
        ) from exc
    try:
        held_before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(held_before.st_mode)
            or held_before.st_nlink != 1
            or (held_before.st_dev, held_before.st_ino)
            != (path_before.st_dev, path_before.st_ino)
        ):
            raise StrictCHoldoutCatalogError(
                f"{label} must be a direct singly linked regular file"
            )
        digest = hashlib.sha256()
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            digest.update(chunk)
        held_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        path_after = os.lstat(absolute)
    except OSError as exc:
        raise StrictCHoldoutCatalogError(
            f"{label} path changed while held: {exc}"
        ) from exc
    before_identity = (
        held_before.st_dev,
        held_before.st_ino,
        held_before.st_size,
        held_before.st_mtime_ns,
        held_before.st_ctime_ns,
        held_before.st_nlink,
    )
    after_identity = (
        held_after.st_dev,
        held_after.st_ino,
        held_after.st_size,
        held_after.st_mtime_ns,
        held_after.st_ctime_ns,
        held_after.st_nlink,
    )
    if (
        before_identity != after_identity
        or (path_after.st_dev, path_after.st_ino)
        != (held_after.st_dev, held_after.st_ino)
        or not stat.S_ISREG(path_after.st_mode)
        or path_after.st_nlink != 1
    ):
        raise StrictCHoldoutCatalogError(
            f"{label} changed while being snapshotted"
        )
    observed_sha256 = digest.hexdigest()
    if observed_sha256 != expected_sha256:
        raise StrictCHoldoutCatalogError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, "
            f"observed {observed_sha256}"
        )
    raw = b"".join(chunks)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise StrictCHoldoutCatalogError(
            f"{label} must be UTF-8 JSON"
        ) from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_nonfinite,
            parse_float=_parse_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise StrictCHoldoutCatalogError(
            f"{label} must be valid JSON: {exc}"
        ) from exc
    return value, observed_sha256


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StrictCHoldoutCatalogError(
            f"{label} must be a nonempty string"
        )
    return value


def load_strict_c_holdout_catalog(
    dataset_path: str | os.PathLike[str],
    certificate_path: str | os.PathLike[str],
    *,
    expected_dataset_sha256: str,
    expected_certificate_sha256: str,
    expected_rows: int,
) -> StrictCHoldoutCatalog:
    """Load and independently join one pinned dataset/certificate pair."""
    if (
        isinstance(expected_rows, bool)
        or not isinstance(expected_rows, int)
        or expected_rows < 1
    ):
        raise StrictCHoldoutCatalogError(
            "holdout expected_rows must be a positive integer"
        )
    dataset, dataset_sha256 = _snapshot_pinned_json(
        dataset_path,
        expected_sha256=expected_dataset_sha256,
        label="holdout dataset",
    )
    certificate, certificate_sha256 = _snapshot_pinned_json(
        certificate_path,
        expected_sha256=expected_certificate_sha256,
        label="holdout certificate",
    )
    if not isinstance(dataset, list) or len(dataset) != expected_rows:
        raise StrictCHoldoutCatalogError(
            f"holdout dataset must contain exactly {expected_rows} rows"
        )
    if not isinstance(certificate, dict):
        raise StrictCHoldoutCatalogError(
            "holdout certificate must be a JSON object"
        )
    if certificate.get("schema_version") != 2:
        raise StrictCHoldoutCatalogError(
            "holdout certificate schema_version must equal 2"
        )
    if certificate.get("dataset_sha256") != dataset_sha256:
        raise StrictCHoldoutCatalogError(
            "holdout certificate dataset SHA-256 does not match pinned bytes"
        )
    entries = certificate.get("entries")
    if not isinstance(entries, list) or len(entries) != expected_rows:
        raise StrictCHoldoutCatalogError(
            f"holdout certificate must contain exactly {expected_rows} entries"
        )
    entries_by_id: dict[str, Mapping[str, Any]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise StrictCHoldoutCatalogError(
                f"holdout certificate entry {index} must be an object"
            )
        case_id = _required_text(
            entry.get("case_id"), f"holdout certificate entry {index}.case_id"
        )
        if case_id in entries_by_id:
            raise StrictCHoldoutCatalogError(
                f"holdout certificate repeats case id {case_id}"
            )
        entries_by_id[case_id] = entry

    exact_case_ids: dict[str, str] = {}
    skeleton_case_ids: dict[str, str] = {}
    dataset_case_ids: set[str] = set()
    for index, row in enumerate(dataset):
        if not isinstance(row, Mapping):
            raise StrictCHoldoutCatalogError(
                f"holdout dataset row {index} must be an object"
            )
        case_id = _required_text(
            row.get("case_id"), f"holdout dataset row {index}.case_id"
        )
        if case_id in dataset_case_ids:
            raise StrictCHoldoutCatalogError(
                f"holdout dataset repeats case id {case_id}"
            )
        dataset_case_ids.add(case_id)
        entry = entries_by_id.get(case_id)
        if entry is None:
            raise StrictCHoldoutCatalogError(
                f"holdout dataset case {case_id} lacks certificate evidence"
            )
        quad = row.get("quadruplet")
        if not isinstance(quad, Mapping):
            raise StrictCHoldoutCatalogError(
                f"holdout dataset case {case_id}.quadruplet must be an object"
            )
        instruction = _required_text(
            quad.get("instruction"), f"holdout dataset case {case_id}.instruction"
        )
        code = _required_text(
            quad.get("code"), f"holdout dataset case {case_id}.code"
        )
        testbench = _required_text(
            quad.get("testbench"), f"holdout dataset case {case_id}.testbench"
        )
        exact = canonical_quadruplet_sha256(instruction, code, testbench)
        skeleton = code_skeleton(code)
        skeleton_sha256 = canonical_sha256(skeleton)
        if exact in exact_case_ids:
            raise StrictCHoldoutCatalogError(
                f"holdout exact identity aliases cases {exact_case_ids[exact]} and {case_id}"
            )
        if skeleton in skeleton_case_ids:
            raise StrictCHoldoutCatalogError(
                "holdout code skeleton aliases protected cases "
                f"{skeleton_case_ids[skeleton]} and {case_id}"
            )
        evidence = entry.get("training_disjoint_evidence")
        if entry.get("training_disjoint") is not True or not isinstance(
            evidence, Mapping
        ):
            raise StrictCHoldoutCatalogError(
                f"holdout certificate case {case_id} lacks disjointness evidence"
            )
        if evidence.get("exact_quadruplet_sha256") != exact:
            raise StrictCHoldoutCatalogError(
                f"holdout certificate case {case_id} exact evidence mismatch"
            )
        if evidence.get("code_skeleton_sha256") != skeleton_sha256:
            raise StrictCHoldoutCatalogError(
                f"holdout certificate case {case_id} skeleton evidence mismatch"
            )
        exact_case_ids[exact] = case_id
        skeleton_case_ids[skeleton] = case_id
    if set(entries_by_id) != dataset_case_ids:
        raise StrictCHoldoutCatalogError(
            "holdout certificate and dataset case inventories differ"
        )
    embedded_prefixes: dict[str, list[tuple[str, str]]] = {}
    for protected, case_id in skeleton_case_ids.items():
        prefix = protected[:_EMBEDDED_PREFIX_CHARS]
        embedded_prefixes.setdefault(prefix, []).append(
            (protected, case_id)
        )
    return StrictCHoldoutCatalog(
        dataset_sha256=dataset_sha256,
        certificate_sha256=certificate_sha256,
        row_count=expected_rows,
        exact_case_ids=MappingProxyType(exact_case_ids),
        skeleton_case_ids=MappingProxyType(skeleton_case_ids),
        embedded_prefix_case_ids=MappingProxyType({
            prefix: tuple(records)
            for prefix, records in embedded_prefixes.items()
        }),
    )


def load_canonical_strict_c_holdout_catalog() -> StrictCHoldoutCatalog:
    """Load the D-20260818-03 repository-pinned identity catalog."""
    return load_strict_c_holdout_catalog(
        CANONICAL_HOLDOUT_DATASET,
        CANONICAL_HOLDOUT_CERTIFICATE,
        expected_dataset_sha256=PINNED_HOLDOUT_DATASET_SHA256,
        expected_certificate_sha256=PINNED_HOLDOUT_CERTIFICATE_SHA256,
        expected_rows=PINNED_HOLDOUT_ROWS,
    )


def load_canonical_strict_c_holdout_rows(
) -> tuple[list[dict[str, Any]], StrictCHoldoutCatalog]:
    """Return detached rows after replaying the pinned dataset/certificate join."""
    catalog = load_canonical_strict_c_holdout_catalog()
    dataset, dataset_sha256 = _snapshot_pinned_json(
        CANONICAL_HOLDOUT_DATASET,
        expected_sha256=PINNED_HOLDOUT_DATASET_SHA256,
        label="holdout dataset",
    )
    if (
        dataset_sha256 != catalog.dataset_sha256
        or not isinstance(dataset, list)
        or len(dataset) != catalog.row_count
        or any(not isinstance(row, dict) for row in dataset)
    ):
        raise StrictCHoldoutCatalogError(
            "canonical holdout rows differ from the authenticated catalog"
        )
    return copy.deepcopy(dataset), catalog


@dataclass(frozen=True)
class _CodeField:
    path: str
    code: str
    instruction: str | None
    testbench: str | None
    embedded: bool = False


def _optional_context_text(
    container: Mapping[Any, Any],
    primary: str,
    fallback: str | None = None,
) -> str | None:
    value = container.get(primary)
    if value is None and fallback is not None:
        value = container.get(fallback)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise StrictCHoldoutCatalogError(
            f"training code context {primary} must be a nonempty string when present"
        )
    return value


def _iter_code_fields(value: Any, label: str) -> Iterable[_CodeField]:
    stack: list[tuple[Any, str]] = [(value, label)]
    seen: set[int] = set()
    visited = 0
    while stack:
        current, path = stack.pop()
        visited += 1
        if visited > _MAX_SCAN_NODES:
            raise StrictCHoldoutCatalogError(
                f"{label} exceeds the bounded holdout scan surface"
            )
        if isinstance(current, Mapping):
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
            code_keys = {
                key
                for key, item in current.items()
                if (
                    isinstance(key, str)
                    and _CODE_FIELD_RE.search(key)
                    and isinstance(item, str)
                    and item.strip()
                )
            }
            instruction = None
            testbench = None
            if code_keys:
                instruction = _optional_context_text(
                    current, "instruction", fallback="prompt"
                )
                testbench = _optional_context_text(current, "testbench")
            for key, item in current.items():
                key_text = str(key)
                item_path = f"{path}.{key_text}"
                if key in code_keys:
                    if not isinstance(item, str) or not item.strip():
                        raise StrictCHoldoutCatalogError(
                            f"{item_path} must be a nonempty code string"
                        )
                    yield _CodeField(
                        path=item_path,
                        code=item,
                        instruction=instruction,
                        testbench=testbench,
                    )
                elif (
                    key_text in _RENDERED_CODE_FIELDS
                    and isinstance(item, str)
                    and _C_LIKE_TEXT_RE.search(item) is not None
                ):
                    # Training JSONL embeds C inside response/chosen/rejected
                    # text, and repair prompts may embed it in Markdown or
                    # prose. Scan the complete field and permit a protected
                    # skeleton to occur inside its rendering wrappers.
                    yield _CodeField(
                        path=item_path,
                        code=item,
                        instruction=None,
                        testbench=None,
                        embedded=True,
                    )
                elif isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, item_path))
        elif isinstance(current, (list, tuple)):
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
            for index in range(len(current) - 1, -1, -1):
                item = current[index]
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, f"{path}[{index}]"))


def assert_strict_c_holdout_disjoint(
    rows: Iterable[Any],
    *,
    source: str,
    catalog: StrictCHoldoutCatalog | None = None,
) -> StrictCHoldoutScan:
    """Reject any training-visible code identity in the protected catalog."""
    if not isinstance(source, str) or not source:
        raise TypeError("holdout scan source must be a nonempty string")
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise TypeError("holdout scan rows must be iterable") from exc
    active_catalog = catalog
    scanned_rows = 0
    scanned_code_fields = 0
    for row_index, row in enumerate(iterator):
        scanned_rows += 1
        for field in _iter_code_fields(row, f"{source}[{row_index}]"):
            scanned_code_fields += 1
            if active_catalog is None:
                active_catalog = load_canonical_strict_c_holdout_catalog()
            if field.instruction is not None and field.testbench is not None:
                exact = canonical_quadruplet_sha256(
                    field.instruction,
                    field.code,
                    field.testbench,
                )
                exact_case = active_catalog.exact_case_ids.get(exact)
                if exact_case is not None:
                    raise StrictCHoldoutOverlapError(
                        f"{field.path} has the exact fingerprint of protected "
                        f"case {exact_case}"
                    )
            skeleton = code_skeleton(field.code)
            if field.embedded:
                skeleton_case = None
                offset = skeleton.find("#include")
                while offset >= 0 and skeleton_case is None:
                    prefix = skeleton[
                        offset:offset + _EMBEDDED_PREFIX_CHARS
                    ]
                    for protected, case_id in (
                        active_catalog.embedded_prefix_case_ids.get(prefix, ())
                    ):
                        if skeleton.startswith(protected, offset):
                            skeleton_case = case_id
                            break
                    offset = skeleton.find("#include", offset + 1)
            else:
                skeleton_case = active_catalog.skeleton_case_ids.get(skeleton)
            if skeleton_case is not None:
                raise StrictCHoldoutOverlapError(
                    f"{field.path} has the code skeleton of protected case "
                    f"{skeleton_case}"
                )
    return StrictCHoldoutScan(
        scanned_rows=scanned_rows,
        scanned_code_fields=scanned_code_fields,
        catalog_rows=active_catalog.row_count if active_catalog is not None else 0,
    )

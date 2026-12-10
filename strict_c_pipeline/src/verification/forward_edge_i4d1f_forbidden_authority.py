"""Pinned I4D1F observation digests that may not author a complete graph.

The artifact snapshots the observation-derived SHA-256 values published by the
earlier I4D1F commit.  It is an exclusion set only: it does not prove that a
different digest was not derived from coverage, and it grants no authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
from typing import Any, NoReturn
import weakref


SCHEMA = "forward-edge-i4d1f-forbidden-authority-v1"
SOURCE_COMMIT = "dc7f9f8efed68a6f00b572486b9c5aa48e8a9940"
SOURCE_REPORT_PATH = (
    "docs/reports/"
    "forward_edge_confined_history_same_carrier_i4d1f_20260720.json"
)
SOURCE_REPORT_RAW_SHA256 = (
    "06f260c01e1bef715289de2d7e63bd1775c16971af055b88220ef1d8b728a7b6"
)
ARTIFACT_SHA256 = (
    "395a856223429e0eda75d733cdffe25ad3f7128086a0376482bfafd722b7a4bc"
)
ARTIFACT_RAW_SHA256 = (
    "c9d9718c339b54e838006fe889b3e11b580abce9adaf1825e75cf56a71ec4419"
)
PROFILE = "confined-eager"
FORBIDDEN_DIGEST_ROW_COUNT = 33
EFFECTIVE_FORBIDDEN_SOURCE_COUNT = 36

_ARTIFACT = Path(__file__).with_name(
    "forward_edge_i4d1f_forbidden_authority.json"
)
_DOMAIN = b"c-models-i4d1f-forbidden-authority-v1\0"
_TOKEN = object()
_MAX_ARTIFACT_BYTES = 16 * 1024
_MAX_REPORT_BYTES = 16 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
_MINT_LOCK = threading.Lock()
_MINTS: dict[int, tuple[weakref.ReferenceType[object], str, object]] = {}

_SOURCE_IDS = tuple(sorted((
    *(f"history.{index}.{kind}" for index in range(5) for kind in (
        "canonical_json", "normalized_sequence", "plan", "raw_transcript"
    )),
    "coverage.site_graph",
    "saved_carrier.canonical_json",
    "saved_carrier.normalized_sequence",
    "saved_carrier.raw_transcript",
    "binding.counted",
    "binding.indirect",
    "binding.r13",
    "binding.return",
    "binding.transform",
    "same_carrier.input_set",
    "runtime_index.index",
    "runtime_program.program",
    "replay_summary.decompressed_output",
)))

_REPORT_KEYS = set("""application_sha256 binding_sha256s boundaries captured_at committed_runtime_policy_lineage_sha256 container_image coverage diagnostic_rejection history_sources object_sha256s profile replay_summary runtime_index runtime_program same_carrier_input_set_sha256 saved_carrier schema status""".split())
_HISTORY_KEYS = set("""canonical_json_sha256 normalized_sequence_sha256 plan_sha256 raw_transcript_sha256 row_count""".split())
_COVERAGE_KEYS = set("""carrier_covered_route_count carrier_covered_unique_shape_count coverage_unique_shape_count site_count site_graph_sha256 transition_count""".split())
_CARRIER_KEYS = set("""canonical_json_sha256 distinct_from_every_history_source normalized_sequence_sha256 published_before_binding raw_transcript_sha256 row_count""".split())
_BINDING_KEYS = {"counted", "indirect", "r13", "return", "transform"}
_INDEX_KEYS = set("""block_count counted_aggregate_rip_count counted_path_count index_sha256 instruction_count structural_partition_block_count""".split())
_PROGRAM_KEYS = set("""counted_iteration_count counted_occurrence_count occurrence_count program_sha256 route_occurrence_count rsp_evaluated_occurrence_count ssp_evaluated_occurrence_count unavailable_ssp_effect_occurrence_count""".split())
_REPLAY_KEYS = set("""canonical_sources_revalidated committed_pre_root_policy_replayed decoder_gap_count decompressed_output_sha256 elapsed_seconds static_lineage_cross_checked""".split())
_DIAGNOSTIC_KEYS = set("""publication_order_bug_fixed_and_regressed rejected_carrier_reused_as_coverage_source three_source_attempt_rejected unobserved_route_ordinal""".split())
_BOUNDARY_KEYS = set("""complete_runtime_graph_bound complete_ssp_occurrences_evaluated confinement_complete counted_aggregate_body_effects_evaluated gap_free_history live_collector_provenance_bound ordered_transform_occurrences_evaluated registry_coverage_complete rollout_authority runtime_effect_addresses_bound same_carrier_i3m_i3p_bound same_run_runtime_relocation_state_bound test_evolution_authority verifier_authority""".split())


class I4D1FForbiddenAuthorityError(RuntimeError):
    """The pinned I4D1F exclusion artifact failed closed."""


def _fail(message: str) -> NoReturn:
    raise I4D1FForbiddenAuthorityError(message)


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise I4D1FForbiddenAuthorityError(
            "I4D1F forbidden-authority value is not canonical JSON"
        ) from exc


def _reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"I4D1F forbidden-authority JSON duplicates key {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> NoReturn:
    _fail(f"I4D1F forbidden-authority JSON contains non-finite {token}")


def _strict_json(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("ascii", "strict"),
            object_pairs_hook=_reject_pairs,
            parse_constant=_reject_constant,
        )
    except I4D1FForbiddenAuthorityError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise I4D1FForbiddenAuthorityError(f"{label} is not strict JSON") from exc
    if type(value) is not dict:
        _fail(f"{label} is not one JSON object")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is not lowercase SHA-256")
    return value


def _exact_dict(value: object, keys: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != keys:
        _fail(f"{label} has a non-exact shape")
    return value


def _positive_int(value: object, label: str, *, allow_zero: bool = False) -> int:
    lower = 0 if allow_zero else 1
    if type(value) is not int or not lower <= value <= (1 << 63) - 1:
        _fail(f"{label} is out of range")
    return value


def _release_mint(key: int, reference: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0] is reference:
            del _MINTS[key]


def _retain_mint(instance: object, digest: str) -> object:
    witness = object()
    key = id(instance)
    reference = weakref.ref(
        instance,
        lambda observed, retained_key=key: _release_mint(retained_key, observed),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("I4D1F forbidden-authority mint identity collided")
        _MINTS[key] = (reference, digest, witness)
    return witness


def _mint_is_current(instance: object, digest: object, witness: object) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and retained[1] == digest
            and retained[2] is witness
        )


def _read_fixed_artifact_bytes(path: Path) -> bytes:
    """Read one fixed artifact through held directory and file descriptors."""
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if type(nofollow) is not int or nofollow == 0:
        _fail("I4D1F forbidden-authority no-follow support is unavailable")
    absolute_parent = Path(os.path.abspath(path.parent))
    try:
        resolved_parent = path.parent.resolve(strict=True)
        expected_parent = os.stat(resolved_parent, follow_symlinks=False)
    except OSError as exc:
        raise I4D1FForbiddenAuthorityError(
            "I4D1F forbidden-authority artifact parent is unavailable"
        ) from exc
    if resolved_parent != absolute_parent or not stat.S_ISDIR(expected_parent.st_mode):
        _fail("I4D1F forbidden-authority artifact parent uses symlink traversal")
    directory_fd = -1
    descriptor = -1
    try:
        directory_flags = os.O_RDONLY | os.O_CLOEXEC | nofollow
        directory_flags |= getattr(os, "O_DIRECTORY", 0)
        directory_fd = os.open(resolved_parent, directory_flags)
        opened_parent = os.fstat(directory_fd)
        if (
            not stat.S_ISDIR(opened_parent.st_mode)
            or (opened_parent.st_dev, opened_parent.st_ino)
            != (expected_parent.st_dev, expected_parent.st_ino)
        ):
            _fail("I4D1F forbidden-authority artifact parent identity changed")
        descriptor = os.open(
            path.name,
            os.O_RDONLY | os.O_CLOEXEC | nofollow | getattr(os, "O_NONBLOCK", 0),
            dir_fd=directory_fd,
        )
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or not 1 <= before.st_size <= _MAX_ARTIFACT_BYTES
        ):
            _fail("I4D1F forbidden-authority artifact is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size + 1
        while remaining:
            chunk = os.read(descriptor, min(16 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        parent_after = os.fstat(directory_fd)

        def identity(row: os.stat_result) -> tuple[int, ...]:
            return (
                row.st_dev,
                row.st_ino,
                row.st_mode,
                row.st_size,
                row.st_mtime_ns,
                row.st_ctime_ns,
            )

        try:
            visible_parent = os.stat(absolute_parent, follow_symlinks=False)
            visible_file = os.stat(
                path.name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise I4D1FForbiddenAuthorityError(
                "I4D1F forbidden-authority artifact path identity changed"
            ) from exc
        if (
            identity(before) != identity(after)
            or len(raw) != before.st_size
            or len(raw) > _MAX_ARTIFACT_BYTES
            or (parent_after.st_dev, parent_after.st_ino)
            != (opened_parent.st_dev, opened_parent.st_ino)
            or (visible_parent.st_dev, visible_parent.st_ino)
            != (opened_parent.st_dev, opened_parent.st_ino)
            or (visible_file.st_dev, visible_file.st_ino)
            != (before.st_dev, before.st_ino)
        ):
            _fail("I4D1F forbidden-authority artifact changed during descriptor read")
        return raw
    except I4D1FForbiddenAuthorityError:
        raise
    except OSError as exc:
        raise I4D1FForbiddenAuthorityError(
            "I4D1F forbidden-authority artifact is unavailable"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if directory_fd >= 0:
            os.close(directory_fd)


@dataclass(frozen=True, order=True, slots=True)
class ForbiddenDigestRow:
    """One named, observation-derived digest from the published I4D1F report."""

    source_id: str
    sha256: str

    def __post_init__(self) -> None:
        if type(self.source_id) is not str or self.source_id not in _SOURCE_IDS:
            _fail("I4D1F forbidden digest source id is unknown")
        _digest(self.sha256, "I4D1F forbidden digest")

    def canonical_payload(self) -> dict[str, str]:
        return {"sha256": self.sha256, "source_id": self.source_id}


def _parse_artifact_bytes(
    raw: bytes,
) -> tuple[dict[str, object], tuple[ForbiddenDigestRow, ...]]:
    if type(raw) is not bytes or not 1 <= len(raw) <= _MAX_ARTIFACT_BYTES:
        _fail("I4D1F forbidden-authority artifact bytes are invalid")
    document = _strict_json(raw, "I4D1F forbidden-authority artifact")
    _exact_dict(document, {"artifact", "artifact_sha256"}, "I4D1F artifact")
    artifact = _exact_dict(
        document["artifact"],
        {
            "forbidden_digest_rows",
            "profile",
            "schema",
            "source_commit",
            "source_report_path",
            "source_report_raw_sha256",
        },
        "I4D1F artifact payload",
    )
    if raw != _canonical_bytes(document) + b"\n":
        _fail("I4D1F forbidden-authority artifact bytes are not canonical")
    artifact_sha256 = _digest(document["artifact_sha256"], "I4D1F artifact digest")
    if (
        artifact_sha256 != ARTIFACT_SHA256
        or hashlib.sha256(_DOMAIN + _canonical_bytes(artifact)).hexdigest()
        != artifact_sha256
        or hashlib.sha256(raw).hexdigest() != ARTIFACT_RAW_SHA256
    ):
        _fail("I4D1F forbidden-authority artifact digest differs")
    if (
        artifact["schema"] != SCHEMA
        or artifact["profile"] != PROFILE
        or artifact["source_commit"] != SOURCE_COMMIT
        or type(artifact["source_commit"]) is not str
        or _COMMIT_RE.fullmatch(artifact["source_commit"]) is None
        or artifact["source_report_path"] != SOURCE_REPORT_PATH
        or artifact["source_report_raw_sha256"] != SOURCE_REPORT_RAW_SHA256
    ):
        _fail("I4D1F forbidden-authority artifact lineage differs")
    raw_rows = artifact["forbidden_digest_rows"]
    if type(raw_rows) is not list or len(raw_rows) != FORBIDDEN_DIGEST_ROW_COUNT:
        _fail("I4D1F forbidden digest table is incomplete")
    rows: list[ForbiddenDigestRow] = []
    for value in raw_rows:
        row = _exact_dict(value, {"sha256", "source_id"}, "I4D1F digest row")
        rows.append(ForbiddenDigestRow(row["source_id"], row["sha256"]))
    result = tuple(rows)
    if (
        result != tuple(sorted(result))
        or tuple(row.source_id for row in result) != _SOURCE_IDS
        or len({row.sha256 for row in result}) != len(result)
    ):
        _fail("I4D1F forbidden digest table is not exact and canonical")
    return artifact, result


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class I4D1FForbiddenAuthoritySources:
    """Pinned exact known-digest exclusions; never proof of non-derivation."""

    artifact_sha256: str
    artifact_raw_sha256: str
    source_commit: str
    source_report_path: str
    source_report_raw_sha256: str
    profile: str
    forbidden_digest_rows: tuple[ForbiddenDigestRow, ...]
    forbidden_authority_source_sha256s: tuple[str, ...]
    known_i4d1f_forbidden_source_set_bound: bool
    coverage_derivation_absence_proven: bool
    non_authoritative: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _raw: bytes = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        raw: bytes,
        rows: tuple[ForbiddenDigestRow, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("I4D1FForbiddenAuthoritySources is loader-minted")
        effective = tuple(sorted({
            *(row.sha256 for row in rows),
            SOURCE_REPORT_RAW_SHA256,
            ARTIFACT_SHA256,
            ARTIFACT_RAW_SHA256,
        }))
        if len(effective) != EFFECTIVE_FORBIDDEN_SOURCE_COUNT:
            _fail("I4D1F effective forbidden source table is incomplete")
        witness = _retain_mint(self, ARTIFACT_SHA256)
        values: dict[str, object] = {
            "artifact_sha256": ARTIFACT_SHA256,
            "artifact_raw_sha256": ARTIFACT_RAW_SHA256,
            "source_commit": SOURCE_COMMIT,
            "source_report_path": SOURCE_REPORT_PATH,
            "source_report_raw_sha256": SOURCE_REPORT_RAW_SHA256,
            "profile": PROFILE,
            "forbidden_digest_rows": rows,
            "forbidden_authority_source_sha256s": effective,
            "known_i4d1f_forbidden_source_set_bound": True,
            "coverage_derivation_absence_proven": False,
            "non_authoritative": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "_raw": raw,
            "_provenance": token,
            "_mint_witness": witness,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def canonical_payload(self) -> dict[str, object]:
        if (
            self._provenance is not _TOKEN
            or not _mint_is_current(
                self, self.artifact_sha256, self._mint_witness
            )
            or type(self._raw) is not bytes
            or self.artifact_sha256 != ARTIFACT_SHA256
            or self.artifact_raw_sha256 != ARTIFACT_RAW_SHA256
            or self.source_commit != SOURCE_COMMIT
            or self.source_report_path != SOURCE_REPORT_PATH
            or self.source_report_raw_sha256 != SOURCE_REPORT_RAW_SHA256
            or self.profile != PROFILE
            or type(self.forbidden_digest_rows) is not tuple
            or type(self.forbidden_authority_source_sha256s) is not tuple
            or len(self.forbidden_authority_source_sha256s)
            != EFFECTIVE_FORBIDDEN_SOURCE_COUNT
            or self.forbidden_authority_source_sha256s
            != tuple(sorted(set(self.forbidden_authority_source_sha256s)))
            or self.known_i4d1f_forbidden_source_set_bound is not True
            or self.coverage_derivation_absence_proven is not False
            or self.non_authoritative is not True
            or self.live_collector_provenance_bound is not False
            or self.gap_free_history is not False
            or self.confinement_complete is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
        ):
            _fail("I4D1F forbidden-authority provenance is stale")
        artifact, rows = _parse_artifact_bytes(self._raw)
        expected_effective = tuple(sorted({
            *(row.sha256 for row in rows),
            SOURCE_REPORT_RAW_SHA256,
            ARTIFACT_SHA256,
            ARTIFACT_RAW_SHA256,
        }))
        if (
            rows != self.forbidden_digest_rows
            or expected_effective != self.forbidden_authority_source_sha256s
        ):
            _fail("I4D1F forbidden-authority retained evidence differs")
        return {
            **artifact,
            "artifact_raw_sha256": self.artifact_raw_sha256,
            "artifact_sha256": self.artifact_sha256,
            "confinement_complete": False,
            "coverage_derivation_absence_proven": False,
            "effective_forbidden_authority_source_sha256s": list(
                self.forbidden_authority_source_sha256s
            ),
            "gap_free_history": False,
            "known_i4d1f_forbidden_source_set_bound": True,
            "live_collector_provenance_bound": False,
            "non_authoritative": True,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "verifier_authority": False,
        }

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "I4D1FForbiddenAuthoritySources cannot be serialized as authority"
        )


def load_phase1d5_i4d1f_forbidden_authority_sources(
) -> I4D1FForbiddenAuthoritySources:
    """Load the one pinned, prior-published I4D1F exclusion artifact."""
    raw = _read_fixed_artifact_bytes(_ARTIFACT)
    _artifact, rows = _parse_artifact_bytes(raw)
    result = I4D1FForbiddenAuthoritySources(_TOKEN, raw=raw, rows=rows)
    result.canonical_payload()
    return result


def derive_i4d1f_forbidden_digest_rows(
    report_raw: bytes,
) -> tuple[ForbiddenDigestRow, ...]:
    """Derive the exact 33-row artifact table from the committed I4D1F report."""
    if type(report_raw) is not bytes or not 1 <= len(report_raw) <= _MAX_REPORT_BYTES:
        _fail("I4D1F source report bytes are invalid")
    report = _strict_json(report_raw, "I4D1F source report")
    _exact_dict(report, _REPORT_KEYS, "I4D1F source report")
    if (
        report["schema"] != "forward-edge-confined-history-same-carrier-i4d1f-report-v1"
        or report["captured_at"] != "2026-07-20"
        or report["status"] != "verified_non_authoritative"
        or report["profile"] != PROFILE
    ):
        _fail("I4D1F source report lineage differs")
    _digest(report["application_sha256"], "I4D1F application digest")
    _digest(
        report["committed_runtime_policy_lineage_sha256"],
        "I4D1F runtime-policy lineage",
    )
    object_sha256s = report["object_sha256s"]
    if (
        type(object_sha256s) is not list
        or len(object_sha256s) != 5
        or any(_SHA256_RE.fullmatch(value) is None for value in object_sha256s
               if type(value) is str)
        or any(type(value) is not str for value in object_sha256s)
    ):
        _fail("I4D1F source report object digests differ")
    history = report["history_sources"]
    if type(history) is not list or len(history) != 5:
        _fail("I4D1F source report history table is incomplete")
    rows: list[ForbiddenDigestRow] = []
    observed_digest_paths: set[str] = set()
    for index, value in enumerate(history):
        row = _exact_dict(value, _HISTORY_KEYS, "I4D1F history source")
        _positive_int(row["row_count"], "I4D1F history row count")
        for field in (
            "canonical_json_sha256",
            "normalized_sequence_sha256",
            "plan_sha256",
            "raw_transcript_sha256",
        ):
            source_id = f"history.{index}.{field.removesuffix('_sha256')}"
            rows.append(ForbiddenDigestRow(source_id, row[field]))
            observed_digest_paths.add(source_id)
    coverage = _exact_dict(report["coverage"], _COVERAGE_KEYS, "I4D1F coverage")
    for key, value in coverage.items():
        if key.endswith("_sha256"):
            source_id = f"coverage.{key.removesuffix('_sha256')}"
            rows.append(ForbiddenDigestRow(source_id, value))
            observed_digest_paths.add(source_id)
        else:
            _positive_int(value, f"I4D1F coverage {key}")
    carrier = _exact_dict(
        report["saved_carrier"], _CARRIER_KEYS, "I4D1F saved carrier"
    )
    if (
        carrier["published_before_binding"] is not True
        or carrier["distinct_from_every_history_source"] is not True
    ):
        _fail("I4D1F saved carrier publication boundary differs")
    _positive_int(carrier["row_count"], "I4D1F saved carrier row count")
    for field in (
        "canonical_json_sha256",
        "normalized_sequence_sha256",
        "raw_transcript_sha256",
    ):
        source_id = f"saved_carrier.{field.removesuffix('_sha256')}"
        rows.append(ForbiddenDigestRow(source_id, carrier[field]))
        observed_digest_paths.add(source_id)
    bindings = _exact_dict(
        report["binding_sha256s"], _BINDING_KEYS, "I4D1F bindings"
    )
    for key, value in bindings.items():
        source_id = f"binding.{key}"
        rows.append(ForbiddenDigestRow(source_id, value))
        observed_digest_paths.add(source_id)
    scalar_rows = (
        ("same_carrier.input_set", report["same_carrier_input_set_sha256"]),
    )
    for source_id, value in scalar_rows:
        rows.append(ForbiddenDigestRow(source_id, value))
        observed_digest_paths.add(source_id)
    index = _exact_dict(report["runtime_index"], _INDEX_KEYS, "I4D1F runtime index")
    program = _exact_dict(
        report["runtime_program"], _PROGRAM_KEYS, "I4D1F runtime program"
    )
    replay = _exact_dict(
        report["replay_summary"], _REPLAY_KEYS, "I4D1F replay summary"
    )
    for prefix, value in (("runtime_index", index), ("runtime_program", program), ("replay_summary", replay)):
        for key, nested in value.items():
            if key.endswith("_sha256"):
                source_id = f"{prefix}.{key.removesuffix('_sha256')}"
                rows.append(ForbiddenDigestRow(source_id, nested))
                observed_digest_paths.add(source_id)
            elif prefix != "replay_summary" or key != "elapsed_seconds":
                if type(nested) is bool:
                    continue
                _positive_int(nested, f"I4D1F {prefix} {key}", allow_zero=True)
    if (
        replay["canonical_sources_revalidated"] is not True
        or replay["committed_pre_root_policy_replayed"] is not True
        or replay["static_lineage_cross_checked"] is not True
        or replay["decoder_gap_count"] != 0
        or type(replay["elapsed_seconds"]) not in {int, float}
        or replay["elapsed_seconds"] <= 0
    ):
        _fail("I4D1F replay evidence differs")
    diagnostic = _exact_dict(
        report["diagnostic_rejection"],
        _DIAGNOSTIC_KEYS,
        "I4D1F diagnostic rejection",
    )
    if (
        diagnostic["three_source_attempt_rejected"] is not True
        or diagnostic["publication_order_bug_fixed_and_regressed"] is not True
        or type(diagnostic["rejected_carrier_reused_as_coverage_source"])
        is not bool
    ):
        _fail("I4D1F diagnostic rejection evidence differs")
    _positive_int(
        diagnostic["unobserved_route_ordinal"],
        "I4D1F diagnostic route ordinal",
        allow_zero=True,
    )
    boundaries = _exact_dict(
        report["boundaries"], _BOUNDARY_KEYS, "I4D1F boundaries"
    )
    true_boundaries = {
        "same_carrier_i3m_i3p_bound",
        "ordered_transform_occurrences_evaluated",
        "runtime_effect_addresses_bound",
    }
    if any(
        value is not (key in true_boundaries)
        for key, value in boundaries.items()
    ):
        _fail("I4D1F source report authority boundary differs")
    result = tuple(sorted(rows))
    if (
        len(result) != FORBIDDEN_DIGEST_ROW_COUNT
        or tuple(row.source_id for row in result) != _SOURCE_IDS
        or observed_digest_paths != set(_SOURCE_IDS)
        or len({row.sha256 for row in result}) != len(result)
    ):
        _fail("I4D1F source report digest coverage is incomplete")
    if hashlib.sha256(report_raw).hexdigest() != SOURCE_REPORT_RAW_SHA256:
        _fail("I4D1F source report raw digest differs")
    return result

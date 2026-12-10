"""Bind compact pre-root transitions to exact held-object instruction paths.

``PTRACE_SINGLEBLOCK`` stops at the next *taken* branch on x86-64.  A single
observed transition can therefore contain ordinary instructions and any number
of untaken conditional branches.  This module walks that exact fallthrough
path using only provenance-minted immutable-object decoder results.

The binding is deliberately non-authoritative.  It identifies unresolved
dynamic RET targets, register-based RSP transforms, SSP activation, r13
evolution, and counted-loop aggregation instead of treating any of them as a
fixed or independently authorized edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import NoReturn

from .forward_edge_disassembly import ExactDecodedInstruction
from .forward_edge_live_decoder import IndirectSiteRule, ObjectRelativeLocation
from .forward_edge_pre_root_history import (
    MAX_COMPACT_BYTES,
    MAX_SOURCE_CAPTURE_BYTES,
    MAX_TRANSITIONS,
    PreRootHistoryError,
    validate_pre_root_history_site_graph,
)
from .forward_edge_tool_runner import ImmutableObjectDecodeResult, ToolRunnerError
from .forward_edge_rsp_transform import (
    ExactDynamicRspTransform,
    ExactRegisterRspTransform,
    ExactRspTransform,
    ExactSspTransform,
    RspTransformError,
    decode_raw_rsp_effect,
    decode_raw_ssp_effect,
)


SCHEMA = "forward-edge-pre-root-next-taken-path-binding-v1"
BACKEND = "held-object-next-taken-path-decoder-x86_64-v1"
TRANSFORM_REGISTRY_SCHEMA = "forward-edge-pre-root-transform-capture-registry-v1"
TRANSFORM_REGISTRY_BACKEND = (
    "held-object-instruction-local-transform-capture-registry-x86_64-v1"
)
TRANSFORM_INPUT_BINDING_SCHEMA = (
    "forward-edge-pre-root-transform-input-binding-v2"
)
TRANSFORM_INPUT_COVERAGE_BINDING_SCHEMA = (
    "forward-edge-pre-root-transform-input-binding-v3"
)
TRANSFORM_INPUT_BINDING_BACKEND = (
    "held-path-same-carrier-transform-input-replay-x86_64-v2"
)
TRANSFORM_INPUT_COVERAGE_BINDING_BACKEND = (
    "held-path-coverage-transform-input-replay-x86_64-v3"
)
RETURN_REGISTRY_SCHEMA = "forward-edge-pre-root-return-capture-registry-v1"
RETURN_REGISTRY_BACKEND = (
    "held-object-return-word-capture-registry-x86_64-v1"
)
RETURN_WORD_BINDING_SCHEMA = "forward-edge-pre-root-return-word-binding-v1"
RETURN_WORD_BINDING_BACKEND = "held-path-live-return-word-replay-x86_64-v1"
RETURN_WORD_COVERAGE_BINDING_SCHEMA = (
    "forward-edge-pre-root-return-word-binding-v2"
)
RETURN_WORD_COVERAGE_BINDING_BACKEND = (
    "held-path-coverage-return-word-replay-x86_64-v2"
)
MAX_PATHS = 100_000
MAX_PATH_INSTRUCTIONS = 8_192
MAX_PATH_BYTES = 32_768
MAX_TOTAL_PATH_INSTRUCTIONS = 2_000_000
MAX_HELD_OBJECT_BYTES = 64 * 1024 * 1024
MAX_PRE_ROOT_EVIDENCE_CARRIER_BYTES = 384 * 1024 * 1024
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_TOKEN = object()
_TRANSFORM_REGISTRY_TOKEN = object()
_TRANSFORM_INPUT_BINDING_TOKEN = object()
_RETURN_REGISTRY_TOKEN = object()
_RETURN_WORD_BINDING_TOKEN = object()


class PreRootPathError(RuntimeError):
    """Held decoder evidence cannot bind one compact pre-root path."""


def _deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("pre-root path deadline must be finite")
    return float(value)


def _check_deadline(value: float | None, stage: str) -> None:
    if value is not None and time.monotonic() >= value:
        raise PreRootPathError(f"pre-root path deadline expired {stage}")


def _canonical_bytes(value: object, label: str) -> bytes:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise PreRootPathError(f"{label} is not canonical JSON") from exc
    if len(encoded) > MAX_COMPACT_BYTES:
        raise PreRootPathError(f"{label} exceeds hard byte capacity")
    return encoded


def _canonical_digest_bounded(
    value: object,
    label: str,
    *,
    maximum_bytes: int,
    deadline_monotonic: float | None = None,
) -> str:
    """Stream-hash canonical JSON without materializing a large carrier."""
    digest = hashlib.sha256()
    encoded_size = 0
    next_deadline_check = 1024 * 1024
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    try:
        for piece in encoder.iterencode(value):
            encoded = piece.encode("ascii")
            encoded_size += len(encoded)
            if encoded_size > maximum_bytes:
                raise PreRootPathError(f"{label} exceeds hard byte capacity")
            digest.update(encoded)
            if encoded_size >= next_deadline_check:
                _check_deadline(deadline_monotonic, f"during {label}")
                next_deadline_check = encoded_size + 1024 * 1024
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise PreRootPathError(f"{label} is not canonical JSON") from exc
    return digest.hexdigest()


def _snapshot_bound_history_rows(
    history_capture: object,
    *,
    expected_digest: str,
    expected_row_count: int,
    observed_ordinals: set[int],
    deadline_monotonic: float | None,
    transform_routes_by_source: dict[
        tuple[int, int, int], dict[tuple[object, ...], int]
    ] | None = None,
    matched_transform_ordinals: dict[int, int] | None = None,
) -> dict[int, object]:
    """Hash a large history incrementally and freeze only referenced rows."""
    if type(history_capture) is not dict:
        raise PreRootPathError("transform input history binding is stale")
    metadata = {
        "normalized_sequence_sha256": history_capture.get(
            "normalized_sequence_sha256"
        ),
        "row_count": history_capture.get("row_count"),
    }
    rows = history_capture.get("normalized_rows")
    if (
        type(rows) is not list
        or len(rows) != expected_row_count
        or metadata["row_count"] != expected_row_count
        or metadata["normalized_sequence_sha256"] != expected_digest
    ):
        raise PreRootPathError("transform input history binding is stale")
    digest = hashlib.sha256()
    digest.update(b"[")
    encoded_size = 1
    selected: dict[int, object] = {}
    matched_transform_ordinals_local: dict[int, int] = {}
    transform_targets_by_source = (
        {
            source: {route_key[:2] for route_key in routes}
            for source, routes in transform_routes_by_source.items()
        }
        if transform_routes_by_source is not None
        else {}
    )
    for ordinal, row in enumerate(rows):
        if ordinal % 256 == 0:
            _check_deadline(deadline_monotonic, "during transform history binding")
        try:
            encoded = json.dumps(
                row,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode("ascii")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise PreRootPathError(
                "transform input history is not canonical JSON"
            ) from exc
        encoded_size += len(encoded) + (1 if ordinal else 0)
        if encoded_size + 1 > MAX_SOURCE_CAPTURE_BYTES:
            raise PreRootPathError(
                "transform input history exceeds source byte capacity"
            )
        if ordinal:
            digest.update(b",")
        digest.update(encoded)
        if ordinal in observed_ordinals:
            selected[ordinal] = json.loads(encoded)
        if type(row) is dict and type(row.get("before")) is dict:
            before = row["before"]
            source_key = (
                before.get("object_index"),
                before.get("virtual_address"),
                before.get("file_offset"),
            )
            expected_routes = (
                transform_routes_by_source.get(source_key)
                if transform_routes_by_source is not None
                else None
            )
            if expected_routes is not None:
                after = row.get("after")
                rsp_relation = _history_relation_tuple(row.get("rsp_relation"))
                ssp_relation = _history_relation_tuple(row.get("ssp_relation"))
                if type(after) is not dict or rsp_relation is None or ssp_relation is None:
                    raise PreRootPathError(
                        "transform-bearing history route is malformed"
                    )
                route_key = (
                    after.get("object_index"),
                    after.get("virtual_address"),
                    row.get("repeat_count"),
                    row.get("stop_class"),
                    row.get("trap_code"),
                    row.get("r13_changed"),
                    rsp_relation,
                    ssp_relation,
                )
                route_id = expected_routes.get(route_key)
                if (
                    route_id is None
                    and route_key[:2] in transform_targets_by_source[source_key]
                ):
                    raise PreRootPathError(
                        "transform-bearing history route is unrecognized"
                    )
                if route_id is not None:
                    matched_transform_ordinals_local[ordinal] = route_id
    digest.update(b"]")
    if (
        len(rows) != expected_row_count
        or digest.hexdigest() != expected_digest
        or set(selected) != observed_ordinals
    ):
        raise PreRootPathError("transform input history binding is stale")
    if matched_transform_ordinals is not None:
        matched_transform_ordinals.update(matched_transform_ordinals_local)
    return selected


def _history_relation_tuple(value: object) -> tuple[object, ...] | None:
    """Decode one normalized history relation without accepting extra fields."""
    if type(value) is not dict or type(value.get("kind")) is not str:
        return None
    kind = value["kind"]
    if (
        kind == "observed_fixed"
        and set(value) == {"delta", "kind"}
        and type(value.get("delta")) is int
        and _INT64_MIN <= value["delta"] <= _INT64_MAX
    ):
        return ("f", value["delta"])
    if kind in {"activated", "unavailable", "unresolved"} and set(value) == {
        "kind"
    }:
        return ({"activated": "a", "unavailable": "u", "unresolved": "x"}[kind],)
    if (
        kind == "observed_register_restore"
        and value == {"kind": kind, "source_register": "r13"}
    ):
        return ("r13",)
    if (
        kind == "observed_register_align_down"
        and set(value) == {"alignment", "kind", "post_add", "source_register"}
        and value.get("source_register") == "r13"
        and type(value.get("alignment")) is int
        and 1 <= value["alignment"] < 1 << 64
        and value["alignment"] & (value["alignment"] - 1) == 0
        and type(value.get("post_add")) is int
        and _INT64_MIN <= value["post_add"] <= _INT64_MAX
    ):
        return ("r13&", value["alignment"], value["post_add"])
    return None


def _snapshot_site_graph(site_graph: object) -> dict[str, object]:
    """Freeze mutable caller input before validating or walking it."""
    encoded = _canonical_bytes(site_graph, "pre-root site graph")
    try:
        snapshot = json.loads(encoded)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("pre-root site graph snapshot failed") from exc
    try:
        validate_pre_root_history_site_graph(snapshot)
    except PreRootHistoryError as exc:
        raise PreRootPathError("pre-root site graph is invalid") from exc
    return snapshot


def _checked_delta(total: int, delta: int, label: str) -> int:
    result = total + delta
    if not _INT64_MIN <= result <= _INT64_MAX:
        raise PreRootPathError(f"{label} exceeds signed 64-bit capacity")
    return result


def _is_digest(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _valid_relation(value: object) -> bool:
    if type(value) is not tuple or not value or type(value[0]) is not str:
        return False
    if value[0] == "f":
        return (
            len(value) == 2
            and type(value[1]) is int
            and _INT64_MIN <= value[1] <= _INT64_MAX
        )
    if value[0] in {"a", "r13", "u", "x"}:
        return len(value) == 1
    if value[0] == "r13&":
        return (
            len(value) == 3
            and type(value[1]) is int
            and 1 <= value[1] <= 1 << 63
            and value[1] & (value[1] - 1) == 0
            and type(value[2]) is int
            and _INT64_MIN <= value[2] <= _INT64_MAX
        )
    return False


@dataclass(frozen=True, order=True, slots=True)
class PreRootDecodedPath:
    """One deduplicated transition shape and its exact structural outcome."""

    source_site_id: int
    target_site_id: int
    stop_class: str
    trap_code: int
    r13_changed: bool
    rsp_relation: tuple[object, ...]
    ssp_relation: tuple[object, ...]
    structure_decoded: bool
    target_bound: bool
    terminator: str
    instruction_count: int
    byte_count: int
    fixed_rsp_delta: int | None
    fixed_ssp_delta: int | None
    unresolved_reasons: tuple[str, ...]
    path_sha256: str

    def __post_init__(self) -> None:
        for value, label in (
            (self.source_site_id, "source site id"),
            (self.target_site_id, "target site id"),
        ):
            if type(value) is not int or not 0 <= value < MAX_PATHS:
                raise ValueError(f"{label} is outside hard capacity")
        if self.stop_class not in {
            "branch", "counted_cycle", "counted_loop", "root", "syscall"
        }:
            raise ValueError("decoded path stop class is unsupported")
        if type(self.trap_code) is not int or not 0 <= self.trap_code <= 6:
            raise ValueError("decoded path trap code is unsupported")
        if type(self.r13_changed) is not bool:
            raise ValueError("decoded path r13 flag must be exact bool")
        if not _valid_relation(self.rsp_relation) or not _valid_relation(
            self.ssp_relation
        ):
            raise ValueError("decoded path register relations must be tuples")
        if type(self.structure_decoded) is not bool or type(self.target_bound) is not bool:
            raise ValueError("decoded path state flags must be exact bool")
        if not self.structure_decoded and self.target_bound:
            raise ValueError("an undecoded path cannot bind its target")
        if self.terminator not in {
            "call_direct",
            "call_indirect",
            "bootstrap_breakpoint",
            "conditional",
            "counted_aggregate",
            "jump_direct",
            "jump_indirect",
            "ret",
            "root_breakpoint",
            "syscall",
            "trap",
        }:
            raise ValueError("decoded path terminator must be nonempty")
        if (
            type(self.instruction_count) is not int
            or not 0 <= self.instruction_count <= MAX_PATH_INSTRUCTIONS
            or type(self.byte_count) is not int
            or not 0 <= self.byte_count <= MAX_PATH_BYTES
        ):
            raise ValueError("decoded path size exceeds hard capacity")
        for value, label in (
            (self.fixed_rsp_delta, "decoded path RSP delta"),
            (self.fixed_ssp_delta, "decoded path SSP delta"),
        ):
            if value is not None and (
                type(value) is not int or not _INT64_MIN <= value <= _INT64_MAX
            ):
                raise ValueError(f"{label} must fit signed 64 bits")
        if (
            type(self.unresolved_reasons) is not tuple
            or self.unresolved_reasons != tuple(sorted(set(self.unresolved_reasons)))
            or any(type(item) is not str or not item for item in self.unresolved_reasons)
            or (not self.target_bound and not self.unresolved_reasons)
        ):
            raise ValueError("decoded path unresolved reasons are noncanonical")
        expected_reasons = {
            reason
            for reason in (
                _relation_reason("rsp", self.rsp_relation),
                _relation_reason("ssp", self.ssp_relation),
                "r13_evolution" if self.r13_changed else None,
            )
            if reason is not None
        }
        if not expected_reasons.issubset(self.unresolved_reasons):
            raise ValueError("decoded path omits unresolved register evidence")
        if self.structure_decoded is False and (
            self.stop_class not in {"counted_cycle", "counted_loop"}
            or self.terminator != "counted_aggregate"
            or "counted_register_evolution" not in self.unresolved_reasons
        ):
            raise ValueError("only counted aggregates may remain structurally unresolved")
        if (
            self.structure_decoded
            and self.fixed_rsp_delta is None
            and "rsp_transform_inputs_unobserved" not in self.unresolved_reasons
        ):
            raise ValueError("decoded path omits dynamic RSP transform evidence")
        if (
            self.structure_decoded
            and self.fixed_ssp_delta is None
            and "ssp_transform_inputs_unobserved" not in self.unresolved_reasons
        ):
            raise ValueError("decoded path omits dynamic SSP transform evidence")
        if self.terminator == "ret" and (
            self.target_bound
            or "ret_ordinary_shadow_words" not in self.unresolved_reasons
        ):
            raise ValueError("decoded RET lacks dynamic return-word evidence")
        if self.terminator == "bootstrap_breakpoint" and (
            self.stop_class != "branch"
            or self.trap_code != 1
            or self.source_site_id != self.target_site_id
            or not self.structure_decoded
            or not self.target_bound
            or self.instruction_count != 0
            or self.byte_count != 0
            or self.fixed_rsp_delta != 0
            or self.fixed_ssp_delta != 0
            or "bootstrap_software_breakpoint" not in self.unresolved_reasons
        ):
            raise ValueError("decoded bootstrap breakpoint boundary is stale")
        if self.terminator == "root_breakpoint" and (
            self.stop_class != "root"
            or self.trap_code != 4
            or self.source_site_id != self.target_site_id
            or not self.structure_decoded
            or not self.target_bound
            or self.instruction_count != 0
            or self.byte_count != 0
            or self.fixed_rsp_delta != 0
            or self.fixed_ssp_delta != 0
            or "root_hardware_breakpoint" not in self.unresolved_reasons
        ):
            raise ValueError("decoded root breakpoint boundary is stale")
        if (
            not _is_digest(self.path_sha256)
        ):
            raise ValueError("decoded path digest must be lowercase SHA-256")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "byte_count": self.byte_count,
            "fixed_rsp_delta": self.fixed_rsp_delta,
            "fixed_ssp_delta": self.fixed_ssp_delta,
            "instruction_count": self.instruction_count,
            "path_sha256": self.path_sha256,
            "r13_changed": self.r13_changed,
            "rsp_relation": list(self.rsp_relation),
            "source_site_id": self.source_site_id,
            "ssp_relation": list(self.ssp_relation),
            "stop_class": self.stop_class,
            "structure_decoded": self.structure_decoded,
            "target_bound": self.target_bound,
            "target_site_id": self.target_site_id,
            "terminator": self.terminator,
            "trap_code": self.trap_code,
            "unresolved_reasons": list(self.unresolved_reasons),
        }


@dataclass(frozen=True, slots=True, init=False)
class PreRootPathBinding:
    """Runner-provenance-bound path table with every authority kept false."""

    site_graph_sha256: str
    decoded_object_result_sha256s: tuple[tuple[int, str], ...]
    indirect_site_rule_sha256s: tuple[str, ...]
    paths: tuple[PreRootDecodedPath, ...]
    transition_path_ids: tuple[int, ...]
    held_decoder_provenance_bound: bool
    held_site_windows_bound: bool
    branch_transition_paths_decoded: bool
    transition_targets_bound: bool
    fixed_rsp_history_bound: bool
    fixed_ssp_history_bound: bool
    counted_evolution_bound: bool
    transform_aware_rsp_history_bound: bool
    r13_history_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    binding_sha256: str
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        site_graph_sha256: str,
        decoded_object_result_sha256s: tuple[tuple[int, str], ...],
        indirect_site_rule_sha256s: tuple[str, ...],
        paths: tuple[PreRootDecodedPath, ...],
        transition_path_ids: tuple[int, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("pre-root path binding is builder-minted")
        branch_paths = tuple(
            item for item in paths if item.stop_class in {"branch", "syscall"}
        )
        branch_decoded = bool(branch_paths) and all(
            item.structure_decoded for item in branch_paths
        )
        targets_bound = all(item.target_bound for item in paths)
        fixed_rsp_bound = all(
            item.rsp_relation[0] == "f"
            and item.fixed_rsp_delta == item.rsp_relation[1]
            for item in paths
        )
        fixed_ssp_bound = all(
            item.ssp_relation[0] == "f"
            and item.fixed_ssp_delta == item.ssp_relation[1]
            for item in paths
        )
        values: dict[str, object] = {
            "site_graph_sha256": site_graph_sha256,
            "decoded_object_result_sha256s": decoded_object_result_sha256s,
            "indirect_site_rule_sha256s": indirect_site_rule_sha256s,
            "paths": paths,
            "transition_path_ids": transition_path_ids,
            "held_decoder_provenance_bound": True,
            "held_site_windows_bound": True,
            "branch_transition_paths_decoded": branch_decoded,
            "transition_targets_bound": targets_bound,
            "fixed_rsp_history_bound": fixed_rsp_bound,
            "fixed_ssp_history_bound": fixed_ssp_bound,
            "counted_evolution_bound": False,
            "transform_aware_rsp_history_bound": False,
            "r13_history_bound": False,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "binding_sha256": "",
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        digest = hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest()
        object.__setattr__(self, "binding_sha256", digest)

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _TOKEN:
            raise PreRootPathError("pre-root path binding provenance is stale")
        if (
            type(self.paths) is not tuple
            or not self.paths
            or len(self.paths) > MAX_PATHS
            or any(type(item) is not PreRootDecodedPath for item in self.paths)
            or type(self.transition_path_ids) is not tuple
            or not self.transition_path_ids
            or len(self.transition_path_ids) > MAX_TRANSITIONS
            or any(
                type(item) is not int or not 0 <= item < len(self.paths)
                for item in self.transition_path_ids
            )
        ):
            raise PreRootPathError("pre-root path binding tables are stale")
        for item in self.paths:
            item.__post_init__()
        first_path_ids = tuple(dict.fromkeys(self.transition_path_ids))
        if first_path_ids != tuple(range(len(self.paths))):
            raise PreRootPathError("pre-root path ids do not canonically cover paths")
        if len({
            _canonical_bytes(item.canonical_payload(), "decoded path")
            for item in self.paths
        }) != len(self.paths):
            raise PreRootPathError("pre-root path table contains duplicates")
        if (
            not _is_digest(self.site_graph_sha256)
            or type(self.decoded_object_result_sha256s) is not tuple
            or not self.decoded_object_result_sha256s
            or any(
                type(row) is not tuple
                or len(row) != 2
                or row[0] != index
                or not _is_digest(row[1])
                for index, row in enumerate(self.decoded_object_result_sha256s)
            )
            or type(self.indirect_site_rule_sha256s) is not tuple
            or any(not _is_digest(digest) for digest in self.indirect_site_rule_sha256s)
        ):
            raise PreRootPathError("pre-root path input digests are stale")
        flags = {
            "branch_transition_paths_decoded": self.branch_transition_paths_decoded,
            "confinement_complete": self.confinement_complete,
            "counted_evolution_bound": self.counted_evolution_bound,
            "fixed_rsp_history_bound": self.fixed_rsp_history_bound,
            "fixed_ssp_history_bound": self.fixed_ssp_history_bound,
            "gap_free_history": self.gap_free_history,
            "held_decoder_provenance_bound": self.held_decoder_provenance_bound,
            "held_site_windows_bound": self.held_site_windows_bound,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "non_authoritative": self.non_authoritative,
            "r13_history_bound": self.r13_history_bound,
            "rollout_authority": self.rollout_authority,
            "transform_aware_rsp_history_bound": self.transform_aware_rsp_history_bound,
            "transition_targets_bound": self.transition_targets_bound,
            "verifier_authority": self.verifier_authority,
        }
        expected_false = set(flags) - {
            "branch_transition_paths_decoded",
            "fixed_rsp_history_bound",
            "fixed_ssp_history_bound",
            "held_decoder_provenance_bound",
            "held_site_windows_bound",
            "non_authoritative",
            "transition_targets_bound",
        }
        if (
            any(type(value) is not bool for value in flags.values())
            or flags["non_authoritative"] is not True
            or flags["held_decoder_provenance_bound"] is not True
            or flags["held_site_windows_bound"] is not True
            or any(flags[name] is not False for name in expected_false)
        ):
            raise PreRootPathError("pre-root path authority flags are stale")
        branch_paths = tuple(
            item
            for item in self.paths
            if item.stop_class in {"branch", "syscall"}
        )
        expected_derived = {
            "branch_transition_paths_decoded": bool(branch_paths)
            and all(item.structure_decoded for item in branch_paths),
            "fixed_rsp_history_bound": all(
                item.rsp_relation[0] == "f"
                and item.fixed_rsp_delta == item.rsp_relation[1]
                for item in self.paths
            ),
            "fixed_ssp_history_bound": all(
                item.ssp_relation[0] == "f"
                and item.fixed_ssp_delta == item.ssp_relation[1]
                for item in self.paths
            ),
            "transition_targets_bound": all(
                item.target_bound for item in self.paths
            ),
        }
        if any(flags[name] is not value for name, value in expected_derived.items()):
            raise PreRootPathError("pre-root path derived flags are stale")
        payload: dict[str, object] = {
            "backend": BACKEND,
            "decoded_object_result_sha256s": [
                list(item) for item in self.decoded_object_result_sha256s
            ],
            "flags": flags,
            "indirect_site_rule_sha256s": list(self.indirect_site_rule_sha256s),
            "paths": [item.canonical_payload() for item in self.paths],
            "schema": SCHEMA,
            "site_graph_sha256": self.site_graph_sha256,
            "transition_path_ids": list(self.transition_path_ids),
        }
        return payload

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(),
            "pre-root path binding",
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        unsigned = _canonical_bytes(payload, "pre-root path binding")
        if hashlib.sha256(unsigned).hexdigest() != self.binding_sha256:
            raise PreRootPathError("pre-root path binding digest is stale")
        payload["binding_sha256"] = self.binding_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.canonical_payload(), "pre-root path binding")

    def digest(self) -> str:
        self.canonical_payload()
        return self.binding_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootPathBinding cannot be serialized as authority")


@dataclass(frozen=True, order=True, slots=True)
class PreRootReturnRoute:
    """One exact RET path and the slots a future parent must observe."""

    path_id: int
    source_site_id: int
    target_site_id: int
    source_location: ObjectRelativeLocation
    source_file_offset: int
    target_location: ObjectRelativeLocation
    target_file_offset: int
    ret_location: ObjectRelativeLocation
    ret_file_offset: int
    ret_raw_bytes: bytes
    ret_rsp_delta: int
    ret_ssp_delta: int
    pre_ret_rsp_delta: int | None
    pre_ret_ssp_delta: int | None
    post_transform_rsp_delta: int | None
    post_transform_ssp_delta: int | None
    rsp_relation: tuple[object, ...]
    ssp_relation: tuple[object, ...]
    r13_changed: bool
    shadow_capture_class: str
    instruction_step_required: bool
    transform_route_id: int | None
    instruction_count: int
    byte_count: int
    path_sha256: str

    def __post_init__(self) -> None:
        for value, label in (
            (self.path_id, "return route path id"),
            (self.source_site_id, "return route source site id"),
            (self.target_site_id, "return route target site id"),
        ):
            if type(value) is not int or not 0 <= value < MAX_PATHS:
                raise ValueError(f"{label} is outside hard capacity")
        if any(
            type(location) is not ObjectRelativeLocation
            for location in (
                self.source_location,
                self.target_location,
                self.ret_location,
            )
        ):
            raise ValueError("return route locations have wrong exact type")
        for value, label in (
            (self.source_file_offset, "return route source file offset"),
            (self.target_file_offset, "return route target file offset"),
            (self.ret_file_offset, "return instruction file offset"),
        ):
            if type(value) is not int or not 0 <= value <= (1 << 64) - 1:
                raise ValueError(f"{label} is outside uint64")
        if (
            type(self.ret_raw_bytes) is not bytes
            or self.ret_raw_bytes[:1] not in {b"\xc2", b"\xc3"}
            or len(self.ret_raw_bytes)
            != (3 if self.ret_raw_bytes[:1] == b"\xc2" else 1)
        ):
            raise ValueError("return instruction bytes are not a near RET")
        expected_rsp_delta = 8 + (
            int.from_bytes(self.ret_raw_bytes[1:], "little")
            if self.ret_raw_bytes[0] == 0xC2
            else 0
        )
        if (
            type(self.ret_rsp_delta) is not int
            or self.ret_rsp_delta != expected_rsp_delta
            or type(self.ret_ssp_delta) is not int
            or self.ret_ssp_delta != 8
        ):
            raise ValueError("return instruction stack deltas disagree with bytes")
        for value, label in (
            (self.pre_ret_rsp_delta, "pre-RET RSP delta"),
            (self.pre_ret_ssp_delta, "pre-RET SSP delta"),
            (self.post_transform_rsp_delta, "post-transform RSP delta"),
            (self.post_transform_ssp_delta, "post-transform SSP delta"),
        ):
            if value is not None and (
                type(value) is not int or not _INT64_MIN <= value <= _INT64_MAX
            ):
                raise ValueError(f"{label} must fit signed 64 bits")
        if not _valid_relation(self.rsp_relation) or not _valid_relation(
            self.ssp_relation
        ):
            raise ValueError("return route register relations are malformed")
        if self.rsp_relation[0] != "f":
            raise ValueError("return route total RSP relation is not fixed")
        if type(self.r13_changed) is not bool:
            raise ValueError("return route r13 flag must be exact bool")
        if self.ssp_relation[0] not in {"f", "u"}:
            raise ValueError("return route shadow relation is not capture-safe")
        expected_shadow_class = (
            "unavailable" if self.ssp_relation[0] == "u" else "available"
        )
        if self.shadow_capture_class != expected_shadow_class:
            raise ValueError("return route shadow capture class is stale")
        expected_step = (
            self.pre_ret_rsp_delta is None or self.pre_ret_ssp_delta is None
        )
        if (
            type(self.instruction_step_required) is not bool
            or self.instruction_step_required is not expected_step
            or (
                expected_step
                and (
                    type(self.transform_route_id) is not int
                    or not 0 <= self.transform_route_id < MAX_PATHS
                )
            )
            or (not expected_step and self.transform_route_id is not None)
            or (self.pre_ret_rsp_delta is None)
            is not (self.post_transform_rsp_delta is not None)
            or (self.pre_ret_ssp_delta is None)
            is not (self.post_transform_ssp_delta is not None)
        ):
            raise ValueError("return route transform capture plan is stale")
        if (
            type(self.instruction_count) is not int
            or not 1 <= self.instruction_count <= MAX_PATH_INSTRUCTIONS
            or type(self.byte_count) is not int
            or not 1 <= self.byte_count <= MAX_PATH_BYTES
            or not _is_digest(self.path_sha256)
        ):
            raise ValueError("return route path shape is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "byte_count": self.byte_count,
            "instruction_count": self.instruction_count,
            "instruction_step_required": self.instruction_step_required,
            "path_id": self.path_id,
            "path_sha256": self.path_sha256,
            "pre_ret_rsp_delta": self.pre_ret_rsp_delta,
            "pre_ret_ssp_delta": self.pre_ret_ssp_delta,
            "post_transform_rsp_delta": self.post_transform_rsp_delta,
            "post_transform_ssp_delta": self.post_transform_ssp_delta,
            "r13_changed": self.r13_changed,
            "ret_file_offset": self.ret_file_offset,
            "ret_location": self.ret_location.canonical_payload(),
            "ret_raw_hex": self.ret_raw_bytes.hex(),
            "ret_rsp_delta": self.ret_rsp_delta,
            "ret_ssp_delta": self.ret_ssp_delta,
            "rsp_relation": list(self.rsp_relation),
            "shadow_capture_class": self.shadow_capture_class,
            "source_file_offset": self.source_file_offset,
            "source_location": self.source_location.canonical_payload(),
            "source_site_id": self.source_site_id,
            "ssp_relation": list(self.ssp_relation),
            "target_file_offset": self.target_file_offset,
            "target_location": self.target_location.canonical_payload(),
            "target_site_id": self.target_site_id,
            "transform_route_id": self.transform_route_id,
        }


@dataclass(frozen=True, slots=True, init=False)
class PreRootReturnCaptureRegistry:
    """Runner-bound plan for ordinary and optional shadow RET slot capture."""

    site_graph_sha256: str
    path_binding_sha256: str
    transform_registry_sha256: str | None
    object_identities: tuple[tuple[int, str, str], ...]
    decoded_object_result_sha256s: tuple[tuple[int, str], ...]
    routes: tuple[PreRootReturnRoute, ...]
    exact_return_sites_bound: bool
    ordinary_return_word_capture_planned: bool
    shadow_return_word_capture_planned: bool
    unavailable_shadow_routes_classified: bool
    runtime_return_words_observed: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    registry_sha256: str
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        site_graph_sha256: str,
        path_binding_sha256: str,
        transform_registry_sha256: str | None,
        object_identities: tuple[tuple[int, str, str], ...],
        decoded_object_result_sha256s: tuple[tuple[int, str], ...],
        routes: tuple[PreRootReturnRoute, ...],
    ) -> None:
        if token is not _RETURN_REGISTRY_TOKEN:
            raise TypeError("pre-root return registry is builder-minted")
        values: dict[str, object] = {
            "site_graph_sha256": site_graph_sha256,
            "path_binding_sha256": path_binding_sha256,
            "transform_registry_sha256": transform_registry_sha256,
            "object_identities": object_identities,
            "decoded_object_result_sha256s": decoded_object_result_sha256s,
            "routes": routes,
            "exact_return_sites_bound": True,
            "ordinary_return_word_capture_planned": True,
            "shadow_return_word_capture_planned": any(
                route.shadow_capture_class == "available" for route in routes
            ),
            "unavailable_shadow_routes_classified": all(
                route.shadow_capture_class in {"available", "unavailable"}
                for route in routes
            ),
            "runtime_return_words_observed": False,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "registry_sha256": "",
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "registry_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _RETURN_REGISTRY_TOKEN:
            raise PreRootPathError("pre-root return registry provenance is stale")
        if (
            not _is_digest(self.site_graph_sha256)
            or not _is_digest(self.path_binding_sha256)
            or (
                self.transform_registry_sha256 is not None
                and not _is_digest(self.transform_registry_sha256)
            )
            or type(self.object_identities) is not tuple
            or not self.object_identities
            or any(
                type(row) is not tuple
                or len(row) != 3
                or row[0] != index
                or type(row[1]) is not str
                or not row[1].startswith("/")
                or not _is_digest(row[2])
                for index, row in enumerate(self.object_identities)
            )
            or type(self.decoded_object_result_sha256s) is not tuple
            or len(self.decoded_object_result_sha256s) != len(self.object_identities)
            or any(
                type(row) is not tuple
                or len(row) != 2
                or row[0] != index
                or not _is_digest(row[1])
                for index, row in enumerate(self.decoded_object_result_sha256s)
            )
            or type(self.routes) is not tuple
            or not self.routes
            or any(type(route) is not PreRootReturnRoute for route in self.routes)
            or self.routes != tuple(sorted(self.routes))
            or tuple(route.path_id for route in self.routes)
            != tuple(sorted({route.path_id for route in self.routes}))
        ):
            raise PreRootPathError("pre-root return registry tables are stale")
        for route in self.routes:
            route.__post_init__()
        transform_route_ids = {
            route.transform_route_id
            for route in self.routes
            if route.transform_route_id is not None
        }
        if bool(transform_route_ids) != (self.transform_registry_sha256 is not None):
            raise PreRootPathError("return registry transform cross-binding is stale")
        flags = {
            "confinement_complete": self.confinement_complete,
            "exact_return_sites_bound": self.exact_return_sites_bound,
            "gap_free_history": self.gap_free_history,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "non_authoritative": self.non_authoritative,
            "ordinary_return_word_capture_planned": self.ordinary_return_word_capture_planned,
            "rollout_authority": self.rollout_authority,
            "runtime_return_words_observed": self.runtime_return_words_observed,
            "shadow_return_word_capture_planned": self.shadow_return_word_capture_planned,
            "unavailable_shadow_routes_classified": self.unavailable_shadow_routes_classified,
            "verifier_authority": self.verifier_authority,
        }
        expected_true = {
            "exact_return_sites_bound",
            "non_authoritative",
            "ordinary_return_word_capture_planned",
            "unavailable_shadow_routes_classified",
        }
        expected_shadow = any(
            route.shadow_capture_class == "available" for route in self.routes
        )
        if (
            any(type(value) is not bool for value in flags.values())
            or any(flags[name] is not True for name in expected_true)
            or flags["shadow_return_word_capture_planned"] is not expected_shadow
            or any(
                flags[name] is not False
                for name in set(flags) - expected_true - {"shadow_return_word_capture_planned"}
            )
        ):
            raise PreRootPathError("pre-root return registry flags are stale")
        return {
            "backend": RETURN_REGISTRY_BACKEND,
            "decoded_object_result_sha256s": [
                list(row) for row in self.decoded_object_result_sha256s
            ],
            "flags": flags,
            "object_identities": [list(row) for row in self.object_identities],
            "path_binding_sha256": self.path_binding_sha256,
            "routes": [route.canonical_payload() for route in self.routes],
            "schema": RETURN_REGISTRY_SCHEMA,
            "site_graph_sha256": self.site_graph_sha256,
            "transform_registry_sha256": self.transform_registry_sha256,
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(),
            "pre-root return capture registry",
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != self.registry_sha256:
            raise PreRootPathError("pre-root return registry digest is stale")
        payload["registry_sha256"] = self.registry_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self.canonical_payload(),
            "pre-root return capture registry",
        )

    def digest(self) -> str:
        self.canonical_payload()
        return self.registry_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootReturnCaptureRegistry cannot be serialized as authority")


@dataclass(frozen=True, order=True, slots=True)
class PreRootTransformEffect:
    """One runner-decoded instruction that needs instruction-local inputs."""

    location: ObjectRelativeLocation
    file_offset: int
    raw_bytes: bytes
    mnemonic: str
    operands: str
    rsp_transform: (
        ExactRspTransform
        | ExactRegisterRspTransform
        | ExactDynamicRspTransform
        | None
    )
    ssp_transform: ExactSspTransform | None

    def __post_init__(self) -> None:
        if type(self.location) is not ObjectRelativeLocation:
            raise ValueError("transform effect location has the wrong exact type")
        if type(self.file_offset) is not int or not 0 <= self.file_offset < 1 << 64:
            raise ValueError("transform effect file offset must be uint64")
        if type(self.raw_bytes) is not bytes or not 1 <= len(self.raw_bytes) <= 15:
            raise ValueError("transform effect bytes must contain 1..15 bytes")
        if (
            type(self.mnemonic) is not str
            or not self.mnemonic
            or len(self.mnemonic) > 64
            or any(not 0x20 <= ord(character) <= 0x7E for character in self.mnemonic)
            or type(self.operands) is not str
            or len(self.operands) > 4_096
            or any(not 0x20 <= ord(character) <= 0x7E for character in self.operands)
        ):
            raise ValueError("transform effect rendering must be bounded ASCII")
        if self.rsp_transform is not None and type(self.rsp_transform) not in {
            ExactRspTransform,
            ExactRegisterRspTransform,
            ExactDynamicRspTransform,
        }:
            raise ValueError("transform effect RSP input has the wrong exact type")
        if (
            self.ssp_transform is not None
            and type(self.ssp_transform) is not ExactSspTransform
        ):
            raise ValueError("transform effect SSP input has the wrong exact type")
        if (self.rsp_transform is None) == (self.ssp_transform is None):
            raise ValueError("transform effect must bind exactly one RSP or SSP effect")
        try:
            expected_rsp = decode_raw_rsp_effect(
                self.raw_bytes,
                mnemonic=self.mnemonic,
                operands=self.operands,
            )
            expected_ssp = decode_raw_ssp_effect(
                self.raw_bytes,
                mnemonic=self.mnemonic,
                operands=self.operands,
            )
        except RspTransformError as exc:
            raise ValueError("transform effect rendering disagrees with bytes") from exc
        if self.rsp_transform != expected_rsp or self.ssp_transform != expected_ssp:
            raise ValueError("transform effect disagrees with exact instruction bytes")

    @property
    def effect_kind(self) -> str:
        self.__post_init__()
        return "rsp" if self.rsp_transform is not None else "ssp"

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        transform = (
            self.rsp_transform
            if self.rsp_transform is not None
            else self.ssp_transform
        )
        if transform is None:  # pragma: no cover - guarded above
            raise ValueError("transform effect lost its exact transform")
        return {
            "effect_kind": self.effect_kind,
            "file_offset": self.file_offset,
            "location": self.location.canonical_payload(),
            "mnemonic": self.mnemonic,
            "operands": self.operands,
            "raw_hex": self.raw_bytes.hex(),
            "transform": transform.canonical_payload(),
        }


@dataclass(frozen=True, order=True, slots=True)
class PreRootTransformRoute:
    """One observed effect-bearing block route and its exact effect sequence."""

    source_site_id: int
    target_site_id: int
    source_location: ObjectRelativeLocation
    source_file_offset: int
    target_location: ObjectRelativeLocation
    target_file_offset: int
    stop_class: str
    trap_code: int
    instruction_count: int
    byte_count: int
    instruction_locations: tuple[ObjectRelativeLocation, ...]
    instruction_file_offsets: tuple[int, ...]
    instruction_rsp_deltas: tuple[int | None, ...]
    instruction_ssp_deltas: tuple[int | None, ...]
    path_sha256: str
    effect_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        for value, label in (
            (self.source_site_id, "transform route source site"),
            (self.target_site_id, "transform route target site"),
        ):
            if type(value) is not int or not 0 <= value < MAX_PATHS:
                raise ValueError(f"{label} exceeds hard capacity")
        for value, label in (
            (self.source_location, "transform route source location"),
            (self.target_location, "transform route target location"),
        ):
            if type(value) is not ObjectRelativeLocation:
                raise ValueError(f"{label} has the wrong exact type")
        for value, label in (
            (self.source_file_offset, "transform route source file offset"),
            (self.target_file_offset, "transform route target file offset"),
        ):
            if type(value) is not int or not 0 <= value < 1 << 64:
                raise ValueError(f"{label} must be uint64")
        if self.stop_class != "branch" or self.trap_code != 2:
            raise ValueError("transform route must be one ordinary SINGLEBLOCK branch")
        if (
            type(self.instruction_count) is not int
            or not 1 <= self.instruction_count <= MAX_PATH_INSTRUCTIONS
            or type(self.byte_count) is not int
            or not 1 <= self.byte_count <= MAX_PATH_BYTES
        ):
            raise ValueError("transform route path size exceeds hard capacity")
        if (
            type(self.instruction_locations) is not tuple
            or len(self.instruction_locations) != self.instruction_count
            or any(
                type(location) is not ObjectRelativeLocation
                or location.object_index != self.source_location.object_index
                for location in self.instruction_locations
            )
            or type(self.instruction_file_offsets) is not tuple
            or len(self.instruction_file_offsets) != self.instruction_count
            or any(
                type(value) is not int or not 0 <= value < 1 << 64
                for value in self.instruction_file_offsets
            )
            or type(self.instruction_rsp_deltas) is not tuple
            or len(self.instruction_rsp_deltas) != self.instruction_count
            or type(self.instruction_ssp_deltas) is not tuple
            or len(self.instruction_ssp_deltas) != self.instruction_count
            or any(
                value is not None
                and (
                    type(value) is not int
                    or not _INT64_MIN <= value <= _INT64_MAX
                )
                for value in (
                    self.instruction_rsp_deltas + self.instruction_ssp_deltas
                )
            )
        ):
            raise ValueError("transform route instruction locations are malformed")
        if not _is_digest(self.path_sha256):
            raise ValueError("transform route path digest must be lowercase SHA-256")
        if (
            type(self.effect_ids) is not tuple
            or not self.effect_ids
            or len(self.effect_ids) > MAX_PATH_INSTRUCTIONS
            or any(type(value) is not int or value < 0 for value in self.effect_ids)
            or len(set(self.effect_ids)) != len(self.effect_ids)
        ):
            raise ValueError("transform route effect ids are malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "byte_count": self.byte_count,
            "effect_ids": list(self.effect_ids),
            "instruction_count": self.instruction_count,
            "instructions": [
                [location.object_index, location.virtual_address, file_offset]
                for location, file_offset in zip(
                    self.instruction_locations,
                    self.instruction_file_offsets,
                )
            ],
            "instruction_rsp_deltas": list(self.instruction_rsp_deltas),
            "instruction_ssp_deltas": list(self.instruction_ssp_deltas),
            "path_sha256": self.path_sha256,
            "source_file_offset": self.source_file_offset,
            "source_location": self.source_location.canonical_payload(),
            "source_site_id": self.source_site_id,
            "stop_class": self.stop_class,
            "target_file_offset": self.target_file_offset,
            "target_location": self.target_location.canonical_payload(),
            "target_site_id": self.target_site_id,
            "trap_code": self.trap_code,
        }


@dataclass(frozen=True, slots=True, init=False)
class PreRootTransformCaptureRegistry:
    """Runner-provenance-bound plan for selective instruction-local capture."""

    site_graph_sha256: str
    path_binding_sha256: str
    object_identities: tuple[tuple[int, str, str], ...]
    decoded_object_result_sha256s: tuple[tuple[int, str], ...]
    effects: tuple[PreRootTransformEffect, ...]
    routes: tuple[PreRootTransformRoute, ...]
    exact_effect_sites_bound: bool
    effect_bearing_routes_bound: bool
    selective_instruction_step_planned: bool
    runtime_transform_inputs_observed: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    registry_sha256: str
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        site_graph_sha256: str,
        path_binding_sha256: str,
        object_identities: tuple[tuple[int, str, str], ...],
        decoded_object_result_sha256s: tuple[tuple[int, str], ...],
        effects: tuple[PreRootTransformEffect, ...],
        routes: tuple[PreRootTransformRoute, ...],
    ) -> None:
        if token is not _TRANSFORM_REGISTRY_TOKEN:
            raise TypeError("pre-root transform registry is builder-minted")
        values: dict[str, object] = {
            "site_graph_sha256": site_graph_sha256,
            "path_binding_sha256": path_binding_sha256,
            "object_identities": object_identities,
            "decoded_object_result_sha256s": decoded_object_result_sha256s,
            "effects": effects,
            "routes": routes,
            "exact_effect_sites_bound": True,
            "effect_bearing_routes_bound": True,
            "selective_instruction_step_planned": True,
            "runtime_transform_inputs_observed": False,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "registry_sha256": "",
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "registry_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _TRANSFORM_REGISTRY_TOKEN:
            raise PreRootPathError("pre-root transform registry provenance is stale")
        if (
            not _is_digest(self.site_graph_sha256)
            or not _is_digest(self.path_binding_sha256)
            or type(self.object_identities) is not tuple
            or not self.object_identities
            or any(
                type(row) is not tuple
                or len(row) != 3
                or row[0] != index
                or type(row[1]) is not str
                or not row[1].startswith("/")
                or not _is_digest(row[2])
                for index, row in enumerate(self.object_identities)
            )
            or type(self.decoded_object_result_sha256s) is not tuple
            or len(self.decoded_object_result_sha256s) != len(self.object_identities)
            or any(
                type(row) is not tuple
                or len(row) != 2
                or row[0] != index
                or not _is_digest(row[1])
                for index, row in enumerate(self.decoded_object_result_sha256s)
            )
            or type(self.effects) is not tuple
            or not self.effects
            or len(self.effects) > MAX_PATHS
            or any(type(item) is not PreRootTransformEffect for item in self.effects)
            or self.effects != tuple(sorted(self.effects))
            or len({item.location for item in self.effects}) != len(self.effects)
            or type(self.routes) is not tuple
            or not self.routes
            or len(self.routes) > MAX_PATHS
            or any(type(item) is not PreRootTransformRoute for item in self.routes)
            or self.routes != tuple(sorted(self.routes))
        ):
            raise PreRootPathError("pre-root transform registry tables are stale")
        for effect in self.effects:
            effect.__post_init__()
        referenced: set[int] = set()
        route_keys: set[tuple[int, int, str]] = set()
        for route in self.routes:
            route.__post_init__()
            if any(effect_id >= len(self.effects) for effect_id in route.effect_ids):
                raise PreRootPathError("transform route references an absent effect")
            route_effect_locations = tuple(
                self.effects[value].location for value in route.effect_ids
            )
            expected_effect_locations = tuple(
                location
                for location in route.instruction_locations
                if location in route_effect_locations
            )
            if (
                len(set(route_effect_locations)) != len(route_effect_locations)
                or expected_effect_locations != route_effect_locations
            ):
                raise PreRootPathError("transform route effects are not execution-ordered")
            referenced.update(route.effect_ids)
            key = (route.source_site_id, route.target_site_id, route.path_sha256)
            if key in route_keys:
                raise PreRootPathError("transform registry contains a duplicate route")
            route_keys.add(key)
        if referenced != set(range(len(self.effects))):
            raise PreRootPathError("transform registry contains an unreferenced effect")
        flags = {
            "confinement_complete": self.confinement_complete,
            "effect_bearing_routes_bound": self.effect_bearing_routes_bound,
            "exact_effect_sites_bound": self.exact_effect_sites_bound,
            "gap_free_history": self.gap_free_history,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "non_authoritative": self.non_authoritative,
            "rollout_authority": self.rollout_authority,
            "runtime_transform_inputs_observed": self.runtime_transform_inputs_observed,
            "selective_instruction_step_planned": self.selective_instruction_step_planned,
            "verifier_authority": self.verifier_authority,
        }
        expected_true = {
            "effect_bearing_routes_bound",
            "exact_effect_sites_bound",
            "non_authoritative",
            "selective_instruction_step_planned",
        }
        if (
            any(type(value) is not bool for value in flags.values())
            or any(flags[name] is not True for name in expected_true)
            or any(flags[name] is not False for name in set(flags) - expected_true)
        ):
            raise PreRootPathError("pre-root transform registry flags are stale")
        return {
            "backend": TRANSFORM_REGISTRY_BACKEND,
            "decoded_object_result_sha256s": [
                list(row) for row in self.decoded_object_result_sha256s
            ],
            "effects": [item.canonical_payload() for item in self.effects],
            "flags": flags,
            "object_identities": [list(row) for row in self.object_identities],
            "path_binding_sha256": self.path_binding_sha256,
            "routes": [item.canonical_payload() for item in self.routes],
            "schema": TRANSFORM_REGISTRY_SCHEMA,
            "site_graph_sha256": self.site_graph_sha256,
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(),
            "pre-root transform capture registry",
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != self.registry_sha256:
            raise PreRootPathError("pre-root transform registry digest is stale")
        payload["registry_sha256"] = self.registry_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self.canonical_payload(),
            "pre-root transform capture registry",
        )

    def digest(self) -> str:
        self.canonical_payload()
        return self.registry_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootTransformCaptureRegistry cannot be serialized as authority")


@dataclass(frozen=True, order=True, slots=True)
class PreRootTransformInputRow:
    """One exact same-carrier instruction input and observed result."""

    ordinal: int
    route_id: int
    input_index: int
    effect_id: int
    pre_rsp: int
    post_rsp: int
    pre_ssp: int
    post_ssp: int
    pre_ssp_available: bool
    post_ssp_available: bool
    pre_register_value: int
    post_register_value: int
    memory_address: int
    memory_value: int
    memory_available: bool

    def __post_init__(self) -> None:
        identifiers = (
            self.ordinal, self.route_id, self.input_index, self.effect_id,
        )
        values = (
            self.pre_rsp, self.post_rsp, self.pre_ssp, self.post_ssp,
            self.pre_register_value, self.post_register_value,
            self.memory_address, self.memory_value,
        )
        if (
            any(type(value) is not int or value < 0 for value in identifiers)
            or any(
                type(value) is not int or not 0 <= value < 1 << 64
                for value in values
            )
            or any(
                type(value) is not bool
                for value in (
                    self.pre_ssp_available,
                    self.post_ssp_available,
                    self.memory_available,
                )
            )
        ):
            raise ValueError("transform input row is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.ordinal, self.route_id, self.input_index, self.effect_id,
            self.pre_rsp, self.post_rsp, self.pre_ssp, self.post_ssp,
            self.pre_ssp_available, self.post_ssp_available,
            self.pre_register_value, self.post_register_value,
            self.memory_address, self.memory_value, self.memory_available,
        ]


@dataclass(frozen=True, slots=True, init=False)
class PreRootTransformInputBinding:
    """Pure binding of live instruction inputs back to exact decoded paths."""

    site_graph_sha256: str
    path_binding_sha256: str
    transform_registry_sha256: str
    evidence_carrier_sha256: str
    normalized_observations_sha256: str
    transform_input_rows_sha256: str
    history_normalized_sequence_sha256: str
    history_row_count: int
    transform_route_occurrences: tuple[
        tuple[int, int, int | None, int | None, bool], ...
    ]
    rsp_transform_path_ids: tuple[int, ...]
    ssp_transform_path_ids: tuple[int, ...]
    ssp_evaluated_path_ids: tuple[int, ...]
    ssp_unavailable_path_ids: tuple[int, ...]
    rsp_transform_occurrence_count: int
    ssp_transform_occurrence_count: int
    transform_route_occurrence_count: int
    transform_input_count: int
    evaluated_effect_site_count: int
    unavailable_ssp_effect_occurrence_count: int
    registry_coverage_complete: bool
    runtime_transform_inputs_observed: bool
    transform_input_paths_evaluated: bool
    transform_aware_rsp_history_bound: bool
    transform_aware_ssp_history_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    binding_sha256: str
    _transform_input_rows: tuple[PreRootTransformInputRow, ...] = field(
        repr=False, compare=False
    )
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        site_graph_sha256: str,
        path_binding_sha256: str,
        transform_registry_sha256: str,
        evidence_carrier_sha256: str,
        normalized_observations_sha256: str,
        transform_input_rows: tuple[PreRootTransformInputRow, ...],
        history_normalized_sequence_sha256: str,
        history_row_count: int,
        transform_route_occurrences: tuple[
            tuple[int, int, int | None, int | None, bool], ...
        ],
        rsp_transform_path_ids: tuple[int, ...],
        ssp_transform_path_ids: tuple[int, ...],
        ssp_evaluated_path_ids: tuple[int, ...],
        ssp_unavailable_path_ids: tuple[int, ...],
        rsp_transform_occurrence_count: int,
        ssp_transform_occurrence_count: int,
        transform_route_occurrence_count: int,
        transform_input_count: int,
        evaluated_effect_site_count: int,
        unavailable_ssp_effect_occurrence_count: int,
        registry_coverage_complete: bool = True,
    ) -> None:
        if token is not _TRANSFORM_INPUT_BINDING_TOKEN:
            raise TypeError("pre-root transform input binding is builder-minted")
        paths_evaluated = (
            bool(rsp_transform_path_ids)
            and bool(ssp_transform_path_ids)
            and not set(ssp_evaluated_path_ids).intersection(
                ssp_unavailable_path_ids
            )
            and set(ssp_evaluated_path_ids).union(
                ssp_unavailable_path_ids
            ) == set(ssp_transform_path_ids)
        )
        transform_input_rows_sha256 = _canonical_digest_bounded(
            [row.canonical_payload() for row in transform_input_rows],
            "pre-root transform input rows",
            maximum_bytes=MAX_PRE_ROOT_EVIDENCE_CARRIER_BYTES,
        )
        values: dict[str, object] = {
            "site_graph_sha256": site_graph_sha256,
            "path_binding_sha256": path_binding_sha256,
            "transform_registry_sha256": transform_registry_sha256,
            "evidence_carrier_sha256": evidence_carrier_sha256,
            "normalized_observations_sha256": normalized_observations_sha256,
            "transform_input_rows_sha256": transform_input_rows_sha256,
            "history_normalized_sequence_sha256": (
                history_normalized_sequence_sha256
            ),
            "history_row_count": history_row_count,
            "transform_route_occurrences": transform_route_occurrences,
            "rsp_transform_path_ids": rsp_transform_path_ids,
            "ssp_transform_path_ids": ssp_transform_path_ids,
            "ssp_evaluated_path_ids": ssp_evaluated_path_ids,
            "ssp_unavailable_path_ids": ssp_unavailable_path_ids,
            "rsp_transform_occurrence_count": rsp_transform_occurrence_count,
            "ssp_transform_occurrence_count": ssp_transform_occurrence_count,
            "transform_route_occurrence_count": transform_route_occurrence_count,
            "transform_input_count": transform_input_count,
            "evaluated_effect_site_count": evaluated_effect_site_count,
            "unavailable_ssp_effect_occurrence_count": (
                unavailable_ssp_effect_occurrence_count
            ),
            "registry_coverage_complete": registry_coverage_complete,
            "runtime_transform_inputs_observed": transform_input_count > 0,
            "transform_input_paths_evaluated": paths_evaluated,
            "transform_aware_rsp_history_bound": True,
            "transform_aware_ssp_history_bound": (
                paths_evaluated
                and not ssp_unavailable_path_ids
                and unavailable_ssp_effect_occurrence_count == 0
            ),
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "binding_sha256": "",
            "_transform_input_rows": transform_input_rows,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "binding_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _TRANSFORM_INPUT_BINDING_TOKEN:
            raise PreRootPathError("pre-root transform input provenance is stale")
        digest_fields = (
            self.site_graph_sha256,
            self.path_binding_sha256,
            self.transform_registry_sha256,
            self.evidence_carrier_sha256,
            self.normalized_observations_sha256,
            self.transform_input_rows_sha256,
            self.history_normalized_sequence_sha256,
        )
        path_tables = (
            self.rsp_transform_path_ids,
            self.ssp_transform_path_ids,
            self.ssp_evaluated_path_ids,
        )
        if (
            any(not _is_digest(value) for value in digest_fields)
            or any(
                type(table) is not tuple
                or not table
                or table != tuple(sorted(set(table)))
                or any(type(value) is not int or not 0 <= value < MAX_PATHS for value in table)
                for table in path_tables
            )
            or type(self.ssp_unavailable_path_ids) is not tuple
            or self.ssp_unavailable_path_ids
            != tuple(sorted(set(self.ssp_unavailable_path_ids)))
            or any(
                type(value) is not int or not 0 <= value < MAX_PATHS
                for value in self.ssp_unavailable_path_ids
            )
            or not set(self.ssp_evaluated_path_ids).issubset(
                self.ssp_transform_path_ids
            )
            or not set(self.ssp_unavailable_path_ids).issubset(
                self.ssp_transform_path_ids
            )
            or set(self.ssp_evaluated_path_ids).intersection(
                self.ssp_unavailable_path_ids
            )
            or type(self.transform_route_occurrences) is not tuple
            or not self.transform_route_occurrences
            or len(self.transform_route_occurrences)
            != self.transform_route_occurrence_count
            or self.transform_route_occurrences
            != tuple(sorted(self.transform_route_occurrences))
            or len({row[0] for row in self.transform_route_occurrences})
            != len(self.transform_route_occurrences)
            or any(
                type(row) is not tuple
                or len(row) != 5
                or type(row[0]) is not int
                or not 0 <= row[0] < self.history_row_count
                or type(row[1]) is not int
                or not 0 <= row[1] < MAX_PATHS
                or (
                    row[2] is not None
                    and (
                        type(row[2]) is not int
                        or not 0 <= row[2] < 1 << 64
                    )
                )
                or (
                    row[3] is not None
                    and (
                        type(row[3]) is not int
                        or not 0 <= row[3] < 1 << 64
                    )
                )
                or type(row[4]) is not bool
                or (row[3] is None) is not (row[4] is False)
                for row in self.transform_route_occurrences
            )
        ):
            raise PreRootPathError("pre-root transform input path tables are stale")
        if (
            type(self._transform_input_rows) is not tuple
            or len(self._transform_input_rows) != self.transform_input_count
            or any(
                type(row) is not PreRootTransformInputRow
                for row in self._transform_input_rows
            )
            or self._transform_input_rows != tuple(sorted(self._transform_input_rows))
            or _canonical_digest_bounded(
                [row.canonical_payload() for row in self._transform_input_rows],
                "pre-root transform input rows",
                maximum_bytes=MAX_PRE_ROOT_EVIDENCE_CARRIER_BYTES,
            ) != self.transform_input_rows_sha256
        ):
            raise PreRootPathError("pre-root transform input rows are stale")
        counts = (
            self.rsp_transform_occurrence_count,
            self.ssp_transform_occurrence_count,
            self.transform_route_occurrence_count,
            self.transform_input_count,
            self.evaluated_effect_site_count,
            self.history_row_count,
        )
        if (
            any(type(value) is not int or not 0 < value <= MAX_TRANSITIONS for value in counts)
            or type(self.unavailable_ssp_effect_occurrence_count) is not int
            or not 0
            <= self.unavailable_ssp_effect_occurrence_count
            <= MAX_TRANSITIONS
            or self.rsp_transform_occurrence_count
            > self.transform_route_occurrence_count
            or self.ssp_transform_occurrence_count
            > self.transform_route_occurrence_count
        ):
            raise PreRootPathError("pre-root transform input counts are stale")
        flags = {
            "confinement_complete": self.confinement_complete,
            "gap_free_history": self.gap_free_history,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "non_authoritative": self.non_authoritative,
            "rollout_authority": self.rollout_authority,
            "runtime_transform_inputs_observed": self.runtime_transform_inputs_observed,
            "transform_aware_rsp_history_bound": self.transform_aware_rsp_history_bound,
            "transform_aware_ssp_history_bound": self.transform_aware_ssp_history_bound,
            "transform_input_paths_evaluated": self.transform_input_paths_evaluated,
            "verifier_authority": self.verifier_authority,
        }
        if self.registry_coverage_complete is not True:
            flags["registry_coverage_complete"] = self.registry_coverage_complete
        expected_true = {
            "non_authoritative",
            "runtime_transform_inputs_observed",
            "transform_aware_rsp_history_bound",
            "transform_input_paths_evaluated",
        }
        if (
            not self.ssp_unavailable_path_ids
            and self.unavailable_ssp_effect_occurrence_count == 0
        ):
            expected_true.add("transform_aware_ssp_history_bound")
        if (
            type(self.registry_coverage_complete) is not bool
            or any(type(value) is not bool for value in flags.values())
            or any(flags[name] is not True for name in expected_true)
            or any(
                flags[name] is not False
                for name in set(flags) - expected_true
            )
            or set(self.ssp_evaluated_path_ids).union(
                self.ssp_unavailable_path_ids
            ) != set(self.ssp_transform_path_ids)
            or bool(self.ssp_unavailable_path_ids)
            != (self.unavailable_ssp_effect_occurrence_count > 0)
        ):
            raise PreRootPathError("pre-root transform input flags are stale")
        return {
            "backend": (
                TRANSFORM_INPUT_BINDING_BACKEND
                if self.registry_coverage_complete
                else TRANSFORM_INPUT_COVERAGE_BINDING_BACKEND
            ),
            "counts": {
                "evaluated_effect_site_count": self.evaluated_effect_site_count,
                "rsp_transform_occurrence_count": (
                    self.rsp_transform_occurrence_count
                ),
                "ssp_transform_occurrence_count": (
                    self.ssp_transform_occurrence_count
                ),
                "transform_input_count": self.transform_input_count,
                "transform_route_occurrence_count": (
                    self.transform_route_occurrence_count
                ),
                "unavailable_ssp_effect_occurrence_count": (
                    self.unavailable_ssp_effect_occurrence_count
                ),
            },
            "flags": flags,
            "normalized_observations_sha256": (
                self.normalized_observations_sha256
            ),
            "history_normalized_sequence_sha256": (
                self.history_normalized_sequence_sha256
            ),
            "history_row_count": self.history_row_count,
            "evidence_carrier_sha256": self.evidence_carrier_sha256,
            "path_binding_sha256": self.path_binding_sha256,
            "rsp_transform_path_ids": list(self.rsp_transform_path_ids),
            "schema": (
                TRANSFORM_INPUT_BINDING_SCHEMA
                if self.registry_coverage_complete
                else TRANSFORM_INPUT_COVERAGE_BINDING_SCHEMA
            ),
            "site_graph_sha256": self.site_graph_sha256,
            "ssp_evaluated_path_ids": list(self.ssp_evaluated_path_ids),
            "ssp_transform_path_ids": list(self.ssp_transform_path_ids),
            "ssp_unavailable_path_ids": list(self.ssp_unavailable_path_ids),
            "transform_registry_sha256": self.transform_registry_sha256,
            "transform_input_rows_sha256": self.transform_input_rows_sha256,
            "transform_route_occurrences": [
                list(row) for row in self.transform_route_occurrences
            ],
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(),
            "pre-root transform input binding",
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != self.binding_sha256:
            raise PreRootPathError("pre-root transform input binding digest is stale")
        payload["binding_sha256"] = self.binding_sha256
        return payload

    def ordered_transform_inputs(self) -> tuple[PreRootTransformInputRow, ...]:
        """Return revalidated primitive same-carrier occurrence inputs."""
        self.canonical_payload()
        return tuple(
            PreRootTransformInputRow(*row.canonical_payload())
            for row in self._transform_input_rows
        )

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self.canonical_payload(),
            "pre-root transform input binding",
        )

    def digest(self) -> str:
        self.canonical_payload()
        return self.binding_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootTransformInputBinding cannot be serialized as authority")


def _replay_transform_input(
    effect: PreRootTransformEffect,
    item: dict[str, object],
) -> str:
    """Independently replay one normalized instruction-boundary observation."""
    pre_rsp = item["pre_rsp"]
    post_rsp = item["post_rsp"]
    pre_ssp = item["pre_ssp"]
    post_ssp = item["post_ssp"]
    pre_register = item["pre_register_value"]
    post_register = item["post_register_value"]
    memory_address = item["memory_address"]
    memory_value = item["memory_value"]
    memory_available = item["memory_available"]
    transform = (
        effect.rsp_transform
        if effect.rsp_transform is not None
        else effect.ssp_transform
    )
    try:
        if type(transform) is ExactRspTransform:
            if pre_register != pre_rsp:
                raise PreRootPathError(
                    "transform input aligned RSP source differs from live RSP"
                )
            expected_rsp = transform.apply(pre_rsp)
        elif type(transform) is ExactRegisterRspTransform:
            expected_rsp = transform.apply(pre_register)
        elif type(transform) is ExactDynamicRspTransform:
            registers = {transform.source_register: pre_register}
            if transform.kind == "memory_load":
                if (
                    memory_available is not True
                    or transform.source_address(registers) != memory_address
                ):
                    raise PreRootPathError(
                        "transform input memory address differs"
                    )
            elif (
                memory_available is not False
                or memory_address != 0
                or memory_value != 0
            ):
                raise PreRootPathError(
                    "transform input non-memory effect carries memory evidence"
                )
            expected_rsp = transform.apply(
                pre_rsp,
                registers,
                memory_value=(memory_value if memory_available else None),
            )
        elif type(transform) is ExactSspTransform:
            if (
                item["pre_ssp_available"] is not True
                or item["post_ssp_available"] is not True
                or pre_rsp != post_rsp
            ):
                raise PreRootPathError("transform input SSP state is incomplete")
            expected_ssp = transform.apply(pre_ssp, pre_register)
            if expected_ssp != post_ssp:
                raise PreRootPathError("transform input SSP result differs")
            if transform.kind == "read_register":
                if post_register != pre_ssp:
                    raise PreRootPathError(
                        "transform input RDSSPQ register result differs"
                    )
            elif post_register != pre_register:
                raise PreRootPathError(
                    "transform input INCSSPQ changed its count register"
                )
            expected_rsp = post_rsp
        else:  # pragma: no cover - exact registry validation forbids it
            raise PreRootPathError("transform input type is unsupported")
    except RspTransformError as exc:
        raise PreRootPathError("transform input arithmetic is invalid") from exc
    if type(transform) is not ExactSspTransform and (
        expected_rsp != post_rsp
        or item["pre_ssp_available"] is not item["post_ssp_available"]
        or pre_ssp != post_ssp
    ):
        raise PreRootPathError("transform input RSP result differs")
    kind = transform.canonical_payload()["kind"]
    if type(kind) is not str:  # pragma: no cover - exact transforms forbid it
        raise PreRootPathError("transform input kind is malformed")
    return kind


def bind_pre_root_transform_inputs(
    path_binding: PreRootPathBinding,
    transform_registry: PreRootTransformCaptureRegistry,
    capture: object,
    *,
    history_capture: object,
    evidence_carrier: object,
    evidence_carrier_sha256: str,
    require_complete_registry_coverage: bool = True,
    deadline_monotonic: float | None = None,
) -> PreRootTransformInputBinding:
    """Bind replayed live inputs to every exact transform-bearing occurrence."""
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before transform input binding")
    if type(path_binding) is not PreRootPathBinding:
        raise ValueError("transform input path binding has the wrong exact type")
    if type(transform_registry) is not PreRootTransformCaptureRegistry:
        raise ValueError("transform input registry has the wrong exact type")
    if not _is_digest(evidence_carrier_sha256):
        raise ValueError("transform input binding requires an external carrier digest")
    if type(require_complete_registry_coverage) is not bool:
        raise ValueError("transform input coverage selector must be exact bool")
    path_binding.canonical_payload()
    transform_registry.canonical_payload()
    carrier_sha256 = _canonical_digest_bounded(
        evidence_carrier,
        "transform input evidence carrier",
        maximum_bytes=MAX_PRE_ROOT_EVIDENCE_CARRIER_BYTES,
        deadline_monotonic=deadline,
    )
    if (
        type(evidence_carrier) is not dict
        or carrier_sha256 != evidence_carrier_sha256
        or evidence_carrier.get("pre_root_history_capture") != history_capture
        or evidence_carrier.get("pre_root_transform_input_capture") != capture
    ):
        raise PreRootPathError("transform input evidence carrier differs")
    try:
        snapshot = json.loads(_canonical_bytes(capture, "transform input capture"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("transform input capture snapshot failed") from exc
    expected_keys = {
        "backend", "confinement_complete", "effect_site_count",
        "evaluated_effect_kind_counts", "evaluated_effect_site_count",
        "gap_free_history", "history_normalized_sequence_sha256",
        "history_row_count", "input_count", "kind_counts",
        "live_collector_provenance_bound", "non_authoritative",
        "normalized_observations", "normalized_observations_sha256",
        "path_binding_sha256", "registry_sha256", "rollout_authority",
        "route_occurrence_count", "runtime_transform_inputs_observed",
        "schema", "site_graph_sha256", "transform_aware_rsp_history_bound",
        "transform_input_paths_evaluated",
        "unavailable_ssp_effect_occurrence_count",
        "unavailable_ssp_effect_site_count", "verifier_authority",
    }
    if (
        type(snapshot) is not dict
        or set(snapshot) != expected_keys
        or snapshot.get("schema")
        != "forward-edge-pre-root-transform-input-capture-v1"
        or snapshot.get("backend")
        != "linux-ptrace-instruction-local-transform-input-x86_64-v1"
        or snapshot.get("path_binding_sha256") != path_binding.binding_sha256
        or snapshot.get("registry_sha256") != transform_registry.registry_sha256
        or snapshot.get("site_graph_sha256") != path_binding.site_graph_sha256
        or transform_registry.path_binding_sha256 != path_binding.binding_sha256
        or transform_registry.site_graph_sha256 != path_binding.site_graph_sha256
        or snapshot.get("effect_site_count") != len(transform_registry.effects)
        or not _is_digest(snapshot.get("history_normalized_sequence_sha256"))
        or type(snapshot.get("history_row_count")) is not int
        or not 1 <= snapshot["history_row_count"] <= MAX_TRANSITIONS
        or any(
            snapshot.get(name) is not expected
            for name, expected in {
                "confinement_complete": False,
                "gap_free_history": False,
                "live_collector_provenance_bound": False,
                "non_authoritative": True,
                "rollout_authority": False,
                "runtime_transform_inputs_observed": True,
                "transform_aware_rsp_history_bound": False,
                "transform_input_paths_evaluated": True,
                "verifier_authority": False,
            }.items()
        )
    ):
        raise PreRootPathError("transform input capture contract is stale")
    observations = snapshot.get("normalized_observations")
    if type(observations) is not list or not observations:
        raise PreRootPathError("transform input observation table is empty")
    observations_sha256 = hashlib.sha256(
        _canonical_bytes(observations, "transform input observations")
    ).hexdigest()
    if observations_sha256 != snapshot.get("normalized_observations_sha256"):
        raise PreRootPathError("transform input observation digest is stale")
    candidate_ordinals = {
        observation.get("ordinal")
        for observation in observations
        if type(observation) is dict
        and type(observation.get("ordinal")) is int
        and 0 <= observation["ordinal"] < snapshot["history_row_count"]
    }
    rsp_path_ids = tuple(
        index
        for index, path in enumerate(path_binding.paths)
        if "rsp_transform_inputs_unobserved" in path.unresolved_reasons
    )
    ssp_path_ids = tuple(
        index
        for index, path in enumerate(path_binding.paths)
        if "ssp_transform_inputs_unobserved" in path.unresolved_reasons
    )
    transform_path_ids = set(rsp_path_ids) | set(ssp_path_ids)
    if not rsp_path_ids or not ssp_path_ids:
        raise PreRootPathError("transform input binding lacks both effect axes")
    routes_by_path_key: dict[tuple[int, int, str], int] = {}
    for route_id, route in enumerate(transform_registry.routes):
        key = (route.source_site_id, route.target_site_id, route.path_sha256)
        if key in routes_by_path_key:
            raise PreRootPathError("transform input registry route is duplicated")
        routes_by_path_key[key] = route_id
    route_by_path_id: dict[int, int] = {}
    path_ids_by_route: dict[int, set[int]] = {}
    for path_id in sorted(transform_path_ids):
        path = path_binding.paths[path_id]
        route_id = routes_by_path_key.get((
            path.source_site_id, path.target_site_id, path.path_sha256,
        ))
        if route_id is None:
            raise PreRootPathError("transform input path lacks one registry route")
        route_by_path_id[path_id] = route_id
        path_ids_by_route.setdefault(route_id, set()).add(path_id)
    if set(path_ids_by_route) != set(range(len(transform_registry.routes))):
        raise PreRootPathError("transform input routes do not cover exact paths")

    transform_routes_by_source: dict[
        tuple[int, int, int], dict[tuple[object, ...], int]
    ] = {}
    for route_id, route in enumerate(transform_registry.routes):
        source_key = (
            route.source_location.object_index,
            route.source_location.virtual_address,
            route.source_file_offset,
        )
        routes_at_source = transform_routes_by_source.setdefault(source_key, {})
        for path_id in path_ids_by_route[route_id]:
            path = path_binding.paths[path_id]
            route_key = (
                route.target_location.object_index,
                route.target_location.virtual_address,
                1,
                route.stop_class,
                route.trap_code,
                path.r13_changed,
                path.rsp_relation,
                path.ssp_relation,
            )
            previous_route_id = routes_at_source.get(route_key)
            if previous_route_id is not None and previous_route_id != route_id:
                raise PreRootPathError(
                    "transform input history route plan is ambiguous"
                )
            routes_at_source[route_key] = route_id
    carrier_transform_ordinals: dict[int, int] = {}
    history_rows = _snapshot_bound_history_rows(
        history_capture,
        expected_digest=snapshot["history_normalized_sequence_sha256"],
        expected_row_count=snapshot["history_row_count"],
        observed_ordinals=candidate_ordinals,
        transform_routes_by_source=transform_routes_by_source,
        matched_transform_ordinals=carrier_transform_ordinals,
        deadline_monotonic=deadline,
    )
    if set(carrier_transform_ordinals) != candidate_ordinals:
        raise PreRootPathError(
            "transform input occurrence coverage differs from carrier history"
        )

    observed_ordinals: set[int] = set()
    observed_route_ids: set[int] = set()
    transform_route_occurrences: list[
        tuple[int, int, int | None, int | None, bool]
    ] = []
    transform_input_rows: list[PreRootTransformInputRow] = []
    evaluated_effect_ids: set[int] = set()
    unavailable_ssp_effect_ids: set[int] = set()
    ssp_routes_with_inputs: set[int] = set()
    effect_kind_counts: dict[str, int] = {"rsp": 0, "ssp": 0}
    transform_kind_counts: dict[str, int] = {}
    unavailable_ssp_occurrences = 0
    input_count = 0
    rsp_occurrence_count = 0
    ssp_occurrence_count = 0
    previous_ordinal = -1
    normalized_input_keys = {
        "effect_id", "effect_kind", "input_index", "memory_address",
        "memory_available", "memory_value", "post_register_value",
        "post_rsp", "post_ssp", "post_ssp_available",
        "pre_register_value", "pre_rsp", "pre_ssp", "pre_ssp_available",
    }
    for observation_index, observation in enumerate(observations):
        if observation_index % 256 == 0:
            _check_deadline(deadline, "during transform input replay")
        if (
            type(observation) is not dict
            or set(observation) != {"inputs", "ordinal", "route_id"}
            or type(observation.get("ordinal")) is not int
            or observation["ordinal"] in observed_ordinals
            or not previous_ordinal
            < observation["ordinal"]
            < snapshot["history_row_count"]
            or type(observation.get("route_id")) is not int
            or not 0 <= observation["route_id"] < len(transform_registry.routes)
            or type(observation.get("inputs")) is not list
        ):
            raise PreRootPathError("transform input observation row is malformed")
        ordinal = observation["ordinal"]
        route_id = observation["route_id"]
        if carrier_transform_ordinals.get(ordinal) != route_id:
            raise PreRootPathError(
                "transform input occurrence route differs from carrier history"
            )
        if route_id not in path_ids_by_route:
            raise PreRootPathError("transform input observation route is cross-spliced")
        route = transform_registry.routes[route_id]
        history_row = history_rows[ordinal]
        before = history_row.get("before") if type(history_row) is dict else None
        after = history_row.get("after") if type(history_row) is dict else None
        if (
            type(before) is not dict
            or type(after) is not dict
            or history_row.get("ordinal") != ordinal
            or (
                before.get("object_index"),
                before.get("virtual_address"),
                before.get("file_offset"),
            )
            != (
                route.source_location.object_index,
                route.source_location.virtual_address,
                route.source_file_offset,
            )
            or (
                after.get("object_index"),
                after.get("virtual_address"),
            )
            != (
                route.target_location.object_index,
                route.target_location.virtual_address,
            )
        ):
            raise PreRootPathError(
                "transform input observation differs from its history route"
            )
        observed_ordinals.add(ordinal)
        observed_route_ids.add(route_id)
        previous_ordinal = ordinal
        route_has_rsp = any(
            transform_registry.effects[effect_id].effect_kind == "rsp"
            for effect_id in route.effect_ids
        )
        route_has_ssp = any(
            transform_registry.effects[effect_id].effect_kind == "ssp"
            for effect_id in route.effect_ids
        )
        rsp_occurrence_count += int(route_has_rsp)
        ssp_occurrence_count += int(route_has_ssp)
        observed_effect_ids: list[int] = []
        terminal_rsp: int | None = None
        terminal_ssp: int | None = None
        previous_effect_position = -1
        previous_instruction_position = -1
        previous_post_rsp: int | None = None
        previous_post_ssp: int | None = None
        previous_post_ssp_available: bool | None = None
        for input_index, item in enumerate(observation["inputs"]):
            if (
                type(item) is not dict
                or set(item) != normalized_input_keys
                or type(item.get("effect_id")) is not int
                or type(item.get("input_index")) is not int
                or item.get("input_index") != input_index
                or any(
                    type(item.get(key)) is not bool
                    for key in (
                        "memory_available", "post_ssp_available",
                        "pre_ssp_available",
                    )
                )
                or any(
                    type(item.get(key)) is not int
                    or not 0 <= item[key] < 1 << 64
                    for key in normalized_input_keys
                    - {
                        "effect_id", "effect_kind", "input_index",
                        "memory_available", "post_ssp_available",
                        "pre_ssp_available",
                    }
                )
            ):
                raise PreRootPathError("transform input item is malformed")
            effect_id = item["effect_id"]
            try:
                effect_position = route.effect_ids.index(effect_id)
            except ValueError as exc:
                raise PreRootPathError(
                    "transform input item is outside its route"
                ) from exc
            if effect_position <= previous_effect_position:
                raise PreRootPathError("transform input effect order is stale")
            effect = transform_registry.effects[effect_id]
            instruction_position = route.instruction_locations.index(
                effect.location
            )
            if instruction_position <= previous_instruction_position:
                raise PreRootPathError("transform instruction order is stale")
            if previous_instruction_position >= 0:
                if previous_post_rsp is None:
                    raise PreRootPathError("transform RSP continuity is stale")
                rsp_deltas = route.instruction_rsp_deltas[
                    previous_instruction_position + 1 : instruction_position
                ]
                if any(delta is None for delta in rsp_deltas):
                    raise PreRootPathError("transform RSP continuity has a gap")
                expected_pre_rsp = previous_post_rsp
                for delta in rsp_deltas:
                    assert delta is not None
                    expected_pre_rsp = _uint64_add_signed(
                        expected_pre_rsp, delta, "transform RSP continuity"
                    )
                if item["pre_rsp"] != expected_pre_rsp:
                    raise PreRootPathError("transform RSP continuity differs")
                if (
                    previous_post_ssp_available is True
                    and item["pre_ssp_available"] is True
                ):
                    if previous_post_ssp is None:
                        raise PreRootPathError("transform SSP continuity is stale")
                    ssp_deltas = route.instruction_ssp_deltas[
                        previous_instruction_position + 1 : instruction_position
                    ]
                    if any(delta is None for delta in ssp_deltas):
                        raise PreRootPathError("transform SSP continuity has a gap")
                    expected_pre_ssp = previous_post_ssp
                    for delta in ssp_deltas:
                        assert delta is not None
                        expected_pre_ssp = _uint64_add_signed(
                            expected_pre_ssp, delta, "transform SSP continuity"
                        )
                    if item["pre_ssp"] != expected_pre_ssp:
                        raise PreRootPathError("transform SSP continuity differs")
            previous_effect_position = effect_position
            previous_instruction_position = instruction_position
            if item.get("effect_kind") != effect.effect_kind:
                raise PreRootPathError("transform input effect kind is stale")
            kind = _replay_transform_input(effect, item)
            transform_input_rows.append(PreRootTransformInputRow(
                ordinal=ordinal,
                route_id=route_id,
                input_index=input_index,
                effect_id=effect_id,
                pre_rsp=item["pre_rsp"],
                post_rsp=item["post_rsp"],
                pre_ssp=item["pre_ssp"],
                post_ssp=item["post_ssp"],
                pre_ssp_available=item["pre_ssp_available"],
                post_ssp_available=item["post_ssp_available"],
                pre_register_value=item["pre_register_value"],
                post_register_value=item["post_register_value"],
                memory_address=item["memory_address"],
                memory_value=item["memory_value"],
                memory_available=item["memory_available"],
            ))
            if effect.effect_kind == "rsp":
                terminal_rsp = item["post_rsp"]
            else:
                terminal_ssp = item["post_ssp"]
            previous_post_rsp = item["post_rsp"]
            previous_post_ssp = item["post_ssp"]
            previous_post_ssp_available = item["post_ssp_available"]
            transform_kind_counts[kind] = transform_kind_counts.get(kind, 0) + 1
            effect_kind_counts[effect.effect_kind] += 1
            evaluated_effect_ids.add(effect_id)
            observed_effect_ids.append(effect_id)
            input_count += 1
        omitted = set(route.effect_ids) - set(observed_effect_ids)
        if any(
            transform_registry.effects[effect_id].effect_kind != "ssp"
            for effect_id in omitted
        ):
            raise PreRootPathError("transform input omitted one RSP effect")
        if omitted:
            unavailable_ssp_occurrences += len(omitted)
            unavailable_ssp_effect_ids.update(omitted)
        if route_has_ssp and any(
            transform_registry.effects[effect_id].effect_kind == "ssp"
            for effect_id in observed_effect_ids
        ):
            ssp_routes_with_inputs.add(route_id)
        transform_route_occurrences.append((
            ordinal,
            route_id,
            terminal_rsp,
            terminal_ssp,
            terminal_ssp is not None,
        ))
    if (
        require_complete_registry_coverage
        and observed_route_ids != set(range(len(transform_registry.routes)))
    ):
        raise PreRootPathError("transform input route coverage is incomplete")
    expected_effect_kind_counts = {
        key: value for key, value in effect_kind_counts.items() if value
    }
    expected_transform_kind_counts = dict(sorted(transform_kind_counts.items()))
    if (
        len(observations) != snapshot.get("route_occurrence_count")
        or input_count != snapshot.get("input_count")
        or input_count == 0
        or len(evaluated_effect_ids) != snapshot.get("evaluated_effect_site_count")
        or expected_effect_kind_counts
        != snapshot.get("evaluated_effect_kind_counts")
        or expected_transform_kind_counts != snapshot.get("kind_counts")
        or unavailable_ssp_occurrences
        != snapshot.get("unavailable_ssp_effect_occurrence_count")
        or len(unavailable_ssp_effect_ids)
        != snapshot.get("unavailable_ssp_effect_site_count")
        or (
            require_complete_registry_coverage
            and evaluated_effect_ids != set(range(len(transform_registry.effects)))
        )
    ):
        raise PreRootPathError("transform input capture totals are stale")
    observed_path_ids = {
        path_id
        for route_id in observed_route_ids
        for path_id in path_ids_by_route[route_id]
    }
    rsp_path_ids = tuple(
        path_id for path_id in rsp_path_ids if path_id in observed_path_ids
    )
    ssp_path_ids = tuple(
        path_id for path_id in ssp_path_ids if path_id in observed_path_ids
    )
    if not rsp_path_ids or not ssp_path_ids:
        raise PreRootPathError("transform input carrier lacks both effect axes")
    ssp_evaluated_path_ids = tuple(
        path_id
        for path_id in ssp_path_ids
        if path_binding.paths[path_id].ssp_relation[0] != "u"
        and route_by_path_id[path_id] in ssp_routes_with_inputs
    )
    ssp_unavailable_path_ids = tuple(
        path_id
        for path_id in ssp_path_ids
        if path_binding.paths[path_id].ssp_relation[0] == "u"
    )
    if set(ssp_evaluated_path_ids).union(ssp_unavailable_path_ids) != set(
        ssp_path_ids
    ):
        raise PreRootPathError("transform input SSP path classification is incomplete")
    binding = PreRootTransformInputBinding(
        _TRANSFORM_INPUT_BINDING_TOKEN,
        site_graph_sha256=path_binding.site_graph_sha256,
        path_binding_sha256=path_binding.binding_sha256,
        transform_registry_sha256=transform_registry.registry_sha256,
        evidence_carrier_sha256=carrier_sha256,
        normalized_observations_sha256=observations_sha256,
        transform_input_rows=tuple(transform_input_rows),
        history_normalized_sequence_sha256=snapshot[
            "history_normalized_sequence_sha256"
        ],
        history_row_count=snapshot["history_row_count"],
        transform_route_occurrences=tuple(transform_route_occurrences),
        rsp_transform_path_ids=rsp_path_ids,
        ssp_transform_path_ids=ssp_path_ids,
        ssp_evaluated_path_ids=ssp_evaluated_path_ids,
        ssp_unavailable_path_ids=ssp_unavailable_path_ids,
        rsp_transform_occurrence_count=rsp_occurrence_count,
        ssp_transform_occurrence_count=ssp_occurrence_count,
        transform_route_occurrence_count=len(observations),
        transform_input_count=input_count,
        evaluated_effect_site_count=len(evaluated_effect_ids),
        unavailable_ssp_effect_occurrence_count=(
            unavailable_ssp_occurrences
        ),
        registry_coverage_complete=require_complete_registry_coverage,
    )
    binding.canonical_payload()
    _check_deadline(deadline, "after transform input binding")
    return binding


@dataclass(frozen=True, slots=True, init=False)
class PreRootReturnWordBinding:
    """Pure binding of observed RET words to exact history occurrences."""

    site_graph_sha256: str
    path_binding_sha256: str
    return_registry_sha256: str
    transform_input_binding_sha256: str | None
    evidence_carrier_sha256: str
    decoder_policy_sha256: str
    decoder_seal_sha256: str
    runtime_object_seal_sha256: str
    load_biases_sha256: str
    normalized_observations_sha256: str
    history_normalized_sequence_sha256: str
    history_raw_transcript_sha256: str
    history_register_rows_sha256: str
    history_row_count: int
    return_path_ids: tuple[int, ...]
    shadow_evaluated_path_ids: tuple[int, ...]
    shadow_unavailable_path_ids: tuple[int, ...]
    route_occurrence_count: int
    ordinary_return_word_count: int
    available_shadow_word_count: int
    unavailable_shadow_occurrence_count: int
    registry_coverage_complete: bool
    runtime_return_words_observed: bool
    return_word_paths_evaluated: bool
    ordinary_return_target_history_bound: bool
    available_shadow_return_words_bound: bool
    shadow_return_target_history_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    binding_sha256: str
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        site_graph_sha256: str,
        path_binding_sha256: str,
        return_registry_sha256: str,
        transform_input_binding_sha256: str | None,
        evidence_carrier_sha256: str,
        decoder_policy_sha256: str,
        decoder_seal_sha256: str,
        runtime_object_seal_sha256: str,
        load_biases_sha256: str,
        normalized_observations_sha256: str,
        history_normalized_sequence_sha256: str,
        history_raw_transcript_sha256: str,
        history_register_rows_sha256: str,
        history_row_count: int,
        return_path_ids: tuple[int, ...],
        shadow_evaluated_path_ids: tuple[int, ...],
        shadow_unavailable_path_ids: tuple[int, ...],
        route_occurrence_count: int,
        ordinary_return_word_count: int,
        available_shadow_word_count: int,
        unavailable_shadow_occurrence_count: int,
        registry_coverage_complete: bool = True,
    ) -> None:
        if token is not _RETURN_WORD_BINDING_TOKEN:
            raise TypeError("pre-root return word binding is builder-minted")
        complete_shadow = unavailable_shadow_occurrence_count == 0
        values: dict[str, object] = {
            "site_graph_sha256": site_graph_sha256,
            "path_binding_sha256": path_binding_sha256,
            "return_registry_sha256": return_registry_sha256,
            "transform_input_binding_sha256": transform_input_binding_sha256,
            "evidence_carrier_sha256": evidence_carrier_sha256,
            "decoder_policy_sha256": decoder_policy_sha256,
            "decoder_seal_sha256": decoder_seal_sha256,
            "runtime_object_seal_sha256": runtime_object_seal_sha256,
            "load_biases_sha256": load_biases_sha256,
            "normalized_observations_sha256": normalized_observations_sha256,
            "history_normalized_sequence_sha256": history_normalized_sequence_sha256,
            "history_raw_transcript_sha256": history_raw_transcript_sha256,
            "history_register_rows_sha256": history_register_rows_sha256,
            "history_row_count": history_row_count,
            "return_path_ids": return_path_ids,
            "shadow_evaluated_path_ids": shadow_evaluated_path_ids,
            "shadow_unavailable_path_ids": shadow_unavailable_path_ids,
            "route_occurrence_count": route_occurrence_count,
            "ordinary_return_word_count": ordinary_return_word_count,
            "available_shadow_word_count": available_shadow_word_count,
            "unavailable_shadow_occurrence_count": unavailable_shadow_occurrence_count,
            "registry_coverage_complete": registry_coverage_complete,
            "runtime_return_words_observed": True,
            "return_word_paths_evaluated": True,
            "ordinary_return_target_history_bound": True,
            "available_shadow_return_words_bound": bool(available_shadow_word_count),
            "shadow_return_target_history_bound": complete_shadow,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "binding_sha256": "",
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "binding_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _RETURN_WORD_BINDING_TOKEN:
            raise PreRootPathError("pre-root return word provenance is stale")
        digests = (
            self.site_graph_sha256,
            self.path_binding_sha256,
            self.return_registry_sha256,
            self.evidence_carrier_sha256,
            self.decoder_policy_sha256,
            self.decoder_seal_sha256,
            self.runtime_object_seal_sha256,
            self.load_biases_sha256,
            self.normalized_observations_sha256,
            self.history_normalized_sequence_sha256,
            self.history_raw_transcript_sha256,
            self.history_register_rows_sha256,
        )
        path_tables = (
            self.return_path_ids,
            self.shadow_evaluated_path_ids,
            self.shadow_unavailable_path_ids,
        )
        if (
            any(not _is_digest(value) for value in digests)
            or (
                self.transform_input_binding_sha256 is not None
                and not _is_digest(self.transform_input_binding_sha256)
            )
            or any(
                type(table) is not tuple
                or table != tuple(sorted(set(table)))
                or any(
                    type(path_id) is not int or not 0 <= path_id < MAX_PATHS
                    for path_id in table
                )
                for table in path_tables
            )
            or not self.return_path_ids
            or set(self.shadow_evaluated_path_ids).intersection(
                self.shadow_unavailable_path_ids
            )
            or set(self.shadow_evaluated_path_ids).union(
                self.shadow_unavailable_path_ids
            ) != set(self.return_path_ids)
        ):
            raise PreRootPathError("pre-root return word path tables are stale")
        counts = (
            self.history_row_count,
            self.route_occurrence_count,
            self.ordinary_return_word_count,
        )
        if (
            any(
                type(value) is not int or not 0 < value <= MAX_TRANSITIONS
                for value in counts
            )
            or self.route_occurrence_count != self.ordinary_return_word_count
            or type(self.available_shadow_word_count) is not int
            or not 0 <= self.available_shadow_word_count <= self.route_occurrence_count
            or type(self.unavailable_shadow_occurrence_count) is not int
            or not 0 <= self.unavailable_shadow_occurrence_count <= self.route_occurrence_count
            or self.available_shadow_word_count
            + self.unavailable_shadow_occurrence_count
            != self.route_occurrence_count
        ):
            raise PreRootPathError("pre-root return word counts are stale")
        flags = {
            "available_shadow_return_words_bound": self.available_shadow_return_words_bound,
            "confinement_complete": self.confinement_complete,
            "gap_free_history": self.gap_free_history,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "non_authoritative": self.non_authoritative,
            "ordinary_return_target_history_bound": self.ordinary_return_target_history_bound,
            "return_word_paths_evaluated": self.return_word_paths_evaluated,
            "rollout_authority": self.rollout_authority,
            "runtime_return_words_observed": self.runtime_return_words_observed,
            "shadow_return_target_history_bound": self.shadow_return_target_history_bound,
            "verifier_authority": self.verifier_authority,
        }
        if self.registry_coverage_complete is not True:
            flags["registry_coverage_complete"] = self.registry_coverage_complete
        expected_true = {
            "non_authoritative",
            "ordinary_return_target_history_bound",
            "return_word_paths_evaluated",
            "runtime_return_words_observed",
        }
        if self.available_shadow_word_count:
            expected_true.add("available_shadow_return_words_bound")
        if self.unavailable_shadow_occurrence_count == 0:
            expected_true.add("shadow_return_target_history_bound")
        if (
            type(self.registry_coverage_complete) is not bool
            or any(type(value) is not bool for value in flags.values())
            or any(flags[name] is not True for name in expected_true)
            or any(flags[name] is not False for name in set(flags) - expected_true)
        ):
            raise PreRootPathError("pre-root return word flags are stale")
        return {
            "backend": (
                RETURN_WORD_BINDING_BACKEND
                if self.registry_coverage_complete
                else RETURN_WORD_COVERAGE_BINDING_BACKEND
            ),
            "counts": {
                "available_shadow_word_count": self.available_shadow_word_count,
                "ordinary_return_word_count": self.ordinary_return_word_count,
                "route_occurrence_count": self.route_occurrence_count,
                "unavailable_shadow_occurrence_count": (
                    self.unavailable_shadow_occurrence_count
                ),
            },
            "flags": flags,
            "history_normalized_sequence_sha256": (
                self.history_normalized_sequence_sha256
            ),
            "history_raw_transcript_sha256": self.history_raw_transcript_sha256,
            "history_register_rows_sha256": self.history_register_rows_sha256,
            "history_row_count": self.history_row_count,
            "evidence_carrier_sha256": self.evidence_carrier_sha256,
            "decoder_seal_sha256": self.decoder_seal_sha256,
            "decoder_policy_sha256": self.decoder_policy_sha256,
            "load_biases_sha256": self.load_biases_sha256,
            "normalized_observations_sha256": self.normalized_observations_sha256,
            "path_binding_sha256": self.path_binding_sha256,
            "return_path_ids": list(self.return_path_ids),
            "return_registry_sha256": self.return_registry_sha256,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema": (
                RETURN_WORD_BINDING_SCHEMA
                if self.registry_coverage_complete
                else RETURN_WORD_COVERAGE_BINDING_SCHEMA
            ),
            "shadow_evaluated_path_ids": list(self.shadow_evaluated_path_ids),
            "shadow_unavailable_path_ids": list(self.shadow_unavailable_path_ids),
            "site_graph_sha256": self.site_graph_sha256,
            "transform_input_binding_sha256": self.transform_input_binding_sha256,
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(),
            "pre-root return word binding",
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != self.binding_sha256:
            raise PreRootPathError("pre-root return word binding digest is stale")
        payload["binding_sha256"] = self.binding_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self.canonical_payload(),
            "pre-root return word binding",
        )

    def digest(self) -> str:
        self.canonical_payload()
        return self.binding_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootReturnWordBinding cannot be serialized as authority")


def _uint64_add_signed(value: int, delta: int, label: str) -> int:
    if (
        type(value) is not int
        or not 0 <= value < 1 << 64
        or type(delta) is not int
        or not _INT64_MIN <= delta <= _INT64_MAX
    ):
        raise PreRootPathError(f"{label} operands are malformed")
    result = value + delta
    if not 0 <= result < 1 << 64:
        raise PreRootPathError(f"{label} exceeds uint64")
    return result


def _return_history_relation(value: object) -> tuple[object, ...] | None:
    if (
        type(value) is dict
        and set(value) == {"delta", "kind"}
        and value.get("kind") == "observed_fixed"
        and type(value.get("delta")) is int
    ):
        return ("f", value["delta"])
    if type(value) is dict and value == {"kind": "unavailable"}:
        return ("u",)
    return None


def _return_history_shape(row: object) -> tuple[object, ...]:
    if type(row) is not dict:
        raise PreRootPathError("return word history row is malformed")
    before = row.get("before")
    after = row.get("after")
    if type(before) is not dict or type(after) is not dict:
        raise PreRootPathError("return word history locations are malformed")
    edge = _return_history_edge(row)
    stop_class = row.get("stop_class")
    trap_code = row.get("trap_code")
    rsp_relation = _return_history_relation(row.get("rsp_relation"))
    ssp_relation = _return_history_relation(row.get("ssp_relation"))
    r13_changed = row.get("r13_changed")
    if (
        type(stop_class) is not str
        or type(trap_code) is not int
        or rsp_relation is None
        or ssp_relation is None
        or type(r13_changed) is not bool
    ):
        raise PreRootPathError("return word history route state is malformed")
    return (
        *edge,
        stop_class,
        trap_code,
        rsp_relation,
        ssp_relation,
        r13_changed,
    )


def _return_history_edge(row: object) -> tuple[object, ...]:
    if type(row) is not dict:
        raise PreRootPathError("return word history row is malformed")
    before = row.get("before")
    after = row.get("after")
    if type(before) is not dict or type(after) is not dict:
        raise PreRootPathError("return word history locations are malformed")
    edge = (
        before.get("object_index"),
        before.get("virtual_address"),
        before.get("file_offset"),
        after.get("object_index"),
        after.get("virtual_address"),
    )
    if any(type(value) is not int for value in edge):
        raise PreRootPathError("return word history edge is malformed")
    return edge


def _snapshot_return_history_routes(
    history_capture: object,
    *,
    expected_digest: str,
    expected_row_count: int,
    return_registry: PreRootReturnCaptureRegistry,
    deadline_monotonic: float | None,
) -> dict[int, int]:
    """Hash expanded history and retain only exact RET route occurrences."""
    if type(history_capture) is not dict:
        raise PreRootPathError("return word history binding is stale")
    rows = history_capture.get("normalized_rows")
    if (
        type(rows) is not list
        or len(rows) != expected_row_count
        or history_capture.get("row_count") != expected_row_count
        or history_capture.get("normalized_sequence_sha256") != expected_digest
    ):
        raise PreRootPathError("return word history binding is stale")
    route_by_shape: dict[tuple[object, ...], int] = {}
    return_edges: set[tuple[object, ...]] = set()
    for route_id, route in enumerate(return_registry.routes):
        edge = (
            route.source_location.object_index,
            route.source_location.virtual_address,
            route.source_file_offset,
            route.target_location.object_index,
            route.target_location.virtual_address,
        )
        shape = (
            *edge,
            "branch",
            2,
            ("f", route.rsp_relation[1]),
            (
                ("f", route.ssp_relation[1])
                if route.ssp_relation[0] == "f"
                else ("u",)
            ),
            route.r13_changed,
        )
        if shape in route_by_shape:
            raise PreRootPathError("return registry history shape is ambiguous")
        route_by_shape[shape] = route_id
        return_edges.add(edge)
    digest = hashlib.sha256()
    digest.update(b"[")
    encoded_size = 1
    occurrences: dict[int, int] = {}
    for ordinal, row in enumerate(rows):
        if ordinal % 256 == 0:
            _check_deadline(deadline_monotonic, "during return history binding")
        try:
            encoded = json.dumps(
                row,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode("ascii")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise PreRootPathError(
                "return word history is not canonical JSON"
            ) from exc
        encoded_size += len(encoded) + (1 if ordinal else 0)
        if encoded_size + 1 > MAX_SOURCE_CAPTURE_BYTES:
            raise PreRootPathError("return word history exceeds source byte capacity")
        if ordinal:
            digest.update(b",")
        digest.update(encoded)
        edge = _return_history_edge(row)
        route_id = (
            route_by_shape.get(_return_history_shape(row))
            if edge in return_edges
            else None
        )
        if edge in return_edges and route_id is None:
            raise PreRootPathError("return word history route state differs")
        if route_id is not None:
            if row.get("ordinal") != ordinal:
                raise PreRootPathError("return word history ordinal is stale")
            occurrences[ordinal] = route_id
    digest.update(b"]")
    if digest.hexdigest() != expected_digest or not occurrences:
        raise PreRootPathError("return word history binding is stale")
    return occurrences


def _snapshot_return_decoder_seal(
    evidence: object,
    *,
    expected_digest: str,
    expected_policy_sha256: str,
    return_registry: PreRootReturnCaptureRegistry,
) -> tuple[tuple[tuple[int, int], ...], str, str]:
    """Validate the held runtime load-bias carrier used for RET addresses."""
    try:
        encoded = _canonical_bytes(evidence, "return word decoder seal")
        snapshot = json.loads(encoded)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("return word decoder seal snapshot failed") from exc
    keys = {
        "backend", "confinement_complete", "gap_free_history",
        "live_collector_provenance_bound", "load_biases",
        "load_biases_bound", "non_authoritative", "policy_sha256",
        "rollout_authority", "runtime_object_seal_bound",
        "runtime_object_seal_sha256", "runtime_spans", "schema_version",
        "snapshot_pid", "snapshot_sha256", "snapshot_start_time_ticks",
        "verifier_authority",
    }
    if (
        not _is_digest(expected_digest)
        or hashlib.sha256(encoded).hexdigest() != expected_digest
        or type(snapshot) is not dict
        or set(snapshot) != keys
        or snapshot.get("backend")
        != "runtime-object-bound-live-decoder-x86_64-v1"
        or snapshot.get("schema_version") != 1
        or not _is_digest(expected_policy_sha256)
        or snapshot.get("policy_sha256") != expected_policy_sha256
        or not _is_digest(snapshot.get("runtime_object_seal_sha256"))
        or not _is_digest(snapshot.get("snapshot_sha256"))
        or type(snapshot.get("snapshot_pid")) is not int
        or snapshot["snapshot_pid"] <= 0
        or type(snapshot.get("snapshot_start_time_ticks")) is not int
        or snapshot["snapshot_start_time_ticks"] <= 0
        or type(snapshot.get("runtime_spans")) is not list
        or not snapshot["runtime_spans"]
        or any(
            snapshot.get(name) is not expected
            for name, expected in {
                "confinement_complete": False,
                "gap_free_history": False,
                "live_collector_provenance_bound": False,
                "load_biases_bound": True,
                "non_authoritative": True,
                "rollout_authority": False,
                "runtime_object_seal_bound": True,
                "verifier_authority": False,
            }.items()
        )
    ):
        raise PreRootPathError("return word decoder seal is stale")
    load_rows = snapshot.get("load_biases")
    if (
        type(load_rows) is not list
        or len(load_rows) != len(return_registry.object_identities)
    ):
        raise PreRootPathError("return word decoder load biases are incomplete")
    biases: list[tuple[int, int]] = []
    for object_index, row in enumerate(load_rows):
        if (
            type(row) is not list
            or len(row) != 2
            or row[0] != object_index
            or type(row[1]) is not int
            or not 0 <= row[1] < 1 << 64
        ):
            raise PreRootPathError("return word decoder load bias is malformed")
        biases.append((object_index, row[1]))
    load_biases_sha256 = hashlib.sha256(
        _canonical_bytes(load_rows, "return word decoder load biases")
    ).hexdigest()
    return (
        tuple(biases),
        snapshot["runtime_object_seal_sha256"],
        load_biases_sha256,
    )


def _runtime_location_address(
    load_biases: tuple[tuple[int, int], ...],
    location: ObjectRelativeLocation,
    label: str,
) -> int:
    if (
        type(location) is not ObjectRelativeLocation
        or not 0 <= location.object_index < len(load_biases)
        or load_biases[location.object_index][0] != location.object_index
    ):
        raise PreRootPathError(f"{label} location is malformed")
    bias = load_biases[location.object_index][1]
    if bias > (1 << 64) - 1 - location.virtual_address:
        raise PreRootPathError(f"{label} runtime address overflows")
    return bias + location.virtual_address


def validate_pre_root_return_word_capture(
    return_registry: PreRootReturnCaptureRegistry,
    capture: object,
    *,
    history_capture: object,
    history_register_capture: object,
    decoder_seal_evidence: object,
    decoder_seal_sha256: str,
    decoder_policy_sha256: str,
    evidence_carrier: object,
    evidence_carrier_sha256: str | None,
    require_complete_registry_coverage: bool = True,
    deadline_monotonic: float | None = None,
) -> dict[str, object]:
    """Fail closed on one normalized RET capture without minting authority."""
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before return capture validation")
    if type(return_registry) is not PreRootReturnCaptureRegistry:
        raise ValueError("return word registry has the wrong exact type")
    if type(require_complete_registry_coverage) is not bool:
        raise ValueError("return word coverage selector must be exact bool")
    return_registry.canonical_payload()
    try:
        snapshot = json.loads(_canonical_bytes(capture, "return word capture"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("return word capture snapshot failed") from exc
    carrier = evidence_carrier
    carrier_sha256 = _canonical_digest_bounded(
        evidence_carrier,
        "return word evidence carrier",
        maximum_bytes=MAX_PRE_ROOT_EVIDENCE_CARRIER_BYTES,
        deadline_monotonic=deadline,
    )
    if (
        (
            evidence_carrier_sha256 is not None
            and (
                not _is_digest(evidence_carrier_sha256)
                or carrier_sha256 != evidence_carrier_sha256
            )
        )
        or type(carrier) is not dict
    ):
        raise PreRootPathError("return word evidence carrier digest differs")
    nested_evidence = {
        "pre_root_history_capture": history_capture,
        "pre_root_return_register_capture": history_register_capture,
        "pre_root_return_word_capture": capture,
    }
    if any(
        carrier.get(name) != value
        for name, value in nested_evidence.items()
    ):
        raise PreRootPathError("return word evidence carrier content differs")
    decoder_source = carrier.get("trace")
    if (
        type(decoder_source) is not dict
        or "decoder_seal_evidence" not in decoder_source
    ):
        decoder_source = carrier
    if (
        type(decoder_source) is not dict
        or decoder_source.get("decoder_seal_evidence")
        != decoder_seal_evidence
        or decoder_source.get("decoder_seal_sha256") != decoder_seal_sha256
        or decoder_source.get("decoder_policy_sha256") != decoder_policy_sha256
        or carrier.get("decoder_seal_sha256") != decoder_seal_sha256
        or carrier.get("decoder_policy_sha256") != decoder_policy_sha256
    ):
        raise PreRootPathError("return word evidence carrier decoder differs")
    expected_keys = {
        "available_shadow_word_count", "available_shadow_words_observed",
        "backend", "confinement_complete", "decoder_seal_sha256",
        "gap_free_history", "history_normalized_sequence_sha256",
        "history_raw_transcript_sha256", "history_register_rows_sha256",
        "history_row_count",
        "live_collector_provenance_bound", "load_biases",
        "load_biases_sha256", "non_authoritative", "normalized_observations",
        "normalized_observations_sha256", "ordinary_return_target_history_bound",
        "ordinary_return_word_count", "path_binding_sha256", "registry_sha256",
        "return_word_paths_evaluated", "rollout_authority",
        "route_occurrence_count", "runtime_object_seal_sha256",
        "runtime_return_words_observed", "schema", "site_graph_sha256",
        "transform_registry_sha256", "unavailable_shadow_occurrence_count",
        "verifier_authority",
    }
    if (
        type(snapshot) is not dict
        or set(snapshot) != expected_keys
        or snapshot.get("schema")
        != "forward-edge-pre-root-return-word-capture-v1"
        or snapshot.get("backend")
        != "linux-ptrace-pre-ret-return-word-x86_64-v1"
        or snapshot.get("site_graph_sha256") != return_registry.site_graph_sha256
        or snapshot.get("path_binding_sha256")
        != return_registry.path_binding_sha256
        or snapshot.get("registry_sha256") != return_registry.registry_sha256
        or snapshot.get("transform_registry_sha256")
        != return_registry.transform_registry_sha256
        or snapshot.get("decoder_seal_sha256") != decoder_seal_sha256
        or not _is_digest(snapshot.get("history_normalized_sequence_sha256"))
        or not _is_digest(snapshot.get("history_raw_transcript_sha256"))
        or type(snapshot.get("history_row_count")) is not int
        or not 1 <= snapshot["history_row_count"] <= MAX_TRANSITIONS
        or any(
            snapshot.get(name) is not expected
            for name, expected in {
                "confinement_complete": False,
                "gap_free_history": False,
                "live_collector_provenance_bound": False,
                "non_authoritative": True,
                "ordinary_return_target_history_bound": False,
                "return_word_paths_evaluated": True,
                "rollout_authority": False,
                "runtime_return_words_observed": True,
                "verifier_authority": False,
            }.items()
        )
    ):
        raise PreRootPathError("return word capture contract is stale")
    if (
        type(history_capture) is not dict
        or history_capture.get("raw_transcript_sha256")
        != snapshot["history_raw_transcript_sha256"]
    ):
        raise PreRootPathError("return word raw history binding is stale")
    load_biases, runtime_object_seal_sha256, load_biases_sha256 = (
        _snapshot_return_decoder_seal(
            decoder_seal_evidence,
            expected_digest=decoder_seal_sha256,
            expected_policy_sha256=decoder_policy_sha256,
            return_registry=return_registry,
        )
    )
    expected_load_rows = [list(row) for row in load_biases]
    if (
        snapshot.get("load_biases") != expected_load_rows
        or snapshot.get("load_biases_sha256") != load_biases_sha256
        or snapshot.get("runtime_object_seal_sha256")
        != runtime_object_seal_sha256
    ):
        raise PreRootPathError("return word runtime object binding differs")
    register_keys = {
        "backend", "confinement_complete", "gap_free_history",
        "history_normalized_sequence_sha256", "history_raw_transcript_sha256",
        "history_register_rows", "history_register_rows_sha256",
        "history_row_count", "live_collector_provenance_bound",
        "non_authoritative", "registry_sha256", "rollout_authority",
        "schema", "verifier_authority",
    }
    if (
        type(history_register_capture) is not dict
        or set(history_register_capture) != register_keys
        or history_register_capture.get("schema")
        != "forward-edge-pre-root-return-register-capture-v1"
        or history_register_capture.get("backend")
        != "linux-ptrace-pre-root-register-snapshot-x86_64-v1"
        or history_register_capture.get("registry_sha256")
        != return_registry.registry_sha256
        or history_register_capture.get("history_normalized_sequence_sha256")
        != snapshot["history_normalized_sequence_sha256"]
        or history_register_capture.get("history_raw_transcript_sha256")
        != snapshot["history_raw_transcript_sha256"]
        or history_register_capture.get("history_row_count")
        != snapshot["history_row_count"]
        or history_register_capture.get("history_register_rows_sha256")
        != snapshot["history_register_rows_sha256"]
        or any(
            history_register_capture.get(name) is not expected
            for name, expected in {
                "confinement_complete": False,
                "gap_free_history": False,
                "live_collector_provenance_bound": False,
                "non_authoritative": True,
                "rollout_authority": False,
                "verifier_authority": False,
            }.items()
        )
    ):
        raise PreRootPathError("return word register carrier is stale")
    observations = snapshot.get("normalized_observations")
    register_rows = history_register_capture.get("history_register_rows")
    if type(observations) is not list or not observations:
        raise PreRootPathError("return word observation table is empty")
    if type(register_rows) is not list or len(register_rows) != len(observations):
        raise PreRootPathError("return word history register table is incomplete")
    observations_sha256 = hashlib.sha256(
        _canonical_bytes(observations, "return word observations")
    ).hexdigest()
    register_rows_sha256 = hashlib.sha256(
        _canonical_bytes(register_rows, "return word history registers")
    ).hexdigest()
    if (
        observations_sha256 != snapshot.get("normalized_observations_sha256")
        or register_rows_sha256 != snapshot.get("history_register_rows_sha256")
    ):
        raise PreRootPathError("return word observation digest is stale")
    expected_routes_by_ordinal = _snapshot_return_history_routes(
        history_capture,
        expected_digest=snapshot["history_normalized_sequence_sha256"],
        expected_row_count=snapshot["history_row_count"],
        return_registry=return_registry,
        deadline_monotonic=deadline,
    )
    expected_ordinals = set(expected_routes_by_ordinal)
    observation_keys = {
        "before_rsp", "before_ssp", "before_ssp_available", "ordinary_address",
        "ordinary_word", "ordinal", "path_id", "post_location", "post_rip",
        "post_rsp", "post_ssp", "post_ssp_available", "pre_ret_location",
        "pre_ret_rip", "pre_ret_rsp", "pre_ret_ssp",
        "pre_ret_ssp_available", "route_id", "shadow_address",
        "shadow_available", "shadow_word",
    }
    register_keys = {
        "after_r13", "after_rip", "after_rsp", "after_ssp",
        "after_ssp_available", "before_r13", "before_rip", "before_rsp",
        "before_ssp", "before_ssp_available", "ordinal",
    }
    observed_ordinals: set[int] = set()
    observed_route_ids: set[int] = set()
    available_occurrences = 0
    unavailable_occurrences = 0
    previous_ordinal = -1
    for index, (observation, register_row) in enumerate(
        zip(observations, register_rows, strict=True)
    ):
        if index % 256 == 0:
            _check_deadline(deadline, "during return word replay")
        if (
            type(observation) is not dict
            or set(observation) != observation_keys
            or type(register_row) is not dict
            or set(register_row) != register_keys
            or type(observation.get("ordinal")) is not int
            or register_row.get("ordinal") != observation.get("ordinal")
            or observation["ordinal"] not in expected_ordinals
            or observation["ordinal"] in observed_ordinals
            or observation["ordinal"] <= previous_ordinal
            or type(observation.get("path_id")) is not int
            or type(observation.get("route_id")) is not int
            or any(
                type(observation.get(name)) is not bool
                for name in (
                    "before_ssp_available", "post_ssp_available",
                    "pre_ret_ssp_available", "shadow_available",
                )
            )
            or any(
                type(register_row.get(name)) is not bool
                for name in ("before_ssp_available", "after_ssp_available")
            )
            or any(
                type(observation.get(name)) is not int
                or not 0 <= observation[name] < 1 << 64
                for name in observation_keys
                - {
                    "before_ssp_available", "ordinal", "path_id", "post_location",
                    "post_ssp_available", "pre_ret_location",
                    "pre_ret_ssp_available", "route_id", "shadow_available",
                }
            )
            or any(
                type(register_row.get(name)) is not int
                or not 0 <= register_row[name] < 1 << 64
                for name in register_keys
                - {"after_ssp_available", "before_ssp_available", "ordinal"}
            )
            or any(
                type(observation.get(name)) is not list
                or len(observation[name]) != 2
                or type(observation[name][0]) is not int
                or type(observation[name][1]) is not int
                for name in ("post_location", "pre_ret_location")
            )
        ):
            raise PreRootPathError("return word observation row is malformed")
        ordinal = observation["ordinal"]
        route_id = expected_routes_by_ordinal[ordinal]
        route = return_registry.routes[route_id]
        path_id = route.path_id
        if observation["path_id"] != path_id or observation["route_id"] != route_id:
            raise PreRootPathError("return word observation route is cross-spliced")
        expected_before_rip = _runtime_location_address(
            load_biases, route.source_location, "return source"
        )
        expected_pre_ret_rip = _runtime_location_address(
            load_biases, route.ret_location, "pre-RET"
        )
        expected_post_rip = _runtime_location_address(
            load_biases, route.target_location, "return target"
        )
        if (
            observation["pre_ret_location"]
            != route.ret_location.canonical_payload()
            or observation["post_location"]
            != route.target_location.canonical_payload()
            or observation["pre_ret_rip"] != expected_pre_ret_rip
            or observation["post_rip"] != expected_post_rip
            or register_row["before_rip"] != expected_before_rip
            or register_row["after_rip"] != expected_post_rip
            or (register_row["before_r13"] != register_row["after_r13"])
            is not route.r13_changed
            or register_row["before_rsp"] != observation["before_rsp"]
            or register_row["before_ssp"] != observation["before_ssp"]
            or register_row["before_ssp_available"]
            is not observation["before_ssp_available"]
            or register_row["after_rsp"] != observation["post_rsp"]
            or register_row["after_ssp"] != observation["post_ssp"]
            or register_row["after_ssp_available"]
            is not observation["post_ssp_available"]
        ):
            raise PreRootPathError("return word runtime history differs")
        if (
            observation["ordinary_address"] != observation["pre_ret_rsp"]
            or observation["ordinary_word"] != observation["post_rip"]
            or observation["post_rsp"]
            != _uint64_add_signed(
                observation["pre_ret_rsp"], route.ret_rsp_delta, "RET RSP"
            )
            or observation["post_rsp"] - observation["before_rsp"]
            != route.rsp_relation[1]
        ):
            raise PreRootPathError("ordinary return word or RSP arithmetic differs")
        if route.pre_ret_rsp_delta is not None and (
            observation["pre_ret_rsp"]
            != _uint64_add_signed(
                observation["before_rsp"], route.pre_ret_rsp_delta, "pre-RET RSP"
            )
        ):
            raise PreRootPathError("fixed pre-RET RSP differs")
        if route.shadow_capture_class == "available":
            if (
                observation["before_ssp_available"] is not True
                or observation["pre_ret_ssp_available"] is not True
                or observation["post_ssp_available"] is not True
                or observation["shadow_available"] is not True
                or observation["shadow_address"] != observation["pre_ret_ssp"]
                or observation["shadow_word"] != observation["post_rip"]
                or observation["post_ssp"]
                != _uint64_add_signed(
                    observation["pre_ret_ssp"], route.ret_ssp_delta, "RET SSP"
                )
                or observation["post_ssp"] - observation["before_ssp"]
                != route.ssp_relation[1]
            ):
                raise PreRootPathError("shadow return word or SSP arithmetic differs")
            if route.pre_ret_ssp_delta is not None and (
                observation["pre_ret_ssp"]
                != _uint64_add_signed(
                    observation["before_ssp"], route.pre_ret_ssp_delta,
                    "pre-RET SSP",
                )
            ):
                raise PreRootPathError("fixed pre-RET SSP differs")
            available_occurrences += 1
        else:
            if (
                observation["before_ssp_available"] is not False
                or observation["pre_ret_ssp_available"] is not False
                or observation["post_ssp_available"] is not False
                or observation["shadow_available"] is not False
                or any(
                    observation[name] != 0
                    for name in (
                        "before_ssp", "pre_ret_ssp", "post_ssp",
                        "shadow_address", "shadow_word",
                    )
                )
            ):
                raise PreRootPathError("unavailable shadow route invented evidence")
            unavailable_occurrences += 1
        observed_ordinals.add(ordinal)
        observed_route_ids.add(route_id)
        previous_ordinal = ordinal
    count_names = (
        "route_occurrence_count", "ordinary_return_word_count",
        "available_shadow_word_count", "unavailable_shadow_occurrence_count",
    )
    if any(type(snapshot.get(name)) is not int for name in count_names):
        raise PreRootPathError("return word capture count types are stale")
    if observed_ordinals != expected_ordinals:
        raise PreRootPathError("return word occurrence coverage is stale")
    if (
        require_complete_registry_coverage
        and observed_route_ids != set(range(len(return_registry.routes)))
    ):
        raise PreRootPathError("return word route coverage is stale")
    if (
        len(observations) != snapshot["route_occurrence_count"]
        or len(observations) != snapshot["ordinary_return_word_count"]
    ):
        raise PreRootPathError("return word ordinary totals are stale")
    if (
        available_occurrences != snapshot["available_shadow_word_count"]
        or unavailable_occurrences
        != snapshot["unavailable_shadow_occurrence_count"]
        or snapshot.get("available_shadow_words_observed")
        is not (available_occurrences > 0)
    ):
        raise PreRootPathError("return word shadow totals are stale")
    _check_deadline(deadline, "after return capture validation")
    return {
        "available_occurrences": available_occurrences,
        "decoder_seal_sha256": decoder_seal_sha256,
        "decoder_policy_sha256": decoder_policy_sha256,
        "evidence_carrier_sha256": carrier_sha256,
        "history_register_rows_sha256": register_rows_sha256,
        "load_biases_sha256": load_biases_sha256,
        "observations": observations,
        "observations_sha256": observations_sha256,
        "runtime_object_seal_sha256": runtime_object_seal_sha256,
        "snapshot": snapshot,
        "unavailable_occurrences": unavailable_occurrences,
    }


def bind_pre_root_return_words(
    path_binding: PreRootPathBinding,
    return_registry: PreRootReturnCaptureRegistry,
    capture: object,
    *,
    history_capture: object,
    history_register_capture: object,
    decoder_seal_evidence: object,
    decoder_seal_sha256: str,
    decoder_policy_sha256: str,
    evidence_carrier: object,
    evidence_carrier_sha256: str,
    transform_input_binding: PreRootTransformInputBinding | None = None,
    require_complete_registry_coverage: bool = True,
    deadline_monotonic: float | None = None,
) -> PreRootReturnWordBinding:
    """Bind every live RET slot to its exact path and history target."""
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before return word binding")
    if type(path_binding) is not PreRootPathBinding:
        raise ValueError("return word path binding has the wrong exact type")
    if type(return_registry) is not PreRootReturnCaptureRegistry:
        raise ValueError("return word registry has the wrong exact type")
    if not _is_digest(evidence_carrier_sha256):
        raise ValueError("return word binding requires an external carrier digest")
    if type(require_complete_registry_coverage) is not bool:
        raise ValueError("return word binding coverage selector must be exact bool")
    path_binding.canonical_payload()
    return_registry.canonical_payload()
    if (
        return_registry.path_binding_sha256 != path_binding.binding_sha256
        or return_registry.site_graph_sha256 != path_binding.site_graph_sha256
    ):
        raise PreRootPathError("return word registry cross-binding differs")
    stepped = any(route.instruction_step_required for route in return_registry.routes)
    if stepped:
        if type(transform_input_binding) is not PreRootTransformInputBinding:
            raise ValueError(
                "dynamic return words require one exact transform input binding"
            )
        transform_input_binding.canonical_payload()
        if (
            transform_input_binding.path_binding_sha256
            != path_binding.binding_sha256
            or transform_input_binding.site_graph_sha256
            != path_binding.site_graph_sha256
            or transform_input_binding.transform_registry_sha256
            != return_registry.transform_registry_sha256
            or transform_input_binding.evidence_carrier_sha256
            != evidence_carrier_sha256
            or transform_input_binding.registry_coverage_complete
            is not require_complete_registry_coverage
        ):
            raise PreRootPathError("return word transform cross-binding differs")
    elif transform_input_binding is not None:
        raise ValueError("fixed return words reject an unneeded transform binding")
    validated = validate_pre_root_return_word_capture(
        return_registry,
        capture,
        history_capture=history_capture,
        history_register_capture=history_register_capture,
        decoder_seal_evidence=decoder_seal_evidence,
        decoder_seal_sha256=decoder_seal_sha256,
        decoder_policy_sha256=decoder_policy_sha256,
        evidence_carrier=evidence_carrier,
        evidence_carrier_sha256=evidence_carrier_sha256,
        require_complete_registry_coverage=require_complete_registry_coverage,
        deadline_monotonic=deadline,
    )
    snapshot = validated["snapshot"]
    observations = validated["observations"]
    assert type(snapshot) is dict and type(observations) is list
    if transform_input_binding is not None:
        if (
            snapshot["history_normalized_sequence_sha256"]
            != transform_input_binding.history_normalized_sequence_sha256
            or snapshot["history_row_count"]
            != transform_input_binding.history_row_count
        ):
            raise PreRootPathError("return word history differs from transform binding")
        transform_occurrences = {
            row[0]: row[1:]
            for row in transform_input_binding.transform_route_occurrences
        }
    else:
        transform_occurrences = {}
    for observation in observations:
        assert type(observation) is dict
        route = return_registry.routes[observation["route_id"]]
        path = path_binding.paths[route.path_id]
        if path.path_sha256 != route.path_sha256:
            raise PreRootPathError("return word path digest differs")
        if route.transform_route_id is None:
            if observation["ordinal"] in transform_occurrences:
                raise PreRootPathError("fixed return word has transform evidence")
        else:
            occurrence = transform_occurrences.get(observation["ordinal"])
            if occurrence is None or occurrence[0] != route.transform_route_id:
                raise PreRootPathError(
                    "dynamic return word lacks occurrence-bound transform evidence"
                )
            terminal_rsp, terminal_ssp, terminal_ssp_available = occurrence[1:]
            if route.pre_ret_rsp_delta is None and (
                terminal_rsp is None
                or route.post_transform_rsp_delta is None
                or observation["pre_ret_rsp"]
                != _uint64_add_signed(
                    terminal_rsp,
                    route.post_transform_rsp_delta,
                    "post-transform pre-RET RSP",
                )
            ):
                raise PreRootPathError("dynamic pre-RET RSP differs")
            if (
                route.pre_ret_ssp_delta is None
                and route.shadow_capture_class == "available"
                and (
                    terminal_ssp_available is not True
                    or terminal_ssp is None
                    or route.post_transform_ssp_delta is None
                    or observation["pre_ret_ssp"]
                    != _uint64_add_signed(
                        terminal_ssp,
                        route.post_transform_ssp_delta,
                        "post-transform pre-RET SSP",
                    )
                )
            ):
                raise PreRootPathError("dynamic pre-RET SSP differs")
    expected_transform_digest = (
        transform_input_binding.binding_sha256
        if transform_input_binding is not None
        else None
    )
    observed_route_ids = {
        observation["route_id"] for observation in observations
    }
    observed_routes = tuple(
        route
        for route_id, route in enumerate(return_registry.routes)
        if route_id in observed_route_ids
    )
    return_path_ids = tuple(route.path_id for route in observed_routes)
    shadow_evaluated_path_ids = tuple(
        route.path_id
        for route in observed_routes
        if route.shadow_capture_class == "available"
    )
    shadow_unavailable_path_ids = tuple(
        route.path_id
        for route in observed_routes
        if route.shadow_capture_class == "unavailable"
    )
    binding = PreRootReturnWordBinding(
        _RETURN_WORD_BINDING_TOKEN,
        site_graph_sha256=path_binding.site_graph_sha256,
        path_binding_sha256=path_binding.binding_sha256,
        return_registry_sha256=return_registry.registry_sha256,
        transform_input_binding_sha256=expected_transform_digest,
        evidence_carrier_sha256=validated["evidence_carrier_sha256"],
        decoder_policy_sha256=validated["decoder_policy_sha256"],
        decoder_seal_sha256=validated["decoder_seal_sha256"],
        runtime_object_seal_sha256=validated["runtime_object_seal_sha256"],
        load_biases_sha256=validated["load_biases_sha256"],
        normalized_observations_sha256=validated["observations_sha256"],
        history_normalized_sequence_sha256=snapshot[
            "history_normalized_sequence_sha256"
        ],
        history_raw_transcript_sha256=snapshot[
            "history_raw_transcript_sha256"
        ],
        history_register_rows_sha256=validated[
            "history_register_rows_sha256"
        ],
        history_row_count=snapshot["history_row_count"],
        return_path_ids=return_path_ids,
        shadow_evaluated_path_ids=shadow_evaluated_path_ids,
        shadow_unavailable_path_ids=shadow_unavailable_path_ids,
        route_occurrence_count=len(observations),
        ordinary_return_word_count=len(observations),
        available_shadow_word_count=validated["available_occurrences"],
        unavailable_shadow_occurrence_count=validated[
            "unavailable_occurrences"
        ],
        registry_coverage_complete=require_complete_registry_coverage,
    )
    binding.canonical_payload()
    _check_deadline(deadline, "after return word binding")
    return binding


def _instruction_index(
    objects: list[list[object]],
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    deadline: float | None,
) -> tuple[
    dict[ObjectRelativeLocation, ExactDecodedInstruction],
    tuple[tuple[int, str], ...],
    dict[int, tuple[object, ...]],
]:
    if (
        type(decoded_objects) is not tuple
        or len(decoded_objects) != len(objects)
        or any(type(item) is not ImmutableObjectDecodeResult for item in decoded_objects)
        or decoded_objects != tuple(
            sorted(decoded_objects, key=lambda item: item.request.object_index)
        )
        or tuple(item.request.object_index for item in decoded_objects)
        != tuple(range(len(objects)))
    ):
        raise PreRootPathError("decoded object result set is not exact and canonical")
    instructions: dict[ObjectRelativeLocation, ExactDecodedInstruction] = {}
    result_digests: list[tuple[int, str]] = []
    segments: dict[int, tuple[object, ...]] = {}
    count = 0
    for result_index, result in enumerate(decoded_objects):
        _check_deadline(deadline, "during decoded object validation")
        request = result.request
        object_row = objects[result_index]
        if (
            type(object_row) is not list
            or len(object_row) != 3
            or object_row[0] != result_index
            or request.canonical_path != object_row[1]
            or request.elf_sha256 != object_row[2]
        ):
            raise PreRootPathError("decoded object identity differs from site graph")
        try:
            result_bytes = result.canonical_bytes(deadline)
        except (ToolRunnerError, TypeError, ValueError) as exc:
            raise PreRootPathError("decoded object provenance is stale") from exc
        result_digests.append((result_index, hashlib.sha256(result_bytes).hexdigest()))
        segments[result_index] = tuple(result.manifest.executable_segments)
        for decoded_span in result.manifest.decoded_spans:
            for instruction in decoded_span.instructions:
                count += 1
                if count > MAX_TOTAL_PATH_INSTRUCTIONS:
                    raise PreRootPathError("decoded instruction table exceeds hard capacity")
                location = ObjectRelativeLocation(result_index, instruction.address)
                if location in instructions:
                    raise PreRootPathError("decoded instruction location is duplicated")
                instructions[location] = instruction
    return instructions, tuple(result_digests), segments


def _site_file_offset(
    object_index: int,
    virtual_address: int,
    segments: dict[int, tuple[object, ...]],
) -> int:
    matches = [
        segment.file_offset + virtual_address - segment.virtual_address
        for segment in segments[object_index]
        if segment.virtual_address <= virtual_address < (
            segment.virtual_address + segment.file_size
        )
    ]
    if len(matches) != 1:
        raise PreRootPathError("pre-root site lacks one decoded file-backed RX mapping")
    return matches[0]


def _bind_site_windows(
    sites: list[list[object]],
    instructions: dict[ObjectRelativeLocation, ExactDecodedInstruction],
    segments: dict[int, tuple[object, ...]],
    deadline: float | None,
    held_object_bytes: tuple[bytes, ...] | None,
) -> tuple[ObjectRelativeLocation, ...]:
    locations: list[ObjectRelativeLocation] = []
    for site_index, row in enumerate(sites):
        if site_index % 256 == 0:
            _check_deadline(deadline, "during site-window binding")
        if type(row) is not list or len(row) != 6 or row[0] != site_index:
            raise PreRootPathError("pre-root site row is malformed")
        object_index, virtual_address, file_offset, window_hex, window_sha256 = row[1:]
        if type(object_index) is not int or type(virtual_address) is not int:
            raise PreRootPathError("pre-root site location is malformed")
        location = ObjectRelativeLocation(object_index, virtual_address)
        locations.append(location)
        resolved_file_offset = _site_file_offset(
            object_index,
            virtual_address,
            segments,
        )
        if resolved_file_offset != file_offset:
            raise PreRootPathError("pre-root site file offset differs from held ELF")
        try:
            expected = bytes.fromhex(window_hex)
        except (TypeError, ValueError) as exc:
            raise PreRootPathError("pre-root site window is malformed") from exc
        if hashlib.sha256(expected).hexdigest() != window_sha256:
            raise PreRootPathError("pre-root site window digest is stale")
        if held_object_bytes is not None:
            held = held_object_bytes[object_index]
            if (
                file_offset > len(held)
                or len(expected) > len(held) - file_offset
                or held[file_offset:file_offset + len(expected)] != expected
            ):
                raise PreRootPathError(
                    "pre-root site window differs from held object bytes"
                )
            continue
        raw = bytearray()
        cursor = location
        steps = 0
        while len(raw) < len(expected):
            instruction = instructions.get(cursor)
            if instruction is None:
                raise PreRootPathError("decoded spans do not cover a held site window")
            raw.extend(instruction.raw_bytes)
            cursor = ObjectRelativeLocation(
                cursor.object_index,
                cursor.virtual_address + len(instruction.raw_bytes),
            )
            steps += 1
            if steps > MAX_PATH_INSTRUCTIONS or len(raw) > MAX_PATH_BYTES + 15:
                raise PreRootPathError("held site window exceeds decoder walk capacity")
        if bytes(raw[:len(expected)]) != expected:
            raise PreRootPathError("held site window differs from decoded object bytes")
    return tuple(locations)


def _path_digest(rows: list[tuple[ObjectRelativeLocation, ExactDecodedInstruction]]) -> str:
    digest = hashlib.sha256(b"c-models-pre-root-next-taken-path-v1\0")
    for location, instruction in rows:
        digest.update(location.object_index.to_bytes(8, "big"))
        digest.update(location.virtual_address.to_bytes(8, "big"))
        digest.update(bytes.fromhex(instruction.byte_digest))
    return digest.hexdigest()


def _relation_reason(prefix: str, relation: tuple[object, ...]) -> str | None:
    kind = relation[0]
    if kind == "f":
        return None
    if kind == "r13":
        return f"{prefix}_register_restore"
    if kind == "r13&":
        return f"{prefix}_register_align_down"
    if kind == "a":
        return f"{prefix}_activation"
    return f"{prefix}_unresolved"


def _decode_path(
    *,
    source_site_id: int,
    target_site_id: int,
    stop_class: str,
    trap_code: int,
    r13_changed: bool,
    rsp_relation: tuple[object, ...],
    ssp_relation: tuple[object, ...],
    locations: tuple[ObjectRelativeLocation, ...],
    instructions: dict[ObjectRelativeLocation, ExactDecodedInstruction],
    rules: dict[ObjectRelativeLocation, IndirectSiteRule],
) -> PreRootDecodedPath:
    source = locations[source_site_id]
    target = locations[target_site_id]
    reasons = {
        reason
        for reason in (
            _relation_reason("rsp", rsp_relation),
            _relation_reason("ssp", ssp_relation),
            "r13_evolution" if r13_changed else None,
        )
        if reason is not None
    }
    if stop_class == "root":
        if (
            trap_code != 4
            or source != target
            or r13_changed
            or rsp_relation != ("f", 0)
            or ssp_relation != ("f", 0)
        ):
            raise PreRootPathError("root stop is not one stable hardware boundary")
        reasons.add("root_hardware_breakpoint")
        return PreRootDecodedPath(
            source_site_id,
            target_site_id,
            stop_class,
            trap_code,
            r13_changed,
            rsp_relation,
            ssp_relation,
            True,
            True,
            "root_breakpoint",
            0,
            0,
            0,
            0,
            tuple(sorted(reasons)),
            _path_digest([]),
        )
    if trap_code == 1:
        if (
            stop_class != "branch"
            or source != target
            or r13_changed
            or rsp_relation != ("f", 0)
            or ssp_relation not in {("f", 0), ("u",)}
        ):
            raise PreRootPathError(
                "bootstrap stop is not one stable software-breakpoint boundary"
            )
        reasons.add("bootstrap_software_breakpoint")
        return PreRootDecodedPath(
            source_site_id,
            target_site_id,
            stop_class,
            trap_code,
            r13_changed,
            rsp_relation,
            ssp_relation,
            True,
            True,
            "bootstrap_breakpoint",
            0,
            0,
            0,
            0,
            tuple(sorted(reasons)),
            _path_digest([]),
        )
    if stop_class in {"counted_cycle", "counted_loop"}:
        instruction = instructions.get(source)
        if instruction is None:
            raise PreRootPathError("counted transition source is not decoded")
        reasons.add("counted_register_evolution")
        return PreRootDecodedPath(
            source_site_id,
            target_site_id,
            stop_class,
            trap_code,
            r13_changed,
            rsp_relation,
            ssp_relation,
            False,
            False,
            "counted_aggregate",
            1,
            len(instruction.raw_bytes),
            None,
            None,
            tuple(sorted(reasons)),
            _path_digest([(source, instruction)]),
        )

    rows: list[tuple[ObjectRelativeLocation, ExactDecodedInstruction]] = []
    cursor = source
    rsp_delta = 0
    ssp_delta = 0
    rsp_delta_fixed = True
    ssp_delta_fixed = True
    byte_count = 0
    target_bound = False
    terminal = ""
    for _step in range(MAX_PATH_INSTRUCTIONS):
        instruction = instructions.get(cursor)
        if instruction is None:
            raise PreRootPathError("decoded path has an instruction gap")
        rows.append((cursor, instruction))
        byte_count += len(instruction.raw_bytes)
        if byte_count > MAX_PATH_BYTES:
            raise PreRootPathError("decoded path exceeds byte capacity")
        if instruction.rsp_transform is not None:
            rsp_delta_fixed = False
            reasons.add("rsp_transform_inputs_unobserved")
        elif rsp_delta_fixed:
            rsp_delta = _checked_delta(
                rsp_delta,
                instruction.stack_delta,
                "path RSP delta",
            )
        if instruction.ssp_transform is not None:
            ssp_delta_fixed = False
            reasons.add("ssp_transform_inputs_unobserved")
        kind = instruction.terminator
        if ssp_delta_fixed and kind in {"call_direct", "call_indirect"}:
            ssp_delta = _checked_delta(ssp_delta, -8, "path SSP delta")
        elif ssp_delta_fixed and kind == "ret":
            ssp_delta = _checked_delta(ssp_delta, 8, "path SSP delta")

        if kind == "none":
            cursor = ObjectRelativeLocation(cursor.object_index, instruction.end_rip)
            continue
        if kind == "conditional":
            direct = ObjectRelativeLocation(cursor.object_index, instruction.direct_target_rip)
            if stop_class == "syscall" or direct != target:
                cursor = ObjectRelativeLocation(cursor.object_index, instruction.fallthrough_rip)
                continue
            if stop_class != "branch":
                raise PreRootPathError("taken conditional has the wrong stop class")
            terminal = kind
            target_bound = True
            break
        if kind in {"call_direct", "jump_direct"}:
            direct = ObjectRelativeLocation(cursor.object_index, instruction.direct_target_rip)
            if stop_class != "branch" or direct != target:
                raise PreRootPathError("direct control target differs from observed stop")
            terminal = kind
            target_bound = True
            break
        if kind in {"call_indirect", "jump_indirect"}:
            if stop_class != "branch":
                raise PreRootPathError("indirect control has the wrong stop class")
            rule = rules.get(cursor)
            if rule is None:
                reasons.add("indirect_target_authority")
            else:
                if rule.terminator != kind or target not in rule.allowed_targets:
                    raise PreRootPathError("observed indirect target violates its exact rule")
                target_bound = True
            terminal = kind
            break
        if kind == "ret":
            if stop_class != "branch":
                raise PreRootPathError("RET has the wrong stop class")
            reasons.add("ret_ordinary_shadow_words")
            terminal = kind
            break
        if kind == "syscall":
            fallthrough = ObjectRelativeLocation(cursor.object_index, instruction.fallthrough_rip)
            if stop_class != "syscall" or fallthrough != target:
                raise PreRootPathError("SYSCALL fallthrough differs from observed stop")
            terminal = kind
            target_bound = True
            break
        raise PreRootPathError("unexpected trap or unsupported control in pre-root path")
    else:
        raise PreRootPathError("decoded path exceeds instruction capacity")

    if (
        rsp_delta_fixed
        and rsp_relation[0] == "f"
        and rsp_relation[1] != rsp_delta
    ):
        raise PreRootPathError("decoded fixed RSP delta differs from observation")
    if (
        ssp_delta_fixed
        and ssp_relation[0] == "f"
        and ssp_relation[1] != ssp_delta
    ):
        raise PreRootPathError("decoded fixed SSP delta differs from observation")
    return PreRootDecodedPath(
        source_site_id,
        target_site_id,
        stop_class,
        trap_code,
        r13_changed,
        rsp_relation,
        ssp_relation,
        True,
        target_bound,
        terminal,
        len(rows),
        byte_count,
        rsp_delta if rsp_delta_fixed else None,
        ssp_delta if ssp_delta_fixed else None,
        tuple(sorted(reasons)),
        _path_digest(rows),
    )


def bind_pre_root_next_taken_paths(
    site_graph: object,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...] = (),
    *,
    held_object_bytes: tuple[bytes, ...] | None = None,
    deadline_monotonic: float | None = None,
) -> PreRootPathBinding:
    """Bind every compact transition shape to a held next-taken path.

    Exact runner provenance, object identities, executable file offsets, and
    every held source window are checked before transition walking.  Repeated
    transition shapes share one decoded path row and a parallel path-id table.
    """
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before site graph snapshot")
    graph = _snapshot_site_graph(site_graph)
    objects = graph["objects"]
    sites = graph["sites"]
    transitions = graph["transitions"]
    if (
        not isinstance(objects, list)
        or not isinstance(sites, list)
        or not isinstance(transitions, list)
    ):
        raise PreRootPathError("validated pre-root graph tables are unavailable")
    if held_object_bytes is not None:
        if (
            type(held_object_bytes) is not tuple
            or len(held_object_bytes) != len(objects)
            or any(
                type(raw) is not bytes or len(raw) > MAX_HELD_OBJECT_BYTES
                for raw in held_object_bytes
            )
        ):
            raise PreRootPathError("held object bytes are not exact and bounded")
        for object_index, (row, raw) in enumerate(zip(objects, held_object_bytes)):
            if (
                type(row) is not list
                or len(row) != 3
                or row[0] != object_index
                or type(row[2]) is not str
                or hashlib.sha256(raw).hexdigest() != row[2]
            ):
                raise PreRootPathError("held object bytes differ from site graph")
    instructions, result_digests, segments = _instruction_index(
        objects, decoded_objects, deadline
    )
    locations = _bind_site_windows(
        sites,
        instructions,
        segments,
        deadline,
        held_object_bytes,
    )
    if (
        type(indirect_site_rules) is not tuple
        or any(type(item) is not IndirectSiteRule for item in indirect_site_rules)
        or indirect_site_rules != tuple(sorted(indirect_site_rules))
        or len({item.site for item in indirect_site_rules}) != len(indirect_site_rules)
    ):
        raise PreRootPathError("indirect site rules are noncanonical")
    rules = {item.site: item for item in indirect_site_rules}
    paths: list[PreRootDecodedPath] = []
    path_ids: list[int] = []
    path_by_key: dict[tuple[object, ...], int] = {}
    for transition_index, transition in enumerate(transitions):
        if transition_index % 256 == 0:
            _check_deadline(deadline, "during transition path binding")
        if type(transition) is not list or len(transition) != 8:
            raise PreRootPathError("validated transition row is malformed")
        source, target, _repeat, stop_class, trap_code, r13_changed, rsp, ssp = transition
        if type(rsp) is not list or type(ssp) is not list:
            raise PreRootPathError("transition relation encoding is malformed")
        key = (
            source,
            target,
            stop_class,
            trap_code,
            r13_changed,
            tuple(rsp),
            tuple(ssp),
        )
        path_id = path_by_key.get(key)
        if path_id is None:
            if len(paths) >= MAX_PATHS:
                raise PreRootPathError("deduplicated path table exceeds hard capacity")
            path_id = len(paths)
            path_by_key[key] = path_id
            paths.append(_decode_path(
                source_site_id=source,
                target_site_id=target,
                stop_class=stop_class,
                trap_code=trap_code,
                r13_changed=r13_changed,
                rsp_relation=tuple(rsp),
                ssp_relation=tuple(ssp),
                locations=locations,
                instructions=instructions,
                rules=rules,
            ))
        path_ids.append(path_id)
    binding = PreRootPathBinding(
        _TOKEN,
        site_graph_sha256=graph["site_graph_sha256"],
        decoded_object_result_sha256s=result_digests,
        indirect_site_rule_sha256s=tuple(item.digest() for item in indirect_site_rules),
        paths=tuple(paths),
        transition_path_ids=tuple(path_ids),
    )
    binding.canonical_payload()
    _check_deadline(deadline, "after path binding")
    return binding


def _bound_path_rows(
    path: PreRootDecodedPath,
    source: ObjectRelativeLocation,
    instructions: dict[ObjectRelativeLocation, ExactDecodedInstruction],
) -> tuple[tuple[ObjectRelativeLocation, ExactDecodedInstruction], ...]:
    """Reconstruct a validated path's exact sequential instruction rows."""
    path.__post_init__()
    if not path.structure_decoded or path.instruction_count == 0:
        return ()
    rows: list[tuple[ObjectRelativeLocation, ExactDecodedInstruction]] = []
    cursor = source
    for index in range(path.instruction_count):
        instruction = instructions.get(cursor)
        if instruction is None:
            raise PreRootPathError("transform registry path has an instruction gap")
        rows.append((cursor, instruction))
        if index + 1 == path.instruction_count:
            break
        if instruction.terminator not in {"none", "conditional"}:
            raise PreRootPathError(
                "transform registry path terminates before its bound instruction count"
            )
        if type(instruction.fallthrough_rip) is not int:
            raise PreRootPathError("transform registry path lost exact fallthrough")
        cursor = ObjectRelativeLocation(
            cursor.object_index,
            instruction.fallthrough_rip,
        )
    if _path_digest(rows) != path.path_sha256:
        raise PreRootPathError("transform registry path digest differs from binding")
    return tuple(rows)


def build_pre_root_return_capture_registry(
    site_graph: object,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...] = (),
    *,
    held_object_bytes: tuple[bytes, ...] | None = None,
    path_binding: PreRootPathBinding | None = None,
    transform_registry: PreRootTransformCaptureRegistry | None = None,
    deadline_monotonic: float | None = None,
) -> PreRootReturnCaptureRegistry:
    """Bind every decoded RET to an exact bounded return-slot capture plan."""
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before return registry binding")
    if path_binding is None:
        binding = bind_pre_root_next_taken_paths(
            site_graph,
            decoded_objects,
            indirect_site_rules,
            held_object_bytes=held_object_bytes,
            deadline_monotonic=deadline,
        )
    elif type(path_binding) is PreRootPathBinding:
        binding = path_binding
        binding.canonical_payload()
    else:
        raise TypeError("return registry path binding has the wrong exact type")
    if transform_registry is not None:
        if type(transform_registry) is not PreRootTransformCaptureRegistry:
            raise TypeError("return registry transform registry has the wrong exact type")
        transform_registry.canonical_payload()

    graph = _snapshot_site_graph(site_graph)
    if graph.get("site_graph_sha256") != binding.site_graph_sha256:
        raise PreRootPathError("return registry path binding graph differs")
    objects = graph["objects"]
    sites = graph["sites"]
    transitions = graph["transitions"]
    if (
        not isinstance(objects, list)
        or not isinstance(sites, list)
        or not isinstance(transitions, list)
    ):
        raise PreRootPathError("validated return registry graph is unavailable")
    instructions, result_digests, segments = _instruction_index(
        objects,
        decoded_objects,
        deadline,
    )
    if result_digests != binding.decoded_object_result_sha256s:
        raise PreRootPathError("return registry decoder results changed")
    locations = _bind_site_windows(
        sites,
        instructions,
        segments,
        deadline,
        held_object_bytes,
    )
    if transform_registry is not None and (
        transform_registry.site_graph_sha256 != binding.site_graph_sha256
        or transform_registry.path_binding_sha256 != binding.binding_sha256
        or transform_registry.decoded_object_result_sha256s != result_digests
    ):
        raise PreRootPathError("return registry transform cross-binding differs")

    representatives: list[list[object] | None] = [None] * len(binding.paths)
    for transition, path_id in zip(transitions, binding.transition_path_ids):
        if representatives[path_id] is None:
            if type(transition) is not list or len(transition) != 8:
                raise PreRootPathError("return registry transition is malformed")
            representatives[path_id] = transition
    if any(row is None for row in representatives):
        raise PreRootPathError("return registry lacks a path representative")

    transform_route_ids = (
        {
            (route.source_site_id, route.target_site_id, route.path_sha256): route_id
            for route_id, route in enumerate(transform_registry.routes)
        }
        if transform_registry is not None
        else {}
    )
    routes: list[PreRootReturnRoute] = []
    for path_id, (path, transition) in enumerate(
        zip(binding.paths, representatives)
    ):
        if path_id % 256 == 0:
            _check_deadline(deadline, "during return path enumeration")
        if path.terminator != "ret":
            continue
        if path.ssp_relation[0] not in {"f", "u"}:
            raise PreRootPathError(
                "return path shadow relation is not capture-safe"
            )
        if transition is None:  # pragma: no cover - guarded above
            raise PreRootPathError("return registry path representative vanished")
        source_site_id, target_site_id = transition[:2]
        if type(source_site_id) is not int or type(target_site_id) is not int:
            raise PreRootPathError("return registry site ids are malformed")
        source = locations[source_site_id]
        target = locations[target_site_id]
        rows = _bound_path_rows(path, source, instructions)
        if not rows or rows[-1][1].terminator != "ret":
            raise PreRootPathError("return path lacks one terminal RET")
        ret_location, ret_instruction = rows[-1]
        if ret_instruction.rsp_transform is not None or ret_instruction.ssp_transform is not None:
            raise PreRootPathError("return instruction has an unsupported dynamic effect")
        pre_ret_rsp_delta: int | None = 0
        pre_ret_ssp_delta: int | None = 0
        for _location, instruction in rows[:-1]:
            if instruction.rsp_transform is not None:
                pre_ret_rsp_delta = None
            elif pre_ret_rsp_delta is not None:
                pre_ret_rsp_delta = _checked_delta(
                    pre_ret_rsp_delta,
                    instruction.stack_delta,
                    "pre-RET RSP delta",
                )
            if instruction.ssp_transform is not None:
                pre_ret_ssp_delta = None
            elif pre_ret_ssp_delta is not None:
                if instruction.terminator in {"call_direct", "call_indirect"}:
                    pre_ret_ssp_delta = _checked_delta(
                        pre_ret_ssp_delta,
                        -8,
                        "pre-RET SSP delta",
                    )
                elif instruction.terminator == "ret":
                    pre_ret_ssp_delta = _checked_delta(
                        pre_ret_ssp_delta,
                        8,
                        "pre-RET SSP delta",
                    )
        step_required = pre_ret_rsp_delta is None or pre_ret_ssp_delta is None
        post_transform_rsp_delta: int | None = None
        post_transform_ssp_delta: int | None = None
        if pre_ret_rsp_delta is None:
            last_rsp_transform = max(
                index
                for index, (_location, instruction) in enumerate(rows[:-1])
                if instruction.rsp_transform is not None
            )
            post_transform_rsp_delta = 0
            for _location, instruction in rows[last_rsp_transform + 1 : -1]:
                if instruction.rsp_transform is not None:
                    raise PreRootPathError(
                        "return RSP suffix contains a later transform"
                    )
                post_transform_rsp_delta = _checked_delta(
                    post_transform_rsp_delta,
                    instruction.stack_delta,
                    "post-transform RSP delta",
                )
        if pre_ret_ssp_delta is None:
            last_ssp_transform = max(
                index
                for index, (_location, instruction) in enumerate(rows[:-1])
                if instruction.ssp_transform is not None
            )
            post_transform_ssp_delta = 0
            for _location, instruction in rows[last_ssp_transform + 1 : -1]:
                if instruction.ssp_transform is not None:
                    raise PreRootPathError(
                        "return SSP suffix contains a later transform"
                    )
                if instruction.terminator in {"call_direct", "call_indirect"}:
                    delta = -8
                elif instruction.terminator == "ret":
                    delta = 8
                else:
                    delta = 0
                post_transform_ssp_delta = _checked_delta(
                    post_transform_ssp_delta,
                    delta,
                    "post-transform SSP delta",
                )
        route_key = (source_site_id, target_site_id, path.path_sha256)
        transform_route_id = transform_route_ids.get(route_key)
        if step_required != (transform_route_id is not None):
            raise PreRootPathError(
                "dynamic return path lacks one exact transform registry route"
            )
        source_row = sites[source_site_id]
        target_row = sites[target_site_id]
        if (
            type(source_row) is not list
            or len(source_row) != 6
            or type(source_row[3]) is not int
            or type(target_row) is not list
            or len(target_row) != 6
            or type(target_row[3]) is not int
        ):
            raise PreRootPathError("return route site file offsets are malformed")
        routes.append(PreRootReturnRoute(
            path_id,
            source_site_id,
            target_site_id,
            source,
            source_row[3],
            target,
            target_row[3],
            ret_location,
            _site_file_offset(
                ret_location.object_index,
                ret_location.virtual_address,
                segments,
            ),
            ret_instruction.raw_bytes,
            ret_instruction.stack_delta,
            8,
            pre_ret_rsp_delta,
            pre_ret_ssp_delta,
            post_transform_rsp_delta,
            post_transform_ssp_delta,
            path.rsp_relation,
            path.ssp_relation,
            path.r13_changed,
            "unavailable" if path.ssp_relation[0] == "u" else "available",
            step_required,
            transform_route_id,
            path.instruction_count,
            path.byte_count,
            path.path_sha256,
        ))
    if not routes:
        raise PreRootPathError("pre-root history contains no RET routes")
    routes.sort()
    fixed_plan_by_source: dict[
        int,
        tuple[ObjectRelativeLocation, int, bytes, int, int],
    ] = {}
    for route in routes:
        if route.instruction_step_required:
            continue
        plan = (
            route.ret_location,
            route.ret_file_offset,
            route.ret_raw_bytes,
            route.pre_ret_rsp_delta,
            route.pre_ret_ssp_delta,
        )
        previous = fixed_plan_by_source.setdefault(route.source_site_id, plan)
        if previous != plan:
            raise PreRootPathError(
                "fixed return routes sharing a source require different capture plans"
            )
    registry = PreRootReturnCaptureRegistry(
        _RETURN_REGISTRY_TOKEN,
        site_graph_sha256=binding.site_graph_sha256,
        path_binding_sha256=binding.binding_sha256,
        transform_registry_sha256=(
            transform_registry.registry_sha256
            if any(route.instruction_step_required for route in routes)
            else None
        ),
        object_identities=tuple(
            (index, row[1], row[2])
            for index, row in enumerate(objects)
            if type(row) is list
            and len(row) == 3
            and row[0] == index
            and type(row[1]) is str
            and type(row[2]) is str
        ),
        decoded_object_result_sha256s=result_digests,
        routes=tuple(routes),
    )
    registry.canonical_payload()
    _check_deadline(deadline, "after return registry binding")
    return registry


def build_pre_root_transform_capture_registry(
    site_graph: object,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...] = (),
    *,
    held_object_bytes: tuple[bytes, ...] | None = None,
    path_binding: PreRootPathBinding | None = None,
    deadline_monotonic: float | None = None,
) -> PreRootTransformCaptureRegistry:
    """Plan selective instruction-local capture for every typed transform.

    A block-entry register snapshot is insufficient when an earlier instruction
    rewrites a transform source.  This registry therefore enumerates the exact
    effect instructions and their observed source-to-target routes so a future
    parent can single-step only effect-bearing blocks and capture inputs at the
    instruction boundary.  It observes no process and grants no authority.
    """
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before transform registry binding")
    if path_binding is None:
        binding = bind_pre_root_next_taken_paths(
            site_graph,
            decoded_objects,
            indirect_site_rules,
            held_object_bytes=held_object_bytes,
            deadline_monotonic=deadline,
        )
    elif type(path_binding) is PreRootPathBinding:
        binding = path_binding
        binding.canonical_payload()
    else:
        raise TypeError("transform registry path binding has the wrong exact type")
    graph = _snapshot_site_graph(site_graph)
    if graph.get("site_graph_sha256") != binding.site_graph_sha256:
        raise PreRootPathError("transform registry path binding graph differs")
    objects = graph["objects"]
    sites = graph["sites"]
    transitions = graph["transitions"]
    if (
        not isinstance(objects, list)
        or not isinstance(sites, list)
        or not isinstance(transitions, list)
    ):
        raise PreRootPathError("validated transform registry graph is unavailable")
    instructions, result_digests, segments = _instruction_index(
        objects,
        decoded_objects,
        deadline,
    )
    if result_digests != binding.decoded_object_result_sha256s:
        raise PreRootPathError("transform registry decoder results changed")
    locations = _bind_site_windows(
        sites,
        instructions,
        segments,
        deadline,
        held_object_bytes,
    )
    representatives: list[list[object] | None] = [None] * len(binding.paths)
    for transition_index, (transition, path_id) in enumerate(
        zip(transitions, binding.transition_path_ids)
    ):
        if transition_index % 256 == 0:
            _check_deadline(deadline, "during transform route selection")
        if representatives[path_id] is None:
            if type(transition) is not list or len(transition) != 8:
                raise PreRootPathError("transform registry transition is malformed")
            representatives[path_id] = transition
    if any(row is None for row in representatives):
        raise PreRootPathError("transform registry lacks a path representative")

    effect_by_location: dict[ObjectRelativeLocation, PreRootTransformEffect] = {}
    pending_routes: dict[
        tuple[
            int,
            int,
            ObjectRelativeLocation,
            int,
            ObjectRelativeLocation,
            int,
            str,
            int,
            int,
            int,
            tuple[ObjectRelativeLocation, ...],
            tuple[int, ...],
            tuple[int | None, ...],
            tuple[int | None, ...],
            str,
            tuple[ObjectRelativeLocation, ...],
        ],
        tuple[
            int,
            int,
            ObjectRelativeLocation,
            int,
            ObjectRelativeLocation,
            int,
            str,
            int,
            int,
            int,
            tuple[ObjectRelativeLocation, ...],
            tuple[int, ...],
            tuple[int | None, ...],
            tuple[int | None, ...],
            str,
            tuple[ObjectRelativeLocation, ...],
        ],
    ] = {}
    for path_id, (path, transition) in enumerate(
        zip(binding.paths, representatives)
    ):
        if path_id % 256 == 0:
            _check_deadline(deadline, "during transform path enumeration")
        if transition is None:  # pragma: no cover - guarded above
            raise PreRootPathError("transform registry path representative vanished")
        source_site_id, target_site_id = transition[:2]
        if type(source_site_id) is not int or type(target_site_id) is not int:
            raise PreRootPathError("transform registry site ids are malformed")
        source = locations[source_site_id]
        target = locations[target_site_id]
        rows = _bound_path_rows(path, source, instructions)
        effect_locations = tuple(
            location
            for location, instruction in rows
            if instruction.rsp_transform is not None
            or instruction.ssp_transform is not None
        )
        if not effect_locations:
            continue
        if path.stop_class != "branch" or path.trap_code != 2:
            raise PreRootPathError(
                "instruction-local transform capture requires an ordinary branch stop"
            )
        for location in effect_locations:
            instruction = instructions[location]
            effect = PreRootTransformEffect(
                location,
                _site_file_offset(
                    location.object_index,
                    location.virtual_address,
                    segments,
                ),
                instruction.raw_bytes,
                instruction.mnemonic,
                instruction.operands,
                instruction.rsp_transform,
                instruction.ssp_transform,
            )
            prior = effect_by_location.setdefault(location, effect)
            if prior != effect:
                raise PreRootPathError("transform effect changes between exact routes")
        source_row = sites[source_site_id]
        target_row = sites[target_site_id]
        if (
            type(source_row) is not list
            or len(source_row) != 6
            or type(source_row[3]) is not int
            or type(target_row) is not list
            or len(target_row) != 6
            or type(target_row[3]) is not int
        ):
            raise PreRootPathError("transform route site file offsets are malformed")
        pending_route = (
            source_site_id,
            target_site_id,
            source,
            source_row[3],
            target,
            target_row[3],
            path.stop_class,
            path.trap_code,
            path.instruction_count,
            path.byte_count,
            tuple(location for location, _instruction in rows),
            tuple(
                _site_file_offset(
                    location.object_index,
                    location.virtual_address,
                    segments,
                )
                for location, _instruction in rows
            ),
            tuple(
                None
                if instruction.rsp_transform is not None
                else instruction.stack_delta
                for _location, instruction in rows
            ),
            tuple(
                None
                if instruction.ssp_transform is not None
                else (
                    -8
                    if instruction.terminator in {"call_direct", "call_indirect"}
                    else 8 if instruction.terminator == "ret" else 0
                )
                for _location, instruction in rows
            ),
            path.path_sha256,
            effect_locations,
        )
        pending_routes.setdefault(pending_route, pending_route)

    effects = tuple(sorted(effect_by_location.values()))
    if not effects or not pending_routes:
        raise PreRootPathError("pre-root history contains no typed transform routes")
    effect_ids = {effect.location: index for index, effect in enumerate(effects)}
    routes = tuple(sorted(
        PreRootTransformRoute(
            source_site_id,
            target_site_id,
            source,
            source_file_offset,
            target,
            target_file_offset,
            stop_class,
            trap_code,
            instruction_count,
            byte_count,
            instruction_locations,
            instruction_file_offsets,
            instruction_rsp_deltas,
            instruction_ssp_deltas,
            path_sha256,
            tuple(effect_ids[location] for location in effect_locations),
        )
        for (
            source_site_id,
            target_site_id,
            source,
            source_file_offset,
            target,
            target_file_offset,
            stop_class,
            trap_code,
            instruction_count,
            byte_count,
            instruction_locations,
            instruction_file_offsets,
            instruction_rsp_deltas,
            instruction_ssp_deltas,
            path_sha256,
            effect_locations,
        ) in pending_routes.values()
    ))
    registry = PreRootTransformCaptureRegistry(
        _TRANSFORM_REGISTRY_TOKEN,
        site_graph_sha256=binding.site_graph_sha256,
        path_binding_sha256=binding.binding_sha256,
        object_identities=tuple(
            (index, row[1], row[2])
            for index, row in enumerate(objects)
            if type(row) is list
            and len(row) == 3
            and row[0] == index
            and type(row[1]) is str
            and type(row[2]) is str
        ),
        decoded_object_result_sha256s=result_digests,
        effects=effects,
        routes=routes,
    )
    registry.canonical_payload()
    _check_deadline(deadline, "after transform registry binding")
    return registry

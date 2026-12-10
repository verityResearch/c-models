"""Stopped-root IFUNC/IRELATIVE target candidates with no resolver authority.

G6H joins the exact G6F/G6E/I3A held lineage to one I3G stopped-root
relocation state and the G6G decoder-root environment seal.  It records only
that a slot held one exact indexed code target at that snapshot.  It does not
claim that executing the held resolver caused the value or that the slot is
immutable after the stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import re
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_eager_plt_candidates import (
    EagerPltCandidateInventory,
    PINNED_INVENTORY_SHA256 as G6F_INVENTORY_SHA256,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_live_parent import (
    LiveParentPlan,
    RuntimeEnvironmentSeal,
    _reattest_runtime_environment_seal,
)
from .forward_edge_runtime_object_bijection import RuntimeObjectSeal
from .forward_edge_runtime_relocations import (
    RuntimeRelocationState,
    RuntimeRelocationWord,
    _StaticInputs,
)
from .forward_edge_startup_relocations import (
    ResolvedIfuncDefinition,
    resolve_ifunc_definitions,
)


SCHEMA_VERSION = 1
BACKEND = "root-observed-resolver-target-candidates-x86_64-v1"
EXPECTED_IFUNC_SITE_COUNT = 5
EXPECTED_IRELATIVE_RELOCATION_COUNT = 68
EXPECTED_IRELATIVE_SITE_COUNT = 66
EXPECTED_CANDIDATE_COUNT = 71
EXPECTED_DISPOSITION_COUNT = 73
EXPECTED_RUNTIME_ZERO_COUNT = 2
EXPECTED_RUNTIME_RELOCATION_COUNT = 1_389
EXPECTED_RUNTIME_CONTROL_TARGET_POLICY_SHA256 = (
    "20a6b700b129c5b0be4bb7bb0e2fa3e91f25c8133e8423abe4639084944e1ac6"
)
MAX_CANDIDATES = 4_096
MAX_CANONICAL_BYTES = 8 * 1024 * 1024
_R_X86_64_JUMP_SLOT = 7
_R_X86_64_IRELATIVE = 37
_STT_GNU_IFUNC = 10
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[
        weakref.ReferenceType[object],
        object,
        tuple[object, ...],
        bytes,
        bytes,
    ],
] = {}


class RuntimeResolverCandidateError(RuntimeError):
    """The held/runtime resolver candidate join failed closed."""


def _fail(message: str) -> NoReturn:
    raise RuntimeResolverCandidateError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("deadline_monotonic must be finite")
    result = float(value)
    if time.monotonic() >= result:
        _fail("runtime resolver candidate deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("runtime resolver candidate deadline expired")


def _canonical_bytes(value: object, deadline: float | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    result = bytearray()
    try:
        for ordinal, chunk in enumerate(encoder.iterencode(value)):
            if ordinal % 256 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("runtime resolver candidates exceed hard byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise RuntimeResolverCandidateError(
            "runtime resolver candidates are not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _retain_mint(
    owner: object,
    sources: tuple[object, ...],
    state: bytes,
    wire: bytes,
) -> object:
    witness = object()
    key = id(owner)

    def remove(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            current = _MINTS.get(key)
            if current is not None and current[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, remove)
    with _MINT_LOCK:
        previous = _MINTS.get(key)
        if previous is not None and previous[0]() is not None:
            _fail("runtime resolver candidate mint identity collided")
        _MINTS[key] = (reference, witness, sources, state, wire)
    return witness


def _mint_is_current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
    wire: bytes,
) -> bool:
    with _MINT_LOCK:
        current = _MINTS.get(id(owner))
    return (
        current is not None
        and current[0]() is owner
        and current[1] is witness
        and len(current[2]) == len(sources)
        and all(left is right for left, right in zip(current[2], sources, strict=True))
        and type(current[3]) is bytes
        and type(state) is bytes
        and hmac.compare_digest(current[3], state)
        and type(current[4]) is bytes
        and type(wire) is bytes
        and hmac.compare_digest(current[4], wire)
    )


@dataclass(frozen=True, order=True, slots=True)
class RuntimeResolverCandidate:
    """One held resolver and one root-observed exact-start target."""

    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    relocation_sha256: str
    family: str
    resolver: ObjectRelativeLocation
    resolver_record_sha256: str
    target: ObjectRelativeLocation
    runtime_value: int
    runtime_value_sha256: str
    target_file_offset: int
    target_window_size: int
    target_window_sha256: str
    ifunc_definition: ResolvedIfuncDefinition | None

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or type(self.terminator) is not str
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address <= _UINT64_MAX
            or type(self.relocation_sha256) is not str
            or _SHA256_RE.fullmatch(self.relocation_sha256) is None
            or type(self.family) is not str
            or self.family not in {"ifunc_definition", "irelative_addend"}
            or type(self.resolver) is not ObjectRelativeLocation
            or type(self.resolver_record_sha256) is not str
            or _SHA256_RE.fullmatch(self.resolver_record_sha256) is None
            or type(self.target) is not ObjectRelativeLocation
            or type(self.runtime_value) is not int
            or not 0 < self.runtime_value <= _UINT64_MAX
            or type(self.runtime_value_sha256) is not str
            or _SHA256_RE.fullmatch(self.runtime_value_sha256) is None
            or type(self.target_file_offset) is not int
            or self.target_file_offset < 0
            or type(self.target_window_size) is not int
            or self.target_window_size <= 0
            or type(self.target_window_sha256) is not str
            or _SHA256_RE.fullmatch(self.target_window_sha256) is None
            or (self.family == "ifunc_definition")
            != (type(self.ifunc_definition) is ResolvedIfuncDefinition)
            or (
                self.ifunc_definition is not None
                and (
                    self.resolver.object_index
                    != self.ifunc_definition.definition_object_index
                    or self.resolver.virtual_address
                    != self.ifunc_definition.definition_virtual_address
                    or self.resolver_record_sha256
                    != self.ifunc_definition.definition_record_sha256
                )
            )
        ):
            raise ValueError("runtime resolver candidate is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.site.canonical_payload(),
            self.terminator,
            self.slot_virtual_address,
            self.relocation_sha256,
            self.family,
            self.resolver.canonical_payload(),
            self.resolver_record_sha256,
            self.target.canonical_payload(),
            self.runtime_value,
            self.runtime_value_sha256,
            self.target_file_offset,
            self.target_window_size,
            self.target_window_sha256,
            (
                None
                if self.ifunc_definition is None
                else self.ifunc_definition.canonical_payload()
            ),
        ]


@dataclass(frozen=True, order=True, slots=True)
class RuntimeResolverDisposition:
    """One complete requested-family row, including explicit exclusions."""

    family: str
    object_index: int
    destination: int
    relocation_sha256: str
    resolver: ObjectRelativeLocation
    site: ObjectRelativeLocation | None
    terminator: str | None
    outcome: str
    target: ObjectRelativeLocation | None

    def __post_init__(self) -> None:
        if (
            type(self.family) is not str
            or self.family not in {"ifunc_definition", "irelative_addend"}
            or type(self.object_index) is not int
            or self.object_index < 0
            or type(self.destination) is not int
            or not 0 <= self.destination <= _UINT64_MAX
            or type(self.relocation_sha256) is not str
            or _SHA256_RE.fullmatch(self.relocation_sha256) is None
            or type(self.resolver) is not ObjectRelativeLocation
            or (
                self.site is not None
                and type(self.site) is not ObjectRelativeLocation
            )
            or (self.site is None) != (self.terminator is None)
            or (
                self.terminator is not None
                and (
                    type(self.terminator) is not str
                    or self.terminator not in {"call_indirect", "jump_indirect"}
                )
            )
            or type(self.outcome) is not str
            or self.outcome not in {
                "root_observed_target_candidate",
                "runtime_zero",
                "source_site_absent",
            }
            or (
                self.target is not None
                and type(self.target) is not ObjectRelativeLocation
            )
            or (
                self.outcome == "root_observed_target_candidate"
                and (self.site is None or self.target is None)
            )
            or (
                self.outcome == "runtime_zero" and self.target is not None
            )
            or (
                self.outcome == "source_site_absent"
                and (self.site is not None or self.target is None)
            )
        ):
            raise ValueError("runtime resolver disposition is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.family,
            self.object_index,
            self.destination,
            self.relocation_sha256,
            self.resolver.canonical_payload(),
            None if self.site is None else self.site.canonical_payload(),
            self.terminator,
            self.outcome,
            None if self.target is None else self.target.canonical_payload(),
        ]


def _runtime_target(
    source: EagerPltCandidateInventory,
    runtime: RuntimeRelocationState,
    held_row: object,
    observed: RuntimeRelocationWord,
) -> ObjectRelativeLocation:
    inputs = runtime._inputs
    if (
        observed.object_index != held_row.object_index
        or observed.destination != held_row.destination
        or observed.width != held_row.width
        or observed.relocation_sha256 != held_row.relocation_sha256
        or observed.control_class != held_row.control_class
        or observed.control_target_required is not True
        or type(observed.target_object_index) is not int
        or type(observed.target_virtual_address) is not int
        or type(observed.target_file_offset) is not int
        or type(observed.target_window_size) is not int
        or type(observed.target_window_sha256) is not str
    ):
        _fail("runtime resolver target differs from its exact relocation")
    biases = dict(inputs.load_biases)
    source_bias = biases.get(observed.object_index)
    target_bias = biases.get(observed.target_object_index)
    if (
        type(source_bias) is not int
        or type(target_bias) is not int
        or source_bias > _UINT64_MAX - held_row.destination
        or observed.runtime_address != source_bias + held_row.destination
        or target_bias > _UINT64_MAX - observed.target_virtual_address
        or observed.runtime_value
        != target_bias + observed.target_virtual_address
    ):
        _fail("runtime resolver address arithmetic differs from load biases")
    target = ObjectRelativeLocation(
        observed.target_object_index,
        observed.target_virtual_address,
    )
    index = source._source._index.object_indexes[target.object_index]
    decoded = index.row_at(target.virtual_address)
    if decoded is None or decoded.virtual_address != target.virtual_address:
        _fail("runtime resolver target is not an exact G6C instruction start")
    start = observed.target_file_offset
    end = start + observed.target_window_size
    raw = inputs.held_bytes[target.object_index][start:end]
    if (
        len(raw) != observed.target_window_size
        or decoded.file_offset != observed.target_file_offset
        or _sha(raw) != observed.target_window_sha256
    ):
        _fail("runtime resolver target bytes differ from I3G evidence")
    return target


def _collect(
    source: EagerPltCandidateInventory,
    runtime: RuntimeRelocationState,
    definitions: tuple[ResolvedIfuncDefinition, ...],
    deadline: float | None,
) -> tuple[
    tuple[RuntimeResolverDisposition, ...],
    tuple[RuntimeResolverCandidate, ...],
]:
    relocations = source._source._relocations.relocations
    held_by_key = {
        (row.object_index, row.destination, row.relocation_sha256): row
        for row in relocations
    }
    runtime_by_key = {
        (row.object_index, row.destination, row.relocation_sha256): row
        for row in runtime.relocations
    }
    if len(held_by_key) != len(relocations) or len(runtime_by_key) != len(runtime.relocations):
        _fail("runtime resolver relocation keys are duplicated")
    definition_by_reference = {
        (row.requester_object_index, row.reference_symbol_index): row
        for row in definitions
    }
    if len(definition_by_reference) != len(definitions):
        _fail("IFUNC definition references are duplicated")

    dispositions: list[RuntimeResolverDisposition] = []
    candidates: list[RuntimeResolverCandidate] = []
    ifunc_dispositions = tuple(
        row for row in source.dispositions if row.outcome == "ifunc_definition"
    )
    if len(ifunc_dispositions) != EXPECTED_IFUNC_SITE_COUNT:
        _fail("G6F IFUNC site census differs from the pinned profile")
    for ordinal, item in enumerate(ifunc_dispositions):
        if ordinal % 64 == 0:
            _check(deadline)
        key_rows = tuple(
            row
            for key, row in held_by_key.items()
            if key[0] == item.site.object_index
            and key[1] == item.slot_virtual_address
            and key[2] == item.relocation_sha256
        )
        if len(key_rows) != 1:
            _fail("G6F IFUNC site lacks one exact held relocation")
        held = key_rows[0]
        if (
            held.kind != _R_X86_64_JUMP_SLOT
            or held.width != 8
            or held.encoding != "rela"
            or held.source_table != "jmprel"
            or held.addend != 0
            or held.symbol_index != item.reference_symbol_index
            or held.symbol_kind != 2
            or held.symbol_bind != 1
            or held.object_bind_now is not False
            or held.control_class != "jump_slot"
        ):
            _fail("G6F IFUNC relocation geometry is unsupported")
        definition = definition_by_reference.get(
            (held.object_index, held.symbol_index)
        )
        if definition is None:
            _fail("G6F IFUNC site lacks one held resolver definition")
        if (
            definition.requester_object_index != held.object_index
            or definition.reference_symbol_index != held.symbol_index
            or definition.name != held.symbol_name
            or definition.reference_symbol_kind != held.symbol_kind
            or definition.definition_symbol_kind != _STT_GNU_IFUNC
        ):
            _fail("held IFUNC definition differs from its G6F reference")
        resolver = ObjectRelativeLocation(
            definition.definition_object_index,
            definition.definition_virtual_address,
        )
        decoded = source._source._index.object_indexes[
            resolver.object_index
        ].row_at(resolver.virtual_address)
        if decoded is None:
            _fail("held IFUNC resolver is not an exact G6C instruction start")
        observed = runtime_by_key.get(
            (held.object_index, held.destination, held.relocation_sha256)
        )
        if observed is None:
            _fail("G6F IFUNC site lacks one I3G observation")
        target = _runtime_target(source, runtime, held, observed)
        candidates.append(RuntimeResolverCandidate(
            item.site,
            item.terminator,
            item.slot_virtual_address,
            item.relocation_sha256,
            "ifunc_definition",
            resolver,
            definition.definition_record_sha256,
            target,
            observed.runtime_value,
            observed.value_sha256,
            observed.target_file_offset,
            observed.target_window_size,
            observed.target_window_sha256,
            definition,
        ))
        dispositions.append(RuntimeResolverDisposition(
            "ifunc_definition",
            held.object_index,
            held.destination,
            held.relocation_sha256,
            resolver,
            item.site,
            item.terminator,
            "root_observed_target_candidate",
            target,
        ))

    irelative_rows = tuple(
        held for held in relocations if held.control_class == "irelative"
    )
    if len(irelative_rows) != EXPECTED_IRELATIVE_RELOCATION_COUNT:
        _fail("I3A IRELATIVE census differs from the pinned profile")
    irelative_shas = {held.relocation_sha256 for held in irelative_rows}
    g6e_by_sha = {}
    for item in source._source.dispositions:
        if item.relocation_sha256 not in irelative_shas:
            continue
        if item.relocation_sha256 in g6e_by_sha:
            _fail("one IRELATIVE relocation is referenced by multiple sites")
        g6e_by_sha[item.relocation_sha256] = item
    joined_site_count = 0
    for ordinal, held in enumerate(irelative_rows):
        if ordinal % 64 == 0:
            _check(deadline)
        item = g6e_by_sha.get(held.relocation_sha256)
        if item is not None:
            joined_site_count += 1
        if (
            held.kind != _R_X86_64_IRELATIVE
            or held.width != 8
            or held.encoding != "rela"
            or held.source_table not in {"rela", "jmprel"}
            or held.symbol_index != 0
            or held.addend <= 0
            or not held.disposition.startswith("object_eager_resolver_")
            or (
                item is not None
                and (
                    item.outcome != "relocation_addend_unsupported"
                    or item.site.object_index != held.object_index
                    or item.slot_virtual_address != held.destination
                )
            )
        ):
            _fail("G6E IRELATIVE resolver geometry is unsupported")
        resolver = ObjectRelativeLocation(held.object_index, held.addend)
        decoded = source._source._index.object_indexes[
            resolver.object_index
        ].row_at(resolver.virtual_address)
        if decoded is None:
            _fail("held IRELATIVE resolver is not an exact G6C instruction start")
        observed = runtime_by_key.get(
            (held.object_index, held.destination, held.relocation_sha256)
        )
        if observed is None:
            _fail("G6E IRELATIVE site lacks one I3G observation")
        target = None
        outcome = "runtime_zero"
        if observed.runtime_value == 0:
            if observed.control_target_required is not False or any(
                value is not None
                for value in (
                    observed.target_object_index,
                    observed.target_virtual_address,
                    observed.target_file_offset,
                    observed.target_window_size,
                    observed.target_window_sha256,
                )
            ):
                _fail("zero IRELATIVE observation invented a target")
        else:
            target = _runtime_target(source, runtime, held, observed)
            if item is None:
                outcome = "source_site_absent"
            else:
                outcome = "root_observed_target_candidate"
                candidates.append(RuntimeResolverCandidate(
                    item.site,
                    item.terminator,
                    held.destination,
                    held.relocation_sha256,
                    "irelative_addend",
                    resolver,
                    held.relocation_sha256,
                    target,
                    observed.runtime_value,
                    observed.value_sha256,
                    observed.target_file_offset,
                    observed.target_window_size,
                    observed.target_window_sha256,
                    None,
                ))
        dispositions.append(RuntimeResolverDisposition(
            "irelative_addend",
            held.object_index,
            held.destination,
            held.relocation_sha256,
            resolver,
            None if item is None else item.site,
            None if item is None else item.terminator,
            outcome,
            target,
        ))
    canonical_dispositions = tuple(sorted(dispositions))
    canonical_candidates = tuple(sorted(candidates))
    if (
        joined_site_count != EXPECTED_IRELATIVE_SITE_COUNT
        or len(canonical_dispositions) != EXPECTED_DISPOSITION_COUNT
        or sum(row.outcome == "runtime_zero" for row in canonical_dispositions)
        != EXPECTED_RUNTIME_ZERO_COUNT
        or len(canonical_candidates) != EXPECTED_CANDIDATE_COUNT
        or len(canonical_candidates) > MAX_CANDIDATES
        or len({row.site for row in canonical_candidates})
        != len(canonical_candidates)
    ):
        _fail("runtime resolver candidate inventory is incomplete or duplicated")
    return canonical_dispositions, canonical_candidates


def _validate_inputs(
    source: EagerPltCandidateInventory,
    runtime: RuntimeRelocationState,
    plan: LiveParentPlan,
    root_seal: RuntimeObjectSeal,
    environment_seal: RuntimeEnvironmentSeal,
    deadline: float | None,
) -> tuple[ResolvedIfuncDefinition, ...]:
    if type(source) is not EagerPltCandidateInventory:
        raise TypeError("source must be one exact G6F inventory")
    if type(runtime) is not RuntimeRelocationState:
        raise TypeError("runtime must be one exact I3G state")
    if type(plan) is not LiveParentPlan:
        raise TypeError("plan must be one exact live-parent plan")
    if type(root_seal) is not RuntimeObjectSeal:
        raise TypeError("root_seal must be one exact runtime-object seal")
    if type(environment_seal) is not RuntimeEnvironmentSeal:
        raise TypeError("environment_seal must be one exact runtime environment seal")
    _check(deadline)
    source_digest = source.digest(deadline)
    _check(deadline)
    runtime.canonical_bytes()
    _check(deadline)
    plan.attest_integrity()
    _check(deadline)
    root_seal.canonical_bytes()
    _check(deadline)
    _reattest_runtime_environment_seal(source._eager_policy, environment_seal)
    _check(deadline)
    inputs = runtime._inputs
    if (
        source_digest != G6F_INVENTORY_SHA256
        or type(inputs) is not _StaticInputs
        or source._source._relocations is not inputs.disposition
        or source._source._index._startup is not inputs.disposition._source
        or inputs.runtime_seal is not root_seal
        or plan.live_object_policy is not source._eager_policy
        or environment_seal.plan_sha256 != plan.plan_sha256
        or environment_seal.object_seal_sha256 != root_seal.digest()
        or environment_seal.snapshot_pid != root_seal.snapshot_pid
        or environment_seal.snapshot_start_time_ticks
        != root_seal.snapshot_start_time_ticks
        or environment_seal.snapshot_sha256 != root_seal.snapshot_sha256
        or runtime.runtime_object_seal_sha256 != root_seal.digest()
        or runtime.relocation_count != EXPECTED_RUNTIME_RELOCATION_COUNT
        or runtime.control_target_policy_sha256
        != EXPECTED_RUNTIME_CONTROL_TARGET_POLICY_SHA256
        or runtime.root_observations_equal is not True
        or runtime.runtime_state_bound is not True
        or runtime.runtime_control_targets_bound is not True
        or runtime.complete_decoder_graph is not False
        or runtime.runtime_history_bound is not False
        or runtime.confinement_complete is not False
        or runtime.verifier_authority is not False
        or runtime.rollout_authority is not False
        or runtime.non_authoritative is not True
    ):
        _fail("G6F/I3G/G6G exact lineage or authority boundary differs")
    references = tuple(sorted({
        (row.requester_object_index, row.reference_symbol_index)
        for row in source.dispositions
        if row.outcome == "ifunc_definition"
    }))
    if len(references) != EXPECTED_IFUNC_SITE_COUNT:
        _fail("G6F IFUNC references differ from the pinned census")
    return resolve_ifunc_definitions(
        source._source._index._startup,
        references,
        deadline_monotonic=deadline,
    )


_INVENTORY_DIGEST_FIELDS = (
    "g6f_inventory_sha256",
    "runtime_relocation_state_sha256",
    "runtime_object_seal_sha256",
    "runtime_environment_seal_sha256",
    "plan_sha256",
    "boundary_index_sha256",
    "control_target_policy_sha256",
)
_INVENTORY_COUNT_FIELDS = (
    "disposition_count",
    "ifunc_candidate_count",
    "irelative_candidate_count",
    "runtime_zero_count",
    "candidate_count",
    "schema_version",
)
_INVENTORY_BOOL_FIELDS = (
    "exact_g6f_i3g_lineage_retained",
    "decoder_root_environment_bound",
    "g6f_ifunc_sites_and_irelative_rows_scan_complete",
    "root_stopped_control_values_bound",
    "resolver_causality_bound",
    "slot_immutability_bound",
    "runtime_history_bound",
    "independent_indirect_rules_complete",
    "complete_decoder_graph",
    "confinement_bound",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
    "non_authoritative",
)


def _inventory_state_bytes(
    inventory: object,
    deadline: float | None = None,
) -> bytes:
    """Snapshot every public primitive with exact types for mint integrity."""

    if type(inventory) is not RuntimeResolverCandidateInventory:
        _fail("runtime resolver candidate inventory has an inexact type")
    for name in _INVENTORY_DIGEST_FIELDS:
        value = getattr(inventory, name)
        if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
            _fail(f"runtime resolver candidate {name} is malformed")
    for name in _INVENTORY_COUNT_FIELDS:
        if type(getattr(inventory, name)) is not int:
            _fail(f"runtime resolver candidate {name} has an inexact type")
    if type(inventory.backend) is not str or inventory.backend != BACKEND:
        _fail("runtime resolver candidate backend has an inexact value")
    for name in _INVENTORY_BOOL_FIELDS:
        if type(getattr(inventory, name)) is not bool:
            _fail(f"runtime resolver candidate {name} has an inexact type")
    if (
        type(inventory.dispositions) is not tuple
        or any(
            type(row) is not RuntimeResolverDisposition
            for row in inventory.dispositions
        )
        or type(inventory.candidates) is not tuple
        or any(
            type(row) is not RuntimeResolverCandidate
            for row in inventory.candidates
        )
    ):
        _fail("runtime resolver candidate rows have inexact container types")
    return _canonical_bytes({
        "bools": [
            [name, getattr(inventory, name)]
            for name in _INVENTORY_BOOL_FIELDS
        ],
        "counts": [
            [name, getattr(inventory, name)]
            for name in _INVENTORY_COUNT_FIELDS
        ],
        "digests": [
            [name, getattr(inventory, name)]
            for name in _INVENTORY_DIGEST_FIELDS
        ],
        "backend": inventory.backend,
        "dispositions": [
            row.canonical_payload() for row in inventory.dispositions
        ],
        "candidates": [
            row.canonical_payload() for row in inventory.candidates
        ],
    }, deadline)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class RuntimeResolverCandidateInventory:
    g6f_inventory_sha256: str
    runtime_relocation_state_sha256: str
    runtime_object_seal_sha256: str
    runtime_environment_seal_sha256: str
    plan_sha256: str
    boundary_index_sha256: str
    control_target_policy_sha256: str
    dispositions: tuple[RuntimeResolverDisposition, ...]
    candidates: tuple[RuntimeResolverCandidate, ...]
    disposition_count: int
    ifunc_candidate_count: int
    irelative_candidate_count: int
    runtime_zero_count: int
    candidate_count: int
    schema_version: int
    backend: str
    exact_g6f_i3g_lineage_retained: bool
    decoder_root_environment_bound: bool
    g6f_ifunc_sites_and_irelative_rows_scan_complete: bool
    root_stopped_control_values_bound: bool
    resolver_causality_bound: bool
    slot_immutability_bound: bool
    runtime_history_bound: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _source: EagerPltCandidateInventory = field(repr=False, compare=False)
    _runtime: RuntimeRelocationState = field(repr=False, compare=False)
    _plan: LiveParentPlan = field(repr=False, compare=False)
    _root_seal: RuntimeObjectSeal = field(repr=False, compare=False)
    _environment_seal: RuntimeEnvironmentSeal = field(repr=False, compare=False)
    _definitions: tuple[ResolvedIfuncDefinition, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: EagerPltCandidateInventory,
        runtime: RuntimeRelocationState,
        plan: LiveParentPlan,
        root_seal: RuntimeObjectSeal,
        environment_seal: RuntimeEnvironmentSeal,
        definitions: tuple[ResolvedIfuncDefinition, ...],
        dispositions: tuple[RuntimeResolverDisposition, ...],
        candidates: tuple[RuntimeResolverCandidate, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("runtime resolver inventory is binder-minted")
        values = {
            "g6f_inventory_sha256": G6F_INVENTORY_SHA256,
            "runtime_relocation_state_sha256": runtime.seal_sha256,
            "runtime_object_seal_sha256": root_seal.digest(),
            "runtime_environment_seal_sha256": environment_seal.digest(),
            "plan_sha256": plan.plan_sha256,
            "boundary_index_sha256": source.boundary_index_sha256,
            "control_target_policy_sha256": runtime.control_target_policy_sha256,
            "dispositions": dispositions,
            "candidates": candidates,
            "disposition_count": len(dispositions),
            "ifunc_candidate_count": sum(row.family == "ifunc_definition" for row in candidates),
            "irelative_candidate_count": sum(row.family == "irelative_addend" for row in candidates),
            "runtime_zero_count": sum(
                row.outcome == "runtime_zero" for row in dispositions
            ),
            "candidate_count": len(candidates),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "exact_g6f_i3g_lineage_retained": True,
            "decoder_root_environment_bound": True,
            "g6f_ifunc_sites_and_irelative_rows_scan_complete": True,
            "root_stopped_control_values_bound": True,
            "resolver_causality_bound": False,
            "slot_immutability_bound": False,
            "runtime_history_bound": False,
            "independent_indirect_rules_complete": False,
            "complete_decoder_graph": False,
            "confinement_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_source": source,
            "_runtime": runtime,
            "_plan": plan,
            "_root_seal": root_seal,
            "_environment_seal": environment_seal,
            "_definitions": definitions,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        sources = (
            source,
            runtime,
            plan,
            root_seal,
            environment_seal,
            definitions,
            dispositions,
            candidates,
        )
        state = _inventory_state_bytes(self)
        wire = self._canonical_bytes_without_source_revalidation(None)
        object.__setattr__(
            self,
            "_witness",
            _retain_mint(self, sources, state, wire),
        )

    def _canonical_bytes_without_source_revalidation(
        self,
        deadline: float | None,
    ) -> bytes:
        return _canonical_bytes({
            "backend": self.backend,
            "boundary_index_sha256": self.boundary_index_sha256,
            "candidate_count": self.candidate_count,
            "candidates": [row.canonical_payload() for row in self.candidates],
            "complete_decoder_graph": self.complete_decoder_graph,
            "confinement_bound": self.confinement_bound,
            "control_target_policy_sha256": self.control_target_policy_sha256,
            "decoder_root_environment_bound": self.decoder_root_environment_bound,
            "disposition_count": self.disposition_count,
            "dispositions": [
                row.canonical_payload() for row in self.dispositions
            ],
            "exact_g6f_i3g_lineage_retained": self.exact_g6f_i3g_lineage_retained,
            "g6f_inventory_sha256": self.g6f_inventory_sha256,
            "ifunc_candidate_count": self.ifunc_candidate_count,
            "independent_indirect_rules_complete": self.independent_indirect_rules_complete,
            "irelative_candidate_count": self.irelative_candidate_count,
            "non_authoritative": self.non_authoritative,
            "plan_sha256": self.plan_sha256,
            "g6f_ifunc_sites_and_irelative_rows_scan_complete": (
                self.g6f_ifunc_sites_and_irelative_rows_scan_complete
            ),
            "resolver_causality_bound": self.resolver_causality_bound,
            "rollout_authority": self.rollout_authority,
            "root_stopped_control_values_bound": (
                self.root_stopped_control_values_bound
            ),
            "runtime_environment_seal_sha256": self.runtime_environment_seal_sha256,
            "runtime_history_bound": self.runtime_history_bound,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "runtime_relocation_state_sha256": self.runtime_relocation_state_sha256,
            "schema_version": self.schema_version,
            "slot_immutability_bound": self.slot_immutability_bound,
            "runtime_zero_count": self.runtime_zero_count,
            "test_evolution_authority": self.test_evolution_authority,
            "verifier_authority": self.verifier_authority,
        }, deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        definitions = _validate_inputs(
            self._source,
            self._runtime,
            self._plan,
            self._root_seal,
            self._environment_seal,
            deadline,
        )
        expected_dispositions, expected_candidates = _collect(
            self._source,
            self._runtime,
            definitions,
            deadline,
        )
        sources = (
            self._source,
            self._runtime,
            self._plan,
            self._root_seal,
            self._environment_seal,
            self._definitions,
            self.dispositions,
            self.candidates,
        )
        wire = self._canonical_bytes_without_source_revalidation(deadline)
        state = _inventory_state_bytes(self, deadline)
        if (
            type(self) is not RuntimeResolverCandidateInventory
            or not _mint_is_current(
                self,
                self._witness,
                sources,
                state,
                wire,
            )
            or definitions != self._definitions
            or expected_dispositions != self.dispositions
            or expected_candidates != self.candidates
            or self.g6f_inventory_sha256 != G6F_INVENTORY_SHA256
            or self.runtime_relocation_state_sha256 != self._runtime.seal_sha256
            or self.runtime_object_seal_sha256 != self._root_seal.digest()
            or self.runtime_environment_seal_sha256
            != self._environment_seal.digest()
            or self.plan_sha256 != self._plan.plan_sha256
            or self.boundary_index_sha256 != self._source.boundary_index_sha256
            or self.control_target_policy_sha256
            != EXPECTED_RUNTIME_CONTROL_TARGET_POLICY_SHA256
            or self.disposition_count != EXPECTED_DISPOSITION_COUNT
            or self.ifunc_candidate_count != EXPECTED_IFUNC_SITE_COUNT
            or self.irelative_candidate_count != EXPECTED_IRELATIVE_SITE_COUNT
            or self.runtime_zero_count != EXPECTED_RUNTIME_ZERO_COUNT
            or self.candidate_count != EXPECTED_CANDIDATE_COUNT
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(getattr(self, name) is not True for name in (
                "exact_g6f_i3g_lineage_retained",
                "decoder_root_environment_bound",
                "g6f_ifunc_sites_and_irelative_rows_scan_complete",
                "root_stopped_control_values_bound",
            ))
            or any(getattr(self, name) is not False for name in (
                "resolver_causality_bound",
                "slot_immutability_bound",
                "runtime_history_bound",
                "independent_indirect_rules_complete",
                "complete_decoder_graph",
                "confinement_bound",
                "verifier_authority",
                "rollout_authority",
                "test_evolution_authority",
            ))
            or self.non_authoritative is not True
        ):
            _fail("runtime resolver candidate inventory is stale or forged")
        return wire

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("RuntimeResolverCandidateInventory cannot be serialized")


def bind_runtime_resolver_candidates(
    source: EagerPltCandidateInventory,
    runtime: RuntimeRelocationState,
    plan: LiveParentPlan,
    root_seal: RuntimeObjectSeal,
    environment_seal: RuntimeEnvironmentSeal,
    *,
    deadline_monotonic: float | None = None,
) -> RuntimeResolverCandidateInventory:
    """Bind exact held resolvers to root-observed targets as candidates only."""

    deadline = _deadline(deadline_monotonic)
    definitions = _validate_inputs(
        source,
        runtime,
        plan,
        root_seal,
        environment_seal,
        deadline,
    )
    _check(deadline)
    dispositions, candidates = _collect(source, runtime, definitions, deadline)
    _check(deadline)
    result = RuntimeResolverCandidateInventory(
        _TOKEN,
        source,
        runtime,
        plan,
        root_seal,
        environment_seal,
        definitions,
        dispositions,
        candidates,
    )
    _check(deadline)
    result._canonical_bytes_without_source_revalidation(deadline)
    _check(deadline)
    return result

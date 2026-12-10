"""One-shot use-site contract for matching writable ordinary PLT slots.

The G6I1 root census deliberately cannot turn writable JUMP_SLOT snapshots
into static indirect-site rules.  This module defines the narrower runtime
protocol needed for those slots: retain the held target, bind the exact
RIP-relative instruction and runtime slot, read the slot at the stopped use
site, issue exactly one ``PTRACE_SINGLESTEP``, and require the immediate trace
stop to land at that same target.  A matching post-stop slot read and identical
single-task topology are also required.

The protocol is pure host-side modeling.  It performs no ptrace or memory read
itself, and public topology records are not live provenance.  Consequently it
emits no ``IndirectSiteRule`` and grants no history, confinement, verifier,
rollout, or test-evolution authority.  G6I1 target mismatches remain blocked
until a separate pre-root interposition-causality binder exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import re
import threading
from typing import Callable, NoReturn
import weakref

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_ordinary_plt_slot_census import (
    OrdinaryPltSlotCensus,
    OrdinaryPltSlotEvidence,
)
from .forward_edge_protected_confinement import SingleTaskTopology
from .forward_edge_pre_root_interposition import (
    PreRootInterpositionEvidence,
    PreRootInterpositionInventory,
)


SCHEMA_VERSION = 1
BACKEND = "dynamic-ordinary-plt-use-site-contract-x86_64-v1"
RESUME_MODE = "single_step"
MAX_PLANS = 4_096
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_CAPABILITY_TOKEN = object()
_SESSION_TOKEN = object()
_TICKET_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}
_ReadWord = Callable[[int], int]

_PLAN_DOMAIN = b"c-models-dynamic-ordinary-plt-plan-v1\0"
_TICKET_DOMAIN = b"c-models-dynamic-ordinary-plt-ticket-v1\0"
_CHAIN_DOMAIN = b"c-models-dynamic-ordinary-plt-chain-v1\0"
_LIVE_DOMAIN = b"c-models-dynamic-ordinary-plt-live-bridge-v1\0"


class DynamicPltSlotTraceError(RuntimeError):
    """Dynamic PLT use-site provenance or transition failed closed."""


def _fail(message: str) -> NoReturn:
    raise DynamicPltSlotTraceError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        _fail(f"{label} is not canonical uint64")
    return value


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
        raise DynamicPltSlotTraceError(
            "dynamic PLT evidence is not canonical JSON"
        ) from exc


def _retain_mint(
    owner: object,
    sources: tuple[object, ...],
    state: bytes,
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
            _fail("dynamic PLT mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _mint_is_current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _MINT_LOCK:
        current = _MINTS.get(id(owner))
    return bool(
        current is not None
        and current[0]() is owner
        and current[1] is witness
        and len(current[2]) == len(sources)
        and all(left is right for left, right in zip(current[2], sources, strict=True))
        and type(current[3]) is bytes
        and hmac.compare_digest(current[3], state)
    )


def _location_payload(value: ObjectRelativeLocation) -> list[int]:
    if type(value) is not ObjectRelativeLocation:
        _fail("dynamic PLT location has the wrong exact type")
    return value.canonical_payload()


@dataclass(frozen=True, order=True, slots=True)
class DynamicPltSlotPlan:
    """One exact matching slot and the instruction that consumes it."""

    site: ObjectRelativeLocation
    terminator: str
    instruction_runtime_address: int
    instruction_size: int
    instruction_sha256: str
    slot_runtime_address: int
    expected_target: ObjectRelativeLocation
    expected_runtime_target: int
    expected_slot_value_sha256: str
    relocation_sha256: str
    root_outcome: str

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.instruction_runtime_address) is not int
            or not 0 < self.instruction_runtime_address <= _UINT64_MAX
            or type(self.instruction_size) is not int
            or not 1 <= self.instruction_size <= 15
            or self.instruction_runtime_address
            > _UINT64_MAX - self.instruction_size
            or type(self.slot_runtime_address) is not int
            or not 0 < self.slot_runtime_address <= _UINT64_MAX - 7
            or type(self.expected_target) is not ObjectRelativeLocation
            or type(self.expected_runtime_target) is not int
            or not 0 < self.expected_runtime_target <= _UINT64_MAX
            or self.root_outcome not in {
                "writable_slot",
                "runtime_target_mismatch",
            }
        ):
            raise ValueError("dynamic PLT slot plan is malformed")
        _digest(self.instruction_sha256, "dynamic PLT instruction")
        _digest(self.expected_slot_value_sha256, "dynamic PLT slot value")
        _digest(self.relocation_sha256, "dynamic PLT relocation")
        if (
            _sha(self.expected_runtime_target.to_bytes(8, "little"))
            != self.expected_slot_value_sha256
        ):
            raise ValueError("dynamic PLT expected slot digest differs")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            _location_payload(self.site),
            self.terminator,
            self.instruction_runtime_address,
            self.instruction_size,
            self.instruction_sha256,
            self.slot_runtime_address,
            _location_payload(self.expected_target),
            self.expected_runtime_target,
            self.expected_slot_value_sha256,
            self.relocation_sha256,
            self.root_outcome,
        ]


@dataclass(frozen=True, order=True, slots=True)
class DynamicPltBlockedDisposition:
    """One G6I1 row deliberately excluded from dynamic use-site plans."""

    site: ObjectRelativeLocation
    relocation_sha256: str
    outcome: str
    reason: str

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.outcome not in {"bound_read_only", "runtime_target_mismatch"}
            or self.reason
            != (
                "read_only_snapshot_not_future_immutability"
                if self.outcome == "bound_read_only"
                else "pre_root_interposition_causality_required"
            )
        ):
            raise ValueError("dynamic PLT blocked disposition is malformed")
        _digest(self.relocation_sha256, "dynamic PLT blocked relocation")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            _location_payload(self.site),
            self.relocation_sha256,
            self.outcome,
            self.reason,
        ]


def _derive(
    source: OrdinaryPltSlotCensus,
    interposition: PreRootInterpositionInventory | None = None,
) -> tuple[tuple[DynamicPltSlotPlan, ...], tuple[DynamicPltBlockedDisposition, ...]]:
    source.canonical_bytes()
    causal_by_site: dict[ObjectRelativeLocation, PreRootInterpositionEvidence] = {}
    if interposition is not None:
        if (
            type(interposition) is not PreRootInterpositionInventory
            or interposition._source is not source
            or interposition.pre_root_interposition_causality_bound is not True
        ):
            _fail("dynamic PLT interposition capability differs from G6I1")
        interposition.canonical_bytes()
        causal_by_site = {item.site: item for item in interposition.evidence}
        if len(causal_by_site) != len(interposition.evidence):
            _fail("dynamic PLT interposition sites are duplicated")
    g6f = source._source._source
    runtime = source._source._runtime
    indexes = g6f._source._index.object_indexes
    biases = dict(runtime.load_biases)
    if len(biases) != len(runtime.load_biases):
        _fail("dynamic PLT runtime load biases are duplicated")
    plans: list[DynamicPltSlotPlan] = []
    blocked: list[DynamicPltBlockedDisposition] = []
    for evidence in source.evidence:
        if type(evidence) is not OrdinaryPltSlotEvidence:
            _fail("dynamic PLT source evidence has the wrong exact type")
        evidence.__post_init__()
        causal = causal_by_site.get(evidence.site)
        if evidence.outcome != "writable_slot" and causal is None:
            blocked.append(DynamicPltBlockedDisposition(
                evidence.site,
                evidence.relocation_sha256,
                evidence.outcome,
                (
                    "read_only_snapshot_not_future_immutability"
                    if evidence.outcome == "bound_read_only"
                    else "pre_root_interposition_causality_required"
                ),
            ))
            continue
        if (
            causal is not None
            and (
                evidence.outcome != "runtime_target_mismatch"
                or causal.relocation_sha256 != evidence.relocation_sha256
                or causal.fallback_target != evidence.target
                or causal.observed_target != evidence.observed_target
            )
        ):
            _fail("dynamic PLT causal row differs from G6I1 evidence")
        expected_target = (
            evidence.observed_target if causal is not None else evidence.target
        )
        source_bias = biases.get(evidence.site.object_index)
        target_bias = biases.get(expected_target.object_index)
        if (
            type(source_bias) is not int
            or type(target_bias) is not int
            or not 0 <= evidence.site.object_index < len(indexes)
        ):
            _fail("dynamic PLT site lacks one runtime object bias")
        row = indexes[evidence.site.object_index].row_at(
            evidence.site.virtual_address
        )
        if (
            row is None
            or row.terminator != evidence.terminator
            or type(row.raw_bytes) is not bytes
            or len(row.raw_bytes) != row.byte_length
            or source_bias > _UINT64_MAX - row.virtual_address
            or target_bias > _UINT64_MAX - expected_target.virtual_address
            or source_bias > _UINT64_MAX - evidence.slot_virtual_address
        ):
            _fail("dynamic PLT site instruction geometry differs")
        instruction_runtime_address = source_bias + row.virtual_address
        slot_runtime_address = source_bias + evidence.slot_virtual_address
        expected_runtime_target = target_bias + expected_target.virtual_address
        if (
            slot_runtime_address != evidence.runtime_address
            or expected_runtime_target != evidence.runtime_value
        ):
            _fail("dynamic PLT runtime geometry differs from G6I1")
        plans.append(DynamicPltSlotPlan(
            evidence.site,
            evidence.terminator,
            instruction_runtime_address,
            row.byte_length,
            _sha(row.raw_bytes),
            slot_runtime_address,
            expected_target,
            expected_runtime_target,
            evidence.runtime_value_sha256,
            evidence.relocation_sha256,
            evidence.outcome,
        ))
    exact_plans = tuple(sorted(plans))
    exact_blocked = tuple(sorted(blocked))
    if (
        len(exact_plans) + len(exact_blocked) != source.source_candidate_count
        or len({item.site for item in exact_plans}) != len(exact_plans)
        or len({item.site for item in exact_blocked}) != len(exact_blocked)
        or {item.site for item in exact_plans} & {item.site for item in exact_blocked}
        or len(exact_plans) > MAX_PLANS
        or set(causal_by_site) - {item.site for item in exact_plans}
    ):
        _fail("dynamic PLT derivation is incomplete or duplicated")
    return exact_plans, exact_blocked


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class DynamicPltSlotPlanInventory:
    """Descriptor-held protocol inputs; no dynamic observation or rule authority."""

    source_census_sha256: str
    plans: tuple[DynamicPltSlotPlan, ...]
    blocked: tuple[DynamicPltBlockedDisposition, ...]
    matching_writable_plan_count: int
    causality_blocked_count: int
    read_only_snapshot_count: int
    inventory_sha256: str
    schema_version: int
    backend: str
    exact_g6i1_lineage_retained: bool
    exact_instruction_and_slot_geometry_bound: bool
    immediate_pre_resume_revalidation_required: bool
    single_step_required: bool
    matching_held_target_required: bool
    runtime_revalidation_observed: bool
    runtime_history_bound: bool
    single_task_topology_bound: bool
    interposition_causality_bound: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _source: OrdinaryPltSlotCensus = field(repr=False, compare=False)
    _interposition: PreRootInterpositionInventory | None = field(
        repr=False,
        compare=False,
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: OrdinaryPltSlotCensus,
        source_sha256: str,
        plans: tuple[DynamicPltSlotPlan, ...],
        blocked: tuple[DynamicPltBlockedDisposition, ...],
        interposition: PreRootInterpositionInventory | None,
    ) -> None:
        if token is not _CAPABILITY_TOKEN:
            raise TypeError("DynamicPltSlotPlanInventory is builder-minted")
        payload = {
            "backend": BACKEND,
            "blocked": [item.canonical_payload() for item in blocked],
            "plans": [item.canonical_payload() for item in plans],
            "source_census_sha256": source_sha256,
        }
        values: dict[str, object] = {
            "source_census_sha256": source_sha256,
            "plans": plans,
            "blocked": blocked,
            "matching_writable_plan_count": len(plans),
            "causality_blocked_count": sum(
                item.outcome == "runtime_target_mismatch" for item in blocked
            ),
            "read_only_snapshot_count": sum(
                item.outcome == "bound_read_only" for item in blocked
            ),
            "inventory_sha256": _sha(_PLAN_DOMAIN + _canonical_bytes(payload)),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "exact_g6i1_lineage_retained": True,
            "exact_instruction_and_slot_geometry_bound": True,
            "immediate_pre_resume_revalidation_required": True,
            "single_step_required": True,
            "matching_held_target_required": True,
            "runtime_revalidation_observed": False,
            "runtime_history_bound": False,
            "single_task_topology_bound": False,
            "interposition_causality_bound": interposition is not None,
            "independent_indirect_rules_complete": False,
            "complete_decoder_graph": False,
            "confinement_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_source": source,
            "_interposition": interposition,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        sources = (source, interposition, plans, blocked, state)
        object.__setattr__(self, "_witness", _retain_mint(self, sources, state))

    def _state_bytes(self) -> bytes:
        return _canonical_bytes({
            "backend": self.backend,
            "blocked": [item.canonical_payload() for item in self.blocked],
            "flags": {
                name: getattr(self, name)
                for name in (
                    "exact_g6i1_lineage_retained",
                    "exact_instruction_and_slot_geometry_bound",
                    "immediate_pre_resume_revalidation_required",
                    "single_step_required",
                    "matching_held_target_required",
                    "runtime_revalidation_observed",
                    "runtime_history_bound",
                    "single_task_topology_bound",
                    "interposition_causality_bound",
                    "independent_indirect_rules_complete",
                    "complete_decoder_graph",
                    "confinement_bound",
                    "verifier_authority",
                    "rollout_authority",
                    "test_evolution_authority",
                    "non_authoritative",
                )
            },
            "inventory_sha256": self.inventory_sha256,
            "plans": [item.canonical_payload() for item in self.plans],
            "schema_version": self.schema_version,
            "source_census_sha256": self.source_census_sha256,
        })

    def _fast_validate(self) -> None:
        state = self._state_bytes()
        sources = (
            self._source,
            self._interposition,
            self.plans,
            self.blocked,
            self._state,
        )
        if (
            type(self) is not DynamicPltSlotPlanInventory
            or not _mint_is_current(self, self._witness, sources, state)
            or not hmac.compare_digest(state, self._state)
        ):
            _fail("dynamic PLT plan inventory is stale or forged")

    def canonical_bytes(self) -> bytes:
        source_sha256 = self._source.digest()
        plans, blocked = _derive(self._source, self._interposition)
        self._fast_validate()
        expected_inventory_sha256 = _sha(_PLAN_DOMAIN + _canonical_bytes({
            "backend": BACKEND,
            "blocked": [item.canonical_payload() for item in blocked],
            "plans": [item.canonical_payload() for item in plans],
            "source_census_sha256": source_sha256,
        }))
        if (
            source_sha256 != self.source_census_sha256
            or plans != self.plans
            or blocked != self.blocked
            or self.inventory_sha256 != expected_inventory_sha256
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.matching_writable_plan_count != len(self.plans)
            or self.causality_blocked_count
            != sum(item.outcome == "runtime_target_mismatch" for item in self.blocked)
            or self.read_only_snapshot_count
            != sum(item.outcome == "bound_read_only" for item in self.blocked)
            or any(
                getattr(self, name) is not True
                for name in (
                    "exact_g6i1_lineage_retained",
                    "exact_instruction_and_slot_geometry_bound",
                    "immediate_pre_resume_revalidation_required",
                    "single_step_required",
                    "matching_held_target_required",
                    "non_authoritative",
                )
            )
            or any(
                getattr(self, name) is not False
                for name in (
                    "runtime_revalidation_observed",
                    "runtime_history_bound",
                    "single_task_topology_bound",
                    "independent_indirect_rules_complete",
                    "complete_decoder_graph",
                    "confinement_bound",
                    "verifier_authority",
                    "rollout_authority",
                    "test_evolution_authority",
                )
            )
            or self.interposition_causality_bound
            is not (self._interposition is not None)
            or (
                self._interposition is not None
                and self.causality_blocked_count != 0
            )
        ):
            _fail("dynamic PLT plan inventory differs from its source")
        return self._state

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("DynamicPltSlotPlanInventory cannot be serialized")


def bind_dynamic_plt_slot_plans(
    source: OrdinaryPltSlotCensus,
    *,
    interposition: PreRootInterpositionInventory | None = None,
) -> DynamicPltSlotPlanInventory:
    """Derive exact use-site plans without treating root values as rules."""

    if type(source) is not OrdinaryPltSlotCensus:
        raise TypeError("source must be one exact G6I1 census")
    if interposition is not None and type(interposition) is not PreRootInterpositionInventory:
        raise TypeError("interposition must be one exact pre-root capability")
    source_sha256 = source.digest()
    plans, blocked = _derive(source, interposition)
    result = DynamicPltSlotPlanInventory(
        _CAPABILITY_TOKEN,
        source,
        source_sha256,
        plans,
        blocked,
        interposition,
    )
    result.canonical_bytes()
    return result


@dataclass(frozen=True, slots=True, init=False)
class DynamicPltResumeTicket:
    """One session-minted permission for exactly one stopped instruction."""

    ordinal: int
    tracee_tid: int
    site_runtime_address: int
    instruction_sha256: str
    slot_runtime_address: int
    expected_runtime_target: int
    expected_slot_value_sha256: str
    topology_sha256: str
    session_sha256: str
    chain_sha256: str
    resume_mode: str
    ticket_sha256: str
    _plan: DynamicPltSlotPlan = field(repr=False, compare=False)
    _session_token: object = field(repr=False, compare=False)
    _seal: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        ordinal: int,
        tracee_tid: int,
        plan: DynamicPltSlotPlan,
        topology_sha256: str,
        session_sha256: str,
        chain_sha256: str,
        session_token: object,
    ) -> None:
        if token is not _TICKET_TOKEN:
            raise TypeError("DynamicPltResumeTicket is session-minted")
        payload = {
            "chain_sha256": chain_sha256,
            "expected_runtime_target": plan.expected_runtime_target,
            "expected_slot_value_sha256": plan.expected_slot_value_sha256,
            "instruction_sha256": plan.instruction_sha256,
            "ordinal": ordinal,
            "resume_mode": RESUME_MODE,
            "session_sha256": session_sha256,
            "site_runtime_address": plan.instruction_runtime_address,
            "slot_runtime_address": plan.slot_runtime_address,
            "topology_sha256": topology_sha256,
            "tracee_tid": tracee_tid,
        }
        values = (
            ordinal,
            tracee_tid,
            plan.instruction_runtime_address,
            plan.instruction_sha256,
            plan.slot_runtime_address,
            plan.expected_runtime_target,
            plan.expected_slot_value_sha256,
            topology_sha256,
            session_sha256,
            chain_sha256,
            RESUME_MODE,
            _sha(_TICKET_DOMAIN + _canonical_bytes(payload)),
        )
        names = (
            "ordinal", "tracee_tid", "site_runtime_address",
            "instruction_sha256", "slot_runtime_address",
            "expected_runtime_target", "expected_slot_value_sha256",
            "topology_sha256", "session_sha256", "chain_sha256",
            "resume_mode", "ticket_sha256",
        )
        for name, value in zip(names, values, strict=True):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_plan", plan)
        object.__setattr__(self, "_session_token", session_token)
        object.__setattr__(self, "_seal", values)
        object.__setattr__(self, "_provenance", token)

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("DynamicPltResumeTicket cannot be serialized")


@dataclass(frozen=True, slots=True)
class DynamicPltTransition:
    """One accepted modeled single-step; still not live provenance."""

    ordinal: int
    tracee_tid: int
    before_rip: int
    after_rip: int
    slot_runtime_address: int
    slot_value: int
    ticket_sha256: str
    transition_sha256: str


class DynamicPltSlotSession:
    """Stateful one-shot ticket ledger for a descriptor-held plan inventory."""

    __slots__ = (
        "_inventory", "_plans", "_session_token", "_pending", "_pending_seal",
        "_poisoned", "_finished", "_transitions",
        "tracee_tid", "session_sha256", "ordinal", "chain_sha256",
    )

    def __init__(
        self,
        token: object,
        inventory: DynamicPltSlotPlanInventory,
        tracee_tid: int,
        session_sha256: str,
    ) -> None:
        if token is not _SESSION_TOKEN:
            raise TypeError("DynamicPltSlotSession is builder-minted")
        inventory.canonical_bytes()
        self._inventory = inventory
        self._plans = {
            item.instruction_runtime_address: item for item in inventory.plans
        }
        if len(self._plans) != len(inventory.plans):
            _fail("dynamic PLT session plans have duplicate runtime sites")
        self._session_token = object()
        self._pending: DynamicPltResumeTicket | None = None
        self._pending_seal: tuple[object, ...] | None = None
        self._poisoned = False
        self._finished = False
        self._transitions: list[DynamicPltTransition] = []
        self.tracee_tid = _uint64(tracee_tid, "dynamic PLT tracee TID", positive=True)
        self.session_sha256 = _digest(session_sha256, "dynamic PLT session")
        self.ordinal = 0
        self.chain_sha256 = _sha(
            _CHAIN_DOMAIN
            + bytes.fromhex(inventory.inventory_sha256)
            + bytes.fromhex(session_sha256)
        )

    def _require_active(self) -> None:
        if self._poisoned:
            _fail("dynamic PLT session is poisoned")
        if self._finished:
            _fail("dynamic PLT session is finished")
        if self._pending is not None:
            _fail("dynamic PLT resume ticket is already pending")

    def prepare_resume(
        self,
        *,
        site_runtime_address: int,
        live_instruction_bytes: bytes,
        topology: SingleTaskTopology,
        read_word: _ReadWord,
    ) -> DynamicPltResumeTicket:
        """Read the stopped slot and mint the sole permitted SINGLESTEP."""

        self._require_active()
        self._inventory._fast_validate()
        site = _uint64(site_runtime_address, "dynamic PLT runtime site", positive=True)
        plan = self._plans.get(site)
        if plan is None:
            _fail("dynamic PLT runtime site lacks one exact plan")
        if (
            type(live_instruction_bytes) is not bytes
            or len(live_instruction_bytes) != plan.instruction_size
            or _sha(live_instruction_bytes) != plan.instruction_sha256
        ):
            _fail("dynamic PLT live instruction differs from the plan")
        if type(topology) is not SingleTaskTopology:
            _fail("dynamic PLT topology has the wrong exact type")
        topology_raw = topology.canonical_bytes()
        if topology.root_tid != self.tracee_tid:
            _fail("dynamic PLT topology root differs from the tracee")
        try:
            slot_value = read_word(plan.slot_runtime_address)
        except Exception as exc:
            raise DynamicPltSlotTraceError(
                "dynamic PLT pre-resume slot read failed"
            ) from exc
        if type(slot_value) is not int or slot_value != plan.expected_runtime_target:
            _fail("dynamic PLT pre-resume slot differs from the held target")
        if _sha(slot_value.to_bytes(8, "little")) != plan.expected_slot_value_sha256:
            _fail("dynamic PLT pre-resume slot digest differs")
        ticket = DynamicPltResumeTicket(
            _TICKET_TOKEN,
            ordinal=self.ordinal,
            tracee_tid=self.tracee_tid,
            plan=plan,
            topology_sha256=_sha(topology_raw),
            session_sha256=self.session_sha256,
            chain_sha256=self.chain_sha256,
            session_token=self._session_token,
        )
        self._pending = ticket
        self._pending_seal = ticket._seal
        return ticket

    def complete_stop(
        self,
        ticket: DynamicPltResumeTicket,
        *,
        after_tid: int,
        after_rip: int,
        stop_signal: int,
        signal_code: int,
        ptrace_event: int,
        topology: SingleTaskTopology,
        read_word: _ReadWord,
    ) -> DynamicPltTransition:
        """Consume the ticket and bind the immediate TRAP_TRACE successor."""

        pending = self._pending
        pending_seal = self._pending_seal
        if pending is None:
            self._require_active()
            _fail("dynamic PLT session has no pending resume ticket")
        self._pending = None
        self._pending_seal = None
        try:
            if (
                type(ticket) is not DynamicPltResumeTicket
                or ticket is not pending
                or ticket._provenance is not _TICKET_TOKEN
                or ticket._session_token is not self._session_token
                or pending_seal is None
                or ticket._seal is not pending_seal
                or ticket._seal
                != tuple(
                    getattr(ticket, name)
                    for name in (
                        "ordinal", "tracee_tid", "site_runtime_address",
                        "instruction_sha256", "slot_runtime_address",
                        "expected_runtime_target", "expected_slot_value_sha256",
                        "topology_sha256", "session_sha256", "chain_sha256",
                        "resume_mode", "ticket_sha256",
                    )
                )
                or ticket.ordinal != self.ordinal
                or ticket.chain_sha256 != self.chain_sha256
            ):
                _fail("dynamic PLT resume ticket is stale or foreign")
            if (stop_signal, signal_code, ptrace_event) != (5, 2, 0):
                _fail("dynamic PLT post-stop is not immediate TRAP_TRACE")
            if (
                _uint64(after_tid, "dynamic PLT post-stop TID", positive=True)
                != self.tracee_tid
                or _uint64(after_rip, "dynamic PLT post-stop RIP", positive=True)
                != ticket.expected_runtime_target
            ):
                _fail("dynamic PLT post-stop target differs from the ticket")
            if type(topology) is not SingleTaskTopology:
                _fail("dynamic PLT post topology has the wrong exact type")
            topology_raw = topology.canonical_bytes()
            if (
                topology.root_tid != self.tracee_tid
                or _sha(topology_raw) != ticket.topology_sha256
            ):
                _fail("dynamic PLT topology changed across the step")
            try:
                slot_value = read_word(ticket.slot_runtime_address)
            except Exception as exc:
                raise DynamicPltSlotTraceError(
                    "dynamic PLT post-stop slot read failed"
                ) from exc
            if type(slot_value) is not int or slot_value != ticket.expected_runtime_target:
                _fail("dynamic PLT slot changed across the step")
            payload = {
                "after_rip": after_rip,
                "before_rip": ticket.site_runtime_address,
                "ordinal": ticket.ordinal,
                "slot_runtime_address": ticket.slot_runtime_address,
                "slot_value": slot_value,
                "ticket_sha256": ticket.ticket_sha256,
                "tracee_tid": self.tracee_tid,
            }
            transition_sha256 = _sha(_CHAIN_DOMAIN + _canonical_bytes(payload))
            transition = DynamicPltTransition(
                ticket.ordinal,
                self.tracee_tid,
                ticket.site_runtime_address,
                after_rip,
                ticket.slot_runtime_address,
                slot_value,
                ticket.ticket_sha256,
                transition_sha256,
            )
            self.chain_sha256 = _sha(
                _CHAIN_DOMAIN
                + bytes.fromhex(self.chain_sha256)
                + bytes.fromhex(transition_sha256)
            )
            self.ordinal += 1
            self._transitions.append(transition)
            return transition
        except Exception:
            self._poisoned = True
            raise

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("DynamicPltSlotSession cannot be serialized")


@dataclass(frozen=True, slots=True, init=False)
class DynamicPltLiveBridgeResult:
    """Authenticated live root excursions; never natural execution history."""

    inventory_sha256: str
    session_sha256: str
    transition_count: int
    transitions: tuple[DynamicPltTransition, ...]
    final_chain_sha256: str
    result_sha256: str
    schema_version: int
    backend: str
    live_parent_transport_bound: bool
    runtime_revalidation_observed: bool
    single_task_step_topology_bound: bool
    diagnostic_root_excursion: bool
    natural_execution_history_bound: bool
    runtime_history_bound: bool
    interposition_causality_bound: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _inventory: DynamicPltSlotPlanInventory = field(repr=False, compare=False)

    def __init__(self, token: object, session: DynamicPltSlotSession) -> None:
        if token is not _CAPABILITY_TOKEN:
            raise TypeError("DynamicPltLiveBridgeResult is builder-minted")
        inventory = session._inventory
        transitions = tuple(session._transitions)
        payload = {
            "backend": BACKEND + "-live-parent-v1",
            "final_chain_sha256": session.chain_sha256,
            "inventory_sha256": inventory.inventory_sha256,
            "session_sha256": session.session_sha256,
            "transitions": [
                [
                    item.ordinal,
                    item.tracee_tid,
                    item.before_rip,
                    item.after_rip,
                    item.slot_runtime_address,
                    item.slot_value,
                    item.ticket_sha256,
                    item.transition_sha256,
                ]
                for item in transitions
            ],
        }
        values: dict[str, object] = {
            "inventory_sha256": inventory.inventory_sha256,
            "session_sha256": session.session_sha256,
            "transition_count": len(transitions),
            "transitions": transitions,
            "final_chain_sha256": session.chain_sha256,
            "result_sha256": _sha(_LIVE_DOMAIN + _canonical_bytes(payload)),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND + "-live-parent-v1",
            "live_parent_transport_bound": True,
            "runtime_revalidation_observed": True,
            "single_task_step_topology_bound": True,
            "diagnostic_root_excursion": True,
            "natural_execution_history_bound": False,
            "runtime_history_bound": False,
            "interposition_causality_bound": (
                inventory.interposition_causality_bound
            ),
            "independent_indirect_rules_complete": False,
            "complete_decoder_graph": False,
            "confinement_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_inventory": inventory,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def canonical_bytes(self) -> bytes:
        self._inventory.canonical_bytes()
        _digest(self.session_sha256, "dynamic PLT live session")
        _digest(self.final_chain_sha256, "dynamic PLT live chain")
        _digest(self.result_sha256, "dynamic PLT live result")
        expected_sites = tuple(
            item.instruction_runtime_address for item in self._inventory.plans
        )
        if (
            type(self) is not DynamicPltLiveBridgeResult
            or type(self._inventory) is not DynamicPltSlotPlanInventory
            or self.inventory_sha256 != self._inventory.inventory_sha256
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND + "-live-parent-v1"
            or any(item.terminator != "jump_indirect" for item in self._inventory.plans)
            or self.transition_count != len(self.transitions)
            or self.transition_count != len(self._inventory.plans)
            or self.transition_count == 0
            or tuple(item.ordinal for item in self.transitions)
            != tuple(range(self.transition_count))
            or len({item.tracee_tid for item in self.transitions}) != 1
            or tuple(item.before_rip for item in self.transitions) != expected_sites
            or any(
                transition.after_rip != plan.expected_runtime_target
                or transition.slot_runtime_address != plan.slot_runtime_address
                or transition.slot_value != plan.expected_runtime_target
                for transition, plan in zip(
                    self.transitions, self._inventory.plans, strict=True
                )
            )
            or any(
                getattr(self, name) is not True
                for name in (
                    "live_parent_transport_bound",
                    "runtime_revalidation_observed",
                    "single_task_step_topology_bound",
                    "diagnostic_root_excursion",
                    "non_authoritative",
                )
            )
            or any(
                getattr(self, name) is not False
                for name in (
                    "natural_execution_history_bound",
                    "runtime_history_bound",
                    "independent_indirect_rules_complete",
                    "complete_decoder_graph",
                    "confinement_bound",
                    "verifier_authority",
                    "rollout_authority",
                    "test_evolution_authority",
                )
            )
            or self.interposition_causality_bound
            is not self._inventory.interposition_causality_bound
        ):
            _fail("dynamic PLT live bridge result is incomplete or overclaims")
        payload = {
            "backend": self.backend,
            "final_chain_sha256": self.final_chain_sha256,
            "inventory_sha256": self.inventory_sha256,
            "session_sha256": self.session_sha256,
            "transitions": [
                [
                    item.ordinal,
                    item.tracee_tid,
                    item.before_rip,
                    item.after_rip,
                    item.slot_runtime_address,
                    item.slot_value,
                    item.ticket_sha256,
                    item.transition_sha256,
                ]
                for item in self.transitions
            ],
        }
        if self.result_sha256 != _sha(_LIVE_DOMAIN + _canonical_bytes(payload)):
            _fail("dynamic PLT live bridge digest differs")
        return _canonical_bytes({
            **payload,
            "flags": {
                name: getattr(self, name)
                for name in (
                    "live_parent_transport_bound",
                    "runtime_revalidation_observed",
                    "single_task_step_topology_bound",
                    "diagnostic_root_excursion",
                    "natural_execution_history_bound",
                    "runtime_history_bound",
                    "interposition_causality_bound",
                    "independent_indirect_rules_complete",
                    "complete_decoder_graph",
                    "confinement_bound",
                    "verifier_authority",
                    "rollout_authority",
                    "test_evolution_authority",
                    "non_authoritative",
                )
            },
            "result_sha256": self.result_sha256,
            "schema_version": self.schema_version,
        })

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("DynamicPltLiveBridgeResult cannot be serialized")


def begin_dynamic_plt_slot_session(
    inventory: DynamicPltSlotPlanInventory,
    *,
    tracee_tid: int,
    session_sha256: str,
) -> DynamicPltSlotSession:
    """Begin a non-authoritative modeled use-site ledger."""

    if type(inventory) is not DynamicPltSlotPlanInventory:
        raise TypeError("inventory must be one exact dynamic PLT plan inventory")
    return DynamicPltSlotSession(
        _SESSION_TOKEN, inventory, tracee_tid, session_sha256
    )


def finish_dynamic_plt_live_bridge(
    session: DynamicPltSlotSession,
) -> DynamicPltLiveBridgeResult:
    """Seal one complete all-jump diagnostic session from the live parent."""

    if type(session) is not DynamicPltSlotSession:
        raise TypeError("session must be one exact dynamic PLT slot session")
    session._require_active()
    if any(item.terminator != "jump_indirect" for item in session._inventory.plans):
        _fail("call-indirect PLT plans cannot use a root register excursion")
    if session.ordinal != len(session._inventory.plans):
        _fail("dynamic PLT live bridge did not exercise every eligible plan")
    session._finished = True
    result = DynamicPltLiveBridgeResult(_CAPABILITY_TOKEN, session)
    result.canonical_bytes()
    return result


__all__ = [
    "BACKEND",
    "RESUME_MODE",
    "DynamicPltBlockedDisposition",
    "DynamicPltLiveBridgeResult",
    "DynamicPltResumeTicket",
    "DynamicPltSlotPlan",
    "DynamicPltSlotPlanInventory",
    "DynamicPltSlotSession",
    "DynamicPltSlotTraceError",
    "DynamicPltTransition",
    "begin_dynamic_plt_slot_session",
    "bind_dynamic_plt_slot_plans",
    "finish_dynamic_plt_live_bridge",
]

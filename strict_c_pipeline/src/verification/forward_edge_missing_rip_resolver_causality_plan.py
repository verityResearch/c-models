"""Exact pre-root causality-trace plan for G6I10F resolver slots.

The terminal carrier proves that 34 selected words cannot change after the
decoder root.  This module deliberately does not convert that observation into
causality.  It partitions the rows by the proof each relocation actually
needs and checks that one bounded x86 debug-register schedule can observe the
loader's resolver returns and writes without pretending that the two
interposed IFUNC references executed their libc resolver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
from typing import NoReturn

from .forward_edge_missing_rip_resolver_terminal import (
    EXPECTED_SLOT_COUNT,
    MissingRipResolverTerminalMonitorPlan,
    ResolverTerminalMonitorWord,
)
from .forward_edge_missing_rip_resolver_terminal_immutability import (
    MissingRipResolverTerminalImmutabilityEvidence,
)
from .forward_edge_runtime_resolver_candidates import RuntimeResolverCandidate


SCHEMA_VERSION = 2
BACKEND = "missing-rip-resolver-causality-trace-plan-x86_64-v2"
EXPECTED_IRELATIVE_COUNT = 32
EXPECTED_INTERPOSITION_COUNT = 2
EXPECTED_UNIQUE_IRELATIVE_RESOLVER_COUNT = 31
EXPECTED_MAX_IRELATIVE_SLOTS_PER_RESOLVER = 2
EXPECTED_INTERPOSITION_WATCHPOINT_COUNT = 2
EXPECTED_MAX_CONCURRENT_DATA_WATCHPOINT_COUNT = 4
EXPECTED_ROOT_ENTRY_SOFTWARE_BREAKPOINT_COUNT = 1
EXPECTED_MAX_SIMULTANEOUS_SOFTWARE_BREAKPOINT_COUNT = 32
EXPECTED_MAX_RESOLVER_BRANCH_STEPS = 4096
_DOMAIN = b"c-models-missing-rip-resolver-causality-plan-v2\0"
_TOKEN = object()
_IFUNC_ROWS = {
    (4, 17572): ("strlen", "GLIBC_2.2.5"),
    (4, 17844): ("memcpy", "GLIBC_2.14"),
}
_TRUE_FLAGS = (
    "current_root_lineage_bound",
    "terminal_immutability_retained",
    "irelative_entry_software_breakpoint_required",
    "irelative_return_singleblock_trace_required",
    "root_entry_software_breakpoint_required",
    "software_breakpoint_word_overlap_rejection_required",
    "irelative_return_value_required",
    "irelative_slot_write_watchpoint_required",
    "ifunc_interposition_selection_required",
    "ifunc_slot_write_watchpoint_required",
    "eight_byte_watchpoint_alignment_required",
    "all_patch_bytes_restore_required",
    "root_process_bytes_reattest_required",
    "bounded_resolver_branch_trace_required",
    "phase_scheduled_watchpoint_reuse_required",
    "single_task_topology_required",
    "debug_register_schedule_fits",
    "non_authoritative",
)
_FALSE_FLAGS = (
    "resolver_causality_bound",
    "independent_rules_emitted",
    "target_inference_performed",
    "natural_history_bound",
    "global_history_bound",
    "gap_free_history",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


class MissingRipResolverCausalityPlanError(RuntimeError):
    """The resolver causality trace plan failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingRipResolverCausalityPlanError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise MissingRipResolverCausalityPlanError(
            "resolver causality plan is not canonical JSON"
        ) from exc


@dataclass(frozen=True, order=True, slots=True)
class ResolverCausalityTraceRow:
    word: ResolverTerminalMonitorWord
    method: str
    symbol_name: str | None
    symbol_version: str | None
    irelative_slots_for_resolver: int

    def canonical_payload(self) -> list[object]:
        self.word.canonical_payload()
        expected_method = (
            "observe_irelative_resolver_return_and_slot_write"
            if self.word.selector.resolver_family == "irelative_addend"
            else "bind_ifunc_interposition_selection_and_slot_write"
        )
        if (
            type(self.method) is not str
            or self.method != expected_method
            or type(self.irelative_slots_for_resolver) is not int
            or not 0 <= self.irelative_slots_for_resolver
            <= EXPECTED_MAX_IRELATIVE_SLOTS_PER_RESOLVER
            or (self.method.startswith("observe_irelative"))
            != (self.irelative_slots_for_resolver > 0)
            or (self.method.startswith("observe_irelative"))
            != (self.symbol_name is None and self.symbol_version is None)
            or (
                self.method.startswith("bind_ifunc")
                and (
                    type(self.symbol_name) is not str
                    or not self.symbol_name
                    or type(self.symbol_version) is not str
                    or not self.symbol_version
                )
            )
        ):
            _fail("resolver causality trace row is malformed")
        return [
            self.word.canonical_payload(),
            self.method,
            self.symbol_name,
            self.symbol_version,
            self.irelative_slots_for_resolver,
        ]


def _derive_rows(
    source: MissingRipResolverTerminalImmutabilityEvidence,
) -> tuple[ResolverCausalityTraceRow, ...]:
    monitor = source._plan
    inventory = monitor._inventory
    if (
        type(monitor) is not MissingRipResolverTerminalMonitorPlan
        or monitor.slot_count != EXPECTED_SLOT_COUNT
        or monitor.resolver_causality_bound is not False
        or source.post_root_slot_immutability_bound is not True
        or source.resolver_causality_bound is not False
        or source._plan is not monitor
    ):
        _fail("resolver causality source crossed terminal lineage")
    candidates = {row.site: row for row in inventory.candidates}
    if len(candidates) != len(inventory.candidates):
        _fail("resolver causality source candidates are duplicated")
    irelative_groups: dict[tuple[int, int], int] = {}
    for word in monitor.words:
        selector = word.selector
        if word.runtime_address & 7:
            _fail("resolver causality slot is not eight-byte aligned")
        if selector.resolver_family == "irelative_addend":
            key = (
                selector.resolver.object_index,
                selector.resolver.virtual_address,
            )
            irelative_groups[key] = irelative_groups.get(key, 0) + 1
    rows: list[ResolverCausalityTraceRow] = []
    for word in monitor.words:
        selector = word.selector
        candidate = candidates.get(selector.site)
        if type(candidate) is not RuntimeResolverCandidate:
            _fail("resolver causality selector lost its exact G6H candidate")
        if (
            candidate.resolver != selector.resolver
            or candidate.target != selector.target
            or candidate.runtime_value != word.expected_value
            or candidate.family != selector.resolver_family
        ):
            _fail("resolver causality candidate differs from terminal word")
        key = (selector.resolver.object_index, selector.resolver.virtual_address)
        if selector.resolver_family == "irelative_addend":
            if candidate.ifunc_definition is not None:
                _fail("IRELATIVE causality row invented an IFUNC definition")
            rows.append(ResolverCausalityTraceRow(
                word,
                "observe_irelative_resolver_return_and_slot_write",
                None,
                None,
                irelative_groups[key],
            ))
            continue
        expected_symbol = _IFUNC_ROWS.get(
            (selector.site.object_index, selector.site.virtual_address)
        )
        definition = candidate.ifunc_definition
        if (
            expected_symbol is None
            or definition is None
            or definition.name != expected_symbol[0]
            or definition.version_name != expected_symbol[1]
            or definition.requester_object_index != selector.site.object_index
            or definition.definition_object_index != selector.resolver.object_index
            or definition.definition_virtual_address
            != selector.resolver.virtual_address
            or selector.target.object_index != 0
        ):
            _fail("IFUNC causality row differs from exact interposition profile")
        rows.append(ResolverCausalityTraceRow(
            word,
            "bind_ifunc_interposition_selection_and_slot_write",
            definition.name,
            definition.version_name,
            0,
        ))
    result = tuple(sorted(rows))
    irelative = tuple(
        row for row in result if row.word.selector.resolver_family == "irelative_addend"
    )
    interposed = tuple(row for row in result if row not in irelative)
    if (
        len(result) != EXPECTED_SLOT_COUNT
        or len(irelative) != EXPECTED_IRELATIVE_COUNT
        or len(interposed) != EXPECTED_INTERPOSITION_COUNT
        or len(irelative_groups) != EXPECTED_UNIQUE_IRELATIVE_RESOLVER_COUNT
        or max(irelative_groups.values())
        != EXPECTED_MAX_IRELATIVE_SLOTS_PER_RESOLVER
        or {row.symbol_name for row in interposed} != {"strlen", "memcpy"}
    ):
        _fail("resolver causality proof-family census differs")
    return result


@dataclass(frozen=True, slots=True, init=False)
class MissingRipResolverCausalityTracePlan:
    terminal_immutability_sha256: str
    monitor_plan_sha256: str
    rows: tuple[ResolverCausalityTraceRow, ...]
    slot_count: int
    irelative_count: int
    interposition_count: int
    unique_irelative_resolver_count: int
    maximum_irelative_slots_per_resolver: int
    interposition_watchpoint_count: int
    maximum_concurrent_data_watchpoint_count: int
    root_entry_software_breakpoint_count: int
    maximum_simultaneous_software_breakpoint_count: int
    maximum_resolver_branch_steps: int
    plan_sha256: str
    schema_version: int
    backend: str
    current_root_lineage_bound: bool
    terminal_immutability_retained: bool
    irelative_entry_software_breakpoint_required: bool
    irelative_return_singleblock_trace_required: bool
    root_entry_software_breakpoint_required: bool
    software_breakpoint_word_overlap_rejection_required: bool
    irelative_return_value_required: bool
    irelative_slot_write_watchpoint_required: bool
    ifunc_interposition_selection_required: bool
    ifunc_slot_write_watchpoint_required: bool
    eight_byte_watchpoint_alignment_required: bool
    all_patch_bytes_restore_required: bool
    root_process_bytes_reattest_required: bool
    bounded_resolver_branch_trace_required: bool
    phase_scheduled_watchpoint_reuse_required: bool
    single_task_topology_required: bool
    debug_register_schedule_fits: bool
    resolver_causality_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    natural_history_bound: bool
    global_history_bound: bool
    gap_free_history: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _source: MissingRipResolverTerminalImmutabilityEvidence = field(
        repr=False, compare=False
    )
    _source_state: bytes = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: MissingRipResolverTerminalImmutabilityEvidence,
        rows: tuple[ResolverCausalityTraceRow, ...],
        source_state: bytes,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("resolver causality trace plan is factory-minted")
        irelative = tuple(
            row for row in rows
            if row.word.selector.resolver_family == "irelative_addend"
        )
        groups = {
            (
                row.word.selector.resolver.object_index,
                row.word.selector.resolver.virtual_address,
            ): row.irelative_slots_for_resolver
            for row in irelative
        }
        values: dict[str, object] = {
            "terminal_immutability_sha256": source.result_sha256,
            "monitor_plan_sha256": source.monitor_plan_sha256,
            "rows": rows,
            "slot_count": len(rows),
            "irelative_count": len(irelative),
            "interposition_count": len(rows) - len(irelative),
            "unique_irelative_resolver_count": len(groups),
            "maximum_irelative_slots_per_resolver": max(groups.values()),
            "interposition_watchpoint_count": (
                EXPECTED_INTERPOSITION_WATCHPOINT_COUNT
            ),
            "maximum_concurrent_data_watchpoint_count": (
                EXPECTED_MAX_CONCURRENT_DATA_WATCHPOINT_COUNT
            ),
            "root_entry_software_breakpoint_count": (
                EXPECTED_ROOT_ENTRY_SOFTWARE_BREAKPOINT_COUNT
            ),
            "maximum_simultaneous_software_breakpoint_count": (
                len(groups) + EXPECTED_ROOT_ENTRY_SOFTWARE_BREAKPOINT_COUNT
            ),
            "maximum_resolver_branch_steps": EXPECTED_MAX_RESOLVER_BRANCH_STEPS,
            "plan_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "_source": source,
            "_source_state": source_state,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "plan_sha256", _sha(_DOMAIN + self._unsigned_bytes()))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "counts": [
                self.slot_count,
                self.irelative_count,
                self.interposition_count,
                self.unique_irelative_resolver_count,
                self.maximum_irelative_slots_per_resolver,
                self.interposition_watchpoint_count,
                self.maximum_concurrent_data_watchpoint_count,
                self.root_entry_software_breakpoint_count,
                self.maximum_simultaneous_software_breakpoint_count,
                self.maximum_resolver_branch_steps,
            ],
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS)
            },
            "monitor_plan_sha256": self.monitor_plan_sha256,
            "rows": [row.canonical_payload() for row in self.rows],
            "schema_version": self.schema_version,
            "terminal_immutability_sha256": self.terminal_immutability_sha256,
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def canonical_bytes(self) -> bytes:
        source_state = self._source.canonical_bytes()
        if (
            not hmac.compare_digest(source_state, self._source_state)
            or not self._fast_validate()
        ):
            _fail("resolver causality trace plan is stale or forged")
        return self._state_bytes()

    def _fast_validate(self) -> bool:
        """Validate this process-local mint without rewalking G6H."""

        try:
            rows = _derive_rows(self._source)
        except (MissingRipResolverCausalityPlanError, AttributeError, TypeError):
            return False
        return bool(
            type(self) is MissingRipResolverCausalityTracePlan
            and self._source._fast_validate()
            and hmac.compare_digest(
                self._source._state_bytes(), self._source_state
            )
            and rows == self.rows
            and self.slot_count == EXPECTED_SLOT_COUNT
            and self.irelative_count == EXPECTED_IRELATIVE_COUNT
            and self.interposition_count == EXPECTED_INTERPOSITION_COUNT
            and self.unique_irelative_resolver_count
            == EXPECTED_UNIQUE_IRELATIVE_RESOLVER_COUNT
            and self.maximum_irelative_slots_per_resolver
            == EXPECTED_MAX_IRELATIVE_SLOTS_PER_RESOLVER
            and self.interposition_watchpoint_count
            == EXPECTED_INTERPOSITION_WATCHPOINT_COUNT
            and self.maximum_concurrent_data_watchpoint_count
            == EXPECTED_MAX_CONCURRENT_DATA_WATCHPOINT_COUNT
            and self.root_entry_software_breakpoint_count
            == EXPECTED_ROOT_ENTRY_SOFTWARE_BREAKPOINT_COUNT
            and self.maximum_simultaneous_software_breakpoint_count
            == EXPECTED_MAX_SIMULTANEOUS_SOFTWARE_BREAKPOINT_COUNT
            and self.maximum_resolver_branch_steps
            == EXPECTED_MAX_RESOLVER_BRANCH_STEPS
            and self.plan_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
        )

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("MissingRipResolverCausalityTracePlan cannot be serialized")


def bind_missing_rip_resolver_causality_trace_plan(
    source: MissingRipResolverTerminalImmutabilityEvidence,
) -> MissingRipResolverCausalityTracePlan:
    """Partition the exact terminal rows without claiming causality."""

    if type(source) is not MissingRipResolverTerminalImmutabilityEvidence:
        raise TypeError("source must be exact resolver terminal immutability")
    source_state = source.canonical_bytes()
    rows = _derive_rows(source)
    result = MissingRipResolverCausalityTracePlan(
        _TOKEN, source, rows, source_state
    )
    result.canonical_bytes()
    return result


def _bind_from_validated_source(
    source: MissingRipResolverTerminalImmutabilityEvidence,
    source_state: bytes,
) -> MissingRipResolverCausalityTracePlan:
    """Internal fast path after the caller validated the exact source."""

    if (
        type(source) is not MissingRipResolverTerminalImmutabilityEvidence
        or type(source_state) is not bytes
        or not hmac.compare_digest(source_state, source._state_bytes())
        or not source._fast_validate()
    ):
        _fail("resolver causality validated source differs")
    rows = _derive_rows(source)
    result = MissingRipResolverCausalityTracePlan(
        _TOKEN, source, rows, source_state
    )
    if not result._fast_validate():
        _fail("resolver causality trace plan mint failed")
    return result


__all__ = [
    "BACKEND",
    "MissingRipResolverCausalityPlanError",
    "MissingRipResolverCausalityTracePlan",
    "ResolverCausalityTraceRow",
    "SCHEMA_VERSION",
    "bind_missing_rip_resolver_causality_trace_plan",
]

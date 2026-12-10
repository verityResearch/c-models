"""Live post-root immutability evidence for authenticated ordinary-PLT slots.

G6I9B consumes one exact G6I9A plan and the descriptor-bound confined
application anchors.  It accepts only a complete ordered transcript in which
every planned span changed from ``rw-p`` to ``r--p``, every slot retained its
stopped value, the decoder root was restored, and the held one-instruction
kill-all filter was installed last.  This remains non-authoritative evidence:
it emits no indirect-site rule and grants no graph, verifier, or rollout
authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import re
from typing import NoReturn

from .forward_edge_confined_application import (
    ConfinementApplicationRuntimeBinding,
    make_confinement_i4d0_bridge,
)
from .forward_edge_ordinary_plt_slot_protection import (
    OrdinaryPltSlotProtectionPlan,
    PROTECTION,
    SlotProtectionSpan,
)


SCHEMA_VERSION = 1
BACKEND = "ordinary-plt-post-root-slot-immutability-x86_64-v1"
MAX_SPANS = 4_096
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_DOMAIN = b"c-models-ordinary-plt-slot-immutability-v1\0"
_TOKEN = object()


class OrdinaryPltSlotImmutabilityError(RuntimeError):
    """The live ordinary-PLT protection transcript failed closed."""


def _fail(message: str) -> NoReturn:
    raise OrdinaryPltSlotImmutabilityError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


def _uint(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        _fail(f"{label} is not uint64")
    return value


def _canonical(payload: object) -> bytes:
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise OrdinaryPltSlotImmutabilityError(
            "ordinary PLT immutability evidence is not canonical JSON"
        ) from exc


def _kill_program_digest(
    runtime: ConfinementApplicationRuntimeBinding,
) -> str:
    bridge = make_confinement_i4d0_bridge(runtime._application_plan, runtime)
    return bridge.kill_all_program.digest()


@dataclass(frozen=True, slots=True)
class ProtectedSpanObservation:
    """One exact successful held-gadget ``mprotect(PROT_READ)`` excursion."""

    ordinal: int
    start: int
    end: int
    original_mapping_start: int
    original_mapping_end: int
    post_mapping_start: int
    post_mapping_end: int
    slot_addresses: tuple[int, ...]
    slot_values: tuple[int, ...]
    syscall_return: int
    before_permissions: str
    after_permissions: str

    def canonical_payload(self) -> list[object]:
        _uint(self.ordinal, "protection ordinal")
        for value, label in (
            (self.start, "protection start"),
            (self.end, "protection end"),
            (self.original_mapping_start, "original map start"),
            (self.original_mapping_end, "original map end"),
            (self.post_mapping_start, "post map start"),
            (self.post_mapping_end, "post map end"),
        ):
            _uint(value, label, positive=True)
        if (
            self.start >= self.end
            or self.original_mapping_start > self.start
            or self.end > self.original_mapping_end
            or self.post_mapping_start > self.start
            or self.end > self.post_mapping_end
            or type(self.slot_addresses) is not tuple
            or type(self.slot_values) is not tuple
            or not self.slot_addresses
            or len(self.slot_addresses) != len(self.slot_values)
            or self.slot_addresses != tuple(sorted(self.slot_addresses))
            or len(set(self.slot_addresses)) != len(self.slot_addresses)
            or any(
                _uint(address, "protected slot address", positive=True) < self.start
                or address + 8 > self.end
                for address in self.slot_addresses
            )
            or any(
                _uint(value, "protected slot value", positive=True) <= 0
                for value in self.slot_values
            )
            or type(self.syscall_return) is not int
            or self.syscall_return != 0
            or self.before_permissions != "rw-p"
            or self.after_permissions != PROTECTION
        ):
            _fail("ordinary PLT span observation is malformed")
        return [
            self.ordinal,
            self.start,
            self.end,
            self.original_mapping_start,
            self.original_mapping_end,
            self.post_mapping_start,
            self.post_mapping_end,
            list(self.slot_addresses),
            list(self.slot_values),
            self.syscall_return,
            self.before_permissions,
            self.after_permissions,
        ]


_TRUE_FLAGS = (
    "live_page_protection_observed",
    "every_planned_span_executed",
    "pre_protection_slot_values_revalidated",
    "post_protection_slot_values_revalidated",
    "post_protection_maps_read_only",
    "root_state_restored",
    "kill_all_filter_installed_last",
    "post_root_slot_immutability_bound",
)
_FALSE_FLAGS = (
    "natural_execution_history_bound",
    "runtime_history_bound",
    "independent_indirect_rules_complete",
    "complete_decoder_graph",
    "confinement_bound",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False)
class OrdinaryPltSlotImmutabilityEvidence:
    """Source-retaining complete live G6I9B result."""

    protection_plan_sha256: str
    runtime_binding_sha256: str
    session_sha256: str
    observations: tuple[ProtectedSpanObservation, ...]
    slot_count: int
    span_count: int
    root_tid: int
    root_rip: int
    root_rsp: int
    root_ssp: int
    seccomp_filter_count_before: int
    seccomp_filter_count_after: int
    kill_all_program_sha256: str
    result_sha256: str
    schema_version: int
    backend: str
    live_page_protection_observed: bool
    every_planned_span_executed: bool
    pre_protection_slot_values_revalidated: bool
    post_protection_slot_values_revalidated: bool
    post_protection_maps_read_only: bool
    root_state_restored: bool
    kill_all_filter_installed_last: bool
    post_root_slot_immutability_bound: bool
    natural_execution_history_bound: bool
    runtime_history_bound: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: OrdinaryPltSlotProtectionPlan = field(repr=False, compare=False)
    _runtime: ConfinementApplicationRuntimeBinding = field(
        repr=False, compare=False
    )
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        plan: OrdinaryPltSlotProtectionPlan,
        runtime: ConfinementApplicationRuntimeBinding,
        session_sha256: str,
        observations: tuple[ProtectedSpanObservation, ...],
        root_tid: int,
        root_rip: int,
        root_rsp: int,
        root_ssp: int,
        seccomp_filter_count_before: int,
        seccomp_filter_count_after: int,
        source_states: tuple[bytes, bytes],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("OrdinaryPltSlotImmutabilityEvidence is factory-minted")
        values: dict[str, object] = {
            "protection_plan_sha256": plan.plan_sha256,
            "runtime_binding_sha256": runtime.binding_sha256,
            "session_sha256": session_sha256,
            "observations": observations,
            "slot_count": plan.slot_count,
            "span_count": len(observations),
            "root_tid": root_tid,
            "root_rip": root_rip,
            "root_rsp": root_rsp,
            "root_ssp": root_ssp,
            "seccomp_filter_count_before": seccomp_filter_count_before,
            "seccomp_filter_count_after": seccomp_filter_count_after,
            "kill_all_program_sha256": _kill_program_digest(runtime),
            "result_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_plan": plan,
            "_runtime": runtime,
            "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "result_sha256",
            _sha(_DOMAIN + self._unsigned_bytes()),
        )

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "kill_all_program_sha256": self.kill_all_program_sha256,
            "observations": [row.canonical_payload() for row in self.observations],
            "protection_plan_sha256": self.protection_plan_sha256,
            "root": [self.root_tid, self.root_rip, self.root_rsp, self.root_ssp],
            "runtime_binding_sha256": self.runtime_binding_sha256,
            "schema_version": self.schema_version,
            "seccomp_filter_counts": [
                self.seccomp_filter_count_before,
                self.seccomp_filter_count_after,
            ],
            "session_sha256": self.session_sha256,
            "slot_count": self.slot_count,
            "span_count": self.span_count,
        }
        if include_digest:
            payload["result_sha256"] = self.result_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def canonical_bytes(self) -> bytes:
        plan_state = self._plan.canonical_bytes()
        runtime_state = self._runtime.canonical_bytes()
        expected = _validate_transcript(self._plan, self.observations)
        for value, label in (
            (self.root_tid, "root tid"),
            (self.root_rip, "root rip"),
            (self.root_rsp, "root rsp"),
            (self.root_ssp, "root ssp"),
        ):
            _uint(value, label, positive=True)
        if (
            type(self) is not OrdinaryPltSlotImmutabilityEvidence
            or not hmac.compare_digest(plan_state, self._source_states[0])
            or not hmac.compare_digest(runtime_state, self._source_states[1])
            or self.protection_plan_sha256 != self._plan.plan_sha256
            or self.runtime_binding_sha256 != self._runtime.binding_sha256
            or self.observations != expected
            or self.slot_count != self._plan.slot_count
            or self.span_count != len(self._plan.spans)
            or self.seccomp_filter_count_before <= 0
            or self.seccomp_filter_count_after
            != self.seccomp_filter_count_before + 1
            or self.kill_all_program_sha256
            != _kill_program_digest(self._runtime)
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.result_sha256 != _sha(_DOMAIN + self._unsigned_bytes())
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
        ):
            _fail("ordinary PLT immutability evidence is stale or forged")
        return _canonical(self._payload(include_digest=True))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("OrdinaryPltSlotImmutabilityEvidence cannot be serialized")


def _validate_transcript(
    plan: OrdinaryPltSlotProtectionPlan,
    observations: tuple[ProtectedSpanObservation, ...],
) -> tuple[ProtectedSpanObservation, ...]:
    if (
        type(observations) is not tuple
        or not observations
        or len(observations) > MAX_SPANS
        or any(type(row) is not ProtectedSpanObservation for row in observations)
        or tuple(row.ordinal for row in observations)
        != tuple(range(len(observations)))
        or len(observations) != len(plan.spans)
    ):
        _fail("ordinary PLT live span transcript is incomplete")
    expected_slots = {
        address: value
        for page in plan.pages
        for address, value in (
            (slot.runtime_address, slot.expected_value) for slot in page.slots
        )
    }
    observed_slots: dict[int, int] = {}
    for span, row in zip(plan.spans, observations, strict=True):
        row.canonical_payload()
        span.canonical_payload()
        if (
            type(span) is not SlotProtectionSpan
            or row.start != span.start
            or row.end != span.end
            or row.original_mapping_start != span.mapping_start
            or row.original_mapping_end != span.mapping_end
        ):
            _fail("ordinary PLT live span differs from its exact plan")
        for address, value in zip(
            row.slot_addresses, row.slot_values, strict=True
        ):
            if address in observed_slots or expected_slots.get(address) != value:
                _fail("ordinary PLT live slot value differs or is duplicated")
            observed_slots[address] = value
    if observed_slots != expected_slots:
        _fail("ordinary PLT live transcript did not preserve every planned slot")
    return observations


def bind_ordinary_plt_slot_immutability(
    plan: OrdinaryPltSlotProtectionPlan,
    runtime: ConfinementApplicationRuntimeBinding,
    *,
    session_sha256: str,
    observations: tuple[ProtectedSpanObservation, ...],
    root_tid: int,
    root_rip: int,
    root_rsp: int,
    root_ssp: int,
    seccomp_filter_count_before: int,
    seccomp_filter_count_after: int,
) -> OrdinaryPltSlotImmutabilityEvidence:
    """Bind one complete live protection/filter transcript to exact sources."""

    if type(plan) is not OrdinaryPltSlotProtectionPlan:
        raise TypeError("plan must be one exact ordinary PLT protection plan")
    if type(runtime) is not ConfinementApplicationRuntimeBinding:
        raise TypeError("runtime must be one exact confinement runtime binding")
    plan_state = plan.canonical_bytes()
    runtime_state = runtime.canonical_bytes()
    _digest(session_sha256, "ordinary PLT immutability session")
    exact = _validate_transcript(plan, observations)
    result = OrdinaryPltSlotImmutabilityEvidence(
        _TOKEN,
        plan=plan,
        runtime=runtime,
        session_sha256=session_sha256,
        observations=exact,
        root_tid=root_tid,
        root_rip=root_rip,
        root_rsp=root_rsp,
        root_ssp=root_ssp,
        seccomp_filter_count_before=seccomp_filter_count_before,
        seccomp_filter_count_after=seccomp_filter_count_after,
        source_states=(plan_state, runtime_state),
    )
    result.canonical_bytes()
    return result


__all__ = [
    "BACKEND",
    "MAX_SPANS",
    "OrdinaryPltSlotImmutabilityError",
    "OrdinaryPltSlotImmutabilityEvidence",
    "ProtectedSpanObservation",
    "SCHEMA_VERSION",
    "bind_ordinary_plt_slot_immutability",
]

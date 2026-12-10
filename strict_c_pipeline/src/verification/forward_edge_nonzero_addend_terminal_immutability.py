"""Same-session terminal evidence for the eight G6I10M read-only slots."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import re
from typing import NoReturn

from . import forward_edge_ordinary_plt_slot_immutability as ordinary_module
from .forward_edge_nonzero_addend_rip_slot_plan import (
    NonzeroAddendRipSlotMonitorPlan,
)
from .forward_edge_nonzero_addend_terminal import (
    EXPECTED_SLOT_COUNT,
    NonzeroAddendTerminalMonitorPlan,
    NonzeroAddendTerminalMonitorWord,
)
from .forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
)


SCHEMA_VERSION = 1
BACKEND = "nonzero-addend-post-root-terminal-immutability-x86_64-v1"
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_UINT64_MAX = (1 << 64) - 1
_DOMAIN = b"c-models-nonzero-addend-terminal-immutability-v1\0"
_TOKEN = object()


class NonzeroAddendTerminalImmutabilityError(RuntimeError):
    """The G6I10N terminal transcript failed closed."""


def _fail(message: str) -> NoReturn:
    raise NonzeroAddendTerminalImmutabilityError(message)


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
        raise NonzeroAddendTerminalImmutabilityError(
            "nonzero-addend terminal evidence is not canonical JSON"
        ) from exc


@dataclass(frozen=True, order=True, slots=True)
class NonzeroAddendTerminalObservation:
    """One parent-side exact word/map read in the bound terminal session."""

    ordinal: int
    runtime_address: int
    expected_value: int
    mapping_start: int
    mapping_end: int
    permissions: str
    session_sha256: str
    phase: str

    def canonical_payload(self) -> list[object]:
        if (
            _uint(self.ordinal, "terminal observation ordinal") < 0
            or _uint(
                self.runtime_address,
                "terminal observation address",
                positive=True,
            )
            > _UINT64_MAX - 7
            or _uint(
                self.expected_value,
                "terminal observation value",
                positive=True,
            )
            <= 0
            or _uint(
                self.mapping_start,
                "terminal observation map start",
                positive=True,
            )
            > self.runtime_address
            or _uint(
                self.mapping_end,
                "terminal observation map end",
                positive=True,
            )
            < self.runtime_address + 8
            or self.permissions != "r--p"
            or self.phase not in {"pre", "post_kill_all"}
        ):
            _fail("nonzero-addend terminal observation is malformed")
        _digest(self.session_sha256, "terminal observation session")
        return [
            self.ordinal,
            self.runtime_address,
            self.expected_value,
            self.mapping_start,
            self.mapping_end,
            self.permissions,
            self.session_sha256,
            self.phase,
        ]


def _validate_observations(
    plan: NonzeroAddendTerminalMonitorPlan,
    observations: tuple[NonzeroAddendTerminalObservation, ...],
    *,
    phase: str,
    session_sha256: str,
) -> tuple[NonzeroAddendTerminalObservation, ...]:
    if (
        type(observations) is not tuple
        or len(observations) != EXPECTED_SLOT_COUNT
        or any(
            type(row) is not NonzeroAddendTerminalObservation
            for row in observations
        )
        or tuple(row.ordinal for row in observations)
        != tuple(range(EXPECTED_SLOT_COUNT))
    ):
        _fail("nonzero-addend terminal transcript is incomplete")
    for ordinal, (word, row) in enumerate(
        zip(plan.words, observations, strict=True)
    ):
        row.canonical_payload()
        if (
            type(word) is not NonzeroAddendTerminalMonitorWord
            or row.ordinal != ordinal
            or row.runtime_address != word.runtime_address
            or row.expected_value != word.expected_value
            or row.mapping_start != word.mapping_start
            or row.mapping_end != word.mapping_end
            or row.permissions != word.pre_permissions
            or row.session_sha256 != session_sha256
            or row.phase != phase
        ):
            _fail("nonzero-addend terminal observation differs from its plan")
    return observations


def _join_g6i10m(
    monitor: NonzeroAddendTerminalMonitorPlan,
    source: NonzeroAddendRipSlotMonitorPlan,
) -> None:
    if (
        type(source) is not NonzeroAddendRipSlotMonitorPlan
        or source._inventory is not monitor._inventory
        or source.selected_site_count != EXPECTED_SLOT_COUNT
        or source.terminal_pre_revalidation_observed is not False
        or source.terminal_post_revalidation_observed is not False
        or source.post_root_slot_immutability_bound is not False
        or source.independent_rules_emitted is not False
        or source.target_inference_performed is not False
    ):
        _fail("nonzero-addend terminal evidence crossed G6I10M lineage")
    source_words = {row.site: row for row in source.words}
    if len(source_words) != EXPECTED_SLOT_COUNT:
        _fail("current G6I10M selected words are incomplete")
    for word in monitor.words:
        selected = source_words.get(word.selector.site)
        selector = word.selector
        if (
            selected is None
            or selected.terminator != selector.terminator
            or selected.slot_virtual_address != selector.slot_virtual_address
            or selected.relocation_sha256 != selector.relocation_sha256
            or selected.relocation_record_sha256
            != selector.relocation_record_sha256
            or selected.relocation_addend != selector.relocation_addend
            or selected.symbol_name != selector.symbol_name
            or selected.symbol_version_name != selector.symbol_version_name
            or selected.target != selector.target
            or selected.target_file_offset != selector.target_file_offset
            or selected.target_window_size != selector.target_window_size
            or selected.target_window_sha256 != selector.target_window_sha256
            or selected.declared_relro_start != selector.declared_relro_start
            or selected.declared_relro_end != selector.declared_relro_end
            or selected.slot_runtime_address != word.runtime_address
            or selected.runtime_value != word.expected_value
            or selected.runtime_value_sha256 != word.expected_value_sha256
            or selected.root_map_start != word.mapping_start
            or selected.root_map_end != word.mapping_end
            or selected.root_map_permissions != word.pre_permissions
        ):
            _fail("current G6I10M word differs from terminal selector")


_TRUE_FLAGS = (
    "terminal_pre_revalidation_observed",
    "terminal_post_revalidation_observed",
    "post_root_slot_immutability_bound",
)
_FALSE_FLAGS = (
    "per_site_reachability_predecessor_bound",
    "independent_rules_emitted",
    "target_inference_performed",
    "registry_coverage_complete",
    "natural_history_bound",
    "global_history_bound",
    "gap_free_history",
    "independent_indirect_rules_complete",
    "boundary_reachability_complete",
    "exact_span_parity_bound",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False)
class NonzeroAddendTerminalImmutabilityEvidence:
    monitor_plan_sha256: str
    source_g6i10m_plan_sha256: str
    ordinary_immutability_sha256: str
    session_sha256: str
    monitored_slot_count: int
    pre_observations: tuple[NonzeroAddendTerminalObservation, ...]
    post_observations: tuple[NonzeroAddendTerminalObservation, ...]
    result_sha256: str
    schema_version: int
    backend: str
    terminal_pre_revalidation_observed: bool
    terminal_post_revalidation_observed: bool
    post_root_slot_immutability_bound: bool
    per_site_reachability_predecessor_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    registry_coverage_complete: bool
    natural_history_bound: bool
    global_history_bound: bool
    gap_free_history: bool
    independent_indirect_rules_complete: bool
    boundary_reachability_complete: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: NonzeroAddendTerminalMonitorPlan = field(repr=False, compare=False)
    _source: NonzeroAddendRipSlotMonitorPlan = field(repr=False, compare=False)
    _ordinary: OrdinaryPltSlotImmutabilityEvidence = field(
        repr=False,
        compare=False,
    )
    _source_states: tuple[bytes, bytes, bytes] = field(
        repr=False,
        compare=False,
    )

    def __init__(
        self,
        token: object,
        plan: NonzeroAddendTerminalMonitorPlan,
        source: NonzeroAddendRipSlotMonitorPlan,
        ordinary: OrdinaryPltSlotImmutabilityEvidence,
        *,
        monitored_slot_count: int,
        pre_observations: tuple[NonzeroAddendTerminalObservation, ...],
        post_observations: tuple[NonzeroAddendTerminalObservation, ...],
        source_states: tuple[bytes, bytes, bytes],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "NonzeroAddendTerminalImmutabilityEvidence is factory-minted"
            )
        values: dict[str, object] = {
            "monitor_plan_sha256": plan.plan_sha256,
            "source_g6i10m_plan_sha256": source.plan_sha256,
            "ordinary_immutability_sha256": ordinary.result_sha256,
            "session_sha256": ordinary.session_sha256,
            "monitored_slot_count": monitored_slot_count,
            "pre_observations": pre_observations,
            "post_observations": post_observations,
            "result_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_plan": plan,
            "_source": source,
            "_ordinary": ordinary,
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
            "monitor_plan_sha256": self.monitor_plan_sha256,
            "monitored_slot_count": self.monitored_slot_count,
            "ordinary_immutability_sha256": self.ordinary_immutability_sha256,
            "post_observations": [
                row.canonical_payload() for row in self.post_observations
            ],
            "pre_observations": [
                row.canonical_payload() for row in self.pre_observations
            ],
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_g6i10m_plan_sha256": self.source_g6i10m_plan_sha256,
        }
        if include_digest:
            payload["result_sha256"] = self.result_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is NonzeroAddendTerminalImmutabilityEvidence
            and type(self._source_states) is tuple
            and len(self._source_states) == 3
            and all(type(item) is bytes and bool(item) for item in self._source_states)
            and self._plan._fast_validate()
            and self.monitor_plan_sha256 == self._plan.plan_sha256
            and self.source_g6i10m_plan_sha256 == self._source.plan_sha256
            and self.ordinary_immutability_sha256 == self._ordinary.result_sha256
            and self.session_sha256 == self._ordinary.session_sha256
            and self.monitored_slot_count == EXPECTED_SLOT_COUNT
            and self.result_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and bool(state)
        )

    def canonical_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        plan_state = self._plan.canonical_bytes()
        source_state = self._source.canonical_bytes(deadline_monotonic)
        ordinary_state = self._ordinary.canonical_bytes()
        _join_g6i10m(self._plan, self._source)
        _validate_observations(
            self._plan,
            self.pre_observations,
            phase="pre",
            session_sha256=self.session_sha256,
        )
        _validate_observations(
            self._plan,
            self.post_observations,
            phase="post_kill_all",
            session_sha256=self.session_sha256,
        )
        if (
            not self._fast_validate()
            or not hmac.compare_digest(plan_state, self._source_states[0])
            or not hmac.compare_digest(source_state, self._source_states[1])
            or not hmac.compare_digest(ordinary_state, self._source_states[2])
            or self._plan._ordinary_plan is not self._ordinary._plan
            or self._source._inventory is not self._plan._inventory
            or self._ordinary.root_state_restored is not True
            or self._ordinary.kill_all_filter_installed_last is not True
            or self._ordinary.post_root_slot_immutability_bound is not True
        ):
            _fail("nonzero-addend terminal evidence is stale or forged")
        return self._state_bytes()

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "NonzeroAddendTerminalImmutabilityEvidence cannot be serialized"
        )


def _bind_validated(
    plan: NonzeroAddendTerminalMonitorPlan,
    source: NonzeroAddendRipSlotMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *,
    monitored_slot_count: int,
    pre_observations: tuple[NonzeroAddendTerminalObservation, ...],
    post_observations: tuple[NonzeroAddendTerminalObservation, ...],
    source_states: tuple[bytes, bytes, bytes],
) -> NonzeroAddendTerminalImmutabilityEvidence:
    if (
        type(plan) is not NonzeroAddendTerminalMonitorPlan
        or type(source) is not NonzeroAddendRipSlotMonitorPlan
        or type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence
        or type(monitored_slot_count) is not int
        or monitored_slot_count != EXPECTED_SLOT_COUNT
        or not plan._fast_validate()
    ):
        _fail("nonzero-addend terminal binding inputs differ")
    _join_g6i10m(plan, source)
    _validate_observations(
        plan,
        pre_observations,
        phase="pre",
        session_sha256=ordinary.session_sha256,
    )
    _validate_observations(
        plan,
        post_observations,
        phase="post_kill_all",
        session_sha256=ordinary.session_sha256,
    )
    if (
        plan._ordinary_plan is not ordinary._plan
        or ordinary.root_state_restored is not True
        or ordinary.kill_all_filter_installed_last is not True
        or ordinary.post_root_slot_immutability_bound is not True
    ):
        _fail("nonzero-addend terminal session lineage differs")
    result = NonzeroAddendTerminalImmutabilityEvidence(
        _TOKEN,
        plan,
        source,
        ordinary,
        monitored_slot_count=monitored_slot_count,
        pre_observations=pre_observations,
        post_observations=post_observations,
        source_states=source_states,
    )
    if not result._fast_validate():
        _fail("nonzero-addend terminal evidence mint failed")
    return result


def bind_nonzero_addend_terminal_immutability(
    plan: NonzeroAddendTerminalMonitorPlan,
    source: NonzeroAddendRipSlotMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *,
    monitored_slot_count: int,
    pre_observations: tuple[NonzeroAddendTerminalObservation, ...],
    post_observations: tuple[NonzeroAddendTerminalObservation, ...],
    deadline_monotonic: float | None = None,
) -> NonzeroAddendTerminalImmutabilityEvidence:
    """Bind exact pre and post-kill-all reads to current G6I10M and G6I9B."""

    states = (
        plan.canonical_bytes(),
        source.canonical_bytes(deadline_monotonic),
        ordinary.canonical_bytes(),
    )
    return _bind_validated(
        plan,
        source,
        ordinary,
        monitored_slot_count=monitored_slot_count,
        pre_observations=pre_observations,
        post_observations=post_observations,
        source_states=states,
    )


def _bind_from_validated_sources(
    plan: NonzeroAddendTerminalMonitorPlan,
    source: NonzeroAddendRipSlotMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *,
    monitored_slot_count: int,
    pre_observations: tuple[NonzeroAddendTerminalObservation, ...],
    post_observations: tuple[NonzeroAddendTerminalObservation, ...],
    plan_state: bytes,
    source_state: bytes,
    ordinary_state: bytes,
) -> NonzeroAddendTerminalImmutabilityEvidence:
    """Transport binder after all three exact sources were validated in-call."""

    if (
        type(plan_state) is not bytes
        or not hmac.compare_digest(plan_state, plan._state_bytes())
        or type(source_state) is not bytes
        or not hmac.compare_digest(source_state, source._state_bytes())
        or type(ordinary_state) is not bytes
        or not hmac.compare_digest(
            ordinary_state,
            ordinary_module._canonical(
                ordinary._payload(include_digest=True)
            ),
        )
    ):
        _fail("nonzero-addend validated source bytes differ")
    return _bind_validated(
        plan,
        source,
        ordinary,
        monitored_slot_count=monitored_slot_count,
        pre_observations=pre_observations,
        post_observations=post_observations,
        source_states=(plan_state, source_state, ordinary_state),
    )


__all__ = [
    "BACKEND",
    "NonzeroAddendTerminalImmutabilityError",
    "NonzeroAddendTerminalImmutabilityEvidence",
    "NonzeroAddendTerminalObservation",
    "SCHEMA_VERSION",
    "bind_nonzero_addend_terminal_immutability",
]

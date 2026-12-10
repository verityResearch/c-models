"""Terminal immutability evidence for the ten lazy JUMP_SLOT targets."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import re
import threading
from typing import NoReturn
import weakref

from .forward_edge_lazy_jump_slot_rule import (
    LazyJumpSlotLiveMonitorPlan,
    LazyJumpSlotMonitorPlan,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
    ProtectedSpanObservation,
)


SCHEMA_VERSION = 1
BACKEND = "lazy-jump-slot-terminal-immutability-x86_64-v1"
EXPECTED_SLOT_COUNT = 10
_DOMAIN = b"c-models-lazy-jump-slot-terminal-immutability-v1\0"
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class LazyJumpSlotTerminalImmutabilityError(RuntimeError):
    """The lazy JUMP_SLOT terminal transcript failed closed."""


def _fail(message: str) -> NoReturn:
    raise LazyJumpSlotTerminalImmutabilityError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


def _uint(value: object, label: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0) or value >= 1 << 64:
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
        raise LazyJumpSlotTerminalImmutabilityError(
            "lazy JUMP_SLOT terminal evidence is not canonical JSON"
        ) from exc


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)

    def release(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            current = _MINTS.get(key)
            if current is not None and current[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, release)
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("lazy JUMP_SLOT terminal mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(owner))
    return bool(
        retained is not None
        and retained[0]() is owner
        and retained[1] is witness
        and len(retained[2]) == len(sources)
        and all(
            left is right
            for left, right in zip(retained[2], sources, strict=True)
        )
        and hmac.compare_digest(retained[3], state)
    )


@dataclass(frozen=True, order=True, slots=True)
class LazyJumpSlotTerminalObservation:
    ordinal: int
    runtime_address: int
    observed_value: int
    target: ObjectRelativeLocation
    mapping_start: int
    mapping_end: int
    permissions: str
    session_sha256: str
    phase: str

    def canonical_payload(self) -> list[object]:
        ordinal = _uint(self.ordinal, "lazy terminal observation ordinal")
        address = _uint(
            self.runtime_address,
            "lazy terminal observation address",
            positive=True,
        )
        value = _uint(
            self.observed_value,
            "lazy terminal observation value",
            positive=True,
        )
        start = _uint(
            self.mapping_start,
            "lazy terminal observation map start",
            positive=True,
        )
        end = _uint(
            self.mapping_end,
            "lazy terminal observation map end",
            positive=True,
        )
        if (
            type(self.target) is not ObjectRelativeLocation
            or start > address
            or address + 8 > end
            or self.permissions not in ("rw-p", "r--p")
            or self.phase not in ("pre", "post_kill_all")
            or (
                self.phase == "pre"
                and self.permissions != "rw-p"
            )
            or (
                self.phase == "post_kill_all"
                and self.permissions != "r--p"
            )
        ):
            _fail("lazy JUMP_SLOT terminal observation is malformed")
        return [
            ordinal,
            address,
            value,
            self.target.canonical_payload(),
            start,
            end,
            self.permissions,
            _digest(self.session_sha256, "lazy terminal observation session"),
            self.phase,
        ]


_TRUE_FLAGS = (
    "every_selected_slot_pre_revalidated",
    "every_selected_slot_post_revalidated",
    "every_selected_slot_post_map_read_only",
    "every_current_target_unchanged",
    "existing_protected_span_retained",
    "no_extra_mprotect_executed",
    "root_state_restored",
    "kill_all_filter_installed_last",
    "post_root_slot_immutability_bound",
)
_FALSE_FLAGS = (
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


def _validate_transcript(
    live_plan: LazyJumpSlotLiveMonitorPlan,
    planning_plan: LazyJumpSlotMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    pre: tuple[LazyJumpSlotTerminalObservation, ...],
    post: tuple[LazyJumpSlotTerminalObservation, ...],
    extra_mprotect_call_count: int,
) -> tuple[int, int]:
    if (
        type(live_plan) is not LazyJumpSlotLiveMonitorPlan
        or type(planning_plan) is not LazyJumpSlotMonitorPlan
        or type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence
        or type(pre) is not tuple
        or type(post) is not tuple
        or len(pre) != EXPECTED_SLOT_COUNT
        or len(post) != EXPECTED_SLOT_COUNT
        or any(
            type(row) is not LazyJumpSlotTerminalObservation
            for row in (*pre, *post)
        )
        or tuple(row.ordinal for row in pre) != tuple(range(EXPECTED_SLOT_COUNT))
        or tuple(row.ordinal for row in post) != tuple(range(EXPECTED_SLOT_COUNT))
        or type(extra_mprotect_call_count) is not int
        or extra_mprotect_call_count != 0
        or live_plan.slot_count != EXPECTED_SLOT_COUNT
        or planning_plan.slot_count != EXPECTED_SLOT_COUNT
        or len(live_plan.words) != EXPECTED_SLOT_COUNT
        or planning_plan.words != live_plan.words
        or live_plan.extra_mprotect_call_count != 0
        or planning_plan.extra_mprotect_call_count != 0
        or planning_plan._g6i10m_plan._inventory is not live_plan._inventory
        or live_plan._ordinary_plan is not planning_plan._ordinary_plan
        or live_plan._ordinary_plan is not ordinary._plan
        or live_plan.existing_mprotect_call_count
        != ordinary._plan.mprotect_call_count
        or planning_plan.existing_mprotect_call_count
        != ordinary._plan.mprotect_call_count
        or ordinary.root_state_restored is not True
        or ordinary.kill_all_filter_installed_last is not True
        or ordinary.post_root_slot_immutability_bound is not True
    ):
        _fail("lazy JUMP_SLOT terminal sources or counts differ")
    spans = {
        (word.protection_start, word.protection_end)
        for word in live_plan.words
    }
    if len(spans) != 1:
        _fail("lazy JUMP_SLOT terminal plan lacks one exact protected span")
    span_start, span_end = next(iter(spans))
    matching = tuple(
        row
        for row in ordinary.observations
        if type(row) is ProtectedSpanObservation
        and row.start == span_start
        and row.end == span_end
    )
    if (
        len(matching) != 1
        or matching[0].syscall_return != 0
        or matching[0].before_permissions != "rw-p"
        or matching[0].after_permissions != "r--p"
    ):
        _fail("lazy JUMP_SLOT existing protected span was not observed")
    session = ordinary.session_sha256
    for ordinal, (word, before, after) in enumerate(
        zip(live_plan.words, pre, post, strict=True)
    ):
        before.canonical_payload()
        after.canonical_payload()
        if (
            before.ordinal != ordinal
            or after.ordinal != ordinal
            or before.phase != "pre"
            or after.phase != "post_kill_all"
            or before.session_sha256 != session
            or after.session_sha256 != session
            or before.runtime_address != word.runtime_address
            or after.runtime_address != word.runtime_address
            or before.observed_value != word.expected_value
            or after.observed_value != word.expected_value
            or before.observed_value <= 0
            or before.target != word.target
            or after.target != word.target
            or before.mapping_start != word.mapping_start
            or before.mapping_end != word.mapping_end
            or after.mapping_start > span_start
            or after.mapping_end < span_end
        ):
            _fail("lazy JUMP_SLOT terminal observation differs from its plan")
    return span_start, span_end


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LazyJumpSlotTerminalImmutabilityEvidence:
    live_plan_sha256: str
    planning_plan_sha256: str
    ordinary_immutability_sha256: str
    session_sha256: str
    pre_observations: tuple[LazyJumpSlotTerminalObservation, ...]
    post_observations: tuple[LazyJumpSlotTerminalObservation, ...]
    monitored_slot_count: int
    protected_span_start: int
    protected_span_end: int
    extra_mprotect_call_count: int
    result_sha256: str
    schema_version: int
    backend: str
    every_selected_slot_pre_revalidated: bool
    every_selected_slot_post_revalidated: bool
    every_selected_slot_post_map_read_only: bool
    every_current_target_unchanged: bool
    existing_protected_span_retained: bool
    no_extra_mprotect_executed: bool
    root_state_restored: bool
    kill_all_filter_installed_last: bool
    post_root_slot_immutability_bound: bool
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
    _live_plan: LazyJumpSlotLiveMonitorPlan = field(
        repr=False,
        compare=False,
    )
    _planning_plan: LazyJumpSlotMonitorPlan = field(
        repr=False,
        compare=False,
    )
    _ordinary: OrdinaryPltSlotImmutabilityEvidence = field(
        repr=False,
        compare=False,
    )
    _source_states: tuple[bytes, bytes, bytes] = field(
        repr=False,
        compare=False,
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        live_plan: LazyJumpSlotLiveMonitorPlan,
        planning_plan: LazyJumpSlotMonitorPlan,
        ordinary: OrdinaryPltSlotImmutabilityEvidence,
        pre: tuple[LazyJumpSlotTerminalObservation, ...],
        post: tuple[LazyJumpSlotTerminalObservation, ...],
        span: tuple[int, int],
        source_states: tuple[bytes, bytes, bytes],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("lazy JUMP_SLOT terminal evidence is factory-minted")
        values: dict[str, object] = {
            "live_plan_sha256": live_plan.plan_sha256,
            "planning_plan_sha256": planning_plan.plan_sha256,
            "ordinary_immutability_sha256": ordinary.result_sha256,
            "session_sha256": ordinary.session_sha256,
            "pre_observations": pre,
            "post_observations": post,
            "monitored_slot_count": len(pre),
            "protected_span_start": span[0],
            "protected_span_end": span[1],
            "extra_mprotect_call_count": 0,
            "result_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_live_plan": live_plan,
            "_planning_plan": planning_plan,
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
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "extra_mprotect_call_count": self.extra_mprotect_call_count,
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "live_plan_sha256": self.live_plan_sha256,
            "monitored_slot_count": self.monitored_slot_count,
            "ordinary_immutability_sha256": self.ordinary_immutability_sha256,
            "planning_plan_sha256": self.planning_plan_sha256,
            "post_observations": [
                row.canonical_payload() for row in self.post_observations
            ],
            "pre_observations": [
                row.canonical_payload() for row in self.pre_observations
            ],
            "protected_span": [
                self.protected_span_start,
                self.protected_span_end,
            ],
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
        }
        if include_digest:
            payload["result_sha256"] = self.result_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._live_plan,
            self._planning_plan,
            self._ordinary,
            self.pre_observations,
            self.post_observations,
            self._source_states,
            self.result_sha256,
            self._state,
        )

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is LazyJumpSlotTerminalImmutabilityEvidence
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.result_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
            and self._live_plan._ordinary_plan is self._ordinary._plan
            and self._planning_plan._ordinary_plan is self._ordinary._plan
            and self._planning_plan._g6i10m_plan._inventory
            is self._live_plan._inventory
            and self._planning_plan.words == self._live_plan.words
            and self.monitored_slot_count == EXPECTED_SLOT_COUNT
            and self.extra_mprotect_call_count == 0
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
        )

    def canonical_bytes(self) -> bytes:
        live_plan_state = self._live_plan.canonical_bytes()
        planning_plan_state = self._planning_plan.canonical_bytes()
        ordinary_state = self._ordinary.canonical_bytes()
        span = _validate_transcript(
            self._live_plan,
            self._planning_plan,
            self._ordinary,
            self.pre_observations,
            self.post_observations,
            self.extra_mprotect_call_count,
        )
        state = self._state_bytes()
        if (
            not self._fast_validate()
            or not hmac.compare_digest(
                live_plan_state,
                self._source_states[0],
            )
            or not hmac.compare_digest(
                planning_plan_state,
                self._source_states[1],
            )
            or not hmac.compare_digest(
                ordinary_state,
                self._source_states[2],
            )
            or span != (self.protected_span_start, self.protected_span_end)
            or self.live_plan_sha256 != self._live_plan.plan_sha256
            or self.planning_plan_sha256
            != self._planning_plan.plan_sha256
            or self.ordinary_immutability_sha256
            != self._ordinary.result_sha256
            or self.session_sha256 != self._ordinary.session_sha256
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
        ):
            _fail("lazy JUMP_SLOT terminal evidence is stale or forged")
        return state

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "LazyJumpSlotTerminalImmutabilityEvidence cannot be serialized"
        )


def bind_lazy_jump_slot_terminal_immutability(
    live_plan: LazyJumpSlotLiveMonitorPlan,
    planning_plan: LazyJumpSlotMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *,
    pre_observations: tuple[LazyJumpSlotTerminalObservation, ...],
    post_observations: tuple[LazyJumpSlotTerminalObservation, ...],
    extra_mprotect_call_count: int,
) -> LazyJumpSlotTerminalImmutabilityEvidence:
    """Bind the exact ten-slot terminal transcript to one live session."""

    if type(live_plan) is not LazyJumpSlotLiveMonitorPlan:
        raise TypeError("live_plan must be one exact live JUMP_SLOT plan")
    if type(planning_plan) is not LazyJumpSlotMonitorPlan:
        raise TypeError("planning_plan must be one exact G6I10M-bound plan")
    if type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence:
        raise TypeError("ordinary must be one exact terminal immutability result")
    live_plan_state = live_plan.canonical_bytes()
    planning_plan_state = planning_plan.canonical_bytes()
    ordinary_state = ordinary.canonical_bytes()
    span = _validate_transcript(
        live_plan,
        planning_plan,
        ordinary,
        pre_observations,
        post_observations,
        extra_mprotect_call_count,
    )
    result = LazyJumpSlotTerminalImmutabilityEvidence(
        _TOKEN,
        live_plan,
        planning_plan,
        ordinary,
        pre_observations,
        post_observations,
        span,
        (live_plan_state, planning_plan_state, ordinary_state),
    )
    if not result._fast_validate():
        _fail("lazy JUMP_SLOT terminal evidence failed local mint validation")
    result.canonical_bytes()
    return result


def _bind_lazy_jump_slot_terminal_immutability_from_validated_sources(
    live_plan: LazyJumpSlotLiveMonitorPlan,
    planning_plan: LazyJumpSlotMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *,
    live_plan_state: bytes,
    planning_plan_state: bytes,
    ordinary_state: bytes,
    pre_observations: tuple[LazyJumpSlotTerminalObservation, ...],
    post_observations: tuple[LazyJumpSlotTerminalObservation, ...],
    extra_mprotect_call_count: int,
) -> tuple[LazyJumpSlotTerminalImmutabilityEvidence, bytes]:
    """Bind one transcript from source bytes already deep-validated in-session."""

    if (
        type(live_plan) is not LazyJumpSlotLiveMonitorPlan
        or type(planning_plan) is not LazyJumpSlotMonitorPlan
        or type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence
        or type(live_plan_state) is not bytes
        or type(planning_plan_state) is not bytes
        or type(ordinary_state) is not bytes
    ):
        raise TypeError(
            "validated lazy JUMP_SLOT terminal sources have wrong exact types"
        )
    ordinary_local_state = _canonical(
        ordinary._payload(include_digest=True)
    )
    if (
        not live_plan._fast_validate()
        or not planning_plan._fast_validate()
        or not hmac.compare_digest(
            live_plan_state,
            live_plan._state_bytes(),
        )
        or not hmac.compare_digest(
            planning_plan_state,
            planning_plan._state_bytes(),
        )
        or not hmac.compare_digest(ordinary_state, ordinary_local_state)
        or live_plan._ordinary_plan is not ordinary._plan
        or planning_plan._ordinary_plan is not ordinary._plan
        or planning_plan._g6i10m_plan._inventory is not live_plan._inventory
        or ordinary.root_state_restored is not True
        or ordinary.kill_all_filter_installed_last is not True
        or ordinary.post_root_slot_immutability_bound is not True
    ):
        _fail("validated lazy JUMP_SLOT terminal source bytes differ")
    span = _validate_transcript(
        live_plan,
        planning_plan,
        ordinary,
        pre_observations,
        post_observations,
        extra_mprotect_call_count,
    )
    result = LazyJumpSlotTerminalImmutabilityEvidence(
        _TOKEN,
        live_plan,
        planning_plan,
        ordinary,
        pre_observations,
        post_observations,
        span,
        (live_plan_state, planning_plan_state, ordinary_state),
    )
    publication = result._state_bytes()
    if (
        not result._fast_validate()
        or not hmac.compare_digest(publication, result._state)
        or not hmac.compare_digest(
            live_plan_state,
            live_plan._state_bytes(),
        )
        or not hmac.compare_digest(
            planning_plan_state,
            planning_plan._state_bytes(),
        )
        or not hmac.compare_digest(
            ordinary_state,
            _canonical(ordinary._payload(include_digest=True)),
        )
    ):
        _fail("validated lazy JUMP_SLOT terminal evidence mint failed")
    return result, publication


__all__ = [
    "BACKEND",
    "EXPECTED_SLOT_COUNT",
    "LazyJumpSlotTerminalImmutabilityError",
    "LazyJumpSlotTerminalImmutabilityEvidence",
    "LazyJumpSlotTerminalObservation",
    "SCHEMA_VERSION",
    "bind_lazy_jump_slot_terminal_immutability",
]

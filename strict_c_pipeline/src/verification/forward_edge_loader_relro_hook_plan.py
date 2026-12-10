"""Exact same-root read plan for the five G6I10S loader RELRO hook slots.

This boundary turns the planning-only relocation-absent census into five
descriptor-held runtime reads.  It deliberately records no word value, target,
rule, or authority; those require a later live observation from the retained
tracee session.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NoReturn

from .forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from .forward_edge_lazy_jump_slot_terminal_immutability import (
    LazyJumpSlotTerminalImmutabilityEvidence,
)
from .forward_edge_relocation_absent_rip_census import (
    LOADER_RELRO_RUNTIME_HOOK,
    HeldInitializationWriteFingerprint,
    RelocationAbsentRipCensus,
    RelocationAbsentRipCensusRow,
)
from .forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
)

SCHEMA_VERSION = 3
BACKEND = "loader-relro-runtime-hook-static-asan-target-x86_64-v3"
EXPECTED_SITE_COUNT = 7
EXPECTED_SLOT_COUNT = 5
EXPECTED_INITIALIZER_WRITE_COUNT = 10
EXPECTED_SLOT_VIRTUAL_ADDRESSES = (227848, 227856, 227864, 227880, 227888)
EXPECTED_TARGET_OBJECT_INDEXES = (0, 0, 0, 3, 3)
_TARGET_OBJECT_INDEX_BY_SLOT = dict(
    zip(
        EXPECTED_SLOT_VIRTUAL_ADDRESSES,
        EXPECTED_TARGET_OBJECT_INDEXES,
        strict=True,
    )
)
_DOMAIN = b"c-models/g6i10s1/loader-relro-runtime-hook-static-asan-target/v3\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class LoaderRelroHookPlanError(RuntimeError):
    """The G6I10S1 loader-hook read plan is stale, malformed, or spliced."""


def _fail(message: str) -> NoReturn:
    raise LoaderRelroHookPlanError(message)


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise LoaderRelroHookPlanError(
            "loader RELRO hook plan is not canonical JSON"
        ) from exc


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)

    def release(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            retained = _MINTS.get(key)
            if retained is not None and retained[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, release)
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("loader RELRO hook plan mint identity collided")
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
class LoaderRelroHookRead:
    slot: ObjectRelativeLocation
    runtime_address: int
    map_start: int
    map_end: int
    map_permissions: str
    sites: tuple[ObjectRelativeLocation, ...]
    terminators: tuple[str, ...]
    initialization_writes: tuple[HeldInitializationWriteFingerprint, ...]

    def __post_init__(self) -> None:
        if (
            type(self.slot) is not ObjectRelativeLocation
            or self.slot.object_index != 1
            or type(self.runtime_address) is not int
            or not 0 < self.runtime_address < 1 << 64
            or type(self.map_start) is not int
            or type(self.map_end) is not int
            or not self.map_start
            <= self.runtime_address
            < self.runtime_address + 8
            <= self.map_end
            or self.map_permissions != "r--p"
            or type(self.sites) is not tuple
            or not self.sites
            or any(type(site) is not ObjectRelativeLocation for site in self.sites)
            or len(set(self.sites)) != len(self.sites)
            or tuple(sorted(self.sites)) != self.sites
            or type(self.terminators) is not tuple
            or len(self.terminators) != len(self.sites)
            or any(term != "call_indirect" for term in self.terminators)
            or type(self.initialization_writes) is not tuple
            or len(self.initialization_writes) != 2
            or any(
                type(write) is not HeldInitializationWriteFingerprint
                or write.object_index != self.slot.object_index
                or write.destination_slot_virtual_address
                != self.slot.virtual_address
                for write in self.initialization_writes
            )
            or tuple(sorted(self.initialization_writes))
            != self.initialization_writes
        ):
            raise ValueError("loader RELRO hook read is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "initialization_writes": [
                write.canonical_payload() for write in self.initialization_writes
            ],
            "map": [self.map_start, self.map_end, self.map_permissions],
            "runtime_address": self.runtime_address,
            "sites": [site.canonical_payload() for site in self.sites],
            "slot": self.slot.canonical_payload(),
            "terminators": list(self.terminators),
        }


@dataclass(frozen=True, order=True, slots=True)
class LoaderRelroHookRootWord:
    slot_virtual_address: int
    runtime_address: int
    runtime_value: int
    runtime_value_sha256: str
    map_start: int
    map_end: int
    map_permissions: str

    def __post_init__(self) -> None:
        if (
            self.slot_virtual_address not in EXPECTED_SLOT_VIRTUAL_ADDRESSES
            or type(self.runtime_address) is not int
            or not 0 < self.runtime_address < 1 << 64
            or type(self.runtime_value) is not int
            or not 0 < self.runtime_value < 1 << 64
            or self.runtime_value_sha256
            != _sha(self.runtime_value.to_bytes(8, "little"))
            or type(self.map_start) is not int
            or type(self.map_end) is not int
            or not self.map_start
            <= self.runtime_address
            < self.runtime_address + 8
            <= self.map_end
            or self.map_permissions != "r--p"
        ):
            raise ValueError("loader RELRO root word is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "map": [self.map_start, self.map_end, self.map_permissions],
            "runtime_address": self.runtime_address,
            "runtime_value": self.runtime_value,
            "runtime_value_sha256": self.runtime_value_sha256,
            "slot_virtual_address": self.slot_virtual_address,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LoaderRelroHookRootObservation:
    runtime_object_seal_sha256: str
    phase: str
    words: tuple[LoaderRelroHookRootWord, ...]
    word_count: int
    schema_version: int
    backend: str
    observation_sha256: str
    runtime_words_observed: bool
    runtime_targets_bound: bool
    initializer_branch_observed: bool
    independent_rules_emitted: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _root_seal: RuntimeObjectSeal = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        root_seal: RuntimeObjectSeal,
        phase: str,
        words: tuple[LoaderRelroHookRootWord, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LoaderRelroHookRootObservation is factory-minted")
        values: dict[str, object] = {
            "runtime_object_seal_sha256": root_seal.seal_sha256,
            "phase": phase,
            "words": words,
            "word_count": len(words),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "observation_sha256": "",
            "runtime_words_observed": True,
            "runtime_targets_bound": False,
            "initializer_branch_observed": False,
            "independent_rules_emitted": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_root_seal": root_seal,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        unsigned = _canonical(self.canonical_payload(
            validate=False,
            include_digest=False,
        ))
        object.__setattr__(
            self,
            "observation_sha256",
            _sha(_DOMAIN + b"root-observation\0" + unsigned),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _sources(self) -> tuple[object, ...]:
        return (self._root_seal, self.words, self._state)

    def canonical_payload(
        self,
        *,
        validate: bool = True,
        include_digest: bool = True,
    ) -> dict[str, object]:
        if (
            type(self.words) is not tuple
            or len(self.words) != EXPECTED_SLOT_COUNT
            or any(type(word) is not LoaderRelroHookRootWord for word in self.words)
            or tuple(word.slot_virtual_address for word in self.words)
            != EXPECTED_SLOT_VIRTUAL_ADDRESSES
            or self.word_count != EXPECTED_SLOT_COUNT
            or self.phase not in {"root", "post_kill_all"}
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.runtime_words_observed is not True
            or self.runtime_targets_bound is not False
            or self.initializer_branch_observed is not False
            or self.independent_rules_emitted is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
            or self.non_authoritative is not True
        ):
            _fail("loader RELRO root observation is malformed")
        payload = {
            "backend": self.backend,
            "flags": {
                "independent_rules_emitted": self.independent_rules_emitted,
                "initializer_branch_observed": self.initializer_branch_observed,
                "non_authoritative": self.non_authoritative,
                "rollout_authority": self.rollout_authority,
                "runtime_targets_bound": self.runtime_targets_bound,
                "runtime_words_observed": self.runtime_words_observed,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "phase": self.phase,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "word_count": self.word_count,
            "words": [word.canonical_payload() for word in self.words],
        }
        expected = _sha(
            _DOMAIN + b"root-observation\0" + _canonical(payload)
        )
        if include_digest:
            payload["observation_sha256"] = self.observation_sha256
        if validate:
            state = _canonical(payload)
            if (
                self._root_seal.canonical_bytes() == b""
                or self.runtime_object_seal_sha256
                != self._root_seal.seal_sha256
                or self.observation_sha256 != expected
                or not _current(
                    self,
                    self._witness,
                    self._sources(),
                    state,
                )
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("loader RELRO root observation is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LoaderRelroHookPostFilterProof:
    """Proof that the held parent revalidated all five root words."""

    source_root_observation_sha256: str
    runtime_object_seal_sha256: str
    session_sha256: str
    monitored_word_count: int
    combined_monitor_word_count: int
    protocol_version: str
    schema_version: int
    backend: str
    proof_sha256: str
    post_root_words_revalidated: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _root_observation: LoaderRelroHookRootObservation = field(repr=False)
    _source_state: bytes = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        root_observation: LoaderRelroHookRootObservation,
        session_sha256: str,
        combined_monitor_word_count: int,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LoaderRelroHookPostFilterProof is factory-minted")
        values: dict[str, object] = {
            "source_root_observation_sha256": root_observation.observation_sha256,
            "runtime_object_seal_sha256": (
                root_observation.runtime_object_seal_sha256
            ),
            "session_sha256": session_sha256,
            "monitored_word_count": EXPECTED_SLOT_COUNT,
            "combined_monitor_word_count": combined_monitor_word_count,
            "protocol_version": "v5d9k",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "proof_sha256": "",
            "post_root_words_revalidated": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_root_observation": root_observation,
            "_source_state": root_observation.canonical_bytes(),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "proof_sha256",
            _sha(_DOMAIN + b"post-filter-proof\0" + self._unsigned_bytes()),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _sources(self) -> tuple[object, ...]:
        return (self._root_observation, self._source_state, self._state)

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def canonical_payload(
        self,
        *,
        validate: bool = True,
        include_digest: bool = True,
    ) -> dict[str, object]:
        payload = {
            "backend": self.backend,
            "combined_monitor_word_count": self.combined_monitor_word_count,
            "flags": {
                "non_authoritative": self.non_authoritative,
                "post_root_words_revalidated": self.post_root_words_revalidated,
                "rollout_authority": self.rollout_authority,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "monitored_word_count": self.monitored_word_count,
            "protocol_version": self.protocol_version,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_root_observation_sha256": (
                self.source_root_observation_sha256
            ),
        }
        if include_digest:
            payload["proof_sha256"] = self.proof_sha256
        if validate:
            state = _canonical(payload)
            if (
                self._root_observation.phase != "root"
                or self._root_observation.canonical_bytes() != self._source_state
                or self.source_root_observation_sha256
                != self._root_observation.observation_sha256
                or self.runtime_object_seal_sha256
                != self._root_observation.runtime_object_seal_sha256
                or self.monitored_word_count != EXPECTED_SLOT_COUNT
                or self.combined_monitor_word_count != EXPECTED_SLOT_COUNT + 1
                or self.protocol_version != "v5d9k"
                or len(self.session_sha256) != 64
                or any(
                    char not in "0123456789abcdef"
                    for char in self.session_sha256
                )
                or self.schema_version != SCHEMA_VERSION
                or self.backend != BACKEND
                or self.post_root_words_revalidated is not True
                or any(
                    getattr(self, name) is not False
                    for name in (
                        "verifier_authority",
                        "rollout_authority",
                        "test_evolution_authority",
                    )
                )
                or self.non_authoritative is not True
                or self.proof_sha256
                != _sha(
                    _DOMAIN + b"post-filter-proof\0" + self._unsigned_bytes()
                )
                or not _current(self, self._witness, self._sources(), state)
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("loader RELRO post-filter proof is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LoaderRelroHookPostFilterProof cannot be serialized")


def _mint_loader_relro_hook_post_filter_proof(
    root_observation: LoaderRelroHookRootObservation,
    *,
    session_sha256: str,
    combined_monitor_word_count: int,
) -> LoaderRelroHookPostFilterProof:
    """Mint after the v5d9k parent emitted its authenticated post frame."""
    if type(root_observation) is not LoaderRelroHookRootObservation:
        raise TypeError("root_observation must be one exact loader observation")
    source_state = root_observation.canonical_bytes()
    result = LoaderRelroHookPostFilterProof(
        _TOKEN,
        root_observation,
        session_sha256,
        combined_monitor_word_count,
    )
    result.canonical_bytes()
    if root_observation.canonical_bytes() != source_state:
        _fail("loader RELRO root observation changed during proof mint")
    return result


@dataclass(frozen=True, order=True, slots=True)
class LoaderRelroHookBoundTarget:
    slot: ObjectRelativeLocation
    runtime_address: int
    runtime_value: int
    runtime_value_sha256: str
    target: ObjectRelativeLocation
    target_file_offset: int
    target_window_size: int
    target_window_sha256: str
    sites: tuple[ObjectRelativeLocation, ...]
    terminators: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            type(self.slot) is not ObjectRelativeLocation
            or self.slot.object_index != 1
            or self.slot.virtual_address
            not in EXPECTED_SLOT_VIRTUAL_ADDRESSES
            or type(self.runtime_address) is not int
            or not 0 < self.runtime_address < 1 << 64
            or type(self.runtime_value) is not int
            or not 0 < self.runtime_value < 1 << 64
            or self.runtime_value_sha256
            != _sha(self.runtime_value.to_bytes(8, "little"))
            or type(self.target) is not ObjectRelativeLocation
            or self.target.object_index
            != _TARGET_OBJECT_INDEX_BY_SLOT.get(self.slot.virtual_address)
            or type(self.target_file_offset) is not int
            or self.target_file_offset < 0
            or type(self.target_window_size) is not int
            or not 1 <= self.target_window_size <= 32
            or type(self.target_window_sha256) is not str
            or len(self.target_window_sha256) != 64
            or type(self.sites) is not tuple
            or not self.sites
            or tuple(sorted(self.sites)) != self.sites
            or len(set(self.sites)) != len(self.sites)
            or type(self.terminators) is not tuple
            or len(self.terminators) != len(self.sites)
            or any(term != "call_indirect" for term in self.terminators)
        ):
            raise ValueError("loader RELRO bound target is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "runtime_address": self.runtime_address,
            "runtime_value": self.runtime_value,
            "runtime_value_sha256": self.runtime_value_sha256,
            "sites": [site.canonical_payload() for site in self.sites],
            "slot": self.slot.canonical_payload(),
            "target": self.target.canonical_payload(),
            "target_file_offset": self.target_file_offset,
            "target_window_sha256": self.target_window_sha256,
            "target_window_size": self.target_window_size,
            "terminators": list(self.terminators),
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LoaderRelroHookTargetBinding:
    source_plan_sha256: str
    source_observation_sha256: str
    runtime_object_seal_sha256: str
    session_sha256: str
    targets: tuple[LoaderRelroHookBoundTarget, ...]
    site_count: int
    slot_count: int
    schema_version: int
    backend: str
    binding_sha256: str
    runtime_words_observed: bool
    runtime_targets_bound: bool
    every_target_required_owner_executable: bool
    target_bytes_descriptor_bound: bool
    initializer_branch_observed: bool
    post_root_slot_immutability_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: LoaderRelroHookReadPlan = field(repr=False)
    _observation: LoaderRelroHookRootObservation = field(repr=False)
    _source_states: tuple[bytes, bytes] = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        plan: LoaderRelroHookReadPlan,
        observation: LoaderRelroHookRootObservation,
        source_states: tuple[bytes, bytes],
        targets: tuple[LoaderRelroHookBoundTarget, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LoaderRelroHookTargetBinding is factory-minted")
        values: dict[str, object] = {
            "source_plan_sha256": plan.plan_sha256,
            "source_observation_sha256": observation.observation_sha256,
            "runtime_object_seal_sha256": plan.runtime_object_seal_sha256,
            "session_sha256": plan.session_sha256,
            "targets": targets,
            "site_count": sum(len(row.sites) for row in targets),
            "slot_count": len(targets),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "binding_sha256": "",
            "runtime_words_observed": True,
            "runtime_targets_bound": True,
            "every_target_required_owner_executable": True,
            "target_bytes_descriptor_bound": True,
            "initializer_branch_observed": False,
            "post_root_slot_immutability_bound": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "independent_indirect_rules_complete": False,
            "complete_decoder_graph": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_plan": plan,
            "_observation": observation,
            "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "binding_sha256",
            _sha(_DOMAIN + b"target-binding\0" + self._unsigned_bytes()),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._plan,
            self._observation,
            self.targets,
            self._source_states,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def canonical_payload(
        self,
        *,
        validate: bool = True,
        include_digest: bool = True,
    ) -> dict[str, object]:
        payload = {
            "backend": self.backend,
            "counts": {"sites": self.site_count, "slots": self.slot_count},
            "flags": {
                "complete_decoder_graph": self.complete_decoder_graph,
                "confinement_complete": self.confinement_complete,
                "every_target_required_owner_executable": (
                    self.every_target_required_owner_executable
                ),
                "independent_indirect_rules_complete": (
                    self.independent_indirect_rules_complete
                ),
                "independent_rules_emitted": self.independent_rules_emitted,
                "initializer_branch_observed": self.initializer_branch_observed,
                "non_authoritative": self.non_authoritative,
                "post_root_slot_immutability_bound": (
                    self.post_root_slot_immutability_bound
                ),
                "rollout_authority": self.rollout_authority,
                "runtime_targets_bound": self.runtime_targets_bound,
                "runtime_words_observed": self.runtime_words_observed,
                "target_bytes_descriptor_bound": (
                    self.target_bytes_descriptor_bound
                ),
                "target_inference_performed": self.target_inference_performed,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_observation_sha256": self.source_observation_sha256,
            "source_plan_sha256": self.source_plan_sha256,
            "targets": [row.canonical_payload() for row in self.targets],
        }
        if include_digest:
            payload["binding_sha256"] = self.binding_sha256
        if validate:
            plan_state = self._plan.canonical_bytes()
            observation_state = self._observation.canonical_bytes()
            state = _canonical(payload)
            if (
                (plan_state, observation_state) != self._source_states
                or self.site_count != EXPECTED_SITE_COUNT
                or self.slot_count != EXPECTED_SLOT_COUNT
                or self.schema_version != SCHEMA_VERSION
                or self.backend != BACKEND
                or self.runtime_words_observed is not True
                or self.runtime_targets_bound is not True
                or self.every_target_required_owner_executable is not True
                or self.target_bytes_descriptor_bound is not True
                or self.initializer_branch_observed is not False
                or self.post_root_slot_immutability_bound is not False
                or self.independent_rules_emitted is not False
                or self.target_inference_performed is not False
                or self.verifier_authority is not False
                or self.rollout_authority is not False
                or self.test_evolution_authority is not False
                or self.non_authoritative is not True
                or self.binding_sha256
                != _sha(_DOMAIN + b"target-binding\0" + self._unsigned_bytes())
                or not _current(self, self._witness, self._sources(), state)
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("loader RELRO target binding is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LoaderRelroHookTargetBinding cannot be serialized")


def _mint_loader_relro_hook_targets(
    plan: LoaderRelroHookReadPlan,
    observation: LoaderRelroHookRootObservation,
    source_states: tuple[bytes, bytes],
) -> LoaderRelroHookTargetBinding:
    """Mint the exact static-ASan application/libc target partition."""

    root = plan._root_seal
    if (
        observation._root_seal is not root
        or observation.runtime_object_seal_sha256
        != plan.runtime_object_seal_sha256
        or observation.phase != "root"
        or tuple(read.runtime_address for read in plan.reads)
        != tuple(word.runtime_address for word in observation.words)
    ):
        _fail("loader RELRO plan and root observation differ")
    biases = dict(root.load_biases)
    held_by_index = {
        row.object_index: row
        for row in root.held_objects
        if type(row) is RuntimeHeldObject
    }
    if (
        tuple(sorted(held_by_index)) != (0, 1, 2, 3, 4)
        or any(type(biases.get(index)) is not int for index in (0, 3))
        or plan._census.retained_object_indexes != (0, 1, 3)
        or len(plan._census._object_bytes) != 3
        or tuple(row.object_index for row in plan._census._held_objects)
        != (0, 1, 3)
        or any(
            plan._census._held_objects[retained_index] is not held_by_index[index]
            for retained_index, index in enumerate((0, 1, 3))
        )
    ):
        _fail("loader RELRO target binding lacks held owner geometry")
    bytes_by_index = {
        index: plan._census._object_bytes[retained_index]
        for retained_index, index in enumerate((0, 1, 3))
    }
    targets: list[LoaderRelroHookBoundTarget] = []
    for ordinal, (read, word) in enumerate(
        zip(plan.reads, observation.words, strict=True)
    ):
        required_index = EXPECTED_TARGET_OBJECT_INDEXES[ordinal]
        required_bias = biases[required_index]
        required_held = held_by_index[required_index]
        required_bytes = bytes_by_index[required_index]
        value = word.runtime_value
        executable_maps = tuple(
            row
            for row in root.maps
            if type(row) is RuntimeObjectMap
            and row.device == required_held.device
            and row.inode == required_held.inode
            and row.permissions == "r-xp"
            and row.start <= value < row.end
        )
        if len(executable_maps) != 1:
            _fail(
                "loader RELRO hook target lacks one executable required-owner map"
            )
        target_map = executable_maps[0]
        if value < required_bias:
            _fail("loader RELRO hook target precedes required-owner bias")
        virtual_address = value - required_bias
        file_offset = target_map.file_offset + value - target_map.start
        writable_target_aliases = tuple(
            row
            for row in root.maps
            if type(row) is RuntimeObjectMap
            and row is not target_map
            and row.device == required_held.device
            and row.inode == required_held.inode
            and "w" in row.permissions
            and row.file_offset
            <= file_offset
            < row.file_offset + row.end - row.start
        )
        if (
            file_offset < 0
            or file_offset >= len(required_bytes)
            or virtual_address >= 1 << 64
            or writable_target_aliases
        ):
            _fail(
                "loader RELRO hook target exceeds or aliases held owner bytes"
            )
        window_size = min(16, len(required_bytes) - file_offset)
        window = required_bytes[file_offset : file_offset + window_size]
        targets.append(LoaderRelroHookBoundTarget(
            read.slot,
            read.runtime_address,
            value,
            word.runtime_value_sha256,
            ObjectRelativeLocation(required_index, virtual_address),
            file_offset,
            window_size,
            _sha(window),
            read.sites,
            read.terminators,
        ))
    exact = tuple(targets)
    if (
        len(exact) != EXPECTED_SLOT_COUNT
        or sum(len(row.sites) for row in exact) != EXPECTED_SITE_COUNT
        or len({row.target for row in exact}) < 1
    ):
        _fail("loader RELRO target binding is incomplete")
    result = LoaderRelroHookTargetBinding(
        _TOKEN,
        plan,
        observation,
        source_states,
        exact,
    )
    return result


def bind_loader_relro_hook_targets(
    plan: LoaderRelroHookReadPlan,
    observation: LoaderRelroHookRootObservation,
) -> LoaderRelroHookTargetBinding:
    """Bind loader-owned words to exact static-ASan application/libc targets."""
    if type(plan) is not LoaderRelroHookReadPlan:
        raise TypeError("plan must be one exact G6I10S1 read plan")
    if type(observation) is not LoaderRelroHookRootObservation:
        raise TypeError("observation must be one exact loader root observation")
    plan_state = plan.canonical_bytes()
    observation_state = observation.canonical_bytes()
    result = _mint_loader_relro_hook_targets(
        plan,
        observation,
        (plan_state, observation_state),
    )
    if (
        plan.canonical_bytes() != plan_state
        or observation.canonical_bytes() != observation_state
    ):
        _fail("loader RELRO target sources changed during immediate mint")
    return result


def _bind_loader_relro_hook_targets_from_validated_sources(
    plan: LoaderRelroHookReadPlan,
    observation: LoaderRelroHookRootObservation,
    *,
    plan_state: bytes,
    observation_state: bytes,
) -> tuple[LoaderRelroHookTargetBinding, bytes]:
    """Bind exact targets from source snapshots validated by one live audit."""

    if (
        type(plan) is not LoaderRelroHookReadPlan
        or type(observation) is not LoaderRelroHookRootObservation
        or type(plan_state) is not bytes
        or type(observation_state) is not bytes
    ):
        raise TypeError(
            "validated loader RELRO target sources have wrong exact types"
        )
    if (
        not plan._fast_validate()
        or not hmac.compare_digest(plan_state, plan._state)
        or not hmac.compare_digest(observation_state, observation._state)
        or not _current(
            observation,
            observation._witness,
            observation._sources(),
            observation._state,
        )
        or observation._root_seal is not plan._root_seal
    ):
        _fail(
            "validated loader RELRO target sources are stale or cross-spliced"
        )
    result = _mint_loader_relro_hook_targets(
        plan,
        observation,
        (plan_state, observation_state),
    )
    if (
        not plan._fast_validate()
        or not hmac.compare_digest(plan_state, plan._state)
        or not hmac.compare_digest(observation_state, observation._state)
        or not _current(
            observation,
            observation._witness,
            observation._sources(),
            observation._state,
        )
        or result._plan is not plan
        or result._observation is not observation
        or result._source_states != (plan_state, observation_state)
        or not _current(
            result,
            result._witness,
            result._sources(),
            result._state,
        )
    ):
        _fail("validated loader RELRO target sources changed during mint")
    return result, result._state


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LoaderRelroHookTerminalBinding:
    source_target_binding_sha256: str
    source_post_filter_proof_sha256: str
    source_lazy_terminal_sha256: str
    session_sha256: str
    targets: tuple[LoaderRelroHookBoundTarget, ...]
    site_count: int
    slot_count: int
    schema_version: int
    backend: str
    terminal_sha256: str
    runtime_words_observed: bool
    runtime_targets_bound: bool
    post_root_words_revalidated: bool
    post_root_slot_immutability_bound: bool
    no_extra_mprotect_executed: bool
    initializer_branch_observed: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _binding: LoaderRelroHookTargetBinding = field(repr=False)
    _post_filter_proof: LoaderRelroHookPostFilterProof = field(repr=False)
    _lazy_terminal: LazyJumpSlotTerminalImmutabilityEvidence = field(repr=False)
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        binding: LoaderRelroHookTargetBinding,
        post_filter_proof: LoaderRelroHookPostFilterProof,
        lazy_terminal: LazyJumpSlotTerminalImmutabilityEvidence,
        source_states: tuple[bytes, bytes, bytes],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LoaderRelroHookTerminalBinding is factory-minted")
        values: dict[str, object] = {
            "source_target_binding_sha256": binding.binding_sha256,
            "source_post_filter_proof_sha256": post_filter_proof.proof_sha256,
            "source_lazy_terminal_sha256": lazy_terminal.result_sha256,
            "session_sha256": binding.session_sha256,
            "targets": binding.targets,
            "site_count": binding.site_count,
            "slot_count": binding.slot_count,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "terminal_sha256": "",
            "runtime_words_observed": True,
            "runtime_targets_bound": True,
            "post_root_words_revalidated": True,
            "post_root_slot_immutability_bound": True,
            "no_extra_mprotect_executed": True,
            "initializer_branch_observed": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "independent_indirect_rules_complete": False,
            "complete_decoder_graph": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_binding": binding,
            "_post_filter_proof": post_filter_proof,
            "_lazy_terminal": lazy_terminal,
            "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "terminal_sha256",
            _sha(_DOMAIN + b"terminal-binding\0" + self._unsigned_bytes()),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._binding,
            self._post_filter_proof,
            self._lazy_terminal,
            self.targets,
            self._source_states,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def canonical_payload(
        self,
        *,
        validate: bool = True,
        include_digest: bool = True,
    ) -> dict[str, object]:
        flag_names = (
            "runtime_words_observed",
            "runtime_targets_bound",
            "post_root_words_revalidated",
            "post_root_slot_immutability_bound",
            "no_extra_mprotect_executed",
            "initializer_branch_observed",
            "independent_rules_emitted",
            "target_inference_performed",
            "independent_indirect_rules_complete",
            "complete_decoder_graph",
            "confinement_complete",
            "verifier_authority",
            "rollout_authority",
            "test_evolution_authority",
            "non_authoritative",
        )
        payload = {
            "backend": self.backend,
            "counts": {"sites": self.site_count, "slots": self.slot_count},
            "flags": {name: getattr(self, name) for name in flag_names},
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_lazy_terminal_sha256": self.source_lazy_terminal_sha256,
            "source_target_binding_sha256": (
                self.source_target_binding_sha256
            ),
            "source_post_filter_proof_sha256": (
                self.source_post_filter_proof_sha256
            ),
            "targets": [row.canonical_payload() for row in self.targets],
        }
        if include_digest:
            payload["terminal_sha256"] = self.terminal_sha256
        if validate:
            states = (
                self._binding.canonical_bytes(),
                self._post_filter_proof.canonical_bytes(),
                self._lazy_terminal.canonical_bytes(),
            )
            state = _canonical(payload)
            if (
                states != self._source_states
                or self.site_count != EXPECTED_SITE_COUNT
                or self.slot_count != EXPECTED_SLOT_COUNT
                or any(
                    getattr(self, name) is not True
                    for name in (
                        "runtime_words_observed",
                        "runtime_targets_bound",
                        "post_root_words_revalidated",
                        "post_root_slot_immutability_bound",
                        "no_extra_mprotect_executed",
                    )
                )
                or any(
                    getattr(self, name) is not False
                    for name in (
                        "initializer_branch_observed",
                        "independent_rules_emitted",
                        "target_inference_performed",
                        "independent_indirect_rules_complete",
                        "complete_decoder_graph",
                        "confinement_complete",
                        "verifier_authority",
                        "rollout_authority",
                        "test_evolution_authority",
                    )
                )
                or self.non_authoritative is not True
                or self.terminal_sha256
                != _sha(_DOMAIN + b"terminal-binding\0" + self._unsigned_bytes())
                or not _current(self, self._witness, self._sources(), state)
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("loader RELRO terminal binding is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LoaderRelroHookTerminalBinding cannot be serialized")


def bind_loader_relro_hook_terminal(
    binding: LoaderRelroHookTargetBinding,
    post_filter_proof: LoaderRelroHookPostFilterProof,
    lazy_terminal: LazyJumpSlotTerminalImmutabilityEvidence,
) -> LoaderRelroHookTerminalBinding:
    """Join held-parent word revalidation to the exact v5d9k terminal session."""
    if type(binding) is not LoaderRelroHookTargetBinding:
        raise TypeError("binding must be one exact loader target binding")
    if type(post_filter_proof) is not LoaderRelroHookPostFilterProof:
        raise TypeError("post_filter_proof must be one exact loader proof")
    if type(lazy_terminal) is not LazyJumpSlotTerminalImmutabilityEvidence:
        raise TypeError("lazy_terminal must be one exact v5d9j terminal result")
    states = (
        binding.canonical_bytes(),
        post_filter_proof.canonical_bytes(),
        lazy_terminal.canonical_bytes(),
    )
    if (
        post_filter_proof._root_observation is not binding._observation
        or post_filter_proof.runtime_object_seal_sha256
        != binding.runtime_object_seal_sha256
        or post_filter_proof.session_sha256 != binding.session_sha256
        or post_filter_proof.monitored_word_count != EXPECTED_SLOT_COUNT
        or post_filter_proof.combined_monitor_word_count
        != EXPECTED_SLOT_COUNT + 1
        or post_filter_proof.post_root_words_revalidated is not True
        or lazy_terminal.session_sha256 != binding.session_sha256
        or lazy_terminal.extra_mprotect_call_count != 0
        or lazy_terminal.no_extra_mprotect_executed is not True
        or lazy_terminal.post_root_slot_immutability_bound is not True
        or lazy_terminal.independent_rules_emitted is not False
        or lazy_terminal.verifier_authority is not False
        or lazy_terminal.rollout_authority is not False
        or lazy_terminal.test_evolution_authority is not False
    ):
        _fail("loader RELRO terminal sources differ or overclaim")
    result = LoaderRelroHookTerminalBinding(
        _TOKEN,
        binding,
        post_filter_proof,
        lazy_terminal,
        states,
    )
    if (
        binding.canonical_bytes() != states[0]
        or post_filter_proof.canonical_bytes() != states[1]
        or lazy_terminal.canonical_bytes() != states[2]
    ):
        _fail("loader RELRO terminal sources changed during immediate mint")
    return result


def _bind_loader_relro_hook_terminal_from_validated_sources(
    binding: LoaderRelroHookTargetBinding,
    post_filter_proof: LoaderRelroHookPostFilterProof,
    lazy_terminal: LazyJumpSlotTerminalImmutabilityEvidence,
    *,
    binding_state: bytes,
    post_filter_proof_state: bytes,
    lazy_terminal_state: bytes,
) -> tuple[LoaderRelroHookTerminalBinding, bytes]:
    """Join exact source snapshots already validated by one live audit."""

    if (
        type(binding) is not LoaderRelroHookTargetBinding
        or type(post_filter_proof) is not LoaderRelroHookPostFilterProof
        or type(lazy_terminal) is not LazyJumpSlotTerminalImmutabilityEvidence
        or type(binding_state) is not bytes
        or type(post_filter_proof_state) is not bytes
        or type(lazy_terminal_state) is not bytes
    ):
        raise TypeError(
            "validated loader RELRO terminal sources have wrong exact types"
        )
    if (
        not hmac.compare_digest(binding_state, binding._state)
        or not _current(
            binding,
            binding._witness,
            binding._sources(),
            binding._state,
        )
        or not hmac.compare_digest(
            post_filter_proof_state,
            post_filter_proof._state,
        )
        or not _current(
            post_filter_proof,
            post_filter_proof._witness,
            post_filter_proof._sources(),
            post_filter_proof._state,
        )
        or not lazy_terminal._fast_validate()
        or not hmac.compare_digest(
            lazy_terminal_state,
            lazy_terminal._state_bytes(),
        )
        or post_filter_proof._root_observation is not binding._observation
        or post_filter_proof.runtime_object_seal_sha256
        != binding.runtime_object_seal_sha256
        or post_filter_proof.session_sha256 != binding.session_sha256
        or post_filter_proof.monitored_word_count != EXPECTED_SLOT_COUNT
        or post_filter_proof.combined_monitor_word_count
        != EXPECTED_SLOT_COUNT + 1
        or post_filter_proof.post_root_words_revalidated is not True
        or lazy_terminal.session_sha256 != binding.session_sha256
        or lazy_terminal.extra_mprotect_call_count != 0
        or lazy_terminal.no_extra_mprotect_executed is not True
        or lazy_terminal.post_root_slot_immutability_bound is not True
        or lazy_terminal.independent_rules_emitted is not False
        or lazy_terminal.verifier_authority is not False
        or lazy_terminal.rollout_authority is not False
        or lazy_terminal.test_evolution_authority is not False
    ):
        _fail("validated loader RELRO terminal source bytes differ")
    result = LoaderRelroHookTerminalBinding(
        _TOKEN,
        binding,
        post_filter_proof,
        lazy_terminal,
        (binding_state, post_filter_proof_state, lazy_terminal_state),
    )
    publication = result._state
    if (
        not _current(
            result,
            result._witness,
            result._sources(),
            result._state,
        )
        or not hmac.compare_digest(
            publication,
            _canonical(result.canonical_payload(validate=False)),
        )
        or result.terminal_sha256
        != _sha(_DOMAIN + b"terminal-binding\0" + result._unsigned_bytes())
    ):
        _fail("validated loader RELRO terminal mint failed")
    return result, publication


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LoaderRelroHookRuleBinding:
    source_terminal_sha256: str
    session_sha256: str
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    rule_sha256s: tuple[str, ...]
    rule_count: int
    schema_version: int
    backend: str
    binding_sha256: str
    exact_terminal_immutability_retained: bool
    exact_static_writer_fingerprints_retained: bool
    every_site_target_bound: bool
    seven_local_rules_emitted: bool
    independent_rules_emitted: bool
    initializer_branch_observed: bool
    target_inference_performed: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _terminal: LoaderRelroHookTerminalBinding = field(repr=False)
    _source_state: bytes = field(repr=False)
    _rule_states: tuple[tuple[object, ...], ...] = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        terminal: LoaderRelroHookTerminalBinding,
        source_state: bytes,
        rules: tuple[IndirectSiteRule, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LoaderRelroHookRuleBinding is factory-minted")
        values: dict[str, object] = {
            "source_terminal_sha256": terminal.terminal_sha256,
            "session_sha256": terminal.session_sha256,
            "indirect_site_rules": rules,
            "rule_sha256s": tuple(rule.digest() for rule in rules),
            "rule_count": len(rules),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "binding_sha256": "",
            "exact_terminal_immutability_retained": True,
            "exact_static_writer_fingerprints_retained": True,
            "every_site_target_bound": True,
            "seven_local_rules_emitted": True,
            "independent_rules_emitted": True,
            "initializer_branch_observed": False,
            "target_inference_performed": False,
            "independent_indirect_rules_complete": False,
            "complete_decoder_graph": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_terminal": terminal,
            "_source_state": source_state,
            "_rule_states": tuple(_indirect_rule_state(rule) for rule in rules),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "binding_sha256",
            _sha(_DOMAIN + b"rule-binding\0" + self._unsigned_bytes()),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._terminal,
            self.indirect_site_rules,
            self.rule_sha256s,
            self._source_state,
            self._rule_states,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def canonical_payload(
        self,
        *,
        validate: bool = True,
        include_digest: bool = True,
    ) -> dict[str, object]:
        flag_names = (
            "exact_terminal_immutability_retained",
            "exact_static_writer_fingerprints_retained",
            "every_site_target_bound",
            "seven_local_rules_emitted",
            "independent_rules_emitted",
            "initializer_branch_observed",
            "target_inference_performed",
            "independent_indirect_rules_complete",
            "complete_decoder_graph",
            "confinement_complete",
            "verifier_authority",
            "rollout_authority",
            "test_evolution_authority",
            "non_authoritative",
        )
        payload = {
            "backend": self.backend,
            "flags": {name: getattr(self, name) for name in flag_names},
            "rule_count": self.rule_count,
            "rule_sha256s": list(self.rule_sha256s),
            "rules": [
                {
                    "allowed_targets": [
                        target.canonical_payload()
                        for target in rule.allowed_targets
                    ],
                    "authority_kind": rule.authority_kind,
                    "authority_pin_sha256": rule.authority_pin_sha256,
                    "authority_source_sha256": rule.authority_source_sha256,
                    "site": rule.site.canonical_payload(),
                    "terminator": rule.terminator,
                }
                for rule in self.indirect_site_rules
            ],
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_terminal_sha256": self.source_terminal_sha256,
        }
        if include_digest:
            payload["binding_sha256"] = self.binding_sha256
        if validate:
            source_state = self._terminal.canonical_bytes()
            rule_states = tuple(
                _indirect_rule_state(rule)
                for rule in self.indirect_site_rules
            )
            state = _canonical(payload)
            if (
                source_state != self._source_state
                or rule_states != self._rule_states
                or self.rule_count != EXPECTED_SITE_COUNT
                or len(set(self.rule_sha256s)) != EXPECTED_SITE_COUNT
                or any(
                    getattr(self, name) is not True
                    for name in (
                        "exact_terminal_immutability_retained",
                        "exact_static_writer_fingerprints_retained",
                        "every_site_target_bound",
                        "seven_local_rules_emitted",
                        "independent_rules_emitted",
                    )
                )
                or any(
                    getattr(self, name) is not False
                    for name in (
                        "initializer_branch_observed",
                        "target_inference_performed",
                        "independent_indirect_rules_complete",
                        "complete_decoder_graph",
                        "confinement_complete",
                        "verifier_authority",
                        "rollout_authority",
                        "test_evolution_authority",
                    )
                )
                or self.non_authoritative is not True
                or self.binding_sha256
                != _sha(_DOMAIN + b"rule-binding\0" + self._unsigned_bytes())
                or not _current(self, self._witness, self._sources(), state)
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("loader RELRO rule binding is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LoaderRelroHookRuleBinding cannot be serialized")


def _indirect_rule_state(rule: IndirectSiteRule) -> tuple[object, ...]:
    if type(rule) is not IndirectSiteRule:
        _fail("loader RELRO rule has inexact type")
    try:
        rule.__post_init__()
    except ValueError as exc:
        raise LoaderRelroHookPlanError(
            "loader RELRO rule is stale"
        ) from exc
    return (
        rule.site,
        rule.terminator,
        rule.allowed_targets,
        rule.authority_kind,
        rule.authority_source_sha256,
        rule.authority_pin_sha256,
    )


def bind_loader_relro_hook_rules(
    terminal: LoaderRelroHookTerminalBinding,
) -> LoaderRelroHookRuleBinding:
    """Mint seven exact local rules from immutable same-session loader words."""
    if type(terminal) is not LoaderRelroHookTerminalBinding:
        raise TypeError("terminal must be one exact loader terminal binding")
    source_state = terminal.canonical_bytes()
    evidence = {
        "session_sha256": terminal.session_sha256,
        "terminal_sha256": terminal.terminal_sha256,
        "targets": [
            {
                "sites": [site.canonical_payload() for site in row.sites],
                "slot": row.slot.canonical_payload(),
                "target": row.target.canonical_payload(),
                "target_window_sha256": row.target_window_sha256,
            }
            for row in terminal.targets
        ],
    }
    authority_source = _sha(
        _DOMAIN + b"rule-authority\0" + _canonical(evidence)
    )
    rules: list[IndirectSiteRule] = []
    for row in terminal.targets:
        for site, terminator in zip(
            row.sites,
            row.terminators,
            strict=True,
        ):
            targets = (row.target,)
            rules.append(IndirectSiteRule(
                site,
                terminator,
                targets,
                "independent_trusted",
                authority_source,
                derive_indirect_site_authority_pin(
                    authority_source_sha256=authority_source,
                    site=site,
                    terminator=terminator,
                    allowed_targets=targets,
                    authority_kind="independent_trusted",
                ),
            ))
    exact = tuple(sorted(rules))
    if (
        len(exact) != EXPECTED_SITE_COUNT
        or len({rule.site for rule in exact}) != EXPECTED_SITE_COUNT
        or len({rule.authority_pin_sha256 for rule in exact})
        != EXPECTED_SITE_COUNT
    ):
        _fail("loader RELRO rule derivation is incomplete")
    result = LoaderRelroHookRuleBinding(
        _TOKEN,
        terminal,
        source_state,
        exact,
    )
    if terminal.canonical_bytes() != source_state:
        _fail("loader RELRO terminal changed during rule mint")
    return result


def _bind_loader_relro_hook_rules_from_validated_terminal(
    terminal: LoaderRelroHookTerminalBinding,
    *,
    terminal_state: bytes,
) -> tuple[LoaderRelroHookRuleBinding, bytes]:
    """Mint rules from one terminal snapshot already validated in-session."""

    if (
        type(terminal) is not LoaderRelroHookTerminalBinding
        or type(terminal_state) is not bytes
    ):
        raise TypeError(
            "validated loader RELRO rule source has wrong exact types"
        )
    if (
        not hmac.compare_digest(terminal_state, terminal._state)
        or not _current(
            terminal,
            terminal._witness,
            terminal._sources(),
            terminal._state,
        )
    ):
        _fail("validated loader RELRO rule source bytes differ")
    evidence = {
        "session_sha256": terminal.session_sha256,
        "terminal_sha256": terminal.terminal_sha256,
        "targets": [
            {
                "sites": [site.canonical_payload() for site in row.sites],
                "slot": row.slot.canonical_payload(),
                "target": row.target.canonical_payload(),
                "target_window_sha256": row.target_window_sha256,
            }
            for row in terminal.targets
        ],
    }
    authority_source = _sha(
        _DOMAIN + b"rule-authority\0" + _canonical(evidence)
    )
    rules: list[IndirectSiteRule] = []
    for row in terminal.targets:
        for site, terminator in zip(
            row.sites,
            row.terminators,
            strict=True,
        ):
            targets = (row.target,)
            rules.append(IndirectSiteRule(
                site,
                terminator,
                targets,
                "independent_trusted",
                authority_source,
                derive_indirect_site_authority_pin(
                    authority_source_sha256=authority_source,
                    site=site,
                    terminator=terminator,
                    allowed_targets=targets,
                    authority_kind="independent_trusted",
                ),
            ))
    exact = tuple(sorted(rules))
    if (
        len(exact) != EXPECTED_SITE_COUNT
        or len({rule.site for rule in exact}) != EXPECTED_SITE_COUNT
        or len({rule.authority_pin_sha256 for rule in exact})
        != EXPECTED_SITE_COUNT
    ):
        _fail("validated loader RELRO rule derivation is incomplete")
    result = LoaderRelroHookRuleBinding(
        _TOKEN,
        terminal,
        terminal_state,
        exact,
    )
    publication = result._state
    if (
        not _current(
            result,
            result._witness,
            result._sources(),
            result._state,
        )
        or not hmac.compare_digest(
            publication,
            _canonical(result.canonical_payload(validate=False)),
        )
        or result.binding_sha256
        != _sha(_DOMAIN + b"rule-binding\0" + result._unsigned_bytes())
    ):
        _fail("validated loader RELRO rule mint failed")
    return result, publication


def capture_loader_relro_hook_root_words(
    root: RuntimeObjectSeal,
    read_memory: Callable[[int, int], bytes],
    *,
    phase: str = "root",
) -> LoaderRelroHookRootObservation:
    """Read the five exact loader words while the authenticated root is stopped."""
    if type(root) is not RuntimeObjectSeal:
        raise TypeError("root must be one exact RuntimeObjectSeal")
    if not callable(read_memory):
        raise TypeError("read_memory must be callable")
    if phase not in {"root", "post_kill_all"}:
        raise ValueError("phase must be root or post_kill_all")
    root.canonical_bytes()
    loader_bias = dict(root.load_biases).get(1)
    held = next(
        (
            row
            for row in root.held_objects
            if type(row) is RuntimeHeldObject and row.object_index == 1
        ),
        None,
    )
    if type(loader_bias) is not int or type(held) is not RuntimeHeldObject:
        _fail("loader root observation lacks exact held loader geometry")
    words: list[LoaderRelroHookRootWord] = []
    for slot in EXPECTED_SLOT_VIRTUAL_ADDRESSES:
        address = loader_bias + slot
        if not 0 < address < 1 << 64 or address + 8 > 1 << 64:
            _fail("loader root observation address overflows")
        root_map = _loader_map(root, held, address)
        try:
            raw = read_memory(address, 8)
        except Exception as exc:
            raise LoaderRelroHookPlanError(
                "loader root word read failed"
            ) from exc
        if type(raw) is not bytes or len(raw) != 8:
            _fail("loader root word read returned malformed bytes")
        value = int.from_bytes(raw, "little")
        if value == 0:
            _fail("loader root hook word is zero")
        words.append(LoaderRelroHookRootWord(
            slot,
            address,
            value,
            _sha(raw),
            root_map.start,
            root_map.end,
            root_map.permissions,
        ))
    exact = tuple(words)
    return LoaderRelroHookRootObservation(
        _TOKEN,
        root,
        phase,
        exact,
    )


_TRUE_FLAGS = (
    "exact_census_retained",
    "same_root_lineage_retained",
    "descriptor_held_loader_retained",
    "five_unique_runtime_reads_planned",
    "seven_sites_partitioned",
    "slots_root_read_only",
    "static_initializer_fingerprints_retained",
    "terminal_observation_required",
)
_FALSE_FLAGS = (
    "runtime_words_observed",
    "runtime_targets_bound",
    "initializer_branch_observed",
    "post_root_slot_immutability_bound",
    "independent_rules_emitted",
    "target_inference_performed",
    "independent_indirect_rules_complete",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LoaderRelroHookReadPlan:
    source_census_sha256: str
    runtime_object_seal_sha256: str
    session_sha256: str
    reads: tuple[LoaderRelroHookRead, ...]
    site_count: int
    slot_count: int
    initializer_write_count: int
    schema_version: int
    backend: str
    plan_sha256: str
    exact_census_retained: bool
    same_root_lineage_retained: bool
    descriptor_held_loader_retained: bool
    five_unique_runtime_reads_planned: bool
    seven_sites_partitioned: bool
    slots_root_read_only: bool
    static_initializer_fingerprints_retained: bool
    terminal_observation_required: bool
    runtime_words_observed: bool
    runtime_targets_bound: bool
    initializer_branch_observed: bool
    post_root_slot_immutability_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _census: RelocationAbsentRipCensus = field(repr=False)
    _root_seal: RuntimeObjectSeal = field(repr=False)
    _source_state: bytes = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        census: RelocationAbsentRipCensus,
        root_seal: RuntimeObjectSeal,
        source_state: bytes,
        session_sha256: str,
        reads: tuple[LoaderRelroHookRead, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LoaderRelroHookReadPlan is factory-minted")
        values: dict[str, object] = {
            "source_census_sha256": census.census_sha256,
            "runtime_object_seal_sha256": root_seal.seal_sha256,
            "session_sha256": session_sha256,
            "reads": reads,
            "site_count": sum(len(read.sites) for read in reads),
            "slot_count": len(reads),
            "initializer_write_count": sum(
                len(read.initialization_writes) for read in reads
            ),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "plan_sha256": "",
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_census": census,
            "_root_seal": root_seal,
            "_source_state": source_state,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "plan_sha256",
            _sha(_DOMAIN + self._unsigned_bytes()),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._census,
            self._root_seal,
            self.reads,
            self._source_state,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def _fast_validate(self) -> bool:
        return bool(
            type(self._census) is RelocationAbsentRipCensus
            and self._census._fast_validate()
            and self._local_validate()
        )

    def _local_validate(self) -> bool:
        """Validate this mint without recursively walking its bound census."""
        try:
            state = _canonical(self.canonical_payload(validate=False))
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is LoaderRelroHookReadPlan
            and type(self._census) is RelocationAbsentRipCensus
            and type(self._source_state) is bytes
            and hmac.compare_digest(self._source_state, self._census._state)
            and self.runtime_object_seal_sha256 == self._root_seal.seal_sha256
            and self.site_count == EXPECTED_SITE_COUNT
            and self.slot_count == EXPECTED_SLOT_COUNT
            and self.initializer_write_count == EXPECTED_INITIALIZER_WRITE_COUNT
            and self.plan_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
        )

    def canonical_payload(
        self,
        *,
        validate: bool = True,
        include_digest: bool = True,
    ) -> dict[str, object]:
        payload = {
            "backend": self.backend,
            "counts": {
                "initializer_writes": self.initializer_write_count,
                "sites": self.site_count,
                "slots": self.slot_count,
            },
            "flags": {
                **{name: getattr(self, name) for name in _TRUE_FLAGS},
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
                "non_authoritative": self.non_authoritative,
            },
            "reads": [read.canonical_payload() for read in self.reads],
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_census_sha256": self.source_census_sha256,
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        if validate:
            try:
                source_state = self._census.canonical_bytes()
                root_state = self._root_seal.canonical_bytes()
                state = _canonical(payload)
            except (AttributeError, TypeError, ValueError) as exc:
                raise LoaderRelroHookPlanError(
                    "loader RELRO hook plan source is stale"
                ) from exc
            if (
                source_state != self._source_state
                or not root_state
                or not self._fast_validate()
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("loader RELRO hook plan is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LoaderRelroHookReadPlan cannot be serialized")


def _loader_map(
    root: RuntimeObjectSeal,
    held: RuntimeHeldObject,
    address: int,
) -> RuntimeObjectMap:
    matches = tuple(
        row
        for row in root.maps
        if type(row) is RuntimeObjectMap
        and row.device == held.device
        and row.inode == held.inode
        and row.start <= address < address + 8 <= row.end
    )
    if len(matches) != 1 or matches[0].permissions != "r--p":
        _fail("loader RELRO hook slot lacks one exact read-only root map")
    selected = matches[0]
    file_offset = selected.file_offset + address - selected.start
    writable_aliases = tuple(
        row
        for row in root.maps
        if type(row) is RuntimeObjectMap
        and row is not selected
        and row.device == held.device
        and row.inode == held.inode
        and "w" in row.permissions
        and row.file_offset
        <= file_offset
        < row.file_offset + row.end - row.start
    )
    if writable_aliases:
        _fail("loader RELRO hook slot has a writable file-offset alias")
    return selected


def build_loader_relro_hook_read_plan(
    census: RelocationAbsentRipCensus,
) -> LoaderRelroHookReadPlan:
    """Plan five exact same-session word reads; observe no values or targets."""
    if type(census) is not RelocationAbsentRipCensus:
        raise TypeError("census must be one exact G6I10S result")
    source_state = census.canonical_bytes()
    if not hmac.compare_digest(source_state, census._state):
        _fail("G6I10S census changed before loader RELRO planning")
    result, _publication = (
        _build_loader_relro_hook_read_plan_from_validated_census(
            census,
            census._state,
        )
    )
    return result


def _build_loader_relro_hook_read_plan_from_validated_census(
    census: RelocationAbsentRipCensus,
    source_state: bytes,
) -> tuple[LoaderRelroHookReadPlan, bytes]:
    """Mint from one exact G6I10S snapshot already validated in this audit."""

    if (
        type(census) is not RelocationAbsentRipCensus
        or type(source_state) is not bytes
    ):
        raise TypeError("validated G6I10S census and state must have exact types")
    if source_state is not census._state:
        _fail("validated G6I10S census is stale or lacks its exact snapshot")
    try:
        root = census._plan._inventory._root_seal
        retained_root = (
            census._reachability._binding._terminal._planning_plan
            ._g6i10m_plan._inventory._root_seal
        )
        session_sha256 = (
            census._reachability._binding._terminal.session_sha256
        )
    except AttributeError as exc:
        raise LoaderRelroHookPlanError(
            "G6I10S1 source lineage is incomplete"
        ) from exc
    if (
        type(root) is not RuntimeObjectSeal
        or retained_root is not root
        or type(session_sha256) is not str
        or len(session_sha256) != 64
    ):
        _fail("G6I10S1 root or session lineage differs")
    biases = dict(root.load_biases)
    loader_bias = biases.get(1)
    held = next(
        (
            row
            for row in root.held_objects
            if type(row) is RuntimeHeldObject and row.object_index == 1
        ),
        None,
    )
    if type(loader_bias) is not int or type(held) is not RuntimeHeldObject:
        _fail("G6I10S1 loader bias or held descriptor is absent")

    selected = tuple(
        row
        for row in census.rows
        if type(row) is RelocationAbsentRipCensusRow
        and row.classification == LOADER_RELRO_RUNTIME_HOOK
    )
    groups: dict[int, list[RelocationAbsentRipCensusRow]] = {}
    for row in selected:
        groups.setdefault(row.slot_virtual_address, []).append(row)
    reads: list[LoaderRelroHookRead] = []
    for slot, rows in sorted(groups.items()):
        address = loader_bias + slot
        if not 0 < address < 1 << 64 or address + 8 > 1 << 64:
            _fail("loader RELRO hook runtime address overflows")
        root_map = _loader_map(root, held, address)
        exact_rows = tuple(sorted(rows, key=lambda row: row.site))
        writes = exact_rows[0].initialization_writes
        if any(row.initialization_writes != writes for row in exact_rows):
            _fail("loader RELRO hook aliases disagree on initializer writes")
        reads.append(LoaderRelroHookRead(
            ObjectRelativeLocation(1, slot),
            address,
            root_map.start,
            root_map.end,
            root_map.permissions,
            tuple(row.site for row in exact_rows),
            tuple(row.terminator for row in exact_rows),
            writes,
        ))
    exact = tuple(reads)
    if (
        len(selected) != EXPECTED_SITE_COUNT
        or len(exact) != EXPECTED_SLOT_COUNT
        or sum(len(row.sites) for row in exact) != EXPECTED_SITE_COUNT
        or sum(len(row.initialization_writes) for row in exact)
        != EXPECTED_INITIALIZER_WRITE_COUNT
        or len({row.runtime_address for row in exact}) != EXPECTED_SLOT_COUNT
    ):
        _fail("G6I10S1 loader RELRO hook partition is incomplete")
    result = LoaderRelroHookReadPlan(
        _TOKEN,
        census,
        root,
        source_state,
        session_sha256,
        exact,
    )
    if source_state is not census._state or not result._local_validate():
        _fail("validated G6I10S1 plan mint failed")
    return result, result._state


__all__ = [
    "BACKEND",
    "EXPECTED_INITIALIZER_WRITE_COUNT",
    "EXPECTED_SITE_COUNT",
    "EXPECTED_SLOT_VIRTUAL_ADDRESSES",
    "EXPECTED_SLOT_COUNT",
    "EXPECTED_TARGET_OBJECT_INDEXES",
    "LoaderRelroHookPlanError",
    "LoaderRelroHookPostFilterProof",
    "LoaderRelroHookRead",
    "LoaderRelroHookReadPlan",
    "LoaderRelroHookRuleBinding",
    "LoaderRelroHookBoundTarget",
    "LoaderRelroHookRootObservation",
    "LoaderRelroHookRootWord",
    "LoaderRelroHookTargetBinding",
    "LoaderRelroHookTerminalBinding",
    "SCHEMA_VERSION",
    "build_loader_relro_hook_read_plan",
    "bind_loader_relro_hook_targets",
    "bind_loader_relro_hook_terminal",
    "bind_loader_relro_hook_rules",
    "capture_loader_relro_hook_root_words",
    "_mint_loader_relro_hook_post_filter_proof",
]

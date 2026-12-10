"""Exact same-root read plan for the three G6I10S terminal-zero candidates.

This planning boundary selects three descriptor-bound application BSS slots
from the relocation-absent census.  It observes no word value and emits no
terminal disposition, rule, target, reachability change, or authority.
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

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_relocation_absent_rip_census import (
    TERMINAL_ZERO_CANDIDATE,
    RelocationAbsentRipCensus,
    RelocationAbsentRipCensusError,
    RelocationAbsentRipCensusRow,
    _bind_relocation_absent_rip_object_bytes,
    _elf_segments,
)
from .forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
)

SCHEMA_VERSION = 1
BACKEND = "relocation-absent-terminal-zero-read-plan-x86_64-v1"
EXPECTED_SITE_COUNT = 3
EXPECTED_SLOT_COUNT = 3
EXPECTED_SLOT_VIRTUAL_ADDRESSES = (11011024, 11011032, 11011040)
_PAGE_SIZE = 4096
_DOMAIN = b"c-models/g6i10s2/relocation-absent-terminal-zero-read-plan/v1\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class RelocationAbsentTerminalZeroPlanError(RuntimeError):
    """The G6I10S2 read plan is stale, malformed, or cross-spliced."""


def _fail(message: str) -> NoReturn:
    raise RelocationAbsentTerminalZeroPlanError(message)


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
        raise RelocationAbsentTerminalZeroPlanError(
            "terminal-zero read plan is not canonical JSON"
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
            _fail("terminal-zero read-plan mint identity collided")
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
class RelocationAbsentTerminalZeroRead:
    slot: ObjectRelativeLocation
    runtime_address: int
    map_start: int
    map_end: int
    map_permissions: str
    site: ObjectRelativeLocation
    terminator: str

    def __post_init__(self) -> None:
        if (
            type(self.slot) is not ObjectRelativeLocation
            or self.slot.object_index != 0
            or self.slot.virtual_address
            not in EXPECTED_SLOT_VIRTUAL_ADDRESSES
            or type(self.runtime_address) is not int
            or not 0 < self.runtime_address < 1 << 64
            or type(self.map_start) is not int
            or type(self.map_end) is not int
            or not self.map_start
            <= self.runtime_address
            < self.runtime_address + 8
            <= self.map_end
            or self.map_permissions != "rw-p"
            or type(self.site) is not ObjectRelativeLocation
            or self.site.object_index != 0
            or self.terminator != "call_indirect"
        ):
            raise ValueError("terminal-zero read is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "map": [self.map_start, self.map_end, self.map_permissions],
            "runtime_address": self.runtime_address,
            "site": self.site.canonical_payload(),
            "slot": self.slot.canonical_payload(),
            "terminator": self.terminator,
        }


_TRUE_FLAGS = (
    "exact_census_retained",
    "same_root_lineage_retained",
    "descriptor_held_application_retained",
    "three_unique_runtime_reads_planned",
    "three_sites_partitioned",
    "slots_root_writable",
    "same_session_terminal_observation_required",
)
_FALSE_FLAGS = (
    "runtime_words_observed",
    "terminal_zero_dispositions_bound",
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
class RelocationAbsentTerminalZeroReadPlan:
    source_census_sha256: str
    runtime_object_seal_sha256: str
    session_sha256: str
    reads: tuple[RelocationAbsentTerminalZeroRead, ...]
    site_count: int
    slot_count: int
    schema_version: int
    backend: str
    plan_sha256: str
    exact_census_retained: bool
    same_root_lineage_retained: bool
    descriptor_held_application_retained: bool
    three_unique_runtime_reads_planned: bool
    three_sites_partitioned: bool
    slots_root_writable: bool
    same_session_terminal_observation_required: bool
    runtime_words_observed: bool
    terminal_zero_dispositions_bound: bool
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
        reads: tuple[RelocationAbsentTerminalZeroRead, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "RelocationAbsentTerminalZeroReadPlan is factory-minted"
            )
        values: dict[str, object] = {
            "source_census_sha256": census.census_sha256,
            "runtime_object_seal_sha256": root_seal.seal_sha256,
            "session_sha256": session_sha256,
            "reads": reads,
            "site_count": len(reads),
            "slot_count": len(reads),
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
            type(self) is RelocationAbsentTerminalZeroReadPlan
            and type(self._census) is RelocationAbsentRipCensus
            and type(self._source_state) is bytes
            and hmac.compare_digest(self._source_state, self._census._state)
            and self.runtime_object_seal_sha256
            == self._root_seal.seal_sha256
            and self.site_count == EXPECTED_SITE_COUNT
            and self.slot_count == EXPECTED_SLOT_COUNT
            and tuple(read.slot.virtual_address for read in self.reads)
            == EXPECTED_SLOT_VIRTUAL_ADDRESSES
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
            "counts": {"sites": self.site_count, "slots": self.slot_count},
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
                raise RelocationAbsentTerminalZeroPlanError(
                    "terminal-zero read-plan source is stale"
                ) from exc
            if (
                source_state != self._source_state
                or not root_state
                or not self._fast_validate()
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("terminal-zero read plan is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "RelocationAbsentTerminalZeroReadPlan cannot be serialized"
        )


@dataclass(frozen=True, order=True, slots=True)
class RelocationAbsentTerminalZeroRootWord:
    slot_virtual_address: int
    runtime_address: int
    runtime_value: int
    runtime_value_sha256: str
    map_start: int
    map_end: int
    map_permissions: str

    def __post_init__(self) -> None:
        if (
            self.slot_virtual_address
            not in EXPECTED_SLOT_VIRTUAL_ADDRESSES
            or type(self.runtime_address) is not int
            or not 0 < self.runtime_address < 1 << 64
            or self.runtime_value != 0
            or self.runtime_value_sha256 != _sha(b"\0" * 8)
            or type(self.map_start) is not int
            or type(self.map_end) is not int
            or not self.map_start
            <= self.runtime_address
            < self.runtime_address + 8
            <= self.map_end
            or self.map_permissions != "rw-p"
        ):
            raise ValueError("terminal-zero root word is malformed")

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
class RelocationAbsentTerminalZeroRootObservation:
    runtime_object_seal_sha256: str
    phase: str
    words: tuple[RelocationAbsentTerminalZeroRootWord, ...]
    word_count: int
    schema_version: int
    backend: str
    observation_sha256: str
    runtime_words_observed: bool
    root_words_zero: bool
    terminal_words_observed: bool
    terminal_zero_dispositions_bound: bool
    post_root_slot_immutability_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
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
        words: tuple[RelocationAbsentTerminalZeroRootWord, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "RelocationAbsentTerminalZeroRootObservation is factory-minted"
            )
        values: dict[str, object] = {
            "runtime_object_seal_sha256": root_seal.seal_sha256,
            "phase": "root",
            "words": words,
            "word_count": len(words),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "observation_sha256": "",
            "runtime_words_observed": True,
            "root_words_zero": True,
            "terminal_words_observed": False,
            "terminal_zero_dispositions_bound": False,
            "post_root_slot_immutability_bound": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_root_seal": root_seal,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "observation_sha256",
            _sha(
                _DOMAIN
                + b"root-observation\0"
                + self._unsigned_bytes()
            ),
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
            self._root_seal,
            self.words,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def _fast_validate(self) -> bool:
        try:
            state = _canonical(self.canonical_payload(validate=False))
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self)
            is RelocationAbsentTerminalZeroRootObservation
            and type(self._root_seal) is RuntimeObjectSeal
            and self.runtime_object_seal_sha256
            == self._root_seal.seal_sha256
            and self.observation_sha256
            == _sha(
                _DOMAIN
                + b"root-observation\0"
                + self._unsigned_bytes()
            )
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
        )

    def canonical_payload(
        self,
        *,
        validate: bool = True,
        include_digest: bool = True,
    ) -> dict[str, object]:
        if (
            type(self.words) is not tuple
            or len(self.words) != EXPECTED_SLOT_COUNT
            or any(
                type(word) is not RelocationAbsentTerminalZeroRootWord
                for word in self.words
            )
            or tuple(
                word.slot_virtual_address for word in self.words
            )
            != EXPECTED_SLOT_VIRTUAL_ADDRESSES
            or self.word_count != EXPECTED_SLOT_COUNT
            or self.phase != "root"
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.runtime_words_observed is not True
            or self.root_words_zero is not True
            or self.terminal_words_observed is not False
            or self.terminal_zero_dispositions_bound is not False
            or self.post_root_slot_immutability_bound is not False
            or self.independent_rules_emitted is not False
            or self.target_inference_performed is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
            or self.non_authoritative is not True
        ):
            _fail("terminal-zero root observation is malformed")
        payload = {
            "backend": self.backend,
            "flags": {
                "independent_rules_emitted": self.independent_rules_emitted,
                "non_authoritative": self.non_authoritative,
                "post_root_slot_immutability_bound":
                    self.post_root_slot_immutability_bound,
                "rollout_authority": self.rollout_authority,
                "root_words_zero": self.root_words_zero,
                "runtime_words_observed": self.runtime_words_observed,
                "target_inference_performed":
                    self.target_inference_performed,
                "terminal_words_observed": self.terminal_words_observed,
                "terminal_zero_dispositions_bound":
                    self.terminal_zero_dispositions_bound,
                "test_evolution_authority":
                    self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "phase": self.phase,
            "runtime_object_seal_sha256":
                self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "word_count": self.word_count,
            "words": [word.canonical_payload() for word in self.words],
        }
        if include_digest:
            payload["observation_sha256"] = self.observation_sha256
        if validate:
            state = _canonical(payload)
            if (
                not self._fast_validate()
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("terminal-zero root observation is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "RelocationAbsentTerminalZeroRootObservation cannot be serialized"
        )


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class RelocationAbsentTerminalZeroPostFilterProof:
    """Private-mint proof of v5d9l parent-side zero revalidation."""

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
    post_root_words_zero: bool
    terminal_zero_dispositions_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _root_observation: RelocationAbsentTerminalZeroRootObservation = field(
        repr=False
    )
    _source_state: bytes = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        root_observation: RelocationAbsentTerminalZeroRootObservation,
        session_sha256: str,
        combined_monitor_word_count: int,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "RelocationAbsentTerminalZeroPostFilterProof is factory-minted"
            )
        values: dict[str, object] = {
            "source_root_observation_sha256":
                root_observation.observation_sha256,
            "runtime_object_seal_sha256":
                root_observation.runtime_object_seal_sha256,
            "session_sha256": session_sha256,
            "monitored_word_count": EXPECTED_SLOT_COUNT,
            "combined_monitor_word_count": combined_monitor_word_count,
            "protocol_version": "v5d9l",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "proof_sha256": "",
            "post_root_words_revalidated": True,
            "post_root_words_zero": True,
            "terminal_zero_dispositions_bound": False,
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
            _sha(
                _DOMAIN
                + b"post-filter-proof\0"
                + self._unsigned_bytes()
            ),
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
            self._root_observation,
            self._source_state,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def _fast_validate(self) -> bool:
        return bool(
            self._root_observation._fast_validate()
            and self._local_validate()
        )

    def _local_validate(self) -> bool:
        """Validate this mint from its retained observation snapshot."""
        try:
            state = _canonical(self.canonical_payload(validate=False))
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is RelocationAbsentTerminalZeroPostFilterProof
            and type(self._root_observation)
            is RelocationAbsentTerminalZeroRootObservation
            and type(self._source_state) is bytes
            and hmac.compare_digest(
                self._source_state,
                self._root_observation._state,
            )
            and self.source_root_observation_sha256
            == self._root_observation.observation_sha256
            and self.runtime_object_seal_sha256
            == self._root_observation.runtime_object_seal_sha256
            and self.monitored_word_count == EXPECTED_SLOT_COUNT
            and self.combined_monitor_word_count == EXPECTED_SLOT_COUNT + 6
            and self.protocol_version == "v5d9l"
            and type(self.session_sha256) is str
            and len(self.session_sha256) == 64
            and all(
                char in "0123456789abcdef"
                for char in self.session_sha256
            )
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and self.post_root_words_revalidated is True
            and self.post_root_words_zero is True
            and self.terminal_zero_dispositions_bound is False
            and self.verifier_authority is False
            and self.rollout_authority is False
            and self.test_evolution_authority is False
            and self.non_authoritative is True
            and self.proof_sha256
            == _sha(
                _DOMAIN
                + b"post-filter-proof\0"
                + self._unsigned_bytes()
            )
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
            "combined_monitor_word_count":
                self.combined_monitor_word_count,
            "flags": {
                "non_authoritative": self.non_authoritative,
                "post_root_words_revalidated":
                    self.post_root_words_revalidated,
                "post_root_words_zero": self.post_root_words_zero,
                "rollout_authority": self.rollout_authority,
                "terminal_zero_dispositions_bound":
                    self.terminal_zero_dispositions_bound,
                "test_evolution_authority":
                    self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "monitored_word_count": self.monitored_word_count,
            "protocol_version": self.protocol_version,
            "runtime_object_seal_sha256":
                self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_root_observation_sha256":
                self.source_root_observation_sha256,
        }
        if include_digest:
            payload["proof_sha256"] = self.proof_sha256
        if validate:
            state = _canonical(payload)
            if (
                self._root_observation.canonical_bytes()
                != self._source_state
                or self.source_root_observation_sha256
                != self._root_observation.observation_sha256
                or self.runtime_object_seal_sha256
                != self._root_observation.runtime_object_seal_sha256
                or self.monitored_word_count != EXPECTED_SLOT_COUNT
                or self.combined_monitor_word_count
                != EXPECTED_SLOT_COUNT + 6
                or self.protocol_version != "v5d9l"
                or len(self.session_sha256) != 64
                or any(
                    char not in "0123456789abcdef"
                    for char in self.session_sha256
                )
                or self.schema_version != SCHEMA_VERSION
                or self.backend != BACKEND
                or self.post_root_words_revalidated is not True
                or self.post_root_words_zero is not True
                or self.terminal_zero_dispositions_bound is not False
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
                    _DOMAIN
                    + b"post-filter-proof\0"
                    + self._unsigned_bytes()
                )
                or not _current(
                    self,
                    self._witness,
                    self._sources(),
                    state,
                )
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("terminal-zero post-filter proof is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "RelocationAbsentTerminalZeroPostFilterProof cannot be serialized"
        )


def _mint_relocation_absent_terminal_zero_post_filter_proof(
    root_observation: RelocationAbsentTerminalZeroRootObservation,
    *,
    session_sha256: str,
    combined_monitor_word_count: int,
) -> RelocationAbsentTerminalZeroPostFilterProof:
    """Mint only after the v5d9l parent authenticates its terminal frame."""
    if (
        type(root_observation)
        is not RelocationAbsentTerminalZeroRootObservation
    ):
        raise TypeError(
            "root_observation must be one exact terminal-zero observation"
        )
    source_state = root_observation.canonical_bytes()
    result = RelocationAbsentTerminalZeroPostFilterProof(
        _TOKEN,
        root_observation,
        session_sha256,
        combined_monitor_word_count,
    )
    result.canonical_bytes()
    if root_observation.canonical_bytes() != source_state:
        _fail("terminal-zero root observation changed during proof mint")
    return result


BOUND_TERMINAL_ZERO = "bound_terminal_zero"


@dataclass(frozen=True, order=True, slots=True)
class RelocationAbsentTerminalZeroDisposition:
    site: ObjectRelativeLocation
    slot: ObjectRelativeLocation
    terminator: str
    outcome: str
    instruction_reachability_status: str
    instruction_reachable: bool
    instruction_unreachable: bool
    executable_successor_count: int
    indirect_rule_emitted: bool

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.site.object_index != 0
            or type(self.slot) is not ObjectRelativeLocation
            or self.slot.object_index != 0
            or self.slot.virtual_address
            not in EXPECTED_SLOT_VIRTUAL_ADDRESSES
            or self.terminator != "call_indirect"
            or self.outcome != BOUND_TERMINAL_ZERO
            or self.instruction_reachability_status != "unknown"
            or self.instruction_reachable is not False
            or self.instruction_unreachable is not False
            or self.executable_successor_count != 0
            or self.indirect_rule_emitted is not False
        ):
            raise ValueError("terminal-zero disposition is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "executable_successor_count":
                self.executable_successor_count,
            "indirect_rule_emitted": self.indirect_rule_emitted,
            "instruction_reachability_status":
                self.instruction_reachability_status,
            "instruction_reachable": self.instruction_reachable,
            "instruction_unreachable": self.instruction_unreachable,
            "outcome": self.outcome,
            "site": self.site.canonical_payload(),
            "slot": self.slot.canonical_payload(),
            "terminator": self.terminator,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class RelocationAbsentTerminalZeroBinding:
    source_plan_sha256: str
    source_root_observation_sha256: str
    source_post_filter_proof_sha256: str
    session_sha256: str
    dispositions: tuple[RelocationAbsentTerminalZeroDisposition, ...]
    disposition_count: int
    schema_version: int
    backend: str
    binding_sha256: str
    root_words_zero: bool
    terminal_words_zero: bool
    terminal_zero_dispositions_bound: bool
    instruction_reachability_bound: bool
    post_root_slot_immutability_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    complete_decoder_graph: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: RelocationAbsentTerminalZeroReadPlan = field(repr=False)
    _root_observation: RelocationAbsentTerminalZeroRootObservation = field(
        repr=False
    )
    _proof: RelocationAbsentTerminalZeroPostFilterProof = field(
        repr=False
    )
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        plan: RelocationAbsentTerminalZeroReadPlan,
        root_observation: RelocationAbsentTerminalZeroRootObservation,
        proof: RelocationAbsentTerminalZeroPostFilterProof,
        source_states: tuple[bytes, bytes, bytes],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "RelocationAbsentTerminalZeroBinding is factory-minted"
            )
        dispositions = tuple(
            RelocationAbsentTerminalZeroDisposition(
                read.site,
                read.slot,
                read.terminator,
                BOUND_TERMINAL_ZERO,
                "unknown",
                False,
                False,
                0,
                False,
            )
            for read in plan.reads
        )
        values: dict[str, object] = {
            "source_plan_sha256": plan.plan_sha256,
            "source_root_observation_sha256":
                root_observation.observation_sha256,
            "source_post_filter_proof_sha256": proof.proof_sha256,
            "session_sha256": proof.session_sha256,
            "dispositions": dispositions,
            "disposition_count": len(dispositions),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "binding_sha256": "",
            "root_words_zero": True,
            "terminal_words_zero": True,
            "terminal_zero_dispositions_bound": True,
            "instruction_reachability_bound": False,
            "post_root_slot_immutability_bound": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_plan": plan,
            "_root_observation": root_observation,
            "_proof": proof,
            "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "binding_sha256",
            _sha(
                _DOMAIN
                + b"terminal-binding\0"
                + self._unsigned_bytes()
            ),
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
            self._root_observation,
            self._proof,
            self.dispositions,
            self._source_states,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def _fast_validate(self) -> bool:
        return bool(
            self._plan._fast_validate()
            and self._root_observation._fast_validate()
            and self._proof._fast_validate()
            and self._local_validate()
        )

    def _local_validate(self) -> bool:
        """Validate this mint without recursively walking the bound census."""
        try:
            state = _canonical(self.canonical_payload(validate=False))
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is RelocationAbsentTerminalZeroBinding
            and self._proof._root_observation is self._root_observation
            and self._root_observation._root_seal is self._plan._root_seal
            and hmac.compare_digest(
                self._source_states[0],
                self._plan._state,
            )
            and hmac.compare_digest(
                self._source_states[1],
                self._root_observation._state,
            )
            and hmac.compare_digest(
                self._source_states[2],
                self._proof._state,
            )
            and self.binding_sha256
            == _sha(
                _DOMAIN
                + b"terminal-binding\0"
                + self._unsigned_bytes()
            )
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
            "disposition_count": self.disposition_count,
            "dispositions": [
                row.canonical_payload() for row in self.dispositions
            ],
            "flags": {
                "complete_decoder_graph": self.complete_decoder_graph,
                "independent_rules_emitted":
                    self.independent_rules_emitted,
                "instruction_reachability_bound":
                    self.instruction_reachability_bound,
                "non_authoritative": self.non_authoritative,
                "post_root_slot_immutability_bound":
                    self.post_root_slot_immutability_bound,
                "rollout_authority": self.rollout_authority,
                "root_words_zero": self.root_words_zero,
                "target_inference_performed":
                    self.target_inference_performed,
                "terminal_words_zero": self.terminal_words_zero,
                "terminal_zero_dispositions_bound":
                    self.terminal_zero_dispositions_bound,
                "test_evolution_authority":
                    self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_plan_sha256": self.source_plan_sha256,
            "source_post_filter_proof_sha256":
                self.source_post_filter_proof_sha256,
            "source_root_observation_sha256":
                self.source_root_observation_sha256,
        }
        if include_digest:
            payload["binding_sha256"] = self.binding_sha256
        if validate:
            state = _canonical(payload)
            if (
                self.disposition_count != EXPECTED_SITE_COUNT
                or len(self.dispositions) != EXPECTED_SITE_COUNT
                or any(
                    type(row)
                    is not RelocationAbsentTerminalZeroDisposition
                    for row in self.dispositions
                )
                or self.schema_version != SCHEMA_VERSION
                or self.backend != BACKEND
                or self.root_words_zero is not True
                or self.terminal_words_zero is not True
                or self.terminal_zero_dispositions_bound is not True
                or any(
                    getattr(self, name) is not False
                    for name in (
                        "instruction_reachability_bound",
                        "post_root_slot_immutability_bound",
                        "independent_rules_emitted",
                        "target_inference_performed",
                        "complete_decoder_graph",
                        "verifier_authority",
                        "rollout_authority",
                        "test_evolution_authority",
                    )
                )
                or self.non_authoritative is not True
                or not self._fast_validate()
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("terminal-zero binding is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "RelocationAbsentTerminalZeroBinding cannot be serialized"
        )


def bind_relocation_absent_terminal_zero(
    plan: RelocationAbsentTerminalZeroReadPlan,
    root_observation: RelocationAbsentTerminalZeroRootObservation,
    proof: RelocationAbsentTerminalZeroPostFilterProof,
) -> RelocationAbsentTerminalZeroBinding:
    """Mint three terminal-zero dispositions from one exact v5d9l lineage."""
    if type(plan) is not RelocationAbsentTerminalZeroReadPlan:
        raise TypeError("plan must be one exact terminal-zero read plan")
    if (
        type(root_observation)
        is not RelocationAbsentTerminalZeroRootObservation
    ):
        raise TypeError(
            "root_observation must be one exact terminal-zero observation"
        )
    if (
        type(proof)
        is not RelocationAbsentTerminalZeroPostFilterProof
    ):
        raise TypeError(
            "proof must be one exact terminal-zero post-filter proof"
        )
    states = (
        plan.canonical_bytes(),
        root_observation.canonical_bytes(),
        proof.canonical_bytes(),
    )
    if (
        root_observation._root_seal is not plan._root_seal
        or proof._root_observation is not root_observation
        or proof.session_sha256 != plan.session_sha256
    ):
        _fail("terminal-zero binding sources are cross-spliced")
    result = RelocationAbsentTerminalZeroBinding(
        _TOKEN,
        plan,
        root_observation,
        proof,
        states,
    )
    result.canonical_bytes()
    if (
        plan.canonical_bytes() != states[0]
        or root_observation.canonical_bytes() != states[1]
        or proof.canonical_bytes() != states[2]
    ):
        _fail("terminal-zero binding source changed during mint")
    return result


def _bind_relocation_absent_terminal_zero_from_validated_sources(
    plan: RelocationAbsentTerminalZeroReadPlan,
    plan_state: bytes,
    root_observation: RelocationAbsentTerminalZeroRootObservation,
    root_observation_state: bytes,
    proof: RelocationAbsentTerminalZeroPostFilterProof,
    proof_state: bytes,
) -> tuple[RelocationAbsentTerminalZeroBinding, bytes]:
    """Mint from exact source states validated immediately by one audit."""
    if (
        type(plan) is not RelocationAbsentTerminalZeroReadPlan
        or type(root_observation)
        is not RelocationAbsentTerminalZeroRootObservation
        or type(proof) is not RelocationAbsentTerminalZeroPostFilterProof
        or type(plan_state) is not bytes
        or type(root_observation_state) is not bytes
        or type(proof_state) is not bytes
    ):
        raise TypeError("validated terminal-zero sources have wrong types")
    if (
        plan_state is not plan._state
        or root_observation_state is not root_observation._state
        or proof_state is not proof._state
        or not plan._local_validate()
        or not root_observation._fast_validate()
        or not proof._local_validate()
    ):
        _fail("validated terminal-zero sources are stale or cross-spliced")
    if (
        root_observation._root_seal is not plan._root_seal
        or proof._root_observation is not root_observation
        or proof.session_sha256 != plan.session_sha256
    ):
        _fail("terminal-zero binding sources are cross-spliced")
    states = (plan_state, root_observation_state, proof_state)
    result = RelocationAbsentTerminalZeroBinding(
        _TOKEN,
        plan,
        root_observation,
        proof,
        states,
    )
    if not result._local_validate():
        _fail("validated terminal-zero binding mint failed")
    return result, result._state


def _application_writable_map(
    root: RuntimeObjectSeal,
    held: RuntimeHeldObject,
    application_bytes: bytes,
) -> RuntimeObjectMap:
    try:
        segments = _elf_segments(application_bytes)
    except RelocationAbsentRipCensusError as exc:
        raise RelocationAbsentTerminalZeroPlanError(
            "terminal-zero held application ELF geometry is invalid"
        ) from exc
    candidates = tuple(
        row
        for row in segments
        if row[0] == 1
        and row[1] & 0x02
        and row[4] < row[5]
        and all(
            row[2] <= slot
            and slot + 8 <= row[2] + row[5]
            and slot >= (row[2] + row[4] + _PAGE_SIZE - 1)
            // _PAGE_SIZE
            * _PAGE_SIZE
            for slot in EXPECTED_SLOT_VIRTUAL_ADDRESSES
        )
    )
    if len(candidates) != 1:
        _fail(
            "terminal-zero slots lack one exact writable zero-fill PT_LOAD"
        )
    _kind, _flags, virtual, file_offset, file_size, memory_size = candidates[0]
    if (
        virtual % _PAGE_SIZE != file_offset % _PAGE_SIZE
        or len(application_bytes) != held.size
        or _sha(application_bytes) != held.sha256
    ):
        _fail("terminal-zero held application identity or alignment differs")
    app_bias = dict(root.load_biases).get(held.object_index)
    if type(app_bias) is not int:
        _fail("terminal-zero application load bias is absent")
    anonymous_start = (
        app_bias
        + (virtual + file_size + _PAGE_SIZE - 1)
        // _PAGE_SIZE
        * _PAGE_SIZE
    )
    anonymous_end = (
        app_bias
        + (virtual + memory_size + _PAGE_SIZE - 1)
        // _PAGE_SIZE
        * _PAGE_SIZE
    )
    memory_end = app_bias + virtual + memory_size
    if (
        anonymous_start >= anonymous_end
        or any(
            not anonymous_start
            <= app_bias + slot
            < app_bias + slot + 8
            <= memory_end
            for slot in EXPECTED_SLOT_VIRTUAL_ADDRESSES
        )
    ):
        _fail("terminal-zero slots are outside the exact zero-fill span")

    matches = tuple(
        row
        for row in root.maps
        if type(row) is RuntimeObjectMap
        and row.start == anonymous_start
        and row.end == anonymous_end
        and row.file_offset == 0
        and row.device == "00:00"
        and row.inode == 0
        and row.path == ""
        and row.permissions == "rw-p"
        and not row.has_map_file_evidence
        and row.expected_live_sha256 is None
        and row.live_sha256 is None
    )
    if len(matches) != 1:
        _fail(
            "terminal-zero slot lacks one exact anonymous application BSS map"
        )
    anonymous = matches[0]
    file_tail = tuple(
        row
        for row in root.maps
        if type(row) is RuntimeObjectMap
        and row.end == anonymous.start
        and row.start < row.end
        and row.permissions == "rw-p"
        and row.device == held.device
        and row.inode == held.inode
        and row.path == held.canonical_path
        and row.file_offset
        == row.start - app_bias - virtual + file_offset
        and row.start < app_bias + virtual + file_size
    )
    if len(file_tail) != 1:
        _fail(
            "terminal-zero BSS lacks one exact adjacent application file tail"
        )
    return anonymous


def build_relocation_absent_terminal_zero_read_plan(
    census: RelocationAbsentRipCensus,
) -> RelocationAbsentTerminalZeroReadPlan:
    """Plan three same-session reads without observing or classifying values."""
    if type(census) is not RelocationAbsentRipCensus:
        raise TypeError("census must be one exact G6I10S result")
    source_state = census.canonical_bytes()
    if not hmac.compare_digest(source_state, census._state):
        _fail("G6I10S census changed before terminal-zero planning")
    result, _publication = (
        _build_relocation_absent_terminal_zero_read_plan_from_validated_census(
            census,
            census._state,
        )
    )
    return result


def _build_relocation_absent_terminal_zero_read_plan_from_validated_census(
    census: RelocationAbsentRipCensus,
    source_state: bytes,
) -> tuple[RelocationAbsentTerminalZeroReadPlan, bytes]:
    """Mint from one exact G6I10S state already validated in this audit."""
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
        raise RelocationAbsentTerminalZeroPlanError(
            "G6I10S2 source lineage is incomplete"
        ) from exc
    if (
        type(root) is not RuntimeObjectSeal
        or retained_root is not root
        or type(session_sha256) is not str
        or len(session_sha256) != 64
    ):
        _fail("G6I10S2 root or session lineage differs")
    biases = dict(root.load_biases)
    app_bias = biases.get(0)
    held = next(
        (
            row
            for row in root.held_objects
            if type(row) is RuntimeHeldObject and row.object_index == 0
        ),
        None,
    )
    if type(app_bias) is not int or type(held) is not RuntimeHeldObject:
        _fail("G6I10S2 application bias or held descriptor is absent")
    try:
        application_bytes = census._object_bytes[0]
    except (AttributeError, IndexError) as exc:
        raise RelocationAbsentTerminalZeroPlanError(
            "G6I10S2 retained application bytes are absent"
        ) from exc
    root_map = _application_writable_map(root, held, application_bytes)

    selected = tuple(
        row
        for row in census.rows
        if type(row) is RelocationAbsentRipCensusRow
        and row.classification == TERMINAL_ZERO_CANDIDATE
    )
    reads: list[RelocationAbsentTerminalZeroRead] = []
    for row in sorted(selected, key=lambda item: item.slot_virtual_address):
        address = app_bias + row.slot_virtual_address
        if not 0 < address < 1 << 64 or address + 8 > 1 << 64:
            _fail("terminal-zero runtime address overflows")
        reads.append(
            RelocationAbsentTerminalZeroRead(
                ObjectRelativeLocation(0, row.slot_virtual_address),
                address,
                root_map.start,
                root_map.end,
                root_map.permissions,
                row.site,
                row.terminator,
            )
        )
    exact = tuple(reads)
    if (
        len(selected) != EXPECTED_SITE_COUNT
        or len(exact) != EXPECTED_SLOT_COUNT
        or tuple(read.slot.virtual_address for read in exact)
        != EXPECTED_SLOT_VIRTUAL_ADDRESSES
        or len({read.runtime_address for read in exact})
        != EXPECTED_SLOT_COUNT
        or len({read.site for read in exact}) != EXPECTED_SITE_COUNT
    ):
        _fail("G6I10S2 terminal-zero partition is incomplete")
    result = RelocationAbsentTerminalZeroReadPlan(
        _TOKEN,
        census,
        root,
        source_state,
        session_sha256,
        exact,
    )
    if source_state is not census._state or not result._local_validate():
        _fail("validated G6I10S2 read-plan mint failed")
    return result, result._state


def capture_relocation_absent_terminal_zero_root_words(
    root: RuntimeObjectSeal,
    held_object_bytes: tuple[bytes, ...],
    read_memory: Callable[[int, int], bytes],
) -> RelocationAbsentTerminalZeroRootObservation:
    """Read exact root words; census binding occurs after the live session."""
    if type(root) is not RuntimeObjectSeal:
        raise TypeError("root must be one exact RuntimeObjectSeal")
    if type(held_object_bytes) is not tuple:
        raise TypeError("held_object_bytes must be one exact tuple")
    if not callable(read_memory):
        raise TypeError("read_memory must be callable")
    root_state = root.canonical_bytes()
    app_bias = dict(root.load_biases).get(0)
    held = next(
        (
            row
            for row in root.held_objects
            if type(row) is RuntimeHeldObject and row.object_index == 0
        ),
        None,
    )
    if type(app_bias) is not int or type(held) is not RuntimeHeldObject:
        _fail("terminal-zero root observation lacks held application geometry")
    try:
        application_bytes = _bind_relocation_absent_rip_object_bytes(
            root,
            held_object_bytes,
        )[0]
    except RelocationAbsentRipCensusError as exc:
        raise RelocationAbsentTerminalZeroPlanError(
            "terminal-zero held application bytes are unavailable"
        ) from exc
    root_map = _application_writable_map(root, held, application_bytes)
    words: list[RelocationAbsentTerminalZeroRootWord] = []
    for slot_virtual_address in EXPECTED_SLOT_VIRTUAL_ADDRESSES:
        runtime_address = app_bias + slot_virtual_address
        if (
            not 0 < runtime_address < 1 << 64
            or runtime_address + 8 > 1 << 64
        ):
            _fail("terminal-zero root observation address overflows")
        try:
            raw = read_memory(runtime_address, 8)
        except Exception as exc:
            raise RelocationAbsentTerminalZeroPlanError(
                "terminal-zero root word read failed"
            ) from exc
        if type(raw) is not bytes or len(raw) != 8:
            _fail("terminal-zero root word read returned malformed bytes")
        if raw != b"\0" * 8:
            _fail("terminal-zero root candidate is nonzero")
        words.append(
            RelocationAbsentTerminalZeroRootWord(
                slot_virtual_address,
                runtime_address,
                0,
                _sha(raw),
                root_map.start,
                root_map.end,
                root_map.permissions,
            )
        )
    result = RelocationAbsentTerminalZeroRootObservation(
        _TOKEN,
        root,
        tuple(words),
    )
    if (
        not result._fast_validate()
        or not hmac.compare_digest(root_state, root.canonical_bytes())
    ):
        _fail("terminal-zero root observation changed its root seal")
    return result


__all__ = [
    "BACKEND",
    "BOUND_TERMINAL_ZERO",
    "EXPECTED_SITE_COUNT",
    "EXPECTED_SLOT_COUNT",
    "EXPECTED_SLOT_VIRTUAL_ADDRESSES",
    "RelocationAbsentTerminalZeroBinding",
    "RelocationAbsentTerminalZeroDisposition",
    "RelocationAbsentTerminalZeroPlanError",
    "RelocationAbsentTerminalZeroPostFilterProof",
    "RelocationAbsentTerminalZeroRead",
    "RelocationAbsentTerminalZeroReadPlan",
    "RelocationAbsentTerminalZeroRootObservation",
    "RelocationAbsentTerminalZeroRootWord",
    "SCHEMA_VERSION",
    "build_relocation_absent_terminal_zero_read_plan",
    "bind_relocation_absent_terminal_zero",
    "capture_relocation_absent_terminal_zero_root_words",
]

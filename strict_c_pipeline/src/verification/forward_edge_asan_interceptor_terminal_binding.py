"""Retained-root terminal-target binding for G6I10S3 ASan slots.

This boundary joins the exact shared-writer observations to eleven words read
from the same stopped second-session root.  It binds each nonzero word to one
descriptor-held executable owner and exact held bytes.  It deliberately does
not claim complete write history: the writer monitor phase-arms one slot at a
time and therefore does not observe every slot for the whole session.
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

from .forward_edge_asan_interceptor_writer_plan import (
    ASAN_WRITER_WRITE_TRAP_CODES,
    AsanInterceptorWriterMonitorPlan,
    AsanWriterRegistration,
    EXPECTED_SLOT_COUNT,
    _validate_asan_interceptor_writer_monitor_plan_state,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
)

SCHEMA_VERSION = 1
BACKEND = "asan-interceptor-terminal-target-binding-x86_64-v1"
_DOMAIN = b"c-models/g6i10s3/asan-interceptor-terminal-target-binding/v1\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}
_RUNTIME_ROW_KEYS = frozenset({
    "ordinal",
    "runtime_slot_address",
    "writer_return_runtime_address",
    "written_value",
    "post_store_rip",
    "entry_trap_code",
    "write_trap_code",
})


class AsanInterceptorTerminalBindingError(RuntimeError):
    """The retained ASan terminal observation or binding differs."""


def _fail(message: str) -> NoReturn:
    raise AsanInterceptorTerminalBindingError(message)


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
        raise AsanInterceptorTerminalBindingError(
            "ASan terminal binding is not canonical JSON"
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
            _fail("ASan terminal binding mint identity collided")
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


def _validated_held_bytes(
    root: RuntimeObjectSeal,
    held_object_bytes: tuple[bytes, ...],
) -> tuple[bytes, ...]:
    if (
        type(held_object_bytes) is not tuple
        or len(held_object_bytes) != len(root.held_objects)
        or any(type(raw) is not bytes for raw in held_object_bytes)
    ):
        _fail("ASan terminal held-object byte closure is malformed")
    for ordinal, (held, raw) in enumerate(zip(
        root.held_objects, held_object_bytes, strict=True
    )):
        if (
            type(held) is not RuntimeHeldObject
            or held.object_index != ordinal
            or len(raw) != held.size
            or _sha(raw) != held.sha256
        ):
            _fail("ASan terminal held-object bytes differ from identity")
    return held_object_bytes


@dataclass(frozen=True, order=True, slots=True)
class AsanTerminalRootWord:
    ordinal: int
    slot: ObjectRelativeLocation
    runtime_address: int
    runtime_value: int
    runtime_value_sha256: str
    map_start: int
    map_end: int
    map_permissions: str

    def __post_init__(self) -> None:
        if (
            type(self.ordinal) is not int
            or not 0 <= self.ordinal < EXPECTED_SLOT_COUNT
            or type(self.slot) is not ObjectRelativeLocation
            or self.slot.object_index != 0
            or type(self.runtime_address) is not int
            or self.runtime_address != self.slot.virtual_address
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
            or "w" not in self.map_permissions
        ):
            raise ValueError("ASan terminal root word is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "map": [self.map_start, self.map_end, self.map_permissions],
            "ordinal": self.ordinal,
            "runtime_address": self.runtime_address,
            "runtime_value": self.runtime_value,
            "runtime_value_sha256": self.runtime_value_sha256,
            "slot": self.slot.canonical_payload(),
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class AsanTerminalRootObservation:
    source_monitor_plan_sha256: str
    runtime_object_seal_sha256: str
    held_object_sha256s: tuple[str, ...]
    words: tuple[AsanTerminalRootWord, ...]
    word_count: int
    schema_version: int
    backend: str
    observation_sha256: str
    terminal_words_observed: bool
    terminal_targets_bound: bool
    complete_write_history_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: AsanInterceptorWriterMonitorPlan = field(repr=False)
    _plan_state: bytes = field(repr=False)
    _root: RuntimeObjectSeal = field(repr=False)
    _held_object_bytes: tuple[bytes, ...] = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        plan: AsanInterceptorWriterMonitorPlan,
        root: RuntimeObjectSeal,
        held_object_bytes: tuple[bytes, ...],
        words: tuple[AsanTerminalRootWord, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("AsanTerminalRootObservation is factory-minted")
        values: dict[str, object] = {
            "source_monitor_plan_sha256": plan.plan_sha256,
            "runtime_object_seal_sha256": root.seal_sha256,
            "held_object_sha256s": tuple(
                held.sha256 for held in root.held_objects
            ),
            "words": words,
            "word_count": len(words),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "observation_sha256": "",
            "terminal_words_observed": True,
            "terminal_targets_bound": False,
            "complete_write_history_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_plan": plan,
            "_plan_state": plan._state,
            "_root": root,
            "_held_object_bytes": held_object_bytes,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "observation_sha256",
            _sha(_DOMAIN + b"root-observation\0" + self._unsigned_bytes()),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self, "_witness", _retain(self, self._sources(), state)
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._plan,
            self._plan_state,
            self._root,
            self._held_object_bytes,
            self.words,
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
        if (
            type(self.words) is not tuple
            or len(self.words) != EXPECTED_SLOT_COUNT
            or any(type(row) is not AsanTerminalRootWord for row in self.words)
            or tuple(row.ordinal for row in self.words)
            != tuple(range(EXPECTED_SLOT_COUNT))
            or tuple(row.slot for row in self.words)
            != tuple(registration.slot for registration in self._plan.registrations)
            or self.word_count != EXPECTED_SLOT_COUNT
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.terminal_words_observed is not True
            or self.terminal_targets_bound is not False
            or self.complete_write_history_bound is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
            or self.non_authoritative is not True
        ):
            _fail("ASan terminal root observation is malformed")
        payload = {
            "backend": self.backend,
            "flags": {
                "complete_write_history_bound":
                    self.complete_write_history_bound,
                "non_authoritative": self.non_authoritative,
                "rollout_authority": self.rollout_authority,
                "terminal_targets_bound": self.terminal_targets_bound,
                "terminal_words_observed": self.terminal_words_observed,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "held_object_sha256s": list(self.held_object_sha256s),
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "source_monitor_plan_sha256": self.source_monitor_plan_sha256,
            "word_count": self.word_count,
            "words": [row.canonical_payload() for row in self.words],
        }
        if include_digest:
            payload["observation_sha256"] = self.observation_sha256
        if validate:
            state = _canonical(payload)
            if (
                self._root.canonical_bytes() == b""
                or _validate_asan_interceptor_writer_monitor_plan_state(
                    self._plan, self._plan_state
                )
                is not self._plan_state
                or self.source_monitor_plan_sha256 != self._plan.plan_sha256
                or self.runtime_object_seal_sha256 != self._root.seal_sha256
                or self.held_object_sha256s
                != tuple(held.sha256 for held in self._root.held_objects)
                or self.observation_sha256
                != _sha(
                    _DOMAIN + b"root-observation\0" + self._unsigned_bytes()
                )
                or not _current(
                    self, self._witness, self._sources(), state
                )
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("ASan terminal root observation is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("AsanTerminalRootObservation cannot be serialized")


@dataclass(frozen=True, order=True, slots=True)
class AsanTerminalBoundTarget:
    ordinal: int
    slot: ObjectRelativeLocation
    runtime_address: int
    writer_value: int
    terminal_value: int
    target: ObjectRelativeLocation
    target_file_offset: int
    target_window_size: int
    target_window_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.ordinal) is not int
            or not 0 <= self.ordinal < EXPECTED_SLOT_COUNT
            or type(self.slot) is not ObjectRelativeLocation
            or self.slot.object_index != 0
            or self.runtime_address != self.slot.virtual_address
            or type(self.writer_value) is not int
            or self.writer_value <= 0
            or self.terminal_value != self.writer_value
            or type(self.target) is not ObjectRelativeLocation
            or type(self.target_file_offset) is not int
            or self.target_file_offset < 0
            or type(self.target_window_size) is not int
            or not 1 <= self.target_window_size <= 16
            or type(self.target_window_sha256) is not str
            or len(self.target_window_sha256) != 64
        ):
            raise ValueError("ASan terminal bound target is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "ordinal": self.ordinal,
            "runtime_address": self.runtime_address,
            "slot": self.slot.canonical_payload(),
            "target": self.target.canonical_payload(),
            "target_file_offset": self.target_file_offset,
            "target_window_sha256": self.target_window_sha256,
            "target_window_size": self.target_window_size,
            "terminal_value": self.terminal_value,
            "writer_value": self.writer_value,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class AsanTerminalTargetBinding:
    source_monitor_plan_sha256: str
    source_observation_sha256: str
    runtime_object_seal_sha256: str
    targets: tuple[AsanTerminalBoundTarget, ...]
    target_count: int
    schema_version: int
    backend: str
    binding_sha256: str
    runtime_writes_observed: bool
    terminal_words_observed: bool
    writer_terminal_equality_bound: bool
    every_target_unique_executable_owner: bool
    target_bytes_descriptor_bound: bool
    terminal_targets_bound: bool
    complete_write_history_bound: bool
    independent_rules_emitted: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: AsanInterceptorWriterMonitorPlan = field(repr=False)
    _observation: AsanTerminalRootObservation = field(repr=False)
    _runtime_observations: tuple[tuple[tuple[str, int], ...], ...] = field(
        repr=False
    )
    _source_states: tuple[bytes, bytes] = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        plan: AsanInterceptorWriterMonitorPlan,
        observation: AsanTerminalRootObservation,
        runtime_observations: tuple[tuple[tuple[str, int], ...], ...],
        source_states: tuple[bytes, bytes],
        targets: tuple[AsanTerminalBoundTarget, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("AsanTerminalTargetBinding is factory-minted")
        values: dict[str, object] = {
            "source_monitor_plan_sha256": plan.plan_sha256,
            "source_observation_sha256": observation.observation_sha256,
            "runtime_object_seal_sha256":
                observation.runtime_object_seal_sha256,
            "targets": targets,
            "target_count": len(targets),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "binding_sha256": "",
            "runtime_writes_observed": True,
            "terminal_words_observed": True,
            "writer_terminal_equality_bound": True,
            "every_target_unique_executable_owner": True,
            "target_bytes_descriptor_bound": True,
            "terminal_targets_bound": True,
            "complete_write_history_bound": False,
            "independent_rules_emitted": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_plan": plan,
            "_observation": observation,
            "_runtime_observations": runtime_observations,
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
            self, "_witness", _retain(self, self._sources(), state)
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._plan,
            self._observation,
            self._runtime_observations,
            self._source_states,
            self.targets,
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
        if (
            type(self.targets) is not tuple
            or len(self.targets) != EXPECTED_SLOT_COUNT
            or any(
                type(row) is not AsanTerminalBoundTarget
                for row in self.targets
            )
            or tuple(row.ordinal for row in self.targets)
            != tuple(range(EXPECTED_SLOT_COUNT))
            or self.target_count != EXPECTED_SLOT_COUNT
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(
                getattr(self, name) is not True
                for name in (
                    "runtime_writes_observed",
                    "terminal_words_observed",
                    "writer_terminal_equality_bound",
                    "every_target_unique_executable_owner",
                    "target_bytes_descriptor_bound",
                    "terminal_targets_bound",
                )
            )
            or any(
                getattr(self, name) is not False
                for name in (
                    "complete_write_history_bound",
                    "independent_rules_emitted",
                    "verifier_authority",
                    "rollout_authority",
                    "test_evolution_authority",
                )
            )
            or self.non_authoritative is not True
        ):
            _fail("ASan terminal target binding is malformed")
        payload = {
            "backend": self.backend,
            "flags": {
                "complete_write_history_bound":
                    self.complete_write_history_bound,
                "every_target_unique_executable_owner":
                    self.every_target_unique_executable_owner,
                "independent_rules_emitted": self.independent_rules_emitted,
                "non_authoritative": self.non_authoritative,
                "rollout_authority": self.rollout_authority,
                "runtime_writes_observed": self.runtime_writes_observed,
                "target_bytes_descriptor_bound":
                    self.target_bytes_descriptor_bound,
                "terminal_targets_bound": self.terminal_targets_bound,
                "terminal_words_observed": self.terminal_words_observed,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
                "writer_terminal_equality_bound":
                    self.writer_terminal_equality_bound,
            },
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "source_monitor_plan_sha256": self.source_monitor_plan_sha256,
            "source_observation_sha256": self.source_observation_sha256,
            "target_count": self.target_count,
            "targets": [row.canonical_payload() for row in self.targets],
        }
        if include_digest:
            payload["binding_sha256"] = self.binding_sha256
        if validate:
            state = _canonical(payload)
            if (
                self._plan.canonical_bytes() != self._source_states[0]
                or self._observation.canonical_bytes()
                != self._source_states[1]
                or self._observation._plan is not self._plan
                or self.source_monitor_plan_sha256 != self._plan.plan_sha256
                or self.source_observation_sha256
                != self._observation.observation_sha256
                or self.binding_sha256
                != _sha(
                    _DOMAIN + b"target-binding\0" + self._unsigned_bytes()
                )
                or not _current(
                    self, self._witness, self._sources(), state
                )
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("ASan terminal target binding is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("AsanTerminalTargetBinding cannot be serialized")


def capture_asan_interceptor_terminal_words(
    plan: AsanInterceptorWriterMonitorPlan,
    root: RuntimeObjectSeal,
    held_object_bytes: tuple[bytes, ...],
    read_memory: Callable[[int, int], bytes],
) -> AsanTerminalRootObservation:
    """Read all eleven exact application words at the stopped second root."""
    if type(plan) is not AsanInterceptorWriterMonitorPlan:
        raise TypeError("plan must be one exact ASan writer monitor plan")
    if type(root) is not RuntimeObjectSeal:
        raise TypeError("root must be one exact RuntimeObjectSeal")
    if not callable(read_memory):
        raise TypeError("read_memory must be callable")
    _validate_asan_interceptor_writer_monitor_plan_state(plan)
    root.canonical_bytes()
    exact_bytes = _validated_held_bytes(root, held_object_bytes)
    words: list[AsanTerminalRootWord] = []
    for ordinal, registration in enumerate(plan.registrations):
        if type(registration) is not AsanWriterRegistration:
            _fail("ASan terminal registration has the wrong exact type")
        address = registration.runtime_slot_address
        containing = tuple(
            row
            for row in root.maps
            if type(row) is RuntimeObjectMap
            and row.start <= address < address + 8 <= row.end
            and "w" in row.permissions
        )
        if len(containing) != 1:
            _fail("ASan terminal slot lacks one writable runtime map")
        try:
            raw = read_memory(address, 8)
        except Exception as exc:
            raise AsanInterceptorTerminalBindingError(
                "ASan terminal root word read failed"
            ) from exc
        if type(raw) is not bytes or len(raw) != 8:
            _fail("ASan terminal root word read returned malformed bytes")
        value = int.from_bytes(raw, "little")
        if value == 0:
            _fail("ASan terminal root word is zero")
        row = containing[0]
        words.append(AsanTerminalRootWord(
            ordinal,
            registration.slot,
            address,
            value,
            _sha(raw),
            row.start,
            row.end,
            row.permissions,
        ))
    return AsanTerminalRootObservation(
        _TOKEN, plan, root, exact_bytes, tuple(words)
    )


def _normalize_runtime_observations(
    plan: AsanInterceptorWriterMonitorPlan,
    rows: object,
) -> tuple[tuple[tuple[str, int], ...], ...]:
    if type(rows) not in {list, tuple} or len(rows) != EXPECTED_SLOT_COUNT:
        _fail("ASan writer runtime observations are malformed")
    normalized: list[tuple[tuple[str, int], ...]] = []
    for ordinal, (row, registration) in enumerate(
        zip(rows, plan.registrations, strict=True)
    ):
        if type(row) is not dict or set(row) != _RUNTIME_ROW_KEYS:
            _fail("ASan writer runtime row shape differs")
        if any(type(value) is not int for value in row.values()):
            _fail("ASan writer runtime row types differ")
        if (
            row["ordinal"] != ordinal
            or row["runtime_slot_address"]
            != registration.runtime_slot_address
            or row["writer_return_runtime_address"]
            != registration.writer_return_runtime_address
            or row["written_value"] <= 0
            or row["post_store_rip"] not in plan.writer_post_store_rips
            or row["entry_trap_code"] not in {1, 128}
            or row["write_trap_code"] not in ASAN_WRITER_WRITE_TRAP_CODES
        ):
            _fail("ASan writer runtime row differs from monitor plan")
        normalized.append(tuple(sorted(row.items())))
    return tuple(normalized)


def bind_asan_interceptor_terminal_targets(
    plan: AsanInterceptorWriterMonitorPlan,
    observation: AsanTerminalRootObservation,
    runtime_observations: object,
) -> AsanTerminalTargetBinding:
    """Bind writer values to equal stopped-root words and held executable bytes."""
    if type(plan) is not AsanInterceptorWriterMonitorPlan:
        raise TypeError("plan must be one exact ASan writer monitor plan")
    if type(observation) is not AsanTerminalRootObservation:
        raise TypeError("observation must be one exact ASan terminal observation")
    plan_state = plan.canonical_bytes()
    observation_state = observation.canonical_bytes()
    if observation._plan is not plan:
        _fail("ASan terminal sources are cross-spliced")
    rows = _normalize_runtime_observations(plan, runtime_observations)
    root = observation._root
    biases = dict(root.load_biases)
    held_by_index = {
        row.object_index: row
        for row in root.held_objects
        if type(row) is RuntimeHeldObject
    }
    targets: list[AsanTerminalBoundTarget] = []
    for ordinal, (word, normalized) in enumerate(
        zip(observation.words, rows, strict=True)
    ):
        runtime_row = dict(normalized)
        if runtime_row["written_value"] != word.runtime_value:
            _fail("ASan writer value differs from terminal root word")
        value = word.runtime_value
        owners: list[tuple[RuntimeHeldObject, RuntimeObjectMap]] = []
        for held in held_by_index.values():
            matches = tuple(
                row
                for row in root.maps
                if type(row) is RuntimeObjectMap
                and row.device == held.device
                and row.inode == held.inode
                and row.permissions == "r-xp"
                and row.start <= value < row.end
            )
            owners.extend((held, row) for row in matches)
        if len(owners) != 1:
            _fail("ASan terminal target lacks one executable held owner")
        held, target_map = owners[0]
        bias = biases.get(held.object_index)
        if type(bias) is not int or value < bias:
            _fail("ASan terminal target lacks exact owner load bias")
        file_offset = target_map.file_offset + value - target_map.start
        raw = observation._held_object_bytes[held.object_index]
        aliases = tuple(
            row
            for row in root.maps
            if type(row) is RuntimeObjectMap
            and row is not target_map
            and row.device == held.device
            and row.inode == held.inode
            and "w" in row.permissions
            and row.file_offset
            <= file_offset
            < row.file_offset + row.end - row.start
        )
        if (
            file_offset < 0
            or file_offset >= len(raw)
            or value - bias >= 1 << 64
            or aliases
        ):
            _fail("ASan terminal target exceeds or aliases held owner bytes")
        window_size = min(16, len(raw) - file_offset)
        targets.append(AsanTerminalBoundTarget(
            ordinal,
            word.slot,
            word.runtime_address,
            runtime_row["written_value"],
            value,
            ObjectRelativeLocation(held.object_index, value - bias),
            file_offset,
            window_size,
            _sha(raw[file_offset : file_offset + window_size]),
        ))
    result = AsanTerminalTargetBinding(
        _TOKEN,
        plan,
        observation,
        rows,
        (plan_state, observation_state),
        tuple(targets),
    )
    result.canonical_bytes()
    return result


__all__ = [
    "AsanInterceptorTerminalBindingError",
    "AsanTerminalBoundTarget",
    "AsanTerminalRootObservation",
    "AsanTerminalRootWord",
    "AsanTerminalTargetBinding",
    "bind_asan_interceptor_terminal_targets",
    "capture_asan_interceptor_terminal_words",
]

"""Nonserializable same-session carriers for G6I10N.

The first carrier joins the terminal observations to the exact G6I10K census
minted after the held run.  The second joins that carrier to the exact G6I10L
frontier built from the same census.  Neither carrier grants verifier or
rollout authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_missing_operand_census import MissingOperandCensus
from .forward_edge_nonzero_addend_terminal import (
    EXPECTED_SLOT_COUNT,
    NonzeroAddendTerminalMonitorPlan,
)
from .forward_edge_nonzero_addend_terminal_immutability import (
    NonzeroAddendTerminalObservation,
)
from .forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
)
from .forward_edge_resolver_rip_frontier_provenance import (
    ResolverRipFrontierProvenanceInventory,
)
from .forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)


SCHEMA_VERSION = 1
TERMINAL_BACKEND = "nonzero-addend-terminal-session-bridge-x86_64-v1"
FRONTIER_BACKEND = "nonzero-addend-frontier-session-bridge-x86_64-v1"
_TERMINAL_TOKEN = object()
_FRONTIER_TOKEN = object()
_LOCK = threading.Lock()
_MINTS: dict[int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]] = {}


class NonzeroAddendSessionBridgeError(RuntimeError):
    """The exact in-process terminal/frontier session join failed closed."""


def _fail(message: str) -> NoReturn:
    raise NonzeroAddendSessionBridgeError(message)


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
        _fail("nonzero-addend session bridge deadline expired")
    return result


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
        raise NonzeroAddendSessionBridgeError(
            "nonzero-addend session bridge is not canonical JSON"
        ) from exc


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _release(key: int, reference: weakref.ReferenceType[object]) -> None:
    with _LOCK:
        current = _MINTS.get(key)
        if current is not None and current[0] is reference:
            _MINTS.pop(key, None)


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)
    reference = weakref.ref(
        owner,
        lambda observed, retained_key=key: _release(retained_key, observed),
    )
    with _LOCK:
        if key in _MINTS:
            _fail("nonzero-addend session bridge mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _LOCK:
        retained = _MINTS.get(id(owner))
    return bool(
        retained is not None
        and retained[0]() is owner
        and retained[1] is witness
        and len(retained[2]) == len(sources)
        and all(left is right for left, right in zip(retained[2], sources, strict=True))
        and hmac.compare_digest(retained[3], state)
    )


def _retained_inventory(census: MissingOperandCensus) -> RuntimeResolverCandidateInventory:
    try:
        resolver = census._source._inventory
        terminal = resolver._binding._source._boundary._plan._source._source
        inventory = terminal._plan._inventory
    except AttributeError as exc:
        raise NonzeroAddendSessionBridgeError(
            "G6I10K census does not retain the exact G6H lineage"
        ) from exc
    if type(inventory) is not RuntimeResolverCandidateInventory:
        _fail("G6I10K census retained an inexact G6H inventory")
    return inventory


def _session_root(census: MissingOperandCensus) -> object:
    try:
        root = census._source._inventory._binding._source._boundary._root_seal
    except AttributeError as exc:
        raise NonzeroAddendSessionBridgeError(
            "G6I10K census does not retain the held-session root seal"
        ) from exc
    return root


def _session_inventory(
    census: MissingOperandCensus,
) -> RuntimeResolverCandidateInventory:
    try:
        inventory = (
            census._source._inventory._binding._source
            ._runtime_resolver_inventory
        )
    except AttributeError as exc:
        raise NonzeroAddendSessionBridgeError(
            "G6I10K census lacks its exact run-B G6H capability"
        ) from exc
    if type(inventory) is not RuntimeResolverCandidateInventory:
        _fail("G6I10K census retained an inexact run-B G6H capability")
    return inventory


def _session_root_identity(census: MissingOperandCensus) -> tuple[int, int, int, int]:
    try:
        causality = census._source._inventory._binding._source
        result = (
            causality.tracee_pid,
            causality.root_entry_runtime_address,
            causality.root_rsp,
            causality.root_ssp,
        )
    except AttributeError as exc:
        raise NonzeroAddendSessionBridgeError(
            "G6I10K census lacks its exact run-B root geometry"
        ) from exc
    if any(type(value) is not int or value <= 0 for value in result):
        _fail("G6I10K census retained malformed run-B root geometry")
    return result


def _observation_state(
    rows: tuple[NonzeroAddendTerminalObservation, ...],
    *,
    phase: str,
    session_sha256: str,
) -> bytes:
    if (
        type(rows) is not tuple
        or len(rows) != EXPECTED_SLOT_COUNT
        or any(type(row) is not NonzeroAddendTerminalObservation for row in rows)
    ):
        _fail("terminal session bridge observations are incomplete")
    payload = []
    for ordinal, row in enumerate(rows):
        item = row.canonical_payload()
        if row.ordinal != ordinal or row.phase != phase or row.session_sha256 != session_sha256:
            _fail("terminal session bridge observation lineage differs")
        payload.append(item)
    return _canonical(payload)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class NonzeroAddendTerminalSessionBridge:
    backend: str
    schema_version: int
    census_sha256: str
    monitor_sha256: str
    ordinary_sha256: str
    pre_observations_sha256: str
    post_observations_sha256: str
    session_sha256: str
    root_identity: tuple[int, int, int, int]
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _census: MissingOperandCensus = field(repr=False, compare=False)
    _inventory: RuntimeResolverCandidateInventory = field(repr=False, compare=False)
    _monitor: NonzeroAddendTerminalMonitorPlan = field(repr=False, compare=False)
    _ordinary: OrdinaryPltSlotImmutabilityEvidence = field(repr=False, compare=False)
    _pre: tuple[NonzeroAddendTerminalObservation, ...] = field(repr=False, compare=False)
    _post: tuple[NonzeroAddendTerminalObservation, ...] = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes, bytes, bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        census: MissingOperandCensus,
        inventory: RuntimeResolverCandidateInventory,
        monitor: NonzeroAddendTerminalMonitorPlan,
        ordinary: OrdinaryPltSlotImmutabilityEvidence,
        pre: tuple[NonzeroAddendTerminalObservation, ...],
        post: tuple[NonzeroAddendTerminalObservation, ...],
        states: tuple[bytes, bytes, bytes, bytes, bytes],
    ) -> None:
        if token is not _TERMINAL_TOKEN:
            raise TypeError("terminal session bridge is factory-minted")
        census_state, monitor_state, ordinary_state, pre_state, post_state = states
        values: dict[str, object] = {
            "backend": TERMINAL_BACKEND,
            "schema_version": SCHEMA_VERSION,
            "census_sha256": _sha(census_state),
            "monitor_sha256": _sha(monitor_state),
            "ordinary_sha256": _sha(ordinary_state),
            "pre_observations_sha256": _sha(pre_state),
            "post_observations_sha256": _sha(post_state),
            "session_sha256": ordinary.session_sha256,
            "root_identity": (ordinary.root_tid, ordinary.root_rip, ordinary.root_rsp, ordinary.root_ssp),
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_census": census,
            "_inventory": inventory,
            "_monitor": monitor,
            "_ordinary": ordinary,
            "_pre": pre,
            "_post": post,
            "_source_states": states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "census_sha256": self.census_sha256,
            "flags": {
                "non_authoritative": self.non_authoritative,
                "rollout_authority": self.rollout_authority,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "monitor_sha256": self.monitor_sha256,
            "ordinary_sha256": self.ordinary_sha256,
            "post_observations_sha256": self.post_observations_sha256,
            "pre_observations_sha256": self.pre_observations_sha256,
            "root_identity": list(self.root_identity),
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
        }

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload())

    def _sources(self) -> tuple[object, ...]:
        return (self._census, self._inventory, self._monitor, self._ordinary, self._pre, self._post, self._source_states, self._state)

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (
            AttributeError,
            TypeError,
            ValueError,
            NonzeroAddendSessionBridgeError,
        ):
            return False
        return bool(
            type(self) is NonzeroAddendTerminalSessionBridge
            and type(_retained_inventory(self._census))
            is RuntimeResolverCandidateInventory
            and _session_inventory(self._census) is self._inventory
            and self._monitor._inventory is self._inventory
            and self._ordinary._plan is self._monitor._ordinary_plan
            and self._inventory._root_seal is _session_root(self._census)
            and self.root_identity == _session_root_identity(self._census)
            and type(self._source_states) is tuple
            and len(self._source_states) == 5
            and all(
                type(item) is bytes and bool(item)
                for item in self._source_states
            )
            and self.census_sha256 == _sha(self._source_states[0])
            and self.monitor_sha256 == _sha(self._source_states[1])
            and self.ordinary_sha256 == _sha(self._source_states[2])
            and self.pre_observations_sha256 == _sha(self._source_states[3])
            and self.post_observations_sha256 == _sha(self._source_states[4])
            and self.session_sha256 == self._ordinary.session_sha256
            and self.root_identity
            == (
                self._ordinary.root_tid,
                self._ordinary.root_rip,
                self._ordinary.root_rsp,
                self._ordinary.root_ssp,
            )
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.verifier_authority is False
            and self.rollout_authority is False
            and self.test_evolution_authority is False
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == TERMINAL_BACKEND
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        states = (
            self._census.canonical_bytes(deadline),
            self._monitor.canonical_bytes(),
            self._ordinary.canonical_bytes(),
            _observation_state(self._pre, phase="pre", session_sha256=self.session_sha256),
            _observation_state(self._post, phase="post_kill_all", session_sha256=self.session_sha256),
        )
        state = self._state_bytes()
        if (
            type(self) is not NonzeroAddendTerminalSessionBridge
            or type(_retained_inventory(self._census))
            is not RuntimeResolverCandidateInventory
            or _session_inventory(self._census) is not self._inventory
            or self._monitor._inventory is not self._inventory
            or self._ordinary._plan is not self._monitor._ordinary_plan
            or self._inventory._root_seal is not _session_root(self._census)
            or self.root_identity != _session_root_identity(self._census)
            or not hmac.compare_digest(states[0], self._source_states[0])
            or not hmac.compare_digest(states[1], self._source_states[1])
            or not hmac.compare_digest(states[2], self._source_states[2])
            or not hmac.compare_digest(states[3], self._source_states[3])
            or not hmac.compare_digest(states[4], self._source_states[4])
            or self.session_sha256 != self._ordinary.session_sha256
            or self.root_identity != (self._ordinary.root_tid, self._ordinary.root_rip, self._ordinary.root_rsp, self._ordinary.root_ssp)
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
            or self.non_authoritative is not True
        ):
            _fail("terminal session bridge is stale, forged, or cross-spliced")
        return state

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("NonzeroAddendTerminalSessionBridge cannot be serialized")


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class NonzeroAddendFrontierSessionBridge:
    backend: str
    schema_version: int
    terminal_bridge_sha256: str
    frontier_sha256: str
    session_sha256: str
    root_identity: tuple[int, int, int, int]
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _terminal: NonzeroAddendTerminalSessionBridge = field(repr=False, compare=False)
    _frontier: ResolverRipFrontierProvenanceInventory = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, terminal: NonzeroAddendTerminalSessionBridge, frontier: ResolverRipFrontierProvenanceInventory, states: tuple[bytes, bytes]) -> None:
        if token is not _FRONTIER_TOKEN:
            raise TypeError("frontier session bridge is factory-minted")
        values: dict[str, object] = {
            "backend": FRONTIER_BACKEND,
            "schema_version": SCHEMA_VERSION,
            "terminal_bridge_sha256": _sha(states[0]),
            "frontier_sha256": _sha(states[1]),
            "session_sha256": terminal.session_sha256,
            "root_identity": terminal.root_identity,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_terminal": terminal,
            "_frontier": frontier,
            "_source_states": states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "flags": {"non_authoritative": self.non_authoritative, "rollout_authority": self.rollout_authority, "test_evolution_authority": self.test_evolution_authority, "verifier_authority": self.verifier_authority},
            "frontier_sha256": self.frontier_sha256,
            "root_identity": list(self.root_identity),
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "terminal_bridge_sha256": self.terminal_bridge_sha256,
        }

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload())

    def _sources(self) -> tuple[object, ...]:
        return (self._terminal, self._frontier, self._source_states, self._state)

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (
            AttributeError,
            TypeError,
            ValueError,
            NonzeroAddendSessionBridgeError,
        ):
            return False
        return bool(
            type(self) is NonzeroAddendFrontierSessionBridge
            and self._frontier._current_census is self._terminal._census
            and self.session_sha256 == self._terminal.session_sha256
            and self.root_identity == self._terminal.root_identity
            and type(self._source_states) is tuple
            and len(self._source_states) == 2
            and all(
                type(item) is bytes and bool(item)
                for item in self._source_states
            )
            and self.terminal_bridge_sha256 == _sha(self._source_states[0])
            and self.frontier_sha256 == _sha(self._source_states[1])
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.verifier_authority is False
            and self.rollout_authority is False
            and self.test_evolution_authority is False
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == FRONTIER_BACKEND
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        states = (self._terminal.canonical_bytes(deadline), self._frontier.canonical_bytes(deadline))
        state = self._state_bytes()
        if (
            type(self) is not NonzeroAddendFrontierSessionBridge
            or self._frontier._current_census is not self._terminal._census
            or self.session_sha256 != self._terminal.session_sha256
            or self.root_identity != self._terminal.root_identity
            or not hmac.compare_digest(states[0], self._source_states[0])
            or not hmac.compare_digest(states[1], self._source_states[1])
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
            or self.non_authoritative is not True
        ):
            _fail("frontier session bridge is stale, forged, or cross-spliced")
        return state

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("NonzeroAddendFrontierSessionBridge cannot be serialized")


def bind_nonzero_addend_terminal_session_bridge(
    census: MissingOperandCensus,
    monitor: NonzeroAddendTerminalMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    pre_observations: tuple[NonzeroAddendTerminalObservation, ...],
    post_observations: tuple[NonzeroAddendTerminalObservation, ...],
    *,
    deadline_monotonic: float | None = None,
) -> NonzeroAddendTerminalSessionBridge:
    deadline = _deadline(deadline_monotonic)
    if type(census) is not MissingOperandCensus or type(monitor) is not NonzeroAddendTerminalMonitorPlan or type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence:
        raise TypeError("terminal session bridge requires exact source types")
    _retained_inventory(census)
    inventory = monitor._inventory
    if (
        type(inventory) is not RuntimeResolverCandidateInventory
        or inventory is not _session_inventory(census)
        or inventory._root_seal is not _session_root(census)
        or ordinary._plan is not monitor._ordinary_plan
        or (
            ordinary.root_tid,
            ordinary.root_rip,
            ordinary.root_rsp,
            ordinary.root_ssp,
        )
        != _session_root_identity(census)
    ):
        _fail("terminal session bridge crossed held-session G6H identity")
    states = (
        census.canonical_bytes(deadline),
        monitor.canonical_bytes(),
        ordinary.canonical_bytes(),
        _observation_state(pre_observations, phase="pre", session_sha256=ordinary.session_sha256),
        _observation_state(post_observations, phase="post_kill_all", session_sha256=ordinary.session_sha256),
    )
    result = NonzeroAddendTerminalSessionBridge(_TERMINAL_TOKEN, census, inventory, monitor, ordinary, pre_observations, post_observations, states)
    if not result._fast_validate():
        _fail("terminal session bridge failed local mint validation")
    return result


def bind_nonzero_addend_frontier_session_bridge(
    terminal: NonzeroAddendTerminalSessionBridge,
    frontier: ResolverRipFrontierProvenanceInventory,
    *,
    deadline_monotonic: float | None = None,
) -> NonzeroAddendFrontierSessionBridge:
    deadline = _deadline(deadline_monotonic)
    if type(terminal) is not NonzeroAddendTerminalSessionBridge or type(frontier) is not ResolverRipFrontierProvenanceInventory:
        raise TypeError("frontier session bridge requires exact source types")
    if frontier._current_census is not terminal._census:
        _fail("frontier session bridge crossed G6I10K identity")
    states = (terminal.canonical_bytes(deadline), frontier.canonical_bytes(deadline))
    result = NonzeroAddendFrontierSessionBridge(_FRONTIER_TOKEN, terminal, frontier, states)
    if not result._fast_validate():
        _fail("frontier session bridge failed local mint validation")
    return result


__all__ = [
    "FRONTIER_BACKEND",
    "NonzeroAddendFrontierSessionBridge",
    "NonzeroAddendSessionBridgeError",
    "NonzeroAddendTerminalSessionBridge",
    "SCHEMA_VERSION",
    "TERMINAL_BACKEND",
    "bind_nonzero_addend_frontier_session_bridge",
    "bind_nonzero_addend_terminal_session_bridge",
]

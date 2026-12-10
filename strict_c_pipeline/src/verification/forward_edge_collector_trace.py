"""Pure host-side transition contract for one immutable collector snapshot.

The contract prepares one exact resume ticket from stopped registers and live
block bytes, then validates the immediate post-stop registers and CALL/RET
return slots.  It does not read a process or issue ptrace requests itself, so
live provenance, gap-free history, confinement, and every authority stay false.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Callable, NamedTuple, NoReturn

from .forward_edge_collector_session import (
    SCHEMA_VERSION as COLLECTOR_SNAPSHOT_SCHEMA_VERSION,
    CollectorBlock,
    CollectorSessionError,
    CollectorSessionSnapshot,
)


SCHEMA_VERSION = 1
BACKEND = "host-collector-transition-contract-x86_64-v1"
_UINT64_MAX = (1 << 64) - 1
_MAX_TRANSITIONS = 100_000
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_SESSION_TOKEN = object()
_TICKET_TOKEN = object()
_RESULT_TOKEN = object()
_NODE_TOKEN = object()
_ReadWord = Callable[[int], int]


class CollectorTraceError(RuntimeError):
    """One modeled collector resume/stop transition failed closed."""


class CollectorStopState(NamedTuple):
    """Exact stopped register subset owned by the future host collector."""

    tid: int
    rip: int
    rsp: int
    ssp: int


class CollectorTransition(NamedTuple):
    """One accepted immediate resume/stop pair in primitive form."""

    ordinal: int
    before: CollectorStopState
    after: CollectorStopState
    block_start_rip: int
    block_end_rip: int
    terminator: str
    source_block_sha256: str
    ticket_sha256: str


@dataclass(frozen=True, slots=True, init=False)
class _TransitionNode:
    previous: _TransitionNode | None
    transition: CollectorTransition
    count: int
    chain_sha256: str
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        previous: _TransitionNode | None,
        transition: CollectorTransition,
        count: int,
        chain_sha256: str,
    ) -> None:
        if token is not _NODE_TOKEN:
            raise TypeError("collector transition node is session-minted")
        object.__setattr__(self, "previous", previous)
        object.__setattr__(self, "transition", transition)
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "chain_sha256", chain_sha256)
        object.__setattr__(self, "_provenance", token)


def _positive_uint64(value: object, label: str) -> int:
    if type(value) is not int or not 0 < value <= _UINT64_MAX:
        raise CollectorTraceError(f"collector {label} must be a positive uint64")
    return value


def _stop(value: object, label: str) -> CollectorStopState:
    if type(value) is not CollectorStopState:
        raise CollectorTraceError(f"collector {label} has the wrong exact type")
    if type(value.tid) is not int or not 0 < value.tid <= (1 << 32) - 1:
        raise CollectorTraceError(f"collector {label} TID is malformed")
    _positive_uint64(value.rip, f"{label} RIP")
    _positive_uint64(value.rsp, f"{label} RSP")
    _positive_uint64(value.ssp, f"{label} SSP")
    return value


def _checked_add(value: int, delta: int, label: str) -> int:
    _positive_uint64(value, label)
    if type(delta) is not int:
        raise CollectorTraceError(f"collector {label} delta is malformed")
    result = value + delta
    if not 0 < result <= _UINT64_MAX:
        raise CollectorTraceError(f"collector {label} transition exceeds uint64")
    return result


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


def _stop_payload(value: CollectorStopState) -> list[int]:
    return [value.tid, value.rip, value.rsp, value.ssp]


def _initial_chain(
    snapshot_sha256: str,
    initial_stop: CollectorStopState,
    session_binding_sha256: str | None = None,
) -> str:
    if session_binding_sha256 is not None:
        if (
            type(session_binding_sha256) is not str
            or _SHA256_RE.fullmatch(session_binding_sha256) is None
        ):
            raise CollectorTraceError(
                "collector session binding must be lowercase SHA-256"
            )
        return hashlib.sha256(
            b"c-models-collector-transition-chain-v2\0"
            + _canonical_bytes({
                "initial_stop": _stop_payload(initial_stop),
                "session_binding_sha256": session_binding_sha256,
                "snapshot_sha256": snapshot_sha256,
            })
        ).hexdigest()
    return hashlib.sha256(
        b"c-models-collector-transition-chain-v1\0"
        + _canonical_bytes({
            "initial_stop": _stop_payload(initial_stop),
            "snapshot_sha256": snapshot_sha256,
        })
    ).hexdigest()


def _transition_chain(
    previous_chain: str,
    transition: CollectorTransition,
) -> str:
    return hashlib.sha256(
        b"c-models-collector-transition-link-v1\0"
        + bytes.fromhex(previous_chain)
        + _canonical_bytes({
            "after": _stop_payload(transition.after),
            "before": _stop_payload(transition.before),
            "block_end_rip": transition.block_end_rip,
            "block_start_rip": transition.block_start_rip,
            "ordinal": transition.ordinal,
            "source_block_sha256": transition.source_block_sha256,
            "terminator": transition.terminator,
            "ticket_sha256": transition.ticket_sha256,
        })
    ).hexdigest()


def _read_word(reader: _ReadWord, address: int, label: str) -> int:
    if not callable(reader):
        raise CollectorTraceError(f"collector {label} reader is not callable")
    _positive_uint64(address, f"{label} address")
    try:
        value = reader(address)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise CollectorTraceError(
            f"collector {label} read failed: {type(exc).__name__}"
        ) from exc
    return _positive_uint64(value, f"{label} word")


def _execution_successors(
    block: CollectorBlock,
    *,
    return_rip: int | None = None,
) -> tuple[int, ...]:
    """Return only RIPs a completed PTRACE_SINGLEBLOCK may report."""
    if type(block) is not CollectorBlock:
        raise CollectorTraceError("collector block has the wrong exact type")
    terminator = block.terminator
    if terminator == "call_direct":
        values = (block.direct_target_rip,)
    elif terminator == "call_indirect":
        values = block.indirect_target_rips
    elif terminator == "jump_direct":
        values = (block.direct_target_rip,)
    elif terminator == "jump_indirect":
        values = block.indirect_target_rips
    elif terminator == "conditional":
        values = (block.fallthrough_rip, block.direct_target_rip)
    elif terminator == "syscall":
        values = (block.fallthrough_rip,)
    elif terminator == "ret":
        values = (return_rip,)
    elif terminator == "trap":
        values = ()
    else:
        raise CollectorTraceError("collector block terminator is unsupported")
    if any(type(value) is not int or not 0 < value <= _UINT64_MAX for value in values):
        raise CollectorTraceError("collector execution successor is malformed")
    canonical = tuple(sorted(set(values)))
    if terminator != "trap" and not canonical:
        raise CollectorTraceError("collector block has no execution successor")
    return canonical


def _expected_ssp(block: CollectorBlock, before: CollectorStopState) -> int:
    if block.terminator in {"call_direct", "call_indirect"}:
        return _checked_add(before.ssp, -8, "SSP")
    if block.terminator == "ret":
        return _checked_add(before.ssp, 8, "SSP")
    return before.ssp


def _ticket_payload(
    *,
    snapshot_sha256: str,
    chain_sha256: str,
    ordinal: int,
    before: CollectorStopState,
    block: CollectorBlock,
    expected_rsp: int,
    expected_ssp: int,
    expected_next_rips: tuple[int, ...],
    return_slot_rip: int | None,
    session_binding_sha256: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "before": _stop_payload(before),
        "block_end_rip": block.end_rip,
        "block_start_rip": block.start_rip,
        "chain_sha256": chain_sha256,
        "expected_next_rips": list(expected_next_rips),
        "expected_rsp": expected_rsp,
        "expected_ssp": expected_ssp,
        "ordinal": ordinal,
        "return_slot_rip": return_slot_rip,
        "snapshot_sha256": snapshot_sha256,
        "source_block_sha256": block.source_block_sha256,
        "terminator": block.terminator,
    }
    if session_binding_sha256 is not None:
        payload["session_binding_sha256"] = session_binding_sha256
    return payload


@dataclass(frozen=True, slots=True, init=False)
class CollectorResumeTicket:
    """Session-minted one-shot permission for one exact modeled resume."""

    ordinal: int
    before: CollectorStopState
    block_start_rip: int
    block_end_rip: int
    terminator: str
    expected_rsp: int
    expected_ssp: int
    expected_next_rips: tuple[int, ...]
    return_slot_rip: int | None
    source_block_sha256: str
    snapshot_sha256: str
    chain_sha256: str
    ticket_sha256: str
    session_binding_sha256: str | None
    _block: CollectorBlock = field(repr=False, compare=False)
    _session_token: object = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        ordinal: int,
        before: CollectorStopState,
        block: CollectorBlock,
        expected_rsp: int,
        expected_ssp: int,
        expected_next_rips: tuple[int, ...],
        return_slot_rip: int | None,
        snapshot_sha256: str,
        chain_sha256: str,
        session_token: object,
        session_binding_sha256: str | None,
    ) -> None:
        if token is not _TICKET_TOKEN:
            raise TypeError("CollectorResumeTicket is session-minted")
        payload = _ticket_payload(
            snapshot_sha256=snapshot_sha256,
            chain_sha256=chain_sha256,
            ordinal=ordinal,
            before=before,
            block=block,
            expected_rsp=expected_rsp,
            expected_ssp=expected_ssp,
            expected_next_rips=expected_next_rips,
            return_slot_rip=return_slot_rip,
            session_binding_sha256=session_binding_sha256,
        )
        values = {
            "ordinal": ordinal,
            "before": before,
            "block_start_rip": block.start_rip,
            "block_end_rip": block.end_rip,
            "terminator": block.terminator,
            "expected_rsp": expected_rsp,
            "expected_ssp": expected_ssp,
            "expected_next_rips": expected_next_rips,
            "return_slot_rip": return_slot_rip,
            "source_block_sha256": block.source_block_sha256,
            "snapshot_sha256": snapshot_sha256,
            "chain_sha256": chain_sha256,
            "ticket_sha256": hashlib.sha256(
                (
                    b"c-models-collector-resume-ticket-v2\0"
                    if session_binding_sha256 is not None
                    else b"c-models-collector-resume-ticket-v1\0"
                )
                + _canonical_bytes(payload)
            ).hexdigest(),
            "session_binding_sha256": session_binding_sha256,
            "_block": block,
            "_session_token": session_token,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("CollectorResumeTicket cannot be serialized as authority")


@dataclass(frozen=True, slots=True, init=False)
class CollectorTraceResult:
    """Terminal pure transcript result; deliberately grants no live claim."""

    snapshot_sha256: str
    initial_stop: CollectorStopState
    final_stop: CollectorStopState
    transition_count: int
    transcript_sha256: str
    session_binding_sha256: str | None
    terminal_block_sha256: str
    schema_version: int
    backend: str
    resume_stop_contract_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        snapshot_sha256: str,
        initial_stop: CollectorStopState,
        final_stop: CollectorStopState,
        transition_count: int,
        transcript_sha256: str,
        terminal_block_sha256: str,
        session_binding_sha256: str | None,
    ) -> None:
        if token is not _RESULT_TOKEN:
            raise TypeError("CollectorTraceResult is session-minted")
        values = {
            "snapshot_sha256": snapshot_sha256,
            "initial_stop": initial_stop,
            "final_stop": final_stop,
            "transition_count": transition_count,
            "transcript_sha256": transcript_sha256,
            "session_binding_sha256": session_binding_sha256,
            "terminal_block_sha256": terminal_block_sha256,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "resume_stop_contract_bound": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("CollectorTraceResult cannot be serialized as authority")


@dataclass(frozen=True, slots=True, init=False)
class CollectorTraceSession:
    """Mutable-by-method hash-chain state for a future host ptrace driver."""

    snapshot_sha256: str
    initial_stop: CollectorStopState
    current_stop: CollectorStopState
    transition_count: int
    transcript_sha256: str
    session_binding_sha256: str | None
    schema_version: int
    backend: str
    resume_stop_contract_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _snapshot: CollectorSessionSnapshot = field(repr=False, compare=False)
    _snapshot_identity: object = field(repr=False, compare=False)
    _pending: CollectorResumeTicket | None = field(repr=False, compare=False)
    _node: _TransitionNode | None = field(repr=False, compare=False)
    _session_token: object = field(repr=False, compare=False)
    _session_binding_identity: str | None = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        snapshot: CollectorSessionSnapshot,
        initial_stop: CollectorStopState,
        session_binding_sha256: str | None = None,
    ) -> None:
        if token is not _SESSION_TOKEN:
            raise TypeError("CollectorTraceSession is builder-minted")
        if session_binding_sha256 is not None and (
            type(session_binding_sha256) is not str
            or _SHA256_RE.fullmatch(session_binding_sha256) is None
        ):
            raise CollectorTraceError(
                "collector session binding must be lowercase SHA-256"
            )
        seed = _initial_chain(
            snapshot.snapshot_sha256,
            initial_stop,
            session_binding_sha256,
        )
        values = {
            "snapshot_sha256": snapshot.snapshot_sha256,
            "initial_stop": initial_stop,
            "current_stop": initial_stop,
            "transition_count": 0,
            "transcript_sha256": seed,
            "session_binding_sha256": session_binding_sha256,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "resume_stop_contract_bound": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "_snapshot": snapshot,
            "_snapshot_identity": snapshot,
            "_pending": None,
            "_node": None,
            "_session_token": object(),
            "_session_binding_identity": session_binding_sha256,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self._require_state()

    def _require_state(self) -> None:
        try:
            valid = (
                type(self) is CollectorTraceSession
                and self._provenance is _SESSION_TOKEN
                and type(self._snapshot) is CollectorSessionSnapshot
                and self._snapshot is self._snapshot_identity
                and self._snapshot.schema_version
                == COLLECTOR_SNAPSHOT_SCHEMA_VERSION
                and self.snapshot_sha256 == self._snapshot.snapshot_sha256
                and type(self._session_token) is object
                and self.session_binding_sha256
                == self._session_binding_identity
                and type(self.transition_count) is int
                and 0 <= self.transition_count <= _MAX_TRANSITIONS
                and type(self.transcript_sha256) is str
                and _SHA256_RE.fullmatch(self.transcript_sha256) is not None
                and (
                    self.session_binding_sha256 is None
                    or (
                        type(self.session_binding_sha256) is str
                        and _SHA256_RE.fullmatch(self.session_binding_sha256)
                        is not None
                    )
                )
                and self.schema_version == SCHEMA_VERSION
                and self.backend == BACKEND
                and self.resume_stop_contract_bound is True
                and self.live_collector_provenance_bound is False
                and self.gap_free_history is False
                and self.confinement_complete is False
                and self.non_authoritative is True
                and self.verifier_authority is False
                and self.rollout_authority is False
            )
            _stop(self.initial_stop, "initial stop")
            _stop(self.current_stop, "current stop")
            if self.current_stop.tid != self.initial_stop.tid:
                valid = False
            if self._pending is not None and (
                type(self._pending) is not CollectorResumeTicket
                or self._pending._session_token is not self._session_token
            ):
                valid = False
            if self.transition_count == 0:
                if (
                    self._node is not None
                    or self.current_stop != self.initial_stop
                    or self.transcript_sha256
                    != _initial_chain(
                        self.snapshot_sha256,
                        self.initial_stop,
                        self.session_binding_sha256,
                    )
                ):
                    valid = False
            elif (
                type(self._node) is not _TransitionNode
                or self._node._provenance is not _NODE_TOKEN
                or self._node.count != self.transition_count
                or self._node.chain_sha256 != self.transcript_sha256
                or self._node.transition.after != self.current_stop
            ):
                valid = False
            else:
                previous = self._node.previous
                previous_count = 0 if previous is None else previous.count
                previous_chain = (
                    _initial_chain(
                        self.snapshot_sha256,
                        self.initial_stop,
                        self.session_binding_sha256,
                    )
                    if previous is None
                    else previous.chain_sha256
                )
                previous_stop = (
                    self.initial_stop
                    if previous is None
                    else previous.transition.after
                )
                if (
                    (previous is not None and (
                        type(previous) is not _TransitionNode
                        or previous._provenance is not _NODE_TOKEN
                    ))
                    or self._node.count != previous_count + 1
                    or self._node.transition.ordinal != previous_count
                    or self._node.transition.before != previous_stop
                    or self._node.chain_sha256
                    != _transition_chain(previous_chain, self._node.transition)
                ):
                    valid = False
        except (
            AttributeError,
            CollectorSessionError,
            CollectorTraceError,
            TypeError,
            ValueError,
        ):
            valid = False
        if not valid:
            raise CollectorTraceError("collector session state seal changed")

    def prepare_resume(
        self,
        live_bytes: bytes,
        read_word: _ReadWord,
    ) -> CollectorResumeTicket:
        """Attest one current block and mint one one-shot resume ticket."""
        self._require_state()
        if self._pending is not None:
            raise CollectorTraceError("collector resume ticket is already pending")
        if self.transition_count >= _MAX_TRANSITIONS:
            raise CollectorTraceError("collector transition capacity exceeded")
        block = self._snapshot.block_at(self.current_stop.rip)
        if block is None:
            raise CollectorTraceError("collector current RIP lacks one sealed block")
        if not self._snapshot.attests_live_bytes(block, live_bytes):
            raise CollectorTraceError("collector live block bytes differ from snapshot")
        if block.terminator == "trap":
            raise CollectorTraceError("collector terminal trap cannot be resumed")

        return_slot_rip: int | None = None
        if block.terminator == "ret":
            stack_rip = _read_word(read_word, self.current_stop.rsp, "RET stack")
            shadow_rip = _read_word(read_word, self.current_stop.ssp, "RET shadow")
            if stack_rip != shadow_rip:
                raise CollectorTraceError("collector RET ordinary and shadow slots differ")
            if self._snapshot.block_at(stack_rip) is None:
                raise CollectorTraceError("collector RET target lacks one sealed block")
            return_slot_rip = stack_rip

        expected_rsp = self._snapshot.rsp_after(block, self.current_stop.rsp)
        expected_ssp = _expected_ssp(block, self.current_stop)
        expected_next_rips = _execution_successors(
            block,
            return_rip=return_slot_rip,
        )
        ticket = CollectorResumeTicket(
            _TICKET_TOKEN,
            ordinal=self.transition_count,
            before=self.current_stop,
            block=block,
            expected_rsp=expected_rsp,
            expected_ssp=expected_ssp,
            expected_next_rips=expected_next_rips,
            return_slot_rip=return_slot_rip,
            snapshot_sha256=self.snapshot_sha256,
            chain_sha256=self.transcript_sha256,
            session_token=self._session_token,
            session_binding_sha256=self.session_binding_sha256,
        )
        object.__setattr__(self, "_pending", ticket)
        return ticket

    def complete_stop(
        self,
        ticket: CollectorResumeTicket,
        after: CollectorStopState,
        read_word: _ReadWord,
    ) -> CollectorTransition:
        """Consume the exact ticket against one immediate post-stop record."""
        self._require_state()
        if (
            type(ticket) is not CollectorResumeTicket
            or ticket is not self._pending
            or ticket._provenance is not _TICKET_TOKEN
            or ticket._session_token is not self._session_token
        ):
            raise CollectorTraceError("collector resume ticket is stale or foreign")
        after = _stop(after, "post-stop")
        if (
            after.tid != ticket.before.tid
            or after.rip not in ticket.expected_next_rips
            or after.rsp != ticket.expected_rsp
            or after.ssp != ticket.expected_ssp
        ):
            raise CollectorTraceError("collector post-stop transition differs from ticket")
        block = self._snapshot.block_at(ticket.block_start_rip)
        if block is not ticket._block:
            raise CollectorTraceError("collector ticket block changed before stop")
        expected_ticket_sha256 = hashlib.sha256(
            (
                b"c-models-collector-resume-ticket-v2\0"
                if self.session_binding_sha256 is not None
                else b"c-models-collector-resume-ticket-v1\0"
            )
            + _canonical_bytes(_ticket_payload(
                snapshot_sha256=self.snapshot_sha256,
                chain_sha256=self.transcript_sha256,
                ordinal=ticket.ordinal,
                before=ticket.before,
                block=block,
                expected_rsp=ticket.expected_rsp,
                expected_ssp=ticket.expected_ssp,
                expected_next_rips=ticket.expected_next_rips,
                return_slot_rip=ticket.return_slot_rip,
                session_binding_sha256=self.session_binding_sha256,
            ))
        ).hexdigest()
        if (
            ticket.ordinal != self.transition_count
            or ticket.before != self.current_stop
            or ticket.snapshot_sha256 != self.snapshot_sha256
            or ticket.chain_sha256 != self.transcript_sha256
            or ticket.session_binding_sha256 != self.session_binding_sha256
            or ticket.ticket_sha256 != expected_ticket_sha256
        ):
            raise CollectorTraceError("collector resume ticket binding is stale")

        if block.terminator in {"call_direct", "call_indirect"}:
            return_rip = block.fallthrough_rip
            if type(return_rip) is not int:
                raise CollectorTraceError("collector CALL lacks exact return RIP")
            stack_rip = _read_word(read_word, after.rsp, "CALL stack")
            shadow_rip = _read_word(read_word, after.ssp, "CALL shadow")
            if stack_rip != return_rip or shadow_rip != return_rip:
                raise CollectorTraceError("collector CALL return slots differ from fallthrough")

        transition = CollectorTransition(
            ticket.ordinal,
            ticket.before,
            after,
            block.start_rip,
            block.end_rip,
            block.terminator,
            block.source_block_sha256,
            ticket.ticket_sha256,
        )
        next_count = self.transition_count + 1
        next_chain = _transition_chain(self.transcript_sha256, transition)
        node = _TransitionNode(
            _NODE_TOKEN,
            previous=self._node,
            transition=transition,
            count=next_count,
            chain_sha256=next_chain,
        )
        object.__setattr__(self, "current_stop", after)
        object.__setattr__(self, "transition_count", next_count)
        object.__setattr__(self, "transcript_sha256", next_chain)
        object.__setattr__(self, "_node", node)
        object.__setattr__(self, "_pending", None)
        self._require_state()
        return transition

    def finish_terminal(self, live_bytes: bytes) -> CollectorTraceResult:
        """Finish only at one exact sealed terminal trap without another resume."""
        self._require_state()
        if self._pending is not None:
            raise CollectorTraceError("collector cannot finish with a pending resume")
        block = self._snapshot.block_at(self.current_stop.rip)
        if (
            block is None
            or block.terminator != "trap"
            or _execution_successors(block)
            or not self._snapshot.attests_live_bytes(block, live_bytes)
        ):
            raise CollectorTraceError("collector terminal stop is not one sealed trap")
        return CollectorTraceResult(
            _RESULT_TOKEN,
            snapshot_sha256=self.snapshot_sha256,
            initial_stop=self.initial_stop,
            final_stop=self.current_stop,
            transition_count=self.transition_count,
            transcript_sha256=self.transcript_sha256,
            terminal_block_sha256=block.source_block_sha256,
            session_binding_sha256=self.session_binding_sha256,
        )

    def transitions(self) -> tuple[CollectorTransition, ...]:
        """Materialize the bounded hash-chain only at an explicit audit boundary."""
        self._require_state()
        nodes: list[_TransitionNode] = []
        node = self._node
        while node is not None:
            if (
                type(node) is not _TransitionNode
                or node._provenance is not _NODE_TOKEN
            ):
                raise CollectorTraceError("collector transcript node is stale")
            nodes.append(node)
            node = node.previous
            if len(nodes) > _MAX_TRANSITIONS:
                raise CollectorTraceError("collector transcript chain exceeds capacity")
        nodes.reverse()
        if len(nodes) != self.transition_count:
            raise CollectorTraceError("collector transcript count is stale")

        rows: list[CollectorTransition] = []
        previous_chain = _initial_chain(
            self.snapshot_sha256,
            self.initial_stop,
            self.session_binding_sha256,
        )
        previous_stop = self.initial_stop
        for expected_count, current in enumerate(nodes, start=1):
            transition = current.transition
            if type(transition) is not CollectorTransition:
                raise CollectorTraceError("collector transcript transition is stale")
            before = _stop(transition.before, "transcript before stop")
            after = _stop(transition.after, "transcript after stop")
            block = self._snapshot.block_at(transition.block_start_rip)
            if (
                current.count != expected_count
                or transition.ordinal != expected_count - 1
                or before != previous_stop
                or block is None
                or transition.block_end_rip != block.end_rip
                or transition.terminator != block.terminator
                or transition.source_block_sha256 != block.source_block_sha256
                or _SHA256_RE.fullmatch(transition.ticket_sha256) is None
                or current.chain_sha256
                != _transition_chain(previous_chain, transition)
            ):
                raise CollectorTraceError("collector transcript link is stale")
            rows.append(transition)
            previous_chain = current.chain_sha256
            previous_stop = after
        if previous_chain != self.transcript_sha256 or previous_stop != self.current_stop:
            raise CollectorTraceError("collector transcript head is stale")
        return tuple(rows)

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("CollectorTraceSession cannot be serialized as authority")


def begin_collector_trace(
    snapshot: CollectorSessionSnapshot,
    initial_stop: CollectorStopState,
    *,
    session_binding_sha256: str | None = None,
) -> CollectorTraceSession:
    """Start at the snapshot's sole ordered-root entry and exact tracee PID."""
    if type(snapshot) is not CollectorSessionSnapshot:
        raise TypeError("collector trace requires an exact collector snapshot")
    if snapshot.schema_version != COLLECTOR_SNAPSHOT_SCHEMA_VERSION:
        raise CollectorTraceError(
            "typed collector snapshot requires a typed trace contract"
        )
    initial_stop = _stop(initial_stop, "initial stop")
    try:
        ordered_roots = tuple(
            block for block in snapshot.blocks if block.source_kind == "ordered_root"
        )
    except CollectorSessionError as exc:
        raise CollectorTraceError("collector snapshot is stale") from exc
    if (
        len(ordered_roots) != 1
        or initial_stop.tid != snapshot.snapshot_pid
        or initial_stop.rip != ordered_roots[0].start_rip
    ):
        raise CollectorTraceError("collector initial stop differs from snapshot root")
    return CollectorTraceSession(
        _SESSION_TOKEN,
        snapshot=snapshot,
        initial_stop=initial_stop,
        session_binding_sha256=session_binding_sha256,
    )

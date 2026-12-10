"""Fail-closed transcript model for the default-off forward-edge CFI oracle."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
from itertools import islice
from typing import Iterable, Mapping

from .forward_edge_disassembly import DisassemblyManifest


BACKEND = "linux-ptrace-singleblock-cfi-x86_64-v1"

_CALL_KINDS = frozenset({"call_direct", "call_indirect"})
_JUMP_KINDS = frozenset({"jump_direct", "jump_indirect", "conditional"})
_EDGE_KINDS = _CALL_KINDS | _JUMP_KINDS | {"ret"}
_DEFAULT_MAX_STEPS = 100_000
_HARD_MAX_STEPS = 1_000_000
MAX_INDIRECT_TARGETS = 4_096
MAX_INDIRECT_SITES = 4_096
MAX_TARGETS_PER_SITE = 256
MAX_TOTAL_INDIRECT_TARGETS = 65_536
_UINT64_MAX = (1 << 64) - 1


def _is_positive_uint64(value: object) -> bool:
    """Return whether ``value`` is one nonzero architectural register value."""
    return type(value) is int and 0 < value <= _UINT64_MAX


@dataclass(frozen=True)
class TraceBlock:
    """One immutable decoded basic block and its terminating edge."""

    start_rip: int
    end_rip: int
    edge_kind: str
    fallthrough_rip: int | None
    direct_target_rip: int | None
    rsp_delta: int
    instruction_count: int
    byte_digest: str
    has_shadow_stack_control: bool = False

    def __post_init__(self) -> None:
        if not _is_positive_uint64(self.start_rip):
            raise ValueError("block start_rip must be a positive uint64")
        if (
            not _is_positive_uint64(self.end_rip)
            or self.end_rip <= self.start_rip
        ):
            raise ValueError("block end_rip must exceed start_rip within uint64")
        if type(self.edge_kind) is not str:
            raise ValueError("block edge_kind must be an exact built-in string")
        if self.edge_kind not in _EDGE_KINDS:
            raise ValueError(f"unsupported edge kind: {self.edge_kind!r}")
        if type(self.rsp_delta) is not int:
            raise ValueError("block rsp_delta must be an integer")
        if type(self.instruction_count) is not int or self.instruction_count <= 0:
            raise ValueError("block instruction_count must be a positive integer")
        if (type(self.byte_digest) is not str
                or len(self.byte_digest) != 64
                or any(char not in "0123456789abcdef"
                       for char in self.byte_digest)):
            raise ValueError("block byte_digest must be lowercase SHA-256")
        if self.edge_kind in _CALL_KINDS | {"conditional"}:
            if (
                not _is_positive_uint64(self.fallthrough_rip)
                or self.fallthrough_rip != self.end_rip
            ):
                raise ValueError(
                    "call/conditional fallthrough_rip must equal block end_rip"
                )
        elif self.fallthrough_rip is not None:
            raise ValueError("only call/conditional blocks may define fallthrough_rip")
        if self.edge_kind in {"call_direct", "jump_direct"}:
            if not _is_positive_uint64(self.direct_target_rip):
                raise ValueError("direct edge requires direct_target_rip")
        elif (self.edge_kind not in {"conditional"}
              and self.direct_target_rip is not None):
            raise ValueError("non-direct edge cannot define direct_target_rip")
        if (self.edge_kind == "conditional"
                and not _is_positive_uint64(self.direct_target_rip)):
            raise ValueError("conditional edge requires taken target")
        if type(self.has_shadow_stack_control) is not bool:
            raise ValueError("block shadow-stack flag must be boolean")


@dataclass(frozen=True)
class TraceEntry:
    """Parent-observed trusted CALL transition into candidate code."""

    tid: int
    rip_before: int
    rip_after: int
    rsp_before: int
    rsp_after: int
    ssp_before: int
    ssp_after: int
    stack_return_rip: int
    shadow_return_rip: int
    byte_digest: str


@dataclass(frozen=True)
class TraceStep:
    """Parent-observed state immediately before and after one block step."""

    tid: int
    rip_before: int
    rip_after: int
    rsp_before: int
    rsp_after: int
    ssp_before: int
    ssp_after: int
    byte_digest: str


@dataclass(frozen=True)
class TraceVerdict:
    """Authenticated completion or one exact fail-closed reason."""

    clear: bool
    reason: str
    steps: int
    calls: int
    returns: int


_TRACE_BLOCK_FIELD_NAMES = tuple(TraceBlock.__dataclass_fields__)
_TRACE_ENTRY_FIELD_NAMES = tuple(TraceEntry.__dataclass_fields__)
_TRACE_STEP_FIELD_NAMES = tuple(TraceStep.__dataclass_fields__)
_STABLE_SCALAR_TYPES = frozenset((int, float, str, bool, type(None)))


def _record_fields(record: object, names: tuple[str, ...]) -> tuple[object, ...]:
    """Read one external record without retaining the caller-owned object."""
    return tuple(getattr(record, name) for name in names)


def _same_stable_fields(
    before: tuple[object, ...],
    after: tuple[object, ...],
) -> bool:
    """Compare exact scalar rows without invoking hostile subclass equality."""
    if len(before) != len(after):
        return False
    for left, right in zip(before, after, strict=True):
        if type(left) is not type(right):
            return False
        if type(left) in _STABLE_SCALAR_TYPES:
            if left != right:
                return False
        elif left is not right:
            return False
    return True


def _owned_trace_block(block: TraceBlock) -> TraceBlock:
    """Revalidate and copy one exact block, rejecting stale source fields."""
    if type(block) is not TraceBlock:
        raise ValueError("block map requires exact TraceBlock values")
    try:
        fields = _record_fields(block, _TRACE_BLOCK_FIELD_NAMES)
        owned = TraceBlock(*fields)
        source_after = _record_fields(block, _TRACE_BLOCK_FIELD_NAMES)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("block map contains a malformed TraceBlock") from exc
    if not _same_stable_fields(fields, source_after):
        raise ValueError("block map TraceBlock changed while it was copied")
    return owned


def _owned_trace_entry(entry: TraceEntry) -> TraceEntry:
    """Copy one exact root entry after a stable two-read source check."""
    if type(entry) is not TraceEntry:
        raise ValueError("entry_transition must be an exact TraceEntry")
    try:
        fields = _record_fields(entry, _TRACE_ENTRY_FIELD_NAMES)
        owned = TraceEntry(*fields)
        source_after = _record_fields(entry, _TRACE_ENTRY_FIELD_NAMES)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("entry_transition is malformed") from exc
    if not _same_stable_fields(fields, source_after):
        raise ValueError("entry_transition changed while it was copied")
    return owned


def _owned_trace_step(step: TraceStep) -> TraceStep | None:
    """Copy an exact step; malformed or unstable caller rows fail closed."""
    if type(step) is not TraceStep:
        return None
    try:
        fields = _record_fields(step, _TRACE_STEP_FIELD_NAMES)
        owned = TraceStep(*fields)
        source_after = _record_fields(step, _TRACE_STEP_FIELD_NAMES)
    except (AttributeError, TypeError, ValueError):
        return None
    return owned if _same_stable_fields(fields, source_after) else None


def _owned_indirect_site_targets(
    policy: dict[int, tuple[int, ...]] | None,
    blocks: Mapping[int, TraceBlock],
) -> dict[int, frozenset[int]] | None:
    """Copy one exact per-site policy without consulting a global union."""
    if policy is None:
        return None
    if type(policy) is not dict or len(policy) > MAX_INDIRECT_SITES:
        raise ValueError("indirect site policy must be one bounded exact dict")
    source_items = tuple(policy.items())
    if tuple(site for site, _targets in source_items) != tuple(
        sorted(policy)
    ):
        raise ValueError("indirect site policy must use canonical site order")
    expected_sites = {
        address
        for address, block in blocks.items()
        if block.edge_kind in {"call_indirect", "jump_indirect"}
    }
    if set(policy) != expected_sites:
        raise ValueError("every indirect block needs one exact site rule")
    total_targets = 0
    owned: dict[int, frozenset[int]] = {}
    for site, targets in source_items:
        if (
            not _is_positive_uint64(site)
            or type(targets) is not tuple
            or not targets
            or len(targets) > MAX_TARGETS_PER_SITE
            or targets != tuple(sorted(set(targets)))
            or any(not _is_positive_uint64(target) for target in targets)
            or not set(targets) <= blocks.keys()
        ):
            raise ValueError("indirect site rule is malformed")
        total_targets += len(targets)
        if total_targets > MAX_TOTAL_INDIRECT_TARGETS:
            raise ValueError("indirect site policy exceeds aggregate capacity")
        owned[site] = frozenset(targets)
    if tuple(policy.items()) != source_items:
        raise ValueError("indirect site policy changed while it was copied")
    return owned


@dataclass(frozen=True)
class _BlockTail:
    """Cached control metadata from one instruction through its terminator."""

    end_rip: int
    edge_kind: str
    fallthrough_rip: int | None
    direct_target_rip: int | None
    rsp_delta: int
    instruction_count: int


def _inside_ranges(address: int, ranges: Iterable[tuple[int, int]]) -> bool:
    return any(start <= address < end for start, end in ranges)


def _span_intersects_ranges(
        start_rip: int,
        end_rip: int,
        ranges: Iterable[tuple[int, int]],
) -> bool:
    return any(start_rip < end and start < end_rip for start, end in ranges)


def _failure(reason: str, steps: int, calls: int, returns: int) -> TraceVerdict:
    return TraceVerdict(False, reason, steps, calls, returns)


def _block_identity(manifest_sha256: str, start_rip: int, end_rip: int) -> str:
    """Bind one block span to the manifest that owns its exact bytes."""
    payload = (
        f"cmodels-trace-block-v2:{manifest_sha256}:{start_rip:x}:{end_rip:x}"
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def trace_blocks_from_manifest(
    manifest: DisassemblyManifest,
) -> dict[int, TraceBlock]:
    """Derive candidate basic blocks from one canonical held-ELF manifest.

    Selected roots are trusted harness wrappers and therefore excluded. Direct
    and explicit-indirect scopes are candidate code. Each possible candidate
    entry, branch target, and post-call/conditional fallthrough becomes a block
    start. Blocks end only at a decoded control transfer; suffix blocks may
    overlap when a branch joins straight-line code.
    """
    if not isinstance(manifest, DisassemblyManifest):
        raise TypeError("manifest must be DisassemblyManifest")
    candidate_functions = tuple(
        entry
        for entry in manifest.function_entries
        if entry.direct_scope or entry.indirect_allowed
    )
    if not candidate_functions:
        raise ValueError("manifest has no candidate function scopes")
    if any(entry.selected_root for entry in candidate_functions):
        raise ValueError("trusted roots must not enter candidate scopes")
    instructions = {item.address: item for item in manifest.instructions}
    function_starts = tuple(entry.address for entry in candidate_functions)
    for left, right in zip(candidate_functions, candidate_functions[1:]):
        if right.address < left.end_rip:
            raise ValueError("candidate function scopes overlap")

    def owner(address: int, end_rip: int):
        index = bisect_right(function_starts, address) - 1
        if index < 0:
            return None
        entry = candidate_functions[index]
        return (
            entry
            if entry.address <= address < end_rip <= entry.end_rip
            else None
        )

    starts = {entry.address for entry in candidate_functions}
    for item in manifest.instructions:
        if owner(item.address, item.end_rip) is None:
            continue
        if (
            item.direct_target_rip is not None
            and item.target_scope == "candidate"
            and owner(item.direct_target_rip, item.direct_target_rip + 1)
            is not None
        ):
            starts.add(item.direct_target_rip)
        if (
            item.fallthrough_rip is not None
            and owner(item.fallthrough_rip, item.fallthrough_rip + 1)
            is not None
        ):
            starts.add(item.fallthrough_rip)

    manifest_sha256 = manifest.digest()
    tails: dict[int, _BlockTail] = {}

    def summarize(start: int, function) -> _BlockTail:
        current = start
        path = []
        visited: set[int] = set()
        while current not in tails:
            if current in visited:
                raise ValueError("candidate block has a nonterminating decode cycle")
            visited.add(current)
            item = instructions.get(current)
            if item is None or not (
                function.address <= item.address < item.end_rip <= function.end_rip
            ):
                raise ValueError(
                    "candidate block crosses a function scope or decode gap"
                )
            if item.terminator != "none":
                tails[current] = _BlockTail(
                    item.end_rip,
                    item.terminator,
                    item.fallthrough_rip,
                    item.direct_target_rip,
                    item.stack_delta,
                    1,
                )
                break
            path.append(item)
            current = item.end_rip
        tail = tails[current]
        for item in reversed(path):
            tail = _BlockTail(
                tail.end_rip,
                tail.edge_kind,
                tail.fallthrough_rip,
                tail.direct_target_rip,
                item.stack_delta + tail.rsp_delta,
                tail.instruction_count + 1,
            )
            tails[item.address] = tail
        return tails[start]

    blocks: dict[int, TraceBlock] = {}
    for start in sorted(starts):
        function = owner(start, start + 1)
        if instructions.get(start) is None or function is None:
            raise ValueError("candidate block start lacks canonical instruction")
        tail = summarize(start, function)
        blocks[start] = TraceBlock(
            start_rip=start,
            end_rip=tail.end_rip,
            edge_kind=tail.edge_kind,
            fallthrough_rip=tail.fallthrough_rip,
            direct_target_rip=tail.direct_target_rip,
            rsp_delta=tail.rsp_delta,
            instruction_count=tail.instruction_count,
            byte_digest=_block_identity(
                manifest_sha256,
                start,
                tail.end_rip,
            ),
        )
    return blocks


def validate_trace(
    blocks: Mapping[int, TraceBlock],
    steps: Iterable[TraceStep],
    *,
    trusted_ranges: Iterable[tuple[int, int]],
    entry_transition: TraceEntry,
    call_rip: int,
    target_entry_rip: int,
    root_return_rip: int,
    call_byte_digest: str,
    indirect_target_rips: Iterable[int] = (),
    indirect_site_targets: dict[int, tuple[int, ...]] | None = None,
    max_steps: int = _DEFAULT_MAX_STEPS,
) -> TraceVerdict:
    """Validate a parent-created single-thread transcript.

    This is the Phase-1 reference model from D-20260716-01. Every step must
    bind immutable bytes and an exactly modeled RSP effect. Calls and returns
    additionally bind the hardware shadow-stack delta. Only a decoded ``RET``
    may enter the root continuation; numeric RSP/SSP equality after a jump is
    insufficient. Threads, signals, syscalls, decode gaps, and mutable blocks
    remain outside this v1 transcript and therefore fail closed.
    """
    for label, value in (
        ("call_rip", call_rip),
        ("target_entry_rip", target_entry_rip),
        ("root_return_rip", root_return_rip),
    ):
        if not _is_positive_uint64(value):
            raise ValueError(f"{label} must be a positive uint64")
    if (
        type(call_byte_digest) is not str
        or len(call_byte_digest) != 64
        or any(char not in "0123456789abcdef" for char in call_byte_digest)
    ):
        raise ValueError("call_byte_digest must be lowercase SHA-256")
    entry = _owned_trace_entry(entry_transition)
    if (type(max_steps) is not int
            or not 1 <= max_steps <= _HARD_MAX_STEPS):
        raise ValueError(
            f"max_steps must be between 1 and {_HARD_MAX_STEPS}"
        )

    try:
        source_blocks = dict(blocks)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            "block map requires exact integer keys and TraceBlock values"
        ) from exc
    if any(
        type(address) is not int or type(block) is not TraceBlock
        for address, block in source_blocks.items()
    ):
        raise ValueError(
            "block map requires exact integer keys and TraceBlock values"
        )
    normalized_blocks = {
        address: _owned_trace_block(block)
        for address, block in source_blocks.items()
    }
    try:
        source_after = dict(blocks)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("block map changed while it was copied") from exc
    if (
        len(source_after) != len(source_blocks)
        or any(type(address) is not int for address in source_after)
        or any(
            address not in source_after or source_after[address] is not block
            for address, block in source_blocks.items()
        )
        or any(
            address != block.start_rip
            for address, block in normalized_blocks.items()
        )
    ):
        raise ValueError("block map changed while it was copied")
    try:
        normalized_indirect_targets = tuple(islice(
            iter(indirect_target_rips),
            MAX_INDIRECT_TARGETS + 1,
        ))
    except TypeError as exc:
        raise ValueError("indirect target allowlist must be iterable") from exc
    if (
        len(normalized_indirect_targets) > MAX_INDIRECT_TARGETS
        or normalized_indirect_targets
        != tuple(sorted(set(normalized_indirect_targets)))
        or any(
            not _is_positive_uint64(address)
            for address in normalized_indirect_targets
        )
    ):
        raise ValueError("indirect target allowlist is malformed")
    indirect_target_set = frozenset(normalized_indirect_targets)
    site_target_sets = _owned_indirect_site_targets(
        indirect_site_targets,
        normalized_blocks,
    )
    has_indirect_blocks = any(
        block.edge_kind in {"call_indirect", "jump_indirect"}
        for block in normalized_blocks.values()
    )
    if site_target_sets is None:
        if has_indirect_blocks and not indirect_target_set:
            raise ValueError("indirect blocks require an explicit target allowlist")
        if not indirect_target_set <= normalized_blocks.keys():
            raise ValueError("indirect target allowlist is not canonical code")
    elif indirect_target_set:
        raise ValueError(
            "per-site indirect policy cannot borrow a global target allowlist"
        )
    normalized_ranges = tuple(trusted_ranges)
    if not normalized_ranges:
        raise ValueError("trusted_ranges must not be empty")
    for start, end in normalized_ranges:
        if (
            not _is_positive_uint64(start)
            or not _is_positive_uint64(end)
            or end <= start
        ):
            raise ValueError(
                "trusted ranges must be positive uint64 half-open spans"
            )
    if not _inside_ranges(root_return_rip, normalized_ranges):
        raise ValueError("root_return_rip must be trusted")
    if not any(
        start <= call_rip < root_return_rip <= end
        for start, end in normalized_ranges
    ):
        raise ValueError("trusted CALL span is outside trusted code")
    entry_registers = (
        entry.rip_before,
        entry.rip_after,
        entry.rsp_before,
        entry.rsp_after,
        entry.ssp_before,
        entry.ssp_after,
        entry.stack_return_rip,
        entry.shadow_return_rip,
    )
    if (
        type(entry.tid) is not int
        or entry.tid <= 0
        or any(not _is_positive_uint64(value) for value in entry_registers)
    ):
        return _failure("malformed root CALL transition", 0, 0, 0)
    if (
        type(entry.byte_digest) is not str
        or len(entry.byte_digest) != 64
        or any(
            char not in "0123456789abcdef"
            for char in entry.byte_digest
        )
    ):
        return _failure("malformed root CALL transition", 0, 0, 0)
    if (
        entry.rip_before != call_rip
        or entry.rip_after != target_entry_rip
        or entry.byte_digest != call_byte_digest
    ):
        return _failure("root CALL transition mismatch", 0, 0, 0)
    if (
        entry.rsp_after != entry.rsp_before - 8
        or entry.ssp_after != entry.ssp_before - 8
    ):
        return _failure("root CALL did not push return slots", 0, 0, 0)
    if (
        entry.stack_return_rip != root_return_rip
        or entry.shadow_return_rip != root_return_rip
    ):
        return _failure("root CALL return-slot mismatch", 0, 0, 0)
    if _inside_ranges(target_entry_rip, normalized_ranges):
        return _failure("target entry is trusted", 0, 0, 0)
    if any(
        _span_intersects_ranges(
            block.start_rip,
            block.end_rip,
            normalized_ranges,
        )
        for block in normalized_blocks.values()
    ):
        return _failure("trusted code intersects candidate block", 0, 0, 0)

    source_transcript = tuple(islice(iter(steps), max_steps + 1))
    if len(source_transcript) > max_steps:
        return _failure("trace step budget exceeded", max_steps, 0, 0)
    transcript: list[TraceStep | None] = [
        _owned_trace_step(source_step)
        for source_step in source_transcript
    ]
    root_tid = entry.tid
    initial_rsp = entry.rsp_after
    initial_ssp = entry.ssp_after
    current_rip = target_entry_rip
    current_rsp = initial_rsp
    current_ssp = initial_ssp
    modeled_returns = [root_return_rip]
    calls = 0
    returns = 0

    for index, step in enumerate(transcript):
        completed = index + 1
        if step is None:
            return _failure("malformed trace step", completed, calls, returns)
        step_registers = (
            step.rip_before,
            step.rip_after,
            step.rsp_before,
            step.rsp_after,
            step.ssp_before,
            step.ssp_after,
        )
        if (
            type(step.tid) is not int
            or step.tid <= 0
            or any(
                not _is_positive_uint64(value)
                for value in step_registers
            )
            or type(step.byte_digest) is not str
            or len(step.byte_digest) != 64
            or any(
                char not in "0123456789abcdef"
                for char in step.byte_digest
            )
        ):
            return _failure("malformed trace step", completed, calls, returns)
        if step.tid != root_tid:
            return _failure("unexpected thread", completed, calls, returns)
        if _inside_ranges(step.rip_before, normalized_ranges):
            return _failure("candidate stepped trusted code", completed, calls,
                            returns)
        if (step.rip_before != current_rip
                or step.rsp_before != current_rsp
                or step.ssp_before != current_ssp):
            return _failure("discontinuous register state", completed, calls,
                            returns)
        block = normalized_blocks.get(step.rip_before)
        if block is None:
            return _failure("missing decoded block", completed, calls, returns)
        if step.byte_digest != block.byte_digest:
            return _failure("instruction bytes changed", completed, calls,
                            returns)
        if block.has_shadow_stack_control:
            return _failure("shadow-stack control instruction", completed,
                            calls, returns)
        if step.rsp_after - step.rsp_before != block.rsp_delta:
            return _failure("unmodeled RSP transition", completed, calls,
                            returns)

        if block.edge_kind in _CALL_KINDS:
            calls += 1
            if step.ssp_after - step.ssp_before != -8:
                return _failure("call did not push shadow return", completed,
                                calls, returns)
            if (block.edge_kind == "call_direct"
                    and step.rip_after != block.direct_target_rip):
                return _failure("direct call target mismatch", completed,
                                calls, returns)
            if (
                block.edge_kind == "call_indirect"
                and (
                    step.rip_after not in indirect_target_set
                    if site_target_sets is None
                    else step.rip_after
                    not in site_target_sets[block.start_rip]
                )
            ):
                return _failure(
                    (
                        "indirect call target is not allowlisted"
                        if site_target_sets is None
                        else "indirect call target is not allowed at site"
                    ),
                    completed,
                    calls,
                    returns,
                )
            if step.rip_after not in normalized_blocks:
                return _failure("call target is not canonical", completed,
                                calls, returns)
            if _inside_ranges(step.rip_after, normalized_ranges):
                return _failure("candidate call entered trusted code", completed,
                                calls, returns)
            modeled_returns.append(block.fallthrough_rip)
        elif block.edge_kind == "ret":
            returns += 1
            if step.ssp_after - step.ssp_before != 8:
                return _failure("return did not pop one shadow slot", completed,
                                calls, returns)
            if not modeled_returns:
                return _failure("return stack underflow", completed, calls,
                                returns)
            expected = modeled_returns.pop()
            if step.rip_after != expected:
                return _failure("return target mismatch", completed, calls,
                                returns)
            if expected == root_return_rip:
                if modeled_returns:
                    return _failure("root return with live call frames", completed,
                                    calls, returns)
                if index != len(transcript) - 1:
                    return _failure("candidate ran after root return", completed,
                                    calls, returns)
                if (step.rsp_after != initial_rsp + 8
                        or step.ssp_after != initial_ssp + 8):
                    return _failure("root return state mismatch", completed,
                                    calls, returns)
                return TraceVerdict(True, "authenticated root RET", completed,
                                    calls, returns)
            if _inside_ranges(step.rip_after, normalized_ranges):
                return _failure("candidate return entered trusted code",
                                completed, calls, returns)
            if step.rip_after not in normalized_blocks:
                return _failure("return target is not canonical", completed,
                                calls, returns)
        else:
            if step.ssp_after != step.ssp_before:
                return _failure("non-call edge changed SSP", completed, calls,
                                returns)
            if (block.edge_kind == "jump_direct"
                    and step.rip_after != block.direct_target_rip):
                return _failure("direct jump target mismatch", completed, calls,
                                returns)
            if (
                block.edge_kind == "jump_indirect"
                and (
                    step.rip_after not in indirect_target_set
                    if site_target_sets is None
                    else step.rip_after
                    not in site_target_sets[block.start_rip]
                )
            ):
                return _failure(
                    (
                        "indirect jump target is not allowlisted"
                        if site_target_sets is None
                        else "indirect jump target is not allowed at site"
                    ),
                    completed,
                    calls,
                    returns,
                )
            if (block.edge_kind == "conditional"
                    and step.rip_after not in {
                        block.direct_target_rip,
                        block.fallthrough_rip,
                    }):
                return _failure("conditional target mismatch", completed,
                                calls, returns)
            if step.rip_after == root_return_rip:
                return _failure("non-RET entered root continuation", completed,
                                calls, returns)
            if (step.rip_after not in normalized_blocks
                    or _inside_ranges(step.rip_after, normalized_ranges)):
                return _failure("jump target is not canonical candidate code",
                                completed, calls, returns)

        current_rip = step.rip_after
        current_rsp = step.rsp_after
        current_ssp = step.ssp_after

    return _failure("target did not execute root RET", len(transcript), calls,
                    returns)

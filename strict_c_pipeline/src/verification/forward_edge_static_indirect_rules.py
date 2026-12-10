"""Independent held-byte rules for ordinary RIP-relative control slots.

G6E scans the complete G6C packed index without caller-provided rule or I4D1F
input.  A separately committed policy permits only exact ordinary-function
RELA writers: eager JUMP_SLOT, GLOB_DAT, and R_X86_64_64 code pointers.  Every
other indirect shape is retained as an unsupported disposition.  The result is
a partial registry, never a claim that all reachable indirect sites are bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_control_relocations import (
    ControlRelocationDispositionManifest,
    HeldRelocationDisposition,
)
from .forward_edge_live_decoder import (
    MAX_INDIRECT_SITES,
    ObjectRelativeLocation,
)
from .forward_edge_pre_root_indirect import decode_exact_indirect_operand
from .forward_edge_startup_relocations import (
    ResolvedSymbol,
    resolve_ordinary_function_symbols,
)
from .forward_edge_streaming_index import (
    HeldClosureBoundaryIndex,
    PackedBoundarySnapshot,
)


SCHEMA_VERSION = 1
BACKEND = "held-static-rip-relocation-rule-inventory-x86_64-v1"
POLICY_BACKEND = "held-static-rip-relocation-rules-x86_64-v1"
POLICY_NAME = "phase1d5-static-rip-relocation-rules-v1"
POLICY_SHA256 = "3cebdfce74013f45f92c64efef174a3aa8afb453fc9924ef2ef6e3a43b30578a"
MAX_POLICY_BYTES = 16 * 1024
MAX_SCANNED_INDIRECT_SITES = 65_536
MAX_CANONICAL_BYTES = 32 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_ROW = struct.Struct(">QQBBQ15s")
_TERMINATORS = (
    "none", "call_direct", "call_indirect", "jump_direct",
    "jump_indirect", "conditional", "ret", "syscall", "trap",
)
_POLICY_PATH = Path(__file__).with_name(
    "forward_edge_static_indirect_rule_policy.json"
)
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[int, tuple[weakref.ReferenceType[object], object, tuple[object, ...]]] = {}


class StaticIndirectRuleError(RuntimeError):
    """The static rule policy, held lineage, or bounded scan failed closed."""


def _fail(message: str) -> NoReturn:
    raise StaticIndirectRuleError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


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
        _fail("static indirect-rule deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("static indirect-rule deadline expired")


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0] is observed:
            del _MINTS[key]


def _retain_mint(instance: object, sources: tuple[object, ...]) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(retained_key, reference),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("static indirect-rule mint identity collided")
        _MINTS[key] = (observed, witness, sources)
    return witness


def _mint_is_current(instance: object, witness: object, sources: tuple[object, ...]) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and retained[1] is witness
            and len(retained[2]) == len(sources)
            and all(left is right for left, right in zip(retained[2], sources))
        )


def _canonical_bytes(
    value: object,
    deadline_monotonic: float | None = None,
) -> bytes:
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    result = bytearray()
    for ordinal, chunk in enumerate(encoder.iterencode(value)):
        if ordinal % 256 == 0:
            _check(deadline_monotonic)
        raw = chunk.encode("ascii")
        if len(raw) > MAX_CANONICAL_BYTES - len(result):
            _fail("static indirect-rule inventory exceeds hard byte capacity")
        result.extend(raw)
    _check(deadline_monotonic)
    return bytes(result)


def _reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"static rule policy has duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_policy() -> tuple[bytes, tuple[int, ...]]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if type(nofollow) is not int or not nofollow:
        _fail("static rule policy no-follow support is unavailable")
    descriptor = -1
    try:
        descriptor = os.open(
            _POLICY_PATH,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | nofollow,
        )
        before = os.fstat(descriptor)
        identity = (
            before.st_dev, before.st_ino, before.st_mode, before.st_nlink,
            before.st_uid, before.st_gid, before.st_size,
            before.st_mtime_ns, before.st_ctime_ns,
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 < before.st_size <= MAX_POLICY_BYTES
        ):
            _fail("static rule policy descriptor is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65_536))
            if not chunk:
                _fail("static rule policy read ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail("static rule policy grew during read")
        after = os.fstat(descriptor)
        after_identity = (
            after.st_dev, after.st_ino, after.st_mode, after.st_nlink,
            after.st_uid, after.st_gid, after.st_size,
            after.st_mtime_ns, after.st_ctime_ns,
        )
        if after_identity != identity:
            _fail("static rule policy descriptor changed during read")
        return b"".join(chunks), identity
    except OSError as exc:
        raise StaticIndirectRuleError("static rule policy cannot be opened safely") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class StaticIndirectRulePolicy:
    policy_sha256: str
    schema_version: int
    backend: str
    policy_name: str
    binding_kind: str
    supported_control_classes: tuple[str, ...]
    require_addend_zero: bool
    require_eager_jump_slot: bool
    require_rela: bool
    require_strong_ordinary_function: bool
    _raw: bytes = field(repr=False, compare=False)
    _identity: tuple[int, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, raw: bytes, identity: tuple[int, ...]) -> None:
        if token is not _TOKEN:
            raise TypeError("static indirect-rule policy is loader-minted")
        try:
            payload = json.loads(
                raw.decode("ascii"),
                object_pairs_hook=_reject_pairs,
                parse_constant=lambda value: _fail(
                    f"static rule policy has non-finite JSON value {value}"
                ),
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StaticIndirectRuleError("static rule policy is not strict ASCII JSON") from exc
        expected = {
            "backend": POLICY_BACKEND,
            "binding_kind": "descriptor_bound_static_candidate",
            "policy_name": POLICY_NAME,
            "require_addend_zero": True,
            "require_eager_jump_slot": True,
            "require_rela": True,
            "require_strong_ordinary_function": True,
            "schema_version": SCHEMA_VERSION,
            "supported_control_classes": [
                "glob_dat", "jump_slot", "symbol_code_pointer"
            ],
        }
        digest = _sha(raw)
        if payload != expected or digest != POLICY_SHA256:
            _fail("static rule policy bytes differ from the pinned artifact")
        values = {
            "policy_sha256": digest,
            "schema_version": SCHEMA_VERSION,
            "backend": POLICY_BACKEND,
            "policy_name": POLICY_NAME,
            "binding_kind": "descriptor_bound_static_candidate",
            "supported_control_classes": tuple(expected["supported_control_classes"]),
            "require_addend_zero": True,
            "require_eager_jump_slot": True,
            "require_rela": True,
            "require_strong_ordinary_function": True,
            "_raw": raw,
            "_identity": identity,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_witness", _retain_mint(self, (raw, identity)))
        self.validate()

    def validate(self) -> None:
        raw, identity = _read_policy()
        sources = (self._raw, self._identity)
        if (
            type(self) is not StaticIndirectRulePolicy
            or not _mint_is_current(self, self._witness, sources)
            or raw != self._raw
            or identity != self._identity
            or self.policy_sha256 != POLICY_SHA256
            or _sha(raw) != self.policy_sha256
            or self.schema_version != SCHEMA_VERSION
            or self.backend != POLICY_BACKEND
            or self.policy_name != POLICY_NAME
            or self.binding_kind != "descriptor_bound_static_candidate"
            or self.supported_control_classes
            != ("glob_dat", "jump_slot", "symbol_code_pointer")
            or self.require_addend_zero is not True
            or self.require_eager_jump_slot is not True
            or self.require_rela is not True
            or self.require_strong_ordinary_function is not True
        ):
            _fail("static indirect-rule policy provenance is stale")

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StaticIndirectRulePolicy cannot be serialized")


def load_static_indirect_rule_policy() -> StaticIndirectRulePolicy:
    raw, identity = _read_policy()
    return StaticIndirectRulePolicy(_TOKEN, raw, identity)


@dataclass(frozen=True, order=True, slots=True)
class StaticBoundIndirectCandidate:
    """One non-authoritative static inventory value, not a graph rule."""

    site: ObjectRelativeLocation
    terminator: str
    target: ObjectRelativeLocation
    relocation_sha256: str
    policy_sha256: str
    symbol: ResolvedSymbol

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.target) is not ObjectRelativeLocation
            or type(self.relocation_sha256) is not str
            or _SHA256_RE.fullmatch(self.relocation_sha256) is None
            or self.policy_sha256 != POLICY_SHA256
            or type(self.symbol) is not ResolvedSymbol
            or self.target.object_index != self.symbol.definition_object_index
            or self.target.virtual_address
            != self.symbol.definition_virtual_address
        ):
            raise ValueError("static bound indirect candidate is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.site.canonical_payload(),
            self.terminator,
            self.target.canonical_payload(),
            self.relocation_sha256,
            self.policy_sha256,
            self.symbol.canonical_payload(),
        ]


@dataclass(frozen=True, order=True, slots=True)
class StaticIndirectSiteDisposition:
    site: ObjectRelativeLocation
    terminator: str
    operand_kind: str
    rip_relative: bool
    slot_virtual_address: int | None
    relocation_sha256: str | None
    outcome: str
    target: ObjectRelativeLocation | None

    def __post_init__(self) -> None:
        outcomes = {
            "bound_ordinary_relocation", "register_operand",
            "base_index_memory_operand", "rip_slot_without_relocation",
            "relocation_width_unsupported", "relocation_encoding_unsupported",
            "relocation_addend_unsupported", "relocation_symbol_absent",
            "relocation_symbol_not_ordinary_function",
            "relocation_symbol_binding_unsupported",
            "relocation_control_class_unsupported",
            "jump_slot_source_table_unsupported", "lazy_jump_slot",
            "symbol_relocation_source_table_unsupported", "target_not_indexed",
        }
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or self.operand_kind not in {"register", "memory"}
            or type(self.rip_relative) is not bool
            or (self.slot_virtual_address is not None and (
                type(self.slot_virtual_address) is not int
                or not 0 <= self.slot_virtual_address <= _UINT64_MAX
            ))
            or (self.relocation_sha256 is not None and (
                type(self.relocation_sha256) is not str
                or _SHA256_RE.fullmatch(self.relocation_sha256) is None
            ))
            or self.outcome not in outcomes
            or (self.target is not None and type(self.target) is not ObjectRelativeLocation)
            or (self.outcome == "bound_ordinary_relocation") != (self.target is not None)
            or (
                self.outcome == "register_operand"
                and (
                    self.operand_kind != "register"
                    or self.rip_relative
                    or self.slot_virtual_address is not None
                    or self.relocation_sha256 is not None
                )
            )
            or (
                self.outcome == "base_index_memory_operand"
                and (
                    self.operand_kind != "memory"
                    or self.rip_relative
                    or self.slot_virtual_address is not None
                    or self.relocation_sha256 is not None
                )
            )
            or (
                self.outcome in {
                    "rip_slot_without_relocation",
                    "relocation_width_unsupported",
                    "relocation_encoding_unsupported",
                    "relocation_addend_unsupported",
                    "relocation_symbol_absent",
                    "relocation_symbol_not_ordinary_function",
                    "relocation_symbol_binding_unsupported",
                    "relocation_control_class_unsupported",
                    "jump_slot_source_table_unsupported",
                    "lazy_jump_slot",
                    "symbol_relocation_source_table_unsupported",
                    "target_not_indexed",
                    "bound_ordinary_relocation",
                }
                and (
                    self.operand_kind != "memory"
                    or not self.rip_relative
                    or self.slot_virtual_address is None
                )
            )
            or (
                self.outcome == "rip_slot_without_relocation"
                and self.relocation_sha256 is not None
            )
            or (
                self.outcome in {
                    "relocation_width_unsupported",
                    "relocation_encoding_unsupported",
                    "relocation_addend_unsupported",
                    "relocation_symbol_absent",
                    "relocation_symbol_not_ordinary_function",
                    "relocation_symbol_binding_unsupported",
                    "relocation_control_class_unsupported",
                    "jump_slot_source_table_unsupported",
                    "lazy_jump_slot",
                    "symbol_relocation_source_table_unsupported",
                    "target_not_indexed",
                    "bound_ordinary_relocation",
                }
                and self.relocation_sha256 is None
            )
        ):
            raise ValueError("static indirect-site disposition is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.site.canonical_payload(), self.terminator, self.operand_kind,
            self.rip_relative, self.slot_virtual_address,
            self.relocation_sha256, self.outcome,
            None if self.target is None else self.target.canonical_payload(),
        ]


def _row_start(snapshot: PackedBoundarySnapshot, address: int) -> bool:
    low, high = 0, snapshot.row_count
    while low < high:
        middle = (low + high) // 2
        observed = struct.unpack_from(">Q", snapshot.packed_rows, middle * _ROW.size)[0]
        if observed < address:
            low = middle + 1
        else:
            high = middle
    return low < snapshot.row_count and struct.unpack_from(
        ">Q", snapshot.packed_rows, low * _ROW.size
    )[0] == address


def _unsupported_relocation_reason(
    row: HeldRelocationDisposition,
) -> str | None:
    if row.width != 8:
        return "relocation_width_unsupported"
    if row.encoding != "rela":
        return "relocation_encoding_unsupported"
    if row.addend != 0:
        return "relocation_addend_unsupported"
    if row.symbol_index <= 0:
        return "relocation_symbol_absent"
    if row.symbol_kind != 2:
        return "relocation_symbol_not_ordinary_function"
    if row.symbol_bind != 1:
        return "relocation_symbol_binding_unsupported"
    if row.control_class not in {
        "glob_dat", "jump_slot", "symbol_code_pointer"
    }:
        return "relocation_control_class_unsupported"
    if row.control_class == "jump_slot":
        if row.source_table != "jmprel":
            return "jump_slot_source_table_unsupported"
        if not row.object_bind_now:
            return "lazy_jump_slot"
    elif row.source_table != "rela":
        return "symbol_relocation_source_table_unsupported"
    return None


def _scan(
    index: HeldClosureBoundaryIndex,
    relocations: ControlRelocationDispositionManifest,
    policy: StaticIndirectRulePolicy,
    deadline: float | None,
) -> tuple[
    tuple[StaticIndirectSiteDisposition, ...],
    tuple[StaticBoundIndirectCandidate, ...],
    tuple[ResolvedSymbol, ...],
]:
    snapshots = tuple(item.require_packed_snapshot(deadline) for item in index.object_indexes)
    relocation_by_slot: dict[
        tuple[int, int], HeldRelocationDisposition
    ] = {}
    for ordinal, row in enumerate(relocations.relocations):
        if ordinal % 256 == 0:
            _check(deadline)
        key = (row.object_index, row.destination)
        if key in relocation_by_slot:
            _fail("control relocation manifest has duplicate destinations")
        relocation_by_slot[key] = row
    pending: list[
        tuple[
            ObjectRelativeLocation,
            str,
            str,
            bool,
            int,
            HeldRelocationDisposition,
        ]
    ] = []
    dispositions: list[StaticIndirectSiteDisposition] = []
    indirect_count = 0
    for snapshot in snapshots:
        packed = snapshot.packed_rows
        for ordinal in range(snapshot.row_count):
            if ordinal % 4096 == 0:
                _check(deadline)
            address, _offset, length, kind, _target, padded = _ROW.unpack_from(
                packed, ordinal * _ROW.size
            )
            terminator = _TERMINATORS[kind]
            if terminator not in {"call_indirect", "jump_indirect"}:
                continue
            indirect_count += 1
            if indirect_count > MAX_SCANNED_INDIRECT_SITES:
                _fail("static indirect-site scan exceeds hard capacity")
            site = ObjectRelativeLocation(snapshot.object_index, address)
            raw = padded[:length]
            try:
                operand = decode_exact_indirect_operand(raw)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise StaticIndirectRuleError(
                    "G6C indirect row differs from the exact operand decoder"
                ) from exc
            if operand.terminator != terminator or operand.instruction_size != length:
                _fail("G6C indirect row differs from exact operand semantics")
            if operand.operand_kind == "register":
                dispositions.append(StaticIndirectSiteDisposition(
                    site, terminator, "register", False, None, None,
                    "register_operand", None,
                ))
                continue
            if not operand.rip_relative:
                dispositions.append(StaticIndirectSiteDisposition(
                    site, terminator, "memory", False, None, None,
                    "base_index_memory_operand", None,
                ))
                continue
            if address > _UINT64_MAX - length:
                _fail("RIP-relative next instruction overflows uint64")
            next_rip = address + length
            slot = next_rip + operand.displacement
            if not 0 <= slot <= _UINT64_MAX:
                _fail("RIP-relative indirect slot overflows uint64")
            relocation = relocation_by_slot.get((snapshot.object_index, slot))
            if relocation is None:
                dispositions.append(StaticIndirectSiteDisposition(
                    site, terminator, "memory", True, slot, None,
                    "rip_slot_without_relocation", None,
                ))
                continue
            unsupported_reason = _unsupported_relocation_reason(relocation)
            if unsupported_reason is not None:
                dispositions.append(StaticIndirectSiteDisposition(
                    site, terminator, "memory", True, slot,
                    relocation.relocation_sha256, unsupported_reason, None,
                ))
                continue
            pending.append((
                site, terminator, "memory", True, slot, relocation,
            ))
    reference_set: set[tuple[int, int]] = set()
    for ordinal, item in enumerate(pending):
        if ordinal % 256 == 0:
            _check(deadline)
        reference_set.add((item[5].object_index, item[5].symbol_index))
    _check(deadline)
    references = tuple(sorted(reference_set))
    _check(deadline)
    resolved = (
        resolve_ordinary_function_symbols(
            index._startup,
            references,
            deadline_monotonic=deadline,
        )
        if references
        else ()
    )
    by_reference = {
        key: value for key, value in zip(references, resolved, strict=True)
    }
    candidates: list[StaticBoundIndirectCandidate] = []
    for ordinal, (
        site, terminator, operand_kind, rip_relative, slot, relocation
    ) in enumerate(pending):
        if ordinal % 256 == 0:
            _check(deadline)
        symbol = by_reference[(relocation.object_index, relocation.symbol_index)]
        target = ObjectRelativeLocation(
            symbol.definition_object_index, symbol.definition_virtual_address
        )
        if not _row_start(snapshots[target.object_index], target.virtual_address):
            dispositions.append(StaticIndirectSiteDisposition(
                site, terminator, operand_kind, rip_relative, slot,
                relocation.relocation_sha256, "target_not_indexed", None,
            ))
            continue
        candidates.append(StaticBoundIndirectCandidate(
            site,
            terminator,
            target,
            relocation.relocation_sha256,
            policy.policy_sha256,
            symbol,
        ))
        dispositions.append(StaticIndirectSiteDisposition(
            site, terminator, operand_kind, rip_relative, slot,
            relocation.relocation_sha256, "bound_ordinary_relocation", target,
        ))
    canonical_dispositions = tuple(sorted(dispositions))
    canonical_candidates = tuple(sorted(candidates))
    if (
        len(canonical_dispositions) != indirect_count
        or len(canonical_candidates) > MAX_INDIRECT_SITES
        or len({item.site for item in canonical_dispositions}) != indirect_count
        or len({item.site for item in canonical_candidates})
        != len(canonical_candidates)
    ):
        _fail("static indirect-site inventory is duplicate or excessive")
    return canonical_dispositions, canonical_candidates, resolved


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class StaticIndirectRuleInventory:
    boundary_index_sha256: str
    relocation_manifest_sha256: str
    startup_relocation_sha256: str
    object_closure_sha256: str
    policy_sha256: str
    dispositions: tuple[StaticIndirectSiteDisposition, ...]
    candidates: tuple[StaticBoundIndirectCandidate, ...]
    resolved_symbols: tuple[ResolvedSymbol, ...]
    indirect_site_count: int
    bound_candidate_count: int
    schema_version: int
    backend: str
    whole_index_scanned: bool
    supported_policy_family_scan_complete: bool
    independent_indirect_rules_complete: bool
    runtime_slot_values_bound: bool
    global_relocations_complete: bool
    ifunc_results_bound: bool
    irelative_results_bound: bool
    live_history_bound: bool
    confinement_bound: bool
    complete_decoder_graph: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _index: HeldClosureBoundaryIndex = field(repr=False, compare=False)
    _relocations: ControlRelocationDispositionManifest = field(repr=False, compare=False)
    _policy: StaticIndirectRulePolicy = field(repr=False, compare=False)
    _component_sha256: str = field(repr=False, compare=False)
    _state: tuple[object, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        index: HeldClosureBoundaryIndex,
        relocations: ControlRelocationDispositionManifest,
        policy: StaticIndirectRulePolicy,
        dispositions: tuple[StaticIndirectSiteDisposition, ...],
        candidates: tuple[StaticBoundIndirectCandidate, ...],
        resolved_symbols: tuple[ResolvedSymbol, ...],
        deadline: float | None,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("static indirect-rule inventory is binder-minted")
        values: dict[str, object] = {
            "boundary_index_sha256": index.digest(deadline),
            "relocation_manifest_sha256": relocations.digest(),
            "startup_relocation_sha256": index.startup_relocation_sha256,
            "object_closure_sha256": index.object_closure_sha256,
            "policy_sha256": policy.policy_sha256,
            "dispositions": dispositions,
            "candidates": candidates,
            "resolved_symbols": resolved_symbols,
            "indirect_site_count": len(dispositions),
            "bound_candidate_count": len(candidates),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "whole_index_scanned": True,
            "supported_policy_family_scan_complete": True,
            "independent_indirect_rules_complete": False,
            "runtime_slot_values_bound": False,
            "global_relocations_complete": False,
            "ifunc_results_bound": False,
            "irelative_results_bound": False,
            "live_history_bound": False,
            "confinement_bound": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_index": index,
            "_relocations": relocations,
            "_policy": policy,
        }
        component_sha256 = _sha(_canonical_bytes({
            "dispositions": [item.canonical_payload() for item in dispositions],
            "resolved_symbols": [
                item.canonical_payload() for item in resolved_symbols
            ],
            "candidates": [
                item.canonical_payload() for item in candidates
            ],
        }, deadline))
        values["_component_sha256"] = component_sha256
        public_names = tuple(name for name in values if not name.startswith("_"))
        state = tuple(values[name] for name in public_names)
        values["_state"] = state
        for name, value in values.items():
            object.__setattr__(self, name, value)
        sources = (
            index,
            relocations,
            policy,
            index.object_indexes,
            dispositions,
            candidates,
            resolved_symbols,
            component_sha256,
            state,
        )
        object.__setattr__(self, "_witness", _retain_mint(self, sources))
        self.canonical_bytes(deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        names = (
            "boundary_index_sha256", "relocation_manifest_sha256",
            "startup_relocation_sha256", "object_closure_sha256", "policy_sha256",
            "dispositions", "candidates", "resolved_symbols",
            "indirect_site_count", "bound_candidate_count", "schema_version",
            "backend", "whole_index_scanned",
            "supported_policy_family_scan_complete",
            "independent_indirect_rules_complete", "runtime_slot_values_bound",
            "global_relocations_complete", "ifunc_results_bound",
            "irelative_results_bound", "live_history_bound", "confinement_bound",
            "complete_decoder_graph", "verifier_authority", "rollout_authority",
            "test_evolution_authority", "non_authoritative",
        )
        current = tuple(getattr(self, name) for name in names)
        sources = (
            self._index, self._relocations, self._policy,
            self._index.object_indexes, self.dispositions, self.candidates,
            self.resolved_symbols, self._component_sha256, self._state,
        )
        self._policy.validate()
        if (
            type(self) is not StaticIndirectRuleInventory
            or not _mint_is_current(self, self._witness, sources)
            or current != self._state
            or self._relocations._source is not self._index._startup
            or self.boundary_index_sha256 != self._index.digest(deadline)
            or self.relocation_manifest_sha256 != self._relocations.digest()
            or self.startup_relocation_sha256 != self._index.startup_relocation_sha256
            or self.object_closure_sha256 != self._index.object_closure_sha256
            or self.policy_sha256 != self._policy.policy_sha256
            or self.indirect_site_count != len(self.dispositions)
            or self.bound_candidate_count != len(self.candidates)
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.whole_index_scanned is not True
            or self.supported_policy_family_scan_complete is not True
            or any(getattr(self, name) is not False for name in (
                "independent_indirect_rules_complete", "runtime_slot_values_bound",
                "global_relocations_complete", "ifunc_results_bound",
                "irelative_results_bound", "live_history_bound", "confinement_bound",
                "complete_decoder_graph", "verifier_authority", "rollout_authority",
                "test_evolution_authority",
            ))
            or self.non_authoritative is not True
            or self.dispositions != tuple(sorted(self.dispositions))
            or self.candidates != tuple(sorted(self.candidates))
            or self._component_sha256 != _sha(_canonical_bytes({
                "dispositions": [
                    item.canonical_payload() for item in self.dispositions
                ],
                "resolved_symbols": [
                    item.canonical_payload() for item in self.resolved_symbols
                ],
                "candidates": [
                    item.canonical_payload() for item in self.candidates
                ],
            }, deadline))
        ):
            _fail("static indirect-rule inventory provenance or flags are stale")
        for item in self.dispositions:
            item.__post_init__()
        for candidate in self.candidates:
            candidate.__post_init__()
        _check(deadline)
        return _canonical_bytes({
            "backend": self.backend,
            "boundary_index_sha256": self.boundary_index_sha256,
            "bound_candidate_count": self.bound_candidate_count,
            "complete_decoder_graph": self.complete_decoder_graph,
            "confinement_bound": self.confinement_bound,
            "dispositions": [item.canonical_payload() for item in self.dispositions],
            "global_relocations_complete": self.global_relocations_complete,
            "ifunc_results_bound": self.ifunc_results_bound,
            "independent_indirect_rules_complete": self.independent_indirect_rules_complete,
            "indirect_site_count": self.indirect_site_count,
            "irelative_results_bound": self.irelative_results_bound,
            "live_history_bound": self.live_history_bound,
            "non_authoritative": self.non_authoritative,
            "object_closure_sha256": self.object_closure_sha256,
            "supported_policy_family_scan_complete": self.supported_policy_family_scan_complete,
            "policy_sha256": self.policy_sha256,
            "relocation_manifest_sha256": self.relocation_manifest_sha256,
            "resolved_symbols": [item.canonical_payload() for item in self.resolved_symbols],
            "rollout_authority": self.rollout_authority,
            "candidates": [
                item.canonical_payload() for item in self.candidates
            ],
            "runtime_slot_values_bound": self.runtime_slot_values_bound,
            "schema_version": self.schema_version,
            "startup_relocation_sha256": self.startup_relocation_sha256,
            "test_evolution_authority": self.test_evolution_authority,
            "verifier_authority": self.verifier_authority,
            "whole_index_scanned": self.whole_index_scanned,
        }, deadline)

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StaticIndirectRuleInventory cannot be serialized")


def bind_static_indirect_rules(
    index: HeldClosureBoundaryIndex,
    relocations: ControlRelocationDispositionManifest,
    policy: StaticIndirectRulePolicy,
    *,
    deadline_monotonic: float | None = None,
) -> StaticIndirectRuleInventory:
    """Scan all G6C rows and bind the policy's ordinary relocation family."""

    deadline = _deadline(deadline_monotonic)
    if type(index) is not HeldClosureBoundaryIndex:
        raise TypeError("index must be one exact HeldClosureBoundaryIndex")
    if type(relocations) is not ControlRelocationDispositionManifest:
        raise TypeError("relocations must be one exact disposition manifest")
    if type(policy) is not StaticIndirectRulePolicy:
        raise TypeError("policy must be one exact StaticIndirectRulePolicy")
    policy.validate()
    index.canonical_bytes(deadline)
    relocations.canonical_bytes()
    if relocations._source is not index._startup:
        _fail("boundary index and relocation manifest do not share exact D8I1")
    dispositions, candidates, resolved = _scan(
        index, relocations, policy, deadline
    )
    result = StaticIndirectRuleInventory(
        _TOKEN,
        index,
        relocations,
        policy,
        dispositions,
        candidates,
        resolved,
        deadline,
    )
    _check(deadline)
    return result

"""Conditional eager-PLT candidates from the exact retained G6E inventory.

G6F replays every G6E ``lazy_jump_slot`` row under the separately pinned
``LD_BIND_NOW=1`` safe-fixture profile.  It resolves only supported strong
ordinary functions from held ELF bytes.  Weak and IFUNC definitions remain
explicit exclusions.  The output is a retained candidate inventory, never an
``IndirectSiteRule`` or evidence that a stopped process honored the profile.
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
import threading
import time
from typing import Any, NoReturn
import weakref

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_live_object_policy import (
    LiveObjectPolicy,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT,
    PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256,
)
from .forward_edge_pre_root_indirect import decode_exact_indirect_operand
from .forward_edge_startup_relocations import (
    OrdinaryFunctionResolutionAttempt,
    ResolvedSymbol,
    resolve_ordinary_function_attempts,
)
from .forward_edge_static_indirect_rules import (
    POLICY_SHA256 as G6E_POLICY_SHA256,
    StaticIndirectRuleInventory,
)


SCHEMA_VERSION = 1
BACKEND = "held-eager-plt-candidate-inventory-x86_64-v1"
POLICY_BACKEND = "held-eager-plt-candidate-policy-x86_64-v1"
POLICY_NAME = "phase1d5-confined-eager-plt-candidates-v1"
POLICY_SHA256 = "43ae1d958f938c41efdaddbdb0ca6bd645c4f9c6d2b085c4167e22d91de1cd1c"
STARTUP_RELOCATION_SHA256 = (
    "25b047022a56dd8645633950c1f4b31b4eb66727f44b1601159f664ec7accf02"
)
SOURCE_INVENTORY_SHA256 = (
    "5767215fcbf3d04c1fab016ba0f26bf76fef0024da24643dad2ea5300a878258"
)
BOUNDARY_INDEX_SHA256 = (
    "b2fcc6f93950460407d75683ebf9ff20ac1a4b80a129cfc11c5cdd8232640cb2"
)
RELOCATION_MANIFEST_SHA256 = (
    "9763ea44d4ac4ce7d5795c146614667abf38c22be84861bfdae30805243ea672"
)
STREAMING_CONTRACT_SHA256 = (
    "895230add522598ea063f033e486973765ffb68f267eb1d4c1a05639433a11bc"
)
G6E_COMPONENT_SHA256 = (
    "6bc5f9be80ad63c5699c0a82f8ff021a145383e4d39b0f5ebfc3c7d5e8e38466"
)
PINNED_INVENTORY_SHA256 = (
    "b3517ac7fc017b3c1d9f45d9e522dad8efa13d0d17500fc0c3109850987260eb"
)
EXPECTED_LAZY_SITE_COUNT = 92
EXPECTED_BOUND_CANDIDATE_COUNT = 63
EXPECTED_WEAK_DEFINITION_COUNT = 24
EXPECTED_IFUNC_DEFINITION_COUNT = 5
MAX_POLICY_BYTES = 16 * 1024
MAX_CANONICAL_BYTES = 16 * 1024 * 1024
MAX_LAZY_SITES = 4_096
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_PATH = Path(__file__).with_name(
    "forward_edge_eager_plt_candidate_policy.json"
)
_TOKEN = object()
_DISPOSITION_OUTCOMES = frozenset({
    "bound_candidate",
    "target_not_indexed",
    "symbol_index_invalid",
    "weak_reference",
    "reference_binding_unsupported",
    "reference_visibility_unsupported",
    "reference_version_provider_unsupported",
    "reference_version_unavailable",
    "ifunc_reference",
    "reference_not_function",
    "definition_section_reserved",
    "weak_definition",
    "gnu_unique_definition",
    "definition_binding_or_visibility_unsupported",
    "ifunc_definition",
    "definition_not_function",
    "definition_not_unique",
})
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...]]
] = {}


class EagerPltCandidateError(RuntimeError):
    """The eager profile, exact G6E lineage, or replay failed closed."""


def _fail(message: str) -> NoReturn:
    raise EagerPltCandidateError(message)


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
        _fail("eager PLT candidate deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("eager PLT candidate deadline expired")


def _canonical_bytes(value: object, deadline: float | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    result = bytearray()
    try:
        for ordinal, chunk in enumerate(encoder.iterencode(value)):
            if ordinal % 256 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("eager PLT inventory exceeds hard byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise EagerPltCandidateError(
            "eager PLT value is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"eager PLT policy duplicates JSON key {key!r}")
        result[key] = value
    return result


def _stat_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_uid,
        value.st_gid,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _directory_identity(value: os.stat_result) -> tuple[int, ...]:
    """Return replacement-sensitive identity without sibling-entry metadata."""
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_uid,
        value.st_gid,
    )


def _read_policy() -> tuple[bytes, tuple[int, ...], tuple[int, ...]]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if type(nofollow) is not int or not nofollow:
        _fail("eager PLT policy no-follow support is unavailable")
    absolute_parent = Path(os.path.abspath(_POLICY_PATH.parent))
    try:
        resolved_parent = _POLICY_PATH.parent.resolve(strict=True)
        visible_parent = os.stat(resolved_parent, follow_symlinks=False)
    except OSError as exc:
        raise EagerPltCandidateError(
            "eager PLT policy parent is unavailable"
        ) from exc
    if resolved_parent != absolute_parent or not stat.S_ISDIR(visible_parent.st_mode):
        _fail("eager PLT policy parent uses symlink traversal")
    directory_fd = -1
    descriptor = -1
    try:
        directory_fd = os.open(
            resolved_parent,
            os.O_RDONLY | os.O_CLOEXEC | nofollow | getattr(os, "O_DIRECTORY", 0),
        )
        opened_parent = os.fstat(directory_fd)
        if (
            not stat.S_ISDIR(opened_parent.st_mode)
            or (opened_parent.st_dev, opened_parent.st_ino)
            != (visible_parent.st_dev, visible_parent.st_ino)
        ):
            _fail("eager PLT policy parent identity changed")
        descriptor = os.open(
            _POLICY_PATH.name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | nofollow,
            dir_fd=directory_fd,
        )
        before = os.fstat(descriptor)
        visible_before = os.stat(
            _POLICY_PATH.name, dir_fd=directory_fd, follow_symlinks=False
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 < before.st_size <= MAX_POLICY_BYTES
            or _stat_identity(before) != _stat_identity(visible_before)
        ):
            _fail("eager PLT policy is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65_536))
            if not chunk:
                _fail("eager PLT policy read ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail("eager PLT policy grew during read")
        after = os.fstat(descriptor)
        visible_after = os.stat(
            _POLICY_PATH.name, dir_fd=directory_fd, follow_symlinks=False
        )
        if (
            _stat_identity(after) != _stat_identity(before)
            or _stat_identity(visible_after) != _stat_identity(before)
        ):
            _fail("eager PLT policy changed during read")
        visible_parent_after = os.stat(resolved_parent, follow_symlinks=False)
        if (
            not stat.S_ISDIR(visible_parent_after.st_mode)
            or _directory_identity(visible_parent_after)
            != _directory_identity(opened_parent)
        ):
            _fail("eager PLT policy parent identity changed")
        return (
            b"".join(chunks),
            _stat_identity(before),
            _directory_identity(opened_parent),
        )
    except OSError as exc:
        raise EagerPltCandidateError(
            "eager PLT policy cannot be opened safely"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if directory_fd >= 0:
            os.close(directory_fd)


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0] is observed:
            _MINTS.pop(key, None)


def _retain_mint(instance: object, sources: tuple[object, ...]) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key, reference
        ),
    )
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0]() is not None:
            _fail("eager PLT mint identity collided")
        _MINTS[key] = (observed, witness, sources)
    return witness


def _mint_is_current(
    instance: object, witness: object, sources: tuple[object, ...]
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and retained[1] is witness
            and len(retained[2]) == len(sources)
            and all(left is right for left, right in zip(retained[2], sources))
        )


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class EagerPltCandidatePolicy:
    policy_sha256: str
    _raw: bytes = field(repr=False, compare=False)
    _file_identity: tuple[int, ...] = field(repr=False, compare=False)
    _parent_identity: tuple[int, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        raw: bytes,
        file_identity: tuple[int, ...],
        parent_identity: tuple[int, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("eager PLT policy is loader-minted")
        try:
            payload = json.loads(
                raw.decode("ascii", "strict"),
                object_pairs_hook=_reject_pairs,
                parse_constant=lambda value: _fail(
                    f"eager PLT policy contains non-finite {value}"
                ),
            )
        except EagerPltCandidateError:
            raise
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise EagerPltCandidateError(
                "eager PLT policy is not strict ASCII JSON"
            ) from exc
        expected = {
            "backend": POLICY_BACKEND,
            "binding_kind": "exact_eager_profile_conditional_candidate",
            "boundary_index_sha256": BOUNDARY_INDEX_SHA256,
            "eager_environment_sha256": (
                PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
            ),
            "eager_live_policy_sha256": (
                PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
            ),
            "eager_loader_policy_sha256": (
                PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
            ),
            "g6e_component_sha256": G6E_COMPONENT_SHA256,
            "g6e_policy_sha256": G6E_POLICY_SHA256,
            "object_closure_sha256": (
                PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
            ),
            "policy_name": POLICY_NAME,
            "relocation_manifest_sha256": RELOCATION_MANIFEST_SHA256,
            "require_bind_now": True,
            "require_exact_g6e_capability": True,
            "require_jump_slot": True,
            "require_rela": True,
            "require_strong_ordinary_function": True,
            "require_zero_addend": True,
            "schema_version": SCHEMA_VERSION,
            "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
            "source_lazy_site_count": EXPECTED_LAZY_SITE_COUNT,
            "startup_relocation_sha256": STARTUP_RELOCATION_SHA256,
            "streaming_contract_sha256": STREAMING_CONTRACT_SHA256,
        }
        if type(payload) is not dict or payload != expected or _sha(raw) != POLICY_SHA256:
            _fail("eager PLT policy bytes differ from the pinned artifact")
        object.__setattr__(self, "policy_sha256", POLICY_SHA256)
        object.__setattr__(self, "_raw", raw)
        object.__setattr__(self, "_file_identity", file_identity)
        object.__setattr__(self, "_parent_identity", parent_identity)
        sources = (raw, file_identity, parent_identity)
        object.__setattr__(self, "_witness", _retain_mint(self, sources))
        self.validate()

    def validate(self) -> None:
        raw, file_identity, parent_identity = _read_policy()
        sources = (self._raw, self._file_identity, self._parent_identity)
        if (
            type(self) is not EagerPltCandidatePolicy
            or not _mint_is_current(self, self._witness, sources)
            or raw != self._raw
            or file_identity != self._file_identity
            or parent_identity != self._parent_identity
            or _sha(raw) != self.policy_sha256
            or self.policy_sha256 != POLICY_SHA256
        ):
            _fail("eager PLT policy provenance is stale")

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("EagerPltCandidatePolicy cannot be serialized")


def load_eager_plt_candidate_policy() -> EagerPltCandidatePolicy:
    raw, file_identity, parent_identity = _read_policy()
    return EagerPltCandidatePolicy(
        _TOKEN, raw, file_identity, parent_identity
    )


@dataclass(frozen=True, order=True, slots=True)
class EagerPltCandidate:
    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    target: ObjectRelativeLocation
    relocation_sha256: str
    symbol: ResolvedSymbol

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address <= _UINT64_MAX
            or type(self.target) is not ObjectRelativeLocation
            or type(self.relocation_sha256) is not str
            or _SHA256_RE.fullmatch(self.relocation_sha256) is None
            or type(self.symbol) is not ResolvedSymbol
            or self.target.object_index != self.symbol.definition_object_index
            or self.target.virtual_address
            != self.symbol.definition_virtual_address
        ):
            raise ValueError("eager PLT candidate is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.site.canonical_payload(),
            self.terminator,
            self.slot_virtual_address,
            self.target.canonical_payload(),
            self.relocation_sha256,
            self.symbol.canonical_payload(),
        ]


@dataclass(frozen=True, order=True, slots=True)
class EagerPltDisposition:
    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    relocation_sha256: str
    requester_object_index: int
    reference_symbol_index: int
    outcome: str
    target: ObjectRelativeLocation | None

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address <= _UINT64_MAX
            or type(self.relocation_sha256) is not str
            or _SHA256_RE.fullmatch(self.relocation_sha256) is None
            or type(self.requester_object_index) is not int
            or self.requester_object_index != self.site.object_index
            or type(self.reference_symbol_index) is not int
            or self.reference_symbol_index <= 0
            or self.outcome not in _DISPOSITION_OUTCOMES
            or (self.outcome == "bound_candidate") != (self.target is not None)
            or (
                self.target is not None
                and type(self.target) is not ObjectRelativeLocation
            )
        ):
            raise ValueError("eager PLT disposition is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.site.canonical_payload(),
            self.terminator,
            self.slot_virtual_address,
            self.relocation_sha256,
            self.requester_object_index,
            self.reference_symbol_index,
            self.outcome,
            None if self.target is None else self.target.canonical_payload(),
        ]


def _replay(
    source: StaticIndirectRuleInventory,
    deadline: float | None,
) -> tuple[
    tuple[EagerPltDisposition, ...],
    tuple[EagerPltCandidate, ...],
    tuple[OrdinaryFunctionResolutionAttempt, ...],
]:
    lazy = tuple(item for item in source.dispositions if item.outcome == "lazy_jump_slot")
    if len(lazy) != EXPECTED_LAZY_SITE_COUNT or len(lazy) > MAX_LAZY_SITES:
        _fail("G6E lazy JUMP_SLOT census differs from the pinned profile")
    relocation_by_slot = {
        (item.object_index, item.destination): item
        for item in source._relocations.relocations
    }
    if len(relocation_by_slot) != len(source._relocations.relocations):
        _fail("G6E relocation source has duplicate destinations")
    pending = []
    references: set[tuple[int, int]] = set()
    for ordinal, item in enumerate(lazy):
        if ordinal % 64 == 0:
            _check(deadline)
        row = source._index.object_indexes[item.site.object_index].row_at(
            item.site.virtual_address
        )
        if row is None:
            _fail("G6E lazy site is absent from the retained boundary index")
        operand = decode_exact_indirect_operand(row.raw_bytes)
        if (
            row.terminator != item.terminator
            or operand.terminator != item.terminator
            or operand.operand_kind != "memory"
            or operand.rip_relative is not True
            or row.virtual_address > _UINT64_MAX - row.byte_length
        ):
            _fail("G6E lazy site differs from exact RIP operand semantics")
        slot = row.virtual_address + row.byte_length + operand.displacement
        if not 0 <= slot <= _UINT64_MAX or slot != item.slot_virtual_address:
            _fail("G6E lazy site slot differs from exact RIP semantics")
        relocation = relocation_by_slot.get((item.site.object_index, slot))
        if (
            relocation is None
            or relocation.relocation_sha256 != item.relocation_sha256
            or relocation.object_index != item.site.object_index
            or relocation.destination != slot
            or relocation.width != 8
            or relocation.encoding != "rela"
            or relocation.source_table != "jmprel"
            or relocation.addend != 0
            or relocation.symbol_index <= 0
            or relocation.symbol_kind != 2
            or relocation.symbol_bind != 1
            or relocation.control_class != "jump_slot"
            or relocation.object_bind_now is not False
        ):
            _fail("G6E lazy JUMP_SLOT row differs from pinned held semantics")
        pending.append((item, relocation))
        references.add((relocation.object_index, relocation.symbol_index))
    canonical_references = tuple(sorted(references))
    attempts = resolve_ordinary_function_attempts(
        source._index._startup,
        canonical_references,
        deadline_monotonic=deadline,
    )
    by_reference = {}
    for key, attempt in zip(canonical_references, attempts, strict=True):
        if key != (
            attempt.requester_object_index,
            attempt.reference_symbol_index,
        ):
            _fail("ordinary resolution attempt key differs from its request")
        by_reference[key] = attempt
    dispositions: list[EagerPltDisposition] = []
    candidates: list[EagerPltCandidate] = []
    for ordinal, (item, relocation) in enumerate(pending):
        if ordinal % 64 == 0:
            _check(deadline)
        attempt = by_reference[(relocation.object_index, relocation.symbol_index)]
        target = None
        outcome = attempt.failure_kind
        if attempt.symbol is not None:
            symbol = attempt.symbol
            target = ObjectRelativeLocation(
                symbol.definition_object_index,
                symbol.definition_virtual_address,
            )
            if source._index.object_indexes[target.object_index].row_at(
                target.virtual_address
            ) is None:
                outcome = "target_not_indexed"
                target = None
            else:
                outcome = "bound_candidate"
                candidates.append(EagerPltCandidate(
                    item.site,
                    item.terminator,
                    item.slot_virtual_address,
                    target,
                    relocation.relocation_sha256,
                    symbol,
                ))
        assert outcome is not None
        dispositions.append(EagerPltDisposition(
            item.site,
            item.terminator,
            item.slot_virtual_address,
            relocation.relocation_sha256,
            relocation.object_index,
            relocation.symbol_index,
            outcome,
            target,
        ))
    canonical_dispositions = tuple(sorted(dispositions))
    canonical_candidates = tuple(sorted(candidates))
    if (
        len(canonical_dispositions) != len(lazy)
        or len({item.site for item in canonical_dispositions}) != len(lazy)
        or len({item.site for item in canonical_candidates})
        != len(canonical_candidates)
    ):
        _fail("eager PLT result is duplicate or incomplete")
    return canonical_dispositions, canonical_candidates, attempts


def _component_sha256(
    dispositions: tuple[EagerPltDisposition, ...],
    candidates: tuple[EagerPltCandidate, ...],
    attempts: tuple[OrdinaryFunctionResolutionAttempt, ...],
    deadline: float | None,
) -> str:
    return _sha(_canonical_bytes({
        "dispositions": [item.canonical_payload() for item in dispositions],
        "candidates": [item.canonical_payload() for item in candidates],
        "resolution_attempts": [item.canonical_payload() for item in attempts],
    }, deadline))


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class EagerPltCandidateInventory:
    source_inventory_sha256: str
    boundary_index_sha256: str
    streaming_contract_sha256: str
    relocation_manifest_sha256: str
    g6e_component_sha256: str
    startup_relocation_sha256: str
    object_closure_sha256: str
    g6e_policy_sha256: str
    eager_policy_sha256: str
    eager_loader_policy_sha256: str
    eager_environment_sha256: str
    policy_sha256: str
    dispositions: tuple[EagerPltDisposition, ...]
    candidates: tuple[EagerPltCandidate, ...]
    resolution_attempts: tuple[OrdinaryFunctionResolutionAttempt, ...]
    source_lazy_site_count: int
    bound_candidate_count: int
    schema_version: int
    backend: str
    exact_g6e_capability_retained: bool
    exact_eager_profile_bound: bool
    eager_plt_family_scan_complete: bool
    ordinary_symbol_attempts_complete: bool
    loader_version_availability_validated: bool
    loader_version_provider_semantics_complete: bool
    runtime_environment_observed: bool
    runtime_slot_values_bound: bool
    independent_indirect_rules_complete: bool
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
    _source: StaticIndirectRuleInventory = field(repr=False, compare=False)
    _eager_policy: LiveObjectPolicy = field(repr=False, compare=False)
    _policy: EagerPltCandidatePolicy = field(repr=False, compare=False)
    _component_sha256: str = field(repr=False, compare=False)
    _state: tuple[object, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: StaticIndirectRuleInventory,
        eager_policy: LiveObjectPolicy,
        policy: EagerPltCandidatePolicy,
        dispositions: tuple[EagerPltDisposition, ...],
        candidates: tuple[EagerPltCandidate, ...],
        attempts: tuple[OrdinaryFunctionResolutionAttempt, ...],
        source_digest: str,
        deadline: float | None,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("eager PLT inventory is binder-minted")
        if source_digest != SOURCE_INVENTORY_SHA256:
            _fail("G6E source digest differs from its pinned capability")
        values: dict[str, object] = {
            "source_inventory_sha256": source_digest,
            "boundary_index_sha256": source.boundary_index_sha256,
            "streaming_contract_sha256": source._index.streaming_contract_sha256,
            "relocation_manifest_sha256": source.relocation_manifest_sha256,
            "g6e_component_sha256": source._component_sha256,
            "startup_relocation_sha256": source.startup_relocation_sha256,
            "object_closure_sha256": source.object_closure_sha256,
            "g6e_policy_sha256": source.policy_sha256,
            "eager_policy_sha256": eager_policy.digest(),
            "eager_loader_policy_sha256": eager_policy.loader_policy.digest(),
            "eager_environment_sha256": eager_policy.loader_policy.environment_sha256,
            "policy_sha256": policy.policy_sha256,
            "dispositions": dispositions,
            "candidates": candidates,
            "resolution_attempts": attempts,
            "source_lazy_site_count": len(dispositions),
            "bound_candidate_count": len(candidates),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "exact_g6e_capability_retained": True,
            "exact_eager_profile_bound": True,
            "eager_plt_family_scan_complete": True,
            "ordinary_symbol_attempts_complete": True,
            "loader_version_availability_validated": True,
            "loader_version_provider_semantics_complete": False,
            "runtime_environment_observed": False,
            "runtime_slot_values_bound": False,
            "independent_indirect_rules_complete": False,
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
            "_source": source,
            "_eager_policy": eager_policy,
            "_policy": policy,
        }
        public_names = tuple(name for name in values if not name.startswith("_"))
        state = tuple(values[name] for name in public_names)
        component_sha256 = _component_sha256(
            dispositions, candidates, attempts, deadline
        )
        values["_component_sha256"] = component_sha256
        values["_state"] = state
        for name, value in values.items():
            object.__setattr__(self, name, value)
        sources = (
            source,
            eager_policy,
            policy,
            dispositions,
            candidates,
            attempts,
            component_sha256,
            state,
        )
        object.__setattr__(self, "_witness", _retain_mint(self, sources))

    def _canonical_bytes_with_source_digest(
        self,
        deadline: float | None,
        source_digest: str,
    ) -> bytes:
        """Validate one already-authenticated source boundary and this result."""

        names = tuple(
            field.name for field in self.__dataclass_fields__.values()
            if not field.name.startswith("_")
        )
        current = tuple(getattr(self, name) for name in names)
        sources = (
            self._source,
            self._eager_policy,
            self._policy,
            self.dispositions,
            self.candidates,
            self.resolution_attempts,
            self._component_sha256,
            self._state,
        )
        _check(deadline)
        self._policy.validate()
        _check(deadline)
        self._eager_policy.canonical_bytes()
        _check(deadline)
        if (
            type(self) is not EagerPltCandidateInventory
            or not _mint_is_current(self, self._witness, sources)
            or current != self._state
            or self.source_inventory_sha256 != source_digest
            or self.source_inventory_sha256 != SOURCE_INVENTORY_SHA256
            or self.boundary_index_sha256 != BOUNDARY_INDEX_SHA256
            or self.boundary_index_sha256 != self._source.boundary_index_sha256
            or self.streaming_contract_sha256 != STREAMING_CONTRACT_SHA256
            or self.streaming_contract_sha256
            != self._source._index.streaming_contract_sha256
            or self.relocation_manifest_sha256
            != self._source.relocation_manifest_sha256
            or self.relocation_manifest_sha256 != RELOCATION_MANIFEST_SHA256
            or self.g6e_component_sha256 != G6E_COMPONENT_SHA256
            or self.g6e_component_sha256 != self._source._component_sha256
            or self.startup_relocation_sha256 != STARTUP_RELOCATION_SHA256
            or self.object_closure_sha256
            != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
            or self.g6e_policy_sha256 != G6E_POLICY_SHA256
            or self.eager_policy_sha256
            != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
            or self.eager_loader_policy_sha256
            != PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
            or self.eager_environment_sha256
            != PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
            or self.policy_sha256 != POLICY_SHA256
            or self.source_lazy_site_count != len(self.dispositions)
            or self.source_lazy_site_count != EXPECTED_LAZY_SITE_COUNT
            or self.bound_candidate_count != len(self.candidates)
            or self.bound_candidate_count != EXPECTED_BOUND_CANDIDATE_COUNT
            or sum(
                item.outcome == "weak_definition" for item in self.dispositions
            ) != EXPECTED_WEAK_DEFINITION_COUNT
            or sum(
                item.outcome == "ifunc_definition" for item in self.dispositions
            ) != EXPECTED_IFUNC_DEFINITION_COUNT
            or self._component_sha256 != _component_sha256(
                self.dispositions,
                self.candidates,
                self.resolution_attempts,
                deadline,
            )
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(getattr(self, name) is not True for name in (
                "exact_g6e_capability_retained",
                "exact_eager_profile_bound",
                "eager_plt_family_scan_complete",
                "ordinary_symbol_attempts_complete",
                "loader_version_availability_validated",
            ))
            or any(getattr(self, name) is not False for name in (
                "loader_version_provider_semantics_complete",
                "runtime_environment_observed",
                "runtime_slot_values_bound",
                "independent_indirect_rules_complete",
                "global_relocations_complete",
                "ifunc_results_bound",
                "irelative_results_bound",
                "live_history_bound",
                "confinement_bound",
                "complete_decoder_graph",
                "verifier_authority",
                "rollout_authority",
                "test_evolution_authority",
            ))
            or self.non_authoritative is not True
        ):
            _fail("eager PLT inventory provenance or flags are stale")
        for item in self.dispositions:
            item.__post_init__()
        for item in self.candidates:
            item.__post_init__()
        for item in self.resolution_attempts:
            item.__post_init__()
        payload = {
            name: (
                [item.canonical_payload() for item in value]
                if name in {"dispositions", "candidates", "resolution_attempts"}
                else value
            )
            for name, value in zip(names, current, strict=True)
        }
        return _canonical_bytes(payload, deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        _check(deadline)
        source_digest = self._source.digest(deadline)
        _check(deadline)
        return self._canonical_bytes_with_source_digest(deadline, source_digest)

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("EagerPltCandidateInventory cannot be serialized")


def bind_eager_plt_candidates(
    source: StaticIndirectRuleInventory,
    eager_policy: LiveObjectPolicy,
    policy: EagerPltCandidatePolicy,
    *,
    deadline_monotonic: float | None = None,
) -> EagerPltCandidateInventory:
    """Replay all exact G6E lazy PLT sites under the pinned eager profile."""

    deadline = _deadline(deadline_monotonic)
    if type(source) is not StaticIndirectRuleInventory:
        raise TypeError("source must be one exact StaticIndirectRuleInventory")
    if type(eager_policy) is not LiveObjectPolicy:
        raise TypeError("eager_policy must be one exact LiveObjectPolicy")
    if type(policy) is not EagerPltCandidatePolicy:
        raise TypeError("policy must be one exact EagerPltCandidatePolicy")
    _check(deadline)
    policy.validate()
    _check(deadline)
    source_digest = source.digest(deadline)
    _check(deadline)
    eager_policy.canonical_bytes()
    _check(deadline)
    loader = eager_policy.loader_policy
    if (
        eager_policy.name != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME
        or eager_policy.digest()
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
        or eager_policy.manifest.digest()
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
        or loader.digest() != PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
        or loader.environment != PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT
        or loader.environment_sha256
        != PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
        or loader.bind_now is not True
        or loader.cache_disabled is not True
        or loader.preload_absent is not True
        or loader.hwcaps_variants_absent is not True
        or source.policy_sha256 != G6E_POLICY_SHA256
        or source_digest != SOURCE_INVENTORY_SHA256
        or source.boundary_index_sha256 != BOUNDARY_INDEX_SHA256
        or source._index.streaming_contract_sha256
        != STREAMING_CONTRACT_SHA256
        or source.relocation_manifest_sha256 != RELOCATION_MANIFEST_SHA256
        or source._component_sha256 != G6E_COMPONENT_SHA256
        or source.object_closure_sha256
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
        or source.startup_relocation_sha256 != STARTUP_RELOCATION_SHA256
        or source._index._object_manifest is not eager_policy.manifest
        or source._index._startup is not source._relocations._source
        or source.whole_index_scanned is not True
        or source.supported_policy_family_scan_complete is not True
        or source.non_authoritative is not True
    ):
        _fail("G6E source and eager profile do not share exact pinned lineage")
    _check(deadline)
    dispositions, candidates, attempts = _replay(source, deadline)
    _check(deadline)
    result = EagerPltCandidateInventory(
        _TOKEN,
        source,
        eager_policy,
        policy,
        dispositions,
        candidates,
        attempts,
        source_digest,
        deadline,
    )
    _check(deadline)
    result_digest = _sha(
        result._canonical_bytes_with_source_digest(deadline, source_digest)
    )
    if result_digest != PINNED_INVENTORY_SHA256:
        _fail("eager PLT inventory differs from its pinned census")
    _check(deadline)
    if source.digest(deadline) != source_digest:
        _fail("G6E source changed during eager PLT binding")
    _check(deadline)
    eager_policy.canonical_bytes()
    _check(deadline)
    return result

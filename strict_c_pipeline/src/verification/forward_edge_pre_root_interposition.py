"""Exact pre-root weak-symbol interposition causality for G6I1 mismatches.

The ordinary PLT census retains seven libgcc JUMP_SLOT values whose stopped
targets differ from G6F's deliberately narrow strong-definition fallback.
This binder explains only those rows from held ELF and authenticated app-exec
state.  It replays glibc 2.39's default-version fallback, requires the weak
definition to be first in the main-executable lookup scope, and proves that
``LD_DYNAMIC_WEAK`` was absent so lookup terminates at that definition.

The result proves pre-root relocation-selection causality, not an observed
write history or future slot immutability.  It emits no indirect-site rule and
grants no graph, confinement, verifier, rollout, or test-evolution authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import re
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_eager_plt_candidates import (
    PINNED_INVENTORY_SHA256 as G6F_INVENTORY_SHA256,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_live_object_policy import (
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT,
    PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256,
)
from .forward_edge_live_parent import RuntimeEnvironmentSeal
from .forward_edge_ordinary_plt_slot_census import (
    OrdinaryPltSlotCensus,
    OrdinaryPltSlotEvidence,
)
from .forward_edge_startup_relocations import (
    ResolvedExecutableInterposition,
    StartupRelocationManifest,
    resolve_executable_interpositions,
)


SCHEMA_VERSION = 1
BACKEND = "pre-root-glibc239-weak-interposition-causality-x86_64-v1"
EXPECTED_INTERPOSITION_COUNT = 7
EXPECTED_LOOKUP_SCOPE = (0, 2, 4, 3, 1)
MAX_ROWS = 64
MAX_CANONICAL_BYTES = 2 * 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class PreRootInterpositionError(RuntimeError):
    """Held lookup or app-exec interposition evidence failed closed."""


def _fail(message: str) -> NoReturn:
    raise PreRootInterpositionError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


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
        _fail("pre-root interposition deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("pre-root interposition deadline expired")


def _canonical_bytes(value: object, deadline: float | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    result = bytearray()
    try:
        for ordinal, chunk in enumerate(encoder.iterencode(value)):
            if ordinal % 256 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("pre-root interposition evidence exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise PreRootInterpositionError(
            "pre-root interposition evidence is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _retain_mint(
    owner: object,
    sources: tuple[object, ...],
    state: bytes,
) -> object:
    witness = object()
    key = id(owner)

    def remove(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            current = _MINTS.get(key)
            if current is not None and current[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, remove)
    with _MINT_LOCK:
        current = _MINTS.get(key)
        if current is not None and current[0]() is not None:
            _fail("pre-root interposition mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _mint_is_current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _MINT_LOCK:
        current = _MINTS.get(id(owner))
    return bool(
        current is not None
        and current[0]() is owner
        and current[1] is witness
        and len(current[2]) == len(sources)
        and all(
            left is right
            for left, right in zip(current[2], sources, strict=True)
        )
        and type(current[3]) is bytes
        and hmac.compare_digest(current[3], state)
    )


@dataclass(frozen=True, order=True, slots=True)
class PreRootInterpositionEvidence:
    """One mismatched root slot explained by an exact held weak definition."""

    site: ObjectRelativeLocation
    relocation_sha256: str
    fallback_target: ObjectRelativeLocation
    observed_target: ObjectRelativeLocation
    definition: ResolvedExecutableInterposition
    cause: str

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or type(self.fallback_target) is not ObjectRelativeLocation
            or type(self.observed_target) is not ObjectRelativeLocation
            or type(self.definition) is not ResolvedExecutableInterposition
            or self.observed_target.object_index
            != self.definition.definition_object_index
            or self.observed_target.virtual_address
            != self.definition.definition_virtual_address
            or self.fallback_target == self.observed_target
            or self.cause
            != "main_executable_default_version_weak_first_definition"
        ):
            raise ValueError("pre-root interposition evidence is malformed")
        _digest(self.relocation_sha256, "interposition relocation")
        self.definition.__post_init__()

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.site.canonical_payload(),
            self.relocation_sha256,
            self.fallback_target.canonical_payload(),
            self.observed_target.canonical_payload(),
            self.definition.canonical_payload(),
            self.cause,
        ]


def _inputs(
    source: OrdinaryPltSlotCensus,
    deadline: float | None,
) -> tuple[StartupRelocationManifest, RuntimeEnvironmentSeal]:
    _check(deadline)
    source.canonical_bytes(deadline)
    runtime_source = source._source
    g6f = runtime_source._source
    eager_policy = g6f._eager_policy
    startup = g6f._source._index._startup
    environment_seal = runtime_source._environment_seal
    if (
        type(startup) is not StartupRelocationManifest
        or type(environment_seal) is not RuntimeEnvironmentSeal
        or g6f.digest(deadline) != G6F_INVENTORY_SHA256
        or eager_policy.digest()
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
        or eager_policy.manifest.digest()
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
        or eager_policy.loader_policy.digest()
        != PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
        or eager_policy.loader_policy.environment
        != PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT
        or eager_policy.loader_policy.environment_sha256
        != PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
        or environment_seal.environment
        != PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT
        or environment_seal.environment_sha256
        != PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
        or environment_seal.loader_policy_sha256
        != PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
        or environment_seal.live_object_policy_sha256
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
        or environment_seal.closure_sha256
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
        or environment_seal.snapshot_only is not True
        or environment_seal.digest() != environment_seal.seal_sha256
        or startup.lookup_scope != EXPECTED_LOOKUP_SCOPE
        or startup.digest() != g6f.startup_relocation_sha256
        or ("LD_BIND_NOW", "1") not in environment_seal.environment
        or any(name == "LD_DYNAMIC_WEAK" for name, _value in environment_seal.environment)
    ):
        _fail("pre-root interposition lineage or loader environment differs")
    return startup, environment_seal


def _derive(
    source: OrdinaryPltSlotCensus,
    deadline: float | None,
) -> tuple[
    tuple[PreRootInterpositionEvidence, ...],
    StartupRelocationManifest,
    RuntimeEnvironmentSeal,
]:
    startup, environment_seal = _inputs(source, deadline)
    mismatches = tuple(
        item for item in source.evidence
        if item.outcome == "runtime_target_mismatch"
    )
    if (
        len(mismatches) != EXPECTED_INTERPOSITION_COUNT
        or len(mismatches) > MAX_ROWS
        or any(type(item) is not OrdinaryPltSlotEvidence for item in mismatches)
        or len({item.site for item in mismatches}) != len(mismatches)
    ):
        _fail("pre-root interposition mismatch census differs")
    references = tuple(sorted({
        (item.symbol.requester_object_index, item.symbol.reference_symbol_index)
        for item in mismatches
    }))
    if len(references) != len(mismatches):
        _fail("pre-root interposition references are not one-to-one")
    definitions = resolve_executable_interpositions(
        startup,
        references,
        deadline_monotonic=deadline,
    )
    by_reference = {
        (item.requester_object_index, item.reference_symbol_index): item
        for item in definitions
    }
    if len(by_reference) != len(definitions) or len(definitions) != len(mismatches):
        _fail("pre-root interposition definition query is incomplete")

    rows: list[PreRootInterpositionEvidence] = []
    for item in mismatches:
        _check(deadline)
        item.__post_init__()
        definition = by_reference.get((
            item.symbol.requester_object_index,
            item.symbol.reference_symbol_index,
        ))
        if (
            type(definition) is not ResolvedExecutableInterposition
            or definition.name != item.symbol.name
            or definition.version_name != item.symbol.version_name
            or definition.version_hash != item.symbol.version_hash
            or definition.version_hidden != item.symbol.version_hidden
            or definition.definition_object_index != 0
            or item.observed_target.object_index != 0
            or item.observed_target.virtual_address
            != definition.definition_virtual_address
            or item.slot_map_permissions != "rw-p"
        ):
            _fail("root mismatch differs from held executable interposition")
        rows.append(PreRootInterpositionEvidence(
            item.site,
            item.relocation_sha256,
            item.target,
            item.observed_target,
            definition,
            "main_executable_default_version_weak_first_definition",
        ))
    exact = tuple(sorted(rows))
    if len(exact) != EXPECTED_INTERPOSITION_COUNT:
        _fail("pre-root interposition evidence is incomplete")
    return exact, startup, environment_seal


_TRUE_FLAGS = (
    "exact_g6i1_lineage_retained",
    "exact_glibc239_loader_identity_bound",
    "exact_app_exec_environment_bound",
    "eager_relocation_bound",
    "main_executable_first_lookup_scope_bound",
    "default_version_fallback_bound",
    "dynamic_weak_absence_bound",
    "weak_first_definition_termination_bound",
    "all_runtime_mismatches_explained",
    "pre_root_interposition_causality_bound",
)
_FALSE_FLAGS = (
    "natural_execution_history_bound",
    "runtime_history_bound",
    "post_root_slot_immutability_bound",
    "independent_indirect_rules_complete",
    "complete_decoder_graph",
    "confinement_bound",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class PreRootInterpositionInventory:
    source_census_sha256: str
    startup_relocation_sha256: str
    runtime_environment_seal_sha256: str
    loader_policy_sha256: str
    environment_sha256: str
    object_closure_sha256: str
    root_elf_sha256: str
    loader_elf_sha256: str
    lookup_scope: tuple[int, ...]
    evidence: tuple[PreRootInterpositionEvidence, ...]
    interposition_count: int
    component_sha256: str
    schema_version: int
    backend: str
    exact_g6i1_lineage_retained: bool
    exact_glibc239_loader_identity_bound: bool
    exact_app_exec_environment_bound: bool
    eager_relocation_bound: bool
    main_executable_first_lookup_scope_bound: bool
    default_version_fallback_bound: bool
    dynamic_weak_absence_bound: bool
    weak_first_definition_termination_bound: bool
    all_runtime_mismatches_explained: bool
    pre_root_interposition_causality_bound: bool
    natural_execution_history_bound: bool
    runtime_history_bound: bool
    post_root_slot_immutability_bound: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _source: OrdinaryPltSlotCensus = field(repr=False, compare=False)
    _startup: StartupRelocationManifest = field(repr=False, compare=False)
    _environment_seal: RuntimeEnvironmentSeal = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: OrdinaryPltSlotCensus,
        source_sha256: str,
        evidence: tuple[PreRootInterpositionEvidence, ...],
        startup: StartupRelocationManifest,
        environment_seal: RuntimeEnvironmentSeal,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("PreRootInterpositionInventory is builder-minted")
        manifest, _held_elf_bytes = startup.require_held_closure()
        component_sha256 = _sha(_canonical_bytes({
            "backend": BACKEND,
            "evidence": [item.canonical_payload() for item in evidence],
            "source_census_sha256": source_sha256,
        }))
        values: dict[str, object] = {
            "source_census_sha256": source_sha256,
            "startup_relocation_sha256": startup.digest(),
            "runtime_environment_seal_sha256": environment_seal.digest(),
            "loader_policy_sha256": PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256,
            "environment_sha256": PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
            "object_closure_sha256": manifest.digest(),
            "root_elf_sha256": manifest.objects[0].sha256,
            "loader_elf_sha256": manifest.objects[1].sha256,
            "lookup_scope": startup.lookup_scope,
            "evidence": evidence,
            "interposition_count": len(evidence),
            "component_sha256": component_sha256,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_source": source,
            "_startup": startup,
            "_environment_seal": environment_seal,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        sources = (source, startup, environment_seal, evidence, state)
        object.__setattr__(self, "_witness", _retain_mint(self, sources, state))

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_bytes({
            "backend": self.backend,
            "component_sha256": self.component_sha256,
            "digests": {
                name: getattr(self, name)
                for name in (
                    "source_census_sha256",
                    "startup_relocation_sha256",
                    "runtime_environment_seal_sha256",
                    "loader_policy_sha256",
                    "environment_sha256",
                    "object_closure_sha256",
                    "root_elf_sha256",
                    "loader_elf_sha256",
                )
            },
            "evidence": [item.canonical_payload() for item in self.evidence],
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "interposition_count": self.interposition_count,
            "lookup_scope": list(self.lookup_scope),
            "schema_version": self.schema_version,
        }, deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        source_sha256 = self._source.digest(deadline)
        evidence, startup, environment_seal = _derive(self._source, deadline)
        state = self._state_bytes(deadline)
        sources = (
            self._source,
            self._startup,
            self._environment_seal,
            self.evidence,
            self._state,
        )
        manifest, _held_elf_bytes = startup.require_held_closure()
        expected_component = _sha(_canonical_bytes({
            "backend": BACKEND,
            "evidence": [item.canonical_payload() for item in evidence],
            "source_census_sha256": source_sha256,
        }, deadline))
        for name in (
            "source_census_sha256",
            "startup_relocation_sha256",
            "runtime_environment_seal_sha256",
            "loader_policy_sha256",
            "environment_sha256",
            "object_closure_sha256",
            "root_elf_sha256",
            "loader_elf_sha256",
            "component_sha256",
        ):
            _digest(getattr(self, name), f"interposition {name}")
        if (
            type(self) is not PreRootInterpositionInventory
            or not _mint_is_current(self, self._witness, sources, state)
            or not hmac.compare_digest(state, self._state)
            or startup is not self._startup
            or environment_seal is not self._environment_seal
            or evidence != self.evidence
            or source_sha256 != self.source_census_sha256
            or startup.digest() != self.startup_relocation_sha256
            or environment_seal.digest()
            != self.runtime_environment_seal_sha256
            or self.loader_policy_sha256
            != PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
            or self.environment_sha256
            != PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
            or self.object_closure_sha256 != manifest.digest()
            or self.object_closure_sha256
            != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
            or self.root_elf_sha256 != manifest.objects[0].sha256
            or self.loader_elf_sha256 != manifest.objects[1].sha256
            or self.lookup_scope != EXPECTED_LOOKUP_SCOPE
            or self.interposition_count != EXPECTED_INTERPOSITION_COUNT
            or self.interposition_count != len(self.evidence)
            or self.component_sha256 != expected_component
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
        ):
            _fail("pre-root interposition inventory is stale or forged")
        return self._state

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootInterpositionInventory cannot be serialized")


def bind_pre_root_interpositions(
    source: OrdinaryPltSlotCensus,
    *,
    deadline_monotonic: float | None = None,
) -> PreRootInterpositionInventory:
    """Bind every G6I1 runtime mismatch to exact pre-root loader causality."""

    deadline = _deadline(deadline_monotonic)
    if type(source) is not OrdinaryPltSlotCensus:
        raise TypeError("source must be one exact G6I1 census")
    source_sha256 = source.digest(deadline)
    evidence, startup, environment_seal = _derive(source, deadline)
    result = PreRootInterpositionInventory(
        _TOKEN,
        source,
        source_sha256,
        evidence,
        startup,
        environment_seal,
    )
    result.canonical_bytes(deadline)
    return result


__all__ = [
    "BACKEND",
    "EXPECTED_INTERPOSITION_COUNT",
    "PreRootInterpositionError",
    "PreRootInterpositionEvidence",
    "PreRootInterpositionInventory",
    "SCHEMA_VERSION",
    "bind_pre_root_interpositions",
]

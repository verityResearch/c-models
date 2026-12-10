"""G6I6 held-byte rules for locally guarded signed-dword jump tables.

This binder consumes the exact G6I5 capability, independently resolves every
local CMP/JA table in the retained closure, cross-calibrates all ten historical
guarded tables, and mints only the additional rules.  It grants no graph,
history, confinement, verifier, rollout, or test-evolution authority.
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

from .forward_edge_guarded_jump_tables import GuardedJumpTableBinding
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from .forward_edge_startup_relocations import (
    ResolvedLocallyGuardedJumpTable,
    StartupRelocationManifest,
    resolve_locally_guarded_jump_tables,
)


SCHEMA_VERSION = 1
BACKEND = "held-local-guarded-jump-table-binding-x86_64-v1"
EXPECTED_RESOLVED_COUNT = 70
EXPECTED_CALIBRATION_COUNT = 10
EXPECTED_NEW_RULE_COUNT = 60
MAX_CANONICAL_BYTES = 4 * 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_DOMAIN = b"c-models-held-local-guarded-jump-table-authority-v1\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class LocalGuardedJumpTableError(RuntimeError):
    """Local guarded-table semantics or retained lineage failed closed."""


def _fail(message: str) -> NoReturn:
    raise LocalGuardedJumpTableError(message)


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
        _fail("local guarded-table deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("local guarded-table deadline expired")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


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
                _fail("local guarded-table evidence exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise LocalGuardedJumpTableError(
            "local guarded-table evidence is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _release(key: int, reference: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        current = _MINTS.get(key)
        if current is not None and current[0] is reference:
            _MINTS.pop(key, None)


def _retain(
    owner: object, sources: tuple[object, ...], state: bytes
) -> object:
    witness = object()
    key = id(owner)
    reference = weakref.ref(
        owner, lambda observed, retained_key=key: _release(retained_key, observed)
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("local guarded-table mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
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
        and all(left is right for left, right in zip(current[2], sources, strict=True))
        and hmac.compare_digest(current[3], state)
    )


def _rule_state(rule: IndirectSiteRule) -> tuple[object, ...]:
    rule.__post_init__()
    return (
        rule.site.object_index,
        rule.site.virtual_address,
        rule.terminator,
        tuple(
            (target.object_index, target.virtual_address)
            for target in rule.allowed_targets
        ),
        rule.authority_kind,
        rule.authority_source_sha256,
        rule.authority_pin_sha256,
    )


def _components(
    manifest: StartupRelocationManifest,
    guarded: GuardedJumpTableBinding,
    deadline: float | None,
) -> tuple[
    tuple[ResolvedLocallyGuardedJumpTable, ...],
    tuple[ResolvedLocallyGuardedJumpTable, ...],
    tuple[IndirectSiteRule, ...],
    str,
    bytes,
    bytes,
]:
    if type(manifest) is not StartupRelocationManifest:
        raise TypeError("manifest must be one exact StartupRelocationManifest")
    if type(guarded) is not GuardedJumpTableBinding:
        raise TypeError("guarded must be one exact GuardedJumpTableBinding")
    _check(deadline)
    resolved = resolve_locally_guarded_jump_tables(
        manifest, deadline_monotonic=deadline
    )
    return _components_from_resolved(manifest, guarded, resolved, deadline)


def _components_from_resolved(
    manifest: StartupRelocationManifest,
    guarded: GuardedJumpTableBinding,
    resolved: tuple[ResolvedLocallyGuardedJumpTable, ...],
    deadline: float | None,
) -> tuple[
    tuple[ResolvedLocallyGuardedJumpTable, ...],
    tuple[ResolvedLocallyGuardedJumpTable, ...],
    tuple[IndirectSiteRule, ...],
    str,
    bytes,
    bytes,
]:
    if type(manifest) is not StartupRelocationManifest:
        raise TypeError("manifest must be one exact StartupRelocationManifest")
    if type(guarded) is not GuardedJumpTableBinding:
        raise TypeError("guarded must be one exact GuardedJumpTableBinding")
    _check(deadline)
    manifest_bytes = manifest.canonical_bytes()
    guarded_bytes = guarded.canonical_bytes(deadline)
    if guarded._manifest is not manifest:
        _fail("local guarded-table lineage differs from G6I5")
    if (
        type(resolved) is not tuple
        or any(
            type(row) is not ResolvedLocallyGuardedJumpTable
            for row in resolved
        )
        or len(resolved) != EXPECTED_RESOLVED_COUNT
        or resolved != tuple(sorted(resolved))
        or len({(row.object_index, row.site_virtual_address) for row in resolved})
        != len(resolved)
    ):
        _fail("local guarded-table exact resolver census differs")
    by_site = {
        ObjectRelativeLocation(row.object_index, row.site_virtual_address): row
        for row in resolved
    }
    prior_rules = tuple(sorted((
        *guarded._libgcc.indirect_site_rules,
        *guarded.indirect_site_rules,
    )))
    if len(prior_rules) != EXPECTED_CALIBRATION_COUNT:
        _fail("local guarded-table prior rule count differs")
    calibrated: list[ResolvedLocallyGuardedJumpTable] = []
    for rule in prior_rules:
        _check(deadline)
        rule.__post_init__()
        row = by_site.get(rule.site)
        expected_targets = () if row is None else tuple(
            ObjectRelativeLocation(row.object_index, target)
            for target in row.allowed_target_virtual_addresses
        )
        if (
            type(row) is not ResolvedLocallyGuardedJumpTable
            or rule.terminator != "jump_indirect"
            or rule.allowed_targets != expected_targets
        ):
            _fail("local guarded semantics differ from a G6I5 rule")
        calibrated.append(row)
    exact_calibrated = tuple(sorted(calibrated))
    calibrated_sites = {
        (row.object_index, row.site_virtual_address) for row in exact_calibrated
    }
    additions = tuple(
        row for row in resolved
        if (row.object_index, row.site_virtual_address) not in calibrated_sites
    )
    if len(additions) != EXPECTED_NEW_RULE_COUNT:
        _fail("local guarded-table new-rule count differs")
    component_payload = {
        "backend": BACKEND,
        "g6i5_binding_sha256": _sha(guarded_bytes),
        "resolved": [row.canonical_payload() for row in resolved],
        "startup_sha256": manifest.digest(),
    }
    authority_source_sha256 = _sha(
        _DOMAIN + _canonical_bytes(component_payload, deadline)
    )
    rules: list[IndirectSiteRule] = []
    for row in additions:
        site = ObjectRelativeLocation(row.object_index, row.site_virtual_address)
        targets = tuple(
            ObjectRelativeLocation(row.object_index, target)
            for target in row.allowed_target_virtual_addresses
        )
        pin = derive_indirect_site_authority_pin(
            authority_source_sha256=authority_source_sha256,
            site=site,
            terminator="jump_indirect",
            allowed_targets=targets,
            authority_kind="independent_trusted",
        )
        rules.append(IndirectSiteRule(
            site,
            "jump_indirect",
            targets,
            "independent_trusted",
            authority_source_sha256,
            pin,
        ))
    exact_rules = tuple(sorted(rules))
    if (
        len(exact_rules) != EXPECTED_NEW_RULE_COUNT
        or len({rule.site for rule in exact_rules}) != len(exact_rules)
        or any(_SHA256_RE.fullmatch(rule.digest()) is None for rule in exact_rules)
    ):
        _fail("local guarded-table derived rules are malformed")
    if (
        manifest.canonical_bytes() != manifest_bytes
        or guarded.canonical_bytes(deadline) != guarded_bytes
        or guarded._manifest is not manifest
    ):
        _fail("local guarded-table source changed during derivation")
    return (
        resolved,
        exact_calibrated,
        exact_rules,
        authority_source_sha256,
        manifest_bytes,
        guarded_bytes,
    )


_TRUE_FLAGS = (
    "held_semantics_bound",
    "local_unsigned_guard_bound",
    "signed_dword_tables_bound",
    "held_table_read_only_bound",
    "relocation_overlap_absent",
    "g6i5_cross_calibration_bound",
    "independent_rule_subset_bound",
)
_FALSE_FLAGS = (
    "all_indirect_families_complete",
    "complete_decoder_graph",
    "execution_history_bound",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LocalGuardedJumpTableBinding:
    startup_sha256: str
    g6i5_binding_sha256: str
    authority_source_sha256: str
    resolved: tuple[ResolvedLocallyGuardedJumpTable, ...]
    calibrated: tuple[ResolvedLocallyGuardedJumpTable, ...]
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    resolved_count: int
    calibration_count: int
    new_rule_count: int
    schema_version: int
    backend: str
    held_semantics_bound: bool
    local_unsigned_guard_bound: bool
    signed_dword_tables_bound: bool
    held_table_read_only_bound: bool
    relocation_overlap_absent: bool
    g6i5_cross_calibration_bound: bool
    independent_rule_subset_bound: bool
    all_indirect_families_complete: bool
    complete_decoder_graph: bool
    execution_history_bound: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _manifest: StartupRelocationManifest = field(repr=False, compare=False)
    _guarded: GuardedJumpTableBinding = field(repr=False, compare=False)
    _manifest_bytes: bytes = field(repr=False, compare=False)
    _guarded_bytes: bytes = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        manifest: StartupRelocationManifest,
        guarded: GuardedJumpTableBinding,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LocalGuardedJumpTableBinding is builder-minted")
        resolved, calibrated, rules, source_sha, manifest_bytes, guarded_bytes = components
        values: dict[str, object] = {
            "startup_sha256": manifest.digest(),
            "g6i5_binding_sha256": _sha(guarded_bytes),
            "authority_source_sha256": source_sha,
            "resolved": resolved,
            "calibrated": calibrated,
            "indirect_site_rules": rules,
            "resolved_count": len(resolved),
            "calibration_count": len(calibrated),
            "new_rule_count": len(rules),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_manifest": manifest,
            "_guarded": guarded,
            "_manifest_bytes": manifest_bytes,
            "_guarded_bytes": guarded_bytes,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._manifest,
            self._guarded,
            self.resolved,
            self.calibrated,
            self.indirect_site_rules,
            self._manifest_bytes,
            self._guarded_bytes,
            self._state,
        )

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_bytes({
            "authority_source_sha256": self.authority_source_sha256,
            "backend": self.backend,
            "calibrated": [row.canonical_payload() for row in self.calibrated],
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "g6i5_binding_sha256": self.g6i5_binding_sha256,
            "indirect_site_rules": [
                rule.canonical_payload() for rule in self.indirect_site_rules
            ],
            "resolved": [row.canonical_payload() for row in self.resolved],
            "schema_version": self.schema_version,
            "startup_sha256": self.startup_sha256,
        }, deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        components = _components_from_resolved(
            self._manifest, self._guarded, self.resolved, deadline
        )
        resolved, calibrated, rules, source_sha, manifest_bytes, guarded_bytes = components
        state = self._state_bytes(deadline)
        if (
            type(self) is not LocalGuardedJumpTableBinding
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or resolved != self.resolved
            or calibrated != self.calibrated
            or rules != self.indirect_site_rules
            or source_sha != self.authority_source_sha256
            or manifest_bytes != self._manifest_bytes
            or guarded_bytes != self._guarded_bytes
            or self.startup_sha256 != self._manifest.digest()
            or self.g6i5_binding_sha256 != _sha(guarded_bytes)
            or self.resolved_count != EXPECTED_RESOLVED_COUNT
            or self.calibration_count != EXPECTED_CALIBRATION_COUNT
            or self.new_rule_count != EXPECTED_NEW_RULE_COUNT
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
        ):
            _fail("local guarded-table binding is stale or forged")
        return self._state

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LocalGuardedJumpTableBinding cannot be serialized")


def bind_local_guarded_jump_tables(
    manifest: StartupRelocationManifest,
    guarded: GuardedJumpTableBinding,
    *,
    deadline_monotonic: float | None = None,
) -> LocalGuardedJumpTableBinding:
    """Bind all exact local guarded tables beyond the G6I5 subset."""

    deadline = _deadline(deadline_monotonic)
    components = _components(manifest, guarded, deadline)
    return LocalGuardedJumpTableBinding(_TOKEN, manifest, guarded, components)


__all__ = [
    "BACKEND",
    "EXPECTED_CALIBRATION_COUNT",
    "EXPECTED_NEW_RULE_COUNT",
    "EXPECTED_RESOLVED_COUNT",
    "LocalGuardedJumpTableBinding",
    "LocalGuardedJumpTableError",
    "SCHEMA_VERSION",
    "bind_local_guarded_jump_tables",
]

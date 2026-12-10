"""Pure same-run binding for confined relocation state and typed I4A state.

The contract joins already-minted, non-authoritative evidence.  It performs no
process reads or resumes and deliberately grants no history, confinement,
verifier, rollout, or test-evolution authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import threading
import time
import weakref
from typing import NoReturn

from .forward_edge_collector_session import (
    CollectorSessionSnapshot,
    TYPED_SCHEMA_VERSION as COLLECTOR_TYPED_SCHEMA_VERSION,
)
from .forward_edge_confined_root_authority import ConfinedRootAuthority
from .forward_edge_live_decoder import (
    CompleteDecoderGraph,
    CompleteGraphInputInventory,
    LiveDecoderSeal,
    RUNTIME_GRAPH_DYNAMIC_SCHEMA_VERSION,
)
from .forward_edge_i4d1f_forbidden_authority import (
    I4D1FForbiddenAuthoritySources,
)
from .forward_edge_runtime_block_index import (
    DYNAMIC_SCHEMA_VERSION as INDEX_DYNAMIC_SCHEMA_VERSION,
    RuntimeDecoderBlockIndex,
)
from .forward_edge_runtime_relocations import RuntimeRelocationState


SCHEMA_VERSION = 2
BACKEND = "confined-same-run-typed-graph-handoff-x86_64-v2"
INPUT_SCHEMA_VERSION = 2
INPUT_BACKEND = "confined-typed-graph-handoff-inputs-x86_64-v2"
_INPUT_DOMAIN = b"c-models-confined-typed-graph-handoff-inputs-v2\0"
_HANDOFF_DOMAIN = b"c-models-confined-same-run-typed-graph-handoff-v2\0"
_MAX_CANONICAL_BYTES = 64 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], str, object, tuple[object, ...]],
] = {}


class ConfinedGraphHandoffError(RuntimeError):
    """The exact same-run typed graph lineage cannot be joined."""


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0] is observed:
            del _MINTS[key]


def _retain_mint(
    instance: object,
    digest: str,
    retained_sources: tuple[object, ...] = (),
) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key, reference
        ),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            raise ConfinedGraphHandoffError("same-run handoff mint identity collided")
        _MINTS[key] = (observed, digest, witness, retained_sources)
    return witness


def _mint_is_current(
    instance: object,
    digest: object,
    witness: object,
    retained_sources: tuple[object, ...] = (),
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and type(digest) is str
            and retained[1] == digest
            and retained[2] is witness
            and len(retained[3]) == len(retained_sources)
            and all(
                expected is observed
                for expected, observed in zip(retained[3], retained_sources)
            )
        )


def _deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("same-run graph handoff deadline must be finite")
    return float(value)


def _check_deadline(value: float | None, stage: str) -> None:
    deadline = _deadline(value)
    if deadline is not None and time.monotonic() >= deadline:
        raise ConfinedGraphHandoffError(
            f"same-run graph handoff deadline expired {stage}"
        )


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ConfinedGraphHandoffError(
            f"same-run graph handoff {label} is not lowercase SHA-256"
        )
    return value


def _canonical_bytes(payload: object) -> bytes:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    if len(encoded) > _MAX_CANONICAL_BYTES:
        raise ConfinedGraphHandoffError(
            "same-run graph handoff metadata exceeds hard byte capacity"
        )
    return encoded


def _input_values(
    forbidden_sources: I4D1FForbiddenAuthoritySources,
    root_authority: ConfinedRootAuthority,
    graph_inventory: CompleteGraphInputInventory,
    deadline_monotonic: float | None,
) -> tuple[dict[str, object], CompleteDecoderGraph]:
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before handoff-input validation")
    if type(forbidden_sources) is not I4D1FForbiddenAuthoritySources:
        raise TypeError("handoff inputs require exact forbidden sources")
    if type(root_authority) is not ConfinedRootAuthority:
        raise TypeError("handoff inputs require exact confined root authority")
    if type(graph_inventory) is not CompleteGraphInputInventory:
        raise TypeError("handoff inputs require exact graph inventory")
    try:
        forbidden_sources.canonical_payload()
        root_authority.canonical_payload()
        complete_graph = graph_inventory.require_complete_graph(deadline)
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise ConfinedGraphHandoffError(
            "confined graph handoff inputs failed source validation"
        ) from exc
    if type(complete_graph) is not CompleteDecoderGraph:
        raise ConfinedGraphHandoffError(
            "confined graph handoff inputs require an exact complete graph"
        )
    if (
        graph_inventory.forbidden_authority_source_sha256s
        != forbidden_sources.forbidden_authority_source_sha256s
    ):
        raise ConfinedGraphHandoffError(
            "confined graph handoff inputs forbidden source set differs"
        )
    if (
        complete_graph.object_manifest_sha256
        != root_authority.object_closure_sha256
        or complete_graph.root_authority_source_sha256
        != root_authority.root_authority_source_sha256
        or complete_graph.root_authority_sha256
        != root_authority.root_authority_sha256
        or complete_graph.root_entries != root_authority.root_entries
    ):
        raise ConfinedGraphHandoffError(
            "confined graph handoff inputs root authority differs"
        )
    graph_sha256 = _digest(
        getattr(complete_graph, "graph_sha256", None),
        "input complete graph digest",
    )
    payload = {
        "backend": INPUT_BACKEND,
        "complete_decoder_graph_bound": True,
        "complete_graph_sha256": graph_sha256,
        "confined_root_artifact_raw_sha256": _digest(
            root_authority.artifact_raw_sha256,
            "confined root artifact raw digest",
        ),
        "confined_root_artifact_sha256": _digest(
            root_authority.artifact_sha256,
            "confined root artifact semantic digest",
        ),
        "confined_root_object_closure_sha256": _digest(
            root_authority.object_closure_sha256,
            "confined root object closure digest",
        ),
        "confinement_complete": False,
        "coverage_derivation_absence_proven": False,
        "execution_history_bound": False,
        "gap_free_history": False,
        "graph_inventory_sha256": _digest(
            graph_inventory.inventory_sha256, "input graph inventory digest"
        ),
        "i4d1f_forbidden_artifact_sha256": _digest(
            forbidden_sources.artifact_sha256, "input I4D1F artifact digest"
        ),
        "i4d1f_forbidden_source_set_bound": True,
        "i4d1f_source_report_raw_sha256": _digest(
            forbidden_sources.source_report_raw_sha256,
            "input I4D1F source report digest",
        ),
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "process_observation_bound": False,
        "rollout_authority": False,
        "root_authority_sha256": _digest(
            root_authority.root_authority_sha256,
            "confined root authority pin digest",
        ),
        "root_authority_source_sha256": _digest(
            root_authority.root_authority_source_sha256,
            "confined root authority source digest",
        ),
        "root_entries": tuple(
            (entry.object_index, entry.virtual_address)
            for entry in root_authority.root_entries
        ),
        "schema_version": INPUT_SCHEMA_VERSION,
        "test_evolution_authority": False,
        "verifier_authority": False,
    }
    _check_deadline(deadline, "after handoff-input validation")
    return payload, complete_graph


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class ConfinedGraphHandoffInputs:
    """Pure exact capability for a later stopped same-run graph join."""

    inputs_sha256: str
    i4d1f_forbidden_artifact_sha256: str
    i4d1f_source_report_raw_sha256: str
    graph_inventory_sha256: str
    complete_graph_sha256: str
    confined_root_artifact_raw_sha256: str
    confined_root_artifact_sha256: str
    confined_root_object_closure_sha256: str
    root_authority_source_sha256: str
    root_authority_sha256: str
    root_entries: tuple[tuple[int, int], ...]
    schema_version: int
    backend: str
    i4d1f_forbidden_source_set_bound: bool
    complete_decoder_graph_bound: bool
    process_observation_bound: bool
    execution_history_bound: bool
    gap_free_history: bool
    live_collector_provenance_bound: bool
    confinement_complete: bool
    coverage_derivation_absence_proven: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _forbidden_sources: I4D1FForbiddenAuthoritySources = field(
        repr=False, compare=False
    )
    _root_authority: ConfinedRootAuthority = field(repr=False, compare=False)
    _graph_inventory: CompleteGraphInputInventory = field(
        repr=False, compare=False
    )
    _complete_graph: CompleteDecoderGraph = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        payload: dict[str, object],
        inputs_sha256: str,
        forbidden_sources: I4D1FForbiddenAuthoritySources,
        root_authority: ConfinedRootAuthority,
        graph_inventory: CompleteGraphInputInventory,
        complete_graph: CompleteDecoderGraph,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ConfinedGraphHandoffInputs is builder-minted")
        object.__setattr__(self, "inputs_sha256", inputs_sha256)
        for name, value in payload.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_forbidden_sources", forbidden_sources)
        object.__setattr__(self, "_root_authority", root_authority)
        object.__setattr__(self, "_graph_inventory", graph_inventory)
        object.__setattr__(self, "_complete_graph", complete_graph)
        object.__setattr__(
            self,
            "_mint_witness",
            _retain_mint(
                self,
                inputs_sha256,
                (
                    forbidden_sources,
                    root_authority,
                    graph_inventory,
                    complete_graph,
                ),
            ),
        )

    def canonical_payload(
        self, deadline_monotonic: float | None = None
    ) -> dict[str, object]:
        deadline = _deadline(deadline_monotonic)
        _check_deadline(deadline, "before handoff-input capability validation")
        if (
            not _mint_is_current(
                self,
                self.inputs_sha256,
                self._mint_witness,
                (
                    self._forbidden_sources,
                    self._root_authority,
                    self._graph_inventory,
                    self._complete_graph,
                ),
            )
            or type(self._forbidden_sources)
            is not I4D1FForbiddenAuthoritySources
            or type(self._root_authority) is not ConfinedRootAuthority
            or type(self._graph_inventory) is not CompleteGraphInputInventory
            or type(self._complete_graph) is not CompleteDecoderGraph
            or type(self.schema_version) is not int
            or self.schema_version != INPUT_SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != INPUT_BACKEND
        ):
            raise ConfinedGraphHandoffError(
                "confined graph handoff input provenance is stale"
            )
        expected, complete_graph = _input_values(
            self._forbidden_sources,
            self._root_authority,
            self._graph_inventory,
            deadline,
        )
        encoded = _canonical_bytes(expected)
        observed = {name: getattr(self, name) for name in expected}
        if (
            complete_graph is not self._complete_graph
            or observed != expected
            or type(self.inputs_sha256) is not str
            or _SHA256_RE.fullmatch(self.inputs_sha256) is None
            or hashlib.sha256(
                _INPUT_DOMAIN + encoded
            ).hexdigest()
            != self.inputs_sha256
        ):
            raise ConfinedGraphHandoffError(
                "confined graph handoff input binding is stale"
            )
        _check_deadline(deadline, "after handoff-input capability validation")
        return dict(expected)

    def canonical_bytes(
        self, deadline_monotonic: float | None = None
    ) -> bytes:
        return _canonical_bytes(self.canonical_payload(deadline_monotonic))

    def digest(self, deadline_monotonic: float | None = None) -> str:
        self.canonical_payload(deadline_monotonic)
        return self.inputs_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "ConfinedGraphHandoffInputs cannot be serialized as authority"
        )


def bind_confined_graph_handoff_inputs(
    forbidden_sources: I4D1FForbiddenAuthoritySources,
    root_authority: ConfinedRootAuthority,
    graph_inventory: CompleteGraphInputInventory,
    deadline_monotonic: float | None = None,
) -> ConfinedGraphHandoffInputs:
    """Bind the one exact forbidden-source and ready-graph capability."""
    deadline = _deadline(deadline_monotonic)
    payload, complete_graph = _input_values(
        forbidden_sources, root_authority, graph_inventory, deadline
    )
    encoded = _canonical_bytes(payload)
    inputs_sha256 = hashlib.sha256(
        _INPUT_DOMAIN + encoded
    ).hexdigest()
    result = ConfinedGraphHandoffInputs(
        _TOKEN,
        payload=payload,
        inputs_sha256=inputs_sha256,
        forbidden_sources=forbidden_sources,
        root_authority=root_authority,
        graph_inventory=graph_inventory,
        complete_graph=complete_graph,
    )
    result.canonical_bytes(deadline)
    return result


def _source_values(
    handoff_inputs: ConfinedGraphHandoffInputs,
    relocation_state: RuntimeRelocationState,
    decoder_seal: LiveDecoderSeal,
    runtime_index: RuntimeDecoderBlockIndex,
    collector_snapshot: CollectorSessionSnapshot,
    deadline_monotonic: float | None,
) -> dict[str, object]:
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before source validation")
    if type(handoff_inputs) is not ConfinedGraphHandoffInputs:
        raise TypeError("same-run handoff requires exact handoff inputs")
    if type(relocation_state) is not RuntimeRelocationState:
        raise TypeError("same-run handoff requires exact relocation state")
    if type(decoder_seal) is not LiveDecoderSeal:
        raise TypeError("same-run handoff requires exact decoder seal")
    if type(runtime_index) is not RuntimeDecoderBlockIndex:
        raise TypeError("same-run handoff requires exact runtime block index")
    if type(collector_snapshot) is not CollectorSessionSnapshot:
        raise TypeError("same-run handoff requires exact collector snapshot")

    try:
        handoff_inputs.canonical_payload(deadline)
        relocation_state.canonical_bytes()
        decoder_seal.canonical_bytes(deadline)
        runtime_index.canonical_bytes(deadline)
        collector_snapshot.canonical_bytes(deadline)
    except ConfinedGraphHandoffError:
        raise
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise ConfinedGraphHandoffError(
            "same-run graph handoff source validation failed"
        ) from exc
    _check_deadline(deadline, "after source validation")

    forbidden_sources = handoff_inputs._forbidden_sources
    graph_inventory = handoff_inputs._graph_inventory
    inventory_graph = handoff_inputs._complete_graph
    policy = decoder_seal._policy
    runtime_object_seal = decoder_seal._runtime_object_seal
    relocation_inputs = relocation_state._inputs
    if (
        inventory_graph is not policy._complete_graph
        or graph_inventory.forbidden_authority_source_sha256s
        != forbidden_sources.forbidden_authority_source_sha256s
        or getattr(relocation_inputs, "runtime_seal", None) is not runtime_object_seal
        or runtime_index._source_seal is not decoder_seal
        or collector_snapshot._runtime_index is not runtime_index
    ):
        raise ConfinedGraphHandoffError(
            "same-run graph handoff source object lineage differs"
        )

    forbidden = set(forbidden_sources.forbidden_authority_source_sha256s)
    graph_authority_digests = {
        inventory_graph.root_authority_source_sha256,
        inventory_graph.root_authority_sha256,
        *(
            digest
            for rule in inventory_graph._indirect_site_rules
            for digest in (
                rule.authority_source_sha256,
                rule.authority_pin_sha256,
            )
        ),
    }
    if forbidden & graph_authority_digests:
        raise ConfinedGraphHandoffError(
            "same-run graph handoff reuses forbidden I4D1F authority"
        )

    if (
        relocation_state.non_authoritative is not True
        or decoder_seal.non_authoritative is not True
        or runtime_index.non_authoritative is not True
        or collector_snapshot.non_authoritative is not True
        or decoder_seal.runtime_complete_graph_schema_version
        != RUNTIME_GRAPH_DYNAMIC_SCHEMA_VERSION
        or runtime_index.schema_version != INDEX_DYNAMIC_SCHEMA_VERSION
        or collector_snapshot.schema_version != COLLECTOR_TYPED_SCHEMA_VERSION
    ):
        raise ConfinedGraphHandoffError(
            "same-run graph handoff requires complete typed non-authority"
        )

    false_flags = (
        relocation_state.complete_decoder_graph,
        relocation_state.runtime_history_bound,
        relocation_state.live_collector_provenance_bound,
        relocation_state.confinement_complete,
        relocation_state.verifier_authority,
        relocation_state.rollout_authority,
        decoder_seal.live_collector_provenance_bound,
        decoder_seal.gap_free_history,
        decoder_seal.confinement_complete,
        decoder_seal.verifier_authority,
        decoder_seal.rollout_authority,
        runtime_index.live_collector_provenance_bound,
        runtime_index.gap_free_history,
        runtime_index.confinement_complete,
        runtime_index.verifier_authority,
        runtime_index.rollout_authority,
        collector_snapshot.live_collector_provenance_bound,
        collector_snapshot.gap_free_history,
        collector_snapshot.confinement_complete,
        collector_snapshot.verifier_authority,
        collector_snapshot.rollout_authority,
    )
    if any(value is not False for value in false_flags) or any(
        value is not True
        for value in (
            relocation_state.runtime_state_bound,
            relocation_state.global_relocations_complete,
            relocation_state.ifunc_results_bound,
            relocation_state.got_runtime_state_bound,
            relocation_state.reserved_pltgot_words_bound,
            relocation_state.runtime_control_targets_bound,
            relocation_state.root_observations_equal,
            decoder_seal.complete_decoder_graph,
            decoder_seal.runtime_complete_graph_bound,
            runtime_index.complete_runtime_graph_bound,
            runtime_index.typed_stack_effects_bound,
            runtime_index.ordered_stack_effect_program_bound,
            collector_snapshot.complete_runtime_graph_bound,
            collector_snapshot.runtime_block_index_bound,
            collector_snapshot.ordered_root_transform_bound,
            collector_snapshot.primitive_hot_state_bound,
        )
    ):
        raise ConfinedGraphHandoffError(
            "same-run graph handoff source authority flags differ"
        )

    common_runtime_object_sha256 = _digest(
        decoder_seal.runtime_object_seal_sha256, "runtime object seal digest"
    )
    common_snapshot = (
        decoder_seal.snapshot_pid,
        decoder_seal.snapshot_start_time_ticks,
        decoder_seal.snapshot_sha256,
    )
    if (
        relocation_state.object_closure_sha256
        != policy.object_manifest_sha256
        or relocation_state.runtime_object_seal_sha256
        != common_runtime_object_sha256
        or runtime_index.decoder_seal_sha256 != decoder_seal.seal_sha256
        or collector_snapshot.decoder_seal_sha256 != decoder_seal.seal_sha256
        or collector_snapshot.runtime_index_sha256 != runtime_index.index_sha256
        or collector_snapshot.runtime_object_seal_sha256
        != common_runtime_object_sha256
        or relocation_state.load_biases != decoder_seal.load_biases
        or common_snapshot
        != (
            relocation_state.snapshot_pid,
            relocation_state.snapshot_start_time_ticks,
            relocation_state.snapshot_sha256,
        )
        or common_snapshot
        != (
            collector_snapshot.snapshot_pid,
            collector_snapshot.snapshot_start_time_ticks,
            collector_snapshot.runtime_snapshot_sha256,
        )
        or decoder_seal.complete_graph_sha256 != policy.complete_graph_sha256
        or runtime_index.runtime_graph_sha256 != decoder_seal.runtime_graph_sha256
        or (
            collector_snapshot.runtime_graph_sha256
            != decoder_seal.runtime_graph_sha256
        )
    ):
        raise ConfinedGraphHandoffError(
            "same-run graph handoff closure, graph, or snapshot identity differs"
        )

    return {
        "backend": BACKEND,
        "collector_snapshot_sha256": _digest(
            collector_snapshot.snapshot_sha256, "collector snapshot digest"
        ),
        "complete_decoder_graph_bound": True,
        "complete_graph_sha256": _digest(
            decoder_seal.complete_graph_sha256, "complete graph digest"
        ),
        "complete_typed_runtime_index_bound": True,
        "confinement_complete": False,
        "coverage_derivation_absence_proven": False,
        "control_target_policy_sha256": _digest(
            relocation_state.control_target_policy_sha256,
            "control-target policy digest",
        ),
        "decoder_policy_sha256": _digest(
            decoder_seal.policy_sha256, "decoder policy digest"
        ),
        "decoder_seal_sha256": _digest(
            decoder_seal.seal_sha256, "decoder seal digest"
        ),
        "gap_free_history": False,
        "graph_inventory_sha256": _digest(
            graph_inventory.inventory_sha256, "graph inventory digest"
        ),
        "handoff_inputs_sha256": _digest(
            handoff_inputs.inputs_sha256, "handoff inputs digest"
        ),
        "i4d1f_forbidden_artifact_sha256": _digest(
            forbidden_sources.artifact_sha256, "I4D1F artifact digest"
        ),
        "i4d1f_forbidden_source_set_bound": True,
        "i4d1f_source_report_raw_sha256": _digest(
            forbidden_sources.source_report_raw_sha256,
            "I4D1F source report digest",
        ),
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "object_closure_sha256": _digest(
            relocation_state.object_closure_sha256, "object closure digest"
        ),
        "ordered_startup_policy_sha256": _digest(
            collector_snapshot.ordered_startup_policy_sha256,
            "ordered-startup policy digest",
        ),
        "relocation_pltgot_state_bound": True,
        "relocation_state_sha256": _digest(
            relocation_state.seal_sha256, "relocation state digest"
        ),
        "reserved_pltgot_policy_sha256": _digest(
            relocation_state.reserved_pltgot_policy_sha256,
            "reserved-PLTGOT policy digest",
        ),
        "rollout_authority": False,
        "runtime_graph_sha256": _digest(
            decoder_seal.runtime_graph_sha256, "runtime graph digest"
        ),
        "runtime_index_sha256": _digest(
            runtime_index.index_sha256, "runtime index digest"
        ),
        "runtime_object_seal_sha256": common_runtime_object_sha256,
        "same_run_snapshot_bound": True,
        "schema_version": SCHEMA_VERSION,
        "snapshot_pid": common_snapshot[0],
        "snapshot_sha256": _digest(common_snapshot[2], "runtime snapshot digest"),
        "snapshot_start_time_ticks": common_snapshot[1],
        "test_evolution_authority": False,
        "typed_collector_snapshot_bound": True,
        "verifier_authority": False,
    }


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class ConfinedGraphHandoff:
    """Externally minted immutable join of one stopped typed graph lineage."""

    handoff_sha256: str
    relocation_state_sha256: str
    runtime_object_seal_sha256: str
    object_closure_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    snapshot_sha256: str
    decoder_policy_sha256: str
    complete_graph_sha256: str
    decoder_seal_sha256: str
    runtime_graph_sha256: str
    runtime_index_sha256: str
    collector_snapshot_sha256: str
    handoff_inputs_sha256: str
    graph_inventory_sha256: str
    i4d1f_forbidden_artifact_sha256: str
    i4d1f_source_report_raw_sha256: str
    ordered_startup_policy_sha256: str
    control_target_policy_sha256: str
    reserved_pltgot_policy_sha256: str
    schema_version: int
    backend: str
    relocation_pltgot_state_bound: bool
    same_run_snapshot_bound: bool
    complete_decoder_graph_bound: bool
    complete_typed_runtime_index_bound: bool
    typed_collector_snapshot_bound: bool
    i4d1f_forbidden_source_set_bound: bool
    coverage_derivation_absence_proven: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _sources: tuple[object, object, object, object, object] = field(
        repr=False, compare=False
    )
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        payload: dict[str, object],
        handoff_sha256: str,
        sources: tuple[object, object, object, object, object],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ConfinedGraphHandoff is builder-minted")
        object.__setattr__(self, "handoff_sha256", handoff_sha256)
        for name, value in payload.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_sources", sources)
        object.__setattr__(
            self,
            "_mint_witness",
            _retain_mint(self, handoff_sha256, sources),
        )

    def canonical_payload(
        self, deadline_monotonic: float | None = None
    ) -> dict[str, object]:
        deadline = _deadline(deadline_monotonic)
        _check_deadline(deadline, "before handoff validation")
        if (
            type(self._sources) is not tuple
            or len(self._sources) != 5
            or not _mint_is_current(
                self,
                self.handoff_sha256,
                self._mint_witness,
                self._sources,
            )
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
        ):
            raise ConfinedGraphHandoffError(
                "same-run graph handoff provenance is stale"
            )
        expected = _source_values(
            self._sources[0],  # type: ignore[arg-type]
            self._sources[1],  # type: ignore[arg-type]
            self._sources[2],  # type: ignore[arg-type]
            self._sources[3],  # type: ignore[arg-type]
            self._sources[4],  # type: ignore[arg-type]
            deadline,
        )
        observed = {
            name: getattr(self, name)
            for name in expected
        }
        encoded = _canonical_bytes(expected)
        if (
            observed != expected
            or type(self.handoff_sha256) is not str
            or _SHA256_RE.fullmatch(self.handoff_sha256) is None
            or hashlib.sha256(
                _HANDOFF_DOMAIN + encoded
            ).hexdigest()
            != self.handoff_sha256
        ):
            raise ConfinedGraphHandoffError(
                "same-run graph handoff binding is stale"
            )
        _check_deadline(deadline, "after handoff validation")
        return dict(expected)

    def canonical_bytes(
        self, deadline_monotonic: float | None = None
    ) -> bytes:
        return _canonical_bytes(self.canonical_payload(deadline_monotonic))

    def digest(self, deadline_monotonic: float | None = None) -> str:
        self.canonical_payload(deadline_monotonic)
        return self.handoff_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("ConfinedGraphHandoff cannot be serialized as authority")


def bind_confined_same_run_graph_handoff(
    handoff_inputs: ConfinedGraphHandoffInputs,
    relocation_state: RuntimeRelocationState,
    decoder_seal: LiveDecoderSeal,
    runtime_index: RuntimeDecoderBlockIndex,
    collector_snapshot: CollectorSessionSnapshot,
    deadline_monotonic: float | None = None,
) -> ConfinedGraphHandoff:
    """Join one exact stopped relocation, graph, index, and I4A lineage."""
    deadline = _deadline(deadline_monotonic)
    payload = _source_values(
        handoff_inputs,
        relocation_state,
        decoder_seal,
        runtime_index,
        collector_snapshot,
        deadline,
    )
    encoded = _canonical_bytes(payload)
    handoff_sha256 = hashlib.sha256(
        _HANDOFF_DOMAIN + encoded
    ).hexdigest()
    result = ConfinedGraphHandoff(
        _TOKEN,
        payload=payload,
        handoff_sha256=handoff_sha256,
        sources=(
            handoff_inputs,
            relocation_state,
            decoder_seal,
            runtime_index,
            collector_snapshot,
        ),
    )
    result.canonical_bytes(deadline)
    return result

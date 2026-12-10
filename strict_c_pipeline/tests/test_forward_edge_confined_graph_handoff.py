"""Hostile tests for the pure confined same-run graph handoff."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification.forward_edge_collector_session import (
    TYPED_SCHEMA_VERSION,
    mint_collector_session_snapshot,
)
from src.verification.forward_edge_confined_graph_handoff import (
    BACKEND,
    INPUT_BACKEND,
    INPUT_SCHEMA_VERSION,
    SCHEMA_VERSION,
    ConfinedGraphHandoff,
    ConfinedGraphHandoffError,
    ConfinedGraphHandoffInputs,
    bind_confined_graph_handoff_inputs,
    bind_confined_same_run_graph_handoff,
)
from src.verification.forward_edge_i4d1f_forbidden_authority import (
    load_phase1d5_i4d1f_forbidden_authority_sources,
)
from src.verification.forward_edge_confined_root_authority import (
    ConfinedRootAuthority,
    load_phase1d5_confined_root_authority,
)
from src.verification.forward_edge_live_decoder import (
    bind_live_decoder_runtime,
    build_candidate_decoder_graph,
    build_live_decoder_policy,
    derive_complete_graph_root_authority_pin,
    inventory_complete_decoder_graph_inputs,
)
from src.verification.forward_edge_runtime_block_index import (
    build_runtime_decoder_block_index,
)
from src.verification.forward_edge_runtime_relocations import (
    RuntimeRelocationState,
)
from tests.test_forward_edge_collector_session import (
    CANDIDATE,
    LIBC_CALL,
    LIBC_START,
    LIBC_SYSCALL,
    MAIN,
    ORDERED,
    ROOT_CALL,
    candidate_manifest,
    closure_manifest,
    decoded_objects,
    digest as collector_digest,
    rules,
    runtime_object_seal,
)
from tests.test_forward_edge_runtime_relocations import (
    _bind as bind_real_relocations,
)


_REAL_RELOCATION_CANONICAL_BYTES = RuntimeRelocationState.canonical_bytes
_REAL_ROOT_CANONICAL_PAYLOAD = ConfinedRootAuthority.canonical_payload


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


@pytest.fixture(autouse=True)
def _portable_relocation_state_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep this pure test independent of the separate ELF relocation fixture.

    The handoff still receives the exact class and invokes its canonical
    validator. Runtime-relocation tests cover the real validator itself.
    """

    def canonical_bytes(self: RuntimeRelocationState) -> bytes:
        if self._provenance != "test-runtime-relocation-mint":
            raise RuntimeError("test relocation state provenance is stale")
        return b'{"test_runtime_relocation_state":true}'

    monkeypatch.setattr(RuntimeRelocationState, "canonical_bytes", canonical_bytes)

    def root_canonical_payload(self: ConfinedRootAuthority) -> dict[str, object]:
        if self._provenance != "test-confined-root-authority":
            return _REAL_ROOT_CANONICAL_PAYLOAD(self)
        if (
            type(self.root_entries) is not tuple
            or self.root_authority_source_sha256 != self.artifact_sha256
            or self.root_authority_sha256
            != derive_complete_graph_root_authority_pin(
                authority_source_sha256=self.root_authority_source_sha256,
                root_entries=self.root_entries,
            )
            or self.exact_confined_startup_roots_bound is not True
            or self.non_authoritative is not True
            or self.live_collector_provenance_bound is not False
            or self.gap_free_history is not False
            or self.confinement_complete is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
        ):
            raise RuntimeError("test confined root authority is stale")
        return {"test_confined_root_authority": True}

    monkeypatch.setattr(
        ConfinedRootAuthority, "canonical_payload", root_canonical_payload
    )


def _relocation_state(index, *, label: str = "same-run") -> RuntimeRelocationState:
    seal = index._source_seal
    runtime_seal = seal._runtime_object_seal
    result = object.__new__(RuntimeRelocationState)
    values = {
        "disposition_sha256": _digest(f"{label}-disposition"),
        "object_closure_sha256": seal._policy.object_manifest_sha256,
        "runtime_object_seal_sha256": seal.runtime_object_seal_sha256,
        "snapshot_pid": seal.snapshot_pid,
        "snapshot_start_time_ticks": seal.snapshot_start_time_ticks,
        "snapshot_sha256": seal.snapshot_sha256,
        "load_biases": seal.load_biases,
        "relocations": (),
        "reserved_pltgot_words": (),
        "relocation_count": 1,
        "reserved_pltgot_word_count": 1,
        "control_target_count": 1,
        "zero_control_value_count": 0,
        "control_target_policy_sha256": _digest(f"{label}-targets"),
        "reserved_pltgot_policy_sha256": _digest(f"{label}-pltgot"),
        "before_observation_sha256": _digest(f"{label}-before"),
        "root_observation_sha256": _digest(f"{label}-before"),
        "read_call_count": 2,
        "observed_byte_count": 16,
        "schema_version": 1,
        "backend": "test-root-stopped-runtime-relocations",
        "root_observations_equal": True,
        "runtime_state_bound": True,
        "global_relocations_complete": True,
        "ifunc_results_bound": True,
        "got_runtime_state_bound": True,
        "reserved_pltgot_words_bound": True,
        "runtime_control_targets_bound": True,
        "complete_decoder_graph": False,
        "runtime_history_bound": False,
        "live_collector_provenance_bound": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "non_authoritative": True,
        "seal_sha256": _digest(f"{label}-state"),
        "_inputs": SimpleNamespace(runtime_seal=runtime_seal),
        "_before_values": (),
        "_root_values": (),
        "_provenance": "test-runtime-relocation-mint",
    }
    for name, value in values.items():
        object.__setattr__(result, name, value)
    return result


def _variant_decode(variant: str | None):
    if variant is None:
        return decoded_objects()
    if variant == "leave":
        return decoded_objects(libc_start_raw=b"\xc9", libc_start_mnemonic="leave")
    if variant == "align":
        return decoded_objects(
            libc_start_raw=bytes.fromhex("4883e4f0"),
            libc_start_mnemonic="and",
            libc_start_operands="rsp,0xfffffffffffffff0",
        )
    raise ValueError("unsupported handoff test variant")


def _raw_lineage(
    *,
    variant: str | None = "leave",
    label: str = "same-run",
    inventory_forbidden: tuple[str, ...] | None = None,
    root_source: str | None = None,
):
    forbidden = load_phase1d5_i4d1f_forbidden_authority_sources()
    manifest = closure_manifest()
    decoded = _variant_decode(variant)
    candidate = build_candidate_decoder_graph(candidate_manifest(), decoded[0])
    all_rules = rules()
    roots = tuple(sorted((ROOT_CALL, CANDIDATE, LIBC_CALL, LIBC_SYSCALL)))
    root_authority = load_phase1d5_confined_root_authority()
    exact_root_source = root_authority.artifact_sha256 if root_source is None else root_source
    object.__setattr__(root_authority, "root_entries", roots)
    object.__setattr__(
        root_authority,
        "root_authority_sha256",
        derive_complete_graph_root_authority_pin(
            authority_source_sha256=exact_root_source,
            root_entries=roots,
        ),
    )
    object.__setattr__(root_authority, "root_authority_source_sha256", exact_root_source)
    object.__setattr__(root_authority, "object_closure_sha256", manifest.digest())
    object.__setattr__(root_authority, "_provenance", "test-confined-root-authority")
    inventory = inventory_complete_decoder_graph_inputs(
        manifest,
        decoded,
        all_rules,
        roots,
        root_authority_source_sha256=exact_root_source,
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=exact_root_source,
            root_entries=roots,
        ),
        forbidden_authority_source_sha256s=(
            forbidden.forbidden_authority_source_sha256s
            if inventory_forbidden is None
            else inventory_forbidden
        ),
        candidate_graph=candidate,
    )
    complete = inventory.require_complete_graph()
    policy = build_live_decoder_policy(
        manifest,
        decoded,
        all_rules,
        object_policy_sha256=collector_digest("collector-object-policy"),
        expected_closure_sha256=manifest.digest(),
        root_startup_site=ROOT_CALL,
        libc_start_main_target=LIBC_START,
        libc_main_call_site=LIBC_CALL,
        main_target=MAIN,
        candidate_object_indexes=(0,),
        candidate_graph=candidate,
        complete_graph=complete,
    )
    seal = bind_live_decoder_runtime(policy, runtime_object_seal(manifest))
    index = build_runtime_decoder_block_index(seal)
    snapshot = mint_collector_session_snapshot(index, ORDERED)
    return (
        forbidden,
        inventory,
        _relocation_state(index, label=label),
        seal,
        index,
        snapshot,
        root_authority,
    )


def _lineage(*, variant: str | None = "leave", label: str = "same-run"):
    forbidden, inventory, state, seal, index, snapshot, root_authority = _raw_lineage(
        variant=variant, label=label
    )
    inputs = bind_confined_graph_handoff_inputs(
        forbidden, root_authority, inventory
    )
    return inputs, state, seal, index, snapshot


def _handoff(*, variant: str = "leave", label: str = "same-run"):
    sources = _lineage(variant=variant, label=label)
    return bind_confined_same_run_graph_handoff(*sources), sources


def test_input_capability_binds_exact_non_authoritative_sources() -> None:
    forbidden, inventory, *_rest, root_authority = _raw_lineage()
    inputs = bind_confined_graph_handoff_inputs(
        forbidden, root_authority, inventory
    )

    assert inputs.schema_version == INPUT_SCHEMA_VERSION
    assert inputs.backend == INPUT_BACKEND
    assert inputs._forbidden_sources is forbidden
    assert inputs._root_authority is root_authority
    assert inputs._graph_inventory is inventory
    assert inputs._complete_graph is inventory._complete_graph
    assert inputs.i4d1f_forbidden_artifact_sha256 == forbidden.artifact_sha256
    assert inputs.i4d1f_source_report_raw_sha256 == forbidden.source_report_raw_sha256
    assert inputs.graph_inventory_sha256 == inventory.inventory_sha256
    assert inputs.complete_graph_sha256 == inventory._complete_graph.graph_sha256
    assert inputs.confined_root_artifact_sha256 == root_authority.artifact_sha256
    assert (
        inputs.confined_root_artifact_raw_sha256
        == root_authority.artifact_raw_sha256
    )
    assert (
        inputs.confined_root_object_closure_sha256
        == root_authority.object_closure_sha256
        == inventory._complete_graph.object_manifest_sha256
    )
    assert inputs.root_authority_source_sha256 == root_authority.root_authority_source_sha256
    assert inputs.root_authority_sha256 == root_authority.root_authority_sha256
    assert inputs.root_entries == tuple(
        (entry.object_index, entry.virtual_address)
        for entry in root_authority.root_entries
    )
    assert inputs.i4d1f_forbidden_source_set_bound is True
    assert inputs.complete_decoder_graph_bound is True
    assert inputs.non_authoritative is True
    assert inputs.process_observation_bound is False
    assert inputs.execution_history_bound is False
    assert inputs.gap_free_history is False
    assert inputs.live_collector_provenance_bound is False
    assert inputs.confinement_complete is False
    assert inputs.coverage_derivation_absence_proven is False
    assert inputs.verifier_authority is False
    assert inputs.rollout_authority is False
    assert inputs.test_evolution_authority is False
    assert inputs.digest() == inputs.inputs_sha256


@pytest.mark.parametrize("position", range(3))
def test_input_capability_rejects_wrong_exact_type(position: int) -> None:
    forbidden, inventory, *_rest, root_authority = _raw_lineage()
    sources = [forbidden, root_authority, inventory]
    sources[position] = object()

    with pytest.raises(TypeError, match="require.*exact"):
        bind_confined_graph_handoff_inputs(*sources)


def test_input_capability_rejects_inventory_without_retained_graph() -> None:
    forbidden, inventory, *_rest, root_authority = _raw_lineage()
    object.__setattr__(inventory, "_complete_graph", None)

    with pytest.raises(ConfinedGraphHandoffError, match="source validation"):
        bind_confined_graph_handoff_inputs(forbidden, root_authority, inventory)


def test_input_capability_public_mutation_is_detected() -> None:
    inputs = _lineage()[0]
    object.__setattr__(inputs, "graph_inventory_sha256", _digest("morphed"))

    with pytest.raises(ConfinedGraphHandoffError, match="binding is stale"):
        inputs.canonical_bytes()


@pytest.mark.parametrize(
    "private_name,source_index",
    (
        ("_forbidden_sources", 0),
        ("_root_authority", 6),
        ("_graph_inventory", 1),
        ("_complete_graph", 1),
    ),
)
def test_input_capability_rejects_private_source_splice(
    private_name: str, source_index: int
) -> None:
    inputs = _lineage()[0]
    alternate = _raw_lineage(variant="align")
    replacement = alternate[source_index]
    if private_name == "_complete_graph":
        replacement = replacement._complete_graph
    object.__setattr__(inputs, private_name, replacement)

    with pytest.raises(ConfinedGraphHandoffError, match="provenance is stale"):
        inputs.canonical_bytes()


def test_input_capability_revalidates_morphed_source() -> None:
    inputs = _lineage()[0]
    object.__setattr__(
        inputs._graph_inventory, "inventory_sha256", _digest("morphed-inventory")
    )

    with pytest.raises(ConfinedGraphHandoffError, match="source validation"):
        inputs.canonical_bytes()


def test_input_capability_external_mint_constructor_and_pickle_are_closed() -> None:
    inputs = _lineage()[0]
    forged = object.__new__(ConfinedGraphHandoffInputs)
    for name in inputs.__slots__:
        if name != "__weakref__":
            object.__setattr__(forged, name, getattr(inputs, name))
    object.__setattr__(forged, "_mint_witness", object())
    with pytest.raises(ConfinedGraphHandoffError, match="provenance is stale"):
        forged.canonical_bytes()
    with pytest.raises(TypeError, match="builder-minted"):
        ConfinedGraphHandoffInputs(
            object(),
            payload={},
            inputs_sha256=_digest("forged"),
            forbidden_sources=inputs._forbidden_sources,
            root_authority=inputs._root_authority,
            graph_inventory=inputs._graph_inventory,
            complete_graph=inputs._complete_graph,
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(inputs)


def test_input_capability_deadline_fails_closed() -> None:
    forbidden, inventory, *_rest, root_authority = _raw_lineage()
    with pytest.raises(ConfinedGraphHandoffError, match="deadline expired"):
        bind_confined_graph_handoff_inputs(
            forbidden, root_authority, inventory, deadline_monotonic=0.0
        )
    inputs = bind_confined_graph_handoff_inputs(
        forbidden, root_authority, inventory
    )
    with pytest.raises(ConfinedGraphHandoffError, match="deadline expired"):
        inputs.canonical_bytes(0.0)


def test_input_capability_rejects_arbitrary_and_mismatched_root_authority() -> None:
    forbidden, inventory, *_rest, root_authority = _raw_lineage()
    forged = object.__new__(ConfinedRootAuthority)
    with pytest.raises(ConfinedGraphHandoffError, match="source validation"):
        bind_confined_graph_handoff_inputs(forbidden, forged, inventory)

    mismatched_entries = root_authority.root_entries[:-1]
    object.__setattr__(root_authority, "root_entries", mismatched_entries)
    object.__setattr__(
        root_authority,
        "root_authority_sha256",
        derive_complete_graph_root_authority_pin(
            authority_source_sha256=root_authority.root_authority_source_sha256,
            root_entries=mismatched_entries,
        ),
    )
    with pytest.raises(ConfinedGraphHandoffError, match="root authority differs"):
        bind_confined_graph_handoff_inputs(
            forbidden, root_authority, inventory
        )

    forbidden, inventory, *_rest, root_authority = _raw_lineage()
    object.__setattr__(
        root_authority, "object_closure_sha256", _digest("wrong-root-closure")
    )
    with pytest.raises(ConfinedGraphHandoffError, match="root authority differs"):
        bind_confined_graph_handoff_inputs(
            forbidden, root_authority, inventory
        )


def test_v2_schema_backend_and_hash_domains_are_compatibility_pinned() -> None:
    result, (inputs, *_rest) = _handoff()

    assert SCHEMA_VERSION == 2
    assert BACKEND.endswith("-v2")
    assert INPUT_SCHEMA_VERSION == 2
    assert INPUT_BACKEND.endswith("-v2")
    assert inputs.inputs_sha256 == hashlib.sha256(
        b"c-models-confined-typed-graph-handoff-inputs-v2\0"
        + inputs.canonical_bytes()
    ).hexdigest()
    assert result.handoff_sha256 == hashlib.sha256(
        b"c-models-confined-same-run-typed-graph-handoff-v2\0"
        + result.canonical_bytes()
    ).hexdigest()
    assert inputs.inputs_sha256 != hashlib.sha256(
        b"c-models-confined-typed-graph-handoff-inputs-v1\0"
        + inputs.canonical_bytes()
    ).hexdigest()
    assert result.handoff_sha256 != hashlib.sha256(
        b"c-models-confined-same-run-typed-graph-handoff-v1\0"
        + result.canonical_bytes()
    ).hexdigest()


def test_binds_one_exact_complete_typed_i4a_lineage() -> None:
    result, (inputs, state, seal, index, snapshot) = _handoff()
    forbidden = inputs._forbidden_sources
    inventory = inputs._graph_inventory

    assert result.schema_version == SCHEMA_VERSION
    assert result.backend == BACKEND
    assert result.graph_inventory_sha256 == inventory.inventory_sha256
    assert result.handoff_inputs_sha256 == inputs.inputs_sha256
    assert result.i4d1f_forbidden_artifact_sha256 == forbidden.artifact_sha256
    assert result.i4d1f_forbidden_source_set_bound is True
    assert result.relocation_state_sha256 == state.seal_sha256
    assert result.runtime_object_seal_sha256 == seal.runtime_object_seal_sha256
    assert result.complete_graph_sha256 == seal.complete_graph_sha256
    assert result.decoder_seal_sha256 == seal.seal_sha256
    assert result.runtime_graph_sha256 == seal.runtime_graph_sha256
    assert result.runtime_index_sha256 == index.index_sha256
    assert result.collector_snapshot_sha256 == snapshot.snapshot_sha256
    assert snapshot.schema_version == TYPED_SCHEMA_VERSION
    assert result.relocation_pltgot_state_bound is True
    assert result.same_run_snapshot_bound is True
    assert result.complete_decoder_graph_bound is True
    assert result.complete_typed_runtime_index_bound is True
    assert result.typed_collector_snapshot_bound is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.digest() == result.handoff_sha256
    assert result.canonical_bytes() == result.canonical_bytes()


@pytest.mark.parametrize("position", range(5))
def test_rejects_wrong_exact_source_type(position: int) -> None:
    sources = list(_lineage())
    sources[position] = object()

    with pytest.raises(TypeError, match="requires exact"):
        bind_confined_same_run_graph_handoff(*sources)


def test_rejects_cross_run_relocation_state() -> None:
    first = _lineage(label="first")
    second = _lineage(variant="align", label="second")

    with pytest.raises(ConfinedGraphHandoffError, match="object lineage"):
        bind_confined_same_run_graph_handoff(
            second[0], first[1], second[2], second[3], second[4]
        )


def test_rejects_cross_index_snapshot() -> None:
    first = _lineage(label="first")
    second = _lineage(variant="align", label="second")

    with pytest.raises(ConfinedGraphHandoffError, match="object lineage"):
        bind_confined_same_run_graph_handoff(
            first[0], first[1], first[2], first[3], second[4]
        )


def test_rejects_cross_graph_index() -> None:
    first = _lineage(label="first")
    second = _lineage(variant="align", label="second")

    with pytest.raises(ConfinedGraphHandoffError, match="object lineage"):
        bind_confined_same_run_graph_handoff(
            first[0], first[1], first[2], second[3], second[4]
        )


def test_rejects_non_typed_index() -> None:
    inputs, state, seal, index, snapshot = _lineage(variant=None)

    with pytest.raises(ConfinedGraphHandoffError, match="complete typed"):
        bind_confined_same_run_graph_handoff(
            inputs, state, seal, index, snapshot
        )


def test_rejects_inventory_from_another_graph() -> None:
    first = _lineage(label="first")
    second = _lineage(variant="align", label="second")

    with pytest.raises(ConfinedGraphHandoffError, match="object lineage"):
        bind_confined_same_run_graph_handoff(
            first[0], second[1], second[2], second[3], second[4]
        )


def test_rejects_inventory_with_another_forbidden_set() -> None:
    forbidden, inventory, *_rest, root_authority = _raw_lineage(
        inventory_forbidden=(_digest("alternate-forbidden-source"),)
    )

    with pytest.raises(ConfinedGraphHandoffError, match="source set differs"):
        bind_confined_graph_handoff_inputs(forbidden, root_authority, inventory)


def test_rejects_forbidden_authority_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = load_phase1d5_i4d1f_forbidden_authority_sources()
    collision = forbidden.forbidden_authority_source_sha256s[0]
    sources = _raw_lineage(
        inventory_forbidden=(_digest("temporary-exclusion"),),
        root_source=collision,
    )
    inventory = sources[1]
    object.__setattr__(
        inventory,
        "forbidden_authority_source_sha256s",
        forbidden.forbidden_authority_source_sha256s,
    )
    monkeypatch.setattr(
        type(inventory),
        "require_complete_graph",
        lambda self, _deadline=None: self._complete_graph,
    )
    clean_raw = _raw_lineage()
    clean_inputs = bind_confined_graph_handoff_inputs(
        forbidden, clean_raw[6], clean_raw[1]
    )
    object.__setattr__(clean_inputs, "_graph_inventory", inventory)
    object.__setattr__(clean_inputs, "_complete_graph", inventory._complete_graph)
    monkeypatch.setattr(
        ConfinedGraphHandoffInputs,
        "canonical_payload",
        lambda self, _deadline=None: {},
    )

    with pytest.raises(ConfinedGraphHandoffError, match="reuses forbidden"):
        bind_confined_same_run_graph_handoff(
            clean_inputs, *sources[2:6]
        )


def test_public_mutation_is_detected() -> None:
    result, _sources = _handoff()
    object.__setattr__(result, "runtime_index_sha256", _digest("mutated-index"))

    with pytest.raises(ConfinedGraphHandoffError, match="binding is stale"):
        result.canonical_bytes()


def test_source_mutation_is_detected() -> None:
    result, (_inputs, state, _seal, _index, _snapshot) = _handoff()
    object.__setattr__(
        state, "control_target_policy_sha256", _digest("mutated-target-policy")
    )

    with pytest.raises(ConfinedGraphHandoffError, match="binding is stale"):
        result.canonical_bytes()


def test_revalidates_exact_relocation_source() -> None:
    inputs, state, seal, index, snapshot = _lineage()
    object.__setattr__(state, "_provenance", "morphed")

    with pytest.raises(ConfinedGraphHandoffError, match="source validation"):
        bind_confined_same_run_graph_handoff(
            inputs, state, seal, index, snapshot
        )


def test_real_minted_relocation_state_validates_before_splice_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RuntimeRelocationState,
        "canonical_bytes",
        _REAL_RELOCATION_CANONICAL_BYTES,
    )
    state, _calls = bind_real_relocations()
    inputs, _fake, seal, index, snapshot = _lineage()

    assert state.canonical_bytes()
    with pytest.raises(ConfinedGraphHandoffError, match="object lineage"):
        bind_confined_same_run_graph_handoff(
            inputs,
            state,
            seal,
            index,
            snapshot,
        )


def test_copied_fields_lack_external_mint() -> None:
    result, _sources = _handoff()
    forged = object.__new__(ConfinedGraphHandoff)
    for name in result.__slots__:
        if name != "__weakref__":
            object.__setattr__(forged, name, getattr(result, name))
    object.__setattr__(forged, "_mint_witness", object())

    with pytest.raises(ConfinedGraphHandoffError, match="provenance is stale"):
        forged.canonical_bytes()


def test_byte_identical_full_source_splice_lacks_external_mint() -> None:
    first_sources = _lineage()
    second_sources = _lineage()
    result = bind_confined_same_run_graph_handoff(*first_sources)

    assert all(
        first is not second
        for first, second in zip(first_sources, second_sources, strict=True)
    )
    assert bind_confined_same_run_graph_handoff(
        *second_sources
    ).canonical_payload() == result.canonical_payload()
    object.__setattr__(result, "_sources", second_sources)

    with pytest.raises(ConfinedGraphHandoffError, match="provenance is stale"):
        result.canonical_payload()


def test_constructor_and_pickle_are_closed() -> None:
    with pytest.raises(TypeError, match="builder-minted"):
        ConfinedGraphHandoff(
            object(), payload={}, handoff_sha256=_digest("forged"), sources=()
        )
    result, _sources = _handoff()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_deadline_and_malformed_deadline_fail_closed() -> None:
    sources = _lineage()
    with pytest.raises(ConfinedGraphHandoffError, match="deadline expired"):
        bind_confined_same_run_graph_handoff(*sources, deadline_monotonic=0.0)
    with pytest.raises(ValueError, match="deadline must be finite"):
        bind_confined_same_run_graph_handoff(
            *sources, deadline_monotonic=float("nan")
        )
    result = bind_confined_same_run_graph_handoff(*sources)
    with pytest.raises(ConfinedGraphHandoffError, match="deadline expired"):
        result.canonical_bytes(0.0)


def test_false_authority_source_morph_fails_closed() -> None:
    sources = _lineage()
    object.__setattr__(sources[1], "confinement_complete", True)

    with pytest.raises(ConfinedGraphHandoffError, match="authority flags"):
        bind_confined_same_run_graph_handoff(*sources)

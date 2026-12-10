"""Focused adversarial tests for G6I independent-rule reachability."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import pickle
import shutil
import struct
import subprocess
import time

import pytest

from src.verification import forward_edge_independent_rule_reachability as g6i
from src.verification import forward_edge_streaming_index as indexer
from src.verification.forward_edge_confined_root_authority import ConfinedRootAuthority
from src.verification.forward_edge_guarded_jump_tables import bind_guarded_jump_tables
from src.verification.forward_edge_guarded_rule_reachability import (
    extend_guarded_rule_reachability,
)
from src.verification.forward_edge_local_guarded_jump_tables import (
    bind_local_guarded_jump_tables,
)
from src.verification.forward_edge_local_guarded_reachability import (
    audit_local_guarded_reachability,
)
from src.verification.forward_edge_missing_operand_census import (
    bind_missing_operand_census,
)
from src.verification.forward_edge_partitioned_reachability import (
    bind_partitioned_reachability,
)
from src.verification.forward_edge_eager_plt_candidates import EagerPltCandidateInventory
from src.verification.forward_edge_libgcc_jump_tables import LibgccJumpTableBinding
from src.verification.forward_edge_libgcc_jump_tables import (
    bind_phase1d5_libgcc_jump_tables,
    load_phase1d5_confined_eager_libgcc_jump_table_policy,
)
from src.verification.forward_edge_live_object_policy import (
    make_phase1d5_confined_eager_safe_fixture_live_object_policy,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)
from src.verification.forward_edge_static_indirect_rules import StaticIndirectRuleInventory
from src.verification.forward_edge_streaming_index import (
    HeldClosureBoundaryIndex,
    PackedBoundarySnapshot,
    PackedObjectBoundaryIndex,
    StreamingIndexContract,
    build_held_closure_boundary_index,
)
from src.verification.forward_edge_startup_relocations import (
    resolve_startup_relocations,
)
from src.verification.forward_edge_startup_roots import extract_startup_roots
from src.verification.forward_edge_tool_runner import RunnerContract


BASE = 0x400000
SOURCE = "a" * 64
TERMINATORS = (
    "none", "call_direct", "call_indirect", "jump_direct",
    "jump_indirect", "conditional", "ret", "syscall", "trap",
)


def test_packed_flags_use_one_bit_per_row_and_iterate_in_order() -> None:
    flags = g6i._new_packed_flags(18)
    assert len(flags) == 3
    for ordinal in (17, 0, 8, 7):
        g6i._set_flag(flags, ordinal)
    assert g6i._flag_is_set(flags, 0) is True
    assert g6i._flag_is_set(flags, 1) is False
    assert g6i._count_flags(flags) == 4
    assert tuple(g6i._iter_flag_ordinals(flags, 18)) == (0, 7, 8, 17)


def test_packed_flag_count_polls_each_bounded_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks: list[float | None] = []
    monkeypatch.setattr(g6i, "_POPCOUNT_CHUNK_BYTES", 2)
    monkeypatch.setattr(g6i, "_check", checks.append)
    assert g6i._count_flags(bytearray(b"\xff\x00\x03\x04\x80"), 7.0) == 12
    assert checks == [7.0, 7.0, 7.0, 7.0]
    with pytest.raises(TypeError, match="exact bytearray"):
        g6i._count_flags(b"\xff")  # type: ignore[arg-type]


def _snapshot(rows: tuple[tuple[int, int, str, int | None], ...]) -> PackedBoundarySnapshot:
    packed = b"".join(
        indexer._ROW.pack(
            address,
            0x1000 + address - BASE,
            size,
            TERMINATORS.index(terminator),
            0 if target is None else target,
            b"\x90" * size + b"\x00" * (15 - size),
        )
        for address, size, terminator, target in rows
    )
    return PackedBoundarySnapshot(
        object_index=0,
        canonical_path="/fixture/app",
        elf_type=2,
        elf_sha256="b" * 64,
        row_count=len(rows),
        packed_rows=packed,
        packed_rows_sha256=hashlib.sha256(
            indexer._ROW_DIGEST_DOMAIN + packed
        ).hexdigest(),
    )


def _rule(
    site: int,
    target: int,
    *,
    terminator: str = "call_indirect",
    source: str = SOURCE,
    authority_kind: str = "independent_trusted",
) -> IndirectSiteRule:
    location = ObjectRelativeLocation(0, site)
    targets = (ObjectRelativeLocation(0, target),)
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source,
        site=location,
        terminator=terminator,
        allowed_targets=targets,
        authority_kind=authority_kind,
    )
    return IndirectSiteRule(
        location,
        terminator,
        targets,
        authority_kind,
        source,
        pin,
    )


def _derive(
    snapshot: PackedBoundarySnapshot,
    rules: tuple[IndirectSiteRule, ...],
    *,
    forbidden: frozenset[str] = frozenset(),
):
    return g6i._derive_components(
        (snapshot,),
        (ObjectRelativeLocation(0, BASE),),
        rules,
        forbidden_authority_sha256s=forbidden,
        deadline_monotonic=time.monotonic() + 5,
    )


def test_complete_fixed_point_emits_graph_input_spans() -> None:
    snapshot = _snapshot((
        (BASE, 1, "none", None),
        (BASE + 1, 2, "call_indirect", None),
        (BASE + 3, 1, "ret", None),
    ))
    rule = _rule(BASE + 1, BASE + 3)

    dispositions, requests, rows, spans, used, unused = _derive(snapshot, (rule,))

    assert [(item.site.virtual_address, item.status) for item in dispositions] == [
        (BASE + 1, "bound")
    ]
    assert rows == (3,)
    assert spans == (2,)
    assert requests[0].spans[0].start_virtual_address == BASE
    assert requests[0].spans[1].start_virtual_address == BASE + 3
    assert used == (rule.digest(),)
    assert unused == ()


def test_reachability_builds_one_packed_uint64_address_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_array = g6i.array
    typecodes: list[str] = []

    def tracked_array(typecode: str):
        typecodes.append(typecode)
        return real_array(typecode)

    monkeypatch.setattr(g6i, "array", tracked_array)
    _derive(_snapshot(((BASE, 1, "ret", None),)), ())
    assert typecodes == ["Q"]


@pytest.mark.parametrize(
    "rows",
    (
        (
            (BASE + 1, 1, "ret", None),
            (BASE, 1, "ret", None),
        ),
        (
            (BASE, 1, "ret", None),
            (BASE, 1, "ret", None),
        ),
    ),
)
def test_address_index_rejects_non_strict_instruction_order(
    rows: tuple[tuple[int, int, str, int | None], ...],
) -> None:
    with pytest.raises(
        g6i.IndependentRuleReachabilityError,
        match="instruction starts are not strictly ordered",
    ):
        _derive(_snapshot(rows), ())


def test_missing_frontier_rechecks_snapshot_freshness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot((
        (BASE, 2, "call_indirect", None),
        (BASE + 2, 1, "ret", None),
    ))
    original = g6i._unpack_control_flow_row
    changed = False

    def mutate_after_unpack(packed: bytes, ordinal: int):
        nonlocal changed
        row = original(packed, ordinal)
        if not changed:
            object.__setattr__(snapshot, "packed_rows_sha256", "c" * 64)
            changed = True
        return row

    monkeypatch.setattr(g6i, "_unpack_control_flow_row", mutate_after_unpack)
    with pytest.raises(
        g6i.IndependentRuleReachabilityError,
        match="source changed during walk",
    ):
        _derive(snapshot, ())


def test_startup_authority_requires_explicit_scoped_allowance() -> None:
    snapshot = _snapshot((
        (BASE, 1, "none", None),
        (BASE + 1, 2, "call_indirect", None),
        (BASE + 3, 1, "ret", None),
    ))
    rule = _rule(
        BASE + 1,
        BASE + 3,
        authority_kind="root_startup_singleton",
    )
    arguments = {
        "forbidden_authority_sha256s": frozenset(),
        "deadline_monotonic": time.monotonic() + 5,
        "max_decoded_instructions": g6i.MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS,
    }

    with pytest.raises(
        g6i.IndependentRuleReachabilityError,
        match="not independently trusted",
    ):
        g6i._derive_components_with_capacity(
            (snapshot,),
            (ObjectRelativeLocation(0, BASE),),
            (rule,),
            **arguments,
        )

    result = g6i._derive_components_with_capacity(
        (snapshot,),
        (ObjectRelativeLocation(0, BASE),),
        (rule,),
        allowed_authority_kinds=frozenset({
            "independent_trusted",
            "root_startup_singleton",
        }),
        **arguments,
    )
    assert result[4] == (rule.digest(),)


@pytest.mark.parametrize(
    "allowed",
    (
        frozenset(),
        frozenset({"root_startup_singleton"}),
        frozenset({"independent_trusted", "unknown"}),
        ("independent_trusted", "root_startup_singleton"),
    ),
)
def test_rule_authority_allowance_rejects_malformed_sets(
    allowed: object,
) -> None:
    rule = _rule(BASE + 1, BASE + 3)
    with pytest.raises(
        g6i.IndependentRuleReachabilityError,
        match="exact canonical bounded inputs",
    ):
        g6i._validate_rules(
            (rule,),
            frozenset(),
            None,
            allowed_authority_kinds=allowed,  # type: ignore[arg-type]
        )


def test_rule_authority_allowance_rejects_string_subclasses() -> None:
    class Kind(str):
        pass

    rule = _rule(BASE + 1, BASE + 3)
    with pytest.raises(
        g6i.IndependentRuleReachabilityError,
        match="exact canonical bounded inputs",
    ):
        g6i._validate_rules(
            (rule,),
            frozenset(),
            None,
            allowed_authority_kinds=frozenset({
                "independent_trusted",
                Kind("root_startup_singleton"),
            }),
        )


def test_gap_arm_records_missing_site_and_exposes_no_spans() -> None:
    snapshot = _snapshot((
        (BASE, 1, "none", None),
        (BASE + 1, 2, "call_indirect", None),
        (BASE + 3, 1, "ret", None),
    ))

    dispositions, requests, rows, spans, used, unused = _derive(snapshot, ())

    assert [(item.site.virtual_address, item.status) for item in dispositions] == [
        (BASE + 1, "missing_family")
    ]
    assert requests == ()
    assert rows == (3,)
    assert spans == used == unused == ()


def test_bound_target_exposes_new_indirect_frontier_to_fixed_point() -> None:
    snapshot = _snapshot((
        (BASE, 2, "jump_indirect", None),
        (BASE + 2, 1, "ret", None),
        (BASE + 4, 2, "jump_indirect", None),
        (BASE + 6, 1, "ret", None),
    ))
    first = _rule(
        BASE, BASE + 4, terminator="jump_indirect"
    )

    dispositions, requests, rows, _spans, used, unused = _derive(snapshot, (first,))

    assert [(item.site.virtual_address, item.status) for item in dispositions] == [
        (BASE, "bound"),
        (BASE + 4, "missing_family"),
    ]
    assert requests == ()
    assert rows == (2,)
    assert used == (first.digest(),)
    assert unused == ()


def test_unreachable_retained_rule_is_reported_not_treated_as_reached_authority() -> None:
    snapshot = _snapshot((
        (BASE, 1, "ret", None),
        (BASE + 4, 2, "jump_indirect", None),
        (BASE + 6, 1, "ret", None),
    ))
    unused_rule = _rule(
        BASE + 4, BASE + 6, terminator="jump_indirect"
    )

    dispositions, requests, rows, spans, used, unused = _derive(
        snapshot, (unused_rule,)
    )

    assert dispositions == ()
    assert rows == spans == (1,)
    assert len(requests) == 1
    assert used == ()
    assert unused == (unused_rule.digest(),)


def test_forbidden_source_pin_and_stale_public_pin_fail_closed() -> None:
    snapshot = _snapshot(((BASE, 1, "ret", None),))
    unreachable = _rule(BASE + 4, BASE, terminator="jump_indirect")
    with pytest.raises(g6i.IndependentRuleReachabilityError, match="collides"):
        _derive(snapshot, (unreachable,), forbidden=frozenset({SOURCE}))

    stale = _rule(BASE + 4, BASE, terminator="jump_indirect")
    object.__setattr__(stale, "authority_pin_sha256", "f" * 64)
    with pytest.raises(g6i.IndependentRuleReachabilityError, match="stale"):
        _derive(snapshot, (stale,))


def test_cap_applies_while_queue_still_contains_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot((
        (BASE, 1, "conditional", BASE + 2),
        (BASE + 1, 1, "ret", None),
        (BASE + 2, 1, "ret", None),
    ))
    monkeypatch.setattr(g6i, "MAX_DECODED_INSTRUCTIONS", 1)
    with pytest.raises(g6i.IndependentRuleReachabilityError, match="capacity"):
        _derive(snapshot, ())


def test_indirect_frontier_cap_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = _snapshot(((BASE, 2, "jump_indirect", None),))
    monkeypatch.setattr(g6i, "MAX_INDIRECT_SITES", 0)
    with pytest.raises(g6i.IndependentRuleReachabilityError, match="indirect-site"):
        _derive(snapshot, ())


@pytest.mark.parametrize(
    "candidate",
    [
        (),
        object.__new__(StaticIndirectRuleInventory),
        object.__new__(EagerPltCandidateInventory),
        object.__new__(RuntimeResolverCandidateInventory),
    ],
)
def test_public_api_rejects_raw_rules_and_candidate_capabilities(candidate: object) -> None:
    index = object.__new__(HeldClosureBoundaryIndex)
    roots = object.__new__(ConfinedRootAuthority)
    with pytest.raises(TypeError, match="LibgccJumpTableBinding"):
        g6i.inventory_independent_rule_reachability(
            index, roots, candidate  # type: ignore[arg-type]
        )


def test_source_equality_remint_does_not_cross_exact_manifest_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = object.__new__(HeldClosureBoundaryIndex)
    roots = object.__new__(ConfinedRootAuthority)
    binding = object.__new__(LibgccJumpTableBinding)
    first_manifest = object()
    equal_remint = object()
    object.__setattr__(index, "_startup", first_manifest)
    object.__setattr__(index, "immutable_tool_provenance_bound", True)
    object.__setattr__(binding, "_manifest", equal_remint)
    object.__setattr__(binding, "d8i1_manifest_sha256", "c" * 64)
    object.__setattr__(binding, "indirect_site_rules", ())
    object.__setattr__(roots, "object_closure_sha256", "d" * 64)
    object.__setattr__(roots, "d8i1_sha256", "c" * 64)
    object.__setattr__(roots, "root_entries", (ObjectRelativeLocation(0, BASE),))
    object.__setattr__(roots, "root_authority_sha256", "e" * 64)
    monkeypatch.setattr(LibgccJumpTableBinding, "canonical_bytes", lambda self: b"binding")
    monkeypatch.setattr(ConfinedRootAuthority, "canonical_payload", lambda self: {})
    monkeypatch.setattr(
        g6i,
        "_index_inputs",
        lambda *_args: ((), "f" * 64, "d" * 64, "c" * 64, frozenset()),
    )
    forbidden = g6i.load_phase1d5_i4d1f_forbidden_authority_sources()

    with pytest.raises(g6i.IndependentRuleReachabilityError, match="identities"):
        g6i._source_snapshot(
            index, roots, binding, forbidden, time.monotonic() + 5
        )


def test_inventory_and_success_capabilities_are_nonserializable() -> None:
    inventory = object.__new__(g6i.IndependentRuleReachabilityInventory)
    spans = object.__new__(g6i.AuthoritativeReachableSpans)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(inventory)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(spans)


def _patch_public_sources(
    monkeypatch: pytest.MonkeyPatch,
    snapshot: PackedBoundarySnapshot,
    rules: tuple[IndirectSiteRule, ...],
) -> tuple[HeldClosureBoundaryIndex, ConfinedRootAuthority, LibgccJumpTableBinding]:
    index = object.__new__(HeldClosureBoundaryIndex)
    roots = object.__new__(ConfinedRootAuthority)
    binding = object.__new__(LibgccJumpTableBinding)
    object.__setattr__(binding, "indirect_site_rules", rules)
    binding_bytes = b"binding"
    monkeypatch.setattr(
        LibgccJumpTableBinding,
        "digest",
        lambda self: hashlib.sha256(binding_bytes).hexdigest(),
    )
    frozen_rules, original_rules, rule_states = g6i._freeze_rules(
        rules, frozenset(), time.monotonic() + 5
    )
    original_roots = (ObjectRelativeLocation(0, BASE),)
    object.__setattr__(roots, "root_entries", original_roots)
    source = g6i._RetainedSourceSnapshot(
        snapshots=(snapshot,),
        snapshot_states=(g6i._snapshot_state(snapshot),),
        roots=(ObjectRelativeLocation(0, BASE),),
        original_roots=original_roots,
        root_states=((0, BASE),),
        rules=frozen_rules,
        original_rules=original_rules,
        rule_states=rule_states,
        combined_forbidden=frozenset(),
        indexes=(),
        index_sha256="d" * 64,
        closure_sha256="f" * 64,
        startup_sha256="a" * 64,
        root_authority_sha256="e" * 64,
        binding_bytes=binding_bytes,
        root_bytes=b"roots",
        forbidden_bytes=b"forbidden",
    )
    monkeypatch.setattr(
        g6i,
        "_source_snapshot",
        lambda *_args: source,
    )
    monkeypatch.setattr(g6i, "_validate_source_snapshot", lambda *_args: None)
    return index, roots, binding


def test_public_success_accessor_requires_deadline_and_grants_no_verifier_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot((
        (BASE, 1, "none", None),
        (BASE + 1, 2, "call_indirect", None),
        (BASE + 3, 1, "ret", None),
    ))
    rule = _rule(BASE + 1, BASE + 3)
    index, roots, binding = _patch_public_sources(
        monkeypatch, snapshot, (rule,)
    )

    inventory = g6i.inventory_independent_rule_reachability(
        index, roots, binding, deadline_monotonic=time.monotonic() + 5
    )

    assert inventory.boundary_reachability_complete is True
    assert inventory.independent_indirect_rules_complete is True
    assert inventory.used_rule_sha256s == (rule.digest(),)
    assert inventory.unused_rule_sha256s == ()
    assert inventory.reachable_row_count == 3
    assert inventory.reachable_row_capacity_headroom == 99_997
    assert inventory.reachable_indirect_site_count == 1
    assert inventory.bound_indirect_site_count == 1
    assert inventory.missing_independent_rule_count == 0
    assert inventory.exact_span_count == 2
    with pytest.raises(g6i.IndependentRuleReachabilityError, match="deadline"):
        inventory.require_authoritative_spans()
    spans = inventory.require_authoritative_spans(time.monotonic() + 5)
    assert spans.boundary_reachability_complete is True
    assert spans.independent_indirect_rules_complete is True
    assert spans.reachable_row_count == 3
    assert spans.exact_span_count == 2
    assert spans.exact_span_parity_bound is False
    assert spans.complete_decoder_graph is False
    assert spans.verifier_authority is False
    assert spans.rollout_authority is False
    assert spans.test_evolution_authority is False
    assert spans.non_authoritative is True


def test_success_capability_rejects_public_flag_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot(((BASE, 1, "ret", None),))
    index, roots, binding = _patch_public_sources(monkeypatch, snapshot, ())
    inventory = g6i.inventory_independent_rule_reachability(
        index, roots, binding, deadline_monotonic=time.monotonic() + 5
    )
    spans = inventory.require_authoritative_spans(time.monotonic() + 5)

    class FalseLikeInt(int):
        def __new__(cls) -> "FalseLikeInt":
            return super().__new__(cls, 0)

        def __bool__(self) -> bool:
            return True

    object.__setattr__(spans, "verifier_authority", FalseLikeInt())

    with pytest.raises(g6i.IndependentRuleReachabilityError, match="identity"):
        spans.canonical_bytes(time.monotonic() + 5)


def test_public_walk_uses_deep_frozen_roots_rules_and_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot((
        (BASE, 2, "jump_indirect", None),
        (BASE + 2, 1, "ret", None),
    ))
    rule = _rule(BASE, BASE + 2, terminator="jump_indirect")
    index, roots, binding = _patch_public_sources(monkeypatch, snapshot, (rule,))
    original = g6i._derive_components

    def checked(
        snapshots: object,
        frozen_roots: tuple[ObjectRelativeLocation, ...],
        frozen_rules: tuple[IndirectSiteRule, ...],
        **kwargs: object,
    ):
        assert frozen_roots[0] is not roots.root_entries[0]
        assert frozen_rules[0] is not binding.indirect_site_rules[0]
        assert (
            frozen_rules[0].allowed_targets[0]
            is not binding.indirect_site_rules[0].allowed_targets[0]
        )
        return original(snapshots, frozen_roots, frozen_rules, **kwargs)

    monkeypatch.setattr(g6i, "_derive_components", checked)
    inventory = g6i.inventory_independent_rule_reachability(
        index, roots, binding, deadline_monotonic=time.monotonic() + 5
    )

    assert inventory.boundary_reachability_complete is True


def test_inventory_rejects_success_capability_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot(((BASE, 1, "ret", None),))
    first_inputs = _patch_public_sources(monkeypatch, snapshot, ())
    first = g6i.inventory_independent_rule_reachability(
        *first_inputs, deadline_monotonic=time.monotonic() + 5
    )
    second_inputs = _patch_public_sources(monkeypatch, snapshot, ())
    second = g6i.inventory_independent_rule_reachability(
        *second_inputs, deadline_monotonic=time.monotonic() + 5
    )
    object.__setattr__(first, "_spans", second._spans)

    with pytest.raises(g6i.IndependentRuleReachabilityError, match="identity"):
        first.canonical_bytes(time.monotonic() + 5)


def test_inventory_rejects_equal_string_rule_digest_forgery_and_redigest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot((
        (BASE, 2, "jump_indirect", None),
        (BASE + 2, 1, "ret", None),
    ))
    rule = _rule(BASE, BASE + 2, terminator="jump_indirect")
    index, roots, binding = _patch_public_sources(monkeypatch, snapshot, (rule,))
    inventory = g6i.inventory_independent_rule_reachability(
        index, roots, binding, deadline_monotonic=time.monotonic() + 5
    )

    class EqualForgedStr(str):
        def __eq__(self, _other: object) -> bool:
            return True

    forged = (EqualForgedStr("f" * 64),)
    object.__setattr__(inventory, "rule_sha256s", forged)
    forged_raw = inventory._unsigned_bytes(time.monotonic() + 5)
    object.__setattr__(
        inventory,
        "inventory_sha256",
        hashlib.sha256(forged_raw).hexdigest(),
    )

    with pytest.raises(g6i.IndependentRuleReachabilityError, match="identity"):
        inventory.canonical_bytes(time.monotonic() + 5)


def test_public_gap_arm_rejects_success_accessor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot((
        (BASE, 2, "jump_indirect", None),
        (BASE + 2, 1, "ret", None),
    ))
    index, roots, binding = _patch_public_sources(monkeypatch, snapshot, ())

    inventory = g6i.inventory_independent_rule_reachability(
        index, roots, binding, deadline_monotonic=time.monotonic() + 5
    )

    assert inventory.boundary_reachability_complete is False
    assert inventory.independent_indirect_rules_complete is False
    assert inventory.exact_span_counts == ()
    assert inventory.dispositions[0].status == "missing_family"
    with pytest.raises(g6i.IndependentRuleReachabilityError, match="unresolved gaps"):
        inventory.require_authoritative_spans(time.monotonic() + 5)


def test_inventory_rejects_equal_binding_remint_after_mint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot(((BASE, 1, "ret", None),))
    unused = _rule(BASE + 4, BASE, terminator="jump_indirect")
    index, roots, binding = _patch_public_sources(
        monkeypatch, snapshot, (unused,)
    )
    inventory = g6i.inventory_independent_rule_reachability(
        index, roots, binding, deadline_monotonic=time.monotonic() + 5
    )
    equal_remint = object.__new__(LibgccJumpTableBinding)
    object.__setattr__(equal_remint, "indirect_site_rules", (unused,))
    object.__setattr__(inventory, "_binding", equal_remint)

    with pytest.raises(g6i.IndependentRuleReachabilityError, match="identity"):
        inventory.canonical_bytes(time.monotonic() + 5)


def test_public_access_revalidates_without_rewalking_reachability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _snapshot(((BASE, 1, "ret", None),))
    index, roots, binding = _patch_public_sources(monkeypatch, snapshot, ())
    original = g6i._derive_components
    calls = 0

    def counted(*args: object, **kwargs: object):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(g6i, "_derive_components", counted)
    inventory = g6i.inventory_independent_rule_reachability(
        index, roots, binding, deadline_monotonic=time.monotonic() + 5
    )
    inventory.canonical_bytes(time.monotonic() + 5)
    inventory.canonical_bytes(time.monotonic() + 5)

    assert calls == 1


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker G6I gap census",
)
def test_live_confined_lineage_reproduces_g6i_gap_census(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = shutil.which("docker")
    if docker is None:
        pytest.fail("Docker is required for the explicit live census")
    confined_tests = pytest.importorskip("test_forward_edge_confined_root_authority")
    streaming_tests = pytest.importorskip("test_forward_edge_streaming_index")
    fixture_source, flags = confined_tests._fixture_literals()
    object_policy = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    source_path = tmp_path / "phase1d5_confined.c"
    app_path = tmp_path / "app"
    source_path.write_text(fixture_source, encoding="ascii")
    os.utime(source_path, (0, 0), follow_symlinks=False)
    completed = subprocess.run(
        [
            docker,
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--mount",
            f"type=bind,src={tmp_path.resolve()},dst=/work",
            "--workdir",
            "/work",
            "--env",
            "SOURCE_DATE_EPOCH=0",
            "--env",
            "TZ=UTC",
            object_policy.manifest.image_sha256,
            "gcc-13",
            *flags,
            source_path.name,
            "-o",
            app_path.name,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    held = (app_path.read_bytes(),) + tuple(
        Path(item.canonical_path).read_bytes()
        for item in object_policy.manifest.objects[1:]
    )
    assert not any(
        len(raw) != item.size or hashlib.sha256(raw).hexdigest() != item.sha256
        for raw, item in zip(held, object_policy.manifest.objects, strict=True)
    ), "host closure differs from the pinned confined fixture"
    startup = resolve_startup_relocations(
        extract_startup_roots(object_policy.manifest, held)
    )
    index = build_held_closure_boundary_index(
        startup,
        contract=StreamingIndexContract(
            RunnerContract(
                object_policy.manifest.image_sha256,
                streaming_tests.TOOLS,
                60,
            )
        ),
        deadline_monotonic=time.monotonic() + 120,
        docker_prefix=(docker,),
    )
    binding = bind_phase1d5_libgcc_jump_tables(
        startup,
        load_phase1d5_confined_eager_libgcc_jump_table_policy(),
    )
    packed_snapshot_calls = 0
    original_snapshot = PackedObjectBoundaryIndex.require_packed_snapshot

    def counted_snapshot(
        self: PackedObjectBoundaryIndex,
        deadline_monotonic: float | None = None,
    ) -> PackedBoundarySnapshot:
        nonlocal packed_snapshot_calls
        packed_snapshot_calls += 1
        return original_snapshot(self, deadline_monotonic)

    monkeypatch.setattr(
        PackedObjectBoundaryIndex,
        "require_packed_snapshot",
        counted_snapshot,
    )
    derive_calls = 0
    original_derive = g6i._derive_components

    def counted_derive(*args: object, **kwargs: object):
        nonlocal derive_calls
        derive_calls += 1
        return original_derive(*args, **kwargs)

    monkeypatch.setattr(g6i, "_derive_components", counted_derive)

    inventory = g6i.inventory_independent_rule_reachability(
        index,
        confined_tests.ROOTS.load_phase1d5_confined_root_authority(),
        binding,
        deadline_monotonic=time.monotonic() + 30,
    )
    inventory.canonical_bytes(time.monotonic() + 30)
    inventory.canonical_bytes(time.monotonic() + 30)

    assert index.index_sha256 == (
        "6894b9a18c10e629547ff379ed0000548489f8039016669ef48526927a9f68ef"
    )
    assert index.total_row_count == 842_554
    assert inventory.inventory_sha256 == (
        "21b8028496ba63ed17d6b45340f47f09c8c795160124a5951f4bede41cee46bf"
    )
    assert inventory.reachable_row_counts == (61_552, 6_533, 24, 25_780, 950)
    assert inventory.reachable_row_count == 94_839
    assert inventory.reachable_row_capacity_headroom == 5_161
    assert len(inventory.dispositions) == 272
    assert sum(item.status == "bound" for item in inventory.dispositions) == 3
    assert sum(item.status == "missing_family" for item in inventory.dispositions) == 269
    assert len(inventory.used_rule_sha256s) == 3
    assert inventory.unused_rule_sha256s == ()
    assert inventory.boundary_reachability_complete is False
    assert inventory.independent_indirect_rules_complete is False
    assert inventory.exact_span_counts == ()
    assert inventory.verifier_authority is False
    assert inventory.rollout_authority is False
    assert inventory.test_evolution_authority is False
    assert packed_snapshot_calls == 5
    assert derive_calls == 1

    guarded = bind_guarded_jump_tables(
        startup,
        binding,
        deadline_monotonic=time.monotonic() + 30,
    )
    extended = extend_guarded_rule_reachability(
        inventory,
        guarded,
        deadline_monotonic=time.monotonic() + 60,
    )

    assert guarded.digest(time.monotonic() + 30) == (
        "82372a576b84a937e79eb1efac4ab26f97027ef2bc9bffa70fc0db2293385af5"
    )
    assert guarded.resolved_count == 10
    assert guarded.calibration_count == 3
    assert guarded.new_rule_count == 7
    assert extended.inventory_sha256 == (
        "627ebd783481a2a653770b8c5d885ecb077456d354bef9b46a207730d9837118"
    )
    assert extended.reachable_row_counts == (61_564, 6_533, 24, 25_780, 950)
    assert extended.reachable_row_count == 94_851
    assert extended.reachable_row_capacity_headroom == 5_149
    assert extended.reachable_indirect_site_count == 272
    assert extended.bound_indirect_site_count == 4
    assert extended.missing_independent_rule_count == 268
    assert extended.newly_bound_indirect_site_count == 1
    assert extended.newly_reached_row_count == 12
    assert len(extended.used_rule_sha256s) == 4
    assert len(extended.unused_rule_sha256s) == 6
    assert extended.complete_decoder_graph is False
    assert extended.verifier_authority is False
    assert extended.rollout_authority is False
    assert extended.test_evolution_authority is False

    local = bind_local_guarded_jump_tables(
        startup,
        guarded,
        deadline_monotonic=time.monotonic() + 60,
    )
    capacity_audit = audit_local_guarded_reachability(
        extended,
        local,
        deadline_monotonic=time.monotonic() + 240,
    )

    assert hashlib.sha256(local._state).hexdigest() == (
        "cdc1f88bae71d22cfdb83154d068d18c20b436e4ad29aea431de1793aa4b0d4a"
    )
    assert local.resolved_count == 70
    assert local.calibration_count == 10
    assert local.new_rule_count == 60
    assert capacity_audit.inventory_sha256 == (
        "8c4f11eb46e79d31301ecd33f00133a2ecb1796b19d86f7df9a4af68c125e51d"
    )
    assert capacity_audit.reachable_row_counts == (
        65_711, 6_608, 24, 81_539, 950,
    )
    assert capacity_audit.reachable_row_count == 154_832
    assert capacity_audit.production_row_capacity == 100_000
    assert capacity_audit.production_capacity_excess == 54_832
    assert capacity_audit.diagnostic_row_capacity == 250_000
    assert capacity_audit.diagnostic_row_capacity_headroom == 95_168
    assert capacity_audit.reachable_indirect_site_count == 380
    assert capacity_audit.bound_indirect_site_count == 23
    assert capacity_audit.missing_independent_rule_count == 357
    assert capacity_audit.newly_bound_indirect_site_count == 19
    assert capacity_audit.newly_reached_row_count == 59_981
    assert len(capacity_audit.used_rule_sha256s) == 23
    assert len(capacity_audit.unused_rule_sha256s) == 47
    assert capacity_audit.production_capacity_satisfied is False
    assert capacity_audit.complete_decoder_graph is False
    assert capacity_audit.verifier_authority is False
    assert capacity_audit.rollout_authority is False
    assert capacity_audit.test_evolution_authority is False

    partition_contract = bind_partitioned_reachability(
        capacity_audit,
        deadline_monotonic=time.monotonic() + 480,
    )
    partition_digest = partition_contract.digest(time.monotonic() + 480)
    assert partition_digest == (
        "002bc2018b11a52e915e5dcfbc4f8537fff1e80487fe0c01ae397b81505dbf46"
    )
    assert tuple(
        row.reachable_row_count for row in partition_contract.partitions
    ) == (65_711, 6_608, 24, 81_539, 950)
    assert partition_contract.maximum_partition_row_count == 81_539
    assert partition_contract.minimum_partition_row_capacity_headroom == 18_461
    assert partition_contract.aggregate_row_capacity == 250_000
    assert partition_contract.aggregate_row_capacity_headroom == 95_168
    assert partition_contract.cross_partition_target_count == 0
    assert tuple(
        (
            row.reachable_indirect_site_count,
            row.bound_indirect_site_count,
            row.missing_independent_rule_count,
            row.owned_rule_count,
            row.used_owned_rule_count,
            row.unused_owned_rule_count,
        )
        for row in partition_contract.partitions
    ) == (
        (138, 4, 134, 14, 4, 10),
        (24, 1, 23, 6, 1, 5),
        (2, 0, 2, 5, 0, 5),
        (211, 15, 196, 39, 15, 24),
        (5, 3, 2, 6, 3, 3),
    )
    assert partition_contract.all_rules_retained is True
    assert partition_contract.object_partition_complete is True
    assert partition_contract.production_partition_capacity_satisfied is True
    assert partition_contract.complete_decoder_graph is False
    assert partition_contract.verifier_authority is False
    assert partition_contract.rollout_authority is False
    assert partition_contract.test_evolution_authority is False

    operand_census = bind_missing_operand_census(
        partition_contract,
        deadline_monotonic=time.monotonic() + 480,
    )
    assert operand_census.missing_site_count == 357
    assert operand_census.register_operand_count == 196
    assert operand_census.base_index_memory_operand_count == 67
    assert operand_census.rip_relative_memory_operand_count == 94
    assert operand_census.object_family_counts == (
        (0, 60, 21, 53),
        (1, 14, 2, 7),
        (2, 2, 0, 0),
        (3, 118, 44, 34),
        (4, 2, 0, 0),
    )
    assert operand_census.exact_gap_census_complete is True
    assert operand_census.independent_rules_emitted is False
    assert operand_census.post_root_slot_immutability_bound is False
    assert operand_census.complete_decoder_graph is False
    assert operand_census.verifier_authority is False
    assert operand_census.digest(time.monotonic() + 480) == (
        "3b53cc8d763cfe71ef6186649413886cbd53caaf4fe0c7d244714b70c0f02585"
    )

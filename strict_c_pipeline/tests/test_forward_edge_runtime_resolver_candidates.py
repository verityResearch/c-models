"""Adversarial G6H stopped-root resolver candidate tests."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_runtime_resolver_candidates as binder
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_runtime_relocations import RuntimeRelocationWord
from src.verification.forward_edge_startup_relocations import (
    ResolvedIfuncDefinition,
)


class _Rows:
    def __init__(self, *addresses: int) -> None:
        self._rows = {
            address: SimpleNamespace(
                virtual_address=address,
                file_offset=address,
            )
            for address in addresses
        }

    def row_at(self, address: int):
        return self._rows.get(address)


def _held(
    *,
    destination: int,
    relocation_sha256: str,
    kind: int,
    control_class: str,
    symbol_index: int,
    addend: int,
):
    return SimpleNamespace(
        object_index=0,
        destination=destination,
        kind=kind,
        width=8,
        encoding="rela",
        source_table=("jmprel" if kind == 7 else "rela"),
        symbol_index=symbol_index,
        symbol_name=("target" if symbol_index else None),
        symbol_kind=(2 if symbol_index else None),
        symbol_bind=(1 if symbol_index else None),
        object_bind_now=False,
        addend=addend,
        relocation_sha256=relocation_sha256,
        control_class=control_class,
        disposition=(
            "object_lazy_declared_relro"
            if kind == 7
            else "object_eager_resolver_declared_relro"
        ),
    )


def _observed(
    held: object,
    *,
    target: int,
    raw: bytes,
) -> RuntimeRelocationWord:
    if target == 0:
        return RuntimeRelocationWord(
            held.object_index,
            held.destination,
            held.destination,
            8,
            held.relocation_sha256,
            held.control_class,
            None,
            0,
            hashlib.sha256(b"\0" * 8).hexdigest(),
            False,
            None,
            None,
            None,
            None,
            None,
        )
    window = raw[target:target + 16]
    return RuntimeRelocationWord(
        held.object_index,
        held.destination,
        held.destination,
        8,
        held.relocation_sha256,
        held.control_class,
        None,
        target,
        hashlib.sha256(target.to_bytes(8, "little")).hexdigest(),
        True,
        0,
        target,
        target,
        len(window),
        hashlib.sha256(window).hexdigest(),
    )


def _fixture(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(binder, "EXPECTED_IFUNC_SITE_COUNT", 1)
    monkeypatch.setattr(binder, "EXPECTED_IRELATIVE_RELOCATION_COUNT", 2)
    monkeypatch.setattr(binder, "EXPECTED_IRELATIVE_SITE_COUNT", 1)
    monkeypatch.setattr(binder, "EXPECTED_CANDIDATE_COUNT", 2)
    monkeypatch.setattr(binder, "EXPECTED_DISPOSITION_COUNT", 3)
    monkeypatch.setattr(binder, "EXPECTED_RUNTIME_ZERO_COUNT", 1)

    raw = bytes(index % 251 for index in range(0x5000))
    ifunc = _held(
        destination=0x100,
        relocation_sha256="a" * 64,
        kind=7,
        control_class="jump_slot",
        symbol_index=3,
        addend=0,
    )
    irelative = _held(
        destination=0x108,
        relocation_sha256="b" * 64,
        kind=37,
        control_class="irelative",
        symbol_index=0,
        addend=0x220,
    )
    zero = _held(
        destination=0x110,
        relocation_sha256="c" * 64,
        kind=37,
        control_class="irelative",
        symbol_index=0,
        addend=0x230,
    )
    ifunc_site = SimpleNamespace(
        site=ObjectRelativeLocation(0, 0x20),
        terminator="call_indirect",
        slot_virtual_address=ifunc.destination,
        relocation_sha256=ifunc.relocation_sha256,
        requester_object_index=0,
        reference_symbol_index=3,
        outcome="ifunc_definition",
    )
    irelative_site = SimpleNamespace(
        site=ObjectRelativeLocation(0, 0x30),
        terminator="jump_indirect",
        slot_virtual_address=irelative.destination,
        relocation_sha256=irelative.relocation_sha256,
        outcome="relocation_addend_unsupported",
    )
    index = SimpleNamespace(object_indexes=(
        _Rows(0x20, 0x30, 0x220, 0x230, 0x300, 0x310),
    ))
    source = SimpleNamespace(
        dispositions=(ifunc_site,),
        _source=SimpleNamespace(
            dispositions=(irelative_site,),
            _relocations=SimpleNamespace(
                relocations=(ifunc, irelative, zero),
            ),
            _index=index,
        ),
    )
    runtime = SimpleNamespace(
        relocations=(
            _observed(ifunc, target=0x300, raw=raw),
            _observed(irelative, target=0x310, raw=raw),
            _observed(zero, target=0, raw=raw),
        ),
        _inputs=SimpleNamespace(
            load_biases=((0, 0),),
            held_bytes=(raw,),
        ),
    )
    definition = ResolvedIfuncDefinition(
        0,
        3,
        "target",
        2,
        "d" * 64,
        None,
        None,
        False,
        0,
        9,
        10,
        0x220,
        "e" * 64,
    )
    return source, runtime, (definition,)


def test_collect_retains_all_rows_and_only_nonzero_site_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, runtime, definitions = _fixture(monkeypatch)

    dispositions, candidates = binder._collect(
        source,
        runtime,
        definitions,
        None,
    )

    assert len(dispositions) == 3
    assert [row.outcome for row in dispositions] == [
        "root_observed_target_candidate",
        "root_observed_target_candidate",
        "runtime_zero",
    ]
    assert [row.family for row in candidates] == [
        "ifunc_definition",
        "irelative_addend",
    ]
    assert dispositions[-1].site is None
    assert dispositions[-1].target is None
    assert candidates[0].resolver == ObjectRelativeLocation(0, 0x220)
    assert candidates[0].target == ObjectRelativeLocation(0, 0x300)
    assert candidates[1].target == ObjectRelativeLocation(0, 0x310)
    assert all(not hasattr(row, "authority_pin_sha256") for row in candidates)


def test_collect_rejects_mid_instruction_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, runtime, definitions = _fixture(monkeypatch)
    first = runtime.relocations[0]
    object.__setattr__(first, "target_virtual_address", 0x301)
    object.__setattr__(first, "runtime_value", 0x301)
    object.__setattr__(first, "target_file_offset", 0x301)

    with pytest.raises(
        binder.RuntimeResolverCandidateError,
        match="exact G6C instruction start",
    ):
        binder._collect(source, runtime, definitions, None)


def test_collect_rejects_zero_value_with_invented_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, runtime, definitions = _fixture(monkeypatch)
    zero = runtime.relocations[-1]
    object.__setattr__(zero, "control_target_required", True)
    object.__setattr__(zero, "target_object_index", 0)

    with pytest.raises(
        binder.RuntimeResolverCandidateError,
        match="invented a target",
    ):
        binder._collect(source, runtime, definitions, None)


def test_collect_rejects_duplicate_irelative_site_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, runtime, definitions = _fixture(monkeypatch)
    source._source.dispositions = (
        source._source.dispositions[0],
        source._source.dispositions[0],
    )

    with pytest.raises(
        binder.RuntimeResolverCandidateError,
        match="multiple sites",
    ):
        binder._collect(source, runtime, definitions, None)


def test_candidate_and_disposition_reject_authority_shape_morphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, runtime, definitions = _fixture(monkeypatch)
    dispositions, candidates = binder._collect(
        source,
        runtime,
        definitions,
        None,
    )
    object.__setattr__(candidates[0], "family", "resolved")
    with pytest.raises(ValueError, match="candidate is malformed"):
        candidates[0].canonical_payload()

    object.__setattr__(dispositions[-1], "target", ObjectRelativeLocation(0, 1))
    with pytest.raises(ValueError, match="disposition is malformed"):
        dispositions[-1].canonical_payload()


class _EqualString(str):
    """Compare like str while retaining an adversarial inexact type."""


def test_public_rows_reject_equality_spoofed_string_subclasses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, runtime, definitions = _fixture(monkeypatch)
    dispositions, candidates = binder._collect(
        source,
        runtime,
        definitions,
        None,
    )
    candidate = candidates[0]
    object.__setattr__(candidate, "family", _EqualString(candidate.family))
    with pytest.raises(ValueError, match="candidate is malformed"):
        candidate.canonical_payload()

    disposition = dispositions[0]
    object.__setattr__(
        disposition,
        "outcome",
        _EqualString(disposition.outcome),
    )
    with pytest.raises(ValueError, match="disposition is malformed"):
        disposition.canonical_payload()


def test_inventory_state_rejects_top_level_equality_spoof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, runtime, definitions = _fixture(monkeypatch)
    dispositions, candidates = binder._collect(
        source,
        runtime,
        definitions,
        None,
    )
    fake_source = SimpleNamespace(boundary_index_sha256="1" * 64)
    fake_runtime = SimpleNamespace(
        seal_sha256="2" * 64,
        control_target_policy_sha256=(
            binder.EXPECTED_RUNTIME_CONTROL_TARGET_POLICY_SHA256
        ),
    )
    fake_plan = SimpleNamespace(plan_sha256="3" * 64)
    fake_root = SimpleNamespace(digest=lambda: "4" * 64)
    fake_environment = SimpleNamespace(digest=lambda: "5" * 64)
    inventory = binder.RuntimeResolverCandidateInventory(
        binder._TOKEN,
        fake_source,
        fake_runtime,
        fake_plan,
        fake_root,
        fake_environment,
        definitions,
        dispositions,
        candidates,
    )
    state = binder._inventory_state_bytes(inventory)
    reminted_candidates = tuple(replace(row) for row in candidates)
    assert reminted_candidates == candidates
    assert all(
        left is not right
        for left, right in zip(reminted_candidates, candidates, strict=True)
    )
    assert not binder._mint_is_current(
        inventory,
        inventory._witness,
        (
            fake_source,
            fake_runtime,
            fake_plan,
            fake_root,
            fake_environment,
            definitions,
            dispositions,
            reminted_candidates,
        ),
        state,
        inventory._canonical_bytes_without_source_revalidation(None),
    )
    original_sources = (
        fake_source,
        fake_runtime,
        fake_plan,
        fake_root,
        fake_environment,
        definitions,
        dispositions,
        candidates,
    )
    captured_wire = inventory._canonical_bytes_without_source_revalidation(None)
    object.__setattr__(inventory, "resolver_causality_bound", True)
    assert not binder._mint_is_current(
        inventory,
        inventory._witness,
        original_sources,
        binder._inventory_state_bytes(inventory),
        captured_wire,
    )
    object.__setattr__(inventory, "resolver_causality_bound", False)
    object.__setattr__(
        inventory,
        "backend",
        _EqualString(inventory.backend),
    )
    with pytest.raises(
        binder.RuntimeResolverCandidateError,
        match="backend has an inexact value",
    ):
        binder._inventory_state_bytes(inventory)


def test_public_binder_types_deadline_and_constructor_fail_closed() -> None:
    with pytest.raises(ValueError, match="finite"):
        binder.bind_runtime_resolver_candidates(  # type: ignore[arg-type]
            object(), object(), object(), object(), object(),
            deadline_monotonic=float("nan"),
        )
    with pytest.raises(binder.RuntimeResolverCandidateError, match="expired"):
        binder.bind_runtime_resolver_candidates(  # type: ignore[arg-type]
            object(), object(), object(), object(), object(),
            deadline_monotonic=0.0,
        )
    with pytest.raises(TypeError, match="binder-minted"):
        binder.RuntimeResolverCandidateInventory(  # type: ignore[call-arg]
            object(), object(), object(), object(), object(), object(), (), (), (),
        )

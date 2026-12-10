"""Contracts for the G6I10O five-row GLOB_DAT family."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import pickle
import time
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_glob_dat_rip_slot_plan as glob
from src.verification.forward_edge_control_relocations import (
    HeldRelocationDisposition,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_nonzero_addend_rip_slot_plan import (
    NonzeroAddendRipSlotDisposition,
    NonzeroAddendRipSlotMonitorPlan,
    RELOCATION_PRESENT_UNSUPPORTED,
)
from src.verification.forward_edge_nonzero_addend_session_bridge import (
    NonzeroAddendFrontierSessionBridge,
)
from src.verification.forward_edge_glob_dat_terminal import (
    GlobDatFrontierSessionBridge,
)
from src.verification.forward_edge_startup_singleton_rule import (
    StartupSingletonFrontierSessionBridge,
)
from src.verification.forward_edge_resolver_rip_frontier_provenance import (
    RETAINED_ABSENT,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
)
from src.verification.forward_edge_runtime_relocations import (
    RuntimeRelocationState,
    RuntimeRelocationWord,
)
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)
from src.verification.forward_edge_startup_relocations import ResolvedSymbol
from src.verification.forward_edge_static_indirect_rules import (
    POLICY_SHA256,
    StaticBoundIndirectCandidate,
    StaticIndirectSiteDisposition,
    StaticIndirectRuleInventory,
)


def _g6i10m_row(
    site: int,
    slot: int,
    sha256: str,
    terminator: str,
    control_class: str = "glob_dat",
    disposition: str = "object_eager_declared_relro",
) -> NonzeroAddendRipSlotDisposition:
    return NonzeroAddendRipSlotDisposition(
        ObjectRelativeLocation(0, site),
        terminator,
        slot,
        RETAINED_ABSENT,
        RELOCATION_PRESENT_UNSUPPORTED,
        1,
        (RETAINED_ABSENT,),
        False,
        sha256,
        6 if control_class == "glob_dat" else 7,
        0,
        control_class,
        disposition,
    )


def _inputs():
    sites = (4_219_508, 4_219_556, 4_219_588, 4_219_620, 4_220_303)
    slots = (5_545_808, 5_545_840, 5_545_880, 5_545_920, 5_545_912)
    names = (
        "__sanitizer_symbolize_set_demangle",
        "__cxa_demangle",
        "__lsan_default_suppressions",
        "__sanitizer_symbolize_set_inline_frames",
        "__libc_start_main",
    )
    relocations = []
    runtime_rows = []
    source_rows = []
    g6e_rows = []
    candidates = []
    for ordinal, (site, slot, name) in enumerate(zip(sites, slots, names, strict=True)):
        supported = ordinal == 4
        digest = f"{ordinal + 1:x}" * 64
        record = f"{ordinal + 6:x}" * 64
        relocations.append(HeldRelocationDisposition(
            object_index=0,
            destination=slot,
            kind=6,
            record_file_offset=0x400 + ordinal * 24,
            width=8,
            encoding="rela",
            source_table="rela",
            symbol_index=ordinal + 1,
            addend=0,
            record_sha256=record,
            relocation_sha256=digest,
            relr_bit_index=None,
            symbol_name=name,
            symbol_kind=2 if supported else 0,
            symbol_bind=1 if supported else 2,
            symbol_version_name="GLIBC_2.34" if supported else None,
            object_bind_now=False,
            in_declared_gnu_relro=True,
            control_class="glob_dat",
            disposition="object_eager_declared_relro",
        ))
        source_rows.append(_g6i10m_row(
            site, slot, digest,
            "call_indirect" if supported else "jump_indirect",
        ))
        target = glob.SUPPORTED_TARGET if supported else None
        g6e_rows.append(StaticIndirectSiteDisposition(
            ObjectRelativeLocation(0, site),
            "call_indirect" if supported else "jump_indirect",
            "memory",
            True,
            slot,
            digest,
            "bound_ordinary_relocation"
            if supported
            else "relocation_symbol_not_ordinary_function",
            target,
        ))
        value = 0x70000000 + target.virtual_address if supported else 0
        raw = value.to_bytes(8, "little")
        runtime_rows.append(RuntimeRelocationWord(
            0,
            slot,
            slot,
            8,
            digest,
            "glob_dat",
            2 if supported else 0,
            value,
            hashlib.sha256(raw).hexdigest(),
            supported,
            3 if supported else None,
            target.virtual_address if supported else None,
            target.virtual_address if supported else None,
            16 if supported else None,
            "e" * 64 if supported else None,
        ))
        if supported:
            symbol = ResolvedSymbol(
                0, ordinal + 1, name, "GLIBC_2.34", None, False,
                3, 9, target.virtual_address, "f" * 64,
            )
            candidates.append(StaticBoundIndirectCandidate(
                ObjectRelativeLocation(0, site),
                "call_indirect",
                target,
                digest,
                POLICY_SHA256,
                symbol,
            ))
    for ordinal in range(10):
        source_rows.append(_g6i10m_row(
            0x500000 + ordinal * 16,
            0x600000 + ordinal * 8,
            "a" * 64,
            "jump_indirect",
            "jump_slot",
            "object_lazy_writable",
        ))

    held = RuntimeHeldObject(0, "/app", "b" * 64, 0x800000, "08:01", 7, 12)
    root_map = RuntimeObjectMap(0x500000, 0x600000, "r--p", 0, "08:01", 7, "/app")
    root = SimpleNamespace(held_objects=(held,), maps=(root_map,))
    runtime = object.__new__(RuntimeRelocationState)
    object.__setattr__(runtime, "_inputs", SimpleNamespace(
        disposition=SimpleNamespace(
            relocations=tuple(relocations),
            objects=(SimpleNamespace(
                object_index=0,
                declared_relro_start=0x549000,
                declared_relro_end=0x54A000,
            ),),
        )
    ))
    object.__setattr__(runtime, "relocations", tuple(runtime_rows))
    object.__setattr__(runtime, "load_biases", ((0, 0), (3, 0x70000000)))
    inventory = object.__new__(RuntimeResolverCandidateInventory)
    object.__setattr__(inventory, "_runtime", runtime)
    object.__setattr__(inventory, "_root_seal", root)
    source = SimpleNamespace(dispositions=tuple(source_rows))
    g6e = SimpleNamespace(
        dispositions=tuple(g6e_rows), candidates=tuple(candidates)
    )
    return source, inventory, g6e


def test_full_family_keeps_one_target_and_four_weak_dead_zeros() -> None:
    source, inventory, g6e = _inputs()

    dispositions, words = glob._derive(source, inventory, g6e)

    assert len(dispositions) == glob.EXPECTED_FAMILY_COUNT == 5
    assert len(words) == 5
    assert sum(row.outcome == glob.SUPPORTED_G6E_ORDINARY_TARGET for row in dispositions) == 1
    assert sum(row.outcome == glob.G6E_UNSUPPORTED for row in dispositions) == 4
    assert sum(word.target == glob.SUPPORTED_TARGET for word in words) == 1
    assert sum(
        word.runtime_value == 0
        and word.target is None
        and word.control_target_required is False
        for word in words
    ) == 4
    supported = next(word for word in words if word.target is not None)
    assert supported.site == glob.SUPPORTED_SITE
    assert supported.slot_virtual_address == glob.SUPPORTED_SLOT


def test_family_rejects_documentation_count_drift_and_targeting_weak_zero() -> None:
    source, inventory, g6e = _inputs()
    source.dispositions = source.dispositions[:-1]
    with pytest.raises(glob.GlobDatRipSlotPlanError, match="lazy sibling count"):
        glob._derive(source, inventory, g6e)

    source, inventory, g6e = _inputs()
    weak = inventory._runtime.relocations[0]
    object.__setattr__(
        inventory._runtime,
        "relocations",
        (RuntimeRelocationWord(
            weak.object_index, weak.destination, weak.runtime_address,
            weak.width, weak.relocation_sha256, weak.control_class,
            weak.symbol_kind, 1, hashlib.sha256((1).to_bytes(8, "little")).hexdigest(),
            False, None, None, None, None, None,
        ), *inventory._runtime.relocations[1:]),
    )
    with pytest.raises(glob.GlobDatRipSlotPlanError, match="weak dead-zero"):
        glob._derive(source, inventory, g6e)


def test_plan_is_factory_minted_and_nonserializable() -> None:
    with pytest.raises(TypeError, match="factory-minted"):
        glob.GlobDatRipSlotPlan(object(), object(), object(), ((), ()), (b"a", b"b"))  # type: ignore[arg-type]

    source, inventory, g6e = _inputs()
    components = glob._derive(source, inventory, g6e)
    result = glob.GlobDatRipSlotPlan(
        glob._TOKEN, source, g6e, components, (b"source", b"g6e")
    )
    assert result._fast_validate()
    assert (result.family_count, result.supported_count,
            result.unsupported_count, result.lazy_sibling_count) == (5, 1, 4, 10)
    assert result.independent_rules_emitted is False
    assert result.target_inference_performed is False
    assert result.every_family_root_word_bound is True
    assert result.weak_undefined_zero_words_bound is True
    assert result.verifier_authority is False
    assert result.non_authoritative is True
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


@pytest.mark.parametrize(
    "bridge_type",
    (
        NonzeroAddendFrontierSessionBridge,
        GlobDatFrontierSessionBridge,
        StartupSingletonFrontierSessionBridge,
    ),
)
def test_private_immediate_binder_requires_exact_current_state(
    monkeypatch: pytest.MonkeyPatch,
    bridge_type: type[object],
) -> None:
    if bridge_type in (
        GlobDatFrontierSessionBridge,
        StartupSingletonFrontierSessionBridge,
    ):
        # Some full-suite import-isolation tests deliberately evict/reload
        # ``src*`` modules. Resolve the exact class used by the binder now.
        module_name, class_name = (
            (
                "src.verification.forward_edge_glob_dat_terminal",
                "GlobDatFrontierSessionBridge",
            )
            if bridge_type is GlobDatFrontierSessionBridge
            else (
                "src.verification.forward_edge_startup_singleton_rule",
                "StartupSingletonFrontierSessionBridge",
            )
        )
        bridge_type = getattr(importlib.import_module(module_name), class_name)
    fixture_source, fixture_inventory, fixture_g6e = _inputs()
    components = glob._derive(fixture_source, fixture_inventory, fixture_g6e)
    g6e = object.__new__(StaticIndirectRuleInventory)
    eager = SimpleNamespace(_source=g6e)
    retained = object.__new__(RuntimeResolverCandidateInventory)
    current = object.__new__(RuntimeResolverCandidateInventory)
    object.__setattr__(retained, "_source", eager)
    object.__setattr__(current, "_source", eager)
    frontier = object()
    bridge = object.__new__(bridge_type)
    object.__setattr__(bridge, "_frontier", frontier)
    object.__setattr__(bridge, "_terminal", SimpleNamespace(_inventory=current))
    source = object.__new__(NonzeroAddendRipSlotMonitorPlan)
    object.__setattr__(source, "_session_bridge", bridge)
    object.__setattr__(source, "_frontier", frontier)
    object.__setattr__(source, "_inventory", current)
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan, "_fast_validate", lambda self: True
    )
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "_state_bytes",
        lambda self, _deadline=None: b"current-g6i10m",
    )
    monkeypatch.setattr(glob, "_retained_inventory", lambda _frontier: retained)
    monkeypatch.setattr(glob, "_g6e_local_state", lambda _source: b"g6e")
    monkeypatch.setattr(glob, "_derive", lambda *_args: components)
    monkeypatch.setattr(glob, "_normalized_words", lambda *_args: (("same",),))

    result = glob._bind_glob_dat_rip_slot_plan_from_validated_g6i10m(
        source, b"current-g6i10m"
    )
    assert result._source is source
    assert result._g6e is g6e
    assert result._fast_validate()

    with pytest.raises(
        glob.GlobDatRipSlotPlanError,
        match="stale or lacks",
    ):
        glob._bind_glob_dat_rip_slot_plan_from_validated_g6i10m(
            source, b"stale-g6i10m"
        )


def _public_binder_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    NonzeroAddendRipSlotMonitorPlan,
    RuntimeResolverCandidateInventory,
    RuntimeResolverCandidateInventory,
    StaticIndirectRuleInventory,
    list[tuple[str, object]],
]:
    fixture_source, _fixture_inventory, fixture_g6e = _inputs()
    components = glob._derive(fixture_source, _fixture_inventory, fixture_g6e)
    g6e = object.__new__(StaticIndirectRuleInventory)
    eager = SimpleNamespace(_source=g6e)
    retained = object.__new__(RuntimeResolverCandidateInventory)
    current = object.__new__(RuntimeResolverCandidateInventory)
    object.__setattr__(retained, "_source", eager)
    object.__setattr__(current, "_source", eager)
    frontier = object()
    bridge = object.__new__(NonzeroAddendFrontierSessionBridge)
    object.__setattr__(bridge, "_frontier", frontier)
    object.__setattr__(bridge, "_terminal", SimpleNamespace(_inventory=current))
    source = object.__new__(NonzeroAddendRipSlotMonitorPlan)
    object.__setattr__(source, "_session_bridge", bridge)
    object.__setattr__(source, "_frontier", frontier)
    object.__setattr__(source, "_inventory", current)
    calls: list[tuple[str, object]] = []

    def source_canonical(
        self: NonzeroAddendRipSlotMonitorPlan,
        deadline: float | None = None,
    ) -> bytes:
        assert self is source
        calls.append(("source", deadline))
        return b"source-deep"

    def inventory_canonical(
        self: RuntimeResolverCandidateInventory,
        deadline: float | None = None,
    ) -> bytes:
        calls.append(("retained" if self is retained else "current", deadline))
        return b"inventory-deep"

    def g6e_canonical(
        self: StaticIndirectRuleInventory,
        deadline: float | None = None,
    ) -> bytes:
        assert self is g6e
        calls.append(("g6e", deadline))
        return b"g6e-deep"

    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan, "canonical_bytes", source_canonical
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory, "canonical_bytes", inventory_canonical
    )
    monkeypatch.setattr(StaticIndirectRuleInventory, "canonical_bytes", g6e_canonical)
    monkeypatch.setattr(glob, "_retained_inventory", lambda _frontier: retained)
    monkeypatch.setattr(glob, "_g6e_local_state", lambda _source: b"g6e-local")
    monkeypatch.setattr(glob, "_derive", lambda *_args: components)
    monkeypatch.setattr(glob, "_normalized_words", lambda *_args: (("same",),))
    return source, retained, current, g6e, calls


def test_public_binder_deep_validates_exact_lineage_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _retained, _current, g6e, calls = _public_binder_inputs(monkeypatch)
    deadline = time.monotonic() + 60.0

    result = glob.bind_glob_dat_rip_slot_plan(
        source,
        deadline_monotonic=deadline,
    )

    assert type(result) is glob.GlobDatRipSlotPlan
    assert result._source is source
    assert result._g6e is g6e
    assert result._fast_validate()
    assert calls == [
        ("source", deadline),
        ("retained", deadline),
        ("current", deadline),
        ("g6e", deadline),
        ("source", deadline),
        ("g6e", deadline),
    ]
    assert "bind_glob_dat_rip_slot_plan" in glob.__all__

    with pytest.raises(TypeError, match="exact G6I10M"):
        glob.bind_glob_dat_rip_slot_plan(SimpleNamespace())  # type: ignore[arg-type]


def test_public_binder_snapshot_returns_final_canonical_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _retained, _current, _g6e, calls = _public_binder_inputs(monkeypatch)
    deadline = time.monotonic() + 60.0

    result, publication = (
        glob.bind_glob_dat_rip_slot_plan_with_canonical_bytes(
            source,
            deadline_monotonic=deadline,
        )
    )

    assert type(result) is glob.GlobDatRipSlotPlan
    assert publication == result._state_bytes()
    assert calls == [
        ("source", deadline),
        ("retained", deadline),
        ("current", deadline),
        ("g6e", deadline),
        ("source", deadline),
        ("g6e", deadline),
    ]
    assert "bind_glob_dat_rip_slot_plan_with_canonical_bytes" in glob.__all__
    assert tuple(
        inspect.signature(
            glob.bind_glob_dat_rip_slot_plan_with_canonical_bytes
        ).parameters
    ) == ("source", "deadline_monotonic")


def test_public_binder_rejects_stale_source_and_cross_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, retained, _current, _g6e, _calls = _public_binder_inputs(monkeypatch)

    def stale_source(
        _self: NonzeroAddendRipSlotMonitorPlan,
        _deadline: float | None = None,
    ) -> bytes:
        raise glob.GlobDatRipSlotPlanError("stale G6I10M")

    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan, "canonical_bytes", stale_source
    )
    with pytest.raises(glob.GlobDatRipSlotPlanError, match="stale G6I10M"):
        glob.bind_glob_dat_rip_slot_plan(source)

    source, retained, _current, _g6e, _calls = _public_binder_inputs(monkeypatch)
    object.__setattr__(
        retained,
        "_source",
        SimpleNamespace(_source=object.__new__(StaticIndirectRuleInventory)),
    )
    with pytest.raises(
        glob.GlobDatRipSlotPlanError,
        match="session identities differ",
    ):
        glob.bind_glob_dat_rip_slot_plan(source)


def test_public_binder_rejects_retained_current_parity_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, retained, _current, _g6e, _calls = _public_binder_inputs(monkeypatch)
    monkeypatch.setattr(
        glob,
        "_normalized_words",
        lambda _words, inventory: (
            ("retained",) if inventory is retained else ("current",)
        ),
    )

    with pytest.raises(
        glob.GlobDatRipSlotPlanError,
        match="run-A/run-B semantics differ",
    ):
        glob.bind_glob_dat_rip_slot_plan(source)


def test_public_binder_rejects_expired_deadline_before_source_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _retained, _current, _g6e, calls = _public_binder_inputs(monkeypatch)

    with pytest.raises(glob.GlobDatRipSlotPlanError, match="deadline expired"):
        glob.bind_glob_dat_rip_slot_plan(
            source,
            deadline_monotonic=time.monotonic() - 1.0,
        )

    assert calls == []

"""Adversarial held control-relocation disposition tests."""

from __future__ import annotations

from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_control_relocations as control
from src.verification import forward_edge_startup_relocations as relocation
from src.verification.forward_edge_control_relocations import (
    ControlRelocationDispositionManifest,
    ControlRelocationError,
    inventory_control_relocations,
    inventory_reserved_pltgot_words,
)
from src.verification.forward_edge_live_object_policy import (
    make_phase1d4_safe_fixture_live_object_policy,
    make_phase1d5_eager_safe_fixture_live_object_policy,
)
from src.verification.forward_edge_startup_relocations import (
    resolve_startup_relocations,
)
from src.verification.forward_edge_startup_roots import extract_startup_roots
from tests.test_forward_edge_startup_relocations import (
    _add_dynamic_tags,
    _portable_startup,
    _set_dynamic_value,
)


PINNED_APP = Path("/tmp/cmodels-d8i-inspect/app")


def _control_fixture(
    *,
    bind_now: bool = True,
    pltgot_offset: int = 0x1040,
    duplicate_pltgot: bool = False,
):
    def mutate(raw: bytes) -> bytes:
        data = bytearray(raw)
        data.extend(b"\0" * 0x100)
        base = 0x400000
        # Add one writable BSS PT_LOAD plus a bounded GNU_RELRO prefix.
        struct.pack_into("<H", data, 56, 5)
        struct.pack_into(
            "<IIQQQQQQ",
            data,
            64 + 3 * 56,
            1,
            6,
            0x1000,
            base + 0x1000,
            base + 0x1000,
            0x100,
            0x100,
            0x1000,
        )
        struct.pack_into(
            "<IIQQQQQQ",
            data,
            64 + 4 * 56,
            control._PT_GNU_RELRO,
            4,
            0x1000,
            base + 0x1000,
            base + 0x1000,
            0,
            0x10,
            1,
        )
        rows = (
            (base + 0x1008, relocation._R_X86_64_IRELATIVE, base + 0x900),
            (
                base + 0x1010,
                (1 << 32) | relocation._R_X86_64_GLOB_DAT,
                0,
            ),
        )
        for ordinal, row in enumerate(rows):
            struct.pack_into("<QQq", data, 0x600 + ordinal * 24, *row)
        struct.pack_into(
            "<QQq",
            data,
            0x650,
            base + 0x1000,
            (1 << 32) | relocation._R_X86_64_JUMP_SLOT,
            0,
        )
        strings = b"\0func\0"
        data[0x400 : 0x400 + len(strings)] = strings
        struct.pack_into("<IBBHQQ", data, 0x500 + 24, 1, 0x12, 0, 0, 0, 0)
        struct.pack_into("<IIIII", data, 0x580, 1, 2, 1, 0, 0)
        data = bytearray(
            _set_dynamic_value(
                bytes(data), relocation._DT_STRSZ, len(strings)
            )
        )
        tags = (
            (control._DT_PLTGOT, base + pltgot_offset),
            (relocation._DT_RELA, base + 0x600),
            (relocation._DT_RELASZ, len(rows) * 24),
            (relocation._DT_RELAENT, 24),
            (relocation._DT_JMPREL, base + 0x650),
            (relocation._DT_PLTRELSZ, 24),
            (relocation._DT_PLTREL, relocation._DT_RELA),
        )
        if duplicate_pltgot:
            tags += ((control._DT_PLTGOT, base + pltgot_offset),)
        if bind_now:
            tags += ((control._DT_FLAGS_1, control._DF_1_NOW),)
        return _add_dynamic_tags(bytes(data), tags)

    return resolve_startup_relocations(_portable_startup(mutate))


def _pinned_source(*, eager: bool = False):
    policy = (
        make_phase1d5_eager_safe_fixture_live_object_policy()
        if eager
        else make_phase1d4_safe_fixture_live_object_policy()
    )
    if not PINNED_APP.is_file():
        pytest.skip("pinned D8I safe-fixture app is unavailable")
    held = (PINNED_APP.read_bytes(),) + tuple(
        Path(item.canonical_path).read_bytes()
        for item in policy.manifest.objects[1:]
    )
    if any(
        len(raw) != item.size or relocation._sha(raw) != item.sha256
        for raw, item in zip(held, policy.manifest.objects, strict=True)
    ):
        pytest.skip("host objects differ from the pinned D8I closure")
    return resolve_startup_relocations(
        extract_startup_roots(policy.manifest, held)
    )


def test_portable_inventory_classifies_relro_and_writable_rows() -> None:
    result = inventory_control_relocations(_control_fixture())

    assert result.relocation_count == 3
    assert result.jump_slot_count == 1
    assert result.irelative_count == 1
    assert result.glob_dat_count == 1
    assert result.object_lazy_capable_jump_slot_count == 0
    assert result.dynamic_relocation_rows_complete is True
    assert [item.disposition for item in result.relocations] == [
        "object_eager_declared_relro",
        "object_eager_resolver_declared_relro",
        "object_eager_writable",
    ]
    assert result.objects[0].object_bind_now is True
    assert result.objects[0].declared_relro_start == 0x401000
    assert result.objects[0].declared_relro_end == 0x401010


def test_reserved_pltgot_inventory_is_exact_and_disjoint() -> None:
    result = inventory_control_relocations(_control_fixture())
    words = inventory_reserved_pltgot_words(result)

    assert [(row.object_index, row.slot_index, row.destination) for row in words] == [
        (0, 0, 0x401040),
        (0, 1, 0x401048),
        (0, 2, 0x401050),
    ]
    assert all(row.width == 8 for row in words)
    assert all(row.held_value == 0 for row in words)
    assert len({row.held_value_sha256 for row in words}) == 1


@pytest.mark.parametrize(
    ("fixture_kwargs", "message"),
    (
        ({"duplicate_pltgot": True}, "ambiguous"),
        ({"pltgot_offset": 0x1008}, "overlaps"),
        ({"pltgot_offset": 0x2000}, "writable PT_LOAD"),
    ),
)
def test_reserved_pltgot_inventory_rejects_ambiguous_or_unsafe_spans(
    fixture_kwargs: dict[str, bool | int],
    message: str,
) -> None:
    result = inventory_control_relocations(_control_fixture(**fixture_kwargs))

    with pytest.raises(ControlRelocationError, match=message):
        inventory_reserved_pltgot_words(result)


def test_portable_inventory_exposes_object_lazy_jump_slot_blocker() -> None:
    result = inventory_control_relocations(_control_fixture(bind_now=False))
    jump = next(
        item for item in result.relocations if item.control_class == "jump_slot"
    )

    assert jump.disposition == "object_lazy_declared_relro"
    assert result.object_lazy_capable_jump_slot_count == 1
    assert result.runtime_state_bound is False
    assert result.global_relocations_complete is False
    assert result.ifunc_results_bound is False
    assert result.got_runtime_state_bound is False
    assert result.complete_decoder_graph is False
    assert result.live_collector_provenance_bound is False
    assert result.runtime_history_bound is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.non_authoritative is True


def test_eager_inventory_preserves_held_lazy_capability_and_remints_seal() -> None:
    historical = inventory_control_relocations(_pinned_source())
    eager = inventory_control_relocations(_pinned_source(eager=True))

    assert historical.digest() == (
        "fcd7f238c180252a8ea4ff0ff370a2a91e69eea09f5f0bd5c156b8c58bb454a9"
    )
    assert eager.digest() == (
        "497df4c4042099da34c234a386121376c12a23348e075da0d488d5e77aa1be98"
    )
    assert eager.object_closure_sha256 != historical.object_closure_sha256
    assert eager.objects == historical.objects
    assert eager.relocations == historical.relocations
    assert eager.relocation_count == historical.relocation_count == 1_389
    assert eager.object_lazy_capable_jump_slot_count == 92
    assert eager.runtime_state_bound is False
    assert eager.verifier_authority is False
    assert eager.rollout_authority is False
    assert eager.non_authoritative is True


def test_inventory_is_deterministic_frozen_and_rebuilt_on_use() -> None:
    source = _control_fixture()
    source_digest = source.digest()
    source_bytes = source.canonical_bytes()
    first = inventory_control_relocations(source)
    second = inventory_control_relocations(source)

    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.digest() == second.digest()
    assert source.digest() == source_digest
    assert source.canonical_bytes() == source_bytes
    with pytest.raises(FrozenInstanceError):
        first.object_lazy_capable_jump_slot_count = 4  # type: ignore[misc]
    object.__setattr__(first.relocations[0], "destination", 0x401008)
    with pytest.raises(ControlRelocationError, match="held-byte rebuild"):
        first.canonical_bytes()

    first = inventory_control_relocations(source)
    object.__setattr__(first.objects[0], "jump_slot_count", True)
    with pytest.raises(ControlRelocationError, match="held-byte rebuild"):
        first.canonical_bytes()

    first = inventory_control_relocations(source)
    object.__setattr__(first.relocations[0], "object_bind_now", 1)
    with pytest.raises(ControlRelocationError, match="held-byte rebuild"):
        first.canonical_bytes()

    first = inventory_control_relocations(source)
    object.__setattr__(first, "jump_slot_count", True)
    with pytest.raises(ControlRelocationError, match="aggregate counts"):
        first.canonical_bytes()

    first = inventory_control_relocations(source)
    object.__setattr__(first, "relocation_count", 3.0)
    with pytest.raises(ControlRelocationError, match="aggregate counts"):
        first.canonical_bytes()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("runtime_state_bound", True),
        ("global_relocations_complete", True),
        ("got_runtime_state_bound", 0),
        ("verifier_authority", True),
        ("schema_version", True),
    ],
)
def test_authority_and_schema_mutations_fail_closed(
    field: str,
    value: object,
) -> None:
    result = inventory_control_relocations(_control_fixture())
    object.__setattr__(result, field, value)
    with pytest.raises(ControlRelocationError, match="provenance|authority"):
        result.canonical_bytes()


def test_constructor_and_pickle_cannot_mint_authority() -> None:
    result = inventory_control_relocations(_control_fixture())
    with pytest.raises(TypeError, match="disposition-minted"):
        ControlRelocationDispositionManifest(
            object(),
            source=result._source,
            objects=result.objects,
            relocations=result.relocations,
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        result.__reduce_ex__(4)


def test_unknown_width_duplicate_destination_and_nonwritable_target_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _control_fixture()
    original = control._ElfView.relocations

    def unknown(self):
        rows = list(original(self))
        if self.index == 0 and rows:
            object.__setattr__(rows[0], "kind", 5)
        return tuple(rows)

    monkeypatch.setattr(control._ElfView, "relocations", unknown)
    with pytest.raises(ControlRelocationError, match="unsupported width"):
        inventory_control_relocations(source)

    monkeypatch.setattr(control._ElfView, "relocations", original)
    source = _control_fixture()

    def duplicate(self):
        rows = list(original(self))
        if self.index == 0:
            object.__setattr__(rows[1], "destination", rows[0].destination)
        return tuple(rows)

    monkeypatch.setattr(control._ElfView, "relocations", duplicate)
    with pytest.raises(ControlRelocationError, match="writer spans overlap"):
        inventory_control_relocations(source)

    monkeypatch.setattr(control._ElfView, "relocations", original)
    source = _control_fixture()

    def overlap(self):
        rows = list(original(self))
        if self.index == 0:
            object.__setattr__(rows[1], "destination", rows[0].destination + 4)
        return tuple(rows)

    monkeypatch.setattr(control._ElfView, "relocations", overlap)
    with pytest.raises(ControlRelocationError, match="writer spans overlap"):
        inventory_control_relocations(source)

    monkeypatch.setattr(control._ElfView, "relocations", original)
    source = _control_fixture()

    def text_target(self):
        rows = list(original(self))
        if self.index == 0:
            object.__setattr__(rows[0], "destination", 0x400900)
        return tuple(rows)

    monkeypatch.setattr(control._ElfView, "relocations", text_target)
    with pytest.raises(ControlRelocationError, match="writable PT_LOAD"):
        inventory_control_relocations(source)


def test_control_rows_require_canonical_source_table_symbol_and_resolver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _control_fixture()
    original = control._ElfView.relocations

    def wrong_table(self):
        rows = list(original(self))
        if self.index == 0:
            jump = next(
                row
                for row in rows
                if row.kind == relocation._R_X86_64_JUMP_SLOT
            )
            ordinary = next(
                row
                for row in rows
                if row.kind == relocation._R_X86_64_IRELATIVE
            )
            object.__setattr__(jump, "record_file_offset", ordinary.record_file_offset)
        return tuple(rows)

    monkeypatch.setattr(control._ElfView, "relocations", wrong_table)
    with pytest.raises(ControlRelocationError, match="JUMP_SLOT.*DT_JMPREL"):
        inventory_control_relocations(source)

    monkeypatch.setattr(control._ElfView, "relocations", original)
    source = _control_fixture()

    def zero_symbol(self):
        rows = list(original(self))
        if self.index == 0:
            jump = next(
                row
                for row in rows
                if row.kind == relocation._R_X86_64_JUMP_SLOT
            )
            object.__setattr__(jump, "symbol_index", 0)
        return tuple(rows)

    monkeypatch.setattr(control._ElfView, "relocations", zero_symbol)
    with pytest.raises(ControlRelocationError, match="symbol-backed"):
        inventory_control_relocations(source)

    monkeypatch.setattr(control._ElfView, "relocations", original)
    source = _control_fixture()

    def zero_resolver(self):
        rows = list(original(self))
        if self.index == 0:
            resolver = next(
                row
                for row in rows
                if row.kind == relocation._R_X86_64_IRELATIVE
            )
            object.__setattr__(resolver, "addend", 0)
        return tuple(rows)

    monkeypatch.setattr(control._ElfView, "relocations", zero_resolver)
    with pytest.raises(ControlRelocationError, match="resolver row is malformed"):
        inventory_control_relocations(source)


def test_declared_relro_requires_one_containing_writable_load() -> None:
    source = _control_fixture()
    raw = source._startup._held_elf_bytes[0]
    too_short = SimpleNamespace(
        flags=control._PF_W,
        address=0x401000,
        memory_size=8,
        offset=0x1000,
        file_size=0,
    )
    with pytest.raises(ControlRelocationError, match="writable PT_LOAD"):
        control._declared_relro_span(raw, (too_short,))

    full = SimpleNamespace(
        flags=control._PF_W,
        address=0x401000,
        memory_size=0x100,
        offset=0x1000,
        file_size=0,
    )
    with pytest.raises(ControlRelocationError, match="writable PT_LOAD"):
        control._declared_relro_span(raw, (full, full))


def test_canonical_encoder_enforces_incremental_byte_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(control, "_MAX_CANONICAL_BYTES", 16)
    with pytest.raises(ControlRelocationError, match="hard byte capacity"):
        control._canonical_bytes({"value": "x" * 1_000_000})


def test_pinned_five_object_disposition_counts_and_digest() -> None:
    result = inventory_control_relocations(_pinned_source())

    assert result.digest() == (
        "fcd7f238c180252a8ea4ff0ff370a2a91e69eea09f5f0bd5c156b8c58bb454a9"
    )
    assert (
        result.relocation_count,
        result.jump_slot_count,
        result.irelative_count,
        result.glob_dat_count,
        result.object_lazy_capable_jump_slot_count,
        result.defined_ifunc_count,
    ) == (1389, 118, 68, 91, 92, 148)
    assert [item.relocation_count for item in result.objects] == [49, 14, 44, 1214, 68]
    assert [
        item.object_lazy_capable_jump_slot_count for item in result.objects
    ] == [35, 0, 0, 0, 57]
    assert Counter(
        item.disposition
        for item in result.relocations
        if item.control_class in {"jump_slot", "irelative", "glob_dat"}
    ) == {
        "object_eager_declared_relro": 117,
        "object_eager_resolver_declared_relro": 68,
        "object_lazy_writable": 92,
    }

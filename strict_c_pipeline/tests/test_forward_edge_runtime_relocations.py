"""Adversarial root-stopped runtime relocation binding tests."""

from __future__ import annotations

import hashlib
import json
import time

import pytest

from src.verification import forward_edge_runtime_relocations as runtime_relocations
from src.verification.forward_edge_control_relocations import (
    ControlRelocationDispositionManifest,
    inventory_control_relocations,
    inventory_reserved_pltgot_words,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
    validate_runtime_object_bijection,
)
from src.verification.forward_edge_runtime_relocations import (
    BACKEND,
    RuntimeRelocationError,
    RuntimeRelocationState,
    bind_runtime_relocation_state,
)
from tests.test_forward_edge_control_relocations import _control_fixture
from tests.test_forward_edge_runtime_object_bijection import (
    kernel_policy,
    vdso_map,
    vsyscall_map,
)


def _runtime_inputs(
    *,
    snapshot_pid: int = 123,
    snapshot_start_time_ticks: int = 456,
    snapshot_sha256: str = "a" * 64,
):
    disposition = inventory_control_relocations(_control_fixture())
    manifest = disposition._source._startup._object_manifest
    held = tuple(
        RuntimeHeldObject(
            index,
            item.canonical_path,
            item.sha256,
            item.size,
            "08:01",
            101 + index,
            10 + index,
        )
        for index, item in enumerate(manifest.objects)
    )
    expected_live = hashlib.sha256(b"portable executable map").hexdigest()
    maps = (
        RuntimeObjectMap(
            0x400000,
            0x401000,
            "r-xp",
            0,
            held[0].device,
            held[0].inode,
            held[0].canonical_path,
            30,
            held[0].device,
            held[0].inode,
            held[0].size,
            held[0].sha256,
            expected_live,
            expected_live,
        ),
        RuntimeObjectMap(
            0x70000000,
            0x70001000,
            "r-xp",
            0,
            held[1].device,
            held[1].inode,
            held[1].canonical_path,
            31,
            held[1].device,
            held[1].inode,
            held[1].size,
            held[1].sha256,
            expected_live,
            expected_live,
        ),
        vdso_map(),
        vsyscall_map(),
    )
    policy = kernel_policy()
    seal = validate_runtime_object_bijection(
        manifest,
        held,
        maps,
        (),
        expected_closure_sha256=manifest.digest(),
        expected_kernel_policy_sha256=policy.digest(),
        kernel_policy=policy,
        snapshot_pid=snapshot_pid,
        snapshot_start_time_ticks=snapshot_start_time_ticks,
        snapshot_sha256=snapshot_sha256,
    )
    values: dict[int, int] = {}
    for row in disposition.relocations:
        values[row.destination] = (
            0x400900
            if row.control_class in {"jump_slot", "irelative", "glob_dat"}
            else 0x1234
        )
    for ordinal, row in enumerate(inventory_reserved_pltgot_words(disposition)):
        values[row.destination] = 0x70000900 + ordinal
    memory: dict[int, int] = {}
    for address, value in values.items():
        for offset, byte in enumerate(value.to_bytes(8, "little")):
            memory[address + offset] = byte
    return disposition, seal, memory


def _reader(memory: dict[int, int]):
    calls: list[tuple[int, int]] = []

    def read(address: int, size: int) -> bytes:
        calls.append((address, size))
        return bytes(memory[address + offset] for offset in range(size))

    return read, calls


def _bind() -> tuple[RuntimeRelocationState, list[tuple[int, int]]]:
    disposition, seal, memory = _runtime_inputs()
    read, calls = _reader(memory)
    result = bind_runtime_relocation_state(
        disposition,
        seal,
        read,
        expected_disposition_sha256=disposition.digest(),
        expected_relocation_count=3,
        expected_reserved_pltgot_word_count=3,
        deadline_monotonic=time.monotonic() + 10,
    )
    return result, calls


def test_bind_captures_every_word_twice_with_batched_reads() -> None:
    result, calls = _bind()

    assert result.backend == BACKEND
    assert result.relocation_count == 3
    assert result.reserved_pltgot_word_count == 3
    assert result.control_target_count == 3
    assert len(result.control_target_policy_sha256) == 64
    assert len(result.reserved_pltgot_policy_sha256) == 64
    assert result.before_observation_sha256 == result.root_observation_sha256
    assert result.root_observations_equal is True
    assert result.read_call_count == len(calls) == 4
    assert result.observed_byte_count == 96
    assert {row.target_object_index for row in result.relocations} == {0}
    assert {row.target_virtual_address for row in result.relocations} == {
        0x400900
    }
    assert all(row.target_window_size == 16 for row in result.relocations)
    assert result.runtime_state_bound is True
    assert result.global_relocations_complete is True
    assert result.ifunc_results_bound is True
    assert result.got_runtime_state_bound is True
    assert result.reserved_pltgot_words_bound is True
    assert result.runtime_control_targets_bound is True
    assert result.complete_decoder_graph is False
    assert result.runtime_history_bound is False
    assert result.live_collector_provenance_bound is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.non_authoritative is True
    raw = result.canonical_bytes()
    assert result.digest() == result.seal_sha256 == (
        "20477509932b5ce24df56e8864ddb8d77c209628022bf266b649f29424b25047"
    )
    assert len(raw) == 2926
    assert hashlib.sha256(raw).hexdigest() == (
        "6edc7a22835a8528678bc6aad16b931bc40839f1e77b6d230f19b5df00802479"
    )


def test_bind_validates_each_retained_source_only_at_entry_and_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disposition, seal, memory = _runtime_inputs()
    expected_disposition_sha256 = disposition.digest()
    read, _calls = _reader(memory)
    calls = {"disposition": 0, "runtime_seal": 0}
    original_disposition = ControlRelocationDispositionManifest.canonical_bytes
    original_runtime_seal = RuntimeObjectSeal.canonical_bytes

    def counted_disposition(
        self: ControlRelocationDispositionManifest,
    ) -> bytes:
        calls["disposition"] += 1
        return original_disposition(self)

    def counted_runtime_seal(self: RuntimeObjectSeal) -> bytes:
        calls["runtime_seal"] += 1
        return original_runtime_seal(self)

    monkeypatch.setattr(
        ControlRelocationDispositionManifest,
        "canonical_bytes",
        counted_disposition,
    )
    monkeypatch.setattr(
        RuntimeObjectSeal,
        "canonical_bytes",
        counted_runtime_seal,
    )
    result = bind_runtime_relocation_state(
        disposition,
        seal,
        read,
        expected_disposition_sha256=expected_disposition_sha256,
        expected_relocation_count=3,
        expected_reserved_pltgot_word_count=3,
        deadline_monotonic=time.monotonic() + 10,
    )

    assert calls == {"disposition": 2, "runtime_seal": 2}
    result.canonical_bytes()
    assert calls == {"disposition": 3, "runtime_seal": 3}


def test_bind_rejects_source_change_at_final_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disposition, seal, memory = _runtime_inputs()
    expected_disposition_sha256 = disposition.digest()
    read, _calls = _reader(memory)
    original = ControlRelocationDispositionManifest.canonical_bytes
    calls = 0

    def changed_on_exit(
        self: ControlRelocationDispositionManifest,
    ) -> bytes:
        nonlocal calls
        calls += 1
        raw = original(self)
        return raw if calls == 1 else raw + b" "

    monkeypatch.setattr(
        ControlRelocationDispositionManifest,
        "canonical_bytes",
        changed_on_exit,
    )
    with pytest.raises(RuntimeRelocationError, match="sources changed"):
        bind_runtime_relocation_state(
            disposition,
            seal,
            read,
            expected_disposition_sha256=expected_disposition_sha256,
            expected_relocation_count=3,
            expected_reserved_pltgot_word_count=3,
            deadline_monotonic=time.monotonic() + 10,
        )
    assert calls == 2


def test_deadline_covers_final_result_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disposition, seal, memory = _runtime_inputs()
    expected_disposition_sha256 = disposition.digest()
    read, _calls = _reader(memory)
    clock = {"now": 0.0}
    original_init = RuntimeRelocationState.__init__

    def finish_after_deadline(self: RuntimeRelocationState, *args, **kwargs) -> None:
        original_init(self, *args, **kwargs)
        clock["now"] = 101.0

    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(RuntimeRelocationState, "__init__", finish_after_deadline)
    with pytest.raises(RuntimeRelocationError, match="after result construction"):
        runtime_relocations.bind_runtime_relocation_state(
            disposition,
            seal,
            read,
            expected_disposition_sha256=expected_disposition_sha256,
            expected_relocation_count=3,
            expected_reserved_pltgot_word_count=3,
            deadline_monotonic=100.0,
        )


def test_normalized_policy_digests_ignore_snapshot_identity() -> None:
    result, _calls = _bind()
    disposition, seal, _memory = _runtime_inputs()
    shifted_disposition, shifted_seal, shifted_memory = _runtime_inputs(
        snapshot_pid=seal.snapshot_pid + 1,
        snapshot_start_time_ticks=seal.snapshot_start_time_ticks + 1,
        snapshot_sha256="b" * 64,
    )
    read, _calls = _reader(shifted_memory)

    shifted = bind_runtime_relocation_state(
        shifted_disposition,
        shifted_seal,
        read,
        expected_disposition_sha256=disposition.digest(),
        expected_relocation_count=3,
        expected_reserved_pltgot_word_count=3,
        deadline_monotonic=time.monotonic() + 10,
    )

    assert shifted.seal_sha256 != result.seal_sha256
    assert (
        shifted.control_target_policy_sha256
        == result.control_target_policy_sha256
    )
    assert (
        shifted.reserved_pltgot_policy_sha256
        == result.reserved_pltgot_policy_sha256
    )


def test_second_root_pass_morph_fails_closed() -> None:
    disposition, seal, memory = _runtime_inputs()
    seen: dict[int, int] = {}

    def read(address: int, size: int) -> bytes:
        seen[address] = seen.get(address, 0) + 1
        raw = bytes(memory[address + offset] for offset in range(size))
        return (
            bytes((raw[0] ^ 1,)) + raw[1:]
            if seen[address] == 2
            else raw
        )

    with pytest.raises(RuntimeRelocationError, match="morphed"):
        bind_runtime_relocation_state(
            disposition,
            seal,
            read,
            expected_disposition_sha256=disposition.digest(),
            expected_relocation_count=3,
            expected_reserved_pltgot_word_count=3,
            deadline_monotonic=time.monotonic() + 10,
        )


def test_control_value_outside_held_executable_maps_fails_closed() -> None:
    disposition, seal, memory = _runtime_inputs()
    first = disposition.relocations[0]
    for offset, byte in enumerate((1).to_bytes(8, "little")):
        memory[first.destination + offset] = byte
    read, _calls = _reader(memory)

    with pytest.raises(RuntimeRelocationError, match="executable target"):
        bind_runtime_relocation_state(
            disposition,
            seal,
            read,
            expected_disposition_sha256=disposition.digest(),
            expected_relocation_count=3,
            expected_reserved_pltgot_word_count=3,
            deadline_monotonic=time.monotonic() + 10,
        )


def test_zero_control_value_is_bound_as_absent_not_invented_as_target() -> None:
    disposition, seal, memory = _runtime_inputs()
    first = disposition.relocations[0]
    for offset, byte in enumerate((0).to_bytes(8, "little")):
        memory[first.destination + offset] = byte
    read, _calls = _reader(memory)

    result = bind_runtime_relocation_state(
        disposition,
        seal,
        read,
        expected_disposition_sha256=disposition.digest(),
        expected_relocation_count=3,
        expected_reserved_pltgot_word_count=3,
        deadline_monotonic=time.monotonic() + 10,
    )

    observed = next(
        row
        for row in result.relocations
        if row.relocation_sha256 == first.relocation_sha256
    )
    assert observed.runtime_value == 0
    assert observed.control_target_required is False
    assert observed.target_object_index is None
    assert result.control_target_count == 2
    assert result.zero_control_value_count == 1
    assert result.runtime_control_targets_bound is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("runtime_state_bound", False),
        ("complete_decoder_graph", True),
        ("verifier_authority", True),
        ("root_observations_equal", 1),
        ("relocation_count", True),
        ("read_call_count", 3),
        ("control_target_policy_sha256", "0" * 64),
        ("reserved_pltgot_policy_sha256", "0" * 64),
    ],
)
def test_flag_and_count_mutations_fail_closed(field: str, value: object) -> None:
    result, _calls = _bind()
    object.__setattr__(result, field, value)
    with pytest.raises(RuntimeRelocationError, match="stale|differs"):
        result.canonical_bytes()


def test_row_and_input_cross_splices_fail_closed() -> None:
    result, _calls = _bind()
    object.__setattr__(result.relocations[0], "runtime_value", 7)
    with pytest.raises(
        RuntimeRelocationError,
        match="live inputs|mint witness is stale",
    ):
        result.canonical_bytes()

    disposition, seal, memory = _runtime_inputs()
    read, _calls = _reader(memory)
    with pytest.raises(RuntimeRelocationError, match="exact pin"):
        bind_runtime_relocation_state(
            disposition,
            seal,
            read,
            expected_disposition_sha256="f" * 64,
            expected_relocation_count=3,
            expected_reserved_pltgot_word_count=3,
            deadline_monotonic=time.monotonic() + 10,
        )


@pytest.mark.parametrize("source_name", ["disposition", "runtime_seal"])
def test_retained_source_proxy_replacement_fails_closed(
    source_name: str,
) -> None:
    result, _calls = _bind()
    original = getattr(result._inputs, source_name)

    class Proxy:
        def canonical_bytes(self) -> bytes:
            return original.canonical_bytes()

        def __getattr__(self, name: str) -> object:
            return getattr(original, name)

    object.__setattr__(result._inputs, source_name, Proxy())
    with pytest.raises(
        RuntimeRelocationError,
        match="inexact types|mint witness is stale",
    ):
        result.canonical_bytes()


def test_coherent_post_mint_state_replacement_fails_closed() -> None:
    result, _calls = _bind()
    replacement, _replacement_calls = _bind()
    assert replacement.canonical_bytes() == result.canonical_bytes()

    for name in (
        "_inputs",
        "_before_values",
        "_root_values",
        "relocations",
        "reserved_pltgot_words",
        "seal_sha256",
    ):
        object.__setattr__(result, name, getattr(replacement, name))

    with pytest.raises(RuntimeRelocationError, match="mint witness is stale"):
        result.canonical_bytes()


def test_coherent_in_place_descendant_rewrite_fails_closed() -> None:
    result, _calls = _bind()
    payload = json.loads(result.canonical_bytes())

    class EqualSpoof(str):
        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

    replacement_sha256 = EqualSpoof("f" * 64)

    object.__setattr__(
        result._inputs.reserved[0],
        "held_value_sha256",
        replacement_sha256,
    )
    object.__setattr__(
        result.reserved_pltgot_words[0],
        "held_value_sha256",
        replacement_sha256,
    )
    payload["reserved_pltgot_words"][0][5] = replacement_sha256
    payload.pop("seal_sha256")
    replacement_seal = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    object.__setattr__(result, "seal_sha256", replacement_seal)

    with pytest.raises(RuntimeRelocationError, match="mint witness is stale"):
        result.canonical_bytes()


def test_constructor_and_pickle_cannot_mint_authority() -> None:
    result, _calls = _bind()
    with pytest.raises(TypeError, match="binder-minted"):
        RuntimeRelocationState(
            object(),
            inputs=result._inputs,
            before_values=result._before_values,
            root_values=result._root_values,
            read_call_count=result.read_call_count,
        )
    with pytest.raises(TypeError, match="serialized as authority"):
        result.__reduce_ex__(4)

"""Adversarial tests for the independent held libgcc jump-table policy."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
from types import MappingProxyType, SimpleNamespace

import pytest

from src.verification import forward_edge_libgcc_jump_tables as jump_tables
from src.verification.forward_edge_libgcc_jump_tables import (
    LibgccConstructorDecodeBinding,
    LibgccJumpTableBinding,
    LibgccJumpTableError,
    LibgccJumpTablePolicy,
    bind_phase1d5_libgcc_jump_tables,
    bind_phase1d5_libgcc_constructor_decode,
    load_phase1d5_confined_eager_libgcc_jump_table_policy,
    load_phase1d5_libgcc_jump_table_policy,
    load_phase1d5_eager_libgcc_jump_table_policy,
    prepare_phase1d5_libgcc_constructor_decode,
)
from src.verification.forward_edge_live_object_policy import (
    make_phase1d4_safe_fixture_live_object_policy,
    make_phase1d5_eager_safe_fixture_live_object_policy,
)
from src.verification.forward_edge_startup_relocations import (
    StartupRelocationManifest,
    resolve_startup_relocations,
)
from src.verification.forward_edge_startup_roots import extract_startup_roots
from src.verification.forward_edge_tool_runner import ImmutableObjectDecodeResult


PINNED_APP = Path("/tmp/cmodels-d8i-inspect/app")
_DISPATCH_ROWS = (
    (0x50CD, bytes.fromhex("83e94783f96f775c4c8d05e4330200496304884c01c03effe0")),
    (0x5379, bytes.fromhex("83e80183f80a0f8714feffff4c8d05f4320200496304804c01c03effe0")),
    (0x53D6, bytes.fromhex("83e92583f9120f874ffdffff488d15c33202004863048a4801d03effe0")),
)
_TABLE_ROWS = (
    (
        0x284C0,
        bytes.fromhex(
            "7fd0fdff71ccfdff71ccfdff57cffdff71ccfdff57cffdff57cffdff47cffdff"
            "7fd0fdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff13d1fdff7fd0fdff"
            "07d1fdff71ccfdff71ccfdff57cffdff71ccfdffcbd0fdff57cffdff47cffdff"
            "cbd0fdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdfff7d0fdff"
            "71ccfdff71ccfdff71ccfdffbbd0fdff71ccfdffbbd0fdff71ccfdff71ccfdff"
            "71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff57cffdff71ccfdff"
            "71ccfdff71ccfdff71ccfdff4bd1fdff71ccfdff71ccfdff9bd0fdff9bd0fdff"
            "71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff2fd1fdff8fd0fdff"
            "71ccfdff71ccfdff71ccfdff71ccfdff71ccfdffd7d0fdffd7d0fdff47cffdff"
            "3bd1fdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff8fd0fdff"
            "66d0fdff71ccfdff71ccfdff66d0fdff71ccfdff8fd0fdff9bd0fdff47cffdff"
            "71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff47cffdff47cffdff"
            "57d1fdff71ccfdff71ccfdff66d0fdff71ccfdff66d0fdff8fd1fdff7fd1fdff"
            "73d1fdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff71ccfdff67d1fdff"
        ),
    ),
    (
        0x28680,
        bytes.fromhex(
            "78cefdff19cbfdff19cbfdff19cbfdff6ccefdff47cefdff3bcefdff08cefdff"
            "19cbfdffc4cdfdffa3cdfdff"
        ),
    ),
    (
        0x286AC,
        bytes.fromhex(
            "bfcefdffe2cffdff85cafdff85cafdff85cafdfffbcefdff85cafdffbfcefdff"
            "fbcefdffeecffdffbfcefdff85cafdff85cafdff85cafdff85cafdff85cafdff"
            "85cafdff85cafdff6bcdfdff"
        ),
    ),
)


def _pinned_d8i1(*, eager: bool = False):
    if os.environ.get("CMODELS_D8I2_PINNED_FIXTURE") != "1":
        pytest.skip("set CMODELS_D8I2_PINNED_FIXTURE=1 for the pinned host fixture")
    object_policy = (
        make_phase1d5_eager_safe_fixture_live_object_policy()
        if eager
        else make_phase1d4_safe_fixture_live_object_policy()
    )
    manifest = object_policy.manifest
    if not PINNED_APP.is_file():
        pytest.skip("pinned D8I safe-fixture app is unavailable")
    held = (PINNED_APP.read_bytes(),) + tuple(
        Path(item.canonical_path).read_bytes() for item in manifest.objects[1:]
    )
    if any(
        len(raw) != item.size or hashlib.sha256(raw).hexdigest() != item.sha256
        for raw, item in zip(held, manifest.objects)
    ):
        pytest.skip("host objects differ from the pinned D8I closure")
    return resolve_startup_relocations(extract_startup_roots(manifest, held))


def _synthetic_held_libgcc() -> tuple[bytes, object]:
    virtual_start = 0x4000
    file_start = 0x1000
    raw = bytearray(0x25800)
    raw[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        raw,
        16,
        3,
        62,
        1,
        0,
        64,
        0,
        0,
        64,
        56,
        1,
        0,
        0,
        0,
    )
    struct.pack_into(
        "<IIQQQQQQ",
        raw,
        64,
        1,
        5,
        file_start,
        virtual_start,
        0,
        len(raw) - file_start,
        len(raw) - file_start,
        0x1000,
    )
    for address, payload in (*_DISPATCH_ROWS, *_TABLE_ROWS):
        offset = file_start + address - virtual_start
        raw[offset : offset + len(payload)] = payload
    expected = SimpleNamespace(
        executable_segments=(
            SimpleNamespace(
                virtual_address=jump_tables.ROOT_START,
                file_size=jump_tables.ROOT_SIZE,
            ),
        )
    )
    return bytes(raw), expected


def test_committed_policy_has_exact_independent_site_partition() -> None:
    policy = load_phase1d5_libgcc_jump_table_policy()

    assert policy.policy_sha256 == jump_tables.POLICY_SHA256
    assert type(policy.metadata) is type(MappingProxyType({}))
    assert [item.site_virtual_address for item in policy.sites] == [
        0x50E3,
        0x5393,
        0x53F0,
    ]
    assert [item.table_entry_count for item in jump_tables._HELD_TABLE_SPECS] == [
        112,
        11,
        19,
    ]
    assert [len(item.allowed_target_virtual_addresses) for item in policy.sites] == [
        21,
        8,
        6,
    ]
    assert len(
        {
            target
            for item in policy.sites
            for target in item.allowed_target_virtual_addresses
        }
    ) == 33


def test_all_three_artifact_bytes_remain_exact() -> None:
    assert hashlib.sha256(jump_tables._ARTIFACT.read_bytes()).hexdigest() == (
        "2f24ef16ed25c6a1bdd80bcd1a607aede067a894e331ac8069138be747da234d"
    )
    assert hashlib.sha256(jump_tables._EAGER_ARTIFACT.read_bytes()).hexdigest() == (
        "891278f0942affd18bd14e4f70d0f451ea0b5ee7ea7905e41596e0fe4ce76c75"
    )
    assert hashlib.sha256(
        jump_tables._CONFINED_EAGER_ARTIFACT.read_bytes()
    ).hexdigest() == (
        "61639323ac956554462ed6c9eb3dcd054b42aa525a912fde8dcea55aca1e9503"
    )


def test_committed_eager_policy_remints_only_exact_lineage_authority() -> None:
    historical = load_phase1d5_libgcc_jump_table_policy()
    eager = load_phase1d5_eager_libgcc_jump_table_policy()

    assert historical.policy_sha256 == jump_tables.POLICY_SHA256
    assert eager.policy_sha256 == jump_tables.EAGER_POLICY_SHA256
    assert eager.policy_sha256 != historical.policy_sha256
    assert eager.metadata["d8i1_manifest_sha256"] == (
        jump_tables.EXPECTED_EAGER_D8I1_SHA256
    )
    assert eager.metadata["object_closure_sha256"] == (
        jump_tables.EXPECTED_EAGER_OBJECT_CLOSURE_SHA256
    )
    assert eager.sites == historical.sites
    assert eager.metadata["image_sha256"] == historical.metadata["image_sha256"]
    assert eager.metadata["libgcc_object_sha256"] == (
        historical.metadata["libgcc_object_sha256"]
    )
    assert eager.metadata["verifier_authority"] is False
    assert eager.metadata["rollout_authority"] is False
    assert eager.metadata["non_authoritative"] is True


def test_committed_confined_eager_policy_remints_only_exact_lineage_authority(
) -> None:
    historical = load_phase1d5_libgcc_jump_table_policy()
    eager = load_phase1d5_eager_libgcc_jump_table_policy()
    confined = load_phase1d5_confined_eager_libgcc_jump_table_policy()

    assert confined.policy_sha256 == jump_tables.CONFINED_EAGER_POLICY_SHA256
    assert len({historical.policy_sha256, eager.policy_sha256,
                confined.policy_sha256}) == 3
    assert confined.metadata["name"] == jump_tables.CONFINED_EAGER_POLICY_NAME
    assert confined.metadata["d8i1_manifest_sha256"] == (
        jump_tables.EXPECTED_CONFINED_EAGER_D8I1_SHA256
    )
    assert confined.metadata["object_closure_sha256"] == (
        jump_tables.EXPECTED_CONFINED_EAGER_OBJECT_CLOSURE_SHA256
    )
    assert confined.sites == eager.sites == historical.sites
    assert confined.metadata["verifier_authority"] is False
    assert confined.metadata["rollout_authority"] is False
    assert confined.metadata["non_authoritative"] is True


@pytest.mark.parametrize("loader_index", range(3))
@pytest.mark.parametrize("artifact_index", range(3))
def test_profile_loaders_reject_complete_three_by_three_artifact_splice(
    monkeypatch: pytest.MonkeyPatch,
    loader_index: int,
    artifact_index: int,
) -> None:
    artifact_attributes = (
        "_ARTIFACT",
        "_EAGER_ARTIFACT",
        "_CONFINED_EAGER_ARTIFACT",
    )
    artifact_paths = tuple(
        getattr(jump_tables, name) for name in artifact_attributes
    )
    loaders = (
        load_phase1d5_libgcc_jump_table_policy,
        load_phase1d5_eager_libgcc_jump_table_policy,
        load_phase1d5_confined_eager_libgcc_jump_table_policy,
    )
    monkeypatch.setattr(
        jump_tables,
        artifact_attributes[loader_index],
        artifact_paths[artifact_index],
    )
    if loader_index == artifact_index:
        loaders[loader_index]().canonical_bytes()
    else:
        with pytest.raises(LibgccJumpTableError, match="profile differs"):
            loaders[loader_index]()


@pytest.mark.parametrize("source_index", range(3))
@pytest.mark.parametrize("replacement_index", range(3))
def test_external_mint_registry_rejects_full_three_profile_morph(
    source_index: int,
    replacement_index: int,
) -> None:
    loaders = (
        load_phase1d5_libgcc_jump_table_policy,
        load_phase1d5_eager_libgcc_jump_table_policy,
        load_phase1d5_confined_eager_libgcc_jump_table_policy,
    )
    source = loaders[source_index]()
    replacement = loaders[replacement_index]()
    for name in (
        "policy_sha256",
        "sites",
        "metadata",
        "_minted_policy_sha256",
        "_mint_witness",
        "_provenance",
    ):
        object.__setattr__(source, name, getattr(replacement, name))
    with pytest.raises(LibgccJumpTableError, match="provenance|minted"):
        source.canonical_bytes()


@pytest.mark.parametrize("reverse", [False, True])
def test_loaded_policy_rejects_coordinated_cross_profile_mutation(
    reverse: bool,
) -> None:
    historical = load_phase1d5_libgcc_jump_table_policy()
    eager = load_phase1d5_eager_libgcc_jump_table_policy()
    target, replacement = (eager, historical) if reverse else (historical, eager)

    object.__setattr__(target, "policy_sha256", replacement.policy_sha256)
    object.__setattr__(target, "metadata", replacement.metadata)
    with pytest.raises(LibgccJumpTableError, match="provenance|minted"):
        target.canonical_bytes()


def test_policy_and_binding_constructors_reject_caller_minted_authority() -> None:
    policy = load_phase1d5_libgcc_jump_table_policy()
    with pytest.raises(TypeError, match="artifact-loader minted"):
        LibgccJumpTablePolicy(
            object(),
            policy_sha256=policy.policy_sha256,
            sites=policy.sites,
            metadata=dict(policy.metadata),
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        policy.__reduce_ex__(4)
    with pytest.raises(TypeError, match="binder minted"):
        LibgccJumpTableBinding(
            object(),
            manifest=object(),
            policy=policy,
            rules=(),
            evidence=(),
        )
    with pytest.raises(TypeError, match="binder minted"):
        LibgccConstructorDecodeBinding(
            object(),
            manifest=object(),
            policy=policy,
            decoded=object(),
        )


def test_policy_and_binding_authority_seals_fail_closed_without_host_fixture() -> None:
    policy = load_phase1d5_libgcc_jump_table_policy()
    changed_metadata = dict(policy.metadata)
    changed_metadata["verifier_authority"] = True
    object.__setattr__(policy, "metadata", MappingProxyType(changed_metadata))
    with pytest.raises(LibgccJumpTableError, match="pinned contract"):
        policy.canonical_bytes()

    policy = load_phase1d5_libgcc_jump_table_policy()
    manifest = object.__new__(StartupRelocationManifest)
    binding = object.__new__(LibgccJumpTableBinding)
    values = {
        "_provenance": jump_tables._TOKEN,
        "_manifest": manifest,
        "_policy": policy,
        "schema_version": jump_tables.SCHEMA_VERSION,
        "backend": jump_tables.BINDING_BACKEND,
        "held_jump_tables_bound": True,
        "exact_site_rules_bound": True,
        "independent_site_authority_bound": True,
        "table_relocations_absent": True,
        "global_relocations_complete": False,
        "ifunc_results_bound": False,
        "got_runtime_state_bound": False,
        "loader_rsp_history_bound": False,
        "complete_decoder_graph": True,
        "live_collector_provenance_bound": False,
        "runtime_history_bound": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "non_authoritative": True,
    }
    for name, value in values.items():
        object.__setattr__(binding, name, value)
    with pytest.raises(LibgccJumpTableError, match="authority flags"):
        binding.canonical_bytes()

    decoded_binding = object.__new__(LibgccConstructorDecodeBinding)
    decoded_values = {
        "_provenance": jump_tables._TOKEN,
        "_manifest": manifest,
        "_policy": policy,
        "_decoded": object.__new__(ImmutableObjectDecodeResult),
        "schema_version": jump_tables.SCHEMA_VERSION,
        "backend": jump_tables.CONSTRUCTOR_BACKEND,
        "held_jump_tables_bound": True,
        "exact_site_rules_bound": True,
        "independent_site_authority_bound": True,
        "table_relocations_absent": True,
        "immutable_tool_provenance_bound": True,
        "selected_constructor_decode_complete": True,
        "target_instruction_entries_bound": True,
        "whole_object_complete": False,
        "global_relocations_complete": False,
        "ifunc_results_bound": False,
        "got_runtime_state_bound": False,
        "loader_rsp_history_bound": False,
        "complete_decoder_graph": False,
        "live_collector_provenance_bound": False,
        "runtime_history_bound": False,
        "verifier_authority": False,
        "rollout_authority": True,
        "non_authoritative": True,
    }
    for name, value in decoded_values.items():
        object.__setattr__(decoded_binding, name, value)
    with pytest.raises(LibgccJumpTableError, match="authority flags"):
        decoded_binding.canonical_bytes()


def test_independent_allowed_set_must_remain_canonical() -> None:
    site = load_phase1d5_libgcc_jump_table_policy().sites[0]
    with pytest.raises(LibgccJumpTableError, match="allowed targets"):
        replace(
            site,
            allowed_target_virtual_addresses=tuple(
                reversed(site.allowed_target_virtual_addresses)
            ),
        )
    with pytest.raises(LibgccJumpTableError, match="terminator"):
        replace(site, terminator="call_indirect")


def test_artifact_duplicate_key_and_content_drift_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(
        '{"policy":{},"policy":{},"policy_sha256":"' + "0" * 64 + '"}',
        encoding="ascii",
    )
    monkeypatch.setattr(jump_tables, "_ARTIFACT", duplicate)
    with pytest.raises(LibgccJumpTableError, match="duplicate JSON key"):
        load_phase1d5_libgcc_jump_table_policy()

    document = json.loads(
        Path(jump_tables.__file__).with_name(
            "forward_edge_libgcc_jump_table_policy.json"
        ).read_text(encoding="ascii")
    )
    document["policy"]["sites"][0]["site_virtual_address"] += 1
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(document), encoding="ascii")
    monkeypatch.setattr(jump_tables, "_ARTIFACT", changed)
    with pytest.raises(LibgccJumpTableError, match="digest|bounds|dispatch"):
        load_phase1d5_libgcc_jump_table_policy()


def test_artifact_symlink_and_oversize_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.json"
    target.write_bytes(jump_tables._ARTIFACT.read_bytes())
    link = tmp_path / "link.json"
    link.symlink_to(target)
    monkeypatch.setattr(jump_tables, "_ARTIFACT", link)
    with pytest.raises(LibgccJumpTableError, match="unavailable"):
        load_phase1d5_libgcc_jump_table_policy()

    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b"{" + b" " * jump_tables._MAX_ARTIFACT_BYTES + b"}")
    monkeypatch.setattr(jump_tables, "_ARTIFACT", oversized)
    with pytest.raises(LibgccJumpTableError, match="bounded regular file"):
        load_phase1d5_libgcc_jump_table_policy()


def _held_elf() -> bytes:
    raw = bytearray(0x200)
    raw[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        raw,
        16,
        3,
        62,
        1,
        0,
        64,
        0,
        0,
        64,
        56,
        1,
        0,
        0,
        0,
    )
    struct.pack_into(
        "<IIQQQQQQ", raw, 64, 1, 4, 0x100, 0x2000, 0, 0x20, 0x40, 0x1000
    )
    raw[0x100:0x120] = bytes(range(0x20))
    return bytes(raw)


def test_virtual_slice_uses_one_exact_file_backed_load() -> None:
    raw = _held_elf()
    assert jump_tables._virtual_slice(raw, 0x2004, 4, "fixture") == bytes(
        range(4, 8)
    )
    with pytest.raises(LibgccJumpTableError, match="file-backed PT_LOAD"):
        jump_tables._virtual_slice(raw, 0x2020, 1, "fixture BSS")
    with pytest.raises(LibgccJumpTableError, match="uint64|overflows"):
        jump_tables._virtual_slice(raw, (1 << 64) - 1, 2, "overflow")


def test_synthetic_held_tables_derive_rules_and_34_constructor_spans() -> None:
    raw, expected = _synthetic_held_libgcc()
    policy = load_phase1d5_libgcc_jump_table_policy()

    rules, evidence, protected_spans = jump_tables._derive_held_jump_table_rows(
        raw, expected, policy
    )
    decode_spans = jump_tables._constructor_decode_spans(rules)

    assert [len(item.allowed_targets) for item in rules] == [21, 8, 6]
    assert all(item.authority_kind == "independent_trusted" for item in rules)
    assert [item.table_entry_count for item in evidence] == [112, 11, 19]
    assert len(protected_spans) == 6
    assert len(decode_spans) == 34
    assert decode_spans[0].start_virtual_address == jump_tables.ROOT_START
    assert decode_spans[-1].end_virtual_address == (
        jump_tables.ROOT_START + jump_tables.ROOT_SIZE
    )


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (0x50CD, (1, 0x47, 112, 0x5131, 0x284C0)),
        (0x5379, (0, 0x01, 11, 0x5199, 0x28680)),
        (0x53D6, (1, 0x25, 19, 0x5131, 0x286AC)),
    ],
)
def test_guarded_dispatch_idiom_derives_selector_guard_and_table(
    start: int,
    expected: tuple[int, int, int, int, int],
) -> None:
    raw = dict(_DISPATCH_ROWS)[start]
    result = jump_tables._derive_guarded_dispatch_semantics(raw, start)
    assert (
        result.selector_register,
        result.selector_adjustment,
        result.table_entry_count,
        result.guard_target_virtual_address,
        result.table_base_virtual_address,
    ) == expected


@pytest.mark.parametrize(
    ("offset", "replacement", "pattern"),
    [
        (1, 0xE8, "selector comparison"),
        (6, 0x76, "unsigned JA"),
        (9, 0x8B, "RIP-relative LEA"),
        (18, 0x48, "scale differs"),
        (18, 0x80, "index, or scale differs"),
        (21, 0xC1, "addition registers differ"),
    ],
)
def test_guarded_dispatch_rejects_hostile_idiom_mutations(
    offset: int,
    replacement: int,
    pattern: str,
) -> None:
    changed = bytearray(_DISPATCH_ROWS[0][1])
    changed[offset] = replacement
    with pytest.raises(LibgccJumpTableError, match=pattern):
        jump_tables._derive_guarded_dispatch_semantics(
            bytes(changed), _DISPATCH_ROWS[0][0]
        )


def test_pinned_d8i1_binds_three_rules_without_broader_authority() -> None:
    d8i1 = _pinned_d8i1()
    binding = bind_phase1d5_libgcc_jump_tables(d8i1)

    assert len(binding.indirect_site_rules) == 3
    assert [len(item.allowed_targets) for item in binding.indirect_site_rules] == [
        21,
        8,
        6,
    ]
    assert all(
        item.authority_kind == "independent_trusted"
        and item.authority_source_sha256 == jump_tables.POLICY_SHA256
        for item in binding.indirect_site_rules
    )
    assert binding.held_jump_tables_bound is True
    assert binding.exact_site_rules_bound is True
    assert binding.independent_site_authority_bound is True
    assert binding.table_relocations_absent is True
    assert binding.global_relocations_complete is False
    assert binding.ifunc_results_bound is False
    assert binding.got_runtime_state_bound is False
    assert binding.loader_rsp_history_bound is False
    assert binding.complete_decoder_graph is False
    assert binding.live_collector_provenance_bound is False
    assert binding.runtime_history_bound is False
    assert binding.verifier_authority is False
    assert binding.rollout_authority is False
    assert binding.non_authoritative is True
    assert binding.digest() == (
        "b7767719ac2fc5b230bd03d8583503627ba0eded1c48d2ca2fbb4045bf09d968"
    )
    assert binding.digest() == hashlib.sha256(binding.canonical_bytes()).hexdigest()

    raw, request = prepare_phase1d5_libgcc_constructor_decode(d8i1)
    assert hashlib.sha256(raw).hexdigest() == jump_tables.LIBGCC_OBJECT_SHA256
    assert request.digest() == (
        "bb0021a14a7555693a921c08694de15704d2224097b881673b892217a1c04745"
    )
    assert len(request.spans) == 34
    assert request.spans[0].start_virtual_address == 0x4970
    assert request.spans[-1].end_virtual_address == 0x5A55
    expected_entries = {
        0x4970,
        *(
            target.virtual_address
            for rule in binding.indirect_site_rules
            for target in rule.allowed_targets
        ),
    }
    assert {item.start_virtual_address for item in request.spans} == expected_entries
    with pytest.raises(TypeError, match="ImmutableObjectDecodeResult"):
        bind_phase1d5_libgcc_constructor_decode(d8i1, object())  # type: ignore[arg-type]


def test_pinned_eager_d8i1_binds_only_eager_policy_and_preserves_request() -> None:
    historical = _pinned_d8i1()
    eager = _pinned_d8i1(eager=True)
    historical_policy = load_phase1d5_libgcc_jump_table_policy()
    eager_policy = load_phase1d5_eager_libgcc_jump_table_policy()

    assert historical.digest() == jump_tables.EXPECTED_D8I1_SHA256
    assert eager.digest() == jump_tables.EXPECTED_EAGER_D8I1_SHA256
    with pytest.raises(LibgccJumpTableError, match="pinned non-authoritative"):
        bind_phase1d5_libgcc_jump_tables(eager, historical_policy)
    with pytest.raises(LibgccJumpTableError, match="pinned non-authoritative"):
        bind_phase1d5_libgcc_jump_tables(historical, eager_policy)

    binding = bind_phase1d5_libgcc_jump_tables(eager, eager_policy)
    assert binding.d8i1_manifest_sha256 == jump_tables.EXPECTED_EAGER_D8I1_SHA256
    assert binding.policy_sha256 == jump_tables.EAGER_POLICY_SHA256
    assert all(
        item.authority_source_sha256 == jump_tables.EAGER_POLICY_SHA256
        for item in binding.indirect_site_rules
    )
    assert binding.verifier_authority is False
    assert binding.rollout_authority is False
    assert binding.non_authoritative is True

    historical_raw, historical_request = prepare_phase1d5_libgcc_constructor_decode(
        historical, historical_policy
    )
    eager_raw, eager_request = prepare_phase1d5_libgcc_constructor_decode(
        eager, eager_policy
    )
    assert eager_raw == historical_raw
    assert eager_request == historical_request
    expected_entries = {
        0x4970,
        *(
            target.virtual_address
            for rule in binding.indirect_site_rules
            for target in rule.allowed_targets
        ),
    }
    assert {
        item.start_virtual_address for item in eager_request.spans
    } == expected_entries


def test_pinned_binding_rejects_nested_rule_mutation() -> None:
    binding = bind_phase1d5_libgcc_jump_tables(_pinned_d8i1())
    object.__setattr__(
        binding.indirect_site_rules[0], "authority_source_sha256", "0" * 64
    )
    with pytest.raises((LibgccJumpTableError, ValueError), match="binding|pin"):
        binding.canonical_bytes()

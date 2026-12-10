"""Adversarial tests for G6F conditional eager-PLT candidates."""

from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_eager_plt_candidates as binder
from src.verification.forward_edge_control_relocations import (
    HeldRelocationDisposition,
    inventory_control_relocations,
)
from src.verification.forward_edge_live_object_policy import (
    make_phase1d5_confined_eager_safe_fixture_live_object_policy,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_startup_relocations import (
    OrdinaryFunctionResolutionAttempt,
    ResolvedSymbol,
    resolve_startup_relocations,
)
from src.verification.forward_edge_startup_roots import extract_startup_roots
from src.verification.forward_edge_static_indirect_rules import (
    StaticIndirectRuleInventory,
    StaticIndirectSiteDisposition,
    bind_static_indirect_rules,
    load_static_indirect_rule_policy,
)
from src.verification.forward_edge_streaming_index import (
    PackedBoundaryRow,
    StreamingIndexContract,
    build_held_closure_boundary_index,
)
from src.verification.forward_edge_tool_runner import RunnerContract


def _rip_call(site: int, slot: int) -> bytes:
    return b"\xff\x15" + (slot - site - 6).to_bytes(4, "little", signed=True)


class _Rows:
    def __init__(self, rows: tuple[PackedBoundaryRow, ...]) -> None:
        self._rows = {row.virtual_address: row for row in rows}

    def row_at(self, address: int) -> PackedBoundaryRow | None:
        return self._rows.get(address)


def _relocation(slot: int, symbol_index: int) -> HeldRelocationDisposition:
    digit = f"{symbol_index:x}"[-1]
    return HeldRelocationDisposition(
        object_index=0,
        destination=slot,
        kind=7,
        record_file_offset=0x300 + symbol_index * 24,
        width=8,
        encoding="rela",
        source_table="jmprel",
        symbol_index=symbol_index,
        addend=0,
        record_sha256=digit * 64,
        relocation_sha256=("abcdef"[symbol_index - 1]) * 64,
        relr_bit_index=None,
        symbol_name=f"target_{symbol_index}",
        symbol_kind=2,
        symbol_bind=1,
        symbol_version_name="GLIBC_2.2.5",
        object_bind_now=False,
        in_declared_gnu_relro=True,
        control_class="jump_slot",
        disposition="object_lazy_declared_relro",
    )


def _synthetic_source():
    sites = (0x1000, 0x1010, 0x1020)
    slots = (0x2000, 0x2008, 0x2010)
    relocations = tuple(
        _relocation(slot, ordinal)
        for ordinal, slot in enumerate(slots, start=1)
    )
    rows = tuple(
        PackedBoundaryRow(site, site, 6, _rip_call(site, slot), "call_indirect", None)
        for site, slot in zip(sites, slots, strict=True)
    ) + (
        PackedBoundaryRow(0x1100, 0x1100, 1, b"\x90", "none", None),
    )
    dispositions = tuple(
        StaticIndirectSiteDisposition(
            ObjectRelativeLocation(0, site),
            "call_indirect",
            "memory",
            True,
            slot,
            relocation.relocation_sha256,
            "lazy_jump_slot",
            None,
        )
        for site, slot, relocation in zip(sites, slots, relocations, strict=True)
    )
    return SimpleNamespace(
        dispositions=dispositions,
        _relocations=SimpleNamespace(relocations=relocations),
        _index=SimpleNamespace(
            object_indexes=(_Rows(rows),),
            _startup=object(),
        ),
    )


def test_replay_retains_bound_weak_and_ifunc_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _synthetic_source()
    symbol = ResolvedSymbol(
        0, 1, "target_1", "GLIBC_2.2.5", 0x9691A75, False,
        0, 10, 0x1100, "d" * 64,
    )
    attempts = (
        OrdinaryFunctionResolutionAttempt(0, 1, symbol, None),
        OrdinaryFunctionResolutionAttempt(0, 2, None, "weak_definition"),
        OrdinaryFunctionResolutionAttempt(0, 3, None, "ifunc_definition"),
    )
    observed: list[tuple[tuple[tuple[int, int], ...], object]] = []

    def resolve(_source: object, references: object, **kwargs: object):
        observed.append((references, kwargs.get("deadline_monotonic")))
        return attempts

    monkeypatch.setattr(binder, "resolve_ordinary_function_attempts", resolve)
    monkeypatch.setattr(binder, "EXPECTED_LAZY_SITE_COUNT", 3)
    dispositions, candidates, resolved = binder._replay(source, None)

    assert observed == [(((0, 1), (0, 2), (0, 3)), None)]
    assert resolved == attempts
    assert [item.outcome for item in dispositions] == [
        "bound_candidate", "weak_definition", "ifunc_definition"
    ]
    assert len(candidates) == 1
    assert candidates[0].target == ObjectRelativeLocation(0, 0x1100)
    assert not hasattr(candidates[0], "authority_pin_sha256")


@pytest.mark.parametrize(
    "failure_kind",
    ["reference_version_provider_unsupported", "reference_version_unavailable"],
)
def test_replay_retains_version_availability_exclusions(
    monkeypatch: pytest.MonkeyPatch, failure_kind: str
) -> None:
    source = _synthetic_source()
    attempts = tuple(
        OrdinaryFunctionResolutionAttempt(0, index, None, failure_kind)
        for index in range(1, 4)
    )
    monkeypatch.setattr(
        binder,
        "resolve_ordinary_function_attempts",
        lambda *_args, **_kwargs: attempts,
    )
    monkeypatch.setattr(binder, "EXPECTED_LAZY_SITE_COUNT", 3)
    dispositions, candidates, _attempts = binder._replay(source, None)
    assert {item.outcome for item in dispositions} == {failure_kind}
    assert candidates == ()


def test_replay_rejects_resolution_attempt_key_reordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _synthetic_source()
    attempts = tuple(
        OrdinaryFunctionResolutionAttempt(0, index, None, "weak_definition")
        for index in range(3, 0, -1)
    )
    monkeypatch.setattr(
        binder,
        "resolve_ordinary_function_attempts",
        lambda *_args, **_kwargs: attempts,
    )
    monkeypatch.setattr(binder, "EXPECTED_LAZY_SITE_COUNT", 3)
    with pytest.raises(binder.EagerPltCandidateError, match="key differs"):
        binder._replay(source, None)


@pytest.mark.parametrize(
    ("attribute", "value", "pattern"),
    [
        ("encoding", "rel", "held semantics"),
        ("addend", 1, "held semantics"),
        ("object_bind_now", True, "held semantics"),
        ("control_class", "glob_dat", "held semantics"),
    ],
)
def test_replay_rechecks_relocation_semantics(
    monkeypatch: pytest.MonkeyPatch,
    attribute: str,
    value: object,
    pattern: str,
) -> None:
    source = _synthetic_source()
    row = source._relocations.relocations[0]
    object.__setattr__(row, attribute, value)
    monkeypatch.setattr(binder, "EXPECTED_LAZY_SITE_COUNT", 3)
    with pytest.raises(binder.EagerPltCandidateError, match=pattern):
        binder._replay(source, None)


def test_replay_rejects_missing_or_changed_exact_site(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _synthetic_source()
    source._index.object_indexes[0]._rows.pop(0x1000)
    monkeypatch.setattr(binder, "EXPECTED_LAZY_SITE_COUNT", 3)
    with pytest.raises(binder.EagerPltCandidateError, match="absent"):
        binder._replay(source, None)


def test_policy_is_descriptor_bound_copy_closed_and_unserializable() -> None:
    policy = binder.load_eager_plt_candidate_policy()
    policy.validate()
    with pytest.raises(TypeError, match="cannot be serialized"):
        copy.copy(policy)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(policy)


def test_public_types_and_deadline_fail_closed() -> None:
    policy = binder.load_eager_plt_candidate_policy()
    with pytest.raises(TypeError, match="source must"):
        binder.bind_eager_plt_candidates(  # type: ignore[arg-type]
            object(), object(), policy
        )
    with pytest.raises(ValueError, match="finite"):
        binder.bind_eager_plt_candidates(  # type: ignore[arg-type]
            object(), object(), policy, deadline_monotonic=float("nan")
        )
    with pytest.raises(binder.EagerPltCandidateError, match="expired"):
        binder.bind_eager_plt_candidates(  # type: ignore[arg-type]
            object(), object(), policy, deadline_monotonic=0.0
        )
    with pytest.raises(TypeError, match="binder-minted"):
        binder.EagerPltCandidateInventory(  # type: ignore[call-arg]
            object(), object(), object(), object(), (), (), (), "0" * 64, None
        )


def test_policy_symlink_and_hardlink_fail_closed(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = binder._POLICY_PATH
    target = tmp_path / "policy.json"
    target.write_bytes(original.read_bytes())
    symlink = tmp_path / "link.json"
    symlink.symlink_to(target)
    monkeypatch.setattr(binder, "_POLICY_PATH", symlink)
    with pytest.raises(binder.EagerPltCandidateError):
        binder.load_eager_plt_candidate_policy()

    hardlink = tmp_path / "hard.json"
    hardlink.hardlink_to(target)
    monkeypatch.setattr(binder, "_POLICY_PATH", hardlink)
    with pytest.raises(binder.EagerPltCandidateError, match="regular file"):
        binder.load_eager_plt_candidate_policy()


def test_policy_ignores_sibling_churn_but_rejects_parent_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "policy-parent"
    parent.mkdir()
    policy_path = parent / "policy.json"
    policy_path.write_bytes(binder._POLICY_PATH.read_bytes())
    monkeypatch.setattr(binder, "_POLICY_PATH", policy_path)
    policy = binder.load_eager_plt_candidate_policy()

    sibling = parent / "new-sibling.py"
    sibling.write_text("# unrelated repository edit\n", encoding="ascii")
    policy.validate()
    sibling.unlink()
    policy.validate()

    old_parent = tmp_path / "old-policy-parent"
    parent.rename(old_parent)
    parent.mkdir()
    policy_path.write_bytes((old_parent / "policy.json").read_bytes())
    with pytest.raises(binder.EagerPltCandidateError, match="provenance is stale"):
        policy.validate()


def test_policy_rejects_parent_replacement_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "policy-parent"
    parent.mkdir()
    policy_path = parent / "policy.json"
    policy_bytes = binder._POLICY_PATH.read_bytes()
    policy_path.write_bytes(policy_bytes)
    monkeypatch.setattr(binder, "_POLICY_PATH", policy_path)
    real_read = os.read
    replaced = False

    def replacing_read(descriptor: int, size: int) -> bytes:
        nonlocal replaced
        result = real_read(descriptor, size)
        if not replaced:
            replaced = True
            old_parent = tmp_path / "old-policy-parent"
            parent.rename(old_parent)
            parent.mkdir()
            policy_path.write_bytes(policy_bytes)
        return result

    monkeypatch.setattr(binder.os, "read", replacing_read)
    with pytest.raises(
        binder.EagerPltCandidateError, match="parent identity changed"
    ):
        binder.load_eager_plt_candidate_policy()


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker confined G6F check",
)
def test_live_confined_inventory_reproduces_pinned_g6f_census(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = shutil.which("docker")
    gcc = shutil.which("gcc")
    if docker is None or gcc is None:
        pytest.skip("Docker and GCC are required")
    confined_tests = pytest.importorskip("test_forward_edge_confined_root_authority")
    streaming_tests = pytest.importorskip("test_forward_edge_streaming_index")
    fixture_source, flags = confined_tests._fixture_literals()
    eager_policy = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    source_path = tmp_path / "phase1d5_confined.c"
    app_path = tmp_path / "app"
    source_path.write_text(fixture_source, encoding="ascii")
    os.utime(source_path, (0, 0), follow_symlinks=False)
    completed = subprocess.run(
        [gcc, *flags, source_path.name, "-o", app_path.name],
        cwd=tmp_path,
        env={**os.environ, "SOURCE_DATE_EPOCH": "0", "TZ": "UTC"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if completed.returncode:
        pytest.skip("canonical confined fixture cannot compile")
    held = (app_path.read_bytes(),) + tuple(
        Path(item.canonical_path).read_bytes()
        for item in eager_policy.manifest.objects[1:]
    )
    if any(
        len(raw) != item.size or hashlib.sha256(raw).hexdigest() != item.sha256
        for raw, item in zip(held, eager_policy.manifest.objects, strict=True)
    ):
        pytest.skip("host closure differs from the pinned confined fixture")
    startup = resolve_startup_relocations(
        extract_startup_roots(eager_policy.manifest, held)
    )
    index = build_held_closure_boundary_index(
        startup,
        contract=StreamingIndexContract(
            RunnerContract(
                eager_policy.manifest.image_sha256,
                streaming_tests.TOOLS,
                60,
            )
        ),
        docker_prefix=(docker,),
    )
    g6e = bind_static_indirect_rules(
        index,
        inventory_control_relocations(startup),
        load_static_indirect_rule_policy(),
        deadline_monotonic=time.monotonic() + 30,
    )
    source_digest_calls = 0
    original_source_digest = StaticIndirectRuleInventory.digest

    def counted_source_digest(
        self: StaticIndirectRuleInventory,
        deadline_monotonic: float | None = None,
    ) -> str:
        nonlocal source_digest_calls
        source_digest_calls += 1
        return original_source_digest(self, deadline_monotonic)

    monkeypatch.setattr(
        StaticIndirectRuleInventory,
        "digest",
        counted_source_digest,
    )
    result = binder.bind_eager_plt_candidates(
        g6e,
        eager_policy,
        binder.load_eager_plt_candidate_policy(),
        deadline_monotonic=time.monotonic() + 30,
    )
    assert source_digest_calls == 2
    assert result.digest() == binder.PINNED_INVENTORY_SHA256

    assert g6e.digest() == binder.SOURCE_INVENTORY_SHA256
    assert len(result.dispositions) == 92
    assert result.bound_candidate_count == 63
    assert sum(item.outcome == "weak_definition" for item in result.dispositions) == 24
    assert sum(item.outcome == "ifunc_definition" for item in result.dispositions) == 5
    assert result.exact_g6e_capability_retained is True
    assert result.exact_eager_profile_bound is True
    assert result.loader_version_availability_validated is True
    assert result.loader_version_provider_semantics_complete is False
    assert result.runtime_environment_observed is False
    assert result.independent_indirect_rules_complete is False
    assert result.verifier_authority is False
    assert result.non_authoritative is True
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)

    candidate = result.candidates[0]
    object.__setattr__(
        candidate.target,
        "virtual_address",
        candidate.target.virtual_address + 1,
    )
    object.__setattr__(
        candidate.symbol,
        "definition_virtual_address",
        candidate.symbol.definition_virtual_address + 1,
    )
    with pytest.raises(binder.EagerPltCandidateError, match="provenance or flags"):
        result.canonical_bytes()

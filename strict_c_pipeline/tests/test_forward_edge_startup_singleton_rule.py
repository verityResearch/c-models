"""Hostile contracts for the G6I10Q startup-singleton rule lane."""

from __future__ import annotations

import hashlib
import inspect
import pickle
from pathlib import Path
import time

import pytest

from src.verification import forward_edge_startup_singleton_rule as startup
from src.verification.forward_edge_glob_dat_rip_slot_plan import (
    GlobDatRipSlotPlan,
    SUPPORTED_SITE,
    SUPPORTED_SLOT,
    SUPPORTED_TARGET,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_resolver_rip_frontier_provenance import (
    ResolverRipFrontierProvenanceInventory,
)
from src.verification.forward_edge_missing_operand_census import MissingOperandCensus
from src.verification.forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
)
from src.verification.forward_edge_ordinary_plt_slot_protection import (
    OrdinaryPltSlotProtectionPlan,
)
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)


def _set(owner: object, **values: object) -> None:
    for name, value in values.items():
        object.__setattr__(owner, name, value)


def _plan():
    policy = startup.load_startup_singleton_selector()
    inventory = object.__new__(RuntimeResolverCandidateInventory)
    _set(inventory, _root_seal=object())
    ordinary = object.__new__(OrdinaryPltSlotProtectionPlan)
    _set(ordinary, plan_sha256="a" * 64)
    value = 0x7002A200
    word = startup.StartupSingletonMonitorWord(
        policy.selectors[0], 0x549FB8, value,
        hashlib.sha256(value.to_bytes(8, "little")).hexdigest(),
        "b" * 64, 0x549000, 0x54A000, "r--p", 0x549000, 0x54A000,
    )
    plan = startup.StartupSingletonMonitorPlan(
        startup._PLAN_TOKEN, policy, inventory, ordinary,
        (policy.canonical_bytes(), b"inventory", b"ordinary", (word,)),
    )
    return plan, inventory, ordinary


def _observations(plan, phase: str, session: str = "d" * 64):
    word = plan.words[0]
    return (startup.StartupSingletonObservation(
        0, word.runtime_address, word.expected_value, word.mapping_start,
        word.mapping_end, word.pre_permissions, session, phase,
    ),)


def test_selector_is_exact_descriptor_held_and_aslr_free() -> None:
    policy = startup.load_startup_singleton_selector()
    assert policy.policy_sha256 == startup.POLICY_SHA256
    assert policy.backend == startup.POLICY_BACKEND
    assert len(policy.selectors) == startup.EXPECTED_SLOT_COUNT == 1
    row = policy.selectors[0]
    assert row.site == SUPPORTED_SITE
    assert row.slot_virtual_address == SUPPORTED_SLOT
    assert row.symbol_name == "__libc_start_main"
    assert not hasattr(row, "runtime_address")
    with pytest.raises(TypeError, match="loader-minted"):
        startup.StartupSingletonSelectorPolicy(object(), b"{}", (), ())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(policy)


def test_selector_rejects_symlink_hardlink_replacement_and_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = startup._POLICY_PATH.read_bytes()
    original = tmp_path / "selector.json"
    original.write_bytes(raw)
    monkeypatch.setattr(startup, "_POLICY_PATH", original)
    policy = startup.load_startup_singleton_selector()

    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(raw)
    original.unlink()
    replacement.rename(original)
    with pytest.raises(startup.StartupSingletonError, match="stale or replaced"):
        policy.canonical_bytes()

    symlink = tmp_path / "selector-link.json"
    symlink.symlink_to(original)
    monkeypatch.setattr(startup, "_POLICY_PATH", symlink)
    with pytest.raises(startup.StartupSingletonError, match="opened safely"):
        startup.load_startup_singleton_selector()

    hardlink = tmp_path / "selector-hard.json"
    hardlink.hardlink_to(original)
    monkeypatch.setattr(startup, "_POLICY_PATH", hardlink)
    with pytest.raises(startup.StartupSingletonError, match="bounded regular file"):
        startup.load_startup_singleton_selector()

    hardlink.unlink()
    original.write_bytes(raw[:-2] + b"x\n")
    monkeypatch.setattr(startup, "_POLICY_PATH", original)
    with pytest.raises(startup.StartupSingletonError, match="digest differs"):
        startup.load_startup_singleton_selector()


def test_monitor_word_requires_one_positive_target() -> None:
    selector = startup.load_startup_singleton_selector().selectors[0]
    value = 0x7002A200
    word = startup.StartupSingletonMonitorWord(
        selector, 0x549FB8, value,
        hashlib.sha256(value.to_bytes(8, "little")).hexdigest(),
        "a" * 64, 0x549000, 0x54A000, "r--p", 0x549000, 0x54A000,
    )
    assert word.canonical_payload()[2] == value
    bad = startup.StartupSingletonMonitorWord(
        selector, 0x549FB8, 0, hashlib.sha256(bytes(8)).hexdigest(),
        "a" * 64, 0x549000, 0x54A000, "r--p", 0x549000, 0x54A000,
    )
    with pytest.raises(startup.StartupSingletonError, match="expected value"):
        bad.canonical_payload()


def test_observation_binds_value_phase_and_complete_pre_span() -> None:
    row = startup.StartupSingletonObservation(
        0, 0x549FB8, 0x7002A200, 0x549000, 0x54A000,
        "r--p", "b" * 64, "post_kill_all",
    )
    assert row.canonical_payload()[2] == 0x7002A200
    for changed in (
        startup.StartupSingletonObservation(
            0, 0x549FB8, 0, 0x549000, 0x54A000,
            "r--p", "b" * 64, "post_kill_all",
        ),
        startup.StartupSingletonObservation(
            0, 0x549FB8, 0x7002A200, 0x549000, 0x549FBA,
            "r--p", "b" * 64, "post_kill_all",
        ),
    ):
        with pytest.raises(startup.StartupSingletonError):
            changed.canonical_payload()


def test_frontier_bridge_uses_distinct_exact_type_and_census_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census = object()
    terminal = object.__new__(startup.StartupSingletonSessionBridge)
    _set(terminal, _census=census, session_sha256="c" * 64,
         root_identity=(1, 2, 3, 4))
    frontier = object.__new__(ResolverRipFrontierProvenanceInventory)
    _set(frontier, _current_census=census)
    monkeypatch.setattr(
        startup.StartupSingletonSessionBridge, "canonical_bytes",
        lambda self, _deadline=None: b"terminal",
    )
    monkeypatch.setattr(
        ResolverRipFrontierProvenanceInventory, "canonical_bytes",
        lambda self, _deadline=None: b"frontier",
    )
    result = startup.bind_startup_singleton_frontier_session_bridge(
        terminal, frontier
    )
    assert type(result) is startup.StartupSingletonFrontierSessionBridge
    assert result._fast_validate()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
    _set(frontier, _current_census=object())
    assert result._fast_validate() is False


def test_session_bridge_binds_pre_post_value_map_phase_and_census(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, inventory, ordinary_plan = _plan()
    census = object.__new__(MissingOperandCensus)
    ordinary = object.__new__(OrdinaryPltSlotImmutabilityEvidence)
    _set(
        ordinary, _plan=ordinary_plan, session_sha256="d" * 64,
        root_tid=1, root_rip=2, root_rsp=3, root_ssp=4,
        root_state_restored=True, kill_all_filter_installed_last=True,
        post_root_slot_immutability_bound=True,
    )
    monkeypatch.setattr(startup, "_census_inventory", lambda _census: inventory)
    monkeypatch.setattr(startup, "_census_root", lambda _census: inventory._root_seal)
    monkeypatch.setattr(startup, "_census_root_identity", lambda _census: (1, 2, 3, 4))
    monkeypatch.setattr(startup, "_target_is_executable", lambda *_args: True)
    monkeypatch.setattr(MissingOperandCensus, "canonical_bytes", lambda self, _deadline=None: b"census")
    monkeypatch.setattr(startup.StartupSingletonMonitorPlan, "canonical_bytes", lambda self: b"monitor")
    monkeypatch.setattr(OrdinaryPltSlotImmutabilityEvidence, "canonical_bytes", lambda self: b"ordinary")
    pre = _observations(plan, "pre")
    post = _observations(plan, "post_kill_all")
    result = startup.bind_startup_singleton_session_bridge(
        census, plan, ordinary, pre, post
    )
    assert result._fast_validate()
    assert result.startup_target_executable_mapped is True
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)

    wrong_value = (startup.StartupSingletonObservation(
        0, pre[0].runtime_address, pre[0].expected_value + 1,
        pre[0].mapping_start, pre[0].mapping_end, pre[0].permissions,
        pre[0].session_sha256, pre[0].phase,
    ),)
    with pytest.raises(startup.StartupSingletonError, match="differs from its plan"):
        startup.bind_startup_singleton_session_bridge(
            census, plan, ordinary, wrong_value, post
        )
    wrong_phase = (startup.StartupSingletonObservation(
        0, pre[0].runtime_address, pre[0].expected_value,
        pre[0].mapping_start, pre[0].mapping_end, pre[0].permissions,
        pre[0].session_sha256, "post_kill_all",
    ),)
    with pytest.raises(startup.StartupSingletonError, match="differs from its plan"):
        startup.bind_startup_singleton_session_bridge(
            census, plan, ordinary, wrong_phase, post
        )
    monkeypatch.setattr(startup, "_census_inventory", lambda _census: object())
    with pytest.raises(startup.StartupSingletonError, match="held-session identity"):
        startup.bind_startup_singleton_session_bridge(
            census, plan, ordinary, pre, post
        )


def test_rule_binding_factory_rejects_unbound_authority_and_pickle() -> None:
    frontier = object.__new__(startup.StartupSingletonFrontierSessionBridge)
    glob = object.__new__(GlobDatRipSlotPlan)
    payload = {"exact": "source"}
    source = hashlib.sha256(
        startup._RULE_DOMAIN + startup._canonical(payload)
    ).hexdigest()
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source,
        site=SUPPORTED_SITE,
        terminator="call_indirect",
        allowed_targets=(SUPPORTED_TARGET,),
        authority_kind="root_startup_singleton",
    )
    rule = IndirectSiteRule(
        SUPPORTED_SITE, "call_indirect", (SUPPORTED_TARGET,),
        "root_startup_singleton", source, pin,
    )
    result = startup.StartupSingletonRuleBinding(
        startup._RULE_TOKEN, frontier, glob, payload, (rule,), (b"f", b"g")
    )
    assert result.rule_count == 1
    assert result.independent_rules_emitted is True
    assert result.target_inference_performed is False
    assert result.natural_startup_transition_bound is False
    assert result.verifier_authority is False
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
    with pytest.raises(startup.StartupSingletonError, match="binding evidence"):
        startup.StartupSingletonRuleBinding(
            startup._RULE_TOKEN, frontier, glob, {"cross": "splice"},
            (rule,), (b"f", b"g"),
        )
    with pytest.raises(TypeError, match="factory-minted"):
        startup.StartupSingletonRuleBinding(
            object(), frontier, glob, payload, (rule,), (b"f", b"g")
        )


def test_public_rule_binder_mints_exact_rule_and_rejects_source_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier = object.__new__(startup.StartupSingletonFrontierSessionBridge)
    glob = object.__new__(GlobDatRipSlotPlan)
    payload = {"exact": "terminal-source"}
    source = hashlib.sha256(
        startup._RULE_DOMAIN + startup._canonical(payload)
    ).hexdigest()
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source, site=SUPPORTED_SITE,
        terminator="call_indirect", allowed_targets=(SUPPORTED_TARGET,),
        authority_kind="root_startup_singleton",
    )
    rule = IndirectSiteRule(
        SUPPORTED_SITE, "call_indirect", (SUPPORTED_TARGET,),
        "root_startup_singleton", source, pin,
    )
    calls: list[tuple[str, float | None]] = []

    def components(
        *_args: object,
        validate_sources: bool = True,
        deadline_monotonic: float | None = None,
    ):
        assert validate_sources is True
        calls.append(("components", deadline_monotonic))
        return payload, (rule,)

    monkeypatch.setattr(startup, "_rule_components", components)
    monkeypatch.setattr(
        startup.StartupSingletonFrontierSessionBridge,
        "canonical_bytes",
        lambda self, deadline=None: (
            calls.append(("frontier", deadline)) or b"frontier"
        ),
    )
    monkeypatch.setattr(
        GlobDatRipSlotPlan,
        "canonical_bytes",
        lambda self, deadline=None: (
            calls.append(("glob", deadline)) or b"glob"
        ),
    )
    deadline = time.monotonic() + 30
    result, publication = (
        startup.bind_startup_singleton_rule_with_canonical_bytes(
            frontier,
            glob,
            deadline_monotonic=deadline,
        )
    )
    assert result.indirect_site_rules == (rule,)
    assert publication == result._state_bytes()
    assert (
        "bind_startup_singleton_rule_with_canonical_bytes"
        in startup.__all__
    )
    assert calls
    assert all(observed == deadline for _name, observed in calls)
    calls.clear()
    assert result.canonical_bytes(deadline)
    assert calls
    assert all(observed == deadline for _name, observed in calls)
    assert result.digest(deadline) == hashlib.sha256(
        result.canonical_bytes(deadline)
    ).hexdigest()
    calls.clear()
    with pytest.raises(startup.StartupSingletonError, match="deadline expired"):
        result.canonical_bytes(time.monotonic() - 1)
    assert calls == []
    _set(result, source_evidence_sha256="0" * 64)
    with pytest.raises(startup.StartupSingletonError, match="stale or cross-spliced"):
        result.canonical_bytes(deadline)


def test_validated_rule_binder_skips_recursive_source_canonicalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier = object.__new__(startup.StartupSingletonFrontierSessionBridge)
    glob = object.__new__(GlobDatRipSlotPlan)
    _set(frontier, _state=b"frontier")
    _set(glob, _state=b"glob")
    payload = {"exact": "validated-terminal-source"}
    source = hashlib.sha256(
        startup._RULE_DOMAIN + startup._canonical(payload)
    ).hexdigest()
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source,
        site=SUPPORTED_SITE,
        terminator="call_indirect",
        allowed_targets=(SUPPORTED_TARGET,),
        authority_kind="root_startup_singleton",
    )
    rule = IndirectSiteRule(
        SUPPORTED_SITE,
        "call_indirect",
        (SUPPORTED_TARGET,),
        "root_startup_singleton",
        source,
        pin,
    )

    def components(
        *_args: object,
        validate_sources: bool = True,
        **_kwargs: object,
    ):
        assert validate_sources is False
        return payload, (rule,)

    monkeypatch.setattr(startup, "_rule_components", components)
    monkeypatch.setattr(
        startup.StartupSingletonFrontierSessionBridge,
        "_fast_validate",
        lambda self: True,
    )
    monkeypatch.setattr(GlobDatRipSlotPlan, "_fast_validate", lambda self: True)
    monkeypatch.setattr(
        startup.StartupSingletonFrontierSessionBridge,
        "canonical_bytes",
        lambda *_args, **_kwargs: pytest.fail("frontier recanonicalized"),
    )
    monkeypatch.setattr(
        GlobDatRipSlotPlan,
        "canonical_bytes",
        lambda *_args, **_kwargs: pytest.fail("glob recanonicalized"),
    )
    result, publication = (
        startup._bind_startup_singleton_rule_from_validated_sources(
            frontier,
            glob,
            frontier_state=b"frontier",
            glob_state=b"glob",
        )
    )
    assert publication == result._state
    with pytest.raises(
        startup.StartupSingletonError,
        match="stale or cross-spliced",
    ):
        startup._bind_startup_singleton_rule_from_validated_sources(
            frontier,
            glob,
            frontier_state=b"wrong",
            glob_state=b"glob",
        )


def test_public_rule_deadline_rejects_before_source_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier = object.__new__(startup.StartupSingletonFrontierSessionBridge)
    glob = object.__new__(GlobDatRipSlotPlan)
    monkeypatch.setattr(
        startup,
        "_rule_components",
        lambda *_args, **_kwargs: pytest.fail("expired binder did source work"),
    )
    with pytest.raises(startup.StartupSingletonError, match="deadline expired"):
        startup.bind_startup_singleton_rule(
            frontier,
            glob,
            deadline_monotonic=time.monotonic() - 1,
        )


def test_public_rule_api_accepts_no_transition_or_caller_authority() -> None:
    parameters = inspect.signature(startup.bind_startup_singleton_rule).parameters
    assert tuple(parameters) == ("frontier", "glob", "deadline_monotonic")
    snapshot_parameters = inspect.signature(
        startup.bind_startup_singleton_rule_with_canonical_bytes
    ).parameters
    assert tuple(snapshot_parameters) == (
        "frontier",
        "glob",
        "deadline_monotonic",
    )
    assert not hasattr(startup, "GlobDatFrontierSessionBridge")

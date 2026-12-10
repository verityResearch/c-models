"""Pure tests for the non-authoritative ordered-startup capability."""

from __future__ import annotations

from dataclasses import fields, replace
import hashlib
import json

import pytest

from src.verification.forward_edge_ordered_startup import (
    BACKEND,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256,
    PHASE1D5_SAFE_FIXTURE_POLICY_SHA256,
    PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_BYTES,
    PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256,
    MainEntryAnchor,
    OrderedStartupPolicy,
    OrderedStartupTransition,
    make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy,
    make_phase1d5_eager_safe_fixture_ordered_startup_policy,
    make_phase1d5_safe_fixture_ordered_startup_policy,
)


def test_factory_mints_exact_non_authoritative_canonical_policy() -> None:
    policy = make_phase1d5_safe_fixture_ordered_startup_policy()

    assert type(policy) is OrderedStartupPolicy
    assert "ordered-startup-capability" in policy.name
    assert "non-authoritative" in policy.name
    assert policy.backend == BACKEND
    assert "ordered-startup-capability" in policy.backend
    assert "non-authoritative" in policy.backend
    assert policy.non_authoritative is True
    assert policy.policy_sha256 == PHASE1D5_SAFE_FIXTURE_POLICY_SHA256
    assert policy.digest() == hashlib.sha256(policy.canonical_bytes()).hexdigest()
    assert policy.root_block_bytes == PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_BYTES
    assert policy.root_block_sha256 == PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256
    assert policy.root_entry_rip == 0x406570
    assert policy.root_call_rip == 0x40658F
    policy.canonical_bytes().decode("ascii")


def test_policy_public_constructor_and_forged_provenance_fail_closed() -> None:
    with pytest.raises(TypeError, match="pinned registry"):
        OrderedStartupPolicy(object())

    forged = object.__new__(OrderedStartupPolicy)
    with pytest.raises((AttributeError, ValueError), match="provenance|stale"):
        forged.canonical_bytes()


def test_policy_tampering_is_detected_on_revalidation() -> None:
    policy = make_phase1d5_safe_fixture_ordered_startup_policy()
    object.__setattr__(policy, "caller_rip", policy.caller_rip + 1)

    with pytest.raises(ValueError, match="caller_rip"):
        policy.canonical_bytes()


def test_eager_factory_remints_profile_bound_policy_without_changing_history(
) -> None:
    historical = make_phase1d5_safe_fixture_ordered_startup_policy()
    eager = make_phase1d5_eager_safe_fixture_ordered_startup_policy()
    historical_payload = json.loads(historical.canonical_bytes())
    eager_payload = json.loads(eager.canonical_bytes())

    assert "loader_profile" not in historical_payload
    assert eager.profile_name == "eager"
    assert eager.policy_sha256 == PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256
    assert eager.policy_sha256 != historical.policy_sha256
    assert eager.root_block_bytes == historical.root_block_bytes
    assert eager_payload["loader_profile"] == {
        "closure_sha256": eager.closure_sha256,
        "environment_sha256": eager.environment_sha256,
        "live_object_policy_sha256": eager.live_object_policy_sha256,
        "loader_policy_sha256": eager.loader_policy_sha256,
        "name": "eager",
    }


@pytest.mark.parametrize(
    "field_name",
    (
        "profile_name",
        "live_object_policy_sha256",
        "environment_sha256",
        "loader_policy_sha256",
        "closure_sha256",
        "_minted_profile_name",
    ),
)
def test_eager_policy_rejects_profile_morph(field_name: str) -> None:
    policy = make_phase1d5_eager_safe_fixture_ordered_startup_policy()
    object.__setattr__(policy, field_name, "historical")

    with pytest.raises(ValueError, match="profile|differs|stale"):
        policy.canonical_bytes()


def test_confined_eager_policy_is_distinct_and_preserves_old_bytes() -> None:
    historical = make_phase1d5_safe_fixture_ordered_startup_policy()
    eager = make_phase1d5_eager_safe_fixture_ordered_startup_policy()
    confined = (
        make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy()
    )
    payload = json.loads(confined.canonical_bytes())

    assert confined.profile_name == "confined-eager"
    assert confined.policy_sha256 == (
        PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
    )
    assert confined.root_sha256 != eager.root_sha256
    assert confined.root_block_bytes == eager.root_block_bytes
    assert confined.root_entry_rip == eager.root_entry_rip
    assert confined.root_call_rip == eager.root_call_rip
    assert confined.root_return_rip == eager.root_return_rip
    assert confined.caller_rip == eager.caller_rip
    assert confined.environment_sha256 == eager.environment_sha256
    assert confined.loader_policy_sha256 == eager.loader_policy_sha256
    assert payload["loader_profile"] == {
        "closure_sha256": confined.closure_sha256,
        "environment_sha256": confined.environment_sha256,
        "live_object_policy_sha256": confined.live_object_policy_sha256,
        "loader_policy_sha256": confined.loader_policy_sha256,
        "name": "confined-eager",
    }

    assert len(historical.canonical_bytes()) == 981
    assert len(eager.canonical_bytes()) == 1_378
    assert hashlib.sha256(historical.canonical_bytes()).hexdigest() == (
        PHASE1D5_SAFE_FIXTURE_POLICY_SHA256
    )
    assert hashlib.sha256(eager.canonical_bytes()).hexdigest() == (
        PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256
    )


@pytest.mark.parametrize(
    "field_name",
    (
        "root_sha256",
        "profile_name",
        "live_object_policy_sha256",
        "closure_sha256",
        "_minted_profile_name",
    ),
)
def test_confined_eager_policy_rejects_cross_profile_morph(
    field_name: str,
) -> None:
    confined = (
        make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy()
    )
    eager = make_phase1d5_eager_safe_fixture_ordered_startup_policy()
    object.__setattr__(confined, field_name, getattr(eager, field_name))

    with pytest.raises(ValueError, match="profile|differs|stale"):
        confined.canonical_bytes()


def test_full_field_copy_cannot_morph_confined_startup_mint() -> None:
    confined = (
        make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy()
    )
    eager = make_phase1d5_eager_safe_fixture_ordered_startup_policy()

    for definition in fields(OrderedStartupPolicy):
        object.__setattr__(
            confined,
            definition.name,
            getattr(eager, definition.name),
        )
    assert confined.policy_sha256 == eager.policy_sha256
    with pytest.raises(ValueError, match="provenance|stale"):
        confined.canonical_bytes()


def test_transition_records_are_exact_frozen_uint_contracts() -> None:
    transition = OrderedStartupTransition(
        17,
        0x40658F,
        0x70000002A200,
        0x7FFF00001000,
        0x7FFF00000FF8,
        0x7FFF10001000,
        0x7FFF10000FF8,
        0,
        0x406595,
        0x406595,
        0x700000000000,
        PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256,
    )
    anchor = MainEntryAnchor(
        17,
        0x51571F,
        0x7FFF00000EF8,
        0x7FFF10000FE8,
        0x7FFF00000F90,
        0x70000002A1CA,
        0x70000002A1CA,
        0x70000002A28B,
        0x406595,
        0x7FFF00000FF0,
        0x70000002A28B,
        0,
        0x406595,
        0x700000000000,
    )

    assert transition.rbp_after == 0
    assert anchor.libc_saved_rbp == 0
    with pytest.raises(AttributeError):
        transition.tid = 18
    with pytest.raises(ValueError, match="malformed"):
        replace(transition, tid=True)
    with pytest.raises(ValueError, match="malformed"):
        replace(anchor, libc_saved_rbp=-1)
    with pytest.raises(ValueError, match="malformed"):
        replace(anchor, libc_load_bias=1 << 64)

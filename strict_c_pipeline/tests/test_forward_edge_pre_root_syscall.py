"""Tests for the independently committed pre-root syscall policy."""

from __future__ import annotations

import hashlib
import json
import pickle
from collections import Counter
from dataclasses import fields

import pytest

from src.verification import forward_edge_pre_root_syscall as POLICY


def test_registry_loads_exact_stable_policy_without_run_or_zero_claims() -> None:
    policy = POLICY.load_phase1d5_pre_root_syscall_policy()

    assert len(policy.rules) == POLICY.RETURNING_SYSCALLS == 197
    assert policy.metadata["normalized_sequence_sha256"] == (
        "3ada987f6c09d9949b49a67c6e3d4f5661d9b9ee655c9bd18ae22fcebe73c6a1"
    )
    assert policy.policy_sha256 == (
        "e54c1273ff830c48ded1be6188b97ec302d4df969bc48886946f577155540a59"
    )
    assert "raw_transcript_sha256" not in policy.metadata
    assert not any("zero" in key for key in policy.metadata)
    assert policy.non_authoritative is True
    assert policy.verifier_authority is False
    assert policy.rollout_authority is False


def test_eager_registry_owns_profile_metadata_and_reuses_only_exact_rules() -> None:
    historical = POLICY.load_phase1d5_pre_root_syscall_policy()
    eager = POLICY.load_phase1d5_eager_pre_root_syscall_policy()

    assert eager.policy_sha256 == POLICY.EAGER_POLICY_SHA256
    assert eager.policy_sha256 != historical.policy_sha256
    assert eager.metadata["name"] == POLICY.EAGER_POLICY_NAME
    assert eager.metadata["live_object_policy_sha256"] == (
        "386d7cba7bc181d6545b5d402964f375a1b14d8ffd34401c4aedf59bbbbcaf9a"
    )
    assert eager.metadata["object_closure_sha256"] == (
        "f3ed18eb47293ccc6090fdbc47ab49ca10f4b68e19a86ffa12d50c1e68c4231d"
    )
    assert eager.metadata["ordered_startup_policy_sha256"] == (
        "31d50354d64317a7d6d1f02d5fd8968286ac97c20bd50c134e5df9467effc987"
    )
    assert eager.rules == historical.rules
    assert eager.metadata["normalized_sequence_sha256"] == (
        historical.metadata["normalized_sequence_sha256"]
    )
    assert eager.non_authoritative is True
    assert eager.verifier_authority is False
    assert eager.rollout_authority is False


def test_confined_registry_owns_full_distinct_rule_table_and_exact_lineage() -> None:
    historical = POLICY.load_phase1d5_pre_root_syscall_policy()
    eager = POLICY.load_phase1d5_eager_pre_root_syscall_policy()
    confined = POLICY.load_phase1d5_confined_eager_pre_root_syscall_policy()

    assert confined.policy_sha256 == POLICY.CONFINED_EAGER_POLICY_SHA256
    assert confined.metadata["name"] == POLICY.CONFINED_EAGER_POLICY_NAME
    assert confined.metadata["normalized_sequence_sha256"] == (
        POLICY.CONFINED_EAGER_NORMALIZED_SEQUENCE_SHA256
    )
    assert confined.metadata["live_object_policy_sha256"] == (
        "fd9a23f5ccda3c67d43eb21911528a814045921fc520c517372350d8163df93a"
    )
    assert confined.metadata["object_closure_sha256"] == (
        "633ab38e1a49d0ed368e758a12468186c28d8642f99645dd1e57d9d32a20eefd"
    )
    assert confined.metadata["ordered_startup_policy_sha256"] == (
        "f025aec6d79c6f6949c5cb040d4c03af7661118c680474c5f2c0d36dbc6ac128"
    )
    assert confined.rules != historical.rules == eager.rules
    assert Counter(rule.object_index for rule in confined.rules) == Counter({
        0: 138,
        1: 48,
        3: 11,
    })
    assert confined.non_authoritative is True
    assert confined.verifier_authority is False
    assert confined.rollout_authority is False


def test_all_pre_root_policy_artifact_raw_bytes_are_pinned() -> None:
    expected = {
        POLICY._ARTIFACT: (
            "108cd36ff1ccfd708ff853c927f2f4a485e7201610a2730cdb8a7f914b1c5e26"
        ),
        POLICY._EAGER_ARTIFACT: (
            "596522e221068495dfa24240cac2eaecb87a2c97fea93d3f1fe2f0f6db06734c"
        ),
        POLICY._CONFINED_EAGER_ARTIFACT: (
            "54543faf9f5086c3802b036a156b7abd42b9d9128c28940f4c1289ffd8e0a36b"
        ),
    }
    assert {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in expected
    } == expected


@pytest.mark.parametrize(
    ("loader_name", "artifact_name"),
    (
        ("load_phase1d5_pre_root_syscall_policy", "_EAGER_ARTIFACT"),
        ("load_phase1d5_pre_root_syscall_policy", "_CONFINED_EAGER_ARTIFACT"),
        ("load_phase1d5_eager_pre_root_syscall_policy", "_ARTIFACT"),
        ("load_phase1d5_eager_pre_root_syscall_policy", "_CONFINED_EAGER_ARTIFACT"),
        ("load_phase1d5_confined_eager_pre_root_syscall_policy", "_ARTIFACT"),
        ("load_phase1d5_confined_eager_pre_root_syscall_policy", "_EAGER_ARTIFACT"),
    ),
)
def test_all_directed_pre_root_policy_artifact_cross_splices_reject(
    loader_name: str,
    artifact_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = getattr(POLICY, loader_name)
    target_attribute = {
        "load_phase1d5_pre_root_syscall_policy": "_ARTIFACT",
        "load_phase1d5_eager_pre_root_syscall_policy": "_EAGER_ARTIFACT",
        "load_phase1d5_confined_eager_pre_root_syscall_policy": (
            "_CONFINED_EAGER_ARTIFACT"
        ),
    }[loader_name]
    monkeypatch.setattr(POLICY, target_attribute, getattr(POLICY, artifact_name))

    with pytest.raises(POLICY.PreRootSyscallPolicyError):
        loader()


def test_external_mint_registry_rejects_full_field_profile_morph() -> None:
    historical = POLICY.load_phase1d5_pre_root_syscall_policy()
    confined = POLICY.load_phase1d5_confined_eager_pre_root_syscall_policy()
    for item in fields(POLICY.PreRootSyscallPolicy):
        object.__setattr__(historical, item.name, getattr(confined, item.name))

    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="state seal"):
        historical.payload_bytes()


def test_eager_registry_compares_the_exact_shared_observation() -> None:
    policy = POLICY.load_phase1d5_eager_pre_root_syscall_policy()
    rows = [rule.observation_payload() for rule in policy.rules]

    match = policy.compare_observation(
        rows,
        policy.metadata["normalized_sequence_sha256"],
        raw_transcript_sha256="3" * 64,
        phase_contract_sha256="4" * 64,
    )

    assert len(match) == 64
    assert match != policy.policy_sha256


def test_eager_registry_rejects_rule_source_or_profile_cross_splice(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = json.loads(POLICY._EAGER_ARTIFACT.read_text(encoding="ascii"))
    document["rules_source_policy_sha256"] = "0" * 64
    forged = tmp_path / "eager-policy.json"
    forged.write_text(json.dumps(document), encoding="ascii")
    monkeypatch.setattr(POLICY, "_EAGER_ARTIFACT", forged)

    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="rule source"):
        POLICY.load_phase1d5_eager_pre_root_syscall_policy()

    monkeypatch.setattr(POLICY, "_EAGER_ARTIFACT", POLICY._ARTIFACT)
    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="shape"):
        POLICY.load_phase1d5_eager_pre_root_syscall_policy()


def test_registry_compares_one_exact_observation() -> None:
    policy = POLICY.load_phase1d5_pre_root_syscall_policy()
    rows = [rule.observation_payload() for rule in policy.rules]

    match = policy.compare_observation(
        rows,
        policy.metadata["normalized_sequence_sha256"],
        raw_transcript_sha256="1" * 64,
        phase_contract_sha256="2" * 64,
    )

    assert len(match) == 64
    assert match != policy.policy_sha256


def test_registry_rejects_current_run_sequence_mismatch() -> None:
    policy = POLICY.load_phase1d5_pre_root_syscall_policy()
    rows = [rule.observation_payload() for rule in policy.rules]
    rows[0] = {**rows[0], "syscall_number": rows[0]["syscall_number"] + 1}

    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="differs"):
        policy.compare_observation(
            rows,
            policy.metadata["normalized_sequence_sha256"],
            raw_transcript_sha256="1" * 64,
            phase_contract_sha256="2" * 64,
        )


@pytest.mark.parametrize("drift", ("short", "long", "reordered"))
def test_registry_rejects_sequence_cardinality_or_order_drift(drift: str) -> None:
    policy = POLICY.load_phase1d5_pre_root_syscall_policy()
    rows = [rule.observation_payload() for rule in policy.rules]
    if drift == "short":
        rows.pop()
    elif drift == "long":
        rows.append(dict(rows[-1]))
    else:
        rows[0], rows[1] = rows[1], rows[0]
    sequence_sha256 = hashlib.sha256(
        json.dumps(
            rows,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()

    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="differs"):
        policy.compare_observation(
            rows,
            sequence_sha256,
            raw_transcript_sha256="1" * 64,
            phase_contract_sha256="2" * 64,
        )


def test_match_digest_is_bound_to_current_run_evidence() -> None:
    policy = POLICY.load_phase1d5_pre_root_syscall_policy()
    rows = [rule.observation_payload() for rule in policy.rules]

    left = policy.compare_observation(
        rows,
        policy.metadata["normalized_sequence_sha256"],
        raw_transcript_sha256="1" * 64,
        phase_contract_sha256="2" * 64,
    )
    right = policy.compare_observation(
        rows,
        policy.metadata["normalized_sequence_sha256"],
        raw_transcript_sha256="3" * 64,
        phase_contract_sha256="4" * 64,
    )

    assert left != right


def test_nested_rule_mutation_breaks_policy_state_seal() -> None:
    policy = POLICY.load_phase1d5_pre_root_syscall_policy()
    object.__setattr__(policy.rules[0], "post_instruction_virtual_address", 0)

    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="state seal"):
        policy.payload_bytes()


def test_artifact_digest_rejects_metadata_tamper(
        tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = json.loads(POLICY._ARTIFACT.read_text(encoding="ascii"))
    document["policy"]["trace_tag"] += 1
    forged = tmp_path / "policy.json"
    forged.write_text(json.dumps(document), encoding="ascii")
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)

    with pytest.raises(POLICY.PreRootSyscallPolicyError):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_registry_rejects_fully_rehashed_replacement(
        tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = json.loads(POLICY._ARTIFACT.read_text(encoding="ascii"))
    document["policy"]["rules"][0]["syscall_number"] += 1
    observed_rows = [
        {key: value for key, value in row.items() if key != "object_size"}
        for row in document["policy"]["rules"]
    ]
    document["policy"]["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(
            observed_rows,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    document["policy_sha256"] = hashlib.sha256(
        POLICY._DOMAIN
        + json.dumps(
            document["policy"],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    forged = tmp_path / "rehashed-policy.json"
    forged.write_text(json.dumps(document), encoding="ascii")
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)

    with pytest.raises(POLICY.PreRootSyscallPolicyError):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_registry_rejects_duplicate_json_keys_before_digest_validation(
        tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forged = tmp_path / "duplicate-policy.json"
    forged.write_text(
        '{"policy":{},"policy":{},"policy_sha256":"' + "0" * 64 + '"}',
        encoding="ascii",
    )
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)

    with pytest.raises(
        POLICY.PreRootSyscallPolicyError, match="duplicate JSON key"
    ):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_registry_rejects_nonfinite_json_before_digest_validation(
        tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forged = tmp_path / "nonfinite-policy.json"
    forged.write_text(
        '{"policy":{"value":NaN},"policy_sha256":"' + "0" * 64 + '"}',
        encoding="ascii",
    )
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)

    with pytest.raises(
        POLICY.PreRootSyscallPolicyError, match="non-finite JSON value"
    ):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_registry_normalizes_oversized_json_integer_parse_failure(
        tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forged = tmp_path / "oversized-integer-policy.json"
    forged.write_text(
        '{"policy":{"value":' + "1" * 5000
        + '},"policy_sha256":"' + "0" * 64 + '"}',
        encoding="ascii",
    )
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)

    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="unavailable"):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_registry_normalizes_deep_json_recursion_failure(
        tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forged = tmp_path / "deep-policy.json"
    forged.write_text("[" * 10_000 + "]" * 10_000, encoding="ascii")
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)

    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="unavailable"):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_registry_fails_closed_without_no_follow_support(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(POLICY.os, "O_NOFOLLOW")

    with pytest.raises(
        POLICY.PreRootSyscallPolicyError, match="no-follow support"
    ):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_registry_rejects_symlink_artifact(
        tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    link = tmp_path / "policy-link.json"
    link.symlink_to(POLICY._ARTIFACT)
    monkeypatch.setattr(POLICY, "_ARTIFACT", link)

    with pytest.raises(POLICY.PreRootSyscallPolicyError, match="unavailable"):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_registry_rejects_oversized_artifact_before_json_parse(
        tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forged = tmp_path / "oversized-policy.json"
    forged.write_bytes(b" " * (POLICY._MAX_ARTIFACT_BYTES + 1))
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)

    with pytest.raises(
        POLICY.PreRootSyscallPolicyError, match="bounded regular file"
    ):
        POLICY.load_phase1d5_pre_root_syscall_policy()


def test_policy_cannot_be_caller_minted_or_pickled() -> None:
    with pytest.raises(TypeError, match="registry-minted"):
        POLICY.PreRootSyscallPolicy(
            object(), metadata={}, rules=(), policy_sha256="0" * 64
        )
    policy = POLICY.load_phase1d5_pre_root_syscall_policy()
    with pytest.raises(TypeError, match="serialized as authority"):
        pickle.dumps(policy)

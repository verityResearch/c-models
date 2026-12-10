"""Tests for independently judged English holdout-v2 evidence."""

from __future__ import annotations

import asyncio
import base64
import copy
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import build_holdout_v2_english as builder
import judge_authority


_REAL_VALIDATE_NATURAL_REFERENCE = builder.validate_natural_reference
_REAL_LOAD_PINNED_TRUST_ROOTS = judge_authority.load_pinned_trust_roots
_REAL_PINNED_TRUST_ROOTS = judge_authority.JudgeSourceAuthority.pinned_trust_roots


@pytest.fixture(autouse=True)
def _stub_expensive_family_replay(monkeypatch):
    monkeypatch.setattr(builder, "validate_natural_reference", lambda _row: None)
    monkeypatch.setattr(
        judge_authority.JudgeSourceAuthority,
        "pinned_trust_roots",
        lambda _self: {
            "semantic_adversarial": {
                SEMANTIC_ROOT["key_id"]: SEMANTIC_ROOT},
            "thought": {THOUGHT_ROOT["key_id"]: THOUGHT_ROOT},
        },
    )


_NOW = datetime.now(timezone.utc).replace(microsecond=0)
_SEMANTIC_PRIVATE = Ed25519PrivateKey.from_private_bytes(bytes.fromhex("11" * 32))
_THOUGHT_PRIVATE = Ed25519PrivateKey.from_private_bytes(bytes.fromhex("22" * 32))


def _trust_root(role, private_key, calibration_marker):
    public = private_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return {
        "schema_version": 1,
        "kind": "ed25519_judge_trust_root",
        "role": role,
        "algorithm": "ed25519",
        "key_id": hashlib.sha256(public).hexdigest(),
        "public_key_base64": base64.b64encode(public).decode("ascii"),
        "calibration_sha256": calibration_marker * 64,
    }


def _signed(kind, version, payload, private_key, root):
    signature = private_key.sign(
        judge_authority.signature_message(kind, version, payload))
    return {
        "schema_version": version,
        "kind": kind,
        "payload": payload,
        "signature": {
            "algorithm": "ed25519",
            "key_id": root["key_id"],
            "value_base64": base64.b64encode(signature).decode("ascii"),
        },
    }


def _request_semantics():
    return {
        "reasoning_effort": "high",
        "temperature": 0,
        "seed": 7,
        "top_p": 1.0,
        "top_k": 0,
        "max_output_tokens": 1024,
        "stop_sequences": [],
        "response_format": "json_object",
    }


def _deployment(
    role, endpoint, lineage, marker, private_key, root, *,
    issued_at=_NOW - timedelta(minutes=5),
    expires_at=_NOW + timedelta(days=1),
):
    contract = judge_authority.current_role_contract(role)
    semantics = _request_semantics()
    payload = {
        "schema_version": 1,
        "kind": "model_deployment_startup_attestation",
        "role": role,
        "endpoint": endpoint,
        "model_name": f"{lineage}-model",
        "lineage_sha256": hashlib.sha256(lineage.encode("utf-8")).hexdigest(),
        "artifact_sha256": marker * 64,
        "runtime_name": "test-runtime",
        "runtime_version": "1.0",
        "runtime_build_sha256": marker * 64,
        **contract,
        "calibration_sha256": marker * 64,
        "request_semantics": semantics,
        "startup": {
            "schema_version": 1,
            "kind": "model_runtime_startup_evidence",
            "startup_nonce": marker * 64,
            "process_identity_sha256": marker * 64,
            "started_at_utc": judge_authority.format_utc(
                issued_at - timedelta(minutes=1)),
            "artifact_sha256": marker * 64,
            "runtime_build_sha256": marker * 64,
            "renderer_sha256": contract["renderer_sha256"],
            "request_semantics_sha256": judge_authority.canonical_sha256(
                semantics),
        },
        "issued_at_utc": judge_authority.format_utc(issued_at),
        "expires_at_utc": judge_authority.format_utc(expires_at),
    }
    return _signed("model_deployment_attestation", 2, payload, private_key, root)


def _resign_deployment(attestation, private_key, root, mutate):
    payload = copy.deepcopy(attestation["payload"])
    mutate(payload)
    return _signed(
        "model_deployment_attestation", 2, payload, private_key, root)


SEMANTIC_ROOT = _trust_root("semantic_adversarial", _SEMANTIC_PRIVATE, "a")
THOUGHT_ROOT = _trust_root("thought", _THOUGHT_PRIVATE, "b")


def _receipt_evidence(
    verifier, authority_context, layer, instruction, response, thought,
):
    role = "thought" if layer == "thought" else "semantic_adversarial"
    attestation = (
        verifier.thought_judge_attestation
        if role == "thought" else verifier.semantic_judge_attestation)
    private_key = _THOUGHT_PRIVATE if role == "thought" else _SEMANTIC_PRIVATE
    root = verifier.thought_judge_trust_root if role == "thought" \
        else verifier.semantic_judge_trust_root
    deployment = attestation["payload"]
    case_id = authority_context["case_id"]
    nonce = hashlib.sha256(f"{case_id}:{layer}".encode("utf-8")).hexdigest()
    system_prompt, user_prompt = judge_authority.render_case_prompts(
        layer,
        instruction=instruction,
        response=response,
        thought=thought or "",
        marker=nonce[:16],
    )
    request = {
        "schema_version": 1,
        "kind": "judge_prompt_request",
        "role": role,
        "layer": layer,
        "endpoint": deployment["endpoint"].rstrip("/") + "/prompt",
        "authority_request_sha256": authority_context[
            "authority_request_sha256"],
        "case_id": case_id,
        "request_nonce": nonce,
        "payload": {
            "prompt": user_prompt,
            "system": system_prompt,
            "json": True,
            "temperature": 0,
            "timeoutMs": 600000,
        },
    }
    outputs = {
        "semantic": {"passed": True, "errors": []},
        "thought": {"derives": True, "rule_used": True, "errors": []},
        "adversarial": {
            "indictment": "",
            "defense": "sound",
            "passed": True,
            "reasoning": "sound",
        },
    }
    output = outputs[layer]
    receipt_payload = {
        "schema_version": 1,
        "kind": "judge_prompt_request_receipt",
        "role": role,
        "layer": layer,
        "deployment_attestation_sha256": judge_authority.canonical_sha256(
            attestation),
        "authority_request_sha256": authority_context[
            "authority_request_sha256"],
        "case_id": case_id,
        "request_nonce": nonce,
        "request_sha256": judge_authority.canonical_sha256(request),
        "response_sha256": judge_authority.canonical_sha256(output),
        "effective_request": deployment["request_semantics"],
        "issued_at_utc": judge_authority.format_utc(
            datetime.now(timezone.utc).replace(microsecond=0)),
    }
    return {
        "request": request,
        "output": output,
        "receipt": _signed(
            "judge_request_receipt", 1, receipt_payload, private_key, root),
    }


class FakeVerifier:
    model_name = "semantic-lineage-model"
    base_url = "https://judge.example"
    adversarial_mode = True
    require_thought = True
    thought_judge_url = "https://thought-judge.example"
    thought_judge_independent = True
    judge_temperature = 0.0
    semantic_judge_attestation = _deployment(
        "semantic_adversarial", base_url, "semantic-lineage", "a",
        _SEMANTIC_PRIVATE, SEMANTIC_ROOT)
    semantic_judge_trust_root = SEMANTIC_ROOT
    thought_judge_attestation = _deployment(
        "thought", thought_judge_url, "thought-lineage", "b",
        _THOUGHT_PRIVATE, THOUGHT_ROOT)
    thought_judge_trust_root = THOUGHT_ROOT

    async def verify_english_response(
        self, instruction, response, thought=None, check=None,
        authority_context=None,
    ):
        assert check is None
        return {
            "success": True,
            "layers": {
                "grammar": True,
                "injection_check": True,
                "oracle": None,
                "sample_binding": None,
                "semantic_judge": True,
                "reasoning_judge": True,
                "adversarial_judge": True,
            },
            "errors": [],
            "authority_evidence": {
                layer: _receipt_evidence(
                    self,
                    authority_context,
                    layer,
                    instruction,
                    response,
                    thought,
                )
                for layer in ("semantic", "thought", "adversarial")
            },
        }


def _row(index, prefix="holdout"):
    generator_descriptor = {
        "schema_version": 1,
        "kind": "english_holdout_generator",
        "model_name": "teacher-model",
        "base_url": "https://teacher.example",
        "reference_promotion_policy_sha256": "c" * 64,
        "candidate_source_sha256": "e" * 64,
        "excluded_diagnostic_pilots_sha256": ["d" * 64],
    }
    return {
        "case_id": f"e-{index:03d}",
        "instruction": f"Given premise {prefix} {index}, derive its direct consequence.",
        "thought": (
            "The premise directly entails the stated consequence by modus ponens, "
            "so the conclusion follows from the supplied rule and fact."),
        "response": f"Therefore, consequence {prefix} {index} follows.",
        "generator_authority": (
            "english-holdout-generator-v1:"
            + builder.canonical_sha256(generator_descriptor)),
        "generator_descriptor": generator_descriptor,
        "generation": {
            "source": "families",
            "family_name": f"family-{prefix}-{index}",
            "global_index": index,
            "complexity": 0,
            "structure_variant": f"variant-{index}",
            "tier": 1,
        },
        "reference_promotion": {
            "policy_sha256": "c" * 64,
            "source_candidate_fingerprint": "8" * 64,
        },
    }


def _build(
    rows=None,
    training=None,
    verifier=None,
    diagnostic_source="9" * 64,
    diagnostic_schema="english-judge-diagnostic-pilot-v1",
    diagnostic_source_corpora=(),
    source_authority=None,
):
    diagnostic_cases = [{"source_fingerprint": diagnostic_source}]
    diagnostic = {
        "schema": diagnostic_schema,
        "non_authoritative": True,
        "cases_sha256": builder.canonical_sha256(diagnostic_cases),
        "cases": diagnostic_cases,
    }
    return asyncio.run(builder.build_certificate(
        rows or [_row(index) for index in range(50)],
        "a" * 64,
        [(training or [_row(900, "training")], "b" * 64)],
        [(diagnostic, "d" * 64)],
        verifier or FakeVerifier(),
        diagnostic_source_corpora=diagnostic_source_corpora,
        source_authority=source_authority,
    ))


def _copy_judge_authority_sources(target: Path) -> None:
    relative_paths = {
        judge_authority._TRUST_ROOT_REGISTRY,
        *(
            path
            for paths in judge_authority._ROLE_RENDERER_SOURCES.values()
            for path in paths
        ),
    }
    for relative in relative_paths:
        source = Path(judge_authority._ROOT) / relative
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())


def test_build_english_certificate_binds_runtime_judge_and_disjointness(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})

    certificate, authority = _build()

    assert authority.startswith("english-evaluation-judge-v2:")
    assert certificate["evaluation_judge_authority"] == authority
    assert len(certificate["entries"]) == 50
    entry = certificate["entries"][0]
    assert entry["judge_authority"] == authority
    assert entry["training_disjoint"] is True
    assert entry["evidence_sha256"] == builder.canonical_sha256(entry["evidence"])


def test_build_certificate_rejects_endpoint_source_drift_before_comparison(
    monkeypatch, tmp_path,
):
    source_root = tmp_path / "source"
    _copy_judge_authority_sources(source_root)
    config_path = source_root / judge_authority._ENDPOINT_CONFIG_SOURCE
    changed = False

    def mutate_after_descriptor(_row):
        nonlocal changed
        if not changed:
            config_path.write_bytes(config_path.read_bytes() + b"\n# drift\n")
            changed = True

    monkeypatch.setattr(builder, "validate_natural_reference", mutate_after_descriptor)
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})

    with pytest.raises(ValueError, match="changed before or during use"):
        with judge_authority.hold_judge_source_authority(
                source_root) as source_authority:
            _build(source_authority=source_authority)


def test_build_certificate_rejects_generator_judge_endpoint_alias(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})
    rows = [_row(index) for index in range(50)]
    for row in rows:
        descriptor = row["generator_descriptor"]
        descriptor["base_url"] = "https://judge.example/"
        row["generator_authority"] = (
            "english-holdout-generator-v1:"
            + builder.canonical_sha256(descriptor))

    with pytest.raises(ValueError, match="judge matches generator endpoint"):
        _build(rows=rows)


def test_build_english_certificate_rejects_training_overlap(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})
    rows = [_row(index) for index in range(50)]

    with pytest.raises(ValueError, match="overlaps bound training data"):
        _build(rows=rows, training=[rows[0]])


def test_build_english_certificate_rejects_missing_adversarial_pass(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})

    class WeakVerifier(FakeVerifier):
        async def verify_english_response(self, *args, **kwargs):
            result = await super().verify_english_response(*args, **kwargs)
            result["layers"]["adversarial_judge"] = None
            return result

    with pytest.raises(ValueError, match="adversarial critique"):
        _build(verifier=WeakVerifier())


def test_build_english_certificate_rejects_unclassifiable_row(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})
    rows = [_row(index) for index in range(50)]
    rows[0].pop("generation")

    with pytest.raises(ValueError, match="not fully classifiable"):
        _build(rows=rows)


def test_runtime_judge_authority_rejects_nonadversarial_verifier():
    verifier = FakeVerifier()
    verifier.adversarial_mode = False

    with pytest.raises(ValueError, match="adversarial mode"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_distinct_endpoints_with_same_lineage():
    verifier = FakeVerifier()
    verifier.thought_judge_attestation = _deployment(
        "thought", verifier.thought_judge_url, "semantic-lineage", "b",
        _THOUGHT_PRIVATE, THOUGHT_ROOT)

    with pytest.raises(ValueError, match="model lineages are not independent"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_artifact_without_sha256():
    verifier = FakeVerifier()
    verifier.semantic_judge_attestation = _resign_deployment(
        verifier.semantic_judge_attestation,
        _SEMANTIC_PRIVATE,
        SEMANTIC_ROOT,
        lambda payload: payload.update(artifact_sha256="caller-label-only"),
    )

    with pytest.raises(ValueError, match="artifact_sha256 must be a lowercase SHA-256"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_attested_endpoint_mismatch():
    verifier = FakeVerifier()
    verifier.semantic_judge_attestation = _deployment(
        "semantic_adversarial", "https://other.example", "semantic-lineage", "a",
        _SEMANTIC_PRIVATE, SEMANTIC_ROOT)

    with pytest.raises(ValueError, match="endpoint does not match runtime"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_nonzero_runtime_temperature():
    verifier = FakeVerifier()
    verifier.judge_temperature = 0.2

    with pytest.raises(ValueError, match="runtime temperature must be zero"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_same_artifact_under_new_lineage():
    verifier = FakeVerifier()

    def reuse_artifact(payload):
        payload["artifact_sha256"] = "a" * 64
        payload["startup"]["artifact_sha256"] = "a" * 64

    verifier.thought_judge_attestation = _resign_deployment(
        verifier.thought_judge_attestation,
        _THOUGHT_PRIVATE,
        THOUGHT_ROOT,
        reuse_artifact,
    )

    with pytest.raises(ValueError, match="model artifacts are not independent"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_same_signing_root(monkeypatch):
    verifier = FakeVerifier()
    shared_thought_root = _trust_root("thought", _SEMANTIC_PRIVATE, "b")
    monkeypatch.setattr(
        judge_authority.JudgeSourceAuthority,
        "pinned_trust_roots",
        lambda _self: {
            "semantic_adversarial": {
                SEMANTIC_ROOT["key_id"]: SEMANTIC_ROOT},
            "thought": {
                shared_thought_root["key_id"]: shared_thought_root},
        },
    )
    verifier.thought_judge_trust_root = shared_thought_root
    verifier.thought_judge_attestation = _deployment(
        "thought", verifier.thought_judge_url, "thought-lineage", "b",
        _SEMANTIC_PRIVATE, shared_thought_root)

    with pytest.raises(ValueError, match="trust roots are not independent"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_unknown_deployment_key():
    verifier = FakeVerifier()
    verifier.semantic_judge_attestation = _resign_deployment(
        verifier.semantic_judge_attestation,
        _SEMANTIC_PRIVATE,
        SEMANTIC_ROOT,
        lambda payload: payload.update(unbound_claim=True),
    )

    with pytest.raises(ValueError, match="keys are not exact"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_unknown_request_semantics_key():
    verifier = FakeVerifier()

    def mutate(payload):
        payload["request_semantics"]["server_default"] = "unbound"

    verifier.semantic_judge_attestation = _resign_deployment(
        verifier.semantic_judge_attestation,
        _SEMANTIC_PRIVATE,
        SEMANTIC_ROOT,
        mutate,
    )

    with pytest.raises(ValueError, match="keys are not exact"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_stale_startup_attestation():
    verifier = FakeVerifier()
    verifier.semantic_judge_attestation = _deployment(
        "semantic_adversarial", verifier.base_url, "semantic-lineage", "a",
        _SEMANTIC_PRIVATE, SEMANTIC_ROOT,
        issued_at=_NOW - timedelta(days=2),
        expires_at=_NOW - timedelta(days=1),
    )

    with pytest.raises(ValueError, match="attestation is stale"):
        builder.runtime_judge_authority(verifier, observation_time=_NOW)


def test_runtime_judge_authority_rejects_forged_signed_payload():
    verifier = FakeVerifier()
    verifier.semantic_judge_attestation = copy.deepcopy(
        verifier.semantic_judge_attestation)
    verifier.semantic_judge_attestation["payload"]["model_name"] = "forged"

    with pytest.raises(ValueError, match="signature verification failed"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_unapproved_calibration():
    verifier = FakeVerifier()
    verifier.semantic_judge_attestation = _resign_deployment(
        verifier.semantic_judge_attestation,
        _SEMANTIC_PRIVATE,
        SEMANTIC_ROOT,
        lambda payload: payload.update(calibration_sha256="c" * 64),
    )

    with pytest.raises(ValueError, match="calibration is not trust-root approved"):
        builder.runtime_judge_authority(verifier)


def test_runtime_judge_authority_rejects_unpinned_self_root(monkeypatch):
    monkeypatch.setattr(
        judge_authority.JudgeSourceAuthority,
        "pinned_trust_roots",
        _REAL_PINNED_TRUST_ROOTS,
    )
    assert _REAL_LOAD_PINNED_TRUST_ROOTS() == {
        "semantic_adversarial": {},
        "thought": {},
    }
    with pytest.raises(ValueError, match="trust root is not pinned"):
        builder.runtime_judge_authority(FakeVerifier())


def test_natural_reference_validation_rejects_oracle_transport_and_accepts_replay():
    import generate_english_candidates as generator
    import select_holdout_v2_english as selector
    source = generator.build_family_candidate(2401, complexity=0, family_index=10)
    promoted = selector.promote_oracle_reference(source)

    _REAL_VALIDATE_NATURAL_REFERENCE(promoted)
    with pytest.raises(ValueError, match="must bind natural-response promotion"):
        _REAL_VALIDATE_NATURAL_REFERENCE(source)


def test_build_certificate_rejects_reference_used_by_diagnostic_pilot(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})

    with pytest.raises(ValueError, match="overlaps a diagnostic pilot"):
        _build(diagnostic_source="8" * 64)


def test_build_certificate_accepts_versioned_natural_and_thought_pilots(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})

    for schema in (
        "english-judge-diagnostic-pilot-v2",
        "english-thought-judge-diagnostic-pilot-v1",
        "english-thought-judge-diagnostic-pilot-v2",
    ):
        certificate, _ = _build(diagnostic_schema=schema)
        assert len(certificate["entries"]) == 50


def test_build_certificate_rejects_diagnostic_source_coordinate_reuse(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})
    source = _row(800, "diagnostic-source")
    source_fingerprint = builder.candidate_fingerprint(source)
    coordinate = builder.source_coordinate(source)
    assert coordinate is not None
    source_digest = "f" * 64
    rows = [_row(index) for index in range(50)]
    for row in rows:
        descriptor = dict(row["generator_descriptor"])
        descriptor.update({
            "excluded_diagnostic_source_corpora_sha256": [source_digest],
            "excluded_diagnostic_source_coordinates_sha256":
                builder.source_coordinates_sha256({coordinate}),
        })
        row["generator_descriptor"] = descriptor
        row["generator_authority"] = (
            "english-holdout-generator-v1:"
            + builder.canonical_sha256(descriptor))
    rows[0]["generation"].update(source["generation"])

    with pytest.raises(ValueError, match="overlaps a diagnostic source coordinate"):
        _build(
            rows=rows,
            diagnostic_source=source_fingerprint,
            diagnostic_source_corpora=[([source], source_digest)],
        )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda result: result["authority_evidence"].pop("thought"),
            "keys are not exact",
        ),
        (
            lambda result: result["authority_evidence"]["semantic"][
                "request"]["payload"].update(prompt="drifted prompt"),
            "does not match the bound case renderer",
        ),
        (
            lambda result: result["authority_evidence"]["adversarial"][
                "output"].update(reasoning="drifted output"),
            "response_sha256 mismatch",
        ),
        (
            lambda result: result["authority_evidence"]["thought"][
                "request"].update(request_nonce=result[
                    "authority_evidence"]["semantic"]["request"]["request_nonce"]),
            "nonce was replayed",
        ),
    ],
)
def test_build_certificate_rejects_missing_replayed_or_drifted_receipts(
    monkeypatch, mutate, message,
):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})

    class TamperedVerifier(FakeVerifier):
        async def verify_english_response(self, *args, **kwargs):
            result = await super().verify_english_response(*args, **kwargs)
            mutate(result)
            return result

    with pytest.raises(ValueError, match=message):
        _build(verifier=TamperedVerifier())


def test_build_certificate_rejects_signed_effective_request_drift(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})

    class DriftedVerifier(FakeVerifier):
        async def verify_english_response(self, *args, **kwargs):
            result = await super().verify_english_response(*args, **kwargs)
            evidence = result["authority_evidence"]["thought"]
            receipt_payload = copy.deepcopy(evidence["receipt"]["payload"])
            receipt_payload["effective_request"]["seed"] += 1
            evidence["receipt"] = _signed(
                "judge_request_receipt",
                1,
                receipt_payload,
                _THOUGHT_PRIVATE,
                THOUGHT_ROOT,
            )
            return result

    with pytest.raises(ValueError, match="effective request does not match"):
        _build(verifier=DriftedVerifier())


def test_build_certificate_rejects_resigned_prompt_for_another_case(monkeypatch):
    monkeypatch.setattr(builder, "verify_thought", lambda _thought: {"passed": True})

    class MisboundVerifier(FakeVerifier):
        async def verify_english_response(self, *args, **kwargs):
            result = await super().verify_english_response(*args, **kwargs)
            evidence = result["authority_evidence"]["semantic"]
            marker = evidence["request"]["request_nonce"][:16]
            wrong_system, wrong_prompt = judge_authority.render_case_prompts(
                "semantic",
                instruction="Given an unrelated easy premise, repeat it.",
                response="The unrelated easy premise follows directly.",
                thought="",
                marker=marker,
            )
            evidence["request"]["payload"].update(
                system=wrong_system,
                prompt=wrong_prompt,
            )
            receipt_payload = copy.deepcopy(evidence["receipt"]["payload"])
            receipt_payload["request_sha256"] = judge_authority.canonical_sha256(
                evidence["request"])
            evidence["receipt"] = _signed(
                "judge_request_receipt",
                1,
                receipt_payload,
                _SEMANTIC_PRIVATE,
                SEMANTIC_ROOT,
            )
            return result

    with pytest.raises(ValueError, match="does not match the bound case renderer"):
        _build(verifier=MisboundVerifier())

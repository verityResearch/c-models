#!/usr/bin/env python3
"""Build independently judged, training-disjoint English holdout-v2 evidence."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
ENGLISH_ROOT = REPO_ROOT / "english_meaning_pipeline"
GEM_ROOT = REPO_ROOT / "gem_pipeline"
if str(ENGLISH_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGLISH_ROOT))
if str(GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(GEM_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src_root_loader import activate_src_root  # noqa: E402

activate_src_root(str(ENGLISH_ROOT))

from src.verification.engine import VerificationEngine, verify_thought  # noqa: E402
from generate_english_candidates import (  # noqa: E402
    candidate_fingerprint,
    novelty_key,
)
import generate_english_candidates as english_candidates  # noqa: E402
from judge_authority import (  # noqa: E402
    SEMANTIC_ROLE,
    THOUGHT_ROLE,
    canonical_sha256 as authority_sha256,
    format_utc,
    hold_judge_source_authority,
    JudgeSourceAuthority,
    validate_case_authority_evidence,
    validate_judge_descriptor,
)
try:
    from .holdout_v2_builder_common import (
        canonical_sha256,
        publish_json_exclusive,
        read_regular_json,
        read_regular_records,
    )
except ImportError:  # Direct script execution from the repository root.
    from holdout_v2_builder_common import (  # type: ignore[no-redef]
        canonical_sha256,
        publish_json_exclusive,
        read_regular_json,
        read_regular_records,
    )
from english_diagnostic_exclusions import (  # noqa: E402
    index_diagnostic_source_coordinates,
    promoted_source_coordinate,
    source_coordinate,
    source_coordinates_sha256,
    validate_diagnostic_pilot,
)


SCHEMA_VERSION = 2
MIN_ROWS = 50
MAX_ROWS = 500


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _sha256(value: Any, label: str) -> str:
    digest = _text(value, label)
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return digest


def runtime_judge_authority(
    verifier: Any,
    *,
    observation_time: datetime | None = None,
    source_authority: JudgeSourceAuthority | None = None,
) -> tuple[str, dict[str, Any]]:
    if source_authority is None:
        with hold_judge_source_authority() as held:
            return runtime_judge_authority(
                verifier,
                observation_time=observation_time,
                source_authority=held,
            )
    semantic_attestation = getattr(verifier, "semantic_judge_attestation", None)
    thought_attestation = getattr(verifier, "thought_judge_attestation", None)
    semantic_root = getattr(verifier, "semantic_judge_trust_root", None)
    thought_root = getattr(verifier, "thought_judge_trust_root", None)
    descriptor = {
        "schema_version": 2,
        "kind": "english_evaluation_judge",
        "adversarial_mode": getattr(verifier, "adversarial_mode", None),
        "require_thought": getattr(verifier, "require_thought", None),
        "semantic_adversarial_judge": semantic_attestation,
        "semantic_adversarial_trust_root": semantic_root,
        "thought_judge": thought_attestation,
        "thought_trust_root": thought_root,
    }
    deployments = validate_judge_descriptor(
        descriptor,
        observation_time=observation_time or datetime.now(timezone.utc),
        semantic_endpoint=_text(
            getattr(verifier, "base_url", None), "judge base_url"),
        thought_endpoint=_text(
            getattr(verifier, "thought_judge_url", None), "thought judge URL"),
        source_authority=source_authority,
    )
    semantic = deployments[SEMANTIC_ROLE]["payload"]
    thought = deployments[THOUGHT_ROLE]["payload"]
    runtime_temperature = getattr(verifier, "judge_temperature", None)
    if runtime_temperature != 0:
        raise ValueError("English holdout judge runtime temperature must be zero")
    if (semantic["request_semantics"]["temperature"] != runtime_temperature
            or thought["request_semantics"]["temperature"] != runtime_temperature):
        raise ValueError("English holdout judge attested temperature does not match runtime")
    if getattr(verifier, "model_name", None) != semantic["model_name"]:
        raise ValueError("English holdout semantic judge model_name does not match runtime")
    if getattr(verifier, "thought_judge_independent", None) is not True:
        raise ValueError("English holdout thought judge must be independently configured")
    digest = canonical_sha256(descriptor)
    return f"english-evaluation-judge-v2:{digest}", descriptor


def generator_authority(descriptor_value: Any) -> tuple[str, Mapping[str, Any]]:
    if not isinstance(descriptor_value, dict):
        raise ValueError("generator_descriptor must be an object")
    descriptor = dict(descriptor_value)
    if descriptor.get("schema_version") != 1:
        raise ValueError("generator_descriptor schema_version must be 1")
    if descriptor.get("kind") not in {
            "english_holdout_generator",
            "english_holdout_deterministic_generator"}:
        raise ValueError("generator_descriptor kind is invalid")
    _text(descriptor.get("model_name"), "generator model_name")
    if descriptor["kind"] == "english_holdout_generator":
        _text(descriptor.get("base_url"), "generator base_url")
    else:
        digest = _text(
            descriptor.get("source_manifest_sha256"),
            "generator source_manifest_sha256")
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("generator source_manifest_sha256 must be a SHA-256")
    return (
        f"english-holdout-generator-v1:{canonical_sha256(descriptor)}",
        descriptor,
    )


def validate_natural_reference(row: Mapping[str, Any]) -> None:
    promotion = row.get("reference_promotion")
    if not isinstance(promotion, Mapping):
        raise ValueError("English holdout reference must bind natural-response promotion")
    from select_holdout_v2_english import (
        REFERENCE_PROMOTION_POLICY_SHA256,
        promote_oracle_reference,
    )
    if promotion.get("policy_sha256") != REFERENCE_PROMOTION_POLICY_SHA256:
        raise ValueError("English holdout reference promotion policy is stale")
    generation = row.get("generation")
    if not isinstance(generation, Mapping):
        raise ValueError("English holdout reference generation metadata is missing")
    try:
        source = english_candidates.build_family_candidate(
            int(generation["global_index"]),
            complexity=int(generation["complexity"]),
            family_index=int(generation["family_index"]),
            family_balance=str(generation.get("family_balance", "registry")),
        )
        source_generation = dict(source.get("generation", {}))
        if "family_topic_bucket" in generation:
            source_generation["family_topic_bucket"] = generation[
                "family_topic_bucket"]
        source["generation"] = source_generation
        expected = promote_oracle_reference(source)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("English holdout natural reference replay failed") from exc
    for field in ("instruction", "thought", "response", "fingerprint",
                  "generation", "reference_promotion"):
        if row.get(field) != expected.get(field):
            raise ValueError(f"English holdout natural reference {field} drifted")
    if str(row.get("response", "")).startswith("Oracle v1:"):
        raise ValueError("English holdout reference is a verifier-side oracle string")


def _keys(rows: Sequence[Any], label: str) -> tuple[set[str], set[str]]:
    fingerprints: set[str] = set()
    semantics: set[str] = set()
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise ValueError(f"{label} row {index} must be an object")
        sample = raw.get("sample", raw)
        if not isinstance(sample, dict):
            raise ValueError(f"{label} row {index}.sample must be an object")
        try:
            fingerprint = candidate_fingerprint(sample)
            semantic = novelty_key(sample, dedup_mode="semantic")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} row {index} is not fully classifiable") from exc
        fingerprints.add(fingerprint)
        semantics.add(semantic)
    return fingerprints, semantics


async def build_certificate(
    rows: Sequence[Any],
    dataset_sha256: str,
    training_corpora: Sequence[tuple[Sequence[Any], str]],
    diagnostic_exclusions: Sequence[tuple[Mapping[str, Any], str]],
    verifier: Any,
    *,
    diagnostic_source_corpora: Sequence[
        tuple[Sequence[Any], str]
    ] = (),
    source_authority: JudgeSourceAuthority | None = None,
) -> tuple[dict[str, Any], str]:
    if source_authority is None:
        with hold_judge_source_authority() as held:
            return await build_certificate(
                rows,
                dataset_sha256,
                training_corpora,
                diagnostic_exclusions,
                verifier,
                diagnostic_source_corpora=diagnostic_source_corpora,
                source_authority=held,
            )
    if not MIN_ROWS <= len(rows) <= MAX_ROWS:
        raise ValueError("English holdout must contain 50..500 rows")
    if not training_corpora:
        raise ValueError("English holdout must bind at least one training corpus")
    if not diagnostic_exclusions:
        raise ValueError("English holdout must bind diagnostic exclusions")
    session_started = datetime.now(timezone.utc).replace(microsecond=0)
    authority, authority_descriptor = runtime_judge_authority(
        verifier,
        observation_time=session_started,
        source_authority=source_authority,
    )
    training_fingerprints: set[str] = set()
    training_semantics: set[str] = set()
    training_hashes = []
    for index, (training_rows, digest) in enumerate(training_corpora):
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"training corpus {index} digest is invalid")
        fingerprints, semantics = _keys(training_rows, f"training corpus {index}")
        training_fingerprints.update(fingerprints)
        training_semantics.update(semantics)
        training_hashes.append(digest)
    if len(set(training_hashes)) != len(training_hashes):
        raise ValueError("training corpus digests must be unique")
    diagnostic_hashes = []
    diagnostic_source_fingerprints: set[str] = set()
    for index, (pilot, digest) in enumerate(diagnostic_exclusions):
        _sha256(digest, f"diagnostic exclusion {index} digest")
        diagnostic_source_fingerprints.update(validate_diagnostic_pilot(
            pilot, f"diagnostic exclusion {index}"))
        diagnostic_hashes.append(digest)
    if len(set(diagnostic_hashes)) != len(diagnostic_hashes):
        raise ValueError("diagnostic exclusion digests must be unique")

    diagnostic_source_hashes: list[str] = []
    diagnostic_source_coordinates: set[tuple[str, int, int]] = set()
    if diagnostic_source_corpora:
        source_rows = []
        for index, (rows_value, digest) in enumerate(diagnostic_source_corpora):
            diagnostic_source_hashes.append(_sha256(
                digest, f"diagnostic source corpus {index} digest"))
            source_rows.append(rows_value)
        if len(set(diagnostic_source_hashes)) != len(diagnostic_source_hashes):
            raise ValueError("diagnostic source corpus digests must be unique")
        coordinates_by_fingerprint = index_diagnostic_source_coordinates(
            source_rows,
            diagnostic_source_fingerprints,
            candidate_fingerprint,
        )
        diagnostic_source_coordinates = set(
            coordinates_by_fingerprint.values())
    diagnostic_coordinate_digest = (
        source_coordinates_sha256(diagnostic_source_coordinates)
        if diagnostic_source_coordinates else None)

    authority_request = {
        "schema_version": 1,
        "kind": "english_holdout_certification_request",
        "session_nonce": secrets.token_hex(32),
        "started_at_utc": format_utc(session_started),
        "dataset_sha256": dataset_sha256,
        "training_corpora_sha256": training_hashes,
        "diagnostic_exclusions_sha256": diagnostic_hashes,
        "evaluation_judge_authority": authority,
    }
    authority_request_sha256 = authority_sha256(authority_request)
    deployments = validate_judge_descriptor(
        authority_descriptor,
        observation_time=session_started,
        semantic_endpoint=_text(
            getattr(verifier, "base_url", None), "judge base_url"),
        thought_endpoint=_text(
            getattr(verifier, "thought_judge_url", None), "thought judge URL"),
        source_authority=source_authority,
    )
    used_receipt_nonces: set[str] = set()

    holdout_fingerprints, holdout_semantics = _keys(rows, "English holdout")
    if len(holdout_fingerprints) != len(rows):
        raise ValueError("English holdout has duplicate fingerprints")
    if len(holdout_semantics) != len(rows):
        raise ValueError("English holdout has duplicate semantic keys")

    entries = []
    identities: set[str] = set()
    for index, raw in enumerate(rows):
        row = dict(raw)
        validate_natural_reference(row)
        case_id = _text(row.get("case_id"), f"English row {index}.case_id")
        if case_id in identities:
            raise ValueError(f"duplicate English case_id: {case_id}")
        identities.add(case_id)
        instruction = _text(row.get("instruction"), f"English case {case_id}.instruction")
        response = _text(row.get("response"), f"English case {case_id}.response")
        thought = _text(row.get("thought"), f"English case {case_id}.thought")
        generator = _text(
            row.get("generator_authority"),
            f"English case {case_id}.generator_authority")
        derived_generator, generator_descriptor = generator_authority(
            row.get("generator_descriptor"))
        if generator != derived_generator:
            raise ValueError(f"English case {case_id} generator authority is not descriptor-bound")
        if generator_descriptor.get("reference_promotion_policy_sha256") != \
                row["reference_promotion"]["policy_sha256"]:
            raise ValueError(f"English case {case_id} generator does not bind reference promotion")
        if generator_descriptor.get("excluded_diagnostic_pilots_sha256") != \
                diagnostic_hashes:
            raise ValueError(f"English case {case_id} diagnostic exclusions are unbound")
        if row["reference_promotion"]["source_candidate_fingerprint"] in \
                diagnostic_source_fingerprints:
            raise ValueError(f"English case {case_id} overlaps a diagnostic pilot")
        bound_source_hashes = generator_descriptor.get(
            "excluded_diagnostic_source_corpora_sha256")
        bound_coordinate_digest = generator_descriptor.get(
            "excluded_diagnostic_source_coordinates_sha256")
        binds_coordinate_exclusions = (
            bound_source_hashes is not None or bound_coordinate_digest is not None)
        if binds_coordinate_exclusions:
            if not diagnostic_source_corpora:
                raise ValueError(
                    f"English case {case_id} diagnostic source corpora are missing")
            if bound_source_hashes != diagnostic_source_hashes:
                raise ValueError(
                    f"English case {case_id} diagnostic source corpora are unbound")
            if bound_coordinate_digest != diagnostic_coordinate_digest:
                raise ValueError(
                    f"English case {case_id} diagnostic source coordinates are unbound")
            if (
                source_coordinate(row) in diagnostic_source_coordinates
                or promoted_source_coordinate(row) in diagnostic_source_coordinates
            ):
                raise ValueError(
                    f"English case {case_id} overlaps a diagnostic source coordinate")
        elif diagnostic_source_corpora:
            raise ValueError(
                f"English case {case_id} does not bind diagnostic source corpora")
        if generator == authority:
            raise ValueError(f"English case {case_id} judge is not independent")
        generator_url = generator_descriptor.get("base_url")
        if generator_url is not None:
            generator_endpoint = source_authority.endpoint_identity(
                generator_url)
            if generator_endpoint is None:
                raise ValueError(
                    f"English case {case_id} generator endpoint is ambiguous")
            for judge_endpoint in (
                    deployments[SEMANTIC_ROLE]["payload"]["endpoint"],
                    deployments[THOUGHT_ROLE]["payload"]["endpoint"]):
                judge_identity = source_authority.endpoint_identity(
                    judge_endpoint)
                if judge_identity is None:
                    raise ValueError(
                        f"English case {case_id} judge endpoint is ambiguous")
                if generator_endpoint == judge_identity:
                    raise ValueError(
                        f"English case {case_id} judge matches generator endpoint")
        fingerprint = candidate_fingerprint(row)
        semantic = novelty_key(row, dedup_mode="semantic")
        if (fingerprint in training_fingerprints
                or semantic in training_semantics):
            raise ValueError(f"English case {case_id} overlaps bound training data")
        thought_shape = verify_thought(thought)
        if not isinstance(thought_shape, dict) or thought_shape.get("passed") is not True:
            raise ValueError(f"English case {case_id} response-shape check failed")
        verdict = await verifier.verify_english_response(
            # The holdout judge is intentionally independent even for rows whose
            # source family carries a deterministic _check. Passing that sidecar
            # would take the oracle-early-return path and skip adversarial critique.
            instruction,
            response,
            thought=thought,
            check=None,
            authority_context={
                "authority_request_sha256": authority_request_sha256,
                "case_id": case_id,
            },
        )
        if not isinstance(verdict, dict) or verdict.get("success") is not True:
            raise ValueError(f"English case {case_id} independent judge rejected")
        layers = verdict.get("layers")
        if not isinstance(layers, dict):
            raise ValueError(f"English case {case_id} judge layers are missing")
        if layers.get("injection_check") is not True:
            raise ValueError(f"English case {case_id} injection check did not pass")
        if layers.get("adversarial_judge") is not True:
            raise ValueError(f"English case {case_id} adversarial critique did not pass")
        validate_case_authority_evidence(
            verdict,
            deployments,
            authority_request_sha256=authority_request_sha256,
            case_id=case_id,
            instruction=instruction,
            response=response,
            thought=thought,
            source_authority=source_authority,
            session_start=session_started,
            session_end=datetime.now(timezone.utc),
            used_nonces=used_receipt_nonces,
            require_complete=True,
        )
        evidence = {
            "case_id": case_id,
            "judge_authority": authority,
            "judge_descriptor": authority_descriptor,
            "generator_descriptor": generator_descriptor,
            "verification": verdict,
            "response_shape": thought_shape,
        }
        entries.append({
            "case_id": case_id,
            "semantic_key": semantic,
            "fingerprint": fingerprint,
            "fully_classifiable": True,
            "training_disjoint": True,
            "checks": {
                "injection": True,
                "adversarial_critique": True,
                "response_shape": True,
            },
            "generator_authority": generator,
            "judge_authority": authority,
            "judge_verdict": "pass",
            "evidence": evidence,
            "evidence_sha256": canonical_sha256(evidence),
        })
    session_completed = datetime.now(timezone.utc).replace(microsecond=0)
    certificate = {
        "schema_version": SCHEMA_VERSION,
        "dataset_sha256": dataset_sha256,
        "training_corpora_sha256": training_hashes,
        "diagnostic_exclusions_sha256": diagnostic_hashes,
        "evaluation_judge_authority": authority,
        "evaluation_judge_descriptor": authority_descriptor,
        "authority_session": {
            "schema_version": 1,
            "kind": "english_holdout_judge_authority_session",
            "request": authority_request,
            "request_sha256": authority_request_sha256,
            "completed_at_utc": format_utc(session_completed),
        },
        "entries": entries,
    }
    return certificate, authority


async def main_async() -> None:
    parser = argparse.ArgumentParser(
        description="Build independently judged English holdout-v2 evidence.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--training-corpus", action="append", required=True)
    parser.add_argument("--diagnostic-exclusion", action="append", required=True)
    parser.add_argument(
        "--diagnostic-source-corpus", action="append", default=[],
        help=("Candidate JSON/JSONL bound by a hardened dataset descriptor to "
              "resolve diagnostic source coordinates"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", default="gpt-4o")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--thought-judge-url", required=True)
    parser.add_argument("--semantic-judge-attestation", required=True)
    parser.add_argument("--semantic-judge-trust-root", required=True)
    parser.add_argument("--thought-judge-attestation", required=True)
    parser.add_argument("--thought-judge-trust-root", required=True)
    args = parser.parse_args()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required for English certification")

    rows, dataset_sha256 = read_regular_json(args.dataset)
    if not isinstance(rows, list):
        raise SystemExit("English holdout dataset must be a JSON array")
    training = []
    for path in args.training_corpus:
        training_rows, digest = read_regular_json(path)
        if not isinstance(training_rows, list):
            raise SystemExit(f"training corpus must be a JSON array: {path}")
        training.append((training_rows, digest))
    diagnostic_exclusions = []
    for path in args.diagnostic_exclusion:
        pilot, digest = read_regular_json(path)
        if not isinstance(pilot, dict):
            raise SystemExit(f"diagnostic exclusion must be a JSON object: {path}")
        diagnostic_exclusions.append((pilot, digest))
    diagnostic_source_corpora = []
    for path in args.diagnostic_source_corpus:
        source_rows, digest = read_regular_records(path)
        diagnostic_source_corpora.append((source_rows, digest))
    verifier = VerificationEngine(
        api_key=api_key,
        model_name=args.model_name,
        base_url=args.base_url,
        adversarial_mode=True,
        thought_judge_url=args.thought_judge_url,
        require_thought=True,
        judge_temperature=0,
    )
    semantic_attestation, _ = read_regular_json(args.semantic_judge_attestation)
    semantic_trust_root, _ = read_regular_json(args.semantic_judge_trust_root)
    thought_attestation, _ = read_regular_json(args.thought_judge_attestation)
    thought_trust_root, _ = read_regular_json(args.thought_judge_trust_root)
    verifier.semantic_judge_attestation = semantic_attestation
    verifier.semantic_judge_trust_root = semantic_trust_root
    verifier.thought_judge_attestation = thought_attestation
    verifier.thought_judge_trust_root = thought_trust_root
    certificate, authority = await build_certificate(
        rows, dataset_sha256, training, diagnostic_exclusions, verifier,
        diagnostic_source_corpora=diagnostic_source_corpora)
    output = publish_json_exclusive(args.output, certificate)
    print(f"English holdout-v2 certificate saved to {output}")
    print(f"evaluation_judge_authority={authority}")


if __name__ == "__main__":
    asyncio.run(main_async())

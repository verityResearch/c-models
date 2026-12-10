"""Domain evidence adapters for a host with separately qualified oracle access.

No CLI, service activation or verifier construction occurs here. The integrating
host supplies its qualified verifier and the existing pipeline admission gate.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

RECORDED_SOURCE = "analyzer_admission_record"


def candidate_quad_sha256(candidate: dict) -> str:
    """Digest of the exact bytes the strict-C admission gate sees (the legacy `reasoning` field is the evidence)."""
    quad = {"instruction": candidate["instruction"], "code": candidate["code"], "testbench": candidate["testbench"],
            "reasoning": candidate["evidence"]}
    return hashlib.sha256(json.dumps(quad, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


async def english_evidence(
    task: dict, candidate: dict, *, binding: str, verifier: Any,
    authority_context: Any,
) -> dict:
    """Collect full existing English evidence from a qualified host verifier.

    Endpoint/model qualification and signature authentication belong to the
    integrating host and corpus consumer, not this evidence projection.
    """
    if task.get("domain") != "english" or candidate.get("instruction") != task.get("instruction"):
        raise ValueError("Domain or instruction mismatch")
    if not isinstance(binding, str) or len(binding) != 64 or any(c not in "0123456789abcdef" for c in binding):
        raise ValueError("Invalid candidate binding")
    if getattr(verifier, "adversarial_mode", None) is not True or authority_context is None:
        raise ValueError("Adversarial verifier and host authority context required")
    if not isinstance(candidate.get("evidence"), str) or not candidate["evidence"].strip():
        raise ValueError("Public explanation required")
    report = await verifier.verify_english_response(
        candidate["instruction"], candidate["response"], thought=candidate["evidence"],
        authority_context=authority_context)
    if not isinstance(report, dict) or type(report.get("success")) is not bool:
        raise ValueError("Malformed English verifier result")
    layers = report.get("layers")
    errors = report.get("errors")
    if (not isinstance(layers, dict) or not isinstance(errors, list)
            or any(not isinstance(error, str) for error in errors)
            or any(value is not None and type(value) is not bool for value in layers.values())):
        raise ValueError("Malformed English layer evidence")
    kind = report.get("failure_kind")
    if kind is not None and not isinstance(kind, str):
        raise ValueError("Malformed English failure kind")
    required = ("grammar", "injection_check", "semantic_judge", "reasoning_judge", "adversarial_judge")
    if report["success"]:
        if (errors or kind or any(layers.get(name) is not True for name in required)
                or any(value is False for value in layers.values())):
            raise ValueError("Incomplete or contradictory English pass")
        authority = report.get("authority_evidence")
        if not isinstance(authority, dict) or not all(authority.get(name) for name in ("semantic", "thought", "adversarial")):
            raise ValueError("Missing English authority evidence")
    infrastructure = bool(kind and ("infrastructure" in kind or "unavailable" in kind))
    return {"status": "unavailable" if infrastructure else "pass" if report["success"] else "fail",
            "scope": "domain", "binding": binding, "validator_sha256": task["validator_sha256"],
            "oracle_report": report, "judge_acceptance_required": True,
            "explanation_contract": "public_evidence_verbatim_in_legacy_thought_field"}


def strict_c_evidence(
    task: dict, candidate: dict, *, binding: str, verifier: Any,
    admit_c_quad: Callable, require_citation: bool = False,
) -> dict:
    """Run the full existing gate and preserve its evidence for final judging.

    A passing report is eligibility evidence, not the judge's acceptance or a
    corpus write. ``binding`` is supplied by the orchestrator for these bytes.
    """
    if task.get("domain") != "strict_c" or candidate.get("instruction") != task.get("instruction"):
        raise ValueError("Domain or instruction mismatch")
    if not isinstance(binding, str) or len(binding) != 64 or any(c not in "0123456789abcdef" for c in binding):
        raise ValueError("Invalid candidate binding")
    # Iterative repairs require the existing stronger testbench profile.
    if getattr(verifier, "container_mode", None) is not True or getattr(verifier, "require_distinct_outputs", None) is not True:
        raise ValueError("Qualified sandbox/distinct-output verifier required")
    image = getattr(verifier, "container_image", "")
    if not isinstance(image, str) or "@sha256:" not in image:
        raise ValueError("Digest-pinned sandbox image required")
    digest = image.rsplit("@sha256:", 1)[1]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid sandbox image digest")
    # Legacy field name, exact public explanation bytes, no private trace claim.
    quad = {key: candidate[key] for key in ("instruction", "code", "testbench")}
    if not isinstance(candidate.get("evidence"), str):
        raise ValueError("Public explanation required")
    quad["reasoning"] = candidate["evidence"]
    report = admit_c_quad(verifier, quad, require_citation=require_citation)
    if not isinstance(report, dict) or type(report.get("admitted")) is not bool:
        raise ValueError("Malformed admission result")
    verification = report.get("verification")
    if not isinstance(verification, dict) or type(verification.get("success")) is not bool:
        raise ValueError("Malformed oracle result")
    kind = verification.get("failure_kind")
    if kind is not None and not isinstance(kind, str):
        raise ValueError("Malformed failure kind")
    if report["admitted"] and verification["success"] is not True:
        raise ValueError("Contradictory admission result")
    infrastructure = bool(kind and ("infrastructure" in kind or "unavailable" in kind
                                    or kind == "forced_edge_unsupported"))
    status = "unavailable" if infrastructure else "pass" if report["admitted"] else "fail"
    return {"status": status, "scope": "domain", "binding": binding,
            "validator_sha256": task["validator_sha256"], "oracle_report": report,
            "sandbox_image": image, "judge_acceptance_required": True,
            "explanation_contract": "public_evidence_verbatim_in_legacy_reasoning_field"}


def strict_c_recorded_evidence(task: dict, candidate: dict, *, binding: str, admission: dict, image: str) -> dict:
    """Domain report from the strict-C analyzer's recorded admission instead of a second run of the same gate.

    The sample was admitted by the pinned analyzer (state-proof mode, digest-pinned sandbox image) and its verification
    result was recorded with the exact bytes it saw. This checks the record is bound to this candidate and shows a full
    pass; it never turns a failed or missing record into a pass.
    """
    if task.get("domain") != "strict_c" or candidate.get("instruction") != task.get("instruction"):
        raise ValueError("Domain or instruction mismatch")
    if not isinstance(binding, str) or len(binding) != 64 or any(c not in "0123456789abcdef" for c in binding):
        raise ValueError("Invalid candidate binding")
    if not isinstance(image, str) or "@sha256:" not in image or len(image.rsplit("@sha256:", 1)[1]) != 64:
        raise ValueError("Digest-pinned sandbox image required")
    if not isinstance(admission, dict) or admission.get("source") != RECORDED_SOURCE:
        raise ValueError("Recorded analyzer admission required")
    if not isinstance(candidate.get("evidence"), str):
        raise ValueError("Public explanation required")
    if admission.get("quad_sha256") != candidate_quad_sha256(candidate):
        raise ValueError("Recorded admission is not bound to this candidate")
    key = admission.get("sample_key")
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid recorded sample key")
    verification = admission.get("verification")
    if not isinstance(verification, dict) or verification.get("success") is not True or verification.get("failure_kind") is not None:
        raise ValueError("Recorded admission is not a clean pass")
    layers = verification.get("layers")
    if not isinstance(layers, dict) or any(layers.get(name) is not True for name in ("static_analysis", "compilation", "execution")):
        raise ValueError("Recorded admission lacks a full verification run")
    discrimination = verification.get("discrimination")
    if not isinstance(discrimination, dict) or discrimination.get("discriminates") is not True or discrimination.get("conclusive") is not True:
        raise ValueError("Recorded admission lacks conclusive discrimination")
    return {"status": "pass", "scope": "domain", "binding": binding, "validator_sha256": task["validator_sha256"],
            "oracle_mode": "recorded_analyzer_admission",
            "oracle_report": {"admitted": True, "verification": verification,
                              "recorded_admission": {k: admission.get(k) for k in (
                                  "sample_key", "quad_sha256", "attempts", "admitted_file_sha256")}},
            "sandbox_image": image, "judge_acceptance_required": True,
            "explanation_contract": "public_evidence_verbatim_in_legacy_reasoning_field"}

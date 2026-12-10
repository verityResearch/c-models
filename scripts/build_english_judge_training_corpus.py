#!/usr/bin/env python3
"""Derive exact-prompt judge SFT records from a protected-free lineage."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from build_holdout_v2_judge_pilot import (  # noqa: E402
    NATURAL_POLARITY_MUTATION,
    build_pilot,
)
from build_holdout_v2_thought_pilot import (  # noqa: E402
    DERIVATION_NEGATIVE_MUTATIONS,
    RULE_NEGATIVE_MUTATIONS,
    build_thought_pilot,
)
from english_diagnostic_exclusions import (  # noqa: E402
    canonical_sha256,
    source_coordinate,
    source_coordinates_sha256,
)
from english_training_lineage import LINEAGE_SCHEMA  # noqa: E402
from generate_english_candidates import (  # noqa: E402
    candidate_fingerprint,
    novelty_key,
    sample_skeleton,
    validate_candidate,
)
from holdout_v2_builder_common import (  # noqa: E402
    read_regular_json_binding,
    read_regular_records_binding,
)
from gem_pipeline.judge_authority import (  # noqa: E402
    SEMANTIC_ROLE,
    THOUGHT_ROLE,
    hold_judge_source_authority,
)


SCHEMA = "english-judge-training-corpus-v1"
RECORD_SCHEMA = "english-judge-sft-record-v1"
SEMANTIC_FILENAME = "semantic-adversarial.sft.jsonl"
THOUGHT_FILENAME = "thought.sft.jsonl"
MANIFEST_FILENAME = "manifest.json"
_LINEAGE_KEYS = {
    "schema",
    "dataset",
    "diagnostic_exclusions",
    "diagnostic_exclusions_sha256",
    "source_shards",
    "sample_fingerprint_count",
    "sample_fingerprints_sha256",
    "semantic_key_count",
    "semantic_keys_sha256",
    "source_coordinate_count",
    "source_coordinates_sha256",
    "family_counts",
    "complexity_counts",
    "structural_key_count",
    "structural_keys_sha256",
    "structural_distribution_sha256",
    "structural_inverse_simpson_numerator",
    "structural_inverse_simpson_denominator",
    "all_rows_oracle_verified",
    "all_rows_semantically_classifiable",
    "all_rows_diagnostic_disjoint",
    "implementation_sources",
    "manifest_sha256",
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _jsonl_bytes(records: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(_canonical_bytes(record) + b"\n" for record in records)


def _sample_payload(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    sample = value.get("sample", value)
    if not isinstance(sample, Mapping):
        raise ValueError(f"{label}.sample must be an object")
    return dict(sample)


def _require_sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _require_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _require_admitted_sample(
    sample: Mapping[str, Any], exclusion_sha256: str, label: str,
) -> None:
    if sample.get("verified") is not True:
        raise ValueError(f"{label} is not verified")
    verification = sample.get("verification")
    if not isinstance(verification, Mapping):
        raise ValueError(f"{label} verification is missing")
    if verification.get("success") is not True \
            or verification.get("method") != "logic_oracle":
        raise ValueError(f"{label} lacks a successful logic-oracle verdict")
    layers = verification.get("layers")
    checks = verification.get("checks")
    if not isinstance(layers, Mapping) or not isinstance(checks, Mapping):
        raise ValueError(f"{label} verification evidence is missing")
    if layers.get("oracle") is not True \
            or layers.get("sample_binding") is not True:
        raise ValueError(f"{label} verification layers are incomplete")
    if checks.get("logic_oracle") is not True \
            or checks.get("sample_binding") is not True \
            or checks.get("thought_gate") is not True:
        raise ValueError(f"{label} verification checks are incomplete")
    source = verification.get("source")
    if not isinstance(source, Mapping) or source.get(
            "diagnostic_exclusions_sha256") != exclusion_sha256:
        raise ValueError(f"{label} diagnostic exclusion binding is stale")


def validate_portable_lineage(
    value: Any,
    rows: Sequence[Any],
    dataset_binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay the portable row facts without reopening historical source paths."""
    if not isinstance(value, Mapping) or set(value) != _LINEAGE_KEYS:
        raise ValueError("English training lineage keys are not exact")
    manifest = dict(value)
    if manifest.get("schema") != LINEAGE_SCHEMA:
        raise ValueError("English training lineage schema is invalid")
    body = {key: item for key, item in manifest.items()
            if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != canonical_sha256(body):
        raise ValueError("English training lineage self-digest mismatch")
    dataset = manifest.get("dataset")
    if not isinstance(dataset, Mapping) or set(dataset) != {
            "sha256", "byte_length", "rows"}:
        raise ValueError("English training lineage dataset binding is invalid")
    expected_dataset = {
        "sha256": _require_sha256(
            dataset_binding.get("sha256"), "training dataset SHA-256"),
        "byte_length": _require_positive_int(
            dataset_binding.get("byte_length"), "training dataset byte length"),
        "rows": len(rows),
    }
    if dict(dataset) != expected_dataset:
        raise ValueError("English training lineage dataset binding drifted")
    if not rows:
        raise ValueError("English judge training requires at least one row")
    for field in (
        "all_rows_oracle_verified",
        "all_rows_semantically_classifiable",
        "all_rows_diagnostic_disjoint",
    ):
        if manifest.get(field) is not True:
            raise ValueError(f"English training lineage {field} is not true")
    exclusion_binding = manifest.get("diagnostic_exclusions")
    exclusion_sha256 = _require_sha256(
        manifest.get("diagnostic_exclusions_sha256"),
        "diagnostic exclusion binding",
    )
    if not isinstance(exclusion_binding, Mapping) or canonical_sha256(
            exclusion_binding) != exclusion_sha256:
        raise ValueError("diagnostic exclusion binding digest mismatch")

    fingerprints: set[str] = set()
    semantic_keys: set[str] = set()
    coordinates: set[tuple[str, int, int]] = set()
    family_counts: Counter[str] = Counter()
    complexity_counts: Counter[int] = Counter()
    structure_counts: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        label = f"training row {index}"
        sample = _sample_payload(raw, label)
        _require_admitted_sample(sample, exclusion_sha256, label)
        fingerprint = candidate_fingerprint(sample)
        if sample.get("fingerprint") != fingerprint:
            raise ValueError(f"{label} fingerprint is stale")
        if fingerprint in fingerprints:
            raise ValueError(f"{label} duplicates a training fingerprint")
        fingerprints.add(fingerprint)
        coordinate = source_coordinate(sample)
        if coordinate is None or coordinate in coordinates:
            raise ValueError(f"{label} source coordinate is missing or duplicated")
        coordinates.add(coordinate)
        semantic = novelty_key(sample, dedup_mode="semantic")
        if semantic in semantic_keys:
            raise ValueError(f"{label} duplicates a semantic key")
        semantic_keys.add(semantic)
        structure_counts[sample_skeleton(sample)] += 1
        valid, errors = validate_candidate(sample)
        if not valid:
            raise ValueError(
                f"{label} fails current oracle replay: {'; '.join(errors)}")
        family_counts[coordinate[0]] += 1
        complexity_counts[coordinate[2]] += 1
        samples.append(sample)

    expected_facts = {
        "sample_fingerprint_count": len(fingerprints),
        "sample_fingerprints_sha256": canonical_sha256(sorted(fingerprints)),
        "semantic_key_count": len(semantic_keys),
        "semantic_keys_sha256": canonical_sha256(sorted(semantic_keys)),
        "source_coordinate_count": len(coordinates),
        "source_coordinates_sha256": source_coordinates_sha256(coordinates),
        "family_counts": dict(sorted(family_counts.items())),
        "complexity_counts": {
            str(key): count for key, count in sorted(complexity_counts.items())
        },
        "structural_key_count": len(structure_counts),
        "structural_keys_sha256": canonical_sha256(sorted(structure_counts)),
        "structural_distribution_sha256": canonical_sha256(sorted(
            [key, count] for key, count in structure_counts.items()
        )),
        "structural_inverse_simpson_numerator": len(samples) ** 2,
        "structural_inverse_simpson_denominator": sum(
            count * count for count in structure_counts.values()
        ),
    }
    for field, expected in expected_facts.items():
        if manifest.get(field) != expected:
            raise ValueError(f"English training lineage {field} drifted")
    return {**manifest, "samples": samples}


def _marker(role: str, layer: str, case: Mapping[str, Any]) -> str:
    material = "\0".join((
        SCHEMA,
        role,
        layer,
        str(case["case_id"]),
        str(case["source_fingerprint"]),
    )).encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:16]


def _semantic_target(layer: str, passed: bool) -> dict[str, Any]:
    if layer == "semantic":
        return {
            "errors": [] if passed else [
                "The response contains a material logic or verdict error."
            ],
            "passed": passed,
        }
    if passed:
        return {
            "defense": "The response is supported by the instruction.",
            "indictment": "No material error.",
            "passed": True,
            "reasoning": (
                "The explicit verdict and explanation are logically consistent."
            ),
        }
    return {
        "defense": "No valid defense cures the error.",
        "indictment": "The response conflicts with the instruction.",
        "passed": False,
        "reasoning": (
            "The explicit verdict or explanation contains a material logic error."
        ),
    }


def _thought_target(derives: bool, rule_used: bool) -> dict[str, Any]:
    errors = []
    if not derives:
        errors.append("The thought does not derive the response.")
    if not rule_used:
        errors.append("A named rule is irrelevant or misapplied.")
    return {
        "derives": derives,
        "errors": errors,
        "rule_used": rule_used,
    }


def _record(
    *,
    role: str,
    layer: str,
    case: Mapping[str, Any],
    system_prompt: str,
    user_prompt: str,
    target: Mapping[str, Any],
) -> dict[str, Any]:
    target_text = _canonical_bytes(target).decode("utf-8")
    return {
        "schema": RECORD_SCHEMA,
        "record_id": f"{role}:{layer}:{case['case_id']}",
        "role": role,
        "layer": layer,
        "source_fingerprint": case["source_fingerprint"],
        "family_name": case["family_name"],
        "mutation": case["mutation"],
        "marker": _marker(role, layer, case),
        "expected": dict(target),
        "target_sha256": _sha256_bytes(target_text.encode("utf-8")),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_text},
        ],
    }


def build_training_corpora(
    rows: Sequence[Any],
    lineage: Mapping[str, Any],
    dataset_binding: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic semantic/adversarial and thought SFT records."""
    validated = validate_portable_lineage(lineage, rows, dataset_binding)
    samples = validated.pop("samples")
    if len(samples) % len(DERIVATION_NEGATIVE_MUTATIONS) != 0:
        raise ValueError(
            "training source count must balance the thought mutation catalog")
    semantic_pilot = build_pilot(
        samples,
        [],
        pair_count=len(samples),
        valid_response_source="family_natural_response",
    )
    thought_pilot = build_thought_pilot(samples, semantic_pilot)
    semantic_records: list[dict[str, Any]] = []
    thought_records: list[dict[str, Any]] = []
    with hold_judge_source_authority(REPO_ROOT) as authority:
        for case in semantic_pilot["cases"]:
            for layer in ("semantic", "adversarial"):
                marker = _marker(SEMANTIC_ROLE, layer, case)
                system_prompt, user_prompt = authority.render_case_prompts(
                    layer,
                    instruction=str(case["instruction"]),
                    response=str(case["response"]),
                    thought="",
                    marker=marker,
                )
                semantic_records.append(_record(
                    role=SEMANTIC_ROLE,
                    layer=layer,
                    case=case,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    target=_semantic_target(layer, bool(case["expected_pass"])),
                ))
        for case in thought_pilot["cases"]:
            marker = _marker(THOUGHT_ROLE, "thought", case)
            system_prompt, user_prompt = authority.render_case_prompts(
                "thought",
                instruction=str(case["instruction"]),
                response=str(case["response"]),
                thought=str(case["thought"]),
                marker=marker,
            )
            thought_records.append(_record(
                role=THOUGHT_ROLE,
                layer="thought",
                case=case,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                target=_thought_target(
                    bool(case["expected_derives"]),
                    bool(case["expected_rule_used"]),
                ),
            ))
        renderer_contracts = {
            SEMANTIC_ROLE: dict(authority.role_contract(SEMANTIC_ROLE)),
            THOUGHT_ROLE: dict(authority.role_contract(THOUGHT_ROLE)),
        }

    semantic_bytes = _jsonl_bytes(semantic_records)
    thought_bytes = _jsonl_bytes(thought_records)
    source_bindings = []
    for relative in (
        "scripts/build_english_judge_training_corpus.py",
        "scripts/build_holdout_v2_judge_pilot.py",
        "scripts/build_holdout_v2_thought_pilot.py",
        "gem_pipeline/judge_authority.py",
        "english_meaning_pipeline/src/verification/judge_prompts.py",
    ):
        payload = (REPO_ROOT / relative).read_bytes()
        source_bindings.append({
            "path": relative,
            "byte_length": len(payload),
            "sha256": _sha256_bytes(payload),
        })
    manifest_body = {
        "schema": SCHEMA,
        "non_authoritative": True,
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        "training_run_authority": False,
        "model_authority": False,
        "source_dataset": dict(dataset_binding),
        "source_lineage_manifest_sha256": validated["manifest_sha256"],
        "source_lineage_file_sha256": None,
        "source_count": len(samples),
        "semantic_pilot_cases_sha256": semantic_pilot["cases_sha256"],
        "thought_pilot_cases_sha256": thought_pilot["cases_sha256"],
        "mutation_catalog": {
            "semantic_negative": [NATURAL_POLARITY_MUTATION],
            "thought_derivation_negative": list(
                DERIVATION_NEGATIVE_MUTATIONS),
            "thought_rule_negative": list(RULE_NEGATIVE_MUTATIONS),
        },
        "renderer_contracts": renderer_contracts,
        "corpora": {
            SEMANTIC_ROLE: {
                "file_name": SEMANTIC_FILENAME,
                "records": len(semantic_records),
                "records_sha256": canonical_sha256(semantic_records),
                "byte_length": len(semantic_bytes),
                "sha256": _sha256_bytes(semantic_bytes),
            },
            THOUGHT_ROLE: {
                "file_name": THOUGHT_FILENAME,
                "records": len(thought_records),
                "records_sha256": canonical_sha256(thought_records),
                "byte_length": len(thought_bytes),
                "sha256": _sha256_bytes(thought_bytes),
            },
        },
        "implementation_sources": source_bindings,
    }
    return semantic_records, thought_records, manifest_body


def _publish_bytes_exclusive(path: Path, payload: bytes) -> None:
    path = Path(os.path.abspath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing file: {path}")
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o444)
        os.link(temporary, path, follow_symlinks=False)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except FileExistsError as exc:
        raise FileExistsError(
            f"refusing to overwrite existing file: {path}") from exc
    finally:
        temporary.unlink(missing_ok=True)
    published = path.stat()
    if not stat.S_ISREG(published.st_mode) or published.st_nlink != 1:
        raise RuntimeError(f"published training artifact is not singly linked: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-corpus", required=True)
    parser.add_argument("--training-lineage", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    rows, dataset_binding = read_regular_records_binding(args.training_corpus)
    lineage, lineage_binding = read_regular_json_binding(args.training_lineage)
    semantic, thought, manifest_body = build_training_corpora(
        rows, lineage, dataset_binding)
    manifest_body["source_lineage_file_sha256"] = lineage_binding["sha256"]
    manifest = {
        **manifest_body,
        "manifest_sha256": canonical_sha256(manifest_body),
    }
    output_dir = Path(os.path.abspath(args.output_dir))
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(
            f"refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True, mode=0o700)
    _publish_bytes_exclusive(
        output_dir / SEMANTIC_FILENAME, _jsonl_bytes(semantic))
    _publish_bytes_exclusive(
        output_dir / THOUGHT_FILENAME, _jsonl_bytes(thought))
    _publish_bytes_exclusive(
        output_dir / MANIFEST_FILENAME, _canonical_bytes(manifest) + b"\n")
    print(
        "English judge training corpora saved to "
        f"{output_dir} ({len(semantic)} semantic/adversarial, "
        f"{len(thought)} thought records, {manifest['manifest_sha256']})"
    )


if __name__ == "__main__":
    main()

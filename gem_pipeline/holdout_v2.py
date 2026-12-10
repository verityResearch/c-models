"""Fail-closed loader for manifest-bound capability holdout-v2 artifacts."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import hashlib
import importlib.util
import sys
from typing import Any, Iterator, Mapping, Sequence
import unicodedata

try:
    from .checkpoint_metadata import RegularFileSnapshot, snapshot_regular_file
    from .judge_authority import (
        SEMANTIC_ROLE,
        THOUGHT_ROLE,
        JudgeSourceAuthority,
        hold_judge_source_authority,
        validate_authority_session,
        validate_case_authority_evidence,
        validate_judge_descriptor,
    )
except ImportError:  # Script-local imports used by repository entry points.
    from checkpoint_metadata import RegularFileSnapshot, snapshot_regular_file
    from judge_authority import (  # type: ignore[no-redef]
        SEMANTIC_ROLE,
        THOUGHT_ROLE,
        JudgeSourceAuthority,
        hold_judge_source_authority,
        validate_authority_session,
        validate_case_authority_evidence,
        validate_judge_descriptor,
    )


SCHEMA_VERSION = 2
MANIFEST_KIND = "capability_holdout_v2"
STRICT_C_MIN_ROWS = 100
STRICT_C_MAX_ROWS = 500
STRICT_C_MIN_FAMILIES = 10
ENGLISH_MIN_ROWS = 50
ENGLISH_MAX_ROWS = 500
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_C_SKEL_FN = re.compile(r"f_\d+")
_C_SKEL_NUM = re.compile(r"-?\d+")
_C_SKEL_WS = re.compile(r"\s+")
_ENGLISH_KEY_MODULE = None
_ENGLISH_DIAGNOSTIC_MODULE = None


@dataclass(frozen=True)
class HoldoutV2Bundle:
    """Validated immutable contents used by one capability-evaluation call."""

    manifest_sha256: str
    strict_c_rows: tuple[Mapping[str, Any], ...]
    english_rows: tuple[Mapping[str, Any], ...]
    strict_c_family_counts: Mapping[str, int]
    mutation_catalog: tuple[str, ...]
    english_judge_authority: str
    english_judge_descriptor: Mapping[str, Any]


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _sha256(value: Any, label: str) -> str:
    value = _text(value, label)
    if _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _bool_true(value: Any, label: str) -> None:
    if value is not True:
        raise ValueError(f"{label} must be true")


def _evidence(value: Any, digest: Any, label: str) -> Mapping[str, Any]:
    evidence = _object(value, f"{label}.evidence")
    expected = _sha256(digest, f"{label}.evidence_sha256")
    encoded = json.dumps(
        evidence, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != expected:
        raise ValueError(f"{label} evidence digest mismatch")
    return evidence


def _endpoint_identity(
    source_authority: JudgeSourceAuthority,
    value: Any,
    label: str,
) -> str:
    identity = source_authority.endpoint_identity(value)
    if identity is None:
        raise ValueError(f"{label} must be an unambiguous prompt endpoint")
    return str(identity)


def _natural_reference_promotion(
    row: Mapping[str, Any], generator: Mapping[str, Any], case_id: str,
) -> None:
    promotion = _object(
        row.get("reference_promotion"),
        f"english case {case_id} reference promotion")
    if promotion.get("schema") != "english-holdout-natural-reference-v1":
        raise ValueError(f"english case {case_id} reference promotion schema is invalid")
    policy = _sha256(
        promotion.get("policy_sha256"),
        f"english case {case_id} reference promotion policy")
    if generator.get("reference_promotion_policy_sha256") != policy:
        raise ValueError(f"english case {case_id} generator does not bind reference promotion")
    for field in ("source_candidate_fingerprint", "source_triplet_sha256",
                  "source_check_sha256", "natural_response_sha256"):
        _sha256(promotion.get(field), f"english case {case_id} promotion {field}")
    response = _text(row.get("response"), f"english case {case_id}.response")
    if response.startswith("Oracle v1:"):
        raise ValueError(f"english case {case_id} reference is a verifier-side oracle string")
    if hashlib.sha256(response.encode("utf-8")).hexdigest() != \
            promotion.get("natural_response_sha256"):
        raise ValueError(f"english case {case_id} natural response digest mismatch")
    generation = _object(
        row.get("generation"), f"english case {case_id} generation metadata")
    if promotion.get("family_name") != generation.get("family_name"):
        raise ValueError(f"english case {case_id} promotion family mismatch")
    for field in ("family_index", "global_index", "complexity"):
        value = promotion.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"english case {case_id} promotion {field} is invalid")
        if value != generation.get(field):
            raise ValueError(f"english case {case_id} promotion {field} mismatch")
    _sha256(generator.get("candidate_source_sha256"),
            f"english case {case_id} candidate source")
    excluded = _array(
        generator.get("excluded_diagnostic_pilots_sha256"),
        f"english case {case_id} excluded diagnostic pilots")
    if not excluded:
        raise ValueError(f"english case {case_id} must bind excluded diagnostic pilots")
    for index, digest in enumerate(excluded):
        _sha256(digest, f"english case {case_id} excluded pilot {index}")


def _json(snapshot: RegularFileSnapshot, label: str) -> Any:
    try:
        with snapshot.open_text(encoding="utf-8") as handle:
            return json.load(
                handle,
                object_pairs_hook=lambda pairs: _reject_duplicate_object_pairs(
                    pairs, label),
                parse_constant=lambda value: _reject_nonfinite_json_constant(
                    value, label),
                parse_float=lambda value: _parse_finite_json_float(value, label),
            )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from exc


def _records(snapshot: RegularFileSnapshot, label: str) -> list[Any]:
    with snapshot.open_binary() as handle:
        payload = handle.read()
    try:
        text = payload.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=lambda pairs: _reject_duplicate_object_pairs(
                pairs, label),
            parse_constant=lambda value: _reject_nonfinite_json_constant(
                value, label),
            parse_float=lambda value: _parse_finite_json_float(value, label),
        )
    except json.JSONDecodeError:
        rows = []
        try:
            for line in text.splitlines():
                if line.strip():
                    rows.append(json.loads(
                        line,
                        object_pairs_hook=lambda pairs: \
                            _reject_duplicate_object_pairs(pairs, label),
                        parse_constant=lambda value: \
                            _reject_nonfinite_json_constant(value, label),
                        parse_float=lambda value: \
                            _parse_finite_json_float(value, label),
                    ))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} is not valid JSON or JSONL") from exc
        return rows
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("samples", "data", "rows"):
            rows = value.get(key)
            if isinstance(rows, list):
                return rows
    raise ValueError(f"{label} does not contain a record array")


def _reject_duplicate_object_pairs(
    pairs: list[tuple[str, Any]], label: str,
) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"{label} contains duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_nonfinite_json_constant(value: str, label: str) -> Any:
    raise ValueError(f"{label} contains non-finite JSON number: {value}")


def _parse_finite_json_float(value: str, label: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{label} contains non-finite JSON number: {value}")
    return parsed


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")).hexdigest()


def _strict_quad(row: Any, label: str) -> Mapping[str, Any]:
    item = _object(row, label)
    quad = item.get("quadruplet", item)
    return _object(quad, f"{label}.quadruplet")


def _strict_fingerprint(row: Any, label: str) -> str:
    quad = _strict_quad(row, label)
    return _canonical_sha256({
        field: _text(quad.get(field), f"{label}.{field}")
        for field in ("instruction", "code", "testbench")
    })


def _strict_skeleton(row: Any, label: str) -> str:
    code = _text(_strict_quad(row, label).get("code"), f"{label}.code")
    value = _C_SKEL_FN.sub("f", code)
    value = _C_SKEL_NUM.sub("N", value)
    return _C_SKEL_WS.sub(" ", value).strip()


def _english_key_module():
    global _ENGLISH_KEY_MODULE
    if _ENGLISH_KEY_MODULE is not None:
        return _ENGLISH_KEY_MODULE
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    path = scripts_dir / "generate_english_candidates.py"
    inserted = str(scripts_dir) not in sys.path
    if inserted:
        sys.path.insert(0, str(scripts_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "_cmodels_holdout_v2_english_keys", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load English keys from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _ENGLISH_KEY_MODULE = module
    finally:
        if inserted:
            sys.path.remove(str(scripts_dir))
    return _ENGLISH_KEY_MODULE


def _english_diagnostic_module():
    global _ENGLISH_DIAGNOSTIC_MODULE
    if _ENGLISH_DIAGNOSTIC_MODULE is not None:
        return _ENGLISH_DIAGNOSTIC_MODULE
    path = Path(__file__).resolve().parent.parent / \
        "scripts/english_diagnostic_exclusions.py"
    spec = importlib.util.spec_from_file_location(
        "_cmodels_holdout_v2_english_diagnostics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load English diagnostic exclusions from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _ENGLISH_DIAGNOSTIC_MODULE = module
    return _ENGLISH_DIAGNOSTIC_MODULE


def _english_sample(row: Any, label: str) -> Mapping[str, Any]:
    item = _object(row, label)
    return _object(item.get("sample", item), f"{label}.sample")


def _english_keys(row: Any, label: str) -> tuple[str, str]:
    sample = dict(_english_sample(row, label))
    module = _english_key_module()
    try:
        return (
            str(module.candidate_fingerprint(sample)),
            str(module.novelty_key(sample, dedup_mode="semantic")),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not fully classifiable") from exc


def _bound_path(root: Path, relative: Any, label: str) -> Path:
    text = _text(relative, f"{label}.path")
    candidate = Path(text)
    if candidate.is_absolute():
        raise ValueError(f"{label}.path must be repository-relative")
    lexical = Path(os.path.abspath(root / candidate))
    try:
        if os.path.commonpath((str(root), str(lexical))) != str(root):
            raise ValueError(f"{label}.path must be repository-relative")
    except ValueError as exc:
        raise ValueError(f"{label}.path must be repository-relative") from exc
    if lexical.resolve(strict=False) != lexical:
        raise ValueError(f"{label}.path must not traverse symlinks")
    return lexical


def _snapshot_binding(
    stack: ExitStack,
    root: Path,
    binding_value: Any,
    label: str,
) -> tuple[RegularFileSnapshot, Mapping[str, Any]]:
    binding = _object(binding_value, label)
    path = _bound_path(root, binding.get("path"), label)
    expected = _sha256(binding.get("sha256"), f"{label}.sha256")
    snapshot = stack.enter_context(snapshot_regular_file(path, label=label))
    _require_singly_linked(snapshot, label)
    if snapshot.sha256 != expected:
        raise ValueError(f"{label} digest does not match manifest")
    expected_length = binding.get("byte_length")
    if (isinstance(expected_length, bool) or not isinstance(expected_length, int)
            or expected_length < 1):
        raise ValueError(f"{label}.byte_length must be a positive integer")
    with snapshot.open_binary() as handle:
        actual_length = len(handle.read())
    if actual_length != expected_length:
        raise ValueError(f"{label} byte length does not match manifest")
    return snapshot, binding


def _require_singly_linked(snapshot: RegularFileSnapshot, label: str) -> None:
    """Reject filesystem aliases while the immutable snapshot is held."""
    try:
        file_stat = os.lstat(snapshot.source_path)
    except OSError as exc:
        raise ValueError(f"{label} link identity could not be inspected") from exc
    if file_stat.st_nlink != 1:
        raise ValueError(f"{label} must be a singly-linked regular file")
    snapshot.assert_unchanged()


def _unique_case_rows(rows: Sequence[Any], label: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, raw in enumerate(rows):
        row = _object(raw, f"{label}[{index}]")
        case_id = _text(row.get("case_id"), f"{label}[{index}].case_id")
        if case_id in indexed:
            raise ValueError(f"{label} has duplicate case_id: {case_id}")
        indexed[case_id] = row
    return indexed


def _canonical_strict_family(value: Any, label: str) -> str:
    family = _text(value, label)
    return " ".join(unicodedata.normalize("NFKC", family).split()).casefold()


def _validate_strict_c_contract(
    lane_value: Any,
    dataset_snapshot: RegularFileSnapshot,
    certificate_snapshot: RegularFileSnapshot,
    dataset_binding: Mapping[str, Any],
    training_rows: Sequence[Sequence[Any]],
    training_digests: Sequence[str],
    *,
    minimum_rows: int,
    maximum_rows: int,
    minimum_families: int,
    certificate_schema_version: int,
    certificate_kind: str | None,
) -> tuple[tuple[Mapping[str, Any], ...], Mapping[str, int], tuple[str, ...]]:
    lane = _object(lane_value, "strict_c")
    declared_rows = dataset_binding.get("row_count")
    if (isinstance(declared_rows, bool) or not isinstance(declared_rows, int)
            or not minimum_rows <= declared_rows <= maximum_rows):
        raise ValueError(
            f"strict_c row_count must be in {minimum_rows}..{maximum_rows}")
    if lane.get("admission_contract") != "admit_c_quad_current":
        raise ValueError("strict_c must bind current admit_c_quad admission")
    catalog_raw = _array(lane.get("mutation_catalog"), "strict_c.mutation_catalog")
    catalog = tuple(_text(item, "strict_c mutation id") for item in catalog_raw)
    if len(catalog) < 3 or len(set(catalog)) != len(catalog):
        raise ValueError("strict_c mutation catalog must contain at least three unique ids")

    rows_raw = _array(_json(dataset_snapshot, "strict_c dataset"), "strict_c dataset")
    if len(rows_raw) != declared_rows:
        raise ValueError("strict_c dataset row count does not match manifest")
    rows_by_id = _unique_case_rows(rows_raw, "strict_c dataset")
    families = Counter()
    for case_id, row in rows_by_id.items():
        family = _text(row.get("family"), f"strict_c case {case_id}.family")
        quad = _object(row.get("quadruplet"), f"strict_c case {case_id}.quadruplet")
        for field in ("instruction", "code", "testbench"):
            _text(quad.get(field), f"strict_c case {case_id}.{field}")
        families[_canonical_strict_family(
            family, f"strict_c case {case_id}.family")] += 1
    if len(families) < minimum_families:
        raise ValueError(
            f"strict_c family stratification requires at least "
            f"{minimum_families} families")
    if max(families.values()) > 2 * min(families.values()):
        raise ValueError("strict_c family counts exceed the 2:1 balance bound")

    certificate = _object(_json(certificate_snapshot, "strict_c certificate"),
                          "strict_c certificate")
    if certificate.get("schema_version") != certificate_schema_version:
        raise ValueError(
            f"strict_c certificate must use schema version "
            f"{certificate_schema_version}")
    if certificate_kind is None:
        supplemental_keys = {
            "kind", "generator_family_group_profile",
            "generator_family_groups",
        }
        if supplemental_keys.intersection(certificate):
            raise ValueError(
                "ordinary strict_c certificate must not claim a supplemental profile")
    else:
        if certificate.get("kind") != certificate_kind:
            raise ValueError("strict_c supplemental certificate kind is invalid")
        if certificate.get("generator_family_group_profile") != \
                "strict-c-generator-family-group-v1":
            raise ValueError(
                "strict_c supplemental generator-family profile is invalid")
        groups = _array(
            certificate.get("generator_family_groups"),
            "strict_c supplemental generator_family_groups")
        if len(groups) < minimum_families:
            raise ValueError(
                "strict_c supplemental certificate lacks four generator-family groups")
        group_ids = set()
        group_identity_to_id = {}
        for index, raw_group in enumerate(groups):
            group = _object(
                raw_group, f"strict_c supplemental generator family {index}")
            expected_group_keys = {
                "schema", "group_id", "registry_namespace", "registry_index",
                "callable_module", "callable_name", "canonical_families",
            }
            if set(group) != expected_group_keys or group.get("schema") != \
                    "strict-c-generator-family-group-v1":
                raise ValueError(
                    "strict_c supplemental generator-family descriptor is invalid")
            group_id = _sha256(
                group.get("group_id"),
                f"strict_c supplemental generator family {index}.group_id")
            if group_id in group_ids:
                raise ValueError(
                    "strict_c supplemental certificate repeats a generator-family group")
            group_ids.add(group_id)
            registry_index = group.get("registry_index")
            if isinstance(registry_index, bool) or not isinstance(
                    registry_index, int) or registry_index < 0:
                raise ValueError(
                    "strict_c supplemental generator-family index is invalid")
            namespace = _text(
                group.get("registry_namespace"),
                f"strict_c supplemental generator family {index}.namespace")
            if namespace != "supplemental":
                raise ValueError(
                    "strict_c supplemental generator-family namespace is invalid")
            module = _text(
                group.get("callable_module"),
                f"strict_c supplemental generator family {index}.module")
            name = _text(
                group.get("callable_name"),
                f"strict_c supplemental generator family {index}.name")
            canonical_families = _array(
                group.get("canonical_families"),
                f"strict_c supplemental generator family {index}.families")
            if len(canonical_families) != 1:
                raise ValueError(
                    "strict_c supplemental generator-family topic is not singular")
            _text(
                canonical_families[0],
                f"strict_c supplemental generator family {index}.family")
            identity = (namespace, registry_index, module, name)
            if identity in group_identity_to_id:
                raise ValueError(
                    "strict_c supplemental generator-family identity is repeated")
            group_identity_to_id[identity] = group_id
        row_group_counts = Counter()
        for case_id, row in rows_by_id.items():
            provenance = _object(
                row.get("family_provenance"),
                f"strict_c supplemental case {case_id}.family_provenance")
            identity = (
                provenance.get("registry_namespace"),
                provenance.get("registry_index"),
                provenance.get("callable_module"),
                provenance.get("callable_name"),
            )
            group_id = group_identity_to_id.get(identity)
            if group_id is None:
                raise ValueError(
                    f"strict_c supplemental case {case_id} lacks a declared "
                    "generator-family group")
            row_group_counts[group_id] += 1
        if set(row_group_counts) != group_ids:
            raise ValueError(
                "strict_c supplemental generator-family inventory is not exact")
        if max(row_group_counts.values()) > 2 * min(row_group_counts.values()):
            raise ValueError(
                "strict_c supplemental generator-family counts exceed the 2:1 "
                "balance bound")
    if certificate.get("dataset_sha256") != dataset_snapshot.sha256:
        raise ValueError("strict_c certificate dataset digest is stale")
    if tuple(certificate.get("mutation_catalog", ())) != catalog:
        raise ValueError("strict_c certificate mutation catalog mismatch")
    training_hashes = _array(
        certificate.get("training_corpora_sha256"),
        "strict_c training_corpora_sha256")
    if not training_hashes:
        raise ValueError("strict_c certificate must bind training corpora")
    for index, digest in enumerate(training_hashes):
        _sha256(digest, f"strict_c training corpus digest {index}")
    if len(set(training_hashes)) != len(training_hashes):
        raise ValueError("strict_c training corpus digests must be unique")
    if list(training_hashes) != list(training_digests):
        raise ValueError("strict_c certificate training corpora do not match manifest")
    training_fingerprints = {
        _strict_fingerprint(row, f"strict_c training corpus {corpus_index}[{row_index}]")
        for corpus_index, corpus in enumerate(training_rows)
        for row_index, row in enumerate(corpus)
    }
    training_skeletons = {
        _strict_skeleton(row, f"strict_c training corpus {corpus_index}[{row_index}]")
        for corpus_index, corpus in enumerate(training_rows)
        for row_index, row in enumerate(corpus)
    }
    entries = _unique_case_rows(
        _array(certificate.get("entries"), "strict_c certificate.entries"),
        "strict_c certificate.entries")
    if set(entries) != set(rows_by_id):
        raise ValueError("strict_c certificate case identities do not exactly match dataset")
    for case_id, entry in entries.items():
        if entry.get("family") != rows_by_id[case_id].get("family"):
            raise ValueError(f"strict_c case {case_id} family binding mismatch")
        _bool_true(entry.get("training_disjoint"),
                   f"strict_c case {case_id}.training_disjoint")
        disjoint_evidence = _object(
            entry.get("training_disjoint_evidence"),
            f"strict_c case {case_id}.training_disjoint_evidence")
        exact_fingerprint = _strict_fingerprint(
            rows_by_id[case_id], f"strict_c case {case_id}")
        skeleton = _strict_skeleton(rows_by_id[case_id], f"strict_c case {case_id}")
        if disjoint_evidence.get("exact_quadruplet_sha256") != exact_fingerprint:
            raise ValueError(f"strict_c case {case_id} exact disjointness evidence mismatch")
        if disjoint_evidence.get("code_skeleton_sha256") != _canonical_sha256(skeleton):
            raise ValueError(f"strict_c case {case_id} skeleton evidence mismatch")
        if exact_fingerprint in training_fingerprints or skeleton in training_skeletons:
            raise ValueError(f"strict_c case {case_id} overlaps a bound training corpus")
        admission = _object(entry.get("reference_admission"),
                            f"strict_c case {case_id}.reference_admission")
        _bool_true(admission.get("admitted"), f"strict_c case {case_id} admission")
        if admission.get("contract") != "admit_c_quad_current":
            raise ValueError(f"strict_c case {case_id} lacks current admission")
        _evidence(
            admission.get("evidence"), admission.get("evidence_sha256"),
            f"strict_c case {case_id} admission")
        admission_evidence = _object(
            admission.get("evidence"), f"strict_c case {case_id} admission.evidence")
        if admission_evidence.get("admitted") is not True:
            raise ValueError(f"strict_c case {case_id} admission evidence is not admitted")
        admission_verification = _object(
            admission_evidence.get("verification"),
            f"strict_c case {case_id} admission verification")
        if admission_verification.get("success") is not True:
            raise ValueError(f"strict_c case {case_id} admission verifier did not pass")
        oracle = _object(entry.get("oracle"), f"strict_c case {case_id}.oracle")
        if oracle.get("kind") not in {"hidden_deterministic", "independent"}:
            raise ValueError(f"strict_c case {case_id} lacks a hidden or independent oracle")
        oracle_evidence = _evidence(
            oracle.get("evidence"), oracle.get("sha256"),
            f"strict_c case {case_id} oracle")
        testbench = str(rows_by_id[case_id]["quadruplet"]["testbench"])
        if oracle_evidence.get("case_id") != case_id:
            raise ValueError(f"strict_c case {case_id} oracle identity mismatch")
        if oracle_evidence.get("testbench_byte_length") != len(testbench.encode("utf-8")):
            raise ValueError(f"strict_c case {case_id} oracle byte length mismatch")
        if oracle_evidence.get("testbench_sha256") != hashlib.sha256(
                testbench.encode("utf-8")).hexdigest():
            raise ValueError(f"strict_c case {case_id} oracle testbench digest mismatch")
        mutation_evidence = _evidence(
            entry.get("mutation_evidence"),
            entry.get("mutation_evidence_sha256"),
            f"strict_c case {case_id} mutation")
        measured_outcomes = _object(
            mutation_evidence.get("mutation_outcomes"),
            f"strict_c case {case_id} mutation outcomes")
        mutations = _array(entry.get("mutations"),
                           f"strict_c case {case_id}.mutations")
        mutation_ids = []
        for mutation_index, raw_mutation in enumerate(mutations):
            mutation = _object(raw_mutation,
                               f"strict_c case {case_id}.mutations[{mutation_index}]")
            mutation_id = _text(mutation.get("id"), "mutation id")
            mutation_ids.append(mutation_id)
            _bool_true(mutation.get("killed"),
                       f"strict_c case {case_id} mutant {mutation_id}.killed")
            _text(mutation.get("failure_kind"),
                  f"strict_c case {case_id} mutant {mutation_id}.failure_kind")
            measured = _object(
                measured_outcomes.get(mutation_id),
                f"strict_c case {case_id} measured mutant {mutation_id}")
            if measured.get("killed") is not True or measured.get("conclusive") is not True:
                raise ValueError(
                    f"strict_c case {case_id} mutant {mutation_id} lacks conclusive kill evidence")
            if measured.get("failure_kind") != mutation.get("failure_kind"):
                raise ValueError(
                    f"strict_c case {case_id} mutant {mutation_id} evidence mismatch")
        if tuple(mutation_ids) != catalog:
            raise ValueError(f"strict_c case {case_id} mutation catalog is incomplete")
        if set(measured_outcomes) != set(catalog):
            raise ValueError(f"strict_c case {case_id} measured mutation catalog is incomplete")
    return tuple(rows_by_id.values()), dict(sorted(families.items())), catalog


def _validate_strict_c(
    lane_value: Any,
    dataset_snapshot: RegularFileSnapshot,
    certificate_snapshot: RegularFileSnapshot,
    dataset_binding: Mapping[str, Any],
    training_rows: Sequence[Sequence[Any]],
    training_digests: Sequence[str],
) -> tuple[tuple[Mapping[str, Any], ...], Mapping[str, int], tuple[str, ...]]:
    """Validate the ordinary 100..500-row holdout-v2 Strict-C profile."""
    return _validate_strict_c_contract(
        lane_value,
        dataset_snapshot,
        certificate_snapshot,
        dataset_binding,
        training_rows,
        training_digests,
        minimum_rows=STRICT_C_MIN_ROWS,
        maximum_rows=STRICT_C_MAX_ROWS,
        minimum_families=STRICT_C_MIN_FAMILIES,
        certificate_schema_version=SCHEMA_VERSION,
        certificate_kind=None,
    )


def _validate_strict_c_supplemental(
    lane_value: Any,
    dataset_snapshot: RegularFileSnapshot,
    certificate_snapshot: RegularFileSnapshot,
    dataset_binding: Mapping[str, Any],
    training_rows: Sequence[Sequence[Any]],
    training_digests: Sequence[str],
) -> tuple[tuple[Mapping[str, Any], ...], Mapping[str, int], tuple[str, ...]]:
    """Validate the distinct D69 32..500-row supplemental Strict-C profile."""
    return _validate_strict_c_contract(
        lane_value,
        dataset_snapshot,
        certificate_snapshot,
        dataset_binding,
        training_rows,
        training_digests,
        minimum_rows=32,
        maximum_rows=STRICT_C_MAX_ROWS,
        minimum_families=4,
        certificate_schema_version=3,
        certificate_kind="validity_breadth_supplemental",
    )


def _validate_english(
    lane_value: Any,
    dataset_snapshot: RegularFileSnapshot,
    certificate_snapshot: RegularFileSnapshot,
    dataset_binding: Mapping[str, Any],
    training_rows: Sequence[Sequence[Any]],
    training_digests: Sequence[str],
    diagnostic_exclusions: Sequence[Mapping[str, Any]],
    diagnostic_digests: Sequence[str],
    diagnostic_source_corpora: Sequence[Sequence[Any]],
    diagnostic_source_digests: Sequence[str],
    source_authority: JudgeSourceAuthority,
) -> tuple[tuple[Mapping[str, Any], ...], str, Mapping[str, Any]]:
    lane = _object(lane_value, "english")
    evaluation_judge = _text(
        lane.get("evaluation_judge_authority"),
        "english.evaluation_judge_authority")
    declared_rows = dataset_binding.get("row_count")
    if (isinstance(declared_rows, bool) or not isinstance(declared_rows, int)
            or not ENGLISH_MIN_ROWS <= declared_rows <= ENGLISH_MAX_ROWS):
        raise ValueError("english row_count must be in 50..500")
    rows_raw = _array(_json(dataset_snapshot, "english dataset"), "english dataset")
    if len(rows_raw) != declared_rows:
        raise ValueError("english dataset row count does not match manifest")
    rows_by_id = _unique_case_rows(rows_raw, "english dataset")
    for case_id, row in rows_by_id.items():
        _text(row.get("instruction"), f"english case {case_id}.instruction")

    certificate = _object(_json(certificate_snapshot, "english certificate"),
                          "english certificate")
    expected_certificate_keys = {
        "schema_version", "dataset_sha256", "training_corpora_sha256",
        "diagnostic_exclusions_sha256", "evaluation_judge_authority",
        "evaluation_judge_descriptor", "authority_session", "entries",
    }
    if set(certificate) != expected_certificate_keys:
        raise ValueError("english certificate keys are not exact")
    if certificate.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("english certificate must use schema version 2")
    if certificate.get("dataset_sha256") != dataset_snapshot.sha256:
        raise ValueError("english certificate dataset digest is stale")
    if certificate.get("evaluation_judge_authority") != evaluation_judge:
        raise ValueError("english certificate evaluation judge authority mismatch")
    training_hashes = _array(certificate.get("training_corpora_sha256"),
                             "english training_corpora_sha256")
    if not training_hashes:
        raise ValueError("english certificate must bind training corpora")
    for index, digest in enumerate(training_hashes):
        _sha256(digest, f"english training corpus digest {index}")
    if len(set(training_hashes)) != len(training_hashes):
        raise ValueError("english training corpus digests must be unique")
    if list(training_hashes) != list(training_digests):
        raise ValueError("english certificate training corpora do not match manifest")
    certificate_diagnostics = _array(
        certificate.get("diagnostic_exclusions_sha256"),
        "english diagnostic_exclusions_sha256")
    if not certificate_diagnostics:
        raise ValueError("english certificate must bind diagnostic exclusions")
    for index, digest in enumerate(certificate_diagnostics):
        _sha256(digest, f"english diagnostic exclusion digest {index}")
    if len(set(certificate_diagnostics)) != len(certificate_diagnostics):
        raise ValueError("english diagnostic exclusion digests must be unique")
    if list(certificate_diagnostics) != list(diagnostic_digests):
        raise ValueError("english certificate diagnostic exclusions do not match manifest")
    authority_session = validate_authority_session(
        certificate.get("authority_session"),
        dataset_sha256=dataset_snapshot.sha256,
        training_corpora_sha256=list(training_hashes),
        diagnostic_exclusions_sha256=list(certificate_diagnostics),
        evaluation_judge_authority=evaluation_judge,
    )
    judge_descriptor = _object(
        certificate.get("evaluation_judge_descriptor"),
        "english evaluation_judge_descriptor")
    deployments = validate_judge_descriptor(
        judge_descriptor,
        observation_time=authority_session["started"],
        source_authority=source_authority,
    )
    semantic_judge = deployments[SEMANTIC_ROLE]["payload"]
    thought_judge = deployments[THOUGHT_ROLE]["payload"]
    expected_authority = (
        "english-evaluation-judge-v2:" + _canonical_sha256(judge_descriptor))
    if evaluation_judge != expected_authority:
        raise ValueError("english evaluation judge descriptor is not authority-bound")
    diagnostic_module = _english_diagnostic_module()
    diagnostic_sources: set[str] = set()
    for pilot_index, pilot in enumerate(diagnostic_exclusions):
        diagnostic_sources.update(diagnostic_module.validate_diagnostic_pilot(
            pilot, f"english diagnostic exclusion {pilot_index}"))
    diagnostic_coordinates: set[tuple[str, int, int]] = set()
    if diagnostic_source_corpora:
        key_module = _english_key_module()
        coordinates_by_fingerprint = \
            diagnostic_module.index_diagnostic_source_coordinates(
                diagnostic_source_corpora,
                diagnostic_sources,
                lambda sample: str(key_module.candidate_fingerprint(dict(sample))),
            )
        diagnostic_coordinates = set(coordinates_by_fingerprint.values())
    diagnostic_coordinate_digest = (
        diagnostic_module.source_coordinates_sha256(diagnostic_coordinates)
        if diagnostic_coordinates else None)
    training_fingerprints: set[str] = set()
    training_semantics: set[str] = set()
    for corpus_index, corpus in enumerate(training_rows):
        for row_index, row in enumerate(corpus):
            fingerprint, semantic = _english_keys(
                row, f"english training corpus {corpus_index}[{row_index}]")
            training_fingerprints.add(fingerprint)
            training_semantics.add(semantic)
    entries = _unique_case_rows(
        _array(certificate.get("entries"), "english certificate.entries"),
        "english certificate.entries")
    if set(entries) != set(rows_by_id):
        raise ValueError("english certificate case identities do not exactly match dataset")
    semantic_keys: set[str] = set()
    fingerprints: set[str] = set()
    used_receipt_nonces: set[str] = set()
    for case_id, entry in entries.items():
        semantic_key = _text(entry.get("semantic_key"),
                             f"english case {case_id}.semantic_key")
        if semantic_key in semantic_keys:
            raise ValueError(f"english certificate has duplicate semantic_key: {semantic_key}")
        semantic_keys.add(semantic_key)
        fingerprint = _sha256(entry.get("fingerprint"),
                              f"english case {case_id}.fingerprint")
        actual_fingerprint, actual_semantic = _english_keys(
            rows_by_id[case_id], f"english case {case_id}")
        if fingerprint != actual_fingerprint or semantic_key != actual_semantic:
            raise ValueError(f"english case {case_id} key evidence mismatch")
        if (fingerprint in training_fingerprints
                or semantic_key in training_semantics):
            raise ValueError(f"english case {case_id} overlaps a bound training corpus")
        if fingerprint in fingerprints:
            raise ValueError(f"english certificate has duplicate fingerprint: {fingerprint}")
        fingerprints.add(fingerprint)
        _bool_true(entry.get("fully_classifiable"),
                   f"english case {case_id}.fully_classifiable")
        _bool_true(entry.get("training_disjoint"),
                   f"english case {case_id}.training_disjoint")
        checks = _object(entry.get("checks"), f"english case {case_id}.checks")
        for check in ("injection", "adversarial_critique", "response_shape"):
            _bool_true(checks.get(check), f"english case {case_id}.{check}")
        generator = _text(entry.get("generator_authority"),
                          f"english case {case_id}.generator_authority")
        judge = _text(entry.get("judge_authority"),
                      f"english case {case_id}.judge_authority")
        if generator == judge:
            raise ValueError(f"english case {case_id} judge is not independent")
        if judge != evaluation_judge:
            raise ValueError(
                f"english case {case_id} judge does not match evaluation authority")
        if entry.get("judge_verdict") != "pass":
            raise ValueError(f"english case {case_id} judge verdict is not pass")
        evidence = _evidence(
            entry.get("evidence"), entry.get("evidence_sha256"),
            f"english case {case_id}")
        if evidence.get("case_id") != case_id:
            raise ValueError(f"english case {case_id} judge evidence identity mismatch")
        if evidence.get("judge_authority") != evaluation_judge:
            raise ValueError(f"english case {case_id} judge evidence authority mismatch")
        if evidence.get("judge_descriptor") != judge_descriptor:
            raise ValueError(f"english case {case_id} judge descriptor mismatch")
        generator_descriptor = _object(
            evidence.get("generator_descriptor"),
            f"english case {case_id} generator descriptor")
        expected_generator = (
            "english-holdout-generator-v1:"
            + hashlib.sha256(json.dumps(
                generator_descriptor, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False).encode("utf-8")).hexdigest())
        if generator != expected_generator:
            raise ValueError(f"english case {case_id} generator authority is not descriptor-bound")
        _natural_reference_promotion(
            rows_by_id[case_id], generator_descriptor, case_id)
        if generator_descriptor.get("excluded_diagnostic_pilots_sha256") != \
                list(diagnostic_digests):
            raise ValueError(
                f"english case {case_id} generator diagnostic exclusions are unbound")
        source_fingerprint = rows_by_id[case_id]["reference_promotion"][
            "source_candidate_fingerprint"]
        if source_fingerprint in diagnostic_sources:
            raise ValueError(f"english case {case_id} overlaps a diagnostic pilot")
        bound_source_digests = generator_descriptor.get(
            "excluded_diagnostic_source_corpora_sha256")
        bound_coordinate_digest = generator_descriptor.get(
            "excluded_diagnostic_source_coordinates_sha256")
        binds_coordinate_exclusions = (
            bound_source_digests is not None or bound_coordinate_digest is not None)
        if binds_coordinate_exclusions:
            if not diagnostic_source_corpora:
                raise ValueError(
                    f"english case {case_id} diagnostic source corpora are missing")
            if bound_source_digests != list(diagnostic_source_digests):
                raise ValueError(
                    f"english case {case_id} diagnostic source corpora are unbound")
            if bound_coordinate_digest != diagnostic_coordinate_digest:
                raise ValueError(
                    f"english case {case_id} diagnostic source coordinates are unbound")
            row = rows_by_id[case_id]
            if (
                diagnostic_module.source_coordinate(row) in diagnostic_coordinates
                or diagnostic_module.promoted_source_coordinate(row)
                in diagnostic_coordinates
            ):
                raise ValueError(
                    f"english case {case_id} overlaps a diagnostic source coordinate")
        elif diagnostic_source_corpora:
            raise ValueError(
                f"english case {case_id} does not bind diagnostic source corpora")
        generator_kind = generator_descriptor.get("kind")
        if generator_kind == "english_holdout_generator":
            generator_endpoint = _endpoint_identity(
                source_authority,
                generator_descriptor.get("base_url"),
                f"english case {case_id} generator endpoint")
            for judge_role, deployment in (
                    ("semantic", semantic_judge), ("thought", thought_judge)):
                if generator_endpoint == _endpoint_identity(
                        source_authority,
                        deployment.get("endpoint"),
                        f"english {judge_role} judge endpoint"):
                    raise ValueError(
                        f"english case {case_id} judge endpoint is not independent")
        elif generator_kind == "english_holdout_deterministic_generator":
            _sha256(
                generator_descriptor.get("source_manifest_sha256"),
                f"english case {case_id} generator source manifest")
        else:
            raise ValueError(f"english case {case_id} generator descriptor kind is invalid")
        verification = _object(
            evidence.get("verification"), f"english case {case_id} verification")
        layers = _object(
            verification.get("layers"), f"english case {case_id} verification layers")
        if verification.get("success") is not True:
            raise ValueError(f"english case {case_id} embedded judge verdict is not pass")
        if layers.get("injection_check") is not True:
            raise ValueError(f"english case {case_id} embedded injection check is not pass")
        if layers.get("semantic_judge") is not True:
            raise ValueError(f"english case {case_id} embedded semantic judge is not pass")
        if layers.get("reasoning_judge") is not True:
            raise ValueError(f"english case {case_id} embedded thought judge is not pass")
        if layers.get("adversarial_judge") is not True:
            raise ValueError(f"english case {case_id} embedded adversarial judge is not pass")
        validate_case_authority_evidence(
            verification,
            deployments,
            authority_request_sha256=authority_session["request_sha256"],
            case_id=case_id,
            instruction=str(rows_by_id[case_id]["instruction"]),
            response=str(rows_by_id[case_id]["response"]),
            thought=str(rows_by_id[case_id]["thought"]),
            source_authority=source_authority,
            session_start=authority_session["started"],
            session_end=authority_session["completed"],
            used_nonces=used_receipt_nonces,
            require_complete=True,
        )
        response_shape = _object(
            evidence.get("response_shape"), f"english case {case_id} response shape")
        if response_shape.get("passed") is not True:
            raise ValueError(f"english case {case_id} embedded response shape is not pass")
    return tuple(rows_by_id.values()), evaluation_judge, judge_descriptor


@contextmanager
def load_holdout_v2(
    manifest_path: str | os.PathLike[str],
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> Iterator[HoldoutV2Bundle]:
    """Snapshot and validate one complete capability holdout-v2 bundle."""
    root = Path(repo_root if repo_root is not None else os.getcwd()).resolve()
    manifest_abs = Path(os.path.abspath(manifest_path))
    try:
        if os.path.commonpath((str(root), str(manifest_abs))) != str(root):
            raise ValueError("holdout-v2 manifest must be inside repository root")
    except ValueError as exc:
        raise ValueError("holdout-v2 manifest must be inside repository root") from exc
    if manifest_abs.resolve(strict=False) != manifest_abs:
        raise ValueError("holdout-v2 manifest must not traverse symlinks")

    with ExitStack() as stack:
        judge_sources = stack.enter_context(hold_judge_source_authority())
        manifest_snapshot = stack.enter_context(snapshot_regular_file(
            manifest_abs, label="holdout-v2 manifest"))
        _require_singly_linked(manifest_snapshot, "holdout-v2 manifest")
        manifest = _object(_json(manifest_snapshot, "holdout-v2 manifest"),
                           "holdout-v2 manifest")
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("holdout-v2 manifest must use schema version 2")
        if manifest.get("kind") != MANIFEST_KIND:
            raise ValueError("holdout-v2 manifest kind is invalid")
        strict_lane = _object(manifest.get("strict_c"), "strict_c")
        english_lane = _object(manifest.get("english"), "english")
        strict_dataset, strict_dataset_binding = _snapshot_binding(
            stack, root, strict_lane.get("dataset"), "strict_c.dataset")
        strict_certificate, _ = _snapshot_binding(
            stack, root, strict_lane.get("certificate"), "strict_c.certificate")
        english_dataset, english_dataset_binding = _snapshot_binding(
            stack, root, english_lane.get("dataset"), "english.dataset")
        english_certificate, _ = _snapshot_binding(
            stack, root, english_lane.get("certificate"), "english.certificate")
        strict_training = []
        strict_training_digests = []
        strict_training_snapshots = []
        for index, binding in enumerate(_array(
                strict_lane.get("training_corpora"), "strict_c.training_corpora")):
            snapshot, _ = _snapshot_binding(
                stack, root, binding, f"strict_c.training_corpora[{index}]")
            strict_training_snapshots.append(snapshot)
            rows = _records(snapshot, f"strict_c.training_corpora[{index}]")
            if not rows:
                raise ValueError(
                    f"strict_c.training_corpora[{index}] must be nonempty")
            strict_training.append(rows)
            strict_training_digests.append(snapshot.sha256)
        english_training = []
        english_training_digests = []
        english_training_snapshots = []
        for index, binding in enumerate(_array(
                english_lane.get("training_corpora"), "english.training_corpora")):
            snapshot, _ = _snapshot_binding(
                stack, root, binding, f"english.training_corpora[{index}]")
            english_training_snapshots.append(snapshot)
            rows = _records(snapshot, f"english.training_corpora[{index}]")
            if not rows:
                raise ValueError(
                    f"english.training_corpora[{index}] must be nonempty")
            english_training.append(rows)
            english_training_digests.append(snapshot.sha256)
        english_diagnostics = []
        english_diagnostic_digests = []
        english_diagnostic_snapshots = []
        for index, binding in enumerate(_array(
                english_lane.get("diagnostic_exclusions"),
                "english.diagnostic_exclusions")):
            snapshot, _ = _snapshot_binding(
                stack, root, binding, f"english.diagnostic_exclusions[{index}]")
            english_diagnostic_snapshots.append(snapshot)
            pilot = _object(
                _json(snapshot, f"english.diagnostic_exclusions[{index}]"),
                f"english.diagnostic_exclusions[{index}]")
            english_diagnostics.append(pilot)
            english_diagnostic_digests.append(snapshot.sha256)
        english_diagnostic_sources = []
        english_diagnostic_source_digests = []
        english_diagnostic_source_snapshots = []
        for index, binding in enumerate(_array(
                english_lane.get("diagnostic_source_corpora", []),
                "english.diagnostic_source_corpora")):
            snapshot, _ = _snapshot_binding(
                stack, root, binding,
                f"english.diagnostic_source_corpora[{index}]")
            english_diagnostic_source_snapshots.append(snapshot)
            rows = _records(
                snapshot, f"english.diagnostic_source_corpora[{index}]")
            if not rows:
                raise ValueError(
                    f"english.diagnostic_source_corpora[{index}] must be nonempty")
            english_diagnostic_sources.append(rows)
            english_diagnostic_source_digests.append(snapshot.sha256)
        if len(set(english_diagnostic_source_digests)) != \
                len(english_diagnostic_source_digests):
            raise ValueError(
                "english diagnostic source corpus digests must be unique")
        if not strict_training or not english_training:
            raise ValueError("both holdout-v2 lanes must bind training corpora")
        if not english_diagnostics:
            raise ValueError("english holdout-v2 must bind diagnostic exclusions")
        paths = {
            manifest_abs,
            Path(strict_dataset.source_path),
            Path(strict_certificate.source_path),
            Path(english_dataset.source_path),
            Path(english_certificate.source_path),
            *(Path(snapshot.source_path) for snapshot in strict_training_snapshots),
            *(Path(snapshot.source_path) for snapshot in english_training_snapshots),
            *(Path(snapshot.source_path) for snapshot in english_diagnostic_snapshots),
            *(Path(snapshot.source_path)
              for snapshot in english_diagnostic_source_snapshots),
        }
        expected_paths = (
            5 + len(strict_training_snapshots) + len(english_training_snapshots)
            + len(english_diagnostic_snapshots)
            + len(english_diagnostic_source_snapshots))
        if len(paths) != expected_paths:
            raise ValueError(
                "holdout-v2 manifest, datasets, certificates, and training corpora "
                "must be distinct files")
        c_rows, families, catalog = _validate_strict_c(
            strict_lane, strict_dataset, strict_certificate,
            strict_dataset_binding, strict_training, strict_training_digests)
        e_rows, english_judge, english_judge_descriptor = _validate_english(
            english_lane,
            english_dataset, english_certificate, english_dataset_binding,
            english_training, english_training_digests,
            english_diagnostics, english_diagnostic_digests,
            english_diagnostic_sources, english_diagnostic_source_digests,
            judge_sources)
        yield HoldoutV2Bundle(
            manifest_sha256=manifest_snapshot.sha256,
            strict_c_rows=c_rows,
            english_rows=e_rows,
            strict_c_family_counts=families,
            mutation_catalog=catalog,
            english_judge_authority=english_judge,
            english_judge_descriptor=english_judge_descriptor,
        )

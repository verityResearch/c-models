#!/usr/bin/env python3
"""Classify certified Strict-C rows for the D-20260808-62 transfer lane.

This entry point never invokes a model or verifier. It reuses the holdout-v2
certificate loader, independently compares every row with the exact bound
training corpora, and publishes only when a 100-row pool can satisfy the
unseen-family and additional family-seen/unseen-composition minima.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterator, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
GEM_ROOT = ROOT / "gem_pipeline"
for path in (str(ROOT), str(GEM_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import holdout_v2 as holdout  # noqa: E402
import validity_breadth_matrix as matrix  # noqa: E402
from checkpoint_metadata import snapshot_regular_file  # noqa: E402
from holdout_v2_builder_common import (  # noqa: E402
    STRICT_C_MUTATION_CATALOG,
    publish_json_exclusive,
)
import strict_c_family_authority as family_authority  # noqa: E402


ORDINARY_CERTIFICATE_PROFILE = "capability_holdout_v2.strict_c"
SUPPLEMENTAL_CERTIFICATE_PROFILE = "validity_breadth_supplemental"
_CERTIFICATE_PROFILES = {
    ORDINARY_CERTIFICATE_PROFILE,
    SUPPLEMENTAL_CERTIFICATE_PROFILE,
}


@dataclass(frozen=True)
class CertifiedSource:
    """One fully validated holdout-v2 dataset/certificate pair."""

    dataset_sha256: str
    certificate_sha256: str
    certificate_profile: str
    rows: tuple[Mapping[str, Any], ...]
    entries: Mapping[str, Mapping[str, Any]]


def _strict_c_lane(certificate: Mapping[str, Any]) -> dict[str, Any]:
    """Bind source validation to the repository-owned fixed mutation catalog."""
    if tuple(certificate.get("mutation_catalog", ())) != \
            STRICT_C_MUTATION_CATALOG:
        raise ValueError("strict-C source does not use the fixed mutation catalog")
    return {
        "admission_contract": "admit_c_quad_current",
        "mutation_catalog": list(STRICT_C_MUTATION_CATALOG),
    }


def _validate_supplemental_group_inventory(
    rows: Sequence[Mapping[str, Any]],
    declared_groups: Any,
    training_family_counts: Mapping[str, int],
    *,
    family_group_fn: Callable[..., Mapping[str, Any]] = \
        family_authority.validate_training_absent_family_group,
) -> None:
    """Recompute exact source-wide group inventory and its 2:1 balance."""
    if not isinstance(declared_groups, list):
        raise ValueError("supplemental generator-family inventory is malformed")
    expected_groups: dict[str, Mapping[str, Any]] = {}
    group_counts: Counter[str] = Counter()
    for row_index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError("supplemental source row is malformed")
        descriptor = family_group_fn(
            row.get("family_provenance"),
            training_family_counts,
            label=f"supplemental source row {row_index}",
        )
        if not isinstance(descriptor, Mapping):
            raise ValueError("supplemental generator-family descriptor is malformed")
        group_id = holdout._sha256(
            descriptor.get("group_id"),
            f"supplemental source row {row_index}.group_id",
        )
        prior = expected_groups.setdefault(group_id, dict(descriptor))
        if dict(descriptor) != dict(prior):
            raise ValueError("supplemental generator-family id aliases descriptors")
        group_counts[group_id] += 1
    expected_inventory = [
        expected_groups[group_id] for group_id in sorted(expected_groups)
    ]
    if declared_groups != expected_inventory:
        raise ValueError("supplemental generator-family inventory is stale")
    if len(group_counts) < matrix.MIN_UNSEEN_FAMILIES:
        raise ValueError("supplemental source lacks four generator-family groups")
    if max(group_counts.values()) > 2 * min(group_counts.values()):
        raise ValueError(
            "supplemental generator-family group counts exceed the 2:1 balance bound")


def _training_family(row: Any, label: str) -> str:
    return matrix._extract_training_family(row, label)


def _source_authority(
    source: CertifiedSource,
    case_id: str,
    family_source_binding: Mapping[str, Any],
) -> dict[str, str]:
    entry = source.entries[case_id]
    binding = family_authority.validate_public_family_source_binding(
        family_source_binding)
    return {
        "dataset_sha256": source.dataset_sha256,
        "certificate_sha256": source.certificate_sha256,
        "certificate_profile": source.certificate_profile,
        "certificate_entry_sha256": holdout._canonical_sha256(entry),
        "family_source_binding_profile": binding["profile"],
        "family_source_binding_aggregate_sha256": binding["aggregate_sha256"],
    }


def _fresh_family_replays(
    sources: Sequence[CertifiedSource],
    expected_source_binding: Mapping[str, Any],
    staged_root: Path,
) -> dict[str, Mapping[str, Any]]:
    """Replay all declared family rows in a fresh interpreter."""
    items = []
    for source in sources:
        for row in source.rows:
            if not isinstance(row, Mapping) or row.get("family_provenance") is None:
                continue
            case_id = row.get("case_id")
            entry = source.entries.get(case_id) if isinstance(case_id, str) else None
            if entry is None:
                raise ValueError("family replay row lacks its certificate entry")
            items.append({"row": dict(row), "entry": dict(entry)})
    request = {
        "schema": family_authority.FAMILY_REPLAY_BATCH_SCHEMA,
        "mode": "full",
        "items": items,
    }
    staged_script = staged_root / "scripts/strict_c_family_authority.py"
    staged_scripts = staged_root / "scripts"
    bootstrap = (
        "import runpy,sys; script=sys.argv[2]; "
        "sys.path.insert(0,sys.argv[1]); "
        "sys.argv=[script,*sys.argv[3:]]; "
        "runpy.run_path(script,run_name='__main__')"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I", "-S", "-B", "-X", "utf8", "-X",
            f"pycache_prefix={staged_root / '.pycache'}",
            "-c", bootstrap,
            str(staged_scripts), str(staged_script), "--validate-batch",
        ],
        input=json.dumps(request, sort_keys=True),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=staged_root,
        env={"LC_ALL": "C"},
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ValueError(f"fresh family replay failed: {detail[-2000:]}")
    try:
        response = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("fresh family replay returned malformed JSON") from exc
    if not isinstance(response, Mapping) or set(response) != {
            "schema", "mode", "source_binding", "validated"} \
            or response.get("schema") != family_authority.FAMILY_REPLAY_BATCH_SCHEMA \
            or response.get("mode") != "full":
        raise ValueError("fresh family replay response contract is invalid")
    family_authority.validate_public_family_source_binding(
        response.get("source_binding"), expected=expected_source_binding)
    validated = response.get("validated")
    if not isinstance(validated, list) or len(validated) != len(items):
        raise ValueError("fresh family replay response count is stale")
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, raw in enumerate(validated):
        if not isinstance(raw, Mapping) or set(raw) != {"case_id", "provenance"}:
            raise ValueError(f"fresh family replay response {index} is malformed")
        case_id = holdout._text(raw.get("case_id"), f"fresh family replay {index}.case_id")
        provenance = holdout._object(
            raw.get("provenance"), f"fresh family replay {index}.provenance")
        if case_id in indexed:
            raise ValueError("fresh family replay returned duplicate case identities")
        indexed[case_id] = provenance
    return indexed


def _classify_rows(
    sources: Sequence[CertifiedSource],
    training_corpora: Sequence[Sequence[Any]],
    training_digests: Sequence[str],
    *,
    family_source_binding: Mapping[str, Any],
    family_replay_fn: Callable[..., Mapping[str, Any]] = \
        family_authority.validate_family_provenance,
    family_group_fn: Callable[..., Mapping[str, Any]] = \
        family_authority.validate_training_absent_family_group,
) -> list[dict[str, Any]]:
    """Return independently classified matrix rows without selecting a subset."""
    if not sources:
        raise ValueError("transfer classification requires a certified source")
    if not training_corpora or len(training_corpora) != len(training_digests):
        raise ValueError("transfer classification requires bound training corpora")
    if len(set(training_digests)) != len(training_digests):
        raise ValueError("transfer training corpus digests must be unique")
    for source_index, source in enumerate(sources):
        if source.certificate_profile not in _CERTIFICATE_PROFILES:
            raise ValueError(
                f"certified transfer source {source_index} certificate profile is invalid")

    training_exact: Counter[str] = Counter()
    training_skeletons: Counter[str] = Counter()
    training_families: Counter[str] = Counter()
    training_compositions: Counter[str] = Counter()
    for corpus_index, corpus in enumerate(training_corpora):
        if not corpus:
            raise ValueError(f"transfer training corpus {corpus_index} is empty")
        for row_index, row in enumerate(corpus):
            label = f"transfer training corpus {corpus_index}[{row_index}]"
            code = matrix._extract_training_code(row, label)
            training_exact[holdout._strict_fingerprint(row, label)] += 1
            training_skeletons[holdout._strict_skeleton(row, label)] += 1
            training_families[_training_family(row, label)] += 1
            training_compositions[matrix.strategy_fingerprint(code)] += 1

    classified: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    seen_exact: set[str] = set()
    seen_family_coordinates: set[tuple[str, int, int, int]] = set()
    for source_index, source in enumerate(sources):
        for row_index, raw in enumerate(source.rows):
            label = f"certified transfer source {source_index}[{row_index}]"
            row = holdout._object(raw, label)
            case_id = holdout._text(row.get("case_id"), f"{label}.case_id")
            if case_id in seen_case_ids:
                raise ValueError(f"duplicate certified transfer case_id: {case_id}")
            seen_case_ids.add(case_id)
            entry = source.entries.get(case_id)
            if entry is None:
                raise ValueError(f"certified transfer case {case_id} lacks an entry")
            family = holdout._text(row.get("family"), f"{label}.family")
            if entry.get("family") != family:
                raise ValueError(f"certified transfer case {case_id} family mismatch")
            quad = holdout._strict_quad(row, label)
            prompt = holdout._text(quad.get("instruction"), f"{label}.instruction")
            code = holdout._text(quad.get("code"), f"{label}.code")
            testbench = holdout._text(
                quad.get("testbench"), f"{label}.testbench")
            exact_sha256 = holdout._strict_fingerprint(row, label)
            if exact_sha256 in seen_exact:
                raise ValueError("certified transfer pool repeats an exact quadruplet")
            seen_exact.add(exact_sha256)
            skeleton = holdout._strict_skeleton(row, label)
            skeleton_sha256 = holdout._canonical_sha256(skeleton)
            composition_sha256 = matrix.strategy_fingerprint(code)
            authority = _source_authority(
                source, case_id, family_source_binding)
            disjoint = matrix.transfer_disjointness_evidence(
                case_id=case_id,
                source_authority=authority,
                training_corpora_sha256=training_digests,
                family=family,
                exact_quadruplet_sha256=exact_sha256,
                code_skeleton_sha256=skeleton_sha256,
                composition_sha256=composition_sha256,
                exact_quadruplet_training_occurrences=training_exact.get(
                    exact_sha256, 0),
                code_skeleton_training_occurrences=training_skeletons.get(
                    skeleton, 0),
                family_training_occurrences=training_families.get(
                    matrix.canonical_family_key(family), 0),
                composition_training_occurrences=training_compositions.get(
                    composition_sha256, 0),
            )
            if not disjoint["exact_quadruplet"] or not disjoint["code_skeleton"]:
                raise ValueError(
                    f"certified transfer case {case_id} overlaps bound training")
            if disjoint["family"]:
                if source.certificate_profile != SUPPLEMENTAL_CERTIFICATE_PROFILE:
                    raise ValueError(
                        f"certified transfer case {case_id} requires the "
                        "supplemental certificate profile")
                stratum = "unseen_family"
                family_provenance: Mapping[str, Any] | None = family_replay_fn(
                    row,
                    entry,
                    label=f"certified transfer case {case_id}",
                )
                coordinates = (
                    str(family_provenance["registry_namespace"]),
                    int(family_provenance["registry_index"]),
                    int(family_provenance["sample_index"]),
                    int(family_provenance["complexity"]),
                )
                if coordinates in seen_family_coordinates:
                    raise ValueError(
                        "certified transfer pool repeats generator-family coordinates")
                seen_family_coordinates.add(coordinates)
                family_group: Mapping[str, Any] | None = family_group_fn(
                    family_provenance,
                    training_families,
                    label=f"certified transfer case {case_id}",
                )
                expected_group_keys = {
                    "schema", "group_id", "registry_namespace",
                    "registry_index", "callable_module",
                    "callable_name", "canonical_families",
                }
                if not isinstance(family_group, Mapping) \
                        or set(family_group) != expected_group_keys \
                        or family_group.get("schema") != \
                        family_authority.FAMILY_GROUP_SCHEMA:
                    raise ValueError(
                        f"certified transfer case {case_id} family group is malformed")
            elif disjoint["composition"]:
                stratum = "unseen_composition"
                family_provenance = None
                family_group = None
            else:
                stratum = "exact_skeleton_disjoint"
                family_provenance = None
                family_group = None
            oracle = holdout._object(
                entry.get("oracle"), f"certified transfer case {case_id}.oracle")
            admission = holdout._object(
                entry.get("reference_admission"),
                f"certified transfer case {case_id}.reference_admission")
            classified.append({
                "case_id": case_id,
                "family": family,
                "stratum": stratum,
                "prompt": prompt,
                "prompt_sha256": matrix._digest_text(prompt),
                "reference_code": code,
                "reference_code_sha256": matrix._digest_text(code),
                "testbench": testbench,
                "testbench_sha256": matrix._digest_text(testbench),
                "interface_sha256": matrix.strict_c_interface_sha256(
                    prompt, code, testbench),
                "oracle_sha256": holdout._sha256(
                    oracle.get("sha256"),
                    f"certified transfer case {case_id}.oracle.sha256"),
                "reference_admission_evidence_sha256": holdout._sha256(
                    admission.get("evidence_sha256"),
                    f"certified transfer case {case_id}.admission evidence"),
                "training_disjoint": disjoint,
                "reference_strategy_sha256": composition_sha256,
                "strategy_absent_from_training": disjoint["composition"],
                "source_authority": authority,
                "family_provenance": (
                    dict(family_provenance)
                    if family_provenance is not None else None
                ),
                "family_provenance_sha256": holdout._canonical_sha256(
                    family_provenance),
                "family_group": (
                    dict(family_group) if family_group is not None else None),
                "family_group_sha256": holdout._canonical_sha256(family_group),
                "model_visible_fields": ["prompt"],
            })
    return classified


def _round_robin_unseen_family(
    rows: Sequence[Mapping[str, Any]],
    count: int,
) -> list[Mapping[str, Any]]:
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        group = row.get("family_group")
        if not isinstance(group, Mapping) or not isinstance(group.get("group_id"), str):
            return []
        by_family[str(group["group_id"])].append(row)
    if len(by_family) < matrix.MIN_UNSEEN_FAMILIES:
        return []
    for family_rows in by_family.values():
        family_rows.sort(key=lambda row: str(row["case_id"]))
    selected: list[Mapping[str, Any]] = []
    families = sorted(by_family)
    while len(selected) < count:
        progress = False
        for family in families:
            if by_family[family] and len(selected) < count:
                selected.append(by_family[family].pop(0))
                progress = True
        if not progress:
            break
    return selected


def audit_transfer_pool(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    strata = Counter(str(row["stratum"]) for row in rows)
    unseen_families = sorted({
        matrix.canonical_family_key(str(row["family"])) for row in rows
        if row["stratum"] == "unseen_family"
    })
    unseen_family_groups = sorted({
        str(row["family_group"]["group_id"])
        for row in rows
        if row["stratum"] == "unseen_family"
        and isinstance(row.get("family_group"), Mapping)
        and isinstance(row["family_group"].get("group_id"), str)
    })
    unseen_rows = [row for row in rows if row["stratum"] == "unseen_family"]
    family_counts = Counter(
        matrix.canonical_family_key(str(row["family"])) for row in unseen_rows)
    group_counts = Counter(
        str(row["family_group"]["group_id"])
        for row in unseen_rows
        if isinstance(row.get("family_group"), Mapping)
        and isinstance(row["family_group"].get("group_id"), str)
    )
    family_balanced = bool(family_counts) and \
        max(family_counts.values()) <= 2 * min(family_counts.values())
    group_balanced = len(group_counts) == len(unseen_family_groups) \
        and bool(group_counts) and \
        max(group_counts.values()) <= 2 * min(group_counts.values())
    deficits = {
        "total_rows": max(0, matrix.TRANSFER_ROWS - len(rows)),
        "unseen_family_rows": max(
            0, matrix.MIN_UNSEEN_FAMILY_ROWS - strata["unseen_family"]),
        "unseen_families": max(
            0, matrix.MIN_UNSEEN_FAMILIES - len(unseen_families)),
        "unseen_family_groups": max(
            0, matrix.MIN_UNSEEN_FAMILIES - len(unseen_family_groups)),
        "unseen_family_label_balance": 0 if family_balanced else 1,
        "unseen_family_group_balance": 0 if group_balanced else 1,
        "unseen_composition_rows": max(
            0, matrix.MIN_UNSEEN_COMPOSITION_ROWS
            - strata["unseen_composition"]),
    }
    return {
        "schema": matrix.TRANSFER_CLASSIFICATION_SCHEMA,
        "candidate_rows": len(rows),
        "candidate_families": len({
            matrix.canonical_family_key(str(row["family"])) for row in rows}),
        "strata": dict(sorted(strata.items())),
        "unseen_family_labels": unseen_families,
        "unseen_family_group_ids": unseen_family_groups,
        "unseen_family_label_counts": dict(sorted(family_counts.items())),
        "unseen_family_group_counts": dict(sorted(group_counts.items())),
        "deficits": deficits,
        "ready_for_matrix_selection": not any(deficits.values()),
    }


def select_transfer_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Select exactly 100 rows or fail without weakening either transfer floor."""
    audit = audit_transfer_pool(rows)
    if not audit["ready_for_matrix_selection"]:
        deficits = ", ".join(
            f"{key}={value}" for key, value in audit["deficits"].items() if value)
        raise ValueError(f"transfer pool is not matrix-ready: {deficits}")

    unseen_family = [row for row in rows if row["stratum"] == "unseen_family"]
    unseen_composition = sorted(
        (row for row in rows if row["stratum"] == "unseen_composition"),
        key=lambda row: (str(row["family"]), str(row["case_id"])),
    )
    selected = _round_robin_unseen_family(
        unseen_family, matrix.MIN_UNSEEN_FAMILY_ROWS)
    if len(selected) != matrix.MIN_UNSEEN_FAMILY_ROWS:
        raise ValueError("unseen-family pool cannot satisfy the balanced minimum")
    selected.extend(unseen_composition[:matrix.MIN_UNSEEN_COMPOSITION_ROWS])
    selected_ids = {str(row["case_id"]) for row in selected}
    remainder = sorted(
        (row for row in rows if str(row["case_id"]) not in selected_ids),
        key=lambda row: (
            {"exact_skeleton_disjoint": 0, "unseen_composition": 1,
             "unseen_family": 2}[str(row["stratum"])],
            str(row["family"]), str(row["case_id"]),
        ),
    )
    selected.extend(remainder[:matrix.TRANSFER_ROWS - len(selected)])
    if len(selected) != matrix.TRANSFER_ROWS:
        raise ValueError("transfer pool cannot supply exactly 100 unique rows")
    selected_dicts = [dict(row) for row in selected]
    selected_audit = audit_transfer_pool(selected_dicts)
    if not selected_audit["ready_for_matrix_selection"]:
        raise RuntimeError("selected transfer rows lost a required stratum")
    return selected_dicts


@contextmanager
def _load_and_classify(
    datasets: Sequence[Path],
    certificates: Sequence[Path],
    training_paths: Sequence[Path],
    *,
    supplemental_datasets: Sequence[Path] = (),
    supplemental_certificates: Sequence[Path] = (),
) -> Iterator[tuple[list[dict[str, Any]], list[Any]]]:
    if len(datasets) != len(certificates):
        raise ValueError("provide one certificate for each transfer dataset")
    if len(supplemental_datasets) != len(supplemental_certificates):
        raise ValueError(
            "provide one supplemental certificate for each supplemental dataset")
    if not datasets and not supplemental_datasets:
        raise ValueError("provide at least one certified transfer dataset")
    with ExitStack() as stack:
        family_paths = family_authority.family_source_paths()
        family_snapshots = [stack.enter_context(snapshot_regular_file(
            path, label=f"family replay source {index}"))
            for index, path in enumerate(family_paths)]
        for index, snapshot in enumerate(family_snapshots):
            holdout._require_singly_linked(snapshot, f"family replay source {index}")
        held_family_binding = family_authority.public_family_source_binding(
            family_authority.family_source_binding_from_digests({
                Path(snapshot.source_path).absolute(): snapshot.sha256
                for snapshot in family_snapshots
            }))
        staged_family_root = family_authority.stage_family_source_snapshots(
            family_snapshots,
            stack.enter_context(tempfile.TemporaryDirectory(
                prefix="cmodels-transfer-family-replay-")),
        )
        training_snapshots = [stack.enter_context(snapshot_regular_file(
            path, label=f"transfer training corpus {index}"))
            for index, path in enumerate(training_paths)]
        for index, snapshot in enumerate(training_snapshots):
            holdout._require_singly_linked(
                snapshot, f"transfer training corpus {index}")
        training_corpora = [
            holdout._records(snapshot, f"transfer training corpus {index}")
            for index, snapshot in enumerate(training_snapshots)
        ]
        training_digests = [snapshot.sha256 for snapshot in training_snapshots]
        if not training_corpora:
            raise ValueError("provide at least one transfer training corpus")

        sources = []
        all_snapshots = list(training_snapshots)
        source_specs = [
            ("ordinary", index, dataset_path, certificate_path)
            for index, (dataset_path, certificate_path) in enumerate(
                zip(datasets, certificates))
        ] + [
            ("supplemental", index, dataset_path, certificate_path)
            for index, (dataset_path, certificate_path) in enumerate(
                zip(supplemental_datasets, supplemental_certificates))
        ]
        training_family_counts = Counter(
            _training_family(row, f"transfer training corpus {corpus_index}"
                             f"[{row_index}]")
            for corpus_index, corpus in enumerate(training_corpora)
            for row_index, row in enumerate(corpus)
        )
        for profile, index, dataset_path, certificate_path in source_specs:
            source_label = f"{profile} transfer source {index}"
            dataset_snapshot = stack.enter_context(snapshot_regular_file(
                dataset_path, label=f"{source_label} dataset"))
            certificate_snapshot = stack.enter_context(snapshot_regular_file(
                certificate_path, label=f"{source_label} certificate"))
            all_snapshots.extend((dataset_snapshot, certificate_snapshot))
            holdout._require_singly_linked(dataset_snapshot, f"{source_label} dataset")
            holdout._require_singly_linked(
                certificate_snapshot, f"{source_label} certificate")
            dataset_value = holdout._array(
                holdout._json(dataset_snapshot, f"{source_label} dataset"),
                f"{source_label} dataset")
            certificate_value = holdout._object(
                holdout._json(
                    certificate_snapshot, f"{source_label} certificate"),
                f"{source_label} certificate")
            lane = _strict_c_lane(certificate_value)
            validator = (
                holdout._validate_strict_c_supplemental
                if profile == "supplemental" else holdout._validate_strict_c)
            validated_rows, _families, _catalog = validator(
                lane,
                dataset_snapshot,
                certificate_snapshot,
                {"row_count": len(dataset_value)},
                training_corpora,
                training_digests,
            )
            entries = holdout._unique_case_rows(
                holdout._array(
                    certificate_value.get("entries"),
                    f"{source_label} certificate.entries"),
                f"{source_label} certificate.entries",
            )
            if profile == "supplemental":
                _validate_supplemental_group_inventory(
                    validated_rows,
                    certificate_value.get("generator_family_groups"),
                    training_family_counts,
                )
            sources.append(CertifiedSource(
                dataset_sha256=dataset_snapshot.sha256,
                certificate_sha256=certificate_snapshot.sha256,
                certificate_profile=(
                    SUPPLEMENTAL_CERTIFICATE_PROFILE
                    if profile == "supplemental"
                    else ORDINARY_CERTIFICATE_PROFILE
                ),
                rows=validated_rows,
                entries=entries,
            ))
        replayed = _fresh_family_replays(
            sources, held_family_binding, staged_family_root)

        def held_family_replay(row, _entry, *, label):
            case_id = holdout._text(row.get("case_id"), f"{label}.case_id")
            provenance = replayed.get(case_id)
            if provenance is None:
                raise ValueError(f"{label} lacks fresh generator-family replay")
            return provenance

        classified = _classify_rows(
            sources,
            training_corpora,
            training_digests,
            family_source_binding=held_family_binding,
            family_replay_fn=held_family_replay,
        )
        family_authority.validate_public_family_source_binding(
            family_authority.public_family_source_binding(
                family_authority.family_source_bindings()),
            expected=held_family_binding,
        )
        for snapshot in family_snapshots:
            snapshot.assert_unchanged()
        for snapshot in all_snapshots:
            snapshot.assert_unchanged()
        yield classified, [*training_digests]
        family_authority.validate_public_family_source_binding(
            family_authority.public_family_source_binding(
                family_authority.family_source_bindings()),
            expected=held_family_binding,
        )
        for snapshot in family_snapshots:
            snapshot.assert_unchanged()
        for snapshot in all_snapshots:
            snapshot.assert_unchanged()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", type=Path, default=[])
    parser.add_argument("--certificate", action="append", type=Path, default=[])
    parser.add_argument(
        "--supplemental-dataset", action="append", type=Path, default=[])
    parser.add_argument(
        "--supplemental-certificate", action="append", type=Path, default=[])
    parser.add_argument("--training-corpus", action="append", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--audit-only", action="store_true")
    action.add_argument("--output", type=Path)
    args = parser.parse_args()

    with _load_and_classify(
            args.dataset, args.certificate, args.training_corpus,
            supplemental_datasets=args.supplemental_dataset,
            supplemental_certificates=args.supplemental_certificate) as (
                classified, training_digests):
        audit = audit_transfer_pool(classified)
        audit["training_corpora_sha256"] = training_digests
        if args.audit_only:
            print(json.dumps(audit, indent=2, sort_keys=True))
            return 0
        selected = select_transfer_rows(classified)
        output = publish_json_exclusive(args.output, selected)
        print(json.dumps({
            "output": output,
            "row_count": len(selected),
            "selection": audit_transfer_pool(selected),
            "training_corpora_sha256": training_digests,
        }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

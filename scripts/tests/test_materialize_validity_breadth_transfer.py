from __future__ import annotations

from collections import Counter
import copy
from contextlib import ExitStack
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
GEM = ROOT / "gem_pipeline"
for path in (str(SCRIPTS), str(GEM), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import materialize_validity_breadth_transfer as transfer
from checkpoint_metadata import snapshot_regular_file
from strict_c_family_authority import (
    FAMILY_GROUP_SCHEMA,
    FAMILY_PROVENANCE_SCHEMA,
    canonical_sha256,
    family_case,
    family_source_binding_from_digests,
    family_source_bindings,
    family_source_paths,
    public_family_source_binding,
    stage_family_source_snapshots,
)
import validity_breadth_matrix as matrix
from supplemental_families import SUPPLEMENTAL_FAMILIES


FAMILY_SOURCE_BINDING = {
    "profile": matrix.FAMILY_SOURCE_BINDING_PROFILE,
    "aggregate_sha256": "f" * 64,
}


def _held_registry_index():
    return next(
        index for index, family in enumerate(SUPPLEMENTAL_FAMILIES)
        if family.__name__.startswith("held_"))


def _training_rows():
    rows = []
    for index in range(4):
        rows.append({
            "family": f"seen-composition-{index}",
            "instruction": f"seen composition family {index}",
            "code": f"int training_comp_{index}(int value) {{ return value; }}",
            "testbench": (
                f"int main(void) {{ return training_comp_{index}(0); }}"),
        })
        rows.append({
            "family": f"seen-baseline-{index}",
            "instruction": f"seen baseline family {index}",
            "code": (
                f"int training_base_{index}(int value) {{ int acc = value; "
                "while (acc > 999) acc--; return acc; }"),
            "testbench": (
                f"int main(void) {{ return training_base_{index}(0); }}"),
        })
    return rows


def _candidate(index: int, stratum: str):
    if stratum == "unseen_family":
        family = f"held-family-{index % 8}"
        code = (
            f"int f_{index}(int x) {{ if (x < 0) return -x; "
            f"return x + {index + 1}; }}")
    elif stratum == "unseen_composition":
        family = f"seen-composition-{index % 4}"
        code = f"int f_{index}(int x) {{ return x * x + {index + 1}; }}"
    else:
        family = f"seen-baseline-{index % 4}"
        code = (
            f"int f_{index}(int x) {{ int y = x; while (y > {index + 1}) "
            "y--; return y; }")
    prompt = f"Implement int f_{index}(int x) for transfer case {index}."
    testbench = f"int main(void) {{ return f_{index}(0) != {index + 1}; }}"
    case_id = f"case-{index:03d}"
    return {
        "case_id": case_id,
        "family": family,
        "quadruplet": {
            "instruction": prompt,
            "reasoning": "The implementation follows the bounded contract.",
            "code": code,
            "testbench": testbench,
        },
    }, {
        "case_id": case_id,
        "family": family,
        "oracle": {"sha256": "a" * 64},
        "reference_admission": {"evidence_sha256": "b" * 64},
    }


def _source(strata, *, certificate_profile=None):
    rows = []
    entries = {}
    for index, stratum in enumerate(strata):
        row, entry = _candidate(index, stratum)
        rows.append(row)
        entries[row["case_id"]] = entry
    return transfer.CertifiedSource(
        dataset_sha256="c" * 64,
        certificate_sha256="d" * 64,
        certificate_profile=(
            certificate_profile
            or (transfer.SUPPLEMENTAL_CERTIFICATE_PROFILE
                if "unseen_family" in strata
                else transfer.ORDINARY_CERTIFICATE_PROFILE)
        ),
        rows=tuple(rows),
        entries=entries,
    )


def _synthetic_family_replay(row, _entry, *, label):
    family = str(row["family"])
    quad = row["quadruplet"]
    group = int(str(row["case_id"]).rsplit("-", 1)[1]) % 8
    return {
        "schema": FAMILY_PROVENANCE_SCHEMA,
        "registry_namespace": "supplemental",
        "registry_index": group,
        "sample_index": int(str(row["case_id"]).rsplit("-", 1)[1]),
        "complexity": 0,
        "callable_module": f"fixture.family_{group}",
        "callable_name": f"fixture_family_{group}",
        "family": family,
        "quadruplet_sha256": canonical_sha256(quad),
    }


def _synthetic_group_validator(provenance, _training, *, label):
    group = int(provenance["registry_index"])
    identity = {
        "registry_namespace": "supplemental",
        "registry_index": group,
        "callable_module": provenance["callable_module"],
        "callable_name": provenance["callable_name"],
    }
    return {
        "schema": FAMILY_GROUP_SCHEMA,
        "group_id": canonical_sha256(identity),
        **identity,
        "canonical_families": [matrix.canonical_family_key(provenance["family"])],
    }


def test_classification_and_selection_preserve_both_disjointness_floors():
    requested = [
        *(["unseen_family"] * matrix.MIN_UNSEEN_FAMILY_ROWS),
        *(["unseen_composition"] * matrix.MIN_UNSEEN_COMPOSITION_ROWS),
        *(["exact_skeleton_disjoint"] * (
            matrix.TRANSFER_ROWS
            - matrix.MIN_UNSEEN_FAMILY_ROWS
            - matrix.MIN_UNSEEN_COMPOSITION_ROWS)),
    ]
    classified = transfer._classify_rows(
        [_source(requested)], [_training_rows()], ["e" * 64],
        family_source_binding=FAMILY_SOURCE_BINDING,
        family_replay_fn=_synthetic_family_replay,
        family_group_fn=_synthetic_group_validator)
    assert Counter(row["stratum"] for row in classified) == Counter(requested)
    assert classified[0]["training_disjoint"]["family"] is True
    assert classified[0]["training_disjoint"]["composition"] is True
    assert classified[matrix.MIN_UNSEEN_FAMILY_ROWS][
        "training_disjoint"]["family"] is False
    assert classified[matrix.MIN_UNSEEN_FAMILY_ROWS][
        "training_disjoint"]["composition"] is True

    selected = transfer.select_transfer_rows(classified)
    audit = transfer.audit_transfer_pool(selected)
    assert len(selected) == matrix.TRANSFER_ROWS
    assert audit["ready_for_matrix_selection"] is True
    assert len(audit["unseen_family_labels"]) == 8
    assert len(audit["unseen_family_group_ids"]) == 8


def test_seen_family_novel_compositions_do_not_fake_unseen_family_rows():
    source = _source(["unseen_composition"] * matrix.TRANSFER_ROWS)
    classified = transfer._classify_rows(
        [source], [_training_rows()], ["e" * 64],
        family_source_binding=FAMILY_SOURCE_BINDING)
    audit = transfer.audit_transfer_pool(classified)
    assert audit["strata"] == {"unseen_composition": matrix.TRANSFER_ROWS}
    assert audit["deficits"] == {
        "total_rows": 0,
        "unseen_family_rows": matrix.MIN_UNSEEN_FAMILY_ROWS,
        "unseen_families": matrix.MIN_UNSEEN_FAMILIES,
        "unseen_family_groups": matrix.MIN_UNSEEN_FAMILIES,
        "unseen_family_label_balance": 1,
        "unseen_family_group_balance": 1,
        "unseen_composition_rows": 0,
    }
    with pytest.raises(ValueError, match="unseen_family_rows=32"):
        transfer.select_transfer_rows(classified)


def test_many_labels_from_one_callable_do_not_satisfy_group_floor():
    requested = [
        *("unseen_family" for _ in range(matrix.MIN_UNSEEN_FAMILY_ROWS)),
        *("unseen_composition" for _ in range(
            matrix.TRANSFER_ROWS - matrix.MIN_UNSEEN_FAMILY_ROWS)),
    ]

    def one_group_replay(row, entry, *, label):
        provenance = _synthetic_family_replay(row, entry, label=label)
        provenance.update(
            registry_index=0,
            callable_module="fixture.one_group",
            callable_name="one_group",
        )
        return provenance

    def one_group_validator(provenance, _training, *, label):
        return {
            "schema": FAMILY_GROUP_SCHEMA,
            "group_id": "9" * 64,
            "registry_namespace": "supplemental",
            "registry_index": 0,
            "callable_module": "fixture.one_group",
            "callable_name": "one_group",
            "canonical_families": [f"held-family-{index}" for index in range(8)],
        }

    classified = transfer._classify_rows(
        [_source(requested)], [_training_rows()], ["e" * 64],
        family_source_binding=FAMILY_SOURCE_BINDING,
        family_replay_fn=one_group_replay,
        family_group_fn=one_group_validator)
    audit = transfer.audit_transfer_pool(classified)
    assert audit["deficits"]["unseen_family_groups"] == 3
    with pytest.raises(ValueError, match="unseen_family_groups=3"):
        transfer.select_transfer_rows(classified)


def test_callable_group_imbalance_blocks_selection():
    requested = [
        *("unseen_family" for _ in range(matrix.MIN_UNSEEN_FAMILY_ROWS)),
        *("unseen_composition" for _ in range(
            matrix.TRANSFER_ROWS - matrix.MIN_UNSEEN_FAMILY_ROWS)),
    ]

    def imbalanced_group(provenance, _training, *, label):
        sample = int(provenance["sample_index"])
        group = 0 if sample < 20 else 1 + (sample - 20) // 4
        identity = {
            "registry_namespace": "supplemental",
            "registry_index": group,
            "callable_module": f"fixture.imbalanced_{group}",
            "callable_name": f"imbalanced_{group}",
        }
        return {
            "schema": FAMILY_GROUP_SCHEMA,
            "group_id": canonical_sha256(identity),
            **identity,
            "canonical_families": [f"held-family-{index}" for index in range(8)],
        }

    classified = transfer._classify_rows(
        [_source(requested)], [_training_rows()], ["e" * 64],
        family_source_binding=FAMILY_SOURCE_BINDING,
        family_replay_fn=_synthetic_family_replay,
        family_group_fn=imbalanced_group)
    audit = transfer.audit_transfer_pool(classified)
    assert audit["deficits"]["unseen_family_group_balance"] == 1
    with pytest.raises(ValueError, match="unseen_family_group_balance=1"):
        transfer.select_transfer_rows(classified)


def test_certificate_family_relabel_is_rejected_before_classification():
    source = _source(["unseen_family"])
    source.entries["case-000"]["family"] = "renamed-family"
    with pytest.raises(ValueError, match="family mismatch"):
        transfer._classify_rows(
            [source], [_training_rows()], ["e" * 64],
            family_source_binding=FAMILY_SOURCE_BINDING)


def test_ordinary_certificate_cannot_launder_unseen_family_credit():
    source = _source(
        ["unseen_family"],
        certificate_profile=transfer.ORDINARY_CERTIFICATE_PROFILE,
    )
    with pytest.raises(ValueError, match="supplemental certificate profile"):
        transfer._classify_rows(
            [source], [_training_rows()], ["e" * 64],
            family_source_binding=FAMILY_SOURCE_BINDING,
            family_replay_fn=_synthetic_family_replay,
            family_group_fn=_synthetic_group_validator)


def test_fixed_mutation_catalog_rejects_whole_catalog_substitution():
    forged = {
        "mutation_catalog": ["return_zero", "return_one", "negate_result"],
    }
    with pytest.raises(ValueError, match="fixed mutation catalog"):
        transfer._strict_c_lane(forged)


def test_supplemental_pool_rejects_group_imbalance_with_balanced_subset():
    counts = (17, 8, 8, 7)
    rows = []
    descriptors = []
    for group, count in enumerate(counts):
        identity = {
            "registry_namespace": "supplemental",
            "registry_index": group,
            "callable_module": f"fixture.pool_{group}",
            "callable_name": f"pool_{group}",
        }
        descriptor = {
            "schema": FAMILY_GROUP_SCHEMA,
            "group_id": canonical_sha256(identity),
            **identity,
            "canonical_families": [f"held-pool-{group}"],
        }
        descriptors.append(descriptor)
        rows.extend({
            "family_provenance": {
                **identity,
                "family": f"held-pool-{group}",
            },
        } for _ in range(count))

    def validate(provenance, _training, *, label):
        return descriptors[int(provenance["registry_index"])]

    with pytest.raises(ValueError, match="group counts exceed the 2:1"):
        transfer._validate_supplemental_group_inventory(
            rows,
            sorted(descriptors, key=lambda item: item["group_id"]),
            {},
            family_group_fn=validate,
        )


def test_cosmetic_family_label_changes_do_not_mint_a_new_family():
    source = _source(["unseen_composition"])
    row = source.rows[0]
    row["family"] = "  SEEN-COMPOSITION-0  "
    source.entries["case-000"]["family"] = row["family"]
    classified = transfer._classify_rows(
        [source], [_training_rows()], ["e" * 64],
        family_source_binding=FAMILY_SOURCE_BINDING)
    assert classified[0]["stratum"] == "unseen_composition"
    assert classified[0]["training_disjoint"]["family"] is False


def test_duplicate_case_identity_across_certified_sources_is_rejected():
    source = _source(["unseen_family"])
    with pytest.raises(ValueError, match="duplicate certified transfer case_id"):
        transfer._classify_rows(
            [source, source], [_training_rows()], ["e" * 64],
            family_source_binding=FAMILY_SOURCE_BINDING,
            family_replay_fn=_synthetic_family_replay,
            family_group_fn=_synthetic_group_validator)


def test_unseen_family_requires_exact_generator_replay():
    row, provenance = family_case(
        _held_registry_index(), 0, 0, registry_namespace="supplemental")
    entry = {
        "case_id": row["case_id"],
        "family": row["family"],
        "family_provenance_sha256": canonical_sha256(provenance),
        "oracle": {"sha256": "a" * 64},
        "reference_admission": {"evidence_sha256": "b" * 64},
    }
    source = transfer.CertifiedSource(
        dataset_sha256="c" * 64,
        certificate_sha256="d" * 64,
        certificate_profile=transfer.SUPPLEMENTAL_CERTIFICATE_PROFILE,
        rows=(row,),
        entries={row["case_id"]: entry},
    )
    classified = transfer._classify_rows(
        [source], [_training_rows()], ["e" * 64],
        family_source_binding=FAMILY_SOURCE_BINDING)
    assert classified[0]["stratum"] == "unseen_family"

    row["family"] = "self-consistently-relabeled-family"
    entry["family"] = row["family"]
    with pytest.raises(ValueError, match="does not match generator replay"):
        transfer._classify_rows(
            [source], [_training_rows()], ["e" * 64],
            family_source_binding=FAMILY_SOURCE_BINDING)


def test_rekeyed_generator_clone_is_rejected():
    row, provenance = family_case(0, 0, 0)
    row["case_id"] = "forged-clone-id"
    entry = {
        "case_id": row["case_id"],
        "family": row["family"],
        "family_provenance_sha256": canonical_sha256(provenance),
        "oracle": {"sha256": "a" * 64},
        "reference_admission": {"evidence_sha256": "b" * 64},
    }
    source = transfer.CertifiedSource(
        dataset_sha256="c" * 64,
        certificate_sha256="d" * 64,
        certificate_profile=transfer.SUPPLEMENTAL_CERTIFICATE_PROFILE,
        rows=(row,),
        entries={row["case_id"]: entry},
    )
    with pytest.raises(ValueError, match="case identity is not canonical"):
        transfer._classify_rows(
            [source], [_training_rows()], ["e" * 64],
            family_source_binding=FAMILY_SOURCE_BINDING)


def test_exact_quadruplet_clone_is_rejected_before_selection():
    source = _source(["unseen_family", "unseen_family"])
    source.rows[1]["quadruplet"] = copy.deepcopy(source.rows[0]["quadruplet"])
    with pytest.raises(ValueError, match="repeats an exact quadruplet"):
        transfer._classify_rows(
            [source], [_training_rows()], ["e" * 64],
            family_source_binding=FAMILY_SOURCE_BINDING,
            family_replay_fn=_synthetic_family_replay,
            family_group_fn=_synthetic_group_validator)


def test_family_source_closure_includes_dynamic_composition_pool():
    bound = {path.resolve() for path in family_source_paths()}
    dynamic = {
        path.resolve()
        for path in (ROOT / "scripts/composition/pool").glob("*.py")
    }
    assert dynamic
    assert dynamic <= bound


def test_full_family_replay_runs_from_held_staged_sources(tmp_path):
    row, provenance = family_case(0, 0, 0)
    entry = {
        "case_id": row["case_id"],
        "family": row["family"],
        "family_provenance_sha256": canonical_sha256(provenance),
    }
    source = transfer.CertifiedSource(
        dataset_sha256="c" * 64,
        certificate_sha256="d" * 64,
        certificate_profile=transfer.SUPPLEMENTAL_CERTIFICATE_PROFILE,
        rows=(row,),
        entries={row["case_id"]: entry},
    )
    with ExitStack() as stack:
        snapshots = [stack.enter_context(snapshot_regular_file(
            path, label=f"test family replay source {index}"))
            for index, path in enumerate(family_source_paths())]
        held = public_family_source_binding(
            family_source_binding_from_digests({
                Path(snapshot.source_path).absolute(): snapshot.sha256
                for snapshot in snapshots
            }))
        assert held == public_family_source_binding(family_source_bindings())
        staged_root = stage_family_source_snapshots(
            snapshots, tmp_path / "staged-family-sources")
        replayed = transfer._fresh_family_replays(
            [source], held, staged_root)
    assert replayed == {row["case_id"]: provenance}

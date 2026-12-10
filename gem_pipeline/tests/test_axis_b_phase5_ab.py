from collections import Counter
import copy
import hashlib
import io
import os
import sys
import json
from types import SimpleNamespace

import torch

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
sys.path.insert(0, GEM)

from axis_b_phase5_ab import (
    build_execution_plan,
    consolidate_report,
    derive_grouped_artifacts,
    _prove_minimum_repair_ready_geometry,
    _require_sha256,
    REPAIR_READY_SPLIT_CONTRACT,
    REPAIR_READY_SPLIT_SCHEMA,
    select_grouped_holdout,
    select_repair_ready_grouped_holdout,
)
import validity_breadth_matrix as validity_matrix
import axis_b_phase5_ab as axis_b
import axis_b_manifest
import train_evolved_weights as train_evolved


def _rows():
    rows = []
    for topic in range(10, 16):
        rows.append({"topic": topic, "idx": 0, "tier": 0, "mode": "off_by_one"})
        if topic % 2 == 0:
            rows.append({
                "topic": topic, "idx": 0, "tier": 0,
                "mode": "wrong_arithmetic_op",
            })
    return rows


@pytest.mark.parametrize("serializer", [axis_b._json_bytes, axis_b._jsonl_bytes])
def test_authority_serializers_reject_nonfinite_output(serializer):
    payload = {"value": float("nan")}
    argument = payload if serializer is axis_b._json_bytes else [payload]

    with pytest.raises(ValueError, match="Out of range float values"):
        serializer(argument)


def test_grouped_split_is_deterministic_covered_and_source_disjoint():
    rows = _rows()
    first = select_grouped_holdout(rows, fraction=0.25, seed=7)
    second = select_grouped_holdout(rows, fraction=0.25, seed=7)
    assert first == second
    assert first["train_mode_counts"].keys() == first["holdout_mode_counts"].keys()
    train_groups = {
        (rows[index]["topic"], rows[index]["idx"], rows[index]["tier"])
        for index in first["train_indices"]
    }
    held_groups = {
        (rows[index]["topic"], rows[index]["idx"], rows[index]["tier"])
        for index in first["holdout_indices"]
    }
    assert train_groups.isdisjoint(held_groups)


def test_grouped_split_seed_changes_selection():
    rows = _rows()
    selections = {
        tuple(select_grouped_holdout(rows, fraction=0.25, seed=seed)["holdout_indices"])
        for seed in range(8)
    }
    assert len(selections) > 1


@pytest.mark.parametrize(("fraction", "seed"), [
    (0.0, 0), (1.0, 0), (float("nan"), 0), (0.2, -1), (0.2, True),
])
def test_grouped_split_rejects_invalid_controls(fraction, seed):
    with pytest.raises(ValueError):
        select_grouped_holdout(_rows(), fraction=fraction, seed=seed)


def test_grouped_split_rejects_singleton_mode():
    rows = _rows() + [
        {"topic": 99, "idx": 0, "tier": 0, "mode": "singleton"},
    ]
    with pytest.raises(ValueError, match="at least two"):
        select_grouped_holdout(rows, fraction=0.2, seed=0)


def test_grouped_split_rejects_boolean_source_identity():
    rows = _rows()
    rows[0] = {**rows[0], "topic": True}
    with pytest.raises(ValueError, match="malformed"):
        select_grouped_holdout(rows, fraction=0.2, seed=0)


def test_required_digest_rejects_malformed_or_stale_values():
    _require_sha256("input", "a" * 64, "a" * 64)
    with pytest.raises(ValueError, match="lowercase hexadecimal"):
        _require_sha256("input", "A" * 64, "a" * 64)
    with pytest.raises(ValueError, match="does not match"):
        _require_sha256("input", "a" * 64, "b" * 64)


def test_derived_artifacts_bind_parent_split_and_exact_bytes():
    provenance = _rows()
    pairs = [
        {"prompt": f"p{index}", "chosen": "good", "rejected": "bad"}
        for index in range(len(provenance))
    ]

    class Tokenizer:
        @staticmethod
        def encode(text):
            return list(text)

    parent = {
        "output_sha256": "a" * 64,
        "accepted_provenance": provenance,
        "token_budget_binding": {
            "tokenizer": "tok.json", "tokenizer_sha256": "b" * 64,
            "counting": "ReasoningTokenizer.encode(prompt)+encode(response)",
            "seq_len": 64, "headroom": 32, "max_tokens": 32,
            "max_accepted_tokens": 10,
        },
        "source_bindings": {
            "files": {"generator.py": "c" * 64},
            "aggregate_sha256": "d" * 64,
        },
    }
    derived = derive_grouped_artifacts(
        pairs, parent, parent_manifest_sha256="e" * 64,
        tokenizer=Tokenizer(), fraction=0.25, seed=7)

    assert len(derived["train_pairs"]) + len(derived["holdout_pairs"]) == len(pairs)
    assert derived["train_manifest"]["output_sha256"] == __import__(
        "hashlib").sha256(derived["train_bytes"]).hexdigest()
    assert derived["holdout_manifest"]["output_sha256"] == __import__(
        "hashlib").sha256(derived["holdout_bytes"]).hexdigest()
    assert derived["train_manifest"]["derivation"]["parent_manifest_sha256"] == "e" * 64
    assert derived["train_manifest"]["accepted_provenance"] == [
        provenance[index] for index in derived["split"]["train_indices"]]
    assert derived["holdout_manifest"]["accepted_provenance"] == [
        provenance[index] for index in derived["split"]["holdout_indices"]]


def test_derived_train_manifest_remains_valid_schema_v3_consumer_input(
        monkeypatch):
    provenance = _rows()
    pairs = [
        {"prompt": f"p{index}", "chosen": "good", "rejected": "bad"}
        for index in range(len(provenance))
    ]

    class Tokenizer:
        @staticmethod
        def encode(text):
            return list(text)

    tasks = sorted({
        (row["topic"], row["idx"], row["tier"])
        for row in provenance
    })
    evidence = [{
        "topic": topic,
        "idx": index,
        "tier": tier,
        "quad_sha256": "1" * 64,
        "admission_result_sha256": "2" * 64,
        "verification_sha256": "3" * 64,
        "admitted": True,
        "verification_success": True,
    } for topic, index, tier in tasks]
    verifier = {
        "container_mode": True,
        "host_execution": False,
        "docker_image_digest": "sha256:" + "4" * 64,
        "gcc_major": 13,
        "c_standard": "c11",
        "compile_flags": list(axis_b_manifest.REQUIRED_GCC_FLAGS),
        "sanitizers": list(axis_b_manifest.REQUIRED_SANITIZERS),
        "bound_execution_checks": True,
    }
    parent = {
        "schema_version": axis_b_manifest.MANIFEST_SCHEMA_VERSION,
        "admission": dict(axis_b_manifest.ADMISSION_CONTRACT),
        "output_sha256": "a" * 64,
        "pair_count": len(pairs),
        "positive_sample_count": len(tasks),
        "scope": {"tasks": [list(task) for task in tasks],
                  "task_count": len(tasks)},
        "reference_admission": axis_b_manifest.build_reference_admission_binding(
            evidence, verifier),
        "reference_reconciliation": {
            "profile": axis_b_manifest.REFERENCE_RECONCILIATION_PROFILE,
            "max_rounds": 0,
            "serial": True,
            "initial_failure_count": 0,
            "reconciled_count": 0,
            "entries": [],
            "evidence_sha256": axis_b_manifest.canonical_sha256([]),
        },
        "generator_skips": {},
        "accepted_provenance": provenance,
        "token_budget_binding": {
            "tokenizer": "tok.json",
            "tokenizer_sha256": "b" * 64,
            "counting": "ReasoningTokenizer.encode(prompt)+encode(response)",
            "seq_len": 64,
            "headroom": 32,
            "max_tokens": 32,
            "max_accepted_tokens": 10,
        },
        "source_bindings": {
            "files": {"generator.py": "c" * 64},
            "aggregate_sha256": "d" * 64,
        },
        "future_authority_binding": {"nested": ["preserve"]},
    }
    parent_before = copy.deepcopy(parent)
    derived = derive_grouped_artifacts(
        pairs,
        parent,
        parent_manifest_sha256="e" * 64,
        tokenizer=Tokenizer(),
        fraction=0.25,
        seed=7,
    )
    source_checks = []
    monkeypatch.setattr(
        train_evolved,
        "validate_axis_b_source_bindings",
        lambda _root, topics, bindings: source_checks.append(
            (tuple(topics), bindings)),
    )
    train_manifest = derived["train_manifest"]
    validated = train_evolved._validate_prebuilt_axis_b_manifest(
        io.StringIO(json.dumps(train_manifest)),
        preference_sha256=hashlib.sha256(derived["train_bytes"]).hexdigest(),
        pair_count=len(derived["train_pairs"]),
        tokenizer_sha256="b" * 64,
        token_budget=32,
        preference_pairs=derived["train_pairs"],
        tokenizer=Tokenizer(),
    )

    assert validated == train_manifest
    assert source_checks == [(tuple(topic for topic, _index, _tier in tasks),
                              parent["source_bindings"])]
    assert train_manifest["future_authority_binding"] == \
        parent["future_authority_binding"]
    assert train_manifest["future_authority_binding"] is not \
        parent["future_authority_binding"]
    assert parent == parent_before


class _RepairTokenizer:
    has_native_think_tokens = True

    @staticmethod
    def encode(value):
        return value.split()


def _repair_ready_parent():
    group_modes = []
    modes = validity_matrix.FAILURE_MODES
    for group in range(36):
        primary = modes[group // validity_matrix.REPAIRS_PER_MODE]
        group_modes.append((primary, modes[(modes.index(primary) + 1) % len(modes)]))
    group_modes.append(tuple(modes[:4]))
    for group in range(37, 42):
        start = group % len(modes)
        group_modes.append(tuple(modes[(start + offset) % len(modes)]
                                 for offset in range(3)))
    for group in range(42, 48):
        group_modes.append((modes[group - 42], modes[(group - 41) % len(modes)]))

    pairs = []
    provenance = []
    for group, selected_modes in enumerate(group_modes):
        for mode_index, mode in enumerate(selected_modes):
            reference = f"int f_{group}(int x) {{ return x + {group + 1}; }}"
            rejected = f"int f_{group}(int x) {{ return x - {mode_index + 1}; }}"
            pairs.append({
                "prompt": f"Implement int f_{group}(int x).",
                "chosen": f"<think>valid</think>\n{reference}",
                "rejected": f"<think>invalid</think>\n{rejected}",
            })
            provenance.append({
                "topic": 100 + group,
                "idx": 0,
                "tier": 0,
                "mode": mode,
            })
    return pairs, provenance


def test_repair_ready_split_has_exact_geometry_and_balanced_matching():
    pairs, provenance = _repair_ready_parent()
    first = select_repair_ready_grouped_holdout(
        pairs,
        provenance,
        tokenizer=_RepairTokenizer(),
        tokenizer_sha256="b" * 64,
        seq_len=3072,
        fraction=0.2,
        seed=0,
    )
    second = select_repair_ready_grouped_holdout(
        pairs,
        provenance,
        tokenizer=_RepairTokenizer(),
        tokenizer_sha256="b" * 64,
        seq_len=3072,
        fraction=0.2,
        seed=0,
    )
    assert first == second
    assert first["schema"] == REPAIR_READY_SPLIT_SCHEMA
    assert first["selection_contract"] == REPAIR_READY_SPLIT_CONTRACT
    assert first["holdout_rows"] == validity_matrix.AXIS_B_ROWS
    assert first["holdout_groups"] == validity_matrix.AXIS_B_GROUPS
    assert first["repair_selection"]["parent_pool_audit"]["matrix_ready"] is True
    assert first["repair_selection"]["preference_contract"] == \
        validity_matrix.REPAIR_READY_PREFERENCE_CONTRACT
    assert first["repair_selection"]["churn_optimal"] is True
    assert first["repair_selection"]["churn_initial_lower_bound"] == \
        first["repair_selection"]["churn_proved_minimum"]
    assert first["repair_selection"]["churn_proved_minimum"] == \
        first["repair_selection"]["added_groups"]
    assert first["repair_selection"]["infeasible_churn_levels"] == []
    assert first["repair_selection"]["retained_baseline_groups"] + \
        first["repair_selection"]["added_groups"] == \
        validity_matrix.AXIS_B_GROUPS
    assert first["repair_selection"]["retained_baseline_groups"] + \
        first["repair_selection"]["removed_groups"] == \
        first["repair_selection"]["baseline_holdout_groups"]
    assert len(set(first["repair_selection"]["selected_group_ids"])) == \
        validity_matrix.REPAIR_ROWS
    assert set(first["train_mode_counts"]) == set(validity_matrix.FAILURE_MODES)
    assert set(first["holdout_mode_counts"]) == set(validity_matrix.FAILURE_MODES)


def test_repair_ready_split_fails_closed_on_impossible_context_budget():
    pairs, provenance = _repair_ready_parent()
    with pytest.raises(ValueError, match="cannot supply a repair-ready"):
        select_repair_ready_grouped_holdout(
            pairs,
            provenance,
            tokenizer=_RepairTokenizer(),
            tokenizer_sha256="b" * 64,
            seq_len=8,
            fraction=0.2,
            seed=0,
        )


def test_geometry_search_explores_joint_multi_group_alternatives(monkeypatch):
    modes = validity_matrix.FAILURE_MODES
    provenance = []
    axis_rows = []
    candidates = {mode: {} for mode in modes}
    ranks = {}
    identities = {}
    preferred_groups = set()
    labels = {}
    next_topic = 1000

    def add_group(label, group_modes, *, preferred, priorities):
        nonlocal next_topic
        identity = (next_topic, 0, 0)
        next_topic += 1
        group_id = validity_matrix.source_group_id(*identity)
        identities[group_id] = identity
        labels[label] = group_id
        if preferred:
            preferred_groups.add(identity)
        for mode in group_modes:
            provenance.append({
                "topic": identity[0], "idx": 0, "tier": 0, "mode": mode,
            })
            row = {
                "case_id": f"{label}-{mode}",
                "group_id": group_id,
                "mode": mode,
            }
            axis_rows.append(row)
            candidates[mode][group_id] = row
            ranks[(mode, group_id)] = (priorities.get(mode, 4), label)

    for index in range(3):
        add_group(
            f"P0-{index}", (modes[0],), preferred=True,
            priorities={modes[0]: 0})
    for mode_index in range(1, 6):
        primary = modes[mode_index]
        first_extra = modes[1 + mode_index % 5]
        second_extra = modes[1 + (mode_index + 1) % 5]
        for index in range(6):
            group_modes = [primary, first_extra]
            if mode_index == 1 and index == 0:
                group_modes.append(second_extra)
            add_group(
                f"P{mode_index}-{index}", tuple(group_modes), preferred=True,
                priorities={primary: 0})
    filler_pairs = (
        (modes[1], modes[2]), (modes[3], modes[4]),
        (modes[5], modes[1]), (modes[2], modes[3]),
        (modes[4], modes[5]), (modes[1], modes[3]),
        (modes[2], modes[4]), (modes[3], modes[5]),
        (modes[4], modes[1]),
    )
    for index, group_modes in enumerate(filler_pairs):
        add_group(
            f"fill-{index}", group_modes, preferred=True,
            priorities={mode: 3 for mode in group_modes})
    for label in ("A", "B", "C"):
        add_group(
            label, (modes[0],), preferred=False,
            priorities={modes[0]: 1})
    wide_groups = {
        "D": (modes[0], modes[2], modes[3], modes[4], modes[5]),
        "E": (modes[0], modes[1], modes[3], modes[4], modes[5]),
        "F": (modes[0], modes[1], modes[2], modes[4], modes[5]),
    }
    for label, group_modes in wide_groups.items():
        add_group(
            label, group_modes, preferred=False,
            priorities={modes[0]: 2})

    preferred_ids = {
        validity_matrix.source_group_id(*identity)
        for identity in preferred_groups
    }

    def select_sources(eligible_rows, **_kwargs):
        eligible_ids = {str(row["group_id"]) for row in eligible_rows}
        filtered = {
            mode: {
                group: row for group, row in candidates[mode].items()
                if group in eligible_ids
            }
            for mode in modes
        }
        selected_groups = validity_matrix._minimum_cost_repair_groups(
            filtered, ranks, preferred_ids)
        return [
            filtered[mode][group]
            for mode in modes for group in selected_groups[mode]
        ]

    initial = select_sources(axis_rows)
    assert {
        str(row["group_id"]) for row in initial
        if str(row["group_id"]) not in preferred_ids
    } == {labels["A"], labels["B"], labels["C"]}
    flow_calls = 0
    minimum_cost = validity_matrix._minimum_cost_repair_groups

    def counted_minimum_cost(*args, **kwargs):
        nonlocal flow_calls
        flow_calls += 1
        return minimum_cost(*args, **kwargs)

    monkeypatch.setattr(
        validity_matrix, "_minimum_cost_repair_groups", counted_minimum_cost)
    selected, split, added, proved_minimum, infeasible = \
        _prove_minimum_repair_ready_geometry(
        provenance,
        axis_rows,
        identities,
        preferred_group_ids=preferred_ids,
        preferred_groups=preferred_groups,
        tokenizer=object(),
        tokenizer_sha256="b" * 64,
        seq_len=3072,
        target_rows=91,
        target_groups=42,
        fraction=0.2,
        seed=0,
        churn_initial_lower_bound=2,
        repair_candidates=candidates,
        repair_ranks=ranks,
    )
    assert {
        str(row["group_id"]) for row in selected
        if str(row["group_id"]) not in preferred_ids
    } == {labels["D"], labels["E"], labels["F"]}
    assert added == {labels["D"], labels["E"], labels["F"]}
    assert proved_minimum == 3
    assert infeasible == [2]
    assert split["holdout_rows"] == 91
    assert split["holdout_groups"] == 42
    assert flow_calls <= 1000

    inner_flow_calls = 0

    def malformed_inner_flow(*args, **kwargs):
        nonlocal inner_flow_calls
        inner_flow_calls += 1
        if inner_flow_calls == 2:
            raise ValueError("malformed min-flow state")
        return minimum_cost(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(
            validity_matrix, "_minimum_cost_repair_groups",
            malformed_inner_flow)
        with pytest.raises(ValueError, match="malformed min-flow state"):
            _prove_minimum_repair_ready_geometry(
                provenance,
                axis_rows,
                identities,
                preferred_group_ids=preferred_ids,
                preferred_groups=preferred_groups,
                tokenizer=object(),
                tokenizer_sha256="b" * 64,
                seq_len=3072,
                target_rows=91,
                target_groups=42,
                fraction=0.2,
                seed=0,
                churn_initial_lower_bound=3,
                repair_candidates=candidates,
                repair_ranks=ranks,
            )

    def malformed_completion(*_args, **_kwargs):
        raise ValueError("malformed completion state")

    with monkeypatch.context() as context:
        context.setattr(
            axis_b, "_complete_repair_ready_groups", malformed_completion)
        with pytest.raises(ValueError, match="malformed completion state"):
            _prove_minimum_repair_ready_geometry(
                provenance,
                axis_rows,
                identities,
                preferred_group_ids=preferred_ids,
                preferred_groups=preferred_groups,
                tokenizer=object(),
                tokenizer_sha256="b" * 64,
                seq_len=3072,
                target_rows=91,
                target_groups=42,
                fraction=0.2,
                seed=0,
                churn_initial_lower_bound=3,
                repair_candidates=candidates,
                repair_ranks=ranks,
            )


def test_geometry_proof_does_not_swallow_non_frontier_errors(monkeypatch):
    def malformed_search(*_args, **_kwargs):
        raise ValueError("malformed authority input")

    monkeypatch.setattr(
        axis_b, "_search_repair_ready_geometry", malformed_search)
    with pytest.raises(ValueError, match="malformed authority input"):
        _prove_minimum_repair_ready_geometry(
            [],
            [],
            {},
            preferred_group_ids=set(),
            preferred_groups=set(),
            tokenizer=object(),
            tokenizer_sha256="b" * 64,
            seq_len=3072,
            target_rows=91,
            target_groups=42,
            fraction=0.2,
            seed=0,
            churn_initial_lower_bound=2,
            repair_candidates={mode: {} for mode in validity_matrix.FAILURE_MODES},
            repair_ranks={},
        )


def test_geometry_proof_rejects_malformed_controls_before_frontier_search(
        monkeypatch):
    searched = False

    def must_not_search(*_args, **_kwargs):
        nonlocal searched
        searched = True

    monkeypatch.setattr(
        axis_b, "_search_repair_ready_geometry", must_not_search)
    with pytest.raises(ValueError, match="positive integers"):
        _prove_minimum_repair_ready_geometry(
            [],
            [],
            {},
            preferred_group_ids=set(),
            preferred_groups=set(),
            tokenizer=object(),
            tokenizer_sha256="b" * 64,
            seq_len=3072,
            target_rows=False,
            target_groups=42,
            fraction=0.2,
            seed=0,
            churn_initial_lower_bound=2,
            repair_candidates={mode: {} for mode in validity_matrix.FAILURE_MODES},
            repair_ranks={},
        )
    assert searched is False


def test_geometry_proof_searches_exactly_through_terminal_churn(monkeypatch):
    attempted = []

    def terminal_search(*_args, **kwargs):
        churn = kwargs["churn_lower_bound"]
        attempted.append(churn)
        if churn < 4:
            raise axis_b._RepairGeometryFrontierInfeasible(
                f"infeasible at {churn}")
        return [], {"terminal": True}, {"a", "b", "c", "d"}

    monkeypatch.setattr(
        axis_b, "_search_repair_ready_geometry", terminal_search)
    selected, split, added, proved_minimum, infeasible = \
        _prove_minimum_repair_ready_geometry(
            [],
            [],
            {},
            preferred_group_ids=set(),
            preferred_groups=set(),
            tokenizer=object(),
            tokenizer_sha256="b" * 64,
            seq_len=3072,
            target_rows=8,
            target_groups=4,
            fraction=0.2,
            seed=0,
            churn_initial_lower_bound=2,
            repair_candidates={mode: {} for mode in validity_matrix.FAILURE_MODES},
            repair_ranks={},
        )
    assert selected == []
    assert split == {"terminal": True}
    assert added == {"a", "b", "c", "d"}
    assert proved_minimum == 4
    assert infeasible == [2, 3]
    assert attempted == [2, 3, 4]


def test_repair_min_cost_flow_enforces_exact_size_categories():
    candidates = {mode: {} for mode in validity_matrix.FAILURE_MODES}
    ranks = {}
    categories = {}
    preferred = set()
    for mode_index, mode in enumerate(validity_matrix.FAILURE_MODES):
        for index in range(5):
            group = f"preferred-{mode_index}-{index}"
            candidates[mode][group] = {"group_id": group}
            ranks[(mode, group)] = (index, group)
            categories[group] = ("preferred", 1)
            preferred.add(group)
        group = f"added-{mode_index}"
        candidates[mode][group] = {"group_id": group}
        ranks[(mode, group)] = (5, group)
        categories[group] = ("added", 2)

    selected = validity_matrix._minimum_cost_repair_groups(
        candidates,
        ranks,
        preferred,
        group_categories=categories,
        required_category_counts={
            ("preferred", 1): 30,
            ("added", 2): 6,
        },
    )
    selected_categories = Counter(
        categories[group]
        for mode in validity_matrix.FAILURE_MODES
        for group in selected[mode]
    )
    assert selected_categories == {
        ("preferred", 1): 30,
        ("added", 2): 6,
    }

    with pytest.raises(
            validity_matrix._RepairGroupAssignmentInfeasible,
            match="cannot supply 36"):
        validity_matrix._minimum_cost_repair_groups(
            candidates,
            ranks,
            preferred,
            group_categories=categories,
            required_category_counts={
                ("preferred", 1): 31,
                ("added", 2): 5,
            },
        )

    with pytest.raises(ValueError, match="cover all 36"):
        validity_matrix._minimum_cost_repair_groups(
            candidates,
            ranks,
            preferred,
            group_categories=categories,
            required_category_counts={("preferred", 1): 35},
        )


def test_repair_ready_derivation_binds_v2_lineage_and_tokenizer():
    pairs, provenance = _repair_ready_parent()
    parent = {
        "output_sha256": "a" * 64,
        "accepted_provenance": provenance,
        "token_budget_binding": {
            "tokenizer": "tok.json",
            "tokenizer_sha256": "b" * 64,
            "counting": "ReasoningTokenizer.encode(prompt)+encode(response)",
            "seq_len": 3072,
            "headroom": 32,
            "max_tokens": 3040,
            "max_accepted_tokens": 10,
        },
        "source_bindings": {
            "files": {"generator.py": "c" * 64},
            "aggregate_sha256": "d" * 64,
        },
    }
    derived = derive_grouped_artifacts(
        pairs,
        parent,
        parent_manifest_sha256="e" * 64,
        tokenizer=_RepairTokenizer(),
        fraction=0.2,
        seed=0,
        repair_ready=True,
        tokenizer_sha256="b" * 64,
        seq_len=3072,
    )
    assert derived["split"]["schema"] == REPAIR_READY_SPLIT_SCHEMA
    assert derived["holdout_manifest"]["derivation"]["kind"] == \
        "axis_b_phase5_grouped_split_v2"
    with pytest.raises(ValueError, match="tokenizer binding is stale"):
        derive_grouped_artifacts(
            pairs,
            parent,
            parent_manifest_sha256="e" * 64,
            tokenizer=_RepairTokenizer(),
            fraction=0.2,
            seed=0,
            repair_ready=True,
            tokenizer_sha256="f" * 64,
            seq_len=3072,
        )


def _args(tmp_path):
    return SimpleNamespace(
        python=".venv/bin/python",
        base_weights=str(tmp_path / "base.pt"),
        expected_base_sha256="9" * 64,
        expected_base_sidecar_sha256="8" * 64,
        tokenizer=str(tmp_path / "tokenizer.json"),
        expected_tokenizer_sha256="b" * 64,
        c_evolved=str(tmp_path / "c.json"),
        expected_c_evolved_sha256="1" * 64,
        eng_evolved=str(tmp_path / "english.json"),
        expected_eng_evolved_sha256="2" * 64,
        expected_pairs_sha256="a" * 64,
        expected_manifest_sha256="f" * 64,
        seeds="7,11",
        execution_authority="authoritative_slate",
    )


def test_execution_plan_counterbalances_matched_seed_arms(tmp_path):
    plan = build_execution_plan(
        _args(tmp_path), run_dir=tmp_path / "run",
        split={"train_rows": 200, "holdout_rows": 60},
        parent_bindings={"parent_pairs_sha256": "a" * 64})

    assert [item["order"] for item in plan["repetitions"]] == [
        ["control", "treatment"], ["treatment", "control"]]
    assert [item["seed"] for item in plan["repetitions"]] == [7, 11]
    for repetition in plan["repetitions"]:
        for arm in repetition["arms"]:
            command = arm["train_command"]
            assert command[command.index("--seed") + 1] == str(repetition["seed"])
            assert "--deterministic" in command
            if arm["arm"] == "control":
                assert "--skip-default-preference-refinement" in command
                assert "--use-prebuilt-strict-c-valid-over-invalid" not in command
            else:
                assert "--use-prebuilt-strict-c-valid-over-invalid" in command
    assert plan["unchanged_base"]["evaluation_command"][2] == (
        "gem_pipeline/evaluate_axis_b_preferences.py")


def test_consolidated_report_checks_sidecars_and_computes_deltas(tmp_path):
    bindings = {
        "parent_pairs_sha256": "a" * 64,
        "base_checkpoint_sha256": "9" * 64,
        "c_evolved_sha256": "1" * 64,
        "eng_evolved_sha256": "2" * 64,
        "derived_train_sha256": "3" * 64,
        "derived_train_manifest_sha256": "4" * 64,
        "derived_holdout_sha256": "e" * 64,
        "derived_holdout_manifest_sha256": "f" * 64,
        "tokenizer_sha256": "b" * 64,
    }
    plan = build_execution_plan(
        _args(tmp_path), run_dir=tmp_path,
        split={
            "train_rows": 200, "holdout_rows": 60,
            "holdout_mode_counts": {"off_by_one": 60},
        },
        parent_bindings=bindings)
    base_summary = {"pairs": 60, "preference_accuracy": 0.25, "mean_margin": -0.5}
    base_by_mode = {"off_by_one": base_summary}
    base_path = tmp_path / "unchanged-base.evaluation.json"
    base_path.write_text(json.dumps({
        "schema": "axis-b-preference-evaluation-v2", "summary": base_summary,
        "by_mode": base_by_mode,
        "pairs_sha256": "e" * 64, "manifest_sha256": "f" * 64,
        "tokenizer_sha256": "b" * 64,
        "checkpoint_sha256": "9" * 64,
        "runtime": {
            "deterministic_algorithms": True,
            "cublas_workspace_config": ":4096:8",
            "cudnn_benchmark": False,
        },
    }), encoding="utf-8")
    for repetition in plan["repetitions"]:
        for arm in repetition["arms"]:
            digest = ("c" if arm["arm"] == "control" else "d") * 64
            summary = ({"pairs": 60, "preference_accuracy": 0.5, "mean_margin": 0.1}
                       if arm["arm"] == "control"
                       else {"pairs": 60, "preference_accuracy": 0.75, "mean_margin": 0.4})
            checkpoint = __import__("pathlib").Path(arm["checkpoint"])
            checkpoint.write_bytes(b"checkpoint")
            torch.save({
                "checkpoint_sha256": digest,
                "pairs_sha256": "e" * 64,
                "manifest_sha256": "f" * 64,
                "tokenizer_sha256": "b" * 64,
                "run_config": {
                    "default_preference_posture": (
                        "omitted_phase5_control" if arm["arm"] == "control"
                        else "prebuilt_manifest_bound"),
                    "training_seed": repetition["seed"],
                    "deterministic_algorithms": True,
                    "cublas_workspace_config": ":4096:8",
                    "cudnn_benchmark": False,
                    "preference_pair_count": (
                        0 if arm["arm"] == "control" else 200),
                    "preference_update_count": (
                        0 if arm["arm"] == "control" else 200),
                    "preference_inputs": ([] if arm["arm"] == "control" else [{
                        "sha256": "3" * 64,
                        "manifest_sha256": "4" * 64,
                        "pairs": 200,
                    }]),
                    "base_checkpoint_sha256": "9" * 64,
                    "source_inputs": [
                        {"role": "strict_c", "sha256": "1" * 64},
                        {"role": "english", "sha256": "2" * 64},
                    ],
                    "shared": "contract",
                },
            }, arm["checkpoint_sidecar"])
            __import__("pathlib").Path(arm["evaluation"]).write_text(json.dumps({
                "schema": "axis-b-preference-evaluation-v2",
                "checkpoint_sha256": digest,
                "pairs_sha256": "e" * 64,
                "manifest_sha256": "f" * 64,
                "tokenizer_sha256": "b" * 64,
                "runtime": {
                    "deterministic_algorithms": True,
                    "cublas_workspace_config": ":4096:8",
                    "cudnn_benchmark": False,
                },
                "summary": summary,
                "by_mode": {"off_by_one": summary},
            }), encoding="utf-8")

    report = consolidate_report(plan)
    assert report["status"] == "measured_no_automatic_promotion"
    assert report["unchanged_base"]["summary"] == base_summary
    assert [row["treatment_minus_control"] for row in report["repetitions"]] == [
        {"preference_accuracy": 0.25, "mean_margin": pytest.approx(0.3)},
        {"preference_accuracy": 0.25, "mean_margin": pytest.approx(0.3)},
    ]
    assert [row["treatment_minus_control_by_mode"] for row in report["repetitions"]] == [
        {"off_by_one": {
            "preference_accuracy": 0.25,
            "mean_margin": pytest.approx(0.3),
        }},
        {"off_by_one": {
            "preference_accuracy": 0.25,
            "mean_margin": pytest.approx(0.3),
        }},
    ]
    assert report["interpretation"] == {
        "aggregate_gain_sufficient_for_promotion": False,
        "all_modes_non_regressing": True,
        "regressed_modes": [],
    }
    plan["execution_authority"] = "diagnostic_no_authority"
    assert consolidate_report(plan)["status"] == "diagnostic_measured_no_authority"


def test_consolidated_report_rejects_stale_holdout(tmp_path):
    plan = build_execution_plan(
        _args(tmp_path), run_dir=tmp_path,
        split={
            "train_rows": 1, "holdout_rows": 1,
            "holdout_mode_counts": {"off_by_one": 1},
        },
        parent_bindings={
            "base_checkpoint_sha256": "9" * 64,
            "derived_holdout_sha256": "a" * 64,
            "derived_holdout_manifest_sha256": "b" * 64,
            "tokenizer_sha256": "c" * 64,
        })
    __import__("pathlib").Path(
        plan["unchanged_base"]["evaluation"]).write_text(json.dumps({
            "schema": "axis-b-preference-evaluation-v2",
            "pairs_sha256": "0" * 64,
            "manifest_sha256": "b" * 64,
            "tokenizer_sha256": "c" * 64,
            "checkpoint_sha256": "9" * 64,
            "runtime": {
                "deterministic_algorithms": True,
                "cublas_workspace_config": ":4096:8",
                "cudnn_benchmark": False,
            },
            "summary": {"pairs": 1},
            "by_mode": {"off_by_one": {"pairs": 1}},
        }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="holdout is stale"):
        consolidate_report(plan)


@pytest.mark.parametrize(("raw", "message"), [
    (
        '{"schema":"axis-b-preference-evaluation-v2",'
        '"schema":"axis-b-preference-evaluation-v2"}',
        "duplicate JSON key.*schema",
    ),
    (
        '{"schema":"axis-b-preference-evaluation-v2","future":NaN}',
        "non-finite JSON number.*NaN",
    ),
])
def test_consolidated_report_rejects_ambiguous_evaluation_json(
        tmp_path, raw, message):
    plan = build_execution_plan(
        _args(tmp_path), run_dir=tmp_path,
        split={
            "train_rows": 1, "holdout_rows": 1,
            "holdout_mode_counts": {"off_by_one": 1},
        },
        parent_bindings={
            "base_checkpoint_sha256": "9" * 64,
            "derived_holdout_sha256": "a" * 64,
            "derived_holdout_manifest_sha256": "b" * 64,
            "tokenizer_sha256": "c" * 64,
        })
    __import__("pathlib").Path(
        plan["unchanged_base"]["evaluation"]).write_text(
            raw, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        consolidate_report(plan)

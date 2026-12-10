#!/usr/bin/env python3
"""Evaluate held Axis-B chosen-over-rejected preference margins."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import AbstractSet, Any, Mapping, Sequence

import torch

from checkpoint_metadata import (
    CheckpointMetadataError,
    load_checkpoint_consumer_bundle,
    snapshot_regular_file,
    training_state_path,
)
from continuation_inputs import reject_path_aliases
from main import (
    TrainingRunConfig,
    create_train_from_scratch_trainer,
    sequence_logprobs,
)
from tokenizer import ReasoningTokenizer
import validity_breadth_matrix as validity_matrix
try:
    from .authority_json import strict_json_loads
except ImportError:  # Direct execution from the component directory.
    from authority_json import strict_json_loads


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _exact_keys(
    value: Mapping[str, Any], expected: AbstractSet[str], label: str,
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}")


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _sha256_text(value: Any, label: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _mode_counts(value: Any, label: str, *, total: int) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    expected_modes = set(validity_matrix.FAILURE_MODES)
    _exact_keys(value, expected_modes, label)
    counts = {
        mode: _nonnegative_int(value[mode], f"{label}.{mode}")
        for mode in validity_matrix.FAILURE_MODES
    }
    if any(count < 1 for count in counts.values()) or sum(counts.values()) != total:
        raise ValueError(f"{label} does not bind its row total")
    return counts


def _index_list(value: Any, label: str) -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    indices = [
        _nonnegative_int(item, f"{label}[{index}]")
        for index, item in enumerate(value)
    ]
    if indices != sorted(set(indices)):
        raise ValueError(f"{label} must contain sorted unique indices")
    return indices


def _repair_pool_audit(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    _exact_keys(value, {
        "feasible_mode_counts", "per_mode_row_deficits",
        "maximum_distinct_group_matches", "distinct_group_match_deficit",
        "matrix_ready",
    }, label)
    feasible = value.get("feasible_mode_counts")
    deficits = value.get("per_mode_row_deficits")
    if not isinstance(feasible, Mapping) or not isinstance(deficits, Mapping):
        raise ValueError(f"{label} mode accounting is malformed")
    expected_modes = set(validity_matrix.FAILURE_MODES)
    _exact_keys(feasible, expected_modes, f"{label}.feasible_mode_counts")
    _exact_keys(deficits, expected_modes, f"{label}.per_mode_row_deficits")
    has_mode_deficit = False
    for mode in validity_matrix.FAILURE_MODES:
        count = _nonnegative_int(
            feasible[mode], f"{label}.feasible_mode_counts.{mode}")
        deficit = _nonnegative_int(
            deficits[mode], f"{label}.per_mode_row_deficits.{mode}")
        if deficit != max(0, validity_matrix.REPAIRS_PER_MODE - count):
            raise ValueError(f"{label} per-mode deficit is stale")
        has_mode_deficit = has_mode_deficit or deficit > 0
    maximum = _nonnegative_int(
        value.get("maximum_distinct_group_matches"),
        f"{label}.maximum_distinct_group_matches")
    deficit = _nonnegative_int(
        value.get("distinct_group_match_deficit"),
        f"{label}.distinct_group_match_deficit")
    if maximum > validity_matrix.REPAIR_ROWS \
            or deficit != validity_matrix.REPAIR_ROWS - maximum:
        raise ValueError(f"{label} distinct-group accounting is stale")
    ready = value.get("matrix_ready")
    if not isinstance(ready, bool) \
            or ready != (deficit == 0 and not has_mode_deficit):
        raise ValueError(f"{label} readiness is stale")
    return value


def _validate_repair_ready_derivation(
    derivation: Mapping[str, Any],
    *,
    pairs: Sequence[Mapping[str, Any]],
    provenance: Sequence[Mapping[str, Any]],
    budget: Mapping[str, Any],
    tokenizer_sha256: str,
    token_budget: int,
) -> None:
    """Validate every held-side binding emitted by the v2 split selector."""
    _exact_keys(derivation, {
        "kind", "parent_manifest_sha256", "parent_output_sha256", "split",
    }, "Axis-B repair-ready derivation")
    _sha256_text(
        derivation.get("parent_manifest_sha256"),
        "Axis-B repair-ready parent manifest")
    _sha256_text(
        derivation.get("parent_output_sha256"),
        "Axis-B repair-ready parent output")
    if len(pairs) != validity_matrix.AXIS_B_ROWS:
        raise ValueError("Axis-B repair-ready holdout row count is stale")

    groups: set[tuple[int, int, int]] = set()
    modes: Counter[str] = Counter()
    case_to_group: dict[str, str] = {}
    case_to_mode: dict[str, str] = {}
    seen: set[tuple[int, int, int, str]] = set()
    for index, (pair, identity) in enumerate(zip(pairs, provenance), 1):
        label = f"Axis-B repair-ready row {index}"
        if not isinstance(pair, Mapping) or not isinstance(identity, Mapping):
            raise ValueError(f"{label} is malformed")
        _exact_keys(pair, {"prompt", "chosen", "rejected"}, label)
        _exact_keys(
            identity, {"topic", "idx", "tier", "mode"},
            f"{label}.provenance")
        if any(not isinstance(pair[field], str) or not pair[field]
               for field in ("prompt", "chosen", "rejected")) \
                or pair["chosen"] == pair["rejected"]:
            raise ValueError(f"{label} preference pair is malformed")
        topic = _nonnegative_int(identity.get("topic"), f"{label}.topic")
        sample_index = _nonnegative_int(identity.get("idx"), f"{label}.idx")
        tier = _nonnegative_int(identity.get("tier"), f"{label}.tier")
        mode = identity.get("mode")
        if tier > 3 or mode not in validity_matrix.FAILURE_MODES:
            raise ValueError(f"{label} provenance is outside the Axis-B contract")
        key = (topic, sample_index, tier, str(mode))
        if key in seen:
            raise ValueError("Axis-B repair-ready provenance contains duplicates")
        seen.add(key)
        group = key[:3]
        group_id = validity_matrix.source_group_id(*group)
        case_id = f"axis-b-t{topic}-i{sample_index}-c{tier}-{mode}"
        groups.add(group)
        modes[str(mode)] += 1
        case_to_group[case_id] = group_id
        case_to_mode[case_id] = str(mode)
    if len(groups) != validity_matrix.AXIS_B_GROUPS \
            or set(modes) != set(validity_matrix.FAILURE_MODES):
        raise ValueError("Axis-B repair-ready held geometry is stale")

    split = derivation.get("split")
    if not isinstance(split, Mapping):
        raise ValueError("Axis-B repair-ready split is malformed")
    _exact_keys(split, {
        "schema", "selection_contract", "seed", "requested_holdout_fraction",
        "target_holdout_rows", "target_holdout_groups", "train_indices",
        "holdout_indices", "train_rows", "holdout_rows", "train_groups",
        "holdout_groups", "train_mode_counts", "holdout_mode_counts",
        "repair_selection",
    }, "Axis-B repair-ready split")
    if split.get("schema") != validity_matrix.REPAIR_READY_SPLIT_SCHEMA \
            or split.get("selection_contract") != \
                validity_matrix.REPAIR_READY_SPLIT_CONTRACT \
            or split.get("seed") != 0 \
            or split.get("requested_holdout_fraction") != 0.2 \
            or split.get("target_holdout_rows") != validity_matrix.AXIS_B_ROWS \
            or split.get("target_holdout_groups") != validity_matrix.AXIS_B_GROUPS \
            or split.get("holdout_rows") != len(pairs) \
            or split.get("holdout_groups") != len(groups):
        raise ValueError("Axis-B repair-ready split contract is stale")
    train_rows = _nonnegative_int(
        split.get("train_rows"), "Axis-B repair-ready train_rows")
    train_groups = _nonnegative_int(
        split.get("train_groups"), "Axis-B repair-ready train_groups")
    if train_rows < 1 or train_groups < 1 or train_groups > train_rows:
        raise ValueError("Axis-B repair-ready split must retain training data")
    train_indices = _index_list(
        split.get("train_indices"), "Axis-B repair-ready train_indices")
    holdout_indices = _index_list(
        split.get("holdout_indices"), "Axis-B repair-ready holdout_indices")
    if len(train_indices) != train_rows or len(holdout_indices) != len(pairs) \
            or sorted((*train_indices, *holdout_indices)) != \
                list(range(train_rows + len(pairs))):
        raise ValueError("Axis-B repair-ready split index accounting is stale")
    _mode_counts(
        split.get("train_mode_counts"),
        "Axis-B repair-ready train_mode_counts", total=train_rows)
    held_counts = _mode_counts(
        split.get("holdout_mode_counts"),
        "Axis-B repair-ready holdout_mode_counts", total=len(pairs))
    if held_counts != dict(modes):
        raise ValueError("Axis-B repair-ready held mode counts are stale")

    if budget.get("headroom") != validity_matrix.REPAIR_REASONING_HEADROOM \
            or budget.get("seq_len") != 3072 \
            or token_budget != 3072 - validity_matrix.REPAIR_REASONING_HEADROOM:
        raise ValueError("Axis-B repair-ready token geometry is stale")
    selection = split.get("repair_selection")
    if not isinstance(selection, Mapping):
        raise ValueError("Axis-B repair-ready selection is malformed")
    _exact_keys(selection, {
        "contract", "preference_contract", "baseline_split_sha256",
        "baseline_pool_audit", "churn_initial_lower_bound",
        "infeasible_churn_levels", "churn_proved_minimum", "churn_optimal",
        "baseline_holdout_groups", "retained_baseline_groups", "added_groups",
        "removed_groups", "tokenizer_sha256", "seq_len", "reasoning_headroom",
        "selected_case_ids", "selected_group_ids", "selected_mode_counts",
        "parent_pool_audit",
    }, "Axis-B repair-ready selection")
    if selection.get("contract") != validity_matrix.REPAIR_READY_SPLIT_CONTRACT \
            or selection.get("preference_contract") != \
                validity_matrix.REPAIR_READY_PREFERENCE_CONTRACT \
            or selection.get("churn_optimal") is not True \
            or selection.get("tokenizer_sha256") != tokenizer_sha256 \
            or selection.get("tokenizer_sha256") != \
                budget.get("tokenizer_sha256") \
            or selection.get("seq_len") != budget.get("seq_len") \
            or selection.get("reasoning_headroom") != \
                validity_matrix.REPAIR_REASONING_HEADROOM:
        raise ValueError("Axis-B repair-ready selection contract is stale")
    _sha256_text(
        selection.get("baseline_split_sha256"),
        "Axis-B repair-ready baseline split")

    parent_pool = _repair_pool_audit(
        selection.get("parent_pool_audit"), "Axis-B repair-ready parent pool")
    baseline_pool = _repair_pool_audit(
        selection.get("baseline_pool_audit"), "Axis-B repair-ready baseline pool")
    if parent_pool.get("matrix_ready") is not True:
        raise ValueError("Axis-B repair-ready parent pool is not matrix-ready")

    case_ids = selection.get("selected_case_ids")
    group_ids = selection.get("selected_group_ids")
    if not isinstance(case_ids, list) or not isinstance(group_ids, list):
        raise ValueError("Axis-B repair-ready selected identities are malformed")
    if (any(not isinstance(case_id, str) for case_id in case_ids)
            or any(not isinstance(group_id, str) for group_id in group_ids)):
        raise ValueError("Axis-B repair-ready selected identities are malformed")
    if (len(case_ids) != validity_matrix.REPAIR_ROWS
            or len(group_ids) != validity_matrix.REPAIR_ROWS
            or len(set(case_ids)) != validity_matrix.REPAIR_ROWS
            or len(set(group_ids)) != validity_matrix.REPAIR_ROWS
            or any(case_id not in case_to_group for case_id in case_ids)
            or any(group_id != case_to_group[case_id]
                   for case_id, group_id in zip(case_ids, group_ids))):
        raise ValueError("Axis-B repair-ready selected identities are stale")
    expected_selection_counts = {
        mode: validity_matrix.REPAIRS_PER_MODE
        for mode in validity_matrix.FAILURE_MODES
    }
    if selection.get("selected_mode_counts") != expected_selection_counts \
            or Counter(case_to_mode[case_id] for case_id in case_ids) != \
                Counter(expected_selection_counts):
        raise ValueError("Axis-B repair-ready selected mode counts are stale")

    scalar_fields = (
        "churn_initial_lower_bound", "churn_proved_minimum",
        "baseline_holdout_groups", "retained_baseline_groups",
        "added_groups", "removed_groups",
    )
    scalars = {
        field: _nonnegative_int(
            selection.get(field), f"Axis-B repair-ready selection.{field}")
        for field in scalar_fields
    }
    infeasible = _index_list(
        selection.get("infeasible_churn_levels"),
        "Axis-B repair-ready infeasible churn levels")
    lower_bound = max(
        int(baseline_pool["distinct_group_match_deficit"]),
        validity_matrix.AXIS_B_GROUPS - scalars["baseline_holdout_groups"],
        0,
    )
    if scalars["churn_initial_lower_bound"] != lower_bound \
            or scalars["retained_baseline_groups"] + scalars["added_groups"] != \
                validity_matrix.AXIS_B_GROUPS \
            or scalars["retained_baseline_groups"] + scalars["removed_groups"] != \
                scalars["baseline_holdout_groups"] \
            or scalars["added_groups"] != scalars["churn_proved_minimum"] \
            or infeasible != list(range(
                lower_bound, scalars["churn_proved_minimum"])):
        raise ValueError("Axis-B repair-ready churn accounting is stale")


def _load_jsonl(data: bytes) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        row = strict_json_loads(line, label=f"held pair line {line_number}")
        if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str)
                for key in ("prompt", "chosen", "rejected")):
            raise ValueError(f"held pair line {line_number} is malformed")
        rows.append(row)
    if not rows:
        raise ValueError("held preference corpus is empty")
    return rows


def validate_holdout_manifest(
    manifest: Mapping[str, Any],
    *,
    pair_bytes: bytes,
    pairs: Sequence[Mapping[str, Any]],
    tokenizer_sha256: str,
    tokenizer,
    token_budget: int,
) -> list[Mapping[str, Any]]:
    if manifest.get("schema") != "axis-b-phase5-holdout-v1":
        raise ValueError("Axis-B held manifest schema is invalid")
    if manifest.get("output_sha256") != _sha256(pair_bytes):
        raise ValueError("Axis-B held manifest output digest is stale")
    if manifest.get("pair_count") != len(pairs):
        raise ValueError("Axis-B held manifest pair count is stale")
    provenance = manifest.get("accepted_provenance")
    if not isinstance(provenance, list) or len(provenance) != len(pairs):
        raise ValueError("Axis-B held provenance does not match pairs")
    for index, identity in enumerate(provenance, 1):
        if (not isinstance(identity, Mapping)
                or not isinstance(identity.get("mode"), str)
                or not identity["mode"]
                or any(isinstance(identity.get(key), bool)
                       or not isinstance(identity.get(key), int)
                       for key in ("topic", "idx", "tier"))):
            raise ValueError(f"Axis-B held provenance row {index} is malformed")
    budget = manifest.get("token_budget_binding")
    if not isinstance(budget, Mapping):
        raise ValueError("Axis-B held manifest lacks token-budget binding")
    if budget.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("Axis-B held manifest tokenizer digest is stale")
    if budget.get("max_tokens") != token_budget:
        raise ValueError("Axis-B held manifest token budget is stale")
    largest = 0
    for index, pair in enumerate(pairs, 1):
        prompt = pair["prompt"]
        chosen = pair["chosen"]
        rejected = pair["rejected"]
        assert isinstance(prompt, str) and isinstance(chosen, str)
        assert isinstance(rejected, str)
        pair_max = max(
            len(tokenizer.encode(prompt)) + len(tokenizer.encode(chosen)),
            len(tokenizer.encode(prompt)) + len(tokenizer.encode(rejected)),
        )
        if pair_max > token_budget:
            raise ValueError(f"Axis-B held pair {index} exceeds exact token budget")
        largest = max(largest, pair_max)
    if budget.get("max_accepted_tokens") != largest:
        raise ValueError("Axis-B held manifest maximum token count is stale")
    derivation = manifest.get("derivation")
    if not isinstance(derivation, Mapping):
        raise ValueError("Axis-B held manifest derivation is invalid")
    kind = derivation.get("kind")
    if kind == "axis_b_phase5_grouped_split_v2":
        _validate_repair_ready_derivation(
            derivation,
            pairs=pairs,
            provenance=provenance,
            budget=budget,
            tokenizer_sha256=tokenizer_sha256,
            token_budget=token_budget,
        )
    elif kind != "axis_b_phase5_grouped_split_v1":
        raise ValueError("Axis-B held manifest derivation is invalid")
    return provenance


def summarize_margins(details: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not details:
        raise ValueError("Axis-B evaluation produced no details")
    margins = [float(row["margin"]) for row in details]
    if not all(math.isfinite(value) for value in margins):
        raise ValueError("Axis-B evaluation produced a non-finite margin")
    wins = sum(value > 0.0 for value in margins)
    ties = sum(value == 0.0 for value in margins)
    return {
        "pairs": len(margins),
        "chosen_wins": wins,
        "ties": ties,
        "preference_accuracy": wins / len(margins),
        "mean_margin": sum(margins) / len(margins),
        "min_margin": min(margins),
        "max_margin": max(margins),
    }


def summarize_by_mode(details: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summarize held margins separately for every manifest-bound failure mode."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in details:
        provenance = row.get("provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError("Axis-B evaluation detail lacks provenance")
        mode = provenance.get("mode")
        if not isinstance(mode, str) or not mode:
            raise ValueError("Axis-B evaluation detail lacks a failure mode")
        grouped.setdefault(mode, []).append(row)
    if not grouped:
        raise ValueError("Axis-B evaluation produced no failure-mode groups")
    return {mode: summarize_margins(grouped[mode]) for mode in sorted(grouped)}


def evaluate_pairs(trainer, pairs, provenance, *, seq_len: int) -> dict[str, Any]:
    trainer.model.eval()
    details = []
    with torch.no_grad():
        for index, (pair, identity) in enumerate(zip(pairs, provenance), 1):
            trunc_before = int(getattr(trainer, "sft_truncation_count", 0) or 0)
            batch = trainer.make_preference_batch(
                pair["prompt"], pair["chosen"], pair["rejected"], seq_len=seq_len)
            if int(getattr(trainer, "sft_truncation_count", 0) or 0) != trunc_before:
                raise RuntimeError(f"Axis-B held pair {index} truncated during evaluation")
            batch = trainer._move_preference_batch(batch)
            chosen_logits = trainer.forward_logits(
                batch.chosen_input_ids, batch.chosen_attention_mask)[:, :-1, :]
            rejected_logits = trainer.forward_logits(
                batch.rejected_input_ids, batch.rejected_attention_mask)[:, :-1, :]
            chosen_labels = batch.chosen_labels[:, 1:]
            rejected_labels = batch.rejected_labels[:, 1:]
            chosen_mask = (None if batch.chosen_attention_mask is None
                           else batch.chosen_attention_mask[:, 1:])
            rejected_mask = (None if batch.rejected_attention_mask is None
                             else batch.rejected_attention_mask[:, 1:])
            chosen = float(sequence_logprobs(
                chosen_logits, chosen_labels, chosen_mask, average=True).item())
            rejected = float(sequence_logprobs(
                rejected_logits, rejected_labels, rejected_mask, average=True).item())
            details.append({
                "index": index - 1,
                "provenance": dict(identity),
                "chosen_average_logprob": chosen,
                "rejected_average_logprob": rejected,
                "margin": chosen - rejected,
            })
    return {
        "summary": summarize_margins(details),
        "by_mode": summarize_by_mode(details),
        "details": details,
    }


def _build_trainer(architecture, tokenizer, state):
    config = TrainingRunConfig(
        mode="scratch",
        d_model=architecture["d_model"],
        num_heads=architecture["num_heads"],
        n_layers=architecture["n_layers"],
        n_kv_heads=architecture["n_kv_heads"],
        seq_len=architecture["seq_len"],
        rope_theta=architecture["rope_theta"],
        d_ff=architecture["d_ff"],
        use_mla=architecture["use_mla"],
    )
    config.vocab_size = tokenizer.vocab_size
    config.use_moe = architecture["use_moe"]
    config.num_experts = architecture["num_experts"]
    config.moe_top_k = architecture["moe_top_k"]
    config.moe_aux_coef = architecture["moe_aux_coef"]
    trainer = create_train_from_scratch_trainer(
        config, tokenizer=tokenizer, with_reference=False)
    trainer.model.load_state_dict(state)
    return trainer, config


def _publish_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite Axis-B evaluation: {path}")
    serialized = json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
            delete=False) as handle:
        handle.write(serialized)
        temporary = Path(handle.name)
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise FileExistsError(
            f"refusing to overwrite Axis-B evaluation: {path}") from None
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError(
            "Axis-B evaluation requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    reject_path_aliases((
        ("checkpoint", args.checkpoint),
        ("checkpoint sidecar", training_state_path(args.checkpoint)),
        ("tokenizer", args.tokenizer),
        ("held pairs", args.pairs),
        ("held manifest", args.manifest),
        ("output", args.output),
    ))
    with ExitStack() as stack:
        bundle = stack.enter_context(load_checkpoint_consumer_bundle(
            args.checkpoint, args.tokenizer, {}))
        pair_snapshot = stack.enter_context(snapshot_regular_file(
            args.pairs, label="Axis-B held pairs"))
        manifest_snapshot = stack.enter_context(snapshot_regular_file(
            args.manifest, label="Axis-B held manifest"))
        with pair_snapshot.open_binary() as handle:
            pair_bytes = handle.read()
        pairs = _load_jsonl(pair_bytes)
        with manifest_snapshot.open_binary() as handle:
            manifest = strict_json_loads(
                handle.read(), label="Axis-B held manifest")
        if not isinstance(manifest, Mapping):
            raise SystemExit("ERROR: Axis-B held manifest is not an object")
        tokenizer = ReasoningTokenizer.from_bytes(
            bundle.snapshot.read_tokenizer_bytes(), source=f"snapshot of {args.tokenizer}")
        if bundle.snapshot.tokenizer_sha256 is None:
            raise CheckpointMetadataError(
                "Axis-B evaluation bundle lost its tokenizer digest")
        provenance = validate_holdout_manifest(
            manifest, pair_bytes=pair_bytes, pairs=pairs,
            tokenizer_sha256=bundle.snapshot.tokenizer_sha256,
            tokenizer=tokenizer,
            token_budget=int(bundle.architecture["seq_len"]) - 32)
        trainer, config = _build_trainer(bundle.architecture, tokenizer, bundle.state)
        result = evaluate_pairs(trainer, pairs, provenance, seq_len=config.seq_len)
        pair_snapshot.assert_unchanged()
        manifest_snapshot.assert_unchanged()
        report = {
            "schema": "axis-b-preference-evaluation-v2",
            "checkpoint": os.path.abspath(args.checkpoint),
            "checkpoint_sha256": bundle.snapshot.checkpoint_sha256,
            "checkpoint_sidecar_sha256": bundle.snapshot.sidecar_sha256,
            "tokenizer": os.path.abspath(args.tokenizer),
            "tokenizer_sha256": bundle.snapshot.tokenizer_sha256,
            "pairs": os.path.abspath(args.pairs),
            "pairs_sha256": pair_snapshot.sha256,
            "manifest": os.path.abspath(args.manifest),
            "manifest_sha256": manifest_snapshot.sha256,
            "architecture": dict(bundle.architecture),
            "runtime": {
                "deterministic_algorithms": \
                    torch.are_deterministic_algorithms_enabled(),
                "cublas_workspace_config": os.environ.get(
                    "CUBLAS_WORKSPACE_CONFIG"),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            },
            **result,
        }
        _publish_exclusive(Path(args.output), report)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CheckpointMetadataError, FileExistsError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

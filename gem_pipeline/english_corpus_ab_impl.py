#!/usr/bin/env python3
"""Run a provenance-bound, size-matched English corpus A/B.

The baseline arm repeats the verified seed deterministically to the treatment
row count.  The treatment arm sees the augmented corpus once.  Both arms start
from the exact same bound checkpoint, tokenizer, RNG seed, batch size, and
optimizer semantics, then receive teacher-forced evaluation on one verified
holdout disjoint by fingerprint and semantic-instantiation key.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import io
import json
import math
import os
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_SCRIPTS = _REPO / "scripts"
for _path in (str(_HERE), str(_SCRIPTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from checkpoint_metadata import (  # noqa: E402
    CheckpointMetadataError,
    load_checkpoint_consumer_bundle,
    snapshot_regular_file,
    training_state_path,
)
from continuation_inputs import (  # noqa: E402
    convert_snapshot_to_jsonl,
    reject_path_aliases,
)
from generate_english_candidates import (  # noqa: E402
    candidate_fingerprint,
    novelty_key,
)
from main import (  # noqa: E402
    IGNORE_INDEX,
    TrainingRunConfig,
    assert_no_sft_truncation,
    create_train_from_scratch_trainer,
)
from reasoning_envelope import reasoning_format_from_run_config  # noqa: E402
from src_root_loader import activate_src_root  # noqa: E402
from tokenizer import ReasoningTokenizer  # noqa: E402
from train_tokenizer import (  # noqa: E402
    validate_training_jsonl_reasoning_format,
)


_BOUND_CODE_SCOPES = (
    "gem_pipeline",
    "scripts",
    "english_meaning_pipeline",
)


def _load_english_converter():
    activate_src_root("english_meaning_pipeline")
    module = importlib.import_module("src.generation.converter")
    converter = getattr(module, "convert_english_to_jsonl", None)
    if not callable(converter):
        raise ImportError("English converter entry point is unavailable")
    return converter


def _sample_payload(item: Mapping[str, Any]) -> Mapping[str, Any]:
    sample = item.get("sample", item)
    if not isinstance(sample, Mapping):
        raise ValueError("verified dataset row has no object sample payload")
    return sample


def _dataset_rows(snapshot) -> list[Mapping[str, Any]]:
    with snapshot.open_text() as handle:
        value = json.load(handle)
    if isinstance(value, list):
        rows = value
    elif isinstance(value, dict):
        rows = value.get("samples", value.get("data"))
    else:
        rows = None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{snapshot.label} must contain a nonempty sample list")
    if not all(isinstance(row, Mapping) for row in rows):
        raise ValueError(f"{snapshot.label} contains a non-object row")
    return rows


def _membership(rows: Sequence[Mapping[str, Any]], *, require_semantic: bool):
    fingerprints: set[str] = set()
    semantic_keys: set[str] = set()
    unclassified = 0
    for row in rows:
        sample = dict(_sample_payload(row))
        fingerprint = candidate_fingerprint(sample)
        if fingerprint in fingerprints:
            raise ValueError("verified dataset contains a duplicate fingerprint")
        fingerprints.add(fingerprint)
        try:
            semantic = novelty_key(sample, dedup_mode="semantic")
        except (KeyError, TypeError, ValueError):
            unclassified += 1
            continue
        if semantic in semantic_keys:
            raise ValueError("verified dataset contains a duplicate semantic key")
        semantic_keys.add(semantic)
    if require_semantic and unclassified:
        raise ValueError(
            f"formal holdout has {unclassified} row(s) without a semantic key"
        )
    return fingerprints, semantic_keys, unclassified


def validate_corpus_relationships(
    baseline_rows: Sequence[Mapping[str, Any]],
    treatment_rows: Sequence[Mapping[str, Any]],
    holdout_rows: Sequence[Mapping[str, Any]],
    *,
    require_training_semantic: bool = True,
) -> dict[str, Any]:
    """Require a strict augmented arm and a fully disjoint formal holdout."""
    base_fp, base_sem, base_unclassified = _membership(
        baseline_rows, require_semantic=require_training_semantic
    )
    treat_fp, treat_sem, treat_unclassified = _membership(
        treatment_rows, require_semantic=require_training_semantic
    )
    hold_fp, hold_sem, hold_unclassified = _membership(
        holdout_rows, require_semantic=True
    )
    if not base_fp < treat_fp:
        raise ValueError(
            "treatment corpus must be a strict fingerprint superset of baseline"
        )
    if base_fp & hold_fp or treat_fp & hold_fp:
        raise ValueError("holdout fingerprint overlaps a training corpus")
    if base_sem & hold_sem or treat_sem & hold_sem:
        raise ValueError("holdout semantic key overlaps a training corpus")
    return {
        "baseline_rows": len(baseline_rows),
        "treatment_rows": len(treatment_rows),
        "holdout_rows": len(holdout_rows),
        "added_treatment_rows": len(treat_fp - base_fp),
        "baseline_semantic_keys": len(base_sem),
        "treatment_semantic_keys": len(treat_sem),
        "holdout_semantic_keys": len(hold_sem),
        "baseline_unclassified_rows": base_unclassified,
        "treatment_unclassified_rows": treat_unclassified,
        "holdout_unclassified_rows": hold_unclassified,
        "full_semantic_disjointness_proven": (
            base_unclassified == 0
            and treat_unclassified == 0
            and hold_unclassified == 0
        ),
    }


def _jsonl_rows(snapshot) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with snapshot.open_text() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{snapshot.label}:{line_number}: malformed JSONL"
                ) from exc
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("instruction"), str)
                or not isinstance(row.get("response"), str)
            ):
                raise ValueError(
                    f"{snapshot.label}:{line_number}: invalid training row"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"{snapshot.label} converted to zero training rows")
    return rows


def accepted_source_rows(
    rows: Sequence[Mapping[str, Any]],
    telemetry: Mapping[str, Any],
    *,
    converted_rows: int,
    label: str,
) -> list[Mapping[str, Any]]:
    """Authenticate the converter's exact admitted subset and drop ledger."""
    if telemetry.get("schema") != "english-conversion-telemetry-v1":
        raise ValueError(f"{label} converter returned unknown telemetry")
    if telemetry.get("source_rows") != len(rows):
        raise ValueError(f"{label} converter source-row count mismatch")
    if telemetry.get("written_rows") != converted_rows:
        raise ValueError(f"{label} converter output-row count mismatch")
    if telemetry.get("admitted_without_verification") != 0:
        raise ValueError(f"{label} admitted rows without verification")
    if telemetry.get("admitted_with_invalid_oracle_sidecar") != 0:
        raise ValueError(f"{label} admitted rows with invalid oracle sidecars")

    accepted = telemetry.get("accepted_indices")
    rejected = telemetry.get("rejected_indices")
    dropped = telemetry.get("dropped")
    if (
        not isinstance(accepted, list)
        or not isinstance(rejected, Mapping)
        or not isinstance(dropped, Mapping)
    ):
        raise ValueError(f"{label} converter omitted row decisions")
    if set(rejected) != set(dropped):
        raise ValueError(f"{label} converter drop-reason schema mismatch")
    if (
        any(type(index) is not int for index in accepted)
        or accepted != sorted(set(accepted))
        or any(index < 0 or index >= len(rows) for index in accepted)
    ):
        raise ValueError(f"{label} converter returned invalid accepted indices")

    rejected_flat: list[int] = []
    for reason, count in dropped.items():
        indices = rejected.get(reason)
        if (
            type(count) is not int
            or count < 0
            or not isinstance(indices, list)
            or len(indices) != count
            or any(type(index) is not int for index in indices)
        ):
            raise ValueError(
                f"{label} converter returned invalid {reason!r} decisions"
            )
        rejected_flat.extend(indices)
    if len(rejected_flat) != len(set(rejected_flat)):
        raise ValueError(f"{label} converter assigned multiple drop reasons")
    if set(accepted) & set(rejected_flat):
        raise ValueError(f"{label} converter accepted and rejected one row")
    if set(accepted) | set(rejected_flat) != set(range(len(rows))):
        raise ValueError(f"{label} converter decisions are not exhaustive")
    if len(accepted) != converted_rows:
        raise ValueError(f"{label} accepted-index count mismatch")
    return [rows[index] for index in accepted]


def classifiable_training_subset(
    source_rows: Sequence[Mapping[str, Any]],
    training_rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
) -> tuple[
    list[Mapping[str, Any]],
    list[Mapping[str, Any]],
    list[int],
]:
    """Select rows with current semantic keys, retaining exact pair order."""
    if len(source_rows) != len(training_rows):
        raise ValueError(f"{label} source/training cardinality mismatch")
    kept_source = []
    kept_training = []
    excluded = []
    for index, (source, training) in enumerate(
        zip(source_rows, training_rows)
    ):
        try:
            novelty_key(
                dict(_sample_payload(source)), dedup_mode="semantic"
            )
        except (KeyError, TypeError, ValueError):
            excluded.append(index)
            continue
        kept_source.append(source)
        kept_training.append(training)
    if not kept_source:
        raise ValueError(f"{label} has zero semantically classifiable rows")
    return kept_source, kept_training, excluded


def supervised_token_count(
    row: Mapping[str, Any], tokenizer, *, seq_len: int
) -> int:
    """Return the exact shifted response-token count used by SFT."""
    instruction = row.get("instruction")
    response = row.get("response")
    if not isinstance(instruction, str) or not isinstance(response, str):
        raise ValueError("training row lacks text instruction/response")
    full_ids = tokenizer.encode(f"{instruction}\n{response}")
    if len(full_ids) > seq_len - 1:
        raise ValueError(
            f"training row requires {len(full_ids) + 1} tokens but seq_len={seq_len}"
        )
    prompt_tokens = len(tokenizer.encode(f"{instruction}\n"))
    count = len(full_ids) + 1 - min(prompt_tokens, seq_len)
    if count < 1:
        raise ValueError("training row has zero supervised response tokens")
    return count


def length_matched_baseline(
    baseline_rows: Sequence[Mapping[str, Any]],
    treatment_rows: Sequence[Mapping[str, Any]],
    baseline_source_rows: Sequence[Mapping[str, Any]],
    treatment_source_rows: Sequence[Mapping[str, Any]],
    tokenizer,
    *,
    seq_len: int,
    seed: int,
    max_token_mismatch_ratio: float,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Pair every treatment row to the nearest baseline supervision length."""
    if not baseline_rows:
        raise ValueError("baseline rows must be nonempty")
    if len(baseline_rows) != len(baseline_source_rows):
        raise ValueError("baseline source/training row cardinality mismatch")
    if len(treatment_rows) != len(treatment_source_rows):
        raise ValueError("treatment source/training row cardinality mismatch")
    if len(treatment_rows) < len(baseline_rows):
        raise ValueError("treatment cannot be smaller than baseline")
    if not 0.0 <= max_token_mismatch_ratio <= 1.0:
        raise ValueError("max token mismatch ratio must be in [0, 1]")

    baseline_tokens = [
        supervised_token_count(row, tokenizer, seq_len=seq_len)
        for row in baseline_rows
    ]
    treatment_tokens = [
        supervised_token_count(row, tokenizer, seq_len=seq_len)
        for row in treatment_rows
    ]
    baseline_by_fingerprint = {
        candidate_fingerprint(dict(_sample_payload(source))): index
        for index, source in enumerate(baseline_source_rows)
    }
    if len(baseline_by_fingerprint) != len(baseline_rows):
        raise ValueError("baseline source fingerprints are not unique")
    usage = [0] * len(baseline_rows)

    def tie_break(index: int) -> str:
        return hashlib.sha256(f"{seed}:{index}".encode("ascii")).hexdigest()

    selected_indices = []
    pair_deltas = []
    shared_pairs = 0
    for source, token_count in zip(treatment_source_rows, treatment_tokens):
        fingerprint = candidate_fingerprint(dict(_sample_payload(source)))
        selected = baseline_by_fingerprint.get(fingerprint)
        if selected is not None:
            shared_pairs += 1
        else:
            selected = min(
                range(len(baseline_rows)),
                key=lambda index: (
                    abs(baseline_tokens[index] - token_count),
                    usage[index],
                    tie_break(index),
                ),
            )
        selected_indices.append(selected)
        usage[selected] += 1
        pair_deltas.append(abs(baseline_tokens[selected] - token_count))

    if shared_pairs != len(baseline_rows) or any(count == 0 for count in usage):
        raise ValueError(
            "treatment does not preserve every baseline row for paired matching"
        )
    selected_rows = [baseline_rows[index] for index in selected_indices]
    selected_tokens = [baseline_tokens[index] for index in selected_indices]
    baseline_total = sum(selected_tokens)
    treatment_total = sum(treatment_tokens)
    mismatch = abs(baseline_total - treatment_total)
    mismatch_ratio = mismatch / treatment_total
    if mismatch_ratio > max_token_mismatch_ratio:
        raise ValueError(
            "supervised-token match exceeds tolerance: "
            f"{baseline_total} vs {treatment_total} "
            f"({mismatch_ratio:.6f} > {max_token_mismatch_ratio:.6f})"
        )
    sorted_deltas = sorted(pair_deltas)
    p95_index = max(0, math.ceil(0.95 * len(sorted_deltas)) - 1)
    return selected_rows, {
        "policy": "shared-row-exact-else-nearest-supervised-token",
        "shared_exact_pairs": shared_pairs,
        "baseline_unique_rows_used": sum(count > 0 for count in usage),
        "baseline_supervised_tokens": baseline_total,
        "treatment_supervised_tokens": treatment_total,
        "absolute_token_delta": mismatch,
        "token_mismatch_ratio": mismatch_ratio,
        "max_token_mismatch_ratio": max_token_mismatch_ratio,
        "max_pair_token_delta": max(pair_deltas, default=0),
        "p95_pair_token_delta": sorted_deltas[p95_index],
    }


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(
        (
            json.dumps(dict(row), ensure_ascii=True, sort_keys=True)
            + "\n"
        ).encode("utf-8")
        for row in rows
    )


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
        config, tokenizer=tokenizer, with_reference=False
    )
    trainer.model.load_state_dict(state)
    return trainer, config


def evaluate_teacher_forced(
    trainer,
    rows: Sequence[Mapping[str, Any]],
    *,
    seq_len: int,
    batch_size: int,
) -> dict[str, Any]:
    """Measure response-span token accuracy and NLL without updating weights."""
    total_tokens = 0
    correct_tokens = 0
    nll_sum = 0.0
    trainer.model.eval()
    with torch.no_grad():
        for offset in range(0, len(rows), batch_size):
            chunk = rows[offset : offset + batch_size]
            texts = [
                f"{row['instruction']}\n{row['response']}" for row in chunk
            ]
            prompts = [str(row["instruction"]) for row in chunk]
            batch = trainer.make_sft_batch(
                texts, seq_len=seq_len, prompts=prompts
            )
            batch = trainer._move_sft_batch(batch)
            logits = trainer.forward_logits(batch.input_ids, None)[:, :-1, :]
            labels = batch.labels[:, 1:]
            valid = labels.ne(IGNORE_INDEX)
            count = int(valid.sum().item())
            if count == 0:
                continue
            nll_sum += float(
                F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                    reduction="sum",
                ).item()
            )
            correct_tokens += int(
                ((logits.argmax(dim=-1) == labels) & valid).sum().item()
            )
            total_tokens += count
    assert_no_sft_truncation(
        trainer,
        allow_truncation=False,
        context="English corpus A/B holdout",
    )
    if total_tokens == 0:
        raise ValueError("holdout has zero auditable response tokens")
    mean_nll = nll_sum / total_tokens
    return {
        "rows": len(rows),
        "response_tokens": total_tokens,
        "correct_tokens": correct_tokens,
        "token_accuracy": correct_tokens / total_tokens,
        "mean_nll": mean_nll,
        "perplexity": math.exp(min(mean_nll, 700.0)),
    }


def _metric_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item()) if value.numel() == 1 else None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _train_arm(
    name: str,
    training_bytes: bytes,
    holdout_rows: Sequence[Mapping[str, Any]],
    *,
    architecture,
    tokenizer,
    state,
    batch_size: int,
    seed: int,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    trainer, config = _build_trainer(architecture, tokenizer, state)
    started = time.monotonic()
    history = trainer.run_synthetic_sft(
        io.StringIO(training_bytes.decode("utf-8")),
        seq_len=config.seq_len,
        alpha_diff=0.0,
        batch_size=batch_size,
        allow_truncation=False,
        shuffle_seed=seed,
    )
    if not history:
        raise RuntimeError(f"{name} arm produced zero training updates")
    evaluation = evaluate_teacher_forced(
        trainer,
        holdout_rows,
        seq_len=config.seq_len,
        batch_size=batch_size,
    )
    result = {
        "training_updates": len(history),
        "final_training_metrics": {
            key: _metric_value(value) for key, value in history[-1].items()
        },
        "evaluation": evaluation,
        "elapsed_seconds": time.monotonic() - started,
        "device": str(trainer.device),
    }
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _state_digest(state: Mapping[str, Any]) -> str:
    """Hash an in-memory state dict without serialization metadata noise."""
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        if not isinstance(value, torch.Tensor):
            raise CheckpointMetadataError(
                f"base state entry {key!r} is not a tensor"
            )
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def require_grpo_base(snapshot, expected_sha256: str) -> None:
    """Require the explicitly pinned teacher-backed GRPO stage."""
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in expected_sha256)
    ):
        raise ValueError("--expected-base-sha256 must be 64 hexadecimal characters")
    if snapshot.checkpoint_sha256 != expected_sha256.lower():
        raise CheckpointMetadataError(
            "base checkpoint digest differs from --expected-base-sha256"
        )
    run_config = snapshot.run_config
    if not isinstance(run_config, Mapping) or run_config.get("stage") != "grpo":
        raise CheckpointMetadataError(
            "English corpus A/B requires a checkpoint sidecar with stage='grpo'"
        )


def run(
    args: argparse.Namespace,
    *,
    code_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if not 0.0 <= args.max_token_mismatch_ratio <= 1.0:
        raise ValueError("--max-token-mismatch-ratio must be in [0, 1]")
    report_path = Path(args.report)
    reject_path_aliases((
        ("base checkpoint", args.base_weights),
        ("base checkpoint sidecar", training_state_path(args.base_weights)),
        ("tokenizer", args.tokenizer),
        ("baseline corpus", args.baseline),
        ("treatment additions", args.treatment_additions),
        ("holdout corpus", args.holdout),
        ("A/B report", report_path),
    ))
    converter = _load_english_converter()
    with ExitStack() as stack:
        bundle = stack.enter_context(
            load_checkpoint_consumer_bundle(
                args.base_weights, args.tokenizer, {}
            )
        )
        require_grpo_base(bundle.snapshot, args.expected_base_sha256)
        if bundle.snapshot.tokenizer_sha256 is None:
            raise CheckpointMetadataError("base bundle lost tokenizer digest")
        tokenizer = ReasoningTokenizer.from_bytes(
            bundle.snapshot.read_tokenizer_bytes(),
            source=f"snapshot of {args.tokenizer}",
        )
        architecture = dict(bundle.architecture)
        reasoning_format = reasoning_format_from_run_config(
            bundle.snapshot.run_config
        )
        baseline_source = stack.enter_context(
            snapshot_regular_file(args.baseline, label="baseline corpus")
        )
        additions_source = stack.enter_context(
            snapshot_regular_file(
                args.treatment_additions, label="treatment additions"
            )
        )
        holdout_source = stack.enter_context(
            snapshot_regular_file(args.holdout, label="holdout corpus")
        )
        baseline_rows = _dataset_rows(baseline_source)
        additions_rows = _dataset_rows(additions_source)
        holdout_source_rows = _dataset_rows(holdout_source)
        with tempfile.TemporaryDirectory(
            prefix="cmodels-english-ab-"
        ) as temp, ExitStack() as converted_stack:
            converted = {}
            conversion_telemetry: dict[str, Mapping[str, Any]] = {}
            for label, source in (
                ("baseline", baseline_source),
                ("additions", additions_source),
                ("holdout", holdout_source),
            ):
                def audited_converter(
                    input_path,
                    output_path,
                    *,
                    require_verification,
                    _label=label,
                ):
                    result = converter(
                        input_path,
                        output_path,
                        require_verification=require_verification,
                        report_row_decisions=True,
                    )
                    if not isinstance(result, Mapping):
                        raise ValueError(
                            f"{_label} converter returned no telemetry"
                        )
                    conversion_telemetry[_label] = result

                converted[label] = converted_stack.enter_context(
                    convert_snapshot_to_jsonl(
                        source,
                        os.path.join(temp, f"{label}.jsonl"),
                        audited_converter,
                        output_label=f"converted {label} corpus",
                        converter_kwargs={"require_verification": True},
                    )
                )
                with converted[label].open_text() as handle:
                    validate_training_jsonl_reasoning_format(
                        handle,
                        reasoning_format,
                        source_label=f"converted {label} corpus",
                    )
            baseline_jsonl = _jsonl_rows(converted["baseline"])
            additions_jsonl = _jsonl_rows(converted["additions"])
            holdout_jsonl = _jsonl_rows(converted["holdout"])
            accepted_baseline_rows = accepted_source_rows(
                baseline_rows,
                conversion_telemetry["baseline"],
                converted_rows=len(baseline_jsonl),
                label="baseline",
            )
            accepted_additions_rows = accepted_source_rows(
                additions_rows,
                conversion_telemetry["additions"],
                converted_rows=len(additions_jsonl),
                label="treatment additions",
            )
            accepted_holdout_rows = accepted_source_rows(
                holdout_source_rows,
                conversion_telemetry["holdout"],
                converted_rows=len(holdout_jsonl),
                label="holdout",
            )
            (
                classifiable_additions_rows,
                classifiable_additions_jsonl,
                excluded_addition_ordinals,
            ) = classifiable_training_subset(
                accepted_additions_rows,
                additions_jsonl,
                label="treatment additions",
            )
            treatment_rows = [
                *accepted_baseline_rows,
                *classifiable_additions_rows,
            ]
            treatment_jsonl = [
                *baseline_jsonl,
                *classifiable_additions_jsonl,
            ]
            membership = validate_corpus_relationships(
                accepted_baseline_rows,
                treatment_rows,
                accepted_holdout_rows,
                require_training_semantic=True,
            )
            if len(accepted_holdout_rows) != len(holdout_source_rows):
                raise ValueError("holdout converter dropped verified rows")
            accepted_addition_indices = conversion_telemetry[
                "additions"
            ]["accepted_indices"]
            excluded_addition_source_indices = [
                accepted_addition_indices[index]
                for index in excluded_addition_ordinals
            ]
            baseline_matched, token_matching = length_matched_baseline(
                baseline_jsonl,
                treatment_jsonl,
                accepted_baseline_rows,
                treatment_rows,
                tokenizer,
                seq_len=architecture["seq_len"],
                seed=args.seed,
                max_token_mismatch_ratio=args.max_token_mismatch_ratio,
            )
            baseline_bytes = _jsonl_bytes(baseline_matched)
            treatment_bytes = _jsonl_bytes(treatment_jsonl)
            holdout_bytes = _jsonl_bytes(holdout_jsonl)
            state_digest = _state_digest(bundle.state)
            arm_inputs = {
                "baseline": baseline_bytes,
                "treatment": treatment_bytes,
            }
            arm_order = (
                ("baseline", "treatment")
                if args.arm_order == "baseline-first"
                else ("treatment", "baseline")
            )
            arm_results = {}
            for name in arm_order:
                arm_results[name] = _train_arm(
                    name,
                    arm_inputs[name],
                    holdout_jsonl,
                    architecture=architecture,
                    tokenizer=tokenizer,
                    state=bundle.state,
                    batch_size=args.batch_size,
                    seed=args.seed,
                )
                if _state_digest(bundle.state) != state_digest:
                    raise RuntimeError(
                        f"{name} arm mutated the shared base state"
                    )
            baseline_result = arm_results["baseline"]
            treatment_result = arm_results["treatment"]
            if baseline_result["training_updates"] != treatment_result[
                "training_updates"
            ]:
                raise RuntimeError("paired arms executed different update counts")
            if baseline_result["device"] != treatment_result["device"]:
                raise RuntimeError("paired arms executed on different devices")
            for snapshot in (
                baseline_source,
                additions_source,
                holdout_source,
                *converted.values(),
            ):
                snapshot.assert_unchanged()
            base_eval = baseline_result["evaluation"]
            treat_eval = treatment_result["evaluation"]
            report = {
                "schema": "english-corpus-ab-v1",
                "status": "measured_no_automatic_promotion",
                "code_provenance": dict(code_provenance),
                "inputs": {
                    "base_checkpoint": os.path.abspath(args.base_weights),
                    "base_checkpoint_sha256": bundle.snapshot.checkpoint_sha256,
                    "base_state_sha256": state_digest,
                    "base_sidecar": bundle.snapshot.sidecar_path,
                    "base_sidecar_sha256": bundle.snapshot.sidecar_sha256,
                    "tokenizer": os.path.abspath(args.tokenizer),
                    "tokenizer_sha256": bundle.snapshot.tokenizer_sha256,
                    "baseline": os.path.abspath(args.baseline),
                    "baseline_sha256": baseline_source.sha256,
                    "treatment_additions": os.path.abspath(
                        args.treatment_additions
                    ),
                    "treatment_additions_sha256": additions_source.sha256,
                    "holdout": os.path.abspath(args.holdout),
                    "holdout_sha256": holdout_source.sha256,
                    "converted_baseline_sha256": converted["baseline"].sha256,
                    "converted_additions_sha256": converted["additions"].sha256,
                    "converted_holdout_sha256": converted["holdout"].sha256,
                    "size_matched_baseline_sha256": hashlib.sha256(
                        baseline_bytes
                    ).hexdigest(),
                    "effective_treatment_sha256": hashlib.sha256(
                        treatment_bytes
                    ).hexdigest(),
                    "effective_holdout_sha256": hashlib.sha256(
                        holdout_bytes
                    ).hexdigest(),
                },
                "membership": membership,
                "conversion": conversion_telemetry,
                "treatment_addition_selection": {
                    "accepted_by_converter": len(accepted_additions_rows),
                    "selected_classifiable": len(classifiable_additions_rows),
                    "excluded_unclassifiable": len(excluded_addition_ordinals),
                    "excluded_accepted_ordinals": excluded_addition_ordinals,
                    "excluded_source_indices": excluded_addition_source_indices,
                },
                "token_matching": token_matching,
                "training_contract": {
                    "seed": args.seed,
                    "batch_size": args.batch_size,
                    "epochs": 1,
                    "alpha_diff": 0.0,
                    "allow_truncation": False,
                    "shuffle_seed": args.seed,
                    "effective_rows_per_arm": len(treatment_jsonl),
                    "baseline_policy": token_matching["policy"],
                    "arm_order": list(arm_order),
                    "architecture": architecture,
                    "reasoning_format": reasoning_format,
                },
                "baseline": baseline_result,
                "treatment": treatment_result,
                "delta": {
                    "token_accuracy": (
                        treat_eval["token_accuracy"]
                        - base_eval["token_accuracy"]
                    ),
                    "mean_nll": treat_eval["mean_nll"] - base_eval["mean_nll"],
                },
            }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Size-matched English seed-versus-augmentation A/B"
    )
    parser.add_argument("--base-weights", required=True)
    parser.add_argument(
        "--expected-base-sha256",
        required=True,
        help="Exact SHA-256 of the approved stage='grpo' base checkpoint.",
    )
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument(
        "--treatment-additions",
        required=True,
        help="Verified source whose current semantic rows augment the baseline.",
    )
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-token-mismatch-ratio",
        type=float,
        default=0.01,
        help="Maximum relative active-response-token difference between arms.",
    )
    parser.add_argument(
        "--arm-order",
        choices=("baseline-first", "treatment-first"),
        default="baseline-first",
        help="Explicit order for counterbalanced paired runs.",
    )
    return parser


def prepare_report(
    argv: Sequence[str] | None = None,
    *,
    code_provenance: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Build a report for the bootstrap; this module never publishes it."""
    args = build_parser().parse_args(argv)
    try:
        report = run(args, code_provenance=code_provenance)
    except (CheckpointMetadataError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    return Path(args.report), report


if __name__ == "__main__":
    raise SystemExit(
        "ERROR: invoke gem_pipeline/run_english_corpus_ab.py; "
        "direct implementation execution is forbidden"
    )

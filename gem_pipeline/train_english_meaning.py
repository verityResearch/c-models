import argparse
import hashlib
import json
import os
import sys
import importlib
from typing import Any, Mapping

import torch
# Add gem_pipeline to path
sys.path.insert(0, os.path.abspath("gem_pipeline"))

from main import create_train_from_scratch_trainer, TrainingRunConfig, print_metrics
from src_root_loader import activate_src_root
from tokenizer import ReasoningTokenizer
from reasoning_envelope import reasoning_format_from_run_config
from train_tokenizer import validate_training_jsonl_reasoning_format
from train_scaled import (
    _assert_finite_checkpoint,
    _assert_final_published_checkpoint_pair_matches,
    _atomic_torch_save_pair_with_sha256,
    _checkpoint_pair_finalization_rollback,
)
from checkpoint_metadata import (
    CheckpointMetadataError,
    CheckpointParentLineage,
    METADATA_ONLY_SIDECAR_SCHEMA,
    architecture_run_config,
    load_checkpoint_consumer_bundle,
    require_canonical_checkpoint_pair_namespace,
    save_metadata_sidecar,
    training_state_path,
)
from continuation_inputs import (
    reject_path_aliases, snapshot_converted_jsonl, snapshot_replayed_jsonl,
)
from normalized_metric import normalize_metric_value as _normalize_metric_value_shared
from stage_observation_validation import (
    normalize_continuation_update_loss,
    validate_continuation_update_capacity,
    validate_continuation_execution_seed_binding,
    validate_continuation_update_losses,
    validate_finalized_continuation_stage_observation,
)

DEFAULT_BASE_WEIGHTS = "gem_pipeline/checkpoints/think_v1/grpo_weights.pt"
DEFAULT_OUTPUT_WEIGHTS = "gem_pipeline/checkpoints/think_v1/combined_english_c_weights.pt"

# Pin the continuation SFT semantics in both the call and its checkpoint
# provenance.  Relying on run_synthetic_sft's defaults would let a future
# default change silently reinterpret an otherwise identical continuation.
ENGLISH_SFT_BATCH_SIZE = 4
ENGLISH_SFT_EPOCHS = 1
ENGLISH_SFT_ALPHA_DIFF = 0.0
ENGLISH_SFT_ALLOW_TRUNCATION = False
ENGLISH_SFT_SHUFFLE_SEED = 0
ENGLISH_SFT_LEARNING_RATE = 2e-4
ENGLISH_SFT_GROUP_ALPHA = 0.5
ENGLISH_SFT_NUM_GROUPS = 4
ENGLISH_SFT_DOXASTELE_ALPHA = 0.3
ENGLISH_SFT_SYNC_METRICS = False
ENGLISH_SFT_GRADIENT_CLIP_NORM = 1.0
ENGLISH_DEFAULT_TORCH_SEED = 0
ENGLISH_STAGE_OBSERVATION_SCHEMA = "english-continuation-observation-v1"
MAX_ENGLISH_METRIC_TENSOR_ELEMENTS = 4096
MAX_TORCH_SEED = 2**64 - 1


def _canonical_json_sha256(value: object) -> str:
    """Hash one finite canonical-JSON value without scratch files."""
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "English SFT observation must be finite canonical JSON") from exc
    return hashlib.sha256(payload).hexdigest()


def _require_sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _require_torch_seed(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (0 <= value <= MAX_TORCH_SEED)
    ):
        raise ValueError(
            "English continuation Torch seed must be an integer in "
            f"[0, {MAX_TORCH_SEED}], got {value!r}")
    return value


def _normalize_metric_value(value: object, label: str) -> object:
    """Bound and normalize one producer metric without retaining arrays."""
    return _normalize_metric_value_shared(
        value,
        label,
        max_tensor_elements=MAX_ENGLISH_METRIC_TENSOR_ELEMENTS,
    )


def _normalize_english_sft_updates(
    history: object,
) -> list[dict[str, Any]]:
    """Normalize every successful SFT update before checkpoint publication."""
    if not isinstance(history, list) or not history:
        raise ValueError(
            "English SFT observation requires a nonempty update history")
    updates: list[dict[str, Any]] = []
    for index, raw in enumerate(history):
        if not isinstance(raw, Mapping):
            raise ValueError(f"English SFT update {index} must be a mapping")
        for key in raw:
            if not isinstance(key, str) or not key:
                raise ValueError(
                    f"English SFT update {index} metric keys must be nonempty text")
        if "loss" not in raw:
            raise ValueError(f"English SFT update {index} must record loss")
        metrics = {
            key: _normalize_metric_value(
                raw[key], f"English SFT update {index} metric {key}")
            for key in sorted(raw)
            if key != "loss"
        }
        update = {
            "index": index,
            "loss": normalize_continuation_update_loss(
                raw["loss"], f"English SFT update {index} loss"),
            "metrics": metrics,
            "metrics_sha256": _canonical_json_sha256(metrics),
        }
        updates.append(update)
    return updates


def _prepare_english_stage_observation(
    *,
    updates: list[dict[str, Any]],
    seed: int,
    seq_len: int,
    device: object,
    reasoning_format: str,
    require_verification: bool,
    converted_row_count: int,
    parent_checkpoint_sha256: str,
    parent_sidecar_sha256: str,
    tokenizer_sha256: str,
    verified_source_sha256: str,
    converted_jsonl_sha256: str,
) -> dict[str, Any]:
    if not isinstance(updates, list) or not updates:
        raise ValueError(
            "English SFT observation requires nonempty normalized updates")
    validate_continuation_update_losses(updates, label="English SFT")
    if (
        isinstance(converted_row_count, bool)
        or not isinstance(converted_row_count, int)
        or converted_row_count < 1
    ):
        raise ValueError(
            "English SFT converted row count must be a positive integer")
    validate_continuation_update_capacity(
        updates,
        len(updates),
        converted_row_count,
        label="English SFT",
        epochs=ENGLISH_SFT_EPOCHS,
        batch_size=ENGLISH_SFT_BATCH_SIZE,
    )
    if not isinstance(reasoning_format, str) or not reasoning_format:
        raise ValueError("English SFT reasoning format must be nonempty text")
    if not isinstance(require_verification, bool):
        raise ValueError(
            "English SFT require_verification posture must be bool")
    observation = {
        "schema": ENGLISH_STAGE_OBSERVATION_SCHEMA,
        "stage": "english_continuation",
        "parent": {
            "checkpoint_sha256": _require_sha256(
                parent_checkpoint_sha256,
                "English SFT parent checkpoint digest",
            ),
            "sidecar_sha256": _require_sha256(
                parent_sidecar_sha256,
                "English SFT parent sidecar digest",
            ),
        },
        "tokenizer_sha256": _require_sha256(
            tokenizer_sha256, "English SFT tokenizer digest"),
        "inputs": {
            "verified_source_sha256": _require_sha256(
                verified_source_sha256,
                "English SFT verified source digest",
            ),
            "converted_jsonl_sha256": _require_sha256(
                converted_jsonl_sha256,
                "English SFT converted JSONL digest",
            ),
            "converted_row_count": converted_row_count,
            "reasoning_format": reasoning_format,
            "require_verification": require_verification,
        },
        "execution": {
            "seed": _require_torch_seed(seed),
            "torch_seed": seed,
            "epochs": ENGLISH_SFT_EPOCHS,
            "batch_size": ENGLISH_SFT_BATCH_SIZE,
            "seq_len": seq_len,
            "shuffle_seed": ENGLISH_SFT_SHUFFLE_SEED,
            "allow_truncation": ENGLISH_SFT_ALLOW_TRUNCATION,
            "device": str(device),
            "python_version": sys.version.split()[0],
            "torch_version": str(torch.__version__),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": ENGLISH_SFT_LEARNING_RATE,
            "constructor_defaults_bound_by_torch_version": True,
        },
        "loss": {
            "name": "SFTGOLoss",
            "alpha": ENGLISH_SFT_GROUP_ALPHA,
            "num_groups": ENGLISH_SFT_NUM_GROUPS,
            "doxastele_alpha": ENGLISH_SFT_DOXASTELE_ALPHA,
            "alpha_diff": ENGLISH_SFT_ALPHA_DIFF,
            "sync_metrics": ENGLISH_SFT_SYNC_METRICS,
            "gradient_clip_norm": ENGLISH_SFT_GRADIENT_CLIP_NORM,
            "response_only_labels": True,
        },
        "update_count": len(updates),
        "updates": updates,
        "updates_sha256": _canonical_json_sha256(updates),
        "raw_training_rows_recorded": False,
        "producer_observation": True,
        "independent_receipt": False,
        "cross_device_determinism_attested": False,
        "parameter_deltas_attested": False,
        "training_process_attested": False,
        "corpus_causality_attested": False,
        "quality_authority": False,
        "capability_authority": False,
        "benchmark_authority": False,
        "promotion_authority": False,
    }
    _canonical_json_sha256(observation)
    return observation


def _finalize_english_stage_observation(
    prepared: Mapping[str, Any], checkpoint_sha256: str,
) -> dict[str, Any]:
    observation = dict(prepared)
    inputs = observation.get("inputs")
    execution = observation.get("execution")
    if not isinstance(inputs, Mapping):
        raise ValueError("English continuation inputs must be a mapping")
    if not isinstance(execution, Mapping):
        raise ValueError("English continuation execution must be a mapping")
    validate_continuation_execution_seed_binding(
        execution, label="English")
    validate_continuation_update_losses(
        observation.get("updates"), label="English SFT")
    validate_continuation_update_capacity(
        observation.get("updates"),
        observation.get("update_count"),
        inputs.get("converted_row_count"),
        label="English SFT",
        epochs=execution.get("epochs"),
        batch_size=execution.get("batch_size"),
    )
    observation["checkpoint_sha256"] = _require_sha256(
        checkpoint_sha256, "English SFT output checkpoint digest")
    observation["observation_sha256"] = _canonical_json_sha256(observation)
    validate_finalized_continuation_stage_observation(
        "english_continuation", observation)
    return observation


def _refuse_checkpoint_overwrite(path: str, overwrite: bool) -> None:
    """Guard named GEM artifacts from accidental clobber."""
    if os.path.exists(path) and not overwrite:
        raise SystemExit(
            f"ERROR: output checkpoint already exists at {path}. Refusing to "
            f"overwrite another GEM artifact; pass --overwrite to replace it "
            f"intentionally, or choose a different --out path.")


def _load_english_converter():
    """Load ``convert_english_to_jsonl`` with English's ``src`` active.

    strict_c_pipeline and english_meaning_pipeline both ship a top-level package
    named ``src``; the converter does ``from src.verification.engine import ...``,
    so English's root must be the active source root. Evict any cached ``src*``
    first (mirrors dual_audit._activate_pipeline) so the import can't bind to the
    strict-C ``src``.
    """
    activate_src_root("english_meaning_pipeline")
    converter_module = importlib.import_module("src.generation.converter")
    return converter_module.convert_english_to_jsonl


def main():
    ap = argparse.ArgumentParser(description="Combined C+English continuation training.")
    # CONVDEFAULT (codex 10-pass F2): this stage was MISSED by the fail-closed flip, still
    # exposing the OLD opt-IN --require-verification (default admit-on-trust). Match the other
    # three entrypoints EXACTLY: opt-OUT --allow-unverified, default fail-closed.
    ap.add_argument("--allow-unverified", action="store_true",
                    help="Admit corpus rows that carry NO verification marker on trust (legacy/unmarked "
                         "corpus). Default is fail-closed: unmarked rows are REJECTED (CONVDEFAULT).")
    # The upstream metadata is authoritative. Nullable flags let it select the
    # architecture; explicit values are conflict checks and are required only
    # for legacy raw checkpoints without a sidecar.
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--num-heads", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--n-kv-heads", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--rope-theta", type=float, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    mla_group = ap.add_mutually_exclusive_group()
    mla_group.add_argument("--use-mla", dest="use_mla", action="store_true")
    mla_group.add_argument("--no-use-mla", dest="use_mla", action="store_false")
    ap.set_defaults(use_mla=None)
    moe_group = ap.add_mutually_exclusive_group()
    moe_group.add_argument("--use-moe", dest="use_moe", action="store_true")
    moe_group.add_argument("--no-use-moe", dest="use_moe", action="store_false")
    ap.set_defaults(use_moe=None)
    ap.add_argument("--num-experts", type=int, default=None)
    ap.add_argument("--moe-top-k", type=int, default=None)
    ap.add_argument("--moe-aux-coef", type=float, default=None)
    ap.add_argument("--base-weights", default=DEFAULT_BASE_WEIGHTS,
                    help="Input C/GRPO checkpoint to continue from.")
    ap.add_argument("--dataset-json", default="english_meaning_pipeline/data/verified/dataset.json",
                    help="Verified English dataset JSON to convert and train from.")
    ap.add_argument("--dataset-jsonl", default="english_meaning_pipeline/data/verified/dataset.jsonl",
                    help="Converted English training JSONL path to write/read.")
    ap.add_argument("--prebuilt-jsonl", action="store_true",
                    help="Read existing JSONL only after exact strict replay from --dataset-json; never overwrite it.")
    ap.add_argument("--tokenizer", default="gem_pipeline/artifacts/tokenizer.think-v1.json",
                    help="Tokenizer artifact matching the base checkpoint.")
    ap.add_argument("--out", default=DEFAULT_OUTPUT_WEIGHTS,
                    help="Output combined English+C checkpoint. Refuses to overwrite unless --overwrite is passed.")
    ap.add_argument(
        "--seed",
        type=int,
        default=ENGLISH_DEFAULT_TORCH_SEED,
        help=("Torch RNG seed applied before model construction and English "
              "continuation training."),
    )
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow replacing an existing --out checkpoint intentionally.")
    args = ap.parse_args()
    if args.prebuilt_jsonl and args.allow_unverified:
        ap.error("--prebuilt-jsonl cannot be combined with --allow-unverified")
    args.out = require_canonical_checkpoint_pair_namespace(args.out)
    try:
        training_seed = _require_torch_seed(args.seed)
    except ValueError as exc:
        ap.error(str(exc))
    # Refuse an existing-checkpoint clobber up front (mirrors train_scaled/run_grpo), before the
    # base-weights load + full continuation SFT — not at the save step, which would waste the run.
    _refuse_checkpoint_overwrite(args.out, args.overwrite)
    reject_path_aliases((
        ("base checkpoint", args.base_weights),
        ("base checkpoint sidecar", training_state_path(args.base_weights)),
        ("training tokenizer", args.tokenizer),
        ("verified English dataset", args.dataset_json),
        ("converted English training JSONL", args.dataset_jsonl),
        ("output checkpoint", args.out),
        ("output checkpoint sidecar", training_state_path(args.out)),
    ))

    dataset_json = args.dataset_json
    dataset_jsonl = args.dataset_jsonl
    require_verification = not args.allow_unverified
    if not os.path.exists(dataset_json):
        print(f"Error: Verified English dataset not found at {dataset_json}. "
              f"Run english_meaning_pipeline/main.py first.")
        sys.exit(1)

    print("Starting English Continuation Training...")

    c_weights_path = args.base_weights
    if not os.path.exists(c_weights_path):
        print(f"Error: Base C model weights not found at {c_weights_path}. Cannot perform continuation training.")
        sys.exit(1)

    try:
        with load_checkpoint_consumer_bundle(
            c_weights_path,
            args.tokenizer,
            {
                "d_model": args.d_model,
                "num_heads": args.num_heads,
                "n_layers": args.n_layers,
                "n_kv_heads": args.n_kv_heads,
                "seq_len": args.seq_len,
                "rope_theta": args.rope_theta,
                "d_ff": args.d_ff,
                "use_mla": args.use_mla,
                "use_moe": args.use_moe,
                "num_experts": args.num_experts,
                "moe_top_k": args.moe_top_k,
                "moe_aux_coef": args.moe_aux_coef,
            },
            expected_stage="grpo",
            require_parent_lineage=True,
        ) as bundle:
            architecture = dict(bundle.architecture)
            snapshot = bundle.snapshot
            if snapshot.tokenizer_sha256 is None:
                raise CheckpointMetadataError(
                    "English continuation bundle lost its tokenizer snapshot")
            source_run_config = (
                dict(snapshot.run_config)
                if snapshot.run_config is not None
                else None
            )
            reasoning_format = reasoning_format_from_run_config(
                snapshot.run_config)
            base_checkpoint_sha256 = snapshot.checkpoint_sha256
            if base_checkpoint_sha256 is None:
                raise CheckpointMetadataError(
                    "English continuation bundle lost its checkpoint digest")
            base_checkpoint_training_state_sha256 = snapshot.sidecar_sha256
            if base_checkpoint_training_state_sha256 is None:
                raise CheckpointMetadataError(
                    "English continuation bundle lost its sidecar digest")
            expected_parent_lineage = CheckpointParentLineage(
                checkpoint_path=os.path.abspath(c_weights_path),
                checkpoint_sha256=base_checkpoint_sha256,
                sidecar_sha256=base_checkpoint_training_state_sha256,
            )
            tokenizer_sha256 = snapshot.tokenizer_sha256
            tokenizer = ReasoningTokenizer.from_bytes(
                snapshot.read_tokenizer_bytes(),
                source=f"snapshot of {args.tokenizer}",
            )

            # Must match upstream architecture; explicit flags only confirm it.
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

            # Retain the decoded snapshot, never reopen the mutable checkpoint.
            parent_state = bundle.state
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Validated base C checkpoint from {c_weights_path}")

    # The English factory emits verified JSON (dataset.json); convert it to the
    # JSONL the trainer ingests here, mirroring the C path (train_synthetic_weights.py).
    # Previously this stage read a pre-existing dataset.jsonl that nothing produced,
    # so on a fresh checkout (*.jsonl is gitignored) it silently trained on nothing.
    convert_english_to_jsonl = _load_english_converter()
    print(f"Converting verified English samples {dataset_json} -> {dataset_jsonl}...")
    # CONVDEFAULT (codex 10-pass F2): fail-closed BY DEFAULT
    # (require_verification=True).  Hold both the verified source generation and
    # the exact converted JSONL generation until weights and provenance are
    # published.  The converter receives a private descriptor-derived copy, and
    # the trainer consumes the held JSONL stream rather than reopening its path.
    held_inputs = (
        snapshot_replayed_jsonl(
            dataset_json, dataset_jsonl, convert_english_to_jsonl)
        if args.prebuilt_jsonl else snapshot_converted_jsonl(
            dataset_json, dataset_jsonl, convert_english_to_jsonl,
            source_label="verified English dataset",
            output_label="converted English training JSONL",
            converter_kwargs={"require_verification": require_verification},
        )
    )
    with held_inputs as inputs:
        print(f"Loading dataset from {dataset_jsonl}...")
        print("Executing SFT-GO Phase (Continuation)...")
        try:
            with inputs.converted.open_text() as jsonl_handle:
                converted_row_count = validate_training_jsonl_reasoning_format(
                    jsonl_handle,
                    reasoning_format,
                    source_label=dataset_jsonl,
                )
        except ValueError as exc:
            raise SystemExit(
                f"ERROR: invalid English training JSONL: {exc}") from exc
        # Admission and full-row validation precede model/optimizer construction.
        # Seed here so conversion cannot perturb the stage's initialization RNG.
        torch.manual_seed(training_seed)
        trainer = create_train_from_scratch_trainer(
            config, tokenizer=tokenizer, with_reference=False)
        try:
            trainer.model.load_state_dict(parent_state)
        except RuntimeError as exc:
            raise SystemExit(
                f"Checkpoint {c_weights_path} does not match this stage's "
                f"model (d_model={config.d_model}, "
                f"num_heads={config.num_heads}, seq_len={config.seq_len}, "
                f"use_moe={config.use_moe}, vocab={config.vocab_size}). "
                f"The checkpoint architecture "
                f"(d_model/num_heads/seq_len/n_layers/MoE) must match; "
                f"regenerate the chain with the current architecture "
                f"(train_synthetic_weights -> run_grpo_reinforcement -> "
                f"train_english_meaning), or rebuild grpo_weights.pt with "
                f"matching flags. Underlying error: {exc}") from exc
        del parent_state
        print(f"Loaded base C model weights from {c_weights_path}")
        with inputs.converted.open_text() as jsonl_handle:
            history = trainer.run_synthetic_sft(
                jsonl_handle,
                seq_len=config.seq_len,
                alpha_diff=ENGLISH_SFT_ALPHA_DIFF,
                batch_size=ENGLISH_SFT_BATCH_SIZE,
                allow_truncation=ENGLISH_SFT_ALLOW_TRUNCATION,
                shuffle_seed=ENGLISH_SFT_SHUFFLE_SEED,
                learning_rate=ENGLISH_SFT_LEARNING_RATE,
                group_alpha=ENGLISH_SFT_GROUP_ALPHA,
                num_groups=ENGLISH_SFT_NUM_GROUPS,
                doxastele_alpha=ENGLISH_SFT_DOXASTELE_ALPHA,
                sync_metrics=ENGLISH_SFT_SYNC_METRICS,
                gradient_clip_norm=ENGLISH_SFT_GRADIENT_CLIP_NORM,
            )

        checkpoint_path = args.out
        # F2X (agent Pass-13): fail CLOSED on an empty history, mirroring train_scaled.py.
        # The previous "if history: save else: print" skipped the save (good) but still EXITED 0,
        # so downstream automation keying off exit code saw success on a no-data run. A 0-batch run
        # must not exit 0 to downstream automation, nor yield an artifact indistinguishable from a
        # trained milestone.
        if not history:
            sys.exit(f"ERROR: training produced 0 batches/metrics. Refusing to save an untrained "
                     f"checkpoint to {checkpoint_path}: a no-data run must not yield an artifact "
                     f"indistinguishable from a trained milestone or exit 0 to downstream automation.")

        update_observations = _normalize_english_sft_updates(history)
        prepared_observation = _prepare_english_stage_observation(
            updates=update_observations,
            seed=training_seed,
            seq_len=config.seq_len,
            device=trainer.device,
            reasoning_format=reasoning_format,
            require_verification=require_verification,
            converted_row_count=converted_row_count,
            parent_checkpoint_sha256=base_checkpoint_sha256,
            parent_sidecar_sha256=base_checkpoint_training_state_sha256,
            tokenizer_sha256=tokenizer_sha256,
            verified_source_sha256=inputs.source.sha256,
            converted_jsonl_sha256=inputs.converted.sha256,
        )

        print("Training successful. Final metrics:")
        print_metrics("Final English SFT Batch", history[-1])

        # Refuse to publish provenance for any source generation other than the
        # descriptors used above.  The context managers repeat these checks
        # after checkpoint and sidecar publication.
        inputs.source.assert_unchanged()
        inputs.converted.assert_unchanged()

        # Save the combined model weights (overwrite already refused up front, before training)
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        _assert_finite_checkpoint(trainer.model, checkpoint_path)
        current_run_config = dict(source_run_config or {})
        current_run_config.pop("english_continuation_observation", None)
        current_run_config.pop(
            "english_continuation_observation_sha256", None)
        current_run_config.update({
            "mode": "scratch",
            "dataset_json": os.path.abspath(dataset_json),
            "dataset_json_sha256": inputs.source.sha256,
            "jsonl": os.path.abspath(dataset_jsonl),
            "jsonl_sha256": inputs.converted.sha256,
            "jsonl_rows": converted_row_count,
            "tokenizer": os.path.abspath(args.tokenizer),
            "reasoning_format": reasoning_format,
            "base_checkpoint": os.path.abspath(c_weights_path),
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "base_checkpoint_training_state_sha256": (
                base_checkpoint_training_state_sha256),
            "require_verification": require_verification,
            "epochs": ENGLISH_SFT_EPOCHS,
            "batch_size": ENGLISH_SFT_BATCH_SIZE,
            "alpha_diff": ENGLISH_SFT_ALPHA_DIFF,
            "allow_truncation": ENGLISH_SFT_ALLOW_TRUNCATION,
            "shuffle_seed": ENGLISH_SFT_SHUFFLE_SEED,
            "seed": training_seed,
            "lr": ENGLISH_SFT_LEARNING_RATE,
            "device": str(trainer.device),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(
                torch.backends.cudnn.deterministic),
        })
        expected_run_config = architecture_run_config(
            architecture,
            source_run_config=current_run_config,
            stage="english_continuation",
            vocab_size=tokenizer.vocab_size,
            tokenizer_sha256=tokenizer_sha256,
        )

        def write_staged_sidecar(
                staged_checkpoint: str, checkpoint_sha256: str) -> str:
            english_stage_observation = (
                _finalize_english_stage_observation(
                    prepared_observation, checkpoint_sha256)
            )
            staged_run_config = dict(current_run_config)
            staged_run_config.update({
                "english_continuation_observation": (
                    english_stage_observation),
                "english_continuation_observation_sha256": (
                    english_stage_observation["observation_sha256"]),
            })
            return save_metadata_sidecar(
                staged_checkpoint,
                architecture_run_config(
                    architecture,
                    source_run_config=staged_run_config,
                    stage="english_continuation",
                    vocab_size=tokenizer.vocab_size,
                    tokenizer_sha256=tokenizer_sha256,
                ),
                checkpoint_sha256=checkpoint_sha256,
            )

        with _checkpoint_pair_finalization_rollback(checkpoint_path):
            _, checkpoint_sha256, sidecar, sidecar_sha256 = (
                _atomic_torch_save_pair_with_sha256(
                    trainer.model.state_dict(),
                    checkpoint_path,
                    sidecar_writer=write_staged_sidecar,
                    expected_sidecar_schema=METADATA_ONLY_SIDECAR_SCHEMA,
                    expected_stage="english_continuation",
                    expected_reasoning_format=reasoning_format,
                    expected_tokenizer_sha256=tokenizer_sha256,
                    expected_architecture=architecture,
                    expected_vocab_size=tokenizer.vocab_size,
                    expected_parent_lineage=expected_parent_lineage,
                    expected_continuation_observation=prepared_observation,
                    expected_run_config=expected_run_config,
                )
            )
            _assert_final_published_checkpoint_pair_matches(
                checkpoint_path,
                sidecar,
                checkpoint_sha256=checkpoint_sha256,
                sidecar_sha256=sidecar_sha256,
            )
        print(f"Combined model weights saved to {checkpoint_path}")
        print(f"Combined architecture metadata saved to {sidecar}")

if __name__ == "__main__":
    main()

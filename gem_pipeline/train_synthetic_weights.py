"""Milestone 1: SFT-GO training on the verified strict-C corpus.

Bootstraps from just the verified dataset.json: it converts to JSONL, builds the BPE
tokenizer if the artifact is missing, then runs SFT-GO and saves milestone1 weights.
"""
import argparse
from contextlib import contextmanager
import math
import os
import random
import sys
import importlib

import torch

sys.path.insert(0, os.path.abspath("gem_pipeline"))

from main import (create_train_from_scratch_trainer, TrainingRunConfig,
                  print_metrics, _validate_alpha_diff,
                  _alpha_diff_curriculum_unlocked)
from src_root_loader import activate_src_root
from tokenizer import ReasoningTokenizer
from reasoning_envelope import (
    CANONICAL_REASONING_FORMAT,
    LEGACY_REASONING_FORMAT,
    reasoning_format_for_tokenizer,
)
from train_scaled import (
    _apply_deterministic_algorithms,
    _assert_finite_checkpoint,
    _assert_final_published_checkpoint_pair_matches,
    _atomic_torch_save_pair_with_sha256,
    _checkpoint_pair_finalization_rollback,
    _seed_numpy,
)
from train_tokenizer import (
    DEFAULT_OUT as CANONICAL_TOKENIZER_PATH,
    detect_training_jsonl_reasoning_format,
    read_canonical_tokenizer_manifest,
    train_canonical_bundle,
    train_to_file,
    validate_canonical_tokenizer_manifest,
    validate_training_jsonl_reasoning_format,
)
from checkpoint_metadata import (
    METADATA_ONLY_SIDECAR_SCHEMA,
    architecture_run_config,
    require_canonical_checkpoint_pair_namespace,
    save_metadata_sidecar,
    sha256_file,
    snapshot_regular_file,
    training_state_path,
)
from milestone1_observation import (
    MILESTONE1_OBSERVATION_FIELD,
    MILESTONE1_OBSERVATION_SHA256_FIELD,
    MILESTONE1_SFT_NUM_GROUPS,
    MILESTONE1_SYNTHETIC_EPOCHS,
    MILESTONE1_SYNTHETIC_LEARNING_RATE,
    finalize_milestone1_stage_observation,
    normalize_milestone1_update,
    prepare_milestone1_stage_observation,
    require_milestone1_seed,
)


SYNTHETIC_SFT_EPOCHS = MILESTONE1_SYNTHETIC_EPOCHS
SYNTHETIC_SFT_SHUFFLE_SEED = 0
SYNTHETIC_SFT_LEARNING_RATE = MILESTONE1_SYNTHETIC_LEARNING_RATE
SYNTHETIC_SFT_GROUP_ALPHA = 0.5
SYNTHETIC_SFT_NUM_GROUPS = MILESTONE1_SFT_NUM_GROUPS
SYNTHETIC_SFT_DOXASTELE_ALPHA = 0.3
SYNTHETIC_SFT_SYNC_METRICS = False
SYNTHETIC_SFT_GRADIENT_CLIP_NORM = 1.0


def _load_c_converter():
    """Load strict-C's converter with strict-C's ``src`` package active."""
    activate_src_root("strict_c_pipeline")
    module = importlib.import_module("src.generation.converter")
    return module.convert_to_jsonl


def _refuse_checkpoint_overwrite(path: str, overwrite: bool) -> None:
    """Guard named GEM artifacts from accidental clobber."""
    if os.path.exists(path) and not overwrite:
        raise SystemExit(
            f"ERROR: output checkpoint already exists at {path}. Refusing to "
            f"overwrite another GEM artifact; pass --overwrite to replace it "
            f"intentionally, or choose a different checkpoint_path/--out.")


def _require_positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SystemExit(
            f"ERROR: {name} must be a positive integer, got {value!r}.")
    return int(value)


def _require_nonnegative_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SystemExit(
            f"ERROR: {name} must be a non-negative integer, got {value!r}.")
    return int(value)


_training_state_path = training_state_path


def _save_metadata_sidecar(
        checkpoint_path: str, run_config: dict, *,
        checkpoint_sha256: str | None = None) -> str:
    return save_metadata_sidecar(
        checkpoint_path,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
    )


def _build_tokenizer_if_missing(
        tokenizer_path: str, jsonl_sources, vocab_size: int) -> None:
    if os.path.exists(tokenizer_path):
        return
    if os.path.abspath(tokenizer_path) == os.path.abspath(
            CANONICAL_TOKENIZER_PATH):
        raise FileNotFoundError(
            f"canonical tokenizer is missing at {tokenizer_path}; regenerate "
            "both strict-C and English canonical JSONLs, then run "
            "python gem_pipeline/train_tokenizer.py before starting the fresh "
            "think-v1 checkpoint chain")
    print(f"Tokenizer not found at {tokenizer_path}; building from {jsonl_sources} ...")
    train_to_file(list(jsonl_sources), tokenizer_path, vocab_size=vocab_size)


def ensure_tokenizer(tokenizer_path: str, jsonl_sources,
                     vocab_size: int = 4096) -> ReasoningTokenizer:
    """Load a detached tokenizer, building it from the corpus if absent.

    The artifact is gitignored/regenerated, so a fresh checkout has only dataset.json.
    Build-if-missing makes the training entrypoint bootstrap without a manual step.
    Loading from held bytes prevents a path replacement from changing the tokenizer
    while it is being parsed.
    """
    _build_tokenizer_if_missing(tokenizer_path, jsonl_sources, vocab_size)
    with snapshot_regular_file(
            tokenizer_path, label="training tokenizer") as tokenizer_snapshot:
        with tokenizer_snapshot.open_binary() as tokenizer_handle:
            tokenizer_bytes = tokenizer_handle.read()
        return ReasoningTokenizer.from_bytes(
            tokenizer_bytes,
            source=f"snapshot of {tokenizer_path}",
        )


@contextmanager
def _snapshot_training_inputs(
        dataset_jsonl: str, tokenizer_path: str, vocab_size: int):
    """Hold the exact converted corpus and tokenizer used by one fresh run."""
    with snapshot_regular_file(
            dataset_jsonl, label="converted training JSONL") as jsonl_snapshot:
        if not os.path.exists(tokenizer_path):
            if os.path.abspath(tokenizer_path) == os.path.abspath(
                    CANONICAL_TOKENIZER_PATH):
                _build_tokenizer_if_missing(
                    tokenizer_path, [], vocab_size)
            with jsonl_snapshot.open_text() as jsonl_handle:
                build_reasoning_format, _ = (
                    detect_training_jsonl_reasoning_format(
                        jsonl_handle,
                        source_label=dataset_jsonl,
                    ))
            if build_reasoning_format == CANONICAL_REASONING_FORMAT:
                train_canonical_bundle(
                    [dataset_jsonl], tokenizer_path, vocab_size=vocab_size)
            else:
                with jsonl_snapshot.open_text() as jsonl_handle:
                    _build_tokenizer_if_missing(
                        tokenizer_path, [jsonl_handle], vocab_size)
        with snapshot_regular_file(
                tokenizer_path, label="training tokenizer") as tokenizer_snapshot:
            with tokenizer_snapshot.open_binary() as tokenizer_handle:
                tokenizer_bytes = tokenizer_handle.read()
            tokenizer = ReasoningTokenizer.from_bytes(
                tokenizer_bytes,
                source=f"snapshot of {tokenizer_path}",
            )
            reasoning_format = reasoning_format_for_tokenizer(tokenizer)
            manifest_path = tokenizer_path + ".manifest.json"
            if tokenizer.has_native_think_tokens:
                with snapshot_regular_file(
                    manifest_path,
                    label="canonical tokenizer manifest",
                ) as manifest_snapshot:
                    with manifest_snapshot.open_binary() as manifest_handle:
                        validate_canonical_tokenizer_manifest(
                            read_canonical_tokenizer_manifest(
                                manifest_handle,
                                source_label=manifest_path,
                            ),
                            tokenizer=tokenizer,
                            tokenizer_sha256=tokenizer_snapshot.sha256,
                            required_source_sha256=jsonl_snapshot.sha256,
                            source_label=manifest_path,
                        )
                    with jsonl_snapshot.open_text() as jsonl_handle:
                        validate_training_jsonl_reasoning_format(
                            jsonl_handle,
                            reasoning_format,
                            source_label=dataset_jsonl,
                        )
                    yield (
                        jsonl_snapshot,
                        tokenizer_snapshot,
                        tokenizer,
                        manifest_snapshot,
                        reasoning_format,
                    )
            else:
                reasoning_format = LEGACY_REASONING_FORMAT
                with jsonl_snapshot.open_text() as jsonl_handle:
                    validate_training_jsonl_reasoning_format(
                        jsonl_handle,
                        reasoning_format,
                        source_label=dataset_jsonl,
                    )
                yield (
                    jsonl_snapshot,
                    tokenizer_snapshot,
                    tokenizer,
                    None,
                    reasoning_format,
                )


def run(dataset_json: str = "strict_c_pipeline/data/verified/dataset.json",
        dataset_jsonl: str = "strict_c_pipeline/data/verified/dataset.jsonl",
        tokenizer_path: str = "gem_pipeline/artifacts/tokenizer.think-v1.json",
        checkpoint_path: str = "gem_pipeline/checkpoints/think_v1/milestone1_weights.pt",
        seq_len: int = 1152, d_model: int = 256, num_heads: int = 8,
        n_layers: int = 2, n_kv_heads: int = 0, rope_theta: float = 10000.0,
        d_ff: int = 0, use_mla: bool = False,
        moe_aux_coef: float = 0.01, vocab_size: int = 4096,  # 512->1152 (Owner iter-2)
        batch_size: int = 4, alpha_diff: float = 0.0,
        use_moe: bool = False, num_experts: int = 0, moe_top_k: int = 2,
        require_verification: bool = True, overwrite: bool = False,
        allow_truncation: bool = False, seed: int = 0,
        deterministic_algorithms: bool = False):
    checkpoint_path = require_canonical_checkpoint_pair_namespace(
        checkpoint_path)
    _validate_alpha_diff(alpha_diff)
    try:
        seed = require_milestone1_seed(seed)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    if not isinstance(deterministic_algorithms, bool):
        raise SystemExit(
            "ERROR: deterministic_algorithms must be bool, got "
            f"{deterministic_algorithms!r}.")
    seq_len = _require_positive_int("seq_len", seq_len)
    d_model = _require_positive_int("d_model", d_model)
    num_heads = _require_positive_int("num_heads", num_heads)
    n_layers = _require_positive_int("n_layers", n_layers)
    n_kv_heads = _require_nonnegative_int("n_kv_heads", n_kv_heads)
    d_ff = _require_nonnegative_int("d_ff", d_ff)
    vocab_size = _require_positive_int("vocab_size", vocab_size)
    batch_size = _require_positive_int("batch_size", batch_size)
    moe_top_k = _require_positive_int("moe_top_k", moe_top_k)
    num_experts = _require_nonnegative_int("num_experts", num_experts)
    if d_model % num_heads != 0:
        raise SystemExit(
            f"ERROR: d_model ({d_model}) must be divisible by num_heads "
            f"({num_heads}).")
    effective_n_kv_heads = n_kv_heads or num_heads
    if num_heads % effective_n_kv_heads != 0:
        raise SystemExit(
            f"ERROR: num_heads ({num_heads}) must be divisible by n_kv_heads "
            f"({effective_n_kv_heads}).")
    if (isinstance(rope_theta, bool) or not isinstance(rope_theta, (int, float))
            or not math.isfinite(float(rope_theta)) or float(rope_theta) <= 0):
        raise SystemExit("ERROR: rope_theta must be a finite positive number.")
    if (isinstance(moe_aux_coef, bool)
            or not isinstance(moe_aux_coef, (int, float))
            or not math.isfinite(float(moe_aux_coef))
            or float(moe_aux_coef) < 0):
        raise SystemExit("ERROR: moe_aux_coef must be a finite nonnegative number.")
    effective_d_ff = d_ff or (4 * d_model)
    if use_moe:
        if num_experts < 2:
            raise SystemExit(
                "ERROR: --use-moe requires --num-experts >= 2.")
        if moe_top_k > num_experts:
            raise SystemExit(
                f"ERROR: moe_top_k ({moe_top_k}) must be <= num_experts "
                f"({num_experts}) when --use-moe is enabled.")
    if alpha_diff > 0.0 and not _alpha_diff_curriculum_unlocked():
        raise RuntimeError(
            "axis-C curriculum (alpha_diff>0) is LOCKED pending "
            "compute_difficulty hardening; the difficulty signals are still "
            "POC heuristics. Set ALPHA_DIFF_EXPERIMENTAL=1 to unlock for "
            "measurement runs, or PHASE4_DIFFICULTY_HARDENED=1 once "
            "hardened (HARDENED subsumes EXPERIMENTAL).")

    print("Starting Synthetic Model Weights Training...")
    # Refuse an existing-checkpoint clobber BEFORE the expensive convert+SFT pass (mirrors
    # train_scaled/run_grpo), not after; otherwise a fresh run trains for hours then discards the
    # weights at the save step. Protection was intact either way; this stops the wasted compute.
    _refuse_checkpoint_overwrite(checkpoint_path, overwrite)
    if not os.path.exists(dataset_json):
        raise SystemExit(f"Error: Verified dataset not found at {dataset_json}")

    # Convert FIRST (the CoT-gated converter), so the tokenizer trains on the exact text
    # the model will be fed.
    print(f"Converting {dataset_json} to {dataset_jsonl}...")
    convert_to_jsonl = _load_c_converter()
    # CONVDEFAULT (c-strict MED-1): fail-closed BY DEFAULT. require_verification defaults True so a row
    # carrying NO verification marker is REJECTED, matching merge_verified_samples.py and the oracle/judges
    # (which all fail closed). --allow-unverified flips this back to admit-on-trust for a legacy/unmarked
    # corpus (the converter prints a loud no-marker WARNING count when it does).
    convert_to_jsonl(dataset_json, dataset_jsonl, require_verification=require_verification)

    with _snapshot_training_inputs(
            dataset_jsonl, tokenizer_path, vocab_size
    ) as (
        jsonl_snapshot,
        tokenizer_snapshot,
        tokenizer,
        tokenizer_manifest_snapshot,
        reasoning_format,
    ):
        # Bind every ambient RNG that can affect model construction or training
        # before the first parameter tensor is created.
        torch.manual_seed(seed)
        random.seed(seed)
        _seed_numpy(seed)
        _apply_deterministic_algorithms(deterministic_algorithms)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        config = TrainingRunConfig(
            mode="scratch",
            d_model=d_model,
            num_heads=num_heads,
            n_layers=n_layers,
            n_kv_heads=effective_n_kv_heads,
            seq_len=seq_len,
            rope_theta=float(rope_theta),
            d_ff=effective_d_ff,
            use_mla=bool(use_mla),
            moe_aux_coef=float(moe_aux_coef),
        )
        config.vocab_size = tokenizer.vocab_size
        # Mixture-of-Experts is opt-in; dense (single SwiGLU FFN) stays the default so the
        # arch=llama GGUF export is unchanged unless experts are explicitly requested.
        if use_moe and num_experts >= 2:
            config.use_moe = True
            config.num_experts = num_experts
            config.moe_top_k = moe_top_k
            print(f"MoE enabled: {num_experts} experts, top-{moe_top_k} routing")
        # with_reference=False (audit LOW#10): pure SFT-GO stage (run_synthetic_sft) -- the group-DRO
        # loss never uses a reference model, so deep-copying one just wastes device memory.
        trainer = create_train_from_scratch_trainer(
            config, tokenizer=tokenizer, with_reference=False)

        print("Executing SFT-GO Phase...")
        with jsonl_snapshot.open_text() as jsonl_handle:
            history = trainer.run_synthetic_sft(
                jsonl_handle,
                seq_len=seq_len,
                alpha_diff=alpha_diff,
                batch_size=batch_size,
                allow_truncation=allow_truncation,
                shuffle_seed=SYNTHETIC_SFT_SHUFFLE_SEED,
                learning_rate=SYNTHETIC_SFT_LEARNING_RATE,
                group_alpha=SYNTHETIC_SFT_GROUP_ALPHA,
                num_groups=SYNTHETIC_SFT_NUM_GROUPS,
                doxastele_alpha=SYNTHETIC_SFT_DOXASTELE_ALPHA,
                sync_metrics=SYNTHETIC_SFT_SYNC_METRICS,
                gradient_clip_norm=SYNTHETIC_SFT_GRADIENT_CLIP_NORM,
            )

        if not history:
            raise SystemExit("Training failed: No metrics returned.")

        # Reject a concurrent path replacement before publishing either output.
        # The context managers check again after metadata publication, while the
        # recorded digests always name the held bytes even if a later swap races.
        jsonl_snapshot.assert_unchanged()
        tokenizer_snapshot.assert_unchanged()
        source_run_config = {
            "mode": "scratch",
            "jsonl": os.path.abspath(dataset_jsonl),
            "jsonl_sha256": jsonl_snapshot.sha256,
            "tokenizer": os.path.abspath(tokenizer_path),
            "reasoning_format": reasoning_format,
            "batch_size": int(batch_size),
            "alpha_diff": float(alpha_diff),
            "require_verification": bool(require_verification),
            "allow_truncation": bool(allow_truncation),
            "seed": seed,
            "device": str(trainer.device),
            "deterministic_algorithms": bool(deterministic_algorithms),
        }
        if tokenizer_manifest_snapshot is not None:
            source_run_config.update({
                "tokenizer_manifest": os.path.abspath(
                    tokenizer_path + ".manifest.json"),
                "tokenizer_manifest_sha256": (
                    tokenizer_manifest_snapshot.sha256),
            })
        run_config = architecture_run_config({
                "d_model": int(d_model),
                "num_heads": int(num_heads),
                "n_layers": int(n_layers),
                "n_kv_heads": int(effective_n_kv_heads),
                "seq_len": int(seq_len),
                "rope_theta": float(rope_theta),
                "d_ff": int(effective_d_ff),
                "use_mla": bool(use_mla),
                "use_moe": bool(config.use_moe),
                "num_experts": int(config.num_experts),
                "moe_top_k": int(config.moe_top_k),
                "moe_aux_coef": float(moe_aux_coef),
            }, source_run_config=source_run_config,
            stage="milestone1",
            vocab_size=tokenizer.vocab_size,
            tokenizer_sha256=tokenizer_snapshot.sha256,
        )
        updates = [
            normalize_milestone1_update(
                metrics,
                index=index,
                epoch=1,
                batch=index + 1,
                source_batch_index=index,
                step=index + 1,
                learning_rate=SYNTHETIC_SFT_LEARNING_RATE,
            )
            for index, metrics in enumerate(history)
        ]
        runtime = {
            "device": str(trainer.device),
            "python_version": sys.version.split()[0],
            "torch_version": str(torch.__version__),
            "requested_deterministic_algorithms": deterministic_algorithms,
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        }
        prepared_observation = prepare_milestone1_stage_observation(
            producer="train_synthetic_weights",
            updates=updates,
            segments=[{
                "kind": "fresh",
                "start_epoch": 0,
                "end_epoch": 1,
                "start_step": 0,
                "end_step": len(updates),
                "update_start_index": 0,
                "update_end_index": len(updates),
                "runtime": runtime,
            }],
            tokenizer_sha256=tokenizer_snapshot.sha256,
            training_jsonl_sha256=jsonl_snapshot.sha256,
            reasoning_format=reasoning_format,
            initialization={
                "mode": "scratch",
                "checkpoint_sha256": None,
                "sidecar_sha256": None,
            },
            execution={
                "seed": seed,
                "python_random_seed": seed,
                "numpy_random_seed": seed,
                "torch_seed": seed,
                "cuda_seed_all": seed,
                "epochs": SYNTHETIC_SFT_EPOCHS,
                "batch_size": int(batch_size),
                "seq_len": int(seq_len),
                "shuffle_seed": SYNTHETIC_SFT_SHUFFLE_SEED,
                "allow_truncation": bool(allow_truncation),
                **runtime,
            },
            settings={
                "data_order": {
                    "mode": "deterministic_pre_batch_shuffle",
                    "shuffle_seed": SYNTHETIC_SFT_SHUFFLE_SEED,
                },
                "optimizer": {
                    "name": "AdamW",
                    "learning_rate": SYNTHETIC_SFT_LEARNING_RATE,
                    "constructor_defaults_bound_by_torch_version": True,
                    "scheduler": None,
                },
                "loss": {
                    "name": "SFTGOLoss",
                    "alpha": SYNTHETIC_SFT_GROUP_ALPHA,
                    "num_groups": SYNTHETIC_SFT_NUM_GROUPS,
                    "doxastele_alpha": SYNTHETIC_SFT_DOXASTELE_ALPHA,
                    "alpha_diff": float(alpha_diff),
                    "sync_metrics": SYNTHETIC_SFT_SYNC_METRICS,
                    "gradient_clip_norm": SYNTHETIC_SFT_GRADIENT_CLIP_NORM,
                    "response_only_labels": True,
                },
                "precision": {"autocast": False},
            },
            run_config=run_config,
        )
        expected_run_config = dict(run_config)
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        _assert_finite_checkpoint(trainer.model, checkpoint_path)

        def write_staged_sidecar(
                staged_checkpoint: str, checkpoint_sha256: str) -> str:
            observation = finalize_milestone1_stage_observation(
                prepared_observation, checkpoint_sha256)
            run_config.pop(MILESTONE1_OBSERVATION_FIELD, None)
            run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD, None)
            run_config[MILESTONE1_OBSERVATION_FIELD] = observation
            run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
                "observation_sha256"]
            return _save_metadata_sidecar(
                staged_checkpoint,
                run_config,
                checkpoint_sha256=checkpoint_sha256,
            )

        with _checkpoint_pair_finalization_rollback(checkpoint_path):
            _, checkpoint_sha256, sidecar, sidecar_sha256 = (
                _atomic_torch_save_pair_with_sha256(
                    trainer.model.state_dict(),
                    checkpoint_path,
                    sidecar_writer=write_staged_sidecar,
                    expected_sidecar_schema=METADATA_ONLY_SIDECAR_SCHEMA,
                    expected_stage="milestone1",
                    expected_reasoning_format=reasoning_format,
                    expected_tokenizer_sha256=tokenizer_snapshot.sha256,
                    expected_architecture=run_config,
                    expected_vocab_size=tokenizer.vocab_size,
                    expected_milestone1_observation=prepared_observation,
                    expected_run_config=expected_run_config,
                )
            )
            _assert_final_published_checkpoint_pair_matches(
                checkpoint_path,
                sidecar,
                checkpoint_sha256=checkpoint_sha256,
                sidecar_sha256=sidecar_sha256,
            )
        print_metrics("Final SFT Batch", history[-1])
        print(f"Model weights saved to {checkpoint_path}")
        print(f"Training metadata saved to {sidecar}")
        return history


def main():
    ap = argparse.ArgumentParser(
        description="Milestone 1 SFT-GO training on the verified strict-C corpus.")
    ap.add_argument("--dataset-json", default="strict_c_pipeline/data/verified/dataset.json",
                    help="Verified strict-C dataset JSON to convert and train from.")
    ap.add_argument("--dataset-jsonl", default="strict_c_pipeline/data/verified/dataset.jsonl",
                    help="Converted training JSONL path to write/read.")
    ap.add_argument("--tokenizer", default="gem_pipeline/artifacts/tokenizer.think-v1.json",
                    help="Tokenizer artifact to load or build from --dataset-jsonl.")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="Admit corpus rows that carry NO verification marker on trust (legacy/unmarked "
                         "corpus). Default is fail-closed: unmarked rows are REJECTED (CONVDEFAULT).")
    ap.add_argument("--out", default="gem_pipeline/checkpoints/think_v1/milestone1_weights.pt",
                    help="Output milestone checkpoint. Also writes a metadata-only .train_state sidecar "
                        "next to --out (run_config only; no optimizer/LR resume state). "
                        "Refuses to overwrite unless --overwrite is passed.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow replacing an existing --out checkpoint intentionally.")
    ap.add_argument("--seq-len", type=int, default=1152)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-kv-heads", type=int, default=0)
    ap.add_argument("--rope-theta", type=float, default=10000.0)
    ap.add_argument("--d-ff", type=int, default=0)
    ap.add_argument("--use-mla", action="store_true")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--alpha-diff", type=float, default=0.0,
                    help="Axis-C difficulty-DRO weight. Default 0 disables curriculum weighting.")
    ap.add_argument("--allow-truncation", action="store_true",
                    help="Allow SFT target truncation intentionally. Default refuses truncated training rows.")
    ap.add_argument("--use-moe", action="store_true",
                    help="Enable MoE feed-forward blocks for this fresh synthetic-weight run.")
    ap.add_argument("--num-experts", type=int, default=0)
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--moe-aux-coef", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0,
                    help="Explicit Python/NumPy/Torch seed recorded in milestone1 provenance.")
    ap.add_argument("--deterministic-algorithms", action="store_true",
                    help="Require deterministic Torch algorithms and record the effective posture.")
    a = ap.parse_args()
    run(dataset_json=a.dataset_json,
        dataset_jsonl=a.dataset_jsonl,
        tokenizer_path=a.tokenizer,
        checkpoint_path=a.out,
        seq_len=a.seq_len,
        d_model=a.d_model,
        num_heads=a.num_heads,
        n_layers=a.n_layers,
        n_kv_heads=a.n_kv_heads,
        rope_theta=a.rope_theta,
        d_ff=a.d_ff,
        use_mla=a.use_mla,
        vocab_size=a.vocab_size,
        batch_size=a.batch_size,
        alpha_diff=a.alpha_diff,
        use_moe=a.use_moe,
        num_experts=a.num_experts,
        moe_top_k=a.moe_top_k,
        moe_aux_coef=a.moe_aux_coef,
        require_verification=not a.allow_unverified,
        overwrite=a.overwrite,
        allow_truncation=a.allow_truncation,
        seed=a.seed,
        deterministic_algorithms=a.deterministic_algorithms)


if __name__ == "__main__":
    # Ensure strict_c's `src` (the converter) is importable.
    sys.path.append(os.path.abspath("strict_c_pipeline"))
    main()

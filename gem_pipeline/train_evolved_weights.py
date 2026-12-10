import argparse
import hashlib
import json
import os
import sys
import importlib
from pathlib import Path
import torch
from contextlib import ExitStack
from typing import Any, Mapping, TextIO
# Add gem_pipeline to path
sys.path.insert(0, os.path.abspath("gem_pipeline"))
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from main import create_train_from_scratch_trainer, TrainingRunConfig, print_metrics, load_preference_pairs
from src_root_loader import activate_src_root
from tokenizer import ReasoningTokenizer
from reasoning_envelope import (
    reasoning_format_from_run_config,
    validate_reasoning_response_for_format,
)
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
    snapshot_regular_file,
    training_state_path,
)
from continuation_inputs import (
    convert_snapshot_to_jsonl,
    private_build_path,
    publish_private_regular_file,
    reject_path_aliases,
    snapshot_converted_jsonl,
)
from normalized_metric import normalize_metric_value as _normalize_metric_value_shared
from stage_observation_validation import (
    EVOLVED_RAW_TEXT_UPDATE_KEYS,
    EVOLVED_REFINEMENT_RUN_CONFIG_FIELDS,
    EVOLVED_STRUCTURAL_UPDATE_KEYS,
    normalize_continuation_update_loss,
    validate_continuation_update_capacity,
    validate_continuation_execution_seed_binding,
    validate_continuation_update_losses,
    validate_evolved_cuda_seed_device_binding,
    validate_evolved_deterministic_execution_posture,
    validate_evolved_preference_posture,
    validate_finalized_continuation_stage_observation,
)
from python_source_closure import (
    SOURCE_BINDING_PROFILE,
    axis_b_scope_tasks,
    validate_axis_b_source_bindings,
)
from axis_b_manifest import validate_manifest_authority
try:
    from .authority_json import strict_json_loads
except ImportError:  # Direct execution from the component directory.
    from authority_json import strict_json_loads

DEFAULT_BASE_WEIGHTS = "gem_pipeline/checkpoints/think_v1/combined_english_c_weights.pt"
DEFAULT_OUTPUT_WEIGHTS = "gem_pipeline/checkpoints/think_v1/evolved_weights.pt"
DEFAULT_STRICT_C_EVOLVED = "strict_c_pipeline/data/verified/evolved_dataset.json"
DEFAULT_ENGLISH_EVOLVED = "english_meaning_pipeline/data/verified/evolved_dataset.json"
DEFAULT_STRICT_C_EVOLVED_JSONL = "strict_c_pipeline/data/verified/evolved_dataset.jsonl"
DEFAULT_ENGLISH_EVOLVED_JSONL = "english_meaning_pipeline/data/verified/evolved_dataset.jsonl"
DEFAULT_COMBINED_EVOLVED_JSONL = "gem_pipeline/data/evolved_combined.jsonl"
DEFAULT_STRICT_C_VALID_OVER_INVALID_PAIRS = (
    "strict_c_pipeline/data/verified/preference_pairs.valid_over_invalid.jsonl"
)
DEFAULT_STRICT_C_VALID_OVER_INVALID_MANIFEST = (
    "strict_c_pipeline/data/verified/preference_pairs.valid_over_invalid.manifest.json"
)

SFT_BATCH_SIZE = 4
SFT_ALPHA_DIFF = 0.0
SFT_ALLOW_TRUNCATION = False
SFT_SHUFFLE_SEED = 0
SFT_EPOCHS = 1
SFT_LEARNING_RATE = 2e-4
SFT_GROUP_ALPHA = 0.5
SFT_NUM_GROUPS = 4
SFT_DOXASTELE_ALPHA = 0.3
SFT_SYNC_METRICS = False
SFT_GRADIENT_CLIP_NORM = 1.0
REFINEMENT_ALPHA_DIFF = 0.0
REFINEMENT_SHUFFLE_SEED = 0
REFINEMENT_DPO_BETA = 0.1
REFINEMENT_DPO_LABEL_SMOOTHING = 0.0
REFINEMENT_MUON_LEARNING_RATE = 0.003
REFINEMENT_MUON_MOMENTUM = 0.9
REFINEMENT_MUON_NESTEROV = True
REFINEMENT_MUON_NS_STEPS = 3
REFINEMENT_MUON_WEIGHT_DECAY = 0.0
REFINEMENT_SOAP_LEARNING_RATE = 1e-4
REFINEMENT_SOAP_BETAS = (0.9, 0.95)
REFINEMENT_SOAP_EPS = 1e-8
REFINEMENT_SOAP_WEIGHT_DECAY = 0.0
REFINEMENT_SOAP_PRECONDITION_FREQ = 2
REFINEMENT_SOAP_MAX_PRECONDITION_DIM = 512
REFINEMENT_GRADIENT_CLIP_NORM = 1.0
EVOLVED_STAGE_OBSERVATION_SCHEMA = "evolved-continuation-observation-v1"
MAX_EVOLVED_METRIC_TENSOR_ELEMENTS = 4096
MAX_TORCH_SEED = 2**64 - 1
AXIS_B_SOURCE_BINDING_PROFILE = SOURCE_BINDING_PROFILE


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
            "Evolved continuation observation must be finite canonical JSON"
        ) from exc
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
            "Evolved continuation Torch seed must be an integer in "
            f"[0, {MAX_TORCH_SEED}], got {value!r}")
    return value


def _normalize_metric_value(value: object, label: str) -> object:
    """Bound one producer metric before any tensor reaches host memory."""
    return _normalize_metric_value_shared(
        value,
        label,
        max_tensor_elements=MAX_EVOLVED_METRIC_TENSOR_ELEMENTS,
    )


def _normalize_evolved_updates(
    history: object,
    *,
    phase: str,
    expected_objective: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize every successful update without retaining training text."""
    if phase not in {"sft", "refinement"}:
        raise ValueError(f"Evolved update phase is invalid: {phase!r}")
    label = "Evolved SFT" if phase == "sft" else "Evolved refinement"
    if not isinstance(history, list) or not history:
        raise ValueError(f"{label} observation requires a nonempty update history")
    updates: list[dict[str, Any]] = []
    for index, raw in enumerate(history):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{label} update {index} must be a mapping")
        for key in raw:
            if not isinstance(key, str) or not key:
                raise ValueError(
                    f"{label} update {index} metric keys must be nonempty text")
        present_forbidden = EVOLVED_RAW_TEXT_UPDATE_KEYS.intersection(raw)
        if present_forbidden:
            raise ValueError(
                f"{label} update {index} contains forbidden raw-text keys: "
                f"{sorted(present_forbidden)}")
        if "loss" not in raw:
            raise ValueError(f"{label} update {index} must record loss")
        objective = None
        if expected_objective is not None:
            objective = raw.get("objective")
            if objective != expected_objective:
                raise ValueError(
                    f"{label} update {index} objective must be "
                    f"{expected_objective!r}, got {objective!r}")
        elif "objective" in raw:
            raise ValueError(
                f"{label} update {index} must not record an objective")
        metrics = {
            key: _normalize_metric_value(
                raw[key], f"{label} update {index} metric {key}")
            for key in sorted(raw)
            if key not in EVOLVED_STRUCTURAL_UPDATE_KEYS
        }
        update: dict[str, Any] = {
            "index": index,
            "loss": normalize_continuation_update_loss(
                raw["loss"], f"{label} update {index} loss"),
            "metrics": metrics,
            "metrics_sha256": _canonical_json_sha256(metrics),
        }
        if objective is not None:
            update["objective"] = objective
        updates.append(update)
    return updates


def _normalize_preference_inputs(
    preference_inputs: object,
) -> list[dict[str, Any]]:
    if not isinstance(preference_inputs, list):
        raise ValueError("Evolved preference inputs must be a list")
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(preference_inputs):
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Evolved preference input {index} must be a mapping")
        role = raw.get("role")
        if role not in {"default", "extra"}:
            raise ValueError(
                f"Evolved preference input {index} role is invalid")
        pair_count = raw.get("pairs")
        if (
            isinstance(pair_count, bool)
            or not isinstance(pair_count, int)
            or pair_count < 1
        ):
            raise ValueError(
                f"Evolved preference input {index} pair count must be positive")
        item = {
            "role": role,
            "sha256": _require_sha256(
                raw.get("sha256"),
                f"Evolved preference input {index} digest",
            ),
            "pairs": pair_count,
        }
        manifest_digest = raw.get("manifest_sha256")
        manifest_schema = raw.get("manifest_schema_version")
        if manifest_digest is not None or manifest_schema is not None:
            if (
                isinstance(manifest_schema, bool)
                or not isinstance(manifest_schema, int)
                or manifest_schema < 1
            ):
                raise ValueError(
                    f"Evolved preference input {index} manifest schema is invalid")
            item.update({
                "manifest_sha256": _require_sha256(
                    manifest_digest,
                    f"Evolved preference input {index} manifest digest",
                ),
                "manifest_schema_version": manifest_schema,
            })
        normalized.append(item)
    return normalized


def _prepare_evolved_stage_observation(
    *,
    sft_updates: list[dict[str, Any]],
    refinement_updates: list[dict[str, Any]],
    seed: int,
    seq_len: int,
    device: object,
    cuda_seed_all: bool,
    requested_deterministic: bool,
    cublas_workspace_config: str | None,
    reasoning_format: str,
    require_verification: bool,
    parent_checkpoint_sha256: str,
    parent_sidecar_sha256: str,
    tokenizer_sha256: str,
    strict_c_source_sha256: str,
    strict_c_jsonl_sha256: str,
    strict_c_rows: int,
    english_source_sha256: str,
    english_jsonl_sha256: str,
    english_rows: int,
    combined_jsonl_sha256: str,
    combined_rows: int,
    preference_inputs: list[dict[str, Any]],
    preference_pair_count: int,
    default_preference_posture: str,
) -> dict[str, Any]:
    if not isinstance(sft_updates, list) or not sft_updates:
        raise ValueError(
            "Evolved continuation observation requires nonempty SFT updates")
    validate_continuation_update_losses(sft_updates, label="Evolved SFT")
    validate_continuation_update_losses(
        refinement_updates, label="Evolved refinement")
    row_counts = {
        "strict-C": strict_c_rows,
        "English": english_rows,
        "combined": combined_rows,
    }
    for label, count in row_counts.items():
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
        ):
            raise ValueError(
                f"Evolved {label} row count must be a positive integer")
    if strict_c_rows + english_rows != combined_rows:
        raise ValueError(
            "Evolved component row counts do not equal the combined row count")
    validate_continuation_update_capacity(
        sft_updates,
        len(sft_updates),
        combined_rows,
        label="Evolved SFT",
        epochs=SFT_EPOCHS,
        batch_size=SFT_BATCH_SIZE,
    )
    if not isinstance(reasoning_format, str) or not reasoning_format:
        raise ValueError("Evolved reasoning format must be nonempty text")
    if not isinstance(require_verification, bool):
        raise ValueError("Evolved require_verification posture must be bool")
    if not isinstance(requested_deterministic, bool):
        raise ValueError("Evolved deterministic posture must be bool")
    validate_evolved_cuda_seed_device_binding(str(device), cuda_seed_all)
    deterministic_algorithms = bool(
        torch.are_deterministic_algorithms_enabled())
    cudnn_benchmark = bool(torch.backends.cudnn.benchmark)
    validate_evolved_deterministic_execution_posture({
        "requested_deterministic": requested_deterministic,
        "deterministic_algorithms": deterministic_algorithms,
        "cublas_workspace_config": cublas_workspace_config,
        "cudnn_benchmark": cudnn_benchmark,
    })
    normalized_preferences = _normalize_preference_inputs(preference_inputs)
    if (
        isinstance(preference_pair_count, bool)
        or not isinstance(preference_pair_count, int)
        or preference_pair_count < 0
    ):
        raise ValueError(
            "Evolved preference pair count must be a nonnegative integer")
    if sum(item["pairs"] for item in normalized_preferences) != preference_pair_count:
        raise ValueError(
            "Evolved preference input counts do not equal preference pair count")
    validate_evolved_preference_posture(
        normalized_preferences, default_preference_posture)
    refinement_enabled = default_preference_posture != "omitted_phase5_control"
    if refinement_enabled:
        if not normalized_preferences or preference_pair_count < 1:
            raise ValueError(
                "Evolved treatment requires at least one accepted preference pair")
        if not refinement_updates:
            raise ValueError(
                "Evolved treatment requires at least one DPO update")
    elif normalized_preferences or preference_pair_count or refinement_updates:
        raise ValueError(
            "Evolved explicit control must have zero preference inputs and updates")
    validate_continuation_update_capacity(
        refinement_updates,
        len(refinement_updates),
        preference_pair_count,
        label="Evolved refinement",
    )

    sft_settings = {
        "epochs": SFT_EPOCHS,
        "batch_size": SFT_BATCH_SIZE,
        "seq_len": seq_len,
        "shuffle_seed": SFT_SHUFFLE_SEED,
        "allow_truncation": SFT_ALLOW_TRUNCATION,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": SFT_LEARNING_RATE,
            "constructor_defaults_bound_by_torch_version": True,
        },
        "loss": {
            "name": "SFTGOLoss",
            "alpha": SFT_GROUP_ALPHA,
            "num_groups": SFT_NUM_GROUPS,
            "doxastele_alpha": SFT_DOXASTELE_ALPHA,
            "alpha_diff": SFT_ALPHA_DIFF,
            "sync_metrics": SFT_SYNC_METRICS,
            "gradient_clip_norm": SFT_GRADIENT_CLIP_NORM,
            "response_only_labels": True,
        },
    }
    refinement_settings = None
    if refinement_enabled:
        refinement_settings = {
            "seq_len": seq_len,
            "shuffle_seed": REFINEMENT_SHUFFLE_SEED,
            "alpha_diff": REFINEMENT_ALPHA_DIFF,
            "reference_model_required": True,
            "reference_sync_after_sft": True,
            "loss": {
                "name": "DPOLoss",
                "beta": REFINEMENT_DPO_BETA,
                "label_smoothing": REFINEMENT_DPO_LABEL_SMOOTHING,
            },
            "optimizers": [
                {
                    "name": "MuonOptimizer",
                    "parameter_rule": (
                        "trainable rank-2 excluding embed and lm_head"),
                    "learning_rate": REFINEMENT_MUON_LEARNING_RATE,
                    "momentum": REFINEMENT_MUON_MOMENTUM,
                    "nesterov": REFINEMENT_MUON_NESTEROV,
                    "newton_schulz_steps": REFINEMENT_MUON_NS_STEPS,
                    "weight_decay": REFINEMENT_MUON_WEIGHT_DECAY,
                },
                {
                    "name": "SOAPOptimizer",
                    "parameter_rule": "all remaining trainable parameters",
                    "learning_rate": REFINEMENT_SOAP_LEARNING_RATE,
                    "betas": list(REFINEMENT_SOAP_BETAS),
                    "eps": REFINEMENT_SOAP_EPS,
                    "weight_decay": REFINEMENT_SOAP_WEIGHT_DECAY,
                    "precondition_freq": REFINEMENT_SOAP_PRECONDITION_FREQ,
                    "max_precondition_dim": (
                        REFINEMENT_SOAP_MAX_PRECONDITION_DIM),
                },
            ],
            "gradient_clip_norm": REFINEMENT_GRADIENT_CLIP_NORM,
        }
    observation = {
        "schema": EVOLVED_STAGE_OBSERVATION_SCHEMA,
        "stage": "evolved_continuation",
        "parent": {
            "checkpoint_sha256": _require_sha256(
                parent_checkpoint_sha256,
                "Evolved parent checkpoint digest",
            ),
            "sidecar_sha256": _require_sha256(
                parent_sidecar_sha256,
                "Evolved parent sidecar digest",
            ),
        },
        "tokenizer_sha256": _require_sha256(
            tokenizer_sha256, "Evolved tokenizer digest"),
        "inputs": {
            "sources": [
                {
                    "role": "strict_c",
                    "source_sha256": _require_sha256(
                        strict_c_source_sha256,
                        "Evolved strict-C source digest",
                    ),
                    "converted_jsonl_sha256": _require_sha256(
                        strict_c_jsonl_sha256,
                        "Evolved strict-C JSONL digest",
                    ),
                    "converted_row_count": strict_c_rows,
                },
                {
                    "role": "english",
                    "source_sha256": _require_sha256(
                        english_source_sha256,
                        "Evolved English source digest",
                    ),
                    "converted_jsonl_sha256": _require_sha256(
                        english_jsonl_sha256,
                        "Evolved English JSONL digest",
                    ),
                    "converted_row_count": english_rows,
                },
            ],
            "combined_jsonl_sha256": _require_sha256(
                combined_jsonl_sha256,
                "Evolved combined JSONL digest",
            ),
            "combined_row_count": combined_rows,
            "preference_inputs": normalized_preferences,
            "preference_pair_count": preference_pair_count,
            "default_preference_posture": default_preference_posture,
            "reasoning_format": reasoning_format,
            "require_verification": require_verification,
        },
        "execution": {
            "seed": _require_torch_seed(seed),
            "torch_seed": seed,
            "cuda_seed_all": cuda_seed_all,
            "device": str(device),
            "python_version": sys.version.split()[0],
            "torch_version": str(torch.__version__),
            "requested_deterministic": requested_deterministic,
            "deterministic_algorithms": deterministic_algorithms,
            "cublas_workspace_config": cublas_workspace_config,
            "cudnn_benchmark": cudnn_benchmark,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        },
        "sft": {
            "settings": sft_settings,
            "update_count": len(sft_updates),
            "updates": sft_updates,
            "updates_sha256": _canonical_json_sha256(sft_updates),
        },
        "refinement": {
            "enabled": refinement_enabled,
            "objective": "dpo" if refinement_enabled else None,
            "pair_count": preference_pair_count,
            "settings": refinement_settings,
            "update_count": len(refinement_updates),
            "updates": refinement_updates,
            "updates_sha256": _canonical_json_sha256(refinement_updates),
        },
        "raw_training_rows_recorded": False,
        "raw_preference_rows_recorded": False,
        "producer_observation": True,
        "independent_receipt": False,
        "cross_device_determinism_attested": False,
        "parameter_deltas_attested": False,
        "training_process_attested": False,
        "corpus_causality_attested": False,
        "preference_causality_attested": False,
        "quality_authority": False,
        "capability_authority": False,
        "benchmark_authority": False,
        "promotion_authority": False,
    }
    _canonical_json_sha256(observation)
    return observation


def _finalize_evolved_stage_observation(
    prepared: Mapping[str, Any], checkpoint_sha256: str,
) -> dict[str, Any]:
    observation = dict(prepared)
    inputs = observation.get("inputs")
    sft = observation.get("sft")
    refinement = observation.get("refinement")
    execution = observation.get("execution")
    if not isinstance(inputs, Mapping):
        raise ValueError("Evolved continuation inputs must be a mapping")
    if not isinstance(sft, Mapping) or not isinstance(refinement, Mapping):
        raise ValueError("Evolved continuation update phases must be mappings")
    if not isinstance(execution, Mapping):
        raise ValueError("Evolved continuation execution must be a mapping")
    sft_settings = sft.get("settings")
    if not isinstance(sft_settings, Mapping):
        raise ValueError("Evolved continuation SFT settings must be a mapping")
    validate_continuation_execution_seed_binding(
        execution, label="Evolved")
    validate_evolved_cuda_seed_device_binding(
        execution.get("device"), execution.get("cuda_seed_all"))
    validate_evolved_deterministic_execution_posture(execution)
    validate_continuation_update_losses(
        sft.get("updates"), label="Evolved SFT")
    validate_continuation_update_losses(
        refinement.get("updates"), label="Evolved refinement")
    validate_continuation_update_capacity(
        sft.get("updates"),
        sft.get("update_count"),
        inputs.get("combined_row_count"),
        label="Evolved SFT",
        epochs=sft_settings.get("epochs"),
        batch_size=sft_settings.get("batch_size"),
    )
    validate_continuation_update_capacity(
        refinement.get("updates"),
        refinement.get("update_count"),
        inputs.get("preference_pair_count"),
        label="Evolved refinement",
    )
    observation["checkpoint_sha256"] = _require_sha256(
        checkpoint_sha256, "Evolved output checkpoint digest")
    observation["observation_sha256"] = _canonical_json_sha256(observation)
    validate_finalized_continuation_stage_observation(
        "evolved_continuation", observation)
    return observation


def _load_c_converter():
    """Load strict-C's ``convert_to_jsonl`` with strict-C's ``src`` active.

    strict_c_pipeline and english_meaning_pipeline both ship a top-level package
    named ``src``; converter.py does ``from src.verification.engine import ...``,
    so strict-C's root must be the active source root. Evict any cached ``src*``
    first (mirrors dual_audit._activate_pipeline) so the import can't bind to a
    different factory's ``src``. Deferred out of module scope: importing this
    module must stay side-effect free (a top-level load crashed the whole
    entry point at import with ``ModuleNotFoundError: No module named 'src'``).
    """
    activate_src_root("strict_c_pipeline")
    converter_module = importlib.import_module("src.generation.converter")
    return converter_module.convert_to_jsonl


def _load_c_preference_converter():
    """Load strict-C's contrastive-negative preference converter.

    This is intentionally separate from the generic harvested preference logs:
    the recovered Axis-B training result only held when ``rejected`` was real
    gated buggy code for the same prompt/thought, not arbitrary retry text.
    """
    activate_src_root("strict_c_pipeline")
    converter_module = importlib.import_module("src.generation.converter")
    return converter_module.convert_negatives_to_preference_jsonl


def _load_english_converter():
    """Load English's ``convert_english_to_jsonl`` with English's ``src`` active.

    Evict any cached ``src*`` first so this import can't bind to the strict-C
    ``src`` activated by :func:`_load_c_converter` (the two ``src`` packages
    cannot be co-resident).
    """
    activate_src_root("english_meaning_pipeline")
    converter_module = importlib.import_module("src.generation.converter")
    return converter_module.convert_english_to_jsonl


def _refuse_checkpoint_overwrite(path: str, overwrite: bool) -> None:
    """Guard named GEM artifacts from accidental clobber."""
    if os.path.exists(path) and not overwrite:
        raise SystemExit(
            f"ERROR: output checkpoint already exists at {path}. Refusing to "
            f"overwrite another GEM artifact; pass --overwrite to replace it "
            f"intentionally, or choose a different --out path.")


def materialize_strict_c_valid_over_invalid_pairs(
    input_path: str,
    output_path: str,
    *,
    require_verification: bool = True,
) -> bool:
    """Render strict-C negatives into the default valid-over-invalid DPO file.

    The output is a dedicated file, not the generic ``preference_pairs.jsonl``.
    That keeps the recovered Axis-B signal separate from legacy self-correction
    logs while still reusing the strict-C converter's gates:
    same prompt/thought, real buggy rejected code, verified_admitted=False, and
    over-budget drop.
    """
    if not os.path.exists(input_path):
        print(f"Strict-C evolved dataset not found at {input_path}; "
              f"skipping valid-over-invalid preference materialization.")
        return False
    convert_preferences = _load_c_preference_converter()
    n_pairs = convert_preferences(
        input_path,
        output_path,
        require_verification=require_verification,
    )
    print(f"Materialized {n_pairs} strict-C valid-over-invalid preference pairs -> {output_path}")
    return True


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_prebuilt_axis_b_manifest(
    manifest_handle: TextIO,
    *,
    preference_sha256: str,
    pair_count: int,
    tokenizer_sha256: str,
    token_budget: int,
    preference_pairs: list[dict],
    tokenizer: ReasoningTokenizer,
) -> dict:
    """Validate a held Axis-B manifest and its current generator bindings."""
    manifest = strict_json_loads(
        manifest_handle.read(), label="Axis-B manifest")
    if not isinstance(manifest, dict):
        raise ValueError("Axis-B manifest must be a schema-v3 object")
    scope = manifest.get("scope")
    if not isinstance(scope, dict):
        raise ValueError("Axis-B manifest has no requested-task scope")
    tasks = axis_b_scope_tasks(scope)
    validate_manifest_authority(manifest, tasks)
    if manifest.get("output_sha256") != preference_sha256:
        raise ValueError("Axis-B manifest output digest does not match preference JSONL")
    if manifest.get("pair_count") != pair_count:
        raise ValueError("Axis-B manifest pair count does not match preference JSONL")
    if manifest.get("generator_skips") != {}:
        raise ValueError("Axis-B manifest records generator skips")
    accepted_provenance = manifest.get("accepted_provenance")
    if not isinstance(accepted_provenance, list) or (
            len(accepted_provenance) != pair_count):
        raise ValueError("Axis-B manifest accepted provenance does not match pairs")
    provenance_identities = set()
    for index, row in enumerate(accepted_provenance, start=1):
        if not isinstance(row, dict) or set(row) != {"topic", "idx", "tier", "mode"}:
            raise ValueError(f"Axis-B manifest provenance row {index} is malformed")
        topic, sample_index, tier, mode = (
            row["topic"], row["idx"], row["tier"], row["mode"])
        if (not all(isinstance(value, int) and not isinstance(value, bool)
                    and value >= 0 for value in (topic, sample_index, tier))
                or not isinstance(mode, str) or not mode):
            raise ValueError(f"Axis-B manifest provenance row {index} is malformed")
        identity = (topic, sample_index, tier, mode)
        if identity in provenance_identities:
            raise ValueError("Axis-B manifest accepted provenance is duplicated")
        provenance_identities.add(identity)
    budget_binding = manifest.get("token_budget_binding")
    if not isinstance(budget_binding, dict):
        raise ValueError("Axis-B manifest has no token-budget binding")
    if budget_binding.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("Axis-B manifest tokenizer digest is stale")
    if budget_binding.get("max_tokens") != token_budget:
        raise ValueError("Axis-B manifest token budget does not match continuation")
    if budget_binding.get("headroom") != 32 or (
            budget_binding.get("seq_len") != token_budget + 32):
        raise ValueError("Axis-B manifest sequence budget is malformed")
    if budget_binding.get("counting") != (
            "ReasoningTokenizer.encode(prompt)+encode(response)"):
        raise ValueError("Axis-B manifest token-counting method is invalid")
    largest = 0
    for index, pair in enumerate(preference_pairs, start=1):
        values = tuple(pair.get(key) for key in ("prompt", "chosen", "rejected"))
        if not all(isinstance(value, str) for value in values):
            raise ValueError(f"Axis-B preference pair {index} is malformed")
        prompt_value, chosen_value, rejected_value = values
        assert isinstance(prompt_value, str)
        assert isinstance(chosen_value, str)
        assert isinstance(rejected_value, str)
        pair_max = max(
            len(tokenizer.encode(prompt_value)) + len(tokenizer.encode(chosen_value)),
            len(tokenizer.encode(prompt_value)) + len(tokenizer.encode(rejected_value)),
        )
        if pair_max > token_budget:
            raise ValueError(
                f"Axis-B preference pair {index} exceeds exact token budget")
        largest = max(largest, pair_max)
    if budget_binding.get("max_accepted_tokens") != largest:
        raise ValueError("Axis-B manifest maximum accepted token count is stale")
    bindings = manifest.get("source_bindings")
    if not isinstance(bindings, dict):
        raise ValueError("Axis-B manifest has no source bindings")
    accepted_tasks = {
        (int(row["topic"]), int(row["idx"]), int(row["tier"]))
        for row in accepted_provenance
    }
    if not accepted_tasks <= set(tasks):
        raise ValueError("Axis-B manifest accepted provenance escapes requested scope")
    validate_axis_b_source_bindings(
        REPO_ROOT,
        (topic for topic, _idx, _tier in tasks),
        bindings,
    )
    return manifest


def _append_nonempty_jsonl(
    source: TextIO | str | os.PathLike[str],
    out_handle: TextIO,
    label: str,
) -> int:
    """Append nonempty rows from a path or caller-owned held stream."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, "r", encoding="utf-8") as source_handle:
            return _append_nonempty_jsonl(source_handle, out_handle, label)
    rows = 0
    for line in source:
        if not line.strip():
            continue
        out_handle.write(line)
        rows += 1
    if rows <= 0:
        raise SystemExit(
            f"ERROR: {label} evolved converter emitted 0 rows; "
            "refusing to train a partial final evolved checkpoint.")
    return rows


def _validate_preference_reasoning_format(
    pairs,
    reasoning_format,
    *,
    source_label,
) -> None:
    """Require DPO chosen and rejected targets to match the base checkpoint."""
    for index, pair in enumerate(pairs, start=1):
        if isinstance(pair, Mapping) and "reasoning_format" in pair:
            declared = pair["reasoning_format"]
            if not isinstance(declared, str) or declared != reasoning_format:
                raise ValueError(
                    f"{source_label}: pair {index} reasoning_format={declared!r} "
                    f"conflicts with checkpoint reasoning_format={reasoning_format!r}")
        for field in ("chosen", "rejected"):
            try:
                validate_reasoning_response_for_format(
                    pair[field], reasoning_format)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{source_label}: pair {index} {field} format mismatch: "
                    f"{exc}") from exc


def main():
    ap = argparse.ArgumentParser(description="Phase 3: evolved (C+English) synthetic weights training.")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="Admit corpus rows that carry NO verification marker on trust (legacy/unmarked "
                         "corpus). Default is fail-closed: unmarked rows are REJECTED (CONVDEFAULT).")
    # Bound upstream metadata is authoritative; explicit flags are conflict
    # checks, or the required contract for an unbound legacy checkpoint.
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
                    help="Input Phase-2 checkpoint to continue from.")
    ap.add_argument("--out", default=DEFAULT_OUTPUT_WEIGHTS,
                    help="Output evolved checkpoint. Refuses to overwrite unless --overwrite is passed.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow replacing an existing --out checkpoint intentionally.")
    ap.add_argument("--strict-c-valid-over-invalid-pairs",
                    default=DEFAULT_STRICT_C_VALID_OVER_INVALID_PAIRS,
                    help="Dedicated Axis-B preference JSONL generated from strict-C negatives. "
                         "This is the default DPO source.")
    preference_group = ap.add_mutually_exclusive_group()
    preference_group.add_argument("--use-prebuilt-strict-c-valid-over-invalid", action="store_true",
                    help="Consume the dedicated Axis-B JSONL instead of rebuilding it from "
                         "--c-evolved. Requires a matching schema-v2 manifest and current "
                         "generator source digests.")
    preference_group.add_argument("--skip-default-preference-refinement", action="store_true",
                    help="Explicit Phase-5 control arm: perform evolved SFT without the default "
                         "preference refinement. Extra preference inputs are forbidden.")
    ap.add_argument("--strict-c-valid-over-invalid-manifest",
                    default=DEFAULT_STRICT_C_VALID_OVER_INVALID_MANIFEST,
                    help="Manifest binding the prebuilt Axis-B JSONL and generator sources.")
    ap.add_argument("--extra-preference-pairs", action="append", default=[],
                    help="Additional preference-pair JSONL to train on. Use this to opt into legacy "
                         "self-correction or English preference logs explicitly.")
    ap.add_argument("--tokenizer", default="gem_pipeline/artifacts/tokenizer.think-v1.json",
                    help="Tokenizer artifact matching the base checkpoint.")
    ap.add_argument("--c-evolved", default=DEFAULT_STRICT_C_EVOLVED,
                    help="Input strict-C evolved dataset JSON.")
    ap.add_argument("--eng-evolved", default=DEFAULT_ENGLISH_EVOLVED,
                    help="Input English evolved dataset JSON.")
    ap.add_argument("--seed", type=int, default=0,
                    help="Nonnegative PyTorch seed bound into continuation metadata.")
    ap.add_argument("--deterministic", action="store_true",
                    help="Require deterministic PyTorch/CUDA math for paired experiments. "
                         "Requires CUBLAS_WORKSPACE_CONFIG=:4096:8.")
    args = ap.parse_args()
    args.out = require_canonical_checkpoint_pair_namespace(args.out)
    try:
        training_seed = _require_torch_seed(args.seed)
    except ValueError as exc:
        ap.error(str(exc))
    if args.skip_default_preference_refinement and args.extra_preference_pairs:
        ap.error("--skip-default-preference-refinement forbids --extra-preference-pairs")
    if args.deterministic:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            ap.error("--deterministic requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    _refuse_checkpoint_overwrite(args.out, args.overwrite)

    # A continuation run reads and publishes several files in one transaction.
    # Reject every cross-role alias before a converter can truncate a source or
    # a repeated preference path can silently double-weight the same pairs.
    alias_roles = [
        ("base checkpoint", args.base_weights),
        ("base checkpoint sidecar", training_state_path(args.base_weights)),
        ("tokenizer", args.tokenizer),
        ("strict-C evolved source", args.c_evolved),
        ("English evolved source", args.eng_evolved),
        ("strict-C evolved JSONL", DEFAULT_STRICT_C_EVOLVED_JSONL),
        ("English evolved JSONL", DEFAULT_ENGLISH_EVOLVED_JSONL),
        ("combined evolved JSONL", DEFAULT_COMBINED_EVOLVED_JSONL),
        ("output checkpoint", args.out),
        ("output checkpoint sidecar", training_state_path(args.out)),
    ]
    if not args.skip_default_preference_refinement:
        alias_roles.append((
            "default preference JSONL", args.strict_c_valid_over_invalid_pairs))
    if args.use_prebuilt_strict_c_valid_over_invalid:
        alias_roles.append((
            "default preference manifest",
            args.strict_c_valid_over_invalid_manifest,
        ))
    alias_roles.extend(
        (f"extra preference JSONL {index}", path)
        for index, path in enumerate(args.extra_preference_pairs, start=1)
    )
    reject_path_aliases(alias_roles)

    c_evolved = args.c_evolved
    eng_evolved = args.eng_evolved
    missing_evolved = [
        path for path in (c_evolved, eng_evolved) if not os.path.exists(path)
    ]
    if missing_evolved:
        raise SystemExit(
            "ERROR: final evolved training requires both strict-C and English "
            f"evolved sources; missing={missing_evolved}.")
    missing_extra_preferences = [
        path for path in args.extra_preference_pairs
        if not os.path.exists(path)
    ]
    if missing_extra_preferences:
        raise SystemExit(
            "ERROR: explicitly requested preference JSONL input(s) are "
            f"missing: {missing_extra_preferences}.")
    if args.use_prebuilt_strict_c_valid_over_invalid:
        missing_prebuilt = [path for path in (
            args.strict_c_valid_over_invalid_pairs,
            args.strict_c_valid_over_invalid_manifest,
        ) if not os.path.exists(path)]
        if missing_prebuilt:
            raise SystemExit(
                "ERROR: prebuilt Axis-B input requires JSONL and manifest; "
                f"missing={missing_prebuilt}.")

    # CONVDEFAULT (c-strict MED-1): fail-closed BY DEFAULT. Convert both factories with
    # require_verification=True unless the operator explicitly opts out with --allow-unverified.
    require_verification = not args.allow_unverified

    print("Starting Phase 3: Evolved Synthetic Weights Training...")

    torch.manual_seed(training_seed)
    cuda_seed_all = torch.cuda.is_available()
    if cuda_seed_all:
        torch.cuda.manual_seed_all(training_seed)

    base_weights = args.base_weights
    if not os.path.exists(base_weights):
        print(f"Error: Base weights not found at {base_weights}. "
              f"Run train_english_meaning.py first.")
        sys.exit(1)

    try:
        with load_checkpoint_consumer_bundle(
            base_weights,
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
            expected_stage="english_continuation",
            require_parent_lineage=True,
        ) as bundle:
            architecture = dict(bundle.architecture)
            snapshot = bundle.snapshot
            if snapshot.tokenizer_sha256 is None:
                raise CheckpointMetadataError(
                    "evolved continuation bundle lost its tokenizer snapshot")
            if snapshot.checkpoint_sha256 is None:
                raise CheckpointMetadataError(
                    "evolved continuation bundle lost its checkpoint snapshot")
            if snapshot.sidecar_sha256 is None:
                raise CheckpointMetadataError(
                    "evolved continuation bundle lost its sidecar digest")
            source_run_config = (
                dict(snapshot.run_config)
                if snapshot.run_config is not None
                else None
            )
            reasoning_format = reasoning_format_from_run_config(
                snapshot.run_config)
            base_checkpoint_sha256 = snapshot.checkpoint_sha256
            base_checkpoint_training_state_sha256 = snapshot.sidecar_sha256
            expected_parent_lineage = CheckpointParentLineage(
                checkpoint_path=os.path.abspath(base_weights),
                checkpoint_sha256=base_checkpoint_sha256,
                sidecar_sha256=base_checkpoint_training_state_sha256,
            )
            tokenizer_sha256 = snapshot.tokenizer_sha256
            tokenizer = ReasoningTokenizer.from_bytes(
                snapshot.read_tokenizer_bytes(),
                source=f"snapshot of {args.tokenizer}",
            )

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
                config, tokenizer=tokenizer, with_reference=True)
            try:
                trainer.model.load_state_dict(bundle.state)
            except RuntimeError as exc:
                raise SystemExit(
                    f"Checkpoint {base_weights} does not match this stage's "
                    f"model (d_model={config.d_model}, "
                    f"num_heads={config.num_heads}, seq_len={config.seq_len}, "
                    f"use_moe={config.use_moe}, vocab={config.vocab_size}). "
                    f"The checkpoint architecture "
                    f"(d_model/num_heads/seq_len/n_layers/MoE) must match; "
                    f"regenerate the chain with the current architecture "
                    f"(train_synthetic_weights -> run_grpo_reinforcement -> "
                    f"train_english_meaning -> train_evolved_weights). "
                    f"Underlying error: {exc}") from exc
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Loaded base model weights from {base_weights}")

    # Prepare datasets
    combined_jsonl = DEFAULT_COMBINED_EVOLVED_JSONL

    # Hold every source generation, converted component, combined corpus, and
    # preference input until the new checkpoint and its sidecar are published.
    # Training consumes descriptor-backed streams only; it never reopens a live
    # corpus path after validation.
    with ExitStack() as input_stack:
        print("Processing evolved C data...")
        convert_c = _load_c_converter()
        c_inputs = input_stack.enter_context(snapshot_converted_jsonl(
            c_evolved,
            DEFAULT_STRICT_C_EVOLVED_JSONL,
            convert_c,
            source_label="strict-C evolved source",
            output_label="strict-C evolved JSONL",
            converter_kwargs={"require_verification": require_verification},
        ))

        # Loaded after C: source-root activation evicts strict-C's cached src.
        print("Processing evolved English data...")
        convert_eng = _load_english_converter()
        english_inputs = input_stack.enter_context(snapshot_converted_jsonl(
            eng_evolved,
            DEFAULT_ENGLISH_EVOLVED_JSONL,
            convert_eng,
            source_label="English evolved source",
            output_label="English evolved JSONL",
            converter_kwargs={"require_verification": require_verification},
        ))

        os.makedirs(os.path.dirname(combined_jsonl) or ".", exist_ok=True)
        with private_build_path(
                combined_jsonl, filename="evolved_combined.jsonl") as private_combined:
            with open(private_combined, "x", encoding="utf-8") as combined_out:
                with c_inputs.converted.open_text() as c_jsonl:
                    c_rows = _append_nonempty_jsonl(
                        c_jsonl, combined_out, "strict-C")
                with english_inputs.converted.open_text() as english_jsonl:
                    english_rows = _append_nonempty_jsonl(
                        english_jsonl, combined_out, "English")
            combined_snapshot = input_stack.enter_context(
                publish_private_regular_file(
                    private_combined,
                    combined_jsonl,
                    label="combined evolved JSONL",
                ))
        combined_rows = c_rows + english_rows

        # Either build from the held evolved source or consume an independently
        # admitted, manifest-bound fan-out corpus. Never silently overwrite the
        # latter with a negative-free evolved conversion.
        default_preference_manifest_snapshot = None
        if args.skip_default_preference_refinement:
            default_preference_snapshot = None
        elif args.use_prebuilt_strict_c_valid_over_invalid:
            default_preference_snapshot = input_stack.enter_context(
                snapshot_regular_file(
                    args.strict_c_valid_over_invalid_pairs,
                    label="prebuilt default preference JSONL"))
            default_preference_manifest_snapshot = input_stack.enter_context(
                snapshot_regular_file(
                    args.strict_c_valid_over_invalid_manifest,
                    label="prebuilt default preference manifest"))
        else:
            default_preference_snapshot = input_stack.enter_context(
                convert_snapshot_to_jsonl(
                    c_inputs.source,
                    args.strict_c_valid_over_invalid_pairs,
                    materialize_strict_c_valid_over_invalid_pairs,
                    output_label="default preference JSONL",
                    converter_kwargs={
                        "require_verification": require_verification,
                    },
                ))
        preference_snapshots = []
        if default_preference_snapshot is not None:
            preference_snapshots.append((
                "default", args.strict_c_valid_over_invalid_pairs,
                default_preference_snapshot))
        for index, path in enumerate(args.extra_preference_pairs, start=1):
            preference_snapshots.append((
                "extra",
                path,
                input_stack.enter_context(snapshot_regular_file(
                    path, label=f"extra preference JSONL {index}")),
            ))
        preference_digests = {}
        for role, path, preference_snapshot in preference_snapshots:
            prebuilt_manifest_sha256 = None
            prior = preference_digests.get(preference_snapshot.sha256)
            if prior is not None:
                raise CheckpointMetadataError(
                    "preference inputs must contain distinct bytes; "
                    f"{path} duplicates {prior}")
            preference_digests[preference_snapshot.sha256] = path

        # Parse explicit inputs before the expensive SFT pass. A missing,
        # empty, or malformed operator-selected file must fail immediately,
        # not after spending a full continuation epoch.
        preference_pairs = []
        preference_inputs = []
        for role, path, preference_snapshot in preference_snapshots:
            with preference_snapshot.open_text() as preference_handle:
                try:
                    accepted = load_preference_pairs(
                        preference_handle,
                        reject_invalid=True,
                    )
                except ValueError as exc:
                    raise SystemExit(
                        "ERROR: preference input is "
                        f"invalid: {path}: {exc}") from exc
            if role == "extra" and not accepted:
                raise SystemExit(
                    "ERROR: explicitly requested preference input emitted 0 "
                    f"accepted pairs: {path}")
            prebuilt_manifest = None
            if role == "default" and default_preference_manifest_snapshot is not None:
                with default_preference_manifest_snapshot.open_text() as manifest_handle:
                    try:
                        prebuilt_manifest = _validate_prebuilt_axis_b_manifest(
                            manifest_handle,
                            preference_sha256=preference_snapshot.sha256,
                            pair_count=len(accepted),
                            tokenizer_sha256=tokenizer_sha256,
                            token_budget=config.seq_len - 32,
                            preference_pairs=accepted,
                            tokenizer=tokenizer,
                        )
                    except ValueError as exc:
                        raise SystemExit(
                            f"ERROR: prebuilt Axis-B manifest is invalid: {exc}") from exc
                prebuilt_manifest_sha256 = default_preference_manifest_snapshot.sha256
            try:
                _validate_preference_reasoning_format(
                    accepted,
                    reasoning_format,
                    source_label=path,
                )
            except ValueError as exc:
                raise SystemExit(
                    f"ERROR: preference input is invalid: {exc}") from exc
            preference_pairs.extend(accepted)
            preference_inputs.append({
                "role": role,
                "path": os.path.abspath(path),
                "sha256": preference_snapshot.sha256,
                "pairs": len(accepted),
                **({
                    "manifest_path": os.path.abspath(
                        args.strict_c_valid_over_invalid_manifest),
                    "manifest_sha256": prebuilt_manifest_sha256,
                    "manifest_schema_version": prebuilt_manifest["schema_version"],
                } if (prebuilt_manifest is not None
                      and prebuilt_manifest_sha256 is not None) else {}),
            })

        default_preference_posture = (
            "omitted_phase5_control"
            if args.skip_default_preference_refinement
            else (
                "prebuilt_manifest_bound"
                if args.use_prebuilt_strict_c_valid_over_invalid
                else "materialized_from_evolved_source"
            )
        )
        if (
            default_preference_posture != "omitted_phase5_control"
            and not preference_pairs
        ):
            raise SystemExit(
                "ERROR: evolved preference treatment requires at least one "
                "accepted pair; use --skip-default-preference-refinement for "
                "the explicit zero-refinement Phase-5 control.")
        validate_evolved_preference_posture(
            _normalize_preference_inputs(preference_inputs),
            default_preference_posture,
        )

        print("Executing SFT-GO Phase on Evolved data...")
        try:
            with combined_snapshot.open_text() as combined_handle:
                validated_combined_rows = validate_training_jsonl_reasoning_format(
                    combined_handle,
                    reasoning_format,
                    source_label=combined_jsonl,
                )
        except ValueError as exc:
            raise SystemExit(
                f"ERROR: invalid evolved training JSONL: {exc}") from exc
        if validated_combined_rows != combined_rows:
            raise SystemExit(
                "ERROR: validated evolved row count does not match the exact "
                f"component append count: validated={validated_combined_rows}, "
                f"components={combined_rows}.")
        with combined_snapshot.open_text() as combined_handle:
            history = trainer.run_synthetic_sft(
                combined_handle,
                seq_len=config.seq_len,
                alpha_diff=SFT_ALPHA_DIFF,
                batch_size=SFT_BATCH_SIZE,
                allow_truncation=SFT_ALLOW_TRUNCATION,
                shuffle_seed=SFT_SHUFFLE_SEED,
                learning_rate=SFT_LEARNING_RATE,
                group_alpha=SFT_GROUP_ALPHA,
                num_groups=SFT_NUM_GROUPS,
                doxastele_alpha=SFT_DOXASTELE_ALPHA,
                sync_metrics=SFT_SYNC_METRICS,
                gradient_clip_norm=SFT_GRADIENT_CLIP_NORM,
            )

        checkpoint_path = args.out
        if not history:
            sys.exit(
                "ERROR: training produced 0 batches/metrics. Refusing to save "
                f"an untrained checkpoint to {checkpoint_path}: a no-data run "
                "must not yield an artifact indistinguishable from a trained "
                "milestone or exit 0 to downstream automation.")
        sft_update_observations = _normalize_evolved_updates(
            history, phase="sft")

        refinement_history = []
        if preference_pairs:
            print(
                f"Refining on {len(preference_pairs)} valid-over-invalid/explicit "
                "preference pairs (DPO/ORPO)...")
            # DPO's reference must be the loaded + evolved-SFT policy.
            trainer.sync_reference_model()
            refinement_history = trainer.synthetic_sft_refinement_phase(
                preference_pairs,
                seq_len=config.seq_len,
                alpha_diff=REFINEMENT_ALPHA_DIFF,
                shuffle_seed=REFINEMENT_SHUFFLE_SEED,
                dpo_beta=REFINEMENT_DPO_BETA,
                dpo_label_smoothing=REFINEMENT_DPO_LABEL_SMOOTHING,
                muon_learning_rate=REFINEMENT_MUON_LEARNING_RATE,
                muon_momentum=REFINEMENT_MUON_MOMENTUM,
                muon_nesterov=REFINEMENT_MUON_NESTEROV,
                muon_ns_steps=REFINEMENT_MUON_NS_STEPS,
                muon_weight_decay=REFINEMENT_MUON_WEIGHT_DECAY,
                soap_learning_rate=REFINEMENT_SOAP_LEARNING_RATE,
                soap_betas=REFINEMENT_SOAP_BETAS,
                soap_eps=REFINEMENT_SOAP_EPS,
                soap_weight_decay=REFINEMENT_SOAP_WEIGHT_DECAY,
                soap_precondition_freq=REFINEMENT_SOAP_PRECONDITION_FREQ,
                soap_max_precondition_dim=(
                    REFINEMENT_SOAP_MAX_PRECONDITION_DIM),
                gradient_clip_norm=REFINEMENT_GRADIENT_CLIP_NORM,
            )
            if not refinement_history:
                raise SystemExit(
                    "ERROR: preference inputs contained accepted pairs but "
                    "refinement produced 0 updates; refusing to publish a "
                    "checkpoint falsely presented as preference-refined.")
        refinement_update_observations = (
            _normalize_evolved_updates(
                refinement_history,
                phase="refinement",
                expected_objective="dpo",
            )
            if refinement_history
            else []
        )

        source_inputs = [
            {
                "role": "strict_c",
                "path": os.path.abspath(c_evolved),
                "sha256": c_inputs.source.sha256,
            },
            {
                "role": "english",
                "path": os.path.abspath(eng_evolved),
                "sha256": english_inputs.source.sha256,
            },
        ]
        component_jsonl = [
            {
                "role": "strict_c",
                "path": os.path.abspath(DEFAULT_STRICT_C_EVOLVED_JSONL),
                "sha256": c_inputs.converted.sha256,
                "rows": c_rows,
            },
            {
                "role": "english",
                "path": os.path.abspath(DEFAULT_ENGLISH_EVOLVED_JSONL),
                "sha256": english_inputs.converted.sha256,
                "rows": english_rows,
            },
        ]
        prepared_observation = _prepare_evolved_stage_observation(
            sft_updates=sft_update_observations,
            refinement_updates=refinement_update_observations,
            seed=training_seed,
            seq_len=config.seq_len,
            device=trainer.device,
            cuda_seed_all=cuda_seed_all,
            requested_deterministic=args.deterministic,
            cublas_workspace_config=os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG"),
            reasoning_format=reasoning_format,
            require_verification=require_verification,
            parent_checkpoint_sha256=base_checkpoint_sha256,
            parent_sidecar_sha256=base_checkpoint_training_state_sha256,
            tokenizer_sha256=tokenizer_sha256,
            strict_c_source_sha256=c_inputs.source.sha256,
            strict_c_jsonl_sha256=c_inputs.converted.sha256,
            strict_c_rows=c_rows,
            english_source_sha256=english_inputs.source.sha256,
            english_jsonl_sha256=english_inputs.converted.sha256,
            english_rows=english_rows,
            combined_jsonl_sha256=combined_snapshot.sha256,
            combined_rows=combined_rows,
            preference_inputs=preference_inputs,
            preference_pair_count=len(preference_pairs),
            default_preference_posture=default_preference_posture,
        )
        current_run_config = dict(source_run_config or {})
        current_run_config.pop("evolved_continuation_observation", None)
        current_run_config.pop(
            "evolved_continuation_observation_sha256", None)
        # The immediate parent is English continuation, whose singular source
        # fields do not describe this two-source evolved stage.
        current_run_config.pop("dataset_json", None)
        current_run_config.pop("dataset_json_sha256", None)
        for field in EVOLVED_REFINEMENT_RUN_CONFIG_FIELDS:
            current_run_config.pop(field, None)
        current_run_config.update({
            "mode": "scratch",
            "base_checkpoint": os.path.abspath(base_weights),
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "base_checkpoint_training_state_sha256": (
                base_checkpoint_training_state_sha256),
            "tokenizer": os.path.abspath(args.tokenizer),
            "reasoning_format": reasoning_format,
            "jsonl": os.path.abspath(combined_jsonl),
            "jsonl_sha256": combined_snapshot.sha256,
            "jsonl_rows": combined_rows,
            "source_inputs": source_inputs,
            "component_jsonl": component_jsonl,
            "preference_inputs": preference_inputs,
            "preference_pair_count": len(preference_pairs),
            "preference_update_count": len(refinement_history),
            "default_preference_posture": default_preference_posture,
            "training_seed": training_seed,
            "device": str(trainer.device),
            "cuda_seed_all": cuda_seed_all,
            "deterministic_algorithms": args.deterministic,
            "cublas_workspace_config": os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(
                torch.backends.cudnn.deterministic),
            "require_verification": require_verification,
            "epochs": SFT_EPOCHS,
            "batch_size": SFT_BATCH_SIZE,
            "alpha_diff": SFT_ALPHA_DIFF,
            "lr": SFT_LEARNING_RATE,
            "allow_truncation": SFT_ALLOW_TRUNCATION,
            "shuffle_seed": SFT_SHUFFLE_SEED,
        })
        if prepared_observation["refinement"]["enabled"]:
            current_run_config.update({
                "refinement_seq_len": int(config.seq_len),
                "refinement_objective": "dpo",
                "refinement_beta": REFINEMENT_DPO_BETA,
                "refinement_alpha_diff": REFINEMENT_ALPHA_DIFF,
                "refinement_shuffle_seed": REFINEMENT_SHUFFLE_SEED,
            })
        expected_run_config = architecture_run_config(
            architecture,
            source_run_config=current_run_config,
            stage="evolved_continuation",
            vocab_size=tokenizer.vocab_size,
            tokenizer_sha256=tokenizer_sha256,
        )

        held_snapshots = [
            c_inputs.source,
            c_inputs.converted,
            english_inputs.source,
            english_inputs.converted,
            combined_snapshot,
            *(snapshot for _, _, snapshot in preference_snapshots),
            *(
                [default_preference_manifest_snapshot]
                if default_preference_manifest_snapshot is not None
                else []
            ),
        ]
        for held in held_snapshots:
            held.assert_unchanged()

        print("Evolved training successful.")
        print_metrics("Final Evolved SFT Batch", history[-1])
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        _assert_finite_checkpoint(trainer.model, checkpoint_path)

        def write_staged_sidecar(
                staged_checkpoint: str, checkpoint_sha256: str) -> str:
            evolved_stage_observation = (
                _finalize_evolved_stage_observation(
                    prepared_observation, checkpoint_sha256)
            )
            staged_run_config = dict(current_run_config)
            staged_run_config.update({
                "evolved_continuation_observation": (
                    evolved_stage_observation),
                "evolved_continuation_observation_sha256": (
                    evolved_stage_observation["observation_sha256"]),
            })
            return save_metadata_sidecar(
                staged_checkpoint,
                architecture_run_config(
                    architecture,
                    source_run_config=staged_run_config,
                    stage="evolved_continuation",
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
                    expected_stage="evolved_continuation",
                    expected_reasoning_format=reasoning_format,
                    expected_tokenizer_sha256=tokenizer_sha256,
                    expected_architecture=architecture,
                    expected_vocab_size=tokenizer.vocab_size,
                    expected_parent_lineage=expected_parent_lineage,
                    expected_continuation_observation=prepared_observation,
                    expected_run_config=expected_run_config,
                )
            )
            for held in held_snapshots:
                held.assert_unchanged()
            _assert_final_published_checkpoint_pair_matches(
                checkpoint_path,
                sidecar,
                checkpoint_sha256=checkpoint_sha256,
                sidecar_sha256=sidecar_sha256,
            )
        print(f"Evolved model weights saved to {checkpoint_path}")
        print(f"Evolved architecture metadata saved to {sidecar}")

if __name__ == "__main__":
    main()

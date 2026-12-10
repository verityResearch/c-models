"""Validate one exact sequential training-checkpoint chain."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import ExitStack
import hashlib
import json
import os
from os import PathLike
import pickle
import sys
from typing import Any

import torch

try:
    from .checkpoint_sidecar_validation import validate_stage_sidecar_payload
    from .checkpoint_metadata import (
        ARCHITECTURE_FIELDS,
        MODEL_STATE_CLASS,
        MODEL_CONFIG_VERSION,
        MODEL_CONFIG_VERSION_FIELD,
        SEQUENTIAL_CHECKPOINT_STAGES,
        CheckpointBundleSnapshot,
        CheckpointMetadataError,
        RegularFileSnapshot,
        architecture_run_config,
        require_checkpoint_parent_lineage,
        require_checkpoint_stage,
        snapshot_checkpoint_bundle,
        snapshot_regular_file,
        validate_checkpoint_model_state_schema,
        validate_checkpoint_model_state_values,
        validate_checkpoint_reasoning_format,
        validate_checkpoint_vocab_size,
        validate_checkpoint_tokenizer_bytes,
    )
    from .main import TinyLanguageModel
    from .grpo_parameter_transition import (
        canonical_grpo_parameter_state_transition,
    )
    from .stage_observation_validation import validate_stage_observation
    from .tokenizer import ReasoningTokenizer
    from .train_tokenizer import (
        CANONICAL_TOKENIZER_DERIVATION,
        MAX_CANONICAL_MANIFEST_BYTES,
        MAX_CANONICAL_SOURCE_BYTES,
        count_canonical_manifest_source_rows,
        iter_canonical_tokenizer_training_rows,
        read_canonical_tokenizer_manifest,
        validate_canonical_tokenizer_manifest,
    )
except ImportError:  # Direct script execution from the repository root.
    from checkpoint_sidecar_validation import validate_stage_sidecar_payload
    from checkpoint_metadata import (
        ARCHITECTURE_FIELDS,
        MODEL_STATE_CLASS,
        MODEL_CONFIG_VERSION,
        MODEL_CONFIG_VERSION_FIELD,
        SEQUENTIAL_CHECKPOINT_STAGES,
        CheckpointBundleSnapshot,
        CheckpointMetadataError,
        RegularFileSnapshot,
        architecture_run_config,
        require_checkpoint_parent_lineage,
        require_checkpoint_stage,
        snapshot_checkpoint_bundle,
        snapshot_regular_file,
        validate_checkpoint_model_state_schema,
        validate_checkpoint_model_state_values,
        validate_checkpoint_reasoning_format,
        validate_checkpoint_vocab_size,
        validate_checkpoint_tokenizer_bytes,
    )
    from main import TinyLanguageModel
    from grpo_parameter_transition import (
        canonical_grpo_parameter_state_transition,
    )
    from stage_observation_validation import validate_stage_observation
    from tokenizer import ReasoningTokenizer
    from train_tokenizer import (
        CANONICAL_TOKENIZER_DERIVATION,
        MAX_CANONICAL_MANIFEST_BYTES,
        MAX_CANONICAL_SOURCE_BYTES,
        count_canonical_manifest_source_rows,
        iter_canonical_tokenizer_training_rows,
        read_canonical_tokenizer_manifest,
        validate_canonical_tokenizer_manifest,
    )


CHAIN_SCHEMA = "sequential-checkpoint-chain-v35"
MODEL_STATE_SCHEMA = "tiny-language-model-state-v1"


def _ordered_prefix(
    checkpoint_paths: Mapping[str, str | PathLike[str]],
) -> list[tuple[str, str]]:
    if not isinstance(checkpoint_paths, Mapping):
        raise CheckpointMetadataError(
            "checkpoint paths must be a stage-to-path mapping")
    if not 2 <= len(checkpoint_paths) <= len(SEQUENTIAL_CHECKPOINT_STAGES):
        raise CheckpointMetadataError(
            "checkpoint stage set must be a sequential prefix containing "
            "at least milestone1 and grpo")
    expected = SEQUENTIAL_CHECKPOINT_STAGES[:len(checkpoint_paths)]
    if set(checkpoint_paths) != set(expected):
        actual = [repr(stage) for stage in checkpoint_paths]
        raise CheckpointMetadataError(
            f"checkpoint stage set must be the exact sequential prefix "
            f"{list(expected)!r}, got {actual!r}")
    ordered = []
    for stage in expected:
        raw_path = checkpoint_paths[stage]
        try:
            path = os.fspath(raw_path)
        except TypeError as exc:
            raise CheckpointMetadataError(
                f"checkpoint path for {stage!r} must be path-like") from exc
        if not isinstance(path, str):
            raise CheckpointMetadataError(
                f"checkpoint path for {stage!r} must resolve to text")
        if not path or "\x00" in path:
            raise CheckpointMetadataError(
                f"checkpoint path for {stage!r} must be non-empty and "
                "NUL-free")
        ordered.append((stage, path))
    return ordered


def _validated_architecture(
    run_config: Mapping[str, Any],
    *,
    checkpoint_path: str,
) -> dict[str, Any]:
    version = run_config.get(MODEL_CONFIG_VERSION_FIELD)
    if version != MODEL_CONFIG_VERSION:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: sequential checkpoint requires "
            f"{MODEL_CONFIG_VERSION_FIELD}={MODEL_CONFIG_VERSION}, got "
            f"{version!r}")
    missing = [field for field in ARCHITECTURE_FIELDS if field not in run_config]
    if missing:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: checkpoint architecture is missing {missing}")
    normalized = architecture_run_config({
        field: run_config[field] for field in ARCHITECTURE_FIELDS
    })
    return {field: normalized[field] for field in ARCHITECTURE_FIELDS}


def _validated_optional_digest(
    run_config: Mapping[str, Any],
    field: str,
    *,
    checkpoint_path: str,
) -> str | None:
    if field not in run_config:
        return None
    value = run_config[field]
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise CheckpointMetadataError(
            f"{checkpoint_path}: run_config.{field} must be a lowercase "
            f"SHA-256 digest, got {value!r}")
    return value


def _authenticate_tokenizer_manifest(
    snapshot: RegularFileSnapshot,
    *,
    stack: ExitStack,
    expected_sha256: str,
    tokenizer: ReasoningTokenizer,
    tokenizer_bytes: bytes,
    tokenizer_sha256: str,
    tokenizer_source_paths: Mapping[str, str | PathLike[str]] | None,
) -> dict[str, Any]:
    if snapshot.sha256 != expected_sha256:
        raise CheckpointMetadataError(
            "tokenizer manifest SHA-256 mismatch: checkpoint metadata names "
            f"{expected_sha256}, but held manifest bytes are "
            f"{snapshot.sha256}")
    source_label = f"held tokenizer manifest {snapshot.source_path}"
    try:
        with snapshot.open_binary() as handle:
            manifest_bytes = read_canonical_tokenizer_manifest(
                handle, source_label=source_label)
        manifest = validate_canonical_tokenizer_manifest(
            manifest_bytes,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            source_label=source_label,
        )
    except (TypeError, ValueError) as exc:
        raise CheckpointMetadataError(str(exc)) from exc
    compatible_sources = manifest.get("compatible_sources", [])
    source_artifacts, training_sources = _authenticate_manifest_sources(
        stack,
        manifest,
        tokenizer_source_paths=tokenizer_source_paths,
    )
    tokenizer_derivation = _replay_tokenizer_derivation(
        training_sources,
        manifest=manifest,
        tokenizer_bytes=tokenizer_bytes,
        tokenizer_sha256=tokenizer_sha256,
    )
    return {
        "path": os.path.abspath(snapshot.source_path),
        "sha256": snapshot.sha256,
        "schema_version": manifest["schema_version"],
        "reasoning_format": manifest["reasoning_format"],
        "training_source_count": len(manifest["sources"]),
        "compatible_source_count": len(compatible_sources),
        "source_artifacts": source_artifacts,
        "tokenizer_derivation": tokenizer_derivation,
    }


def _authenticate_manifest_sources(
    stack: ExitStack,
    manifest: Mapping[str, Any],
    *,
    tokenizer_source_paths: Mapping[str, str | PathLike[str]] | None,
) -> tuple[list[dict[str, Any]], list[RegularFileSnapshot]]:
    """Hold and authenticate every source record from one valid manifest."""
    if tokenizer_source_paths is None:
        raise CheckpointMetadataError(
            "tokenizer manifest source inputs are required because the held "
            "manifest records source artifacts")
    if not isinstance(tokenizer_source_paths, Mapping):
        raise CheckpointMetadataError(
            "tokenizer source inputs must map recorded manifest paths to "
            "current replay files")

    supplied: dict[str, str] = {}
    for recorded_path, raw_path in tokenizer_source_paths.items():
        if not isinstance(recorded_path, str) or not recorded_path:
            raise CheckpointMetadataError(
                "tokenizer source labels must be nonempty strings")
        try:
            path = os.fspath(raw_path)
        except TypeError as exc:
            raise CheckpointMetadataError(
                f"tokenizer source input for {recorded_path!r} must be "
                "path-like") from exc
        if not isinstance(path, str) or not path or "\x00" in path:
            raise CheckpointMetadataError(
                f"tokenizer source input for {recorded_path!r} must resolve "
                "to nonempty NUL-free text")
        supplied[recorded_path] = path

    records: list[tuple[str, int, Mapping[str, Any]]] = []
    for group_name in ("sources", "compatible_sources"):
        for index, record in enumerate(manifest.get(group_name, [])):
            assert isinstance(record, Mapping)
            records.append((group_name, index, record))
    expected_labels = {str(record["path"]) for _, _, record in records}
    supplied_labels = set(supplied)
    if supplied_labels != expected_labels:
        missing = sorted(expected_labels - supplied_labels)
        extra = sorted(supplied_labels - expected_labels)
        raise CheckpointMetadataError(
            "tokenizer source labels must exactly match manifest paths; "
            f"missing={missing!r}, extra={extra!r}")

    evidence: list[dict[str, Any]] = []
    training_sources: list[RegularFileSnapshot] = []
    for group_name, index, record in records:
        recorded_path = str(record["path"])
        source_label = (
            f"tokenizer manifest {group_name}[{index}] {recorded_path!r}")
        source = stack.enter_context(snapshot_regular_file(
            supplied[recorded_path],
            label=source_label,
            max_bytes=MAX_CANONICAL_SOURCE_BYTES,
        ))
        expected_sha256 = str(record["sha256"])
        if source.sha256 != expected_sha256:
            raise CheckpointMetadataError(
                f"{source_label}: source SHA-256 mismatch: manifest records "
                f"{expected_sha256}, but held bytes are {source.sha256}")
        try:
            with source.open_binary() as handle:
                row_count = count_canonical_manifest_source_rows(
                    handle, source_label=source_label)
        except ValueError as exc:
            raise CheckpointMetadataError(str(exc)) from exc
        expected_row_count = int(record["row_count"])
        if row_count != expected_row_count:
            raise CheckpointMetadataError(
                f"{source_label}: row_count mismatch: manifest records "
                f"{expected_row_count}, but held bytes contain {row_count}")
        evidence.append({
            "manifest_group": group_name,
            "manifest_index": index,
            "recorded_path": recorded_path,
            "path": os.path.abspath(source.source_path),
            "sha256": source.sha256,
            "row_count": row_count,
        })
        if group_name == "sources":
            training_sources.append(source)
    return evidence, training_sources


def _replay_tokenizer_derivation(
    training_sources: list[RegularFileSnapshot],
    *,
    manifest: Mapping[str, Any],
    tokenizer_bytes: bytes,
    tokenizer_sha256: str,
) -> dict[str, Any]:
    """Reproduce canonical tokenizer bytes from held training sources."""
    source_records = manifest["sources"]
    if len(training_sources) != len(source_records):
        raise CheckpointMetadataError(
            "tokenizer derivation lost a held manifest training source")

    def corpus():
        for index, (source, record) in enumerate(
            zip(training_sources, source_records, strict=True)
        ):
            recorded_path = str(record["path"])
            source_label = (
                f"tokenizer derivation sources[{index}] "
                f"{recorded_path!r}")
            with source.open_binary() as handle:
                yield from iter_canonical_tokenizer_training_rows(
                    handle, source_label=source_label)

    try:
        replayed = ReasoningTokenizer.train(
            corpus(),
            vocab_size=int(manifest["tokenizer"]["vocab_size"]),
        )
        replayed_bytes = replayed._tk.to_str(pretty=True).encode("utf-8")
    except CheckpointMetadataError:
        raise
    except Exception as exc:
        raise CheckpointMetadataError(
            f"canonical tokenizer derivation failed: {exc}") from exc
    replayed_sha256 = hashlib.sha256(replayed_bytes).hexdigest()
    if replayed_bytes != tokenizer_bytes:
        raise CheckpointMetadataError(
            "held tokenizer is not the exact deterministic derivation of "
            "manifest training sources under "
            f"{CANONICAL_TOKENIZER_DERIVATION}: replayed "
            f"{replayed_sha256}, held {tokenizer_sha256}")
    return {
        "algorithm": CANONICAL_TOKENIZER_DERIVATION,
        "source_group": "sources",
        "source_count": len(training_sources),
        "compatible_sources_consumed": False,
        "vocab_size": replayed.vocab_size,
        "sha256": replayed_sha256,
        "exact_bytes_match": True,
        "historical_process_attested": False,
    }


def _validate_checkpoint_model_state(
    snapshot: CheckpointBundleSnapshot,
    *,
    architecture: Mapping[str, Any],
    vocab_size: int,
    checkpoint_path: str,
) -> tuple[dict[str, Any], TinyLanguageModel]:
    """Safely load and strictly validate one held canonical model state."""
    try:
        with snapshot.open_checkpoint() as checkpoint_handle:
            raw_state = torch.load(
                checkpoint_handle,
                map_location="cpu",
                weights_only=True,
            )
    except (
        EOFError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: could not safely load model state: {exc}"
        ) from exc
    if not isinstance(raw_state, Mapping):
        raise CheckpointMetadataError(
            f"{checkpoint_path}: checkpoint must contain a model "
            "state-dict mapping")
    if any(not isinstance(key, str) for key in raw_state):
        raise CheckpointMetadataError(
            f"{checkpoint_path}: model state-dict keys must all be strings")

    try:
        with torch.device("meta"):
            model = TinyLanguageModel(
                vocab_size=vocab_size,
                **dict(architecture),
            )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: could not construct declared model on the "
            f"meta device: {exc}") from exc
    expected_state = model.state_dict()
    validate_checkpoint_model_state_schema(
        raw_state,
        expected_state,
        checkpoint_path=checkpoint_path,
    )
    validate_checkpoint_model_state_values(
        raw_state,
        checkpoint_path=checkpoint_path,
    )

    schema_rows: list[dict[str, Any]] = []
    validated_state: dict[str, torch.Tensor] = {}
    element_count = 0
    tensor_bytes = 0
    for name, expected in expected_state.items():
        actual = raw_state[name]
        validated_state[name] = actual
        element_count += actual.numel()
        tensor_bytes += actual.numel() * actual.element_size()
        schema_rows.append({
            "name": name,
            "shape": list(expected.shape),
            "dtype": str(expected.dtype),
            "layout": str(expected.layout),
        })

    schema_sha256 = hashlib.sha256(json.dumps(
        schema_rows,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    try:
        incompatible = model.load_state_dict(
            validated_state,
            strict=True,
            assign=True,
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: strict model-state load failed: {exc}"
        ) from exc
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: strict model-state load returned "
            "incompatible keys")
    snapshot.assert_unchanged()
    return {
        "schema": MODEL_STATE_SCHEMA,
        "model_class": MODEL_STATE_CLASS,
        "weights_only": True,
        "map_location": "cpu",
        "strict_load": True,
        "finite": True,
        "tensor_count": len(validated_state),
        "element_count": element_count,
        "tensor_bytes": tensor_bytes,
        "state_schema_sha256": schema_sha256,
    }, model


def validate_sequential_checkpoint_chain(
    checkpoint_paths: Mapping[str, str | PathLike[str]],
    tokenizer_path: str | PathLike[str],
    *,
    tokenizer_manifest_path: str | PathLike[str] | None = None,
    tokenizer_source_paths: Mapping[
        str, str | PathLike[str]
    ] | None = None,
    grpo_reward_replayer: object = None,
) -> dict[str, Any]:
    """Validate a milestone-to-continuation prefix and return its evidence.

    All checkpoint, sidecar, tokenizer, manifest, and manifest-source inputs
    remain descriptor-held for the complete cross-stage comparison. Recorded
    paths are diagnostic labels; exact digests are the portable identities.
    """
    ordered = _ordered_prefix(checkpoint_paths)
    evidence_stages: list[dict[str, Any]] = []
    baseline_architecture: dict[str, Any] | None = None
    baseline_reasoning_format: str | None = None
    baseline_vocab_size: int | None = None
    baseline_tokenizer_sha256: str | None = None
    baseline_manifest_sha256: str | None = None
    manifest_evidence: dict[str, Any] | None = None
    held_tokenizer: ReasoningTokenizer | None = None

    with ExitStack() as stack:
        manifest_snapshot = (
            stack.enter_context(snapshot_regular_file(
                tokenizer_manifest_path,
                label="tokenizer manifest",
                max_bytes=MAX_CANONICAL_MANIFEST_BYTES,
            ))
            if tokenizer_manifest_path is not None
            else None
        )
        snapshots = [
            stack.enter_context(snapshot_checkpoint_bundle(
                path, tokenizer_path=tokenizer_path))
            for _, path in ordered
        ]
        for index, ((stage, path), snapshot) in enumerate(
                zip(ordered, snapshots, strict=True)):
            require_checkpoint_stage(
                snapshot.run_config,
                stage,
                checkpoint_path=path,
            )
            if snapshot.checkpoint_sha256 is None:
                raise CheckpointMetadataError(
                    f"{path}: checkpoint snapshot lost its digest")
            if snapshot.sidecar_sha256 is None:
                raise CheckpointMetadataError(
                    f"{path}: checkpoint snapshot lost its sidecar digest")
            if snapshot.tokenizer_sha256 is None:
                raise CheckpointMetadataError(
                    f"{path}: checkpoint snapshot lost its tokenizer digest")
            if not isinstance(snapshot.run_config, Mapping):
                raise CheckpointMetadataError(
                    f"{path}: checkpoint sidecar lacks object-valued run_config")
            run_config = snapshot.run_config
            tokenizer_sha256 = validate_checkpoint_tokenizer_bytes(
                path,
                snapshot.read_tokenizer_bytes(),
                run_config=run_config,
                actual_tokenizer_sha256=snapshot.tokenizer_sha256,
            )
            architecture = _validated_architecture(
                run_config, checkpoint_path=path)
            reasoning_format = validate_checkpoint_reasoning_format(
                run_config, checkpoint_path=path)
            vocab_size = validate_checkpoint_vocab_size(
                run_config, checkpoint_path=path)
            manifest_sha256 = _validated_optional_digest(
                run_config,
                "tokenizer_manifest_sha256",
                checkpoint_path=path,
            )

            if index == 0:
                baseline_architecture = architecture
                baseline_reasoning_format = reasoning_format
                baseline_vocab_size = vocab_size
                baseline_tokenizer_sha256 = tokenizer_sha256
                baseline_manifest_sha256 = manifest_sha256
                try:
                    held_tokenizer = ReasoningTokenizer.from_bytes(
                        snapshot.read_tokenizer_bytes(),
                        source=(
                            "held tokenizer for sequential checkpoint chain"),
                    )
                except (TypeError, ValueError) as exc:
                    raise CheckpointMetadataError(str(exc)) from exc
                if held_tokenizer.vocab_size != vocab_size:
                    raise CheckpointMetadataError(
                        f"{path}: run_config.vocab_size={vocab_size} does not "
                        "match held tokenizer vocab_size="
                        f"{held_tokenizer.vocab_size}")
                if manifest_sha256 is None:
                    if manifest_snapshot is not None:
                        raise CheckpointMetadataError(
                            "milestone1 does not bind a manifest, but "
                            "tokenizer manifest input was supplied")
                    if tokenizer_source_paths is not None:
                        raise CheckpointMetadataError(
                            "milestone1 does not bind a manifest, but "
                            "tokenizer source inputs were supplied")
                else:
                    if manifest_snapshot is None:
                        raise CheckpointMetadataError(
                            "tokenizer manifest input is required because "
                            "milestone1 records tokenizer_manifest_sha256")
                    manifest_evidence = _authenticate_tokenizer_manifest(
                        manifest_snapshot,
                        stack=stack,
                        expected_sha256=manifest_sha256,
                        tokenizer=held_tokenizer,
                        tokenizer_bytes=snapshot.read_tokenizer_bytes(),
                        tokenizer_sha256=tokenizer_sha256,
                        tokenizer_source_paths=tokenizer_source_paths,
                    )
                lineage = None
            else:
                assert baseline_architecture is not None
                assert baseline_reasoning_format is not None
                assert baseline_vocab_size is not None
                assert baseline_tokenizer_sha256 is not None
                if architecture != baseline_architecture:
                    raise CheckpointMetadataError(
                        f"{stage}: architecture differs from milestone1")
                if reasoning_format != baseline_reasoning_format:
                    raise CheckpointMetadataError(
                        f"{stage}: reasoning format differs from milestone1")
                if vocab_size != baseline_vocab_size:
                    raise CheckpointMetadataError(
                        f"{stage}: vocab_size differs from milestone1")
                if tokenizer_sha256 != baseline_tokenizer_sha256:
                    raise CheckpointMetadataError(
                        f"{stage}: tokenizer digest differs from milestone1")
                if manifest_sha256 != baseline_manifest_sha256:
                    raise CheckpointMetadataError(
                        f"{stage}: tokenizer manifest digest differs from "
                        "milestone1")
                lineage = require_checkpoint_parent_lineage(
                    run_config, checkpoint_path=path)
                parent_stage, _ = ordered[index - 1]
                parent = snapshots[index - 1]
                if lineage.checkpoint_sha256 != parent.checkpoint_sha256:
                    raise CheckpointMetadataError(
                        f"{stage}: direct-parent checkpoint digest does not "
                        f"match supplied {parent_stage}")
                if lineage.sidecar_sha256 != parent.sidecar_sha256:
                    raise CheckpointMetadataError(
                        f"{stage}: direct-parent sidecar digest does not match "
                        f"supplied {parent_stage}")

            try:
                observation_evidence = validate_stage_observation(
                    stage,
                    run_config,
                    checkpoint_sha256=snapshot.checkpoint_sha256,
                    tokenizer_sha256=tokenizer_sha256,
                    reasoning_format=reasoning_format,
                    parent_checkpoint_sha256=(
                        snapshots[index - 1].checkpoint_sha256
                        if index > 0 else None),
                    parent_sidecar_sha256=(
                        snapshots[index - 1].sidecar_sha256
                        if index > 0 else None),
                    tokenizer=held_tokenizer,
                    grpo_reward_replayer=grpo_reward_replayer,
                )
            except ValueError as exc:
                raise CheckpointMetadataError(f"{path}: {exc}") from exc

            item: dict[str, Any] = {
                "stage": stage,
                "checkpoint_path": os.path.abspath(path),
                "checkpoint_sha256": snapshot.checkpoint_sha256,
                "sidecar_sha256": snapshot.sidecar_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "stage_observation": observation_evidence,
            }
            if lineage is not None:
                item.update({
                    "recorded_parent_path": lineage.checkpoint_path,
                    "parent_checkpoint_sha256": lineage.checkpoint_sha256,
                    "parent_sidecar_sha256": lineage.sidecar_sha256,
                })
            evidence_stages.append(item)

        assert baseline_architecture is not None
        assert baseline_vocab_size is not None
        grpo_parent_state: Mapping[str, object] | None = None
        for index, ((_, path), snapshot, item) in enumerate(zip(
            ordered, snapshots, evidence_stages, strict=True
        )):
            model_state, model = _validate_checkpoint_model_state(
                snapshot,
                architecture=baseline_architecture,
                vocab_size=baseline_vocab_size,
                checkpoint_path=path,
            )
            item["model_state"] = model_state
            if index == 0:
                grpo_parent_state = model.state_dict()
            if item["stage"] == "grpo":
                if grpo_parent_state is None:  # pragma: no cover
                    raise CheckpointMetadataError(
                        "GRPO checkpoint has no direct parent model state")
                try:
                    item["parameter_state_transition"] = (
                        canonical_grpo_parameter_state_transition(
                            grpo_parent_state,
                            model.state_dict(),
                            label="GRPO held checkpoint transition",
                        )
                    )
                except ValueError as exc:
                    raise CheckpointMetadataError(
                        f"{path}: GRPO parameter-state transition rejected: "
                        f"{exc}") from exc
                finally:
                    grpo_parent_state = None
            if snapshot.sidecar_payload is None or snapshot.run_config is None:
                raise CheckpointMetadataError(
                    f"{path}: checkpoint snapshot lost its sidecar payload")
            try:
                if held_tokenizer is None:
                    raise CheckpointMetadataError(
                        "held tokenizer was not initialized")
                item["sidecar_payload"] = validate_stage_sidecar_payload(
                    item["stage"],
                    snapshot.sidecar_payload,
                    snapshot.run_config,
                    checkpoint_sha256=item["checkpoint_sha256"],
                    model=model,
                    tokenizer=held_tokenizer,
                    grpo_reward_replayer=grpo_reward_replayer,
                )
            except ValueError as exc:
                raise CheckpointMetadataError(f"{path}: {exc}") from exc

    assert baseline_architecture is not None
    assert baseline_reasoning_format is not None
    assert baseline_vocab_size is not None
    assert baseline_tokenizer_sha256 is not None
    return {
        "schema": CHAIN_SCHEMA,
        "complete": len(ordered) == len(SEQUENTIAL_CHECKPOINT_STAGES),
        "architecture": baseline_architecture,
        "reasoning_format": baseline_reasoning_format,
        "vocab_size": baseline_vocab_size,
        "tokenizer_sha256": baseline_tokenizer_sha256,
        "tokenizer_manifest_sha256": baseline_manifest_sha256,
        "tokenizer_manifest": manifest_evidence,
        "stages": evidence_stages,
    }


def _build_checked_grpo_reward_replayer() -> object:
    """Construct the CLI's sandboxed current strict-C reward oracle."""
    try:
        from .src_root_loader import activate_src_root
    except ImportError:
        from src_root_loader import activate_src_root
    activate_src_root("strict_c_pipeline")
    from src.verification.engine import VerificationEngine
    from src.verification.reward import VerificationReward

    return VerificationReward(VerificationEngine(
        container_mode=True,
        require_distinct_outputs=True,
    ))


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate an exact milestone1 -> GRPO -> English -> evolved "
            "checkpoint-chain prefix, including stage observations and exact "
            "model-state loading."))
    parser.add_argument("--milestone1", required=True)
    parser.add_argument("--grpo", required=True)
    parser.add_argument("--english")
    parser.add_argument("--evolved")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument(
        "--tokenizer-manifest",
        help=(
            "Exact canonical tokenizer manifest; required when milestone1 "
            "records tokenizer_manifest_sha256."),
    )
    parser.add_argument(
        "--tokenizer-source",
        action="append",
        nargs=2,
        metavar=("RECORDED_PATH", "REPLAY_FILE"),
        help=(
            "Bind one manifest-recorded source path to its current replay "
            "file. Repeat exactly once for every sources and "
            "compatible_sources record."),
    )
    args = parser.parse_args()
    if args.evolved and not args.english:
        parser.error("--evolved requires --english to preserve a chain prefix")
    paths = {
        "milestone1": args.milestone1,
        "grpo": args.grpo,
    }
    if args.english:
        paths["english_continuation"] = args.english
    if args.evolved:
        paths["evolved_continuation"] = args.evolved
    tokenizer_source_paths = None
    if args.tokenizer_source is not None:
        tokenizer_source_paths = {}
        for recorded_path, replay_file in args.tokenizer_source:
            if recorded_path in tokenizer_source_paths:
                parser.error(
                    f"duplicate tokenizer source label {recorded_path!r}")
            tokenizer_source_paths[recorded_path] = replay_file
    try:
        evidence = validate_sequential_checkpoint_chain(
            paths,
            args.tokenizer,
            tokenizer_manifest_path=args.tokenizer_manifest,
            tokenizer_source_paths=tokenizer_source_paths,
            grpo_reward_replayer=_build_checked_grpo_reward_replayer(),
        )
    except CheckpointMetadataError as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    json.dump(evidence, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

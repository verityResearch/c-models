"""Run the precommitted reasoning-exit/interface factorial experiment.

The default mode executes one CPU optimizer step for each arm without writing
artifacts.  Full training is a separate, explicit CUDA-only path.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import stat
import tempfile
from typing import Any, Mapping, Sequence, cast

import torch

import reasoning_exit_interface_ab as contract
from checkpoint_metadata import (
    CheckpointMetadataError,
    architecture_run_config,
    load_checkpoint_consumer_bundle,
    save_metadata_sidecar,
    sha256_file,
    snapshot_regular_file,
)
from main import IGNORE_INDEX, SFTBatch, ReasoningModelTrainer, TinyLanguageModel
from reasoning_exit_boundary_loss import reasoning_exit_sft_loss
from tokenizer import ReasoningTokenizer


ADAMW_WEIGHT_DECAY = 0.01
ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPS = 1e-8
GRADIENT_CLIP_NORM = 1.0
DRY_RUN_MODE = "dry-run"
TRAIN_MODE = "train"


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def state_dict_sha256(state: Mapping[str, Any]) -> str:
    """Hash tensor names, shapes, dtypes, and exact CPU bytes deterministically."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        if not torch.is_tensor(tensor):
            raise ValueError(f"state_dict[{name!r}] is not a tensor")
        held = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(held.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(_canonical_json_bytes(list(held.shape)))
        digest.update(b"\0")
        raw = held.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def configure_determinism(seed: int, device: torch.device) -> None:
    """Reset every runner-owned RNG before an independently initialized arm."""
    if seed not in (7, 11):
        raise ValueError("experiment seed must be 7 or 11")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(
        torch.backends.cuda, "matmul"
    ):
        torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def pair_order_indices(
    rows: Sequence[Mapping[str, Any]], *, seed: int, epoch: int
) -> list[int]:
    """Return one content-bound order shared by both paired renderings."""
    if seed not in (7, 11):
        raise ValueError("experiment seed must be 7 or 11")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    keyed: list[tuple[bytes, str, int]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        pair_id = row.get("pair_id") if isinstance(row, Mapping) else None
        if not isinstance(pair_id, str) or not pair_id:
            raise ValueError(f"row {index} lacks a pair_id")
        if pair_id in seen:
            raise ValueError(f"duplicate pair_id {pair_id!r}")
        seen.add(pair_id)
        key = hashlib.sha256(f"{seed}:{epoch}:{pair_id}".encode("utf-8")).digest()
        keyed.append((key, pair_id, index))
    return [index for _key, _pair_id, index in sorted(keyed)]


def pair_order_sha256(
    rows: Sequence[Mapping[str, Any]], *, seed: int, epoch: int
) -> str:
    order = pair_order_indices(rows, seed=seed, epoch=epoch)
    return hashlib.sha256(
        _canonical_json_bytes([rows[index]["pair_id"] for index in order])
    ).hexdigest()


def _held_rows(
    stack: ExitStack,
    binding: Mapping[str, Any],
    *,
    label: str,
) -> tuple[list[dict[str, Any]], Any]:
    path = os.fspath(binding["path"])
    try:
        held = stack.enter_context(snapshot_regular_file(path, label=label))
    except CheckpointMetadataError as exc:
        raise ValueError(f"{label} could not be held: {exc}") from exc
    if held.sha256 != binding["sha256"]:
        raise ValueError(f"{label} digest changed after definition replay")
    rows: list[dict[str, Any]] = []
    try:
        with held.open_text() as handle:
            for line_number, line in enumerate(handle, start=1):
                if len(line.encode("utf-8")) > 16 * 1024 * 1024:
                    raise ValueError(f"{label}:{line_number} exceeds the line bound")
                if not line.strip():
                    continue
                row = contract._loads_strict_json(
                    line, source=f"{label}:{line_number}"
                )
                contract._paired_row_identity(row, label=f"{label}:{line_number}")
                rows.append(row)
    except (CheckpointMetadataError, UnicodeDecodeError) as exc:
        raise ValueError(f"{label} could not be read as held UTF-8 JSONL: {exc}") from exc
    held.assert_unchanged()
    return rows, held


def _assert_paired_identities(
    canonical_rows: Sequence[Mapping[str, Any]],
    diverse_rows: Sequence[Mapping[str, Any]],
) -> None:
    if not canonical_rows or len(canonical_rows) != len(diverse_rows):
        raise ValueError("paired corpora must be nonempty and equally sized")
    for index, (canonical, diverse) in enumerate(
        zip(canonical_rows, diverse_rows)
    ):
        canonical_identity = (
            canonical.get("pair_id"),
            canonical.get("semantic_ir_sha256"),
        )
        diverse_identity = (
            diverse.get("pair_id"),
            diverse.get("semantic_ir_sha256"),
        )
        if canonical_identity != diverse_identity:
            raise ValueError(f"paired corpus identity differs at row {index}")


def active_prefix_batch(batch: SFTBatch) -> tuple[SFTBatch, int]:
    """Remove only common right padding for the CPU dry-run."""
    mask = batch.attention_mask
    if (
        mask is None
        or not torch.is_tensor(mask)
        or mask.dtype != torch.bool
        or mask.shape != batch.input_ids.shape
        or mask.ndim != 2
        or mask.shape[0] < 1
    ):
        raise ValueError("dry-run batch lacks a canonical bool attention mask")
    if mask.shape[1] > 1 and bool((mask[:, 1:] & ~mask[:, :-1]).any()):
        raise ValueError("dry-run batch is not right padded")
    width = int(mask.sum(dim=1).max().item())
    if width < 2:
        raise ValueError("dry-run active prefix is too short for causal SFT")

    def crop(value: torch.Tensor | None) -> torch.Tensor | None:
        if value is None:
            return None
        if value.ndim < 2 or value.shape[:2] != batch.input_ids.shape:
            raise ValueError("dry-run token sidecar shape differs from input_ids")
        return value[:, :width].contiguous()

    return (
        SFTBatch(
            input_ids=batch.input_ids[:, :width].contiguous(),
            labels=batch.labels[:, :width].contiguous(),
            attention_mask=crop(batch.attention_mask),
            token_importance=crop(batch.token_importance),
            group_ids=crop(batch.group_ids),
            doxastele_mask=crop(batch.doxastele_mask),
            difficulty=batch.difficulty,
        ),
        width,
    )


def _batch_for_indices(
    trainer: ReasoningModelTrainer,
    rows: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    *,
    seq_len: int,
) -> SFTBatch:
    selected = [rows[index] for index in indices]
    texts = [f"{row['instruction']}\n{row['response']}" for row in selected]
    prompts = [str(row["instruction"]) for row in selected]
    batch = trainer.make_sft_batch(texts, seq_len=seq_len, prompts=prompts)
    if getattr(trainer, "sft_truncation_count", 0):
        raise ValueError("treatment batch truncated despite the certified token bound")
    if not bool(batch.labels[:, 1:].ne(IGNORE_INDEX).any()):
        raise ValueError("treatment batch has no shifted supervised targets")
    return batch


def _new_trainer(
    *,
    architecture: Mapping[str, Any],
    tokenizer: ReasoningTokenizer,
    base_state: Mapping[str, Any],
    base_state_sha256: str,
    device: torch.device,
) -> tuple[ReasoningModelTrainer, str]:
    model = TinyLanguageModel(
        vocab_size=tokenizer.vocab_size,
        **dict(architecture),
    )
    model.load_state_dict(base_state, strict=True)
    initial_sha256 = state_dict_sha256(model.state_dict())
    if initial_sha256 != base_state_sha256:
        raise ValueError("independent arm initialization differs from held base")
    trainer = ReasoningModelTrainer(
        model,
        device=device,
        tokenizer=tokenizer,
        training_mode="scratch",
        active_prefix_training=False,
    )
    return trainer, initial_sha256


def run_arm(
    *,
    arm: str,
    arm_spec: Mapping[str, Any],
    seed: int,
    rows: Sequence[Mapping[str, Any]],
    definition: Mapping[str, Any],
    architecture: Mapping[str, Any],
    tokenizer: ReasoningTokenizer,
    base_state: Mapping[str, Any],
    base_state_sha256: str,
    device: torch.device,
    dry_run: bool,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Run one arm from a fresh base and return its in-memory model and record."""
    configure_determinism(seed, device)
    trainer, initial_sha256 = _new_trainer(
        architecture=architecture,
        tokenizer=tokenizer,
        base_state=base_state,
        base_state_sha256=base_state_sha256,
        device=device,
    )
    training = definition["experiment"]["training"]
    batch_size = int(training["batch_size"])
    epochs = int(training["epochs"])
    learning_rate = float(training["learning_rate"])
    expected_updates = int(training["updates"])
    calculated_updates = epochs * ((len(rows) + batch_size - 1) // batch_size)
    if calculated_updates != expected_updates:
        raise ValueError(
            f"definition updates={expected_updates} but geometry yields "
            f"{calculated_updates}"
        )
    boundary_multiplier = None
    if arm_spec["loss_profile"] == "boundary-v1":
        boundary_multiplier = float(
            definition["experiment"]["boundary_loss"]["multiplier"]
        )
    elif arm_spec["loss_profile"] != "ordinary-sft-v1":
        raise ValueError(f"arm {arm} has an unsupported loss profile")

    optimizer = torch.optim.AdamW(
        trainer.trainable_parameters(),
        lr=learning_rate,
        betas=ADAMW_BETAS,
        eps=ADAMW_EPS,
        weight_decay=ADAMW_WEIGHT_DECAY,
        amsgrad=False,
        foreach=False,
        fused=False,
    )
    trainer.model.train()
    steps: list[dict[str, Any]] = []
    order_digests: list[str] = []
    completed_updates = 0
    for epoch in range(epochs):
        order = pair_order_indices(rows, seed=seed, epoch=epoch)
        order_digests.append(pair_order_sha256(rows, seed=seed, epoch=epoch))
        for batch_index, offset in enumerate(range(0, len(order), batch_size)):
            indices = order[offset : offset + batch_size]
            batch = _batch_for_indices(
                trainer,
                rows,
                indices,
                seq_len=int(architecture["seq_len"]),
            )
            active_width = int(architecture["seq_len"])
            if dry_run:
                batch, active_width = active_prefix_batch(batch)
            batch = trainer._move_sft_batch(batch)
            optimizer.zero_grad(set_to_none=True)
            logits = trainer.forward_logits(batch.input_ids, None)
            loss = reasoning_exit_sft_loss(
                logits,
                batch.input_ids,
                batch.labels,
                attention_mask=batch.attention_mask,
                tokenizer=tokenizer,
                boundary_multiplier=boundary_multiplier,
            )
            consume_aux = getattr(trainer.model, "consume_moe_aux", None)
            if callable(consume_aux):
                auxiliary_loss = consume_aux()
                if not torch.is_tensor(auxiliary_loss) or auxiliary_loss.ndim != 0:
                    raise ValueError(f"arm {arm} produced a malformed auxiliary loss")
                loss = loss + cast(torch.Tensor, auxiliary_loss)
            if not bool(torch.isfinite(loss.detach())):
                raise ValueError(f"arm {arm} produced a nonfinite loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainer.trainable_parameters(), GRADIENT_CLIP_NORM
            )
            if not bool(torch.isfinite(torch.as_tensor(gradient_norm)).all()):
                raise ValueError(f"arm {arm} produced a nonfinite gradient norm")
            optimizer.step()
            completed_updates += 1
            steps.append(
                {
                    "active_width": active_width,
                    "batch": batch_index,
                    "epoch": epoch,
                    "gradient_norm": float(torch.as_tensor(gradient_norm).cpu()),
                    "loss": float(loss.detach().cpu()),
                    "pair_ids": [str(rows[index]["pair_id"]) for index in indices],
                }
            )
            if dry_run:
                break
        if dry_run:
            break
    if dry_run:
        if completed_updates != 1:
            raise ValueError(f"arm {arm} dry-run did not execute exactly one update")
    elif completed_updates != expected_updates:
        raise ValueError(
            f"arm {arm} executed {completed_updates} updates, expected {expected_updates}"
        )
    final_sha256 = state_dict_sha256(trainer.model.state_dict())
    if final_sha256 == initial_sha256:
        raise ValueError(f"arm {arm} optimizer step left the model byte-identical")
    return trainer.model, {
        "arm": arm,
        "completed_updates": completed_updates,
        "dataset": arm_spec["dataset"],
        "dry_run": dry_run,
        "final_state_sha256": final_sha256,
        "initial_state_sha256": initial_sha256,
        "loss_profile": arm_spec["loss_profile"],
        "order_sha256_by_epoch": order_digests,
        "seed": seed,
        "steps": steps,
    }


def _publish_checkpoint(path: Path, state: Mapping[str, Any]) -> str:
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
    descriptor, staged = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".stage", dir=path.parent
    )
    os.close(descriptor)
    try:
        torch.save(dict(state), staged)
        with open(staged, "rb") as handle:
            os.fsync(handle.fileno())
        digest = sha256_file(staged)
        os.link(staged, path)
        os.chmod(path, 0o600)
    finally:
        try:
            os.unlink(staged)
        except FileNotFoundError:
            pass
    return digest


def _publish_json(path: Path, value: Any) -> str:
    payload = (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(payload).hexdigest()


def _prepare_output_root(path: Path, *, repo_root: Path) -> Path:
    output = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    try:
        output.relative_to(repo_root)
    except ValueError:
        pass
    else:
        raise ValueError("training output must be outside the Git checkout")
    parent = output.parent
    parent_stat = os.lstat(parent)
    if (
        not stat.S_ISDIR(parent_stat.st_mode)
        or parent.resolve(strict=True) != parent
    ):
        raise ValueError("training output parent must be a direct directory")
    os.mkdir(output, mode=0o700)
    return output


def _save_trained_arm(
    *,
    output_root: Path,
    model: torch.nn.Module,
    record: dict[str, Any],
    definition: Mapping[str, Any],
    definition_sha256: str,
    tokenizer: ReasoningTokenizer,
) -> dict[str, Any]:
    seed = int(record["seed"])
    arm = str(record["arm"])
    seed_root = output_root / f"seed-{seed}"
    seed_root.mkdir(mode=0o700, exist_ok=True)
    checkpoint = seed_root / f"{arm}.pt"
    checkpoint_sha256 = _publish_checkpoint(checkpoint, model.state_dict())
    base = definition["base"]
    dataset_key = str(record["dataset"])
    dataset = definition["datasets"][dataset_key]
    training = definition["experiment"]["training"]
    run_config = architecture_run_config(
        base["architecture"],
        source_run_config={
            "mode": "reasoning_exit_interface_ab",
            "experiment_definition_sha256": definition_sha256,
            "experiment_source_revision": definition["source"]["revision"],
            "base_checkpoint_sha256": base["checkpoint"]["sha256"],
            "arm": arm,
            "seed": seed,
            "dataset": dataset["jsonl"]["path"],
            "jsonl_sha256": dataset["jsonl"]["sha256"],
            "tokenizer": base["tokenizer"]["path"],
            "tokenizer_manifest": base["tokenizer_manifest"]["path"],
            "tokenizer_manifest_sha256": base["tokenizer_manifest"]["sha256"],
            "reasoning_format": "think-v1",
            "optimizer": "adamw-v1",
            "adamw_weight_decay": ADAMW_WEIGHT_DECAY,
            "adamw_betas": list(ADAMW_BETAS),
            "adamw_eps": ADAMW_EPS,
            "gradient_clip_norm": GRADIENT_CLIP_NORM,
            "epochs": training["epochs"],
            "batch_size": training["batch_size"],
            "updates": training["updates"],
            "learning_rate": training["learning_rate"],
            "loss_profile": record["loss_profile"],
            "boundary_multiplier": (
                definition["experiment"]["boundary_loss"]["multiplier"]
                if record["loss_profile"] == "boundary-v1"
                else None
            ),
            "deterministic_algorithms": True,
        },
        stage="reasoning_exit_interface_ab",
        vocab_size=tokenizer.vocab_size,
        tokenizer_sha256=base["tokenizer"]["sha256"],
    )
    sidecar = save_metadata_sidecar(
        checkpoint,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
    )
    if sha256_file(checkpoint) != checkpoint_sha256:
        raise ValueError(f"published checkpoint changed for seed {seed} arm {arm}")
    return {
        **record,
        "checkpoint": os.fspath(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "sidecar": sidecar,
        "sidecar_sha256": sha256_file(sidecar),
    }


def run_seed(
    *,
    seed: int,
    definition: Mapping[str, Any],
    architecture: Mapping[str, Any],
    tokenizer: ReasoningTokenizer,
    base_state: Mapping[str, Any],
    canonical_rows: Sequence[Mapping[str, Any]],
    diverse_rows: Sequence[Mapping[str, Any]],
    device: torch.device,
    dry_run: bool,
    output_root: Path | None = None,
) -> dict[str, Any]:
    order = definition["experiment"]["arm_orders"][str(seed)]
    datasets = {
        "canonical": canonical_rows,
        "diverse_interface": diverse_rows,
    }
    base_sha256 = state_dict_sha256(base_state)
    definition_sha256 = contract.definition_sha256(definition)
    records: list[dict[str, Any]] = []
    for arm in order:
        arm_spec = definition["experiment"]["arms"][arm]
        model, record = run_arm(
            arm=arm,
            arm_spec=arm_spec,
            seed=seed,
            rows=datasets[arm_spec["dataset"]],
            definition=definition,
            architecture=architecture,
            tokenizer=tokenizer,
            base_state=base_state,
            base_state_sha256=base_sha256,
            device=device,
            dry_run=dry_run,
        )
        if dry_run:
            records.append(record)
        else:
            if output_root is None:
                raise ValueError("training mode requires an output root")
            records.append(
                _save_trained_arm(
                    output_root=output_root,
                    model=model,
                    record=record,
                    definition=definition,
                    definition_sha256=definition_sha256,
                    tokenizer=tokenizer,
                )
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    initial_states = {record["initial_state_sha256"] for record in records}
    if initial_states != {base_sha256}:
        raise ValueError("arm initialization fingerprints are not identical")
    return {
        "arm_order": list(order),
        "arms": records,
        "base_state_sha256": base_sha256,
        "definition_sha256": definition_sha256,
        "dry_run": dry_run,
        "seed": seed,
    }


def validate_execution_request(
    *,
    mode: str,
    execute_training: bool,
    device: str,
    output_dir: str | None,
) -> torch.device:
    if mode == DRY_RUN_MODE:
        if execute_training:
            raise ValueError("--execute-training is invalid in dry-run mode")
        if device != "cpu":
            raise ValueError("dry-run mode is CPU-only")
        if output_dir is not None:
            raise ValueError("dry-run mode writes no output directory")
        return torch.device("cpu")
    if mode != TRAIN_MODE:
        raise ValueError(f"unsupported mode {mode!r}")
    if not execute_training:
        raise ValueError("train mode requires the explicit --execute-training flag")
    if output_dir is None:
        raise ValueError("train mode requires --output-dir")
    requested = torch.device(device)
    if requested.type != "cuda":
        raise ValueError("train mode is CUDA-only")
    if not torch.cuda.is_available():
        raise ValueError("train mode requested CUDA but CUDA is unavailable")
    if requested.index is not None and requested.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {requested.index} is unavailable")
    return requested


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("definition")
    parser.add_argument("--repo-root")
    parser.add_argument("--mode", choices=(DRY_RUN_MODE, TRAIN_MODE), default=DRY_RUN_MODE)
    parser.add_argument("--seed", type=int, choices=(7, 11), default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--output-dir")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        device = validate_execution_request(
            mode=args.mode,
            execute_training=args.execute_training,
            device=args.device,
            output_dir=args.output_dir,
        )
        repo_root = (
            Path(__file__).resolve().parent.parent
            if args.repo_root is None
            else Path(args.repo_root).expanduser().resolve(strict=True)
        )
        definition_path = Path(args.definition).expanduser().resolve(strict=True)
        with ExitStack() as stack:
            definition_snapshot = stack.enter_context(
                snapshot_regular_file(definition_path, label="experiment definition")
            )
            definition = contract.load_definition(
                definition_path,
                repo_root=repo_root,
            )
            canonical_rows, canonical_snapshot = _held_rows(
                stack,
                definition["datasets"]["canonical"]["jsonl"],
                label="datasets.canonical.jsonl",
            )
            diverse_rows, diverse_snapshot = _held_rows(
                stack,
                definition["datasets"]["diverse_interface"]["jsonl"],
                label="datasets.diverse_interface.jsonl",
            )
            _assert_paired_identities(canonical_rows, diverse_rows)
            base = definition["base"]
            try:
                bundle_context = load_checkpoint_consumer_bundle(
                    base["checkpoint"]["path"],
                    base["tokenizer"]["path"],
                    base["architecture"],
                    map_location="cpu",
                )
                bundle = stack.enter_context(bundle_context)
            except CheckpointMetadataError as exc:
                raise ValueError(f"base bundle changed after definition replay: {exc}") from exc
            if bundle.snapshot.checkpoint_sha256 != base["checkpoint"]["sha256"]:
                raise ValueError("held base checkpoint differs from definition")
            tokenizer = ReasoningTokenizer.from_bytes(
                bundle.snapshot.read_tokenizer_bytes(),
                source=base["tokenizer"]["path"],
            )
            output_root = None
            if args.mode == TRAIN_MODE:
                output_root = _prepare_output_root(
                    Path(args.output_dir), repo_root=repo_root
                )
            report = run_seed(
                seed=args.seed,
                definition=definition,
                architecture=bundle.architecture,
                tokenizer=tokenizer,
                base_state=bundle.state,
                canonical_rows=canonical_rows,
                diverse_rows=diverse_rows,
                device=device,
                dry_run=args.mode == DRY_RUN_MODE,
                output_root=output_root,
            )
            definition_snapshot.assert_unchanged()
            canonical_snapshot.assert_unchanged()
            diverse_snapshot.assert_unchanged()
            bundle.snapshot.assert_unchanged()
            report.update(
                {
                    "authority": "diagnostic_only",
                    "definition_file_sha256": definition_snapshot.sha256,
                    "device": str(device),
                    "mode": args.mode,
                    "source_revision": definition["source"]["revision"],
                    "verified_precommit": True,
                }
            )
            if output_root is not None:
                report_path = output_root / f"seed-{args.seed}-training-report.json"
                report["report_sha256"] = _publish_json(report_path, report)
                report["report_path"] = os.fspath(report_path)
        print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (FileExistsError, OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Score the first class-distinguishing token of a trained English judge.

This protected-free diagnostic separates prompt-conditioned class choice from
teacher-forced completion of the repository's repeated JSON target templates.
It is aggregate-only and grants no judge, capability, or promotion authority.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import run_english_judge_qlora_fit_probe as fit  # noqa: E402
import validate_english_judge_qlora_training_packet as validator  # noqa: E402


REPORT_SCHEMA = "english-judge-first-branch-diagnostic-v1"
CONTRACT_SCHEMA = "english-judge-first-branch-contract-v1"
MODE = "protected_free_first_branch"
SEMANTIC_ROLE = fit.SEMANTIC_ROLE
LAYERS = ("semantic", "adversarial")
PAIRWISE_OUTCOMES = frozenset(("correct", "incorrect", "tie"))
EXPECTED_STRATA = frozenset(
    f"{layer}:passed={str(passed).lower()}"
    for layer in LAYERS
    for passed in (False, True)
)
AUTHORITY_FIELDS = (
    "training_run_authority",
    "historical_execution_authority",
    "judge_authority",
    "model_authority",
    "certificate_authority",
    "capability_authority",
    "promotion_authority",
)
REPORT_FALSE_FIELDS = (
    *AUTHORITY_FIELDS,
    "row_identifiers_published",
    "row_bodies_published",
    "generation_performed",
    "protected_fixture_consumed",
    "scored_failure_rows_consumed",
)
ROW_LEVEL_KEYS = frozenset((
    "record_id",
    "record_ids",
    "source_fingerprint",
    "marker",
    "messages",
    "input_ids",
    "labels",
    "prefix_input_ids",
    "prompt",
    "response",
    "row_body",
    "row_bodies",
))


def canonical_bytes(value: Any, *, pretty: bool = False) -> bytes:
    """Return deterministic strict JSON bytes."""
    if pretty:
        return (json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n").encode("utf-8")
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    """Hash the canonical strict JSON representation of a value."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _passed(record: Mapping[str, Any]) -> bool:
    expected = record.get("expected")
    if not isinstance(expected, Mapping):
        raise ValueError("branch record expected verdict is missing")
    passed = expected.get("passed")
    if not isinstance(passed, bool):
        raise ValueError("branch record passed verdict must be boolean")
    return passed


def _token_id(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative token ID")
    return value


def _scored_sequence(record: Mapping[str, Any]) -> tuple[int, tuple[int, ...]]:
    input_ids = record.get("input_ids")
    labels = record.get("labels")
    if (
        not isinstance(input_ids, list)
        or not isinstance(labels, list)
        or len(input_ids) != len(labels)
        or not input_ids
    ):
        raise ValueError("branch record token and label arrays are invalid")
    normalized_ids = [
        _token_id(value, f"input token {index}")
        for index, value in enumerate(input_ids)
    ]
    first = next(
        (index for index, value in enumerate(labels) if value != -100), None)
    if first is None:
        raise ValueError("branch record has no scored tokens")
    if any(value != -100 for value in labels[:first]) \
            or any(value == -100 for value in labels[first:]):
        raise ValueError("branch record scored-token span is not contiguous")
    sequence = []
    for index in range(first, len(labels)):
        label = _token_id(labels[index], f"label token {index}")
        if label != normalized_ids[index]:
            raise ValueError("branch label and input token drifted")
        sequence.append(label)
    return first, tuple(sequence)


def derive_first_branch_contract(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Derive one earliest pass/fail token divergence for each judge layer."""
    if not records:
        raise ValueError("first-branch contract requires records")
    grouped: dict[str, dict[bool, list[Mapping[str, Any]]]] = {
        layer: {False: [], True: []} for layer in LAYERS
    }
    for index, record in enumerate(records):
        layer = record.get("layer")
        if layer not in grouped:
            raise ValueError(f"branch record {index} has an unsupported layer")
        grouped[str(layer)][_passed(record)].append(record)

    layer_contracts: dict[str, Any] = {}
    all_target_digests: set[str] = set()
    all_sequences: list[list[int]] = []
    for layer in LAYERS:
        class_values: dict[bool, tuple[tuple[int, ...], str, int]] = {}
        for passed in (False, True):
            members = grouped[layer][passed]
            if not members:
                raise ValueError(
                    f"{layer} must contain both pass and fail records")
            sequences = {_scored_sequence(record)[1] for record in members}
            digests = {
                fit._require_sha256(
                    record.get("target_sha256"), "branch target digest")
                for record in members
            }
            if len(sequences) != 1 or len(digests) != 1:
                raise ValueError(
                    f"{layer} passed={str(passed).lower()} must have "
                    "exactly one target and scored sequence")
            sequence = next(iter(sequences))
            digest = next(iter(digests))
            class_values[passed] = (sequence, digest, len(members))
            all_target_digests.add(digest)
            all_sequences.append(list(sequence))

        false_sequence, false_digest, false_count = class_values[False]
        true_sequence, true_digest, true_count = class_values[True]
        common = 0
        while (
            common < len(false_sequence)
            and common < len(true_sequence)
            and false_sequence[common] == true_sequence[common]
        ):
            common += 1
        if common >= len(false_sequence) or common >= len(true_sequence):
            raise ValueError(f"{layer} pass/fail target sequences do not diverge")
        false_branch = false_sequence[common]
        true_branch = true_sequence[common]
        if false_branch == true_branch:
            raise ValueError(f"{layer} first branch tokens are not distinct")
        layer_contracts[layer] = {
            "common_prefix_tokens": common,
            "false_branch_token_id": false_branch,
            "false_records": false_count,
            "false_scored_tokens": len(false_sequence),
            "false_target_sha256": false_digest,
            "true_branch_token_id": true_branch,
            "true_records": true_count,
            "true_scored_tokens": len(true_sequence),
            "true_target_sha256": true_digest,
        }

    return {
        "schema": CONTRACT_SCHEMA,
        "records": len(records),
        "unique_target_count": len(all_target_digests),
        "unique_targets_sha256": canonical_sha256(sorted(all_target_digests)),
        "scored_sequences_sha256": canonical_sha256(sorted(all_sequences)),
        "layers": dict(sorted(layer_contracts.items())),
    }


def prepare_branch_examples(
    records: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Truncate each record immediately before its class-revealing token."""
    if contract.get("schema") != CONTRACT_SCHEMA:
        raise ValueError("first-branch contract schema is invalid")
    layers = contract.get("layers")
    if not isinstance(layers, Mapping):
        raise ValueError("first-branch layer contract is missing")
    examples = []
    for record in records:
        layer = record.get("layer")
        layer_contract = layers.get(layer) if isinstance(layer, str) else None
        if not isinstance(layer_contract, Mapping):
            raise ValueError("branch record layer is absent from the contract")
        passed = _passed(record)
        first, sequence = _scored_sequence(record)
        common = layer_contract.get("common_prefix_tokens")
        if isinstance(common, bool) or not isinstance(common, int) or common < 0:
            raise ValueError("common branch prefix length is invalid")
        branch_index = first + common
        if common >= len(sequence) or branch_index >= len(record["input_ids"]):
            raise ValueError("branch token index is out of bounds")
        prefix = list(record["input_ids"][:branch_index])
        if not prefix:
            raise ValueError("branch diagnostic input prefix is empty")
        correct_key = "true_branch_token_id" if passed \
            else "false_branch_token_id"
        alternate_key = "false_branch_token_id" if passed \
            else "true_branch_token_id"
        correct = _token_id(layer_contract.get(correct_key), correct_key)
        alternate = _token_id(layer_contract.get(alternate_key), alternate_key)
        if sequence[common] != correct \
                or record["input_ids"][branch_index] != correct:
            raise ValueError("branch token drifted from the derived contract")
        if correct == alternate:
            raise ValueError("branch correct and alternate tokens must differ")
        examples.append({
            "layer": layer,
            "passed": passed,
            "prefix_input_ids": prefix,
            "correct_token_id": correct,
            "alternate_token_id": alternate,
        })
    if not examples:
        raise ValueError("first-branch evaluation set is empty")
    return examples


def _summarize_group(
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    count = len(observations)
    if count < 1:
        raise ValueError("cannot summarize an empty observation group")
    full_nll = 0.0
    branch_nll = 0.0
    top1 = 0
    pairwise = 0
    ties = 0
    for observation in observations:
        for key in ("full_vocabulary_nll", "two_branch_nll"):
            value = observation.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError("branch observation losses must be finite")
        is_top1 = observation.get("top1_correct")
        if not isinstance(is_top1, bool):
            raise ValueError("branch observation top-1 verdict must be boolean")
        outcome = observation.get("pairwise_outcome")
        if outcome not in PAIRWISE_OUTCOMES:
            raise ValueError("branch observation pairwise outcome is invalid")
        full_nll += float(observation["full_vocabulary_nll"])
        branch_nll += float(observation["two_branch_nll"])
        top1 += int(is_top1)
        pairwise += int(outcome == "correct")
        ties += int(outcome == "tie")
    return {
        "records": count,
        "mean_full_vocabulary_nll": full_nll / count,
        "mean_two_branch_nll": branch_nll / count,
        "top1_correct": top1,
        "top1_accuracy": top1 / count,
        "pairwise_correct": pairwise,
        "pairwise_ties": ties,
        "pairwise_accuracy": pairwise / count,
    }


def summarize_observations(
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate branch metrics without retaining row-level observations."""
    if not observations:
        raise ValueError("first-branch diagnostic produced no observations")
    overall = _summarize_group(observations)
    strata: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for observation in observations:
        layer = observation.get("layer")
        passed = observation.get("passed")
        if layer not in LAYERS or not isinstance(passed, bool):
            raise ValueError("branch observation stratum is invalid")
        strata[f"{layer}:passed={str(passed).lower()}"].append(observation)
    if set(strata) != EXPECTED_STRATA:
        raise ValueError(
            "first-branch metrics require all four layer/pass strata")
    return {
        "overall": overall,
        "strata": {
            key: _summarize_group(values)
            for key, values in sorted(strata.items())
        },
    }


def _reject_row_material(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in ROW_LEVEL_KEYS:
                raise ValueError(f"report contains row-level key: {key}")
            _reject_row_material(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_row_material(item)


def _validate_report_body(body: Mapping[str, Any]) -> None:
    if body.get("schema") != REPORT_SCHEMA or body.get("mode") != MODE:
        raise ValueError("report identity is invalid")
    if body.get("non_authoritative") is not True:
        raise ValueError("report non_authoritative must be true")
    for key in REPORT_FALSE_FIELDS:
        if body.get(key) is not False:
            raise ValueError(f"report {key} must be false")
    _reject_row_material(body)


def publish_report(
    output_path: str | os.PathLike[str], body: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish one immutable, self-digested report without overwriting."""
    if "report_sha256" in body:
        raise ValueError("report body must not supply its own digest")
    _validate_report_body(body)
    output = Path(output_path)
    if output.is_symlink() or os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite report: {output}")
    parent = output.parent.resolve()
    if not parent.is_dir() or parent.is_symlink():
        raise ValueError("report parent must be a real existing directory")
    report = {**dict(body), "report_sha256": canonical_sha256(body)}
    payload = canonical_bytes(report, pretty=True)
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(output, 0o444)
        directory_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(output)
        except FileNotFoundError:
            pass
        raise
    return report


def _outside_repository(path: str | os.PathLike[str], label: str) -> Path:
    resolved = Path(path).resolve()
    if resolved == REPO_ROOT or resolved.is_relative_to(REPO_ROOT):
        raise ValueError(f"{label} must remain outside the Git checkout")
    return resolved


def _committed_file_binding(
    relative: str,
    path: Path,
    git_identity: Mapping[str, str],
) -> dict[str, Any]:
    binding = {"path": relative, **fit._file_binding(path)}
    payload = validator._git_output(
        REPO_ROOT, "show", f"{git_identity['commit']}:{relative}")
    if binding != {
        "path": relative,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "byte_length": len(payload),
    }:
        raise ValueError(f"diagnostic implementation blob drifted: {relative}")
    return binding


def _packet_manifest(
    packet_dir: str | os.PathLike[str], expected_sha256: str,
) -> tuple[Path, dict[str, Any]]:
    root = validator._root(packet_dir, "training packet")
    manifest, _binding = validator._json_file(
        root / "manifest.json", "training manifest", pretty=True)
    validator._self_digest(
        manifest, expected_sha256, "training manifest")
    if (
        manifest.get("schema") != validator.SCHEMA
        or manifest.get("mode") != "full_role_qlora_training"
        or manifest.get("non_authoritative") is not True
    ):
        raise ValueError("training packet identity is invalid")
    validator._false(
        manifest,
        (*AUTHORITY_FIELDS, "protected_fixture_consumed",
         "scored_failure_rows_consumed"),
        "training manifest",
    )
    return root, manifest


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return dict(value)


def _prepare_authenticated_examples(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    packet_root, manifest = _packet_manifest(
        args.packet_dir, args.expected_manifest_sha256)
    role = manifest.get("role")
    if role != SEMANTIC_ROLE:
        raise ValueError("first-branch diagnostic supports Semantic/adversarial")
    base = _mapping(manifest.get("base_model"), "base-model binding")
    source = _mapping(manifest.get("source_corpus"), "source-corpus binding")
    source_manifest = _mapping(
        source.get("manifest"), "source manifest binding")
    fit_probe = _mapping(manifest.get("fit_probe"), "fit-probe binding")
    implementation = _mapping(
        manifest.get("implementation"), "training implementation")
    base_repository = base.get("repository")
    base_revision = base.get("revision")
    if not isinstance(base_repository, str) or not isinstance(base_revision, str):
        raise ValueError("base-model identity is invalid")
    fit.validate_snapshot_weight_index(Path(args.base_snapshot_dir))
    validation = validator.validate_training_packet(
        packet_root,
        expected_manifest_sha256=args.expected_manifest_sha256,
        corpus_dir=args.corpus_dir,
        expected_corpus_manifest_sha256=fit._require_sha256(
            source_manifest.get("manifest_sha256"),
            "corpus manifest digest",
        ),
        fit_probe_dir=args.fit_probe_dir,
        expected_fit_probe_manifest_sha256=fit._require_sha256(
            fit_probe.get("manifest_sha256"), "fit-probe manifest digest"),
        base_snapshot_dir=args.base_snapshot_dir,
        role=role,
        base_repository=base_repository,
        base_revision=base_revision,
        implementation_repo=args.implementation_repo,
        expected_implementation_commit=fit._require_revision(
            implementation.get("commit")),
        expected_implementation_tree=fit._require_revision(
            implementation.get("tree")),
    )

    records, corpus_binding = validator.validate_corpus(
        args.corpus_dir,
        role=role,
        expected_manifest_sha256=source_manifest["manifest_sha256"],
    )
    if corpus_binding != source:
        raise ValueError("diagnostic corpus binding drifted")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        packet_root / "tokenizer",
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise ValueError("saved tokenizer has no chat template")
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("saved tokenizer lacks pad or EOS token")
    run_config, _run_binding = validator._json_file(
        packet_root / "evidence" / "run-config.json",
        "run config",
        pretty=True,
    )
    tokenizer_config = _mapping(
        run_config.get("tokenizer"), "run-config tokenizer")
    max_seq_length = tokenizer_config.get("max_seq_length")
    if not isinstance(max_seq_length, int):
        raise ValueError("run-config maximum sequence length is invalid")

    tokenized = []
    for index, record in enumerate(records, start=1):
        rendered = validator._render_training_example(
            tokenizer, record, max_seq_length)
        tokenized.append({
            **rendered,
            "layer": record["layer"],
            "expected": dict(record["expected"]),
            "target_sha256": record["target_sha256"],
        })
        if index % 500 == 0 or index == len(records):
            print(f"diagnostic retokenized {index}/{len(records)} records",
                  flush=True)
    split_binding = _mapping(manifest.get("source_split"), "source split")
    modulus = split_binding.get("modulus")
    if not isinstance(modulus, int) or modulus < 2:
        raise ValueError("source split modulus is invalid")
    training, evaluation, observed_split = validator.source_disjoint_split(
        tokenized, role=role, modulus=modulus)
    if observed_split != split_binding:
        raise ValueError("diagnostic source split drifted")
    selection = _mapping(manifest.get("selection"), "training selection")
    if validator._selection_summary(evaluation) != selection.get("evaluation"):
        raise ValueError("diagnostic evaluation selection drifted")
    if canonical_sha256(sorted(
            record["record_id"] for record in evaluation)) != selection.get(
                "evaluation_record_ids_sha256"):
        raise ValueError("diagnostic evaluation identities drifted")
    if len(training) + len(evaluation) != len(tokenized):
        raise ValueError("diagnostic split record geometry drifted")
    contract = derive_first_branch_contract(tokenized)
    examples = prepare_branch_examples(evaluation, contract)
    if len(examples) != validation["evaluation_records"]:
        raise ValueError("diagnostic example count drifted from packet replay")
    static = {
        "packet": validation,
        "source_corpus": source,
        "source_split": split_binding,
        "selection": {
            "evaluation_record_ids_sha256": selection[
                "evaluation_record_ids_sha256"],
            "evaluation": selection["evaluation"],
        },
        "base_model": base,
        "fit_probe": fit_probe,
        "terminal_full_target_eval_loss": manifest["training"][
            "evaluation_metrics"]["eval_loss"],
        "contract": contract,
    }
    return manifest, static, examples


def _score_examples(
    args: argparse.Namespace,
    examples: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    # Recheck content before loading; the cache must remain trusted afterward.
    fit.validate_snapshot_weight_index(Path(args.base_snapshot_dir))
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if torch.cuda.device_count() != 1:
        raise ValueError("first-branch diagnostic requires one visible CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("visible CUDA GPU does not support bfloat16")
    package_versions = fit.validate_package_versions()
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    base = AutoModelForCausalLM.from_pretrained(
        args.base_snapshot_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(
        base, Path(args.packet_dir).resolve() / "adapter", is_trainable=False)
    model.config.use_cache = False
    model.eval()
    observations = []
    with torch.inference_mode():
        for index, example in enumerate(examples, start=1):
            input_ids = torch.tensor(
                [example["prefix_input_ids"]], dtype=torch.long, device="cuda")
            attention_mask = torch.ones_like(input_ids)
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            logits = output.logits[0, -1].float()
            correct_id = int(example["correct_token_id"])
            alternate_id = int(example["alternate_token_id"])
            if correct_id >= logits.numel() or alternate_id >= logits.numel():
                raise ValueError("branch token falls outside model vocabulary")
            correct_logit = logits[correct_id]
            alternate_logit = logits[alternate_id]
            difference = float((correct_logit - alternate_logit).item())
            observations.append({
                "layer": example["layer"],
                "passed": example["passed"],
                "full_vocabulary_nll": float(
                    (torch.logsumexp(logits, dim=0) - correct_logit).item()),
                "two_branch_nll": float(
                    (torch.logaddexp(correct_logit, alternate_logit)
                     - correct_logit).item()),
                "top1_correct": int(torch.argmax(logits).item()) == correct_id,
                "pairwise_outcome": (
                    "correct" if difference > 0.0
                    else "incorrect" if difference < 0.0
                    else "tie"
                ),
            })
            del output, logits
            if index % 50 == 0 or index == len(examples):
                print(f"scored first branch {index}/{len(examples)}", flush=True)
    elapsed = time.monotonic() - started
    metrics = summarize_observations(observations)
    runtime = {
        "packages": package_versions,
        "python": sys.version,
        "visible_gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_total_memory": torch.cuda.get_device_properties(0).total_memory,
        "peak_allocated_memory": torch.cuda.max_memory_allocated(),
        "peak_reserved_memory": torch.cuda.max_memory_reserved(),
        "elapsed_seconds": elapsed,
        "records_per_forward": 1,
        "full_kernel_determinism": False,
        "sampling_performed": False,
        "generation_performed": False,
    }
    del model, base
    torch.cuda.empty_cache()
    return metrics, runtime


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    """Authenticate inputs, score held branches, and publish one report."""
    output = _outside_repository(args.output, "diagnostic report")
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite report: {output}")
    git_identity = fit._git_identity()
    manifest, static, examples = _prepare_authenticated_examples(args)
    metrics, runtime = _score_examples(args, examples)
    implementation = {
        **git_identity,
        "script": _committed_file_binding(
            "scripts/english_judge_first_branch_diagnostic.py",
            Path(__file__).resolve(),
            git_identity,
        ),
        "requirements": _committed_file_binding(
            "scripts/requirements-english-judge-training.txt",
            SCRIPTS_ROOT / "requirements-english-judge-training.txt",
            git_identity,
        ),
    }
    body = {
        "schema": REPORT_SCHEMA,
        "mode": MODE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "non_authoritative": True,
        "implementation": implementation,
        "training_packet": {
            "path": str(Path(args.packet_dir).resolve()),
            "manifest_sha256": args.expected_manifest_sha256,
            "validation": static["packet"],
        },
        "base_model": static["base_model"],
        "fit_probe": static["fit_probe"],
        "source_corpus": static["source_corpus"],
        "source_split": static["source_split"],
        "selection": static["selection"],
        "objective": {
            "terminal_full_target_eval_loss": static[
                "terminal_full_target_eval_loss"],
            "terminal_full_target_eval_loss_capability_authority": False,
            "teacher_forced_common_prefix_only": True,
            "branch_token_excluded_from_input": True,
            "class_revealing_suffix_consumed": False,
            "unique_assistant_targets": static["contract"][
                "unique_target_count"],
        },
        "first_branch_contract": static["contract"],
        "metrics": metrics,
        "runtime": runtime,
        "row_identifiers_published": False,
        "row_bodies_published": False,
        "generation_performed": False,
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        **{key: False for key in AUTHORITY_FIELDS},
    }
    if manifest.get("protected_fixture_consumed") is not False \
            or manifest.get("scored_failure_rows_consumed") is not False:
        raise ValueError("training packet input posture drifted")
    return publish_report(output, body)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--fit-probe-dir", required=True)
    parser.add_argument("--base-snapshot-dir", required=True)
    parser.add_argument("--implementation-repo", default=str(REPO_ROOT))
    parser.add_argument("--output", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.expected_manifest_sha256 = fit._require_sha256(
            args.expected_manifest_sha256, "training manifest digest")
        args.output = str(_outside_repository(args.output, "diagnostic report"))
    except ValueError as error:
        parser.error(str(error))
    if os.path.lexists(args.output):
        parser.error("diagnostic report already exists")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.validate_only:
        _manifest, static, examples = _prepare_authenticated_examples(args)
        print(json.dumps({
            "schema": REPORT_SCHEMA,
            "mode": "validate_only",
            "training_packet": static["packet"],
            "source_split": static["source_split"],
            "selection": static["selection"],
            "first_branch_contract": static["contract"],
            "evaluation_examples": len(examples),
            "protected_fixture_consumed": False,
            "scored_failure_rows_consumed": False,
            **{key: False for key in AUTHORITY_FIELDS},
        }, indent=2, sort_keys=True))
        return 0
    report = run_diagnostic(args)
    print(
        f"first-branch diagnostic published: {args.output} "
        f"({report['report_sha256']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

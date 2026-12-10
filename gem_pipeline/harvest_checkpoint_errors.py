"""Harvest verified, dataset-bound student failures from one GEM checkpoint.

The live path is deliberately stricter than a compile-only model probe.  Every
prompt and hidden testbench comes from the exact verified strict-C source whose
canonical JSONL bytes are bound by the checkpoint sidecar.  Generated code is
always linked to that hidden testbench in the strict-C Docker sandbox.

Heavy dependencies remain lazy so importing this module needs neither Torch nor
Docker and its pure aggregation/output contracts stay hermetically testable.
"""

from dataclasses import dataclass
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.append(_SCRIPTS_DIR)
from checkpoint_error_profile import (  # noqa: E402
    validate_checkpoint_error_profile,
)
from source_revision import (  # noqa: E402
    recheck_source_revision,
    require_clean_source_revision,
)


COMPILE_ERROR = "compile_error"
SANITIZER = "sanitizer"
WRONG_OUTPUT = "wrong_output"
PROFILE_CATEGORIES = frozenset({COMPILE_ERROR, SANITIZER, WRONG_OUTPUT})

DEFAULT_TOKENIZER = "gem_pipeline/artifacts/tokenizer.think-v1.json"
DEFAULT_PROFILE_DIR = "strict_c_pipeline/error_profiles"
SCHEMA_VERSION = 2
_MAX_TORCH_SEED = 2**64 - 1

_DIRECT_KIND_CATEGORY = {
    "compilation": COMPILE_ERROR,
    "static_analysis": COMPILE_ERROR,
}
_UBSAN_RUNTIME_RE = re.compile(r":\d+:\d+: runtime error:")
_SANITIZER_MARKERS = (
    "addresssanitizer",
    "leaksanitizer",
    "undefinedbehaviorsanitizer",
    "heap-buffer-overflow",
    "stack-buffer-overflow",
    "global-buffer-overflow",
    "heap-use-after-free",
    "detected memory leaks",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class HarvestCase:
    """One exact verified instruction plus its hidden trusted oracle bench."""

    row_index: int
    instruction: str
    testbench: str


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    return _sha256_bytes(json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8"))


def _has_sanitizer_marker(errors: object) -> bool:
    if not isinstance(errors, (list, tuple)):
        return False
    blob = "\n".join(item for item in errors if isinstance(item, str)).lower()
    return bool(_UBSAN_RUNTIME_RE.search(blob)) or any(
        marker in blob for marker in _SANITIZER_MARKERS)


def classify_student_failure(result: object) -> str | None:
    """Map one gate result to a target category, excluding inconclusive kinds."""
    if not isinstance(result, dict) or result.get("success"):
        return None
    kind = result.get("failure_kind")
    if kind in _DIRECT_KIND_CATEGORY:
        return _DIRECT_KIND_CATEGORY[str(kind)]
    if kind == "testbench_rejection":
        return SANITIZER if _has_sanitizer_marker(
            result.get("errors")) else WRONG_OUTPUT
    return None


def build_error_profile(results: Iterable[object]) -> dict[str, int]:
    histogram: dict[str, int] = {}
    for result in results:
        category = classify_student_failure(result)
        if category is not None:
            histogram[category] = histogram.get(category, 0) + 1
    return histogram


def _verified_rows(document: object, source: str) -> list[dict[str, Any]]:
    if isinstance(document, list):
        rows = document
    elif isinstance(document, dict) and isinstance(document.get("samples"), list):
        rows = document["samples"]
    else:
        raise ValueError(
            f"{source}: expected a verified dataset array or object-valued samples list")
    if not rows:
        raise ValueError(f"{source}: verified dataset is empty")
    clean: list[dict[str, Any]] = []
    for index, item in enumerate(rows):
        quad = item.get("quadruplet") if isinstance(item, dict) else None
        verification = item.get("verification") if isinstance(item, dict) else None
        if (not isinstance(quad, dict)
                or item.get("verified") is not True
                or not isinstance(verification, dict)
                or verification.get("success") is not True):
            raise ValueError(
                f"{source}: row {index} is not verified by a successful persisted oracle")
        for field in ("instruction", "testbench"):
            value = quad.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{source}: verified row {index} has no non-empty {field}")
        clean.append(item)
    return clean


def load_verified_harvest_cases(
    dataset_json: str,
    *,
    expected_jsonl_sha256: str,
    converter: Callable[..., object],
) -> tuple[list[HarvestCase], dict[str, Any]]:
    """Snapshot a verified source and prove it regenerates the bound JSONL bytes."""
    if not isinstance(expected_jsonl_sha256, str) or not _SHA256_RE.fullmatch(
            expected_jsonl_sha256):
        raise ValueError("checkpoint run_config.jsonl_sha256 must be lowercase SHA-256")

    from checkpoint_metadata import snapshot_regular_file

    with snapshot_regular_file(
            dataset_json, label="verified harvest dataset") as snapshot:
        with tempfile.TemporaryDirectory(prefix="cmodels-harvest-dataset-") as tmp:
            held_json = os.path.join(tmp, "dataset.json")
            regenerated_jsonl = os.path.join(tmp, "dataset.jsonl")
            with snapshot.open_binary() as source, open(held_json, "wb") as target:
                shutil.copyfileobj(source, target)
            converter(
                held_json,
                regenerated_jsonl,
                require_verification=True,
            )
            actual_jsonl_sha256 = _sha256_file(regenerated_jsonl)
            if actual_jsonl_sha256 != expected_jsonl_sha256:
                raise ValueError(
                    "verified dataset canonical JSONL SHA-256 mismatch: "
                    f"checkpoint={expected_jsonl_sha256} regenerated="
                    f"{actual_jsonl_sha256}")
        with snapshot.open_text() as source:
            try:
                document = json.load(source)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{dataset_json}: malformed verified dataset JSON: {exc}") from exc
        rows = _verified_rows(document, dataset_json)
        cases = [
            HarvestCase(
                row_index=index,
                instruction=item["quadruplet"]["instruction"],
                testbench=item["quadruplet"]["testbench"],
            )
            for index, item in enumerate(rows)
        ]
        snapshot.assert_unchanged()
        provenance = {
            "dataset": dataset_json,
            "dataset_sha256": snapshot.sha256,
            "dataset_rows": len(cases),
            "jsonl_sha256": actual_jsonl_sha256,
        }
    return cases, provenance


def select_harvest_cases(
    cases: Sequence[HarvestCase], *, sample_count: int, seed: int,
) -> list[HarvestCase]:
    """Choose one reproducible ordered subset without mutating global RNG state."""
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) \
            or sample_count < 0:
        raise ValueError(f"sample_count must be an int >= 0, got {sample_count!r}")
    if not cases:
        raise ValueError("cannot select from an empty verified case set")
    if sample_count == 0:
        return list(cases)
    if sample_count > len(cases):
        raise ValueError(
            f"sample_count={sample_count} exceeds verified cases={len(cases)}")
    return random.Random(seed).sample(list(cases), sample_count)


def selected_case_digest(cases: Sequence[HarvestCase]) -> str:
    """Bind selected order and the complete hidden prompt/testbench bytes."""
    return _canonical_digest([
        {
            "row_index": case.row_index,
            "instruction": case.instruction,
            "testbench": case.testbench,
        }
        for case in cases
    ])


def harvest(
    cases: Sequence[HarvestCase],
    rollout_group_fn: Callable[[HarvestCase], Sequence[Mapping[str, object]]],
    verify_fn: Callable[[Mapping[str, object], HarvestCase], Mapping[str, object]],
) -> tuple[dict[str, int], dict[str, Any], str]:
    """Roll out each case group and classify exact ordered results."""
    histogram: dict[str, int] = {}
    raw_failure_kinds: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    classified = passed = excluded = rollouts = 0

    for case in cases:
        candidates = rollout_group_fn(case)
        if not isinstance(candidates, Sequence) or isinstance(
                candidates, (str, bytes, bytearray)):
            raise TypeError("rollout_group_fn must return a candidate sequence")
        for group_index, candidate in enumerate(candidates):
            rollouts += 1
            code = candidate.get("code") if isinstance(candidate, Mapping) else None
            closed = candidate.get("reasoning_closed") if isinstance(
                candidate, Mapping) else None
            if closed is not True or not isinstance(code, str) or not code.strip():
                result: Mapping[str, object] = {
                    "success": False,
                    "failure_kind": "no_generation",
                    "errors": ["completion did not close reasoning with non-empty code"],
                }
            else:
                result = verify_fn(candidate, case)
                if not isinstance(result, Mapping):
                    raise TypeError("verify_fn must return a result mapping")

            success = result.get("success") is True
            kind = result.get("failure_kind")
            if success:
                passed += 1
                category = None
            else:
                kind_key = str(kind) if isinstance(kind, str) and kind else "unknown"
                raw_failure_kinds[kind_key] = raw_failure_kinds.get(kind_key, 0) + 1
                category = classify_student_failure(dict(result))
                if category is None:
                    excluded += 1
                else:
                    histogram[category] = histogram.get(category, 0) + 1
                    classified += 1

            errors = result.get("errors")
            error_strings = (
                [item for item in errors if isinstance(item, str)]
                if isinstance(errors, (list, tuple)) else [])
            records.append({
                "row_index": case.row_index,
                "group_index": group_index,
                "candidate_sha256": _sha256_bytes(
                    code.encode("utf-8") if isinstance(code, str) else b""),
                "reasoning_closed": closed is True,
                "success": success,
                "failure_kind": kind if isinstance(kind, str) else None,
                "category": category,
                "errors_sha256": _canonical_digest(error_strings),
                "verification_sha256": _canonical_digest(dict(result)),
            })

    stats = {
        "cases": len(cases),
        "rollouts": rollouts,
        "classified": classified,
        "excluded": excluded,
        "passed": passed,
        "raw_failure_kinds": dict(sorted(raw_failure_kinds.items())),
    }
    return histogram, stats, _canonical_digest(records)


def _validate_histogram(histogram: object) -> dict[str, int]:
    if not isinstance(histogram, dict):
        raise ValueError("histogram must be an object")
    clean: dict[str, int] = {}
    for category, count in histogram.items():
        if category not in PROFILE_CATEGORIES:
            raise ValueError(f"unknown error-profile category {category!r}")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                f"histogram[{category!r}] must be a non-negative int")
        clean[str(category)] = count
    return clean


def _paths_alias(first: str, second: str) -> bool:
    first_abs = os.path.normcase(os.path.abspath(first))
    second_abs = os.path.normcase(os.path.abspath(second))
    if first_abs == second_abs or os.path.normcase(os.path.realpath(first)) == \
            os.path.normcase(os.path.realpath(second)):
        return True
    if os.path.lexists(first) and os.path.lexists(second):
        try:
            return os.path.samefile(first, second)
        except OSError:
            return False
    return False


def _validate_output_target(
    path: str, *, protected_paths: Iterable[str] = (), overwrite: bool = False,
) -> None:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("output profile path must be a non-empty string")
    for protected in protected_paths:
        if protected and _paths_alias(path, protected):
            raise ValueError(
                f"output profile {path!r} aliases protected input {protected!r}")
    if os.path.islink(path):
        raise ValueError(f"output profile must not be a symlink: {path}")
    if os.path.lexists(path) and not os.path.isfile(path):
        raise ValueError(f"output profile must be a regular file: {path}")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(
            f"output profile already exists: {path}; pass --overwrite intentionally")


def write_error_profile(
    path: str,
    histogram: object,
    provenance: object,
    *,
    overwrite: bool = False,
    protected_paths: Iterable[str] = (),
) -> str:
    """Atomically publish validated JSON without clobbering by default."""
    clean_histogram = _validate_histogram(histogram)
    if not isinstance(provenance, Mapping):
        raise ValueError("profile provenance must be an object")
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    _validate_output_target(
        path, protected_paths=protected_paths, overwrite=overwrite)
    document = {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "gem_pipeline/harvest_checkpoint_errors.py",
        "provenance": dict(provenance),
        "histogram": clean_histogram,
    }
    descriptor, temporary = tempfile.mkstemp(
        prefix=".harvest-profile-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o644)
            json.dump(
                document, handle, indent=2, sort_keys=True,
                allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            os.unlink(temporary)
        return path
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _default_profile_path(checkpoint_path: str, checkpoint_sha256: str) -> str:
    stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    return os.path.join(
        DEFAULT_PROFILE_DIR, f"{stem}-{checkpoint_sha256[:12]}.json")


def _load_student_model(args: Any):
    from checkpoint_metadata import (
        CheckpointMetadataError,
        load_checkpoint_consumer_bundle,
    )
    from main import TrainingRunConfig, create_train_from_scratch_trainer
    from tokenizer import ReasoningTokenizer

    try:
        with load_checkpoint_consumer_bundle(
            args.checkpoint,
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
        ) as bundle:
            architecture = dict(bundle.architecture)
            run_config = dict(bundle.snapshot.run_config or {})
            if bundle.snapshot.tokenizer_sha256 is None:
                raise CheckpointMetadataError(
                    "checkpoint consumer bundle lost its tokenizer snapshot")
            tokenizer = ReasoningTokenizer.from_bytes(
                bundle.snapshot.read_tokenizer_bytes(),
                source=f"snapshot of {args.tokenizer}",
            )
            trainer = create_train_from_scratch_trainer(
                TrainingRunConfig(
                    mode="scratch", vocab_size=tokenizer.vocab_size,
                    **architecture),
                with_reference=False,
                tokenizer=tokenizer,
            )
            trainer.model.load_state_dict(bundle.state)
            trainer.model.eval()
            for field, value in architecture.items():
                setattr(args, field, value)
            from reasoning_envelope import reasoning_format_from_run_config
            args._reasoning_format = reasoning_format_from_run_config(run_config)
            args._loaded_architecture = architecture
            args._loaded_run_config = run_config
            args._loaded_checkpoint_sha256 = bundle.snapshot.checkpoint_sha256
            if bundle.snapshot.sidecar_sha256 is None:
                raise CheckpointMetadataError(
                    "checkpoint harvest requires a training-state sidecar")
            args._loaded_training_state_sha256 = (
                bundle.snapshot.sidecar_sha256)
            args._loaded_tokenizer_sha256 = bundle.snapshot.tokenizer_sha256
            return trainer.model, tokenizer, trainer.device
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc


def _load_strict_c_runtime():
    """Activate strict-C's ``src`` safely, then restore GEM's ``main`` priority."""
    from src_root_loader import activate_src_root

    activate_src_root("strict_c_pipeline")
    from src.generation.converter import convert_to_jsonl
    from src.generation.mutation import OPERATOR_CATEGORY
    from src.verification.engine import VerificationEngine

    if not {SANITIZER, WRONG_OUTPUT} <= set(OPERATOR_CATEGORY.values()):
        raise RuntimeError(
            "strict-C mutation categories drifted from harvester categories")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry) != here]
    sys.path.insert(0, here)
    return VerificationEngine, convert_to_jsonl


def _rollout_group(
    model: object, tokenizer: object, case: HarvestCase, args: Any, device: object,
) -> list[dict[str, Any]]:
    from reasoning_envelope import prompt_with_reasoning_seed
    from run_grpo_reinforcement import build_rollout_batch

    prompt = prompt_with_reasoning_seed(
        case.instruction, tokenizer, args._reasoning_format)
    _ids, _mask, candidates = build_rollout_batch(
        model,
        tokenizer,
        prompt,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        seq_len=args.seq_len,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )
    return candidates


def _seed_rollout_rng(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def _validate_cli_args(args: Any) -> None:
    if isinstance(args.sample_count, bool) or not isinstance(args.sample_count, int) \
            or args.sample_count < 0:
        raise ValueError("--sample-count must be an int >= 0")
    if isinstance(args.group_size, bool) or not isinstance(args.group_size, int) \
            or args.group_size < 2:
        raise ValueError("--group-size must be an int >= 2")
    if isinstance(args.max_new_tokens, bool) \
            or not isinstance(args.max_new_tokens, int) \
            or args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be a positive int")
    if args.seq_len is not None and (
            isinstance(args.seq_len, bool) or not isinstance(args.seq_len, int)
            or args.seq_len < 1):
        raise ValueError("--seq-len must be a positive int when supplied")
    if isinstance(args.temperature, bool) \
            or not isinstance(args.temperature, (int, float)) \
            or not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("--temperature must be a finite positive number")
    if isinstance(args.top_k, bool) or not isinstance(args.top_k, int) \
            or args.top_k < 1:
        raise ValueError("--top-k must be a positive int")
    if isinstance(args.seed, bool) or not isinstance(args.seed, int) \
            or not 0 <= args.seed <= _MAX_TORCH_SEED:
        raise ValueError("--seed must be an int in [0, 2**64-1]")


def _verify_tokenizer_manifest(args: Any) -> tuple[str, str]:
    from checkpoint_metadata import snapshot_regular_file

    expected = args._loaded_run_config.get("tokenizer_manifest_sha256")
    if not isinstance(expected, str) or not _SHA256_RE.fullmatch(expected):
        raise ValueError(
            "checkpoint run_config lacks tokenizer_manifest_sha256 provenance")
    manifest_path = args.tokenizer + ".manifest.json"
    with snapshot_regular_file(
            manifest_path, label="tokenizer manifest") as snapshot:
        if snapshot.sha256 != expected:
            raise ValueError(
                "tokenizer manifest SHA-256 mismatch: checkpoint="
                f"{expected} actual={snapshot.sha256}")
        return manifest_path, snapshot.sha256


def _runtime_identity(device: object) -> dict[str, Any]:
    import platform
    import torch

    identity = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda) if torch.version.cuda else None,
        "device": str(device),
        "deterministic_algorithms": True,
    }
    if getattr(device, "type", str(device).split(":", 1)[0]) == "cuda":
        identity["cuda_device"] = torch.cuda.get_device_name(str(device))
    return identity


def _resolve_verifier_toolchain(verifier: object) -> dict[str, str]:
    reference = str(getattr(verifier, "container_image", ""))
    if not reference:
        raise RuntimeError("strict-C verifier has no container image")
    try:
        image_id = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", reference],
            text=True,
            timeout=30,
        ).strip()
        gcc_version = subprocess.check_output(
            ["docker", "run", "--rm", image_id, "gcc", "--version"],
            text=True,
            timeout=60,
        ).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        raise RuntimeError(
            f"could not bind strict-C verifier toolchain {reference!r}: {exc}") from exc
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise RuntimeError(f"Docker returned invalid verifier image ID {image_id!r}")
    if not gcc_version:
        raise RuntimeError("verifier container returned an empty GCC version")
    return {
        "container_image_reference": reference,
        "container_image": image_id,
        "gcc_version": gcc_version,
    }


def _training_state_path(checkpoint: str) -> str:
    root, extension = os.path.splitext(checkpoint)
    return f"{root}.train_state{extension or '.pt'}"


def main(argv: Sequence[str] | None = None) -> str:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Harvest dataset-bound checkpoint failures with verified hidden "
            "testbenches in the strict-C sandbox."))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-json", required=True,
                        help="Verified strict-C source JSON bound to the checkpoint JSONL.")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--out", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sample-count", type=int, default=200,
                        help="Seeded verified rows to sample (0 = all).")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-kv-heads", type=int, default=None)
    parser.add_argument("--rope-theta", type=float, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    mla = parser.add_mutually_exclusive_group()
    mla.add_argument("--use-mla", dest="use_mla", action="store_true")
    mla.add_argument("--no-use-mla", dest="use_mla", action="store_false")
    parser.set_defaults(use_mla=None)
    moe = parser.add_mutually_exclusive_group()
    moe.add_argument("--use-moe", dest="use_moe", action="store_true")
    moe.add_argument("--no-use-moe", dest="use_moe", action="store_false")
    parser.set_defaults(use_moe=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--moe-top-k", type=int, default=None)
    parser.add_argument("--moe-aux-coef", type=float, default=None)
    args = parser.parse_args(argv)

    try:
        _validate_cli_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    source_revision = require_clean_source_revision(
        purpose="checkpoint-error harvest")

    initial_inputs = [
        args.checkpoint,
        _training_state_path(args.checkpoint),
        args.tokenizer,
        args.tokenizer + ".manifest.json",
        args.dataset_json,
    ]
    if args.out is not None:
        _validate_output_target(
            args.out, protected_paths=initial_inputs, overwrite=args.overwrite)

    VerificationEngine, converter = _load_strict_c_runtime()
    model, tokenizer, device = _load_student_model(args)
    if args.top_k > tokenizer.vocab_size:
        parser.error(f"--top-k must be <= tokenizer vocab {tokenizer.vocab_size}")

    run_config = args._loaded_run_config
    expected_jsonl_sha256 = run_config.get("jsonl_sha256")
    cases, dataset_provenance = load_verified_harvest_cases(
        args.dataset_json,
        expected_jsonl_sha256=expected_jsonl_sha256,
        converter=converter,
    )
    selected = select_harvest_cases(
        cases, sample_count=args.sample_count, seed=args.seed)
    manifest_path, manifest_sha256 = _verify_tokenizer_manifest(args)
    output = args.out or _default_profile_path(
        args.checkpoint, args._loaded_checkpoint_sha256)
    protected_inputs = [*initial_inputs, manifest_path]
    _validate_output_target(
        output, protected_paths=protected_inputs, overwrite=args.overwrite)

    _seed_rollout_rng(args.seed)
    verifier_probe = VerificationEngine(
        container_mode=True, require_distinct_outputs=True)
    verifier_toolchain = _resolve_verifier_toolchain(verifier_probe)
    verifier = VerificationEngine(
        container_mode=True,
        container_image=verifier_toolchain["container_image"],
        require_distinct_outputs=True,
    )

    def rollout_group(case: HarvestCase):
        return _rollout_group(model, tokenizer, case, args, device)

    def verify(candidate: Mapping[str, object], case: HarvestCase):
        # The model never sees or supplies this bench.  It comes only from the
        # exact verified source snapshot and execution is always sandboxed.
        return verifier.verify_c_code(
            str(candidate["code"]), case.testbench, link=True)

    histogram, stats, result_digest = harvest(
        selected, rollout_group, verify)
    provenance = {
        "checkpoint": args.checkpoint,
        "source_revision": source_revision,
        "checkpoint_sha256": args._loaded_checkpoint_sha256,
        "checkpoint_training_state_sha256": (
            args._loaded_training_state_sha256),
        "tokenizer": args.tokenizer,
        "tokenizer_sha256": args._loaded_tokenizer_sha256,
        "tokenizer_manifest": manifest_path,
        "tokenizer_manifest_sha256": manifest_sha256,
        **dataset_provenance,
        "reasoning_format": args._reasoning_format,
        "architecture": args._loaded_architecture,
        "selected_case_sha256": selected_case_digest(selected),
        "result_sha256": result_digest,
        "sampling": {
            "seed": args.seed,
            "sample_count": len(selected),
            "group_size": args.group_size,
            "max_new_tokens": args.max_new_tokens,
            "seq_len": args.seq_len,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "greedy": False,
        },
        "verifier": {
            "container_mode": True,
            **verifier_toolchain,
            "link": True,
            "require_distinct_outputs": True,
            "exec_timeout": verifier.exec_timeout,
            "docker_timeout": verifier.docker_timeout,
            "exec_cpus": verifier.exec_cpus,
            "exec_memory": verifier.exec_memory,
        },
        "runtime": _runtime_identity(device),
        "stats": stats,
    }
    validate_checkpoint_error_profile({
        "schema_version": SCHEMA_VERSION,
        "generated_by": "gem_pipeline/harvest_checkpoint_errors.py",
        "provenance": provenance,
        "histogram": histogram,
    }, source="generated checkpoint-error profile")
    recheck_source_revision(
        source_revision, purpose="checkpoint-error harvest publication")
    write_error_profile(
        output,
        histogram,
        provenance,
        overwrite=args.overwrite,
        protected_paths=protected_inputs,
    )
    print(
        f"Wrote dataset-bound checkpoint-error profile to {output}: "
        f"{histogram} stats={stats}",
        flush=True,
    )
    return output


if __name__ == "__main__":
    main()

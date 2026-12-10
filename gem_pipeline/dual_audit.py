import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import os
import secrets
import sys
import tempfile

# gem_pipeline modules (trainer/model/tokenizer) do not depend on either pipeline's 'src'.
root_dir = os.getcwd()
sys.path.insert(0, os.path.join(root_dir, "gem_pipeline"))
from main import create_train_from_scratch_trainer, TrainingRunConfig
from checkpoint_metadata import (
    CheckpointMetadataError,
    load_checkpoint_consumer_bundle,
)
from src_root_loader import activate_src_root
from tokenizer import ReasoningTokenizer
from reasoning_envelope import split_reasoning_response
from holdout_v2 import load_holdout_v2
from judge_authority import (
    SEMANTIC_ROLE,
    THOUGHT_ROLE,
    JudgeSourceAuthority,
    canonical_sha256,
    format_utc,
    hold_judge_source_authority,
    validate_case_authority_evidence,
    validate_judge_descriptor,
)
from model_lineage_authority import (
    ModelLineageSourceAuthority,
    hold_model_lineage_authority,
)

# Defensive hardening per c-strict T00:44Z LOW forward-looking finding:
# the gold/holdout/eval read path is v2-INTOLERANT today but currently SAFE
# only because the producers still emit bare arrays. Routing through the SSOT
# makes I-8 invariant "every dataset READ is v2-tolerant" regardless of how
# the input is produced — future-proofs the invariant + closes the latent
# silent-misread surface (the same shape-class as the codex F1 bug, just in
# the audit/eval lane). load_verified_dataset accepts both shapes by design.
# File-relative path (not os.getcwd()) so import works regardless of caller CWD.
_GEM_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_GEM_DIR), "scripts")
_VERIFIED_DATASET_IO = os.path.join(_SCRIPTS_DIR, "verified_dataset_io.py")
_verified_dataset_spec = importlib.util.spec_from_file_location(
    "verified_dataset_io", _VERIFIED_DATASET_IO)
if _verified_dataset_spec is None or _verified_dataset_spec.loader is None:
    raise ImportError(f"Could not load verified_dataset_io from {_VERIFIED_DATASET_IO}")
_verified_dataset_module = importlib.util.module_from_spec(_verified_dataset_spec)
_verified_dataset_loader = _verified_dataset_spec.loader
_verified_dataset_loader.exec_module(_verified_dataset_module)
load_verified_dataset = _verified_dataset_module.load_verified_dataset

# Both pipelines ship a top-level package literally named 'src' with internal
# 'from src...' imports, so they cannot be co-resident. The two audits run
# sequentially, so each one activates its own pipeline before importing.
PIPELINE_ROOTS = ("strict_c_pipeline", "english_meaning_pipeline")

DEFAULT_CHECKPOINT = (
    "gem_pipeline/checkpoints/think_v1/combined_english_c_weights.pt")
DEFAULT_TOKENIZER = "gem_pipeline/artifacts/tokenizer.think-v1.json"
DEFAULT_MAX_NEW_TOKENS = 512


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the combined strict-C and English checkpoint audit.",
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument(
        "--c-limit",
        type=int,
        default=None,
        help="Limit strict-C benchmark rows; default audits the full holdout.",
    )
    parser.add_argument(
        "--skip-english",
        action="store_true",
        help=(
            "Explicitly run a C-only audit. Without this flag, a missing "
            "OPENAI_API_KEY is a fatal incomplete-dual-audit error."
        ),
    )
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-kv-heads", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--rope-theta", type=float, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    mla_group = parser.add_mutually_exclusive_group()
    mla_group.add_argument("--use-mla", dest="use_mla", action="store_true")
    mla_group.add_argument("--no-use-mla", dest="use_mla", action="store_false")
    parser.set_defaults(use_mla=None)
    moe_group = parser.add_mutually_exclusive_group()
    moe_group.add_argument("--use-moe", dest="use_moe", action="store_true")
    moe_group.add_argument("--no-use-moe", dest="use_moe", action="store_false")
    parser.set_defaults(use_moe=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--moe-top-k", type=int, default=None)
    parser.add_argument("--moe-aux-coef", type=float, default=None)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=(
            "Maximum new tokens to generate during eval. Default is bounded "
            "for routine full-holdout audits; pass a larger value explicitly "
            "for long-context completion probes."
        ),
    )
    parser.add_argument("--capability-holdout-v2-manifest", default=None)
    parser.add_argument(
        "--english-judge-authority",
        default=None,
        help="Independent judge identity; must exactly match holdout-v2.",
    )
    parser.add_argument(
        "--candidate-judge-lineage-attestation",
        default=None,
        help=(
            "Signed common-lineage mapping for the exact candidate bundle "
            "and both manifest-bound judges; required in capability mode."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write a bound combined capability report (required in capability mode).",
    )
    return parser


def validate_capability_args(args) -> None:
    if not args.capability_holdout_v2_manifest:
        return
    if args.c_limit is not None:
        raise SystemExit("capability mode requires the complete bound holdout")
    if args.skip_english:
        raise SystemExit("capability mode requires both Strict-C and English lanes")
    if not args.english_judge_authority:
        raise SystemExit("capability mode requires --english-judge-authority")
    if not args.candidate_judge_lineage_attestation:
        raise SystemExit(
            "capability mode requires "
            "--candidate-judge-lineage-attestation")
    if not args.output:
        raise SystemExit("capability mode requires --output for its bound report")


def load_capability_inputs(manifest_path, english_judge_authority):
    with load_holdout_v2(manifest_path) as bundle:
        if english_judge_authority != bundle.english_judge_authority:
            raise SystemExit(
                "--english-judge-authority does not match holdout-v2 manifest")
        return (
            list(bundle.strict_c_rows),
            list(bundle.english_rows),
            {
                "schema_version": 2,
                "kind": "capability_holdout_v2",
                "manifest_path": os.path.abspath(manifest_path),
                "manifest_sha256": bundle.manifest_sha256,
                "strict_c_rows": len(bundle.strict_c_rows),
                "english_rows": len(bundle.english_rows),
                "strict_c_family_counts": dict(bundle.strict_c_family_counts),
                "mutation_catalog": list(bundle.mutation_catalog),
                "english_judge_authority": bundle.english_judge_authority,
                "english_judge_descriptor": dict(
                    bundle.english_judge_descriptor),
                "complete_holdout": True,
                "sandbox_required": True,
            },
        )


def validate_capability_candidate_lineage(
    capability_authority,
    source_authority,
    candidate_model_inputs,
    lineage_source_authority,
    *,
    observation_time=None,
):
    """Authenticate candidate/judge independence before model generation."""
    if not isinstance(capability_authority, dict):
        raise SystemExit("capability English judge authority is missing")
    descriptor = capability_authority.get("english_judge_descriptor")
    if not isinstance(descriptor, dict):
        raise SystemExit("capability English judge descriptor is missing")
    if lineage_source_authority is None:
        raise SystemExit(
            "capability candidate-judge lineage attestation is missing")
    if not isinstance(
            lineage_source_authority, ModelLineageSourceAuthority):
        raise SystemExit(
            "capability candidate-judge lineage authority is invalid")
    observed = observation_time or datetime.now(timezone.utc)
    try:
        deployments = validate_judge_descriptor(
            descriptor,
            observation_time=observed,
            source_authority=source_authority,
        )
    except (ImportError, ValueError) as exc:
        raise SystemExit(
            f"capability English judge descriptor is not authoritative: {exc}"
        ) from exc
    if not isinstance(candidate_model_inputs, dict):
        raise SystemExit(
            "capability English candidate checkpoint authority is missing")
    candidate_checkpoint_sha256 = candidate_model_inputs.get(
        "checkpoint_sha256")
    if (
        not isinstance(candidate_checkpoint_sha256, str)
        or len(candidate_checkpoint_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in candidate_checkpoint_sha256)
    ):
        raise SystemExit(
            "capability English candidate checkpoint digest is invalid")
    for role, deployment in deployments.items():
        if candidate_checkpoint_sha256 == deployment["payload"][
                "artifact_sha256"]:
            raise SystemExit(
                "capability English candidate checkpoint is the exact "
                f"{role} judge artifact; self-grading is forbidden")
    judge_roots = {
        role: deployment["trust_root"]
        for role, deployment in deployments.items()
    }
    try:
        lineage_binding = lineage_source_authority.validate(
            candidate_model_inputs,
            deployments,
            judge_roots,
            observation_time=observed,
        )
    except ValueError as exc:
        raise SystemExit(
            "capability candidate-judge lineage mapping is not authoritative: "
            f"{exc}"
        ) from exc
    return deployments, dict(lineage_binding)


def build_capability_english_verifier(
    verifier_class,
    api_key,
    capability_authority,
    source_authority,
    candidate_model_inputs,
    lineage_source_authority,
    expected_lineage_binding=None,
):
    """Construct the exact manifest-attested English judge deployment pair."""
    if not isinstance(capability_authority, dict):
        raise SystemExit("capability English judge authority is missing")
    descriptor = capability_authority.get("english_judge_descriptor")
    if not isinstance(descriptor, dict):
        raise SystemExit("capability English judge descriptor is missing")
    deployments, lineage_binding = validate_capability_candidate_lineage(
        capability_authority,
        source_authority,
        candidate_model_inputs,
        lineage_source_authority,
    )
    if (
        expected_lineage_binding is not None
        and lineage_binding != expected_lineage_binding
    ):
        raise SystemExit(
            "capability candidate-judge lineage authority changed after "
            "preflight")
    semantic = deployments[SEMANTIC_ROLE]["payload"]
    thought = deployments[THOUGHT_ROLE]["payload"]
    verifier = verifier_class(
        api_key=api_key,
        model_name=semantic.get("model_name"),
        base_url=semantic.get("endpoint"),
        adversarial_mode=True,
        thought_judge_url=thought.get("endpoint"),
        require_thought=True,
        judge_temperature=0,
    )
    if verifier.thought_judge_independent is not True:
        raise SystemExit(
            "capability English thought judge is not runtime-independent")
    verifier.semantic_judge_attestation = dict(
        descriptor["semantic_adversarial_judge"])
    verifier.semantic_judge_trust_root = dict(
        descriptor["semantic_adversarial_trust_root"])
    verifier.thought_judge_attestation = dict(descriptor["thought_judge"])
    verifier.thought_judge_trust_root = dict(descriptor["thought_trust_root"])
    verifier.evaluation_judge_deployments = deployments
    verifier.evaluation_judge_source_authority = source_authority
    verifier.evaluation_judge_authority = capability_authority.get(
        "english_judge_authority")
    verifier.evaluation_judge_descriptor = dict(descriptor)
    verifier.candidate_model_inputs = dict(candidate_model_inputs)
    verifier.candidate_judge_lineage_authority = dict(lineage_binding)
    verifier.model_lineage_source_authority = lineage_source_authority
    return verifier


def capability_english_runtime_authority(verifier, source_authority):
    """Bind the live verifier configuration used by the English audit lane."""
    semantic = getattr(verifier, "semantic_judge_attestation", None)
    semantic_root = getattr(verifier, "semantic_judge_trust_root", None)
    thought = getattr(verifier, "thought_judge_attestation", None)
    thought_root = getattr(verifier, "thought_judge_trust_root", None)
    descriptor = getattr(verifier, "evaluation_judge_descriptor", None)
    authority = getattr(verifier, "evaluation_judge_authority", None)
    candidate_inputs = getattr(verifier, "candidate_model_inputs", None)
    lineage_binding = getattr(
        verifier, "candidate_judge_lineage_authority", None)
    lineage_source_authority = getattr(
        verifier, "model_lineage_source_authority", None)
    if (not isinstance(semantic, dict)
            or not isinstance(semantic_root, dict)
            or not isinstance(thought, dict)
            or not isinstance(thought_root, dict)
            or not isinstance(descriptor, dict)
            or not isinstance(authority, str)
            or not isinstance(candidate_inputs, dict)
            or not isinstance(lineage_binding, dict)
            or not isinstance(
                lineage_source_authority, ModelLineageSourceAuthority)):
        raise SystemExit("capability English runtime judge attestations are missing")

    try:
        deployments = validate_judge_descriptor(
            descriptor,
            observation_time=datetime.now(timezone.utc),
            semantic_endpoint=getattr(verifier, "base_url", None),
            thought_endpoint=getattr(verifier, "thought_judge_url", None),
            source_authority=source_authority,
        )
    except (ImportError, ValueError) as exc:
        raise SystemExit(
            f"capability English runtime judge attestation is invalid: {exc}") from exc
    if (
        semantic != descriptor.get("semantic_adversarial_judge")
        or semantic_root != descriptor.get("semantic_adversarial_trust_root")
        or thought != descriptor.get("thought_judge")
        or thought_root != descriptor.get("thought_trust_root")
    ):
        raise SystemExit("capability English runtime judge attestation was substituted")
    semantic_payload = deployments[SEMANTIC_ROLE]["payload"]
    thought_payload = deployments[THOUGHT_ROLE]["payload"]

    def endpoint(value):
        return str(value).rstrip("/")

    expected = {
        "model_name": semantic_payload.get("model_name"),
        "base_url": endpoint(semantic_payload.get("endpoint")),
        "thought_judge_url": endpoint(thought_payload.get("endpoint")),
        "adversarial_mode": True,
        "require_thought": True,
        "thought_judge_independent": True,
        "judge_temperature": 0.0,
    }
    actual = {
        "model_name": getattr(verifier, "model_name", None),
        "base_url": endpoint(getattr(verifier, "base_url", None)),
        "thought_judge_url": endpoint(
            getattr(verifier, "thought_judge_url", None)),
        "adversarial_mode": getattr(verifier, "adversarial_mode", None),
        "require_thought": getattr(verifier, "require_thought", None),
        "thought_judge_independent": getattr(
            verifier, "thought_judge_independent", None),
        "judge_temperature": getattr(verifier, "judge_temperature", None),
    }
    if actual != expected:
        raise SystemExit(
            "capability English runtime judge differs from manifest attestation")
    try:
        current_lineage_binding = lineage_source_authority.validate(
            candidate_inputs,
            deployments,
            {
                role: deployment["trust_root"]
                for role, deployment in deployments.items()
            },
            observation_time=datetime.now(timezone.utc),
        )
    except ValueError as exc:
        raise SystemExit(
            "capability candidate-judge lineage authority is no longer valid: "
            f"{exc}") from exc
    if dict(current_lineage_binding) != lineage_binding:
        raise SystemExit(
            "capability candidate-judge lineage authority was substituted")
    return {
        "evaluation_judge_authority": authority,
        "evaluation_judge_descriptor": dict(descriptor),
        "candidate_judge_lineage_authority": dict(lineage_binding),
        "runtime_configuration": actual,
    }


def build_capability_judge_authority_request(
    capability_authority,
    source_state,
    model_inputs,
    lineage_binding,
    *,
    max_new_tokens,
    seq_len,
    started_at=None,
    session_nonce=None,
):
    """Bind the exact model, source, and common-lineage evaluation request."""
    for value, label in (
        (capability_authority, "capability authority"),
        (source_state, "capability source state"),
        (model_inputs, "capability model inputs"),
        (lineage_binding, "candidate-judge lineage authority"),
    ):
        if not isinstance(value, dict):
            raise RuntimeError(f"{label} is missing")
    started = started_at or datetime.now(timezone.utc).replace(microsecond=0)
    if not isinstance(started, datetime) or started.tzinfo is None:
        raise RuntimeError("capability judge request start must be timezone-aware")
    nonce = session_nonce or secrets.token_hex(32)
    if (
        not isinstance(nonce, str)
        or len(nonce) != 64
        or any(character not in "0123456789abcdef" for character in nonce)
    ):
        raise RuntimeError("capability judge request nonce is invalid")
    return {
        "schema_version": 1,
        "kind": "english_capability_evaluation_request",
        "session_nonce": nonce,
        "started_at_utc": format_utc(started),
        "manifest_sha256": capability_authority["manifest_sha256"],
        "evaluation_judge_authority": capability_authority[
            "english_judge_authority"],
        "source_revision": source_state["source_revision"],
        "source_state_sha256": source_state["source_state_sha256"],
        "model_inputs": dict(model_inputs),
        "candidate_judge_lineage_authority": dict(lineage_binding),
        "generation": {
            "max_new_tokens": max_new_tokens,
            "seq_len": seq_len,
        },
    }


def build_english_audit_detail(sample, generated, thought, response, verification):
    """Preserve the exact generated English evidence submitted to its judges."""
    if not isinstance(generated, str):
        raise RuntimeError("English capability generation must be text")
    thought = thought if isinstance(thought, str) else ""
    response = response if isinstance(response, str) else ""
    return {
        "case_id": sample.get("case_id"),
        "success": bool(verification.get("success")),
        "generated": True,
        "model_response": generated,
        "model_response_sha256": hashlib.sha256(
            generated.encode("utf-8")).hexdigest(),
        "thought": thought,
        "thought_sha256": hashlib.sha256(
            thought.encode("utf-8")).hexdigest(),
        "response": response,
        "response_sha256": hashlib.sha256(
            response.encode("utf-8")).hexdigest(),
        "verification": verification,
    }


def apply_capability_judge_receipt_validation(
    verification,
    deployments,
    *,
    authority_request_sha256: str,
    case_id: str,
    instruction: str,
    response: str,
    thought: str,
    source_authority: JudgeSourceAuthority,
    session_start: datetime,
    session_end: datetime,
    used_nonces: set[str],
) -> None:
    """Fail a capability result when its signed judge evidence is invalid."""
    try:
        validate_case_authority_evidence(
            verification,
            deployments,
            authority_request_sha256=authority_request_sha256,
            case_id=case_id,
            instruction=instruction,
            response=response,
            thought=thought,
            source_authority=source_authority,
            session_start=session_start,
            session_end=session_end,
            used_nonces=used_nonces,
            require_complete=False,
        )
    except ValueError as exc:
        verification["success"] = False
        verification["failure_kind"] = \
            "judge_authority_infrastructure_error"
        verification["authority_receipt_validation"] = {
            "passed": False,
            "error": str(exc),
        }
        verification.setdefault("errors", []).append(
            f"Judge authority receipt rejected: {exc}")
    else:
        verification["authority_receipt_validation"] = {"passed": True}


def limit_c_audit_data(benchmark_data, limit):
    if limit is None:
        return benchmark_data
    if limit <= 0:
        raise SystemExit("--c-limit must be positive when provided")
    return benchmark_data[:limit]


def split_generated_thought(generated: str):
    thought, response, _closed = split_reasoning_response(generated)
    return thought, response


def publish_json_exclusive(output_path, payload) -> str:
    """Atomically publish one immutable JSON report without replacing evidence."""
    output = os.path.abspath(output_path)
    directory = os.path.dirname(output)
    os.makedirs(directory, exist_ok=True)
    if os.path.lexists(output):
        raise FileExistsError(
            f"refusing to overwrite existing capability report: {output}")
    descriptor, temporary = tempfile.mkstemp(
        prefix=".capability-audit-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as exc:
            raise FileExistsError(
                f"refusing to overwrite existing capability report: {output}") from exc
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return output


def _activate_pipeline(pipeline_dir: str) -> None:
    """Make ``<pipeline_dir>/`` the active source root for ``import src``."""
    activate_src_root(os.path.join(root_dir, pipeline_dir),
                      extra_module_prefixes=("evaluate_model",))


def load_combined_model(checkpoint_path=DEFAULT_CHECKPOINT, tokenizer_path=DEFAULT_TOKENIZER,
                        d_model=None, num_heads=None, n_layers=None,
                        n_kv_heads=None, seq_len=None, rope_theta=None, d_ff=None,
                        use_mla=None, use_moe=None, num_experts=None,
                        moe_top_k=None, moe_aux_coef=None):
    """Load the trained model + tokenizer the way every eval path must: vocab derived from
    the tokenizer (NOT hardcoded), and the trainer built WITH the tokenizer so the model
    interface can encode/decode. Raises a clear architecture-mismatch error instead of
    torch's raw KeyError when the checkpoint predates the current model."""
    try:
        with load_checkpoint_consumer_bundle(
            checkpoint_path,
            tokenizer_path,
            {
                "d_model": d_model,
                "num_heads": num_heads,
                "n_layers": n_layers,
                "n_kv_heads": n_kv_heads,
                "seq_len": seq_len,
                "rope_theta": rope_theta,
                "d_ff": d_ff,
                "use_mla": use_mla,
                "use_moe": use_moe,
                "num_experts": num_experts,
                "moe_top_k": moe_top_k,
                "moe_aux_coef": moe_aux_coef,
            },
        ) as bundle:
            architecture = bundle.architecture
            if bundle.snapshot.tokenizer_sha256 is None:
                raise CheckpointMetadataError(
                    "checkpoint consumer bundle lost its tokenizer snapshot")
            tokenizer = ReasoningTokenizer.from_bytes(
                bundle.snapshot.read_tokenizer_bytes(),
                source=f"snapshot of {tokenizer_path}",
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
                config, tokenizer=tokenizer, with_reference=False)
            try:
                trainer.model.load_state_dict(bundle.state)
            except RuntimeError as e:
                raise SystemExit(
                    f"Checkpoint {checkpoint_path} does not match the current model "
                    f"(d_model={config.d_model}, num_heads={config.num_heads}, "
                    f"n_layers={config.n_layers}, seq_len={config.seq_len}, "
                    f"use_moe={config.use_moe}, vocab={tokenizer.vocab_size}). "
                    f"Regenerate the checkpoint chain with the current architecture "
                    f"(train_synthetic_weights -> train_english_meaning -> "
                    f"train_evolved_weights). Underlying error: {e}")
            setattr(trainer, "evaluation_input_authority", {
                "checkpoint_path": os.path.abspath(bundle.snapshot.checkpoint_path),
                "checkpoint_sha256": bundle.snapshot.checkpoint_sha256,
                "sidecar_path": (
                    os.path.abspath(bundle.snapshot.sidecar_path)
                    if bundle.snapshot.sidecar_path is not None else None),
                "sidecar_sha256": bundle.snapshot.sidecar_sha256,
                "tokenizer_path": (
                    os.path.abspath(bundle.snapshot.tokenizer_path)
                    if bundle.snapshot.tokenizer_path is not None else None),
                "tokenizer_sha256": bundle.snapshot.tokenizer_sha256,
            })
            return trainer, tokenizer
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc


async def _main_async(
    args=None,
    *,
    source_authority: JudgeSourceAuthority,
    lineage_source_authority: ModelLineageSourceAuthority | None = None,
):
    if args is None:
        args = build_arg_parser().parse_args()

    validate_capability_args(args)
    capability_c = capability_english = capability_authority = None
    capability_source_state = None
    if args.capability_holdout_v2_manifest:
        # Capture before loading any holdout/model inputs; publication requires
        # the same source boundary after both potentially long audit lanes.
        import evaluate_model as source_authority_module
        capability_source_state = \
            source_authority_module.capture_capability_source_state()
        capability_c, capability_english, capability_authority = \
            load_capability_inputs(
                args.capability_holdout_v2_manifest,
                args.english_judge_authority)

    print("Starting Dual-Audit (English + C)...")

    checkpoint_path = args.checkpoint
    if not os.path.exists(checkpoint_path):
        print(f"Error: Model weights not found at {checkpoint_path}")
        raise SystemExit(1)
    if not os.path.exists(args.tokenizer):
        print(f"Error: Tokenizer not found at {args.tokenizer} (run train_tokenizer.py first)")
        raise SystemExit(1)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not args.skip_english and not api_key:
        raise SystemExit(
            "OPENAI_API_KEY is required for the English lane of dual_audit; "
            "set it, or pass --skip-english for an explicit C-only audit."
        )

    # Load the combined model + tokenizer (gem_pipeline only; no 'src' dependency).
    trainer, tokenizer = load_combined_model(
        checkpoint_path,
        args.tokenizer,
        d_model=args.d_model,
        num_heads=args.num_heads,
        n_layers=args.n_layers,
        n_kv_heads=args.n_kv_heads,
        seq_len=args.seq_len,
        rope_theta=args.rope_theta,
        d_ff=args.d_ff,
        use_mla=args.use_mla,
        use_moe=args.use_moe,
        num_experts=args.num_experts,
        moe_top_k=args.moe_top_k,
        moe_aux_coef=args.moe_aux_coef,
    )

    capability_lineage_binding = None
    if capability_authority is not None:
        _, capability_lineage_binding = \
            validate_capability_candidate_lineage(
                capability_authority,
                source_authority,
                getattr(trainer, "evaluation_input_authority", None),
                lineage_source_authority,
            )

    # Audit 1: C Programming Retention
    print("\n--- Running C Programming Benchmark ---")
    _activate_pipeline("strict_c_pipeline")
    evaluate_model_module = importlib.import_module("evaluate_model")
    TrainedModelInterface = evaluate_model_module.TrainedModelInterface  # evaluate_model's own 'from src...' now resolves to the C pipeline
    ModelAuditor = importlib.import_module("src.audit.auditor").ModelAuditor
    CVerifier = importlib.import_module("src.verification.engine").VerificationEngine

    model_interface = TrainedModelInterface(
        trainer.model,
        tokenizer,
        seq_len=getattr(trainer.model, "seq_len", args.seq_len),
        max_new_tokens=args.max_new_tokens,
        reasoning_format=getattr(trainer, "reasoning_format", None),
    )
    c_verifier = CVerifier(container_mode=True)  # sandbox untrusted model-generated C (RCE-safe)
    c_auditor = ModelAuditor(model_interface, c_verifier)
    c_benchmark_path = "strict_c_pipeline/data/holdout_benchmark.json"

    if capability_c is not None:
        c_data = capability_c
        c_results = c_auditor.run_audit(c_data)
        print(f"C Audit Accuracy: {c_results['accuracy']:.2%} ({c_results['success_count']}/{c_results['total']})")
    elif os.path.exists(c_benchmark_path):
        c_data = load_verified_dataset(c_benchmark_path)  # v2-tolerant per defensive hardening
        c_data = limit_c_audit_data(c_data, args.c_limit)
        c_results = c_auditor.run_audit(c_data)
        print(f"C Audit Accuracy: {c_results['accuracy']:.2%} ({c_results['success_count']}/{c_results['total']})")
        # Surface budget-truncation so accuracy doesn't conflate truncation with incapability -- the same
        # metric-trust gap the EVAL fix closed for evaluate_model (TrainedModelInterface.truncation_flags is
        # the same collector). The flags accumulate across BOTH audits on this one model_interface, so report
        # the C-phase total here and the English-phase delta after that audit (c-strict's two-phase note).
        _c_flags = getattr(model_interface, "truncation_flags", [])
        _c_trunc = sum(1 for t in _c_flags if t)
        if _c_trunc:
            print(f"  NOTE: {_c_trunc}/{len(_c_flags)} C generations hit the max_new_tokens budget (truncated) "
                  f"-- those failures may be truncation, not incapability; raise the generation budget to tell.")
    else:
        print("C Benchmark not found.")
        raise SystemExit(1)

    if args.skip_english:
        print("\n--- Explicitly Skipping English Reasoning Benchmark ---")
        print(
            "--skip-english requested; C-only audit completed. This result is "
            "not a combined English + C audit."
        )
        return

    # Audit 2: English Semantic Reasoning
    print("\n--- Running English Reasoning Benchmark ---")
    _activate_pipeline("english_meaning_pipeline")
    EnglishVerifier = importlib.import_module("src.verification.engine").VerificationEngine

    english_verifier = (
        build_capability_english_verifier(
            EnglishVerifier,
            api_key,
            capability_authority,
            source_authority,
            getattr(trainer, "evaluation_input_authority", None),
            lineage_source_authority,
            capability_lineage_binding,
        )
        if capability_authority is not None
        else EnglishVerifier(api_key=api_key)
    )

    judge_authority_request = None
    judge_authority_request_sha256 = None
    judge_authority_started = None
    used_judge_receipt_nonces: set[str] = set()
    if capability_authority is not None:
        if capability_source_state is None:
            raise RuntimeError("capability source authority was not captured")
        judge_authority_started = datetime.now(timezone.utc).replace(microsecond=0)
        judge_authority_request = build_capability_judge_authority_request(
            capability_authority,
            capability_source_state,
            getattr(trainer, "evaluation_input_authority", None),
            capability_lineage_binding,
            max_new_tokens=args.max_new_tokens,
            seq_len=getattr(trainer.model, "seq_len", args.seq_len),
            started_at=judge_authority_started,
        )
        judge_authority_request_sha256 = canonical_sha256(
            judge_authority_request)

    # Evaluate a couple of samples generated dynamically to test English logic.
    english_samples = capability_english or [
        {"instruction": "Explain the difference between Inductive and Deductive reasoning."},
        {"instruction": "Provide a logical breakdown of the 'Straw Man' fallacy."},
    ]

    _flag_boundary = len(getattr(model_interface, "truncation_flags", []))   # C-phase flags already accrued
    e_success_count = 0
    english_details = []
    for sample in english_samples:
        print(f"Testing English: {sample['instruction']}")
        generated = model_interface.generate(sample["instruction"])
        thought, response = split_generated_thought(generated)
        thought = thought if isinstance(thought, str) else ""
        response = response if isinstance(response, str) else ""
        if capability_authority is None:
            v_res = await english_verifier.verify_english_response(
                sample["instruction"], response, thought=thought)
        else:
            if (judge_authority_request_sha256 is None
                    or judge_authority_started is None):
                raise RuntimeError(
                    "capability judge authority session was not initialized")
            case_id = str(sample.get("case_id", ""))
            v_res = await english_verifier.verify_english_response(
                sample["instruction"],
                response,
                thought=thought,
                authority_context={
                    "authority_request_sha256": judge_authority_request_sha256,
                    "case_id": case_id,
                },
            )
            apply_capability_judge_receipt_validation(
                v_res,
                english_verifier.evaluation_judge_deployments,
                authority_request_sha256=judge_authority_request_sha256,
                case_id=case_id,
                instruction=str(sample["instruction"]),
                response=response,
                thought=thought,
                source_authority=source_authority,
                session_start=judge_authority_started,
                session_end=datetime.now(timezone.utc),
                used_nonces=used_judge_receipt_nonces,
            )
        if v_res["success"]:
            e_success_count += 1
        english_details.append(build_english_audit_detail(
            sample, generated, thought, response, v_res))

    print(f"English Audit Accuracy: {e_success_count / len(english_samples):.2%} ({e_success_count}/{len(english_samples)})")
    _eng_flags = getattr(model_interface, "truncation_flags", [])[_flag_boundary:]   # English-phase delta only
    _eng_trunc = sum(1 for t in _eng_flags if t)
    if _eng_trunc:
        print(f"  NOTE: {_eng_trunc}/{len(_eng_flags)} English generations were budget-truncated (max_new_tokens) "
              f"-- those failures may be truncation, not incapability.")

    if capability_authority is not None:
        capability_run_authority = \
            evaluate_model_module.capability_run_authority(
                trainer, args, capability_source_state)
        judge_runtime_authority = capability_english_runtime_authority(
            english_verifier, source_authority)
        judge_runtime_authority["authority_session"] = {
            "schema_version": 1,
            "kind": "english_capability_judge_authority_session",
            "request": judge_authority_request,
            "request_sha256": judge_authority_request_sha256,
            "completed_at_utc": format_utc(
                datetime.now(timezone.utc).replace(microsecond=0)),
            "validated_receipt_count": len(used_judge_receipt_nonces),
        }
        evaluate_model_module.bind_capability_case_identities(
            c_results, capability_c, "strict-C")
        evaluate_model_module.attach_capability_truncation_diagnostics(
            c_results, getattr(model_interface, "truncation_flags", [])[:_flag_boundary])
        evaluate_model_module.attach_capability_failure_taxonomy(c_results)
        english_results = {
            "total": len(english_details),
            "success_count": e_success_count,
            "accuracy": e_success_count / len(english_details),
            "details": english_details,
        }
        evaluate_model_module.attach_capability_truncation_diagnostics(
            english_results, _eng_flags)
        evaluate_model_module.bind_capability_case_identities(
            english_results, capability_english, "English")
        english_taxonomy = \
            evaluate_model_module.attach_capability_failure_taxonomy(
                english_results)
        report = {
            "schema_version": 2,
            "kind": "combined_capability_audit_v2",
            "capability_authority": capability_authority,
            "capability_run_authority": capability_run_authority,
            "strict_c": c_results,
            "english": {
                **english_results,
                "failure_taxonomy": english_taxonomy,
                "judge_runtime_authority": judge_runtime_authority,
            },
        }
        output = publish_json_exclusive(args.output, report)
        print(f"Combined capability report saved to {output}")


async def main_async(args=None):
    """Run under held judge-source and candidate-lineage snapshots."""
    if args is None:
        args = build_arg_parser().parse_args()
    validate_capability_args(args)
    with ExitStack() as stack:
        source_authority = stack.enter_context(hold_judge_source_authority())
        lineage_source_authority = None
        if args.capability_holdout_v2_manifest:
            lineage_source_authority = stack.enter_context(
                hold_model_lineage_authority(
                    args.candidate_judge_lineage_attestation))
        return await _main_async(
            args,
            source_authority=source_authority,
            lineage_source_authority=lineage_source_authority,
        )


if __name__ == "__main__":
    import asyncio
    from dotenv import load_dotenv
    load_dotenv()
    asyncio.run(main_async())

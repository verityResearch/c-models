"""Smoke tests for the dual_audit load path — the part that was broken at runtime
(hardcoded vocab=128, no tokenizer, wrong TrainedModelInterface arity). Tiny synthetic
checkpoint; no Docker / API / benchmark needed."""
import asyncio
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os, sys, tempfile
import torch
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
REPO = os.path.dirname(GEM)
sys.path.insert(0, os.path.join(REPO, "strict_c_pipeline"))   # evaluate_model's `from src...`
sys.path.insert(0, GEM)

from main import create_train_from_scratch_trainer, TrainingRunConfig
from tokenizer import ReasoningTokenizer
import dual_audit
import judge_authority
import model_lineage_authority
from checkpoint_metadata import save_metadata_sidecar, sha256_file


_JUDGE_NOW = datetime.now(timezone.utc).replace(microsecond=0)


def _signed(kind, version, payload, private_key, root):
    signature = private_key.sign(
        judge_authority.signature_message(kind, version, payload))
    return {
        "schema_version": version,
        "kind": kind,
        "payload": payload,
        "signature": {
            "algorithm": "ed25519",
            "key_id": root["key_id"],
            "value_base64": base64.b64encode(signature).decode("ascii"),
        },
    }


def _trust_root(role, private_key, calibration_marker):
    public = private_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return {
        "schema_version": 1,
        "kind": "ed25519_judge_trust_root",
        "role": role,
        "algorithm": "ed25519",
        "key_id": hashlib.sha256(public).hexdigest(),
        "public_key_base64": base64.b64encode(public).decode("ascii"),
        "calibration_sha256": calibration_marker * 64,
    }


def _lineage_root(private_key, policy_marker="d"):
    public = private_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return {
        "schema_version": 1,
        "kind": "ed25519_model_lineage_trust_root",
        "algorithm": "ed25519",
        "key_id": hashlib.sha256(public).hexdigest(),
        "public_key_base64": base64.b64encode(public).decode("ascii"),
        "mapping_policy_sha256": policy_marker * 64,
    }


def _dual_judge_descriptor():
    now = _JUDGE_NOW
    semantic_private = Ed25519PrivateKey.from_private_bytes(bytes.fromhex("51" * 32))
    thought_private = Ed25519PrivateKey.from_private_bytes(bytes.fromhex("62" * 32))
    semantic_root = _trust_root(
        "semantic_adversarial", semantic_private, "a")
    thought_root = _trust_root("thought", thought_private, "b")

    def deployment(role, endpoint, model_name, marker, private_key, root):
        contract = judge_authority.current_role_contract(role)
        semantics = {
            "reasoning_effort": "high",
            "temperature": 0,
            "seed": 7,
            "top_p": 1.0,
            "top_k": 0,
            "max_output_tokens": 1024,
            "stop_sequences": [],
            "response_format": "json_object",
        }
        payload = {
            "schema_version": 1,
            "kind": "model_deployment_startup_attestation",
            "role": role,
            "endpoint": endpoint,
            "model_name": model_name,
            "lineage_sha256": marker * 64,
            "artifact_sha256": marker * 64,
            "runtime_name": "test-runtime",
            "runtime_version": "1.0",
            "runtime_build_sha256": marker * 64,
            **contract,
            "calibration_sha256": marker * 64,
            "request_semantics": semantics,
            "startup": {
                "schema_version": 1,
                "kind": "model_runtime_startup_evidence",
                "startup_nonce": marker * 64,
                "process_identity_sha256": marker * 64,
                "started_at_utc": judge_authority.format_utc(
                    now - timedelta(minutes=2)),
                "artifact_sha256": marker * 64,
                "runtime_build_sha256": marker * 64,
                "renderer_sha256": contract["renderer_sha256"],
                "request_semantics_sha256": judge_authority.canonical_sha256(
                    semantics),
            },
            "issued_at_utc": judge_authority.format_utc(
                now - timedelta(minutes=1)),
            "expires_at_utc": judge_authority.format_utc(
                now + timedelta(days=1)),
        }
        return _signed(
            "model_deployment_attestation", 2, payload, private_key, root)

    return {
        "schema_version": 2,
        "kind": "english_evaluation_judge",
        "adversarial_mode": True,
        "require_thought": True,
        "semantic_adversarial_judge": deployment(
            "semantic_adversarial", "https://semantic.example/api",
            "semantic-model", "a", semantic_private, semantic_root),
        "semantic_adversarial_trust_root": semantic_root,
        "thought_judge": deployment(
            "thought", "https://thought.example/api",
            "thought-model", "b", thought_private, thought_root),
        "thought_trust_root": thought_root,
    }


_LINEAGE_PRIVATE = Ed25519PrivateKey.from_private_bytes(bytes.fromhex("73" * 32))
_LINEAGE_ROOT = _lineage_root(_LINEAGE_PRIVATE)
_CANDIDATE_INPUTS = {
    "checkpoint_sha256": "c" * 64,
    "sidecar_sha256": "d" * 64,
    "tokenizer_sha256": "e" * 64,
}


def _lineage_attestation(descriptor, candidate_inputs=None):
    candidate_inputs = candidate_inputs or _CANDIDATE_INPUTS
    semantic = descriptor["semantic_adversarial_judge"]
    thought = descriptor["thought_judge"]
    payload = {
        "schema_version": 1,
        "kind": "candidate_judge_common_lineage_mapping",
        "namespace": f"ed25519:{_LINEAGE_ROOT['key_id']}",
        "mapping_profile": "artifact-provenance-common-lineage-v1",
        "mapping_policy_sha256": _LINEAGE_ROOT["mapping_policy_sha256"],
        "evidence_manifest_sha256": "f" * 64,
        "candidate": {
            "kind": "candidate_checkpoint_bundle",
            "checkpoint_sha256": candidate_inputs["checkpoint_sha256"],
            "sidecar_sha256": candidate_inputs["sidecar_sha256"],
            "tokenizer_sha256": candidate_inputs["tokenizer_sha256"],
            "canonical_lineage_sha256": "1" * 64,
        },
        "semantic_adversarial_judge": {
            "role": "semantic_adversarial",
            "deployment_attestation_sha256": judge_authority.canonical_sha256(
                semantic),
            "artifact_sha256": semantic["payload"]["artifact_sha256"],
            "declared_lineage_sha256": semantic["payload"]["lineage_sha256"],
            "canonical_lineage_sha256": "2" * 64,
        },
        "thought_judge": {
            "role": "thought",
            "deployment_attestation_sha256": judge_authority.canonical_sha256(
                thought),
            "artifact_sha256": thought["payload"]["artifact_sha256"],
            "declared_lineage_sha256": thought["payload"]["lineage_sha256"],
            "canonical_lineage_sha256": "3" * 64,
        },
        "issued_at_utc": judge_authority.format_utc(
            datetime.now(timezone.utc).replace(microsecond=0)
            - timedelta(minutes=1)),
        "expires_at_utc": judge_authority.format_utc(
            datetime.now(timezone.utc).replace(microsecond=0)
            + timedelta(days=1)),
    }
    return _signed(
        "candidate_judge_lineage_attestation",
        1,
        payload,
        _LINEAGE_PRIVATE,
        _LINEAGE_ROOT,
    )


@pytest.fixture
def candidate_lineage_authority(tmp_path):
    descriptor = _dual_judge_descriptor()
    registry = (
        tmp_path
        / "lineage-repo"
        / "docs"
        / "reference"
        / "model_lineage_trust_roots.v1.json"
    )
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({
        "schema_version": 1,
        "kind": "model_lineage_trust_root_registry",
        "roots": [_LINEAGE_ROOT],
    }), encoding="utf-8")
    attestation = tmp_path / "candidate-lineage.json"
    attestation.write_text(
        json.dumps(_lineage_attestation(descriptor)), encoding="utf-8")
    with model_lineage_authority.hold_model_lineage_authority(
        attestation, repo_root=tmp_path / "lineage-repo",
    ) as authority:
        yield authority


@pytest.fixture(autouse=True)
def _pin_test_judge_roots(monkeypatch):
    descriptor = _dual_judge_descriptor()
    semantic_root = descriptor["semantic_adversarial_trust_root"]
    thought_root = descriptor["thought_trust_root"]
    monkeypatch.setattr(
        judge_authority.JudgeSourceAuthority,
        "pinned_trust_roots",
        lambda _self: {
            "semantic_adversarial": {
                semantic_root["key_id"]: semantic_root},
            "thought": {thought_root["key_id"]: thought_root},
        },
    )


def _tiny(tmp, n_layers=2, seq_len=1152):
    tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 30), vocab_size=512)
    tpath = os.path.join(tmp, "tok.json"); tok.save(tpath)
    cfg = TrainingRunConfig(mode="scratch", d_model=32, num_heads=4,
                            n_layers=n_layers, seq_len=seq_len)
    cfg.vocab_size = tok.vocab_size
    tr = create_train_from_scratch_trainer(cfg, with_reference=False, tokenizer=tok)
    ckpt = os.path.join(tmp, "m.pt"); torch.save(tr.model.state_dict(), ckpt)
    save_metadata_sidecar(ckpt, {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": n_layers,
        "n_kv_heads": 4,
        "seq_len": seq_len,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "tokenizer_sha256": sha256_file(tpath),
    })
    return tok, tpath, ckpt


def test_load_combined_model_uses_tokenizer_vocab_not_128():
    with tempfile.TemporaryDirectory() as tmp:
        tok, tpath, ckpt = _tiny(tmp)
        assert tok.vocab_size != 128                       # the old hardcoded value
        trainer, t2 = dual_audit.load_combined_model(ckpt, tpath, d_model=32, num_heads=4)
        assert trainer.model.vocab_size == tok.vocab_size  # vocab derived from tokenizer
        assert trainer.tokenizer is not None               # trainer built WITH the tokenizer
        assert t2.eos_id == tok.eos_id


def test_load_combined_model_disables_unused_reference_model(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        _, tpath, ckpt = _tiny(tmp)
        calls = []
        real_factory = create_train_from_scratch_trainer

        def spy_factory(config, *args, **kwargs):
            calls.append(kwargs.get("with_reference"))
            return real_factory(config, *args, **kwargs)

        monkeypatch.setattr(dual_audit, "create_train_from_scratch_trainer", spy_factory)

        dual_audit.load_combined_model(ckpt, tpath, d_model=32, num_heads=4)

        assert calls == [False]


def test_load_combined_model_threads_context_and_layers():
    with tempfile.TemporaryDirectory() as tmp:
        _, tpath, ckpt = _tiny(tmp, n_layers=3, seq_len=2560)
        trainer, _ = dual_audit.load_combined_model(
            ckpt,
            tpath,
            d_model=32,
            num_heads=4,
            n_layers=3,
            seq_len=2560,
        )
        assert trainer.model.n_layers == 3
        assert trainer.model.seq_len == 2560


def test_load_combined_model_resolves_sidecar_heads_and_context():
    with tempfile.TemporaryDirectory() as tmp:
        _, tpath, ckpt = _tiny(tmp, n_layers=2, seq_len=2560)
        save_metadata_sidecar(ckpt, {
            "d_model": 32,
            "num_heads": 4,
            "n_layers": 2,
            "n_kv_heads": 4,
            "seq_len": 2560,
            "rope_theta": 10000.0,
            "d_ff": 128,
            "use_mla": False,
            "use_moe": False,
            "num_experts": 0,
            "moe_top_k": 2,
            "moe_aux_coef": 0.01,
            "tokenizer_sha256": sha256_file(tpath),
        })

        trainer, _ = dual_audit.load_combined_model(
            ckpt,
            tpath,
            d_model=None,
            num_heads=None,
            n_layers=None,
            seq_len=None,
            use_moe=None,
        )

        assert trainer.model.num_heads == 4
        assert trainer.model.seq_len == 2560


def test_load_combined_model_rejects_shape_compatible_head_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        _, tpath, ckpt = _tiny(tmp)
        save_metadata_sidecar(ckpt, {
            "d_model": 32,
            "num_heads": 4,
            "n_layers": 2,
            "n_kv_heads": 4,
            "seq_len": 1152,
            "rope_theta": 10000.0,
            "d_ff": 128,
            "use_mla": False,
            "use_moe": False,
            "num_experts": 0,
            "moe_top_k": 2,
            "moe_aux_coef": 0.01,
            "tokenizer_sha256": sha256_file(tpath),
        })

        with pytest.raises(SystemExit, match="num-heads.*disagrees"):
            dual_audit.load_combined_model(
                ckpt, tpath, d_model=None, num_heads=8, n_layers=None,
                seq_len=None, use_moe=None)


def test_load_combined_model_arch_mismatch_raises_clear_error():
    with tempfile.TemporaryDirectory() as tmp:
        _, tpath, ckpt = _tiny(tmp)                         # checkpoint is d_model=32
        with pytest.raises(SystemExit) as ei:
            dual_audit.load_combined_model(ckpt, tpath, d_model=64, num_heads=4)
        assert "disagrees" in str(ei.value)


def test_trained_model_interface_arity_is_model_tokenizer():
    # dual_audit must construct TrainedModelInterface(model, tokenizer); prove that contract.
    with tempfile.TemporaryDirectory() as tmp:
        _, tpath, ckpt = _tiny(tmp)
        trainer, t2 = dual_audit.load_combined_model(ckpt, tpath, d_model=32, num_heads=4)
        from evaluate_model import TrainedModelInterface
        iface = TrainedModelInterface(trainer.model, t2)
        out = iface.generate("explain recursion", max_new_tokens=4)
        assert isinstance(out, str)


def test_generate_builds_input_on_model_device():
    # Regression: generate() must place input_ids on the MODEL's device, not CPU -- otherwise it
    # raises "Expected all tensors to be on the same device" on any CUDA host (the trainer moves
    # the model to cuda). Catches the bug on GPU hardware; pins the contract on CPU-only CI.
    with tempfile.TemporaryDirectory() as tmp:
        _, tpath, ckpt = _tiny(tmp)
        trainer, t2 = dual_audit.load_combined_model(ckpt, tpath, d_model=32, num_heads=4)
        from evaluate_model import TrainedModelInterface
        iface = TrainedModelInterface(trainer.model, t2)
        captured = {}
        real = iface.model.generate

        def spy(input_ids, *a, **k):
            captured["device"] = input_ids.device
            return real(input_ids, *a, **k)

        iface.model.generate = spy
        iface.generate("explain recursion", max_new_tokens=2)
        assert captured["device"] == next(iface.model.parameters()).device


def test_limit_c_audit_data_defaults_to_full_and_accepts_explicit_limit():
    rows = [{"id": i} for i in range(8)]

    assert dual_audit.limit_c_audit_data(rows, None) == rows
    assert dual_audit.limit_c_audit_data(rows, 3) == rows[:3]


def test_limit_c_audit_data_rejects_non_positive_limit():
    with pytest.raises(SystemExit) as exc:
        dual_audit.limit_c_audit_data([{"id": 1}], 0)

    assert "--c-limit must be positive" in str(exc.value)


def test_split_generated_thought_for_english_verifier():
    thought, response = dual_audit.split_generated_thought(
        "<thought>\nP and P->Q imply Q.\n</thought>\nTherefore Q."
    )

    assert thought == "P and P->Q imply Q."
    assert response == "Therefore Q."


def test_split_generated_think_for_english_verifier():
    thought, response = dual_audit.split_generated_thought(
        "<think>\nP and P->Q imply Q.\n</think>\nTherefore Q."
    )

    assert thought == "P and P->Q imply Q."
    assert response == "Therefore Q."


def test_split_generated_thought_keeps_plain_response_without_thought():
    thought, response = dual_audit.split_generated_thought("Therefore Q.")

    assert thought is None
    assert response == "Therefore Q."


def test_dual_audit_arg_parser_exposes_c_limit():
    parser = dual_audit.build_arg_parser()

    default_args = parser.parse_args([])
    limited_args = parser.parse_args(["--c-limit", "5"])
    c_only_args = parser.parse_args(["--skip-english"])

    assert default_args.c_limit is None
    assert default_args.skip_english is False
    assert limited_args.c_limit == 5
    assert c_only_args.skip_english is True


def test_dual_audit_arg_parser_exposes_capability_contract():
    args = dual_audit.build_arg_parser().parse_args([
        "--capability-holdout-v2-manifest", "holdout/manifest.json",
        "--english-judge-authority", "judge-b",
        "--candidate-judge-lineage-attestation", "lineage/mapping.json",
        "--output", "reports/capability.json",
    ])

    assert args.capability_holdout_v2_manifest == "holdout/manifest.json"
    assert args.english_judge_authority == "judge-b"
    assert args.candidate_judge_lineage_attestation == "lineage/mapping.json"
    assert args.output == "reports/capability.json"


def test_capability_english_verifier_uses_attested_deployments(
    candidate_lineage_authority,
):
    captured = {}

    class Verifier:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.thought_judge_independent = True

    descriptor = _dual_judge_descriptor()
    authority = {
        "english_judge_authority": "english-evaluation-judge-v2:" + "c" * 64,
        "english_judge_descriptor": descriptor,
    }

    with judge_authority.hold_judge_source_authority() as source_authority:
        verifier = dual_audit.build_capability_english_verifier(
            Verifier,
            "key",
            authority,
            source_authority,
            _CANDIDATE_INPUTS,
            candidate_lineage_authority,
        )

    assert captured == {
        "api_key": "key",
        "model_name": "semantic-model",
        "base_url": "https://semantic.example/api",
        "adversarial_mode": True,
        "thought_judge_url": "https://thought.example/api",
        "require_thought": True,
        "judge_temperature": 0,
    }
    assert verifier.semantic_judge_attestation == \
        descriptor["semantic_adversarial_judge"]
    assert verifier.thought_judge_attestation == descriptor["thought_judge"]
    assert verifier.evaluation_judge_authority == authority[
        "english_judge_authority"]


def test_capability_english_verifier_rejects_runtime_correlated_thought_judge(
    candidate_lineage_authority,
):
    class Verifier:
        def __init__(self, **_kwargs):
            self.thought_judge_independent = False

    descriptor = _dual_judge_descriptor()
    authority = {
        "english_judge_authority": "judge",
        "english_judge_descriptor": descriptor,
    }

    with judge_authority.hold_judge_source_authority() as source_authority:
        with pytest.raises(SystemExit, match="runtime-independent"):
            dual_audit.build_capability_english_verifier(
                Verifier,
                "key",
                authority,
                source_authority,
                _CANDIDATE_INPUTS,
                candidate_lineage_authority,
            )


@pytest.mark.parametrize("checkpoint_sha256", ["a" * 64, "b" * 64])
def test_capability_english_verifier_rejects_candidate_as_judge_artifact(
    checkpoint_sha256,
    candidate_lineage_authority,
):
    class Verifier:
        def __init__(self, **_kwargs):
            raise AssertionError("self-grading candidate must fail before setup")

    descriptor = _dual_judge_descriptor()
    authority = {
        "english_judge_authority": "judge",
        "english_judge_descriptor": descriptor,
    }

    with judge_authority.hold_judge_source_authority() as source_authority:
        with pytest.raises(SystemExit, match="self-grading is forbidden"):
            dual_audit.build_capability_english_verifier(
                Verifier,
                "key",
                authority,
                source_authority,
                {
                    **_CANDIDATE_INPUTS,
                    "checkpoint_sha256": checkpoint_sha256,
                },
                candidate_lineage_authority,
            )


def test_capability_english_verifier_blocks_without_candidate_lineage_mapping():
    class Verifier:
        def __init__(self, **_kwargs):
            raise AssertionError("blocked capability setup must not construct")

    descriptor = _dual_judge_descriptor()
    authority = {
        "english_judge_authority": "judge",
        "english_judge_descriptor": descriptor,
    }
    with judge_authority.hold_judge_source_authority() as source_authority:
        with pytest.raises(SystemExit, match="lineage attestation is missing"):
            dual_audit.build_capability_english_verifier(
                Verifier,
                "key",
                authority,
                source_authority,
                _CANDIDATE_INPUTS,
                None,
            )


def test_capability_candidate_lineage_preflight_binds_mapping(
    candidate_lineage_authority,
):
    descriptor = _dual_judge_descriptor()
    authority = {
        "english_judge_authority": "judge-authority",
        "english_judge_descriptor": descriptor,
    }

    with judge_authority.hold_judge_source_authority() as source_authority:
        deployments, binding = \
            dual_audit.validate_capability_candidate_lineage(
                authority,
                source_authority,
                _CANDIDATE_INPUTS,
                candidate_lineage_authority,
            )

    assert set(deployments) == {"semantic_adversarial", "thought"}
    assert binding["kind"] == "candidate_judge_common_lineage_authority"
    assert binding["canonical_lineages"] == {
        "candidate": "1" * 64,
        "semantic_adversarial": "2" * 64,
        "thought": "3" * 64,
    }


def test_capability_judge_request_binds_candidate_lineage_authority(
    candidate_lineage_authority,
):
    descriptor = _dual_judge_descriptor()
    authority = {
        "manifest_sha256": "4" * 64,
        "english_judge_authority": "judge-authority",
        "english_judge_descriptor": descriptor,
    }
    source_state = {
        "source_revision": "5" * 40,
        "source_state_sha256": "6" * 64,
    }
    with judge_authority.hold_judge_source_authority() as source_authority:
        _, lineage_binding = \
            dual_audit.validate_capability_candidate_lineage(
                authority,
                source_authority,
                _CANDIDATE_INPUTS,
                candidate_lineage_authority,
            )

    request = dual_audit.build_capability_judge_authority_request(
        authority,
        source_state,
        _CANDIDATE_INPUTS,
        lineage_binding,
        max_new_tokens=512,
        seq_len=3072,
        started_at=_JUDGE_NOW,
        session_nonce="7" * 64,
    )

    assert request["candidate_judge_lineage_authority"] == lineage_binding
    assert request["model_inputs"] == _CANDIDATE_INPUTS
    assert request["manifest_sha256"] == "4" * 64
    assert request["session_nonce"] == "7" * 64


def test_capability_english_runtime_authority_rejects_substitution(
    candidate_lineage_authority,
):
    descriptor = _dual_judge_descriptor()
    authority = {
        "english_judge_authority": "judge-authority",
        "english_judge_descriptor": descriptor,
    }

    class Verifier:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)
            self.thought_judge_independent = True

    with judge_authority.hold_judge_source_authority() as source_authority:
        verifier = dual_audit.build_capability_english_verifier(
            Verifier,
            "key",
            authority,
            source_authority,
            _CANDIDATE_INPUTS,
            candidate_lineage_authority,
        )
        runtime = dual_audit.capability_english_runtime_authority(
            verifier, source_authority)
        assert runtime["runtime_configuration"]["base_url"] == \
            "https://semantic.example/api"
        assert runtime["candidate_judge_lineage_authority"]["kind"] == \
            "candidate_judge_common_lineage_authority"

        verifier.base_url = "https://substituted.example/api"
        with pytest.raises(SystemExit, match="does not match runtime"):
            dual_audit.capability_english_runtime_authority(
                verifier, source_authority)


def test_english_audit_detail_binds_exact_generated_channels():
    generated = "<think>Reason.</think>Answer."
    detail = dual_audit.build_english_audit_detail(
        {"case_id": "e-001"}, generated, "Reason.", "Answer.",
        {"success": True, "layers": {"adversarial_judge": True}})

    import hashlib
    assert detail["case_id"] == "e-001"
    assert detail["model_response"] == generated
    assert detail["model_response_sha256"] == hashlib.sha256(
        generated.encode()).hexdigest()
    assert detail["thought_sha256"] == hashlib.sha256(
        b"Reason.").hexdigest()
    assert detail["response_sha256"] == hashlib.sha256(
        b"Answer.").hexdigest()
    assert detail["verification"]["layers"]["adversarial_judge"] is True


def test_capability_receiptless_success_is_demoted_before_counting():
    verification = {
        "success": True,
        "layers": {
            "grammar": True,
            "injection_check": True,
            "oracle": None,
            "sample_binding": None,
            "semantic_judge": None,
            "reasoning_judge": None,
            "adversarial_judge": None,
        },
        "errors": [],
        "authority_evidence": {},
    }
    now = datetime.now(timezone.utc).replace(microsecond=0)

    with judge_authority.hold_judge_source_authority() as source_authority:
        dual_audit.apply_capability_judge_receipt_validation(
            verification,
            {},
            authority_request_sha256="7" * 64,
            case_id="e-receiptless",
            instruction="Given P and P implies Q, derive Q.",
            response="Therefore, the conclusion Q follows.",
            thought="Modus ponens derives Q.",
            source_authority=source_authority,
            session_start=now - timedelta(minutes=1),
            session_end=now,
            used_nonces=set(),
        )

    assert verification["success"] is False
    assert verification["failure_kind"] == \
        "judge_authority_infrastructure_error"
    assert verification["authority_receipt_validation"]["passed"] is False
    assert "requires all three judge layers" in verification[
        "authority_receipt_validation"]["error"]


@pytest.mark.parametrize(
    "extra,match",
    [
        (["--c-limit", "1"], "complete bound holdout"),
        (["--skip-english"], "both Strict-C and English"),
        ([], "--english-judge-authority"),
        (
            ["--english-judge-authority", "judge-b"],
            "--candidate-judge-lineage-attestation",
        ),
    ],
)
def test_dual_capability_mode_rejects_incomplete_shortcuts(extra, match):
    args = dual_audit.build_arg_parser().parse_args([
        "--capability-holdout-v2-manifest", "holdout/manifest.json",
        "--output", "reports/capability.json",
        *extra,
    ])

    with pytest.raises(SystemExit, match=match):
        dual_audit.validate_capability_args(args)


def test_publish_json_exclusive_is_atomic_and_refuses_existing_path(tmp_path):
    output = tmp_path / "nested" / "report.json"
    payload = {"kind": "combined_capability_audit_v2", "answer": 42}

    published = dual_audit.publish_json_exclusive(output, payload)

    assert published == str(output)
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert list(output.parent.glob(".capability-audit-*.tmp")) == []
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        dual_audit.publish_json_exclusive(output, {"answer": 7})
    assert json.loads(output.read_text(encoding="utf-8")) == payload


def test_publish_json_exclusive_refuses_dangling_symlink(tmp_path):
    output = tmp_path / "report.json"
    output.symlink_to(tmp_path / "missing.json")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        dual_audit.publish_json_exclusive(output, {"answer": 42})


def test_dual_audit_defaults_to_bounded_generation_budget():
    parser = dual_audit.build_arg_parser()

    default_args = parser.parse_args([])
    explicit_args = parser.parse_args(["--max-new-tokens", "3072"])

    assert default_args.max_new_tokens == dual_audit.DEFAULT_MAX_NEW_TOKENS
    assert default_args.max_new_tokens == 512
    assert explicit_args.max_new_tokens == 3072


def test_dual_audit_threads_seq_len_into_c_audit_interface(monkeypatch):
    captured = {}

    class FakeInterface:
        def __init__(self, model, tokenizer, **kwargs):
            captured["kwargs"] = kwargs
            self.truncation_flags = []

        def generate(self, prompt, max_new_tokens=None):
            self.truncation_flags.append(False)
            return "<thought>x</thought>int main(void){return 0;}"

    class FakeVerifier:
        def __init__(self, *args, **kwargs):
            pass

        def verify_c_code(self, code, testbench):
            return {"success": True}

        async def verify_english_response(self, instruction, response, thought=None):
            return {"success": True}

    import evaluate_model
    import src.verification.engine as verifier_engine

    args = dual_audit.build_arg_parser().parse_args([
        "--checkpoint", "fake.pt",
        "--tokenizer", "tok.json",
        "--seq-len", "2560",
        "--c-limit", "1",
    ])

    monkeypatch.setattr(dual_audit.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(dual_audit, "load_combined_model", lambda *a, **k: (
        type("Trainer", (), {"model": object()})(),
        object(),
    ))
    monkeypatch.setattr(dual_audit, "load_verified_dataset", lambda _path: [{
        "instruction": "write main",
        "testbench": "int main(void){return 0;}",
    }])
    monkeypatch.setattr(dual_audit, "_activate_pipeline", lambda _pipeline: None)
    monkeypatch.setattr(evaluate_model, "TrainedModelInterface", FakeInterface)
    monkeypatch.setattr(verifier_engine, "VerificationEngine", FakeVerifier)
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    asyncio.run(dual_audit.main_async(args))

    assert captured["kwargs"]["seq_len"] == 2560


def test_dual_audit_explicit_skip_english_allows_c_only_audit(
    monkeypatch, capsys,
):
    generated_prompts = []
    verifier_kwargs = []

    class FakeInterface:
        def __init__(self, model, tokenizer, **kwargs):
            self.truncation_flags = []

        def generate(self, prompt, max_new_tokens=None):
            generated_prompts.append(prompt)
            self.truncation_flags.append(False)
            return "<thought>x</thought>int main(void){return 0;}"

    class FakeVerifier:
        def __init__(self, *args, **kwargs):
            verifier_kwargs.append(kwargs)

        def verify_c_code(self, code, testbench):
            return {"success": True}

        async def verify_english_response(self, instruction, response, thought=None):
            raise AssertionError("English verifier should be skipped without OPENAI_API_KEY")

    import evaluate_model
    import src.verification.engine as verifier_engine

    args = dual_audit.build_arg_parser().parse_args([
        "--checkpoint", "fake.pt",
        "--tokenizer", "tok.json",
        "--c-limit", "1",
        "--skip-english",
    ])

    monkeypatch.setattr(dual_audit.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(dual_audit, "load_combined_model", lambda *a, **k: (
        type("Trainer", (), {"model": object()})(),
        object(),
    ))
    monkeypatch.setattr(dual_audit, "load_verified_dataset", lambda _path: [{
        "instruction": "write main",
        "testbench": "int main(void){return 0;}",
    }])
    monkeypatch.setattr(dual_audit, "_activate_pipeline", lambda _pipeline: None)
    monkeypatch.setattr(evaluate_model, "TrainedModelInterface", FakeInterface)
    monkeypatch.setattr(verifier_engine, "VerificationEngine", FakeVerifier)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    asyncio.run(dual_audit.main_async(args))

    out = capsys.readouterr().out
    assert "Explicitly Skipping English Reasoning Benchmark" in out
    assert "not a combined English + C audit" in out
    assert generated_prompts == ["write main"]
    assert verifier_kwargs == [{"container_mode": True}]


def test_dual_audit_missing_english_key_fails_without_explicit_skip(
    monkeypatch, tmp_path,
):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    checkpoint.write_bytes(b"placeholder")
    tokenizer.write_text("{}", encoding="utf-8")
    args = dual_audit.build_arg_parser().parse_args([
        "--checkpoint", str(checkpoint),
        "--tokenizer", str(tokenizer),
    ])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(SystemExit, match="OPENAI_API_KEY.*--skip-english"):
        asyncio.run(dual_audit.main_async(args))


def test_dual_audit_missing_checkpoint_exits_nonzero(tmp_path):
    args = dual_audit.build_arg_parser().parse_args([
        "--checkpoint", str(tmp_path / "missing.pt"),
        "--tokenizer", str(tmp_path / "tok.json"),
    ])

    with pytest.raises(SystemExit) as exc:
        asyncio.run(dual_audit.main_async(args))

    assert exc.value.code == 1

"""Regression tests for evaluate_model's truncation diagnostic + arch-mismatch guard (EVAL).

The model emits "<thought>{reasoning}</thought>{code}" sharing ONE token budget; a budget too
small truncates the answer and the sample mis-reads as a model failure. evaluate_model must surface
a per-sample `truncated` flag (True when generation stopped on the budget rather than eos) so the
report can separate budget-truncation from incapability, and must raise a legible SystemExit (not a
raw torch RuntimeError) when a checkpoint does not match the current model config.
"""
import hashlib
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
REPO = os.path.dirname(GEM)
sys.path.insert(0, os.path.join(REPO, "strict_c_pipeline"))   # evaluate_model's `from src...`
sys.path.insert(0, GEM)

from main import create_train_from_scratch_trainer, TrainingRunConfig
from tokenizer import ReasoningTokenizer
import evaluate_model
from evaluate_model import TrainedModelInterface, load_eval_model
from checkpoint_metadata import save_metadata_sidecar, sha256_file


class _StubTokenizer:
    eos_id = 2

    def encode(self, text):
        return [1, 1, 1]

    def decode(self, ids):
        return "stub"


class _StubModel:
    """Returns a fixed completion appended to the prompt ids; never emits eos unless told to."""

    def __init__(self, completion_ids):
        self._completion = completion_ids

    def eval(self):
        pass

    def parameters(self):
        yield torch.zeros(1)  # gives .device == cpu for the interface

    def generate(self, input_ids, max_new_tokens, eos_id):
        comp = torch.tensor([self._completion], dtype=torch.long)
        return torch.cat([input_ids, comp], dim=1)


def test_truncated_true_when_budget_exhausted_without_eos():
    # Completion has no eos (2) -> generation stopped on the budget -> truncated.
    iface = TrainedModelInterface(_StubModel([3, 4, 5]), _StubTokenizer())
    iface.generate("solve it")
    assert iface.truncation_flags == [True]


def test_truncated_false_when_eos_emitted():
    # Completion contains eos (2) -> generation terminated on eos -> not truncated.
    iface = TrainedModelInterface(_StubModel([3, 2]), _StubTokenizer())
    iface.generate("solve it")
    assert iface.truncation_flags == [False]


def test_max_new_tokens_is_configurable():
    captured = {}

    class _CapModel(_StubModel):
        def generate(self, input_ids, max_new_tokens, eos_id):
            captured["budget"] = max_new_tokens
            return super().generate(input_ids, max_new_tokens, eos_id)

    iface = TrainedModelInterface(_CapModel([3, 2]), _StubTokenizer(), max_new_tokens=512)
    iface.generate("solve it")
    assert captured["budget"] == 512


def test_generate_returns_full_thought_envelope_for_auditor():
    class _ThoughtTokenizer(_StubTokenizer):
        def decode(self, ids):
            return "reasoning</thought>\nint add(int a,int b){return a+b;}"

    iface = TrainedModelInterface(_StubModel([3, 2]), _ThoughtTokenizer())
    out = iface.generate("write add")

    assert out.startswith("<thought>\nreasoning</thought>")


def test_generate_uses_canonical_think_seed_for_native_tokenizer():
    seen = []

    class _NativeTokenizer(_StubTokenizer):
        has_native_think_tokens = True

        def encode(self, text):
            seen.append(text)
            return [1, 1, 1]

        def decode(self, ids):
            return "reasoning</think>\nint f(void){return 1;}"

    iface = TrainedModelInterface(
        _StubModel([3, 2]), _NativeTokenizer(),
        reasoning_format="think-v1")
    out = iface.generate("write f")

    assert seen == ["write f\n<think>\n"]
    assert out.startswith("<think>\nreasoning</think>")


def test_generate_refuses_context_truncation_that_would_drop_thought_seed():
    class _LongTokenizer(_StubTokenizer):
        def encode(self, text):
            assert text.endswith("\n<thought>\n")
            return list(range(9))

    model = _StubModel([3, 2])
    iface = TrainedModelInterface(model, _LongTokenizer(), seq_len=8)

    with pytest.raises(ValueError, match="refusing silent prompt truncation"):
        iface.generate("oversized prompt")


def _tiny_checkpoint(tmp, n_layers=2, seq_len=1152):
    tok = ReasoningTokenizer.train(
        iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 30), vocab_size=512)
    tpath = os.path.join(tmp, "tok.json")
    tok.save(tpath)
    cfg = TrainingRunConfig(mode="scratch", d_model=32, num_heads=4,
                            n_layers=n_layers, seq_len=seq_len)
    cfg.vocab_size = tok.vocab_size
    tr = create_train_from_scratch_trainer(cfg, with_reference=False, tokenizer=tok)
    ckpt = os.path.join(tmp, "m.pt")
    torch.save(tr.model.state_dict(), ckpt)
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
    return tpath, ckpt


def _tiny_unbound_legacy_checkpoint(tmp):
    tpath = os.path.join(GEM, "artifacts", "tokenizer.json")
    tok = ReasoningTokenizer.load(tpath)
    assert tok.has_native_think_tokens is False
    cfg = TrainingRunConfig(
        mode="scratch",
        d_model=32,
        num_heads=4,
        n_layers=2,
        seq_len=1152,
    )
    cfg.vocab_size = tok.vocab_size
    trainer = create_train_from_scratch_trainer(
        cfg, with_reference=False, tokenizer=tok)
    ckpt = os.path.join(tmp, "legacy.pt")
    torch.save(trainer.model.state_dict(), ckpt)
    sidecar = evaluate_model.training_state_path(ckpt)
    torch.save(
        {"run_config": {"d_model": 32, "num_heads": 4}},
        sidecar,
    )
    return tpath, ckpt, sidecar


def _write_train_state(ckpt, tokenizer_path, num_heads):
    save_metadata_sidecar(ckpt, {
        "d_model": 32,
        "num_heads": num_heads,
        "n_layers": 2,
        "n_kv_heads": num_heads,
        "seq_len": 1152,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "tokenizer_sha256": sha256_file(tokenizer_path),
    })


def _write_full_train_state(ckpt, tokenizer_path, num_heads):
    """Mirror the resume-sidecar shape that carries NumPy RNG metadata."""
    root, ext = os.path.splitext(ckpt)
    torch.save(
        {
            "checkpoint_sha256": sha256_file(ckpt),
            "run_config": {
                "model_config_version": 1,
                "d_model": 32,
                "num_heads": num_heads,
                "n_layers": 2,
                "n_kv_heads": num_heads,
                "seq_len": 1152,
                "rope_theta": 10000.0,
                "d_ff": 128,
                "use_mla": False,
                "use_moe": False,
                "num_experts": 0,
                "moe_top_k": 2,
                "moe_aux_coef": 0.01,
                "tokenizer_sha256": sha256_file(tokenizer_path),
            },
            "model_state_dict": {"weight": torch.zeros(1)},
            "optimizer_state_dict": {"state": {}, "param_groups": []},
            "numpy_random_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "completed_epochs": 1,
            "step": 2,
        },
        f"{root}.train_state{ext or '.pt'}",
    )


class _UnexpectedPickleGlobal:
    pass


def test_arch_mismatch_raises_clear_systemexit():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp)  # checkpoint is d_model=32
        with pytest.raises(SystemExit) as ei:
            load_eval_model(ckpt, tpath, d_model=64, num_heads=4)  # mismatched config
        assert "disagrees" in str(ei.value)


def test_load_eval_model_succeeds_on_matching_config():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp)
        trainer, tok = load_eval_model(ckpt, tpath, d_model=32, num_heads=4)
        assert trainer.model.vocab_size == tok.vocab_size


def test_load_eval_model_records_bound_architecture_and_source_paths():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp)

        trainer, _ = load_eval_model(ckpt, tpath, d_model=32, num_heads=4)

        authority = trainer.evaluation_input_authority
        assert authority["checkpoint_path"] == os.path.abspath(ckpt)
        assert authority["sidecar_path"] == os.path.abspath(
            evaluate_model.training_state_path(ckpt))
        assert authority["tokenizer_path"] == os.path.abspath(tpath)
        assert authority["checkpoint_metadata_mode"] == (
            "bound_complete_model_config")
        assert authority["architecture_binding"] == (
            "bound_metadata_and_checkpoint_state")
        assert authority["architecture"] == {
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
        }


def test_load_eval_model_labels_unbound_legacy_architecture_resolution():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt, sidecar = _tiny_unbound_legacy_checkpoint(tmp)

        trainer, _ = load_eval_model(
            ckpt,
            tpath,
            d_model=32,
            num_heads=4,
            n_layers=2,
            n_kv_heads=4,
            seq_len=1152,
            rope_theta=10000.0,
            d_ff=128,
            use_mla=False,
            use_moe=False,
            num_experts=0,
            moe_top_k=2,
            moe_aux_coef=0.01,
        )

        authority = trainer.evaluation_input_authority
        assert authority["sidecar_sha256"] == sha256_file(sidecar)
        assert authority["checkpoint_metadata_mode"] == (
            "unbound_legacy_sidecar")
        assert authority["architecture_binding"] == (
            "explicit_legacy_arguments_and_checkpoint_state")
        assert authority["architecture"]["d_model"] == 32
        assert authority["architecture"]["use_moe"] is False


def test_load_eval_model_uses_train_state_num_heads_when_omitted():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp)
        _write_train_state(ckpt, tpath, num_heads=4)

        trainer, _ = load_eval_model(ckpt, tpath, d_model=32)

        assert trainer.model.num_heads == 4


def test_load_eval_model_reads_full_resume_sidecar_safely():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp)
        _write_full_train_state(ckpt, tpath, num_heads=4)

        trainer, _ = load_eval_model(ckpt, tpath, d_model=32)

        assert trainer.model.num_heads == 4


def test_checkpoint_metadata_rejects_unallowlisted_pickle_global():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp)
        root, ext = os.path.splitext(ckpt)
        torch.save(
            {
                "checkpoint_sha256": sha256_file(ckpt),
                "run_config": {"num_heads": 4},
                "unexpected": _UnexpectedPickleGlobal(),
            },
            f"{root}.train_state{ext or '.pt'}",
        )

        with pytest.raises(SystemExit, match="unsafe pickle globals"):
            load_eval_model(ckpt, tpath, d_model=32)


@pytest.mark.parametrize("num_heads", [True, False, 0, -1])
def test_resolve_checkpoint_num_heads_rejects_invalid_explicit_value(
        tmp_path, num_heads):
    with pytest.raises(SystemExit, match="positive integer"):
        evaluate_model.resolve_checkpoint_num_heads(
            str(tmp_path / "model.pt"), num_heads)


def test_load_eval_model_rejects_num_heads_mismatch_from_sidecar():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp)
        _write_train_state(ckpt, tpath, num_heads=4)

        with pytest.raises(SystemExit, match="disagrees"):
            load_eval_model(ckpt, tpath, d_model=32, num_heads=8)


def test_load_eval_model_disables_unused_reference_model(monkeypatch):
    import checkpoint_model_loader

    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp)
        calls = []
        real_factory = checkpoint_model_loader.create_train_from_scratch_trainer

        def spy_factory(config, *args, **kwargs):
            calls.append(kwargs.get("with_reference"))
            return real_factory(config, *args, **kwargs)

        monkeypatch.setattr(
            checkpoint_model_loader, "create_train_from_scratch_trainer", spy_factory)

        load_eval_model(ckpt, tpath, d_model=32, num_heads=4)

        assert calls == [False]


def test_load_eval_model_threads_context_and_layers():
    with tempfile.TemporaryDirectory() as tmp:
        tpath, ckpt = _tiny_checkpoint(tmp, n_layers=3, seq_len=2560)
        trainer, _ = load_eval_model(
            ckpt,
            tpath,
            d_model=32,
            num_heads=4,
            n_layers=3,
            seq_len=2560,
        )
        assert trainer.model.n_layers == 3
        assert trainer.model.seq_len == 2560


def test_limit_benchmark_data_keeps_prefix_and_default_all():
    rows = [{"id": i} for i in range(5)]
    assert evaluate_model.limit_benchmark_data(rows, None) == rows
    assert evaluate_model.limit_benchmark_data(rows, 2) == rows[:2]


def test_limit_benchmark_data_rejects_non_positive_limit():
    with pytest.raises(SystemExit) as ei:
        evaluate_model.limit_benchmark_data([{"id": 1}], 0)
    assert "--limit must be positive" in str(ei.value)


def test_make_verifier_defaults_to_container_and_requires_explicit_host_opt_in(monkeypatch):
    modes = []

    class FakeVerifier:
        def __init__(self, container_mode):
            modes.append(container_mode)

    monkeypatch.setattr(evaluate_model, "VerificationEngine", FakeVerifier)

    evaluate_model.make_verifier(unsafe_host_verifier=False)
    evaluate_model.make_verifier(unsafe_host_verifier=True)

    assert modes == [True, False]


def test_bind_verifier_run_authority_pins_exact_gcc13_image(monkeypatch):
    image_id = "sha256:" + "9" * 64
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1:3] == ["image", "inspect"]:
            return SimpleNamespace(returncode=0, stdout=image_id + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="13.4.0\n", stderr="")

    verifier = SimpleNamespace(
        container_mode=True,
        container_image="cmodels-strict-c-verifier:ubuntu24",
        exec_timeout=5,
        docker_timeout=60,
        exec_cpus="1",
        exec_memory="512m",
        require_distinct_outputs=False,
    )
    monkeypatch.setattr(evaluate_model.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(evaluate_model.subprocess, "run", fake_run)

    authority = evaluate_model.bind_verifier_run_authority(
        verifier, mode_label="external benchmark mode")

    assert verifier.container_image == image_id
    assert authority == {
        "container_mode": True,
        "host_execution": False,
        "container_image_reference": "cmodels-strict-c-verifier:ubuntu24",
        "container_image_id": image_id,
        "gcc_version": "13.4.0",
        "gcc_major": 13,
        "c_standard": "c11",
        "exec_timeout_seconds": 5,
        "docker_timeout_seconds": 60,
        "exec_cpus": "1",
        "exec_memory": "512m",
        "require_distinct_outputs": False,
    }
    assert calls[0][:3] == ["/usr/bin/docker", "image", "inspect"]
    assert image_id in calls[1]


def test_bind_verifier_run_authority_rejects_non_gcc13(monkeypatch):
    image_id = "sha256:" + "8" * 64
    responses = iter([
        SimpleNamespace(returncode=0, stdout=image_id + "\n", stderr=""),
        SimpleNamespace(returncode=0, stdout="15.2.1\n", stderr=""),
    ])
    verifier = SimpleNamespace(
        container_mode=True,
        container_image="wrong:latest",
        exec_timeout=5,
        docker_timeout=60,
        exec_cpus="1",
        exec_memory="512m",
        require_distinct_outputs=False,
    )
    monkeypatch.setattr(evaluate_model.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(
        evaluate_model.subprocess, "run", lambda *_args, **_kwargs: next(responses))

    with pytest.raises(SystemExit, match="requires GCC 13"):
        evaluate_model.bind_verifier_run_authority(
            verifier, mode_label="external benchmark mode")


def test_bound_verifier_authority_rejects_midrun_image_change():
    image_id = "sha256:" + "8" * 64
    authority = {
        "container_mode": True,
        "host_execution": False,
        "container_image_id": image_id,
        "gcc_major": 13,
        "c_standard": "c11",
        "exec_timeout_seconds": 5,
        "docker_timeout_seconds": 60,
        "exec_cpus": "1",
        "exec_memory": "512m",
        "require_distinct_outputs": False,
    }
    verifier = SimpleNamespace(
        container_mode=True,
        container_image="sha256:" + "9" * 64,
        exec_timeout=5,
        docker_timeout=60,
        exec_cpus="1",
        exec_memory="512m",
        require_distinct_outputs=False,
    )

    with pytest.raises(SystemExit, match="container_image_id changed"):
        evaluate_model._assert_verifier_run_authority_current(
            verifier,
            authority,
            mode_label="external benchmark mode",
        )


def test_attach_truncation_diagnostics_aligns_only_generated_rows():
    results = {
        "details": [
            {"success": False, "auditable": False, "generated": False},
            {"success": False, "auditable": True, "generated": True},
            {"success": True, "auditable": True, "generated": True},
        ],
    }

    evaluate_model.attach_truncation_diagnostics(results, [True, False])

    assert [row["truncated"] for row in results["details"]] == [False, True, False]
    assert results["truncated_count"] == 1
    assert results["truncated_failures"] == 1


def test_capability_truncation_evidence_requires_one_flag_per_case():
    results = {"details": [
        {"success": True, "generated": True},
        {"success": False, "generated": True},
    ]}

    evaluate_model.attach_capability_truncation_diagnostics(
        results, [False, True])

    assert [row["truncated"] for row in results["details"]] == [False, True]
    assert results["truncated_count"] == 1
    assert results["truncated_failures"] == 1
    assert results["complete_truncation_evidence"] is True

    with pytest.raises(RuntimeError, match="every bound case"):
        evaluate_model.attach_capability_truncation_diagnostics(
            results, [False])


def test_capability_truncation_evidence_rejects_missing_generation():
    results = {"details": [
        {"success": False, "generated": False},
    ]}

    with pytest.raises(RuntimeError, match="lacks a model generation"):
        evaluate_model.attach_capability_truncation_diagnostics(
            results, [False])


def test_eval_arg_parser_exposes_bounded_local_audit_options():
    parser = evaluate_model.build_arg_parser()
    args = parser.parse_args([
        "--limit", "3",
        "--output", "tmp/audit.json",
        "--unsafe-host-verifier",
    ])
    assert args.limit == 3
    assert args.output == "tmp/audit.json"
    assert args.unsafe_host_verifier is True


def test_eval_arg_parser_exposes_capability_holdout_v2_manifest():
    args = evaluate_model.build_arg_parser().parse_args([
        "--capability-holdout-v2-manifest", "holdout/manifest.json",
    ])

    assert args.capability_holdout_v2_manifest == "holdout/manifest.json"


@pytest.mark.parametrize(
    "extra,match",
    [
        (["--limit", "1"], "complete bound holdout"),
        (["--n-per-bucket", "2"], "complete bound holdout"),
        (["--unsafe-host-verifier"], "sandbox"),
    ],
)
def test_capability_mode_rejects_diagnostic_or_host_shortcuts(extra, match):
    args = evaluate_model.build_arg_parser().parse_args([
        "--capability-holdout-v2-manifest", "holdout/manifest.json",
        *extra,
    ])

    with pytest.raises(SystemExit, match=match):
        evaluate_model.validate_capability_args(args)


def test_capability_failure_taxonomy_is_exhaustive_and_disjoint():
    results = {
        "success_count": 3,
        "accuracy": 3 / 8,
        "details": [
            {"success": True, "auditable": True, "verification": {"success": True}},
            {"success": True, "auditable": True, "truncated": True,
             "verification": {"success": True}},
            {"success": True, "auditable": False, "truncated": False,
             "verification": {"success": True}},
            {"success": False, "auditable": False,
             "verification": {"success": False, "failure_kind": "missing_testbench"}},
            {"success": False, "auditable": True, "truncated": True,
             "verification": {"success": False, "failure_kind": "compilation"}},
            {"success": False, "auditable": True, "truncated": False,
             "verification": {"success": False, "failure_kind": "compilation"}},
            {"success": False, "auditable": True, "truncated": False,
             "verification": {"success": False,
                              "failure_kind": "malformed_reasoning_envelope"}},
            {"success": False, "auditable": True, "truncated": False,
             "verification": {"success": False,
                              "failure_kind": "sandbox_infrastructure_error"}},
            {"success": False, "auditable": True, "truncated": False,
             "verification": {"success": False, "failure_kind": "wrong_output"}},
        ]
    }

    taxonomy = evaluate_model.attach_capability_failure_taxonomy(results)

    assert taxonomy == {
        "pass": 1,
        "compile_interface": 2,
        "semantic": 1,
        "truncation": 2,
        "verifier_infrastructure": 1,
        "unauditable": 2,
    }
    assert sum(taxonomy.values()) == len(results["details"])
    assert [row["capability_outcome"] for row in results["details"]] == [
        "pass", "truncation", "unauditable", "unauditable", "truncation", "compile_interface",
        "compile_interface", "verifier_infrastructure", "semantic",
    ]
    assert results["success_count"] == 1
    assert results["accuracy"] == 1 / len(results["details"])
    assert results["raw_success_count"] == 3
    assert results["raw_accuracy"] == 3 / 8


def test_capability_run_authority_requires_stable_source_state(monkeypatch):
    model = torch.nn.Linear(2, 2)
    model.seq_len = 1152
    trainer = SimpleNamespace(
        evaluation_input_authority={"checkpoint_sha256": "a" * 64},
        model=model,
        reasoning_format="thought-legacy",
    )
    model_interface = SimpleNamespace(
        model=model,
        seq_len=1152,
        max_new_tokens=512,
        reasoning_format="thought-legacy",
        greedy=True,
        temperature=1.0,
        top_k=None,
        device=torch.device("cpu"),
    )
    image_id = "sha256:" + "9" * 64
    verifier = SimpleNamespace(
        container_mode=True,
        container_image=image_id,
        exec_timeout=5,
        docker_timeout=60,
        exec_cpus="1",
        exec_memory="512m",
        require_distinct_outputs=False,
    )
    verifier_authority = {
        "container_mode": True,
        "host_execution": False,
        "container_image_reference": "strict-c:tag",
        "container_image_id": image_id,
        "gcc_version": "13.4.0",
        "gcc_major": 13,
        "c_standard": "c11",
        "exec_timeout_seconds": 5,
        "docker_timeout_seconds": 60,
        "exec_cpus": "1",
        "exec_memory": "512m",
        "require_distinct_outputs": False,
    }
    args = type("Args", (), {"max_new_tokens": 512, "seq_len": 1152})()
    initial = {"source_revision": "1" * 40, "source_dirty": False}
    monkeypatch.setattr(
        evaluate_model, "capture_capability_source_state", lambda: dict(initial))

    authority = evaluate_model.capability_run_authority(
        trainer,
        args,
        initial,
        model_interface=model_interface,
        verifier=verifier,
        verifier_authority=verifier_authority,
        verification_workers=4,
    )

    assert authority["source_revision"] == "1" * 40
    assert authority["source_state_stable"] is True
    assert authority["promotion_eligible_source"] is True
    assert authority["generation"] == {
        "decoding": "greedy",
        "greedy": True,
        "temperature": None,
        "top_k": None,
        "max_new_tokens": 512,
        "seq_len": 1152,
        "reasoning_format": "thought-legacy",
    }
    assert authority["verification"] == {
        **verifier_authority,
        "audit_workers": 4,
    }
    assert authority["runtime"]["model_device"] == "cpu"
    assert authority["runtime"]["parameter_dtype"] == "torch.float32"


def test_capability_run_authority_rejects_midrun_source_change(monkeypatch):
    trainer = type("Trainer", (), {
        "evaluation_input_authority": {"checkpoint_sha256": "a" * 64},
        "model": type("Model", (), {"seq_len": 1152})(),
    })()
    args = type("Args", (), {"max_new_tokens": 512, "seq_len": 1152})()
    initial = {"source_revision": "1" * 40, "source_dirty": False}
    monkeypatch.setattr(
        evaluate_model, "capture_capability_source_state",
        lambda: {"source_revision": "2" * 40, "source_dirty": False})

    with pytest.raises(SystemExit, match="source state changed"):
        evaluate_model.capability_run_authority(trainer, args, initial)


def test_untracked_source_hash_is_streaming_and_exact(tmp_path, monkeypatch):
    source = tmp_path / "large-source.bin"
    payload = (b"source-state" * 100000) + b"tail"
    source.write_bytes(payload)
    monkeypatch.setattr(
        evaluate_model.Path, "read_bytes",
        lambda _self: (_ for _ in ()).throw(
            AssertionError("source hashing must not call read_bytes")))

    kind, byte_length, digest = evaluate_model._hash_untracked_source_path(source)

    assert kind == "file"
    assert byte_length == len(payload)
    assert digest == hashlib.sha256(payload).hexdigest()


def test_untracked_symlink_hash_binds_link_text(tmp_path):
    link = tmp_path / "source-link"
    link.symlink_to("relative-target")

    kind, byte_length, digest = evaluate_model._hash_untracked_source_path(link)

    payload = b"relative-target"
    assert kind == "symlink"
    assert byte_length == len(payload)
    assert digest == hashlib.sha256(payload).hexdigest()


def test_source_state_capture_requires_convergent_observations(monkeypatch):
    observations = iter([
        ("1" * 40, b"", b"first", b"", []),
        ("1" * 40, b"", b"second", b"", []),
    ])
    monkeypatch.setattr(
        evaluate_model, "_capture_capability_source_observation",
        lambda: next(observations))

    with pytest.raises(SystemExit, match="did not converge"):
        evaluate_model.capture_capability_source_state()


def test_source_state_capture_returns_converged_descriptor(monkeypatch):
    observation = ("1" * 40, b" dirty", b"diff", b"", [])
    monkeypatch.setattr(
        evaluate_model, "_capture_capability_source_observation",
        lambda: observation)

    state = evaluate_model.capture_capability_source_state()

    assert state["source_revision"] == "1" * 40
    assert state["source_dirty"] is True
    assert len(state["source_state_sha256"]) == 64


def test_capability_report_publish_is_atomic_and_exclusive(tmp_path):
    output = tmp_path / "reports" / "capability.json"
    payload = {"kind": "capability_holdout_v2", "answer": 42}

    published = evaluate_model.publish_capability_json_exclusive(output, payload)

    assert published == str(output)
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert list(output.parent.glob(".capability-eval-*.tmp")) == []
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        evaluate_model.publish_capability_json_exclusive(output, {"answer": 7})
    assert json.loads(output.read_text(encoding="utf-8")) == payload


def test_capability_report_publish_refuses_dangling_symlink(tmp_path):
    output = tmp_path / "capability.json"
    output.symlink_to(tmp_path / "missing.json")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        evaluate_model.publish_capability_json_exclusive(output, {"answer": 42})


def test_capability_case_identity_join_is_complete_and_ordered():
    rows = [{"case_id": "c-001"}, {"case_id": "c-002"}]
    results = {"total": 2, "details": [
        {"success": True}, {"success": False},
    ]}

    evaluate_model.bind_capability_case_identities(results, rows, "strict-C")

    assert [row["case_id"] for row in results["details"]] == ["c-001", "c-002"]
    assert results["complete_case_identity_join"] is True


@pytest.mark.parametrize(
    "results,rows,match",
    [
        ({"total": 2, "details": [{}]},
         [{"case_id": "c-001"}, {"case_id": "c-002"}], "complete bound"),
        ({"total": 1, "details": [{"case_id": "wrong"}]},
         [{"case_id": "c-001"}], "identity mismatch"),
        ({"total": 2, "details": [{}, {}]},
         [{"case_id": "same"}, {"case_id": "same"}], "not unique"),
    ],
)
def test_capability_case_identity_join_rejects_incomplete_or_ambiguous(
    results, rows, match,
):
    with pytest.raises(RuntimeError, match=match):
        evaluate_model.bind_capability_case_identities(results, rows, "strict-C")


def test_main_exits_nonzero_when_checkpoint_missing(monkeypatch, tmp_path):
    missing = tmp_path / "missing.pt"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_model.py",
        "--checkpoint", str(missing),
    ])

    with pytest.raises(SystemExit) as exc:
        evaluate_model.main()

    assert exc.value.code == 1


def test_main_exits_nonzero_when_benchmark_missing(monkeypatch, tmp_path):
    checkpoint = tmp_path / "m.pt"
    checkpoint.write_bytes(b"stub")
    monkeypatch.setattr(sys, "argv", [
        "evaluate_model.py",
        "--checkpoint", str(checkpoint),
    ])
    monkeypatch.setattr(evaluate_model, "load_eval_model",
                        lambda *args, **kwargs: (type("T", (), {"model": object()})(), object()))
    monkeypatch.setattr(evaluate_model, "TrainedModelInterface",
                        lambda *args, **kwargs: object())
    monkeypatch.setattr(evaluate_model, "make_verifier", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(evaluate_model, "ModelAuditor",
                        lambda *args, **kwargs: object())
    monkeypatch.setattr(
        evaluate_model.os.path, "exists",
        lambda path: str(path) == str(checkpoint))

    with pytest.raises(SystemExit) as exc:
        evaluate_model.main()

    assert exc.value.code == 1

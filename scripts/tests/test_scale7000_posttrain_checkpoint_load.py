import importlib.util
import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "audits" / "run_scale7000_formulafix_posttrain.py"


def attach_truncation_diagnostics_for_test(results, flags):
    bool_flags = [bool(flag) for flag in flags]
    flag_index = 0
    for detail in results.get("details", []):
        if detail.get("generated", True):
            if flag_index < len(bool_flags):
                truncated = bool_flags[flag_index]
                flag_index += 1
            else:
                truncated = False
        else:
            truncated = False
        detail["truncated"] = truncated
    results["truncated_count"] = sum(bool_flags)
    results["truncated_failures"] = sum(
        1
        for detail in results.get("details", [])
        if detail.get("auditable", True)
        and detail.get("truncated")
        and not detail.get("success")
    )
    return results


def run_fake_audit(auditor, samples, *, max_workers, progress_callback):
    assert max_workers > 0
    details = []
    for completed, sample in enumerate(samples, start=1):
        details.append(auditor.evaluate_sample(sample))
        progress_callback(completed, len(samples))
    auditable = [row for row in details if row.get("auditable", True)]
    successes = sum(1 for row in auditable if row["success"])
    return {
        "total": len(samples),
        "auditable": len(auditable),
        "skipped_no_testbench": len(details) - len(auditable),
        "success_count": successes,
        "accuracy": successes / max(len(auditable), 1),
        "details": details,
    }


def load_module():
    spec = importlib.util.spec_from_file_location(
        "scale7000_posttrain_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_main_loads_checkpoint_once_and_reuses_state(tmp_path, monkeypatch):
    module = load_module()
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("placeholder", encoding="utf-8")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(
        (REPO / "gem_pipeline" / "artifacts" / "tokenizer.json").read_bytes())
    status = tmp_path / "status.json"
    state = {"weight": torch.ones(2)}
    loads = {"n": 0}

    def fake_load(*_args, **_kwargs):
        loads["n"] += 1
        return state

    def fake_audit(
            _args, checkpoint_state, status=None, checkpoint_bundle=None):
        assert checkpoint_state is state
        assert status is not None
        assert checkpoint_bundle is not None
        return {"total": 0, "passed": 0}

    monkeypatch.setattr(module.torch, "load", fake_load)
    monkeypatch.setattr(module, "_wait_for_training", lambda _args, _status: None)
    monkeypatch.setattr(module, "_require_complete_log", lambda *a, **k: None)
    monkeypatch.setattr(module, "_run_audit", fake_audit)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_scale7000_formulafix_posttrain.py",
            "--checkpoint",
            str(checkpoint),
            "--tokenizer",
            str(tokenizer),
            "--d-model",
            "32",
            "--num-heads",
            "4",
            "--n-layers",
            "2",
            "--n-kv-heads",
            "4",
            "--seq-len",
            "32",
            "--rope-theta",
            "10000",
            "--d-ff",
            "128",
            "--no-use-mla",
            "--no-use-moe",
            "--moe-aux-coef",
            "0.01",
            "--status-out",
            str(status),
        ],
    )

    assert module.main() == 0
    assert loads["n"] == 1
    saved_status = json.loads(status.read_text(encoding="utf-8"))
    assert saved_status["checkpoint_sha256"] == hashlib.sha256(
        checkpoint.read_bytes()).hexdigest()
    assert saved_status["tokenizer_sha256"] == hashlib.sha256(
        tokenizer.read_bytes()).hexdigest()


def test_run_audit_rejects_unbound_preloaded_checkpoint_state():
    module = load_module()

    with pytest.raises(RuntimeError, match="immutable checkpoint consumer bundle"):
        module._run_audit(
            SimpleNamespace(),
            checkpoint_state={"weight": torch.ones(1)},
        )


def test_wait_for_training_rereads_pid_file_after_restart(tmp_path, monkeypatch):
    module = load_module()
    pid_file = tmp_path / "train.pid"
    train_log = tmp_path / "train.log"
    status = tmp_path / "status.json"
    pid_file.write_text("101\n", encoding="utf-8")
    train_log.write_text("", encoding="utf-8")
    calls = []
    sleeps = {"n": 0}

    def fake_pid_matches(pid, token):
        calls.append(pid)
        return pid == 101 and sleeps["n"] == 0

    def fake_sleep(_seconds):
        sleeps["n"] += 1
        pid_file.write_text("202\n", encoding="utf-8")

    args = SimpleNamespace(
        pid_file=str(pid_file),
        expected_process_token="train_scaled.py",
        train_log=str(train_log),
        prior_epochs=0,
        expected_total_epochs=240,
        status_out=str(status),
        poll_seconds=1,
        max_wait_seconds=None,
        max_pid_misses=1,
    )

    monkeypatch.setattr(module, "_pid_matches", fake_pid_matches)
    monkeypatch.setattr(module.time, "sleep", fake_sleep)

    module._wait_for_training(args, {})

    assert calls == [101, 202]


def test_pid_matches_uses_wide_ps_for_long_macos_args(monkeypatch):
    module = load_module()
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return module.subprocess.CompletedProcess(
            cmd,
            0,
            stdout="python gem_pipeline/train_scaled.py --out very-long-target.pt",
            stderr="",
        )

    monkeypatch.setattr(module.subprocess, "run", fake_run)

    assert module._pid_matches(123, "very-long-target.pt")
    assert calls[0][0] == ["ps", "-ww", "-p", "123", "-o", "args="]


def test_wait_for_training_tolerates_transient_pid_misses(tmp_path, monkeypatch):
    module = load_module()
    pid_file = tmp_path / "train.pid"
    train_log = tmp_path / "train.log"
    status = tmp_path / "status.json"
    pid_file.write_text("101\n", encoding="utf-8")
    train_log.write_text("", encoding="utf-8")
    calls = []
    match_sequence = iter([True, False, False, True, False, False, False])

    def fake_pid_matches(pid, _token):
        calls.append(pid)
        return next(match_sequence)

    args = SimpleNamespace(
        pid_file=str(pid_file),
        expected_process_token="train_scaled.py",
        train_log=str(train_log),
        prior_epochs=0,
        expected_total_epochs=240,
        status_out=str(status),
        poll_seconds=1,
        max_wait_seconds=None,
        max_pid_misses=3,
    )

    monkeypatch.setattr(module, "_pid_matches", fake_pid_matches)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    module._wait_for_training(args, {})

    final_status = json.loads(status.read_text(encoding="utf-8"))
    assert calls == [101, 101, 101, 101, 101, 101, 101]
    assert final_status["status"] == "training_exited"
    assert final_status["consecutive_pid_misses"] == 3


def test_wait_for_training_treats_deleted_pid_after_start_as_exit(
    tmp_path,
    monkeypatch,
):
    module = load_module()
    train_log = tmp_path / "train.log"
    status = tmp_path / "status.json"
    train_log.write_text(
        "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n",
        encoding="utf-8",
    )
    pids = iter([101, None, None, None])
    sleeps = []

    args = SimpleNamespace(
        pid_file=str(tmp_path / "train.pid"),
        expected_process_token="train_scaled.py",
        train_log=str(train_log),
        prior_epochs=0,
        expected_total_epochs=240,
        status_out=str(status),
        poll_seconds=1,
        max_wait_seconds=None,
        max_pid_misses=2,
    )

    monkeypatch.setattr(module, "_read_pid", lambda _path: next(pids))
    monkeypatch.setattr(module, "_pid_matches", lambda _pid, _token: True)

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) > 2:
            raise AssertionError("deleted pid file was not treated as exit")

    monkeypatch.setattr(module.time, "sleep", fake_sleep)

    module._wait_for_training(args, {})

    final_status = json.loads(status.read_text(encoding="utf-8"))
    assert final_status["status"] == "training_exited"
    assert final_status["consecutive_pid_misses"] == 2
    assert sleeps == [1, 1]


def test_wait_for_training_times_out_when_max_wait_expires(tmp_path, monkeypatch):
    module = load_module()
    pid_file = tmp_path / "train.pid"
    train_log = tmp_path / "train.log"
    status = tmp_path / "status.json"
    pid_file.write_text("101\n", encoding="utf-8")
    train_log.write_text("", encoding="utf-8")
    monotonic_values = iter([0.0, 6.0])

    args = SimpleNamespace(
        pid_file=str(pid_file),
        expected_process_token="train_scaled.py",
        train_log=str(train_log),
        prior_epochs=0,
        expected_total_epochs=240,
        status_out=str(status),
        poll_seconds=1,
        max_wait_seconds=5,
        max_pid_misses=3,
    )

    monkeypatch.setattr(module, "_pid_matches", lambda _pid, _token: True)
    monkeypatch.setattr(module.time, "monotonic", lambda: next(monotonic_values))

    try:
        module._wait_for_training(args, {})
    except TimeoutError as exc:
        assert "max wait" in str(exc)
    else:
        raise AssertionError("wait loop should time out when max wait expires")


def test_run_audit_streams_status_heartbeats(tmp_path, monkeypatch):
    module = load_module()
    audit_out = tmp_path / "audit.json"
    status_out = tmp_path / "status.json"
    statuses = []

    class FakeTrainer:
        model = object()

    class FakeModel:
        def __init__(self, *_args, **_kwargs):
            self.truncation_flags = [False, True]

    class FakeAuditor:
        def __init__(self, model, verifier):
            self.model = model
            self.verifier = verifier
            self.calls = 0

        def evaluate_sample(self, _sample):
            self.calls += 1
            return {"success": self.calls == 1}

        run_audit = run_fake_audit

    evaluate_model = types.ModuleType("evaluate_model")
    evaluate_model.TrainedModelInterface = FakeModel
    evaluate_model.load_eval_model = lambda *a, **k: (FakeTrainer(), object())
    evaluate_model.load_eval_model_from_state = (
        lambda *a, **k: (FakeTrainer(), object()))
    evaluate_model.make_verifier = lambda **_kwargs: object()
    evaluate_model.attach_truncation_diagnostics = attach_truncation_diagnostics_for_test
    src_mod = types.ModuleType("src")
    audit_mod = types.ModuleType("src.audit")
    auditor_mod = types.ModuleType("src.audit.auditor")
    auditor_mod.ModelAuditor = FakeAuditor

    args = SimpleNamespace(
        checkpoint="model.pt",
        tokenizer="tok.json",
        d_model=32,
        num_heads=4,
        n_layers=2,
        n_kv_heads=4,
        seq_len=64,
        rope_theta=10000.0,
        d_ff=128,
        use_mla=False,
        use_moe=False,
        num_experts=0,
        moe_top_k=2,
        moe_aux_coef=0.01,
        max_new_tokens=16,
        unsafe_host_verifier=True,
        samples="samples.json",
        audit_out=str(audit_out),
        status_out=str(status_out),
    )

    def capture_status(_path, status):
        statuses.append(json.loads(json.dumps(status)))

    monkeypatch.setattr(module, "_load_samples", lambda _path: [{}, {}])
    monkeypatch.setattr(module, "_write_status", capture_status)
    monkeypatch.setitem(sys.modules, "evaluate_model", evaluate_model)
    monkeypatch.setitem(sys.modules, "src", src_mod)
    monkeypatch.setitem(sys.modules, "src.audit", audit_mod)
    monkeypatch.setitem(sys.modules, "src.audit.auditor", auditor_mod)

    results = module._run_audit(args, status={})

    phases = [status.get("audit_phase") for status in statuses]
    assert phases == [
        "loading_samples",
        "loading_model",
        "running_audit",
        "running_audit",
        "running_audit",
        "writing_audit",
        "complete",
    ]
    assert statuses[0]["sample_count"] == 2
    assert statuses[2]["sample_count"] == 2
    assert statuses[2]["completed_samples"] == 0
    assert statuses[3]["completed_samples"] == 1
    assert statuses[4]["completed_samples"] == 2
    assert results["truncated_count"] == 1


def test_preloaded_audit_rejects_shape_compatible_head_mismatch(
    tmp_path,
    monkeypatch,
):
    module = load_module()
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights loaded by caller")
    torch.save({
        "metadata_only": True,
        "checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()).hexdigest(),
        "run_config": {
            "model_config_version": 1,
            "d_model": 32,
            "num_heads": 4,
            "n_layers": 2,
            "n_kv_heads": 4,
            "seq_len": 64,
            "rope_theta": 10000.0,
            "d_ff": 128,
            "use_mla": False,
            "use_moe": False,
            "num_experts": 0,
            "moe_top_k": 2,
            "moe_aux_coef": 0.01,
        },
    }, tmp_path / "model.train_state.pt")

    evaluate_model = types.ModuleType("evaluate_model")
    evaluate_model.TrainedModelInterface = object
    evaluate_model.load_eval_model = lambda *a, **k: None
    evaluate_model.load_eval_model_from_state = lambda *a, **k: None
    evaluate_model.make_verifier = lambda **_kwargs: object()
    evaluate_model.attach_truncation_diagnostics = (
        attach_truncation_diagnostics_for_test)
    src_mod = types.ModuleType("src")
    audit_mod = types.ModuleType("src.audit")
    auditor_mod = types.ModuleType("src.audit.auditor")
    auditor_mod.ModelAuditor = object
    monkeypatch.setitem(sys.modules, "evaluate_model", evaluate_model)
    monkeypatch.setitem(sys.modules, "src", src_mod)
    monkeypatch.setitem(sys.modules, "src.audit", audit_mod)
    monkeypatch.setitem(sys.modules, "src.audit.auditor", auditor_mod)
    monkeypatch.setattr(module, "_load_samples", lambda _path: [])

    args = SimpleNamespace(
        checkpoint=str(checkpoint),
        tokenizer="tok.json",
        d_model=None,
        num_heads=8,
        n_layers=None,
        seq_len=None,
        use_moe=None,
        num_experts=None,
        moe_top_k=None,
        max_new_tokens=16,
        max_audit_samples=0,
        unsafe_host_verifier=True,
        samples="samples.json",
        audit_out=str(tmp_path / "audit.json"),
        status_out=str(tmp_path / "status.json"),
    )

    with pytest.raises(RuntimeError, match="num-heads.*disagrees"):
        module._run_audit(args)


def test_run_audit_truncation_flags_skip_non_generated_details(tmp_path, monkeypatch):
    module = load_module()
    audit_out = tmp_path / "audit.json"
    status_out = tmp_path / "status.json"

    class FakeTrainer:
        model = object()

    class FakeModel:
        def __init__(self, *_args, **_kwargs):
            self.truncation_flags = [True]

    class FakeAuditor:
        def __init__(self, model, verifier):
            self.calls = 0

        def evaluate_sample(self, _sample):
            self.calls += 1
            if self.calls == 1:
                return {"success": False, "auditable": False, "generated": False}
            return {"success": False, "auditable": True, "generated": True}

        run_audit = run_fake_audit

    evaluate_model = types.ModuleType("evaluate_model")
    evaluate_model.TrainedModelInterface = FakeModel
    evaluate_model.load_eval_model = lambda *a, **k: (FakeTrainer(), object())
    evaluate_model.load_eval_model_from_state = (
        lambda *a, **k: (FakeTrainer(), object()))
    evaluate_model.make_verifier = lambda **_kwargs: object()
    evaluate_model.attach_truncation_diagnostics = attach_truncation_diagnostics_for_test
    src_mod = types.ModuleType("src")
    audit_mod = types.ModuleType("src.audit")
    auditor_mod = types.ModuleType("src.audit.auditor")
    auditor_mod.ModelAuditor = FakeAuditor

    args = SimpleNamespace(
        checkpoint="model.pt",
        tokenizer="tok.json",
        d_model=32,
        num_heads=4,
        n_layers=2,
        n_kv_heads=4,
        seq_len=64,
        rope_theta=10000.0,
        d_ff=128,
        use_mla=False,
        use_moe=False,
        num_experts=0,
        moe_top_k=2,
        moe_aux_coef=0.01,
        max_new_tokens=16,
        unsafe_host_verifier=True,
        samples="samples.json",
        audit_out=str(audit_out),
        status_out=str(status_out),
    )

    monkeypatch.setattr(module, "_load_samples", lambda _path: [{}, {}])
    monkeypatch.setattr(module, "_write_status", lambda _path, _status: None)
    monkeypatch.setitem(sys.modules, "evaluate_model", evaluate_model)
    monkeypatch.setitem(sys.modules, "src", src_mod)
    monkeypatch.setitem(sys.modules, "src.audit", audit_mod)
    monkeypatch.setitem(sys.modules, "src.audit.auditor", auditor_mod)

    results = module._run_audit(args, status={})

    assert [row["truncated"] for row in results["details"]] == [False, True]
    assert results["truncated_count"] == 1
    assert results["truncated_failures"] == 1


def test_run_audit_honors_sample_limit_and_records_corpus_size(
    tmp_path,
    monkeypatch,
):
    module = load_module()
    audit_out = tmp_path / "audit.json"
    status_out = tmp_path / "status.json"

    class FakeTrainer:
        model = object()

    class FakeModel:
        def __init__(self, *_args, **_kwargs):
            self.truncation_flags = [False, False]

    class FakeAuditor:
        def __init__(self, model, verifier):
            self.calls = 0

        def evaluate_sample(self, sample):
            self.calls += 1
            return {"success": True, "id": sample["id"]}

        run_audit = run_fake_audit

    evaluate_model = types.ModuleType("evaluate_model")
    evaluate_model.TrainedModelInterface = FakeModel
    evaluate_model.load_eval_model = lambda *a, **k: (FakeTrainer(), object())
    evaluate_model.load_eval_model_from_state = (
        lambda *a, **k: (FakeTrainer(), object()))
    evaluate_model.make_verifier = lambda **_kwargs: object()
    evaluate_model.attach_truncation_diagnostics = attach_truncation_diagnostics_for_test
    src_mod = types.ModuleType("src")
    audit_mod = types.ModuleType("src.audit")
    auditor_mod = types.ModuleType("src.audit.auditor")
    auditor_mod.ModelAuditor = FakeAuditor

    args = SimpleNamespace(
        checkpoint="model.pt",
        tokenizer="tok.json",
        d_model=32,
        num_heads=4,
        n_layers=2,
        n_kv_heads=4,
        seq_len=64,
        rope_theta=10000.0,
        d_ff=128,
        use_mla=False,
        use_moe=False,
        num_experts=0,
        moe_top_k=2,
        moe_aux_coef=0.01,
        max_new_tokens=16,
        max_audit_samples=2,
        unsafe_host_verifier=True,
        samples="samples.json",
        audit_out=str(audit_out),
        status_out=str(status_out),
    )

    monkeypatch.setattr(module, "_load_samples", lambda _path: [
        {"id": "a"}, {"id": "b"}, {"id": "c"},
    ])
    monkeypatch.setattr(module, "_write_status", lambda _path, _status: None)
    monkeypatch.setitem(sys.modules, "evaluate_model", evaluate_model)
    monkeypatch.setitem(sys.modules, "src", src_mod)
    monkeypatch.setitem(sys.modules, "src.audit", audit_mod)
    monkeypatch.setitem(sys.modules, "src.audit.auditor", auditor_mod)

    results = module._run_audit(args, status={})

    assert results["total"] == 2
    assert results["corpus_total"] == 3
    assert results["audit_sample_limit"] == 2
    assert [row["id"] for row in results["details"]] == ["a", "b"]


def test_parser_defaults_to_bounded_audit_with_full_audit_override():
    module = load_module()

    bounded = module.build_parser().parse_args([])
    full = module.build_parser().parse_args(["--full-audit"])

    assert bounded.max_audit_samples > 0
    assert bounded.audit_workers == 4
    assert full.max_audit_samples == 0


def test_require_complete_log_ignores_fatal_markers_before_last_restart(tmp_path):
    module = load_module()
    train_log = tmp_path / "train.log"
    checkpoint = tmp_path / "model.pt"
    train_log.write_text(
        "Traceback: old failed launch\n"
        "=== codex restart 2026-07-05T19:28:47-0400 ===\n"
        "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n"
        f"Saved {checkpoint}\n",
        encoding="utf-8",
    )

    module._require_complete_log(
        str(train_log),
        str(checkpoint),
        expected_total_epochs=240,
    )


def test_require_complete_log_ignores_fatal_markers_before_controlled_restart(
    tmp_path,
):
    module = load_module()
    train_log = tmp_path / "train.log"
    checkpoint = tmp_path / "model.pt"
    train_log.write_text(
        "Traceback: old failed launch\n"
        "[codex] controlled restart after effective epoch 119: "
        "batch-cache-size=0, cap=12288\n"
        "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n"
        f"Saved {checkpoint}\n",
        encoding="utf-8",
    )

    module._require_complete_log(
        str(train_log),
        str(checkpoint),
        expected_total_epochs=240,
    )


def test_require_complete_log_scans_full_log_after_long_teardown(tmp_path):
    module = load_module()
    train_log = tmp_path / "train.log"
    checkpoint = tmp_path / "model.pt"
    train_log.write_text(
        "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n"
        f"Saved {checkpoint}\n"
        + "".join(f"posttrain detail {i}\n" for i in range(20001)),
        encoding="utf-8",
    )

    module._require_complete_log(
        str(train_log),
        str(checkpoint),
        expected_total_epochs=240,
    )


def test_require_complete_log_accepts_absolute_saved_checkpoint(tmp_path):
    module = load_module()
    train_log = tmp_path / "train.log"
    checkpoint = "strict_c_pipeline/data/ablation_work/model.pt"
    train_log.write_text(
        "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n"
        f"Saved /Users/user/c-models-codex-run/{checkpoint}\n",
        encoding="utf-8",
    )

    module._require_complete_log(
        str(train_log),
        checkpoint,
        expected_total_epochs=240,
    )


def test_train_progress_finds_epoch_before_long_teardown(tmp_path):
    module = load_module()
    train_log = tmp_path / "train.log"
    train_log.write_text(
        "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n"
        + "".join(f"teardown {i}\n" for i in range(100)),
        encoding="utf-8",
    )

    progress = module._train_progress(str(train_log), expected_total_epochs=240)

    assert progress["latest_epoch"] == 240


def test_train_progress_reports_batch_as_top_level_progress():
    module = load_module()

    progress = module._progress_from_lines(
        [
            "batch epoch=1/155 batch=200/1750 loss_avg=0.0029 "
            "loss_last=0.0001 lr=4.42e-05 elapsed=189.6s",
        ],
        prior_epochs=85,
        expected_total_epochs=240,
    )

    assert progress["latest_event"] == "batch"
    assert progress["latest_epoch"] == 86
    assert progress["total_epochs"] == 240
    assert progress["batch_progress"]["batch"] == 200
    assert "latest_epoch_seconds" not in progress
    assert "latest_loss" not in progress


def test_train_progress_ignores_epoch_metrics_before_latest_restart(tmp_path):
    module = load_module()
    train_log = tmp_path / "train.log"
    train_log.write_text(
        "epoch 6/152  loss=0.0110  lr=2.37e-03  1380.1s\n"
        "=== codex restart 2026-07-05T19:28:47-0400 "
        "using synced audit-fix scripts ===\n"
        "batch epoch=1/152 batch=500/1750 loss_avg=0.0037 "
        "loss_last=0.0005 lr=1.13e-04 elapsed=382.5s\n",
        encoding="utf-8",
    )

    progress = module._train_progress(
        str(train_log),
        prior_epochs=94,
        expected_total_epochs=240,
    )

    assert progress["latest_event"] == "batch"
    assert progress["latest_epoch"] == 95
    assert progress["total_epochs"] == 240
    assert progress["batch_progress"]["batch"] == 500
    assert "latest_epoch_seconds" not in progress
    assert "latest_loss" not in progress

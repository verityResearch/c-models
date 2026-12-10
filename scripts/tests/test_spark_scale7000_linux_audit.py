import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "audits" / "run_spark_scale7000_linux_audit.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "run_spark_scale7000_linux_audit_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _bound_sidecar(module, checkpoint_path, sidecar_path):
    digest = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
    module.torch.save(
        {
            "metadata_only": True,
            "checkpoint_sha256": digest,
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
        },
        sidecar_path,
    )


def _unbound_sidecar(module, sidecar_path):
    module.torch.save(
        {
            "metadata_only": True,
            "run_config": {
                "d_model": 256,
                "num_heads": 8,
                "n_layers": 2,
                "seq_len": 3072,
                "use_moe": False,
            },
        },
        sidecar_path,
    )


def test_bound_pair_sidecar_transfer_failure_preserves_previous_pair(tmp_path, monkeypatch):
    module = load_module()
    checkpoint = tmp_path / "model.pt"
    sidecar = Path(module._training_state_path(str(checkpoint)))
    checkpoint.write_bytes(b"old checkpoint")
    sidecar.write_bytes(b"old sidecar")
    args = module.argparse.Namespace(
        host="spark@spark",
        remote_root="/remote",
        remote_checkpoint="remote/model.pt",
        local_checkpoint=str(checkpoint),
        pull_timeout=30.0,
    )

    def fake_pull(_host, _root, remote, local, **_kwargs):
        if remote.endswith("model.train_state.pt"):
            raise RuntimeError("sidecar transfer failed")
        Path(local).write_bytes(b"new checkpoint")

    monkeypatch.setattr(module, "_pull_file", fake_pull)

    try:
        module._pull_bound_checkpoint_pair(args)
    except RuntimeError as exc:
        assert "sidecar transfer failed" in str(exc)
    else:
        raise AssertionError("pair pull should fail when sidecar transfer fails")

    assert checkpoint.read_bytes() == b"old checkpoint"
    assert sidecar.read_bytes() == b"old sidecar"


def test_bound_pair_is_validated_then_promoted_together(tmp_path, monkeypatch):
    module = load_module()
    checkpoint = tmp_path / "model.pt"
    sidecar = Path(module._training_state_path(str(checkpoint)))
    checkpoint.write_bytes(b"old checkpoint")
    sidecar.write_bytes(b"old sidecar")
    args = module.argparse.Namespace(
        host="spark@spark",
        remote_root="/remote",
        remote_checkpoint="remote/model.pt",
        local_checkpoint=str(checkpoint),
        pull_timeout=30.0,
    )

    def fake_pull(_host, _root, remote, local, **_kwargs):
        local_path = Path(local)
        if remote.endswith("model.train_state.pt"):
            _bound_sidecar(module, local_path.parent / "model.pt", local_path)
        else:
            local_path.write_bytes(b"new checkpoint")

    monkeypatch.setattr(module, "_pull_file", fake_pull)

    module._pull_bound_checkpoint_pair(args)

    assert checkpoint.read_bytes() == b"new checkpoint"
    payload = module.torch.load(sidecar, map_location="cpu", weights_only=True)
    assert payload["checkpoint_sha256"] == hashlib.sha256(b"new checkpoint").hexdigest()
    assert not list(tmp_path.glob(".model.pt.spark-pair.*"))


def test_pair_promotion_rolls_back_both_paths_on_replace_failure(tmp_path, monkeypatch):
    module = load_module()
    stage = tmp_path / "stage"
    stage.mkdir()
    staged_checkpoint = stage / "model.pt"
    staged_sidecar = stage / "model.train_state.pt"
    local_checkpoint = tmp_path / "model.pt"
    local_sidecar = tmp_path / "model.train_state.pt"
    staged_checkpoint.write_bytes(b"new checkpoint")
    staged_sidecar.write_bytes(b"new sidecar")
    local_checkpoint.write_bytes(b"old checkpoint")
    local_sidecar.write_bytes(b"old sidecar")
    real_replace = module.os.replace

    def fail_checkpoint_replace(src, dst):
        if Path(src) == staged_checkpoint:
            raise OSError("injected checkpoint promotion failure")
        return real_replace(src, dst)

    monkeypatch.setattr(module.os, "replace", fail_checkpoint_replace)

    try:
        module._promote_checkpoint_pair(
            staged_checkpoint,
            staged_sidecar,
            local_checkpoint,
            local_sidecar,
        )
    except OSError as exc:
        assert "injected checkpoint promotion failure" in str(exc)
    else:
        raise AssertionError("promotion should surface the injected failure")

    assert local_checkpoint.read_bytes() == b"old checkpoint"
    assert local_sidecar.read_bytes() == b"old sidecar"


def test_present_unbound_sidecar_requires_explicit_legacy_mode(tmp_path, monkeypatch):
    module = load_module()
    checkpoint = tmp_path / "model.pt"
    sidecar = Path(module._training_state_path(str(checkpoint)))
    checkpoint.write_bytes(b"old checkpoint")
    sidecar.write_bytes(b"old sidecar")
    args = module.argparse.Namespace(
        host="spark@spark",
        remote_root="/remote",
        remote_checkpoint="remote/model.pt",
        local_checkpoint=str(checkpoint),
        pull_timeout=30.0,
    )

    def fake_pull(_host, _root, remote, local, **_kwargs):
        local_path = Path(local)
        if remote.endswith("model.train_state.pt"):
            _unbound_sidecar(module, local_path)
        else:
            local_path.write_bytes(b"new checkpoint")

    monkeypatch.setattr(module, "_pull_file", fake_pull)

    try:
        module._pull_bound_checkpoint_pair(args)
    except module.UnboundStagedSidecarError:
        pass
    else:
        raise AssertionError("unbound sidecar must require explicit legacy mode")

    assert checkpoint.read_bytes() == b"old checkpoint"
    assert sidecar.read_bytes() == b"old sidecar"


def test_explicit_legacy_mode_quarantines_present_unbound_sidecar(tmp_path, monkeypatch):
    module = load_module()
    checkpoint = tmp_path / "model.pt"
    sidecar = Path(module._training_state_path(str(checkpoint)))
    checkpoint.write_bytes(b"old checkpoint")
    sidecar.write_bytes(b"old sidecar")
    args = module.argparse.Namespace(
        host="spark@spark",
        remote_root="/remote",
        remote_checkpoint="remote/model.pt",
        local_checkpoint=str(checkpoint),
        pull_timeout=30.0,
    )

    def fake_pull(_host, _root, remote, local, **_kwargs):
        local_path = Path(local)
        if remote.endswith("model.train_state.pt"):
            _unbound_sidecar(module, local_path)
        else:
            local_path.write_bytes(b"new checkpoint")

    monkeypatch.setattr(module, "_pull_file", fake_pull)

    status = module._pull_bound_checkpoint_pair(
        args, allow_unbound_legacy=True
    )

    assert checkpoint.read_bytes() == b"new checkpoint"
    assert not sidecar.exists()
    remote_copy = Path(status["remote_unbound_sidecar_quarantined"])
    stale_copy = Path(status["stale_train_state_quarantined"])
    assert remote_copy.exists()
    assert stale_copy.read_bytes() == b"old sidecar"


def test_complete_explicit_architecture_requires_moe_routing_when_enabled():
    module = load_module()
    dense = module.argparse.Namespace(
        d_model=256, num_heads=8, n_layers=2, seq_len=3072,
        use_moe=False, num_experts=None, moe_top_k=None,
    )
    incomplete_moe = module.argparse.Namespace(
        d_model=256, num_heads=8, n_layers=2, seq_len=3072,
        use_moe=True, num_experts=4, moe_top_k=None,
    )
    complete_moe = module.argparse.Namespace(
        d_model=256, num_heads=8, n_layers=2, seq_len=3072,
        use_moe=True, num_experts=4, moe_top_k=2,
    )

    assert module._complete_explicit_architecture(dense)
    assert not module._complete_explicit_architecture(incomplete_moe)
    assert module._complete_explicit_architecture(complete_moe)


def test_explicit_legacy_backup_failure_preserves_active_pair(tmp_path, monkeypatch):
    module = load_module()
    stage = tmp_path / "stage"
    stage.mkdir()
    staged_checkpoint = stage / "model.pt"
    staged_sidecar = stage / "model.train_state.pt"
    local_checkpoint = tmp_path / "model.pt"
    local_sidecar = tmp_path / "model.train_state.pt"
    staged_checkpoint.write_bytes(b"new checkpoint")
    staged_sidecar.write_bytes(b"remote unbound sidecar")
    local_checkpoint.write_bytes(b"old checkpoint")
    local_sidecar.write_bytes(b"old sidecar")
    monkeypatch.setattr(
        module,
        "_backup_file",
        lambda *_args: (_ for _ in ()).throw(OSError("backup failed")),
    )

    try:
        module._promote_explicit_legacy_checkpoint(
            staged_checkpoint,
            staged_sidecar,
            local_checkpoint,
            local_sidecar,
        )
    except OSError as exc:
        assert "backup failed" in str(exc)
    else:
        raise AssertionError("legacy promotion must surface backup failure")

    assert local_checkpoint.read_bytes() == b"old checkpoint"
    assert local_sidecar.read_bytes() == b"old sidecar"
    assert staged_sidecar.read_bytes() == b"remote unbound sidecar"


def test_alive_once_poll_uses_tail_without_full_log_pull(monkeypatch, tmp_path):
    module = load_module()
    pulled = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--once",
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--remote-log", "remote/train.log",
        "--remote-checkpoint", "remote/model.pt",
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--status-out", str(tmp_path / "status.json"),
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": 123,
        "alive": True,
        "args": "python train_scaled.py",
        "log_size": 12,
        "log_mtime": 1.0,
        "ckpt_size": 34,
        "ckpt_mtime": 2.0,
        "log_tail": [],
    })
    monkeypatch.setattr(module, "_pull_file",
                        lambda host, root, remote, local, *a, **k: pulled.append(
                            (host, root, remote, local)))

    assert module.main() == 0

    assert pulled == []


def test_batch_progress_updates_effective_epoch_summary():
    module = load_module()

    progress = module._latest_progress([
        "batch epoch=1/155 batch=200/1750 loss_avg=0.0029 "
        "loss_last=0.0001 lr=4.42e-05 elapsed=189.6s",
    ], prior_epochs=85, expected_total=240)

    assert progress["latest_epoch"] == 86
    assert progress["total_epochs"] == 240
    assert progress["batch_progress"]["batch"] == 200


def test_batch_after_restart_does_not_keep_stale_epoch_metrics():
    module = load_module()

    progress = module._latest_progress([
        "epoch 6/152  loss=0.0110  lr=2.37e-03  1380.1s",
        "=== codex restart 2026-07-05T19:28:47-0400 "
        "using synced audit-fix scripts ===",
        "batch epoch=1/152 batch=500/1750 loss_avg=0.0037 "
        "loss_last=0.0005 lr=1.13e-04 elapsed=382.5s",
    ], prior_epochs=94, expected_total=240)

    assert progress["latest_epoch"] == 95
    assert progress["total_epochs"] == 240
    assert progress["latest_event"] == "batch"
    assert progress["batch_progress"]["batch"] == 500
    assert "latest_epoch_seconds" not in progress
    assert "latest_loss" not in progress


def test_complete_log_ignores_fatal_before_controlled_restart(tmp_path):
    module = load_module()
    train_log = tmp_path / "train.log"
    train_log.write_text(
        "Traceback (most recent call last): old failed run\n"
        "[codex] controlled restart after effective epoch 120: resume\n"
        "epoch 152/152  loss=0.0010  lr=1.00e-05  1.0s\n"
        "Saved remote/model.pt\n",
        encoding="utf-8",
    )

    module._require_complete_log(
        str(train_log),
        "remote/model.pt",
        prior_epochs=88,
        expected_total_epochs=240,
    )


def test_complete_log_accepts_absolute_saved_checkpoint(tmp_path):
    module = load_module()
    train_log = tmp_path / "train.log"
    checkpoint = "strict_c_pipeline/data/ablation_work/model.pt"
    train_log.write_text(
        "epoch 152/152  loss=0.0000  lr=1.00e-13  1343.5s\n"
        f"Saved /Users/user/c-models-codex-run/{checkpoint}\n",
        encoding="utf-8",
    )

    module._require_complete_log(
        str(train_log),
        checkpoint,
        prior_epochs=88,
        expected_total_epochs=240,
    )


def test_linux_audit_uses_container_verifier_by_default(monkeypatch):
    module = load_module()
    calls = []

    def fake_run(cmd, check=False):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    args = module.build_parser().parse_args([])

    module._run_linux_audit(args)

    assert calls
    assert "--unsafe-host-verifier" not in calls[0]
    assert "--skip-wait" in calls[0]


def test_default_linux_audit_paths_track_current_9gb_run():
    module = load_module()
    args = module.build_parser().parse_args([])

    assert args.remote_log.endswith(
        "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.log")
    assert args.remote_pid.endswith(
        "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.pid")
    assert args.local_log.endswith(
        "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.log")
    assert args.prior_epochs == 88


def test_linux_audit_auto_latest_updates_default_paths(monkeypatch):
    module = load_module()
    args = module.build_parser().parse_args([])

    monkeypatch.setattr(
        module,
        "_remote_latest_scale7000_paths",
        lambda _args: {
            "remote_log": "strict_c_pipeline/data/ablation_work/"
                          "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.log",
            "remote_pid": "strict_c_pipeline/data/ablation_work/"
                          "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.pid",
            "prior_epochs": 88,
        },
    )

    resolved = module._with_latest_scale7000_paths(args)

    assert resolved.remote_log.endswith("_spark_mps_9gb.log")
    assert resolved.remote_pid.endswith("_spark_mps_9gb.pid")
    assert resolved.local_log.endswith("_spark_mps_9gb.log")
    assert resolved.prior_epochs == 88


def test_transient_auto_latest_error_is_recorded_and_retried(monkeypatch, tmp_path):
    module = load_module()
    statuses = []
    snapshot_attempts = {"count": 0}

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--once",
        "--status-out", str(tmp_path / "status.json"),
    ])

    def fake_snapshot(args):
        snapshot_attempts["count"] += 1
        if snapshot_attempts["count"] == 1:
            raise RuntimeError("temporary spark name lookup failure")
        return {
            "pid": 123,
            "alive": True,
            "pid_mismatch": False,
            "args": "python gem_pipeline/train_scaled.py",
            "log_size": None,
            "log_mtime": None,
            "ckpt_size": 34,
            "ckpt_mtime": 2.0,
            "train_state_size": None,
            "train_state_mtime": None,
            "log_tail": [],
            "resolved": {
                "remote_log": (
                    "strict_c_pipeline/data/ablation_work/"
                    "curated_scale7000_formulafix_seq3072_d256_spark_mps_12gb.log"
                ),
                "remote_pid": (
                    "strict_c_pipeline/data/ablation_work/"
                    "curated_scale7000_formulafix_seq3072_d256_spark_mps_12gb.pid"
                ),
                "prior_epochs": 120,
            },
        }

    def capture_status(path, status):
        statuses.append(json.loads(json.dumps(status)))

    monkeypatch.setattr(module, "_remote_snapshot", fake_snapshot)
    monkeypatch.setattr(module, "_write_status", capture_status)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    assert module.main() == 0

    assert snapshot_attempts["count"] == 2
    assert statuses[0]["status"] == "remote_snapshot_error"
    assert "temporary spark name lookup failure" in statuses[0]["last_error"]
    assert statuses[-1]["status"] == "waiting_for_spark_training"
    assert statuses[-1]["remote_log"].endswith("_spark_mps_12gb.log")
    assert statuses[-1]["local_log"].endswith("_spark_mps_12gb.log")
    assert statuses[-1]["train_progress"]["latest_epoch"] == 0


def test_main_auto_latest_uses_snapshot_resolved_paths_without_extra_ssh(
    monkeypatch,
    tmp_path,
):
    module = load_module()
    statuses = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--once",
        "--status-out", str(tmp_path / "status.json"),
    ])

    def fail_if_called(_args):
        raise AssertionError("auto-latest should be resolved inside snapshot")

    monkeypatch.setattr(module, "_remote_latest_scale7000_paths", fail_if_called)
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": 123,
        "alive": True,
        "pid_mismatch": False,
        "args": "python gem_pipeline/train_scaled.py",
        "log_size": None,
        "log_mtime": None,
        "ckpt_size": 34,
        "ckpt_mtime": 2.0,
        "train_state_size": None,
        "train_state_mtime": None,
        "log_tail": [],
        "resolved": {
            "remote_log": (
                "strict_c_pipeline/data/ablation_work/"
                "curated_scale7000_formulafix_seq3072_d256_spark_mps_12gb.log"
            ),
            "remote_pid": (
                "strict_c_pipeline/data/ablation_work/"
                "curated_scale7000_formulafix_seq3072_d256_spark_mps_12gb.pid"
            ),
            "prior_epochs": 120,
        },
    })

    monkeypatch.setattr(module, "_write_status",
                        lambda _path, status: statuses.append(json.loads(
                            json.dumps(status))))

    assert module.main() == 0

    assert statuses[-1]["remote_log"].endswith("_spark_mps_12gb.log")
    assert statuses[-1]["remote_pid"].endswith("_spark_mps_12gb.pid")
    assert statuses[-1]["local_log"].endswith("_spark_mps_12gb.log")
    assert statuses[-1]["train_progress"]["latest_epoch"] == 0


def test_live_progress_keeps_high_water_when_tail_has_no_marker(
    monkeypatch,
    tmp_path,
):
    module = load_module()
    statuses = []
    snapshots = iter([
        {
            "pid": 123,
            "alive": True,
            "pid_mismatch": False,
            "args": "python gem_pipeline/train_scaled.py",
            "log_size": 12,
            "log_mtime": 1.0,
            "ckpt_size": 34,
            "ckpt_mtime": 2.0,
            "train_state_size": None,
            "train_state_mtime": None,
            "log_tail": [
                "epoch 100/152  loss=0.0010  lr=1.00e-05  1.0s",
            ],
        },
        {
            "pid": 123,
            "alive": True,
            "pid_mismatch": False,
            "args": "python gem_pipeline/train_scaled.py",
            "log_size": 14,
            "log_mtime": 2.0,
            "ckpt_size": 34,
            "ckpt_mtime": 2.0,
            "train_state_size": None,
            "train_state_mtime": None,
            "log_tail": ["debug line without progress markers"],
        },
    ])
    sleeps = {"count": 0}

    class StopPolling(Exception):
        pass

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--no-auto-latest-scale7000",
        "--status-out", str(tmp_path / "status.json"),
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--poll-seconds", "0",
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda _args: next(snapshots))
    monkeypatch.setattr(module, "_write_status",
                        lambda _path, status: statuses.append(json.loads(
                            json.dumps(status))))

    def fake_sleep(_seconds):
        sleeps["count"] += 1
        if sleeps["count"] >= 2:
            raise StopPolling

    monkeypatch.setattr(module.time, "sleep", fake_sleep)

    try:
        module.main()
    except StopPolling:
        pass
    else:
        raise AssertionError("test should stop after the second live status")

    assert [status["train_progress"]["latest_epoch"] for status in statuses] == [
        188,
        188,
    ]


def test_live_progress_keeps_high_water_when_tail_regresses():
    module = load_module()

    progress = module._merge_progress_high_water(
        {
            "latest_event": "epoch",
            "latest_epoch": 188,
            "total_epochs": 240,
        },
        {
            "latest_event": "batch",
            "latest_epoch": 95,
            "total_epochs": 240,
            "batch_progress": {"batch": 500},
        },
    )

    assert progress["latest_epoch"] == 188
    assert progress["stale_from_regressed_tail"] is True


def test_linux_audit_allows_explicit_unsafe_host_verifier(monkeypatch):
    module = load_module()
    calls = []

    def fake_run(cmd, check=False):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    args = module.build_parser().parse_args(["--unsafe-host-verifier"])

    module._run_linux_audit(args)

    assert calls
    assert "--unsafe-host-verifier" in calls[0]


def test_linux_audit_forwards_explicit_legacy_architecture(monkeypatch):
    module = load_module()
    calls = []

    def fake_run(cmd, check=False):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    args = module.build_parser().parse_args([
        "--d-model", "256",
        "--num-heads", "8",
        "--n-layers", "2",
        "--seq-len", "3072",
        "--no-use-moe",
    ])

    module._run_linux_audit(args)

    command = calls[0]
    for flag, value in (
        ("--d-model", "256"),
        ("--num-heads", "8"),
        ("--n-layers", "2"),
        ("--seq-len", "3072"),
    ):
        assert command[command.index(flag) + 1] == value
    assert "--no-use-moe" in command


def test_stale_remote_pid_waits_for_replacement_pid(monkeypatch, tmp_path):
    module = load_module()
    pulled = []
    statuses = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--no-auto-latest-scale7000",
        "--status-out", str(tmp_path / "status.json"),
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--poll-seconds", "0",
    ])
    snapshots = iter([
        {
            "pid": 123,
            "alive": False,
            "pid_mismatch": True,
            "expected_process_token": "gem_pipeline/train_scaled.py",
            "args": "python unrelated.py",
            "log_size": None,
            "log_mtime": None,
            "ckpt_size": None,
            "ckpt_mtime": None,
            "train_state_size": None,
            "train_state_mtime": None,
            "log_tail": [],
        },
        {
            "pid": 456,
            "alive": False,
            "pid_mismatch": False,
            "expected_process_token": "gem_pipeline/train_scaled.py",
            "args": "",
            "log_size": 12,
            "log_mtime": 1.0,
            "ckpt_size": 34,
            "ckpt_mtime": 2.0,
            "train_state_size": 56,
            "train_state_mtime": 3.0,
            "log_tail": [
                "epoch 152/152  loss=0.0010  lr=1.00e-05  1.0s",
            ],
        },
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: next(snapshots))

    def fake_pull(_host, _root, remote, local, *args, **kwargs):
        pulled.append(remote)
        if remote.endswith(".log"):
            Path(local).write_text(
                "epoch 152/152  loss=0.0010  lr=1.00e-05  1.0s\n"
                f"Saved {module.DEFAULT_REMOTE_CKPT}\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(module, "_pull_file", fake_pull)
    monkeypatch.setattr(
        module,
        "_pull_bound_checkpoint_pair",
        lambda args, **_kwargs: pulled.extend([
            args.remote_checkpoint,
            module._training_state_path(args.remote_checkpoint),
        ]),
    )
    monkeypatch.setattr(
        module, "_finite_check",
        lambda path: {"tensors": 1, "params": 2, "nonfinite": 0})
    monkeypatch.setattr(module, "_run_linux_audit", lambda args: None)
    monkeypatch.setattr(module, "_write_status",
                        lambda _path, status: statuses.append(json.loads(
                            json.dumps(status))))
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    assert module.main() == 0

    assert statuses[0]["status"] == "waiting_for_spark_pid"
    assert statuses[-1]["status"] == "spark_training_exited"
    assert pulled == [
        module.DEFAULT_REMOTE_LOG,
        module.DEFAULT_REMOTE_CKPT,
        module._training_state_path(module.DEFAULT_REMOTE_CKPT),
    ]


def test_transient_remote_snapshot_error_is_recorded_and_retried(monkeypatch, tmp_path):
    module = load_module()
    statuses = []
    attempts = {"count": 0}

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--once",
        "--no-auto-latest-scale7000",
        "--status-out", str(tmp_path / "status.json"),
    ])

    def fake_snapshot(args):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise subprocess.TimeoutExpired(["ssh", "spark@spark"], timeout=30)
        return {
            "pid": 123,
            "alive": True,
            "pid_mismatch": False,
            "args": "python gem_pipeline/train_scaled.py",
            "log_size": None,
            "log_mtime": None,
            "ckpt_size": 34,
            "ckpt_mtime": 2.0,
            "log_tail": [],
        }

    def capture_status(path, status):
        statuses.append(json.loads(json.dumps(status)))

    monkeypatch.setattr(module, "_remote_snapshot", fake_snapshot)
    monkeypatch.setattr(module, "_write_status", capture_status)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    assert module.main() == 0

    assert attempts["count"] == 2
    assert statuses[0]["status"] == "remote_snapshot_error"
    assert "TimeoutExpired" in statuses[0]["last_error"]
    assert statuses[-1]["status"] == "waiting_for_spark_training"


def test_zero_max_remote_errors_retries_without_limit(monkeypatch, tmp_path):
    module = load_module()
    attempts = {"count": 0}

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--once",
        "--no-auto-latest-scale7000",
        "--status-out", str(tmp_path / "status.json"),
        "--max-remote-errors", "0",
    ])

    def fake_snapshot(args):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("temporary ssh failure")
        return {
            "pid": 123,
            "alive": True,
            "pid_mismatch": False,
            "args": "python gem_pipeline/train_scaled.py",
            "log_size": None,
            "log_mtime": None,
            "ckpt_size": 34,
            "ckpt_mtime": 2.0,
            "log_tail": [],
        }

    monkeypatch.setattr(module, "_remote_snapshot", fake_snapshot)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    assert module.main() == 0
    assert attempts["count"] == 3


def test_default_expected_process_token_is_run_specific():
    module = load_module()
    args = module.build_parser().parse_args([])

    assert "gem_pipeline/train_scaled.py" != args.expected_process_token
    assert "curated_scale7000_formulafix_seq3072_d256.pt" in args.expected_process_token


def test_remote_snapshot_uses_batch_mode_and_connect_timeout(monkeypatch):
    module = load_module()
    calls = []

    def fake_run(cmd, timeout=None):
        calls.append((cmd, timeout))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "pid": None,
                "alive": False,
                "pid_mismatch": False,
                "expected_process_token": "",
                "args": "",
                "log_size": None,
                "log_mtime": None,
                "ckpt_size": None,
                "ckpt_mtime": None,
                "train_state_size": None,
                "train_state_mtime": None,
                "log_tail": [],
            }),
            stderr="",
        )

    monkeypatch.setattr(module, "_run", fake_run)
    args = module.build_parser().parse_args([
        "--host", "spark@spark",
        "--ssh-timeout", "17",
    ])

    module._remote_snapshot(args)

    assert calls[0][1] == 17
    assert calls[0][0][:6] == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "spark@spark",
    ]


def test_remote_snapshot_resolves_prior_epochs_from_resumed_latest_log(
    monkeypatch,
    tmp_path,
):
    module = load_module()
    ablation_dir = tmp_path / "strict_c_pipeline" / "data" / "ablation_work"
    ablation_dir.mkdir(parents=True)
    old_log = ablation_dir / (
        "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.log"
    )
    latest_log = ablation_dir / (
        "curated_scale7000_formulafix_seq3072_d256_spark_from_epoch95.log"
    )
    old_log.write_text("old\n", encoding="utf-8")
    latest_log.write_text(
        "epoch 1/145  loss=0.1  lr=1.0e-04  1.0s\n",
        encoding="utf-8",
    )

    def run_remote_shell_locally(cmd, timeout=None):
        assert cmd[:6] == [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "spark@spark",
        ]
        return subprocess.run(
            cmd[-1],
            shell=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )

    monkeypatch.setattr(module, "_run", run_remote_shell_locally)
    args = module.build_parser().parse_args([
        "--remote-root",
        str(tmp_path),
        "--host",
        "spark@spark",
    ])

    snapshot = module._remote_snapshot(args)

    assert snapshot["resolved"]["remote_log"].endswith("_spark_from_epoch95.log")
    assert snapshot["resolved"]["remote_pid"].endswith("_spark_from_epoch95.pid")
    assert snapshot["resolved"]["prior_epochs"] == 95


def test_log_pull_uses_timeout_and_inplace_basis(monkeypatch, tmp_path):
    module = load_module()
    calls = []

    def fake_run(cmd, timeout=None):
        calls.append((cmd, timeout))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(module, "_run", fake_run)
    monkeypatch.setattr(module.os, "replace", lambda _src, _dst: None)

    module._pull_file(
        "spark@spark",
        "/remote/root",
        "remote/train.log",
        str(tmp_path / "train.log"),
        timeout=17,
        inplace=True,
    )

    assert calls == [(
        [
            "rsync",
            "-az",
            "--partial",
            "--inplace",
            "-e",
            "ssh -o BatchMode=yes -o ConnectTimeout=10",
            "spark@spark:/remote/root/remote/train.log",
            str(tmp_path / "train.log"),
        ],
        17,
    )]


def test_checkpoint_pull_keeps_partial_tmp_for_retry(monkeypatch, tmp_path):
    module = load_module()
    calls = []

    def fake_run(cmd, timeout=None):
        calls.append((cmd, timeout))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(module, "_run", fake_run)
    monkeypatch.setattr(module.os, "replace", lambda _src, _dst: None)

    module._pull_file(
        "spark@spark",
        "/remote/root",
        "remote/model.pt",
        str(tmp_path / "model.pt"),
        timeout=17,
    )

    assert calls == [(
        [
            "rsync",
            "-az",
            "--partial",
            "-e",
            "ssh -o BatchMode=yes -o ConnectTimeout=10",
            "spark@spark:/remote/root/remote/model.pt",
            str(tmp_path / "model.pt.spark-pull.tmp"),
        ],
        17,
    )]


def test_checkpoint_pull_seeds_tmp_from_existing_local_basis(monkeypatch, tmp_path):
    module = load_module()
    local = tmp_path / "model.pt"
    tmp = tmp_path / "model.pt.spark-pull.tmp"
    local.write_bytes(b"prior checkpoint bytes")
    calls = []

    def fake_run(cmd, timeout=None):
        calls.append((cmd, timeout))
        assert tmp.read_bytes() == b"prior checkpoint bytes"
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(module, "_run", fake_run)
    monkeypatch.setattr(module.os, "replace", lambda _src, _dst: None)

    module._pull_file(
        "spark@spark",
        "/remote/root",
        "remote/model.pt",
        str(local),
        timeout=17,
    )

    assert calls


def test_completion_pulls_bound_training_state_before_audit(monkeypatch, tmp_path):
    module = load_module()
    pulled = []
    audited = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--remote-log", "remote/train.log",
        "--remote-checkpoint", "remote/model.pt",
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--status-out", str(tmp_path / "status.json"),
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": 123,
        "alive": False,
        "pid_mismatch": False,
        "args": "",
        "log_size": 12,
        "log_mtime": 1.0,
        "ckpt_size": 34,
        "ckpt_mtime": 2.0,
        "train_state_size": 56,
        "train_state_mtime": 3.0,
        "log_tail": [
            "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s",
        ],
    })
    def fake_pull(_host, _root, remote, local, *args, **kwargs):
        pulled.append((remote, Path(local).name, kwargs))
        if remote == "remote/train.log":
            Path(local).write_text(
                "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n"
                "Saved remote/model.pt\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(module, "_pull_file", fake_pull)
    monkeypatch.setattr(
        module,
        "_pull_bound_checkpoint_pair",
        lambda args, **_kwargs: pulled.extend([
            (
                args.remote_checkpoint,
                Path(args.local_checkpoint).name,
                {"timeout": args.pull_timeout, "inplace": False},
            ),
            (
                module._training_state_path(args.remote_checkpoint),
                Path(module._training_state_path(args.local_checkpoint)).name,
                {"timeout": args.pull_timeout, "inplace": False},
            ),
        ]),
    )
    monkeypatch.setattr(
        module, "_finite_check",
        lambda path: {"tensors": 1, "params": 2, "nonfinite": 0})
    monkeypatch.setattr(
        module, "_run_linux_audit",
        lambda args: audited.append(args.audit_out))

    assert module.main() == 0

    assert (
        "remote/model.pt",
        "model.pt",
        {"timeout": 300.0, "inplace": False},
    ) in pulled
    assert any(remote.endswith(".train_state.pt") for remote, _name, _kw in pulled)
    assert audited
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert "audit_complete_at" in status


def test_deprecated_pull_train_state_flag_keeps_pre_audit_binding(monkeypatch, tmp_path):
    module = load_module()
    events = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--pull-train-state",
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--remote-log", "remote/train.log",
        "--remote-checkpoint", "remote/model.pt",
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--status-out", str(tmp_path / "status.json"),
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": 123,
        "alive": False,
        "pid_mismatch": False,
        "args": "",
        "log_size": 12,
        "log_mtime": 1.0,
        "ckpt_size": 34,
        "ckpt_mtime": 2.0,
        "train_state_size": 56,
        "train_state_mtime": 3.0,
        "log_tail": [
            "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s",
        ],
    })

    def fake_pull(_host, _root, remote, local, *args, **kwargs):
        events.append(("pull", remote))
        if remote == "remote/train.log":
            Path(local).write_text(
                "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n"
                "Saved remote/model.pt\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(module, "_pull_file", fake_pull)
    monkeypatch.setattr(
        module,
        "_pull_bound_checkpoint_pair",
        lambda args, **_kwargs: events.extend([
            ("pull", args.remote_checkpoint),
            ("pull", module._training_state_path(args.remote_checkpoint)),
        ]),
    )
    monkeypatch.setattr(
        module, "_finite_check",
        lambda path: {"tensors": 1, "params": 2, "nonfinite": 0})
    monkeypatch.setattr(module, "_run_linux_audit",
                        lambda args: events.append(("audit", args.audit_out)))

    assert module.main() == 0

    assert events == [
        ("pull", "remote/train.log"),
        ("pull", "remote/model.pt"),
        ("pull", "remote/model.train_state.pt"),
        ("audit", module.DEFAULT_AUDIT),
    ]


def test_explicit_legacy_audit_quarantines_stale_local_sidecar(monkeypatch, tmp_path):
    module = load_module()
    local_checkpoint = tmp_path / "model.pt"
    stale_sidecar = Path(module._training_state_path(str(local_checkpoint)))
    stale_sidecar.write_bytes(b"stale metadata")
    audited = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--remote-log", "remote/train.log",
        "--remote-checkpoint", "remote/model.pt",
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(local_checkpoint),
        "--status-out", str(tmp_path / "status.json"),
        "--d-model", "256",
        "--num-heads", "8",
        "--n-layers", "2",
        "--seq-len", "3072",
        "--no-use-moe",
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda _args: {
        "pid": 123,
        "alive": False,
        "pid_mismatch": False,
        "args": "",
        "log_size": 12,
        "log_mtime": 1.0,
        "ckpt_size": 34,
        "ckpt_mtime": 2.0,
        "train_state_size": None,
        "train_state_mtime": None,
        "log_tail": ["epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s"],
    })

    def fake_pull(_host, _root, remote, local, *args, **kwargs):
        if remote == "remote/train.log":
            Path(local).write_text(
                "epoch 240/240  loss=0.0010  lr=1.00e-05  1.0s\n"
                "Saved remote/model.pt\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(module, "_pull_file", fake_pull)
    monkeypatch.setattr(
        module,
        "_finite_check",
        lambda _path: {"tensors": 1, "params": 2, "nonfinite": 0},
    )

    def fake_audit(_args):
        assert not stale_sidecar.exists()
        audited.append(True)

    monkeypatch.setattr(module, "_run_linux_audit", fake_audit)

    assert module.main() == 0
    assert audited == [True]
    quarantined = list(tmp_path.glob("model.train_state.pt.legacy-stale.*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == b"stale metadata"
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["stale_train_state_quarantined"] == str(quarantined[0])


def test_fatal_completion_log_fails_without_retrying_pull(monkeypatch, tmp_path):
    module = load_module()
    pulled = []
    sleeps = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--remote-log", "remote/train.log",
        "--remote-checkpoint", "remote/model.pt",
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--status-out", str(tmp_path / "status.json"),
        "--max-remote-errors", "3",
        "--poll-seconds", "0",
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": 123,
        "alive": False,
        "pid_mismatch": False,
        "args": "",
        "log_size": 12,
        "log_mtime": 1.0,
        "ckpt_size": 34,
        "ckpt_mtime": 2.0,
        "train_state_size": None,
        "train_state_mtime": None,
        "log_tail": ["Traceback (most recent call last):"],
    })

    def fake_pull(_host, _root, remote, local, *args, **kwargs):
        pulled.append(remote)
        if remote == "remote/train.log":
            Path(local).write_text(
                "Traceback (most recent call last):\n"
                "RuntimeError: out of memory\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(module, "_pull_file", fake_pull)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: sleeps.append(seconds))

    assert module.main() == 2

    assert pulled == ["remote/train.log"]
    assert sleeps == []
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "training_log_failed"
    assert "fatal marker" in status["last_error"]


def test_incomplete_completion_log_does_not_pull_checkpoint(monkeypatch, tmp_path):
    module = load_module()
    pulled = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--remote-log", "remote/train.log",
        "--remote-checkpoint", "remote/model.pt",
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--status-out", str(tmp_path / "status.json"),
        "--max-remote-errors", "1",
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": 123,
        "alive": False,
        "pid_mismatch": False,
        "args": "",
        "log_size": 12,
        "log_mtime": 1.0,
        "ckpt_size": 34,
        "ckpt_mtime": 2.0,
        "train_state_size": 56,
        "train_state_mtime": 3.0,
        "log_tail": [
            "epoch 100/240  loss=0.0010  lr=1.00e-05  1.0s",
        ],
    })

    def fake_pull(_host, _root, remote, local, *args, **kwargs):
        pulled.append(remote)
        if remote == "remote/train.log":
            Path(local).write_text(
                "epoch 100/240  loss=0.0010  lr=1.00e-05  1.0s\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(module, "_pull_file", fake_pull)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    assert module.main() == 3

    assert pulled == ["remote/train.log"]
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "remote_pull_error"
    assert "missing complete training" in status["last_error"]


def test_completion_errors_count_across_successful_snapshots(monkeypatch, tmp_path):
    module = load_module()
    pulled = []
    sleeps = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--remote-log", "remote/train.log",
        "--remote-checkpoint", "remote/model.pt",
        "--local-log", str(tmp_path / "train.log"),
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--status-out", str(tmp_path / "status.json"),
        "--max-remote-errors", "2",
        "--poll-seconds", "0",
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": 123,
        "alive": False,
        "pid_mismatch": False,
        "args": "",
        "log_size": 12,
        "log_mtime": 1.0,
        "ckpt_size": 34,
        "ckpt_mtime": 2.0,
        "train_state_size": 56,
        "train_state_mtime": 3.0,
        "log_tail": [
            "epoch 100/240  loss=0.0010  lr=1.00e-05  1.0s",
        ],
    })

    def fake_pull(_host, _root, remote, local, *args, **kwargs):
        pulled.append(remote)
        if remote == "remote/train.log":
            Path(local).write_text(
                "epoch 100/240  loss=0.0010  lr=1.00e-05  1.0s\n",
                encoding="utf-8",
            )

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) > 2:
            raise AssertionError("completion errors did not abort")

    monkeypatch.setattr(module, "_pull_file", fake_pull)
    monkeypatch.setattr(module.time, "sleep", fake_sleep)

    assert module.main() == 3
    assert pulled == ["remote/train.log", "remote/train.log"]


def test_remote_snapshot_uses_tail_command_instead_of_iterating_full_log():
    module = load_module()
    source = inspect.getsource(module._remote_snapshot)

    assert '["tail", "-n"' in source
    assert "deque(handle" not in source


def test_remote_snapshot_uses_wide_ps_for_macos_long_args():
    module = load_module()
    source = inspect.getsource(module._remote_snapshot)

    assert '["ps", "-ww", "-p", str(pid), "-o", "args="]' in source


def test_missing_pid_waits_instead_of_pulling_completion_artifacts(monkeypatch, tmp_path):
    module = load_module()
    pulled = []
    sleeps = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--once",
        "--no-auto-latest-scale7000",
        "--status-out", str(tmp_path / "status.json"),
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": None,
        "alive": False,
        "pid_mismatch": False,
        "args": "",
        "log_size": None,
        "log_mtime": None,
        "ckpt_size": None,
        "ckpt_mtime": None,
        "train_state_size": None,
        "train_state_mtime": None,
        "log_tail": [],
    })
    monkeypatch.setattr(module, "_pull_file",
                        lambda host, root, remote, local, *a, **k: pulled.append(remote))
    monkeypatch.setattr(module.time, "sleep", lambda seconds: sleeps.append(seconds))

    assert module.main() == 0

    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "waiting_for_spark_pid"
    assert pulled == []
    assert sleeps == []


def test_missing_pid_with_stale_progress_still_waits_for_new_pid(monkeypatch, tmp_path):
    module = load_module()
    pulled = []

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--once",
        "--no-auto-latest-scale7000",
        "--status-out", str(tmp_path / "status.json"),
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "pid": None,
        "alive": False,
        "pid_mismatch": False,
        "args": "",
        "log_size": 123,
        "log_mtime": 1.0,
        "ckpt_size": None,
        "ckpt_mtime": None,
        "train_state_size": None,
        "train_state_mtime": None,
        "log_tail": [
            "batch epoch=99/152 batch=10/1750 loss_avg=0.0020 "
            "loss_last=0.0010 lr=1.00e-05 elapsed=10.0s",
        ],
    })
    monkeypatch.setattr(module, "_pull_file",
                        lambda host, root, remote, local, *a, **k: pulled.append(remote))

    assert module.main() == 0

    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "waiting_for_spark_pid"
    assert status["train_progress"]["latest_epoch"] == 187
    assert pulled == []


def test_auto_latest_is_refreshed_after_each_waiting_poll(monkeypatch, tmp_path):
    module = load_module()
    resolved_paths = iter([
        {
            "remote_log": "strict_c_pipeline/data/ablation_work/"
                          "first_seq3072_d256_spark_mps_9gb.log",
            "remote_pid": "strict_c_pipeline/data/ablation_work/"
                          "first_seq3072_d256_spark_mps_9gb.pid",
            "prior_epochs": 88,
        },
        {
            "remote_log": "strict_c_pipeline/data/ablation_work/"
                          "second_seq3072_d256_spark_mps_9gb.log",
            "remote_pid": "strict_c_pipeline/data/ablation_work/"
                          "second_seq3072_d256_spark_mps_9gb.pid",
            "prior_epochs": 88,
        },
    ])
    snapshot_calls = []
    pulled = []

    monkeypatch.setattr(module, "DEFAULT_LOCAL_LOG", str(tmp_path / "train.log"))
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--local-checkpoint", str(tmp_path / "model.pt"),
        "--status-out", str(tmp_path / "status.json"),
        "--poll-seconds", "0",
    ])

    def fake_snapshot(args):
        snapshot_calls.append(args.remote_log)
        resolved = next(resolved_paths)
        if len(snapshot_calls) == 1:
            return {
                "pid": 111,
                "alive": True,
                "pid_mismatch": False,
                "args": "python gem_pipeline/train_scaled.py",
                "log_size": 12,
                "log_mtime": 1.0,
                "ckpt_size": 34,
                "ckpt_mtime": 2.0,
                "train_state_size": None,
                "train_state_mtime": None,
                "log_tail": [],
                "resolved": resolved,
            }
        return {
            "pid": 222,
            "alive": False,
            "pid_mismatch": False,
            "args": "",
            "log_size": 12,
            "log_mtime": 2.0,
            "ckpt_size": 34,
            "ckpt_mtime": 3.0,
            "train_state_size": 56,
            "train_state_mtime": 3.0,
            "log_tail": [
                "epoch 152/152  loss=0.0010  lr=1.00e-05  1.0s",
            ],
            "resolved": resolved,
        }

    def fake_pull(_host, _root, remote, local, *args, **kwargs):
        pulled.append(remote)
        if remote.endswith(".log"):
            Path(local).write_text(
                "epoch 152/152  loss=0.0010  lr=1.00e-05  1.0s\n"
                "Saved strict_c_pipeline/data/ablation_work/"
                "curated_scale7000_formulafix_seq3072_d256.pt\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(module, "_remote_snapshot", fake_snapshot)
    monkeypatch.setattr(module, "_pull_file", fake_pull)
    monkeypatch.setattr(
        module,
        "_pull_bound_checkpoint_pair",
        lambda args, **_kwargs: pulled.extend([
            args.remote_checkpoint,
            module._training_state_path(args.remote_checkpoint),
        ]),
    )
    monkeypatch.setattr(module, "_finite_check",
                        lambda _path: {"tensors": 1, "params": 2, "nonfinite": 0})
    monkeypatch.setattr(module, "_run_linux_audit", lambda _args: None)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    assert module.main() == 0

    assert len(snapshot_calls) == 2
    assert any(remote.endswith("second_seq3072_d256_spark_mps_9gb.log")
               for remote in pulled)

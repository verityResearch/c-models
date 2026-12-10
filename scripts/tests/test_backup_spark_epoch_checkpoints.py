import importlib.util
import json
import os
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "audits" / "backup_spark_epoch_checkpoints.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "backup_spark_epoch_checkpoints_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_completed_epoch_events_use_effective_total():
    module = load_module()

    events = module._completed_epoch_events(
        "\n".join([
            "batch epoch=24/152 batch=1750/1750 loss_avg=0.0109",
            "epoch 24/152  loss=0.0109  lr=2.91e-03  1562.9s",
            "mps_memory epoch=24/152 mps_current=276.7MiB",
        ]),
        prior_epochs=88,
        expected_total=240,
    )

    assert events == [{
        "run_epoch": 24,
        "run_total": 152,
        "effective_epoch": 112,
        "expected_total": 240,
        "loss": 0.0109,
        "lr": 0.00291,
        "seconds": 1562.9,
    }]


def test_completed_epoch_events_keep_latest_duplicate_run_epoch():
    module = load_module()

    events = module._completed_epoch_events(
        "\n".join([
            "epoch 24/152  loss=0.0109  lr=2.91e-03  1562.9s",
            "epoch 24/152  loss=0.0098  lr=2.80e-03  1401.2s",
            "epoch 25/152  loss=0.0097  lr=2.78e-03  1399.0s",
        ]),
        prior_epochs=88,
        expected_total=240,
    )

    assert events[0]["run_epoch"] == 24
    assert events[0]["loss"] == 0.0098
    assert events[0]["seconds"] == 1401.2
    assert events[1]["run_epoch"] == 25


def test_backup_paths_are_epoch_scoped(tmp_path):
    module = load_module()

    paths = module._backup_paths(
        tmp_path,
        effective_epoch=112,
        expected_total=240,
        remote_checkpoint="strict_c_pipeline/data/ablation_work/model.pt",
    )

    assert paths.checkpoint.name == "epoch_112_of_240__model.pt"
    assert paths.train_state.name == "epoch_112_of_240__model.train_state.pt"
    assert paths.sha256.name == "epoch_112_of_240.sha256"


def test_copy_remote_file_uses_process_unique_tmp(tmp_path, monkeypatch):
    module = load_module()
    args = module.build_parser().parse_args([
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--local-dir", str(tmp_path),
    ])
    target = tmp_path / "model.pt"
    destinations = []

    def fake_run(cmd, *, timeout=None):
        destination = Path(cmd[-1])
        destinations.append(destination)
        destination.write_text("copied\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(module, "_run", fake_run)

    module._copy_remote_file(args, "data/model.pt", target)

    shared_tmp = target.with_name(target.name + ".spark-backup.tmp")
    assert len(destinations) == 1
    assert destinations[0] != shared_tmp
    assert destinations[0].name.startswith(
        f"{target.name}.{os.getpid()}.spark-backup.")
    assert target.read_text(encoding="utf-8") == "copied\n"


def test_remote_log_uses_noninteractive_ssh(monkeypatch):
    module = load_module()
    args = module.build_parser().parse_args([
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
    ])
    calls = []

    def fake_run(cmd, *, timeout=None):
        calls.append((cmd, timeout))
        return subprocess.CompletedProcess(cmd, 0, "log tail\n", "")

    monkeypatch.setattr(module, "_run", fake_run)

    assert module._remote_train_log(args) == "log tail\n"

    cmd, timeout = calls[0]
    assert cmd[:5] == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
    ]
    assert cmd[5] == "spark@spark"
    assert timeout == args.ssh_timeout


def test_copy_remote_file_uses_noninteractive_rsync_ssh(tmp_path, monkeypatch):
    module = load_module()
    args = module.build_parser().parse_args([
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
        "--local-dir", str(tmp_path),
    ])
    target = tmp_path / "model.pt"
    calls = []

    def fake_run(cmd, *, timeout=None):
        calls.append((cmd, timeout))
        Path(cmd[-1]).write_text("copied\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(module, "_run", fake_run)

    module._copy_remote_file(args, "data/model.pt", target)

    cmd, timeout = calls[0]
    assert cmd[:2] == ["rsync", "-az"]
    assert "-e" in cmd
    ssh_transport = cmd[cmd.index("-e") + 1]
    assert "BatchMode=yes" in ssh_transport
    assert "ConnectTimeout=10" in ssh_transport
    assert timeout == args.copy_timeout


def test_remote_training_state_uses_safe_torch_load(monkeypatch):
    module = load_module()
    args = module.build_parser().parse_args([
        "--host", "spark@spark",
        "--remote-root", "/remote/root",
    ])
    calls = []

    def fake_run(cmd, *, timeout=None):
        calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 0, '{"completed_epochs": 24, "step": 420}\n', "")

    monkeypatch.setattr(module, "_run", fake_run)

    state = module._remote_training_state(args)

    assert state == {"completed_epochs": 24, "step": 420}
    remote_code = calls[0][-1]
    assert "weights_only=True" in remote_code
    assert "weights_only=False" not in remote_code
    assert "except TypeError" not in remote_code


def test_local_training_state_uses_safe_torch_load(monkeypatch, tmp_path):
    module = load_module()
    captured = {}

    import torch

    def fake_load(path, **kwargs):
        captured.update(kwargs)
        return {"completed_epochs": 24}

    monkeypatch.setattr(torch, "load", fake_load)

    assert module._local_training_state(tmp_path / "model.train_state.pt") == {
        "completed_epochs": 24,
    }
    assert captured["map_location"] == "cpu"
    assert captured["weights_only"] is True


def test_default_train_log_points_to_current_9gb_run():
    module = load_module()
    args = module.build_parser().parse_args([])

    assert args.train_log.endswith(
        "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.log")
    assert args.prior_epochs == 88


def test_run_once_auto_latest_updates_default_train_log(monkeypatch, tmp_path):
    module = load_module()
    resolved_logs = []

    monkeypatch.setattr(
        module,
        "_remote_latest_scale7000_log",
        lambda _args: {
            "train_log": "strict_c_pipeline/data/ablation_work/"
                         "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.log",
            "prior_epochs": 88,
        },
    )
    monkeypatch.setattr(
        module,
        "_remote_train_log",
        lambda args: resolved_logs.append(args.train_log) or "",
    )

    args = module.build_parser().parse_args(["--local-dir", str(tmp_path)])

    assert module.run_once(args) == []
    assert resolved_logs == [
        "strict_c_pipeline/data/ablation_work/"
        "curated_scale7000_formulafix_seq3072_d256_spark_mps_9gb.log"
    ]


def test_run_once_status_reports_latest_manifest_epoch(monkeypatch, tmp_path):
    module = load_module()
    args = module.build_parser().parse_args([
        "--local-dir", str(tmp_path),
        "--remote-checkpoint", "strict_c_pipeline/data/ablation_work/model.pt",
        "--train-log", "strict_c_pipeline/data/ablation_work/run_a.log",
        "--prior-epochs", "88",
        "--expected-total", "240",
    ])
    event = {
        "run_epoch": 24,
        "run_total": 152,
        "effective_epoch": 112,
        "expected_total": 240,
        "loss": 0.0109,
        "lr": 0.00291,
        "seconds": 1562.9,
    }
    key = module._manifest_key(args, event)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "backups": {
            key: event,
        },
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        module,
        "_remote_train_log",
        lambda _args: "epoch 24/152  loss=0.0109  lr=2.91e-03  1562.9s\n",
    )
    monkeypatch.setattr(
        module,
        "_remote_training_state",
        lambda _args: (_ for _ in ()).throw(
            AssertionError("manifested epoch should not query train state")),
    )

    assert module.run_once(args) == []

    status = json.loads((tmp_path / "backup_status.json").read_text())
    assert status["copied_effective_epochs"] == []
    assert status["latest_copied_effective_epoch"] == 112
    assert status["latest_known_effective_epoch"] == 112


def test_backup_skips_manifested_epoch(tmp_path):
    module = load_module()
    args = module.build_parser().parse_args([
        "--local-dir", str(tmp_path),
        "--remote-checkpoint", "strict_c_pipeline/data/ablation_work/model.pt",
        "--train-log", "strict_c_pipeline/data/ablation_work/run_a.log",
        "--prior-epochs", "88",
        "--expected-total", "240",
    ])
    event = {
        "run_epoch": 24,
        "run_total": 152,
        "effective_epoch": 112,
        "expected_total": 240,
        "loss": 0.0109,
        "lr": 0.00291,
        "seconds": 1562.9,
    }
    key = module._manifest_key(args, event)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "backups": {
            key: {"effective_epoch": 112}
        }
    }) + "\n", encoding="utf-8")

    loaded = module._load_manifest(manifest)
    assert loaded["backups"][key]["effective_epoch"] == 112
    assert module._epoch_already_backed_up(loaded, args, event)


def test_copy_epoch_waits_for_remote_train_state(tmp_path, monkeypatch):
    module = load_module()
    calls = []

    def fake_remote_state(_args):
        return {"completed_epochs": 23, "step": 40250}

    def fail_copy(*_args, **_kwargs):
        raise AssertionError("copy should not run before train_state advances")

    monkeypatch.setattr(module, "_remote_training_state", fake_remote_state)
    monkeypatch.setattr(module, "_copy_remote_file", fail_copy)

    args = module.build_parser().parse_args([
        "--local-dir", str(tmp_path),
        "--prior-epochs", "88",
        "--expected-total", "240",
    ])
    event = {
        "run_epoch": 24,
        "run_total": 152,
        "effective_epoch": 112,
        "expected_total": 240,
        "loss": 0.0109,
        "lr": 0.00291,
        "seconds": 1562.9,
    }

    assert module._copy_epoch_if_ready(args, event, {"backups": {}}, tmp_path / "manifest.json") is False
    assert calls == []


def test_copy_epoch_rejects_remote_train_state_ahead(tmp_path, monkeypatch):
    module = load_module()

    def fake_remote_state(_args):
        return {"completed_epochs": 25, "step": 43750}

    def fail_copy(*_args, **_kwargs):
        raise AssertionError("copy should not run for a stale epoch event")

    monkeypatch.setattr(module, "_remote_training_state", fake_remote_state)
    monkeypatch.setattr(module, "_copy_remote_file", fail_copy)

    args = module.build_parser().parse_args([
        "--local-dir", str(tmp_path),
        "--prior-epochs", "88",
        "--expected-total", "240",
    ])
    event = {
        "run_epoch": 24,
        "run_total": 152,
        "effective_epoch": 112,
        "expected_total": 240,
        "loss": 0.0109,
        "lr": 0.00291,
        "seconds": 1562.9,
    }

    assert module._copy_epoch_if_ready(args, event, {"backups": {}}, tmp_path / "manifest.json") is False


def test_copy_epoch_records_manifest_and_sha(tmp_path, monkeypatch):
    module = load_module()

    def fake_remote_state(_args):
        return {"completed_epochs": 24, "step": 42000, "total_steps": 266000}

    def fake_copy(_args, remote_path, local_path):
        Path(local_path).write_text(f"copied {remote_path}\n", encoding="utf-8")

    monkeypatch.setattr(module, "_remote_training_state", fake_remote_state)
    monkeypatch.setattr(module, "_copy_remote_file", fake_copy)
    monkeypatch.setattr(
        module,
        "_local_training_state",
        lambda _path: {"completed_epochs": 24},
    )

    args = module.build_parser().parse_args([
        "--local-dir", str(tmp_path),
        "--remote-checkpoint", "strict_c_pipeline/data/ablation_work/model.pt",
        "--prior-epochs", "88",
        "--expected-total", "240",
    ])
    manifest_path = tmp_path / "manifest.json"
    event = {
        "run_epoch": 24,
        "run_total": 152,
        "effective_epoch": 112,
        "expected_total": 240,
        "loss": 0.0109,
        "lr": 0.00291,
        "seconds": 1562.9,
    }

    assert module._copy_epoch_if_ready(args, event, {"backups": {}}, manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = next(iter(manifest["backups"].values()))
    assert record["run_epoch"] == 24
    assert record["effective_epoch"] == 112
    assert record["remote_state"]["completed_epochs"] == 24
    assert record["post_copy_remote_state"]["completed_epochs"] == 24
    assert record["remote_train_log"] == args.train_log
    assert (tmp_path / "epoch_112_of_240__model.pt").exists()
    assert (tmp_path / "epoch_112_of_240__model.train_state.pt").exists()
    assert (tmp_path / "epoch_112_of_240.sha256").exists()


def test_copy_epoch_discards_if_remote_advances_after_copy(tmp_path, monkeypatch):
    module = load_module()
    states = iter([
        {"completed_epochs": 24, "step": 42000},
        {"completed_epochs": 25, "step": 43750},
    ])

    def fake_remote_state(_args):
        return next(states)

    def fake_copy(_args, remote_path, local_path):
        Path(local_path).write_text(f"copied {remote_path}\n", encoding="utf-8")

    monkeypatch.setattr(module, "_remote_training_state", fake_remote_state)
    monkeypatch.setattr(module, "_copy_remote_file", fake_copy)
    monkeypatch.setattr(
        module,
        "_local_training_state",
        lambda _path: {"completed_epochs": 24},
    )

    args = module.build_parser().parse_args([
        "--local-dir", str(tmp_path),
        "--remote-checkpoint", "strict_c_pipeline/data/ablation_work/model.pt",
        "--prior-epochs", "88",
        "--expected-total", "240",
    ])
    manifest_path = tmp_path / "manifest.json"
    event = {
        "run_epoch": 24,
        "run_total": 152,
        "effective_epoch": 112,
        "expected_total": 240,
        "loss": 0.0109,
        "lr": 0.00291,
        "seconds": 1562.9,
    }

    assert module._copy_epoch_if_ready(args, event, {"backups": {}}, manifest_path) is False
    assert not (tmp_path / "epoch_112_of_240__model.pt").exists()
    assert not (tmp_path / "epoch_112_of_240__model.train_state.pt").exists()
    assert not manifest_path.exists()

import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "audits" / "watch_spark_scale7000.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "watch_spark_scale7000_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_write_mirror_removes_stale_file_when_remote_missing(tmp_path):
    module = load_module()
    stale = tmp_path / "spark_status.json"
    stale.write_text('{"old": true}\n', encoding="utf-8")

    module._write_mirror(tmp_path, {
        "files": {
            "train_log": None,
            "status": None,
            "ci_log": None,
            "ci_summary": None,
        },
        "processes": {},
    })

    assert not stale.exists()


def test_write_mirror_appends_overlapping_log_tails(tmp_path):
    module = load_module()
    train_log = tmp_path / "spark_train.log"
    train_log.write_text("a\nb\nc\n", encoding="utf-8")

    module._write_mirror(tmp_path, {
        "files": {
            "train_log": "b\nc\nd\n",
            "status": "{}",
            "ci_log": None,
            "ci_summary": None,
        },
        "processes": {},
    })

    assert train_log.read_text(encoding="utf-8") == "a\nb\nc\nd\n"


def test_write_mirror_appends_offset_log_chunks_without_overlap_scan(
    tmp_path,
    monkeypatch,
):
    module = load_module()
    train_log = tmp_path / "spark_train.log"
    train_log.write_text("a\nb\n", encoding="utf-8")

    def fail_if_called(_existing, _tail):
        raise AssertionError("offset chunks should append without overlap scan")

    monkeypatch.setattr(module, "_merge_tail_text", fail_if_called)

    module._write_mirror(tmp_path, {
        "files": {
            "train_log": "c\n",
            "status": "{}",
            "ci_log": None,
            "ci_summary": None,
        },
        "file_ranges": {
            "train_log": {
                "path": "strict_c_pipeline/data/ablation_work/train.log",
                "start": len("a\nb\n".encode("utf-8")),
                "end": len("a\nb\nc\n".encode("utf-8")),
            },
        },
        "processes": {},
    })

    assert train_log.read_text(encoding="utf-8") == "a\nb\nc\n"


def test_write_mirror_appends_midrun_offset_chunks_without_local_size_match(
    tmp_path,
    monkeypatch,
):
    module = load_module()
    train_log = tmp_path / "spark_train.log"
    train_log.write_text("tail-start\n", encoding="utf-8")

    def fail_if_called(_existing, _tail):
        raise AssertionError("tracked remote offsets should append directly")

    monkeypatch.setattr(module, "_merge_tail_text", fail_if_called)

    module._write_mirror(tmp_path, {
        "files": {
            "train_log": "next-remote-chunk\n",
            "status": "{}",
            "ci_log": None,
            "ci_summary": None,
        },
        "file_ranges": {
            "train_log": {
                "path": "strict_c_pipeline/data/ablation_work/train.log",
                "start": 1048576,
                "end": 1048594,
            },
        },
        "processes": {},
    }, {
        "file_offsets": {
            "train_log": {
                "path": "strict_c_pipeline/data/ablation_work/train.log",
                "offset": 1048576,
            },
        },
    })

    assert train_log.read_text(encoding="utf-8") == (
        "tail-start\nnext-remote-chunk\n"
    )


def test_write_mirror_offset_append_does_not_read_existing_log(
    tmp_path,
    monkeypatch,
):
    module = load_module()
    train_log = tmp_path / "spark_train.log"
    train_log.write_text("a\nb\n", encoding="utf-8")
    original_read_text = module.Path.read_text

    def fail_on_log_read(self, *args, **kwargs):
        if self == train_log:
            raise AssertionError("offset append must not read whole local log")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(module.Path, "read_text", fail_on_log_read)

    module._write_mirror(tmp_path, {
        "files": {
            "train_log": "c\n",
            "status": "{}",
            "ci_log": None,
            "ci_summary": None,
        },
        "file_ranges": {
            "train_log": {
                "path": "strict_c_pipeline/data/ablation_work/train.log",
                "start": len("a\nb\n".encode("utf-8")),
                "end": len("a\nb\nc\n".encode("utf-8")),
            },
        },
        "processes": {},
    })

    assert train_log.read_bytes() == b"a\nb\nc\n"


def test_main_tracks_log_byte_offsets_between_polls(tmp_path, monkeypatch):
    module = load_module()
    offsets_seen = []
    calls = {"n": 0}

    def fake_snapshot(args):
        calls["n"] += 1
        offsets_seen.append(getattr(args, "file_offsets", {}))
        if calls["n"] == 1:
            return {
                "files": {
                    "train_log": "batch 1\n",
                    "status": json.dumps({"status": "running"}),
                    "ci_log": None,
                    "ci_summary": None,
                },
                "file_ranges": {
                    "train_log": {
                        "path": "strict_c_pipeline/data/ablation_work/train.log",
                        "start": 900,
                        "end": 1000,
                    },
                },
                "processes": {
                    "train_pid": {"alive": True},
                    "watcher_pid": {"alive": True},
                },
                "resolved": {"prior_epochs": 88, "expected_total": 240},
            }
        return {
            "files": {
                "train_log": "batch 2\n",
                "status": json.dumps({"status": "complete"}),
                "ci_log": None,
                "ci_summary": None,
            },
            "file_ranges": {
                "train_log": {
                    "path": "strict_c_pipeline/data/ablation_work/train.log",
                    "start": 1000,
                    "end": 1010,
                },
            },
            "processes": {
                "train_pid": {"alive": False},
                "watcher_pid": {"alive": False},
            },
            "resolved": {"prior_epochs": 88, "expected_total": 240},
        }

    monkeypatch.setattr(module, "_remote_snapshot", fake_snapshot)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "watch_spark_scale7000.py",
            "--local-dir",
            str(tmp_path),
            "--poll-seconds",
            "0",
        ],
    )

    assert module.main() == 0

    assert offsets_seen[0] == {}
    assert offsets_seen[1] == {
        "train_log": {
            "path": "strict_c_pipeline/data/ablation_work/train.log",
            "offset": 1000,
        },
    }
    assert (tmp_path / "spark_train.log").read_text(encoding="utf-8") == (
        "batch 1\nbatch 2\n"
    )


def test_remote_snapshot_reads_full_new_auto_latest_log_on_path_switch(
    tmp_path,
    monkeypatch,
):
    module = load_module()
    remote_root = tmp_path / "remote"
    log_dir = remote_root / "strict_c_pipeline/data/ablation_work"
    log_dir.mkdir(parents=True)
    old_log = (
        log_dir
        / "curated_scale7000_formulafix_seq3072_d256_spark_old.log"
    )
    new_log = (
        log_dir
        / "curated_scale7000_formulafix_seq3072_d256_spark_new.log"
    )
    old_log.write_text("old\n", encoding="utf-8")
    new_log.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
    os.utime(old_log, (1, 1))
    os.utime(new_log, (2, 2))
    real_run = subprocess.run

    def run_remote_locally(cmd, **kwargs):
        return real_run(
            ["bash", "-lc", cmd[-1]],
            text=kwargs.get("text", False),
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
            check=False,
            timeout=kwargs.get("timeout"),
        )

    monkeypatch.setattr(module.subprocess, "run", run_remote_locally)
    args = module.build_parser().parse_args([
        "--remote-root", str(remote_root),
        "--tail-lines", "2",
    ])
    args.file_offsets = {
        "train_log": {
            "path": str(old_log.relative_to(remote_root)),
            "offset": 4,
        },
    }

    snapshot = module._remote_snapshot(args)

    assert snapshot["files"]["train_log"] == "line1\nline2\nline3\nline4\n"
    assert snapshot["file_ranges"]["train_log"]["start"] == 0


def test_main_returns_nonzero_for_terminal_failed_status(tmp_path, monkeypatch):
    module = load_module()

    def fake_snapshot(_args):
        return {
            "files": {
                "train_log": "",
                "status": json.dumps({"status": "failed", "error": "boom"}),
                "ci_log": None,
                "ci_summary": None,
            },
            "processes": {
                "train_pid": {"alive": False},
                "watcher_pid": {"alive": False},
                "ci_pid": {"alive": False},
            },
        }

    monkeypatch.setattr(module, "_remote_snapshot", fake_snapshot)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "watch_spark_scale7000.py",
            "--local-dir",
            str(tmp_path),
            "--poll-seconds",
            "0",
        ],
    )

    assert module.main() == 1


def test_terminal_status_fails_when_processes_dead_without_terminal_json():
    module = load_module()

    status = module._terminal_status({
        "processes": {
            "train_pid": {"pid": 111, "alive": False},
            "watcher_pid": {"pid": 222, "alive": False},
            "ci_pid": {"pid": 333, "alive": False},
        },
    }, {
        "status": json.dumps({"status": "training"}),
    }, process_seen=True)

    assert status == "failed"


def test_terminal_status_allows_bounded_stale_pid_replacement_grace():
    module = load_module()
    snapshot = {
        "processes": {
            "train_pid": {"pid": 111, "alive": False, "pid_mismatch": True},
            "watcher_pid": {"pid": 222, "alive": False},
            "ci_pid": {"pid": None, "alive": False},
        },
    }
    files = {"status": json.dumps({"status": "training"})}

    assert module._terminal_status(
        snapshot,
        files,
        process_seen=False,
        dead_polls=1,
        dead_process_grace_polls=2,
    ) is None
    assert module._terminal_status(
        snapshot,
        files,
        process_seen=False,
        dead_polls=3,
        dead_process_grace_polls=2,
    ) == "failed"


def test_main_observes_replacement_after_stale_pid_poll(tmp_path, monkeypatch):
    module = load_module()
    snapshots = iter([
        {
            "files": {
                "train_log": "",
                "status": json.dumps({"status": "training"}),
                "ci_log": None,
                "ci_summary": None,
                "train_pid": "111\n",
                "watcher_pid": None,
                "ci_pid": None,
            },
            "processes": {
                "train_pid": {"pid": 111, "alive": False, "pid_mismatch": True},
                "watcher_pid": {"pid": None, "alive": False},
                "ci_pid": {"pid": None, "alive": False},
            },
            "resolved": {"prior_epochs": 88, "expected_total": 240},
        },
        {
            "files": {
                "train_log": "",
                "status": json.dumps({"status": "training"}),
                "ci_log": None,
                "ci_summary": None,
                "train_pid": "444\n",
                "watcher_pid": None,
                "ci_pid": None,
            },
            "processes": {
                "train_pid": {"pid": 444, "alive": True, "pid_mismatch": False},
                "watcher_pid": {"pid": None, "alive": False},
                "ci_pid": {"pid": None, "alive": False},
            },
            "resolved": {"prior_epochs": 88, "expected_total": 240},
        },
        {
            "files": {
                "train_log": "",
                "status": json.dumps({"status": "complete"}),
                "ci_log": None,
                "ci_summary": None,
                "train_pid": "444\n",
                "watcher_pid": None,
                "ci_pid": None,
            },
            "processes": {
                "train_pid": {"pid": 444, "alive": False, "pid_mismatch": False},
                "watcher_pid": {"pid": None, "alive": False},
                "ci_pid": {"pid": None, "alive": False},
            },
            "resolved": {"prior_epochs": 88, "expected_total": 240},
        },
    ])

    monkeypatch.setattr(module, "_remote_snapshot", lambda _args: next(snapshots))
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "watch_spark_scale7000.py",
            "--local-dir", str(tmp_path),
            "--poll-seconds", "0",
        ],
    )

    assert module.main() == 0


def test_no_pid_wait_does_not_consume_later_replacement_grace(tmp_path, monkeypatch):
    module = load_module()

    def snapshot(pid, alive=False, *, status="training"):
        return {
            "files": {
                "train_log": "",
                "status": json.dumps({"status": status}),
                "ci_log": None,
                "ci_summary": None,
                "train_pid": f"{pid}\n" if pid is not None else None,
                "watcher_pid": None,
                "ci_pid": None,
            },
            "processes": {
                "train_pid": {"pid": pid, "alive": alive, "pid_mismatch": False},
                "watcher_pid": {"pid": None, "alive": False},
                "ci_pid": {"pid": None, "alive": False},
            },
            "resolved": {"prior_epochs": 88, "expected_total": 240},
        }

    snapshots = iter([
        snapshot(None),
        snapshot(None),
        snapshot(None),
        snapshot(111),
        snapshot(444, alive=True),
        snapshot(444, status="complete"),
    ])
    monkeypatch.setattr(module, "_remote_snapshot", lambda _args: next(snapshots))
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "watch_spark_scale7000.py",
            "--local-dir", str(tmp_path),
            "--poll-seconds", "0",
        ],
    )

    assert module.main() == 0


def test_terminal_status_waits_before_any_pid_is_seen():
    module = load_module()

    status = module._terminal_status({
        "processes": {
            "train_pid": {"pid": None, "alive": False},
            "watcher_pid": {"pid": None, "alive": False},
            "ci_pid": {"pid": None, "alive": False},
        },
    }, {
        "status": None,
    }, process_seen=False)

    assert status is None


def test_remote_snapshot_uses_wide_ps_for_macos_long_args():
    module = load_module()

    source = inspect.getsource(module._remote_snapshot)

    assert '["ps", "-ww", "-p", str(pid), "-o", "args="]' in source


def test_write_mirror_overwrites_json_status(tmp_path):
    module = load_module()
    status_path = tmp_path / "spark_status.json"
    status_path.write_text('{"old": true}\n', encoding="utf-8")

    module._write_mirror(tmp_path, {
        "files": {
            "train_log": None,
            "status": '{"new": true}\n',
            "ci_log": None,
            "ci_summary": None,
        },
        "processes": {},
    })

    assert status_path.read_text(encoding="utf-8") == '{"new": true}\n'


def test_main_retries_timeout_and_records_forwarder_error(tmp_path, monkeypatch):
    module = load_module()
    calls = {"n": 0}

    def fake_snapshot(_args):
        calls["n"] += 1
        if calls["n"] == 1:
            raise subprocess.TimeoutExpired(["ssh"], timeout=1)
        return {
            "files": {
                "train_log": "",
                "status": json.dumps({"status": "complete"}),
                "ci_log": "",
                "ci_summary": "",
            },
            "processes": {
                "train_pid": {"alive": False},
                "watcher_pid": {"alive": False},
                "ci_pid": {"alive": False},
            },
        }

    monkeypatch.setattr(module, "_remote_snapshot", fake_snapshot)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "watch_spark_scale7000.py",
            "--local-dir",
            str(tmp_path),
            "--poll-seconds",
            "0",
            "--max-remote-errors",
            "2",
        ],
    )

    assert module.main() == 0
    status = json.loads(
        (tmp_path / "spark_forwarder_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "ok"
    assert calls["n"] == 2


def test_main_once_attempts_remote_snapshot_exactly_once(tmp_path, monkeypatch):
    module = load_module()
    calls = {"n": 0}

    def fake_snapshot(_args):
        calls["n"] += 1
        raise subprocess.TimeoutExpired(["ssh"], timeout=1)

    def fail_if_slept(_seconds):
        raise AssertionError("--once must not sleep or retry after snapshot failure")

    monkeypatch.setattr(module, "_remote_snapshot", fake_snapshot)
    monkeypatch.setattr(module.time, "sleep", fail_if_slept)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "watch_spark_scale7000.py",
            "--local-dir",
            str(tmp_path),
            "--once",
        ],
    )

    assert module.main() == 1
    assert calls["n"] == 1
    status = json.loads(
        (tmp_path / "spark_forwarder_status.json").read_text(encoding="utf-8")
    )
    assert status["status"] == "remote_snapshot_error"
    assert status["consecutive_remote_errors"] == 1


def test_pid_token_mismatch_marks_process_not_alive():
    module = load_module()

    assert module._process_record(
        123, "python gem_pipeline/train_scaled.py --out target.pt",
        "target.pt") == {
            "pid": 123,
            "alive": True,
            "args": "python gem_pipeline/train_scaled.py --out target.pt",
            "expected_token": "target.pt",
            "pid_mismatch": False,
        }


def test_auto_latest_scale7000_updates_default_paths(monkeypatch):
    module = load_module()
    args = module.build_parser().parse_args([])

    monkeypatch.setattr(
        module,
        "_remote_latest_scale7000_paths",
        lambda _args: {
            "train_log": "strict_c_pipeline/data/ablation_work/run_epoch88.log",
            "train_pid": "strict_c_pipeline/data/ablation_work/run_epoch88.pid",
            "status": "strict_c_pipeline/data/ablation_work/run_epoch88_status.json",
            "watcher_pid": "strict_c_pipeline/data/ablation_work/run_epoch88_watcher.pid",
            "prior_epochs": 88,
        },
    )

    resolved = module._with_latest_scale7000_paths(args)

    assert resolved.train_log.endswith("run_epoch88.log")
    assert resolved.train_pid.endswith("run_epoch88.pid")
    assert resolved.status.endswith("run_epoch88_status.json")
    assert resolved.watcher_pid.endswith("run_epoch88_watcher.pid")
    assert resolved.prior_epochs == 88


def test_auto_latest_scale7000_updates_default_prior_epochs(monkeypatch):
    module = load_module()
    args = module.build_parser().parse_args([])

    monkeypatch.setattr(
        module,
        "_remote_latest_scale7000_paths",
        lambda _args: {
            "train_log": (
                "strict_c_pipeline/data/ablation_work/"
                "curated_scale7000_formulafix_seq3072_d256_spark_from_epoch95.log"
            ),
            "train_pid": "strict_c_pipeline/data/ablation_work/run.pid",
            "status": "strict_c_pipeline/data/ablation_work/run_status.json",
            "watcher_pid": "strict_c_pipeline/data/ablation_work/run_watcher.pid",
            "prior_epochs": 95,
        },
    )

    resolved = module._with_latest_scale7000_paths(args)

    assert resolved.prior_epochs == 95


def test_auto_latest_scale7000_searches_current_spark_logs():
    module = load_module()

    source = inspect.getsource(module._remote_latest_scale7000_paths)
    snapshot_source = inspect.getsource(module._remote_snapshot)

    assert "curated_scale7000_formulafix_seq3072_d256_spark*.log" in source
    assert "curated_scale7000_formulafix_seq3072_d256_spark*.log" in snapshot_source
    assert "_spark_from_epoch*.log" not in source
    assert module.build_parser().parse_args([]).prior_epochs == 88


def test_ssh_cmd_uses_batch_mode_and_connect_timeout():
    module = load_module()
    args = module.build_parser().parse_args(["--ssh-timeout", "30"])

    cmd = module._ssh_cmd(args, "true")

    assert cmd[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    assert cmd[-2:] == ["spark@spark", "true"]


def test_auto_latest_scale7000_does_not_override_explicit_paths(monkeypatch):
    module = load_module()
    args = module.build_parser().parse_args([
        "--train-log",
        "strict_c_pipeline/data/ablation_work/manual.log",
    ])

    def fail_if_called(_args):
        raise AssertionError("explicit paths should not auto-resolve")

    monkeypatch.setattr(module, "_remote_latest_scale7000_paths", fail_if_called)

    resolved = module._with_latest_scale7000_paths(args)

    assert resolved.train_log == "strict_c_pipeline/data/ablation_work/manual.log"


def test_default_watch_file_plan_excludes_stale_ci_files():
    module = load_module()
    args = module.build_parser().parse_args([])

    files, process_tokens = module._watch_file_plan(args)

    assert "train_log" in files
    assert "ci_log" not in files
    assert "ci_summary" not in files
    assert "ci_pid" not in files
    assert "ci_pid" not in process_tokens


def test_include_ci_watch_file_plan_restores_ci_files():
    module = load_module()
    args = module.build_parser().parse_args(["--include-ci"])

    files, process_tokens = module._watch_file_plan(args)

    assert "ci_tests_abs_" not in module.DEFAULT_CI_LOG
    assert files["ci_log"] == module.DEFAULT_CI_LOG
    assert files["ci_summary"] == module.DEFAULT_CI_SUMMARY
    assert files["ci_pid"] == module.DEFAULT_CI_PID
    assert process_tokens["ci_pid"] == module.DEFAULT_CI_PROCESS_MATCH


def test_include_ci_auto_latest_resolves_ci_log_in_snapshot():
    module = load_module()
    source = inspect.getsource(module._remote_snapshot)

    assert "ci_tests_abs_*.log" in source
    assert 'files["ci_log"]' in source


def test_write_mirror_clears_stale_forwarder_error(tmp_path):
    module = load_module()
    error_path = tmp_path / "spark_forwarder_status.json"
    error_path.write_text('{"status": "remote_snapshot_error"}\n',
                          encoding="utf-8")

    module._write_mirror(tmp_path, {
        "files": {
            "train_log": "",
            "status": "{}",
            "ci_log": None,
            "ci_summary": None,
        },
        "processes": {},
        "resolved": {"prior_epochs": 88, "expected_total": 240},
    })

    status = json.loads(error_path.read_text(encoding="utf-8"))
    assert status["status"] == "ok"
    assert status["resolved"]["prior_epochs"] == 88


def test_pid_token_mismatch_marks_process_not_alive_for_other_target():
    module = load_module()

    assert module._process_record(
        123, "python gem_pipeline/train_scaled.py --out other.pt",
        "target.pt") == {
            "pid": 123,
            "alive": False,
            "args": "python gem_pipeline/train_scaled.py --out other.pt",
            "expected_token": "target.pt",
            "pid_mismatch": True,
        }

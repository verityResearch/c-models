import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gen_per_topic as gpt  # noqa: E402
import generate_candidates as gc  # noqa: E402


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"start": True}, "start must be an integer"),
        ({"start": 1.0}, "start must be an integer"),
        ({"end": True}, "end must be an integer"),
        ({"end": 1.0}, "end must be an integer"),
        ({"per_file": True}, "per_file must be an integer"),
        ({"per_file": 1.0}, "per_file must be an integer"),
        ({"mib_per_topic": True}, "mib_per_topic must be a number"),
        ({"mib_per_topic": "1"}, "mib_per_topic must be a number"),
    ],
)
def test_direct_generation_bounds_reject_bool_and_wrong_types(kwargs, match):
    values = {
        "start": 0,
        "end": 1,
        "per_file": 1,
        "mib_per_topic": 1.0,
        "family_count": 2,
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=match):
        gpt.validate_generation_bounds(**values)


@pytest.mark.parametrize(
    "argv",
    [
        ["--start", "-1", "--end", "1"],
        ["--start", "0", "--end", "0"],
        ["--start", "1", "--end", "1"],
        ["--start", str(len(gpt.FAMILIES))],
        ["--start", "0", "--end", str(len(gpt.FAMILIES) + 1)],
        ["--start", "0", "--end", "1", "--per-file", "0"],
        ["--start", "0", "--end", "1", "--per-file", "-1"],
        ["--start", "0", "--end", "1", "--files-per-topic", "-1"],
        ["--start", "0", "--end", "1", "--family-rows", "0=0"],
        ["--start", "0", "--end", "1", "--family-rows", "00=1"],
        ["--start", "0", "--end", "1", "--family-rows", "+0=1"],
        ["--start", "0", "--end", "1", "--family-rows", "0 =1"],
        ["--start", "0", "--end", "1", "--family-rows", "12345678901=1"],
        ["--start", "0", "--end", "1", "--family-rows", "0=12345678901"],
        ["--start", "0", "--end", "1", "--mib-per-topic", "0"],
        ["--start", "0", "--end", "1", "--mib-per-topic", "-1"],
        ["--start", "0", "--end", "1", "--mib-per-topic", "nan"],
        ["--start", "0", "--end", "1", "--mib-per-topic", "inf"],
        ["--start", "0", "--end", "1", "--mib-per-topic", "1e-100"],
        [
            "--start", "0", "--end", "1", "--mib-per-topic",
            str(gpt.MAX_MIB_PER_TOPIC + 1),
        ],
    ],
)
def test_cli_rejects_invalid_bounds_before_creating_output(argv, tmp_path):
    output = tmp_path / "must-not-exist"
    with pytest.raises(SystemExit) as raised:
        gpt.main(["--out", str(output), *argv])
    assert raised.value.code == 2
    assert not output.exists()


def _command(output):
    return [sys.executable, "fake-generator.py", "--out", str(output)]


def test_cli_forwards_exact_files_per_topic(monkeypatch, tmp_path):
    commands = []

    def fake_run(command, output_dir, maximum_bytes):
        commands.append((command, output_dir, maximum_bytes))
        return subprocess.CompletedProcess(command, 0), 1

    monkeypatch.setattr(gpt, "run_capped_generator", fake_run)

    assert gpt.main([
        "--out", str(tmp_path / "roots"),
        "--start", "0",
        "--end", "1",
        "--per-file", "3",
        "--files-per-topic", "1",
        "--no-structural-saturation",
    ]) == 0

    assert len(commands) == 1
    command, _, _ = commands[0]
    assert command.count("--max-files") == 1
    assert command[command.index("--max-files") + 1] == "1"
    assert "--allow-structural-saturation" not in command


@pytest.mark.parametrize(
    "specs,match",
    [
        ([(0, 1), (0, 2)], "duplicate"),
        ([(0, 1)], "cover every selected family"),
        ([(0, 1), (1, 1), (2, 1)], "outside selected range"),
        ([(0, True), (1, 1)], "must be"),
        ({0: 1, 1: 1}, "must be a sequence"),
        ([(0, gpt.MAX_EXACT_PLAN_ROWS), (1, 1)], "exceeds"),
    ],
)
def test_family_row_plan_rejects_ambiguous_or_incomplete_specs(specs, match):
    with pytest.raises(ValueError, match=match):
        gpt.resolve_family_row_plan(
            specs,
            start=0,
            end=2,
            family_count=len(gpt.FAMILIES),
        )


def test_cli_forwards_exact_mapped_family_rows(monkeypatch, tmp_path):
    commands = []

    def fake_run(command, output_dir, maximum_bytes):
        commands.append((command, output_dir, maximum_bytes))
        return subprocess.CompletedProcess(command, 0), 1

    monkeypatch.setattr(gpt, "run_capped_generator", fake_run)

    assert gpt.main([
        "--out", str(tmp_path / "roots"),
        "--start", "0",
        "--end", "2",
        "--family-rows", "0=4",
        "--family-rows", "1=7",
    ]) == 0

    assert len(commands) == 2
    for family_index, expected_rows in enumerate((4, 7)):
        command, _, _ = commands[family_index]
        assert command[command.index("--family-index") + 1] == str(family_index)
        assert command[command.index("--per-file") + 1] == str(expected_rows)
        assert command[command.index("--max-files") + 1] == "1"
        assert "--allow-structural-saturation" not in command
        assert command.count("--complexity-window") == 1


def test_cli_rejects_mapped_plan_with_multiple_files_before_generation(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        gpt,
        "run_capped_generator",
        lambda *_args, **_kwargs: pytest.fail("generator must not run"),
    )
    with pytest.raises(SystemExit) as raised:
        gpt.main([
            "--out", str(tmp_path / "roots"),
            "--start", "0",
            "--end", "1",
            "--family-rows", "0=4",
            "--files-per-topic", "2",
        ])
    assert raised.value.code == 2


def _staged_output(command):
    return Path(command[command.index("--out") + 1])


def _stage_residue(parent, live):
    return list(parent.glob(f".{live.name}.stage-*"))


def _topic_payload_names(topic):
    return sorted(
        path.name for path in topic.iterdir()
        if path.name != gc.GENERATION_PUBLICATION_LOCK_NAME
    )


def _start_strict_lock_holder(root, tmp_path):
    ready = tmp_path / f"ready-{root.name}"
    release = tmp_path / f"release-{root.name}"
    code = f"""
import pathlib
import sys
import time
sys.path.insert(0, {str(SCRIPTS)!r})
import generate_candidates as gc
root = {str(root)!r}
ready = pathlib.Path({str(ready)!r})
release = pathlib.Path({str(release)!r})
with gc.generation_output_lock(root):
    ready.write_text("ready")
    while not release.exists():
        time.sleep(0.01)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=str(REPO),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10
    while not ready.exists() and process.poll() is None:
        if time.monotonic() >= deadline:
            process.terminate()
            raise AssertionError("strict lock holder did not become ready")
        time.sleep(0.01)
    if process.poll() is not None:
        stdout, stderr = process.communicate()
        raise AssertionError(f"strict lock holder exited: {stdout} {stderr}")
    return process, release


def _stop_lock_holder(process, release):
    release.touch()
    try:
        stdout, stderr = process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        process.terminate()
        stdout, stderr = process.communicate(timeout=10)
        raise AssertionError(f"strict lock holder hung: {stdout} {stderr}")
    assert process.returncode == 0, stderr


def test_exact_cap_publishes_complete_fresh_topic(monkeypatch, tmp_path):
    live = tmp_path / "topic"

    def fake_run(command, check):
        assert check is False
        stage = _staged_output(command)
        (stage / "candidates_0001.jsonl").write_bytes(b"x" * 80)
        (stage / ".generation_state.json").write_bytes(b"y" * 20)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    proc, actual = gpt.run_capped_generator(_command(live), str(live), 100)

    assert proc.returncode == 0
    assert actual == 100
    assert gpt._directory_size_bytes(live) == 100
    assert not _stage_residue(tmp_path, live)


def test_exact_cap_rejects_oversize_without_partial_publication(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"

    def fake_run(command, check):
        stage = _staged_output(command)
        (stage / "candidates_0001.jsonl").write_bytes(b"x" * 101)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    with pytest.raises(gpt.TopicCapExceeded, match="101 bytes"):
        gpt.run_capped_generator(_command(live), str(live), 100)

    assert not live.exists()
    assert not _stage_residue(tmp_path, live)


def test_fresh_peer_directory_in_publish_gap_is_never_replaced(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    real_rename = gpt._rename_directory_noreplace

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def racing_rename(source, destination):
        if Path(destination) == live and not live.exists():
            live.mkdir()
            (live / "peer").write_bytes(b"peer")
        return real_rename(source, destination)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(gpt, "_rename_directory_noreplace", racing_rename)
    with pytest.raises(FileExistsError):
        gpt.run_capped_generator(_command(live), str(live), 20)

    assert (live / "peer").read_bytes() == b"peer"
    assert not (live / "new").exists()
    assert not _stage_residue(tmp_path, live)
    assert not Path(gpt._phase_path(str(live))).exists()


def test_oversize_resume_preserves_prior_topic_byte_for_byte(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    sentinel = live / "candidates_0001.jsonl"
    sentinel.write_bytes(b"prior\n")
    before = sentinel.read_bytes()

    def fake_run(command, check):
        stage = _staged_output(command)
        assert (stage / sentinel.name).read_bytes() == before
        (stage / "candidates_0002.jsonl").write_bytes(b"x" * 100)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    with pytest.raises(gpt.TopicCapExceeded):
        gpt.run_capped_generator(_command(live), str(live), 50)

    assert sentinel.read_bytes() == before
    assert _topic_payload_names(live) == [sentinel.name]
    assert not _stage_residue(tmp_path, live)


def test_child_failure_preserves_prior_topic_and_exit_code(monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    sentinel = live / "keep"
    sentinel.write_bytes(b"prior")

    def fake_run(command, check):
        stage = _staged_output(command)
        (stage / "partial.tmp").write_bytes(b"partial")
        return subprocess.CompletedProcess(command, 17)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    proc, actual = gpt.run_capped_generator(_command(live), str(live), 100)

    assert proc.returncode == 17
    assert actual is None
    assert sentinel.read_bytes() == b"prior"
    assert _topic_payload_names(live) == [sentinel.name]
    assert not _stage_residue(tmp_path, live)


def test_successful_resume_replaces_only_after_exact_check(monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")

    def fake_run(command, check):
        stage = _staged_output(command)
        (stage / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    proc, actual = gpt.run_capped_generator(_command(live), str(live), 10)

    assert proc.returncode == 0
    assert actual == 6
    assert (live / "old").read_bytes() == b"old"
    assert (live / "new").read_bytes() == b"new"
    assert not _stage_residue(tmp_path, live)


def test_late_source_symlink_is_copied_as_link_then_rejected(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    external = tmp_path / "external"
    external.write_bytes(b"must-not-copy")
    real_copytree = gpt.shutil.copytree

    def racing_copytree(source, destination, **kwargs):
        (live / "late-link").symlink_to(external)
        assert kwargs["symlinks"] is True
        return real_copytree(source, destination, **kwargs)

    def fake_run(command, check):
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.shutil, "copytree", racing_copytree)
    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="unsupported symlink"):
        gpt.run_capped_generator(_command(live), str(live), 100)

    assert (live / "late-link").is_symlink()
    assert (live / "late-link").read_bytes() == b"must-not-copy"
    assert not _stage_residue(tmp_path, live)


def test_concurrent_live_change_discards_stage_without_clobbering(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")

    def fake_run(command, check):
        stage = _staged_output(command)
        (stage / "new").write_bytes(b"new")
        (live / "concurrent").write_bytes(b"peer")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="changed during staged generation"):
        gpt.run_capped_generator(_command(live), str(live), 20)

    assert _topic_payload_names(live) == ["concurrent", "old"]
    assert (live / "old").read_bytes() == b"old"
    assert (live / "concurrent").read_bytes() == b"peer"
    assert not _stage_residue(tmp_path, live)


def test_same_size_live_edit_with_restored_mtime_is_detected(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    old = live / "old"
    old.write_bytes(b"old")
    original = old.stat()

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        old.write_bytes(b"NEW")
        os.utime(old, ns=(original.st_atime_ns, original.st_mtime_ns))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="changed during staged generation"):
        gpt.run_capped_generator(_command(live), str(live), 20)

    assert old.read_bytes() == b"NEW"
    assert not (live / "new").exists()
    assert not _stage_residue(tmp_path, live)


def test_mutation_immediately_before_backup_rename_is_restored(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    old = live / "old"
    old.write_bytes(b"old")
    original = old.stat()
    backup = Path(gpt._backup_path(str(live)))
    real_rename = gpt._rename_directory_noreplace

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def racing_rename(source, destination):
        if Path(source) == live and Path(destination) == backup:
            old.write_bytes(b"NEW")
            gpt.os.utime(
                old,
                ns=(original.st_atime_ns, original.st_mtime_ns),
            )
        return real_rename(source, destination)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(gpt, "_rename_directory_noreplace", racing_rename)
    with pytest.raises(RuntimeError, match="changed during publication"):
        gpt.run_capped_generator(_command(live), str(live), 20)

    assert old.read_bytes() == b"NEW"
    assert not (live / "new").exists()
    assert not backup.exists()
    assert not _stage_residue(tmp_path, live)


def test_competitor_destination_during_publication_preserves_both_roots(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    backup = Path(gpt._backup_path(str(live)))
    real_rename = gpt._rename_directory_noreplace

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def racing_rename(source, destination):
        result = real_rename(source, destination)
        if Path(source) == live and Path(destination) == backup:
            live.mkdir()
            (live / "peer").write_bytes(b"peer")
        return result

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(gpt, "_rename_directory_noreplace", racing_rename)
    with pytest.raises(RuntimeError, match="occupied during publication"):
        gpt.run_capped_generator(_command(live), str(live), 20)

    assert (live / "peer").read_bytes() == b"peer"
    assert (backup / "old").read_bytes() == b"old"
    assert not (live / "new").exists()
    with pytest.raises(RuntimeError, match="does not match its durable"):
        gpt._recover_topic_publication(str(live))
    assert (live / "peer").read_bytes() == b"peer"
    assert (backup / "old").read_bytes() == b"old"
    assert not _stage_residue(tmp_path, live)


def test_interrupted_backup_is_restored_before_failed_resume(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    backup = Path(gpt._backup_path(str(live)))
    backup.mkdir()
    (backup / "old").write_bytes(b"old")

    def fake_run(command, check):
        assert (_staged_output(command) / "old").read_bytes() == b"old"
        return subprocess.CompletedProcess(command, 9)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    proc, actual = gpt.run_capped_generator(_command(live), str(live), 20)

    assert proc.returncode == 9
    assert actual is None
    assert (live / "old").read_bytes() == b"old"
    assert not backup.exists()
    assert not _stage_residue(tmp_path, live)


def test_physical_clone_rebinds_generation_recovery_journal(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    state = {
        "last_file_index": 0,
        "generation_contract_sha256": "1" * 64,
    }
    state_text = json.dumps(state, sort_keys=True) + "\n"
    (live / gc.GENERATION_STATE_NAME).write_text(
        state_text, encoding="utf-8"
    )
    shard = live / "candidates_0001.jsonl"
    shard.write_bytes(b'{"candidate":true}\n')
    staged_link = live / f".{shard.name}.owned.tmp"
    os.link(shard, staged_link)
    context = {
        "output_dir": str(live),
        "generation_contract_sha256": state["generation_contract_sha256"],
        "initial_state_sha256": gc._text_sha256(state_text),
        "initial_last_file_index": 0,
    }
    gc._append_generation_publication_intent(
        context,
        str(shard),
        str(staged_link),
        gc._candidate_publication_identity(str(shard)),
    )
    live_identity = gc._candidate_publication_identity(str(shard))

    def fake_run(command, check):
        stage = _staged_output(command)
        copied = stage / shard.name
        copied_temp = stage / staged_link.name
        copied_identity = gc._candidate_publication_identity(str(copied))
        assert copied_identity != live_identity
        assert gc._candidate_publication_identity(str(copied_temp)) == (
            copied_identity
        )
        gc.recover_generation_transaction(str(stage), state)
        assert not copied.exists() and not copied_temp.exists()
        assert not (
            stage / gc.GENERATION_PUBLICATION_JOURNAL_NAME
        ).exists()
        (stage / "recovered").write_bytes(b"ok")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    proc, _ = gpt.run_capped_generator(_command(live), str(live), 10_000)

    assert proc.returncode == 0
    assert (live / "recovered").read_bytes() == b"ok"
    assert not (live / shard.name).exists()
    assert not (live / staged_link.name).exists()
    assert not (live / gc.GENERATION_PUBLICATION_JOURNAL_NAME).exists()


def _phase_fixture(tmp_path, maximum_bytes=100):
    live = tmp_path / "topic"
    stage = tmp_path / ".topic.stage-crash"
    live.mkdir()
    stage.mkdir()
    (live / "old").write_bytes(b"old")
    (stage / "new").write_bytes(b"new")
    (live / gc.GENERATION_PUBLICATION_LOCK_NAME).touch()
    (stage / gc.GENERATION_PUBLICATION_LOCK_NAME).touch()
    old_snapshot, old_size = gpt._stable_tree_state(live)
    new_snapshot, new_size = gpt._stable_tree_state(stage)
    payload = gpt._new_publication_phase(
        str(live),
        str(stage),
        maximum_bytes,
        gpt._tree_binding(old_snapshot, old_size),
        gpt._tree_binding(new_snapshot, new_size),
    )
    return live, stage, payload


def test_recovery_prepared_phase_keeps_old_and_discards_stage(tmp_path):
    live, stage, _ = _phase_fixture(tmp_path)

    gpt._recover_topic_publication(str(live))

    assert (live / "old").read_bytes() == b"old"
    assert not stage.exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_recovery_backup_moved_phase_restores_old(tmp_path):
    live, stage, payload = _phase_fixture(tmp_path)
    backup = Path(gpt._backup_path(str(live)))
    gpt._rename_directory_noreplace(str(live), str(backup))
    gpt._fsync_directory_strict(str(tmp_path))
    gpt._update_publication_phase(str(live), payload, "backup_moved")

    gpt._recover_topic_publication(str(live))

    assert (live / "old").read_bytes() == b"old"
    assert not backup.exists() and not stage.exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_phase_recovery_never_creates_lock_inside_competitor_live(
        monkeypatch, tmp_path):
    live, stage, payload = _phase_fixture(tmp_path)
    backup = Path(gpt._backup_path(str(live)))
    gpt._rename_directory_noreplace(str(live), str(backup))
    gpt._fsync_directory_strict(str(tmp_path))
    gpt._update_publication_phase(str(live), payload, "backup_moved")
    live.mkdir()
    peer = live / "peer"
    peer.write_bytes(b"peer-bytes")
    before = {
        path.name: (path.read_bytes(), path.stat().st_mode)
        for path in live.iterdir()
    }

    monkeypatch.setattr(
        gpt.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("child must not run"),
    )
    with pytest.raises(RuntimeError, match="does not match its durable"):
        gpt.run_capped_generator(_command(live), str(live), 100)

    after = {
        path.name: (path.read_bytes(), path.stat().st_mode)
        for path in live.iterdir()
    }
    assert after == before
    assert gc.GENERATION_PUBLICATION_LOCK_NAME not in after
    assert (backup / "old").read_bytes() == b"old"
    assert stage.exists()


def test_second_process_cannot_recover_active_phase(tmp_path):
    live, stage, _ = _phase_fixture(tmp_path)
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(SCRIPTS)!r}); "
        "import gen_per_topic as g; "
        "g.run_capped_generator([sys.executable, 'unused.py', '--out', "
        f"{str(live)!r}], {str(live)!r}, 100)"
    )

    with gpt._topic_publication_lock(str(live)):
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=30,
        )

    assert proc.returncode != 0
    assert "another per-topic publisher" in proc.stderr
    assert (live / "old").read_bytes() == b"old"
    assert (stage / "new").read_bytes() == b"new"
    assert Path(gpt._phase_path(str(live))).exists()


def test_active_direct_generator_blocks_prepared_stage_cleanup(tmp_path):
    live, stage, _ = _phase_fixture(tmp_path)
    process, release = _start_strict_lock_holder(stage, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="another strict-C generator"):
            gpt.run_capped_generator(_command(live), str(live), 100)
    finally:
        _stop_lock_holder(process, release)

    assert (live / "old").read_bytes() == b"old"
    assert (stage / "new").read_bytes() == b"new"
    assert Path(gpt._phase_path(str(live))).exists()


def test_active_direct_generator_blocks_retired_cleanup(tmp_path):
    live, stage, payload = _phase_fixture(tmp_path)
    backup = Path(gpt._backup_path(str(live)))
    retired = Path(gpt._phase_path_field(str(live), payload, "retired"))
    gpt._rename_directory_noreplace(str(live), str(backup))
    gpt._rename_directory_noreplace(str(stage), str(live))
    gpt._rename_directory_noreplace(str(backup), str(retired))
    gpt._fsync_directory_strict(str(tmp_path))
    gpt._update_publication_phase(str(live), payload, "backup_removed")
    process, release = _start_strict_lock_holder(retired, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="another strict-C generator"):
            gpt.run_capped_generator(_command(live), str(live), 100)
    finally:
        _stop_lock_holder(process, release)

    assert (live / "new").read_bytes() == b"new"
    assert (retired / "old").read_bytes() == b"old"
    assert Path(gpt._phase_path(str(live))).exists()


def test_failed_stage_lock_never_deletes_actively_locked_stage(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    holder = {}

    def fake_run(command, check):
        stage = _staged_output(command)
        (stage / "new").write_bytes(b"new")
        process, release = _start_strict_lock_holder(stage, tmp_path)
        holder.update(process=process, release=release, stage=stage)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    try:
        with pytest.raises(RuntimeError, match="another strict-C generator"):
            gpt.run_capped_generator(_command(live), str(live), 100)
        stage = holder["stage"]
        assert stage.is_dir()
        assert (stage / "new").read_bytes() == b"new"
    finally:
        if holder:
            _stop_lock_holder(holder["process"], holder["release"])

    gpt.shutil.rmtree(holder["stage"])
    assert not holder["stage"].exists()


@pytest.mark.parametrize("child_returncode", [0, 9])
def test_replaced_stage_peer_gets_no_lockfile_or_cleanup(
        monkeypatch, tmp_path, child_returncode):
    live = tmp_path / "topic"
    observed = {}

    def fake_run(command, check):
        stage = _staged_output(command)
        moved = stage.with_name(stage.name + "-owned-moved")
        os.rename(stage, moved)
        stage.mkdir()
        (stage / "peer").write_bytes(b"peer-bytes")
        observed.update(stage=stage, moved=moved)
        return subprocess.CompletedProcess(command, child_returncode)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="pathname changed"):
        gpt.run_capped_generator(_command(live), str(live), 100)

    stage = observed["stage"]
    moved = observed["moved"]
    assert (stage / "peer").read_bytes() == b"peer-bytes"
    assert gc.GENERATION_PUBLICATION_LOCK_NAME not in {
        path.name for path in stage.iterdir()
    }
    assert moved.is_dir()
    assert (moved / gc.GENERATION_PUBLICATION_LOCK_NAME).exists()
    gpt.shutil.rmtree(stage)
    gpt.shutil.rmtree(moved)


def test_bound_root_lock_never_mutates_selector_swap_peer(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    moved = tmp_path / "owned-moved"
    real_bound_lock = gpt._bound_generation_root_lock
    swapped = {"done": False}

    @gpt.contextmanager
    def swap_before_bound_open(path, expected_identity, generator):
        if Path(path) == live and not swapped["done"]:
            swapped["done"] = True
            os.rename(live, moved)
            live.mkdir()
            (live / "peer").write_bytes(b"peer")
        with real_bound_lock(path, expected_identity, generator) as lease:
            yield lease

    monkeypatch.setattr(
        gpt, "_bound_generation_root_lock", swap_before_bound_open
    )
    with pytest.raises(RuntimeError, match="changed before lock acquisition"):
        gpt.run_capped_generator(_command(live), str(live), 100)

    assert (live / "peer").read_bytes() == b"peer"
    assert gc.GENERATION_PUBLICATION_LOCK_NAME not in {
        path.name for path in live.iterdir()
    }
    assert (moved / "old").read_bytes() == b"old"


def test_bound_root_revalidated_after_acquired_context_swap(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    moved = tmp_path / "owned-moved-after-lock"
    real_bound_lock = gpt._bound_generation_root_lock
    swapped = {"done": False}

    @gpt.contextmanager
    def swap_after_bound_open(path, expected_identity, generator):
        with real_bound_lock(path, expected_identity, generator) as lease:
            if Path(path) == live and not swapped["done"]:
                swapped["done"] = True
                os.rename(live, moved)
                live.mkdir()
                (live / "peer").write_bytes(b"peer")
            yield lease

    monkeypatch.setattr(
        gpt, "_bound_generation_root_lock", swap_after_bound_open
    )
    with pytest.raises(RuntimeError, match="pathname changed"):
        gpt.run_capped_generator(_command(live), str(live), 100)

    assert (live / "peer").read_bytes() == b"peer"
    assert gc.GENERATION_PUBLICATION_LOCK_NAME not in {
        path.name for path in live.iterdir()
    }
    assert (moved / "old").read_bytes() == b"old"
    assert (moved / gc.GENERATION_PUBLICATION_LOCK_NAME).exists()


@pytest.mark.parametrize("failure_point", ["directory", "lock"])
def test_stage_setup_open_failure_leaks_no_fd_or_temp_root(
        monkeypatch, tmp_path, failure_point):
    live = tmp_path / "topic"
    real_open = gpt.os.open
    proc_fds = Path("/proc/self/fd")
    before_fds = set(os.listdir(proc_fds)) if proc_fds.is_dir() else None

    def fail_stage_open(path, flags, *args, **kwargs):
        path_text = os.fspath(path)
        is_stage_directory = (
            failure_point == "directory"
            and ".topic.stage-" in os.path.basename(path_text)
            and bool(flags & getattr(os, "O_DIRECTORY", 0))
        )
        is_stage_lock = (
            failure_point == "lock"
            and path_text == gc.GENERATION_PUBLICATION_LOCK_NAME
            and kwargs.get("dir_fd") is not None
        )
        if is_stage_directory or is_stage_lock:
            raise OSError(f"injected {failure_point} open failure")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(gpt.os, "open", fail_stage_open)
    monkeypatch.setattr(
        gpt.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("child must not run"),
    )
    with pytest.raises(OSError, match=f"injected {failure_point}"):
        gpt.run_capped_generator(_command(live), str(live), 100)

    assert not live.exists()
    assert not _stage_residue(tmp_path, live)
    if before_fds is not None:
        assert set(os.listdir(proc_fds)) == before_fds


def test_phase_cannot_bind_arbitrary_sibling_as_owned_stage(tmp_path):
    live, stage, _ = _phase_fixture(tmp_path)
    valuable = tmp_path / "valuable"
    valuable.mkdir()
    (valuable / "keep").write_bytes(b"valuable")
    valuable_snapshot, valuable_size = gpt._stable_tree_state(valuable)
    phase_path = Path(gpt._phase_path(str(live)))
    payload = json.loads(phase_path.read_text(encoding="utf-8"))
    payload["stage"] = valuable.name
    payload["new_tree"] = gpt._tree_binding(
        valuable_snapshot, valuable_size
    )
    payload.pop("phase_sha256")
    payload["phase_sha256"] = gpt._canonical_json_sha256(payload)
    phase_path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="belongs to another destination"):
        gpt._recover_topic_publication(str(live))

    assert (valuable / "keep").read_bytes() == b"valuable"
    assert stage.exists()
    assert (live / "old").read_bytes() == b"old"


def test_recovery_installed_phase_finishes_verified_commit(tmp_path):
    live, stage, payload = _phase_fixture(tmp_path)
    backup = Path(gpt._backup_path(str(live)))
    gpt._rename_directory_noreplace(str(live), str(backup))
    gpt._rename_directory_noreplace(str(stage), str(live))
    gpt._fsync_directory_strict(str(tmp_path))
    gpt._update_publication_phase(str(live), payload, "installed")

    gpt._recover_topic_publication(str(live))

    assert (live / "new").read_bytes() == b"new"
    assert not (live / "old").exists() and not backup.exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_recovery_backup_removed_phase_cleans_owned_retired(tmp_path):
    live, stage, payload = _phase_fixture(tmp_path)
    backup = Path(gpt._backup_path(str(live)))
    retired = Path(gpt._phase_path_field(str(live), payload, "retired"))
    gpt._rename_directory_noreplace(str(live), str(backup))
    gpt._rename_directory_noreplace(str(stage), str(live))
    gpt._rename_directory_noreplace(str(backup), str(retired))
    gpt._fsync_directory_strict(str(tmp_path))
    gpt._update_publication_phase(str(live), payload, "backup_removed")

    gpt._recover_topic_publication(str(live))

    assert (live / "new").read_bytes() == b"new"
    assert not retired.exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_recovery_finishes_partial_retired_rmtree_crash(tmp_path):
    live, stage, payload = _phase_fixture(tmp_path)
    backup = Path(gpt._backup_path(str(live)))
    retired = Path(gpt._phase_path_field(str(live), payload, "retired"))
    gpt._rename_directory_noreplace(str(live), str(backup))
    gpt._rename_directory_noreplace(str(stage), str(live))
    gpt._rename_directory_noreplace(str(backup), str(retired))
    gpt._fsync_directory_strict(str(tmp_path))
    gpt._update_publication_phase(str(live), payload, "backup_removed")
    (retired / "old").unlink()

    gpt._recover_topic_publication(str(live))

    assert (live / "new").read_bytes() == b"new"
    assert not retired.exists()
    assert not Path(gpt._phase_path(str(live))).exists()


@pytest.mark.parametrize("rejected_state", ["missing", "competitor"])
def test_live_missing_restores_exact_retired_regardless_rejected(
        tmp_path, rejected_state):
    live, stage, payload = _phase_fixture(tmp_path)
    backup = Path(gpt._backup_path(str(live)))
    retired = Path(gpt._phase_path_field(str(live), payload, "retired"))
    rejected = Path(gpt._rejected_path(
        str(live), payload["transaction_id"]
    ))
    gpt._rename_directory_noreplace(str(live), str(backup))
    gpt._rename_directory_noreplace(str(stage), str(live))
    gpt._rename_directory_noreplace(str(backup), str(retired))
    gpt._fsync_directory_strict(str(tmp_path))
    gpt._update_publication_phase(str(live), payload, "backup_removed")
    gpt.shutil.rmtree(live)
    if rejected_state == "competitor":
        rejected.mkdir()
        (rejected / "peer").write_bytes(b"peer")

    gpt._recover_topic_publication(str(live))

    assert (live / "old").read_bytes() == b"old"
    assert not retired.exists()
    if rejected_state == "competitor":
        assert (rejected / "peer").read_bytes() == b"peer"
    assert not Path(gpt._phase_path(str(live))).exists()


def test_exact_new_commits_while_preserving_retired_competitor(tmp_path):
    live, stage, payload = _phase_fixture(tmp_path)
    backup = Path(gpt._backup_path(str(live)))
    retired = Path(gpt._phase_path_field(str(live), payload, "retired"))
    old_evidence = tmp_path / "old-evidence"
    gpt._rename_directory_noreplace(str(live), str(backup))
    gpt._rename_directory_noreplace(str(stage), str(live))
    gpt._rename_directory_noreplace(str(backup), str(retired))
    gpt._fsync_directory_strict(str(tmp_path))
    gpt._update_publication_phase(str(live), payload, "backup_removed")
    os.rename(retired, old_evidence)
    retired.mkdir()
    (retired / "peer").write_bytes(b"peer")

    gpt._recover_topic_publication(str(live))

    assert (live / "new").read_bytes() == b"new"
    assert (retired / "peer").read_bytes() == b"peer"
    assert (old_evidence / "old").read_bytes() == b"old"
    assert not Path(gpt._phase_path(str(live))).exists()


def test_post_publish_growth_rolls_back_old_and_preserves_rejected(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    real_rename = gpt._rename_directory_noreplace
    grew = {"done": False}

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def grow_after_install(source, destination):
        result = real_rename(source, destination)
        if (Path(destination) == live
                and ".stage-" in Path(source).name
                and not grew["done"]):
            grew["done"] = True
            (live / "new").write_bytes(b"x" * 100)
        return result

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(
        gpt, "_rename_directory_noreplace", grow_after_install
    )
    with pytest.raises(gpt.TopicCapExceeded, match="ceiling 10"):
        gpt.run_capped_generator(_command(live), str(live), 10)

    assert (live / "old").read_bytes() == b"old"
    assert not (live / "new").exists()
    rejected = list(tmp_path.glob(".topic.rejected-*"))
    assert len(rejected) == 1
    assert (rejected[0] / "new").read_bytes() == b"x" * 100
    assert not Path(gpt._backup_path(str(live))).exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_growth_at_backup_retirement_boundary_still_rolls_back(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    real_update = gpt._update_publication_phase
    grew = {"done": False}

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def grow_after_verified(destination, payload, phase):
        updated = real_update(destination, payload, phase)
        if phase == "verified" and not grew["done"]:
            grew["done"] = True
            (live / "new").write_bytes(b"x" * 100)
        return updated

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(gpt, "_update_publication_phase", grow_after_verified)
    with pytest.raises(gpt.TopicCapExceeded, match="retirement boundary"):
        gpt.run_capped_generator(_command(live), str(live), 10)

    assert (live / "old").read_bytes() == b"old"
    assert not (live / "new").exists()
    rejected = list(tmp_path.glob(".topic.rejected-*"))
    assert len(rejected) == 1
    assert (rejected[0] / "new").read_bytes() == b"x" * 100
    assert not Path(gpt._backup_path(str(live))).exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_growth_after_backup_removed_phase_restores_retired_old_root(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    real_update = gpt._update_publication_phase
    grew = {"done": False}

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def grow_after_backup_removed(destination, payload, phase):
        updated = real_update(destination, payload, phase)
        if phase == "backup_removed" and not grew["done"]:
            grew["done"] = True
            (live / "new").write_bytes(b"x" * 100)
        return updated

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(
        gpt, "_update_publication_phase", grow_after_backup_removed
    )
    with pytest.raises(gpt.TopicCapExceeded, match="closing boundary"):
        gpt.run_capped_generator(_command(live), str(live), 10)

    assert (live / "old").read_bytes() == b"old"
    assert not (live / "new").exists()
    rejected = list(tmp_path.glob(".topic.rejected-*"))
    assert len(rejected) == 1
    assert (rejected[0] / "new").read_bytes() == b"x" * 100
    assert not list(tmp_path.glob(".topic.retired-*"))
    assert not Path(gpt._backup_path(str(live))).exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_recovery_restores_retired_after_closing_rollback_crash(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    real_update = gpt._update_publication_phase
    real_restore = gpt._restore_backup_if_uncontested
    grew = {"done": False}
    crashed = {"done": False}

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def grow_after_backup_removed(destination, payload, phase):
        updated = real_update(destination, payload, phase)
        if phase == "backup_removed" and not grew["done"]:
            grew["done"] = True
            (live / "new").write_bytes(b"x" * 100)
        return updated

    def crash_before_retired_restore(prior, destination):
        if ".retired-" in Path(prior).name and not crashed["done"]:
            crashed["done"] = True
            raise OSError("crash before retired restore")
        return real_restore(prior, destination)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(
        gpt, "_update_publication_phase", grow_after_backup_removed
    )
    monkeypatch.setattr(
        gpt, "_restore_backup_if_uncontested", crash_before_retired_restore
    )
    with pytest.raises(OSError, match="crash before retired restore"):
        gpt.run_capped_generator(_command(live), str(live), 10)

    assert not live.exists()
    retired = list(tmp_path.glob(".topic.retired-*"))
    rejected = list(tmp_path.glob(".topic.rejected-*"))
    assert len(retired) == 1 and len(rejected) == 1
    assert (retired[0] / "old").read_bytes() == b"old"
    assert (rejected[0] / "new").read_bytes() == b"x" * 100
    assert Path(gpt._phase_path(str(live))).exists()

    monkeypatch.setattr(
        gpt, "_restore_backup_if_uncontested", real_restore
    )
    gpt._recover_topic_publication(str(live))
    assert (live / "old").read_bytes() == b"old"
    assert not retired[0].exists()
    assert (rejected[0] / "new").read_bytes() == b"x" * 100
    assert not Path(gpt._phase_path(str(live))).exists()


def test_recovery_rolls_back_growth_before_closing_postcheck(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    real_update = gpt._update_publication_phase
    crashed = {"done": False}

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def grow_and_crash_after_backup_removed(destination, payload, phase):
        updated = real_update(destination, payload, phase)
        if phase == "backup_removed" and not crashed["done"]:
            crashed["done"] = True
            (live / "new").write_bytes(b"x" * 100)
            raise OSError("crash before closing postcheck")
        return updated

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(
        gpt,
        "_update_publication_phase",
        grow_and_crash_after_backup_removed,
    )
    with pytest.raises(OSError, match="crash before closing postcheck"):
        gpt.run_capped_generator(_command(live), str(live), 10)

    retired = list(tmp_path.glob(".topic.retired-*"))
    assert len(retired) == 1
    assert (retired[0] / "old").read_bytes() == b"old"
    assert (live / "new").read_bytes() == b"x" * 100
    assert Path(gpt._phase_path(str(live))).exists()

    monkeypatch.setattr(gpt, "_update_publication_phase", real_update)
    with pytest.raises(gpt.TopicCapExceeded, match="closing topic"):
        gpt._recover_topic_publication(str(live))
    assert (live / "old").read_bytes() == b"old"
    assert not retired[0].exists()
    rejected = list(tmp_path.glob(".topic.rejected-*"))
    assert len(rejected) == 1
    assert (rejected[0] / "new").read_bytes() == b"x" * 100
    assert not Path(gpt._phase_path(str(live))).exists()


def test_recursive_stage_fsync_failure_prevents_any_commit(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(
        gpt,
        "_fsync_tree_strict",
        lambda path: (_ for _ in ()).throw(OSError("stage fsync EIO")),
    )
    with pytest.raises(OSError, match="stage fsync EIO"):
        gpt.run_capped_generator(_command(live), str(live), 20)

    assert (live / "old").read_bytes() == b"old"
    assert not (live / "new").exists()
    assert not Path(gpt._backup_path(str(live))).exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_commit_fsync_failure_retains_bound_backup_for_recovery(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    live.mkdir()
    (live / "old").write_bytes(b"old")
    backup = Path(gpt._backup_path(str(live)))
    real_fsync = gpt._fsync_directory_strict
    failed = {"done": False}

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def fail_installed_parent_fsync(path):
        if (not failed["done"] and live.is_dir() and backup.is_dir()
                and (live / "new").exists()):
            failed["done"] = True
            raise OSError("commit fsync EIO")
        return real_fsync(path)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(
        gpt, "_fsync_directory_strict", fail_installed_parent_fsync
    )
    with pytest.raises(OSError, match="commit fsync EIO"):
        gpt.run_capped_generator(_command(live), str(live), 20)

    assert (live / "new").read_bytes() == b"new"
    assert (backup / "old").read_bytes() == b"old"
    assert Path(gpt._phase_path(str(live))).exists()

    monkeypatch.setattr(gpt, "_fsync_directory_strict", real_fsync)
    gpt._recover_topic_publication(str(live))
    assert (live / "new").read_bytes() == b"new"
    assert not backup.exists()
    assert not Path(gpt._phase_path(str(live))).exists()


def test_fresh_growth_after_rename_crash_is_quarantined_on_recovery(
        monkeypatch, tmp_path):
    live = tmp_path / "topic"
    real_fsync = gpt._fsync_directory_strict
    failed = {"done": False}

    def fake_run(command, check):
        (_staged_output(command) / "new").write_bytes(b"new")
        return subprocess.CompletedProcess(command, 0)

    def grow_then_crash(path):
        if (not failed["done"] and live.is_dir()
                and (live / "new").exists()):
            failed["done"] = True
            (live / "new").write_bytes(b"x" * 100)
            raise OSError("fresh commit crash")
        return real_fsync(path)

    monkeypatch.setattr(gpt.subprocess, "run", fake_run)
    monkeypatch.setattr(gpt, "_fsync_directory_strict", grow_then_crash)
    with pytest.raises(OSError, match="fresh commit crash"):
        gpt.run_capped_generator(_command(live), str(live), 10)

    assert (live / "new").read_bytes() == b"x" * 100
    assert Path(gpt._phase_path(str(live))).exists()

    monkeypatch.setattr(gpt, "_fsync_directory_strict", real_fsync)
    with pytest.raises(gpt.TopicCapExceeded, match="grew to 100 bytes"):
        gpt._recover_topic_publication(str(live))
    assert not live.exists()
    rejected = list(tmp_path.glob(".topic.rejected-*"))
    assert len(rejected) == 1
    assert (rejected[0] / "new").read_bytes() == b"x" * 100
    assert not Path(gpt._phase_path(str(live))).exists()


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5, "1"])
def test_exact_cap_helper_rejects_invalid_byte_ceiling(bad, tmp_path):
    with pytest.raises(ValueError, match="maximum_bytes"):
        gpt.run_capped_generator(_command(tmp_path / "topic"),
                                 str(tmp_path / "topic"), bad)


@pytest.mark.parametrize("converter", [gpt._positive_int, gpt._nonnegative_int])
def test_integer_arg_converters_reject_bool(converter):
    with pytest.raises(argparse.ArgumentTypeError):
        converter(True)

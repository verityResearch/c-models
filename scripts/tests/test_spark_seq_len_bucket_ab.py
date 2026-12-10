import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from contextlib import contextmanager

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gem_pipeline"))
from checkpoint_metadata import save_metadata_sidecar, sha256_file  # noqa: E402

SCRIPT = REPO / "scripts" / "audits" / "run_spark_seq_len_bucket_ab.py"
STAGE_SCRIPT = REPO / "scripts" / "audits" / "stage_bound_warm_start.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "run_spark_seq_len_bucket_ab_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_stage_module():
    spec = importlib.util.spec_from_file_location(
        "stage_bound_warm_start_under_test", STAGE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stage_args(module, source, tokenizer, out_dir, *extra):
    return module.build_parser().parse_args([
        "--source-checkpoint", str(source),
        "--out-dir", str(out_dir),
        "--tokenizer", str(tokenizer),
        "--d-model", "256",
        "--num-heads", "8",
        "--n-layers", "2",
        "--n-kv-heads", "8",
        "--seq-len", "3072",
        "--rope-theta", "10000",
        "--d-ff", "1024",
        "--no-use-mla",
        "--no-use-moe",
        "--num-experts", "0",
        "--moe-top-k", "2",
        "--moe-aux-coef", "0.01",
        *extra,
    ])


def _write_tokenizer(module, path):
    backend = Tokenizer(models.BPE(unk_token=None))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        iter(["int main(void){return 0;}"] * 40),
        trainer=trainers.BpeTrainer(
            vocab_size=512,
            special_tokens=[
                "<pad>", "<bos>", "<eos>", "<thought>", "</thought>",
            ],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    tokenizer = module.ReasoningTokenizer(backend)
    tokenizer.save(str(path))
    return tokenizer


def test_plan_only_writes_safe_baseline_and_bucket_commands(tmp_path, monkeypatch):
    module = load_module()

    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "alive": True,
        "pid": 39763,
        "args": "python train_scaled.py --row-token-cache",
    })
    called = []
    monkeypatch.setattr(module, "_run_remote_script",
                        lambda args, script: called.append(script))

    status_path = tmp_path / "status.json"
    args = module.build_parser().parse_args([
        "--status", str(status_path),
        "--run-dir", "/tmp/bucket-ab",
        "--source-checkpoint", "/data/model.pt",
        "--jsonl", "/data/train.jsonl",
        "--tokenizer", "/data/tok.json",
    ])

    assert module.main(args) == 0
    status = json.loads(status_path.read_text(encoding="utf-8"))

    assert status["status"] == "planned"
    assert status["snapshot"]["alive"] is True
    assert called == []
    baseline = status["arms"]["baseline"]["command"]
    bucket = status["arms"]["bucket"]["command"]
    assert "--seq-len-buckets" not in baseline
    assert "--seq-len-buckets 768,1152,1536,2048,2560,3072" in bucket
    for command in (baseline, bucket):
        assert "--resume" not in command
        assert (
            "--init-checkpoint /tmp/bucket-ab/warm_start_source/checkpoint.pt"
            in command
        )
        assert (
            "--tokenizer /tmp/bucket-ab/warm_start_source/tokenizer.json"
            in command
        )
    assert status["warm_start_semantics"].startswith("model weights only")
    source_command = status["source_stage"]["command"]
    assert "stage_bound_warm_start.py" in source_command
    assert "--source-checkpoint /data/model.pt" in source_command
    assert "--tokenizer /data/tok.json" in source_command
    assert "--allow-legacy-unbound-source" not in source_command
    assert "cp /data/model.pt" not in status["script"]
    assert "rm -f" not in status["script"]
    assert "| tee" not in status["script"]
    assert "refusing to overwrite A/B artifact /tmp/bucket-ab/baseline.pt" in status["script"]


def test_plan_propagates_explicit_legacy_source_migration(tmp_path, monkeypatch):
    module = load_module()
    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "alive": False,
        "pid": None,
        "args": "",
    })
    status_path = tmp_path / "status.json"
    args = module.build_parser().parse_args([
        "--status", str(status_path),
        "--run-dir", "/tmp/bucket-ab",
        "--allow-legacy-unbound-source",
    ])

    assert module.main(args) == 0
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["source_stage"]["allow_legacy_unbound_source"] is True
    assert "--allow-legacy-unbound-source" in status["source_stage"]["command"]


def test_stage_bound_source_propagates_validated_metadata_atomically(tmp_path):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    tokenizer = _write_tokenizer(module, tokenizer_path)
    architecture = {
        "d_model": 256,
        "num_heads": 8,
        "n_layers": 2,
        "n_kv_heads": 8,
        "seq_len": 3072,
        "rope_theta": 10000.0,
        "d_ff": 1024,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    run_config = module.architecture_run_config(
        architecture,
        stage="source_training",
        vocab_size=tokenizer.vocab_size,
        tokenizer_sha256=sha256_file(tokenizer_path),
    )
    save_metadata_sidecar(source, run_config)

    payload = module.stage_bound_warm_start(
        _stage_args(module, source, tokenizer_path, out_dir))

    staged_checkpoint = out_dir / module.STAGED_CHECKPOINT_NAME
    staged_sidecar = module.load_checkpoint_sidecar(staged_checkpoint)
    assert payload["source_metadata_mode"] == "bound_sidecar"
    assert staged_checkpoint.read_bytes() == source.read_bytes()
    assert staged_sidecar["checkpoint_sha256"] == sha256_file(staged_checkpoint)
    assert staged_sidecar["run_config"]["tokenizer_sha256"] == sha256_file(
        tokenizer_path)
    assert staged_sidecar["run_config"]["stage"] == (
        "seq_len_bucket_ab_warm_start_source")
    assert list(tmp_path.glob(".staged.tmp.*")) == []


def test_stage_rejects_native_think_tokenizer_for_unbound_legacy_weights(
        tmp_path):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "new-tokenizer.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    module.ReasoningTokenizer.train(
        ["new tokenizer corpus"] * 30, vocab_size=512).save(tokenizer_path)

    with pytest.raises(
            module.CheckpointMetadataError,
            match="unbound legacy checkpoint cannot be paired"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    assert not out_dir.exists()


def test_stage_reuses_snapshot_digests_and_fsyncs_publication(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    tokenizer = _write_tokenizer(module, tokenizer_path)
    architecture = {
        "d_model": 256,
        "num_heads": 8,
        "n_layers": 2,
        "n_kv_heads": 8,
        "seq_len": 3072,
        "rope_theta": 10000.0,
        "d_ff": 1024,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    save_metadata_sidecar(source, module.architecture_run_config(
        architecture,
        vocab_size=tokenizer.vocab_size,
        tokenizer_sha256=sha256_file(tokenizer_path),
    ))

    metadata_globals = module.load_checkpoint_sidecar.__globals__
    real_sha256_file = metadata_globals["sha256_file"]
    source_sidecar = Path(module.training_state_path(source))
    source_identities = {
        (source.stat().st_dev, source.stat().st_ino): ["checkpoint", 0, 0],
        (source_sidecar.stat().st_dev, source_sidecar.stat().st_ino): [
            "sidecar", 0, 0],
        (tokenizer_path.stat().st_dev, tokenizer_path.stat().st_ino): [
            "tokenizer", 0, 0],
    }
    real_read = module.os.read

    def count_source_reads(file_descriptor, count):
        chunk = real_read(file_descriptor, count)
        file_stat = os.fstat(file_descriptor)
        record = source_identities.get((file_stat.st_dev, file_stat.st_ino))
        if record is not None:
            record[1] += len(chunk)
            if chunk:
                record[2] += 1
        return chunk

    def unexpected_full_digest(_path):
        raise AssertionError(
            "warm staging must reuse copy-time checkpoint/tokenizer digests")

    monkeypatch.setitem(metadata_globals, "sha256_file", unexpected_full_digest)
    directory_fsyncs = []
    real_directory_fsync = module._fsync_directory
    sidecar_writes = []
    real_sidecar_write = module._write_held_metadata_sidecar
    publication_events = []
    real_fsync = module.os.fsync
    real_publish = module._rename_directory_noreplace

    def record_fsync(file_descriptor):
        file_stat = os.fstat(file_descriptor)
        kind = "file_fsync" if stat.S_ISREG(file_stat.st_mode) else "dir_fsync"
        publication_events.append((kind, None))
        real_fsync(file_descriptor)

    def record_directory(path):
        directory_fsyncs.append(Path(path))
        publication_events.append(("sync_directory", Path(path)))
        real_directory_fsync(path)

    def record_sidecar(directory, digest, run_config):
        sidecar_writes.append((Path(directory), digest))
        return real_sidecar_write(directory, digest, run_config)

    def record_publish(source_dir, destination_dir):
        publication_events.append(("rename", Path(destination_dir)))
        return real_publish(source_dir, destination_dir)

    monkeypatch.setattr(module.os, "read", count_source_reads)
    monkeypatch.setattr(module.os, "fsync", record_fsync)
    monkeypatch.setattr(module, "_fsync_directory", record_directory)
    monkeypatch.setattr(
        module, "_write_held_metadata_sidecar", record_sidecar)
    monkeypatch.setattr(module, "_rename_directory_noreplace", record_publish)

    payload = module.stage_bound_warm_start(
        _stage_args(module, source, tokenizer_path, out_dir))
    monkeypatch.setitem(metadata_globals, "sha256_file", real_sha256_file)

    assert payload["status"] == "staged"
    assert any(path.name.startswith(".staged.tmp.") for path in directory_fsyncs)
    target_parent = out_dir.parent
    assert target_parent in directory_fsyncs
    assert len(sidecar_writes) == 1
    assert len(sidecar_writes[0][1]) == 64
    expected_sizes = {
        "checkpoint": source.stat().st_size,
        "tokenizer": tokenizer_path.stat().st_size,
    }
    source_read_counts = {
        record[0]: (record[1], record[2])
        for record in source_identities.values()
    }
    assert {
        label: source_read_counts[label] for label in expected_sizes
    } == {
        label: (size, 1) for label, size in expected_sizes.items()
    }
    # Sidecar is parsed directly through a duplicate of its held descriptor;
    # no copy/hash pass calls os.read on the live descriptor.
    assert source_read_counts["sidecar"] == (0, 0)
    rename_index = next(
        index for index, event in enumerate(publication_events)
        if event[0] == "rename")
    assert sum(
        event[0] == "file_fsync"
        for event in publication_events[:rename_index]
    ) >= 3
    staging_sync_index = next(
        index for index, event in enumerate(publication_events)
        if event[0] == "sync_directory"
        and event[1].name.startswith(".staged.tmp."))
    parent_sync_index = max(
        index for index, event in enumerate(publication_events)
        if event == ("sync_directory", out_dir.parent))
    assert staging_sync_index < rename_index < parent_sync_index


def test_stage_uses_one_private_snapshot_when_all_live_inputs_are_swapped(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    tokenizer = _write_tokenizer(module, tokenizer_path)
    architecture = {
        "d_model": 256,
        "num_heads": 8,
        "n_layers": 2,
        "n_kv_heads": 8,
        "seq_len": 3072,
        "rope_theta": 10000.0,
        "d_ff": 1024,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    run_config = module.architecture_run_config(
        architecture,
        stage="source_a",
        vocab_size=tokenizer.vocab_size,
        tokenizer_sha256=sha256_file(tokenizer_path),
    )
    run_config["origin_marker"] = "A"
    save_metadata_sidecar(source, run_config)
    source_a_bytes = source.read_bytes()
    source_a_sha256 = sha256_file(source)
    tokenizer_a_sha256 = sha256_file(tokenizer_path)

    replacement = tmp_path / "replacement.pt"
    replacement_tokenizer = tmp_path / "replacement-tokenizer.json"
    torch.save({"weight": torch.zeros(7)}, replacement)
    tokenizer_b = module.ReasoningTokenizer.train(
        iter(["while (x != 0) { x--; }"] * 40), vocab_size=512)
    tokenizer_b.save(str(replacement_tokenizer))
    replacement_run_config = module.architecture_run_config(
        architecture,
        stage="source_b",
        vocab_size=tokenizer_b.vocab_size,
        tokenizer_sha256=sha256_file(replacement_tokenizer),
    )
    replacement_run_config["origin_marker"] = "B"
    save_metadata_sidecar(replacement, replacement_run_config)

    real_snapshot = module._snapshot_source_bundle

    @contextmanager
    def snapshot_then_swap(source_path, tokenizer, staging_dir):
        with real_snapshot(source_path, tokenizer, staging_dir) as snapshots:
            replacement.replace(source_path)
            Path(module.training_state_path(replacement)).replace(
                module.training_state_path(source_path))
            replacement_tokenizer.replace(tokenizer)
            yield snapshots

    monkeypatch.setattr(module, "_snapshot_source_bundle", snapshot_then_swap)

    payload = module.stage_bound_warm_start(
        _stage_args(module, source, tokenizer_path, out_dir))

    staged = out_dir / module.STAGED_CHECKPOINT_NAME
    staged_sidecar = module.load_checkpoint_sidecar(staged)
    assert sha256_file(source) != source_a_sha256
    assert sha256_file(tokenizer_path) != tokenizer_a_sha256
    assert staged.read_bytes() == source_a_bytes
    assert payload["source_checkpoint_sha256"] == source_a_sha256
    assert payload["tokenizer_sha256"] == tokenizer_a_sha256
    assert staged_sidecar["run_config"]["warm_start_source_checkpoint_sha256"] == (
        source_a_sha256)
    assert staged_sidecar["run_config"]["tokenizer_sha256"] == tokenizer_a_sha256
    assert staged_sidecar["run_config"]["origin_marker"] == "A"
    assert list(tmp_path.glob(".staged.tmp.*")) == []


def test_stage_rejects_coordinated_live_bundle_swap_during_capture(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    tokenizer = _write_tokenizer(module, tokenizer_path)
    architecture = {
        "d_model": 256,
        "num_heads": 8,
        "n_layers": 2,
        "n_kv_heads": 8,
        "seq_len": 3072,
        "rope_theta": 10000.0,
        "d_ff": 1024,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    source_config = module.architecture_run_config(
        architecture,
        stage="source_a",
        vocab_size=tokenizer.vocab_size,
        tokenizer_sha256=sha256_file(tokenizer_path),
    )
    source_config["origin_marker"] = "A"
    save_metadata_sidecar(source, source_config)

    replacement = tmp_path / "replacement.pt"
    replacement.write_bytes(source.read_bytes())
    replacement_tokenizer = tmp_path / "replacement-tokenizer.json"
    replacement_tokenizer.write_bytes(tokenizer_path.read_bytes())
    replacement_config = dict(source_config)
    replacement_config["origin_marker"] = "B"
    save_metadata_sidecar(replacement, replacement_config)

    real_copy = module._snapshot_regular_file
    swapped = False

    def copy_then_swap(source_path, destination, label, **kwargs):
        nonlocal swapped
        result = real_copy(source_path, destination, label, **kwargs)
        if label == "source checkpoint" and not swapped:
            replacement.replace(source_path)
            Path(module.training_state_path(replacement)).replace(
                module.training_state_path(source_path))
            replacement_tokenizer.replace(tokenizer_path)
            swapped = True
        return result

    monkeypatch.setattr(module, "_snapshot_regular_file", copy_then_swap)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="changed during immutable bundle capture"):
        module.stage_bound_warm_start(
            _stage_args(module, source, tokenizer_path, out_dir))

    assert swapped
    assert not out_dir.exists()
    assert list(tmp_path.glob(".staged.tmp.*")) == []


def test_stage_snapshot_validation_failure_quarantines_private_directory(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)

    def fail_after_snapshot(handle):
        path = next(tmp_path.glob(".staged.tmp.*/checkpoint.pt"))
        assert path.parent.name.startswith(".staged.tmp.")
        assert path.is_file()
        assert handle.read(1)
        raise module.CheckpointMetadataError("injected snapshot rejection")

    monkeypatch.setattr(module, "_validate_plain_weights", fail_after_snapshot)
    recursive_delete_called = False

    def reject_recursive_delete(*_args, **_kwargs):
        nonlocal recursive_delete_called
        recursive_delete_called = True
        raise AssertionError("rejected snapshot must not use path-based rmtree")

    monkeypatch.setattr(shutil, "rmtree", reject_recursive_delete)

    with pytest.raises(
            module.CheckpointMetadataError,
            match="injected snapshot rejection") as exc_info:
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    assert not out_dir.exists()
    assert list(tmp_path.glob(".staged.tmp.*")) == []
    rejected = [
        path for path in tmp_path.iterdir()
        if path.is_dir() and ".rejected." in path.name
    ]
    assert len(rejected) == 1
    assert (rejected[0] / module.STAGED_CHECKPOINT_NAME).is_file()
    notes = getattr(exc_info.value, "__notes__", [])
    assert len(notes) == 1
    assert str(rejected[0]) in notes[0]
    assert "remove it manually after verifying ownership" in notes[0]
    assert not recursive_delete_called


def test_stage_rejects_post_validation_private_checkpoint_replacement(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    replacement = tmp_path / "replacement.pt"
    torch.save({"weight": torch.ones(3)}, source)
    torch.save({"weight": torch.zeros(7)}, replacement)
    _write_tokenizer(module, tokenizer_path)
    real_validate = module._validate_plain_weights

    def validate_then_replace(handle):
        parameter_count = real_validate(handle)
        private_checkpoint = next(
            tmp_path.glob(".staged.tmp.*/checkpoint.pt"))
        replacement.replace(private_checkpoint)
        return parameter_count

    monkeypatch.setattr(
        module, "_validate_plain_weights", validate_then_replace)

    with pytest.raises(
            module.CheckpointMetadataError,
            match="private checkpoint snapshot changed"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    assert not out_dir.exists()
    assert list(tmp_path.glob(".staged.tmp.*")) == []


def test_stage_rejects_checkpoint_swap_at_copy_to_consumer_handoff(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    competitor = tmp_path / "competitor.pt"
    moved = tmp_path / "held-copy.pt"
    torch.save({"weight": torch.ones(3)}, source)
    torch.save({"weight": torch.zeros(5)}, competitor)
    _write_tokenizer(module, tokenizer_path)
    real_copy = module._snapshot_regular_file
    swapped = False

    def copy_then_swap(source_path, destination, label, **kwargs):
        nonlocal swapped
        result = real_copy(source_path, destination, label, **kwargs)
        if label == "source checkpoint" and kwargs.get("hold_destination"):
            destination.replace(moved)
            competitor.replace(destination)
            swapped = True
        return result

    monkeypatch.setattr(module, "_snapshot_regular_file", copy_then_swap)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="private checkpoint snapshot changed"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    assert swapped
    assert not out_dir.exists()
    assert list(tmp_path.glob(".staged.tmp.*")) == []


def test_stage_rejects_private_sidecar_injection_after_absence_snapshot(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)
    real_copy = module._snapshot_regular_file
    injected = False

    def copy_then_inject(source_path, destination, label, **kwargs):
        nonlocal injected
        result = real_copy(source_path, destination, label, **kwargs)
        if label == "tokenizer" and kwargs.get("hold_destination"):
            private_checkpoint = destination.parent / module.STAGED_CHECKPOINT_NAME
            Path(module.training_state_path(private_checkpoint)).write_bytes(
                b"injected-sidecar")
            injected = True
        return result

    monkeypatch.setattr(module, "_snapshot_regular_file", copy_then_inject)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="sidecar snapshot changed from absent to present"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    assert injected
    assert not out_dir.exists()
    assert list(tmp_path.glob(".staged.tmp.*")) == []


def test_stage_rejects_source_mutation_during_snapshot_and_cleans_bytes(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    destination = tmp_path / "snapshot.pt"
    source.write_bytes(b"a" * (1024 * 1024 + 1))
    real_read = module.os.read
    mutated = False

    def read_then_mutate(fd, count):
        nonlocal mutated
        chunk = real_read(fd, count)
        if chunk and not mutated:
            mutated = True
            with source.open("r+b") as handle:
                handle.seek(0)
                handle.write(b"b")
                handle.flush()
        return chunk

    monkeypatch.setattr(module.os, "read", read_then_mutate)

    with pytest.raises(module.CheckpointMetadataError, match="changed while"):
        module._snapshot_regular_file(source, destination, "checkpoint")

    assert mutated
    assert not destination.exists()


def test_stage_snapshot_rejects_fifo_before_open(tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.fifo"
    destination = tmp_path / "snapshot.pt"
    module.os.mkfifo(source)
    real_open = module.os.open

    def reject_source_open(path, *args, **kwargs):
        if Path(path) == source:
            raise AssertionError("FIFO must be rejected before blocking open")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(module.os, "open", reject_source_open)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="regular non-symlink"):
        module._snapshot_regular_file(source, destination, "checkpoint")
    assert not destination.exists()


def test_stage_snapshot_fifo_rejection_returns_without_writer(tmp_path):
    source = tmp_path / "source.fifo"
    destination = tmp_path / "snapshot.pt"
    os.mkfifo(source)
    probe = """
import importlib.util
import pathlib
import sys

spec = importlib.util.spec_from_file_location("warm_stage_fifo_probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    module._snapshot_regular_file(
        pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), "checkpoint")
except module.CheckpointMetadataError as exc:
    if "regular non-symlink" not in str(exc):
        raise
else:
    raise AssertionError("FIFO source was accepted")
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            probe,
            str(STAGE_SCRIPT),
            str(source),
            str(destination),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert completed.returncode == 0, completed.stderr
    assert not destination.exists()


def test_held_tokenizer_fifo_swap_rejects_without_path_open(tmp_path):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    staging_dir = tmp_path / "private"
    staging_dir.mkdir()
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)

    with module._snapshot_source_bundle(
            source, tokenizer_path, staging_dir) as bundle:
        snapshot = bundle[0]
        private_tokenizer = Path(snapshot.tokenizer_path)
        moved = tmp_path / "held-tokenizer.json"
        private_tokenizer.replace(moved)
        os.mkfifo(private_tokenizer)
        with pytest.raises(
                module.CheckpointMetadataError,
                match="private tokenizer snapshot changed"):
            module._read_held_tokenizer(snapshot)
    assert moved.is_file()


@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_stage_snapshot_rejects_other_nonregular_sources_before_open(
        tmp_path, monkeypatch, kind):
    module = load_stage_module()
    source = tmp_path / "source"
    destination = tmp_path / "snapshot.pt"
    if kind == "directory":
        source.mkdir()
    else:
        target = tmp_path / "target.pt"
        target.write_bytes(b"weights")
        source.symlink_to(target)
    real_open = module.os.open

    def reject_source_open(path, *args, **kwargs):
        if Path(path) == source:
            raise AssertionError(f"{kind} must be rejected before open")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(module.os, "open", reject_source_open)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="regular non-symlink"):
        module._snapshot_regular_file(source, destination, "checkpoint")
    assert not destination.exists()


def test_stage_snapshot_destination_swap_preserves_competitor(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    destination = tmp_path / "snapshot.pt"
    moved = tmp_path / "owned-snapshot.pt"
    source.write_bytes(b"a" * 4096)
    real_read = module.os.read
    swapped = False

    def read_then_swap(fd, count):
        nonlocal swapped
        chunk = real_read(fd, count)
        if chunk and not swapped:
            swapped = True
            destination.replace(moved)
            destination.write_bytes(b"competitor")
        return chunk

    monkeypatch.setattr(module.os, "read", read_then_swap)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="private checkpoint destination changed"):
        module._snapshot_regular_file(source, destination, "checkpoint")

    assert swapped
    assert destination.read_bytes() == b"competitor"
    assert moved.exists()


def test_stage_publish_race_preserves_competitor_and_cleans_snapshot(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)
    real_publish = module._rename_directory_noreplace

    def race_publish(snapshot, destination):
        destination.mkdir()
        (destination / "peer-owned").write_text("keep", encoding="utf-8")
        return real_publish(snapshot, destination)

    monkeypatch.setattr(module, "_rename_directory_noreplace", race_publish)

    with pytest.raises(
            module.CheckpointMetadataError, match="destination already exists"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    assert (out_dir / "peer-owned").read_text(encoding="utf-8") == "keep"
    assert list(tmp_path.glob(".staged.tmp.*")) == []


def test_stage_sidecar_publish_never_replaces_peer(tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)
    real_rename = module._rename_path_noreplace
    peer_bytes = b"peer-sidecar-must-survive"
    injected = False

    def inject_sidecar_then_rename(source_path, destination_path):
        nonlocal injected
        destination = Path(destination_path)
        if destination.name == "checkpoint.train_state.pt" and not injected:
            destination.write_bytes(peer_bytes)
            injected = True
        return real_rename(source_path, destination_path)

    monkeypatch.setattr(module, "_rename_path_noreplace", inject_sidecar_then_rename)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="peer checkpoint sidecar appeared"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    rejected = [
        path for path in tmp_path.iterdir()
        if path.is_dir() and ".rejected." in path.name
    ]
    assert injected
    assert not out_dir.exists()
    assert len(rejected) == 1
    assert (rejected[0] / "checkpoint.train_state.pt").read_bytes() == peer_bytes


def test_stage_tokenizer_peer_is_preserved_not_unlinked(tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    held_copy = tmp_path / "held-tokenizer.json"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)
    peer_bytes = b"peer-tokenizer-must-survive"
    real_publish = module._rename_directory_noreplace

    def swap_tokenizer_then_publish(snapshot, destination):
        staged_tokenizer = Path(snapshot) / module.STAGED_TOKENIZER_NAME
        staged_tokenizer.replace(held_copy)
        staged_tokenizer.write_bytes(peer_bytes)
        return real_publish(snapshot, destination)

    monkeypatch.setattr(
        module, "_rename_directory_noreplace", swap_tokenizer_then_publish)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="private tokenizer snapshot changed"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    rejected = [
        path for path in tmp_path.iterdir()
        if path.is_dir() and ".rejected." in path.name
    ]
    assert not out_dir.exists()
    assert held_copy.is_file()
    assert len(rejected) == 1
    assert (rejected[0] / module.STAGED_TOKENIZER_NAME).read_bytes() == peer_bytes


def test_stage_cleanup_quarantines_before_rmtree_and_preserves_racing_peer(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    moved_owned = tmp_path / "owned-rejected-snapshot"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)
    real_rename = module._rename_path_noreplace
    swapped = False

    def swap_root_before_quarantine(source_path, destination_path):
        nonlocal swapped
        source_dir = Path(source_path)
        destination_dir = Path(destination_path)
        if ".rejected." in destination_dir.name and not swapped:
            source_dir.replace(moved_owned)
            source_dir.mkdir()
            (source_dir / "peer-owned").write_text("keep", encoding="utf-8")
            swapped = True
        return real_rename(source_path, destination_path)

    monkeypatch.setattr(module, "_rename_path_noreplace", swap_root_before_quarantine)
    monkeypatch.setattr(
        module,
        "_validate_plain_weights",
        lambda _handle: (_ for _ in ()).throw(
            module.CheckpointMetadataError("injected rejection")),
    )
    with pytest.raises(
            module.CheckpointMetadataError,
            match="peer directory raced warm-start quarantine"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    peer_dirs = [
        path for path in tmp_path.iterdir()
        if path.is_dir() and (path / "peer-owned").exists()
    ]
    assert swapped
    assert moved_owned.is_dir()
    assert len(peer_dirs) == 1
    assert (peer_dirs[0] / "peer-owned").read_text(encoding="utf-8") == "keep"


def test_stage_binds_temporary_root_before_writing_snapshots(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    moved_owned = tmp_path / "original-temp-root"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)
    real_open = module.os.open
    swapped = False

    def swap_before_root_open(path, flags, *args):
        nonlocal swapped
        candidate = Path(path)
        if (
            not swapped
            and candidate.name.startswith(".staged.tmp.")
            and flags & getattr(module.os, "O_DIRECTORY", 0)
        ):
            candidate.replace(moved_owned)
            candidate.mkdir()
            (candidate / "peer-owned").write_text("keep", encoding="utf-8")
            swapped = True
        return real_open(path, flags, *args)

    monkeypatch.setattr(module.os, "open", swap_before_root_open)
    with pytest.raises(
            module.CheckpointMetadataError,
            match="temporary directory changed before snapshot capture"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    peer_dirs = [
        path for path in tmp_path.iterdir()
        if path.is_dir() and (path / "peer-owned").exists()
    ]
    assert swapped
    assert moved_owned.is_dir()
    assert len(peer_dirs) == 1
    assert (peer_dirs[0] / "peer-owned").read_text(encoding="utf-8") == "keep"


def test_stage_rejects_sidecar_swap_after_publish_before_success(
        tmp_path, monkeypatch):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    out_dir = tmp_path / "staged"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)
    real_fsync_directory = module._fsync_directory
    swapped = False

    def fsync_then_swap(path):
        nonlocal swapped
        real_fsync_directory(path)
        if Path(path) == out_dir.parent and out_dir.exists() and not swapped:
            checkpoint = out_dir / module.STAGED_CHECKPOINT_NAME
            replacement = out_dir / ".replacement-sidecar.tmp"
            torch.save({
                "metadata_only": True,
                "checkpoint_sha256": sha256_file(checkpoint),
                "run_config": {"forged": True},
            }, replacement)
            replacement.replace(module.training_state_path(checkpoint))
            swapped = True

    monkeypatch.setattr(module, "_fsync_directory", fsync_then_swap)
    with pytest.raises(
            module.CheckpointMetadataError,
            match=(
                "checkpoint sidecar snapshot changed|"
                "published warm-start sidecar differs"
            )):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            out_dir,
            "--allow-legacy-unbound-source",
        ))

    assert swapped
    assert not out_dir.exists()
    assert list(tmp_path.glob(".staged.tmp.*")) == []


def test_stage_legacy_source_requires_explicit_acknowledgement(tmp_path):
    module = load_stage_module()
    source = tmp_path / "legacy.pt"
    tokenizer_path = tmp_path / "tok.json"
    torch.save({"weight": torch.ones(3)}, source)
    _write_tokenizer(module, tokenizer_path)

    with pytest.raises(module.CheckpointMetadataError, match="refusing to bless"):
        module.stage_bound_warm_start(
            _stage_args(module, source, tokenizer_path, tmp_path / "refused"))

    payload = module.stage_bound_warm_start(_stage_args(
        module,
        source,
        tokenizer_path,
        tmp_path / "accepted",
        "--allow-legacy-unbound-source",
    ))
    assert payload["source_metadata_mode"] == "explicit_legacy_migration"
    state = module.load_checkpoint_sidecar(
        tmp_path / "accepted" / module.STAGED_CHECKPOINT_NAME)
    assert state["run_config"]["num_heads"] == 8
    assert state["run_config"]["tokenizer_sha256"] == sha256_file(
        tokenizer_path)


def test_stage_never_downgrades_a_bound_digest_mismatch(tmp_path):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    torch.save({"weight": torch.ones(3)}, source)
    tokenizer = _write_tokenizer(module, tokenizer_path)
    architecture = {
        "d_model": 256,
        "num_heads": 8,
        "n_layers": 2,
        "n_kv_heads": 8,
        "seq_len": 3072,
        "rope_theta": 10000.0,
        "d_ff": 1024,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    save_metadata_sidecar(source, module.architecture_run_config(
        architecture,
        vocab_size=tokenizer.vocab_size,
        tokenizer_sha256=sha256_file(tokenizer_path),
    ))
    torch.save({"weight": torch.zeros(3)}, source)

    with pytest.raises(module.CheckpointMetadataError, match="SHA-256 mismatch"):
        module.stage_bound_warm_start(_stage_args(
            module,
            source,
            tokenizer_path,
            tmp_path / "staged",
            "--allow-legacy-unbound-source",
        ))


def test_bound_weights_with_unbound_tokenizer_still_require_acknowledgement(
        tmp_path):
    module = load_stage_module()
    source = tmp_path / "source.pt"
    tokenizer_path = tmp_path / "tok.json"
    torch.save({"weight": torch.ones(3)}, source)
    tokenizer = _write_tokenizer(module, tokenizer_path)
    architecture = {
        "d_model": 256,
        "num_heads": 8,
        "n_layers": 2,
        "n_kv_heads": 8,
        "seq_len": 3072,
        "rope_theta": 10000.0,
        "d_ff": 1024,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    # The sidecar binds the weights, but deliberately predates tokenizer digests.
    save_metadata_sidecar(source, module.architecture_run_config(
        architecture, vocab_size=tokenizer.vocab_size))

    with pytest.raises(module.CheckpointMetadataError, match="tokenizer_sha256"):
        module.stage_bound_warm_start(_stage_args(
            module, source, tokenizer_path, tmp_path / "refused"))

    payload = module.stage_bound_warm_start(_stage_args(
        module,
        source,
        tokenizer_path,
        tmp_path / "accepted",
        "--allow-legacy-unbound-source",
    ))
    assert payload["source_metadata_mode"] == (
        "explicit_legacy_metadata_migration")


def test_run_refuses_active_trainer_without_override(tmp_path, monkeypatch):
    module = load_module()

    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "alive": True,
        "pid": 39763,
        "args": "python train_scaled.py",
    })
    monkeypatch.setattr(
        module,
        "_run_remote_script",
        lambda args, script: (_ for _ in ()).throw(
            AssertionError("should not run while active")),
    )

    status_path = tmp_path / "status.json"
    args = module.build_parser().parse_args([
        "--run",
        "--status", str(status_path),
    ])

    assert module.main(args) == 2
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["status"] == "refused_active_trainer"
    assert status["snapshot"]["pid"] == 39763


def test_run_with_idle_trainer_executes_remote_script(tmp_path, monkeypatch):
    module = load_module()

    monkeypatch.setattr(module, "_remote_snapshot", lambda args: {
        "alive": False,
        "pid": None,
        "args": "",
    })
    scripts = []
    monkeypatch.setattr(module, "_run_remote_script",
                        lambda args, script: scripts.append(script))

    status_path = tmp_path / "status.json"
    args = module.build_parser().parse_args([
        "--run",
        "--status", str(status_path),
        "--run-dir", "/tmp/bucket-ab",
    ])

    assert module.main(args) == 0
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["status"] == "completed"
    assert len(scripts) == 1
    assert "baseline.log" in scripts[0]
    assert "bucket.log" in scripts[0]


def test_ssh_cmd_uses_batch_mode_and_bounded_timeout():
    module = load_module()
    args = module.build_parser().parse_args([
        "--host", "spark@spark",
        "--ssh-timeout", "45",
    ])

    cmd = module._ssh_cmd(args, "true")

    assert cmd[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    assert cmd[-2:] == ["spark@spark", "true"]

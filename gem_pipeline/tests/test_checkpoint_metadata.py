import hashlib
import importlib
import os
import subprocess
import sys

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
sys.path.insert(0, GEM)

import checkpoint_metadata as checkpoint_metadata_module
from main import TinyLanguageModel
from tokenizer import LEGACY_SPECIAL_TOKENS, ReasoningTokenizer
from checkpoint_metadata import (
    CheckpointMetadataError,
    architecture_run_config,
    load_checkpoint_consumer_bundle,
    load_checkpoint_run_config,
    resolve_checkpoint_architecture,
    save_metadata_sidecar,
    sha256_file,
    snapshot_checkpoint_bundle,
    snapshot_regular_file,
    training_state_path,
    validate_checkpoint_tokenizer,
    validate_checkpoint_tokenizer_bytes,
    MODEL_CONFIG_VERSION,
    MODEL_CONFIG_VERSION_FIELD,
)


def _architecture(**overrides):
    values = {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 2,
        "n_kv_heads": 4,
        "seq_len": 768,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    values.update(overrides)
    if "num_heads" in overrides and "n_kv_heads" not in overrides:
        values["n_kv_heads"] = values["num_heads"]
    return values


def _write_legacy_tokenizer(path):
    backend = Tokenizer(models.BPE(unk_token=None))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["legacy tokenizer corpus"] * 30,
        trainer=trainers.BpeTrainer(
            vocab_size=512,
            special_tokens=list(LEGACY_SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    tokenizer = ReasoningTokenizer(backend)
    tokenizer.save(path)
    return tokenizer


def test_regular_file_snapshot_binds_digest_and_descriptor_views(tmp_path):
    source = tmp_path / "dataset.jsonl"
    payload = b'{"instruction":"q","response":"a"}\n'
    source.write_bytes(payload)

    with snapshot_regular_file(source, label="training JSONL") as snapshot:
        assert snapshot.sha256 == hashlib.sha256(payload).hexdigest()
        with snapshot.open_binary() as handle:
            assert handle.read() == payload
        with snapshot.open_text() as handle:
            assert handle.read() == payload.decode("utf-8")


def test_regular_file_snapshot_rejects_oversized_input_before_hashing(
        tmp_path, monkeypatch):
    source = tmp_path / "manifest.json"
    source.write_bytes(b"1234")
    monkeypatch.setattr(
        checkpoint_metadata_module,
        "_sha256_held_source",
        lambda _source: pytest.fail("oversized source must not be hashed"),
    )

    with pytest.raises(CheckpointMetadataError, match="exceeds 3 bytes"):
        with snapshot_regular_file(
                source, label="tokenizer manifest", max_bytes=3):
            pass


@pytest.mark.parametrize("kind", ["symlink", "fifo"])
def test_regular_file_snapshot_rejects_nonregular_inputs(tmp_path, kind):
    source = tmp_path / "dataset.jsonl"
    if kind == "symlink":
        target = tmp_path / "target.jsonl"
        target.write_text("{}\n", encoding="utf-8")
        source.symlink_to(target)
    else:
        os.mkfifo(source)

    with pytest.raises(CheckpointMetadataError, match="regular non-symlink"):
        with snapshot_regular_file(source, label="training JSONL"):
            pass


def test_regular_file_snapshot_detects_same_path_replacement(tmp_path):
    source = tmp_path / "dataset.jsonl"
    replacement = tmp_path / "replacement.jsonl"
    source.write_text("A\n", encoding="utf-8")
    replacement.write_text("B\n", encoding="utf-8")

    with pytest.raises(CheckpointMetadataError, match="training JSONL changed"):
        with snapshot_regular_file(source, label="training JSONL") as snapshot:
            os.replace(replacement, source)
            with snapshot.open_text() as handle:
                handle.read()


def test_regular_file_snapshot_detects_in_place_mutation(tmp_path):
    source = tmp_path / "dataset.jsonl"
    source.write_text("A\n", encoding="utf-8")

    with pytest.raises(CheckpointMetadataError, match="training JSONL changed"):
        with snapshot_regular_file(source, label="training JSONL") as snapshot:
            source.write_text("B\n", encoding="utf-8")
            with snapshot.open_text() as handle:
                handle.read()


def test_regular_file_snapshot_retains_task_specific_hardlink_policy(tmp_path):
    source = tmp_path / "dataset.jsonl"
    alias = tmp_path / "dataset-alias.jsonl"
    payload = b'{"instruction":"q","response":"a"}\n'
    source.write_bytes(payload)
    os.link(source, alias)

    with snapshot_regular_file(source, label="training JSONL") as snapshot:
        assert snapshot.sha256 == hashlib.sha256(payload).hexdigest()
        with snapshot.open_binary() as handle:
            assert handle.read() == payload


def test_metadata_resolves_non_shape_architecture_and_rejects_head_conflict(tmp_path):
    checkpoint = tmp_path / "model.pt"
    torch.save({"weight": torch.ones(1)}, checkpoint)
    save_metadata_sidecar(checkpoint, _architecture())

    resolved = resolve_checkpoint_architecture(
        checkpoint, {field: None for field in _architecture()})

    assert resolved == _architecture()
    with pytest.raises(CheckpointMetadataError, match="num-heads.*disagrees"):
        resolve_checkpoint_architecture(
            checkpoint,
            {**{field: None for field in _architecture()}, "num_heads": 8},
        )


def test_legacy_raw_checkpoint_requires_explicit_core_architecture(tmp_path):
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"weight": torch.ones(1)}, checkpoint)

    with pytest.raises(CheckpointMetadataError, match="--num-heads is required"):
        resolve_checkpoint_architecture(
            checkpoint,
            {
                "d_model": 32,
                "num_heads": None,
                "n_layers": 2,
                "seq_len": 768,
                "use_moe": False,
            },
        )


def test_unbound_legacy_sidecar_is_ignored_not_authoritative(tmp_path):
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"weight": torch.ones(1)}, checkpoint)
    torch.save(
        {"run_config": _architecture(num_heads=4)},
        training_state_path(checkpoint),
    )

    resolved = resolve_checkpoint_architecture(
        checkpoint,
        _architecture(num_heads=8),
    )

    assert resolved["num_heads"] == 8
    with pytest.raises(CheckpointMetadataError, match="--num-heads is required"):
        resolve_checkpoint_architecture(
            checkpoint,
            {**_architecture(num_heads=8), "num_heads": None},
        )


def test_metadata_sidecar_propagates_architecture_and_source_context(tmp_path):
    output = tmp_path / "continued.pt"
    output.write_bytes(b"continued weights")
    architecture = _architecture(seq_len=2048)
    run_config = architecture_run_config(
        architecture,
        source_run_config={"source_marker": "preserved", "seq_len": 128},
        stage="english_continuation",
        vocab_size=4096,
    )

    state_path = save_metadata_sidecar(output, run_config)

    assert state_path == training_state_path(output)
    loaded = load_checkpoint_run_config(output)
    assert loaded is not None
    assert loaded["source_marker"] == "preserved"
    assert loaded["stage"] == "english_continuation"
    assert loaded["seq_len"] == 2048
    assert loaded["vocab_size"] == 4096


def test_bound_sidecar_rejects_swapped_same_shape_checkpoint(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"first same-shape weights")
    save_metadata_sidecar(checkpoint, _architecture())
    checkpoint.write_bytes(b"other same-shape weights")

    with pytest.raises(CheckpointMetadataError, match="SHA-256 mismatch"):
        resolve_checkpoint_architecture(
            checkpoint, {field: None for field in _architecture()})


def test_recorded_tokenizer_digest_rejects_same_vocab_remap(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    tokenizer_a = tmp_path / "tokenizer-a.json"
    tokenizer_b = tmp_path / "tokenizer-b.json"
    tokenizer_a.write_text('{"mapping":{"a":1,"b":2}}')
    tokenizer_b.write_text('{"mapping":{"a":2,"b":1}}')
    save_metadata_sidecar(
        checkpoint,
        {**_architecture(), "tokenizer_sha256": sha256_file(tokenizer_a)},
    )

    assert validate_checkpoint_tokenizer(
        checkpoint, tokenizer_a) == sha256_file(tokenizer_a)
    with pytest.raises(CheckpointMetadataError, match="tokenizer SHA-256 mismatch"):
        validate_checkpoint_tokenizer(checkpoint, tokenizer_b)


def test_unbound_checkpoint_requires_legacy_five_special_tokenizer(tmp_path):
    checkpoint = tmp_path / "legacy.pt"
    checkpoint.write_bytes(b"unbound legacy weights")
    legacy_path = tmp_path / "legacy-tokenizer.json"
    new_path = tmp_path / "new-tokenizer.json"
    _write_legacy_tokenizer(legacy_path)
    ReasoningTokenizer.train(
        ["new tokenizer corpus"] * 30, vocab_size=512).save(new_path)

    assert validate_checkpoint_tokenizer(
        checkpoint, legacy_path) == sha256_file(legacy_path)
    assert validate_checkpoint_tokenizer_bytes(
        str(checkpoint), legacy_path.read_bytes()) == sha256_file(legacy_path)
    with pytest.raises(CheckpointMetadataError, match="native <think>"):
        validate_checkpoint_tokenizer(checkpoint, new_path)
    with pytest.raises(CheckpointMetadataError, match="native <think>"):
        validate_checkpoint_tokenizer_bytes(
            str(checkpoint), new_path.read_bytes())


@pytest.mark.parametrize(
    ("native", "declared"),
    (
        (False, "think-v1"),
        (True, "unknown"),
    ),
)
def test_bound_checkpoint_rejects_reasoning_format_tokenizer_mismatch(
        tmp_path, native, declared):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer = (
        ReasoningTokenizer.train(["native corpus"] * 30, vocab_size=512)
        if native else _write_legacy_tokenizer(tokenizer_path)
    )
    if native:
        tokenizer.save(tokenizer_path)
    save_metadata_sidecar(
        checkpoint,
        {
            **_architecture(),
            "tokenizer_sha256": sha256_file(tokenizer_path),
            "reasoning_format": declared,
        },
    )

    with pytest.raises(
            CheckpointMetadataError,
            match=r"lacks native|unsupported"):
        validate_checkpoint_tokenizer(checkpoint, tokenizer_path)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"lacks native|unsupported"):
        validate_checkpoint_tokenizer_bytes(
            str(checkpoint),
            tokenizer_path.read_bytes(),
            run_config=load_checkpoint_run_config(checkpoint),
        )


def test_native_tokenizer_accepts_explicit_or_implicit_legacy_format(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    tokenizer_path = tmp_path / "tokenizer.json"
    ReasoningTokenizer.train(
        ["native corpus"] * 30, vocab_size=512).save(tokenizer_path)
    for declared in (None, "thought-legacy"):
        run_config = {
            **_architecture(),
            "tokenizer_sha256": sha256_file(tokenizer_path),
        }
        if declared is not None:
            run_config["reasoning_format"] = declared
        save_metadata_sidecar(checkpoint, run_config)
        assert validate_checkpoint_tokenizer(
            checkpoint, tokenizer_path) == sha256_file(tokenizer_path)


def test_unbound_schema_guard_works_in_package_import_mode(tmp_path):
    repo_root = os.path.dirname(GEM)
    sys.path.insert(0, repo_root)
    try:
        package_module = importlib.import_module(
            "gem_pipeline.checkpoint_metadata")
        checkpoint = tmp_path / "legacy.pt"
        checkpoint.write_bytes(b"legacy")
        tokenizer = os.path.join(GEM, "artifacts", "tokenizer.json")

        digest = package_module.validate_checkpoint_tokenizer(
            checkpoint, tokenizer)
        assert digest == package_module.sha256_file(tokenizer)
        with open(tokenizer, "rb") as handle:
            tokenizer_bytes = handle.read()
        assert package_module.validate_checkpoint_tokenizer_bytes(
            str(checkpoint), tokenizer_bytes) == digest
    finally:
        sys.path.remove(repo_root)


def test_checkpoint_bundle_snapshot_is_anonymous_immutable_and_detached(tmp_path):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    checkpoint.write_bytes(b"original weights")
    tokenizer.write_bytes(b"original tokenizer")
    save_metadata_sidecar(
        checkpoint,
        {**_architecture(), "tokenizer_sha256": sha256_file(tokenizer)},
    )
    expected_checkpoint = sha256_file(checkpoint)
    expected_tokenizer = sha256_file(tokenizer)
    expected_sidecar = sha256_file(training_state_path(checkpoint))
    with snapshot_checkpoint_bundle(
            checkpoint, tokenizer_path=tokenizer) as snapshot:
        checkpoint.write_bytes(b"replacement weights")
        tokenizer.write_bytes(b"replacement tokenizer")
        os.unlink(training_state_path(checkpoint))

        with snapshot.open_checkpoint() as handle:
            assert hashlib.sha256(handle.read()).hexdigest() == expected_checkpoint
        assert hashlib.sha256(
            snapshot.read_tokenizer_bytes()).hexdigest() == expected_tokenizer
        assert snapshot.sidecar_sha256 == expected_sidecar
        assert dict(snapshot.run_config) == {
            **_architecture(),
            "tokenizer_sha256": expected_tokenizer,
            MODEL_CONFIG_VERSION_FIELD: MODEL_CONFIG_VERSION,
        }


def test_checkpoint_bundle_hashes_large_inputs_during_single_copy(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "large.pt"
    tokenizer = tmp_path / "tokenizer.json"
    checkpoint_bytes = (b"checkpoint-block-" * 140_000) + b"tail"
    tokenizer_bytes = b'{"tokenizer":"stable"}'
    checkpoint.write_bytes(checkpoint_bytes)
    tokenizer.write_bytes(tokenizer_bytes)

    def unexpected_digest_reread(_path):
        raise AssertionError("snapshot must hash bytes during its copy pass")

    monkeypatch.setattr(
        checkpoint_metadata_module, "sha256_file", unexpected_digest_reread)
    with snapshot_checkpoint_bundle(
            checkpoint, tokenizer_path=tokenizer) as snapshot:
        assert snapshot.checkpoint_sha256 == hashlib.sha256(
            checkpoint_bytes).hexdigest()
        assert snapshot.tokenizer_sha256 == hashlib.sha256(
            tokenizer_bytes).hexdigest()


def test_consumer_bundle_reuses_copy_time_digests(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    state = {"weight": torch.arange(8)}
    torch.save(state, checkpoint)
    tokenizer.write_bytes(b'{"tokenizer":"stable"}')
    save_metadata_sidecar(
        checkpoint,
        {**_architecture(), "tokenizer_sha256": sha256_file(tokenizer)},
    )

    def unexpected_digest_reread(_path):
        raise AssertionError(
            "consumer must reuse digests computed during immutable copy")

    monkeypatch.setattr(
        checkpoint_metadata_module, "sha256_file", unexpected_digest_reread)
    with load_checkpoint_consumer_bundle(
        checkpoint,
        tokenizer,
        {field: None for field in _architecture()},
    ) as bundle:
        assert torch.equal(bundle.state["weight"], state["weight"])
        assert bundle.architecture == _architecture()


@pytest.mark.parametrize("recorded_stage", [None, "grpo", 1])
def test_consumer_bundle_rejects_missing_or_wrong_checkpoint_stage(
        tmp_path, recorded_stage):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    checkpoint.write_bytes(b"must not reach weight deserialization")
    tokenizer.write_bytes(b'{"tokenizer":"stable"}')
    run_config = {
        **_architecture(),
        "tokenizer_sha256": sha256_file(tokenizer),
    }
    if recorded_stage is not None:
        run_config["stage"] = recorded_stage
    save_metadata_sidecar(checkpoint, run_config)

    with pytest.raises(
            CheckpointMetadataError,
            match="requires checkpoint stage 'milestone1'"):
        with load_checkpoint_consumer_bundle(
                checkpoint,
                tokenizer,
                {field: None for field in _architecture()},
                expected_stage="milestone1"):
            pass


def test_consumer_bundle_accepts_exact_checkpoint_stage(tmp_path):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    state = {"weight": torch.arange(8)}
    torch.save(state, checkpoint)
    tokenizer.write_bytes(b'{"tokenizer":"stable"}')
    save_metadata_sidecar(
        checkpoint,
        {
            **_architecture(),
            "stage": "milestone1",
            "tokenizer_sha256": sha256_file(tokenizer),
        },
    )

    with load_checkpoint_consumer_bundle(
            checkpoint,
            tokenizer,
            {field: None for field in _architecture()},
            expected_stage="milestone1") as bundle:
        assert torch.equal(bundle.state["weight"], state["weight"])


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("missing_path", "base_checkpoint"),
        ("relative_path", "base_checkpoint"),
        ("non_string_path", "base_checkpoint"),
        ("missing_checkpoint_digest", "base_checkpoint_sha256"),
        ("uppercase_checkpoint_digest", "base_checkpoint_sha256"),
        ("missing_sidecar_digest", "base_checkpoint_training_state_sha256"),
        ("short_sidecar_digest", "base_checkpoint_training_state_sha256"),
    ],
)
def test_consumer_bundle_rejects_invalid_parent_lineage_before_weights(
        tmp_path, kind, message):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    checkpoint.write_bytes(b"must not reach weight deserialization")
    tokenizer.write_bytes(b'{"tokenizer":"stable"}')
    lineage = {
        "base_checkpoint": str((tmp_path / "milestone.pt").resolve()),
        "base_checkpoint_sha256": "a" * 64,
        "base_checkpoint_training_state_sha256": "b" * 64,
    }
    if kind == "missing_path":
        lineage.pop("base_checkpoint")
    elif kind == "relative_path":
        lineage["base_checkpoint"] = "milestone.pt"
    elif kind == "non_string_path":
        lineage["base_checkpoint"] = 1
    elif kind == "missing_checkpoint_digest":
        lineage.pop("base_checkpoint_sha256")
    elif kind == "uppercase_checkpoint_digest":
        lineage["base_checkpoint_sha256"] = "A" * 64
    elif kind == "missing_sidecar_digest":
        lineage.pop("base_checkpoint_training_state_sha256")
    elif kind == "short_sidecar_digest":
        lineage["base_checkpoint_training_state_sha256"] = "b" * 63
    save_metadata_sidecar(
        checkpoint,
        {
            **_architecture(),
            **lineage,
            "stage": "grpo",
            "tokenizer_sha256": sha256_file(tokenizer),
        },
    )

    with pytest.raises(CheckpointMetadataError, match=message):
        with load_checkpoint_consumer_bundle(
                checkpoint,
                tokenizer,
                {field: None for field in _architecture()},
                expected_stage="grpo",
                require_parent_lineage=True):
            pass


def test_consumer_bundle_accepts_exact_parent_lineage(tmp_path):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    state = {"weight": torch.arange(8)}
    torch.save(state, checkpoint)
    tokenizer.write_bytes(b'{"tokenizer":"stable"}')
    save_metadata_sidecar(
        checkpoint,
        {
            **_architecture(),
            "stage": "grpo",
            "base_checkpoint": str((tmp_path / "milestone.pt").resolve()),
            "base_checkpoint_sha256": "a" * 64,
            "base_checkpoint_training_state_sha256": "b" * 64,
            "tokenizer_sha256": sha256_file(tokenizer),
        },
    )

    with load_checkpoint_consumer_bundle(
            checkpoint,
            tokenizer,
            {field: None for field in _architecture()},
            expected_stage="grpo",
            require_parent_lineage=True) as bundle:
        assert torch.equal(bundle.state["weight"], state["weight"])


def test_checkpoint_bundle_snapshot_rejects_symlink_input(tmp_path):
    target = tmp_path / "real.pt"
    link = tmp_path / "checkpoint.pt"
    target.write_bytes(b"weights")
    link.symlink_to(target)

    with pytest.raises(CheckpointMetadataError, match="non-symlink"):
        with snapshot_checkpoint_bundle(link):
            pass


@pytest.mark.parametrize("artifact", ["checkpoint", "sidecar", "tokenizer"])
def test_checkpoint_bundle_snapshot_rejects_hardlinked_artifact(
        tmp_path, artifact):
    checkpoint = tmp_path / "checkpoint.pt"
    tokenizer = tmp_path / "tokenizer.json"
    torch.save({"weight": torch.ones(1)}, checkpoint)
    tokenizer.write_bytes(b'{"tokenizer":"stable"}')
    save_metadata_sidecar(
        checkpoint,
        {**_architecture(), "tokenizer_sha256": sha256_file(tokenizer)},
    )
    artifact_paths = {
        "checkpoint": checkpoint,
        "sidecar": training_state_path(checkpoint),
        "tokenizer": tokenizer,
    }
    os.link(artifact_paths[artifact], tmp_path / f"{artifact}-alias")

    with pytest.raises(CheckpointMetadataError, match="single-link"):
        with snapshot_checkpoint_bundle(
                checkpoint, tokenizer_path=tokenizer):
            pass


def test_checkpoint_bundle_detects_hardlink_created_during_capture(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    alias = tmp_path / "checkpoint-alias.pt"
    checkpoint.write_bytes(b"stable checkpoint bytes")
    real_copy = checkpoint_metadata_module._copy_held_source_to_file
    alias_created = False

    def copy_then_link(source, destination):
        nonlocal alias_created
        result = real_copy(source, destination)
        if source.label == "checkpoint" and not alias_created:
            os.link(checkpoint, alias)
            alias_created = True
        return result

    monkeypatch.setattr(
        checkpoint_metadata_module,
        "_copy_held_source_to_file",
        copy_then_link,
    )
    with pytest.raises(
            CheckpointMetadataError,
            match="changed during immutable bundle capture"):
        with snapshot_checkpoint_bundle(checkpoint):
            pass
    assert alias_created


def test_checkpoint_bundle_snapshot_detects_in_place_copy_mutation(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"initial checkpoint bytes")
    original_read = checkpoint_metadata_module.os.read
    mutated = False

    def read_then_mutate(file_descriptor, size):
        nonlocal mutated
        chunk = original_read(file_descriptor, size)
        if chunk and not mutated:
            with checkpoint.open("ab") as handle:
                handle.write(b" mutation")
                handle.flush()
                os.fsync(handle.fileno())
            mutated = True
        return chunk

    monkeypatch.setattr(
        checkpoint_metadata_module.os, "read", read_then_mutate)
    with pytest.raises(
            CheckpointMetadataError,
            match="changed during immutable bundle capture"):
        with snapshot_checkpoint_bundle(checkpoint):
            pass
    assert mutated


def test_checkpoint_bundle_rejects_coordinated_same_byte_generation_swap(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    replacement = tmp_path / "replacement.pt"
    tokenizer = tmp_path / "tokenizer.json"
    replacement_tokenizer = tmp_path / "replacement-tokenizer.json"
    torch.save({"weight": torch.ones(3)}, checkpoint)
    replacement.write_bytes(checkpoint.read_bytes())
    tokenizer.write_bytes(b"tokenizer-a")
    replacement_tokenizer.write_bytes(b"tokenizer-b")
    save_metadata_sidecar(checkpoint, {
        **_architecture(num_heads=4),
        "stage": "A",
        "tokenizer_sha256": sha256_file(tokenizer),
    })
    save_metadata_sidecar(replacement, {
        **_architecture(num_heads=2),
        "stage": "B",
        "tokenizer_sha256": sha256_file(replacement_tokenizer),
    })
    real_copy = checkpoint_metadata_module._copy_held_source_to_file
    swapped = False

    def copy_then_swap(source, destination):
        nonlocal swapped
        result = real_copy(source, destination)
        if source.label == "checkpoint" and not swapped:
            replacement.replace(checkpoint)
            os.replace(
                training_state_path(replacement),
                training_state_path(checkpoint),
            )
            replacement_tokenizer.replace(tokenizer)
            swapped = True
        return result

    monkeypatch.setattr(
        checkpoint_metadata_module,
        "_copy_held_source_to_file",
        copy_then_swap,
    )
    with pytest.raises(
            CheckpointMetadataError,
            match="changed during immutable bundle capture"):
        with snapshot_checkpoint_bundle(
                checkpoint, tokenizer_path=tokenizer):
            pass
    assert swapped
    assert checkpoint.is_file()
    assert tokenizer.read_bytes() == b"tokenizer-b"
    assert torch.load(
        training_state_path(checkpoint),
        map_location="cpu",
        weights_only=True,
    )["run_config"]["stage"] == "B"


def test_checkpoint_bundle_freezes_absent_live_sidecar_during_capture(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"raw checkpoint without sidecar")
    real_copy = checkpoint_metadata_module._copy_held_source_to_file
    injected = False

    def copy_then_inject(source, destination):
        nonlocal injected
        result = real_copy(source, destination)
        if source.label == "checkpoint":
            with open(training_state_path(checkpoint), "wb") as handle:
                handle.write(b"injected private sidecar")
            injected = True
        return result

    monkeypatch.setattr(
        checkpoint_metadata_module,
        "_copy_held_source_to_file",
        copy_then_inject,
    )
    with pytest.raises(
            CheckpointMetadataError,
            match="sidecar changed from absent to present"):
        with snapshot_checkpoint_bundle(checkpoint):
            pass
    assert injected


def test_checkpoint_bundle_fifo_rejection_is_bounded(tmp_path):
    fifo = tmp_path / "checkpoint.fifo"
    os.mkfifo(fifo)
    probe = """
import sys
sys.path.insert(0, sys.argv[1])
from checkpoint_metadata import CheckpointMetadataError, snapshot_checkpoint_bundle
try:
    with snapshot_checkpoint_bundle(sys.argv[2]):
        pass
except CheckpointMetadataError as exc:
    if "regular non-symlink" not in str(exc):
        raise
else:
    raise AssertionError("FIFO checkpoint was accepted")
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe, GEM, str(fifo)],
        check=False,
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert completed.returncode == 0, completed.stderr


def test_checkpoint_snapshots_never_create_path_cleanup_roots(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    torch.save({"weight": torch.ones(1)}, checkpoint)
    tokenizer.write_bytes(b"tokenizer")

    def unexpected_root(*_args, **_kwargs):
        raise AssertionError("anonymous snapshots must not create cleanup roots")

    monkeypatch.setattr(
        checkpoint_metadata_module.tempfile,
        "TemporaryDirectory",
        unexpected_root,
    )
    with snapshot_checkpoint_bundle(
            checkpoint, tokenizer_path=tokenizer) as snapshot:
        assert snapshot.read_tokenizer_bytes() == b"tokenizer"
    with checkpoint_metadata_module.snapshot_tokenizer_file(tokenizer) as snapshot:
        assert snapshot.read_bytes() == b"tokenizer"


def test_tokenizer_snapshot_rejects_hardlinked_input(tmp_path):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b'{"tokenizer":"stable"}')
    os.link(tokenizer, tmp_path / "tokenizer-alias.json")

    with pytest.raises(CheckpointMetadataError, match="single-link"):
        with checkpoint_metadata_module.snapshot_tokenizer_file(tokenizer):
            pass


@pytest.mark.parametrize(
    "loader_name", ["load_checkpoint_sidecar", "load_checkpoint_run_config"])
@pytest.mark.parametrize("artifact", ["checkpoint", "sidecar"])
def test_direct_metadata_loader_rejects_hardlinked_artifact(
        tmp_path, loader_name, artifact):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"stable checkpoint bytes")
    save_metadata_sidecar(checkpoint, _architecture())
    artifact_paths = {
        "checkpoint": checkpoint,
        "sidecar": training_state_path(checkpoint),
    }
    os.link(artifact_paths[artifact], tmp_path / f"{artifact}-alias")

    loader = getattr(checkpoint_metadata_module, loader_name)
    with pytest.raises(CheckpointMetadataError, match="single-link"):
        loader(checkpoint)


def test_direct_tokenizer_validation_rejects_hardlinked_input(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    tokenizer = tmp_path / "tokenizer.json"
    checkpoint.write_bytes(b"stable checkpoint bytes")
    tokenizer.write_bytes(b'{"tokenizer":"stable"}')
    tokenizer_sha256 = sha256_file(tokenizer)
    os.link(tokenizer, tmp_path / "tokenizer-alias.json")

    with pytest.raises(CheckpointMetadataError, match="single-link"):
        validate_checkpoint_tokenizer(
            checkpoint,
            tokenizer,
            run_config={"tokenizer_sha256": tokenizer_sha256},
            actual_tokenizer_sha256=tokenizer_sha256,
        )


@pytest.mark.parametrize("bad_digest", [123, b"0" * 64, "not-a-digest"])
def test_precomputed_digest_overrides_reject_wrong_runtime_types(
        tmp_path, bad_digest):
    checkpoint = tmp_path / "checkpoint.pt"
    tokenizer = tmp_path / "tokenizer.json"
    checkpoint.write_bytes(b"weights")
    tokenizer.write_bytes(b"tokenizer")
    save_metadata_sidecar(checkpoint, _architecture())

    with pytest.raises(CheckpointMetadataError, match="lowercase SHA-256"):
        checkpoint_metadata_module.load_checkpoint_sidecar(
            checkpoint, actual_checkpoint_sha256=bad_digest)
    with pytest.raises(CheckpointMetadataError, match="lowercase SHA-256"):
        validate_checkpoint_tokenizer(
            checkpoint,
            tokenizer,
            run_config={},
            actual_tokenizer_sha256=bad_digest,
        )
    with pytest.raises(CheckpointMetadataError, match="lowercase SHA-256"):
        save_metadata_sidecar(
            checkpoint,
            _architecture(),
            checkpoint_sha256=bad_digest,
        )


def test_complete_model_semantics_round_trip_without_default_reinterpretation(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b'{}')
    source = TinyLanguageModel(
        vocab_size=64,
        d_model=32,
        num_heads=4,
        n_layers=2,
        n_kv_heads=2,
        seq_len=64,
        rope_theta=1234.0,
        d_ff=48,
        use_moe=True,
        num_experts=2,
        moe_top_k=1,
        moe_aux_coef=0.2,
    )
    torch.save(source.state_dict(), checkpoint)
    expected = _architecture(
        n_kv_heads=2,
        seq_len=64,
        rope_theta=1234.0,
        d_ff=48,
        use_moe=True,
        num_experts=2,
        moe_top_k=1,
        moe_aux_coef=0.2,
    )
    save_metadata_sidecar(
        checkpoint,
        {**expected, "tokenizer_sha256": sha256_file(tokenizer)},
    )

    with load_checkpoint_consumer_bundle(
        checkpoint,
        tokenizer,
        {field: None for field in expected},
    ) as bundle:
        assert dict(bundle.architecture) == expected
        rebuilt = TinyLanguageModel(vocab_size=64, **expected)
        rebuilt.load_state_dict(bundle.state)

    assert rebuilt.rope_theta == 1234.0
    assert rebuilt.n_kv_heads == 2
    assert rebuilt.d_ff == 48
    assert rebuilt.moe_aux_coef == 0.2


def test_legacy_shape_fields_infer_but_noninferable_fields_require_explicit(
        tmp_path):
    checkpoint = tmp_path / "legacy.pt"
    model = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2,
        n_kv_heads=2, seq_len=64, d_ff=48)
    state = model.state_dict()
    torch.save(state, checkpoint)
    requested = {
        **_architecture(n_kv_heads=None, seq_len=64, d_ff=None),
        "rope_theta": None,
        "use_mla": None,
        "moe_aux_coef": None,
    }
    with pytest.raises(CheckpointMetadataError, match="--rope-theta is required"):
        resolve_checkpoint_architecture(
            checkpoint, requested, prevalidated_run_config=None,
            preloaded_state=state)

    requested.update({"rope_theta": 10000.0, "moe_aux_coef": 0.01})
    resolved = resolve_checkpoint_architecture(
        checkpoint, requested, prevalidated_run_config=None,
        preloaded_state=state)
    assert resolved["n_kv_heads"] == 2
    assert resolved["d_ff"] == 48
    assert resolved["use_mla"] is False


def test_architecture_run_config_overwrites_stale_preserved_semantics():
    architecture = _architecture(rope_theta=10000.0, moe_aux_coef=0.01)
    propagated = architecture_run_config(
        architecture,
        source_run_config={"rope_theta": 1234.0, "moe_aux_coef": 0.2},
    )
    assert propagated["rope_theta"] == 10000.0
    assert propagated["moe_aux_coef"] == 0.01
    assert propagated[MODEL_CONFIG_VERSION_FIELD] == MODEL_CONFIG_VERSION

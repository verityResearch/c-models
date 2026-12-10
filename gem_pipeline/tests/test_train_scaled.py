"""train_scaled.build_batches per-batch-gradient guard (codex MED 3).

When alpha_diff>0, rows must be shuffled (seeded, deterministic) before batching so a difficulty-sorted corpus
doesn't collapse the per-batch DRO gradient. alpha_diff=0 stays byte-identical (source order) unless a paired
A/B caller explicitly asks for the same seeded pre-shuffle on both arms.
"""
import os
import inspect
import random
import sys
from copy import deepcopy
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest
import torch

from _sparse_checkpoint_fixture import sparse_checkpoint_load_warning

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # gem_pipeline/
import checkpoint_metadata as checkpoint_metadata_module  # noqa: E402
from train_scaled import (  # noqa: E402
    _assert_published_checkpoint_sha256,
    _atomic_torch_save_pair_with_sha256,
    _atomic_torch_save_with_sha256,
    build_batches, _assert_corpus_gradient, _hard_bucket_early_stop_state,
    _parse_seq_len_buckets, _replay_row_order,
    _run_config_for_state, _assert_training_state_compatible,
    _assert_saved_input_fingerprints, _assert_warm_start_compatible,
    _sha256_file, _validate_checkpoint_mode,
    _refuse_missing_resume_checkpoint,
    _restore_hard_bucket_early_stop_state, _restore_numpy_random_state,
    _save_training_state, _training_state_path, LazySFTBatches,
    _move_sft_batch_with_device_cache, _with_precomputed_sft_groups,
    _validated_experiment_provenance,
)
from main import (  # noqa: E402
    HardBucketEarlyStop,
    IGNORE_INDEX,
    ReasoningModelTrainer,
    SFTBatch,
    TinyLanguageModel,
)
from tokenizer import ReasoningTokenizer  # noqa: E402
from checkpoint_metadata import (  # noqa: E402
    ARCHITECTURE_FIELDS,
    CheckpointMetadataError,
    CheckpointParentLineage,
    MODEL_CONFIG_VERSION,
    MODEL_CONFIG_VERSION_FIELD,
    MODEL_STATE_FINITE_SCAN_CHUNK_ELEMENTS,
    SEQUENTIAL_CHECKPOINT_STAGES,
    save_metadata_sidecar,
    snapshot_checkpoint_bundle,
    validate_checkpoint_model_state_values,
)
from checkpoint_sidecar_validation import (  # noqa: E402
    validate_stage_sidecar_payload,
)
from milestone1_observation import (  # noqa: E402
    MILESTONE1_OBSERVATION_FIELD,
    MILESTONE1_OBSERVATION_SHA256_FIELD,
    canonical_json_sha256,
    finalize_milestone1_stage_observation,
    normalize_milestone1_update,
    prepare_milestone1_stage_observation,
)


def test_numpy_seed_expansion_preserves_low_stream_and_high_word(monkeypatch):
    import train_scaled

    calls = []

    class FakeRandom:
        @staticmethod
        def seed(value):
            calls.append(value)

    class FakeNumpy:
        random = FakeRandom()

    monkeypatch.setattr(train_scaled, "_numpy_module", lambda: FakeNumpy())

    train_scaled._seed_numpy(7)
    train_scaled._seed_numpy(2**32)
    train_scaled._seed_numpy(2**64 - 1)

    assert calls == [7, [0, 1], [2**32 - 1, 2**32 - 1]]


def _snapshot_sidecar(checkpoint, *, trust=False):
    with snapshot_checkpoint_bundle(
            checkpoint, trust_sidecar=trust) as snapshot:
        return (
            None if snapshot.sidecar_payload is None
            else dict(snapshot.sidecar_payload)
        )


def _snapshot_pair(checkpoint, *, trust=False):
    with snapshot_checkpoint_bundle(
            checkpoint, trust_sidecar=trust) as snapshot:
        sidecar = (
            None if snapshot.sidecar_payload is None
            else dict(snapshot.sidecar_payload)
        )
        with snapshot.open_checkpoint() as handle:
            model_state = torch.load(
                handle, map_location="cpu", weights_only=True)
        return sidecar, model_state


class _FakeTrainer:
    def load_jsonl_pairs_with_difficulty(self, path):
        return [(f"t{i}", f"p{i}", i / 100.0) for i in range(100)]   # SORTED by difficulty

    def make_sft_batch(self, texts, seq_len=None, prompts=None, difficulties=None):
        return list(texts)


class _SFTBatchTrainer:
    def load_jsonl_pairs_with_difficulty(self, path):
        return [("txt", "prompt", 0.0)]

    def make_sft_batch(self, texts, seq_len=None, prompts=None, difficulties=None):
        input_ids = torch.tensor([[1, 2, 3, 0]])
        labels = torch.tensor([[IGNORE_INDEX, 2, 3, IGNORE_INDEX]])
        attention_mask = input_ids.ne(0)
        token_importance = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        return SFTBatch(input_ids, labels, attention_mask, token_importance)


class _CountingBatchTrainer(_FakeTrainer):
    def __init__(self):
        self.calls = 0

    def make_sft_batch(self, texts, seq_len=None, prompts=None, difficulties=None):
        self.calls += 1
        return list(texts)


class _CountingMoveTrainer:
    def __init__(self):
        self.calls = 0

    def _move_sft_batch(self, batch):
        self.calls += 1
        return f"moved:{batch}"


class _RowBatchCountingTrainer:
    def __init__(self):
        self.calls = 0

    def make_sft_batch(self, texts, seq_len=None, prompts=None, difficulties=None):
        self.calls += 1
        rows = []
        labels = []
        masks = []
        importance = []
        dox = []
        for text in texts:
            value = int(text.removeprefix("t"))
            ids = torch.tensor([value + 1, value + 2, 0, 0])
            rows.append(ids)
            labels.append(ids.masked_fill(ids.eq(0), IGNORE_INDEX))
            masks.append(ids.ne(0))
            importance.append(torch.tensor([0.0, 1.0, 0.0, 0.0]))
            dox.append(torch.tensor([False, True, False, False]))
        difficulty = None
        if difficulties is not None:
            difficulty = torch.tensor(list(difficulties), dtype=torch.float)
        return SFTBatch(
            torch.stack(rows),
            torch.stack(labels),
            torch.stack(masks),
            torch.stack(importance),
            doxastele_mask=torch.stack(dox),
            difficulty=difficulty,
        )


class _LengthTokenizer:
    def encode(self, text):
        if not text.startswith("len"):
            return [1]
        return list(range(int(text.removeprefix("len"))))


class _CountingLengthTokenizer(_LengthTokenizer):
    def __init__(self):
        self.calls = 0

    def encode(self, text):
        self.calls += 1
        return super().encode(text)


class _BatchCountingLengthTokenizer(_CountingLengthTokenizer):
    def __init__(self):
        super().__init__()
        self.batch_calls = []

    def encode_batch(self, texts):
        texts = list(texts)
        self.batch_calls.append(texts)
        return [
            list(range(int(text.removeprefix("len"))))
            if text.startswith("len") else [1]
            for text in texts
        ]


class _BucketRecordingTrainer:
    def __init__(self):
        self.calls = []
        self.tokenizer = _LengthTokenizer()

    def load_jsonl_pairs_with_difficulty(self, path):
        return [
            ("len2", "p0", 0.0),
            ("len3", "p1", 0.1),
            ("len5", "p2", 0.2),
            ("len6", "p3", 0.3),
        ]

    def make_sft_batch(self, texts, seq_len=None, prompts=None, difficulties=None):
        self.calls.append({
            "texts": list(texts),
            "seq_len": seq_len,
            "difficulties": None if difficulties is None else list(difficulties),
        })
        return list(texts)


class _UnsafeLegacyState:
    pass


def test_parse_seq_len_buckets_sorts_and_dedupes():
    assert _parse_seq_len_buckets(None) is None
    assert _parse_seq_len_buckets("") is None
    assert _parse_seq_len_buckets("8,4,8") == (4, 8)


@pytest.mark.parametrize("value", ["4", "0,8", "4,nope", "4,-8"])
def test_parse_seq_len_buckets_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        _parse_seq_len_buckets(value)


@pytest.mark.parametrize("seq_len", [1, 0, -1])
def test_run_rejects_seq_len_without_causal_target_pair(tmp_path, seq_len):
    import train_scaled

    with pytest.raises(ValueError, match=r"seq_len must be an integer >= 2"):
        train_scaled.run(
            str(tmp_path / "dataset.json"),
            str(tmp_path / "rows.jsonl"),
            str(tmp_path / "tokenizer.json"),
            str(tmp_path / "checkpoint.pt"),
            epochs=0,
            seq_len=seq_len,
        )


def test_run_rejects_mutually_exclusive_row_caches_at_entry(monkeypatch):
    import train_scaled

    def should_not_reach_seq_len_validation(_seq_len):
        raise AssertionError("run continued past cache-mode validation")

    monkeypatch.setattr(
        train_scaled,
        "_validate_training_seq_len",
        should_not_reach_seq_len_validation,
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_scaled.run(
            "missing-dataset.json",
            "missing-rows.jsonl",
            "missing-tokenizer.json",
            "missing-checkpoint.pt",
            row_token_cache=True,
            doxastele_mask_cache=True,
        )


def test_seq_len_bucket_one_is_rejected_before_batch_materialization():
    with pytest.raises(ValueError, match=r"buckets must be at least 2"):
        LazySFTBatches(
            _BucketRecordingTrainer(),
            [("len1", "p", 0.0)],
            seq_len=8,
            batch_size=1,
            alpha_diff=0.0,
            num_groups=4,
            seq_len_buckets=(1, 8),
        )


def test_lazy_sft_batches_groups_rows_by_seq_len_bucket():
    trainer = _BucketRecordingTrainer()
    batches, n = build_batches(
        trainer,
        "x",
        seq_len=8,
        batch_size=2,
        seq_len_buckets=(4, 8),
    )

    assert n == 4
    assert len(batches) == 2
    assert batches.seq_len_buckets == (4, 8)
    assert batches[0] == ["len2", "len3"]
    assert batches[1] == ["len5", "len6"]
    assert trainer.calls == [
        {"texts": ["len2", "len3"], "seq_len": 4, "difficulties": None},
        {"texts": ["len5", "len6"], "seq_len": 8, "difficulties": None},
    ]


def test_lazy_sft_batches_bucket_preflight_refuses_uncovered_rows():
    trainer = _BucketRecordingTrainer()
    batches = LazySFTBatches(
        trainer,
        [("len8", "p", 0.0)],
        seq_len=8,
        batch_size=1,
        alpha_diff=0.0,
        num_groups=4,
        seq_len_buckets=(4, 8),
    )

    with pytest.raises(RuntimeError, match="SFT truncation REFUSED"):
        batches.preflight_truncation()


def test_lazy_sft_batches_bucket_preflight_reuses_stored_lengths():
    trainer = _BucketRecordingTrainer()
    trainer.tokenizer = _CountingLengthTokenizer()
    batches = LazySFTBatches(
        trainer,
        [("len2", "p0", 0.0), ("len3", "p1", 0.1)],
        seq_len=8,
        batch_size=1,
        alpha_diff=0.0,
        num_groups=4,
        seq_len_buckets=(4, 8),
    )
    init_encode_calls = trainer.tokenizer.calls

    batches.preflight_truncation()

    assert init_encode_calls == 2
    assert trainer.tokenizer.calls == init_encode_calls


def test_lazy_sft_batches_fixed_preflight_uses_bounded_native_batches():
    trainer = _BucketRecordingTrainer()
    trainer.tokenizer = _BatchCountingLengthTokenizer()
    rows = [("len2", f"p{i}", 0.0) for i in range(512)]
    rows.append(("len8", "overlong", 0.0))
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=8,
        batch_size=4,
        alpha_diff=0.0,
        num_groups=4,
    )

    assert batches.preflight_truncation(allow_truncation=True) == 1
    assert trainer.tokenizer.calls == 0
    assert [len(chunk) for chunk in trainer.tokenizer.batch_calls] == [256, 256, 1]


def test_lazy_sft_batches_fixed_preflight_rejects_batch_cardinality_drift():
    trainer = _BucketRecordingTrainer()
    trainer.tokenizer = _BatchCountingLengthTokenizer()
    trainer.tokenizer.encode_batch = lambda texts: [[]]
    batches = LazySFTBatches(
        trainer,
        [("len2", "p0", 0.0), ("len2", "p1", 0.0)],
        seq_len=8,
        batch_size=2,
        alpha_diff=0.0,
        num_groups=4,
    )

    with pytest.raises(ValueError, match="batch cardinality mismatch"):
        batches.preflight_truncation()


def test_lazy_sft_batches_fixed_preflight_bounds_malformed_batch_output():
    trainer = _BucketRecordingTrainer()
    trainer.tokenizer = _BatchCountingLengthTokenizer()
    yielded = 0

    def runaway(_texts):
        nonlocal yielded
        for _ in range(10_000):
            yielded += 1
            yield []

    trainer.tokenizer.encode_batch = runaway
    batches = LazySFTBatches(
        trainer,
        [("len2", "p0", 0.0), ("len2", "p1", 0.0)],
        seq_len=8,
        batch_size=2,
        alpha_diff=0.0,
        num_groups=4,
    )

    with pytest.raises(ValueError, match="batch cardinality mismatch"):
        batches.preflight_truncation()
    assert yielded == 3


def _identity_files(tmp_path):
    jsonl = tmp_path / "data.jsonl"
    tokenizer = tmp_path / "tok.json"
    jsonl.write_text('{"text":"sample"}\n', encoding="utf-8")
    tokenizer.write_text('{"model":"tokenizer"}', encoding="utf-8")
    return str(jsonl), str(tokenizer)


def test_run_config_binds_response_mask_version(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)
    config = _run_config_for_state(
        jsonl, tokenizer, 1, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        seq_len_buckets=(4, 8),
    )
    assert config["response_mask_version"] == "full-text-offsets-v1"
    legacy = dict(config)
    del legacy["response_mask_version"]
    with pytest.raises(RuntimeError, match="response_mask_version"):
        _assert_training_state_compatible({"run_config": legacy}, config, "legacy.pt")
    _assert_training_state_compatible({"run_config": config}, config, "current.pt")


def test_run_config_records_seq_len_buckets_for_resume_guard(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)
    config = _run_config_for_state(
        jsonl, tokenizer, 1, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        seq_len_buckets=(4, 8),
    )

    assert config["stage"] == "milestone1"
    assert config["seq_len_buckets"] == [4, 8]
    with pytest.raises(RuntimeError, match="run_config mismatch"):
        _assert_training_state_compatible(
            {"run_config": {**config, "seq_len_buckets": None}},
            config,
            "model.train_state.pt",
        )


def test_run_config_records_pre_shuffle_rows_for_resume_guard(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)
    config = _run_config_for_state(
        jsonl, tokenizer, 1, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        pre_shuffle_rows=True,
    )

    assert config["pre_shuffle_rows"] is True
    with pytest.raises(RuntimeError, match="run_config mismatch"):
        _assert_training_state_compatible(
            {"run_config": {**config, "pre_shuffle_rows": False}},
            config,
            "model.train_state.pt",
        )


def test_run_config_guards_deterministic_algorithm_mode(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)
    config = _run_config_for_state(
        jsonl, tokenizer, 1, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        deterministic_algorithms=True,
    )

    assert config["deterministic_algorithms"] is True
    with pytest.raises(RuntimeError, match="deterministic_algorithms"):
        _assert_training_state_compatible(
            {"run_config": {**config, "deterministic_algorithms": False}},
            config,
            "model.train_state.pt",
        )


def test_experiment_provenance_requires_canonical_finite_json():
    provenance = {
        "kind": "checkpoint_mutation_ab_arm",
        "source_revision": "a" * 40,
        "seed": 3,
        "nested": {"deterministic": True},
    }
    clean = _validated_experiment_provenance(provenance)
    assert clean == provenance
    assert clean is not provenance

    with pytest.raises(ValueError, match="finite JSON"):
        _validated_experiment_provenance({"value": float("nan")})
    with pytest.raises(ValueError, match="canonical JSON value types"):
        _validated_experiment_provenance({"value": (1, 2)})
    with pytest.raises(ValueError, match="non-empty mapping"):
        _validated_experiment_provenance({})


def test_run_config_allows_missing_pre_shuffle_rows_for_legacy_default(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)
    config = _run_config_for_state(
        jsonl, tokenizer, 1, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        pre_shuffle_rows=False,
    )
    legacy_config = dict(config)
    legacy_config.pop("pre_shuffle_rows")

    _assert_training_state_compatible(
        {"run_config": legacy_config},
        config,
        "model.train_state.pt",
    )


def test_converted_fresh_run_can_resume_without_reconverting(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)
    saved = _run_config_for_state(
        jsonl, tokenizer, 2, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, False, 0.0, 7, "cpu",
        vocab_size=32,
    )
    safe_resume = dict(saved)
    safe_resume["prebuilt_jsonl"] = True

    _assert_saved_input_fingerprints(
        {"run_config": saved}, jsonl, tokenizer,
        str(tmp_path / "model.train_state.pt"),
    )
    _assert_training_state_compatible(
        {"run_config": saved}, safe_resume,
        str(tmp_path / "model.train_state.pt"),
    )


def test_run_config_binds_jsonl_and_tokenizer_contents(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)
    config = _run_config_for_state(
        jsonl, tokenizer, 1, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        vocab_size=32,
    )

    assert config["jsonl_sha256"] == _sha256_file(jsonl)
    assert config["tokenizer_sha256"] == _sha256_file(tokenizer)
    assert config["vocab_size"] == 32


def test_fresh_run_binds_loaded_rows_and_tokenizer_to_recorded_digests(
        tmp_path, monkeypatch):
    import hashlib
    import json
    import train_scaled

    jsonl_path = tmp_path / "data.jsonl"
    jsonl_replacement = tmp_path / "data-replacement.jsonl"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_replacement = tmp_path / "tokenizer-replacement.json"
    row_a = {
        "instruction": "question A",
        "response": "<thought>proof A</thought>answer A",
    }
    row_b = {
        "instruction": "question B",
        "response": "<thought>proof B</thought>answer B",
    }
    jsonl_a = (json.dumps(row_a) + "\n").encode()
    jsonl_b = (json.dumps(row_b) + "\n").encode()
    tokenizer_a = b"tokenizer-A"
    tokenizer_b = b"tokenizer-B"
    jsonl_path.write_bytes(jsonl_a)
    jsonl_replacement.write_bytes(jsonl_b)
    tokenizer_path.write_bytes(tokenizer_a)
    tokenizer_replacement.write_bytes(tokenizer_b)

    class FakeTokenizer:
        vocab_size = 16

        def __init__(self, payload):
            self.payload = bytes(payload)

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.0]))

    class FakeTrainer:
        def __init__(self):
            self.model = FakeModel()
            self.device = torch.device("cpu")
            self.tokenizer = None
            self.loaded_rows = []
            self.load_calls = 0

        def load_jsonl_pairs_with_difficulty(self, source):
            self.load_calls += 1
            item = json.loads(source.read())
            self.loaded_rows = [(
                f"{item['instruction']}\n{item['response']}",
                item["instruction"],
                None,
            )]
            return self.loaded_rows

        def make_sft_batch(
                self, texts, seq_len=None, prompts=None, difficulties=None):
            return list(texts)

    trainer = FakeTrainer()
    captured = {}
    original_run_config = train_scaled._run_config_for_state

    def replace_paths_before_config(*args, **kwargs):
        os.replace(jsonl_replacement, jsonl_path)
        os.replace(tokenizer_replacement, tokenizer_path)
        config = original_run_config(*args, **kwargs)
        captured["run_config"] = config
        return config

    def tokenizer_from_bytes(payload, **_kwargs):
        tokenizer = FakeTokenizer(payload)
        captured["tokenizer"] = tokenizer
        return tokenizer

    monkeypatch.setattr(
        train_scaled.ReasoningTokenizer, "from_bytes", tokenizer_from_bytes)
    monkeypatch.setattr(
        train_scaled, "create_train_from_scratch_trainer",
        lambda *args, **kwargs: trainer)
    monkeypatch.setattr(
        train_scaled, "_run_config_for_state", replace_paths_before_config)

    train_scaled.run(
        "unused.json",
        str(jsonl_path),
        str(tokenizer_path),
        str(tmp_path / "model.pt"),
        epochs=0,
        batch_size=1,
        seq_len=8,
        d_model=16,
        num_heads=4,
        n_layers=1,
        prebuilt_jsonl=True,
        device="cpu",
    )

    assert captured["run_config"]["jsonl_sha256"] == hashlib.sha256(
        jsonl_a).hexdigest()
    assert captured["run_config"]["tokenizer_sha256"] == hashlib.sha256(
        tokenizer_a).hexdigest()
    assert trainer.loaded_rows == [(
        "question A\n<thought>proof A</thought>answer A",
        "question A",
        None,
    )]
    assert trainer.load_calls == 1
    assert captured["tokenizer"].payload == tokenizer_a
    assert jsonl_path.read_bytes() == jsonl_b
    assert tokenizer_path.read_bytes() == tokenizer_b


@pytest.mark.parametrize("mutable_input", ["jsonl", "tokenizer"])
def test_resume_fingerprint_rejects_same_path_content_replacement(
        tmp_path, mutable_input):
    jsonl, tokenizer = _identity_files(tmp_path)
    config = _run_config_for_state(
        jsonl, tokenizer, 1, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        vocab_size=32,
    )
    path = jsonl if mutable_input == "jsonl" else tokenizer
    with open(path, "ab") as handle:
        handle.write(b"\nchanged-in-place")

    with pytest.raises(RuntimeError, match=f"{mutable_input}_sha256 mismatch"):
        _assert_saved_input_fingerprints(
            {"run_config": config}, jsonl, tokenizer,
            str(tmp_path / "model.train_state.pt"),
        )


def test_resume_rejects_legacy_path_only_run_config(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)

    with pytest.raises(RuntimeError, match="legacy path-only"):
        _assert_saved_input_fingerprints(
            {"run_config": {"jsonl": jsonl, "tokenizer": tokenizer}},
            jsonl, tokenizer, str(tmp_path / "legacy.train_state.pt"),
        )


def test_resume_rejects_mutating_preflight_modes(tmp_path):
    _, tokenizer = _identity_files(tmp_path)
    checkpoint = str(tmp_path / "out.pt")

    with pytest.raises(ValueError, match="cannot rebuild"):
        _validate_checkpoint_mode(
            checkpoint, tokenizer, resume=True, rebuild_tokenizer=True,
            prebuilt_jsonl=True)
    with pytest.raises(ValueError, match="requires --prebuilt-jsonl"):
        _validate_checkpoint_mode(
            checkpoint, tokenizer, resume=True, rebuild_tokenizer=False,
            prebuilt_jsonl=False)


def test_rebuild_tokenizer_requires_absent_destination(tmp_path):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="absent/new tokenizer path"):
        _validate_checkpoint_mode(
            str(tmp_path / "out.pt"),
            str(tokenizer),
            rebuild_tokenizer=True,
            prebuilt_jsonl=True,
        )


def test_resume_requires_complete_checkpoint_and_sidecar_pair(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights-only")

    with pytest.raises(SystemExit, match="complete checkpoint/training-state pair"):
        _refuse_missing_resume_checkpoint(str(checkpoint), resume=True)


def test_warm_start_allows_new_corpus_but_rejects_tokenizer_change(tmp_path):
    jsonl, tokenizer = _identity_files(tmp_path)
    saved = _run_config_for_state(
        jsonl, tokenizer, 1, 2, 8, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu", vocab_size=32)
    current = dict(saved)
    current["jsonl"] = "/different/corpus.jsonl"
    current["jsonl_sha256"] = "f" * 64

    _assert_warm_start_compatible(
        {"run_config": saved}, current, "source.train_state.pt")

    current["tokenizer_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="tokenizer mismatch"):
        _assert_warm_start_compatible(
            {"run_config": saved}, current, "source.train_state.pt")


def test_build_batches_source_order_when_no_dro():
    b, _ = build_batches(_FakeTrainer(), "x", 8, 10, alpha_diff=0.0, seed=0)
    assert b[0] == [f"t{i}" for i in range(10)]                      # unshuffled (byte-identical path)


def test_build_batches_shuffles_rows_when_dro_active():
    b, _ = build_batches(_FakeTrainer(), "x", 8, 10, alpha_diff=0.5, seed=0)
    assert b[0] != [f"t{i}" for i in range(10)]                      # shuffled -> first batch is NOT rows 0-9
    # deterministic: same seed -> same shuffle (paired-arm reproducibility)
    b2, _ = build_batches(_FakeTrainer(), "x", 8, 10, alpha_diff=0.5, seed=0)
    assert b[0] == b2[0]
    # different seed -> different order
    b3, _ = build_batches(_FakeTrainer(), "x", 8, 10, alpha_diff=0.5, seed=1)
    assert b[0] != b3[0]


def test_build_batches_forced_pre_shuffle_pairs_baseline_and_treatment():
    baseline, _ = build_batches(
        _FakeTrainer(), "x", 8, 10,
        alpha_diff=0.0,
        seed=7,
        pre_shuffle_rows=True,
    )
    treatment, _ = build_batches(
        _FakeTrainer(), "x", 8, 10,
        alpha_diff=0.5,
        seed=7,
        pre_shuffle_rows=True,
    )

    assert baseline[0] != [f"t{i}" for i in range(10)]
    assert baseline[0] == treatment[0]


def test_build_batches_defers_batch_materialization_until_batch_access():
    trainer = _CountingBatchTrainer()

    batches, n = build_batches(trainer, "x", 8, 10, alpha_diff=0.0, seed=0)

    assert n == 100
    assert len(batches) == 10
    assert trainer.calls == 0
    assert batches[0] == [f"t{i}" for i in range(10)]
    assert trainer.calls == 1


def test_build_batches_precomputes_sft_group_ids():
    batches, _ = build_batches(_SFTBatchTrainer(), "x", 4, 1, num_groups=4)

    group_ids = batches[0].group_ids

    assert group_ids is not None
    assert group_ids.shape == batches[0].labels.shape
    assert group_ids.tolist() == [[-1, 3, 0, -1]]


def test_lazy_sft_batches_spools_rows_instead_of_retaining_list():
    batches, _ = build_batches(_FakeTrainer(), "x", 8, 10, alpha_diff=0.0, seed=0)

    assert not hasattr(batches, "rows")
    assert len(batches) == 10
    assert batches[0] == [f"t{i}" for i in range(10)]


def test_lazy_sft_batches_cache_is_bounded_and_evicts_old_batches():
    trainer = _CountingBatchTrainer()
    batches = LazySFTBatches(
        trainer,
        [(f"t{i}", f"p{i}", i / 100.0) for i in range(30)],
        seq_len=8,
        batch_size=10,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=2,
    )

    assert batches[0] == [f"t{i}" for i in range(10)]
    assert batches[1] == [f"t{i}" for i in range(10, 20)]
    assert batches[2] == [f"t{i}" for i in range(20, 30)]
    assert len(batches._cache) <= 2
    assert batches[0] == [f"t{i}" for i in range(10)]
    assert trainer.calls == 4


def test_lazy_sft_batches_row_token_cache_reuses_rows_without_batch_cache():
    trainer = _RowBatchCountingTrainer()
    batches = LazySFTBatches(
        trainer,
        [(f"t{i}", f"p{i}", i / 10.0) for i in range(4)],
        seq_len=4,
        batch_size=2,
        alpha_diff=0.5,
        num_groups=4,
        cache_size=0,
        row_token_cache=True,
    )

    first = batches[0]
    second = batches[0]

    assert trainer.calls == 2
    assert first.input_ids.tolist() == second.input_ids.tolist()
    assert first.difficulty.tolist() == pytest.approx([0.0, 0.1])
    assert first.group_ids is not None


def test_lazy_sft_batches_row_token_cache_survives_row_shuffle():
    trainer = _RowBatchCountingTrainer()
    batches = LazySFTBatches(
        trainer,
        [(f"t{i}", f"p{i}", i / 10.0) for i in range(4)],
        seq_len=4,
        batch_size=2,
        alpha_diff=0.5,
        num_groups=4,
        cache_size=0,
        row_token_cache=True,
    )

    _ = batches[0]
    _ = batches[1]
    assert trainer.calls == 4

    batches.shuffle_rows(random.Random(0))
    _ = batches[0]
    _ = batches[1]

    assert trainer.calls == 4


def _production_row_cache_trainer():
    tokenizer = ReasoningTokenizer.train(
        [
            "q0\n<citation>ISO C11</citation> answer zero",
            "q1\nplain answer one",
            "q2\nSEI CERT MEM35-C answer two",
            "q3\nUnicode café answer three",
        ] * 20,
        vocab_size=512,
    )
    model = TinyLanguageModel(
        vocab_size=tokenizer.vocab_size,
        d_model=16,
        num_heads=4,
        n_layers=1,
        seq_len=32,
    )
    return ReasoningModelTrainer(
        model, tokenizer=tokenizer, device=torch.device("cpu"))


def _assert_sft_batches_equal(actual, expected):
    for field in (
        "input_ids",
        "labels",
        "attention_mask",
        "token_importance",
        "group_ids",
        "doxastele_mask",
        "difficulty",
    ):
        actual_value = getattr(actual, field)
        expected_value = getattr(expected, field)
        if actual_value is None or expected_value is None:
            assert actual_value is None and expected_value is None, field
        else:
            assert torch.equal(actual_value, expected_value), field


def test_production_row_token_cache_bulk_fills_exact_batch_views(monkeypatch):
    trainer = _production_row_cache_trainer()
    rows = [
        ("q0\n<citation>ISO C11</citation> answer zero", "q0", 0.1),
        ("q1\nplain answer one", "q1", 0.2),
        ("q2\nSEI CERT MEM35-C answer two", "q2", 0.3),
        ("q3\nUnicode café answer three", "q3", 0.4),
    ]
    expected = trainer.make_sft_batch(
        [row[0] for row in rows],
        seq_len=32,
        prompts=[row[1] for row in rows],
        difficulties=[row[2] for row in rows],
    )
    expected = _with_precomputed_sft_groups(expected, 4)
    calls = []
    real_make_sft_batch = trainer.make_sft_batch

    def counting_make_sft_batch(texts, **kwargs):
        calls.append(len(texts))
        return real_make_sft_batch(texts, **kwargs)

    monkeypatch.setattr(trainer, "make_sft_batch", counting_make_sft_batch)
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=32,
        batch_size=4,
        alpha_diff=0.5,
        num_groups=4,
        cache_size=0,
        row_token_cache=True,
    )

    actual = batches[0]

    _assert_sft_batches_equal(actual, expected)
    assert calls == [4]
    assert len(batches._row_batch_cache) == 4
    cached_inputs = [
        batches._row_batch_cache[(row_index, 32)].input_ids
        for row_index in range(4)
    ]
    assert all(tensor._base is not None for tensor in cached_inputs)
    assert len({
        tensor.untyped_storage().data_ptr() for tensor in cached_inputs
    }) == 1

    batches.shuffle_rows(random.Random(17))
    for batch_index in range(len(batches)):
        _ = batches[batch_index]
    assert calls == [4]


def test_production_row_token_cache_bulk_fills_only_partial_misses(monkeypatch):
    trainer = _production_row_cache_trainer()
    rows = [
        ("q0\n<citation>ISO C11</citation> answer zero", "q0", None),
        ("q1\nplain answer one", "q1", None),
        ("q2\nSEI CERT MEM35-C answer two", "q2", None),
        ("q3\nUnicode café answer three", "q3", None),
    ]
    calls = []
    real_make_sft_batch = trainer.make_sft_batch

    def counting_make_sft_batch(texts, **kwargs):
        calls.append(len(texts))
        return real_make_sft_batch(texts, **kwargs)

    monkeypatch.setattr(trainer, "make_sft_batch", counting_make_sft_batch)
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=32,
        batch_size=4,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
        row_token_cache=True,
    )
    assert batches._cached_row_sft_batch(1, 32) is not None

    actual = batches[0]
    expected = real_make_sft_batch(
        [row[0] for row in rows],
        seq_len=32,
        prompts=[row[1] for row in rows],
    )
    expected = _with_precomputed_sft_groups(expected, 4)

    assert calls == [1, 3]
    _assert_sft_batches_equal(actual, expected)


def test_production_row_token_cache_bulk_fill_preserves_scalar_tokenizer_fallback():
    trainer = _production_row_cache_trainer()

    class EncodeOnlyTokenizer:
        def __init__(self, tokenizer):
            self._tokenizer = tokenizer

        def __getattr__(self, name):
            if name == "encode_batch":
                raise AttributeError(name)
            return getattr(self._tokenizer, name)

    trainer.tokenizer = EncodeOnlyTokenizer(trainer.tokenizer)
    rows = [
        ("q0\n<citation>ISO C11</citation> answer zero", "q0", None),
        ("q1\nplain answer one", "q1", None),
        ("q2\nSEI CERT MEM35-C answer two", "q2", None),
        ("q3\nUnicode café answer three", "q3", None),
    ]
    expected = trainer.make_sft_batch(
        [row[0] for row in rows],
        seq_len=32,
        prompts=[row[1] for row in rows],
    )
    expected = _with_precomputed_sft_groups(expected, 4)
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=32,
        batch_size=4,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
        row_token_cache=True,
    )

    _assert_sft_batches_equal(batches[0], expected)


def test_row_token_cache_keeps_overriding_trainer_scalar_semantics():
    class BatchRelativeTrainer(ReasoningModelTrainer):
        def __init__(self, base):
            super().__init__(
                base.model,
                tokenizer=base.tokenizer,
                device=torch.device("cpu"),
            )
            self.batch_sizes = []

        def make_sft_batch(self, texts, **kwargs):
            self.batch_sizes.append(len(texts))
            return super().make_sft_batch(texts, **kwargs)

    trainer = BatchRelativeTrainer(_production_row_cache_trainer())
    rows = [
        ("q0\n<citation>ISO C11</citation> answer zero", "q0", None),
        ("q1\nplain answer one", "q1", None),
        ("q2\nSEI CERT MEM35-C answer two", "q2", None),
        ("q3\nUnicode café answer three", "q3", None),
    ]
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=32,
        batch_size=4,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
        row_token_cache=True,
    )

    _ = batches[0]

    assert trainer.batch_sizes == [1, 1, 1, 1]


def test_production_row_token_cache_rejects_bad_bulk_leading_dimension(
        monkeypatch):
    trainer = _production_row_cache_trainer()
    rows = [
        ("q0\n<citation>ISO C11</citation> answer zero", "q0", None),
        ("q1\nplain answer one", "q1", None),
    ]
    real_make_sft_batch = trainer.make_sft_batch

    def malformed_make_sft_batch(texts, **kwargs):
        batch = real_make_sft_batch(texts, **kwargs)
        return SFTBatch(
            batch.input_ids[:1],
            batch.labels[:1],
            batch.attention_mask[:1],
            batch.token_importance[:1],
            group_ids=None,
            doxastele_mask=batch.doxastele_mask[:1],
            difficulty=None,
        )

    monkeypatch.setattr(trainer, "make_sft_batch", malformed_make_sft_batch)
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=32,
        batch_size=2,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
        row_token_cache=True,
    )

    with pytest.raises(ValueError, match="expected batch dimension 2"):
        _ = batches[0]


def test_compact_doxastele_cache_is_exact_across_shuffle_and_owned(monkeypatch):
    trainer = _production_row_cache_trainer()
    rows = [
        ("q0\n<citation>ISO C11</citation> answer zero", "q0", 0.1),
        ("q1\nplain answer one", "q1", 0.2),
        ("q2\nSEI CERT MEM35-C answer two", "q2", 0.3),
        ("q3\nUnicode café answer three", "q3", 0.4),
    ]
    calls = []
    real_make_sft_batch = trainer.make_sft_batch

    def counting_make_sft_batch(texts, **kwargs):
        calls.append(kwargs.get("_precomputed_doxastele_mask"))
        return real_make_sft_batch(texts, **kwargs)

    monkeypatch.setattr(trainer, "make_sft_batch", counting_make_sft_batch)
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=32,
        batch_size=4,
        alpha_diff=0.5,
        num_groups=4,
        cache_size=0,
        doxastele_mask_cache=True,
    )

    first = batches[0]
    assert calls == [None]
    assert batches.doxastele_cache_stats() == {
        "hit_rows": 0,
        "materialized_rows": len(rows),
        "entries": len(rows),
        "bytes": len(rows) * 32,
        "storages": 1,
    }
    assert len(batches._row_doxastele_mask_cache) == len(rows)
    cached_masks = list(batches._row_doxastele_mask_cache.values())
    assert len({
        mask.untyped_storage().data_ptr() for mask in cached_masks
    }) == 1
    assert sum({
        mask.untyped_storage().data_ptr(): mask.untyped_storage().nbytes()
        for mask in cached_masks
    }.values()) == len(rows) * 32
    assert cached_masks[0].untyped_storage().data_ptr() != (
        first.doxastele_mask.untyped_storage().data_ptr())

    # The first returned batch is caller-owned; mutating it cannot poison the
    # compact cache used by later shuffled epochs.
    first.doxastele_mask.zero_()
    batches.shuffle_rows(random.Random(17))
    actual = batches[0]
    assert torch.is_tensor(calls[-1])
    assert batches.doxastele_cache_stats() == {
        "hit_rows": len(rows),
        "materialized_rows": len(rows),
        "entries": len(rows),
        "bytes": len(rows) * 32,
        "storages": 1,
    }

    ordered_rows = [rows[index] for index in batches.row_order_state()]
    expected = real_make_sft_batch(
        [row[0] for row in ordered_rows],
        seq_len=32,
        prompts=[row[1] for row in ordered_rows],
        difficulties=[row[2] for row in ordered_rows],
    )
    expected = _with_precomputed_sft_groups(expected, 4)
    _assert_sft_batches_equal(actual, expected)

    batches.close()
    assert batches._row_doxastele_mask_cache == {}


@pytest.mark.parametrize(
    "bad_mask,match",
    [
        (torch.zeros((1, 32)), "dtype torch.bool"),
        (torch.zeros((2, 32), dtype=torch.bool), "shape/cardinality"),
    ],
)
def test_compact_doxastele_cache_rejects_corrupt_held_rows(bad_mask, match):
    trainer = _production_row_cache_trainer()
    rows = [
        ("q0\n<citation>ISO C11</citation> answer zero", "q0", None),
        ("q1\nplain answer one", "q1", None),
    ]
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=32,
        batch_size=2,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
        doxastele_mask_cache=True,
    )
    _ = batches[0]
    batches._row_doxastele_mask_cache[(0, 32)] = bad_mask

    with pytest.raises(ValueError, match=match):
        _ = batches[0]


def test_compact_doxastele_cache_never_overrides_custom_trainer_semantics():
    trainer = _RowBatchCountingTrainer()
    rows = [(f"t{i}", f"p{i}", None) for i in range(4)]
    batches = LazySFTBatches(
        trainer,
        rows,
        seq_len=4,
        batch_size=4,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
        doxastele_mask_cache=True,
    )

    _ = batches[0]
    batches.shuffle_rows(random.Random(3))
    _ = batches[0]

    assert trainer.calls == 2
    assert batches._row_doxastele_mask_cache == {}


def test_compact_doxastele_and_full_row_caches_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        LazySFTBatches(
            _RowBatchCountingTrainer(),
            [("t0", "p0", None)],
            seq_len=4,
            batch_size=1,
            alpha_diff=0.0,
            num_groups=4,
            row_token_cache=True,
            doxastele_mask_cache=True,
        )


def test_build_batches_threads_row_token_cache_flag():
    trainer = _FakeTrainer()

    batches, _ = build_batches(
        trainer,
        "x",
        seq_len=8,
        batch_size=10,
        row_token_cache=True,
    )

    assert batches.row_token_cache is True


def test_build_batches_threads_compact_doxastele_cache_flag():
    trainer = _FakeTrainer()

    batches, _ = build_batches(
        trainer,
        "x",
        seq_len=8,
        batch_size=10,
        doxastele_mask_cache=True,
    )

    assert batches.doxastele_mask_cache is True


def test_lazy_sft_batches_shuffle_rows_changes_composition_and_clears_cache():
    trainer = _CountingBatchTrainer()
    batches = LazySFTBatches(
        trainer,
        [(f"t{i}", f"p{i}", i / 100.0) for i in range(30)],
        seq_len=8,
        batch_size=10,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=2,
    )

    first = batches[0]
    assert trainer.calls == 1

    batches.shuffle_rows(random.Random(0))
    shuffled = batches[0]

    assert shuffled != first
    assert trainer.calls == 2


def test_lazy_sft_batches_resume_restores_cumulative_row_order():
    rows = [(f"t{i}", f"p{i}", i / 100.0) for i in range(40)]
    uninterrupted = LazySFTBatches(
        _CountingBatchTrainer(),
        rows,
        seq_len=8,
        batch_size=10,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
    )
    resumed = LazySFTBatches(
        _CountingBatchTrainer(),
        rows,
        seq_len=8,
        batch_size=10,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
    )
    rng_uninterrupted = random.Random(7)
    rng_resumed = random.Random(7)

    uninterrupted.shuffle_rows(rng_uninterrupted)
    resumed.restore_row_order(uninterrupted.row_order_state())
    rng_resumed.setstate(rng_uninterrupted.getstate())

    uninterrupted.shuffle_rows(rng_uninterrupted)
    resumed.shuffle_rows(rng_resumed)

    assert resumed.row_order_state() == uninterrupted.row_order_state()
    assert resumed[0] == uninterrupted[0]


def test_replay_row_order_matches_uninterrupted_epoch_shuffles():
    batches = LazySFTBatches(
        _CountingBatchTrainer(),
        [(f"t{i}", f"p{i}", i / 100.0) for i in range(40)],
        seq_len=8,
        batch_size=10,
        alpha_diff=0.0,
        num_groups=4,
        cache_size=0,
    )
    rng = random.Random(7)
    for _ in range(3):
        batches.shuffle_rows(rng)
        order = list(range(len(batches)))
        rng.shuffle(order)

    assert _replay_row_order(
        seed=7,
        completed_epochs=3,
        row_count=40,
        batch_count=len(batches),
    ) == batches.row_order_state()


def test_build_batches_threads_cache_size_to_lazy_batches():
    trainer = _CountingBatchTrainer()

    batches, _ = build_batches(
        trainer,
        "x",
        8,
        10,
        alpha_diff=0.0,
        seed=0,
        cache_size=3,
    )

    assert batches.cache_size == 3
    assert batches[0] == [f"t{i}" for i in range(10)]
    assert batches[1] == [f"t{i}" for i in range(10, 20)]
    assert batches[2] == [f"t{i}" for i in range(20, 30)]
    assert len(batches._cache) == 3


def test_device_batch_cache_reuses_moved_batches_by_index():
    trainer = _CountingMoveTrainer()
    cache = {}

    first = _move_sft_batch_with_device_cache(
        trainer, "batch0", batch_index=0, cache=cache, cache_size=2)
    second = _move_sft_batch_with_device_cache(
        trainer, "batch0", batch_index=0, cache=cache, cache_size=2)
    third = _move_sft_batch_with_device_cache(
        trainer, "batch1", batch_index=1, cache=cache, cache_size=2)

    assert first == "moved:batch0"
    assert second is first
    assert third == "moved:batch1"
    assert trainer.calls == 2


def test_device_batch_cache_is_bounded_and_can_be_disabled():
    trainer = _CountingMoveTrainer()
    cache = {}

    _move_sft_batch_with_device_cache(trainer, "batch0", batch_index=0, cache=cache, cache_size=1)
    _move_sft_batch_with_device_cache(trainer, "batch1", batch_index=1, cache=cache, cache_size=1)
    _move_sft_batch_with_device_cache(trainer, "batch0", batch_index=0, cache=cache, cache_size=1)
    _move_sft_batch_with_device_cache(trainer, "batch0", batch_index=0, cache=cache, cache_size=0)

    assert trainer.calls == 4
    assert list(cache) == [0]


def test_production_gradient_gate_refuses_degenerate_passes_gradient():
    """codex MED 4: the production trainer gates the corpus like the A/B does -- raise on a no-gradient corpus,
    pass on a real gradient (measured at the robust DRO grouping)."""
    with pytest.raises(RuntimeError):
        _assert_corpus_gradient([1.0] * 6000, min_bucket_count=32)            # constant -> N_eff 1.0 refuse
    rep = _assert_corpus_gradient([0.1, 0.5, 0.9] * 2000, min_bucket_count=32)  # real gradient -> pass
    assert rep["passed"] and rep["n_eff"] > 2.0


def test_alpha_diff_gradient_gate_reuses_loaded_difficulties(monkeypatch, tmp_path):
    import train_scaled

    captured = {}

    class FakeTokenizer:
        vocab_size = 16

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.0]))

    class FakeTrainer:
        def __init__(self):
            self.model = FakeModel()
            self.device = torch.device("cpu")
            self.load_calls = 0
            self.tokenizer = None

        def load_jsonl_pairs_with_difficulty(self, _path):
            self.load_calls += 1
            return [(f"text{i}", f"prompt{i}", d)
                    for i, d in enumerate([0.1, 0.4, 0.7, 0.9])]

        def make_sft_batch(self, texts, seq_len=None, prompts=None, difficulties=None):
            return list(texts)

        def trainable_parameters(self):
            return list(self.model.parameters())

    trainer = FakeTrainer()
    tokenizer_path = tmp_path / "tok.json"
    tokenizer_path.write_text("stub", encoding="utf-8")
    jsonl_path = tmp_path / "loaded-once.jsonl"
    jsonl_path.write_text(
        '{"instruction":"q",'
        '"response":"<thought>proof</thought>answer"}\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(train_scaled.ReasoningTokenizer, "from_bytes",
                        lambda _payload, **_kwargs: FakeTokenizer())
    monkeypatch.setattr(train_scaled, "create_train_from_scratch_trainer",
                        lambda *args, **kwargs: trainer)
    monkeypatch.setattr(train_scaled, "_alpha_diff_curriculum_unlocked",
                        lambda: True)

    def fake_corpus_gradient(difficulty_scalars, **kwargs):
        captured["difficulty_scalars"] = list(difficulty_scalars)
        return {"n_eff": 3.0, "populations": [1, 1, 1, 1]}

    monkeypatch.setattr(train_scaled, "_assert_corpus_gradient",
                        fake_corpus_gradient)

    train_scaled.run(
        "unused.json",
        str(jsonl_path),
        str(tokenizer_path),
        str(tmp_path / "out.pt"),
        epochs=0,
        batch_size=2,
        seq_len=8,
        prebuilt_jsonl=True,
        alpha_diff=0.5,
        overwrite=True,
    )

    assert trainer.load_calls == 1
    assert sorted(captured["difficulty_scalars"]) == [0.1, 0.4, 0.7, 0.9]


def test_main_passes_device_override(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--device", "mps",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["device"] == "mps"


def test_main_passes_mps_memory_logging_flag(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--log-mps-memory",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["log_mps_memory"] is True


def test_main_passes_mps_cache_and_determinism_flags(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--mps-empty-cache-after-checkpoint",
        "--deterministic-algorithms",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["mps_empty_cache_after_checkpoint"] is True
    assert captured["deterministic_algorithms"] is True


def test_main_passes_allow_truncation_flag(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--allow-truncation",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["allow_truncation"] is True


def test_main_passes_batch_cache_size(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--batch-cache-size", "3",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["batch_cache_size"] == 3


def test_main_defaults_batch_cache_off(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["batch_cache_size"] == 0


def test_main_passes_device_batch_cache_size(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--device-batch-cache-size", "1750",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["device_batch_cache_size"] == 1750


def test_main_passes_row_token_cache(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--row-token-cache",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["row_token_cache"] is True


def test_main_passes_compact_doxastele_mask_cache(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--doxastele-mask-cache",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["doxastele_mask_cache"] is True


def test_main_passes_seq_len_buckets(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--seq-len-buckets", "4,8",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["seq_len_buckets"] == (4, 8)


def test_main_passes_trust_training_state(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--resume",
        "--trust-training-state",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["trust_training_state"] is True


def test_main_passes_explicit_warm_start_checkpoint(monkeypatch):
    import train_scaled

    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(train_scaled, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "train_scaled.py",
        "--init-checkpoint", "source.pt",
        "--epochs", "1",
    ])

    train_scaled.main()

    assert captured["init_checkpoint_path"] == "source.pt"


def test_run_does_not_force_per_batch_loss_scalar_sync():
    import train_scaled

    source = inspect.getsource(train_scaled.run)

    assert "float(loss.detach())" not in source


def test_run_uses_causal_model_fast_path_for_right_padded_sft():
    import train_scaled

    source = inspect.getsource(train_scaled.run)

    assert "trainer.forward_logits(batch.input_ids, None)" in source


def test_run_uses_atomic_checkpoint_save_for_primary_model():
    import train_scaled

    source = inspect.getsource(train_scaled.run)

    assert source.count("_atomic_torch_save_pair_with_sha256(") == 2
    assert "checkpoint_sha256=checkpoint_sha256" in source
    assert source.count(
        "_checkpoint_pair_finalization_rollback("
    ) == 2
    assert source.count(
        "_assert_final_published_checkpoint_pair_matches("
    ) == 2
    assert "_assert_published_checkpoint_pair_matches_or_invalidate(" not in source
    assert source.count("sidecar_sha256=sidecar_sha256") == 2
    assert "_assert_published_checkpoint_sha256(" not in source
    assert "torch.save(trainer.model.state_dict(), checkpoint_path)" not in source


def test_run_preflights_lazy_batch_truncation_before_epoch_loop():
    import train_scaled

    source = inspect.getsource(train_scaled.run)

    assert "batches.preflight_truncation(" in source
    assert "for epoch in range(start_epoch, epochs):" in source
    assert source.index("batches.preflight_truncation(") < source.index(
        "for epoch in range(start_epoch, epochs):")


def test_run_uses_shared_canonical_scaled_warmup_derivation():
    import train_scaled

    source = inspect.getsource(train_scaled.run)

    assert "warmup = canonical_scaled_warmup_steps(total_steps)" in source


def test_training_state_path_replaces_checkpoint_suffix(tmp_path):
    assert _training_state_path(str(tmp_path / "model.pt")).endswith(
        "model.train_state.pt")


def test_training_state_roundtrip_preserves_optimizer_and_progress(tmp_path):
    np = pytest.importorskip("numpy")
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    x = torch.ones(1, 2)
    model(x).sum().backward()
    optimizer.step()
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    np.random.seed(123)
    expected_next = float(np.random.random())
    np.random.seed(123)

    state_path = _save_training_state(
        str(checkpoint),
        optimizer,
        completed_epochs=2,
        step=17,
        total_steps=99,
        warmup=10,
        run_config={"epochs": 5, "batch_size": 4},
        order=[3, 1, 2, 0],
        batch_rng_state=("sentinel",),
        row_order=[4, 3, 2, 1, 0],
        hard_bucket_early_stop_state={
            "best": 0.75,
            "epochs_without_improvement": 1,
            "patience": 2,
            "min_delta": 0.0,
        },
        checkpoint_sha256=_sha256_file(str(checkpoint)),
    )
    state, loaded_model_state = _snapshot_pair(str(checkpoint))

    assert state_path == _training_state_path(str(checkpoint))
    assert state["completed_epochs"] == 2
    assert state["step"] == 17
    assert state["total_steps"] == 99
    assert state["warmup"] == 10
    assert state["run_config"] == {"epochs": 5, "batch_size": 4}
    assert state["order"] == [3, 1, 2, 0]
    assert state["row_order"] == [4, 3, 2, 1, 0]
    assert state["hard_bucket_early_stop_state"] == {
        "best": 0.75,
        "epochs_without_improvement": 1,
        "patience": 2,
        "min_delta": 0.0,
    }
    assert state["batch_rng_state"] == ("sentinel",)
    assert "numpy_random_state" in state
    np.random.seed(999)
    _restore_numpy_random_state(state["numpy_random_state"])
    assert float(np.random.random()) == expected_next
    assert state["optimizer_state_dict"]["state"]
    assert state["training_state_format"] == 2
    assert state["checkpoint_sha256"] == _sha256_file(str(checkpoint))
    assert "model_state_dict" not in state
    assert loaded_model_state.keys() == model.state_dict().keys()
    assert os.path.exists(state_path)
    assert not os.path.exists(state_path + ".tmp")


def test_training_state_cannot_certify_replaced_published_checkpoint(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    checkpoint = tmp_path / "model.pt"
    replacement = tmp_path / "replacement.pt"
    _, published_digest = _atomic_torch_save_with_sha256(
        model.state_dict(), checkpoint)
    torch.save({"replacement": torch.ones(1)}, replacement)
    os.replace(replacement, checkpoint)

    state_path = _save_training_state(
        str(checkpoint),
        optimizer,
        completed_epochs=1,
        step=1,
        total_steps=1,
        warmup=0,
        run_config={"epochs": 1},
        order=[0],
        batch_rng_state=("sentinel",),
        checkpoint_sha256=published_digest,
    )

    with pytest.raises(
            CheckpointMetadataError,
            match="published checkpoint changed before metadata commit"):
        _assert_published_checkpoint_sha256(checkpoint, published_digest)
    raw_state = torch.load(state_path, map_location="cpu", weights_only=False)
    assert raw_state["checkpoint_sha256"] == published_digest
    assert raw_state["checkpoint_sha256"] != _sha256_file(str(checkpoint))
    with pytest.raises(
            CheckpointMetadataError,
            match="checkpoint SHA-256 mismatch"):
        _snapshot_pair(str(checkpoint))


def test_atomic_checkpoint_save_validates_exact_staged_bytes(tmp_path):
    checkpoint = tmp_path / "model.pt"
    state = {"weight": torch.tensor([1.0, 2.0])}
    observed = {}

    def validate_staged(handle):
        assert checkpoint.exists() is False
        observed["state"] = torch.load(
            handle, map_location="cpu", weights_only=True)

    _, digest = _atomic_torch_save_with_sha256(
        state,
        checkpoint,
        staged_validator=validate_staged,
    )

    assert torch.equal(observed["state"]["weight"], state["weight"])
    assert digest == _sha256_file(str(checkpoint))


def test_atomic_checkpoint_save_cleans_up_when_staged_validation_rejects(
        tmp_path):
    checkpoint = tmp_path / "model.pt"

    def reject_staged(_handle):
        raise ValueError("staged checkpoint rejected")

    with pytest.raises(ValueError, match="staged checkpoint rejected"):
        _atomic_torch_save_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            staged_validator=reject_staged,
        )

    assert checkpoint.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def _staged_model_config():
    return {
        "vocab_size": 64,
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 1,
        "n_kv_heads": 4,
        "seq_len": 32,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "reasoning_format": "thought-legacy",
        MODEL_CONFIG_VERSION_FIELD: MODEL_CONFIG_VERSION,
    }


def test_atomic_checkpoint_pair_stages_sidecar_before_live_exposure(tmp_path):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    observed = {}

    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        assert checkpoint.read_bytes() == b"prior-checkpoint"
        assert sidecar.read_bytes() == b"prior-sidecar"
        staged_sidecar = _training_state_path(staged_checkpoint)
        torch.save({
            "checkpoint_sha256": checkpoint_sha256,
            "kind": "staged-sidecar",
            "run_config": _staged_model_config(),
        }, staged_sidecar)
        observed["staged_checkpoint"] = staged_checkpoint
        return staged_sidecar

    published, digest, published_sidecar, sidecar_digest = (
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0, 2.0])},
            checkpoint,
            sidecar_writer=write_staged_sidecar,
        )
    )

    assert published == str(checkpoint)
    assert published_sidecar == str(sidecar)
    assert observed["staged_checkpoint"] != str(checkpoint)
    assert digest == _sha256_file(str(checkpoint))
    assert sidecar_digest == _sha256_file(str(sidecar))
    payload = torch.load(sidecar, map_location="cpu", weights_only=True)
    assert payload == {
        "checkpoint_sha256": digest,
        "kind": "staged-sidecar",
        "run_config": _staged_model_config(),
    }
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def _write_staged_digest_sidecar(staged_checkpoint, checkpoint_sha256):
    staged_sidecar = _training_state_path(staged_checkpoint)
    torch.save({
        "checkpoint_sha256": checkpoint_sha256,
        "run_config": _staged_model_config(),
    }, staged_sidecar)
    return staged_sidecar


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("unreadable", "checkpoint metadata"),
        ("non_object", "must contain an object"),
        ("missing_digest", "not bound"),
        ("wrong_digest", "checkpoint SHA-256 mismatch"),
        ("missing_run_config", "missing an object-valued run_config"),
        ("non_object_run_config", "missing an object-valued run_config"),
        ("missing_model_config_version", "must declare model_config_version"),
        (
            "unsupported_model_config_version",
            "unsupported model_config_version",
        ),
        ("missing_model_config_field", "model-config schema v1 is missing"),
        ("invalid_model_config_relation", "d_model must be divisible"),
    ],
)
def test_atomic_checkpoint_pair_validates_staged_sidecar_before_exposure(
        tmp_path, monkeypatch, prior_pair, fault, message):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    def invalid_sidecar_writer(staged_checkpoint, _checkpoint_sha256):
        staged_sidecar = _training_state_path(staged_checkpoint)
        if fault == "unreadable":
            with open(staged_sidecar, "wb") as handle:
                handle.write(b"not-a-torch-sidecar")
        elif fault == "non_object":
            torch.save(["not", "an", "object"], staged_sidecar)
        elif fault == "missing_digest":
            torch.save({"kind": "missing-digest"}, staged_sidecar)
        elif fault == "wrong_digest":
            torch.save({"checkpoint_sha256": "0" * 64}, staged_sidecar)
        elif fault == "missing_run_config":
            torch.save({
                "checkpoint_sha256": _checkpoint_sha256,
            }, staged_sidecar)
        elif fault == "non_object_run_config":
            torch.save({
                "checkpoint_sha256": _checkpoint_sha256,
                "run_config": "not-an-object",
            }, staged_sidecar)
        else:
            run_config = _staged_model_config()
            if fault == "missing_model_config_version":
                run_config.pop(MODEL_CONFIG_VERSION_FIELD)
            elif fault == "unsupported_model_config_version":
                run_config[MODEL_CONFIG_VERSION_FIELD] = (
                    MODEL_CONFIG_VERSION + 1)
            elif fault == "missing_model_config_field":
                run_config.pop("d_model")
            else:
                run_config["d_model"] = 30
            torch.save({
                "checkpoint_sha256": _checkpoint_sha256,
                "run_config": run_config,
            }, staged_sidecar)
        return staged_sidecar

    real_replace = os.replace
    replace_calls = []

    def record_replace(source, destination):
        replace_calls.append((os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([2.0])},
            checkpoint,
            sidecar_writer=invalid_sidecar_writer,
        )

    assert replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("state_kind", "mutation", "message"),
    [
        (
            "dense",
            {"d_model": 64},
            r"run_config\.d_model=64 disagrees with checkpoint state d_model=32",
        ),
        (
            "dense",
            {"n_layers": 2},
            r"run_config\.n_layers=2 disagrees with checkpoint state n_layers=1",
        ),
        (
            "dense",
            {"n_kv_heads": 2},
            r"run_config\.n_kv_heads=2 disagrees with checkpoint state "
            r"n_kv_heads=4",
        ),
        (
            "dense",
            {"d_ff": 256},
            r"run_config\.d_ff=256 disagrees with checkpoint state d_ff=128",
        ),
        (
            "dense",
            {"use_mla": True},
            r"run_config\.use_mla=True disagrees with checkpoint state "
            r"use_mla=False",
        ),
        (
            "dense",
            {"use_moe": True, "num_experts": 2},
            r"run_config\.use_moe=True disagrees with checkpoint state "
            r"use_moe=False",
        ),
        (
            "moe",
            {"num_experts": 3},
            r"run_config\.num_experts=3 disagrees with checkpoint state "
            r"num_experts=2",
        ),
    ],
    ids=[
        "d-model",
        "n-layers",
        "n-kv-heads",
        "d-ff",
        "use-mla",
        "use-moe",
        "num-experts",
    ],
)
def test_atomic_checkpoint_pair_rejects_staged_shape_config_disagreement(
        tmp_path, monkeypatch, prior_pair, state_kind, mutation, message):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config = _staged_model_config()
    if state_kind == "moe":
        run_config.update({"use_moe": True, "num_experts": 2})
    model = TinyLanguageModel(
        vocab_size=64,
        **{field: run_config[field] for field in ARCHITECTURE_FIELDS},
    )
    state = model.state_dict()

    def writer_for(config):
        def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
            return save_metadata_sidecar(
                staged_checkpoint,
                config,
                checkpoint_sha256=checkpoint_sha256,
            )

        return write_staged_sidecar

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    mismatched_config = dict(run_config)
    mismatched_config.update(mutation)
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=writer_for(mismatched_config),
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            "missing",
            r"run_config\.vocab_size must be a positive integer",
        ),
        (
            True,
            r"run_config\.vocab_size must be a positive integer",
        ),
        (
            "64",
            r"run_config\.vocab_size must be a positive integer",
        ),
        (
            0,
            r"run_config\.vocab_size must be a positive integer",
        ),
        (
            65,
            r"run_config\.vocab_size=65 disagrees with checkpoint state "
            r"vocab_size=64",
        ),
    ],
    ids=["missing", "boolean", "string", "zero", "shape-mismatch"],
)
def test_atomic_checkpoint_pair_rejects_staged_vocab_size_disagreement(
        tmp_path, monkeypatch, prior_pair, mutation, message):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config = _staged_model_config()
    model = TinyLanguageModel(
        vocab_size=run_config["vocab_size"],
        **{field: run_config[field] for field in ARCHITECTURE_FIELDS},
    )
    state = model.state_dict()

    def writer_for(config):
        def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
            return save_metadata_sidecar(
                staged_checkpoint,
                config,
                checkpoint_sha256=checkpoint_sha256,
            )

        return write_staged_sidecar

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    invalid_config = dict(run_config)
    if mutation == "missing":
        invalid_config.pop("vocab_size")
    else:
        invalid_config["vocab_size"] = mutation
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=writer_for(invalid_config),
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            "non_tensor",
            r"checkpoint state 'lm_head\.weight' must be a tensor",
        ),
        (
            "rank_one",
            r"checkpoint state 'lm_head\.weight' must be rank 2",
        ),
        (
            "vocab_rows",
            r"run_config\.vocab_size=64 and run_config\.d_model=32 "
            r"disagree with checkpoint state 'lm_head\.weight' "
            r"shape=\(65, 32\)",
        ),
        (
            "hidden_width",
            r"run_config\.vocab_size=64 and run_config\.d_model=32 "
            r"disagree with checkpoint state 'lm_head\.weight' "
            r"shape=\(64, 33\)",
        ),
    ],
    ids=["non-tensor", "rank-one", "vocab-rows", "hidden-width"],
)
def test_atomic_checkpoint_pair_rejects_staged_output_head_disagreement(
        tmp_path, monkeypatch, prior_pair, mutation, message):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config = _staged_model_config()
    model = TinyLanguageModel(
        vocab_size=run_config["vocab_size"],
        **{field: run_config[field] for field in ARCHITECTURE_FIELDS},
    )
    state = model.state_dict()

    def writer_for(config):
        def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
            return save_metadata_sidecar(
                staged_checkpoint,
                config,
                checkpoint_sha256=checkpoint_sha256,
            )

        return write_staged_sidecar

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    if mutation == "non_tensor":
        candidate_state["lm_head.weight"] = ["not", "a", "tensor"]
    elif mutation == "rank_one":
        candidate_state["lm_head.weight"] = torch.zeros(64)
    elif mutation == "vocab_rows":
        candidate_state["lm_head.weight"] = torch.zeros(65, 32)
    else:
        candidate_state["lm_head.weight"] = torch.zeros(64, 33)
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=writer_for(run_config),
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            "non_tensor",
            r"checkpoint state 'embed\.weight' must be a tensor",
        ),
        (
            "rank_one",
            r"checkpoint state 'embed\.weight' must be rank 2",
        ),
        (
            "rank_three",
            r"checkpoint state 'embed\.weight' must be rank 2",
        ),
    ],
    ids=["non-tensor", "rank-one", "rank-three"],
)
def test_atomic_checkpoint_pair_rejects_staged_embedding_disagreement(
        tmp_path, monkeypatch, prior_pair, mutation, message):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config = _staged_model_config()
    model = TinyLanguageModel(
        vocab_size=run_config["vocab_size"],
        **{field: run_config[field] for field in ARCHITECTURE_FIELDS},
    )
    state = model.state_dict()

    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        return save_metadata_sidecar(
            staged_checkpoint,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=write_staged_sidecar,
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    if mutation == "non_tensor":
        candidate_state["embed.weight"] = ["not", "a", "tensor"]
    elif mutation == "rank_one":
        candidate_state["embed.weight"] = torch.zeros(64)
    else:
        candidate_state["embed.weight"] = torch.zeros(64, 32, 1)
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=write_staged_sidecar,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("state_kind", "mutation", "key", "message"),
    [
        (
            "dense",
            "non_tensor",
            "norm.weight",
            r"model state 'norm\.weight' must be a tensor",
        ),
        (
            "dense",
            "wrong_shape",
            "blocks.0.attn_norm.weight",
            r"model state 'blocks\.0\.attn_norm\.weight' shape .* "
            r"does not match declared",
        ),
        (
            "dense",
            "wrong_shape",
            "blocks.0.attn.q_proj.weight",
            r"model state 'blocks\.0\.attn\.q_proj\.weight' shape .* "
            r"does not match declared",
        ),
        (
            "dense",
            "wrong_shape",
            "blocks.0.ffn.up_proj.weight",
            r"model state 'blocks\.0\.ffn\.up_proj\.weight' shape .* "
            r"does not match declared",
        ),
        (
            "mla",
            "wrong_shape",
            "blocks.0.attn.kv_up_proj.weight",
            r"model state 'blocks\.0\.attn\.kv_up_proj\.weight' shape .* "
            r"does not match declared",
        ),
        (
            "moe",
            "wrong_shape",
            "blocks.0.ffn.gate.weight",
            r"model state 'blocks\.0\.ffn\.gate\.weight' shape .* "
            r"does not match declared",
        ),
        (
            "moe",
            "wrong_shape",
            "blocks.0.ffn.experts.0.up_proj.weight",
            r"model state 'blocks\.0\.ffn\.experts\.0\.up_proj\.weight' "
            r"shape .* does not match declared",
        ),
        (
            "dense",
            "wrong_dtype",
            "norm.weight",
            r"model state 'norm\.weight' dtype torch\.float64 "
            r"does not match declared torch\.float32",
        ),
        (
            "dense",
            "wrong_layout",
            "norm.weight",
            r"(?:model state 'norm\.weight' layout torch\.sparse_coo "
            r"does not match declared torch\.strided|"
            r"Could not safely load staged checkpoint at .*: Cannot copy "
            r"out of meta tensor; no data!)",
        ),
        (
            "dense",
            "noncontiguous",
            "norm.weight",
            r"model state 'norm\.weight' must be contiguous",
        ),
        (
            "dense",
            "missing",
            "blocks.0.attn.q_proj.weight",
            r"model state-dict keys do not match .*missing=.*q_proj\.weight",
        ),
        (
            "dense",
            "unexpected",
            "unexpected.weight",
            r"model state-dict keys do not match .*unexpected=.*"
            r"unexpected\.weight",
        ),
    ],
    ids=[
        "non-tensor",
        "block-norm-shape",
        "dense-attention-shape",
        "dense-ffn-shape",
        "mla-attention-shape",
        "moe-router-shape",
        "moe-expert-shape",
        "dtype",
        "layout",
        "contiguity",
        "missing-key",
        "unexpected-key",
    ],
)
def test_atomic_checkpoint_pair_rejects_canonical_state_schema_disagreement(
        tmp_path, monkeypatch, prior_pair, state_kind, mutation, key, message):
    prior_sparse_checks = torch.sparse.check_sparse_tensor_invariants.is_enabled()
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config = _staged_model_config()
    run_config["stage"] = "milestone1"
    if state_kind == "mla":
        run_config["use_mla"] = True
    elif state_kind == "moe":
        run_config.update({"use_moe": True, "num_experts": 2})
    model = TinyLanguageModel(
        vocab_size=run_config["vocab_size"],
        **{field: run_config[field] for field in ARCHITECTURE_FIELDS},
    )
    state = model.state_dict()

    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        return save_metadata_sidecar(
            staged_checkpoint,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=write_staged_sidecar,
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    if mutation == "non_tensor":
        candidate_state[key] = ["not", "a", "tensor"]
    elif mutation == "wrong_shape":
        shape = list(candidate_state[key].shape)
        shape[0] += 1
        candidate_state[key] = torch.zeros(
            tuple(shape), dtype=candidate_state[key].dtype)
    elif mutation == "wrong_dtype":
        candidate_state[key] = candidate_state[key].to(torch.float64)
    elif mutation == "wrong_layout":
        # The fixture is structurally valid sparse data; only the declared
        # model layout is wrong. Explicitly opt in during construction/load.
        with torch.sparse.check_sparse_tensor_invariants():
            candidate_state[key] = torch.sparse_coo_tensor(
                torch.tensor([[0]]),
                torch.tensor([1.0]),
                size=tuple(candidate_state[key].shape),
                check_invariants=True,
            )
    elif mutation == "noncontiguous":
        candidate_state[key] = torch.zeros(
            candidate_state[key].shape[0] * 2,
            dtype=candidate_state[key].dtype,
        )[::2]
    elif mutation == "missing":
        candidate_state.pop(key)
    else:
        candidate_state[key] = torch.ones(1)

    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    sparse_checks = (
        torch.sparse.check_sparse_tensor_invariants()
        if mutation == "wrong_layout" else nullcontext()
    )
    load_warning = (
        sparse_checkpoint_load_warning()
        if mutation == "wrong_layout" else nullcontext()
    )
    with sparse_checks, load_warning:
        with pytest.raises(CheckpointMetadataError, match=message):
            _atomic_torch_save_pair_with_sha256(
                candidate_state,
                checkpoint,
                sidecar_writer=write_staged_sidecar,
            )

    assert torch.sparse.check_sparse_tensor_invariants.is_enabled() == prior_sparse_checks
    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    "stage",
    [
        "milestone1",
        "grpo",
        "english_continuation",
        "evolved_continuation",
    ],
)
def test_atomic_checkpoint_pair_checks_schema_for_each_canonical_stage(
        tmp_path, stage):
    checkpoint = tmp_path / "model.pt"
    run_config = _staged_model_config()
    run_config["stage"] = stage
    model = TinyLanguageModel(
        vocab_size=run_config["vocab_size"],
        **{field: run_config[field] for field in ARCHITECTURE_FIELDS},
    )
    state = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    state["norm.weight"] = ["not", "a", "tensor"]

    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        return save_metadata_sidecar(
            staged_checkpoint,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    with pytest.raises(
            CheckpointMetadataError,
            match=r"model state 'norm\.weight' must be a tensor"):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=write_staged_sidecar,
        )

    assert checkpoint.exists() is False
    assert os.path.exists(_training_state_path(checkpoint)) is False


def _canonical_staged_state_case(state_kind="dense", *, stage="milestone1"):
    run_config = _staged_model_config()
    run_config["stage"] = stage
    if state_kind == "mla":
        run_config["use_mla"] = True
    elif state_kind == "moe":
        run_config.update({"use_moe": True, "num_experts": 2})
    model = TinyLanguageModel(
        vocab_size=run_config["vocab_size"],
        **{field: run_config[field] for field in ARCHITECTURE_FIELDS},
    )
    state = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    return run_config, state


def _staged_sidecar_writer_for(run_config):
    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        return save_metadata_sidecar(
            staged_checkpoint,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    return write_staged_sidecar


def _architecture_from_run_config(run_config):
    return {field: run_config[field] for field in ARCHITECTURE_FIELDS}


_EXPECTED_ARCHITECTURE_FIELD_CASES = (
    ("d_model", "dense", {"d_model": 64}),
    ("num_heads", "dense", {"num_heads": 8, "n_kv_heads": 8}),
    ("n_layers", "dense", {"n_layers": 2}),
    ("n_kv_heads", "dense", {"n_kv_heads": 2}),
    ("seq_len", "dense", {"seq_len": 64}),
    ("rope_theta", "dense", {"rope_theta": 20000.0}),
    ("d_ff", "dense", {"d_ff": 256}),
    ("use_mla", "dense", {"use_mla": True}),
    ("use_moe", "dense", {"use_moe": True, "num_experts": 2}),
    ("num_experts", "moe", {"num_experts": 3}),
    ("moe_top_k", "moe", {"moe_top_k": 1}),
    ("moe_aux_coef", "dense", {"moe_aux_coef": 0.02}),
)


_EXPECTED_ARCHITECTURE_BEHAVIOR_CASES = (
    ("seq_len", "dense", {"seq_len": 64}),
    ("rope_theta", "dense", {"rope_theta": 20000.0}),
    ("num_heads", "dense", {"num_heads": 8, "n_kv_heads": 8}),
    ("moe_top_k", "moe", {"moe_top_k": 1}),
    ("moe_aux_coef", "dense", {"moe_aux_coef": 0.02}),
)


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("expected_stage", "mutation"),
    [
        ("milestone1", "missing"),
        ("grpo", "missing"),
        ("english_continuation", "missing"),
        ("evolved_continuation", "missing"),
        ("milestone1", None),
        ("milestone1", False),
        ("milestone1", "diagnostic"),
        ("milestone1", "grpo"),
    ],
    ids=[
        "missing-milestone1",
        "missing-grpo",
        "missing-english",
        "missing-evolved",
        "null",
        "boolean",
        "noncanonical",
        "wrong-canonical",
    ],
)
def test_atomic_checkpoint_pair_rejects_sidecar_stage_not_expected(
        tmp_path, monkeypatch, prior_pair, expected_stage, mutation):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage=expected_stage)

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    invalid_config = dict(run_config)
    if mutation == "missing":
        invalid_config.pop("stage")
    else:
        invalid_config["stage"] = mutation

    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"consumer requires checkpoint stage"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(invalid_config),
            expected_stage=expected_stage,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
def test_atomic_checkpoint_pair_accepts_matching_expected_stage(tmp_path, stage):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage=stage,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_rejects_noncanonical_expected_stage_before_save(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)

    with pytest.raises(ValueError, match="expected_stage"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_stage="diagnostic",
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize(
    "expected_reasoning_format",
    [False, "future-v9"],
    ids=["boolean", "unsupported"],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_reasoning_format_before_save(
        tmp_path, monkeypatch, expected_reasoning_format):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)

    with pytest.raises(ValueError, match="expected_reasoning_format"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_reasoning_format=expected_reasoning_format,
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
def test_atomic_checkpoint_pair_rejects_sidecar_reasoning_format_not_expected(
        tmp_path, monkeypatch, prior_pair, stage):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    expected_reasoning_format = "thought-legacy"
    run_config["reasoning_format"] = expected_reasoning_format

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    invalid_config = dict(run_config)
    invalid_config["reasoning_format"] = "think-v1"

    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"requires checkpoint reasoning format"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(invalid_config),
            expected_stage=stage,
            expected_reasoning_format=expected_reasoning_format,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
@pytest.mark.parametrize(
    "reasoning_format",
    ["think-v1", "thought-legacy"],
)
def test_atomic_checkpoint_pair_accepts_matching_expected_reasoning_format(
        tmp_path, stage, reasoning_format):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    run_config["reasoning_format"] = reasoning_format

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage=stage,
        expected_reasoning_format=reasoning_format,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_keeps_omitted_expected_reasoning_format_behavior(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case()
    run_config["reasoning_format"] = "think-v1"

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage="milestone1",
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    "expected_tokenizer_sha256",
    [False, "F" * 64],
    ids=["boolean", "uppercase"],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_tokenizer_digest_before_save(
        tmp_path, monkeypatch, expected_tokenizer_sha256):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)

    with pytest.raises(ValueError, match="expected_tokenizer_sha256"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_tokenizer_sha256=expected_tokenizer_sha256,
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
def test_atomic_checkpoint_pair_rejects_sidecar_tokenizer_digest_not_expected(
        tmp_path, monkeypatch, prior_pair, stage):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    expected_tokenizer_sha256 = "a" * 64
    run_config["tokenizer_sha256"] = expected_tokenizer_sha256

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    invalid_config = dict(run_config)
    invalid_config["tokenizer_sha256"] = "b" * 64

    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"producer requires checkpoint tokenizer SHA-256"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(invalid_config),
            expected_stage=stage,
            expected_reasoning_format="thought-legacy",
            expected_tokenizer_sha256=expected_tokenizer_sha256,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
@pytest.mark.parametrize(
    "tokenizer_sha256",
    [
        "eb23e2271f976b0960515f1418280b5ee2d0050b344662f0d86b0b3764c2142f",
        "642f5854907ac758e47db9003e4f8bf460896eecf1d0edb8a90ca469f4205cf0",
    ],
    ids=["legacy", "native"],
)
def test_atomic_checkpoint_pair_accepts_matching_expected_tokenizer_digest(
        tmp_path, stage, tokenizer_sha256):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    run_config["tokenizer_sha256"] = tokenizer_sha256

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage=stage,
        expected_reasoning_format="thought-legacy",
        expected_tokenizer_sha256=tokenizer_sha256,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_keeps_omitted_expected_tokenizer_digest_behavior(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case()
    run_config["tokenizer_sha256"] = "b" * 64

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage="milestone1",
        expected_reasoning_format="thought-legacy",
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    ("case", "error_type"),
    [
        ("nonmapping", TypeError),
        ("missing-field", CheckpointMetadataError),
        ("invalid-relation", CheckpointMetadataError),
    ],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_architecture_before_save(
        tmp_path, monkeypatch, case, error_type):
    checkpoint = tmp_path / "model.pt"
    run_config, _ = _canonical_staged_state_case()
    expected_architecture = _architecture_from_run_config(run_config)
    if case == "nonmapping":
        expected_architecture = False
    elif case == "missing-field":
        expected_architecture.pop("seq_len")
    else:
        expected_architecture["d_model"] = 30
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(error_type, match="expected_architecture"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_architecture=expected_architecture,
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize(
    ("field", "state_kind", "mutation"),
    _EXPECTED_ARCHITECTURE_FIELD_CASES,
    ids=[case[0] for case in _EXPECTED_ARCHITECTURE_FIELD_CASES],
)
def test_atomic_checkpoint_pair_compares_every_expected_architecture_field(
        tmp_path, field, state_kind, mutation):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(state_kind=state_kind)
    expected_architecture = _architecture_from_run_config(run_config)
    recorded_config = dict(run_config)
    recorded_config.update(mutation)

    with pytest.raises(
            CheckpointMetadataError,
            match=rf"producer requires checkpoint architecture {field}="):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(recorded_config),
            expected_stage="milestone1",
            expected_architecture=expected_architecture,
        )

    assert checkpoint.exists() is False
    assert os.path.exists(_training_state_path(checkpoint)) is False


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
@pytest.mark.parametrize(
    ("field", "state_kind", "mutation"),
    _EXPECTED_ARCHITECTURE_BEHAVIOR_CASES,
    ids=[case[0] for case in _EXPECTED_ARCHITECTURE_BEHAVIOR_CASES],
)
def test_atomic_checkpoint_pair_rejects_sidecar_architecture_not_expected(
        tmp_path, monkeypatch, prior_pair, stage, field, state_kind, mutation):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(
        state_kind=state_kind, stage=stage)
    run_config["tokenizer_sha256"] = "a" * 64
    expected_architecture = _architecture_from_run_config(run_config)

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    recorded_config = dict(run_config)
    recorded_config.update(mutation)
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=rf"producer requires checkpoint architecture {field}="):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(recorded_config),
            expected_stage=stage,
            expected_reasoning_format="thought-legacy",
            expected_tokenizer_sha256="a" * 64,
            expected_architecture=expected_architecture,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
@pytest.mark.parametrize("state_kind", ["dense", "moe"])
def test_atomic_checkpoint_pair_accepts_matching_expected_architecture(
        tmp_path, stage, state_kind):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(
        state_kind=state_kind, stage=stage)
    run_config["tokenizer_sha256"] = "a" * 64

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage=stage,
        expected_reasoning_format="thought-legacy",
        expected_tokenizer_sha256="a" * 64,
        expected_architecture=_architecture_from_run_config(run_config),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_keeps_omitted_expected_architecture_behavior(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case()
    run_config["tokenizer_sha256"] = "a" * 64
    recorded_config = dict(run_config)
    recorded_config["seq_len"] = 64

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(recorded_config),
        expected_stage="milestone1",
        expected_reasoning_format="thought-legacy",
        expected_tokenizer_sha256="a" * 64,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    "expected_vocab_size",
    [False, "64", 64.0, 0, -1],
    ids=["boolean", "string", "float", "zero", "negative"],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_vocab_before_save(
        tmp_path, monkeypatch, expected_vocab_size):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(ValueError, match="expected_vocab_size"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_vocab_size=expected_vocab_size,
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
def test_atomic_checkpoint_pair_rejects_sidecar_vocab_not_expected(
        tmp_path, monkeypatch, prior_pair, stage):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    run_config["tokenizer_sha256"] = "a" * 64
    expected_vocab_size = run_config["vocab_size"] + 1

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"producer requires checkpoint vocab_size="):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
            expected_stage=stage,
            expected_reasoning_format="thought-legacy",
            expected_tokenizer_sha256="a" * 64,
            expected_architecture=_architecture_from_run_config(run_config),
            expected_vocab_size=expected_vocab_size,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
def test_atomic_checkpoint_pair_accepts_matching_expected_vocab(tmp_path, stage):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    run_config["tokenizer_sha256"] = "a" * 64

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage=stage,
        expected_reasoning_format="thought-legacy",
        expected_tokenizer_sha256="a" * 64,
        expected_architecture=_architecture_from_run_config(run_config),
        expected_vocab_size=run_config["vocab_size"],
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_keeps_omitted_expected_vocab_behavior(tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case()

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage="milestone1",
        expected_architecture=_architecture_from_run_config(run_config),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def _expected_parent_lineage(stage):
    return CheckpointParentLineage(
        checkpoint_path=f"/held/parents/{stage}.pt",
        checkpoint_sha256="a" * 64,
        sidecar_sha256="b" * 64,
    )


def _record_parent_lineage(run_config, parent):
    run_config.update({
        "base_checkpoint": parent.checkpoint_path,
        "base_checkpoint_sha256": parent.checkpoint_sha256,
        "base_checkpoint_training_state_sha256": parent.sidecar_sha256,
    })


@pytest.mark.parametrize(
    "expected_parent_lineage",
    [False, {}, ("/parent.pt", "a" * 64, "b" * 64)],
    ids=["boolean", "mapping", "tuple"],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_parent_type_before_save(
        tmp_path, monkeypatch, expected_parent_lineage):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(TypeError, match="expected_parent_lineage"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_parent_lineage=expected_parent_lineage,
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize(
    "expected_parent_lineage",
    [
        CheckpointParentLineage("relative.pt", "a" * 64, "b" * 64),
        CheckpointParentLineage("/parent.pt", "A" * 64, "b" * 64),
        CheckpointParentLineage("/parent.pt", "a" * 64, "b" * 63),
    ],
    ids=["relative-path", "uppercase-checkpoint-digest", "short-sidecar-digest"],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_parent_before_save(
        tmp_path, monkeypatch, expected_parent_lineage):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(ValueError, match="expected_parent_lineage"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_parent_lineage=expected_parent_lineage,
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("field", "recorded_value", "message"),
    [
        (
            "base_checkpoint",
            "/hostile/parent.pt",
            r"producer requires direct-parent checkpoint path",
        ),
        (
            "base_checkpoint_sha256",
            "c" * 64,
            r"producer requires direct-parent checkpoint digest",
        ),
        (
            "base_checkpoint_training_state_sha256",
            "d" * 64,
            r"producer requires direct-parent sidecar digest",
        ),
    ],
    ids=["path", "checkpoint-digest", "sidecar-digest"],
)
@pytest.mark.parametrize(
    "stage",
    ["grpo", "english_continuation", "evolved_continuation"],
)
def test_atomic_checkpoint_pair_rejects_sidecar_parent_not_expected(
        tmp_path, monkeypatch, prior_pair, field, recorded_value, message, stage):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    run_config["tokenizer_sha256"] = "e" * 64
    expected_parent = _expected_parent_lineage(stage)
    _record_parent_lineage(run_config, expected_parent)

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    recorded_config = dict(run_config)
    recorded_config[field] = recorded_value
    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(recorded_config),
            expected_stage=stage,
            expected_reasoning_format="thought-legacy",
            expected_tokenizer_sha256="e" * 64,
            expected_architecture=_architecture_from_run_config(run_config),
            expected_vocab_size=run_config["vocab_size"],
            expected_parent_lineage=expected_parent,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    "stage",
    ["grpo", "english_continuation", "evolved_continuation"],
)
def test_atomic_checkpoint_pair_accepts_matching_expected_parent(tmp_path, stage):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    run_config["tokenizer_sha256"] = "e" * 64
    expected_parent = _expected_parent_lineage(stage)
    _record_parent_lineage(run_config, expected_parent)

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage=stage,
        expected_reasoning_format="thought-legacy",
        expected_tokenizer_sha256="e" * 64,
        expected_architecture=_architecture_from_run_config(run_config),
        expected_vocab_size=run_config["vocab_size"],
        expected_parent_lineage=expected_parent,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_keeps_omitted_expected_parent_behavior(tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="grpo")
    recorded_parent = CheckpointParentLineage(
        checkpoint_path="/unbound/parent.pt",
        checkpoint_sha256="c" * 64,
        sidecar_sha256="d" * 64,
    )
    _record_parent_lineage(run_config, recorded_parent)

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage="grpo",
        expected_architecture=_architecture_from_run_config(run_config),
        expected_vocab_size=run_config["vocab_size"],
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def _milestone1_run_config():
    run_config = _staged_model_config()
    run_config.update({
        "stage": "milestone1",
        "mode": "scratch",
        "jsonl_sha256": "d" * 64,
        "tokenizer_sha256": "e" * 64,
        "seed": 7,
    })
    return run_config


def _prepared_milestone1_observation(
        run_config, *, producer="train_scaled", runtime="held-runtime"):
    execution = {
        "seed": run_config["seed"],
        "python_random_seed": run_config["seed"],
        "numpy_random_seed": run_config["seed"],
        "torch_seed": run_config["seed"],
        "cuda_seed_all": run_config["seed"],
        "python_version": runtime,
    }
    settings = {"optimizer": {"name": "AdamW"}}
    if producer == "train_synthetic_weights":
        execution["epochs"] = 1
        execution["shuffle_seed"] = 0
        execution["cudnn_benchmark"] = False
        execution["cudnn_deterministic"] = True
        settings["data_order"] = {
            "mode": "deterministic_pre_batch_shuffle",
            "shuffle_seed": 0,
        }
    return prepare_milestone1_stage_observation(
        producer=producer,
        updates=[normalize_milestone1_update(
            {"loss": 0.25},
            index=0,
            epoch=1,
            batch=1,
            source_batch_index=0,
            step=1,
            learning_rate=2e-4,
        )],
        segments=[{
            "kind": "fresh",
            "start_epoch": 0,
            "end_epoch": 1,
            "start_step": 0,
            "end_step": 1,
            "update_start_index": 0,
            "update_end_index": 1,
            "runtime": {
                "python_version": runtime,
                "cudnn_benchmark": False,
                "cudnn_deterministic": True,
            },
        }],
        tokenizer_sha256=run_config["tokenizer_sha256"],
        training_jsonl_sha256=run_config["jsonl_sha256"],
        reasoning_format=run_config["reasoning_format"],
        initialization={
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        },
        execution=execution,
        settings=settings,
        run_config=run_config,
    )


def _milestone1_sidecar_writer_for(
        run_config, prepared, *, outer_digest=None, mutate_prepared=None):
    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        if mutate_prepared is not None:
            mutate_prepared(prepared)
        recorded_config = deepcopy(run_config)
        observation = finalize_milestone1_stage_observation(
            prepared, checkpoint_sha256)
        recorded_config[MILESTONE1_OBSERVATION_FIELD] = observation
        recorded_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = (
            observation["observation_sha256"]
            if outer_digest is None else outer_digest)
        return save_metadata_sidecar(
            staged_checkpoint,
            recorded_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    return write_staged_sidecar


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    "producer", ["train_synthetic_weights", "train_scaled"])
def test_atomic_checkpoint_pair_rejects_milestone_observation_not_expected(
        tmp_path, monkeypatch, prior_pair, producer):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")
    run_config.update(_milestone1_run_config())
    expected_observation = _prepared_milestone1_observation(
        run_config, producer=producer)
    hostile_observation = _prepared_milestone1_observation(
        run_config, producer=producer, runtime="hostile-substitution")

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_milestone1_sidecar_writer_for(
                run_config, expected_observation),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"producer requires exact prepared milestone1 observation"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_milestone1_sidecar_writer_for(
                run_config, hostile_observation),
            expected_stage="milestone1",
            expected_milestone1_observation=expected_observation,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    "producer", ["train_synthetic_weights", "train_scaled"])
def test_atomic_checkpoint_pair_accepts_matching_expected_milestone_observation(
        tmp_path, producer):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")
    run_config.update(_milestone1_run_config())
    prepared = _prepared_milestone1_observation(
        run_config, producer=producer)

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_milestone1_sidecar_writer_for(run_config, prepared),
        expected_stage="milestone1",
        expected_milestone1_observation=prepared,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
def test_atomic_checkpoint_pair_rejects_expected_milestone_outer_digest(
        tmp_path, monkeypatch, prior_pair):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")
    run_config.update(_milestone1_run_config())
    prepared = _prepared_milestone1_observation(run_config)
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_milestone1_sidecar_writer_for(
                run_config, prepared),
        )
    prior_checkpoint_bytes = checkpoint.read_bytes() if prior_pair else None
    prior_sidecar_bytes = sidecar.read_bytes() if prior_pair else None
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"exact prepared milestone1 observation outer digest"):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_milestone1_sidecar_writer_for(
                run_config, prepared, outer_digest="f" * 64),
            expected_stage="milestone1",
            expected_milestone1_observation=prepared,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False


def test_atomic_checkpoint_pair_detaches_expected_milestone_before_writer(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")
    run_config.update(_milestone1_run_config())
    prepared = _prepared_milestone1_observation(run_config)

    def mutate_observation(value):
        value["execution"]["python_version"] = "writer-mutated"

    with pytest.raises(
            CheckpointMetadataError,
            match=r"producer requires exact prepared milestone1 observation"):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_milestone1_sidecar_writer_for(
                run_config,
                prepared,
                mutate_prepared=mutate_observation,
            ),
            expected_stage="milestone1",
            expected_milestone1_observation=prepared,
        )

    assert checkpoint.exists() is False
    assert os.path.exists(_training_state_path(checkpoint)) is False


def test_atomic_checkpoint_pair_keeps_omitted_expected_milestone_behavior(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")
    run_config.update(_milestone1_run_config())
    hostile = _prepared_milestone1_observation(
        run_config, runtime="unbound-runtime")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_milestone1_sidecar_writer_for(run_config, hostile),
        expected_stage="milestone1",
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    ("expected_stage", "mutation", "error_type"),
    [
        ("milestone1", "nonmapping", TypeError),
        (None, None, ValueError),
        ("grpo", None, ValueError),
        ("milestone1", "wrong-stage", ValueError),
        ("milestone1", "already-finalized", ValueError),
        ("milestone1", "nonfinite", ValueError),
    ],
    ids=[
        "nonmapping",
        "missing-stage-expectation",
        "wrong-expected-stage",
        "wrong-observation-stage",
        "already-finalized",
        "nonfinite",
    ],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_milestone_before_save(
        tmp_path, monkeypatch, expected_stage, mutation, error_type):
    checkpoint = tmp_path / "model.pt"
    run_config = _milestone1_run_config()
    expected_observation = _prepared_milestone1_observation(run_config)
    if mutation == "nonmapping":
        expected_observation = False
    elif mutation == "wrong-stage":
        expected_observation["stage"] = "grpo"
    elif mutation == "already-finalized":
        expected_observation = finalize_milestone1_stage_observation(
            expected_observation, "a" * 64)
    elif mutation == "nonfinite":
        expected_observation["nonfinite"] = float("nan")
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(error_type, match="expected_milestone1_observation"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_stage=expected_stage,
            expected_milestone1_observation=expected_observation,
        )

    assert save_called is False
    assert checkpoint.exists() is False


_CONTINUATION_OBSERVATION_FIELDS = {
    "grpo": ("grpo_stage_observation", "grpo_stage_observation_sha256"),
    "english_continuation": (
        "english_continuation_observation",
        "english_continuation_observation_sha256",
    ),
    "evolved_continuation": (
        "evolved_continuation_observation",
        "evolved_continuation_observation_sha256",
    ),
}


def _prepared_continuation_observation(stage, *, runtime="held-runtime"):
    return {
        "schema": f"{stage}-fixture-observation-v1",
        "stage": stage,
        "execution": {"python_version": runtime},
    }


def _record_finalized_continuation_observation(
        run_config, prepared, checkpoint_sha256):
    field, digest_field = _CONTINUATION_OBSERVATION_FIELDS[
        run_config["stage"]]
    observation = deepcopy(prepared)
    observation["checkpoint_sha256"] = checkpoint_sha256
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[field] = observation
    run_config[digest_field] = observation["observation_sha256"]


def _continuation_sidecar_writer_for(
        run_config, prepared, *, outer_digest=None, mutate_prepared=None):
    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        if mutate_prepared is not None:
            mutate_prepared(prepared)
        recorded_config = deepcopy(run_config)
        _record_finalized_continuation_observation(
            recorded_config, prepared, checkpoint_sha256)
        if outer_digest is not None:
            _field, digest_field = _CONTINUATION_OBSERVATION_FIELDS[
                recorded_config["stage"]]
            recorded_config[digest_field] = outer_digest
        return save_metadata_sidecar(
            staged_checkpoint,
            recorded_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    return write_staged_sidecar


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    "stage",
    ["grpo", "english_continuation", "evolved_continuation"],
)
def test_atomic_checkpoint_pair_rejects_sidecar_observation_not_expected(
        tmp_path, monkeypatch, prior_pair, stage):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    run_config["tokenizer_sha256"] = "e" * 64
    expected_parent = _expected_parent_lineage(stage)
    _record_parent_lineage(run_config, expected_parent)
    expected_observation = _prepared_continuation_observation(stage)
    hostile_observation = _prepared_continuation_observation(
        stage, runtime="hostile-substitution")

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_continuation_sidecar_writer_for(
                run_config, expected_observation),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"producer requires exact prepared continuation observation"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_continuation_sidecar_writer_for(
                run_config, hostile_observation),
            expected_stage=stage,
            expected_reasoning_format="thought-legacy",
            expected_tokenizer_sha256="e" * 64,
            expected_architecture=_architecture_from_run_config(run_config),
            expected_vocab_size=run_config["vocab_size"],
            expected_parent_lineage=expected_parent,
            expected_continuation_observation=expected_observation,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    "stage",
    ["grpo", "english_continuation", "evolved_continuation"],
)
def test_atomic_checkpoint_pair_accepts_matching_expected_observation(
        tmp_path, stage):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    prepared = _prepared_continuation_observation(stage)

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_continuation_sidecar_writer_for(run_config, prepared),
        expected_stage=stage,
        expected_continuation_observation=prepared,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
def test_atomic_checkpoint_pair_rejects_expected_observation_outer_digest(
        tmp_path, monkeypatch, prior_pair):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage="grpo")
    prepared = _prepared_continuation_observation("grpo")
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_continuation_sidecar_writer_for(
                run_config, prepared),
        )
    prior_checkpoint_bytes = (
        checkpoint.read_bytes() if prior_pair else None)
    prior_sidecar_bytes = sidecar.read_bytes() if prior_pair else None
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"exact prepared continuation observation outer digest"):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_continuation_sidecar_writer_for(
                run_config, prepared, outer_digest="f" * 64),
            expected_stage="grpo",
            expected_continuation_observation=prepared,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False


def test_atomic_checkpoint_pair_detaches_expected_observation_before_writer(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="grpo")
    prepared = _prepared_continuation_observation("grpo")

    def mutate_observation(value):
        value["execution"]["python_version"] = "writer-mutated"

    with pytest.raises(
            CheckpointMetadataError,
            match=r"producer requires exact prepared continuation observation"):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_continuation_sidecar_writer_for(
                run_config,
                prepared,
                mutate_prepared=mutate_observation,
            ),
            expected_stage="grpo",
            expected_continuation_observation=prepared,
        )

    assert checkpoint.exists() is False
    assert os.path.exists(_training_state_path(checkpoint)) is False


def test_atomic_checkpoint_pair_keeps_omitted_expected_observation_behavior(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="grpo")
    hostile = _prepared_continuation_observation(
        "grpo", runtime="unbound-runtime")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_continuation_sidecar_writer_for(run_config, hostile),
        expected_stage="grpo",
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    ("expected_stage", "expected_observation", "error_type"),
    [
        ("grpo", False, TypeError),
        (None, _prepared_continuation_observation("grpo"), ValueError),
        ("milestone1", _prepared_continuation_observation("milestone1"), ValueError),
        (
            "grpo",
            _prepared_continuation_observation("english_continuation"),
            ValueError,
        ),
        (
            "grpo",
            {
                **_prepared_continuation_observation("grpo"),
                "checkpoint_sha256": "a" * 64,
            },
            ValueError,
        ),
        (
            "grpo",
            {
                **_prepared_continuation_observation("grpo"),
                "nonfinite": float("nan"),
            },
            ValueError,
        ),
    ],
    ids=[
        "nonmapping",
        "missing-stage-expectation",
        "milestone-stage",
        "wrong-stage",
        "already-finalized",
        "nonfinite",
    ],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_observation_before_save(
        tmp_path, monkeypatch, expected_stage, expected_observation, error_type):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(error_type, match="expected_continuation_observation"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_stage=expected_stage,
            expected_continuation_observation=expected_observation,
        )

    assert save_called is False
    assert checkpoint.exists() is False


def _mutated_expected_run_config_case(run_config, mutation):
    expected = deepcopy(run_config)
    recorded = deepcopy(run_config)
    if mutation == "extra":
        recorded["sidecar_writer_only_marker"] = "hostile"
    elif mutation == "missing":
        expected["producer_only_note"] = "held"
    elif mutation == "substitute":
        expected["producer_only_note"] = "held"
        recorded["producer_only_note"] = "hostile"
    elif mutation == "int-to-float":
        expected["producer_only_count"] = 1
        recorded["producer_only_count"] = 1.0
    elif mutation == "positive-to-negative-zero":
        expected["producer_only_zero"] = 0.0
        recorded["producer_only_zero"] = -0.0
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)
    return expected, recorded


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
@pytest.mark.parametrize(
    "mutation",
    [
        "extra",
        "missing",
        "substitute",
        "int-to-float",
        "positive-to-negative-zero",
    ],
)
def test_atomic_checkpoint_pair_rejects_sidecar_run_config_not_expected(
        tmp_path, monkeypatch, prior_pair, stage, mutation):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    expected_run_config, recorded_run_config = (
        _mutated_expected_run_config_case(run_config, mutation)
    )

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(expected_run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"producer requires exact observation-free run_config"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(recorded_run_config),
            expected_stage=stage,
            expected_run_config=expected_run_config,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("stage", SEQUENTIAL_CHECKPOINT_STAGES)
def test_atomic_checkpoint_pair_accepts_matching_expected_run_config(
        tmp_path, stage):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
        expected_stage=stage,
        expected_run_config=run_config,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_detaches_expected_run_config_before_writer(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")
    expected_run_config = deepcopy(run_config)

    def write_mutated_sidecar(staged_checkpoint, checkpoint_sha256):
        expected_run_config["writer_mutation"] = "hostile"
        return save_metadata_sidecar(
            staged_checkpoint,
            expected_run_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    with pytest.raises(
            CheckpointMetadataError,
            match=r"producer requires exact observation-free run_config"):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=write_mutated_sidecar,
            expected_stage="milestone1",
            expected_run_config=expected_run_config,
        )

    assert checkpoint.exists() is False
    assert os.path.exists(_training_state_path(checkpoint)) is False


def test_atomic_checkpoint_pair_keeps_omitted_expected_run_config_behavior(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="grpo")
    recorded_run_config = deepcopy(run_config)
    recorded_run_config["sidecar_writer_only_marker"] = "unbound"

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(recorded_run_config),
        expected_stage="grpo",
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


_TEST_METADATA_ONLY_SIDECAR_SCHEMA = "metadata-only-sidecar-v1"
_TEST_SCALED_TRAINING_STATE_SCHEMA = "scaled-training-state-v2"
_TEST_SIDECAR_SCHEMA_STAGE_CASES = (
    (_TEST_METADATA_ONLY_SIDECAR_SCHEMA, "milestone1"),
    (_TEST_METADATA_ONLY_SIDECAR_SCHEMA, "grpo"),
    (_TEST_METADATA_ONLY_SIDECAR_SCHEMA, "english_continuation"),
    (_TEST_METADATA_ONLY_SIDECAR_SCHEMA, "evolved_continuation"),
    (_TEST_SCALED_TRAINING_STATE_SCHEMA, "milestone1"),
)


def _sidecar_payload_for_schema(
        run_config, checkpoint_sha256, schema, mutation=None):
    if schema == _TEST_METADATA_ONLY_SIDECAR_SCHEMA:
        payload = {
            "metadata_only": True,
            "checkpoint_sha256": checkpoint_sha256,
            "run_config": run_config,
        }
        selector = "metadata_only"
    elif schema == _TEST_SCALED_TRAINING_STATE_SCHEMA:
        payload = {
            "training_state_format": 2,
            "checkpoint_sha256": checkpoint_sha256,
            "optimizer_state_dict": {},
            "completed_epochs": 1,
            "step": 1,
            "total_steps": 1,
            "warmup": 0,
            "run_config": run_config,
            "order": [],
            "row_order": None,
            "hard_bucket_early_stop_state": None,
            "batch_rng_state": None,
            "python_random_state": None,
            "numpy_random_state": None,
            "torch_rng_state": None,
            "cuda_rng_state_all": None,
        }
        selector = "training_state_format"
    else:  # pragma: no cover - parametrization owns the schema vocabulary.
        raise AssertionError(schema)
    if mutation == "extra":
        payload["sidecar_writer_only_marker"] = "hostile"
    elif mutation == "missing-selector":
        payload.pop(selector)
    elif mutation == "wrong-selector":
        payload[selector] = False if selector == "metadata_only" else True
    elif mutation is not None:  # pragma: no cover - owned by parametrization.
        raise AssertionError(mutation)
    return payload


def _staged_sidecar_payload_writer_for(run_config, schema, mutation=None):
    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        staged_sidecar = _training_state_path(staged_checkpoint)
        torch.save(
            _sidecar_payload_for_schema(
                run_config, checkpoint_sha256, schema, mutation),
            staged_sidecar,
        )
        return staged_sidecar

    return write_staged_sidecar


@pytest.mark.parametrize(
    "schema",
    [_TEST_METADATA_ONLY_SIDECAR_SCHEMA, _TEST_SCALED_TRAINING_STATE_SCHEMA],
)
def test_checkpoint_sidecar_payload_schema_accepts_exact(schema):
    validator = getattr(
        checkpoint_metadata_module,
        "validate_checkpoint_sidecar_payload_schema",
    )
    payload = _sidecar_payload_for_schema({}, "a" * 64, schema)

    assert validator(payload, expected_schema=schema) == schema


@pytest.mark.parametrize(
    "schema",
    [_TEST_METADATA_ONLY_SIDECAR_SCHEMA, _TEST_SCALED_TRAINING_STATE_SCHEMA],
)
@pytest.mark.parametrize(
    "mutation",
    ["extra", "missing-selector", "wrong-selector"],
)
def test_checkpoint_sidecar_payload_schema_rejects_mutation(schema, mutation):
    validator = getattr(
        checkpoint_metadata_module,
        "validate_checkpoint_sidecar_payload_schema",
    )
    payload = _sidecar_payload_for_schema(
        {}, "a" * 64, schema, mutation)

    with pytest.raises(
            CheckpointMetadataError,
            match=r"sidecar payload|metadata_only|training_state_format"):
        validator(payload, expected_schema=schema)


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("schema", "stage"),
    _TEST_SIDECAR_SCHEMA_STAGE_CASES,
)
@pytest.mark.parametrize(
    "mutation",
    ["extra", "missing-selector", "wrong-selector"],
)
def test_atomic_checkpoint_pair_rejects_unexpected_sidecar_payload_schema(
        tmp_path, monkeypatch, prior_pair, schema, stage, mutation):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_payload_writer_for(
                run_config, schema),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=r"sidecar payload|metadata_only|training_state_format"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_payload_writer_for(
                run_config, schema, mutation),
            expected_stage=stage,
            expected_sidecar_schema=schema,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    ("schema", "stage"),
    _TEST_SIDECAR_SCHEMA_STAGE_CASES,
)
def test_atomic_checkpoint_pair_accepts_matching_sidecar_payload_schema(
        tmp_path, schema, stage):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_payload_writer_for(run_config, schema),
        expected_stage=stage,
        expected_sidecar_schema=schema,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    "schema",
    [_TEST_METADATA_ONLY_SIDECAR_SCHEMA, _TEST_SCALED_TRAINING_STATE_SCHEMA],
)
def test_atomic_checkpoint_pair_keeps_omitted_sidecar_payload_schema_behavior(
        tmp_path, schema):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_payload_writer_for(
            run_config, schema, "extra"),
        expected_stage="milestone1",
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    ("expected_sidecar_schema", "error_type", "error_match"),
    [
        (False, TypeError, "expected_sidecar_schema must be a string"),
        ("", ValueError, "expected_sidecar_schema must be one of"),
        (
            "future-sidecar-v9",
            ValueError,
            "expected_sidecar_schema must be one of",
        ),
    ],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_sidecar_payload_schema_before_save(
        tmp_path, monkeypatch, expected_sidecar_schema, error_type, error_match):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(error_type, match=error_match):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_sidecar_schema=expected_sidecar_schema,
        )

    assert save_called is False
    assert checkpoint.exists() is False


_TEST_SCALED_COUNTER_VALUES = {
    "completed_epochs": 2,
    "step": 2,
    "total_steps": 20,
    "warmup": 10,
}
_TEST_SCALED_COUNTER_MUTATIONS = {
    "completed_epochs": 1,
    "step": 3,
    "total_steps": 21,
    "warmup": 9,
}


def _scaled_counter_expectation(**overrides):
    values = {**_TEST_SCALED_COUNTER_VALUES, **overrides}
    counter_type = getattr(
        checkpoint_metadata_module,
        "ScaledCheckpointCounters",
    )
    return counter_type(**values)


def _staged_scaled_counter_writer_for(run_config, mutation=None):
    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        payload = _sidecar_payload_for_schema(
            run_config,
            checkpoint_sha256,
            _TEST_SCALED_TRAINING_STATE_SCHEMA,
        )
        payload.update(_TEST_SCALED_COUNTER_VALUES)
        if mutation is not None:
            payload[mutation] = _TEST_SCALED_COUNTER_MUTATIONS[mutation]
        staged_sidecar = _training_state_path(staged_checkpoint)
        torch.save(payload, staged_sidecar)
        return staged_sidecar

    return write_staged_sidecar


def test_expected_scaled_checkpoint_counters_accept_exact():
    validator = getattr(
        checkpoint_metadata_module,
        "validate_expected_scaled_checkpoint_counters",
    )
    expected = _scaled_counter_expectation()

    assert validator(expected) == expected


@pytest.mark.parametrize(
    ("mutation", "error_type", "error_match"),
    [
        ("mapping", TypeError, "must be a ScaledCheckpointCounters"),
        ("completed_epochs_bool", ValueError, "completed_epochs"),
        ("completed_epochs_zero", ValueError, "completed_epochs"),
        ("step_before_epoch", ValueError, "completed_epochs.*step"),
        ("total_steps_before_step", ValueError, "step.*total_steps"),
        ("warmup_negative", ValueError, "warmup"),
        ("warmup_after_total", ValueError, "warmup.*total_steps"),
    ],
)
def test_expected_scaled_checkpoint_counters_reject_invalid(
        mutation, error_type, error_match):
    validator = getattr(
        checkpoint_metadata_module,
        "validate_expected_scaled_checkpoint_counters",
    )
    if mutation == "mapping":
        expected = dict(_TEST_SCALED_COUNTER_VALUES)
    elif mutation == "completed_epochs_bool":
        expected = _scaled_counter_expectation(completed_epochs=True)
    elif mutation == "completed_epochs_zero":
        expected = _scaled_counter_expectation(completed_epochs=0)
    elif mutation == "step_before_epoch":
        expected = _scaled_counter_expectation(step=1)
    elif mutation == "total_steps_before_step":
        expected = _scaled_counter_expectation(total_steps=1)
    elif mutation == "warmup_negative":
        expected = _scaled_counter_expectation(warmup=-1)
    elif mutation == "warmup_after_total":
        expected = _scaled_counter_expectation(warmup=21)
    else:  # pragma: no cover - parametrization owns the mutations.
        raise AssertionError(mutation)

    with pytest.raises(error_type, match=error_match):
        validator(expected)


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize("mutation", list(_TEST_SCALED_COUNTER_MUTATIONS))
def test_atomic_checkpoint_pair_rejects_unexpected_scaled_counter(
        tmp_path, monkeypatch, prior_pair, mutation):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_scaled_counter_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=rf"producer requires scaled sidecar {mutation}="):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_scaled_counter_writer_for(
                run_config, mutation),
            expected_stage="milestone1",
            expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
            expected_scaled_counters=_scaled_counter_expectation(),
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_accepts_matching_scaled_counters(tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_scaled_counter_writer_for(run_config),
        expected_stage="milestone1",
        expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
        expected_scaled_counters=_scaled_counter_expectation(),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_keeps_omitted_scaled_counter_behavior(tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_scaled_counter_writer_for(
            run_config, "total_steps"),
        expected_stage="milestone1",
        expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    "expected_schema",
    [None, _TEST_METADATA_ONLY_SIDECAR_SCHEMA],
    ids=["omitted", "metadata-only"],
)
def test_atomic_checkpoint_pair_requires_scaled_schema_for_counter_expectation_before_save(
        tmp_path, monkeypatch, expected_schema):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(
            ValueError,
            match="expected_scaled_counters requires expected_sidecar_schema"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_sidecar_schema=expected_schema,
            expected_scaled_counters=_scaled_counter_expectation(),
        )

    assert save_called is False
    assert checkpoint.exists() is False


_TEST_SCALED_DATA_ORDER_VALUES = {
    "order": (2, 0, 1),
    "row_order": (1, 3, 0, 2),
    "batch_rng_state": random.Random(7).getstate(),
}


def _scaled_data_order_expectation(**overrides):
    values = {**_TEST_SCALED_DATA_ORDER_VALUES, **overrides}
    expectation_type = getattr(
        checkpoint_metadata_module,
        "ScaledCheckpointDataOrder",
    )
    return expectation_type(**values)


def _staged_scaled_data_order_writer_for(run_config, mutation=None):
    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        payload = _sidecar_payload_for_schema(
            run_config,
            checkpoint_sha256,
            _TEST_SCALED_TRAINING_STATE_SCHEMA,
        )
        payload.update(_TEST_SCALED_COUNTER_VALUES)
        payload["order"] = list(_TEST_SCALED_DATA_ORDER_VALUES["order"])
        payload["row_order"] = list(
            _TEST_SCALED_DATA_ORDER_VALUES["row_order"])
        payload["batch_rng_state"] = (
            _TEST_SCALED_DATA_ORDER_VALUES["batch_rng_state"])
        if mutation in ("order", "row_order"):
            original = payload[mutation]
            payload[mutation] = original[1:] + original[:1]
        elif mutation == "batch_rng_state":
            rng = random.Random()
            rng.setstate(payload[mutation])
            rng.random()
            payload[mutation] = rng.getstate()
        staged_sidecar = _training_state_path(staged_checkpoint)
        torch.save(payload, staged_sidecar)
        return staged_sidecar

    return write_staged_sidecar


def test_expected_scaled_checkpoint_data_order_accepts_exact():
    validator = getattr(
        checkpoint_metadata_module,
        "validate_expected_scaled_checkpoint_data_order",
    )
    expected = _scaled_data_order_expectation()

    assert validator(expected) == expected


@pytest.mark.parametrize(
    ("mutation", "error_type", "error_match"),
    [
        ("mapping", TypeError, "must be a ScaledCheckpointDataOrder"),
        ("order_list", ValueError, "order.*tuple"),
        ("order_empty", ValueError, "order.*nonempty"),
        ("order_bool", ValueError, "order"),
        ("order_duplicate", ValueError, "order.*permutation"),
        ("row_order_list", ValueError, "row_order.*tuple"),
        ("row_order_empty", ValueError, "row_order.*nonempty"),
        ("row_order_bool", ValueError, "row_order"),
        ("row_order_duplicate", ValueError, "row_order.*permutation"),
        ("batch_rng_state_list", ValueError, "batch_rng_state.*tuple"),
        ("batch_rng_state_invalid", ValueError, "batch_rng_state"),
    ],
)
def test_expected_scaled_checkpoint_data_order_rejects_invalid(
        mutation, error_type, error_match):
    validator = getattr(
        checkpoint_metadata_module,
        "validate_expected_scaled_checkpoint_data_order",
    )
    if mutation == "mapping":
        expected = dict(_TEST_SCALED_DATA_ORDER_VALUES)
    elif mutation == "order_list":
        expected = _scaled_data_order_expectation(order=[2, 0, 1])
    elif mutation == "order_empty":
        expected = _scaled_data_order_expectation(order=())
    elif mutation == "order_bool":
        expected = _scaled_data_order_expectation(order=(True, 0, 1))
    elif mutation == "order_duplicate":
        expected = _scaled_data_order_expectation(order=(0, 0, 1))
    elif mutation == "row_order_list":
        expected = _scaled_data_order_expectation(row_order=[1, 3, 0, 2])
    elif mutation == "row_order_empty":
        expected = _scaled_data_order_expectation(row_order=())
    elif mutation == "row_order_bool":
        expected = _scaled_data_order_expectation(
            row_order=(True, 1, 2, 3))
    elif mutation == "row_order_duplicate":
        expected = _scaled_data_order_expectation(
            row_order=(0, 1, 1, 3))
    elif mutation == "batch_rng_state_list":
        expected = _scaled_data_order_expectation(batch_rng_state=[])
    elif mutation == "batch_rng_state_invalid":
        expected = _scaled_data_order_expectation(
            batch_rng_state=(3, (1,), None))
    else:  # pragma: no cover - parametrization owns the mutations.
        raise AssertionError(mutation)

    with pytest.raises(error_type, match=error_match):
        validator(expected)


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    "mutation", ["order", "row_order", "batch_rng_state"])
def test_atomic_checkpoint_pair_rejects_unexpected_scaled_data_order(
        tmp_path, monkeypatch, prior_pair, mutation):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_scaled_data_order_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match=rf"producer requires scaled sidecar {mutation}"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_scaled_data_order_writer_for(
                run_config, mutation),
            expected_stage="milestone1",
            expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
            expected_scaled_counters=_scaled_counter_expectation(),
            expected_scaled_data_order=_scaled_data_order_expectation(),
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_accepts_matching_scaled_data_order(tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_scaled_data_order_writer_for(run_config),
        expected_stage="milestone1",
        expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
        expected_scaled_counters=_scaled_counter_expectation(),
        expected_scaled_data_order=_scaled_data_order_expectation(),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_keeps_omitted_scaled_data_order_behavior(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_scaled_data_order_writer_for(
            run_config, "row_order"),
        expected_stage="milestone1",
        expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
        expected_scaled_counters=_scaled_counter_expectation(),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    "expected_schema",
    [None, _TEST_METADATA_ONLY_SIDECAR_SCHEMA],
    ids=["omitted", "metadata-only"],
)
def test_atomic_checkpoint_pair_requires_scaled_schema_for_data_order_expectation_before_save(
        tmp_path, monkeypatch, expected_schema):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(
            ValueError,
            match=(
                "expected_scaled_data_order requires "
                "expected_sidecar_schema")):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_sidecar_schema=expected_schema,
            expected_scaled_data_order=_scaled_data_order_expectation(),
        )

    assert save_called is False
    assert checkpoint.exists() is False


_TEST_SCALED_EARLY_STOP_VALUES = {
    "best": 0.5,
    "epochs_without_improvement": 0,
    "patience": 3,
    "min_delta": 0.0,
}


def _scaled_early_stop_expectation(*, state_present=True, **overrides):
    wrapper_type = getattr(
        checkpoint_metadata_module,
        "ScaledCheckpointEarlyStop",
    )
    state = None
    if state_present:
        state_type = getattr(
            checkpoint_metadata_module,
            "ScaledHardBucketEarlyStopState",
        )
        state = state_type(**{
            **_TEST_SCALED_EARLY_STOP_VALUES,
            **overrides,
        })
    return wrapper_type(hard_bucket_state=state)


def _staged_scaled_early_stop_writer_for(
        run_config, *, state_present=True, mutation=None):
    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        payload = _sidecar_payload_for_schema(
            run_config,
            checkpoint_sha256,
            _TEST_SCALED_TRAINING_STATE_SCHEMA,
        )
        payload.update(_TEST_SCALED_COUNTER_VALUES)
        payload["order"] = list(_TEST_SCALED_DATA_ORDER_VALUES["order"])
        payload["row_order"] = list(
            _TEST_SCALED_DATA_ORDER_VALUES["row_order"])
        payload["batch_rng_state"] = (
            _TEST_SCALED_DATA_ORDER_VALUES["batch_rng_state"])
        payload["hard_bucket_early_stop_state"] = (
            dict(_TEST_SCALED_EARLY_STOP_VALUES)
            if state_present else None)
        if mutation == "unexpected_state":
            payload["hard_bucket_early_stop_state"] = dict(
                _TEST_SCALED_EARLY_STOP_VALUES)
        elif mutation in {
            "best", "epochs_without_improvement", "patience", "min_delta",
        }:
            replacements = {
                "best": 0.75,
                "epochs_without_improvement": 1,
                "patience": 4,
                "min_delta": 0.125,
            }
            payload["hard_bucket_early_stop_state"][mutation] = (
                replacements[mutation])
        elif mutation == "min_delta_int":
            payload["hard_bucket_early_stop_state"]["min_delta"] = 0
        elif mutation == "min_delta_negative_zero":
            payload["hard_bucket_early_stop_state"]["min_delta"] = -0.0
        elif mutation is not None:  # pragma: no cover - parametrization owns it.
            raise AssertionError(mutation)
        staged_sidecar = _training_state_path(staged_checkpoint)
        torch.save(payload, staged_sidecar)
        return staged_sidecar

    return write_staged_sidecar


@pytest.mark.parametrize("state_present", [False, True], ids=["latest", "best"])
def test_expected_scaled_checkpoint_early_stop_accepts_exact(state_present):
    validator = getattr(
        checkpoint_metadata_module,
        "validate_expected_scaled_checkpoint_early_stop",
    )
    expected = _scaled_early_stop_expectation(state_present=state_present)

    assert validator(expected) == expected


@pytest.mark.parametrize(
    ("mutation", "error_type", "error_match"),
    [
        ("mapping", TypeError, "must be a ScaledCheckpointEarlyStop"),
        ("state_mapping", TypeError, "hard_bucket_state"),
        ("best_none", ValueError, "best"),
        ("best_bool", ValueError, "best"),
        ("best_int", ValueError, "best"),
        ("best_nonfinite", ValueError, "best"),
        ("misses_bool", ValueError, "epochs_without_improvement"),
        ("misses_negative", ValueError, "epochs_without_improvement"),
        ("patience_bool", ValueError, "patience"),
        ("patience_zero", ValueError, "patience"),
        ("min_delta_bool", ValueError, "min_delta"),
        ("min_delta_int", ValueError, "min_delta"),
        ("min_delta_nonfinite", ValueError, "min_delta"),
    ],
)
def test_expected_scaled_checkpoint_early_stop_rejects_invalid(
        mutation, error_type, error_match):
    validator = getattr(
        checkpoint_metadata_module,
        "validate_expected_scaled_checkpoint_early_stop",
    )
    if mutation == "mapping":
        expected = {"hard_bucket_state": None}
    elif mutation == "state_mapping":
        wrapper_type = getattr(
            checkpoint_metadata_module,
            "ScaledCheckpointEarlyStop",
        )
        expected = wrapper_type(
            hard_bucket_state=dict(_TEST_SCALED_EARLY_STOP_VALUES))
    elif mutation == "best_none":
        expected = _scaled_early_stop_expectation(best=None)
    elif mutation == "best_bool":
        expected = _scaled_early_stop_expectation(best=True)
    elif mutation == "best_int":
        expected = _scaled_early_stop_expectation(best=1)
    elif mutation == "best_nonfinite":
        expected = _scaled_early_stop_expectation(best=float("nan"))
    elif mutation == "misses_bool":
        expected = _scaled_early_stop_expectation(
            epochs_without_improvement=True)
    elif mutation == "misses_negative":
        expected = _scaled_early_stop_expectation(
            epochs_without_improvement=-1)
    elif mutation == "patience_bool":
        expected = _scaled_early_stop_expectation(patience=True)
    elif mutation == "patience_zero":
        expected = _scaled_early_stop_expectation(patience=0)
    elif mutation == "min_delta_bool":
        expected = _scaled_early_stop_expectation(min_delta=False)
    elif mutation == "min_delta_int":
        expected = _scaled_early_stop_expectation(min_delta=0)
    elif mutation == "min_delta_nonfinite":
        expected = _scaled_early_stop_expectation(min_delta=float("inf"))
    else:  # pragma: no cover - parametrization owns the mutations.
        raise AssertionError(mutation)

    with pytest.raises(error_type, match=error_match):
        validator(expected)


_TEST_SCALED_EARLY_STOP_MUTATIONS = (
    (False, "unexpected_state"),
    (True, "best"),
    (True, "epochs_without_improvement"),
    (True, "patience"),
    (True, "min_delta"),
    (True, "min_delta_int"),
    (True, "min_delta_negative_zero"),
)


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("state_present", "mutation"),
    _TEST_SCALED_EARLY_STOP_MUTATIONS,
)
def test_atomic_checkpoint_pair_rejects_unexpected_scaled_early_stop(
        tmp_path, monkeypatch, prior_pair, state_present, mutation):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_scaled_early_stop_writer_for(
                run_config, state_present=state_present),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match="producer requires scaled sidecar "
                  "hard_bucket_early_stop_state"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_scaled_early_stop_writer_for(
                run_config,
                state_present=state_present,
                mutation=mutation,
            ),
            expected_stage="milestone1",
            expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
            expected_scaled_counters=_scaled_counter_expectation(),
            expected_scaled_data_order=_scaled_data_order_expectation(),
            expected_scaled_early_stop=_scaled_early_stop_expectation(
                state_present=state_present),
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("state_present", [False, True], ids=["latest", "best"])
def test_atomic_checkpoint_pair_accepts_matching_scaled_early_stop(
        tmp_path, state_present):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_scaled_early_stop_writer_for(
            run_config, state_present=state_present),
        expected_stage="milestone1",
        expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
        expected_scaled_counters=_scaled_counter_expectation(),
        expected_scaled_data_order=_scaled_data_order_expectation(),
        expected_scaled_early_stop=_scaled_early_stop_expectation(
            state_present=state_present),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    ("state_present", "mutation"),
    [(False, "unexpected_state"), (True, "best")],
    ids=["latest", "best"],
)
def test_atomic_checkpoint_pair_keeps_omitted_scaled_early_stop_behavior(
        tmp_path, state_present, mutation):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_scaled_early_stop_writer_for(
            run_config,
            state_present=state_present,
            mutation=mutation,
        ),
        expected_stage="milestone1",
        expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
        expected_scaled_counters=_scaled_counter_expectation(),
        expected_scaled_data_order=_scaled_data_order_expectation(),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    "expected_schema",
    [None, _TEST_METADATA_ONLY_SIDECAR_SCHEMA],
    ids=["omitted", "metadata-only"],
)
def test_atomic_checkpoint_pair_requires_scaled_schema_for_early_stop_expectation_before_save(
        tmp_path, monkeypatch, expected_schema):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(
            ValueError,
            match=(
                "expected_scaled_early_stop requires "
                "expected_sidecar_schema")):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_sidecar_schema=expected_schema,
            expected_scaled_early_stop=_scaled_early_stop_expectation(),
        )

    assert save_called is False
    assert checkpoint.exists() is False


_TEST_SCALED_TORCH_RNG_STATE = (
    torch.Generator(device="cpu").manual_seed(0).get_state())
_TEST_SCALED_TORCH_RNG_STATE_BYTES = bytes(
    _TEST_SCALED_TORCH_RNG_STATE.tolist())
_TEST_ALTERNATE_TORCH_RNG_STATE = (
    torch.Generator(device="cpu").manual_seed(7).get_state())


def _scaled_torch_rng_expectation(**overrides):
    expectation_type = getattr(
        checkpoint_metadata_module,
        "ScaledCheckpointTorchRngState",
    )
    return expectation_type(**{
        "state_bytes": _TEST_SCALED_TORCH_RNG_STATE_BYTES,
        **overrides,
    })


def _staged_scaled_torch_rng_writer_for(
        run_config, *, state_present, hostile_rng=False):
    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        payload = _sidecar_payload_for_schema(
            run_config,
            checkpoint_sha256,
            _TEST_SCALED_TRAINING_STATE_SCHEMA,
        )
        payload.update(_TEST_SCALED_COUNTER_VALUES)
        payload["order"] = list(_TEST_SCALED_DATA_ORDER_VALUES["order"])
        payload["row_order"] = list(
            _TEST_SCALED_DATA_ORDER_VALUES["row_order"])
        payload["batch_rng_state"] = (
            _TEST_SCALED_DATA_ORDER_VALUES["batch_rng_state"])
        payload["hard_bucket_early_stop_state"] = (
            dict(_TEST_SCALED_EARLY_STOP_VALUES)
            if state_present else None)
        payload["torch_rng_state"] = (
            _TEST_ALTERNATE_TORCH_RNG_STATE
            if hostile_rng else _TEST_SCALED_TORCH_RNG_STATE
        ).clone()
        staged_sidecar = _training_state_path(staged_checkpoint)
        torch.save(payload, staged_sidecar)
        return staged_sidecar

    return write_staged_sidecar


def test_expected_scaled_checkpoint_torch_rng_state_accepts_exact():
    validator = getattr(
        checkpoint_metadata_module,
        "validate_expected_scaled_checkpoint_torch_rng_state",
    )
    expected = _scaled_torch_rng_expectation()

    assert validator(expected) == expected


@pytest.mark.parametrize(
    ("mutation", "error_type", "error_match"),
    [
        ("mapping", TypeError, "must be a ScaledCheckpointTorchRngState"),
        ("bytearray", ValueError, "state_bytes.*bytes"),
        ("empty", ValueError, "state_bytes.*nonempty"),
        ("oversized", ValueError, "state_bytes.*bounded"),
        ("runtime_invalid", ValueError, "current CPU Torch runtime"),
    ],
)
def test_expected_scaled_checkpoint_torch_rng_state_rejects_invalid(
        mutation, error_type, error_match):
    validator = getattr(
        checkpoint_metadata_module,
        "validate_expected_scaled_checkpoint_torch_rng_state",
    )
    if mutation == "mapping":
        expected = {"state_bytes": _TEST_SCALED_TORCH_RNG_STATE_BYTES}
    elif mutation == "bytearray":
        expected = _scaled_torch_rng_expectation(
            state_bytes=bytearray(_TEST_SCALED_TORCH_RNG_STATE_BYTES))
    elif mutation == "empty":
        expected = _scaled_torch_rng_expectation(state_bytes=b"")
    elif mutation == "oversized":
        expected = _scaled_torch_rng_expectation(
            state_bytes=bytes(1024 * 1024 + 1))
    elif mutation == "runtime_invalid":
        expected = _scaled_torch_rng_expectation(state_bytes=b"\x00")
    else:  # pragma: no cover - parametrization owns the mutations.
        raise AssertionError(mutation)

    with pytest.raises(error_type, match=error_match):
        validator(expected)


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize("state_present", [False, True], ids=["latest", "best"])
def test_atomic_checkpoint_pair_rejects_unexpected_scaled_torch_rng_state(
        tmp_path, monkeypatch, prior_pair, state_present):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_scaled_torch_rng_writer_for(
                run_config, state_present=state_present),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match="producer requires scaled sidecar torch_rng_state"):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_scaled_torch_rng_writer_for(
                run_config,
                state_present=state_present,
                hostile_rng=True,
            ),
            expected_stage="milestone1",
            expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
            expected_scaled_counters=_scaled_counter_expectation(),
            expected_scaled_data_order=_scaled_data_order_expectation(),
            expected_scaled_early_stop=_scaled_early_stop_expectation(
                state_present=state_present),
            expected_scaled_torch_rng_state=(
                _scaled_torch_rng_expectation()),
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("state_present", [False, True], ids=["latest", "best"])
def test_atomic_checkpoint_pair_accepts_matching_scaled_torch_rng_state(
        tmp_path, state_present):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_scaled_torch_rng_writer_for(
            run_config, state_present=state_present),
        expected_stage="milestone1",
        expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
        expected_scaled_counters=_scaled_counter_expectation(),
        expected_scaled_data_order=_scaled_data_order_expectation(),
        expected_scaled_early_stop=_scaled_early_stop_expectation(
            state_present=state_present),
        expected_scaled_torch_rng_state=_scaled_torch_rng_expectation(),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize("state_present", [False, True], ids=["latest", "best"])
def test_atomic_checkpoint_pair_keeps_omitted_scaled_torch_rng_behavior(
        tmp_path, state_present):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage="milestone1")

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_scaled_torch_rng_writer_for(
            run_config,
            state_present=state_present,
            hostile_rng=True,
        ),
        expected_stage="milestone1",
        expected_sidecar_schema=_TEST_SCALED_TRAINING_STATE_SCHEMA,
        expected_scaled_counters=_scaled_counter_expectation(),
        expected_scaled_data_order=_scaled_data_order_expectation(),
        expected_scaled_early_stop=_scaled_early_stop_expectation(
            state_present=state_present),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize(
    "expected_schema",
    [None, _TEST_METADATA_ONLY_SIDECAR_SCHEMA],
    ids=["omitted", "metadata-only"],
)
def test_atomic_checkpoint_pair_requires_scaled_schema_for_torch_rng_expectation_before_save(
        tmp_path, monkeypatch, expected_schema):
    checkpoint = tmp_path / "model.pt"
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(
            ValueError,
            match=(
                "expected_scaled_torch_rng_state requires "
                "expected_sidecar_schema")):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_sidecar_schema=expected_schema,
            expected_scaled_torch_rng_state=(
                _scaled_torch_rng_expectation()),
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize("state_present", [False, True], ids=["latest", "best"])
def test_matching_scaled_torch_rng_expectation_keeps_artifact_bytes(
        tmp_path, state_present):
    run_config, state = _canonical_staged_state_case(stage="milestone1")
    baseline = tmp_path / "baseline" / "model.pt"
    expected = tmp_path / "expected" / "model.pt"
    baseline.parent.mkdir()
    expected.parent.mkdir()
    common = {
        "sidecar_writer": _staged_scaled_torch_rng_writer_for(
            run_config, state_present=state_present),
        "expected_stage": "milestone1",
        "expected_sidecar_schema": _TEST_SCALED_TRAINING_STATE_SCHEMA,
        "expected_scaled_counters": _scaled_counter_expectation(),
        "expected_scaled_data_order": _scaled_data_order_expectation(),
        "expected_scaled_early_stop": _scaled_early_stop_expectation(
            state_present=state_present),
    }

    _atomic_torch_save_pair_with_sha256(state, baseline, **common)
    _atomic_torch_save_pair_with_sha256(
        state,
        expected,
        **common,
        expected_scaled_torch_rng_state=_scaled_torch_rng_expectation(),
    )

    assert baseline.read_bytes() == expected.read_bytes()
    assert Path(_training_state_path(baseline)).read_bytes() == Path(
        _training_state_path(expected)).read_bytes()


@pytest.mark.parametrize(
    ("expected_stage", "mutation", "error_type"),
    [
        ("milestone1", "nonmapping", TypeError),
        (None, None, ValueError),
        ("milestone1", "wrong-stage", ValueError),
        ("milestone1", "observation", ValueError),
        ("milestone1", "observation-digest", ValueError),
        ("milestone1", "nonfinite", ValueError),
        ("milestone1", "nonjson", ValueError),
    ],
    ids=[
        "nonmapping",
        "missing-stage-expectation",
        "wrong-stage",
        "current-observation",
        "current-observation-digest",
        "nonfinite",
        "nonjson",
    ],
)
def test_atomic_checkpoint_pair_rejects_invalid_expected_run_config_before_save(
        tmp_path, monkeypatch, expected_stage, mutation, error_type):
    checkpoint = tmp_path / "model.pt"
    run_config, _state = _canonical_staged_state_case(stage="milestone1")
    expected_run_config = deepcopy(run_config)
    if mutation == "nonmapping":
        expected_run_config = False
    elif mutation == "wrong-stage":
        expected_run_config["stage"] = "grpo"
    elif mutation == "observation":
        expected_run_config[MILESTONE1_OBSERVATION_FIELD] = {}
    elif mutation == "observation-digest":
        expected_run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = "a" * 64
    elif mutation == "nonfinite":
        expected_run_config["nonfinite"] = float("nan")
    elif mutation == "nonjson":
        expected_run_config["nonjson"] = {"set-member"}
    save_called = False

    def unexpected_save(*_args, **_kwargs):
        nonlocal save_called
        save_called = True
        raise AssertionError("checkpoint serialization started")

    monkeypatch.setattr(torch, "save", unexpected_save)
    with pytest.raises(error_type, match="expected_run_config"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
            expected_stage=expected_stage,
            expected_run_config=expected_run_config,
        )

    assert save_called is False
    assert checkpoint.exists() is False


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            "missing",
            r"sequential checkpoint must explicitly bind "
            r"run_config\.reasoning_format",
        ),
        (
            None,
            r"declares unsupported reasoning_format=None",
        ),
        (
            False,
            r"declares unsupported reasoning_format=False",
        ),
        (
            "future-v9",
            r"declares unsupported reasoning_format='future-v9'",
        ),
    ],
    ids=["missing", "null", "boolean", "unsupported"],
)
def test_atomic_checkpoint_pair_rejects_invalid_canonical_reasoning_format(
        tmp_path, monkeypatch, prior_pair, mutation, message):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case()

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    candidate_state["embed.weight"][0, 0] += 1
    invalid_config = dict(run_config)
    if mutation == "missing":
        invalid_config.pop("reasoning_format")
    else:
        invalid_config["reasoning_format"] = mutation

    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(invalid_config),
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    "stage",
    [
        "milestone1",
        "grpo",
        "english_continuation",
        "evolved_continuation",
    ],
)
def test_atomic_checkpoint_pair_requires_reasoning_format_for_each_canonical_stage(
        tmp_path, stage):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    run_config.pop("reasoning_format")

    with pytest.raises(
        CheckpointMetadataError,
        match=(
            r"sequential checkpoint must explicitly bind "
            r"run_config\.reasoning_format"
        ),
    ):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )

    assert checkpoint.exists() is False
    assert os.path.exists(_training_state_path(checkpoint)) is False


@pytest.mark.parametrize("reasoning_format", ["think-v1", "thought-legacy"])
def test_atomic_checkpoint_pair_accepts_supported_canonical_reasoning_format(
        tmp_path, reasoning_format):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case()
    run_config["reasoning_format"] = reasoning_format

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize("mutation", ["missing", "future-v9"])
def test_atomic_checkpoint_pair_keeps_noncanonical_reasoning_format_posture(
        tmp_path, mutation):
    checkpoint = tmp_path / "model.pt"
    run_config = _staged_model_config()
    run_config["stage"] = "diagnostic"
    if mutation == "missing":
        run_config.pop("reasoning_format")
    else:
        run_config["reasoning_format"] = mutation

    _atomic_torch_save_pair_with_sha256(
        {"weight": torch.tensor([1.0, 2.0])},
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
@pytest.mark.parametrize("state_kind", ["dense", "mla", "moe"])
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("nan", r"model state 'norm\.weight' contains non-finite values"),
        ("positive-infinity", r"model state 'norm\.weight' contains non-finite values"),
        ("negative-infinity", r"model state 'norm\.weight' contains non-finite values"),
        ("meta", r"model state 'norm\.weight' was not loaded on CPU"),
    ],
    ids=["nan", "positive-infinity", "negative-infinity", "meta-device"],
)
def test_atomic_checkpoint_pair_rejects_unmaterialized_or_nonfinite_canonical_state(
        tmp_path, monkeypatch, prior_pair, state_kind, mutation, message):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    run_config, state = _canonical_staged_state_case(state_kind)
    sidecar_writer = _staged_sidecar_writer_for(run_config)

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=sidecar_writer,
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    candidate_state = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    if mutation == "nan":
        candidate_state["norm.weight"][0] = float("nan")
    elif mutation == "positive-infinity":
        candidate_state["norm.weight"][0] = float("inf")
    elif mutation == "negative-infinity":
        candidate_state["norm.weight"][0] = float("-inf")
    else:
        candidate_state["norm.weight"] = torch.empty_like(
            candidate_state["norm.weight"], device="meta")

    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            candidate_state,
            checkpoint,
            sidecar_writer=sidecar_writer,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        sidecar_stat = os.stat(sidecar, follow_symlinks=False)
        assert (checkpoint_stat.st_dev, checkpoint_stat.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (sidecar_stat.st_dev, sidecar_stat.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert checkpoint_stat.st_nlink == 1
        assert sidecar_stat.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    "stage",
    [
        "milestone1",
        "grpo",
        "english_continuation",
        "evolved_continuation",
    ],
)
@pytest.mark.parametrize("mutation", ["nonfinite", "meta"])
def test_atomic_checkpoint_pair_checks_values_for_each_canonical_stage(
        tmp_path, stage, mutation):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case(stage=stage)
    if mutation == "nonfinite":
        state["norm.weight"][0] = float("nan")
        message = r"model state 'norm\.weight' contains non-finite values"
    else:
        state["norm.weight"] = torch.empty_like(
            state["norm.weight"], device="meta")
        message = r"model state 'norm\.weight' was not loaded on CPU"

    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )

    assert checkpoint.exists() is False
    assert os.path.exists(_training_state_path(checkpoint)) is False


@pytest.mark.parametrize("mutation", ["nonfinite", "meta"])
def test_atomic_checkpoint_pair_keeps_noncanonical_generic_value_posture(
        tmp_path, mutation):
    checkpoint = tmp_path / "model.pt"
    run_config = _staged_model_config()
    run_config["stage"] = "diagnostic"
    if mutation == "nonfinite":
        state = {"weight": torch.tensor([float("nan")])}
    else:
        state = {"weight": torch.empty(1, device="meta")}

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
    )

    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if mutation == "nonfinite":
        assert torch.isnan(loaded["weight"]).all()
    else:
        assert loaded["weight"].device.type == "meta"


@pytest.mark.parametrize(
    "value",
    [torch.finfo(torch.float32).max, torch.finfo(torch.float32).tiny, -0.0],
    ids=["maximum-finite", "minimum-normal", "negative-zero"],
)
def test_atomic_checkpoint_pair_accepts_finite_canonical_boundaries(
        tmp_path, value):
    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case()
    state["norm.weight"][0] = value

    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
    )

    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert torch.equal(loaded["norm.weight"], state["norm.weight"])


def test_atomic_checkpoint_pair_cpu_value_load_uses_held_descriptor(
        tmp_path, monkeypatch):
    import checkpoint_metadata

    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case()
    expected_keys = set(state)
    real_load = checkpoint_metadata.torch.load
    model_loads = []

    def record_load(source, *args, **kwargs):
        loaded = real_load(source, *args, **kwargs)
        if isinstance(loaded, dict) and set(loaded) == expected_keys:
            model_loads.append((
                kwargs.get("map_location"),
                hasattr(source, "read"),
            ))
        return loaded

    monkeypatch.setattr(checkpoint_metadata.torch, "load", record_load)
    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=_staged_sidecar_writer_for(run_config),
    )

    assert model_loads == [("meta", True), ("cpu", True)]


def test_checkpoint_model_state_value_scan_is_chunk_bounded(monkeypatch):
    real_isfinite = torch.isfinite
    observed_chunk_sizes = []

    def record_isfinite(tensor):
        observed_chunk_sizes.append(tensor.numel())
        return real_isfinite(tensor)

    monkeypatch.setattr(torch, "isfinite", record_isfinite)
    state = {
        "weight": torch.ones(
            MODEL_STATE_FINITE_SCAN_CHUNK_ELEMENTS * 2 + 3),
        "integer": torch.ones(5, dtype=torch.int64),
    }

    validate_checkpoint_model_state_values(
        state,
        checkpoint_path="held-checkpoint.pt",
    )

    assert observed_chunk_sizes == [
        MODEL_STATE_FINITE_SCAN_CHUNK_ELEMENTS,
        MODEL_STATE_FINITE_SCAN_CHUNK_ELEMENTS,
        3,
    ]


def test_atomic_checkpoint_pair_keeps_schema_error_precedence_over_values(
        tmp_path, monkeypatch):
    import checkpoint_metadata

    checkpoint = tmp_path / "model.pt"
    run_config, state = _canonical_staged_state_case()
    state["norm.weight"] = torch.full(
        state["norm.weight"].shape,
        float("nan"),
        dtype=torch.float64,
    )
    real_load = checkpoint_metadata.torch.load
    model_load_locations = []

    def record_load(source, *args, **kwargs):
        loaded = real_load(source, *args, **kwargs)
        if isinstance(loaded, dict) and "norm.weight" in loaded:
            model_load_locations.append(kwargs.get("map_location"))
        return loaded

    monkeypatch.setattr(checkpoint_metadata.torch, "load", record_load)
    with pytest.raises(
        CheckpointMetadataError,
        match=r"model state 'norm\.weight' dtype torch\.float64",
    ):
        _atomic_torch_save_pair_with_sha256(
            state,
            checkpoint,
            sidecar_writer=_staged_sidecar_writer_for(run_config),
        )

    assert model_load_locations == ["meta"]
    assert checkpoint.exists() is False
    assert os.path.exists(_training_state_path(checkpoint)) is False


@pytest.mark.parametrize("state_kind", ["dense", "mla", "moe"])
def test_atomic_checkpoint_pair_accepts_valid_canonical_state_schema(
        tmp_path, state_kind):
    checkpoint = tmp_path / "model.pt"
    run_config = _staged_model_config()
    run_config["stage"] = "milestone1"
    if state_kind == "mla":
        run_config["use_mla"] = True
    elif state_kind == "moe":
        run_config.update({"use_moe": True, "num_experts": 2})
    model = TinyLanguageModel(
        vocab_size=run_config["vocab_size"],
        **{field: run_config[field] for field in ARCHITECTURE_FIELDS},
    )

    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        return save_metadata_sidecar(
            staged_checkpoint,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    _atomic_torch_save_pair_with_sha256(
        model.state_dict(),
        checkpoint,
        sidecar_writer=write_staged_sidecar,
    )

    assert checkpoint.is_file()
    assert os.path.isfile(_training_state_path(checkpoint))


def test_atomic_checkpoint_pair_keeps_noncanonical_generic_mapping(tmp_path):
    checkpoint = tmp_path / "model.pt"
    run_config = _staged_model_config()
    run_config["stage"] = "diagnostic"

    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        return save_metadata_sidecar(
            staged_checkpoint,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
        )

    state = {"weight": torch.tensor([1.0, 2.0])}
    _atomic_torch_save_pair_with_sha256(
        state,
        checkpoint,
        sidecar_writer=write_staged_sidecar,
    )

    loaded = torch.load(
        checkpoint, map_location="cpu", weights_only=True)
    assert loaded.keys() == state.keys()
    assert torch.equal(loaded["weight"], state["weight"])


@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
def test_atomic_checkpoint_pair_requires_staged_state_dict_mapping(
        tmp_path, monkeypatch, prior_pair):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"

    def write_staged_sidecar(staged_checkpoint, checkpoint_sha256):
        return save_metadata_sidecar(
            staged_checkpoint,
            _staged_model_config(),
            checkpoint_sha256=checkpoint_sha256,
        )

    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    if prior_pair:
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=write_staged_sidecar,
        )
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()

    real_replace = os.replace
    public_replace_calls = []

    def record_replace(source, destination):
        if os.path.abspath(destination) in {
            os.path.abspath(checkpoint),
            os.path.abspath(sidecar),
        }:
            public_replace_calls.append(
                (os.fspath(source), os.fspath(destination)))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match="must contain a model state-dict mapping"):
        _atomic_torch_save_pair_with_sha256(
            ["not", "a", "state", "mapping"],
            checkpoint,
            sidecar_writer=write_staged_sidecar,
        )

    assert public_replace_calls == []
    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    ("checkpoint_existed", "sidecar_existed"),
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
    ids=["fresh", "checkpoint-only", "sidecar-only", "prior-pair"],
)
def test_atomic_checkpoint_pair_rolls_back_checkpoint_replace_then_raise(
        tmp_path, monkeypatch, checkpoint_existed, sidecar_existed):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    if checkpoint_existed:
        checkpoint.write_bytes(b"prior-checkpoint")
    if sidecar_existed:
        sidecar.write_bytes(b"prior-sidecar")
    prior_checkpoint_stat = (
        os.stat(checkpoint, follow_symlinks=False)
        if checkpoint_existed else None)
    prior_sidecar_stat = (
        os.stat(sidecar, follow_symlinks=False)
        if sidecar_existed else None)
    real_replace = os.replace
    replace_calls = 0

    def replace_then_raise_on_first(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        result = real_replace(source, destination)
        if replace_calls == 1:
            raise OSError("injected post-effect checkpoint rename failure")
        return result

    monkeypatch.setattr(os, "replace", replace_then_raise_on_first)
    with pytest.raises(
            CheckpointMetadataError,
            match="checkpoint publication failed.*prior live paths restored"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([6.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert replace_calls >= 1
    if checkpoint_existed:
        assert checkpoint.read_bytes() == b"prior-checkpoint"
        restored = os.stat(checkpoint, follow_symlinks=False)
        assert (restored.st_dev, restored.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert restored.st_nlink == 1
    else:
        assert checkpoint.exists() is False
    if sidecar_existed:
        assert sidecar.read_bytes() == b"prior-sidecar"
        restored = os.stat(sidecar, follow_symlinks=False)
        assert (restored.st_dev, restored.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert restored.st_nlink == 1
    else:
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_rolls_back_first_replace_before_effect(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
    prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)
    real_replace = os.replace
    replace_calls = 0

    def fail_first_replace(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 1:
            raise OSError("injected pre-effect checkpoint rename failure")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_first_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match="checkpoint publication failed.*prior live paths restored"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([7.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert sidecar.read_bytes() == b"prior-sidecar"
    restored_checkpoint = os.stat(checkpoint, follow_symlinks=False)
    restored_sidecar = os.stat(sidecar, follow_symlinks=False)
    assert (restored_checkpoint.st_dev, restored_checkpoint.st_ino) == (
        prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
    assert (restored_sidecar.st_dev, restored_sidecar.st_ino) == (
        prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
    assert restored_checkpoint.st_nlink == 1
    assert restored_sidecar.st_nlink == 1
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_reports_first_replace_rollback_failure(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    real_replace = os.replace
    replace_calls = 0

    def fail_checkpoint_publication_and_rollback(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 1:
            result = real_replace(source, destination)
            raise OSError("injected post-effect checkpoint rename failure")
        if replace_calls == 2:
            raise OSError("injected checkpoint rollback failure")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_checkpoint_publication_and_rollback)
    with pytest.raises(
            CheckpointMetadataError,
            match="checkpoint publication failed and rollback failed"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([8.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert replace_calls >= 3
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    ("checkpoint_existed", "sidecar_existed"),
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
    ids=["fresh", "checkpoint-only", "sidecar-only", "prior-pair"],
)
def test_atomic_checkpoint_pair_rolls_back_caught_second_replace(
        tmp_path, monkeypatch, checkpoint_existed, sidecar_existed):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    if checkpoint_existed:
        checkpoint.write_bytes(b"prior-checkpoint")
    if sidecar_existed:
        sidecar.write_bytes(b"prior-sidecar")
    prior_checkpoint_stat = (
        os.stat(checkpoint, follow_symlinks=False)
        if checkpoint_existed else None)
    prior_sidecar_stat = (
        os.stat(sidecar, follow_symlinks=False)
        if sidecar_existed else None)

    real_replace = os.replace
    replace_calls = 0

    def fail_second_replace(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError("injected second rename failure")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_second_replace)
    with pytest.raises(
            CheckpointMetadataError,
            match="sidecar publication failed.*prior live paths restored"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([1.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert replace_calls >= 2
    if checkpoint_existed:
        assert checkpoint.read_bytes() == b"prior-checkpoint"
        restored = os.stat(checkpoint, follow_symlinks=False)
        assert (restored.st_dev, restored.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert restored.st_nlink == 1
    else:
        assert checkpoint.exists() is False
    if sidecar_existed:
        assert sidecar.read_bytes() == b"prior-sidecar"
        restored = os.stat(sidecar, follow_symlinks=False)
        assert (restored.st_dev, restored.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert restored.st_nlink == 1
    else:
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_restores_after_sidecar_replace_then_raise(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
    prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)
    real_replace = os.replace
    replace_calls = 0

    def replace_then_raise_on_second(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        result = real_replace(source, destination)
        if replace_calls == 2:
            raise OSError("injected post-effect second rename failure")
        return result

    monkeypatch.setattr(os, "replace", replace_then_raise_on_second)
    with pytest.raises(
            CheckpointMetadataError,
            match="sidecar publication failed.*prior live paths restored"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([2.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert sidecar.read_bytes() == b"prior-sidecar"
    restored_checkpoint = os.stat(checkpoint, follow_symlinks=False)
    restored_sidecar = os.stat(sidecar, follow_symlinks=False)
    assert (restored_checkpoint.st_dev, restored_checkpoint.st_ino) == (
        prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
    assert (restored_sidecar.st_dev, restored_sidecar.st_ino) == (
        prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
    assert restored_checkpoint.st_nlink == 1
    assert restored_sidecar.st_nlink == 1
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("target", ["checkpoint", "sidecar"])
@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
def test_atomic_checkpoint_pair_rolls_back_postpublication_rewrite(
        tmp_path, monkeypatch, target, prior_pair):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        checkpoint.write_bytes(b"prior-checkpoint")
        sidecar.write_bytes(b"prior-sidecar")
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    real_replace = os.replace
    rewrote = False

    def replace_then_rewrite(source, destination):
        nonlocal rewrote
        result = real_replace(source, destination)
        if os.path.abspath(destination) == os.path.abspath(sidecar) and not rewrote:
            victim = checkpoint if target == "checkpoint" else sidecar
            victim.write_bytes(f"postpublication-{target}-rewrite".encode())
            rewrote = True
        return result

    monkeypatch.setattr(os, "replace", replace_then_rewrite)
    with pytest.raises(
            CheckpointMetadataError,
            match=(
                "post-publication validation failed.*"
                "prior live paths restored")):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([9.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert rewrote is True
    if prior_pair:
        assert checkpoint.read_bytes() == b"prior-checkpoint"
        assert sidecar.read_bytes() == b"prior-sidecar"
        restored_checkpoint = os.stat(checkpoint, follow_symlinks=False)
        restored_sidecar = os.stat(sidecar, follow_symlinks=False)
        assert (restored_checkpoint.st_dev, restored_checkpoint.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (restored_sidecar.st_dev, restored_sidecar.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert restored_checkpoint.st_nlink == 1
        assert restored_sidecar.st_nlink == 1
    else:
        assert checkpoint.exists() is False
        assert sidecar.exists() is False
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_reports_postpublication_rollback_failure(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    real_replace = os.replace
    replace_calls = 0

    def rewrite_then_fail_rollback(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        result = real_replace(source, destination)
        if replace_calls == 2:
            checkpoint.write_bytes(b"postpublication-checkpoint-rewrite")
        elif replace_calls == 3:
            raise OSError("injected post-publication rollback failure")
        return result

    monkeypatch.setattr(os, "replace", rewrite_then_fail_rollback)
    with pytest.raises(
            CheckpointMetadataError,
            match="post-publication validation failed and rollback failed"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([10.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert replace_calls >= 4
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize("target", ["checkpoint", "sidecar"])
@pytest.mark.parametrize(
    "fault",
    ["unlink", "symlink", "hardlink", "replacement"],
)
def test_atomic_checkpoint_pair_rolls_back_postpublication_path_fault(
        tmp_path, monkeypatch, target, fault):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
    prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)
    victim = checkpoint if target == "checkpoint" else sidecar
    attacker_path = tmp_path / f"{target}-{fault}-attacker"
    real_replace = os.replace
    injected = False

    def replace_then_fault(source, destination):
        nonlocal injected
        result = real_replace(source, destination)
        if os.path.abspath(destination) == os.path.abspath(sidecar) and not injected:
            if fault == "unlink":
                victim.unlink()
            elif fault == "symlink":
                victim.unlink()
                attacker_path.write_bytes(b"redirected-public-bytes")
                victim.symlink_to(attacker_path)
            elif fault == "hardlink":
                os.link(victim, attacker_path)
            else:
                attacker_path.write_bytes(b"replacement-public-bytes")
                real_replace(attacker_path, victim)
            injected = True
        return result

    monkeypatch.setattr(os, "replace", replace_then_fault)
    with pytest.raises(
            CheckpointMetadataError,
            match=(
                "post-publication validation failed.*"
                "prior live paths restored")):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([11.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert injected is True
    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert sidecar.read_bytes() == b"prior-sidecar"
    restored_checkpoint = os.stat(checkpoint, follow_symlinks=False)
    restored_sidecar = os.stat(sidecar, follow_symlinks=False)
    assert (restored_checkpoint.st_dev, restored_checkpoint.st_ino) == (
        prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
    assert (restored_sidecar.st_dev, restored_sidecar.st_ino) == (
        prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
    assert restored_checkpoint.st_nlink == 1
    assert restored_sidecar.st_nlink == 1
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_refuses_when_prior_backup_fails(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    replace_calls = 0
    real_replace = os.replace

    def record_replace(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        return real_replace(source, destination)

    def fail_backup_link(_source, _destination, **_kwargs):
        raise OSError("injected prior backup failure")

    monkeypatch.setattr(os, "replace", record_replace)
    monkeypatch.setattr(os, "link", fail_backup_link)
    with pytest.raises(
            CheckpointMetadataError,
            match="failed to preserve prior live paths before publication"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([3.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert replace_calls == 0
    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert sidecar.read_bytes() == b"prior-sidecar"
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_reports_rollback_failure(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    real_replace = os.replace
    replace_calls = 0

    def fail_publication_and_rollback(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError("injected second rename failure")
        if replace_calls == 3:
            raise OSError("injected rollback failure")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_publication_and_rollback)
    with pytest.raises(
            CheckpointMetadataError,
            match="sidecar publication failed and rollback failed"):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([4.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )

    assert replace_calls >= 3
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_atomic_checkpoint_pair_success_removes_private_backup_links(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    real_link = os.link
    link_calls = []

    def record_link(source, destination, **kwargs):
        link_calls.append((os.fspath(source), os.fspath(destination)))
        return real_link(source, destination, **kwargs)

    monkeypatch.setattr(os, "link", record_link)
    _, checkpoint_sha256, published_sidecar, sidecar_sha256 = (
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([5.0])},
            checkpoint,
            sidecar_writer=_write_staged_digest_sidecar,
        )
    )

    assert len(link_calls) == 2
    assert os.stat(checkpoint, follow_symlinks=False).st_nlink == 1
    assert os.stat(sidecar, follow_symlinks=False).st_nlink == 1
    assert published_sidecar == str(sidecar)
    assert _sha256_file(str(checkpoint)) == checkpoint_sha256
    assert _sha256_file(str(sidecar)) == sidecar_sha256
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing", "did not produce"),
        ("redirected", "must return the exact staged"),
        ("symlink", "regular non-symlink"),
        ("checkpoint_hardlink", "single-link"),
        ("sidecar_hardlink", "single-link"),
        ("checkpoint_mutation", "changed during sidecar construction"),
    ],
)
def test_atomic_checkpoint_pair_rejects_hostile_sidecar_writer(
        tmp_path, failure, message):
    checkpoint = tmp_path / "model.pt"
    sidecar = tmp_path / "model.train_state.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")

    def hostile_writer(staged_checkpoint, checkpoint_sha256):
        expected = _training_state_path(staged_checkpoint)
        if failure == "missing":
            return expected
        if failure == "redirected":
            redirected = os.path.join(
                os.path.dirname(staged_checkpoint), "redirected.pt")
            torch.save({
                "checkpoint_sha256": checkpoint_sha256,
                "run_config": _staged_model_config(),
            }, redirected)
            return redirected
        if failure == "symlink":
            os.symlink(staged_checkpoint, expected)
            return expected
        torch.save({
            "checkpoint_sha256": checkpoint_sha256,
            "run_config": _staged_model_config(),
        }, expected)
        if failure == "checkpoint_hardlink":
            os.link(staged_checkpoint, tmp_path / "checkpoint-alias.pt")
            return expected
        if failure == "sidecar_hardlink":
            os.link(expected, tmp_path / "sidecar-alias.pt")
            return expected
        with open(staged_checkpoint, "ab") as handle:
            handle.write(b"mutation")
        return expected

    with pytest.raises(CheckpointMetadataError, match=message):
        _atomic_torch_save_pair_with_sha256(
            {"weight": torch.tensor([3.0])},
            checkpoint,
            sidecar_writer=hostile_writer,
        )

    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert sidecar.read_bytes() == b"prior-sidecar"
    assert list(tmp_path.glob(".model.pt.tmp.*")) == []


def test_paired_training_state_rejects_replaced_checkpoint(tmp_path):
    checkpoint = tmp_path / "model.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    state = {"checkpoint_sha256": _sha256_file(str(checkpoint))}
    torch.save({"weight": torch.tensor([2.0])}, checkpoint)

    torch.save(state, _training_state_path(str(checkpoint)))
    with pytest.raises(
            CheckpointMetadataError,
            match="checkpoint SHA-256 mismatch"):
        _snapshot_pair(str(checkpoint))


@contextmanager
def _interrupt_scaled_run_after_one_epoch(monkeypatch):
    """Leave the first planned epoch's checkpoint pair available to resume."""
    real_shuffle_rows = LazySFTBatches.shuffle_rows
    shuffle_calls = 0

    def interrupt_before_second_epoch(batches, rng):
        nonlocal shuffle_calls
        shuffle_calls += 1
        if shuffle_calls == 2:
            raise RuntimeError("planned test interruption after one epoch")
        return real_shuffle_rows(batches, rng)

    with monkeypatch.context() as scoped:
        scoped.setattr(
            LazySFTBatches,
            "shuffle_rows",
            interrupt_before_second_epoch,
        )
        yield


def _rebind_saved_observation_to_run_config(run_config):
    """Keep a deliberately mutated resume artifact internally hash-coherent."""
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    clean_run_config = dict(run_config)
    clean_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    clean_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        clean_run_config)
    digest_payload = dict(observation)
    digest_payload.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(digest_payload)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]


def test_converted_fresh_resume_and_new_corpus_warm_start_runtime(
        tmp_path, monkeypatch):
    import json
    import train_scaled

    source_jsonl = tmp_path / "source.jsonl"
    target_jsonl = tmp_path / "target.jsonl"
    tokenizer = tmp_path / "tokenizer.json"
    source_checkpoint = tmp_path / "source.pt"
    target_checkpoint = tmp_path / "target.pt"
    rows = [
        {"instruction": f"q{i}",
         "response": f"<thought>reason {i}</thought> answer {i}"}
        for i in range(4)
    ]
    target_jsonl.write_text(
        "".join(json.dumps({**row, "instruction": f"new {i}"}) + "\n"
                for i, row in enumerate(rows)),
        encoding="utf-8",
    )
    common = dict(
        epochs=1, batch_size=2, seq_len=32, d_model=16, num_heads=4,
        n_layers=1, seed=2**32,
    )
    convert_calls = []

    def convert_to_jsonl(_dataset, output, require_verification=True):
        convert_calls.append((output, require_verification))
        with open(output, "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows)

    monkeypatch.setattr(
        train_scaled, "_load_c_converter", lambda: convert_to_jsonl)

    real_snapshot = train_scaled.snapshot_checkpoint_bundle

    @contextmanager
    def replace_live_bundle_after_capture(expected_checkpoint):
        sidecar_path = _training_state_path(str(expected_checkpoint))
        checkpoint_bytes = expected_checkpoint.read_bytes()
        tokenizer_bytes = tokenizer.read_bytes()
        with open(sidecar_path, "rb") as handle:
            sidecar_bytes = handle.read()
        captured_paths = []

        @contextmanager
        def raced_snapshot(*args, **kwargs):
            checkpoint_arg = args[0] if args else kwargs["checkpoint_path"]
            with real_snapshot(*args, **kwargs) as snapshot:
                assert os.fspath(checkpoint_arg) == str(expected_checkpoint)
                expected_checkpoint.write_bytes(b"replacement checkpoint")
                with open(sidecar_path, "wb") as handle:
                    handle.write(b"replacement sidecar")
                tokenizer.write_bytes(b"replacement tokenizer")
                captured_paths.append(os.fspath(checkpoint_arg))
                yield snapshot

        monkeypatch.setattr(
            train_scaled, "snapshot_checkpoint_bundle", raced_snapshot)
        try:
            yield captured_paths
        finally:
            monkeypatch.setattr(
                train_scaled, "snapshot_checkpoint_bundle", real_snapshot)
            expected_checkpoint.write_bytes(checkpoint_bytes)
            with open(sidecar_path, "wb") as handle:
                handle.write(sidecar_bytes)
            tokenizer.write_bytes(tokenizer_bytes)

    train_scaled.run(
        "unused.json", str(source_jsonl), str(tokenizer),
        str(source_checkpoint), rebuild_tokenizer=True,
        prebuilt_jsonl=False, **common)

    # Resume validation and batch loading must share the held JSONL identity.
    # A replacement immediately after the saved digest comparison is rejected,
    # never trained under the already-validated digest.
    source_jsonl_bytes = source_jsonl.read_bytes()
    resume_replacement = tmp_path / "resume-replacement.jsonl"
    resume_replacement.write_text(
        json.dumps({
            "instruction": "replacement",
            "response": "<thought>replacement</thought> replacement",
        }) + "\n",
        encoding="utf-8",
    )
    real_fingerprint_check = train_scaled._assert_saved_input_fingerprints

    def replace_jsonl_after_fingerprint(*args, **kwargs):
        result = real_fingerprint_check(*args, **kwargs)
        os.replace(resume_replacement, source_jsonl)
        return result

    with monkeypatch.context() as race:
        race.setattr(
            train_scaled,
            "_assert_saved_input_fingerprints",
            replace_jsonl_after_fingerprint,
        )
        with pytest.raises(RuntimeError, match="training JSONL changed"):
            train_scaled.run(
                "unused.json", str(source_jsonl), str(tokenizer),
                str(source_checkpoint), resume=True, prebuilt_jsonl=True,
                **common)
    source_jsonl.write_bytes(source_jsonl_bytes)

    with replace_live_bundle_after_capture(source_checkpoint) as resume_capture:
        train_scaled.run(
            "unused.json", str(source_jsonl), str(tokenizer),
            str(source_checkpoint), resume=True, prebuilt_jsonl=True, **common)
    assert resume_capture == [str(source_checkpoint)]
    source_state = _snapshot_sidecar(str(source_checkpoint))
    source_run_config = dict(source_state["run_config"])
    source_observation = source_run_config["milestone1_stage_observation"]
    assert source_observation["schema"] == "milestone1-stage-observation-v1"
    assert source_observation["producer"] == "train_scaled"
    assert source_observation["execution"]["seed"] == 2**32
    assert source_observation["execution"]["numpy_random_seed"] == 2**32
    assert source_observation["checkpoint_sha256"] == source_state[
        "checkpoint_sha256"]
    assert source_observation["update_count"] == 2
    assert source_observation["segments"][-1]["kind"] == "fresh"
    assert source_observation["segments"][-1]["end_step"] == 2
    assert source_state["warmup"] == source_state["total_steps"] == 2
    assert source_run_config["milestone1_stage_observation_sha256"] == (
        source_observation["observation_sha256"])
    source_model = TinyLanguageModel(
        vocab_size=source_run_config["vocab_size"],
        **{
            field: source_run_config[field]
            for field in ARCHITECTURE_FIELDS
        },
    )
    source_model.load_state_dict(torch.load(
        source_checkpoint, map_location="cpu", weights_only=True))
    source_sidecar_evidence = validate_stage_sidecar_payload(
        "milestone1",
        source_state,
        source_run_config,
        checkpoint_sha256=_sha256_file(str(source_checkpoint)),
        model=source_model,
    )
    assert source_sidecar_evidence[
        "milestone_run_config_semantics_bound"] is True
    assert source_sidecar_evidence[
        "milestone_run_config_bound_field_count"] == 11
    assert source_sidecar_evidence["scheduler_replayed"] is True
    assert source_sidecar_evidence["python_rng_runtime_restorable"] is True
    assert source_sidecar_evidence["python_rng_seed_state_replayed"] is True
    assert len(source_sidecar_evidence[
        "python_rng_seed_state_sha256"]) == 64
    assert source_sidecar_evidence["numpy_rng_runtime_restorable"] is True
    assert source_sidecar_evidence["numpy_rng_seed_state_replayed"] is True
    assert len(source_sidecar_evidence[
        "numpy_rng_seed_state_sha256"]) == 64
    assert source_sidecar_evidence["torch_cpu_rng_runtime_restorable"] is True
    assert source_sidecar_evidence["optimizer_runtime_loadable"] is True
    assert source_sidecar_evidence["data_order_replayed"] is True
    assert source_sidecar_evidence["batch_order_replayed"] is True
    assert source_sidecar_evidence["batch_rng_state_replayed"] is True
    assert source_sidecar_evidence["row_order_replayed"] is True
    assert source_sidecar_evidence["row_batch_cardinality_bound"] is True
    assert source_sidecar_evidence[
        "row_batch_cardinality_mode"] == "unbucketed_exact"
    assert source_sidecar_evidence["row_order_minimum_count"] == 3
    assert source_sidecar_evidence["row_order_maximum_count"] == 4
    assert source_sidecar_evidence["successful_update_order_replayed"] is True
    assert source_sidecar_evidence["successful_update_epoch_count"] == 1
    assert source_sidecar_evidence["successful_update_count"] == 2
    assert source_sidecar_evidence["skipped_batch_slot_count"] == 0
    assert len(source_sidecar_evidence[
        "successful_update_schedule_sha256"]) == 64
    save_metadata_sidecar(str(source_checkpoint), source_run_config)
    expected_init_checkpoint_sha256 = _sha256_file(str(source_checkpoint))
    expected_init_state_sha256 = _sha256_file(
        _training_state_path(str(source_checkpoint)))
    target_common = {**common, "epochs": 3}
    with replace_live_bundle_after_capture(source_checkpoint) as init_capture:
        with _interrupt_scaled_run_after_one_epoch(monkeypatch):
            with pytest.raises(
                    RuntimeError,
                    match="planned test interruption after one epoch"):
                train_scaled.run(
                    "unused.json", str(target_jsonl), str(tokenizer),
                    str(target_checkpoint),
                    init_checkpoint_path=str(source_checkpoint),
                    prebuilt_jsonl=True, **target_common)
    assert init_capture == [str(source_checkpoint)]

    target_state = _snapshot_sidecar(str(target_checkpoint))
    assert source_state["completed_epochs"] == 1
    assert _snapshot_sidecar(
        str(source_checkpoint))["metadata_only"] is True
    assert target_state["completed_epochs"] == 1
    assert target_state["run_config"]["jsonl_sha256"] == _sha256_file(
        str(target_jsonl))
    assert target_state["run_config"]["jsonl_sha256"] != source_run_config[
        "jsonl_sha256"]
    assert target_state["run_config"]["init_checkpoint_sha256"] == (
        expected_init_checkpoint_sha256)
    assert target_state["run_config"][
        "init_checkpoint_training_state_sha256"] == expected_init_state_sha256
    target_observation = target_state["run_config"][
        "milestone1_stage_observation"]
    assert target_observation["initialization"] == {
        "mode": "warm_start",
        "checkpoint_sha256": expected_init_checkpoint_sha256,
        "sidecar_sha256": expected_init_state_sha256,
    }
    assert target_observation["update_count"] == 2

    # Resume twice through real publications. The original warm-start parent
    # pair remains part of the run identity rather than disappearing when the
    # current resume run_config is rebuilt.
    with _interrupt_scaled_run_after_one_epoch(monkeypatch):
        with pytest.raises(
                RuntimeError,
                match="planned test interruption after one epoch"):
            train_scaled.run(
                "unused.json", str(target_jsonl), str(tokenizer),
                str(target_checkpoint), resume=True, prebuilt_jsonl=True,
                **target_common)
    resumed_once = _snapshot_sidecar(str(target_checkpoint))
    assert resumed_once["completed_epochs"] == 2
    assert {
        "init_checkpoint_sha256": resumed_once["run_config"].get(
            "init_checkpoint_sha256"),
        "init_checkpoint_training_state_sha256": resumed_once[
            "run_config"].get("init_checkpoint_training_state_sha256"),
    } == {
        "init_checkpoint_sha256": expected_init_checkpoint_sha256,
        "init_checkpoint_training_state_sha256": expected_init_state_sha256,
    }

    train_scaled.run(
        "unused.json", str(target_jsonl), str(tokenizer),
        str(target_checkpoint), resume=True, prebuilt_jsonl=True,
        **target_common)
    resumed_twice = _snapshot_sidecar(str(target_checkpoint))
    assert resumed_twice["completed_epochs"] == 3
    assert {
        "init_checkpoint_sha256": resumed_twice["run_config"].get(
            "init_checkpoint_sha256"),
        "init_checkpoint_training_state_sha256": resumed_twice[
            "run_config"].get("init_checkpoint_training_state_sha256"),
    } == {
        "init_checkpoint_sha256": expected_init_checkpoint_sha256,
        "init_checkpoint_training_state_sha256": expected_init_state_sha256,
    }
    assert resumed_twice["run_config"][MILESTONE1_OBSERVATION_FIELD][
        "initialization"] == target_observation["initialization"]
    assert resumed_twice["run_config"][MILESTONE1_OBSERVATION_FIELD][
        "update_count"] == 6
    resumed_segments = resumed_twice["run_config"][
        MILESTONE1_OBSERVATION_FIELD]["segments"]
    assert len(resumed_segments) == 3
    assert all(
        segment["runtime"]["cudnn_benchmark"] is False
        and segment["runtime"]["cudnn_deterministic"] is True
        for segment in resumed_segments
    )
    assert convert_calls == [(str(source_jsonl), True)]


def _create_interrupted_scaled_resume_pair(
        tmp_path, monkeypatch, *, warm_start):
    import train_scaled

    jsonl_path, tokenizer_path = _scaled_run_inputs(tmp_path)
    checkpoint = tmp_path / "resume-target.pt"
    common = dict(
        epochs=2,
        batch_size=1,
        seq_len=32,
        d_model=16,
        num_heads=4,
        n_layers=1,
        prebuilt_jsonl=True,
        device="cpu",
    )
    init_checkpoint_path = None
    if warm_start:
        init_checkpoint = tmp_path / "warm-start-parent.pt"
        train_scaled.run(
            "unused.json",
            str(jsonl_path),
            str(tokenizer_path),
            str(init_checkpoint),
            **{**common, "epochs": 1},
        )
        init_checkpoint_path = str(init_checkpoint)
    with _interrupt_scaled_run_after_one_epoch(monkeypatch):
        with pytest.raises(
                RuntimeError,
                match="planned test interruption after one epoch"):
            train_scaled.run(
                "unused.json",
                str(jsonl_path),
                str(tokenizer_path),
                str(checkpoint),
                init_checkpoint_path=init_checkpoint_path,
                **common,
            )
    state = _snapshot_sidecar(str(checkpoint))
    assert state["completed_epochs"] == 1
    return jsonl_path, tokenizer_path, checkpoint, common


def _assert_scaled_resume_rejected_before_state_load(
        monkeypatch, jsonl_path, tokenizer_path, checkpoint, common):
    import train_scaled

    state_path = _training_state_path(str(checkpoint))
    checkpoint_before = checkpoint.read_bytes()
    sidecar_before = Path(state_path).read_bytes()
    resume_events = []
    real_model_load = TinyLanguageModel.load_state_dict
    real_optimizer_load = torch.optim.AdamW.load_state_dict
    real_publish = train_scaled._atomic_torch_save_pair_with_sha256

    def tracked_model_load(model, *args, **kwargs):
        resume_events.append("model.load_state_dict")
        return real_model_load(model, *args, **kwargs)

    def tracked_optimizer_load(optimizer, *args, **kwargs):
        resume_events.append("optimizer.load_state_dict")
        return real_optimizer_load(optimizer, *args, **kwargs)

    def tracked_publish(*args, **kwargs):
        resume_events.append("checkpoint publication")
        return real_publish(*args, **kwargs)

    with monkeypatch.context() as tracked:
        tracked.setattr(TinyLanguageModel, "load_state_dict", tracked_model_load)
        tracked.setattr(
            torch.optim.AdamW, "load_state_dict", tracked_optimizer_load)
        tracked.setattr(
            train_scaled,
            "_atomic_torch_save_pair_with_sha256",
            tracked_publish,
        )
        with pytest.raises(
                RuntimeError,
                match=r"warm[-_ ]start|initialization|init_checkpoint"):
            train_scaled.run(
                "unused.json",
                str(jsonl_path),
                str(tokenizer_path),
                str(checkpoint),
                resume=True,
                **common,
            )

    assert resume_events == []
    assert checkpoint.read_bytes() == checkpoint_before
    assert Path(state_path).read_bytes() == sidecar_before


@pytest.mark.parametrize(
    "lineage_mutation",
    ["missing", "partial", "null", "malformed", "mismatched"],
)
def test_scaled_warm_start_resume_rejects_invalid_saved_parent_pair_before_load(
        tmp_path, monkeypatch, lineage_mutation):
    import train_scaled

    jsonl_path, tokenizer_path, checkpoint, common = (
        _create_interrupted_scaled_resume_pair(
            tmp_path, monkeypatch, warm_start=True))
    state_path = _training_state_path(str(checkpoint))
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    run_config = state["run_config"]
    checkpoint_field = "init_checkpoint_sha256"
    sidecar_field = "init_checkpoint_training_state_sha256"
    if lineage_mutation == "missing":
        run_config.pop(checkpoint_field)
        run_config.pop(sidecar_field)
    elif lineage_mutation == "partial":
        run_config.pop(sidecar_field)
    elif lineage_mutation == "null":
        run_config[checkpoint_field] = None
        run_config[sidecar_field] = None
    elif lineage_mutation == "malformed":
        run_config[checkpoint_field] = "not-a-sha256"
        run_config[sidecar_field] = "also-not-a-sha256"
    else:
        run_config[checkpoint_field] = "a" * 64
        run_config[sidecar_field] = "b" * 64
    _rebind_saved_observation_to_run_config(run_config)
    torch.save(state, state_path)
    _assert_scaled_resume_rejected_before_state_load(
        monkeypatch, jsonl_path, tokenizer_path, checkpoint, common)


@pytest.mark.parametrize(
    "lineage_mutation",
    ["checkpoint_only", "sidecar_only", "null_placeholders"],
)
def test_scaled_scratch_resume_rejects_parent_fields_before_load(
        tmp_path, monkeypatch, lineage_mutation):
    jsonl_path, tokenizer_path, checkpoint, common = (
        _create_interrupted_scaled_resume_pair(
            tmp_path, monkeypatch, warm_start=False))
    state_path = _training_state_path(str(checkpoint))
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    run_config = state["run_config"]
    if lineage_mutation == "checkpoint_only":
        run_config["init_checkpoint_sha256"] = "a" * 64
    elif lineage_mutation == "sidecar_only":
        run_config["init_checkpoint_training_state_sha256"] = "b" * 64
    else:
        run_config["init_checkpoint_sha256"] = None
        run_config["init_checkpoint_training_state_sha256"] = None
    _rebind_saved_observation_to_run_config(run_config)
    torch.save(state, state_path)
    _assert_scaled_resume_rejected_before_state_load(
        monkeypatch, jsonl_path, tokenizer_path, checkpoint, common)


def test_scaled_scratch_resume_keeps_warm_start_parent_pair_absent(
        tmp_path, monkeypatch):
    import train_scaled

    jsonl_path, tokenizer_path, checkpoint, common = (
        _create_interrupted_scaled_resume_pair(
            tmp_path, monkeypatch, warm_start=False))
    train_scaled.run(
        "unused.json",
        str(jsonl_path),
        str(tokenizer_path),
        str(checkpoint),
        resume=True,
        **common,
    )
    resumed_state = _snapshot_sidecar(str(checkpoint))
    resumed_run_config = resumed_state["run_config"]
    assert resumed_state["completed_epochs"] == 2
    assert "init_checkpoint_sha256" not in resumed_run_config
    assert "init_checkpoint_training_state_sha256" not in resumed_run_config
    assert resumed_run_config[MILESTONE1_OBSERVATION_FIELD][
        "initialization"] == {
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        }


def test_hard_bucket_early_stop_state_restores_patience_window(tmp_path):
    stopper = HardBucketEarlyStop(patience=2)
    assert not stopper.update(0.75)
    assert not stopper.update(0.75)
    state = _hard_bucket_early_stop_state(stopper)

    restored = HardBucketEarlyStop(patience=2)
    _restore_hard_bucket_early_stop_state(
        restored,
        state,
        str(tmp_path / "model.train_state.pt"),
    )

    assert restored.best == 0.75
    assert restored.epochs_without_improvement == 1
    assert restored.update(0.75)


def test_scaled_resume_refuses_legacy_state_without_stage_observation(tmp_path):
    import train_scaled

    jsonl_path, tokenizer_path = _scaled_run_inputs(tmp_path)
    checkpoint = tmp_path / "legacy-prefix.pt"
    common = dict(
        epochs=1,
        batch_size=1,
        seq_len=32,
        d_model=16,
        num_heads=4,
        n_layers=1,
        prebuilt_jsonl=True,
        device="cpu",
    )
    train_scaled.run(
        "unused.json",
        str(jsonl_path),
        str(tokenizer_path),
        str(checkpoint),
        **common,
    )
    state_path = _training_state_path(str(checkpoint))
    with pytest.raises(
        RuntimeError,
        match="execution or settings differ",
    ):
        train_scaled.run(
            "unused.json",
            str(jsonl_path),
            str(tokenizer_path),
            str(checkpoint),
            resume=True,
            hard_bucket_metric_fn=lambda: 1.0,
            **common,
        )
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    state["run_config"].pop("milestone1_stage_observation")
    state["run_config"].pop("milestone1_stage_observation_sha256")
    torch.save(state, state_path)

    with pytest.raises(
        RuntimeError,
        match="valid milestone1-stage-observation-v1 is required",
    ):
        train_scaled.run(
            "unused.json",
            str(jsonl_path),
            str(tokenizer_path),
            str(checkpoint),
            resume=True,
            **common,
        )


def _scaled_run_inputs(tmp_path):
    tokenizer = ReasoningTokenizer.train(
        ["question\n<thought>reason</thought> answer"] * 30,
        vocab_size=512,
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    jsonl_path = tmp_path / "data.jsonl"
    jsonl_path.write_text(
        '{"instruction":"question","response":"<thought>reason</thought> answer"}\n',
        encoding="utf-8",
    )
    return jsonl_path, tokenizer_path


def test_scaled_run_rejects_all_ignore_shifted_batch_before_adamw_step(
        tmp_path, monkeypatch):
    import train_scaled

    jsonl_path, tokenizer_path = _scaled_run_inputs(tmp_path)
    checkpoint = tmp_path / "model.pt"
    batch = SFTBatch(
        input_ids=torch.tensor([[1, 2, 3, 0]]),
        labels=torch.full((1, 4), IGNORE_INDEX, dtype=torch.long),
        attention_mask=torch.tensor([[True, True, True, False]]),
    )
    monkeypatch.setattr(
        train_scaled, "build_batches", lambda *_args, **_kwargs: ([batch], 1))
    steps = []
    real_step = torch.optim.AdamW.step

    def tracked_step(optimizer, *args, **kwargs):
        steps.append(True)
        return real_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", tracked_step)

    with pytest.raises(RuntimeError, match="no trainable shifted response targets"):
        train_scaled.run(
            "unused.json", str(jsonl_path), str(tokenizer_path),
            str(checkpoint), epochs=1, batch_size=1, seq_len=8,
            d_model=16, num_heads=4, n_layers=1,
            prebuilt_jsonl=True, device="cpu")

    assert steps == []
    assert not checkpoint.exists()


def test_scaled_run_restores_train_mode_after_hard_bucket_evaluator(
        tmp_path, monkeypatch):
    import train_scaled

    jsonl_path, tokenizer_path = _scaled_run_inputs(tmp_path)
    checkpoint = tmp_path / "model.pt"
    batch = SFTBatch(
        input_ids=torch.tensor([[1, 2, 3, 0]]),
        labels=torch.tensor([[IGNORE_INDEX, 2, 3, IGNORE_INDEX]]),
        attention_mask=torch.tensor([[True, True, True, False]]),
    )
    monkeypatch.setattr(
        train_scaled, "build_batches", lambda *_args, **_kwargs: ([batch], 1))
    created = {}
    real_create = train_scaled.create_train_from_scratch_trainer

    def capture_trainer(*args, **kwargs):
        trainer = real_create(*args, **kwargs)
        created["trainer"] = trainer
        return trainer

    monkeypatch.setattr(
        train_scaled, "create_train_from_scratch_trainer", capture_trainer)
    evaluator_entry_modes = []

    def hard_bucket_metric():
        model = created["trainer"].model
        evaluator_entry_modes.append(model.training)
        model.eval()
        return float(len(evaluator_entry_modes))

    train_scaled.run(
        "unused.json", str(jsonl_path), str(tokenizer_path),
        str(checkpoint), epochs=2, batch_size=1, seq_len=8,
        d_model=16, num_heads=4, n_layers=1,
        prebuilt_jsonl=True, device="cpu",
        hard_bucket_metric_fn=hard_bucket_metric,
        early_stop_patience=3)

    assert evaluator_entry_modes == [True, True]
    assert created["trainer"].model.training is True


def test_scaled_run_logs_epoch_group_telemetry_without_per_batch_sync(
        tmp_path, capsys):
    import json
    import train_scaled

    jsonl_path, tokenizer_path = _scaled_run_inputs(tmp_path)
    checkpoint = tmp_path / "model.pt"

    train_scaled.run(
        "unused.json", str(jsonl_path), str(tokenizer_path),
        str(checkpoint), epochs=1, batch_size=1, seq_len=32,
        d_model=16, num_heads=4, n_layers=1,
        prebuilt_jsonl=True, device="cpu")

    telemetry_lines = [
        line.removeprefix("sft_group_telemetry ")
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("sft_group_telemetry ")
    ]
    assert len(telemetry_lines) == 1
    telemetry = json.loads(telemetry_lines[0])
    assert telemetry["epoch"] == 1
    assert telemetry["epochs"] == 1
    assert len(telemetry["batch_wins"]) == 4
    assert len(telemetry["token_counts"]) == 4
    assert len(telemetry["mean_cross_entropy"]) == 4
    assert sum(telemetry["batch_wins"]) == 1
    assert sum(telemetry["token_counts"]) > 0
    assert telemetry["active_groups"] == [0, 3]
    sidecar = _snapshot_sidecar(str(checkpoint))
    assert sidecar["run_config"][MILESTONE1_OBSERVATION_FIELD][
        "settings"]["loss"]["num_groups"] == 4


def test_training_state_loads_with_safe_weights_only_by_default(tmp_path, monkeypatch):
    import checkpoint_metadata

    checkpoint = tmp_path / "model.pt"
    torch.save({"weight": torch.ones(1)}, checkpoint)
    state_path = _training_state_path(str(checkpoint))
    torch.save({
        "checkpoint_sha256": _sha256_file(str(checkpoint)),
        "run_config": {},
        "optimizer_state_dict": {},
    }, state_path)
    calls = []
    real_load = checkpoint_metadata.torch.load

    def wrapped_load(*args, **kwargs):
        calls.append(kwargs.get("weights_only"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(checkpoint_metadata.torch, "load", wrapped_load)

    _snapshot_sidecar(str(checkpoint))

    assert calls == [True]


def test_training_state_metadata_only_sidecar_remains_explicit(tmp_path):
    checkpoint = tmp_path / "model.pt"
    torch.save({"weight": torch.ones(1)}, checkpoint)
    save_metadata_sidecar(checkpoint, {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 2,
        "n_kv_heads": 4,
        "seq_len": 32,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    })

    state = _snapshot_sidecar(str(checkpoint))
    assert state["metadata_only"] is True


def test_training_state_legacy_pickle_requires_explicit_trust(tmp_path):
    checkpoint = tmp_path / "model.pt"
    torch.save({"weight": torch.ones(1)}, checkpoint)
    state_path = _training_state_path(str(checkpoint))
    torch.save({
        "checkpoint_sha256": _sha256_file(str(checkpoint)),
        "run_config": {},
        "legacy": _UnsafeLegacyState(),
    }, state_path)

    with pytest.raises(
            CheckpointMetadataError,
            match="requires unsafe pickle globals"):
        _snapshot_sidecar(str(checkpoint))

    trusted = _snapshot_sidecar(str(checkpoint), trust=True)
    assert isinstance(trusted["legacy"], _UnsafeLegacyState)


def test_mps_memory_summary_uses_torch_mps_counters(monkeypatch):
    import train_scaled

    class FakeMps:
        @staticmethod
        def current_allocated_memory():
            return 2 * 1024 * 1024

        @staticmethod
        def driver_allocated_memory():
            return 3 * 1024 * 1024

        @staticmethod
        def recommended_max_memory():
            return 8 * 1024 * 1024

    monkeypatch.setattr(train_scaled.torch, "mps", FakeMps, raising=False)

    assert train_scaled._mps_memory_summary(torch.device("mps")) == (
        "mps_current=2.0MiB mps_driver=3.0MiB mps_recommended=8.0MiB")


def test_synchronize_device_calls_mps_only_for_mps(monkeypatch):
    import train_scaled

    calls = []

    class FakeMps:
        @staticmethod
        def synchronize():
            calls.append("sync")

    monkeypatch.setattr(train_scaled.torch, "mps", FakeMps, raising=False)

    train_scaled._synchronize_device(torch.device("cpu"))
    assert calls == []
    train_scaled._synchronize_device(torch.device("mps"))
    assert calls == ["sync"]


def test_empty_mps_cache_after_checkpoint_is_opt_in(monkeypatch):
    import train_scaled

    calls = []

    class FakeMps:
        @staticmethod
        def empty_cache():
            calls.append("empty")

    monkeypatch.setattr(train_scaled.torch, "mps", FakeMps, raising=False)

    train_scaled._maybe_empty_mps_cache(torch.device("mps"), enabled=False)
    assert calls == []
    train_scaled._maybe_empty_mps_cache(torch.device("cpu"), enabled=True)
    assert calls == []
    train_scaled._maybe_empty_mps_cache(torch.device("mps"), enabled=True)
    assert calls == ["empty"]


def test_apply_deterministic_algorithms_is_opt_in(monkeypatch):
    import train_scaled

    calls = []

    def fake_use_deterministic_algorithms(enabled, warn_only=False):
        calls.append((enabled, warn_only))

    monkeypatch.setattr(
        train_scaled.torch, "use_deterministic_algorithms",
        fake_use_deterministic_algorithms)

    train_scaled._apply_deterministic_algorithms(False)
    assert calls == []
    train_scaled._apply_deterministic_algorithms(True)
    assert calls == [(True, False)]


def test_deterministic_sdpa_context_uses_math_backend(monkeypatch):
    import train_scaled

    calls = []
    events = []

    class FakeContext:
        def __init__(self, backends):
            self.backends = backends

        def __enter__(self):
            events.append(("enter", self.backends))

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", self.backends))
            return False

    class FakeBackend:
        MATH = "math"

    class FakeAttention:
        SDPBackend = FakeBackend

        @staticmethod
        def sdpa_kernel(backends):
            calls.append(backends)
            return FakeContext(backends)

    monkeypatch.setattr(train_scaled.torch.nn, "attention", FakeAttention, raising=False)

    with train_scaled._deterministic_sdpa_context(False):
        events.append("disabled")
    assert calls == []

    with train_scaled._deterministic_sdpa_context(True):
        events.append("enabled")

    assert calls == [["math"]]
    assert events == ["disabled", ("enter", ["math"]), "enabled", ("exit", ["math"])]


def test_run_uses_resumable_training_state_sidecar():
    import train_scaled

    source = inspect.getsource(train_scaled.run)

    assert "snapshot_checkpoint_bundle(" in source
    assert "checkpoint_bundle.open_checkpoint()" in source
    assert "optimizer.load_state_dict" in source
    assert "start_epoch" in source
    assert "for epoch in range(start_epoch, epochs):" in source
    assert "_save_training_state(" in source

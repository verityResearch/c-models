"""Tests for the bounded English-judge QLoRA fit probe."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_english_judge_qlora_fit_probe as probe  # noqa: E402


def _canonical_bytes(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def _record(
    role: str,
    index: int,
    source_index: int,
    *,
    layer: str = "semantic",
    passed: bool = True,
    derives: bool = True,
    rule_used: bool = True,
) -> dict:
    expected = (
        {"errors": [], "passed": passed}
        if role == probe.SEMANTIC_ROLE
        else {"derives": derives, "errors": [], "rule_used": rule_used}
    )
    target = _canonical_bytes(expected).decode("utf-8")
    source = hashlib.sha256(f"source-{source_index}".encode()).hexdigest()
    marker = hashlib.sha256(f"marker-{index}".encode()).hexdigest()[:16]
    return {
        "schema": probe.RECORD_SCHEMA,
        "record_id": f"record-{index}",
        "role": role,
        "layer": layer if role == probe.SEMANTIC_ROLE else "thought",
        "source_fingerprint": source,
        "family_name": f"family-{source_index % 3}",
        "mutation": "none",
        "marker": marker,
        "expected": expected,
        "target_sha256": hashlib.sha256(target.encode()).hexdigest(),
        "messages": [
            {"role": "system", "content": "Judge exactly."},
            {"role": "user", "content": f"Evaluate case {index}."},
            {"role": "assistant", "content": target},
        ],
    }


def _write_corpus(
    root: Path,
    records: list[dict],
    role: str,
    *,
    protected_fixture_consumed: bool = False,
) -> Path:
    root.mkdir()
    file_name = (
        "semantic-adversarial.sft.jsonl"
        if role == probe.SEMANTIC_ROLE else "thought.sft.jsonl"
    )
    corpus = root / file_name
    payload = b"".join(_canonical_bytes(record) + b"\n" for record in records)
    corpus.write_bytes(payload)
    corpus.chmod(0o444)
    corpus_key = probe.CORPUS_KEYS[role]
    body = {
        "schema": probe.CORPUS_SCHEMA,
        "non_authoritative": True,
        "source_count": len({record["source_fingerprint"] for record in records}),
        "corpora": {
            corpus_key: {
                "file_name": file_name,
                "byte_length": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "records": len(records),
                "records_sha256": probe.canonical_sha256(records),
            },
        },
        "protected_fixture_consumed": protected_fixture_consumed,
        "scored_failure_rows_consumed": False,
        "training_run_authority": False,
        "model_authority": False,
    }
    manifest = {**body, "manifest_sha256": probe.canonical_sha256(body)}
    manifest_path = root / "manifest.json"
    manifest_path.write_bytes(json.dumps(
        manifest, indent=2, sort_keys=True).encode() + b"\n")
    manifest_path.chmod(0o444)
    return root


def test_load_bound_corpus_replays_immutable_manifest(tmp_path):
    records = [_record(probe.SEMANTIC_ROLE, index, index // 2)
               for index in range(8)]
    root = _write_corpus(
        tmp_path / "corpus", records, probe.SEMANTIC_ROLE)

    observed, binding = probe.load_bound_corpus(
        root, probe.SEMANTIC_ROLE)

    assert observed == records
    assert binding["corpus"]["records"] == 8
    assert binding["manifest"]["manifest_sha256"]
    assert binding["protected_fixture_consumed"] is False
    assert binding["scored_failure_rows_consumed"] is False


def test_load_bound_corpus_rejects_protected_or_mutable_inputs(tmp_path):
    records = [_record(probe.THOUGHT_ROLE, index, index)
               for index in range(3)]
    protected = _write_corpus(
        tmp_path / "protected", records, probe.THOUGHT_ROLE,
        protected_fixture_consumed=True)
    with pytest.raises(ValueError, match="protected_fixture_consumed"):
        probe.load_bound_corpus(protected, probe.THOUGHT_ROLE)

    mutable = _write_corpus(
        tmp_path / "mutable", records, probe.THOUGHT_ROLE)
    (mutable / "thought.sft.jsonl").chmod(0o644)
    with pytest.raises(ValueError, match="mode 0444"):
        probe.load_bound_corpus(mutable, probe.THOUGHT_ROLE)


def test_source_split_keeps_every_source_in_one_arm():
    records = []
    for source_index in range(200):
        for layer in ("semantic", "adversarial"):
            records.append(_record(
                probe.SEMANTIC_ROLE,
                len(records),
                source_index,
                layer=layer,
                passed=bool(len(records) % 2),
            ))

    training, evaluation, binding = probe.split_source_disjoint(
        records, probe.SEMANTIC_ROLE, 20)

    training_sources = {record["source_fingerprint"] for record in training}
    evaluation_sources = {record["source_fingerprint"] for record in evaluation}
    assert training_sources
    assert evaluation_sources
    assert training_sources.isdisjoint(evaluation_sources)
    assert binding["source_count"] == 200
    assert binding["training_source_count"] + \
        binding["evaluation_source_count"] == 200


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 3

    @staticmethod
    def apply_chat_template(messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is False
        return "".join(
            f"<{message['role']}>{message['content']}</{message['role']}>"
            for message in messages)

    @staticmethod
    def __call__(
        text,
        *,
        add_special_tokens,
        return_attention_mask,
        return_offsets_mapping=False,
    ):
        assert add_special_tokens is False
        assert return_attention_mask is False
        result = {"input_ids": list(text.encode("utf-8"))}
        if return_offsets_mapping:
            result["offset_mapping"] = [
                (index, index + 1) for index in range(len(text))]
        return result


class _ReplayTokenizer(_FakeTokenizer):
    chat_template = "test-template-v1"
    pad_token_id = 0
    eos_token_id = 3
    bos_token_id = 1
    unk_token_id = 2
    all_special_ids = [0, 1, 2, 3]
    padding_side = "right"
    truncation_side = "right"
    model_max_length = 4096
    vocab_size = 256
    vocab_files_names = {"tokenizer_file": "tokenizer.json"}

    @staticmethod
    def get_vocab():
        return {f"byte-{index}": index for index in range(256)}

    @staticmethod
    def decode(input_ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        return bytes(input_ids).decode("utf-8")

    def __len__(self):
        return 256


class _DriftReplayTokenizer(_ReplayTokenizer):
    @staticmethod
    def __call__(
        text,
        *,
        add_special_tokens,
        return_attention_mask,
        return_offsets_mapping=False,
    ):
        result = _ReplayTokenizer.__call__(
            text,
            add_special_tokens=add_special_tokens,
            return_attention_mask=return_attention_mask,
            return_offsets_mapping=return_offsets_mapping,
        )
        result["input_ids"] = list(result["input_ids"])
        result["input_ids"][0] += 1
        return result


class _BoundaryMergingTokenizer(_FakeTokenizer):
    @staticmethod
    def apply_chat_template(messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is False
        return "".join(
            f"<{message['role']}> "
            f"{message['content']}</{message['role']}>"
            for message in messages)

    @staticmethod
    def __call__(
        text,
        *,
        add_special_tokens,
        return_attention_mask,
        return_offsets_mapping=False,
    ):
        assert add_special_tokens is False
        assert return_attention_mask is False
        input_ids = []
        offsets = []
        index = 0
        while index < len(text):
            width = 3 if text.startswith(' {"', index) else 1
            input_ids.append(sum(ord(value) for value in text[index:index + width]))
            offsets.append((index, index + width))
            index += width
        result = {"input_ids": input_ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


def test_render_masks_exact_prefix_and_retains_assistant_suffix():
    record = _record(probe.SEMANTIC_ROLE, 1, 1)

    rendered = probe.render_training_example(
        _FakeTokenizer(), record, max_seq_length=4096)

    labels = rendered["labels"]
    first_target = next(index for index, value in enumerate(labels)
                        if value != -100)
    assert all(value == -100 for value in labels[:first_target])
    assert labels[first_target:] == rendered["input_ids"][first_target:]
    assert rendered["target_tokens"] > len(
        record["messages"][2]["content"])
    assert rendered["assistant_boundary_token_overlaps_prefix"] is False


def test_render_labels_boundary_token_that_merges_prefix_and_target():
    record = _record(probe.SEMANTIC_ROLE, 1, 1)

    rendered = probe.render_training_example(
        _BoundaryMergingTokenizer(), record, max_seq_length=4096)

    first_target = next(index for index, value in enumerate(rendered["labels"])
                        if value != -100)
    assert first_target > 0
    assert all(value == -100 for value in rendered["labels"][:first_target])
    assert rendered["assistant_boundary_token_overlaps_prefix"] is True


def test_render_fails_closed_on_truncation():
    record = _record(probe.THOUGHT_ROLE, 1, 1)

    with pytest.raises(ValueError, match="above max"):
        probe.render_training_example(
            _FakeTokenizer(), record, max_seq_length=32)


def test_select_longest_is_balanced_by_stratum():
    records = []
    for stratum in ("a", "b"):
        for index, length in enumerate((10, 50, 30)):
            records.append({
                "record_id": f"{stratum}-{index}",
                "stratum": stratum,
                "sequence_tokens": length,
            })

    selected = probe.select_longest_per_stratum(records, 2)

    assert [record["record_id"] for record in selected] == [
        "a-1", "a-2", "b-1", "b-2"]


def test_collator_right_pads_inputs_masks_and_labels():
    batch = probe.collate_tokenized([
        {"input_ids": [1, 2], "labels": [-100, 2]},
        {"input_ids": [3], "labels": [3]},
    ], pad_token_id=9)

    assert torch.equal(batch["input_ids"], torch.tensor([[1, 2], [3, 9]]))
    assert torch.equal(batch["attention_mask"], torch.tensor([[1, 1], [1, 0]]))
    assert torch.equal(batch["labels"], torch.tensor([[-100, 2], [3, -100]]))


def test_save_snapshot_tokenizer_mirrors_and_replays_exactly(
        tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    tokenizer = _ReplayTokenizer()
    records = [_record(probe.SEMANTIC_ROLE, index, index)
               for index in range(3)]
    expected = probe.tokenize_records(tokenizer, records, 4096)
    import transformers
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _ReplayTokenizer(),
    )

    observed = probe.save_snapshot_tokenizer(
        snapshot,
        tmp_path / "saved",
        tokenizer=tokenizer,
        records=records,
        expected_tokenized=expected,
        max_seq_length=4096,
    )

    assert observed["schema"] == probe.TOKENIZER_REPLAY_SCHEMA
    assert observed["records"] == 3
    assert observed["authority"] is False
    assert (tmp_path / "saved" / "tokenizer.json").read_bytes() == b"{}\n"


def test_save_snapshot_tokenizer_rejects_reload_projection_drift(
        tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    tokenizer = _ReplayTokenizer()
    records = [_record(probe.THOUGHT_ROLE, 1, 1)]
    expected = probe.tokenize_records(tokenizer, records, 4096)
    import transformers
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _DriftReplayTokenizer(),
    )

    with pytest.raises(ValueError, match="not exactly equivalent"):
        probe.save_snapshot_tokenizer(
            snapshot,
            tmp_path / "saved",
            tokenizer=tokenizer,
            records=records,
            expected_tokenized=expected,
            max_seq_length=4096,
        )


def test_publish_staging_is_immutable_and_refuses_overwrite(tmp_path):
    staging = tmp_path / ".staging"
    staging.mkdir()
    artifact = staging / "artifact.json"
    artifact.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "published"

    probe.publish_staging(staging, output)

    assert stat.S_IMODE(output.stat().st_mode) == 0o555
    assert stat.S_IMODE((output / "artifact.json").stat().st_mode) == 0o444
    second = tmp_path / ".second"
    second.mkdir()
    (second / "artifact.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        probe.publish_staging(second, output)
    output.chmod(0o755)
    (output / "artifact.json").chmod(0o644)


def test_parse_args_requires_exact_revision_and_absent_output(tmp_path):
    common = [
        "--corpus-dir", str(tmp_path / "corpus"),
        "--role", probe.THOUGHT_ROLE,
        "--base-repository", "example/model",
        "--model-cache-dir", str(tmp_path / "cache"),
        "--output-dir", str(tmp_path / "output"),
    ]
    with pytest.raises(ValueError, match="exact lowercase Git SHA"):
        probe._parse_args([*common, "--base-revision", "main"])

    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(SystemExit):
        probe._parse_args([
            *common, "--base-revision", "a" * 40,
        ])


_SNAPSHOT_REVISION = "b" * 40
_SHARD = "model-00001-of-00001.safetensors"
_INDEX = "model.safetensors.index.json"


def _model_snapshot(tmp_path, monkeypatch, *, cached=False):
    """Synthetic bytes only; replace the Hub client, never fetch a model."""
    root = (tmp_path / "models--example--base" / "snapshots"
            if cached else tmp_path) / _SNAPSHOT_REVISION
    root.mkdir(parents=True)
    files = {
        _INDEX: json.dumps({"metadata": {"total_size": 8},
                            "weight_map": {"layer.weight": _SHARD}}).encode(),
        _SHARD: b"fixture!",
        "config.json": b"{}\n",
    }
    for name, payload in files.items():
        if cached:
            target = root.parent.parent / "blobs" / hashlib.sha256(payload).hexdigest()
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(payload)
            (root / name).symlink_to(os.path.relpath(target, root))
        else:
            (root / name).write_bytes(payload)
    client = ModuleType("huggingface_hub")

    def download(**kwargs):
        assert kwargs["revision"] == _SNAPSHOT_REVISION
        assert kwargs["local_files_only"] is True
        return str(root)

    def network_forbidden(*args, **kwargs):
        pytest.fail("synthetic snapshot test attempted a Hub API request")

    monkeypatch.setattr(client, "snapshot_download", download, raising=False)
    monkeypatch.setattr(client, "HfApi", network_forbidden, raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", client)
    return root, files


def _acquire_snapshot(root):
    return probe.acquire_model_snapshot(
        "example/base", _SNAPSHOT_REVISION, root.parent,
        local_files_only=True,
    )


@pytest.mark.parametrize("cached", [False, True])
def test_snapshot_index_preserves_valid_binding_bytes(tmp_path, monkeypatch, cached):
    root, files = _model_snapshot(tmp_path, monkeypatch, cached=cached)
    observed, binding = _acquire_snapshot(root)
    inventory = [{"path": name, "byte_length": len(files[name]),
                  "sha256": hashlib.sha256(files[name]).hexdigest()}
                 for name in sorted(files)]
    assert observed == root
    assert binding == {
        "repository": "example/base", "revision": _SNAPSHOT_REVISION,
        "license": None, "gated": False, "private": False,
        "allow_patterns": list(probe.MODEL_ALLOW_PATTERNS),
        "ignore_patterns": list(probe.MODEL_IGNORE_PATTERNS),
        "files": inventory, "files_sha256": probe.canonical_sha256(inventory),
        "weight_shards": 1, "total_bytes": sum(len(v) for v in files.values()),
    }


@pytest.mark.parametrize("entry", [
    "../model-escape.safetensors", "/tmp/model-escape.safetensors",
    "sub/model-escape.safetensors", "..\\model-escape.safetensors",
    "C:\\model-escape.safetensors", "model-escape.safetensors/../x",
    "model-escape.bin", "model-escape.safetensors\u0000", "", None, 7, [], {},
])
def test_snapshot_index_rejects_unsafe_shard_names(tmp_path, monkeypatch, entry):
    root, _ = _model_snapshot(tmp_path, monkeypatch)
    (root / _INDEX).write_text(json.dumps({"weight_map": {"w": entry}}))
    with pytest.raises(ValueError, match="checkpoint index"):
        _acquire_snapshot(root)


@pytest.mark.parametrize("raw", [
    b"not-json", b"\xff", b"[]", b"null", b"{}", b'{"weight_map":[]}',
    b'{"weight_map":{}}', b'{"weight_map":null}',
    b'{"weight_map":{"w":"model-00001-of-00001.safetensors"},"weight_map":{}}',
    b'{"weight_map":{"w":"model-00001-of-00001.safetensors","w":"x"}}',
    b'{"metadata":{"total_size":NaN},"weight_map":{"w":"model-00001-of-00001.safetensors"}}',
    b'{"metadata":{"total_size":1e999},"weight_map":{"w":"model-00001-of-00001.safetensors"}}',
    b'{"metadata":[],"weight_map":{"w":"model-00001-of-00001.safetensors"}}',
    b'{"weight_map":{"":"model-00001-of-00001.safetensors"}}',
    b"[" * 2000 + b"]" * 2000,
], ids=["syntax", "utf8", "array", "null", "missing-map", "map-array",
        "empty-map", "null-map", "duplicate-map", "duplicate-tensor",
        "nan", "float-overflow", "metadata-array", "empty-tensor", "deep-nesting"])
def test_snapshot_index_rejects_malformed_json(tmp_path, monkeypatch, raw):
    root, _ = _model_snapshot(tmp_path, monkeypatch)
    (root / _INDEX).write_bytes(raw)
    with pytest.raises(ValueError, match="checkpoint index"):
        _acquire_snapshot(root)


@pytest.mark.parametrize("extra", [
    "model-unreferenced.safetensors", "model.safetensors",
    "pytorch_model.bin", "pytorch_model.bin.index.json", "other.index.json",
])
def test_snapshot_index_rejects_unbound_loading_alternatives(
        tmp_path, monkeypatch, extra):
    root, _ = _model_snapshot(tmp_path, monkeypatch)
    (root / extra).write_bytes(b"unbound fixture")
    with pytest.raises(ValueError, match="checkpoint index"):
        _acquire_snapshot(root)


def test_snapshot_index_rejects_missing_shards_before_inventory(tmp_path, monkeypatch):
    root, _ = _model_snapshot(tmp_path, monkeypatch)
    (root / _INDEX).write_text(json.dumps({
        "weight_map": {"w": "model-missing.safetensors"}}))
    monkeypatch.setattr(probe, "file_inventory",
                        lambda *_: pytest.fail("hashed before index preflight"))
    with pytest.raises(ValueError, match="checkpoint index"):
        _acquire_snapshot(root)


@pytest.mark.parametrize("name", [_INDEX, _SHARD])
def test_snapshot_index_rejects_external_symlink_targets(tmp_path, monkeypatch, name):
    root, files = _model_snapshot(tmp_path, monkeypatch, cached=True)
    outside = tmp_path / "outside"
    outside.write_bytes(files[name])
    (root / name).unlink()
    (root / name).symlink_to(outside)
    with pytest.raises(ValueError, match="checkpoint index"):
        _acquire_snapshot(root)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="native FIFO fixture")
@pytest.mark.parametrize("name", [_INDEX, _SHARD])
@pytest.mark.parametrize("cached", [False, True])
def test_snapshot_index_rejects_fifos_before_hashing(tmp_path, monkeypatch, name, cached):
    root, _ = _model_snapshot(tmp_path, monkeypatch, cached=cached)
    target = (root / name).resolve()
    target.unlink()
    os.mkfifo(target)
    monkeypatch.setattr(probe, "file_inventory",
                        lambda *_: pytest.fail("hashed a special file"))
    with pytest.raises(ValueError, match="checkpoint index"):
        _acquire_snapshot(root)


def test_snapshot_index_size_is_bounded_before_inventory(tmp_path, monkeypatch):
    root, _ = _model_snapshot(tmp_path, monkeypatch)
    with (root / _INDEX).open("wb") as handle:
        handle.seek(8 * 1024 * 1024)
        handle.write(b" ")
    monkeypatch.setattr(probe, "file_inventory",
                        lambda *_: pytest.fail("hashed oversized index"))
    with pytest.raises(ValueError, match="checkpoint index"):
        _acquire_snapshot(root)


@pytest.mark.parametrize("over", [False, True])
def test_snapshot_index_exact_byte_limit(tmp_path, monkeypatch, over):
    root, files = _model_snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(probe, "MAX_SNAPSHOT_INDEX_BYTES", len(files[_INDEX]) - int(over))
    if over:
        with pytest.raises(ValueError, match="bounded regular file"):
            _acquire_snapshot(root)
    else:
        assert _acquire_snapshot(root)[0] == root


@pytest.mark.parametrize("over", [False, True])
def test_snapshot_index_exact_tensor_count_limit(tmp_path, monkeypatch, over):
    root, _ = _model_snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(probe, "MAX_SNAPSHOT_WEIGHT_ENTRIES", 2)
    (root / _INDEX).write_text(json.dumps({
        "weight_map": {f"w{n}": _SHARD for n in range(2 + int(over))}}))
    if over:
        with pytest.raises(ValueError, match="bounded nonempty weight_map"):
            _acquire_snapshot(root)
    else:
        assert _acquire_snapshot(root)[0] == root


def test_snapshot_index_distinct_shards_are_bounded(tmp_path, monkeypatch):
    root, _ = _model_snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(probe, "MAX_SNAPSHOT_SHARDS", 1)
    second = "model-second.safetensors"
    (root / second).write_bytes(b"another synthetic shard")
    (root / _INDEX).write_text(json.dumps({"weight_map": {"w": _SHARD, "v": second}}))
    with pytest.raises(ValueError, match="too many shards"):
        _acquire_snapshot(root)


def test_snapshot_index_changed_during_read_rejects_and_closes_fd(tmp_path, monkeypatch):
    root, _ = _model_snapshot(tmp_path, monkeypatch)
    real_fstat = os.fstat
    inode = (root / _INDEX).stat().st_ino
    descriptors = []

    def changed(fd):
        observed = real_fstat(fd)
        if observed.st_ino == inode and not descriptors:
            descriptors.append(fd)
            with (root / _INDEX).open("ab") as handle:
                handle.write(b" ")
        return observed

    monkeypatch.setattr(probe.os, "fstat", changed)
    with pytest.raises(ValueError, match="changed during"):
        _acquire_snapshot(root)
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        real_fstat(descriptors[0])


def test_snapshot_index_reads_at_most_limit_plus_one(tmp_path, monkeypatch):
    root, files = _model_snapshot(tmp_path, monkeypatch)
    maximum = len(files[_INDEX])
    monkeypatch.setattr(probe, "MAX_SNAPSHOT_INDEX_BYTES", maximum)
    real_fdopen = os.fdopen
    reads = []

    class Reader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def fileno(self):
            return self.handle.fileno()

        def read(self, size):
            reads.append(size)
            return self.handle.read(size)

    monkeypatch.setattr(probe.os, "fdopen", lambda fd, mode: Reader(real_fdopen(fd, mode)))
    assert _acquire_snapshot(root)[0] == root
    assert reads == [maximum + 1]


class _ReachedSyntheticModelLoad(RuntimeError):
    pass


@pytest.mark.parametrize("entry", ["fit", "training", "validate-only"])
@pytest.mark.parametrize("valid", [False, True])
def test_snapshot_index_actual_entry_ordering(tmp_path, monkeypatch, entry, valid):
    """Run the real acquisition in each entry with no GPU, tensor or model load."""
    import run_english_judge_qlora_training as training

    root, files = _model_snapshot(tmp_path, monkeypatch)
    if not valid:
        (root / _INDEX).write_text(json.dumps({"weight_map": {"w": "../outside"}}))
    calls = []

    def forbidden(*args, **kwargs):
        pytest.fail("reached training or model initialization")

    def tokenizer_load(path, **kwargs):
        assert path == root and kwargs["local_files_only"] is True
        assert kwargs["trust_remote_code"] is False
        calls.append("tokenizer")
        return SimpleNamespace(chat_template="synthetic", pad_token_id=0, eos_token_id=3)

    def model_load(path, **kwargs):
        assert path == root and kwargs["local_files_only"] is True
        assert kwargs["trust_remote_code"] is False and kwargs["use_safetensors"] is True
        calls.append("model")
        raise _ReachedSyntheticModelLoad("stopped before any model load")

    fake_torch = ModuleType("torch")
    monkeypatch.setattr(fake_torch, "bfloat16", "synthetic-bf16", raising=False)
    monkeypatch.setattr(fake_torch, "cuda", SimpleNamespace(
        device_count=lambda: 1, is_bf16_supported=lambda: True,
        reset_peak_memory_stats=lambda: None), raising=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_peft = ModuleType("peft")
    for name in ("LoraConfig", "get_peft_model", "prepare_model_for_kbit_training"):
        monkeypatch.setattr(fake_peft, name, forbidden, raising=False)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    fake_transformers = ModuleType("transformers")
    for name, value in {
        "AutoTokenizer": SimpleNamespace(from_pretrained=tokenizer_load),
        "AutoModelForCausalLM": SimpleNamespace(from_pretrained=model_load),
        "BitsAndBytesConfig": lambda **kwargs: object(),
        "Trainer": forbidden, "TrainingArguments": forbidden, "set_seed": lambda seed: None,
    }.items():
        monkeypatch.setattr(fake_transformers, name, value, raising=False)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(probe, "validate_package_versions", lambda: {})
    monkeypatch.setattr(probe, "_git_identity", lambda: {})
    monkeypatch.setattr(probe, "load_bound_corpus", lambda *args: ([], {}))
    monkeypatch.setattr(probe, "tokenize_records", lambda *args: [])
    monkeypatch.setattr(probe, "split_source_disjoint", lambda *args: ([], [], {}))
    monkeypatch.setattr(probe, "select_longest_per_stratum", lambda *args: [])
    inventory = [{"path": name, "byte_length": len(files[name]),
                  "sha256": hashlib.sha256(files[name]).hexdigest()} for name in sorted(files)]
    expected_base = {
        "repository": "example/base", "revision": _SNAPSHOT_REVISION,
        "files_sha256": probe.canonical_sha256(inventory),
        "total_bytes": sum(len(v) for v in files.values()),
    }
    monkeypatch.setattr(training, "validate_fit_probe_packet",
                        lambda *a, **kw: {"base_model": expected_base})
    monkeypatch.setattr(training, "prepare_training_selection", lambda *a: ([], [], [], {}, {}))
    monkeypatch.setattr(training, "_run_config",
                        lambda *a, **kw: {"training": {"expected_optimizer_updates": 1}})
    monkeypatch.setattr(training, "initialize_or_validate_work_directory", lambda *a, **kw: None)
    monkeypatch.setattr(training, "validate_only_summary", lambda *a, **kw: {})
    args = SimpleNamespace(
        corpus_dir=tmp_path / "corpus", role=probe.THOUGHT_ROLE,
        output_dir=tmp_path / "output", model_cache_dir=tmp_path / "cache",
        base_repository="example/base", base_revision=_SNAPSHOT_REVISION,
        local_files_only=True, max_seq_length=64, eval_modulus=20,
        records_per_stratum=1, seed=0, fit_probe_dir=tmp_path / "fit",
        fit_probe_manifest_sha256="c" * 64, work_dir=tmp_path / "work",
        resume_checkpoint=None, validate_only=True,
    )
    monkeypatch.setattr(training, "_parse_args", lambda argv: args)
    run = {"fit": probe.run_fit_probe, "training": training.run_training,
           "validate-only": lambda _: training.main([])}[entry]
    if not valid:
        with pytest.raises(ValueError, match="checkpoint index"):
            run(args)
        assert calls == []
    elif entry == "validate-only":
        assert run(args) == 0 and calls == ["tokenizer"]
    else:
        with pytest.raises(_ReachedSyntheticModelLoad):
            run(args)
        assert calls == ["tokenizer", "model"]
    assert not args.output_dir.exists()

import hashlib, io, os, sys, json, tempfile
from pathlib import Path
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_tokenizer import (
    MAX_CANONICAL_MANIFEST_BYTES,
    build_corpus,
    read_canonical_tokenizer_manifest,
    train_canonical_bundle,
    train_to_file,
    validate_canonical_tokenizer_manifest,
)
from tokenizer import ReasoningTokenizer

def test_build_corpus_reads_jsonl():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "d.jsonl")
        with open(p, "w") as f:
            f.write(json.dumps({"instruction": "Q", "response": "<thought>t</thought>A"}) + "\n")
            f.write("not json\n")  # skipped
        texts = list(build_corpus([p]))
        assert texts == ["Q\n<thought>t</thought>A"]


def test_caller_owned_jsonl_stream_is_reusable_and_not_closed(tmp_path):
    stream = io.StringIO(
        json.dumps({"instruction": "Q", "response": "A"}) + "\n")

    assert list(build_corpus([stream])) == ["Q\nA"]
    assert not stream.closed
    out = tmp_path / "tokenizer.json"
    assert train_to_file([stream], str(out), vocab_size=300) >= 256
    assert not stream.closed
    assert ReasoningTokenizer.load(out).decode(
        ReasoningTokenizer.load(out).encode("Q\nA")) == "Q\nA"

def test_build_corpus_skips_non_dict_and_non_string_rows():
    # codex MED: a non-dict row (JSON list/scalar) must NOT crash (item['instruction'] -> TypeError); a
    # non-string instruction/response must be skipped, not fed to BpeTrainer.
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "d.jsonl")
        with open(p, "w") as f:
            f.write(json.dumps({"instruction": "Q", "response": "A"}) + "\n")
            f.write(json.dumps([1, 2, 3]) + "\n")                            # non-dict list -> skip, not crash
            f.write(json.dumps("bare") + "\n")                               # non-dict scalar -> skip
            f.write(json.dumps({"instruction": 5, "response": "A"}) + "\n")  # non-string instruction -> skip
            f.write(json.dumps({"instruction": "Q2", "response": "A2"}) + "\n")
        assert list(build_corpus([p])) == ["Q\nA", "Q2\nA2"]   # 2 valid; malformed skipped, no crash

def test_train_to_file_writes_loadable_tokenizer():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "d.jsonl")
        with open(src, "w") as f:
            for i in range(50):
                f.write(json.dumps({"instruction": f"int f{i}(void)", "response": "<thought>x</thought>return 0;"}) + "\n")
        out = os.path.join(tmp, "tokenizer.json")
        n = train_to_file([src], out, vocab_size=512)
        assert os.path.exists(out) and n >= 256
        tok = ReasoningTokenizer.load(out)
        assert tok.decode(tok.encode("int f0(void)")) == "int f0(void)"


def test_train_to_file_streams_corpus_without_materializing(monkeypatch, tmp_path):
    def fake_build_corpus(_sources):
        yield "first row"
        raise AssertionError("train_to_file materialized beyond tokenizer demand")

    class FakeTokenizer:
        vocab_size = 300

        def save(self, out_path):
            with open(out_path, "w", encoding="utf-8") as handle:
                handle.write("{}")

    def fake_train(corpus, vocab_size=4096):
        assert next(corpus) == "first row"
        assert vocab_size == 512
        return FakeTokenizer()

    monkeypatch.setattr("train_tokenizer.build_corpus", fake_build_corpus)
    monkeypatch.setattr("train_tokenizer.ReasoningTokenizer.train", fake_train)

    out = tmp_path / "tokenizer.json"
    assert train_to_file(["unused.jsonl"], str(out), vocab_size=512) == 300


def _write_canonical(path, instruction="Q", response=None):
    if response is None:
        response = "<think>derive the exact answer</think>Answer"
    path.write_text(
        json.dumps({"instruction": instruction, "response": response}) + "\n",
        encoding="utf-8",
    )


def test_canonical_bundle_binds_every_source_and_native_special_ids(tmp_path):
    strict = tmp_path / "strict.jsonl"
    english = tmp_path / "english.jsonl"
    _write_canonical(strict, "C")
    _write_canonical(english, "English")
    out = tmp_path / "tokenizer.think-v1.json"

    vocab_size = train_canonical_bundle(
        [str(strict), str(english)], str(out), vocab_size=300)

    tokenizer = ReasoningTokenizer.load(out)
    manifest = json.loads(
        (tmp_path / "tokenizer.think-v1.json.manifest.json").read_text())
    assert vocab_size == tokenizer.vocab_size
    assert tokenizer.has_native_think_tokens
    assert manifest["schema_version"] == 1
    assert "compatible_sources" not in manifest
    assert manifest["reasoning_format"] == "think-v1"
    assert [source["row_count"] for source in manifest["sources"]] == [1, 1]
    assert manifest["tokenizer"]["special_ids"] == {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<thought>": 3,
        "</thought>": 4,
        "<think>": 5,
        "</think>": 6,
    }
    validated = validate_canonical_tokenizer_manifest(
        json.dumps(manifest).encode("utf-8"),
        tokenizer=tokenizer,
        tokenizer_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        required_source_sha256=manifest["sources"][0]["sha256"],
    )
    assert validated == manifest


def _schema2_manifest_fixture(tmp_path):
    source = tmp_path / "source.jsonl"
    _write_canonical(source)
    out = tmp_path / "tokenizer.json"
    train_canonical_bundle([str(source)], str(out), vocab_size=300)
    manifest = json.loads(
        (tmp_path / "tokenizer.json.manifest.json").read_text(
            encoding="utf-8"))
    compatible = {
        "path": str(tmp_path / "compatible.jsonl"),
        "sha256": "a" * 64,
        "row_count": 3,
    }
    manifest.update(
        schema_version=2,
        compatible_sources=[compatible],
    )
    return (
        manifest,
        compatible,
        ReasoningTokenizer.load(out),
        hashlib.sha256(out.read_bytes()).hexdigest(),
    )


def test_schema2_manifest_preserves_training_and_compatible_sources(tmp_path):
    manifest, compatible, tokenizer, tokenizer_sha256 = \
        _schema2_manifest_fixture(tmp_path)
    original_sources = list(manifest["sources"])

    validated = validate_canonical_tokenizer_manifest(
        json.dumps(manifest).encode("utf-8"),
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        required_source_sha256=compatible["sha256"],
    )

    assert validated["sources"] == original_sources
    assert validated["compatible_sources"] == [compatible]
    assert validate_canonical_tokenizer_manifest(
        json.dumps(manifest).encode("utf-8"),
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        required_source_sha256=original_sources[0]["sha256"],
    )["schema_version"] == 2
    with pytest.raises(ValueError, match="current training JSONL SHA-256 is absent"):
        validate_canonical_tokenizer_manifest(
            json.dumps(manifest).encode("utf-8"),
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            required_source_sha256="f" * 64,
        )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda manifest: manifest.pop("compatible_sources"), "expected exact keys"),
        (lambda manifest: manifest.update(compatible_sources=[]),
         "compatible_sources must be a nonempty list"),
        (lambda manifest: manifest["compatible_sources"][0].update(extra=True),
         "expected exact keys"),
        (lambda manifest: manifest["compatible_sources"][0].update(row_count=0),
         "row_count must be a positive integer"),
    ],
)
def test_schema2_manifest_requires_exact_compatible_sources(
        tmp_path, mutate, message):
    manifest, _compatible, tokenizer, tokenizer_sha256 = \
        _schema2_manifest_fixture(tmp_path)
    mutate(manifest)

    with pytest.raises(ValueError, match=message):
        validate_canonical_tokenizer_manifest(
            json.dumps(manifest).encode("utf-8"),
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
        )


def test_schema2_manifest_validates_combined_source_set(tmp_path):
    manifest, _compatible, tokenizer, tokenizer_sha256 = \
        _schema2_manifest_fixture(tmp_path)
    manifest["compatible_sources"][0]["path"] = manifest["sources"][0]["path"]

    with pytest.raises(ValueError, match="paths must be distinct"):
        validate_canonical_tokenizer_manifest(
            json.dumps(manifest).encode("utf-8"),
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
        )


def test_schema2_manifest_applies_source_limit_to_combined_set(tmp_path):
    manifest, compatible, tokenizer, tokenizer_sha256 = \
        _schema2_manifest_fixture(tmp_path)
    manifest["compatible_sources"] = [
        {
            **compatible,
            "path": f"compatible-{index}.jsonl",
            "sha256": f"{index:064x}",
        }
        for index in range(32)
    ]

    with pytest.raises(ValueError, match="total sources exceeds the maximum of 32"):
        validate_canonical_tokenizer_manifest(
            json.dumps(manifest).encode("utf-8"),
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
        )


def test_schema1_manifest_rejects_compatible_sources_key(tmp_path):
    manifest, compatible, tokenizer, tokenizer_sha256 = \
        _schema2_manifest_fixture(tmp_path)
    manifest["schema_version"] = 1
    manifest["compatible_sources"] = [compatible]

    with pytest.raises(ValueError, match="expected exact keys"):
        validate_canonical_tokenizer_manifest(
            json.dumps(manifest).encode("utf-8"),
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
        )


@pytest.mark.parametrize("tamper", ["schema_bool", "special_id_bool"])
def test_manifest_rejects_boolean_integer_impersonation(tmp_path, tamper):
    source = tmp_path / "source.jsonl"
    _write_canonical(source)
    out = tmp_path / "tokenizer.json"
    train_canonical_bundle([str(source)], str(out), vocab_size=300)
    manifest_path = tmp_path / "tokenizer.json.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tamper == "schema_bool":
        manifest["schema_version"] = True
    else:
        manifest["tokenizer"]["special_ids"]["<pad>"] = False

    with pytest.raises(ValueError, match="schema_version|special_ids"):
        validate_canonical_tokenizer_manifest(
            json.dumps(manifest).encode("utf-8"),
            tokenizer=ReasoningTokenizer.load(out),
            tokenizer_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        )


def test_manifest_reader_is_bounded():
    handle = io.BytesIO(b"x" * (MAX_CANONICAL_MANIFEST_BYTES + 1))
    with pytest.raises(ValueError, match="manifest exceeds"):
        read_canonical_tokenizer_manifest(
            handle, source_label="oversized manifest")


def test_manifest_rejects_more_sources_than_publisher_limit(tmp_path):
    source = tmp_path / "source.jsonl"
    _write_canonical(source)
    out = tmp_path / "tokenizer.json"
    train_canonical_bundle([str(source)], str(out), vocab_size=300)
    manifest = json.loads(
        (tmp_path / "tokenizer.json.manifest.json").read_text(
            encoding="utf-8"))
    template = manifest["sources"][0]
    manifest["sources"] = [
        {**template, "path": f"source-{index}.jsonl"}
        for index in range(33)
    ]

    with pytest.raises(ValueError, match="maximum of 32"):
        validate_canonical_tokenizer_manifest(
            json.dumps(manifest).encode("utf-8"),
            tokenizer=ReasoningTokenizer.load(out),
            tokenizer_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        )


def test_canonical_bundle_requires_every_declared_source(tmp_path):
    strict = tmp_path / "strict.jsonl"
    _write_canonical(strict)
    out = tmp_path / "tokenizer.json"

    with pytest.raises(ValueError, match="source is unavailable"):
        train_canonical_bundle(
            [str(strict), str(tmp_path / "missing.jsonl")], str(out), 300)

    assert not out.exists()
    assert not (tmp_path / "tokenizer.json.manifest.json").exists()


def test_duplicate_source_inode_closes_every_capture_spool(
        tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    alias = tmp_path / "alias.jsonl"
    _write_canonical(source)
    os.link(source, alias)
    tracked = []
    real_spooled = tempfile.SpooledTemporaryFile

    def tracked_spooled(*args, **kwargs):
        handle = real_spooled(*args, **kwargs)
        tracked.append(handle)
        return handle

    monkeypatch.setattr(
        "train_tokenizer.tempfile.SpooledTemporaryFile", tracked_spooled)

    with pytest.raises(ValueError, match="distinct files"):
        train_canonical_bundle(
            [str(source), str(alias)], str(tmp_path / "tok.json"), 300)

    assert len(tracked) == 2
    assert all(handle.closed for handle in tracked)


@pytest.mark.parametrize("response", [
    "<thought>legacy</thought>Answer",
    "<think>unclosed",
    "<think><thought>nested</thought></think>Answer",
    "<think>mismatch</thought>Answer",
])
def test_canonical_bundle_rejects_legacy_or_malformed_envelopes(
        tmp_path, response):
    source = tmp_path / "source.jsonl"
    _write_canonical(source, response=response)

    with pytest.raises(ValueError, match=r"canonical|nested|unclosed"):
        train_canonical_bundle([str(source)], str(tmp_path / "tok.json"), 300)


def test_canonical_bundle_rejects_duplicate_json_keys(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        '{"instruction":"Q","instruction":"shadow",'
        '"response":"<think>proof</think>A"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate JSON key"):
        train_canonical_bundle([str(source)], str(tmp_path / "tok.json"), 300)


def test_canonical_bundle_rejects_invalid_unicode(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        '{"instruction":"Q","response":"<think>proof\\ud800</think>A"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid Unicode"):
        train_canonical_bundle([str(source)], str(tmp_path / "tok.json"), 300)


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ("1e9999", "non-finite JSON number"),
        ("9" * 4097, "bounded parser digit limit"),
        ("[" * 10000 + "0" + "]" * 10000, "malformed JSON"),
    ],
)
def test_canonical_bundle_rejects_pathological_json(
        tmp_path, metadata, message):
    source = tmp_path / "source.jsonl"
    source.write_text(
        '{"instruction":"Q","response":"<think>proof</think>A",'
        f'"metadata":{metadata}}}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        train_canonical_bundle([str(source)], str(tmp_path / "tok.json"), 300)


def test_canonical_capture_bounds_newline_free_line_before_source_read(
        tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"x" * 33)
    monkeypatch.setattr("train_tokenizer._MAX_CANONICAL_LINE_BYTES", 32)

    with pytest.raises(ValueError, match="JSONL line exceeds 32 bytes"):
        train_canonical_bundle([str(source)], str(tmp_path / "tok.json"), 300)


def test_canonical_bundle_refuses_output_collision(tmp_path):
    source = tmp_path / "source.jsonl"
    _write_canonical(source)
    out = tmp_path / "tok.json"
    out.write_text("do not replace", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        train_canonical_bundle([str(source)], str(out), 300)

    assert out.read_text(encoding="utf-8") == "do not replace"


def test_canonical_bundle_rejects_source_replacement_before_publish(
        tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    _write_canonical(source)
    out = tmp_path / "tok.json"
    original_train = ReasoningTokenizer.train

    def train_then_replace(corpus, vocab_size=4096):
        tokenizer = original_train(corpus, vocab_size=vocab_size)
        replacement = tmp_path / "replacement.jsonl"
        _write_canonical(replacement, instruction="changed")
        os.replace(replacement, source)
        return tokenizer

    monkeypatch.setattr(
        "train_tokenizer.ReasoningTokenizer.train", train_then_replace)

    with pytest.raises(ValueError, match="source changed after capture"):
        train_canonical_bundle([str(source)], str(out), 300)

    assert not out.exists()


def test_canonical_bundle_cleans_first_temp_when_second_creation_fails(
        tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    _write_canonical(source)
    real_mkstemp = tempfile.mkstemp
    calls = 0

    def fail_second_mkstemp(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected manifest staging failure")
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr("train_tokenizer.tempfile.mkstemp", fail_second_mkstemp)

    with pytest.raises(OSError, match="injected manifest staging failure"):
        train_canonical_bundle([str(source)], str(tmp_path / "tok.json"), 300)

    assert not list(tmp_path.glob(".tokenizer*.tmp.*"))
    assert not (tmp_path / "tok.json").exists()


def test_canonical_bundle_detects_post_link_replacement_without_racy_cleanup(
        tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    _write_canonical(source)
    out = tmp_path / "tok.json"
    replacement_path = tmp_path / "replacement.json"
    replacement = ReasoningTokenizer.train(
        ["replacement corpus"] * 40, vocab_size=300)
    replacement.save(replacement_path)
    replacement_bytes = replacement_path.read_bytes()
    real_fsync_directory = __import__("train_tokenizer")._fsync_directory

    def replace_after_link(directory):
        os.replace(replacement_path, out)
        real_fsync_directory(directory)

    monkeypatch.setattr(
        "train_tokenizer._fsync_directory", replace_after_link)

    with pytest.raises(ValueError, match="artifact was replaced"):
        train_canonical_bundle([str(source)], str(out), 300)

    assert out.read_bytes() == replacement_bytes
    assert Path(str(out) + ".manifest.json").exists()
    assert not list(tmp_path.glob(".tokenizer*.tmp.*"))

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "audits" / "compare_tokenizer_vocab.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "compare_tokenizer_vocab_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_legacy_tokenizer(path: Path) -> None:
    backend = Tokenizer(models.BPE(unk_token=None))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=[
            "<pad>", "<bos>", "<eos>", "<thought>", "</thought>"
        ],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator(
        [
            "Write strict C reasoning and bounded code" for _ in range(40)
        ] + [
            "<thought>derive the bounded result</thought>int f(void){return 0;}"
            for _ in range(40)
        ],
        trainer=trainer,
    )
    backend.save(str(path))


def _write_jsonl(path: Path, rows: list[dict]) -> bytes:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")
    path.write_bytes(payload)
    return payload


def test_canonicalizes_only_leading_envelope_and_preserves_code_literals():
    module = _load_module()
    response = (
        " \n<thought>derive a bounded result</thought>\n"
        "const char *legacy = \"<thought>literal</thought>\";\n"
        "const char *native = \"<think>literal</think>\";"
    )

    canonical, kind = module.canonicalize_leading_reasoning_envelope(response)

    assert kind == "legacy"
    assert canonical.startswith(" \n<think>derive a bounded result</think>\n")
    assert '"<thought>literal</thought>"' in canonical
    assert '"<think>literal</think>"' in canonical
    assert canonical.count("<think>") == 2
    assert canonical.count("<thought>") == 1


def test_plain_code_tag_literal_is_not_treated_as_an_envelope():
    module = _load_module()
    response = 'const char *s = "<thought>literal</thought>";'

    canonical, kind = module.canonicalize_leading_reasoning_envelope(response)

    assert kind == "plain"
    assert canonical == response


def test_redundant_historical_full_body_wrapper_is_collapsed_safely():
    module = _load_module()
    response = (
        "<thought>\n<thought>derive carefully</thought>\n</thought>\n"
        'const char *s = "<thought>code literal</thought>";'
    )

    canonical, kind = module.canonicalize_leading_reasoning_envelope(response)

    assert kind == "legacy"
    assert canonical.startswith("<think>\nderive carefully\n</think>\n")
    assert canonical.endswith('"<thought>code literal</thought>";')
    assert canonical.count("<think>") == 1
    assert canonical.count("</think>") == 1


@pytest.mark.parametrize(
    "response, message",
    [
        ("<thought>unclosed", "no matching"),
        ("</thought>answer", "malformed"),
        ("<thought>nested <think>x</think></thought>answer", "nested"),
        ("<think>mismatched</thought>answer", "mismatched"),
    ],
)
def test_malformed_leading_envelope_fails_closed(response, message):
    module = _load_module()

    with pytest.raises(module.TokenizerComparisonError, match=message):
        module.canonicalize_leading_reasoning_envelope(response)


def test_report_hashes_exact_inputs_and_exposes_all_comparison_metrics(tmp_path):
    module = _load_module()
    legacy = tmp_path / "legacy.json"
    source_a = tmp_path / "strict.jsonl"
    source_b = tmp_path / "english.jsonl"
    _write_legacy_tokenizer(legacy)
    source_a_bytes = _write_jsonl(source_a, [
        {
            "instruction": "Write strict ISO C11.",
            "response": (
                "<thought>Derive the bounded integer result carefully.</thought>\n"
                'const char *s = "<thought>code literal</thought>";'
            ),
        },
        {
            "instruction": "Return a bounded sum.",
            "response": "<think>Use the checked operands.</think>\nint f(void){return 0;}",
        },
    ])
    source_b_bytes = _write_jsonl(source_b, [
        {
            "instruction": "Determine the entailment.",
            "response": "The response is deliberately plain.",
        }
    ])

    report = module.compare_tokenizer_vocab(
        legacy, [source_a, source_b], vocab_size=512)

    assert report["schema"] == module.REPORT_SCHEMA
    assert report["legacy_tokenizer"]["sha256"] == hashlib.sha256(
        legacy.read_bytes()).hexdigest()
    assert [source["sha256"] for source in report["sources"]] == [
        hashlib.sha256(source_a_bytes).hexdigest(),
        hashlib.sha256(source_b_bytes).hexdigest(),
    ]
    assert report["sources"][0]["leading_envelopes"] == {
        "legacy": 1, "canonical": 1, "plain": 0,
    }
    assert report["sources"][1]["leading_envelopes"]["plain"] == 1
    assert report["training"]["persisted_artifact"] is False
    assert report["training"]["native_special_ids"] == {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<thought>": 3,
        "</thought>": 4,
        "<think>": 5,
        "</think>": 6,
    }
    comparison = report["comparison"]
    assert set(comparison) == {
        "intersection_count",
        "legacy_only_count",
        "native_only_count",
        "same_id_count",
        "legacy_plus_two_id_count",
        "merges_equal",
        "legacy_merge_count",
        "native_merge_count",
    }
    assert comparison["intersection_count"] > 0
    assert isinstance(comparison["merges_equal"], bool)


@pytest.mark.parametrize(
    "payload, message",
    [
        (b'{"instruction":"x","response":}\n', "malformed JSONL"),
        (b'[]\n', "must be an object"),
        (b'{"instruction":"x","instruction":"y","response":"z"}\n', "duplicate"),
        (b'{"instruction":"x","response":"z","value":NaN}\n', "non-finite"),
        (b'{"instruction":"x","response":"z","value":1e9999}\n', "non-finite"),
        (b'{"instruction":3,"response":"z"}\n', "instruction"),
        (b'{"instruction":"x","response":3}\n', "response"),
        (b'{"instruction":"x","response":"\\ud800"}\n', "surrogate"),
        (b'\xff\n', "invalid UTF-8"),
    ],
)
def test_malformed_jsonl_fails_closed(tmp_path, payload, message):
    module = _load_module()
    legacy = tmp_path / "legacy.json"
    source = tmp_path / "bad.jsonl"
    _write_legacy_tokenizer(legacy)
    source.write_bytes(payload)

    with pytest.raises(module.TokenizerComparisonError, match=message):
        module.compare_tokenizer_vocab(legacy, [source])


def test_missing_or_empty_source_fails_closed(tmp_path):
    module = _load_module()
    legacy = tmp_path / "legacy.json"
    _write_legacy_tokenizer(legacy)

    with pytest.raises(module.TokenizerComparisonError, match="does not exist"):
        module.compare_tokenizer_vocab(legacy, [tmp_path / "missing.jsonl"])

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(module.TokenizerComparisonError, match="no usable"):
        module.compare_tokenizer_vocab(legacy, [empty])


def test_cli_prints_json_and_never_creates_an_output_artifact(tmp_path, capsys):
    module = _load_module()
    legacy = tmp_path / "legacy.json"
    source = tmp_path / "source.jsonl"
    _write_legacy_tokenizer(legacy)
    _write_jsonl(source, [{
        "instruction": "Explain the result.",
        "response": "<thought>Use a bounded derivation.</thought>answer",
    }])
    before = {path.name for path in tmp_path.iterdir()}

    rc = module.main([
        "--legacy-tokenizer", str(legacy),
        "--sources", str(source),
        "--compact",
    ])

    captured = capsys.readouterr()
    assert rc == 0
    assert json.loads(captured.out)["training"]["persisted_artifact"] is False
    assert captured.err == ""
    assert {path.name for path in tmp_path.iterdir()} == before


def test_cli_missing_source_returns_nonzero_without_traceback(tmp_path, capsys):
    module = _load_module()
    legacy = tmp_path / "legacy.json"
    _write_legacy_tokenizer(legacy)

    rc = module.main([
        "--legacy-tokenizer", str(legacy),
        "--sources", str(tmp_path / "missing.jsonl"),
    ])

    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err.startswith("ERROR:")


def test_cli_pathological_json_number_returns_clean_error(tmp_path, capsys):
    module = _load_module()
    legacy = tmp_path / "legacy.json"
    source = tmp_path / "source.jsonl"
    _write_legacy_tokenizer(legacy)
    source.write_text(
        '{"instruction":"x","response":"answer","value":'
        + ("9" * 5000)
        + "}\n",
        encoding="utf-8",
    )

    rc = module.main([
        "--legacy-tokenizer", str(legacy),
        "--sources", str(source),
    ])

    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "bounded parser digit limit" in captured.err
    assert "Traceback" not in captured.err

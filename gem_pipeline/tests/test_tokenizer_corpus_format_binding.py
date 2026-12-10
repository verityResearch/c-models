"""Legacy tokenizer ingestion must honor explicit row format declarations."""
import io
import json

import pytest

from reasoning_envelope import encode_lossless_reasoning_response
from train_tokenizer import build_corpus, train_to_file


@pytest.mark.parametrize("declared", [None, False, 1, [], {}, "unknown", "think-json-v1"])
def test_tokenizer_corpus_rejects_unsupported_declaration(declared):
    row = {"instruction": "Explain this inference.",
           "response": encode_lossless_reasoning_response("P implies Q; P, therefore Q.", "Q"),
           "reasoning_format": declared}
    with pytest.raises(ValueError, match="reasoning_format"):
        list(build_corpus([io.StringIO(json.dumps(row))]))


@pytest.mark.parametrize("declared,tag", [("think-v1", "think"), ("thought-legacy", "thought")])
def test_tokenizer_corpus_checks_matching_envelope(tmp_path, declared, tag):
    row = {"instruction": "Explain this inference.", "reasoning_format": declared,
           "response": f"<{tag}>P implies Q; P, therefore Q.</{tag}>Q"}
    source = tmp_path / "data.jsonl"
    source.write_text(json.dumps(row))
    assert list(build_corpus([source])) == [row["instruction"] + "\n" + row["response"]]
    row["response"] = "<thought>Premises entail Q.</thought>Q" if tag == "think" else "<think>Premises entail Q.</think>Q"
    source.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="reasoning_format"):
        list(build_corpus([source]))


def test_tokenizer_corpus_preserves_unmarked_plain_rows():
    row = {"instruction": "Explain this inference.", "response": "Q follows."}
    assert list(build_corpus([io.StringIO(json.dumps(row))])) == [
        "Explain this inference.\nQ follows."]


@pytest.mark.parametrize("valid_prefix", [False, True])
def test_invalid_declared_corpus_does_not_replace_tokenizer(tmp_path, valid_prefix):
    valid = {"instruction": "Explain this inference.", "response": "Q follows."}
    invalid = dict(valid, reasoning_format="think-json-v1")
    rows = [valid, invalid] if valid_prefix else [invalid]
    source = io.StringIO("\n".join(json.dumps(row) for row in rows))
    output = tmp_path / "tokenizer.json"
    output.write_text("retained tokenizer")
    with pytest.raises(Exception, match="reasoning_format"):
        train_to_file([source], str(output), vocab_size=300, allow_toy_fallback=True)
    assert output.read_text() == "retained tokenizer"

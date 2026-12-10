import io
import json

import pytest

from reasoning_envelope import encode_lossless_reasoning_response
from train_tokenizer import (
    detect_training_jsonl_reasoning_format,
    iter_canonical_tokenizer_training_rows,
    validate_training_jsonl_reasoning_format,
)


def _validate(row, lane):
    line = json.dumps(row) + "\n"
    if lane == "detect":
        return detect_training_jsonl_reasoning_format([line], source_label="fixture")
    if lane == "tokenizer":
        return list(iter_canonical_tokenizer_training_rows(
            io.BytesIO(line.encode()), source_label="fixture"))
    return validate_training_jsonl_reasoning_format([line], "think-v1", source_label="fixture")


@pytest.mark.parametrize("lane", ["detect", "tokenizer", "validate"])
@pytest.mark.parametrize("declared", [None, False, 1, {}, [], "", "thought-legacy", "think-json-v1"])
def test_explicit_conflicting_or_unsupported_format_rejects(lane, declared):
    row = {"instruction": "Derive Q from P and P implies Q.",
           "response": encode_lossless_reasoning_response("P implies Q and P, hence Q.", "Q."),
           "reasoning_format": declared}
    with pytest.raises(ValueError, match="reasoning_format"):
        _validate(row, lane)


@pytest.mark.parametrize("lane", ["detect", "tokenizer", "validate"])
@pytest.mark.parametrize("marked", [False, True])
def test_matching_and_historical_unmarked_rows_remain_valid(lane, marked):
    row = {"instruction": "Derive Q from P and P implies Q.",
           "response": "<think>P and P implies Q establish Q.</think>Q."}
    if marked:
        row["reasoning_format"] = "think-v1"
    assert _validate(row, lane)


def test_legacy_declaration_matches_legacy_envelope():
    row = {"instruction": "Derive Q.", "response": "<thought>Proof of Q.</thought>Q.",
           "reasoning_format": "thought-legacy"}
    assert detect_training_jsonl_reasoning_format([json.dumps(row)], source_label="fixture") == ("thought-legacy", 1)
    assert validate_training_jsonl_reasoning_format(
        [json.dumps(row)], "thought-legacy", source_label="fixture") == 1
    row["reasoning_format"] = "think-v1"
    with pytest.raises(ValueError, match="reasoning_format"):
        detect_training_jsonl_reasoning_format([json.dumps(row)], source_label="fixture")

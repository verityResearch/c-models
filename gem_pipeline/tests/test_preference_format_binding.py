import io
import json
from collections import UserDict

import pytest
from main import load_preference_pairs
from train_evolved_weights import _validate_preference_reasoning_format


def _pair():
    return {"prompt": "Given P and P implies Q, derive Q.",
            "chosen": "<think>Modus ponens establishes Q.</think>Q.",
            "rejected": "<think>Incorrect inference denies Q.</think>Not Q."}


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("declared", ["think-v1", "thought-legacy", "think-json-v1"])
def test_preference_loader_retains_explicit_format(strict, declared):
    pair = {**_pair(), "reasoning_format": declared}
    loaded = load_preference_pairs(io.StringIO(json.dumps(pair)), reject_invalid=strict)
    assert loaded[0]["reasoning_format"] == declared


@pytest.mark.parametrize("declared", [None, False, 1, {}, [], "", "thought-legacy", "think-json-v1"])
def test_checkpoint_preference_boundary_rejects_conflicting_declaration(declared):
    pair = {**_pair(), "reasoning_format": declared}
    with pytest.raises(ValueError, match="reasoning_format"):
        _validate_preference_reasoning_format([pair], "think-v1", source_label="fixture")


@pytest.mark.parametrize("marked", [False, True])
def test_matching_and_unmarked_preferences_remain_compatible(marked):
    pair = _pair()
    if marked:
        pair["reasoning_format"] = "think-v1"
    loaded = load_preference_pairs(io.StringIO(json.dumps(pair)), reject_invalid=True)
    _validate_preference_reasoning_format(loaded, "think-v1", source_label="fixture")


def test_conflict_survives_loading_to_checkpoint_boundary():
    pair = {**_pair(), "reasoning_format": "thought-legacy"}
    loaded = load_preference_pairs(io.StringIO(json.dumps(pair)), reject_invalid=True)
    with pytest.raises(ValueError, match="reasoning_format"):
        _validate_preference_reasoning_format(loaded, "think-v1", source_label="fixture")


@pytest.mark.parametrize("pair", [None, 1, [], "not a pair", {}])
def test_malformed_pair_still_reports_contextual_value_error(pair):
    with pytest.raises(ValueError, match="fixture: pair 1"):
        _validate_preference_reasoning_format([pair], "think-v1", source_label="fixture")


def test_mapping_declarations_are_checked():
    pair = UserDict({**_pair(), "reasoning_format": "thought-legacy"})
    with pytest.raises(ValueError, match="reasoning_format"):
        _validate_preference_reasoning_format([pair], "think-v1", source_label="fixture")

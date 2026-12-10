import os
import sys
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # gem_pipeline/
from main import load_preference_pairs


def test_loads_valid_and_skips_malformed():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "preference_pairs.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"prompt": "Q", "chosen": "C", "rejected": "R"}) + "\n")
            f.write("\n")                                                    # blank -> skip
            f.write("not json\n")                                            # malformed -> skip
            f.write(json.dumps({"prompt": "Q2", "chosen": "C2"}) + "\n")      # missing rejected -> skip
            f.write(json.dumps({"prompt": 1, "chosen": "C", "rejected": "R"}) + "\n")  # non-str -> skip
            f.write(json.dumps({"prompt": "Q3", "chosen": "C3", "rejected": "R3", "extra": 1}) + "\n")
        pairs = load_preference_pairs(path)
        assert pairs == [
            {"prompt": "Q", "chosen": "C", "rejected": "R"},
            {"prompt": "Q3", "chosen": "C3", "rejected": "R3"},   # only the 3 canonical keys kept
        ]


def test_missing_path_skipped_and_multi_source_concatenated():
    with tempfile.TemporaryDirectory() as tmp:
        a = os.path.join(tmp, "a.jsonl")
        with open(a, "w") as f:
            f.write(json.dumps({"prompt": "Q", "chosen": "C", "rejected": "R"}) + "\n")
        # a nonexistent source is skipped, not an error; results concatenate in order
        pairs = load_preference_pairs(os.path.join(tmp, "nope.jsonl"), a)
        assert pairs == [{"prompt": "Q", "chosen": "C", "rejected": "R"}]
        assert load_preference_pairs() == []


def test_identical_chosen_rejected_pairs_are_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "preference_pairs.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"prompt": "Q", "chosen": "same", "rejected": "same"}) + "\n")
            f.write(json.dumps({"prompt": "Q2", "chosen": "better", "rejected": "worse"}) + "\n")

        assert load_preference_pairs(path) == [
            {"prompt": "Q2", "chosen": "better", "rejected": "worse"},
        ]

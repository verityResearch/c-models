import os, sys, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/
from src.generation.converter import convert_to_jsonl

# A gold-tier reasoning trace: substantive and cites a recognised standard so it
# clears the converter's CoT gate (its content is irrelevant to these assertions).
CITING = "Per SEI CERT MEM31-C, free every allocated node exactly once on all paths."


def _convert(records, **kw):
    d = tempfile.mkdtemp()
    inp = os.path.join(d, "in.json")
    out = os.path.join(d, "out.jsonl")
    json.dump(records, open(inp, "w"))
    kw.setdefault("require_verification", False)
    convert_to_jsonl(inp, out, **kw)
    return [json.loads(l) for l in open(out) if l.strip()]


def test_clean_record_targets_the_code():
    recs = _convert([{"quadruplet": {"instruction": "do x", "reasoning": CITING, "code": "GOOD_CODE", "testbench": "t"}}])
    assert len(recs) == 1
    assert recs[0]["instruction"] == "do x"
    assert "GOOD_CODE" in recs[0]["response"]


def test_buggy_record_targets_the_fix_not_the_bug():
    recs = _convert([{"quadruplet": {
        "instruction": "This code has a memory leak. Fix it.",
        "reasoning": CITING, "code": "BUGGY_CODE", "testbench": "t",
        "is_buggy": True, "original_code": "FIXED_CODE",
    }}])
    assert len(recs) == 1
    # the SFT target must be the FIX, never the buggy code
    assert "FIXED_CODE" in recs[0]["response"]
    assert "BUGGY_CODE" not in recs[0]["response"]
    # the buggy code is shown to the model as the task to repair
    assert "BUGGY_CODE" in recs[0]["instruction"]


def test_buggy_without_fix_is_skipped():
    recs = _convert([{"quadruplet": {
        "instruction": "Fix it.", "reasoning": CITING, "code": "B", "is_buggy": True,
        # no original_code -> cannot form a bug->fix pair
    }}])
    assert recs == []


def test_malformed_record_skipped_not_crash():
    recs = _convert([
        {"quadruplet": {"reasoning": CITING}},                       # missing instruction + code
        {"quadruplet": {"instruction": "ok", "reasoning": CITING, "code": "C"}},
    ])
    assert len(recs) == 1 and "C" in recs[0]["response"]


def test_legacy_mode_admits_substantive_reasoning_but_drops_empty():
    # In explicit legacy/trusted mode, the reasoning gate is substantive-only:
    # real algorithmic reasoning (no rule id) is kept; an empty/too-short trace is dropped.
    recs = _convert([
        {"quadruplet": {"instruction": "a", "code": "G",
                        "reasoning": "We iterate over the list and remove each element until empty."}},
        {"quadruplet": {"instruction": "b", "code": "H", "reasoning": "ok"}},   # too short -> dropped
    ])
    assert len(recs) == 1 and "G" in recs[0]["response"]


def test_gold_tier_citation_filter_is_opt_in():
    # The same non-citing-but-substantive trace is dropped only when require_citation=True.
    rec = {"quadruplet": {"instruction": "a", "code": "G",
                          "reasoning": "We iterate over the list and remove each element until empty."}}
    assert _convert([rec], require_citation=True) == []
    assert len(_convert([rec], require_citation=False)) == 1


def test_reasoning_alias_premise_is_resolved():
    # Stored datasets sometimes carry the trace under `premise`/`thought`, not `reasoning`.
    recs = _convert([{"quadruplet": {"instruction": "a", "code": "GOOD", "premise": CITING}}])
    assert len(recs) == 1 and "GOOD" in recs[0]["response"]
    assert CITING in recs[0]["response"]


def test_list_valued_reasoning_is_joined_into_thought():
    recs = _convert([{"quadruplet": {"instruction": "a", "code": "GOOD",
                                     "reasoning": ["1. First define the node.", "2. Then link the nodes."]}}])
    assert len(recs) == 1
    thought = recs[0]["response"].split("</thought>")[0]
    assert "1. First define the node." in thought and "2. Then link the nodes." in thought
    assert "['" not in thought and '["' not in thought          # no python list-repr


def test_think_alias_is_gated_on_body_and_emitted_as_one_thought_block():
    recs = _convert([{
        "quadruplet": {
            "instruction": "a",
            "code": "GOOD",
            "reasoning": (
                "<think>Per ISO C11, the precondition establishes the bound; "
                "therefore the return value is deterministic and valid.</think>"
            ),
        }
    }])
    assert len(recs) == 1
    response = recs[0]["response"]
    assert response.count("<think>") == 1
    assert response.count("</think>") == 1
    assert "<thought>" not in response and "</thought>" not in response


def test_all_reasoning_aliases_emit_the_same_canonical_envelope():
    body = (
        "Per ISO C11, the precondition establishes the bound and the return "
        "value is deterministic for every valid input."
    )
    for alias in ("reasoning", "thought", "premise", "logic"):
        recs = _convert([{
            "quadruplet": {
                "instruction": "a",
                "code": "GOOD",
                alias: body,
            }
        }])
        assert recs[0]["response"] == f"<think>\n{body}\n</think>\nGOOD"


def test_conflicting_reasoning_aliases_fail_closed():
    body = (
        "Per ISO C11, the precondition establishes the bound and the return "
        "value is deterministic for every valid input."
    )
    recs = _convert([{
        "quadruplet": {
            "instruction": "a",
            "code": "GOOD",
            "reasoning": body,
            "logic": body + " Different claim.",
        }
    }])
    assert recs == []


def test_reasoning_tags_do_not_make_an_undersized_body_substantive():
    recs = _convert([{
        "quadruplet": {
            "instruction": "a",
            "code": "GOOD",
            "reasoning": "<think>a b c d e f</think>",
        }
    }])
    assert recs == []

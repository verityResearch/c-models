import os, sys, json, tempfile
from unittest import mock
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # english_meaning_pipeline/
from src.generation.converter import convert_english_to_jsonl
from src.verification.engine import verify_thought

SUBSTANTIVE = "If all men are mortal and Socrates is a man, then Socrates is mortal by valid inference."

@pytest.mark.parametrize("mode", [None, False, 1, [], {}, "", "thought-legacy", "THINK-JSON-V1"])
def test_invalid_conversion_format_preserves_output(tmp_path, mode):
    output = tmp_path / "output.jsonl"
    output.write_text("original")
    with pytest.raises(ValueError, match="reasoning_format"):
        convert_english_to_jsonl(str(tmp_path / "missing"), str(output),
                                 reasoning_format=mode)
    assert output.read_text() == "original"
    assert list(tmp_path.iterdir()) == [output]


def test_lossless_codec_failure_preserves_output(tmp_path, monkeypatch):
    from src.generation import converter
    source, output = tmp_path / "source.json", tmp_path / "output.jsonl"
    source.write_text(json.dumps([{"instruction": "Explain the inference.",
                                   "thought": SUBSTANTIVE, "response": "Socrates is mortal."}]))
    output.write_text("original")
    codec = mock.Mock()
    codec.encode_lossless_reasoning_response.side_effect = RuntimeError("codec failure")
    monkeypatch.setattr(converter, "_load_reasoning_codec", lambda: codec)
    with pytest.raises(RuntimeError, match="codec failure"):
        convert_english_to_jsonl(str(source), str(output), reasoning_format="think-json-v1")
    assert output.read_text() == "original"
    assert not list(tmp_path.glob("*.tmp"))


def test_default_conversion_format_unchanged(tmp_path):
    records = [{"instruction": "Explain the inference.", "thought": SUBSTANTIVE,
                "response": "Socrates is mortal."}]
    expected = [{"instruction": "Explain the inference.",
                 "response": f"<think>\n{SUBSTANTIVE}\n</think>\nSocrates is mortal."}]
    source, output = tmp_path / "source.json", tmp_path / "output.jsonl"
    source.write_text(json.dumps(records))
    convert_english_to_jsonl(str(source), str(output))
    assert [json.loads(line) for line in output.read_text().splitlines()] == expected
    convert_english_to_jsonl(str(source), str(output), reasoning_format="think-v1")
    assert [json.loads(line) for line in output.read_text().splitlines()] == expected


def test_concurrent_conversions_use_distinct_atomic_temporary_files(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from src.generation import converter

    source = tmp_path / "source.json"
    output = tmp_path / "output.jsonl"
    source.write_text(json.dumps([{
        "instruction": "Given P and P implies Q, derive Q.",
        "thought": "The premise P and implication P implies Q establish Q by modus ponens.",
        "response": "Q follows by modus ponens.",
    }]))
    barrier = Barrier(2)
    real_replace = converter.os.replace
    temporary_paths = []

    def synchronized_replace(src, dst):
        temporary_paths.append(src)
        barrier.wait(timeout=10)
        return real_replace(src, dst)

    monkeypatch.setattr(converter.os, "replace", synchronized_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(converter.convert_english_to_jsonl,
                               str(source), str(output)) for _ in range(2)]
        reports = [future.result(timeout=15) for future in futures]
    assert [report["written_rows"] for report in reports] == [1, 1]
    assert len(set(temporary_paths)) == 2
    assert len(output.read_text().splitlines()) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_cleans_up_tmp_on_crash():
    # CONVATOMIC orphan-cleanup (batch item 2): a mid-loop crash must NOT leave the
    # private temporary sibling behind -- cleanup unlinks it and re-raises.
    d = tempfile.mkdtemp()
    inp, out = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
    json.dump([{"sample": {"instruction": "Explain", "thought": SUBSTANTIVE, "response": "R"}}], open(inp, "w"))
    with mock.patch("src.generation.converter.json.dumps", side_effect=RuntimeError("boom")):
        try:
            convert_english_to_jsonl(inp, out)
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected the patched json.dumps to raise")
    assert not any(name.endswith(".tmp") for name in os.listdir(d))
    assert not os.path.exists(out), "no output file should exist when the write crashed before replace"


def _convert(records, **kw):
    d = tempfile.mkdtemp()
    inp, out = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
    json.dump(records, open(inp, "w"))
    convert_english_to_jsonl(inp, out, **kw)
    return [json.loads(l) for l in open(out) if l.strip()]


def test_substantive_thought_is_admitted_and_wrapped():
    recs = _convert([{"sample": {"instruction": "Explain", "thought": SUBSTANTIVE, "response": "Socrates is mortal."}}])
    assert len(recs) == 1
    assert "<think>" in recs[0]["response"] and "Socrates is mortal." in recs[0]["response"]


def test_empty_or_trivial_thought_is_dropped():
    recs = _convert([{"sample": {"instruction": "Explain", "thought": "", "response": "ok"}},
                     {"sample": {"instruction": "Explain", "thought": "hmm", "response": "ok"}}])
    assert recs == []


def test_malformed_record_skipped_not_crash():
    recs = _convert([
        {"sample": {"thought": SUBSTANTIVE}},                                  # missing instruction + response
        "not a dict",                                                          # junk
        {"sample": {"instruction": "ok", "thought": SUBSTANTIVE, "response": "R"}},
    ])
    assert len(recs) == 1 and "R" in recs[0]["response"]


def test_premise_alias_is_resolved():
    # Older English datasets store the trace under `premise` rather than `thought`.
    recs = _convert([{"sample": {"instruction": "a", "response": "R", "premise": SUBSTANTIVE}}])
    assert len(recs) == 1 and "<think>" in recs[0]["response"] and SUBSTANTIVE in recs[0]["response"]


def test_all_reasoning_aliases_emit_the_same_canonical_envelope():
    for alias in ("thought", "premise", "reasoning", "logic"):
        recs = _convert([{
            "sample": {
                "instruction": "Explain",
                alias: SUBSTANTIVE,
                "response": "Answer",
            }
        }])
        assert recs[0]["response"] == (
            f"<think>\n{SUBSTANTIVE}\n</think>\nAnswer")


def test_conflicting_reasoning_aliases_fail_closed():
    recs = _convert([{
        "sample": {
            "instruction": "Explain",
            "thought": SUBSTANTIVE,
            "logic": SUBSTANTIVE + " Contradictory extra claim.",
            "response": "Answer",
        }
    }])
    assert recs == []


def test_equivalent_wrapped_aliases_are_not_treated_as_a_conflict():
    recs = _convert([{
        "sample": {
            "instruction": "Explain",
            "thought": f"<thought>{SUBSTANTIVE}</thought>",
            "reasoning": f"<think>{SUBSTANTIVE}</think>",
            "response": "Answer",
        }
    }])
    assert len(recs) == 1


@pytest.mark.parametrize("tag", ["<think>", "</think>", "<THOUGHT>", "</thought>"])
def test_literal_delimiters_do_not_hide_conflicting_aliases(tag):
    left = f'The quoted token "{tag}" is present; by modus ponens, Q follows.'
    right = 'The quoted token "" is present; by modus ponens, Q follows.'
    recs = _convert([{"sample": {"instruction": "Explain the token and inference.",
                                 "thought": left, "reasoning": right,
                                 "response": "Q follows."}}])
    assert recs == []


@pytest.mark.parametrize("wrapper", ["think", "thought", "THINK", "THOUGHT"])
def test_single_outer_wrapper_remains_an_equivalent_alias(wrapper):
    recs = _convert([{"sample": {"instruction": "Explain",
                                 "thought": SUBSTANTIVE,
                                 "reasoning": f" \n<{wrapper}> {SUBSTANTIVE} </{wrapper}>\t",
                                 "response": "Answer"}}])
    assert len(recs) == 1


def test_nested_outer_wrappers_remain_equivalent():
    recs = _convert([{"sample": {"instruction": "Explain",
                                 "thought": SUBSTANTIVE,
                                 "reasoning": f"<think><thought>{SUBSTANTIVE}</thought></think>",
                                 "response": "Answer"}}])
    assert len(recs) == 1


def test_list_and_dict_thoughts_are_flattened():
    recs = _convert([
        {"sample": {"instruction": "a", "response": "R1",
                    "thought": ["1. All men are mortal.", "2. Socrates is a man, hence mortal."]}},
        {"sample": {"instruction": "b", "response": "R2",
                    "thought": {"premise": "All men are mortal and Socrates is a man.",
                                "conclusion": "Therefore Socrates is mortal by valid inference."}}},
    ])
    assert len(recs) == 2
    for r in recs:
        thought = r["response"].split("</thought>")[0]
        assert "['" not in thought and '["' not in thought and "{'" not in thought   # no repr leak


def test_teacher_emitted_thought_tags_not_double_wrapped():
    # The teacher (rule 3) wraps logic in <thought> tags, so the stored trace already contains
    # <thought>...</thought>. The converter must strip those before re-wrapping -- otherwise it bakes
    # malformed nesting (<thought>\n<thought>...</thought>\n</thought>) into the SFT target, which also
    # splits the student_interface parser (it partitions on the FIRST </thought>).
    embedded = ("<thought>If all men are mortal and Socrates is a man, then Socrates is mortal "
                "by valid inference.</thought>")
    recs = _convert([{"sample": {"instruction": "Explain", "thought": embedded, "response": "R"}}])
    assert len(recs) == 1
    body = recs[0]["response"]
    # exactly one open + one close tag (no nesting), and the first </thought> ends the real trace.
    assert body.count("<think>") == 1 and body.count("</think>") == 1
    head, _, tail = body.partition("</think>")
    assert "<think>" not in head[len("<think>"):]
    assert "<thought>" not in body and "</thought>" not in body
    assert tail.strip() == "R"


def test_think_alias_is_normalized_before_gate_and_canonical_render():
    embedded = (
        "<think>If all men are mortal and Socrates is a man, then Socrates "
        "is mortal by valid inference.</think>"
    )
    recs = _convert([{
        "sample": {
            "instruction": "Explain",
            "thought": embedded,
            "response": "<think>reserved answer markup</think>R",
        }
    }])

    assert len(recs) == 1
    body = recs[0]["response"]
    assert body.count("<think>") == 2
    assert body.count("</think>") == 2
    assert "<thought>" not in body and "</thought>" not in body
    assert body == (
        f"<think>\n{SUBSTANTIVE}\n</think>\n"
        "<think>reserved answer markup</think>R")


def test_reasoning_tags_cannot_inflate_substantive_gate():
    recs = _convert([{
        "sample": {
            "instruction": "Explain",
            "thought": "<think>a b c d e f</think>",
            "response": "R",
        }
    }])
    assert recs == []


def test_atomic_write_no_tmp_left_behind():
    # CONVATOMIC (sp): convert writes to a private sibling then os.replace()s onto out. The final
    # JSONL must exist with the expected row AND no stray ".tmp" file may survive a success.
    d = tempfile.mkdtemp()
    inp, out = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
    json.dump([{"sample": {"instruction": "Explain", "thought": SUBSTANTIVE, "response": "R"}}],
              open(inp, "w"))
    convert_english_to_jsonl(inp, out)
    assert os.path.exists(out)
    assert not any(name.endswith(".tmp") for name in os.listdir(d))
    rows = [json.loads(l) for l in open(out) if l.strip()]
    assert len(rows) == 1 and "R" in rows[0]["response"]


def test_atomic_write_leaves_existing_output_intact_on_crash():
    # CONVATOMIC (sp): a crash mid-write must leave the pre-existing output byte-for-byte
    # untouched -- the partial write lands in .tmp and the clobbering os.replace is never reached.
    from unittest import mock
    d = tempfile.mkdtemp()
    inp, out = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
    json.dump([{"sample": {"instruction": "Explain", "thought": SUBSTANTIVE, "response": "R"}}],
              open(inp, "w"))
    with open(out, "w") as f:
        f.write("OLD-CONTENT\n")
    with mock.patch("src.generation.converter.json.dumps", side_effect=RuntimeError("boom")):
        try:
            convert_english_to_jsonl(inp, out)
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass
    assert open(out).read() == "OLD-CONTENT\n", "original output must be untouched on crash"


def test_require_citation_gate():
    trace_no_cite = "We compare each element to the next and swap when out of order until sorted."
    assert verify_thought(trace_no_cite, require_citation=True)["passed"] is False
    assert verify_thought(trace_no_cite, require_citation=False)["passed"] is True
    assert verify_thought("By modus ponens, the conclusion follows from the two premises stated above.",
                          require_citation=True)["passed"] is True

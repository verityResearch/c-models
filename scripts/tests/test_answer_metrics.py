import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import answer_metrics as M
import eval_adapter_v2 as E


def test_last_answer_handles_trailing_text_and_two_lines():
    assert M.last_answer("x\nAnswer: must_be_true") == "must_be_true"
    assert M.last_answer("Answer: cannot_tell\nthinking more\nAnswer: must_be_false\nDone.") == "must_be_false"
    assert M.last_answer("no label here") is None


def test_label_key_unifies_spaces_and_underscores():
    assert M.label_key("Must be true.") == M.label_key("must_be_true")


def test_common_label_independent_of_answer_line():
    v = ["must_be_true", "must_be_false", "cannot_tell"]
    assert M.common_label("so it is not false, hence must be true", v) == "must be true"
    assert M.common_label("Answer: cannot_tell", v) == "cannot tell"
    assert M.common_label("rambling", v) is None


def test_set_equal_for_selector_lists():
    assert M.set_equal("0xa,0xb", "0xb, 0xa") is True
    assert M.set_equal("0xa", "0xa,0xb") is False
    assert M.set_equal("x", "single") is None


def test_live_fields_unchanged_by_v2():
    r = {"gold": "must_be_true"}
    ok = E.score(r, "Answer: must_be_true", None)
    assert ok["ok"] and ok["ok_lenient"] and ok["ok_last"]
    trailing = E.score(r, "Answer: must_be_true\nplus a sentence", None)
    assert not trailing["ok"] and trailing["ok_last"]          # live strict misses it, additive field catches it
    noline = E.score(r, "it is must be true", ["must_be_true", "cannot_tell"])
    assert not noline["ok"] and not noline["ok_lenient"] and noline["ok_common"]   # live lenient needs the underscored token; common does not


def test_prime_adds_format_to_system_message_without_mutating_rows():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    out = E.primed(msgs)
    assert "Answer:" in out[0]["content"] and msgs[0]["content"] == "s"

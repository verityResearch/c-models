import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/
from src.verification.engine import verify_reasoning, reasoning_to_text


def test_empty_or_short_or_wrongtype_reasoning_fails():
    for bad in ["", "   ", "ok", "free it", None, 123, {}]:
        assert verify_reasoning(bad)["passed"] is False


def test_default_admits_substantive_reasoning_without_citation():
    # The Teacher usually explains the algorithm without naming a rule id; that is still
    # valid reasoning, so the DEFAULT gate (substantive-only) admits it.
    trace = "We iterate over the entire list and remove each element in turn until it is empty."
    assert verify_reasoning(trace)["passed"] is True
    assert verify_reasoning(trace, require_citation=True)["passed"] is False   # gold-tier opt-in drops it


def test_reserved_tags_do_not_inflate_reasoning_substance():
    assert not verify_reasoning("<think>a b c d e f</think>")["passed"]
    assert not verify_reasoning("<thought>a b c d e f</thought>")["passed"]


def test_list_valued_reasoning_is_joined_and_passes():
    steps = ["1. Define a union over an int and a char array.",
             "2. Write 1 to the int and read byte 0 to detect endianness."]
    assert "\n" in reasoning_to_text(steps)
    assert verify_reasoning(steps)["passed"] is True


def test_substantive_with_cert_citation_reports_it():
    r = verify_reasoning("Per SEI CERT MEM35-C, allocate the exact size and free once to avoid a leak.")
    assert r["passed"] is True
    assert any("MEM35-C" in c for c in r["citations"])


def test_various_standards_are_recognised_under_gold_tier():
    for trace in [
        "This avoids the use-after-free described by CWE-416 by nulling the pointer after free.",
        "Following ISO C11 6.5.6 pointer arithmetic rules, we bound the index to the array size.",
        "MISRA C forbids implicit conversions here, so we cast explicitly before the comparison.",
        "POSIX requires the feature test macro for strdup, so we define it at the top of the file.",
    ]:
        assert verify_reasoning(trace, require_citation=True)["passed"] is True, trace

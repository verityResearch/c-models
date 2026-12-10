"""F-R5-1 + F-R5-3: research.curate() rule-ID VALIDITY gate.

The curation filter previously admitted a grounding brief on anchor COUNT + SHAPE alone, so
  (a) a hallucinated CERT/CWE id (MEM99-C, CWE-9999, XYZ99-C) passed as an authoritative anchor, and
  (b) ordinary prose parentheticals (example(s), note(b), if(condition)) counted as man-page function hooks,
inflating the anchor count with non-anchors.

These tests pin the fix: a CERT/CWE-SHAPED anchor that fails STRUCTURAL validity disqualifies the whole
brief (a fake rule-id must never ground a training sample), and prose parentheticals no longer count toward
MIN_ANCHORS while real API/flag anchors still do.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/

from src.generation.research import curate, CERT_C_PREFIXES


# --------------------------------------------------------------------------- #
# (a) hallucinated CERT/CWE ids disqualify the brief                          #
# --------------------------------------------------------------------------- #
def test_hallucinated_cert_prefix_disqualifies_brief():
    # XYZ is not a real SEI CERT C category prefix -> structurally invalid rule id.
    assert curate("Cite XYZ99-C; compile with -fanalyzer and -Wall.") is None


def test_hallucinated_cert_number_disqualifies_brief():
    # MEM is a real prefix but 99 is above the assigned rule-number range (a sentinel/placeholder).
    assert curate("Cite MEM99-C; compile with -fanalyzer and -Wall.") is None


def test_hallucinated_cwe_disqualifies_brief():
    # CWE-9999 is above the generous published ceiling.
    assert curate("See CWE-9999; compile with -fanalyzer and -Wall.") is None


def test_one_fake_id_disqualifies_even_with_many_valid_anchors():
    # A single fake rule-id poisons the whole brief, however many real anchors accompany it.
    text = "Cite MEM30-C, ARR30-C, CWE-190, -Wformat, -fanalyzer -- and also XYZ99-C."
    assert curate(text) is None


# --------------------------------------------------------------------------- #
# real, valid ids still pass                                                  #
# --------------------------------------------------------------------------- #
def test_valid_cert_and_cwe_pass():
    assert curate("Cite MEM30-C and CWE-190; compile with -Wformat.") is not None


def test_iso_only_brief_unaffected_by_cert_cwe_check():
    # No CERT/CWE anchors at all -> the validity check is a no-op; two other anchors still admit.
    out = curate("Follow ISO C11 and POSIX guidance.")
    assert out is not None


# --------------------------------------------------------------------------- #
# (b) prose parentheticals do not count; real function hooks do               #
# --------------------------------------------------------------------------- #
def test_prose_parentheticals_do_not_satisfy_min_anchors():
    # example(s) / note(b) / if(condition) are prose/control-flow, not man-page API anchors.
    assert curate("For example(s), note(b), and if(condition) be careful.") is None


def test_real_function_hook_anchor_still_counts():
    # printf(...) is a genuine man-page API anchor; with -Wformat that is 2 distinct anchors.
    assert curate("Use printf(const char *format, ...) and check -Wformat.") is not None


def test_memcpy_hook_counts_with_a_flag():
    assert curate("Bound memcpy(void *dest, const void *src, size_t n) and pass -fanalyzer.") is not None


# --------------------------------------------------------------------------- #
# the prefix set is the complete published SEI CERT C category set            #
# --------------------------------------------------------------------------- #
def test_cert_prefix_set_is_the_published_superset():
    expected = {"PRE", "DCL", "EXP", "INT", "FLP", "ARR", "STR", "MEM", "FIO",
                "ENV", "SIG", "ERR", "CON", "MSC", "POS", "WIN", "API"}
    assert set(CERT_C_PREFIXES) == expected

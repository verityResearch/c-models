"""Phase 1 deterministic checks for strict-C thought traces."""

import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.verification import thought_trace  # noqa: E402
from src.verification.thought_trace import check_thought_trace  # noqa: E402


def test_citation_relevance_rejects_irrelevant_standard():
    reasoning = (
        "Per POSIX, the implementation simply returns the sum of two integer "
        "arguments and has no platform-specific dependency."
    )
    code = "int add(int a, int b) { return a + b; }"
    testbench = "int add(int,int); int main(void){ return add(2,3) == 5 ? 0 : 1; }"

    result = check_thought_trace(reasoning, code, testbench)

    assert result["rejected"] is True
    assert any("irrelevant citation" in reason for reason in result["reasons"])


def test_domain_narrowing_claim_requires_code_guard():
    reasoning = "Defined only for n <= 100; the code returns n squared in that range."
    code = "int square_small(int n) { return n * n; }"
    testbench = (
        "int square_small(int); int main(void){ return square_small(3) == 9 ? 0 : 1; }"
    )

    result = check_thought_trace(reasoning, code, testbench)

    assert result["rejected"] is True
    assert any("domain narrowing" in reason for reason in result["reasons"])


def test_testbench_claim_requires_matching_testbench_evidence():
    reasoning = "The testbench exercises the zero input, so the additive identity case is covered."
    code = "int inc(int n) { return n + 1; }"
    testbench = "int inc(int); int main(void){ return inc(4) == 5 ? 0 : 1; }"

    result = check_thought_trace(reasoning, code, testbench)

    assert result["rejected"] is True
    assert any("testbench claim" in reason for reason in result["reasons"])


def test_intmax_safety_claim_is_not_automatically_testbench_claim():
    reasoning = (
        "Inputs are reduced with floored modulo, so no signed overflow occurs even at INT_MAX. "
        "Distinct argument triples yield distinct medians, so the testbench discriminates "
        "against constant-return stubs."
    )
    code = (
        "int f(int a) { int r = a % 75; if (r < 0) r += 75; return r; }"
    )
    testbench = "int f(int); int main(void){ return f(3) == 3 ? 0 : 1; }"

    result = check_thought_trace(reasoning, code, testbench)

    assert result == {"rejected": False, "reasons": []}


def test_intmax_testbench_claim_requires_intmax_testbench_literal():
    reasoning = "The testbench exercises INT_MAX to prove the boundary case."
    code = "int id(int n) { return n; }"
    testbench = "int id(int); int main(void){ return id(3) == 3 ? 0 : 1; }"

    result = check_thought_trace(reasoning, code, testbench)

    assert result["rejected"] is True
    assert any("INT_MAX" in reason for reason in result["reasons"])


def test_clean_trace_is_noop():
    reasoning = (
        "Following ISO C11 integer expression rules, the function computes the "
        "sum directly. The testbench calls add with two representative pairs."
    )
    code = "int add(int a, int b) { return a + b; }"
    testbench = (
        "int add(int,int); int main(void){ if(add(2,3)!=5) return 1; "
        "if(add(-1,1)!=0) return 1; return 0; }"
    )

    result = check_thought_trace(reasoning, code, testbench)

    assert result == {"rejected": False, "reasons": []}


def test_domain_narrowing_with_code_guard_is_noop():
    reasoning = "Defined only for n <= 100; larger values are rejected before multiplication."
    code = "int square_small(int n) { if (n > 100) return -1; return n * n; }"
    testbench = (
        "int square_small(int); int main(void){ return square_small(3) == 9 ? 0 : 1; }"
    )

    result = check_thought_trace(reasoning, code, testbench)

    assert result == {"rejected": False, "reasons": []}


def test_deterministic_layer_has_no_platform_or_toolchain_branches():
    source = inspect.getsource(thought_trace)

    forbidden = (
        ".".join(("sys", "platform")),
        ".".join(("os", "name")),
        "__" + "APPLE" + "__",
        "_" + "resolve" + "_gcc",
    )
    for needle in forbidden:
        assert needle not in source

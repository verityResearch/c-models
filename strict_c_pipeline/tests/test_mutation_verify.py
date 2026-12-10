import os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/
from run_mutation import verify_buggy_pair
from src.verification.engine import VerificationEngine

CLEAN = "#include <stdlib.h>\nvoid use(void){int*p=malloc(sizeof(int));if(!p)return;*p=1;free(p);}\n"
LEAKY = "#include <stdlib.h>\nvoid use(void){int*p=malloc(sizeof(int));if(!p)return;*p=1;}\n"  # only defect: missing free -> leak
TB = "int main(void){use();return 0;}\n"

# trusted, benign synthetic C -> host verification is safe (no sandbox needed for these)
V = VerificationEngine(container_mode=False)


@pytest.mark.skipif(sys.platform == "darwin",
                    reason="the buggy sample's only defect is a memory leak, but LeakSanitizer's leak "
                           "scan is broken on Apple Silicon macOS (LLVM #131678) so the engine forces "
                           "detect_leaks=0 there -> leak not detected. Leak detection is Linux-authoritative "
                           "(ACCEPTED divergence, docs/operations/PLATFORM_DIVERGENCE.md).")
def test_real_bug_pair_verifies():
    rec = verify_buggy_pair(V, {"code": LEAKY, "original_code": CLEAN, "testbench": TB, "is_buggy": True})
    assert rec is not None
    assert rec["verification"]["buggy_fails"] and rec["verification"]["original_passes"]
    assert rec["source"] == "mutation-verified"
    assert rec["quadruplet"]["code"] == LEAKY and rec["quadruplet"]["original_code"] == CLEAN


def test_no_detectable_bug_is_dropped():
    # a cosmetic "mutation" that is still clean -> buggy passes -> not a usable pair
    cosmetic = CLEAN.replace("*p=1;", "*p = 1;")
    rec = verify_buggy_pair(V, {"code": cosmetic, "original_code": CLEAN, "testbench": TB})
    assert rec is None


def test_identical_is_dropped():
    assert verify_buggy_pair(V, {"code": CLEAN, "original_code": CLEAN, "testbench": TB}) is None


def test_original_not_passing_is_dropped():
    # original doesn't even compile -> cannot anchor a fix
    rec = verify_buggy_pair(V, {"code": LEAKY, "original_code": "this is not C", "testbench": TB})
    assert rec is None


def test_compile_only_failure_dropped_per_codex_t01_30z():
    """Per codex T01:30Z 10-pass admission+mutation HIGH (via lead relay):
    mutation parity can pass on NON-DIFFERENTIATING input when buggy fails for
    compilation/static_analysis (build pipeline catches it syntactically) rather
    than testbench_rejection (assertions catch wrong behavior). Such pairs claim
    testbench-discrimination they don't actually demonstrate.

    Setup: buggy that fails to COMPILE (syntactically broken) while original
    compiles + passes. Pre-fix accepted this as 'compilation' DEFECT_KIND.
    Post-fix: requires testbench_rejection ONLY; compilation failure dropped."""
    syntax_error_buggy = "#include <stdlib.h>\nvoid use(void){ this is not valid C }\n"
    rec = verify_buggy_pair(V, {"code": syntax_error_buggy, "original_code": CLEAN, "testbench": TB})
    # Pre-fix would have admitted (compilation in DEFECT_KINDS).
    # Post-fix requires testbench_rejection — compile error is non-differentiating
    # at the testbench level so this pair is dropped.
    assert rec is None, (
        "Per codex T01:30Z: buggy that fails to COMPILE proves nothing about "
        "testbench-discrimination; the testbench was never even run on the buggy. "
        "Such pairs must be dropped, not silently admitted as testbench-discriminating "
        "debugging pairs."
    )


def test_declared_testbench_rejection_without_execution_is_dropped():
    class FakeVerifier:
        def verify_c_code(self, code, testbench):
            del testbench
            if code == CLEAN:
                return {"success": True, "execution_attempted": True}
            return {
                "success": False,
                "failure_kind": "testbench_rejection",
                "execution_attempted": False,
                "errors": ["not actually executed"],
            }

    assert verify_buggy_pair(
        FakeVerifier(),
        {"code": LEAKY, "original_code": CLEAN, "testbench": TB},
    ) is None

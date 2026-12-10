"""Structural-audit tests for masked-composition samples (codex MED 4 / HIGH 1 suggested regressions).

Pure parsing — no GCC. Pins that the §9.3 masked-intermediate contract is ENFORCED (trap_attempts==K alone
can't prove it, since _trap_targets counts prototypes).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))            # scripts/
from masked_composition.audit import validate_masked_composition_sample  # noqa: E402
from masked_composition.generate import generate_sample  # noqa: E402


def test_validator_accepts_generated_samples():
    """Every generated ladder (K=2..5) is a valid masked composition."""
    for i in range(24):
        ok, reason = validate_masked_composition_sample(generate_sample(i))
        assert ok, "idx %d rejected: %s" % (i, reason)


def test_validator_rejects_direct_intermediate_assert():
    """An assert that pins an intermediate directly (assert(f1(...)==...)) breaks masking -> reject."""
    quad = {
        "code": ("int f1(int seed){ return seed % 7; }\n"
                 "int f2(int seed, int prev){ return (seed + prev) % 7; }\n"),
        # asserts BOTH f2(...) and f1(...) directly -> two distinct outermost calls -> not masked
        "testbench": ("#include <assert.h>\nint f1(int seed); int f2(int seed, int prev);\n"
                      "int main(void){ assert(f2(1, f1(1)) == 2); assert(f1(2) == 2); return 0; }\n"),
    }
    ok, reason = validate_masked_composition_sample(quad)
    assert not ok and "outermost" in reason.lower()


def test_validator_rejects_code_level_chain():
    """code where the outer fn calls the inner INTERNALLY (a code-level chain) -> --wrap misses the intra-object
    call -> reject (the composition must live in the testbench)."""
    quad = {
        "code": ("int f1(int seed){ return seed % 7; }\n"
                 "int f2(int seed, int prev){ return (seed + f1(prev)) % 7; }\n"),   # f2 calls f1 in its body
        # f1 IS nested in the asserts (passes the intermediate check) so the code-level-chain check is reached
        "testbench": ("#include <assert.h>\nint f1(int seed); int f2(int seed, int prev);\n"
                      "int main(void){ assert(f2(1, f1(1)) == 4); assert(f2(2, f1(2)) == 0); return 0; }\n"),
    }
    ok, reason = validate_masked_composition_sample(quad)
    assert not ok and "code-level chain" in reason


def test_validator_rejects_prototype_only_intermediate():
    """codex HIGH 1 (the bug in my first cut): an intermediate that appears ONLY as a testbench PROTOTYPE
    (declared + defined, but never nested in a real assert call) must be REJECTED. The fixed validator derives
    call evidence from inside asserts, so the prototype alone doesn't count as participation."""
    quad = {
        "code": ("int f1(int seed){ return seed % 7; }\n"                          # defined but never nested
                 "int f2(int seed, int prev){ return (seed + prev) % 7; }\n"),     # does NOT call f1
        "testbench": ("#include <assert.h>\nint f1(int seed); int f2(int seed, int prev);\n"  # f1 prototyped
                      "int main(void){ assert(f2(1, 3) == 4); assert(f2(2, 5) == 0); return 0; }\n"),
    }
    ok, reason = validate_masked_composition_sample(quad)
    assert not ok and "prototype-only" in reason


def test_validator_rejects_arity2_pseudo_bypass():
    """codex HIGH 1: a stage with arity 2 whose BOTH args derive from the trapped intermediate (no DIRECT seed)
    arity-passes but has no surviving seed path -> trapping f1 replaces every input -> saturates. Reject."""
    quad = {
        "code": ("int f1(int seed){ return seed % 7; }\n"
                 "int f2(int a, int b){ return (a + b) % 7; }\n"),
        "testbench": ("#include <assert.h>\nint f1(int seed); int f2(int a, int b);\n"
                      "int main(void){ assert(f2(f1(1), f1(1)) == 2); assert(f2(f1(2), f1(2)) == 4); "
                      "return 0; }\n"),
    }
    ok, reason = validate_masked_composition_sample(quad)
    assert not ok and "pseudo-bypass" in reason


def test_validator_rejects_missing_seed_bypass():
    """An inner stage that takes only `prev` (no seed) has no bypass -> trapping below it saturates -> reject."""
    quad = {
        "code": ("int f1(int seed){ return seed % 7; }\n"
                 "int f2(int prev){ return prev % 7; }\n"),                          # 1 param, no seed bypass
        "testbench": ("#include <assert.h>\nint f1(int seed); int f2(int prev);\n"
                      "int main(void){ assert(f2(f1(1)) == 1); assert(f2(f1(2)) == 2); return 0; }\n"),
    }
    ok, reason = validate_masked_composition_sample(quad)
    assert not ok and "seed-bypass" in reason

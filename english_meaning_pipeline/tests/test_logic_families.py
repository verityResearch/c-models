"""Tests for the English formal-logic candidate-family system.

Run from inside english_meaning_pipeline:
    cd english_meaning_pipeline && python -m pytest tests/test_logic_families.py -q
"""
import os
import sys
import unittest

_ENG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ENG_ROOT)                       # src.verification.thought_gate
sys.path.insert(0, os.path.join(_ENG_ROOT, "scripts"))  # logic_oracle, english_families

import logic_oracle as lo
from english_families import ENGLISH_FAMILIES
from src.verification.thought_gate import verify_thought


class TestThoughtGateSingleSource(unittest.TestCase):
    """Regression: the reasoning gate must have a SINGLE definition. Production imports it from
    engine.py (orchestrator/converter), the reasoning-gate tests + scripts import it from
    thought_gate.py -- they MUST resolve to the same objects, or hardening one copy leaves the other
    stale and certifies behavior production never runs (the overflow_taxonomy single-source invariant)."""

    def test_engine_reexports_thought_gate_identity(self):
        from src.verification import engine, thought_gate
        self.assertIs(engine.verify_thought, thought_gate.verify_thought)
        self.assertIs(engine.thought_to_text, thought_gate.thought_to_text)
        self.assertIs(engine._LOGIC_CITATION, thought_gate._LOGIC_CITATION)
        self.assertIs(engine.MIN_THOUGHT_CHARS, thought_gate.MIN_THOUGHT_CHARS)
        self.assertIs(engine.MIN_THOUGHT_WORDS, thought_gate.MIN_THOUGHT_WORDS)
        # ...and the one the dedicated test imports is that same object.
        self.assertIs(verify_thought, thought_gate.verify_thought)


class TestLogicOracle(unittest.TestCase):
    def test_eval_bool(self):
        self.assertTrue(lo.eval_bool("P and (Q or not R)", {"P": True, "Q": False, "R": False}))
        self.assertFalse(lo.eval_bool("P and Q", {"P": True, "Q": False}))

    def test_eval_bool_rejects_unsafe(self):
        with self.assertRaises(ValueError):
            lo.eval_bool("__import__('os')", {})

    def test_tautology(self):
        self.assertTrue(lo.is_tautology("P or not P", ["P"]))
        self.assertFalse(lo.is_tautology("P and not P", ["P"]))

    def test_entailment(self):
        # modus ponens: P, P->Q |= Q
        self.assertTrue(lo.entails(["P", "(not P) or Q"], "Q", ["P", "Q"]))
        # affirming the consequent: P->Q, Q |/= P
        self.assertFalse(lo.entails(["(not P) or Q", "Q"], "P", ["P", "Q"]))

    def test_syllogism_valid(self):
        self.assertTrue(lo.syllogism_valid("AAA", 1))   # Barbara
        self.assertFalse(lo.syllogism_valid("AAA", 2))

    def test_check_record(self):
        self.assertTrue(lo.check_record(
            {"kind": "entailment", "premises": ["P", "(not P) or Q"],
             "conclusion": "Q", "variables": ["P", "Q"], "claim": True}))
        self.assertFalse(lo.check_record(
            {"kind": "syllogism", "mood": "AAA", "figure": 2, "claim": True}))


class TestEnglishFamilies(unittest.TestCase):
    IDXS = [0, 1, 2, 7, 42, 777]

    def test_registry_nonempty(self):
        self.assertGreaterEqual(len(ENGLISH_FAMILIES), 11)

    def test_all_families_pass_gates_at_every_tier(self):
        for fam in ENGLISH_FAMILIES:
            seen = {}
            for cx in range(4):
                for idx in self.IDXS:
                    t = fam(idx, cx)
                    name = fam.__name__
                    for key in ("instruction", "thought", "response"):
                        self.assertTrue(isinstance(t.get(key), str) and t[key].strip(),
                                        f"{name} cx={cx} idx={idx}: empty {key}")
                    self.assertTrue(
                        verify_thought(t["thought"], require_citation=True)["passed"],
                        f"{name} cx={cx} idx={idx}: thought gate failed")
                    if "_check" in t:
                        self.assertTrue(lo.check_record(t["_check"]),
                                        f"{name} cx={cx} idx={idx}: oracle disagrees with answer")
                    seen.setdefault(cx, t["thought"][:0])  # placeholder to mark tier seen
            self.assertEqual(len(seen), 4, f"{fam.__name__}: expected 4 tiers")

    def test_deterministic(self):
        for fam in ENGLISH_FAMILIES:
            a = fam(5, 2)
            b = fam(5, 2)
            self.assertEqual(a, b, f"{fam.__name__} is not deterministic in idx")

    def test_invalid_disjunction_case_matches_the_queried_conclusion(self):
        family = next(
            fam for fam in ENGLISH_FAMILIES
            if fam.__name__ == "family_disjunctive_syllogism")
        sample = family(1, 0)
        self.assertFalse(sample["_check"]["claim"])
        self.assertNotIn(
            "affirming a disjunct",
            (sample["thought"] + sample["response"]).lower())
        self.assertIn("P = True, Q = False", sample["thought"])
        self.assertIn("while falsifying Q", sample["thought"])


if __name__ == "__main__":
    unittest.main()

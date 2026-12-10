import sys
import unittest
from pathlib import Path


ENG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENG_ROOT.parent
if str(ENG_ROOT) not in sys.path:
    sys.path.insert(0, str(ENG_ROOT))
if str(ENG_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ENG_ROOT / "scripts"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import logic_oracle as lo  # noqa: E402
from english_families import ENGLISH_FAMILIES  # noqa: E402
from scripts import generate_english_candidates as gen  # noqa: E402
from src.verification.thought_gate import verify_thought  # noqa: E402


NEW_FAMILY_NAMES = {
    "family_resolution_rule",
    "family_de_morgan_tautology",
    "family_witness_quantifier",
}


class TestNewEnglishFamilies(unittest.TestCase):
    def test_auto_registered(self):
        names = {fam.__name__ for fam in ENGLISH_FAMILIES}
        self.assertTrue(NEW_FAMILY_NAMES.issubset(names))

    def test_direct_family_outputs_validate(self):
        for fam in (getattr(__import__(
                "english_topics.family_resolution_rule",
                fromlist=["family_resolution_rule"]),
                "family_resolution_rule"),
                getattr(__import__(
                    "english_topics.family_de_morgan_tautology",
                    fromlist=["family_de_morgan_tautology"]),
                    "family_de_morgan_tautology"),
                getattr(__import__(
                    "english_topics.family_witness_quantifier",
                    fromlist=["family_witness_quantifier"]),
                    "family_witness_quantifier")):
            for cx in range(4):
                sample = fam(7, cx)
                self.assertTrue(verify_thought(sample["thought"], require_citation=True)["passed"])
                self.assertTrue(lo.check_record(sample["_check"]))

    def test_witness_level_zero_defines_agreement(self):
        family = getattr(__import__(
            "english_topics.family_witness_quantifier",
            fromlist=["family_witness_quantifier"]),
            "family_witness_quantifier")
        instruction = family(7, 0)["instruction"]
        self.assertIn("range over the Boolean values", instruction)
        self.assertIn("same truth value", instruction)
        self.assertIn("both true or both false", instruction)

    def test_generator_accepts_new_families_across_tiers(self):
        families = gen._load_families()
        family_indices = [
            i for i, fam in enumerate(families)
            if fam.__name__ in NEW_FAMILY_NAMES
        ]
        self.assertEqual(len(family_indices), 3)
        for family_index in family_indices:
            seen = set()
            for complexity in range(4):
                index = family_index + len(families) * complexity
                sample = gen.build_family_candidate(
                    index, complexity=complexity
                )
                ok, errors = gen.validate_candidate(sample)
                self.assertTrue(ok, "; ".join(errors))
                self.assertEqual(
                    sample["generation"]["family_index"], family_index
                )
                seen.add(gen.sample_skeleton(sample))
            self.assertEqual(len(seen), 4)

    def test_new_family_skeletons_are_distinct_over_sample_range(self):
        rows = []
        for base in range(0, 27, 3):
            for family_name in NEW_FAMILY_NAMES:
                family = next(f for f in gen._load_families()
                              if f.__name__ == family_name)
                rows.append(family(base, complexity=base % 4))
        fingerprints = {gen.candidate_fingerprint({
            "instruction": row["instruction"],
            "thought": row["thought"],
            "response": row["response"],
        }) for row in rows}
        skeletons = {gen.sample_skeleton({
            "topic": row["topic"],
            "instruction": row["instruction"],
            "thought": row["thought"],
            "response": row["response"],
            "_check": row["_check"],
        }) for row in rows}
        self.assertGreater(len(fingerprints), 10)
        self.assertGreater(len(skeletons), 8)


if __name__ == "__main__":
    unittest.main()

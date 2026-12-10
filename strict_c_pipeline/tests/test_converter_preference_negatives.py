"""gen-PR iter-2 axis-B CONSUMER WIRING (lead's lane): convert_negatives_to_preference_jsonl expands a
sample's contrastive negatives[] into {prompt,chosen,rejected} DPO/ORPO rows -- chosen rendered through the
SAME SSOT helper as the SFT target, rejected = minimal failure-mode thought + buggy code, and the CARDINAL
soundness rule: ONLY verified_admitted=False negatives are emitted."""
import json
import os
import tempfile
import unittest

from src.generation.converter import convert_negatives_to_preference_jsonl, convert_to_jsonl
import src.generation.converter as C


def _neg(code, mode="off_by_one", admitted_false=True):
    n = {"input": 5, "expected": 6, "discriminates_because": f"{mode}:...", "polarity": "negative",
         "spec_failure_mode": mode, "code": code}
    if admitted_false:
        n["verified_admitted"] = False
    return n


def _sample(negatives, structured=False):
    quad = {"instruction": "Implement clamp(x,lo,hi).",
            "reasoning": "Clamp returns lo if x<lo, hi if x>hi, else x.",
            "code": "int clamp(int x,int lo,int hi){ return x<lo?lo:(x>hi?hi:x); }",
            "negatives": negatives}
    if structured:
        quad["tests"] = [{"input": [5, 0, 10], "expected": 5, "discriminates_because": "interior",
                          "polarity": "positive"}]
    return {"quadruplet": quad, "verification": {"success": True}}


def _run(samples, **kwargs):
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, "in.json"), os.path.join(d, "pref.jsonl")
        json.dump(samples, open(ip, "w"))
        n = convert_negatives_to_preference_jsonl(ip, op, **kwargs)
        rows = [json.loads(l) for l in open(op)] if os.path.exists(op) else []
        return n, rows


class TestPreferenceNegatives(unittest.TestCase):
    def test_contradictory_positive_cannot_form_preference_pair(self):
        for extra in (
            {"errors": ["execution failed"]}, {"errors": "unavailable"},
            {"failure_kind": "infrastructure_error"},
            {"layers": {"execution": False}},
            {"layers": {"execution": "true"}}, {"layers": []},
        ):
            with self.subTest(extra=extra):
                sample = _sample([_neg("int clamp(){return 1;}")])
                sample["verification"].update(extra)
                self.assertEqual(_run([sample]), (0, []))

    def test_expands_1_to_N_with_correct_shape(self):
        n, rows = _run([_sample([_neg("int clamp(){return (x)+1;}", "off_by_one"),
                                 _neg("int clamp(){return (x)*2;}", "wrong_arithmetic_op")])])
        self.assertEqual(n, 2)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual(set(r), {"prompt", "chosen", "rejected"})  # load_preference_pairs shape
            self.assertEqual(r["prompt"], "Implement clamp(x,lo,hi).")
            self.assertIn("int clamp(int x,int lo,int hi)", r["chosen"])  # correct code in chosen
        # rejected SHARES the chosen <thought> (differs only in the code) -- no giveaway label cue that would
        # let DPO win on the label instead of code-correctness (iter-2 measurement finding).
        chosen_thought = rows[0]["chosen"].rpartition("</thought>")[0]
        self.assertIn(chosen_thought, rows[0]["rejected"])              # same thought as chosen
        self.assertNotIn("contrastive negative", rows[0]["rejected"])   # no label tell
        self.assertIn("return (x)+1;", rows[0]["rejected"])             # buggy code in rejected

    def test_cardinal_rule_drops_negative_not_admit_false(self):
        # verified_admitted missing or != False -> NOT emitted (un-gated negative must never become a pair)
        s = _sample([_neg("int c(){return 1;}", admitted_false=False)])  # no verified_admitted flag
        n, rows = _run([s])
        self.assertEqual(n, 0)
        self.assertEqual(rows, [])

    def test_negative_with_no_code_dropped(self):
        bad = {"input": 5, "expected": 6, "polarity": "negative", "spec_failure_mode": "off_by_one",
               "verified_admitted": False}  # no code
        n, _ = _run([_sample([bad])])
        self.assertEqual(n, 0)

    def test_unmarked_positive_is_fail_closed_unless_explicitly_allowed(self):
        sample = _sample([_neg("int clamp(){return 1;}")])
        sample.pop("verification")

        default_n, default_rows = _run([sample])
        legacy_n, legacy_rows = _run(
            [sample], require_verification=False)

        self.assertEqual((default_n, default_rows), (0, []))
        self.assertEqual(legacy_n, 1)
        self.assertEqual(len(legacy_rows), 1)

    def test_chosen_matches_sft_render(self):
        # the chosen response must be byte-identical to convert_to_jsonl's SFT target for the same positive
        # (the SSOT helper guarantees it). Compare on a structured sample (trace_renderer path).
        with tempfile.TemporaryDirectory() as d:
            samp = _sample([_neg("int c(){return 1;}")], structured=True)
            ip = os.path.join(d, "in.json"); json.dump([samp], open(ip, "w"))
            sft = os.path.join(d, "sft.jsonl"); convert_to_jsonl(ip, sft)
            sft_resp = json.loads(open(sft).readline())["response"]
            pref = os.path.join(d, "pref.jsonl"); convert_negatives_to_preference_jsonl(ip, pref)
            chosen = json.loads(open(pref).readline())["chosen"]
            self.assertEqual(sft_resp, chosen)  # chosen == SFT target, byte-identical

    def test_think_alias_normalizes_identically_in_sft_and_preferences(self):
        sample = _sample([_neg("int c(){return 1;}")])
        sample["quadruplet"]["reasoning"] = (
            "<think>Per ISO C11, clamp returns the lower or upper bound when "
            "needed and otherwise preserves the input deterministically.</think>"
        )
        with tempfile.TemporaryDirectory() as d:
            source = os.path.join(d, "in.json")
            json.dump([sample], open(source, "w"))
            sft_path = os.path.join(d, "sft.jsonl")
            pref_path = os.path.join(d, "pref.jsonl")
            convert_to_jsonl(source, sft_path)
            convert_negatives_to_preference_jsonl(source, pref_path)
            sft_response = json.loads(open(sft_path).readline())["response"]
            pref = json.loads(open(pref_path).readline())

        self.assertEqual(pref["chosen"], sft_response)
        self.assertNotIn("<thought>", pref["chosen"])
        self.assertNotIn("</thought>", pref["rejected"])
        self.assertEqual(pref["chosen"].count("<think>"), 1)

    def test_undersized_tag_wrapped_reasoning_is_dropped_like_sft(self):
        sample = _sample([_neg("int c(){return 1;}")])
        sample["quadruplet"]["reasoning"] = (
            "<thought>a b c d e f</thought>"
        )
        n, rows = _run([sample])
        self.assertEqual((n, rows), (0, []))


if __name__ == "__main__":
    unittest.main()


class TestPreferenceBudgetDrop(unittest.TestCase):
    def test_over_budget_pair_is_DROPPED_not_emitted(self):
        # agent exercise + lead call: a pair whose chosen/rejected exceeds the token budget is DROPPED
        # (a truncated DPO pair cuts the discriminating code -> flips the contrast). Better no pair.
        huge = "int clamp(){\n" + ("  int pad_variable_to_inflate_token_count = 0;\n" * 300) + "  return 1;\n}"
        n, rows = _run([_sample([_neg(huge, "off_by_one")])])
        self.assertEqual(n, 0)        # dropped, not emitted
        self.assertEqual(rows, [])

    def test_in_budget_pair_still_emitted(self):
        n, rows = _run([_sample([_neg("int clamp(){return (x)+1;}", "off_by_one")])])
        self.assertEqual(n, 1)

    def test_prompt_over_budget_pair_is_dropped(self):
        sample = _sample([_neg("int clamp(){return (x)+1;}", "off_by_one")])
        sample["quadruplet"]["instruction"] = "x" * 120
        old_estimate = C._estimate_tokens
        C._estimate_tokens = lambda text, _tokenizer=None: len(text)
        try:
            n, rows = _run([sample], token_budget=180)
        finally:
            C._estimate_tokens = old_estimate

        self.assertEqual(n, 0)
        self.assertEqual(rows, [])

    def test_supplied_tokenizer_controls_exact_budget(self):
        class Tokenizer:
            @staticmethod
            def encode(text):
                return list(text)

        n, rows = _run(
            [_sample([_neg("int clamp(){return (x)+1;}", "off_by_one")])],
            tokenizer=Tokenizer(), token_budget=30)
        self.assertEqual((n, rows), (0, []))

    def test_invalid_token_budget_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _run([_sample([])], token_budget=True)

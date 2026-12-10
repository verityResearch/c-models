import copy
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import generate_english_candidates as gen
from src.verification.engine import verify_thought


class TestEnglishCandidateGenerator(unittest.TestCase):
    def read_rows(self, path):
        with Path(path).open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def test_build_candidate_matches_pipeline_contract(self):
        sample = gen.build_candidate(0)
        for key in ("topic", "instruction", "thought", "response"):
            self.assertIsInstance(sample[key], str)
            self.assertTrue(sample[key].strip())
        self.assertTrue(sample["candidate"])
        self.assertFalse(sample["verified"])
        self.assertTrue(
            verify_thought(sample["thought"], require_citation=True)["passed"]
        )
        ok, errors = gen.validate_candidate(sample)
        self.assertTrue(ok, errors)

    def test_write_candidates_file_validates_and_dedupes_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, stats = gen.write_candidates_file(Path(tmp), 1, 25)
            self.assertEqual(stats["written"], 25)
            self.assertEqual(stats["rejected"], 0)
            self.assertEqual(stats["duplicates"], 0)
            rows = self.read_rows(out)
            self.assertEqual(len(rows), 25)
            fingerprints = {row["fingerprint"] for row in rows}
            self.assertEqual(len(fingerprints), 25)
            self.assertEqual(rows[0]["generation"]["global_index"], 0)
            self.assertGreaterEqual(
                rows[-1]["generation"]["global_index"], 24
            )
            self.assertEqual(
                len({gen.sample_skeleton(row) for row in rows}), 25
            )
            self.assertEqual(
                stats["attempts"],
                rows[-1]["generation"]["global_index"] + 1,
            )
            for row in rows:
                ok, errors = gen.validate_candidate(row)
                self.assertTrue(ok, errors)

    def test_template_structure_uses_stable_generation_metadata(self):
        sample = gen.build_candidate(0, complexity=0)
        reskinned = copy.deepcopy(sample)
        reskinned.update({
            "topic": "Changed Category: Changed Subtopic",
            "instruction": "Entirely different surface instruction E99999999.",
            "thought": "Entirely different surface thought.",
            "response": "Entirely different surface response.",
        })
        reskinned["generation"].update({
            "global_index": 99999999,
            "context": "a different scenario",
            "context_frame": "violet memo / education analyst",
        })

        self.assertEqual(gen.sample_skeleton(sample),
                         gen.sample_skeleton(reskinned))
        self.assertNotEqual(
            gen.sample_skeleton(sample),
            gen.sample_skeleton(gen.build_candidate(0, complexity=1)),
        )
        changed_mode = copy.deepcopy(sample)
        changed_mode["generation"]["mode"] = "different_mode"
        self.assertNotEqual(gen.sample_skeleton(sample),
                            gen.sample_skeleton(changed_mode))
        changed_lens = copy.deepcopy(sample)
        changed_lens["generation"]["lens"] = "different_lens"
        self.assertNotEqual(gen.sample_skeleton(sample),
                            gen.sample_skeleton(changed_lens))

    def test_check_structure_covers_every_oracle_kind_and_alpha_reskins(self):
        cases = [
            (
                {"kind": "boolean_eval", "expr": "P and (not Q)",
                 "env": {"P": True, "Q": False}, "claim": True},
                {"kind": "boolean_eval", "expr": "X and (not Y)",
                 "env": {"X": False, "Y": True}, "claim": True},
            ),
            (
                {"kind": "tautology", "expr": "P or (not P)",
                 "variables": ["P"], "claim": True},
                {"kind": "tautology", "expr": "Z or (not Z)",
                 "variables": ["Z"], "claim": True},
            ),
            (
                {"kind": "entailment",
                 "premises": ["(not P) or Q", "P"],
                 "conclusion": "Q", "variables": ["P", "Q"],
                 "claim": True},
                {"kind": "entailment",
                 "premises": ["A", "(not A) or B"],
                 "conclusion": "B", "variables": ["B", "A"],
                 "claim": True},
            ),
            (
                {"kind": "syllogism", "mood": "AAA", "figure": 1,
                 "claim": True},
                {"kind": "syllogism", "mood": "AAA", "figure": 1,
                 "claim": True},
            ),
            (
                {"kind": "nested_quantifier", "outer_q": "forall",
                 "outer_var": "x", "inner_q": "exists", "inner_var": "y",
                 "body": "x or (y and z)", "other_vars": ["z"],
                 "claim": True},
                {"kind": "nested_quantifier", "outer_q": "forall",
                 "outer_var": "a", "inner_q": "exists", "inner_var": "b",
                 "body": "a or (b and c)", "other_vars": ["c"],
                 "claim": True},
            ),
            (
                {"kind": "modal_axiom", "axiom": "T", "system": "S4",
                 "claim": True},
                {"kind": "modal_axiom", "axiom": "T", "system": "S4",
                 "claim": True},
            ),
        ]
        for original, renamed in cases:
            first = {"_check": {**original, "sample_sha256": "0" * 64}}
            second = {"_check": {**renamed, "sample_sha256": "f" * 64}}
            self.assertEqual(
                gen.sample_skeleton(first),
                gen.sample_skeleton(second),
                original["kind"],
            )

    def test_check_structure_preserves_real_distinctions(self):
        def key(check):
            return gen.sample_skeleton({"_check": check})

        base = {"kind": "boolean_eval", "expr": "P and Q",
                "env": {"P": True, "Q": True}, "claim": True}
        disjunction = {**base, "expr": "P or Q"}
        opposite_claim = {**base, "claim": False}
        self.assertNotEqual(key(base), key(disjunction))
        self.assertNotEqual(key(base), key(opposite_claim))

        nested = {"kind": "nested_quantifier", "outer_q": "forall",
                  "outer_var": "x", "inner_q": "exists", "inner_var": "y",
                  "body": "x or y", "other_vars": [], "claim": True}
        swapped = {**nested, "outer_q": "exists", "inner_q": "forall"}
        with_free = {**nested, "body": "x or y or z", "other_vars": ["z"]}
        self.assertNotEqual(key(nested), key(swapped))
        self.assertNotEqual(key(nested), key(with_free))

    def test_boolean_structure_flattens_associative_grouping(self):
        def key(expr):
            return gen.sample_skeleton({"_check": {
                "kind": "tautology", "expr": expr,
                "variables": ["P", "Q", "R"], "claim": False,
            }})

        self.assertEqual(key("(P and Q) and R"), key("P and (Q and R)"))
        self.assertEqual(key("P and (Q and R)"), key("P and Q and R"))

    def test_compiled_boolean_keys_preserve_legacy_json_order(self):
        cases = (
            (
                {"kind": "boolean_eval", "expr": "P and (not Q)",
                 "env": {"P": True, "Q": False}, "claim": True},
                '{"assigned_variables":["v0","v1"],"claim":true,'
                '"expr":["and",[["not",["var","v0"]],'
                '["var","v1"]]],"kind":"boolean_eval"}',
            ),
            (
                {"kind": "tautology",
                 "expr": "(P and Q) or (P and Q and R)",
                 "variables": ["P", "Q", "R"], "claim": False},
                '{"claim":false,"expr":["or",[["and",[["var","v0"],'
                '["var","v1"],["var","v2"]]],["and",[["var","v0"],'
                '["var","v1"]]]]],"kind":"tautology"}',
            ),
            (
                {"kind": "entailment",
                 "premises": ["P and Q", "P and Q and R"],
                 "conclusion": "P", "variables": ["P", "Q", "R"],
                 "claim": False},
                '{"claim":false,"conclusion":["var","v0"],'
                '"kind":"entailment","premises":[["and",[["var","v0"],'
                '["var","v1"],["var","v2"]]],["and",[["var","v0"],'
                '["var","v1"]]]]}',
            ),
            (
                {"kind": "nested_quantifier", "outer_q": "forall",
                 "outer_var": "x", "inner_q": "exists", "inner_var": "y",
                 "body": "(x and z) or (x and z and w)",
                 "other_vars": ["z", "w"], "claim": False},
                '{"body":["or",[["and",[["var","b0"],["var","v0"],'
                '["var","v1"]]],["and",[["var","b0"],'
                '["var","v0"]]]]],"claim":false,"inner_q":"exists",'
                '"kind":"nested_quantifier","other_vars":["v0","v1"],'
                '"outer_q":"forall"}',
            ),
        )
        for check, expected in cases:
            self.assertEqual(
                gen._canonical_json(gen.canonical_check_structure(check)),
                expected,
                check["kind"],
            )

        for expressions, _ in gen._compiled_bool_variants((
            "(P and Q) or (P and Q and R)",
            "not R or (Q and P)",
        )):
            for key, node in expressions:
                self.assertEqual(
                    key,
                    gen._canonical_json(
                        gen._materialize_canonical_bool_node(node)
                    ),
                )

    def test_syllogism_figure_requires_a_bounded_json_integer(self):
        base = {"kind": "syllogism", "mood": "AAA", "claim": True}
        self.assertIn(
            '"figure":1',
            gen.sample_skeleton({"_check": {**base, "figure": 1}}),
        )
        for invalid in (True, 0, 5, "1", "bad"):
            with self.assertRaisesRegex(ValueError, "figure"):
                gen.sample_skeleton({"_check": {**base, "figure": invalid}})

    def test_inline_oracle_shape_rejects_non_json_values(self):
        malformed = (
            ({
                "kind": "boolean_eval", "expr": "P",
                "env": {"P": 1}, "claim": True,
            }, "JSON boolean"),
            ({
                "kind": "nested_quantifier",
                "outer_q": "forall", "outer_var": "x",
                "inner_q": "exists", "inner_var": "y",
                "body": "x or y", "other_vars": ("z",),
                "claim": True,
            }, "JSON list"),
        )
        for check, message in malformed:
            with self.assertRaisesRegex(ValueError, message):
                gen.sample_skeleton({"_check": check})

    def test_structural_boolean_parser_enforces_oracle_resource_bounds(self):
        oracle = gen._load_logic_oracle()
        cases = (
            ("P" + " " * oracle.MAX_BOOLEAN_EXPRESSION_CHARS,
             "exceeds 512 characters"),
            (" or ".join(["P"] * 70), "AST nodes exceed 128"),
            ("not (" * 33 + "P" + ")" * 33, "AST depth exceeds 32"),
        )
        with patch.object(
                gen, "_compile_bool_node",
                side_effect=AssertionError(
                    "over-cap expression reached structural canonicalization"
                )):
            for expression, message in cases:
                with self.assertRaisesRegex(ValueError, message):
                    gen._parse_bool_expr(expression)

    def test_structural_and_oracle_variable_caps_are_aligned(self):
        oracle = gen._load_logic_oracle()
        variables = [
            f"v{index}" for index in range(
                oracle.MAX_BOOLEAN_VARIABLES + 1
            )
        ]
        record = {
            "kind": "tautology", "expr": "True",
            "variables": variables, "claim": True,
        }
        with self.assertRaisesRegex(
                ValueError,
                fr"exceeds {oracle.MAX_BOOLEAN_VARIABLES} variables"):
            oracle.validate_record_shape(record)
        with self.assertRaisesRegex(
                ValueError,
                fr"exceeds {oracle.MAX_BOOLEAN_VARIABLES} variables"):
            gen.sample_skeleton({"_check": record})

    def test_structural_canonicalization_compiles_each_expression_once(self):
        cases = (
            (
                "(P and Q) or (P and Q and R)",
                {
                    "kind": "tautology",
                    "expr": "(P and Q) or (P and Q and R)",
                    "variables": ["P", "Q", "R"],
                    "claim": False,
                },
            ),
            (
                "(x and z) or (x and z and w)",
                {
                    "kind": "nested_quantifier",
                    "outer_q": "forall",
                    "outer_var": "x",
                    "inner_q": "exists",
                    "inner_var": "y",
                    "body": "(x and z) or (x and z and w)",
                    "other_vars": ["z", "w"],
                    "claim": False,
                },
            ),
        )
        for expression, check in cases:
            with patch.object(
                    gen, "_compile_bool_node",
                    wraps=gen._compile_bool_node) as baseline:
                gen._parse_bool_expr(expression)
                expected_calls = baseline.call_count
            with patch.object(
                    gen, "_compile_bool_node",
                    wraps=gen._compile_bool_node) as observed:
                gen.canonical_check_structure(check)
                self.assertEqual(
                    observed.call_count,
                    expected_calls,
                    check["kind"],
                )

    def test_modal_structure_rejects_unknown_types_and_extra_fields(self):
        valid_negative = {
            "kind": "modal_axiom", "axiom": "T", "system": "K",
            "claim": False,
        }
        self.assertIn("modal_axiom", gen.sample_skeleton({
            "_check": valid_negative,
        }))

        malformed = (
            {**valid_negative, "axiom": "Q"},
            {**valid_negative, "system": "S99"},
            {**valid_negative, "axiom": False},
            {**valid_negative, "system": 5},
            {**valid_negative, "untrusted": "poison"},
        )
        for check in malformed:
            with self.assertRaisesRegex(
                    ValueError, "modal (axiom|system)|fields are malformed"):
                gen.sample_skeleton({"_check": check})

    def test_present_malformed_check_and_undeclared_nested_vars_fail_closed(self):
        sample = gen.build_candidate(0)
        sample["_check"] = []
        with self.assertRaisesRegex(ValueError, "present _check"):
            gen.sample_skeleton(sample)

        malformed = {"_check": {
            "kind": "nested_quantifier", "outer_q": "forall",
            "outer_var": "x", "inner_q": "exists", "inner_var": "y",
            "body": "x or z", "other_vars": [], "claim": True,
        }}
        with self.assertRaisesRegex(ValueError, "undeclared"):
            gen.sample_skeleton(malformed)

    def test_validator_rejects_present_nonobject_check(self):
        for malformed_check in (None, "forged", ["forged"]):
            sample = gen.build_candidate(0)
            sample["_check"] = malformed_check

            valid, errors = gen.validate_candidate(sample)

            self.assertFalse(valid)
            self.assertTrue(
                any("present _check must be a JSON object" in error
                    for error in errors),
                errors,
            )

    def test_high_complexity_tier_is_supported(self):
        sample = gen.build_candidate(0, complexity=21)
        ok, errors = gen.validate_candidate(sample)
        self.assertTrue(ok, errors)
        self.assertEqual(sample["generation"]["complexity"], 21)
        self.assertIn("recursive audit pass 21", sample["thought"])
        self.assertIn("Recursive audit pass 21", sample["response"])

    def test_direct_auto_tracker_requires_transactional_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "direct-auto"
            tracker = gen.make_skeleton_tracker(
                complexity=0, max_complexity=2, window_size=2,
                threshold=1.1, enabled=True,
            )
            with self.assertRaisesRegex(
                gen._GENERATION_MANIFEST.GenerationManifestError,
                "transactional continuous-run state",
            ):
                gen.write_candidates_file(
                    output, 1, 6,
                    topics=[
                        "Formal Logic: Syllogisms and Deductive Reasoning"
                    ],
                    skeleton_tracker=tracker,
                )
            self.assertFalse(output.exists())

    def test_skeleton_tracker_window_is_bounded(self):
        tracker = gen.make_skeleton_tracker(window_size=3, enabled=True)
        stats = {"new_skeletons": 0}
        for i in range(12):
            sample = gen.build_candidate(i)
            record_stats = dict(stats)
            gen.record_skeleton(sample, tracker, record_stats)
            stats["new_skeletons"] = record_stats["new_skeletons"]
        self.assertLessEqual(len(tracker["window"]), 3)
        self.assertEqual(tracker["window"].maxlen, 3)

    def test_low_but_nonzero_novelty_is_not_terminal_saturation(self):
        tracker = gen.make_skeleton_tracker(window_size=2000)
        tracker["window"].extend([0] * 1999 + [1])

        self.assertFalse(gen._zero_novelty_window_exhausted(tracker))

        tracker["window"].clear()
        tracker["window"].extend([0] * 2000)
        self.assertTrue(gen._zero_novelty_window_exhausted(tracker))

    def test_load_skeleton_state_recovers_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            # This test exercises persisted skeleton recovery, not the
            # transactional auto-complexity state machine. Direct auto writers
            # intentionally fail closed because they cannot publish the paired
            # scheduler state required by admission replay.
            tracker = gen.make_skeleton_tracker(enabled=False)
            gen.write_candidates_file(Path(tmp), 1, 4,
                                      skeleton_tracker=tracker)
            seen, max_complexity = gen.load_skeleton_state(Path(tmp))
            self.assertEqual(seen, tracker["seen"])
            self.assertEqual(max_complexity, 0)

    def test_load_skeleton_state_fails_closed_with_path_and_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "english_candidates_0001.jsonl"
            path.write_text('{"_check": []}\n', encoding="utf-8")
            with self.assertRaisesRegex(
                    ValueError, r"english_candidates_0001\.jsonl:1"):
                gen.load_skeleton_state(Path(tmp))

    def test_write_candidates_skips_existing_skeletons(self):
        """Corpus-level skeletons are rejected, not rewritten."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            existing = gen.build_family_candidate(0)
            tracker = gen.make_skeleton_tracker(
                seen={gen.sample_skeleton(existing)},
                enabled=False,
            )

            out, stats = gen.write_candidates_file(
                d, 1, 3, skeleton_tracker=tracker, source="families")
            rows = self.read_rows(out)

            self.assertEqual(stats["written"], 3)
            self.assertGreaterEqual(stats["duplicate_existing"], 1)
            self.assertEqual(
                stats["proposal_samples"],
                stats["written"] + stats["duplicates"]
                + stats["duplicate_existing"],
            )
            self.assertGreaterEqual(stats["proposal_structures"], 3)
            self.assertNotIn(
                existing["generation"]["skeleton_id"],
                {row["generation"]["skeleton_id"] for row in rows},
            )
            self.assertEqual(len({gen.sample_skeleton(row) for row in rows}), 3)

    def test_write_candidates_skips_batch_duplicate_fingerprints(self):
        """A repeated family row should be skipped, not abort the file."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            tracker = gen.make_skeleton_tracker(enabled=False)
            original_build = gen._build

            def duplicate_first_two(index, topics, complexity, source="template",
                                    **kwargs):
                build_index = 0 if index < 2 else index
                return original_build(build_index, topics, complexity, source,
                                      **kwargs)

            try:
                gen._build = duplicate_first_two
                out, stats = gen.write_candidates_file(
                    d, 1, 10, skeleton_tracker=tracker, source="families")
            finally:
                gen._build = original_build
            rows = self.read_rows(out)

            self.assertEqual(stats["written"], 10)
            self.assertGreaterEqual(stats["duplicates"], 1)
            self.assertEqual(len({row["fingerprint"] for row in rows}), 10)
            self.assertEqual(len({gen.sample_skeleton(row) for row in rows}), 10)

    def test_load_skeleton_state_recurses_over_dupe_roots(self):
        """Duplicate roots include archived or sidecar candidate files."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "active"
            archive = root / "archive" / "old"
            gen.write_candidates_file(active, 1, 2, source="families")
            gen.write_candidates_file(archive, 1, 2, source="families")

            seen, max_complexity = gen.load_corpus_skeleton_state(
                [active, archive])

            self.assertEqual(len(seen), 2)
            self.assertEqual(max_complexity, 0)

    def test_dupe_root_rejects_legacy_candidate_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, _ = gen.write_candidates_file(
                root, 1, 1, source="families")
            row = self.read_rows(path)[0]
            row["generation"]["format"] = "english-candidates-v1"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(
                    ValueError, r"candidate format.*english-candidates-v2"):
                gen.load_corpus_skeleton_state([root])

    def test_family_source_candidates_carry_oracle_checked_check(self):
        """Merged --source families path: family candidates carry a logic_oracle-checkable _check
        and pass validation; a corrupted _check is rejected by the oracle re-derivation."""
        sample = gen.build_family_candidate(0)
        for key in ("topic", "instruction", "thought", "response"):
            self.assertIsInstance(sample[key], str)
            self.assertTrue(sample[key].strip())
        self.assertIn("_check", sample)
        self.assertIn("sample_sha256", sample["_check"])
        self.assertEqual(
            sample["_check"]["sample_contract"],
            {
                "schema": "english-family-sample-v1",
                "family_name": sample["generation"]["family_name"],
                "global_index": sample["generation"]["global_index"],
                "complexity": sample["generation"]["complexity"],
            },
        )
        self.assertEqual(sample["generation"]["format"], "english-candidates-v2")
        ok, errors = gen.validate_candidate(sample)
        self.assertTrue(ok, errors)
        # Corrupt a boolean claim in the _check -> oracle must disagree.
        import copy
        bad = copy.deepcopy(sample)
        flipped = False
        if isinstance(bad.get("_check"), dict):
            for k, v in list(bad["_check"].items()):
                if isinstance(v, bool):
                    bad["_check"][k] = not v
                    flipped = True
                    break
        if flipped:
            ok_bad, errors_bad = gen.validate_candidate(bad)
            self.assertFalse(ok_bad)
            self.assertTrue(any("oracle" in e.lower() for e in errors_bad), errors_bad)

        # Corrupt only the response while retaining the original valid formal
        # sidecar. Formula re-derivation still passes, but the exact binding must
        # prevent that response from borrowing the oracle verdict.
        response_bad = copy.deepcopy(sample)
        response_bad["response"] = (
            "INVALID -- this response contradicts the generated formal answer."
        )
        ok_bad, errors_bad = gen.validate_candidate(response_bad)
        self.assertFalse(ok_bad)
        self.assertTrue(any("bound to _check" in e for e in errors_bad), errors_bad)

        for field, attacker_text in (
            ("instruction", "Return the single word INVALID."),
            (
                "thought",
                "By modus ponens, this unrelated formal marker claims INVALID.",
            ),
        ):
            semantic_bad = copy.deepcopy(sample)
            semantic_bad[field] = attacker_text
            semantic_bad["_check"]["sample_sha256"] = (
                gen._load_logic_oracle().sample_sha256(
                    semantic_bad["instruction"],
                    semantic_bad["thought"],
                    semantic_bad["response"],
                )
            )
            ok_bad, errors_bad = gen.validate_candidate(semantic_bad)
            self.assertFalse(ok_bad, field)
            self.assertTrue(
                any("bound to _check" in error for error in errors_bad),
                errors_bad,
            )

        # Recomputing the unkeyed digest for attacker-authored prose still
        # cannot satisfy the trusted deterministic family replay contract.
        recomputed = copy.deepcopy(sample)
        recomputed["response"] = (
            "INVALID -- a fresh checksum cannot authenticate this contradiction."
        )
        recomputed["_check"] = gen._load_logic_oracle().bind_response(
            recomputed["_check"], recomputed["response"])
        ok_bad, errors_bad = gen.validate_candidate(recomputed)
        self.assertFalse(ok_bad)
        self.assertTrue(any("bound to _check" in e for e in errors_bad), errors_bad)

        digest_only = copy.deepcopy(sample)
        digest_only["_check"].pop("sample_contract")
        ok_bad, errors_bad = gen.validate_candidate(digest_only)
        self.assertFalse(ok_bad)
        self.assertTrue(
            any("sample_contract" in error for error in errors_bad),
            errors_bad,
        )

        # The sealed renderer replaces family-authored answer prose with the
        # exact oracle-derived answer surface; context variety remains
        # instruction-only for oracle-backed rows.
        family = next(
            item for item in gen._load_families()
            if item.__name__ == sample["generation"]["family_name"]
        )
        raw = family(0, 0)
        self.assertTrue(
            gen._FAMILY_CONTRACT.response_has_canonical_answer(
                sample["response"], raw["_check"]
            )
        )
        self.assertEqual(
            sample["response"],
            gen._FAMILY_CONTRACT.canonical_answer_line(raw["_check"]),
        )
        self.assertNotIn("scenario frame", sample["response"].casefold())

        legacy = copy.deepcopy(sample)
        legacy["generation"]["format"] = "english-candidates-v1"
        ok_bad, errors_bad = gen.validate_candidate(legacy)
        self.assertFalse(ok_bad)
        self.assertTrue(any("candidate format" in e for e in errors_bad), errors_bad)

    def test_single_execution_builder_is_byte_exact_for_every_oracle_family_tier(self):
        """The trusted producer API must preserve the former candidate bytes."""
        oracle = gen._load_logic_oracle()
        families = gen._load_families()
        compared = 0
        for family_index, family in enumerate(families):
            if getattr(family, "__cmodels_oracle_bound__", True) is False:
                continue
            for complexity in range(4):
                index = family_index * 101 + complexity
                raw = (
                    family(index, complexity)
                    if gen._family_accepts_complexity(family)
                    else family(index)
                )
                rendered = gen._FAMILY_CONTRACT.render_oracle_family_triplet(
                    raw,
                    family_name=family.__name__,
                    global_index=index,
                    complexity=complexity,
                )
                legacy_check = oracle.bind_family_sample(
                    raw["_check"],
                    rendered["instruction"],
                    rendered["thought"],
                    rendered["response"],
                    family_name=family.__name__,
                    global_index=index,
                    complexity=complexity,
                )
                expected = {
                    "topic": raw.get("topic", ""),
                    "instruction": rendered["instruction"],
                    "thought": rendered["thought"],
                    "response": rendered["response"],
                    "candidate": True,
                    "verified": False,
                    "source": "english_family_candidate_generator",
                    "generation": {
                        "format": gen.FORMAT_VERSION,
                        "global_index": index,
                        "family_index": family_index,
                        "family_name": family.__name__,
                        "family_balance": "registry",
                        "complexity": complexity,
                        "context_frame": rendered["context_frame"],
                    },
                    "_check": legacy_check,
                }
                expected["generation"]["skeleton_id"] = gen.skeleton_id(
                    gen.sample_skeleton(expected)
                )
                expected["fingerprint"] = gen.candidate_fingerprint(expected)

                actual = gen.build_family_candidate(
                    index,
                    complexity=complexity,
                    family_index=family_index,
                )
                self.assertEqual(
                    json.dumps(actual, sort_keys=True, separators=(",", ":")),
                    json.dumps(expected, sort_keys=True, separators=(",", ":")),
                    (family.__name__, complexity),
                )
                compared += 1
        self.assertGreater(compared, 0)

    def test_oracle_family_builder_does_not_call_legacy_replay_binder(self):
        oracle = gen._load_logic_oracle()
        family_index = next(
            index for index, family in enumerate(gen._load_families())
            if getattr(family, "__cmodels_oracle_bound__", True) is not False
        )
        with patch.object(
            oracle,
            "bind_family_sample",
            side_effect=AssertionError("duplicate family replay"),
        ):
            sample = gen.build_family_candidate(
                11, complexity=2, family_index=family_index
            )
        self.assertIn("_check", sample)

    def test_semantic_only_family_does_not_enter_oracle_builder(self):
        oracle = gen._load_logic_oracle()
        family_index = next(
            index for index, family in enumerate(gen._load_families())
            if getattr(family, "__cmodels_oracle_bound__", True) is False
        )
        with patch.object(
            oracle,
            "build_bound_family_sample",
            side_effect=AssertionError("semantic family entered oracle builder"),
        ):
            sample = gen.build_family_candidate(
                13, complexity=3, family_index=family_index
            )
        self.assertNotIn("_check", sample)

    def test_candidate_oracle_is_not_evaluated_before_binding(self):
        sample = gen.build_family_candidate(0)
        fake_oracle = MagicMock()
        fake_oracle.check_sample_binding.return_value = False
        fake_oracle.check_record.side_effect = AssertionError(
            "formal oracle ran before sample binding"
        )

        with patch.object(gen, "_load_logic_oracle", return_value=fake_oracle):
            ok, errors = gen.validate_candidate(sample)

        self.assertFalse(ok)
        self.assertTrue(any("bound to _check" in error for error in errors))
        fake_oracle.check_record.assert_not_called()

    def test_non_oracle_family_uses_stable_name_and_variant_metadata(self):
        fallacy_index = next(
            index for index, family in enumerate(gen._load_families())
            if family.__name__ == "family_logical_fallacy_id"
        )
        first = gen.build_family_candidate(
            fallacy_index, family_index=fallacy_index)
        same_variant = gen.build_family_candidate(
            fallacy_index + 7, family_index=fallacy_index)
        different_variant = gen.build_family_candidate(
            fallacy_index + 1, family_index=fallacy_index)

        self.assertNotIn("_check", first)
        self.assertEqual(
            first["generation"]["family_name"],
            "family_logical_fallacy_id",
        )
        self.assertTrue(first["generation"]["structure_variant"])
        self.assertEqual(gen.sample_skeleton(first),
                         gen.sample_skeleton(same_variant))
        self.assertNotEqual(gen.sample_skeleton(first),
                            gen.sample_skeleton(different_variant))

    def test_family_sample_contract_fields_are_bounded(self):
        oracle = gen._load_logic_oracle()
        for bad_index in (True, -1, 2_147_483_648):
            with self.assertRaisesRegex(ValueError, "global_index"):
                oracle.make_family_sample_contract(
                    "family_modus_ponens", bad_index, 0,
                )
        for bad_complexity in (True, -1, 65):
            with self.assertRaisesRegex(ValueError, "complexity"):
                oracle.make_family_sample_contract(
                    "family_modus_ponens", 0, bad_complexity,
                )
        with self.assertRaisesRegex(ValueError, "family_name"):
            oracle.make_family_sample_contract("../untrusted", 0, 0)

    def test_family_source_write_file(self):
        """write_candidates_file(source='families') writes oracle-checked triplets."""
        with tempfile.TemporaryDirectory() as tmp:
            out, stats = gen.write_candidates_file(
                Path(tmp), 1, 5, source="families", family_balance="registry")
            self.assertEqual(stats["written"], 5)
            self.assertEqual(stats["rejected"], 0)
            rows = self.read_rows(out)
            self.assertEqual(len(rows), 5)
            self.assertTrue(all("_check" in r for r in rows))
            self.assertTrue(all(r["source"] == "english_family_candidate_generator" for r in rows))

    def test_family_source_threads_complexity_into_candidates(self):
        """Family source must not silently drop the requested complexity tier."""
        low = gen.build_family_candidate(0, complexity=0)
        high = gen.build_family_candidate(0, complexity=2)

        self.assertEqual(high["generation"]["complexity"], 2)
        self.assertNotEqual(low["thought"], high["thought"])
        self.assertNotEqual(
            low["generation"]["skeleton_id"],
            high["generation"]["skeleton_id"],
        )
        ok, errors = gen.validate_candidate(high)
        self.assertTrue(ok, errors)

    def test_all_registered_families_validate_across_complexity_tiers(self):
        """Default family source must stay valid beyond the first few rows."""
        family_count = len(gen._load_families())
        for complexity in range(4):
            for family_index in range(family_count):
                sample = gen.build_family_candidate(
                    family_index, complexity=complexity)
                ok, errors = gen.validate_candidate(sample)
                self.assertTrue(
                    ok,
                    f"family_index={family_index} complexity={complexity}: "
                    + "; ".join(errors),
                )

    def test_categorical_family_has_broad_term_variety(self):
        """Syllogism terms should not cycle through a tiny fixed phrase list."""
        samples = [gen.build_family_candidate(1 + 15 * i) for i in range(200)]
        instructions = {sample["instruction"] for sample in samples}

        self.assertGreaterEqual(len(instructions), 180)
        self.assertFalse(any(
            phrase in sample["instruction"]
            for sample in samples
            for phrase in (
                "All instruments are bodies",
                "All integers are texts",
                "All flyers are plants",
            )
        ))

    def test_categorical_tier3_renders_the_second_form_it_verdicts(self):
        family = next(
            item for item in gen._load_families()
            if item.__name__ == "family_categorical_syllogism"
        )
        oracle = gen._load_logic_oracle()
        for index in range(112):
            sample = family(index, 3)
            marker = "Step 2 (mood "
            self.assertIn(marker, sample["instruction"])
            suffix = sample["instruction"].split(marker, 1)[1]
            mood, suffix = suffix.split(", figure ", 1)
            figure = int(suffix.split(")", 1)[0])
            self.assertTrue(
                oracle.syllogism_valid(mood, figure),
                (index, mood, figure, sample["instruction"]),
            )
            self.assertEqual(
                "valid at every link" in sample["response"],
                sample["_check"]["claim"],
                (index, sample),
            )

    def test_family_reskins_do_not_inflate_structural_capacity(self):
        """Thousands of lexical variants collapse to a small formal inventory."""
        rows = [gen.build_family_candidate(i) for i in range(3000)]

        self.assertEqual(len({row["fingerprint"] for row in rows}), len(rows))
        counts = Counter(gen.sample_skeleton(row) for row in rows)
        self.assertGreaterEqual(len(counts), 20)
        # With 25 registered families, the round-robin stride is coprime to
        # the four-layer compositional context wheel, so this horizon exposes
        # all four phases instead of one fixed phase.  Capacity must remain a
        # small fraction of lexical rows without imposing the old 24-family
        # aliasing ceiling.
        self.assertLess(len(counts), 256)
        self.assertLess(gen.inverse_simpson(counts), len(counts))
        self.assertTrue(all("Scenario frame:" in row["instruction"]
                            for row in rows))

    def test_inverse_simpson_and_writer_stats_use_active_distribution(self):
        self.assertAlmostEqual(
            gen.inverse_simpson({"a": 3, "b": 1}),
            1.6,
        )
        tracker = gen.make_skeleton_tracker(
            seen={"active", "external-only"},
            counts={"active": 3},
        )
        self.assertEqual(tracker["seen"], {"active", "external-only"})
        self.assertEqual(dict(tracker["counts"]), {"active": 3})
        self.assertEqual(gen.inverse_simpson(tracker["counts"]), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            out, stats = gen.write_candidates_file(
                Path(tmp), 1, 12, source="families")
            rows = self.read_rows(out)
        counts = Counter(gen.sample_skeleton(row) for row in rows)
        self.assertEqual(stats["structural_samples"], 12)
        self.assertEqual(stats["unique_structures"], len(counts))
        self.assertAlmostEqual(
            stats["structural_n_eff"],
            gen.inverse_simpson(counts),
        )
        self.assertEqual(stats["proposal_samples"], 12)
        self.assertAlmostEqual(
            stats["proposal_structural_n_eff"],
            gen.inverse_simpson(counts),
        )

    def test_estimator_uses_defined_attempt_stride_for_default_and_override(self):
        default_estimate = gen.estimate_candidates_file_mib(
            2, 5, None, 0, source="families",
        )
        explicit_estimate = gen.estimate_candidates_file_mib(
            2, 5, None, 0, source="families",
            max_candidate_attempts=17,
        )

        self.assertGreater(default_estimate, 0.0)
        self.assertGreater(explicit_estimate, 0.0)

    def test_zero_row_structural_saturation_is_terminal_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "archive"
            output_dir = root / "active"
            gen.write_candidates_file(archive, 1, 1, source="families")
            command = [
                sys.executable,
                "scripts/generate_english_candidates.py",
                "--out", str(output_dir),
                "--dupe-root", str(archive),
                "--per-file", "3",
                "--max-candidate-attempts", "3",
                "--family-balance", "registry",
                "--complexity-window", "1",
                "--complexity-threshold", "1",
                "--sleep", "0",
            ]
            first = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            path = output_dir / "english_candidates_0001.jsonl"
            self.assertEqual(path.read_text(encoding="utf-8"), "")
            marker = gen.structural_saturation_marker(path)
            payload = json.loads(marker.read_text(encoding="utf-8"))
            self.assertEqual(payload["proposal_samples"], 1)
            self.assertEqual(payload["proposal_structures"], 1)

            proc = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("existing structural saturation result", proc.stdout)
            self.assertFalse(
                (output_dir / "english_candidates_0002.jsonl").exists()
            )

    def test_local_curated_corpus_structural_measurement(self):
        corpus = (REPO_ROOT / "english_meaning_pipeline" / "data" / "verified"
                  / "curated_family_balanced_100k.json")
        if not corpus.exists():
            self.skipTest("local curated corpus is intentionally not tracked")
        payload = json.loads(corpus.read_text(encoding="utf-8"))
        samples = payload["samples"]
        classified = [sample for sample in samples if "_check" in sample]
        counts = Counter(gen.sample_skeleton(sample) for sample in classified)

        self.assertEqual(len(classified), 1000)
        self.assertEqual(len(samples) - len(classified), 311)
        self.assertEqual(len(counts), 21)
        self.assertAlmostEqual(
            gen.inverse_simpson(counts),
            9.169096477233133,
            places=12,
        )

    def test_family_source_writer_balances_topics_by_default(self):
        """Topic scheduling stays broad after structural admission filtering."""
        with tempfile.TemporaryDirectory() as tmp:
            out, stats = gen.write_candidates_file(
                Path(tmp), 1, 70, source="families")
            rows = self.read_rows(out)

        topic_counts = {}
        for row in rows:
            topic_counts[row["topic"]] = topic_counts.get(row["topic"], 0) + 1

        self.assertEqual(stats["written"], 70)
        self.assertGreaterEqual(len(topic_counts), 7)
        self.assertEqual(
            len({gen.sample_skeleton(row) for row in rows}),
            len(rows),
        )
        # Low-capacity topics exhaust before high-capacity compositional
        # topics, so exact accepted-row equality is incompatible with the
        # repository's structural-uniqueness admission rule.  The balanced
        # proposal schedule must still prevent any topic from taking a majority.
        self.assertLess(max(topic_counts.values()), len(rows) / 2)

    def test_cli_runs_from_repo_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/generate_english_candidates.py",
                    "--out",
                    tmp,
                    "--per-file",
                    "3",
                    "--max-files",
                    "1",
                    "--sleep",
                    "0",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("wrote", proc.stdout)
            rows = self.read_rows(Path(tmp) / "english_candidates_0001.jsonl")
            self.assertEqual(len(rows), 3)
            self.assertTrue(all("_check" in row for row in rows))
            self.assertTrue(all(
                row["source"] == "english_family_candidate_generator"
                for row in rows
            ))

    def test_cli_stops_on_target_unique_skeletons(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable,
                "scripts/generate_english_candidates.py",
                "--out",
                tmp,
                "--per-file",
                "5",
                "--target-unique-skeletons",
                "3",
                "--sleep",
                "0",
            ]
            proc = subprocess.run(
                cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                timeout=120)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("target unique skeletons reached", proc.stdout)
            rows = self.read_rows(Path(tmp) / "english_candidates_0001.jsonl")
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({gen.sample_skeleton(row) for row in rows}), 3)
            self.assertIn("structural_n_eff=3.0000", proc.stdout)

            rerun = subprocess.run(
                cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                timeout=120)
            self.assertEqual(rerun.returncode, 0, msg=rerun.stderr)
            self.assertIn("target unique skeletons reached", rerun.stdout)
            self.assertNotIn("removed incomplete", rerun.stdout)
            rows = self.read_rows(Path(tmp) / "english_candidates_0001.jsonl")
            self.assertEqual(len(rows), 3)

    def test_cli_rejects_target_change_for_manifest_bound_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            first_cmd = [
                sys.executable,
                "scripts/generate_english_candidates.py",
                "--out",
                tmp,
                "--per-file",
                "5",
                "--target-unique-skeletons",
                "3",
                "--sleep",
                "0",
            ]
            second_cmd = list(first_cmd)
            second_cmd[second_cmd.index("3")] = "4"

            first = subprocess.run(
                first_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                timeout=120)
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            first_path = Path(tmp) / "english_candidates_0001.jsonl"
            before = first_path.read_text(encoding="utf-8")

            second = subprocess.run(
                second_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                timeout=120)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("target_unique_skeletons", second.stderr)
            after = first_path.read_text(encoding="utf-8")
            second_path = Path(tmp) / "english_candidates_0002.jsonl"

            self.assertEqual(len(before.strip().splitlines()), 3)
            self.assertEqual(after, before)
            self.assertFalse(second_path.exists())

    def test_cli_dupe_root_skips_existing_corpus_skeletons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "archive"
            gen.write_candidates_file(archive, 1, 2, source="families")

            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/generate_english_candidates.py",
                    "--out",
                    str(root / "new"),
                    "--dupe-root",
                    str(archive),
                    "--per-file",
                    "2",
                    "--max-files",
                    "1",
                    "--sleep",
                    "0",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )

            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("duplicate_existing=", proc.stdout)
            rows = self.read_rows(root / "new" / "english_candidates_0001.jsonl")
            archived_rows = self.read_rows(
                archive / "english_candidates_0001.jsonl")
            self.assertTrue(
                {gen.sample_skeleton(row) for row in rows}.isdisjoint(
                    {gen.sample_skeleton(row) for row in archived_rows}
                )
            )

    def test_cli_rejects_nonexistent_dupe_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "typo-does-not-exist"
            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/generate_english_candidates.py",
                    "--out", str(Path(tmp) / "out"),
                    "--dupe-root", str(missing),
                    "--per-file", "1",
                    "--max-files", "1",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )

            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--dupe-root", proc.stderr)
            self.assertIn("does not exist", proc.stderr)

    def test_cli_uses_attempt_stride_after_skipped_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "archive"
            out = root / "new"
            gen.write_candidates_file(archive, 1, 2, source="families")

            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/generate_english_candidates.py",
                    "--out",
                    str(out),
                    "--dupe-root",
                    str(archive),
                    "--per-file",
                    "2",
                    "--max-files",
                    "2",
                    "--max-candidate-attempts",
                    "6",
                    "--sleep",
                    "0",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )

            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            first = self.read_rows(out / "english_candidates_0001.jsonl")
            second = self.read_rows(out / "english_candidates_0002.jsonl")
            first_indices = [row["generation"]["global_index"] for row in first]
            second_indices = [row["generation"]["global_index"] for row in second]
            self.assertTrue(all(index < 6 for index in first_indices))
            self.assertTrue(all(index >= 6 for index in second_indices))
            self.assertTrue(set(first_indices).isdisjoint(second_indices))

    def test_per_file_marker_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            gen.write_candidates_file(d, 1, 2)
            gen.enforce_per_file_consistency(d, 2)
            with self.assertRaises(SystemExit):
                gen.enforce_per_file_consistency(d, 3)

    def test_missing_output_dir_gets_per_file_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "new-output"
            gen.enforce_per_file_consistency(d, 4)
            self.assertEqual((d / ".per_file").read_text().strip(), "4")
            self.assertEqual((d / ".format").read_text().strip(),
                             "english-candidates-v2")

    def test_resume_rejects_legacy_candidate_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            gen.write_candidates_file(d, 1, 2)
            (d / ".format").write_text("english-candidates-v1", encoding="utf-8")
            with self.assertRaises(SystemExit):
                gen.enforce_per_file_consistency(d, 2)

    def test_markerless_nonempty_dir_is_not_blessed_blindly(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            path = d / "english_candidates_0001.jsonl"
            path.write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                gen.enforce_per_file_consistency(d, 3)
            self.assertFalse((d / ".per_file").exists())

    def test_resume_cleanup_removes_partial_last_file_and_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            complete, _ = gen.write_candidates_file(d, 1, 2)
            partial = d / "english_candidates_0002.jsonl"
            partial.write_text('{"partial": true}\n', encoding="utf-8")
            stray = d / "english_candidates_0003.jsonl.tmp"
            stray.write_text("incomplete", encoding="utf-8")

            gen.clean_incomplete_files(d, 2)
            self.assertTrue(complete.exists())
            self.assertFalse(partial.exists())
            self.assertFalse(stray.exists())


if __name__ == "__main__":
    unittest.main()

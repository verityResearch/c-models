import unittest
import threading
from src.audit.auditor import ModelAuditor
from src.verification.engine import VerificationEngine


class MockModel:
    def __init__(self, response: str):
        self.response = response

    def generate(self, prompt: str):
        return self.response


TB = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }"


class TestAuditor(unittest.TestCase):
    def setUp(self):
        self.verifier = VerificationEngine(container_mode=False)  # trusted hand-written fixtures

    def test_good_and_bad_against_a_real_testbench(self):
        good = ModelAuditor(MockModel("int add(int a,int b){ return a+b; }"), self.verifier)
        self.assertTrue(good.evaluate_sample({"instruction": "implement add", "testbench": TB})["success"])
        bad = ModelAuditor(MockModel("int add(int a,int b){ return a-b; }"), self.verifier)
        self.assertFalse(bad.evaluate_sample({"instruction": "implement add", "testbench": TB})["success"])

    def test_run_audit_parallelizes_verification_but_preserves_order(self):
        class EchoModel:
            def generate(self, prompt):
                return prompt

        class ConcurrentVerifier:
            def __init__(self):
                self.lock = threading.Lock()
                self.barrier = threading.Barrier(2, timeout=2)
                self.active = 0
                self.max_active = 0

            def verify_c_code(self, code, testbench):
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                try:
                    self.barrier.wait()
                    return {"success": True, "code": code, "errors": [],
                            "layers": {"static_analysis": True, "compilation": True,
                                       "execution": True}}
                finally:
                    with self.lock:
                        self.active -= 1

        verifier = ConcurrentVerifier()
        auditor = ModelAuditor(EchoModel(), verifier, verification_workers=2)
        progress = []
        samples = [
            {"instruction": f"int f_{index}(void){{return {index};}}", "testbench": TB}
            for index in range(4)
        ]

        result = auditor.run_audit(
            samples,
            progress_callback=lambda completed, total: progress.append((completed, total)),
        )

        self.assertEqual(verifier.max_active, 2)
        self.assertEqual(result["success_count"], 4)
        self.assertEqual(
            [row["model_response"] for row in result["details"]],
            [sample["instruction"] for sample in samples],
        )
        self.assertEqual(progress, [(1, 4), (2, 4), (3, 4), (4, 4)])

    def test_strips_thought_then_extracts_code_fence(self):
        # the model emits reasoning in <thought>...</thought> then a ```c fence; both must be handled,
        # else the reasoning prose is fed to gcc and the answer reads as a compile failure.
        resp = "<thought>I will add the two integers per the spec.</thought>\n```c\nint add(int a,int b){return a+b;}\n```"
        a = ModelAuditor(MockModel(resp), self.verifier)
        self.assertTrue(a.evaluate_sample({"instruction": "add", "testbench": TB})["success"])

    def test_strips_canonical_think_then_extracts_code_fence(self):
        resp = (
            "<think>I will add the two integers per the spec.</think>\n"
            "```c\nint add(int a,int b){return a+b;}\n```"
        )
        a = ModelAuditor(MockModel(resp), self.verifier)
        self.assertTrue(
            a.evaluate_sample({"instruction": "add", "testbench": TB})["success"])

    def test_governed_mode_refuses_later_code_fence_without_compiling(self):
        class RejectUnexpectedVerifier:
            def verify_c_code(self, code, testbench):
                raise AssertionError(f"later code reached verifier: {code!r}")

        response = (
            "<think>reason</think>\n"
            "I first considered another answer.\n"
            "```c\nint add(int a, int b) { return a + b; }\n```"
        )
        auditor = ModelAuditor(
            MockModel(response),
            RejectUnexpectedVerifier(),
            extract_later_code=False,
        )

        result = auditor.evaluate_sample({"instruction": "add", "testbench": TB})

        self.assertFalse(result["success"])
        self.assertEqual(result["verification"]["failure_kind"], "interface_mismatch")
        self.assertEqual(
            result["answer_extraction"]["status"],
            "later_or_ambiguous_code_fence",
        )
        self.assertTrue(result["answer_extraction"]["later_code_extraction"])

    def test_governed_mode_accepts_one_complete_leading_code_fence(self):
        response = (
            "<think>reason</think>\n"
            "```c\nint add(int a, int b) { return a + b; }\n```"
        )
        auditor = ModelAuditor(
            MockModel(response), self.verifier, extract_later_code=False)

        result = auditor.evaluate_sample({"instruction": "add", "testbench": TB})

        self.assertTrue(result["success"])
        self.assertEqual(
            result["answer_extraction"]["status"], "single_leading_c_fence")
        self.assertFalse(result["answer_extraction"]["later_code_extraction"])

    def test_declared_interface_is_checked_before_verifier(self):
        class RejectUnexpectedVerifier:
            def verify_c_code(self, code, testbench):
                raise AssertionError(f"wrong interface reached verifier: {code!r}")

        sample = {
            "instruction": "Implement long add(int a, int b).",
            "testbench": TB,
            "function": "add",
            "prototype": "long add(int a, int b);",
        }
        wrong_symbol = ModelAuditor(
            MockModel("int subtract(int a, int b) { return a - b; }"),
            RejectUnexpectedVerifier(),
            enforce_declared_interface=True,
        ).evaluate_sample(sample)
        wrong_prototype = ModelAuditor(
            MockModel("int add(int a, int b) { return a + b; }"),
            RejectUnexpectedVerifier(),
            enforce_declared_interface=True,
        ).evaluate_sample(sample)

        self.assertEqual(
            wrong_symbol["declared_interface"]["status"],
            "declared_symbol_mismatch",
        )
        self.assertFalse(
            wrong_symbol["declared_interface"]["declared_symbol_adheres"])
        self.assertEqual(
            wrong_prototype["declared_interface"]["status"],
            "prototype_mismatch",
        )
        self.assertTrue(
            wrong_prototype["declared_interface"]["declared_symbol_adheres"])
        self.assertFalse(
            wrong_prototype["declared_interface"]["prototype_adheres"])

    def test_declared_interface_records_exact_success(self):
        sample = {
            "instruction": "Implement int add(int a, int b).",
            "testbench": TB,
            "function": "add",
            "prototype": "int add(int a, int b);",
        }
        auditor = ModelAuditor(
            MockModel("int add ( int a , int b ) { return a + b; }"),
            self.verifier,
            enforce_declared_interface=True,
        )

        result = auditor.evaluate_sample(sample)

        self.assertTrue(result["success"])
        self.assertEqual(result["declared_interface"]["status"], "valid")
        self.assertTrue(result["declared_interface"]["declared_symbol_adheres"])
        self.assertTrue(result["declared_interface"]["prototype_adheres"])

    def test_governed_options_require_strict_booleans(self):
        for name, kwargs in (
            ("extract_later_code", {"extract_later_code": 1}),
            ("enforce_declared_interface", {"enforce_declared_interface": "yes"}),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(TypeError, f"{name} must be a boolean"):
                    ModelAuditor(MockModel(""), self.verifier, **kwargs)

    def test_unclosed_reasoning_is_not_compiled_as_code(self):
        class CapturingVerifier:
            def __init__(self):
                self.code = None

            def verify_c_code(self, code, testbench):
                self.code = code
                return {"success": False, "errors": ["empty answer"]}

        verifier = CapturingVerifier()
        auditor = ModelAuditor(
            MockModel("<think>int add(int a,int b){return a+b;}"), verifier)
        result = auditor.evaluate_sample(
            {"instruction": "add", "testbench": TB})

        self.assertFalse(result["success"])
        self.assertIsNone(verifier.code)
        self.assertEqual(
            result["verification"]["failure_kind"],
            "malformed_reasoning_envelope",
        )
        self.assertEqual(result["reasoning_envelope"]["status"], "unclosed")

    def test_plain_code_preserves_close_shaped_string_literal(self):
        class CapturingVerifier:
            def __init__(self):
                self.code = None

            def verify_c_code(self, code, testbench):
                self.code = code
                return {"success": True, "errors": [],
                        "layers": {"static_analysis": True, "compilation": True,
                                   "execution": True}}

        response = 'const char *tag = "</think>"; int f(void){return tag[0];}'
        verifier = CapturingVerifier()
        auditor = ModelAuditor(MockModel(response), verifier)
        auditor.evaluate_sample({"instruction": "f", "testbench": TB})
        self.assertEqual(verifier.code, response)

    def test_rejects_stray_thought_closer_before_code(self):
        class RejectUnexpectedVerifier:
            def verify_c_code(self, code, testbench):
                raise AssertionError(
                    f"malformed envelope reached verifier: {code!r}")

        resp = (
            "<thought>I will add the two integers per the spec.</thought>\n"
            "</thought>\n"
            "int add(int a,int b){return a+b;}"
        )
        a = ModelAuditor(MockModel(resp), RejectUnexpectedVerifier())
        result = a.evaluate_sample({"instruction": "add", "testbench": TB})

        self.assertFalse(result["success"])
        self.assertEqual(
            result["verification"]["failure_kind"],
            "malformed_reasoning_envelope",
        )
        self.assertEqual(
            result["reasoning_envelope"]["status"],
            "extra_leading_reserved_tag",
        )

    def test_rejects_nested_reasoning_even_when_counts_balance(self):
        class RejectUnexpectedVerifier:
            def verify_c_code(self, code, testbench):
                raise AssertionError(
                    f"malformed envelope reached verifier: {code!r}")

        resp = (
            "<thought><thought>nested</thought></thought>\n"
            "int add(int a,int b){return a+b;}"
        )
        result = ModelAuditor(
            MockModel(resp), RejectUnexpectedVerifier()
        ).evaluate_sample({"instruction": "add", "testbench": TB})

        self.assertFalse(result["success"])
        self.assertEqual(
            result["reasoning_envelope"]["status"],
            "nested_or_mixed_reserved_tag",
        )
        self.assertEqual(result["reasoning_envelope"]["raw_open_count"], 2)
        self.assertEqual(result["reasoning_envelope"]["raw_close_count"], 2)

    def test_run_audit_summarizes_reasoning_envelope_statuses(self):
        class PromptModel:
            def generate(self, prompt):
                return prompt

        class PassingVerifier:
            def verify_c_code(self, code, testbench):
                return {"success": bool(code), "errors": [],
                        "layers": {"static_analysis": True, "compilation": True,
                                   "execution": bool(code)}}

        rows = [
            {
                "instruction": "int add(int a,int b){return a+b;}",
                "testbench": TB,
            },
            {
                "instruction": (
                    "<thought>reason</thought>"
                    "int add(int a,int b){return a+b;}"
                ),
                "testbench": TB,
            },
            {
                "instruction": (
                    "<thought><thought>nested</thought></thought>"
                    "int add(int a,int b){return a+b;}"
                ),
                "testbench": TB,
            },
        ]

        report = ModelAuditor(
            PromptModel(), PassingVerifier(), verification_workers=1
        ).run_audit(rows)

        self.assertEqual(report["reasoning_envelope_summary"], {
            "present": 2,
            "malformed": 1,
            "status_counts": {
                "absent": 1,
                "nested_or_mixed_reserved_tag": 1,
                "valid": 1,
            },
        })

    def test_no_testbench_is_unauditable_not_a_vacuous_pass(self):
        # 2nd-audit: a testbench-less sample cannot verify behavior; counting a bare compile as success
        # inflates accuracy. It is flagged unauditable and excluded from the accuracy denominator.
        a = ModelAuditor(MockModel("int main(void){ return 0; }"), self.verifier)
        res = a.evaluate_sample({"instruction": "x", "testbench": ""})
        self.assertFalse(res["success"])
        self.assertFalse(res["auditable"])
        out = a.run_audit([{"instruction": "x", "testbench": ""}])
        self.assertEqual(out["skipped_no_testbench"], 1)
        self.assertEqual(out["auditable"], 0)

    def test_missing_instruction_key_marks_unauditable_with_diagnostic(self):
        """Per sp T06:10Z 36th-pass 10th-baseline-candidate Pass D LOW D6:
        pre-fix `data["instruction"]` would raise KeyError on a sample with
        no 'instruction' key, crashing the audit run. Post-fix: defensive
        check marks unauditable with named-key diagnostic in errors; audit
        run continues."""
        a = ModelAuditor(MockModel("int x(void){return 0;}"), self.verifier)
        # Sample with quadruplet missing 'instruction' key
        sample = {"quadruplet": {"testbench": TB}}
        res = a.evaluate_sample(sample)
        self.assertFalse(res["success"])
        self.assertFalse(res["auditable"])
        # Named-key diagnostic for operator visibility
        self.assertTrue(any("instruction" in str(e) and "missing" in str(e).lower()
                            for e in res["verification"]["errors"]),
                        f"D6 fix: error must name missing 'instruction' key; got {res['verification']['errors']}")
        # Audit run continues over multi-sample input even with malformed entries
        out = a.run_audit([sample, {"instruction": "add", "testbench": TB}])
        self.assertEqual(out["total"], 2)
        # malformed sample is unauditable; sound sample is auditable
        self.assertEqual(out["auditable"], 1)

    def test_details_record_whether_model_generation_happened(self):
        a = ModelAuditor(MockModel("int add(int a,int b){ return a+b; }"), self.verifier)

        skipped = a.evaluate_sample({"quadruplet": {"testbench": TB}})
        no_testbench = a.evaluate_sample({"instruction": "add", "testbench": ""})
        auditable = a.evaluate_sample({"instruction": "add", "testbench": TB})

        self.assertFalse(skipped["generated"])
        self.assertTrue(no_testbench["generated"])
        self.assertTrue(auditable["generated"])

    def test_model_response_none_does_not_crash_audit_run(self):
        """Per sp T06:10Z 36th-pass 10th-baseline-candidate Pass D LOW D8:
        pre-fix `regex.sub("", None)` would crash on a backend that returns
        None as a sentinel-no-response. Post-fix: coerce None → empty string
        so the verification path proceeds with explicit empty-response
        semantics (fails verification rather than crashes the audit run)."""
        class NoneReturningModel:
            def generate(self, prompt):
                return None  # backend sentinel-no-response

        a = ModelAuditor(NoneReturningModel(), self.verifier)
        # Must not crash; should return a result
        res = a.evaluate_sample({"instruction": "add", "testbench": TB})
        self.assertIsInstance(res, dict)
        # model_response coerced to empty string (not None)
        self.assertEqual(res["model_response"], "")
        # Audit run proceeds + verification correctly reports failure (empty code)
        out = a.run_audit([{"instruction": "add", "testbench": TB}])
        self.assertEqual(out["total"], 1)
        self.assertEqual(out["auditable"], 1)
        self.assertEqual(out["success_count"], 0)

    def test_non_str_instruction_marks_unauditable_pass_e_e3(self):
        """Per sp T07:40Z 45th-pass Pass E E3 HIGH (Tier-1 type-completeness):
        quadruplet schema documents 'instruction' as str, but no isinstance
        check enforced it. Non-str (dict/int/None) reaches model.generate
        which may silently accept, then regex.sub crashes downstream.
        Post-fix: enforce str at boundary; mark unauditable with Pass E
        type-completeness diagnostic."""
        a = ModelAuditor(MockModel("int x(void){return 0;}"), self.verifier)
        for bad_instruction in [42, {"nested": "dict"}, ["list"], 3.14]:
            res = a.evaluate_sample({"instruction": bad_instruction, "testbench": TB})
            self.assertFalse(res["success"])
            self.assertFalse(res["auditable"])
            errors = res["verification"]["errors"]
            self.assertTrue(any("instruction" in str(e) and "str" in str(e).lower()
                                for e in errors),
                            f"E3 fix: error must name 'instruction' + str requirement; got {errors}")
            # Pass E attribution at error message level for operator diagnostic
            self.assertTrue(any("Pass E" in str(e) or "type-completeness" in str(e)
                                for e in errors),
                            f"E3: error must reference Pass E discipline; got {errors}")

    def test_non_str_model_response_coerced_pass_e_e4(self):
        """Per sp T07:40Z 45th-pass Pass E E4 CRITICAL (Tier-1 type-completeness):
        D8 coerced None, but model.generate() can also return non-str types
        (dict/int/list) on misbehaving backends. Pre-fix: regex.sub crashes
        TypeError on non-str → audit run dies. Post-fix: coerce to str at
        boundary so flow continues + verification proceeds with str repr."""
        class NonStrReturningModel:
            def __init__(self, response):
                self.response = response
            def generate(self, prompt):
                return self.response  # may return dict / int / list

        # dict response (e.g., misbehaving backend wraps in metadata dict)
        a = ModelAuditor(NonStrReturningModel({"code": "x"}), self.verifier)
        res = a.evaluate_sample({"instruction": "add", "testbench": TB})
        self.assertIsInstance(res, dict)  # must NOT crash
        self.assertIsInstance(res["model_response"], str)  # coerced
        # int response
        a = ModelAuditor(NonStrReturningModel(42), self.verifier)
        res = a.evaluate_sample({"instruction": "add", "testbench": TB})
        self.assertIsInstance(res, dict)  # must NOT crash
        self.assertEqual(res["model_response"], "42")  # str coercion
        # list response
        a = ModelAuditor(NonStrReturningModel(["a", "b"]), self.verifier)
        res = a.evaluate_sample({"instruction": "add", "testbench": TB})
        self.assertIsInstance(res, dict)  # must NOT crash
        # Audit run proceeds over batch including misbehaving backend
        a = ModelAuditor(NonStrReturningModel(42), self.verifier)
        out = a.run_audit([{"instruction": "add", "testbench": TB}])
        self.assertEqual(out["total"], 1)

    def test_non_str_testbench_marks_unauditable_pass_e_e5(self):
        """Per sp T07:40Z 45th-pass Pass E E5 HIGH (Tier-1 type-completeness):
        quadruplet schema documents 'testbench' as str-or-absent, but no
        isinstance check enforced it. Non-str-non-None (dict/int) would reach
        verify_c_code expecting str. Post-fix: enforce str-or-None at boundary;
        None falls through to existing falsy-check; non-str-non-None is contract
        violation → unauditable with Pass E diagnostic."""
        a = ModelAuditor(MockModel("int x(void){return 0;}"), self.verifier)
        for bad_testbench in [42, {"nested": "dict"}, ["list"], 3.14]:
            res = a.evaluate_sample({"instruction": "add", "testbench": bad_testbench})
            self.assertFalse(res["success"])
            self.assertFalse(res["auditable"])
            errors = res["verification"]["errors"]
            self.assertTrue(any("testbench" in str(e) and "str" in str(e).lower()
                                for e in errors),
                            f"E5 fix: error must name 'testbench' + str requirement; got {errors}")
            self.assertTrue(any("Pass E" in str(e) or "type-completeness" in str(e)
                                for e in errors),
                            f"E5: error must reference Pass E discipline; got {errors}")
        # None still falls through to "no testbench to verify" path (existing behavior)
        res = a.evaluate_sample({"instruction": "x", "testbench": None})
        self.assertFalse(res["auditable"])
        self.assertTrue(any("no testbench to verify" in str(e)
                            for e in res["verification"]["errors"]))


if __name__ == "__main__":
    unittest.main()

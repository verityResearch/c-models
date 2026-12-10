import math
import unittest
from src.verification.engine import VerificationEngine
from src.verification import reward as reward_module

# ``star_loop`` replaces ``src.*`` during full-suite collection.  This retained
# module is the globals owner for the VerificationReward class collected here.
VerificationReward = reward_module.VerificationReward


class TestVerificationReward(unittest.TestCase):
    """Validates the GRPO training signal end-to-end against the real GCC oracle."""

    def setUp(self):
        # Host gcc, direct -- deterministic and fast for the reward mapping.
        self.reward = VerificationReward(VerificationEngine(container_mode=False))

    @staticmethod
    def _sandboxed_reward():
        return VerificationReward(VerificationEngine(
            container_mode=True,
            require_distinct_outputs=True,
        ))

    def test_strict_pass_scores_three(self):
        code = "int add(int a, int b){ return a + b; }"
        tb = ("#include <assert.h>\n"
              "int main(void){ extern int add(int,int); assert(add(2,3)==5); return 0; }")
        self.assertEqual(self.reward.calculate_reward(code, tb), 3.0)

    def test_compile_failure_scores_minus_one(self):
        code = "int main(void){ return 0 }"          # missing semicolon -> compile fail
        self.assertEqual(self.reward.calculate_reward(code, ""), -1.0)

    def test_soft_pass_scores_one(self):
        # Analyzer (Layer 1) flags a leak on the x<0 path; the testbench only exercises
        # x>=0, so Layer 2 compiles and the binary runs leak-free. That is the soft-pass:
        # static_analysis False, compilation+execution True -> reward +1.0.
        code = ("#include <stdlib.h>\n"
                "int leak_on_neg(int x){\n"
                "    int *p = malloc(sizeof *p);\n"
                "    if (p == NULL) return -1;\n"
                "    *p = x;\n"
                "    if (x < 0) { return *p; }   /* leak: p not freed on this path */\n"
                "    int v = *p; free(p); return v;\n"
                "}\n")
        tb = "int main(void){ extern int leak_on_neg(int); return leak_on_neg(5) == 5 ? 0 : 1; }"
        res = self.reward.verifier.verify_c_code(code, tb)
        # gcc -fanalyzer flags the leak so Layer 1 fails, but Layer 2 compiles and the
        # binary runs leak-free on the x>=0 path -> the soft pass. (There is no clang
        # fallback any more: the verdict toolchain is always real gcc, so this verdict is
        # identical on macOS and Linux; without a real gcc the oracle fails closed.)
        self.assertEqual(res["layers"]["static_analysis"], False)
        self.assertEqual(res["layers"]["compilation"], True)
        self.assertEqual(res["layers"]["execution"], True)
        self.assertEqual(self.reward.calculate_reward(code, tb), 1.0)

    def test_correctness_shaped_caps_analyzer_failed_execution_below_top(self):
        # Same soft-pass shape as above: behavior passes the injected test, but the analyzer
        # flags a leak on another path. Correctness reward must not hand out T3.
        code = ("#include <stdlib.h>\n"
                "int leak_on_neg(int x){\n"
                "    int *p = malloc(sizeof *p);\n"
                "    if (p == NULL) return -1;\n"
                "    *p = x;\n"
                "    if (x < 0) { return *p; }\n"
                "    int v = *p; free(p); return v;\n"
                "}\n")
        tb = ("#include <assert.h>\nint leak_on_neg(int);\n"
              "int main(void){ assert(leak_on_neg(5)==5); assert(leak_on_neg(7)==7); return 0; }")
        res = self.reward.verifier.verify_c_code(code, tb)
        self.assertFalse(res["success"])
        self.assertFalse(res["layers"]["static_analysis"])
        self.assertTrue(res["layers"]["execution"])
        self.assertEqual(self.reward.correctness_shaped_reward(code, tb), 2.0)

    def test_clean_library_unit_scores_positive(self):
        # A valid library function with no testbench cannot LINK (no main), so the strict
        # reward is -1.0; but as a translation unit it is valid strict C, so the shaped
        # reward credits it +2.0. This is what makes a positive GRPO signal reachable.
        fn = "int add(int a, int b){ return a + b; }"
        self.assertEqual(self.reward.calculate_reward(fn, ""), -1.0)           # canonical: needs main
        self.assertEqual(self.reward.calculate_shaped_reward(fn, ""), 2.0)     # exploration: clean unit
        # and verify_c_code(link=False) backs that
        res = VerificationEngine(container_mode=False).verify_c_code(fn, None, link=False)
        self.assertTrue(res["success"] and res["layers"]["compilation"])

    def test_complete_program_scores_strict_pass(self):
        self.assertEqual(self.reward.calculate_shaped_reward("int main(void){ return 0; }", ""), 3.0)

    def test_shaped_reward_grades_below_compile_threshold(self):
        # Strict reward is flat -1.0 for any non-compiling code; the shaped reward must
        # rank near-valid above garbage so GRPO gets a gradient.
        near = self.reward.calculate_shaped_reward("int f(void){ return 0 }", "")   # 1 error
        garbage_code = "int f1(void) { @@@ }\nint f2(void) { $$$ }\nint f3(void) { %%% }"
        garbage = self.reward.calculate_shaped_reward(garbage_code, "")
        self.assertTrue(-1.0 <= garbage < near < 0.0, (garbage, near))
        # strict tiers preserved
        self.assertEqual(self.reward.calculate_shaped_reward(
            "int add(int a,int b){return a+b;}",
            "#include <assert.h>\nint main(void){extern int add(int,int);assert(add(2,3)==5);return 0;}"), 3.0)
        # batch_shaped preserves order
        rs = self.reward.batch_shaped_rewards([{"code": "int f(void){ return 0 }", "testbench": ""},
                                               {"code": garbage_code, "testbench": ""}])
        self.assertTrue(rs[0] > rs[1])

    def test_batch_rewards_preserves_order(self):
        good = {"code": "int add(int a,int b){return a+b;}",
                "testbench": "#include <assert.h>\nint main(void){extern int add(int,int);assert(add(1,1)==2);return 0;}"}
        bad = {"code": "int main(void){ return 0 }", "testbench": ""}
        rewards = self.reward.batch_rewards([good, bad])
        self.assertEqual(rewards, [3.0, -1.0])

    def test_h1_correctness_tiers_close_the_three_failures(self):
        # H-1: with an independent, signature-calling teacher test injected, the reward measures
        # CORRECTNESS, not compile-cleanliness. The three reward-hacks collapse to their honest tiers.
        test = ("#include <assert.h>\nint main(void){ assert(f(2,3)==5); assert(f(1,1)==2); return 0; }")
        # trivial-main can't link against a signature-calling test (dup main / undefined f) -> T1
        self.assertEqual(self.reward.correctness_shaped_reward("int main(void){return 0;}", test), 1.0)
        # wrong constant runs but fails the multi-point test -> T2
        self.assertEqual(self.reward.correctness_shaped_reward("int f(int a,int b){(void)a;(void)b;return 5;}", test), 2.0)
        # correct passes the discriminating test -> T3
        self.assertEqual(self.reward.correctness_shaped_reward("int f(int a,int b){return a+b;}", test), 3.0)
        # discrimination is a PREREQUISITE: a non-discriminating test never hands out T3 (caps at T2)
        self.assertEqual(
            self.reward.correctness_shaped_reward("int f(int a,int b){return a+b;}", test, test_discriminating=False), 2.0)
        # tier ordering: reward-hacks are strictly below a genuine pass
        self.assertLess(1.0, 2.0)
        self.assertLess(2.0, 3.0)

    def test_f6_forced_overflow_caps_passing_sample_below_t2(self):
        # Pass-1 #05 (reward-gate parity): a sample that PASSES verify_c_code but has a forced-boundary
        # signed-overflow (F6 'wrong_code', the spec-overclaim defect the DATA gate rejects) must NOT earn
        # T3 -- the reward path now mirrors admit_c_quad's F6 filter. Cap at T1.
        from unittest.mock import patch
        ok = {"success": True, "errors": [],
              "layers": {"static_analysis": True, "compilation": True, "execution": True}}
        tb = "int main(void){ assert(square(3)==9); return 0; }"
        with patch.object(self.reward.verifier, "verify_c_code", return_value=ok), \
                patch.object(reward_module, "_forced_edge_overflow_check",
                      return_value=("wrong_code", [{"ub_kind": "signed integer overflow"}])):
            self.assertEqual(self.reward.correctness_shaped_reward("int square(int n){return n*n;}", tb), 1.0)
        # a genuinely clean pass (F6 clear) still earns the full T3
        with patch.object(self.reward.verifier, "verify_c_code", return_value=ok), \
                patch.object(reward_module, "_forced_edge_overflow_check", return_value=(None, [])):
            self.assertEqual(self.reward.correctness_shaped_reward("int add(int a,int b){return a+b;}", tb), 3.0)

    def test_f6_infrastructure_error_caps_at_t2(self):
        # Audit MEDIUM (fable5 full-audit 2026-07-02): a broken/crashed F6 ('infrastructure_error')
        # fell through to T3, silently removing the overflow cap exactly when the screen is unhealthy
        # while the DATA gate rejects the same verdict. The reward mirror caps at T2 (unscreened pass).
        from unittest.mock import patch
        ok = {"success": True, "errors": [],
              "layers": {"static_analysis": True, "compilation": True, "execution": True}}
        tb = "int main(void){ assert(add(1,2)==3); return 0; }"
        with patch.object(self.reward.verifier, "verify_c_code", return_value=ok), \
                patch.object(reward_module, "_forced_edge_overflow_check",
                      return_value=("infrastructure_error", [{"ub_kind": "f6 import broken"}])):
            self.assertEqual(self.reward.correctness_shaped_reward("int add(int a,int b){return a+b;}", tb), 2.0)
        with patch.object(self.reward.verifier, "verify_c_code", return_value=ok), \
                patch.object(reward_module, "_forced_edge_overflow_check",
                      return_value=("unsupported", [{"ub_kind": "analysis gap"}])):
            self.assertEqual(self.reward.correctness_shaped_reward("int add(int a,int b){return a+b;}", tb), 2.0)

    def test_f6_inherits_container_mode_from_verifier(self):
        # sp #05 review: F6 compiles+RUNS untrusted RL output, so it must inherit the verifier's
        # container_mode (the GRPO config forces container_mode=True). Confirm _forced_edge_overflow_check
        # is invoked with the reward's own (sandboxed) verifier, so the sandbox discipline propagates to
        # the highest-stakes untrusted-exec path rather than silently running on host gcc.
        from unittest.mock import patch
        sandboxed = VerificationReward(VerificationEngine(container_mode=True))
        ok = {"success": True, "errors": [],
              "layers": {"static_analysis": True, "compilation": True, "execution": True}}
        with patch.object(sandboxed.verifier, "verify_c_code", return_value=ok), \
                patch.object(reward_module, "_forced_edge_overflow_check", return_value=(None, [])) as m:
            sandboxed.correctness_shaped_reward("int add(int a,int b){return a+b;}", "int main(void){return 0;}")
        self.assertTrue(m.called, "F6 must run on the success branch")
        self.assertIs(m.call_args.kwargs["verifier"], sandboxed.verifier)
        self.assertTrue(sandboxed.verifier.container_mode, "RL verifier is sandboxed; F6 inherits it")

    def test_timeout_does_not_earn_honest_wrong_output_tier(self):
        # Pass-1 #06: a non-terminating run (e.g. while(1){}) is failure_kind=infrastructure_timeout
        # with compilation=True/execution unset -- it produces no output and must NOT earn the T2
        # "honest run, wrong output" tier (a policy could reward-hack T2 with infinite loops). Cap at T1.
        from unittest.mock import patch
        test = "int main(void){ assert(f(1)==1); return 0; }"
        timeout_res = {"success": False, "failure_kind": "infrastructure_timeout",
                       "layers": {"compilation": True, "execution": False}, "errors": []}
        with patch.object(self.reward.verifier, "verify_c_code", return_value=timeout_res):
            self.assertEqual(
                self.reward.correctness_shaped_reward("int f(int n){ while(1){} return n; }", test), 1.0)
        # a genuine compiled+ran-to-completion-but-wrong-output still earns T2 (no regression)
        wrong_res = {"success": False, "failure_kind": "testbench_rejection",
                     "layers": {"compilation": True, "execution": False}, "errors": []}
        with patch.object(self.reward.verifier, "verify_c_code", return_value=wrong_res):
            self.assertEqual(
                self.reward.correctness_shaped_reward("int f(int n){ return 5; }", test), 2.0)
        # codex Finding 2: an early-exit / hijacked-main (rc==0, no completion nonce -> testbench_incomplete)
        # is a bypass, NOT honest-wrong-output -- it must also cap at T1, not bank T2.
        incomplete = {"success": False, "failure_kind": "testbench_incomplete",
                      "layers": {"compilation": True, "execution": False}, "errors": []}
        with patch.object(self.reward.verifier, "verify_c_code", return_value=incomplete):
            self.assertEqual(
                self.reward.correctness_shaped_reward("int main(void){ exit(0); }", test), 1.0)

    def test_execution_infrastructure_errors_do_not_bank_wrong_output_tier(self):
        from unittest.mock import patch
        test = "int main(void){ assert(f(1)==1); return 0; }"
        for kind in ("infrastructure_error", "forced_edge_infrastructure_error"):
            res = {
                "success": False,
                "failure_kind": kind,
                "layers": {"compilation": True, "execution": False},
                "errors": ["oracle crashed after compile"],
            }
            with patch.object(self.reward.verifier, "verify_c_code", return_value=res):
                self.assertEqual(
                    self.reward.correctness_shaped_reward(
                        "int f(int n){ return n; }", test),
                    1.0,
                    kind,
                )

    def test_precompile_timeout_does_not_bank_the_compile_tier(self):
        # self-verify regression catch on the #06 cap: infrastructure_timeout is OVERLOADED -- engine.py
        # also sets it at PRE-compile stages (quick-compile / -fanalyzer / isolated build) where
        # compilation=False and the code NEVER built. Such a verdict must fall to the negative T0 density
        # tier, NOT bank the T1 cap (capping it would invert uncompilable->1.0 and hand a policy a
        # reward-hack: emit gcc-hanging code to escape the negative tier). The cap is now guarded on
        # compilation=True, so the three intended "ran but tainted" modes (above) still cap, but this does not.
        from unittest.mock import patch
        test = "int main(void){ assert(f(1)==1); return 0; }"
        precompile_timeout = {"success": False, "failure_kind": "infrastructure_timeout",
                              "layers": {"compilation": False, "execution": False}, "errors": []}
        no_lib = {"success": False, "layers": {"compilation": False}, "errors": ["error: hung"]}
        # first call = verify_c_code(code, testbench); second = the link=False library-unit fallback
        with patch.object(self.reward.verifier, "verify_c_code",
                          side_effect=[precompile_timeout, no_lib]):
            r = self.reward.correctness_shaped_reward("int f(int n){ /* gcc-hanging */ return n; }", test)
        self.assertLess(r, 1.0)          # NOT the T1 cap
        self.assertLessEqual(r, 0.0)     # the negative T0 density tier

    def test_h1_corroborated_decorrelated_tests_catch_systematic_bias(self):
        # The RL reward grades against MIN over DECORRELATED teacher tests, so a candidate that
        # matches one systematically-biased test still fails a decorrelated one and is capped (a
        # single resampled test would rubber-stamp the shared bias the RL policy hunts).
        biased = ("#include <assert.h>\nint main(void){ assert(add(2,3)==6); assert(add(1,1)==3); return 0; }")
        correct = ("#include <assert.h>\nint main(void){ assert(add(2,3)==5); assert(add(1,1)==2); return 0; }")
        bias_match = "int add(int a,int b){ return a+b+1; }"   # matches the biased test exactly
        # single biased test alone would reward the bias-matching wrong impl at T3
        self.assertEqual(self.reward.correctness_reward_corroborated(bias_match, [(biased, True)]), 3.0)
        # decorrelated pair caps it at T2 (the correct test rejects it)
        self.assertEqual(self.reward.correctness_reward_corroborated(bias_match, [(biased, True), (correct, True)]), 2.0)
        # empty-test guard: no usable test -> compile-tier floor, never a silent top tier
        self.assertLessEqual(self.reward.correctness_reward_corroborated("int add(int a,int b){return a+b;}", [("", False)]), 1.0)

    def test_h1_empty_tests_do_not_reward_candidate_main_execution(self):
        # Empty teacher tests are oracle failure, so this must be compile-only and capped at T1.
        self.assertEqual(self.reward.correctness_reward_corroborated("int main(void){return 0;}", []), 1.0)
        self.assertEqual(self.reward.correctness_reward_corroborated("int main(void){return 1;}", []), 1.0)
        self.assertEqual(self.reward.correctness_reward_corroborated("int add(int a,int b){return a+b;}", []), 1.0)

    def test_h1_non_discriminating_tests_excluded_from_corroboration_min(self):
        # Per codex T21:55Z (via lead T21:55Z relay): mixed-oracle T3-suppression. A non-
        # discriminating test passes for any code (not a valid spec corroboration) so MUST
        # be excluded from the usable filter — including it caps the MIN at T2 via
        # correctness_shaped_reward's disc flag → suppresses a correct candidate's T3.
        #
        # Setup: correct candidate + mix of (discriminating test, non-discriminating test).
        # Pre-fix: non-disc test in usable → MIN caps at T2 (~2.0). Post-fix: non-disc
        # filtered out → only disc test in MIN → correct candidate gets T3 (3.0).
        correct_impl = "int add(int a,int b){ return a+b; }"
        disc_test = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }"
        # non_disc_test passes for ANY code (asserts True; doesn't discriminate add())
        non_disc_test = "#include <assert.h>\nint main(void){ assert(1); return 0; }"

        # Pre-fix would have capped at T2 (2.0) via non-disc test cap.
        # Post-fix: non-disc filtered out; disc test only → T3 (3.0).
        mixed_oracle = [(disc_test, True), (non_disc_test, False)]
        result = self.reward.correctness_reward_corroborated(correct_impl, mixed_oracle)
        self.assertEqual(result, 3.0,
            f"Per codex T21:55Z: non-disc tests must be excluded from usable filter so "
            f"correct candidate's T3 is not suppressed. Expected 3.0; got {result}. "
            f"5th producer/consumer Pass E split pattern instance.")

        # If ALL tests are non-disc → falls to compile-only floor (consistent with H-1
        # thesis: every teacher update is discrimination-graded).
        all_non_disc = [(non_disc_test, False), (non_disc_test, False)]
        floor_result = self.reward.correctness_reward_corroborated(correct_impl, all_non_disc)
        self.assertLessEqual(floor_result, 1.0,
            "All-non-discriminating oracle → compile-only floor per H-1 thesis")

    def test_h1_strict_bool_disc_excludes_truthy_non_bool_per_codex_t23_55z(self):
        """Per codex T23:55Z via lead T23:55Z relay: strict-bool discrimination
        contract. Pre-fix usable filter used truthy `disc` — a non-bool truthy flag
        (1, "yes", non-empty list) from a direct caller could slip into the
        corroboration MIN as discriminating. Post-fix: strict `disc is True` so
        only real-bool True values count. Lead made gem-side strict at HEAD."""
        correct_impl = "int add(int a,int b){ return a+b; }"
        disc_test = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }"
        non_disc_test = "#include <assert.h>\nint main(void){ assert(1); return 0; }"

        # Pre-fix: truthy non-bool (1, "yes") would count as disc.
        # Post-fix: only `disc is True` counts.
        truthy_non_bool_oracle = [(non_disc_test, 1), (non_disc_test, "yes"), (non_disc_test, [1])]
        result = self.reward.correctness_reward_corroborated(correct_impl, truthy_non_bool_oracle)
        self.assertLessEqual(result, 1.0,
            f"Per codex T23:55Z: truthy non-bool disc (1/'yes'/[1]) must not slip into "
            f"corroboration MIN; expected compile-only floor; got {result}")

        # Real-bool True still counts (back-compat with production callers).
        real_bool_oracle = [(disc_test, True)]
        bool_result = self.reward.correctness_reward_corroborated(correct_impl, real_bool_oracle)
        self.assertEqual(bool_result, 3.0,
            "Per codex T23:55Z: real-bool True still counts as discriminating "
            "(strict-bool contract preserves production behavior)")

    def test_checked_corroboration_preserves_normal_reward(self):
        from unittest.mock import patch
        reward = self._sandboxed_reward()
        wrong = {
            "success": False,
            "failure_kind": "testbench_rejection",
            "layers": {"compilation": True, "execution": False},
            "errors": [],
        }
        with patch.object(reward.verifier, "verify_c_code",
                          return_value=wrong):
            self.assertEqual(
                reward.correctness_reward_corroborated_checked(
                    "int f(void){return 0;}", [("test", True)]),
                2.0,
            )

    def test_checked_corroboration_rejects_primary_infrastructure(self):
        from unittest.mock import patch
        reward = self._sandboxed_reward()
        failed = {
            "success": False,
            "failure_kind": "infrastructure_error",
            "layers": {"compilation": False, "execution": False},
            "errors": ["docker unavailable"],
        }
        with patch.object(reward.verifier, "verify_c_code",
                          return_value=failed):
            with self.assertRaisesRegex(RuntimeError,
                                        "primary verifier infrastructure"):
                reward.correctness_reward_corroborated_checked(
                    "int f(void){return 0;}", [("test", True)])

    def test_checked_corroboration_rejects_library_infrastructure(self):
        from unittest.mock import patch
        reward = self._sandboxed_reward()
        primary = {
            "success": False,
            "failure_kind": "compilation",
            "layers": {"compilation": False, "execution": False},
            "errors": ["error: missing symbol"],
        }
        library = {
            "success": False,
            "failure_kind": "infrastructure_timeout",
            "layers": {"compilation": False, "execution": False},
            "errors": ["docker timeout"],
        }
        with patch.object(reward.verifier, "verify_c_code",
                          side_effect=[primary, library]):
            with self.assertRaisesRegex(RuntimeError,
                                        "library verifier infrastructure"):
                reward.correctness_reward_corroborated_checked(
                    "int f(void){return 0;}", [("test", True)])

    def test_checked_corroboration_rejects_forced_edge_infrastructure(self):
        from unittest.mock import patch
        reward = self._sandboxed_reward()
        passed = {
            "success": True,
            "failure_kind": None,
            "layers": {
                "static_analysis": True,
                "compilation": True,
                "execution": True,
            },
            "errors": [],
        }
        with patch.object(reward.verifier, "verify_c_code",
                          return_value=passed), patch.object(
                              reward_module,
                              "_forced_edge_overflow_check",
                              return_value=("infrastructure_error", []),
                          ):
            with self.assertRaisesRegex(RuntimeError,
                                        "forced-edge infrastructure"):
                reward.correctness_reward_corroborated_checked(
                    "int f(void){return 0;}", [("test", True)])

    def test_checked_corroboration_preserves_forced_edge_unsupported_cap(self):
        from unittest.mock import patch
        reward = self._sandboxed_reward()
        passed = {
            "success": True,
            "failure_kind": None,
            "layers": {
                "static_analysis": True,
                "compilation": True,
                "execution": True,
            },
            "errors": [],
        }
        with patch.object(reward.verifier, "verify_c_code",
                          return_value=passed), patch.object(
                              reward_module,
                              "_forced_edge_overflow_check",
                              return_value=("unsupported", []),
                          ):
            self.assertEqual(
                reward.correctness_reward_corroborated_checked(
                    "int f(void){return 0;}", [("test", True)]),
                2.0,
            )

    def test_checked_corroboration_rejects_host_posture_before_execution(self):
        from unittest.mock import patch
        with patch.object(
            self.reward.verifier, "verify_c_code",
        ) as verify:
            with self.assertRaisesRegex(RuntimeError, "container_mode=true"):
                self.reward.correctness_reward_corroborated_checked(
                    "int f(void){return 0;}", [("test", True)])
            verify.assert_not_called()

    def test_checked_corroboration_rejects_weak_discrimination_posture(self):
        from unittest.mock import patch
        reward = VerificationReward(VerificationEngine(container_mode=True))
        with patch.object(reward.verifier, "verify_c_code") as verify:
            with self.assertRaisesRegex(
                RuntimeError, "require_distinct_outputs=true",
            ):
                reward.correctness_reward_corroborated_checked(
                    "int f(void){return 0;}", [("test", True)])
            verify.assert_not_called()

    def test_checked_corroboration_preserves_multi_test_minimum(self):
        from unittest.mock import patch
        reward = self._sandboxed_reward()
        passed = {
            "success": True,
            "failure_kind": None,
            "layers": {
                "static_analysis": True,
                "compilation": True,
                "execution": True,
            },
            "errors": [],
        }
        wrong = {
            "success": False,
            "failure_kind": "testbench_rejection",
            "layers": {"compilation": True, "execution": False},
            "errors": [],
        }
        with patch.object(
            reward.verifier,
            "verify_c_code",
            side_effect=[passed, wrong],
        ), patch.object(
            reward_module,
            "_forced_edge_overflow_check",
            return_value=(None, []),
        ):
            self.assertEqual(
                reward.correctness_reward_corroborated_checked(
                    "int f(void){return 0;}",
                    [("first", True), ("second", True)],
                ),
                2.0,
            )

    def test_checked_corroboration_preserves_density_tier(self):
        from unittest.mock import patch
        reward = self._sandboxed_reward()
        failed = {
            "success": False,
            "failure_kind": "compilation",
            "layers": {"compilation": False, "execution": False},
            "errors": ["error: first", "error: second"],
        }
        with patch.object(
            reward.verifier,
            "verify_c_code",
            side_effect=[failed, failed],
        ):
            self.assertEqual(
                reward.correctness_reward_corroborated_checked(
                    "invalid", [("test", True)]),
                -1.0 + math.exp(-2.0 / 5.0),
            )


if __name__ == "__main__":
    unittest.main()

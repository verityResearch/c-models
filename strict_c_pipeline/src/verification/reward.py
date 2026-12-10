import math
from typing import Dict, Any, List
from src.verification.engine import (
    VerificationEngine, _defines_main, _forced_edge_overflow_check,
    _oracle_result_contract_error,
)

# Single source for the error-density reward gradient (the `-1.0 + exp(-n_err / TAU)` shaping that
# maps a compile-failure's error count into [-1, 0)). Referenced by all three tier sites so the
# constant can't drift across them (sample-validator parity review, 2026-06-27).
_DENSITY_GRADIENT_TAU = 5.0
_INFRASTRUCTURE_FAILURE_KINDS = frozenset({
    "infrastructure_error",
    "infrastructure_timeout",
    "runtime_timeout",
    "forced_edge_infrastructure_error",
})


def _validate_reward_result(result: Any, *, link: bool = True) -> None:
    """Malformed oracle evidence is not a numeric training signal."""
    error = _oracle_result_contract_error(result, link=link)
    if error is not None:
        raise RuntimeError(f"GRPO malformed verifier result: {error}")


def _raise_on_reward_infrastructure(result: Dict[str, Any], label: str) -> None:
    """Reject verifier failures that cannot describe candidate correctness."""
    failure_kind = result.get("failure_kind")
    if failure_kind in _INFRASTRUCTURE_FAILURE_KINDS:
        raise RuntimeError(
            f"GRPO {label} verifier infrastructure failure: {failure_kind}")


class VerificationReward:
    """
    Computes a scalar reward for C code using the VerificationEngine.
    Used as the reward signal for GRPO.
    """
    def __init__(self, verifier: VerificationEngine):
        self.verifier = verifier

    def calculate_reward(self, code: str, testbench: str = "") -> float:
        """
        Maps verification results to a scalar reward. The tiers below are exactly what this
        function returns (no other value is reachable):
        - Strict Pass (analysis + compile + execution all clean): +3.0
        - Soft Pass (compiled AND ran, but the analyzer flagged it): +1.0
        - Compile Fail (did not compile/link):                     -1.0
        - Otherwise (compiled but the testbench did not pass):      0.0
        """
        v_res = self.verifier.verify_c_code(code, testbench)
        _validate_reward_result(v_res)
        
        if v_res["success"]:
            return 3.0
        
        layers = v_res.get("layers", {})
        
        # Partially successful
        if layers.get("compilation") and layers.get("execution"):
            return 1.0 # Compiled and ran but failed analysis (Gold standard not met)
            
        if not layers.get("compilation"):
            return -1.0
            
        return 0.0

    def calculate_shaped_reward(self, code: str, testbench: str = "") -> float:
        """Dense reward for GRPO *exploration*.

        Binary verification is a sparse signal: a weak policy fails every rollout
        identically (-1.0), so group advantages are all zero and GRPO never learns.
        This keeps the strict tiers (full pass 3.0, soft pass 1.0) but grades
        sub-compilation output by compiler-error density -- fewer gcc errors means the
        code is closer to compiling, so the policy gets a gradient to climb. The strict
        `calculate_reward` remains the canonical metric for data admission and eval.

        Library-only `code` (no testbench, no main) is verified as a translation unit
        (`link=False`) so a clean unit can score positively instead of always failing at
        link time on a missing main.

        Tiers (executable): 3.0 strict pass | 1.0 soft pass (analysis fail) | 0.5 compiles
        but the run fails. Tiers (library unit): 2.0 clean unit (analysis + compile) | 1.0
        compiles but analysis fails. Otherwise (-1.0, 0.0) graded by error density.
        """
        is_library = (not testbench) and (not _defines_main(code))
        v_res = self.verifier.verify_c_code(code, testbench, link=not is_library)
        _validate_reward_result(v_res, link=not is_library)
        layers = v_res.get("layers", {})
        if is_library:
            if v_res["success"]:
                return 2.0  # clean strict-C translation unit (not executed -- no main)
            if layers.get("compilation"):
                return 1.0  # compiles as a unit but the analyzer flagged it
        else:
            if v_res["success"]:
                return 3.0
            if layers.get("compilation") and layers.get("execution"):
                return 1.0
            if layers.get("compilation"):
                return 0.5  # built but the run failed -- substantial progress
        # Did not compile: grade by error density (fewer 'error:' diagnostics == closer).
        errtext = " ".join(str(e) for e in v_res.get("errors", []))
        n_err = errtext.count("error:") or 1
        return max(-1.0, -1.0 + math.exp(-n_err / _DENSITY_GRADIENT_TAU))

    def _correctness_shaped_reward(
        self,
        code: str,
        testbench: str,
        test_discriminating: bool = True,
        *,
        fail_on_infrastructure: bool = False,
    ) -> float:
        """Correctness-aware GRPO reward (the H-1 fix): grade ``code`` against an INDEPENDENT
        per-prompt teacher ``testbench`` that CALLS the prompt's signature, so the reward measures
        CORRECTNESS, not just compile-cleanliness. Tiers (agent):

            T0 uncompilable (density gradient, keeps exploration signal)
          < T1 compiles-clean but doesn't satisfy the test interface (1.0)
          < T2 links + runs but fails the test OR passes behavior while another verifier layer fails (2.0)
          < T3 passes a DISCRIMINATING test and the full verifier (3.0)

        ``T2_max < T3_min`` so a reward-hack (vacuous/non-passing) is never gradient-optimal. The
        discrimination bar is a PREREQUISITE, not a tier: T3 is reachable ONLY when the test itself
        passed discrimination (``test_discriminating``); a weak/unconfirmed test is a TEACHER failure,
        so it caps at T2 (correctness-inconclusive) and never hands out the top tier.

        This structurally kills all three H-1 failures with no special-casing: a trivial
        ``int main(){return 0}`` collides with the test's own main / never defines the called
        signature -> link error -> T1 (not T3); a wrong ``return 5`` runs but fails -> T2; only a real
        implementation passing the discriminating test reaches T3.
        """
        v = self.verifier.verify_c_code(code, testbench)
        _validate_reward_result(v)
        if fail_on_infrastructure:
            _raise_on_reward_infrastructure(v, "primary")
        layers = v.get("layers", {})
        if v.get("success"):                        # full verifier passed (analysis + compile + test)
            # #05 reward-gate PARITY: the DATA gate (admit_c_quad) additionally runs the F6 forced-edge
            # overflow audit on a passing sample and rejects a spec-overclaim (signed-overflow UB on a forced
            # boundary the bench never exercised); the reward path did not, so a latent-UB candidate that
            # passes its bench banked T3. Mirror the gate. The reward path carries no reasoning prose, so any
            # F6 fire is tier-(a) "wrong_code" (no domain-narrowing) -- a latent spec-overflow defect, NOT a
            # verified pass. Cap below an honest-wrong T2. F6 runs only on the (minority) full-pass branch, so
            # the extra UBSan compile/run is paid only when a candidate already cleared the oracle.
            f6_verdict, _f6 = _forced_edge_overflow_check(code, "", verifier=self.verifier, testbench=testbench)
            if f6_verdict is not None and (
                not isinstance(f6_verdict, str)
                or f6_verdict not in (
                    "clear", "wrong_code", "evidence", "infrastructure_error", "unsupported"
                )
            ):
                raise RuntimeError("GRPO malformed forced-edge verdict")
            if f6_verdict in ("wrong_code", "evidence"):
                return 1.0
            if f6_verdict in ("infrastructure_error", "unsupported"):
                if (
                    fail_on_infrastructure
                    and f6_verdict == "infrastructure_error"
                ):
                    raise RuntimeError(
                        "GRPO forced-edge infrastructure failure: "
                        f"{f6_verdict}")
                # Audit MEDIUM (fable5 full-audit 2026-07-02): a broken/crashed F6 must not silently
                # remove the overflow cap — the data gate REJECTS this verdict (engine parity), so the
                # reward mirror must not bank T3 on an unscreened sample. Cap at T2: honest full-pass,
                # but the spec-overclaim screen could not run.
                return 2.0
            return 3.0 if test_discriminating else 2.0   # T3 only behind a discriminating test
        if layers.get("execution"):                 # testbench passed, but analyzer/safety still failed
            return 2.0
        if layers.get("compilation") and v.get("failure_kind") in (
                "infrastructure_timeout", "runtime_timeout",
                "testbench_incomplete", "infrastructure_error",
                "forced_edge_infrastructure_error"):
            # "Ran but did not HONESTLY complete the test" must not earn the T2 honest-wrong-output tier:
            #   - a non-terminating run (while(1){}) produces no output (infrastructure/runtime_timeout);
            #   - an early-exit / hijacked-main exits rc==0 WITHOUT the completion nonce (testbench_incomplete)
            #     -- the gate rejects it as a bypass, and rewarding it at T2 hands a policy a reward-hack:
            #     exit(0) early to fake a pass without running the bench.
            # Cap at the compile tier (T1) so neither out-rewards an honest compile-clean attempt -- symmetric
            # treatment of the "ran but tainted/incomplete" failure modes. (Pass-1 #06 + codex audit Finding 2.)
            # GUARD on compilation: `infrastructure_timeout` is OVERLOADED -- engine.py also sets it at PRE-compile
            # stages (quick-compile / -fanalyzer / isolated build), where compilation is False and the code never
            # built. Those must NOT bank T1 (that would invert uncompilable->1.0 and hand a policy a reward-hack:
            # emit gcc-hanging code to escape the negative T0 tier); they fall through to the density/interface
            # path below. All three intended "ran but tainted" modes have compilation=True, so they're preserved.
            # (self-verify regression catch on the original #06 cap.)
            return 1.0
        if layers.get("compilation"):               # compiled+linked+ran to completion, but the test FAILED
            return 2.0                              # T2: honest run, wrong output
        # Did not compile/link WITH the test. Distinguish a clean unit with the wrong interface
        # (T1: sig mismatch / trivial-main link failure) from genuinely uncompilable code (T0).
        vlib = self.verifier.verify_c_code(code, link=False)
        _validate_reward_result(vlib, link=False)
        if fail_on_infrastructure:
            _raise_on_reward_infrastructure(vlib, "library")
        if vlib.get("layers", {}).get("compilation"):
            return 1.0                              # T1: clean C unit, but not the test's interface
        errtext = " ".join(str(e) for e in v.get("errors", []))
        n_err = errtext.count("error:") or 1
        return max(-1.0, -1.0 + math.exp(-n_err / _DENSITY_GRADIENT_TAU))   # T0 density gradient

    def correctness_shaped_reward(self, code: str, testbench: str,
                                  test_discriminating: bool = True) -> float:
        """Return the historical tiered reward, preserving its capped fallbacks."""
        return self._correctness_shaped_reward(
            code,
            testbench,
            test_discriminating,
            fail_on_infrastructure=False,
        )

    def _compile_only_floor_reward(
        self,
        code: str,
        *,
        fail_on_infrastructure: bool = False,
    ) -> float:
        """Teacher-oracle failure fallback: compile/analyze as a unit only, capped at T1.

        This deliberately does NOT execute candidate-owned ``main()``. Empty teacher tests mean
        correctness is unknown, so a self-contained program must not earn execution credit.
        """
        v = self.verifier.verify_c_code(code, link=False)
        _validate_reward_result(v, link=False)
        if fail_on_infrastructure:
            _raise_on_reward_infrastructure(v, "library")
        layers = v.get("layers", {})
        if layers.get("compilation"):
            return 1.0
        errtext = " ".join(str(e) for e in v.get("errors", []))
        n_err = errtext.count("error:") or 1
        return max(-1.0, -1.0 + math.exp(-n_err / _DENSITY_GRADIENT_TAU))

    def correctness_reward_corroborated(self, code: str, tests: List) -> float:
        """Grade ``code`` against several teacher tests and take the MIN (the candidate must satisfy
        ALL). ``tests`` is a list of ``(testbench, test_discriminating)`` pairs that should be
        DECORRELATED derivations of the spec (different framing/temperature) -- so a candidate that
        matches one systematically-biased test still FAILS a decorrelated one and is capped (H-1
        point A: same-prompt resampling catches random teacher error, not the systematic bias an RL
        policy hunts). EMPTY-TEST GUARD (point B): if no usable test was produced, fall to
        correctness-INCONCLUSIVE (compile tiers only, never a silent top tier) -- a teacher-call
        failure must not quietly reopen H-1 by reverting to the no-testbench reward.

        Per codex T21:55Z (via lead T21:55Z relay): the usable filter MUST also exclude
        NON-discriminating tests. A non-discriminating test passes for any code (it's not a
        valid spec corroboration) so including it in the MIN caps the reward at T2 via
        correctness_shaped_reward's disc flag → suppresses a correct candidate's T3 reward.
        Mixed-oracle T3-suppression is the corruption-surface gap. Lead 9fa059f closed the
        GRPO consumer side (run_grpo filters tuples to discriminating-only before grading);
        this is the producer-side ROOT fix at the reward's own corroboration guard for any
        other caller. 5th producer/consumer Pass E split pattern instance arc-wide.
        Falls to compile-only floor when no disc test survives — consistent with H-1
        thesis: every teacher update is discrimination-graded.

        Per codex T23:55Z via lead T23:55Z relay: strict-bool discrimination contract.
        The contract is (testbench, discriminating: BOOL) and build_teacher_oracle emits
        a real bool, so STRICT `disc is True` is right — a non-bool truthy `disc`
        (e.g., 1/"yes" from a direct caller) must NOT count as discriminating. One-char
        fix completing the strict-bool discrimination contract on both sides (lead made
        gem-side strict at HEAD). LOW-MED direct-caller contract-strictness edge."""
        usable = [(tb, disc) for (tb, disc) in (tests or []) if tb and tb.strip() and disc is True]
        if not usable:
            return self._compile_only_floor_reward(code)
        return min(self.correctness_shaped_reward(code, tb, disc) for (tb, disc) in usable)

    def correctness_reward_corroborated_checked(
        self,
        code: str,
        tests: List,
    ) -> float:
        """Replay corroborated correctness and reject infrastructure outcomes."""
        if getattr(self.verifier, "container_mode", None) is not True:
            raise RuntimeError(
                "GRPO checked reward requires container_mode=true")
        if getattr(
            self.verifier, "require_distinct_outputs", None
        ) is not True:
            raise RuntimeError(
                "GRPO checked reward requires "
                "require_distinct_outputs=true")
        usable = [
            (tb, disc)
            for (tb, disc) in (tests or [])
            if tb and tb.strip() and disc is True
        ]
        if not usable:
            return self._compile_only_floor_reward(
                code, fail_on_infrastructure=True)
        return min(
            self._correctness_shaped_reward(
                code,
                tb,
                disc,
                fail_on_infrastructure=True,
            )
            for tb, disc in usable
        )

    def batch_correctness_rewards(self, samples: List[Dict[str, str]],
                                  test_discriminating: bool = True) -> List[float]:
        """Correctness-tiered rewards for a GRPO group. All candidates in a group answer the SAME
        prompt and are graded against the SAME injected teacher testbench (fixed-signature-per-prompt),
        so ``test_discriminating`` is one flag for the group -- this keeps the group yardstick constant,
        which is what makes the GRPO group-relative advantage a valid variance reduction."""
        return [self.correctness_shaped_reward(s["code"], s.get("testbench", ""), test_discriminating)
                for s in samples]

    def batch_rewards(self, samples: List[Dict[str, str]]) -> List[float]:
        """
        Processes a batch of candidate solutions.
        Expected format of sample: {"code": "...", "testbench": "..."}
        """
        return [self.calculate_reward(s["code"], s.get("testbench", "")) for s in samples]

    def batch_shaped_rewards(self, samples: List[Dict[str, str]]) -> List[float]:
        """Shaped variant of `batch_rewards` for GRPO exploration."""
        return [self.calculate_shaped_reward(s["code"], s.get("testbench", "")) for s in samples]

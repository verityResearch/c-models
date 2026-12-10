"""Pass-1 #26: the adversarial 'gold tier' judge must be able to VETO a sample through the full
verify_english_response path (not just in isolation). The veto rides on the final all(layers) success
aggregation, so a regression that dropped the adversarial layer from that aggregation would silently
admit adversarially-rejected samples. Pin both directions."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from src.verification.engine import VerificationEngine


def _engine():
    return VerificationEngine(api_key="k", base_url="http://judge.test", adversarial_mode=True)


class TestAdversarialVeto(unittest.TestCase):
    INSTR = "Explain the modus ponens inference rule."
    RESP = "If P implies Q and P holds, then Q holds; that is a valid deductive inference."

    def _run(self, adv_passed):
        e = _engine()
        with patch.object(e, "_grammar_check", AsyncMock(return_value=True)), \
                patch.object(e, "_llm_judge", AsyncMock(return_value={"passed": True, "errors": []})), \
                patch.object(e.adv_judge, "judge_adversarial",
                             AsyncMock(return_value={"passed": adv_passed,
                                                     "high_judge_reasoning": "fabricated premise"})):
            return asyncio.run(e.verify_english_response(self.INSTR, self.RESP))

    def test_adversarial_rejection_fails_success(self):
        res = self._run(adv_passed=False)
        self.assertFalse(res["success"], "an adversarial veto must fail the sample end-to-end")
        self.assertFalse(res["layers"]["adversarial_judge"])
        self.assertTrue(any("Adversarial" in e for e in res["errors"]))

    def test_adversarial_pass_admits(self):
        res = self._run(adv_passed=True)
        self.assertTrue(res["success"])
        self.assertTrue(res["layers"]["adversarial_judge"])


if __name__ == "__main__":
    unittest.main()

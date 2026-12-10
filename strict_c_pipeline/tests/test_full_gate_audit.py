import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


class TestFullGateAuditScript(unittest.TestCase):
    def test_c_audit_routes_through_admit_c_quad(self):
        repo_root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "full_gate_audit_under_test",
            repo_root / "scripts" / "audits" / "full_gate_audit.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        calls = {}

        class FakeTeacher:
            def __init__(self, api_key=None):
                self.api_key = api_key

            async def generate_quadruplet(self, topic):
                calls["topic"] = topic
                return {
                    "code": "int add(int a,int b){return a+b;}",
                    "testbench": "int main(void){return 0;}",
                    "reasoning": "substantive ISO C11 reasoning",
                }

        class FakeEngine:
            def __init__(self):
                self.verify_c_code = mock.Mock()

        def fake_admit_c_quad(engine, quad):
            calls["engine"] = engine
            calls["quad"] = quad
            return {
                "admitted": False,
                "verification": {"errors": ["full gate rejection"]},
            }

        src_mod = types.ModuleType("src")
        generation_mod = types.ModuleType("src.generation")
        verification_mod = types.ModuleType("src.verification")
        teacher_mod = types.ModuleType("src.generation.teacher")
        engine_mod = types.ModuleType("src.verification.engine")
        teacher_mod.TeacherModel = FakeTeacher
        engine_mod.VerificationEngine = FakeEngine
        engine_mod.admit_c_quad = fake_admit_c_quad

        fake_modules = {
            "src": src_mod,
            "src.generation": generation_mod,
            "src.generation.teacher": teacher_mod,
            "src.verification": verification_mod,
            "src.verification.engine": engine_mod,
        }
        with mock.patch.object(module, "_activate_pipeline", lambda _: None), \
                mock.patch.dict(sys.modules, fake_modules):
            result = asyncio.run(module.audit_c_gates())

        self.assertIs(result, False)
        self.assertEqual(calls["quad"]["code"], "int add(int a,int b){return a+b;}")
        self.assertIsInstance(calls["engine"], FakeEngine)
        calls["engine"].verify_c_code.assert_not_called()

    def test_english_audit_passes_generated_thought_to_verifier(self):
        repo_root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "full_gate_audit_under_test",
            repo_root / "scripts" / "audits" / "full_gate_audit.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        calls = {}

        class FakeTeacher:
            def __init__(self, api_key=None):
                self.api_key = api_key

            async def generate_sample(self, topic):
                calls["topic"] = topic
                return {
                    "instruction": "Given P and P->Q, what follows?",
                    "thought": "P is given and P->Q is given; modus ponens yields Q.",
                    "response": "Therefore Q follows.",
                }

        class FakeEngine:
            def __init__(self, api_key=None, adversarial_mode=True,
                         require_thought=False):
                self.api_key = api_key
                self.adversarial_mode = adversarial_mode
                self.require_thought = require_thought
                calls["engine"] = self

            async def verify_english_response(
                    self, instruction, response, thought=None):
                calls["instruction"] = instruction
                calls["response"] = response
                calls["thought"] = thought
                return {"success": True, "errors": []}

        src_mod = types.ModuleType("src")
        generation_mod = types.ModuleType("src.generation")
        verification_mod = types.ModuleType("src.verification")
        teacher_mod = types.ModuleType("src.generation.teacher")
        engine_mod = types.ModuleType("src.verification.engine")
        teacher_mod.TeacherModel = FakeTeacher
        engine_mod.VerificationEngine = FakeEngine

        fake_modules = {
            "src": src_mod,
            "src.generation": generation_mod,
            "src.generation.teacher": teacher_mod,
            "src.verification": verification_mod,
            "src.verification.engine": engine_mod,
        }
        with mock.patch.object(module, "_activate_pipeline", lambda _: None), \
                mock.patch.dict(sys.modules, fake_modules):
            result = asyncio.run(module.audit_eng_gates())

        self.assertIs(result, True)
        self.assertIs(calls["engine"].require_thought, True)
        self.assertEqual(calls["response"], "Therefore Q follows.")
        self.assertEqual(
            calls["thought"],
            "P is given and P->Q is given; modus ponens yields Q.",
        )

    def test_main_returns_nonzero_when_any_gate_fails(self):
        repo_root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "full_gate_audit_under_test",
            repo_root / "scripts" / "audits" / "full_gate_audit.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        async def pass_gate():
            return True

        async def fail_gate():
            return False

        with mock.patch.object(module, "audit_c_gates", pass_gate), \
                mock.patch.object(module, "audit_eng_gates", fail_gate):
            self.assertEqual(module.main(), 1)

    def test_main_returns_zero_when_both_gates_pass(self):
        repo_root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "full_gate_audit_under_test",
            repo_root / "scripts" / "audits" / "full_gate_audit.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        async def pass_gate():
            return True

        with mock.patch.object(module, "audit_c_gates", pass_gate), \
                mock.patch.object(module, "audit_eng_gates", pass_gate):
            self.assertEqual(module.main(), 0)


if __name__ == "__main__":
    unittest.main()

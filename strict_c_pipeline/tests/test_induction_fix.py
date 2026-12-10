import os, sys, asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/
from src.generation.induction import Case2CodeGenerator


class MockTeacher:
    """Stands in for TeacherModel: only the real _call_llm contract is exercised."""
    api_key = "k"; base_url = "http://x"; model_name = "m"

    def __init__(self):
        self.solve_user = None
        self.endpoints = []  # records which "step" each call was

    async def _call_llm(self, messages, required_keys, n=1, temperature=0.7):
        user = next(m["content"] for m in messages if m["role"] == "user")
        if "cases" in required_keys:                      # step 1
            self.endpoints.append("cases")
            return {"cases": [{"input": "n=5", "expected_output": "120"}]}
        self.endpoints.append("solve")                    # step 2
        self.solve_user = user
        return {"instruction": "i", "reasoning": "per MEM35-C", "code": "int f(void){return 0;}",
                "testbench": "int main(void){return 0;}"}


def test_induction_uses_real_contract_and_threads_cases():
    t = MockTeacher()
    res = asyncio.run(Case2CodeGenerator(t).generate_inductive_sample("Recursion"))
    # produced a full quadruplet via the real _call_llm path (no /chat/completions)
    assert {"instruction", "reasoning", "code", "testbench"} <= set(res)
    assert res["topic"] == "Recursion"
    # the generated cases are attached AND threaded into the solve prompt (not discarded)
    assert res["induced_from_cases"] == [{"input": "n=5", "expected_output": "120"}]
    assert t.solve_user is not None
    assert "expected_output" in t.solve_user and "120" in t.solve_user
    assert t.endpoints == ["cases", "solve"]

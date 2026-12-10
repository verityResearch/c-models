import json
from typing import Dict, Any
from src.generation.teacher import TeacherModel, MULTIPOINT_TESTBENCH_RULE


class Case2CodeGenerator:
    """Case2Code induction: generate I/O test cases, then induce the C algorithm that
    satisfies them. Uses the Teacher's real /prompt contract (via _call_llm) and threads
    the generated cases into the solve prompt, so the induced solution is actually
    constrained by them (and the testbench asserts them)."""

    def __init__(self, teacher: TeacherModel):
        self.teacher = teacher

    async def generate_inductive_sample(self, topic: str) -> Dict[str, Any]:
        # Step 1 — generate I/O test cases as {"cases": [{input, expected_output}, ...]}.
        case_system = "You are a meticulous C QA engineer. Output ONLY a JSON object."
        case_user = (
            f"For the strict-C programming topic '{topic}', design 3-5 complex test cases that "
            "pin down the intended behaviour. Return JSON: "
            '{"cases": [{"input": "...", "expected_output": "..."}, ...]}.'
        )
        cases_result = await self.teacher._call_llm(
            [{"role": "system", "content": case_system},
             {"role": "user", "content": case_user}],
            required_keys=["cases"], temperature=0.7,
        )
        # gen-audit LOW: fail CLOSED on malformed cases. _call_llm returns None on transport/parse
        # failure (-> `cases_result["cases"]` would TypeError), and a dict can still carry a non-list or
        # malformed entries. Validate a NON-EMPTY list of {input, expected_output} string dicts before
        # threading them into the solve prompt + testbench; run_induction's try/except drops the sample on
        # this ValueError (never emits a degenerate induced pair from empty/garbage cases).
        cases = cases_result.get("cases") if isinstance(cases_result, dict) else None
        if not isinstance(cases, list) or not cases or not all(
                isinstance(c, dict)
                and isinstance(c.get("input"), str) and c["input"].strip()
                and isinstance(c.get("expected_output"), str) and c["expected_output"].strip()
                for c in cases):
            raise ValueError(
                "induction: case generation must return a non-empty list of "
                "{input, expected_output} string dicts")

        # Step 2 — induce the algorithm that satisfies those exact cases (cases are threaded in,
        # not discarded), under the same strict-C contract the Teacher uses elsewhere.
        solve_system = (
            "You are an expert C programmer specializing in ISO C11, SEI CERT, and MISRA. "
            "Every reasoning trace MUST cite specific standards (e.g. MEM35-C). "
            "NEVER include a main() function in the 'code' block; place it in 'testbench'. "
            + MULTIPOINT_TESTBENCH_RULE + " "
            "Output MUST be a valid JSON object with keys: 'instruction', 'reasoning', 'code', 'testbench'."
        )
        solve_user = (
            f"Induce the strict C algorithm for '{topic}' that satisfies EXACTLY these test cases:\n"
            f"{json.dumps(cases, indent=2)}\n\n"
            "The 'testbench' main() must assert every case. Return the JSON object."
        )
        result = await self.teacher._call_llm(
            [{"role": "system", "content": solve_system},
             {"role": "user", "content": solve_user}],
            required_keys=["instruction", "reasoning", "code", "testbench"],
            temperature=0.4, n=2,
        )
        result["topic"] = topic
        result["induced_from_cases"] = cases
        return result

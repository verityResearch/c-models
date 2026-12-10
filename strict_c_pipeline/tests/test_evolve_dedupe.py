import asyncio
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import evolve_dataset

# Per F2 SSOT migration (codex T02:20Z): evolve_dataset now writes the v2
# {schema_version, samples} wrapper via the SSOT. Test reads via the SSOT's
# load_verified_dataset to unwrap to the bare sample list — same shape-flip
# pattern as lead's 602643b RED MAIN fix for strict_c test_main_dedupe.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
from verified_dataset_io import load_verified_dataset  # noqa: E402


_EVOLVED_QUAD = {
    "topic": "addition",
    "instruction": "Implement add(a,b) returning a+b.",
    "reasoning": "Per ISO C11, addition is defined for in-range int operands.",
    "code": "int add(int a,int b){return a+b;}",
    "testbench": "int add(int,int); int main(void){return add(1,2)==3?0:1;}",
}


class _ConstantOrchestrator:
    """Always evolves to the SAME verified quadruplet (forces dedup to engage)."""

    def __init__(self, generator, verifier, concurrency_limit=5):
        self.generator = generator
        self.verifier = verifier

    async def evolve_and_verify(self, quadruplet):
        return {"quadruplet": dict(_EVOLVED_QUAD),
                "verification": {"success": True, "errors": []}}

    def log_yield(self, results, context=""):
        return None


class _RejectingOrchestrator:
    def __init__(self, generator, verifier, concurrency_limit=5):
        pass

    async def evolve_and_verify(self, quadruplet):
        return {
            "quadruplet": dict(quadruplet),
            "verification": {"success": False, "errors": ["rejected"]},
        }

    def log_yield(self, results, context=""):
        return None


class TestEvolveDedupe(unittest.TestCase):
    """evolve_dataset must apply the shared dedup discipline (filter_unique_samples)."""

    def _run_evolve(self):
        with mock.patch.object(evolve_dataset, "TeacherModel", return_value=object()), \
             mock.patch.object(evolve_dataset, "VerificationEngine", return_value=object()), \
             mock.patch.object(evolve_dataset, "PipelineOrchestrator", _ConstantOrchestrator):
            asyncio.run(evolve_dataset.main())

    def test_no_exact_duplicates_within_or_across_runs(self):
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                input_path = "strict_c_pipeline/data/verified/dataset.json"
                output_path = "strict_c_pipeline/data/verified/evolved_dataset.json"
                os.makedirs(os.path.dirname(input_path), exist_ok=True)
                # Three distinct base samples that all evolve to the same quad -> within-run dups.
                base = [{"quadruplet": {"topic": f"t{i}", "code": f"int f{i}(void){{return {i};}}"}}
                        for i in range(3)]
                with open(input_path, "w") as f:
                    json.dump(base, f)

                self._run_evolve()
                # Load via SSOT to unwrap v2 wrapper to the bare sample list
                # (per F2 SSOT migration: evolve_dataset now writes wrapped).
                after_first = load_verified_dataset(output_path)
                # Within a single run, the 3 identical evolved quads collapse to 1.
                self.assertEqual(len(after_first), 1)

                # Re-running appends nothing new (cross-run dedup against the loaded output)
                # and now exits nonzero so operators do not treat a zero-yield run as success.
                with self.assertRaises(SystemExit) as cm:
                    self._run_evolve()
                self.assertEqual(cm.exception.code, 1)
                after_second = load_verified_dataset(output_path)
                self.assertEqual(len(after_second), 1)
            finally:
                os.chdir(prev_cwd)

    def test_zero_yield_run_exits_nonzero_without_publishing_empty_artifact(self):
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                input_path = "strict_c_pipeline/data/verified/dataset.json"
                output_path = "strict_c_pipeline/data/verified/evolved_dataset.json"
                os.makedirs(os.path.dirname(input_path), exist_ok=True)
                with open(input_path, "w") as f:
                    json.dump([
                        {"quadruplet": {"topic": "t", "code": "int f(void){return 0;}"}}
                    ], f)

                with mock.patch.object(evolve_dataset, "TeacherModel", return_value=object()), \
                     mock.patch.object(evolve_dataset, "VerificationEngine", return_value=object()), \
                     mock.patch.object(evolve_dataset, "PipelineOrchestrator", _RejectingOrchestrator), \
                     self.assertRaises(SystemExit) as cm:
                    asyncio.run(evolve_dataset.main())

                self.assertEqual(cm.exception.code, 1)
                self.assertFalse(os.path.exists(output_path))
            finally:
                os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()

import asyncio
import json
import os
import tempfile
import unittest
from unittest import mock

import evolve_dataset


class _RejectingOrchestrator:
    seen_descriptor = None

    def __init__(self, generator, verifier, concurrency_limit=5, judge_descriptor=None):
        type(self).seen_descriptor = judge_descriptor

    async def evolve_and_verify(self, sample):
        return {
            "sample": dict(sample),
            "verification": {"success": False, "errors": ["rejected"]},
        }

    def log_yield(self, results, context=""):
        return None


class TestEnglishEvolveDataset(unittest.TestCase):
    def test_zero_yield_run_exits_nonzero_without_publishing_empty_artifact(self):
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                input_path = "english_meaning_pipeline/data/verified/dataset.json"
                output_path = "english_meaning_pipeline/data/verified/evolved_dataset.json"
                os.makedirs(os.path.dirname(input_path), exist_ok=True)
                descriptor_path = os.path.join(tmp, "descriptor.json")
                with open(descriptor_path, "w", encoding="utf-8") as f:
                    json.dump({"fixture": "reviewed-descriptor"}, f)
                with open(input_path, "w", encoding="utf-8") as f:
                    json.dump([
                        {
                            "sample": {
                                "instruction": "Determine whether A entails B.",
                                "thought": "By modus ponens in first-order logic.",
                                "response": "A entails B.",
                            }
                        }
                    ], f)

                with mock.patch.dict(os.environ, {
                    "OPENAI_API_KEY": "sk-test",
                    "ENGLISH_ALLOW_SELF_GRADING": "1",
                    "ENGLISH_BASE_URL": "http://judge.test",
                    "ENGLISH_JUDGE_DESCRIPTOR": descriptor_path,
                }), \
                     mock.patch.object(evolve_dataset, "TeacherModel", return_value=object()), \
                     mock.patch.object(evolve_dataset, "VerificationEngine", return_value=object()), \
                     mock.patch.object(evolve_dataset, "PipelineOrchestrator", _RejectingOrchestrator), \
                     self.assertRaises(SystemExit) as cm:
                    asyncio.run(evolve_dataset.main())

                self.assertEqual(cm.exception.code, 1)
                self.assertEqual(_RejectingOrchestrator.seen_descriptor,
                                 {"fixture": "reviewed-descriptor"})
                self.assertFalse(os.path.exists(output_path))
            finally:
                os.chdir(prev_cwd)

    def test_missing_api_key_fails_before_clients_or_data_work(self):
        with mock.patch.dict(os.environ, {
            "ENGLISH_BASE_URL": "http://judge.test",
        }, clear=True), \
             mock.patch.object(evolve_dataset, "TeacherModel") as teacher, \
             mock.patch.object(evolve_dataset, "VerificationEngine") as verifier, \
             mock.patch.object(evolve_dataset, "load_existing_dataset") as load_data, \
             self.assertRaises(SystemExit) as cm:
            asyncio.run(evolve_dataset.main())

        self.assertEqual(cm.exception.code, 1)
        teacher.assert_not_called()
        verifier.assert_not_called()
        load_data.assert_not_called()


if __name__ == "__main__":
    unittest.main()

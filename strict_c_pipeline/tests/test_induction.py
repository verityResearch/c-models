import unittest
import asyncio
from unittest.mock import patch
from src.generation.induction import Case2CodeGenerator
from src.generation.teacher import TeacherModel
from tests.test_teacher import make_cm


class TestInduction(unittest.TestCase):
    def setUp(self):
        self.teacher = TeacherModel(api_key="test")
        self.generator = Case2CodeGenerator(self.teacher)

    @patch('aiohttp.ClientSession.post')
    async def async_test_inductive_generation(self, mock_post):
        # Two sequential /prompt calls: step 1 returns cases, step 2 returns the quadruplet.
        mock_post.side_effect = [
            make_cm({"output": {"cases": [{"input": "A", "expected_output": "B"}]}}),
            make_cm({"output": {"instruction": "task", "reasoning": "logic",
                                "code": "code", "testbench": "test"}}),
        ]

        result = await self.generator.generate_inductive_sample("Pointers")
        self.assertEqual(result["topic"], "Pointers")
        self.assertEqual(result["code"], "code")
        # The generated cases are threaded through, not discarded.
        self.assertEqual(result["induced_from_cases"], [{"input": "A", "expected_output": "B"}])

    def test_inductive_generation(self):
        asyncio.run(self.async_test_inductive_generation())


if __name__ == '__main__':
    unittest.main()

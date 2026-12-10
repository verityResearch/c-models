import unittest
import asyncio
from unittest.mock import patch
from src.generation.teacher import TeacherModel
from tests.test_verification import make_cm


class TestTeacherModel(unittest.TestCase):
    def setUp(self):
        self.teacher = TeacherModel(api_key="test_key", base_url="http://unused")

    @patch('aiohttp.ClientSession.post')
    def test_generate_sample_success(self, mock_post):
        # Production /prompt contract returns the validated candidate under "output".
        mock_post.return_value = make_cm({
            "output": {"instruction": "task", "thought": "logic", "response": "answer"}
        })

        result = asyncio.run(self.teacher.generate_sample("Logic"))
        self.assertTrue(mock_post.called)
        self.assertEqual(result["topic"], "Logic")
        self.assertEqual(result["instruction"], "task")
        self.assertEqual(result["thought"], "logic")
        self.assertEqual(result["response"], "answer")

    def test_default_max_tokens_in_payload(self):
        # Regression (sp Pass-25 LOW-1): the payload must carry the configurable
        # per-teacher cap, and the default must preserve the prior hardcoded 2000.
        self.assertEqual(self.teacher.max_tokens, 2000)

        @patch('aiohttp.ClientSession.post')
        def _exercise(mock_post):
            mock_post.return_value = make_cm({
                "output": {"instruction": "t", "thought": "l", "response": "a"}
            })
            asyncio.run(self.teacher.generate_sample("Logic"))
            self.assertEqual(mock_post.call_args.kwargs["json"]["maxTokens"], 2000)

        _exercise()

    def test_custom_max_tokens_in_payload(self):
        # Regression (sp Pass-25 LOW-1): TeacherModel(max_tokens=N) puts N in the payload.
        teacher = TeacherModel(api_key="test_key", base_url="http://unused", max_tokens=16384)
        self.assertEqual(teacher.max_tokens, 16384)

        @patch('aiohttp.ClientSession.post')
        def _exercise(mock_post):
            mock_post.return_value = make_cm({
                "output": {"instruction": "t", "thought": "l", "response": "a"}
            })
            asyncio.run(teacher.generate_sample("Logic"))
            self.assertEqual(mock_post.call_args.kwargs["json"]["maxTokens"], 16384)

        _exercise()


if __name__ == '__main__':
    unittest.main()

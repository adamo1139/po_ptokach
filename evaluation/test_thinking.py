import io
import json
import unittest
from unittest.mock import patch

from evaluation.thinking import generate


class ThinkingTest(unittest.TestCase):
    def completion(self, text, finish="stop"):
        response = {
            "choices": [dict(text=text, finish_reason=finish)],
            "usage": {"completion_tokens": 9},
        }
        with patch(
            "evaluation.thinking.urlopen",
            return_value=io.BytesIO(json.dumps(response).encode()),
        ) as send:
            result = generate("http://localhost/v1", "test", [124894, 1], 24000)
            payload = json.loads(send.call_args.args[0].data)
            self.assertFalse(payload["add_special_tokens"])
            self.assertFalse(payload["skip_special_tokens"])
            self.assertEqual(payload["prompt"], [124894, 1])
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["max_tokens"], 24000)
            self.assertEqual(payload["repetition_penalty"], 1.05)
            return result

    def test_only_final_answer(self):
        result = self.completion("A or B?</think>\n\nB")
        self.assertEqual(result["response"], "B")
        self.assertNotIn("A or B?", json.dumps(result))

    def test_missing_reasoning_or_answer(self):
        for text in [
            "A",
            "</think>A",
            "<think> </think>A",
            "reason</think>",
            "reason</think><think>A",
        ]:
            self.assertEqual(self.completion(text)["response"], "")

    def test_truncation(self):
        result = self.completion("still thinking", "length")
        self.assertEqual(result["finish"], "length")
        self.assertFalse(result["reasoning_closed"])
        self.assertEqual(result["response"], "")

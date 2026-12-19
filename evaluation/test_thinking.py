import hashlib
import io
import json
import unittest
from unittest.mock import patch

from evaluation.thinking import generate, gpqa_rows


class ThinkingTest(unittest.TestCase):
    def test_gpqa_csv(self):
        header = "Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\n"
        data = (
            header
            + "".join(f'"Question, {i}",yes,no,never,maybe\n' for i in range(198))
        ).encode()
        with patch("evaluation.thinking.urlopen", return_value=io.BytesIO(data)):
            rows, digest = gpqa_rows()
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        self.assertEqual(len(rows), 198)
        for row in rows:
            self.assertIn(row["gold"] + ". yes", row["prompt"])
        with patch(
            "evaluation.thinking.urlopen", return_value=io.BytesIO(header.encode())
        ):
            with self.assertRaises(ValueError):
                gpqa_rows()

    def completion(self, text, finish="stop", task="ifeval"):
        response = {
            "choices": [dict(text=text, finish_reason=finish)],
            "usage": {"completion_tokens": 9},
        }
        with patch(
            "evaluation.thinking.urlopen",
            return_value=io.BytesIO(json.dumps(response).encode()),
        ) as send:
            result = generate("http://localhost/v1", "test", [124894, 1], 24000, task)
            payload = json.loads(send.call_args.args[0].data)
            self.assertFalse(payload["add_special_tokens"])
            self.assertFalse(payload["skip_special_tokens"])
            self.assertEqual(payload["prompt"], [124894, 1])
            expected = (0.1, 50, 1.0, 1.1) if task == "ifeval" else (1.0, 20, 0.95, 1.0)
            self.assertEqual(
                tuple(
                    payload[k]
                    for k in ("temperature", "top_k", "top_p", "repetition_penalty")
                ),
                expected,
            )
            self.assertEqual(payload["max_tokens"], 24000)
            return result

    def test_gpqa_sampling(self):
        self.completion("reason</think>B", task="gpqa")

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

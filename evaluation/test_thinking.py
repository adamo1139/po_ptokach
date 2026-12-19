import hashlib
import io
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from evaluation.thinking import generate, gpqa_rows, gpqa_choice, rescore_gpqa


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

    def test_gpqa_choice(self):
        prompt = "Q\n\nA. first\nB. second\nC. third\nD. fourth\n\nSelect one."
        for answer in [
            "A",
            "A. first",
            "Correct answer: A",
            "**Answer: A**",
            "Answer: **A**",
            "**Answer:** A",
            "The correct answer is A.",
            "<answer>A</answer>",
            r"\boxed{A}",
            "A.",
        ]:
            self.assertEqual(gpqa_choice(answer, prompt), "A")
            if answer != "A. first":
                self.assertEqual(gpqa_choice("Explanation\n\n" + answer, prompt), "A")
        for answer in [
            "",
            "A or B",
            "A. first\nB. second",
            "B. wrong",
            "a sentence ending in A",
            "Answer: C or D",
        ]:
            self.assertIsNone(gpqa_choice(answer, prompt))

    def test_rescore(self):
        prompt = "Q\u2028part two\u2029part three\u0085end"
        with (
            TemporaryDirectory() as d,
            patch(
                "evaluation.thinking.gpqa_rows",
                return_value=([dict(prompt=prompt, gold="B")], "hash"),
            ),
        ):
            run = Path(d)
            (run / "settings.json").write_text(
                json.dumps(dict(task="gpqa", dataset_sha256="hash"))
            )
            record = dict(index=0, prompt=prompt, response="Answer: B")
            (run / "answers.jsonl").write_text(
                json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            report = rescore_gpqa(run)
            self.assertEqual(report["accuracy"], 1)
            self.assertEqual(report["strict_accuracy"], 0)
            record["prompt"] = "changed"
            (run / "answers.jsonl").write_text(
                json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                rescore_gpqa(run)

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
            expected = (0.7, 40, 0.95, 1.05)
            self.assertEqual(
                tuple(
                    payload[k]
                    for k in ("temperature", "top_k", "top_p", "repetition_penalty")
                ),
                expected,
            )
            self.assertEqual(payload["max_tokens"], 24000)
            return result

    def test_gpqa_budget(self):
        data = {
            "choices": [{"text": "private</think>B", "finish_reason": "stop"}],
            "usage": {"completion_tokens": 12},
        }
        with patch(
            "evaluation.thinking.urlopen",
            return_value=io.BytesIO(json.dumps(data).encode()),
        ) as send:
            result = generate("http://localhost/v1", "test", [124901], 65536, 64511)
        payload = json.loads(send.call_args.args[0].data)
        self.assertEqual(payload["thinking_token_budget"], 64511)
        self.assertEqual(payload["max_tokens"], 65536)
        self.assertEqual(result["response"], "B")
        self.assertNotIn("private", json.dumps(result))

    def test_shared_sampling(self):
        self.completion("reason</think>B")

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
        self.assertNotIn("still thinking", json.dumps(result))

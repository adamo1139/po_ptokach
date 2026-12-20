import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from audit_ftpo_signal import margins, resume, stats, summarize, sample_split
from train_ftpo import loss_for_rows


class SignalTest(unittest.TestCase):
    def test_baseline_matches_trainer(self):
        rows = [dict(chosen=0, rejected=[1, 2, 3, 4]), dict(chosen=0, rejected=[1])]
        logits = torch.tensor(
            [[3, 4, 3, 2, 1, 0], [4, 1, 0, 0, 0, 0]], dtype=torch.bfloat16
        )
        values = margins(logits, rows)
        self.assertEqual(values, [[-1, 0, 1, 2], [3]])
        loss, win = loss_for_rows(logits.float(), logits.float(), rows)
        result = stats(values)
        self.assertAlmostEqual(result["preference_loss"], loss.item() / 2, places=6)
        self.assertAlmostEqual(result["win"], win.item() / 2)
        self.assertEqual(result["satisfied"], 0.625)
        self.assertEqual(result["active_records"], 1)
        self.assertEqual(result["active_comparisons"], 4)
        self.assertEqual(result["ties"], 1)
        self.assertEqual(result["hard_negatives"], 1)

    def test_exact_margin_has_zero_loss_but_gradient(self):
        x = torch.tensor([[2.0, 0.0, 0.0]], requires_grad=True)
        loss, _ = loss_for_rows(x, x.detach(), [dict(chosen=0, rejected=[1])])
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertLess(x.grad[0, 0].item(), 0.0)
        result = stats([[2.0]])
        self.assertEqual(result["active"], 1.0)
        self.assertEqual(result["satisfied"], 1.0)
        self.assertEqual(result["positive_loss"], 0.0)

    def test_sample(self):
        rows = [
            dict(
                kind=("close", "answer", "continue")[i % 3],
                reasoning_tokens=(200, 9000)[i % 2],
            )
            for i in range(77018)
        ]
        indices = list(range(len(rows)))
        train = sample_split(rows, indices[:75018], 5, 3407)
        held = sample_split(rows, indices[75018:], 5, 3407)
        self.assertEqual(len(set(train)), 3751)
        self.assertEqual(len(set(held)), 100)
        self.assertTrue(set(train).isdisjoint(held))
        self.assertEqual(train, sample_split(rows, indices[:75018], 5, 3407))
        self.assertEqual(sample_split(rows, held, 100, 3407), held)
        self.assertIn(
            sum(
                rows[i]["kind"] == "close" and rows[i]["reasoning_tokens"] == 9000
                for i in train
            ),
            (625, 626),
        )

    def test_bins(self):
        rows = [dict(kind="close", reasoning_tokens=n) for n in (511, 512, 8192, 32768)]
        report = summarize(rows, [[0], [1], [2], [3]], [1, 3])
        self.assertEqual(report["all"]["records"], 2)
        self.assertEqual(report["close/512-2047"]["active_records"], 1)
        self.assertEqual(report["close/16384-32768"]["active_records"], 0)
        self.assertNotIn("all/0-511", report)

    def test_resume(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "scores"
            rows = [dict(rejected=[2]), dict(rejected=[3, 4])]
            p.write_text("[1,[3,4]]\n[0,[")
            self.assertEqual(resume(p, [1, 0], rows), 1)
            self.assertEqual(p.read_text(), "[1,[3,4]]\n")
            with self.assertRaises(ValueError):
                resume(p, [0, 1], rows)

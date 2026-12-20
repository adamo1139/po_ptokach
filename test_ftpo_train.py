import unittest
from unittest.mock import Mock
import numpy as np
import torch

from ftpo_english import classify, EN
from train_ftpo import batches, microbatches, Policy, loss_for_rows
from test_model import tiny


class EnglishTest(unittest.TestCase):
    def test_language(self):
        m = Mock()
        text = "<|im_start|>user\nTell me the time now.<|im_end|><|im_start|>assistant\n<think>We should check the time first.</think>It is late at night."
        m.predict.return_value = ([[EN]] * 3, [[0.9]] * 3)
        self.assertEqual(classify(text, m), "english")
        self.assertEqual(len(m.predict.call_args.args[0]), 3)
        self.assertEqual(classify(text + " 你好", m), "non_english_script")
        m.predict.return_value = ([[EN], ["__label__pol_Latn"], [EN]], [[1.0]] * 3)
        self.assertEqual(classify(text, m), "non_english_or_mixed")
        m.predict.return_value = ([[EN]] * 3, [[0.9], [0.3], [0.99]])
        self.assertEqual(classify(text, m), "low_confidence")

    def test_whole_turn_detection(self):
        model = Mock()
        trace = " ".join(["Use the formula for velocity"] * 400)
        question = "Calculate velocity given distance and time"
        answer = "The velocity is ten meters per second"
        text = (
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>{trace}</think>{answer}<|im_end|>"
        )
        model.predict.return_value = ([[EN]] * 3, [[0.95]] * 3)
        self.assertEqual(classify(text, model), "english")
        model.predict.assert_called_once_with([question, trace, answer])
        model.predict.reset_mock()
        for marker in (question, trace, answer):
            self.assertEqual(
                classify(text.replace(marker, marker + " 数据"), model),
                "non_english_script",
            )
        model.predict.assert_not_called()

    def test_no_padding_or_oversampling(self):
        ids = list(range(129))
        rows = [dict(prefix_length=n) for n in [200, 24000, 3000] * 43]
        seen = []
        for rank in range(8):
            for group, n in batches(ids, 8, rank):
                self.assertEqual(n, 43)
                for pack in microbatches(group, rows):
                    self.assertTrue(
                        len(pack) == 1
                        or sum(rows[i]["prefix_length"] for i in pack) <= 16384
                    )
                    seen.extend(pack)
        self.assertEqual(sorted(seen), ids)

    def test_reference_and_gradients(self):
        model = tiny()
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        policy = Policy(model)
        x = [np.array([2, 4, 5, 6, 9]), np.array([2, 3, 7])]
        ref = policy.reference(x)
        scores = policy(x)
        torch.testing.assert_close(ref, scores)
        records = [dict(chosen=2, rejected=[3, 4, 5, 6]), dict(chosen=9, rejected=[7])]
        loss, _ = loss_for_rows(scores, ref, records)
        opt = torch.optim.AdamW(policy.parameters(), lr=0.002)
        loss.backward()
        self.assertTrue(
            any(m.b.weight.grad.abs().sum() > 0 for _, _, m in policy.adapters)
        )
        opt.step()
        torch.testing.assert_close(policy.reference(x), ref)
        self.assertFalse(torch.allclose(policy(x), ref))

    def test_weight_per_record(self):
        scores = torch.zeros(2, 20, requires_grad=True)
        loss, _ = loss_for_rows(
            scores,
            scores.detach(),
            [dict(chosen=1, rejected=[2]), dict(chosen=1, rejected=[2, 3, 4, 5])],
        )
        loss.backward()
        self.assertLess(scores.grad[0, 1], 0)
        self.assertGreater(scores.grad[1, 2], 0)
        torch.testing.assert_close(scores.grad[0, 1], scores.grad[1, 1])

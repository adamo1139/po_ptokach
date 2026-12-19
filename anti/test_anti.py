import unittest
import io
import json
from unittest.mock import patch
from unittest.mock import Mock
import torch
from transformers import Lfm3Config, Lfm3ForCausalLM
from anti.fit import attach, merge, ftpo, alternatives
from anti.collect import prompts, sample


class AntiTest(unittest.TestCase):
    def test_sampling(self):
        for fit, temp in [(True, 0.1), (False, 0.7)]:
            data = {"choices": [{"token_ids": [1, 2], "finish_reason": "stop"}]}
            with patch(
                "anti.collect.urlopen",
                return_value=io.BytesIO(json.dumps(data).encode()),
            ) as send:
                self.assertEqual(
                    sample("http://localhost/v1", "test", [3], fit, 42),
                    ([1, 2], "stop"),
                )
                body = json.loads(send.call_args.args[0].data)
                self.assertEqual(body["temperature"], temp)
                self.assertEqual(body["max_tokens"], 4000 if fit else 20000)
                self.assertTrue(body["return_token_ids"])
                self.assertNotIn("thinking_token_budget", body)

    def test_prompts(self):
        tok = Mock()
        tok.apply_chat_template.return_value = "test<think>"
        tok.encode.side_effect = [[1], [2]]
        rows = [
            dict(source=s, conversations=[dict(value=x, **{"from": "human"})])
            for s, x in [("gpqa", "Q"), ("train", "X"), ("train", "X"), ("train", "Y")]
        ]
        self.assertEqual(list(prompts(rows, tok, 1)), [[2]])

    def test_ftpo_direction(self):
        ref = torch.zeros(32)
        ref[2] = 4
        ref[3] = 3
        good = alternatives(ref, 2, [0])
        self.assertNotIn(2, good)
        self.assertNotIn(0, good)
        x = ref.clone().requires_grad_()
        loss, _ = ftpo(x, ref, 2, good)
        loss.backward()
        self.assertGreater(x.grad[2], 0)
        self.assertLess(x.grad[3], 0)

    def test_lfm3_step(self):
        config = Lfm3Config(
            vocab_size=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["conv", "full_attention"],
        )
        model = Lfm3ForCausalLM(config)
        ids = torch.tensor([[1, 2, 3, 4]])

        def run():
            return model(ids, use_cache=False, logits_to_keep=1).logits[0, -1]

        ref = run().detach()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        adapters = attach(model)
        self.assertEqual(len(adapters), 10)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=0.001
        )
        loss, _ = ftpo(run(), ref, 4, [2, 3])
        loss.backward()
        opt.step()
        for _, _, m in adapters:
            m.enabled = False
        torch.testing.assert_close(run(), ref)
        for _, _, m in adapters:
            m.enabled = True
        after = run().detach()
        self.assertFalse(torch.allclose(after, ref))
        merge(adapters)
        torch.testing.assert_close(after, run())

import unittest

import torch
from transformers import Lfm3ForCausalLM, Lfm3Config, GenerationConfig
from train_oprd import (
    Policy,
    ResponseMSE,
    batches,
    eligible,
    objective_weight,
    rollout,
    states,
    trim,
    SAMPLING,
)


class OPRDTests(unittest.TestCase):
    def test_all_positions_and_gradients(self):
        for size in (1, 513, 2337):
            x = torch.zeros(size, 4, requires_grad=True)
            y = torch.ones_like(x, requires_grad=True)
            with torch.no_grad():
                y[0] = 10
            loss = ResponseMSE.apply(x, y)
            torch.testing.assert_close(loss, torch.nn.functional.mse_loss(x, y))
            loss.backward()
            torch.testing.assert_close(
                x.grad, 2 * (x.detach() - y.detach()) / x.numel()
            )
            self.assertIsNone(y.grad)

    def test_rollout_boundaries(self):
        self.assertEqual(trim([10, 11, 2, 0, 0], {2}), ([10, 11, 2], True))
        self.assertEqual(trim([10, 11], {2}), ([10, 11], False))

    def test_no_partial_chains_or_padding(self):
        rows = [("pl", 0, 1, 2), ("pl", 0, 3, 2), ("pl", 1, 1, 1), ("en", 0, 1, 1)]
        keep, counts = eligible(rows, [3, 400, 2, 4], 10)
        self.assertEqual(keep, rows[2:])
        self.assertEqual(counts, {"pl": 1, "en": 1})
        order = list(range(65))
        got = [
            i
            for rank in range(8)
            for local, _ in batches(order, 32, 8, rank, 42)
            for i in local
        ]
        self.assertEqual(sorted(got), order)

    def test_weighted_ddp_matches_conversation_objective(self):
        # Deliberately unequal numbers of turns and conversations per language.
        rows = [
            ("en", 0, 1, 1),
            ("en", 1, 1, 2),
            ("en", 1, 3, 2),
            ("pl", 0, 1, 3),
            ("pl", 0, 3, 3),
            ("pl", 0, 5, 3),
        ]
        counts = {"en": 2, "pl": 1}
        lengths = dict(zip(rows, [90, 20, 10, 5, 1, 1], strict=True))
        x = torch.tensor(0.5, requires_grad=True)
        losses = {r: (x - i) ** 2 for i, r in enumerate(rows)}
        a, b, c, d, e, f = losses.values()
        expected = ((a + (b + c) / 2) / 2 + (d + e + f) / 3) / 2
        for world in (1, 2, 4):
            got = []
            gradients = []
            for rank in range(world):
                local, n = next(batches(rows, 6, world, rank, 42, lengths))
                self.assertTrue(local)
                got.extend(local)
                objective = (
                    sum(losses[r] * objective_weight(r, counts, n) for r in local)
                    * world
                    / n
                )
                gradients.append(
                    torch.autograd.grad(objective, x, retain_graph=True)[0]
                )
            self.assertCountEqual(got, rows)
            torch.testing.assert_close(
                torch.stack(gradients).mean(),
                torch.autograd.grad(expected, x, retain_graph=True)[0],
            )

    def test_balancing_keeps_global_batch_and_spreads_long_prompts(self):
        rows = list(range(32))
        lengths = dict.fromkeys(rows, 1)
        for group, _ in batches(rows, 32, 8, 0, 42):
            for i in group:
                lengths[i] = 100
        groups = [next(batches(rows, 32, 8, r, 42, lengths))[0] for r in range(8)]
        self.assertCountEqual(sum(groups, []), rows)
        self.assertEqual(max(sum(lengths[i] for i in g) for g in groups), 103)

    def test_tiny_lfm3_on_policy_update(self):
        torch.manual_seed(7)
        cfg = Lfm3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["conv", "full_attention", "sliding_attention"],
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        student = Lfm3ForCausalLM(cfg)
        teacher = Lfm3ForCausalLM(cfg).eval().requires_grad_(False)
        student.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        policy = Policy(student)
        opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
        gen = GenerationConfig(
            do_sample=True,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=2,
            max_new_tokens=5,
            **SAMPLING,
        )
        for _ in range(2):
            out = rollout(student, [[1, 4], [1, 8, 7]], gen, "cpu")
            policy.train()
            ids = torch.tensor([[1, 4] + out[0][0]])
            targets = states(teacher, ids, 2)
            self.assertEqual(len(targets), 3)
            self.assertTrue(all(x.shape == (ids.size(1) - 2, 32) for x in targets))
            opt.zero_grad()
            loss = policy(ids, 2, targets)
            loss.backward()
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            self.assertTrue(
                all(p.grad is not None for p in student.parameters() if p.requires_grad)
            )
            # Compare the checkpointed path with an ordinary full-precision
            # stack of per-layer squared errors on the identical trajectory.
            params = [p for p in student.parameters() if p.requires_grad]
            student.eval()
            outputs = states(student, ids, 2)
            dense = (torch.stack(outputs) - torch.stack(targets)).square().mean()
            torch.testing.assert_close(loss, dense)
            for p, ref in zip(params, torch.autograd.grad(dense, params), strict=True):
                torch.testing.assert_close(p.grad, ref, rtol=1e-4, atol=1e-5)
            opt.step()
            self.assertTrue(
                any(m.b.weight.count_nonzero() for _, _, m in policy.adapters)
            )

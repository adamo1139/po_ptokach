import os
import unittest
import torch
from torch.nn import functional as F
from test_model import tiny, sample
from muloco import Local
from network import backward, configure_model, forward


def summed_ce(weight, x, labels):
    return F.cross_entropy(F.linear(x, weight), labels, reduction="sum")


class FastPath(unittest.TestCase):
    def test_prebuilt_fa2_packing(self):
        from unittest.mock import Mock

        model = Mock(device=torch.device("cpu"), _packed_triton=True)
        model.model.return_value.last_hidden_state = torch.zeros(1, 7, 32)
        for backend in ("flash_attention_2", "kernels-community/flash-attn2"):
            model.config._attn_implementation = backend
            forward(model, sample())
            kwargs = model.model.call_args.kwargs
            for key in ("cu_seq_lens_q", "cu_seq_lens_k"):
                self.assertEqual(kwargs[key].tolist(), [0, 4, 7])
            self.assertEqual(kwargs["max_length_q"], 4)
            self.assertEqual(kwargs["max_length_k"], 4)

    def test_split_backward(self):
        a, b = tiny(), tiny(isolate=False)
        configure_model(b, triton_conv=False, liger=False, compile_backend="eager")
        batch = sample()
        expected = backward(a, batch, 7, loss_fn=summed_ce)
        total = 0
        for sl in (slice(0, 4), slice(4, 7)):
            part = {k: v[:, sl] for k, v in batch.items()}
            part["seq_idx"] = torch.zeros_like(part["seq_idx"])
            total += backward(b, part, 7, loss_fn=summed_ce, offload=sl.start == 0)
        torch.testing.assert_close(total, expected)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)

    def test_muon(self):
        a, b = tiny().bfloat16(), tiny().bfloat16()
        baseline = Local(a)
        batched = Local(b, batch_size=4, fused_adam=True)
        self.assertTrue(any(len(g) > 1 for g in batched.groups))
        for _ in range(2):
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                p.grad = torch.randn_like(p)
                q.grad = p.grad.clone()
            baseline.step(4e-5)
            batched.step(4e-5)
            for x, y in zip(baseline.momentum, batched.momentum, strict=True):
                torch.testing.assert_close(x, y)
            for x, y, r, s in zip(
                baseline.matrices,
                batched.matrices,
                baseline.low,
                batched.low,
                strict=True,
            ):
                torch.testing.assert_close(
                    x.float() + r, y.float() + s, atol=2e-6, rtol=0.0
                )
            for x, y in zip(baseline.master, batched.master, strict=True):
                torch.testing.assert_close(x, y, atol=2e-6, rtol=0.0)

    def test_compiled_checkpoint_and_weighted_loss(self):
        a, b = tiny(), tiny(isolate=False)
        configure_model(
            b, triton_conv=False, liger=False, compile_backend="eager", keep_layers=1
        )
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        self.assertTrue(b.model.layers[0].gradient_checkpointing)
        self.assertFalse(b.model.layers[-1].gradient_checkpointing)
        batch = sample()
        batch["weights"][0, 0] = 0.2
        expected = backward(a, batch, 14)
        actual = backward(b, batch, 14, loss_fn=summed_ce)
        torch.testing.assert_close(actual, expected)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)

    @unittest.skipUnless(
        os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available(),
        "needs Triton interpreter or CUDA",
    )
    def test_conv(self):
        from short_conv import PackedConv

        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        x = torch.randn(47, 70, device=device, requires_grad=True)
        w = torch.randn(70, 7, device=device, requires_grad=True)
        seq = torch.arange(47, device=device, dtype=torch.int32) // 11
        y = PackedConv.apply(x, w, seq)
        ref = torch.cat(
            [
                F.conv1d(a.T, w[:, None], groups=70, padding=6)[:, : len(a)].T
                for a in x.split(11)
            ]
        )
        torch.testing.assert_close(y, ref)
        dy = torch.randn_like(y)
        for a, b in zip(
            torch.autograd.grad(y, (x, w), dy), torch.autograd.grad(ref, (x, w), dy)
        ):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        model = tiny(isolate=False).to(device)
        configure_model(model, liger=False, compile_blocks=False)
        reference = tiny().to(device)
        torch.testing.assert_close(
            forward(model, sample()), forward(reference, sample())
        )
        backward(model, sample(), 7)
        backward(reference, sample(), 7)
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU for Liger")
    def test_liger(self):
        from network import fused_loss

        model = tiny(isolate=False).cuda().bfloat16()
        ref = tiny().cuda().bfloat16()
        configure_model(model)
        batch = sample()
        batch["weights"][0, 0] = 0.2
        # Start FP32 from the same rounded weights as both BF16 paths.
        oracle = tiny().cuda().bfloat16().float()
        expected = backward(oracle, batch, 7)
        backward(ref, batch, 7)
        result = backward(model, batch, 7, loss_fn=fused_loss())
        torch.testing.assert_close(result, expected, rtol=0.02, atol=0.01)
        baseline = dict(ref.named_parameters())
        target = dict(oracle.named_parameters())
        actual = dict(model.named_parameters())
        self.assertEqual(actual.keys(), target.keys())
        for name, param in actual.items():
            with self.subTest(parameter=name):
                gold = target[name].grad
                eager = (baseline[name].grad.float() - gold).abs()
                error = (param.grad.float() - gold).abs()
                scale = gold.norm().clamp_min(1e-8)
                rel = (error.norm() / scale).item()
                base = (eager.norm() / scale).item()
                self.assertLessEqual(
                    rel,
                    min(0.12, base + 0.03),
                    f"{name}: relative L2 {rel:.3%}, eager {base:.3%}",
                )
                # Keep a pointwise guard for isolated errors near zero.
                excess = error - eager - 0.1 * gold.abs()
                self.assertLessEqual(excess.max().item(), 0.02, name)


class ChunkedMuonTest(unittest.TestCase):
    def test_independent_conv_projections(self):
        from torch.optim import Muon

        for batch_size in (1, 2, 4):
            model = tiny().bfloat16()
            opt = Local(model, batch_size=batch_size)
            fused = model.model.layers[0].conv.in_proj.weight
            idx = next(i for i, p in enumerate(opt.matrices) if p is fused)
            # Compare to three independent PyTorch Muon parameters. The middle
            # branch is deliberately much larger than both neighbours.
            refs = [
                torch.nn.Parameter(x.float().clone()) for x in fused.detach().chunk(3)
            ]
            reference = Muon(
                refs,
                lr=4e-5,
                weight_decay=0.01,
                adjust_lr_fn="match_rms_adamw",
                eps=1e-7,
            )
            for _ in range(2):
                for p in model.parameters():
                    p.grad = torch.zeros_like(p)
                fused.grad.normal_()
                fused.grad.chunk(3)[1].mul_(100)
                for q, g in zip(refs, fused.grad.chunk(3), strict=True):
                    q.grad = g.float()
                opt.step(4e-5)
                reference.step()
                self.assertIsNone(fused.grad)
                actual = fused.float() + opt.low[idx]
                torch.testing.assert_close(actual, torch.cat(refs), atol=2e-6, rtol=0.0)

    def test_changing_one_branch_does_not_change_others(self):
        a, b = tiny().bfloat16(), tiny().bfloat16()
        opts = [Local(m, batch_size=4) for m in (a, b)]
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        b.model.layers[0].conv.in_proj.weight.grad.chunk(3)[1].zero_()
        results = []
        for opt, model in zip(opts, (a, b), strict=True):
            opt.step(4e-5)
            fused = model.model.layers[0].conv.in_proj.weight
            idx = next(i for i, p in enumerate(opt.matrices) if p is fused)
            results.append((fused.float() + opt.low[idx]).chunk(3))
        for i in (0, 2):
            self.assertTrue(torch.equal(results[0][i], results[1][i]))
        self.assertFalse(torch.equal(results[0][1], results[1][1]))

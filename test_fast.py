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
        expected = backward(ref, batch, 7)
        result = backward(model, batch, 7, loss_fn=fused_loss())
        torch.testing.assert_close(result, expected, rtol=0.02, atol=0.01)
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=0.1, atol=0.02)

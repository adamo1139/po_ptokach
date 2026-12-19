import unittest
import torch
from transformers import Lfm3Config, Lfm3ForCausalLM
from network import forward, backward, isolate_convolutions


def tiny(isolate=True):
    torch.manual_seed(1)
    cfg = Lfm3Config(
        hidden_size=32,
        vocab_size=128,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        sliding_window=4,
    )
    cfg._attn_implementation = "eager"
    model = Lfm3ForCausalLM(cfg)
    if isolate:
        isolate_convolutions(model)
    return model


def sample():
    return dict(
        input_ids=torch.tensor([[2, 3, 4, 5, 2, 7, 8]]),
        position_ids=torch.tensor([[0, 1, 2, 3, 0, 1, 2]]),
        seq_idx=torch.tensor([[0, 0, 0, 0, 1, 1, 1]]),
        labels=torch.tensor([[3, 4, 5, 6, 7, 8, 9]]),
        weights=torch.tensor([[1.0, 1.0, 0.05, 1.0, 1.0, 1.0, 1.0]]),
    )


class PackedTest(unittest.TestCase):
    def test_isolation(self):
        model = tiny()
        batch = sample()
        packed = forward(model, batch)
        second = {k: v[:, 4:] for k, v in batch.items()}
        second["seq_idx"] = torch.zeros_like(second["seq_idx"])
        torch.testing.assert_close(packed[4:], forward(model, second))

    def test_loss(self):
        model = tiny()
        batch = sample()
        logits = model.lm_head(forward(model, batch))
        loss = (
            torch.nn.functional.cross_entropy(
                logits, batch["labels"][0], reduction="none"
            )
            * batch["weights"][0]
        ).mean()
        loss.backward()
        reference = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        model.activation_checkpointing_enable()
        actual = backward(model, batch, 7, 3)
        torch.testing.assert_close(actual, loss)
        for p, expected in zip(model.parameters(), reference):
            torch.testing.assert_close(p.grad, expected)

    def test_muon(self):
        from muloco import Local, Outer, nesterov

        model = tiny().bfloat16()
        inner = Local(model)
        outer = Outer(inner, 0, 1)
        initial = outer.snapshot[0].clone()
        backward(model, sample(), 7)
        inner.step(1e-4)
        after = next(outer.chunks()).clone()
        outer.sync()
        self.assertFalse(torch.equal(initial, after))
        torch.testing.assert_close(
            outer.snapshot[0], initial + (after - initial) * 1.12
        )
        restored = Local(model)
        restored.load_state_dict(inner.state_dict())
        for a, b in zip(outer.chunks(), Outer(restored, 0, 1).chunks()):
            torch.testing.assert_close(a, b)
        ref = torch.tensor([1.0])
        v = torch.tensor([0.0])
        nesterov(ref, v, torch.tensor([0.5]), 0.7, 0.6)
        torch.testing.assert_close(ref, torch.tensor([0.44]))


def worker(rank, store, model):
    import torch.distributed as dist
    from muloco import Local, Outer

    dist.init_process_group("threaded", store=store, rank=rank, world_size=2)
    inner = Local(model)
    outer = Outer(inner, rank, 2)
    original = next(outer.chunks()).clone()
    inner.low[0].fill_(rank + 1)
    outer.sync()
    torch.testing.assert_close(
        next(outer.chunks()), original + 1.5 * 1.12, atol=0.0001, rtol=0.0001
    )
    dist.destroy_process_group()


class SyncTest(unittest.TestCase):
    def test_two_workers(self):
        import concurrent.futures
        from torch.testing._internal.distributed import multi_threaded_pg as pg

        store = torch.distributed.HashStore()
        models = [tiny().bfloat16(), tiny().bfloat16()]
        torch._C._distributed_c10d._set_thread_isolation_mode(True)
        pg._install_threaded_pg()
        try:
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                tasks = [pool.submit(worker, i, store, m) for i, m in enumerate(models)]
                for task in tasks:
                    task.result()
        finally:
            pg._uninstall_threaded_pg()
            torch._C._distributed_c10d._set_thread_isolation_mode(False)


class ResumeTest(unittest.TestCase):
    def test_clip_gradients(self):
        from train import clip_gradients

        model = torch.nn.Linear(1, 1)
        model.weight.grad = torch.tensor([[3.0]])
        model.bias.grad = torch.tensor([4.0])
        self.assertEqual(clip_gradients(model).item(), 5)
        torch.testing.assert_close(model.weight.grad, torch.tensor([[1.8]]))
        torch.testing.assert_close(model.bias.grad, torch.tensor([2.4]))
        model.bias.grad.fill_(float("inf"))
        with self.assertRaises(RuntimeError):
            clip_gradients(model)

    def test_independent_adam_rate(self):
        from muloco import Local

        a, b = tiny().bfloat16(), tiny().bfloat16()
        left, right = Local(a), Local(b)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        left.step(4e-5)
        right.step(4e-5, adam_lr=5e-6)
        torch.testing.assert_close(left.matrices, right.matrices)
        torch.testing.assert_close(left.low, right.low)
        self.assertEqual(right.adam.param_groups[0]["lr"], 5e-6)
        self.assertFalse(torch.equal(left.master[0], right.master[0]))

    def test_lr_schedule(self):
        from train import learning_rate
        from packed import schedule

        rates = [learning_rate(step) for step, _, _ in schedule(0)]
        self.assertEqual(len(rates), 2304)
        target = 1.8e-5 * (2_000_000_000 / 2304 / 12_600_000) ** 0.5
        self.assertAlmostEqual(rates[63], target, places=15)
        for step, rate in enumerate(rates[:64], 1):
            self.assertAlmostEqual(rate, step * target / 64, places=14)
        self.assertTrue(all(rate == rates[63] for rate in rates[63:]))

    def test_recovery_average(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import recovery

        model = torch.nn.Linear(8, 4).bfloat16()
        model.weight.data.fill_(2)
        model.bias.data.fill_(6)
        # Simulate a second worker whose parameters are all 4.
        with patch("recovery.dist.reduce", side_effect=lambda x, dst: x.add_(4)):
            saved = recovery.averaged_weights(model, SimpleNamespace(rank=0, world=2))
        self.assertTrue((saved["weight"] == 3).all())
        self.assertTrue((saved["bias"] == 5).all())
        self.assertTrue((model.weight == 2).all())
        self.assertTrue((model.bias == 6).all())

    def test_rolling_weights(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from types import SimpleNamespace
        from muloco import Local, Outer
        import recovery

        self.assertEqual(
            [s for s in range(2305) if recovery.due(s, 0)], list(range(100, 2301, 100))
        )
        self.assertFalse(recovery.due(100, 100))
        model = tiny().bfloat16()
        inner = Local(model)
        outer = Outer(inner, 0, 1)
        backward(model, sample(), 7)
        inner.step(4e-5)
        first = {k: v.clone() for k, v in model.named_parameters()}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / recovery.FILENAME
            run = SimpleNamespace(id="abc")
            recovery.save(path, model, outer, 100, {}, run)
            self.assertEqual(recovery.metadata(path)["wandb_id"], "abc")
            with patch("recovery.save_file", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    recovery.save(path, model, outer, 200, {}, run)
            loaded = tiny().bfloat16()
            self.assertEqual(recovery.load(path, loaded, {}), 100)
            torch.testing.assert_close(
                dict(loaded.named_parameters()), first, atol=0, rtol=0
            )
            with self.assertRaises(ValueError):
                recovery.load(path, loaded, {"other": True})
            recovery.save(path, model, outer, 2200, {}, run)
            self.assertEqual(recovery.load(path, loaded, {}), 2200)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_resume(self):
        import tempfile
        from pathlib import Path
        from train import learning_rate, restore, verify_packing
        from muloco import Local, Outer

        with tempfile.TemporaryDirectory() as init:
            tiny().save_pretrained(init)
            model = Lfm3ForCausalLM.from_pretrained(
                init, dtype=torch.bfloat16, attn_implementation="eager"
            )
        isolate_convolutions(model)
        verify_packing(model)
        local = Local(model)
        outer = Outer(local, 0, 1)
        backward(model, sample(), 7)
        local.step(learning_rate(64))
        outer.sync()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            # Legacy format is read-only.
            model.save_pretrained(folder / "model")
            torch.save(
                dict(
                    step=64,
                    settings={},
                    inner=local.state_dict(),
                    snapshot=outer.snapshot,
                    velocity=outer.velocity,
                    rng=None,
                ),
                folder / "rank-0.pt",
            )
            loaded = Lfm3ForCausalLM.from_pretrained(
                folder / "model", dtype=torch.bfloat16, attn_implementation="eager"
            )
            isolate_convolutions(loaded)
            inner = Local(loaded)
            resumed = Outer(inner, 0, 1)
            start = restore(folder, inner, resumed, {})
            self.assertEqual(start, 64)
            for (name, p), (name2, q) in zip(
                model.named_parameters(), loaded.named_parameters(), strict=True
            ):
                self.assertEqual(name, name2)
                torch.testing.assert_close(p, q, msg=name)
            torch.testing.assert_close(
                forward(model, sample()), forward(loaded, sample()), rtol=0, atol=0
            )
            for m, opt, sync in [(model, local, outer), (loaded, inner, resumed)]:
                m.train()
                backward(m, sample(), 7)
                opt.step(learning_rate(start + 1))
                self.assertEqual(opt.adam.param_groups[0]["lr"], learning_rate(64))
                sync.sync()
            for a, b in zip(outer.chunks(), resumed.chunks(), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


class ExportTest(unittest.TestCase):
    def test_weights_only(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from train import export_weights

        model = tiny().bfloat16()
        model.config.use_cache = False
        tok = Mock()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "1600m"
            tok.save_pretrained.side_effect = OSError("disk full")
            with self.assertRaises(OSError):
                export_weights(folder, model, tok)
            self.assertFalse(folder.exists())
            self.assertFalse(model.config.use_cache)
            tok.save_pretrained.side_effect = lambda path: (
                Path(path) / "tokenizer.json"
            ).touch()
            export_weights(folder, model, tok)
            self.assertFalse(model.config.use_cache)
            self.assertTrue((folder / "tokenizer.json").exists())
            self.assertFalse(list(folder.glob("*.pt")))
            loaded = Lfm3ForCausalLM.from_pretrained(
                folder, dtype=torch.bfloat16, attn_implementation="eager"
            )
            self.assertTrue(loaded.config.use_cache)
            torch.testing.assert_close(model.state_dict(), loaded.state_dict())

    def test_tflops(self):
        from types import SimpleNamespace
        from train import attention_flops, model_tflops, step_estimates

        cfg = SimpleNamespace(
            layer_types=["conv", "full_attention", "sliding_attention"],
            num_attention_heads=4,
            head_dim=8,
            sliding_window=2,
        )
        pos = torch.tensor([[0, 1, 2, 0, 1]])
        self.assertEqual(attention_flops(cfg, pos), 12 * 4 * 8 * (9 + 8))
        self.assertAlmostEqual(model_tflops(320e12, 2), 160.0)
        throughput, tflops = step_estimates(10_000, 1_000_000_000, 20e12, 2)
        self.assertEqual(throughput, 40_000)
        self.assertAlmostEqual(tflops, 320.0)


class TrackingTest(unittest.TestCase):
    def test_tracking(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from train import start_tracking

        with tempfile.TemporaryDirectory() as d, patch("wandb.init") as init:
            folder = Path(d)
            (folder / "wandb_id").write_text("previous")
            self.assertIsNone(start_tracking(1, {}, folder))
            init.assert_not_called()
            start_tracking(0, {}, folder)
            self.assertEqual(init.call_args.kwargs["project"], "loopy pica")
            self.assertEqual(init.call_args.kwargs["id"], "previous")
            self.assertEqual(init.call_args.kwargs["resume"], "allow")
            start_tracking(0, {}, folder, 64)
            self.assertIsNone(init.call_args.kwargs["id"])
            self.assertEqual(init.call_args.kwargs["job_type"], "benchmark")

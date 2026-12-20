"""Synthetic-only tests for continuation sampling, packing and scheduling."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import prepare_continue as fresh
from packed import CONTINUE_SEGMENTS, CONTINUE_EXPORTS, WORKERS, schedule


class ContinuationTest(unittest.TestCase):
    def test_cpu_arrival_after_gpu_work(self):
        from datetime import timedelta
        from train import wait_for_workers

        group = object()
        events = []
        with (
            patch("train.torch.cuda.synchronize", side_effect=lambda: events.append("gpu")),
            patch("train.dist.monitored_barrier",
                  side_effect=lambda **kw: events.append("cpu")) as barrier,
            patch("train.time.monotonic", side_effect=[1000, 1700]),
            patch("builtins.print"),
        ):
            self.assertEqual(wait_for_workers(group, 0, 64, "MuLoCo", 0), 700)
        self.assertEqual(events, ["gpu", "cpu"])
        barrier.assert_called_once_with(
            group=group, timeout=timedelta(hours=1), wait_all_ranks=True
        )

    def test_initial_checkpoint(self):
        from train import initial_checkpoint

        final = (
            "RockTheBoat/loopy-pica-1.7B-2000M",
            "4998d2378d4f4cc51dd75d09223521fca7a94546",
        )
        self.assertEqual((fresh.CONTINUE_MODEL, fresh.CONTINUE_REVISION), final)
        for name, revision in [
            final,
            (
                "RockTheBoat/loopy-pica-1.7B-SFT",
                "f9fc1bb7dddc84a2b929465311a4f86a64b5b002",
            ),
        ]:
            meta = dict(
                model=name,
                tokenizer=name,
                model_revision=revision,
                tokenizer_revision=revision,
            )
            self.assertEqual(initial_checkpoint(meta, True), final)
            with self.assertRaises(ValueError):
                initial_checkpoint(dict(meta, tokenizer_revision="unknown"), True)
            with self.assertRaises(ValueError):
                initial_checkpoint(meta, False)

    def test_schedule(self):
        limits = fresh.windows()
        self.assertEqual(len(limits), 15272)
        self.assertEqual(sum(limits), 500_000_000)
        self.assertEqual(max(limits), 32768)
        total = 0
        saves = []
        from train import CONTINUE_SYNC

        self.assertEqual(CONTINUE_SYNC, 16)
        self.assertEqual(sum(n // CONTINUE_SYNC for _, n, _ in CONTINUE_SEGMENTS), 36)
        for step, _, batch in schedule(0, CONTINUE_SEGMENTS, 32768):
            total += sum(n for _, n in batch) * WORKERS
            if total in CONTINUE_EXPORTS:
                self.assertEqual(step % CONTINUE_SYNC, 0)
                saves.append((step, total))
        self.assertEqual(saves, [(448, 400_000_000), (576, 500_000_000)])

    def test_no_decay(self):
        import torch
        from test_model import tiny
        from muloco import Local
        from train import CONTINUE_WARMUP, DEFAULT_LR, learning_rate

        for step, ratio in [(20, 0.5), (40, 1.0), (576, 1.0)]:
            self.assertEqual(learning_rate(step, DEFAULT_LR, CONTINUE_WARMUP), DEFAULT_LR * ratio)
        for size in (1, 4):
            model = tiny().bfloat16()
            opt = Local(model, batch_size=size, muon_weight_decay=0.0)
            orig = [p.detach().clone() for p in model.parameters()]
            for p in model.parameters():
                p.grad = torch.zeros_like(p)
            opt.step(0.1)
            for before, after in zip(orig, model.parameters(), strict=True):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
            self.assertTrue(all(not low.count_nonzero() for low in opt.low))

    def test_exact_packing(self):
        lengths = [4] * 40 + [6] * 40
        limits = [10] * 20
        plan = fresh.plan(lengths, limits)
        self.assertEqual(plan, fresh.plan(lengths, limits))
        flat = [i for pack in plan for i in pack]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual([sum(lengths[i] for i in pack) for pack in plan], limits)
        self.assertIsNone(fresh.plan([9], [8]))
        with self.assertRaises(ValueError):
            fresh.plan([32769], [32768])

    def test_complete(self):
        tags = (1, 2, 3, 4, 5)
        for n in (32768, 32769):
            ids = np.array([1, 3] + [6] * (n - 6) + [4, 7, 2, 5])
            mask = (ids == 6).astype("u1")
            self.assertEqual(fresh.complete(ids, mask, tags), n == 32768)
            ids[-4] = 6
            self.assertFalse(fresh.complete(ids, mask, tags))
            self.assertFalse(fresh.complete(ids[:-3], mask[:-3], tags))

    def test_synthetic_build(self):
        from transformers import AutoTokenizer
        from prepare import marked_messages, MODEL
        from huggingface_hub.constants import HF_HUB_CACHE

        cache = (
            Path(HF_HUB_CACHE) / ("models--" + MODEL.replace("/", "--")) / "snapshots"
        )
        path = next(
            (
                x
                for x in cache.glob("*")
                if (x / "chat_template.jinja").exists()
                and (x / "tokenizer.json").exists()
            ),
            None,
        )
        if path is None or not Path(".tok-v1").is_dir():
            self.skipTest("Requires local LFM3 tokenizer")
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        engine = fresh.load_engine(path / "tokenizer.json", 2)

        def row(text):
            return dict(
                conversations=[
                    dict(role="user", content=text),
                    dict(
                        role="assistant",
                        content="done",
                        reasoning_content="one plus one",
                    ),
                ]
            )

        old, new = row("old"), row("new")
        a, b = fresh.encode_batch(
            tok, engine, [marked_messages(old), marked_messages(new)]
        )
        n = len(b[0])
        calls = []

        def opener(name):
            calls.append(name)
            return io.BytesIO(
                json.dumps([old, row(" Test" * 33000), new, new]).encode()
            )

        meta = dict(
            sampled_shards=["used"],
            eos=tok.eos_token_id,
            sha256={"tokens.bin": "old"},
            source_revision="test",
        )
        with (
            TemporaryDirectory() as d,
            patch.object(fresh, "BUDGET", n),
            patch.object(fresh, "windows", return_value=[n]),
            patch.object(fresh, "original_hashes", return_value={fresh.digest(a[0])}),
            patch("builtins.print"),
        ):
            root = Path(d)
            fresh.build(
                SimpleNamespace(previous=root, batch_size=4),
                root,
                meta,
                ["used", "fresh"],
                opener,
                tok,
                engine,
            )
            self.assertEqual(calls, ["fresh"])
            result = json.loads((root / "manifest.json").read_text())
            self.assertEqual(result["rejected"], {"duplicate": 2, "oversize": 1})
            self.assertEqual(result["dialogs"], 1)
            np.testing.assert_array_equal(np.fromfile(root / "tokens.bin", "<u4"), b[0])
            np.testing.assert_array_equal(
                np.fromfile(root / "loss_types.bin", "u1"), b[1]
            )

    def test_reader_refuses_partial_dialog(self):
        from packed import Packed

        data = Packed.__new__(Packed)
        data.whole = True
        data.context = 32768
        data.starts = np.array([0, 5, 9], dtype="<u8")
        data.tokens = np.arange(13, dtype="<u4")
        data.meta = {"eos": 99}
        data.loss_types = np.zeros(13, dtype="u1")
        for start, n in ((1, 4), (0, 6), (5, 7), (10, 3)):
            with self.assertRaises(ValueError):
                data.block(start, n, 1)
        self.assertEqual(data.block(5, 8, 1)["input_ids"][0, [0, 4]].tolist(), [99, 99])

    def test_split_packs(self):
        from packed import Packed

        data = Packed.__new__(Packed)
        data.whole = True
        data.starts = np.array([0, 3, 5, 14, 15, 17, 18, 19], dtype="<u8")
        blocks = [(0, 17), (17, 11)]
        self.assertEqual(list(data.microblocks(blocks, 5)),
                         [(0, 5), (5, 9), (14, 3), (17, 2), (19, 9)])
        data.whole = False
        self.assertEqual(list(data.microblocks(blocks, 5)), blocks)

    def test_continuation_loss_weights(self):
        from packed import Packed

        data = Packed.__new__(Packed)
        data.whole = True
        data.context = 32768
        data.meta = {"eos": 99}
        kinds, expected = [], []
        # Two multi-turn dialogs, including both sides of the cutoff.
        offsets = []
        for turns in ((3072, 17), (1024, 1025)):
            offsets.append(len(kinds))
            for n in turns:
                kinds.extend([2, 2, 0] + [1] * n + [0, 0, 0])
                expected.extend(
                    [0.2, 0.2, 1.0]
                    + [0.3] * max(0, n - 1024)
                    + [1.0] * min(n, 1024)
                    + [1.0] * 3
                )
        data.starts = np.array(offsets, dtype="<u8")
        data.tokens = np.arange(len(kinds), dtype="<u4")
        data.loss_types = np.array(kinds, dtype="u1")
        for _, _, weight in CONTINUE_SEGMENTS:
            self.assertEqual(weight, 0.3)
            block = data.block(0, len(kinds), weight)
            np.testing.assert_array_equal(
                block["weights"][0].numpy(), np.array(expected, dtype="f4")
            )
        np.testing.assert_array_equal(data.loss_types, kinds)

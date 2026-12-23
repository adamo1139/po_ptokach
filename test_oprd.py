import unittest
import json
import hashlib
from tempfile import TemporaryDirectory
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from queue import Queue
from unittest.mock import patch
from copy import deepcopy
from muloco import Local
from oprd_pipeline import Stage, ResponseMSE, pipeline, clip_pair, refresh

import torch
from transformers import Lfm3ForCausalLM, Lfm3Config, GenerationConfig
from train_oprd import (
    STUDENT,
    REVISION,
    index_data,
    prefetch,
    batches,
    epoch_batches,
    eligible,
    objective_weight,
    rollout,
    trim,
    SAMPLING,
)


class OPRDTests(unittest.TestCase):
    def test_rollout_sampler(self):
        self.assertEqual(
            SAMPLING,
            dict(temperature=0.7, top_k=40, top_p=0.95, repetition_penalty=1.0),
        )
        self.assertEqual(
            GenerationConfig(do_sample=True, **SAMPLING).repetition_penalty, 1.0
        )

    def test_smoke_limits_complete_chains_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(
                student=STUDENT,
                student_revision=REVISION,
                enable_thinking=True,
                per_source=3,
            )
            for lang in ("en", "pl"):
                row = dict(
                    language=lang,
                    messages=[{"role": "user"}, {"role": "assistant"}] * 2,
                    assistant_indices=[1, 3],
                )
                data = ((json.dumps(row) + "\n") * 3).encode()
                (root / f"{lang}.jsonl").write_bytes(data)
                meta[lang + "_stats"] = {"sha256": hashlib.sha256(data).hexdigest()}
            (root / "manifest.json").write_text(json.dumps(meta))
            self.assertEqual(len(index_data(root)[0]), 12)
            with (root / "en.jsonl").open("ab") as f:
                f.write(b"bad")
            self.assertEqual(len(index_data(root, False, limit=1)[0]), 4)
            with self.assertRaisesRegex(ValueError, "Bad checksum"):
                index_data(root)

    def test_two_english_passes_without_polish_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = "".join(
                json.dumps(
                    dict(
                        language="en",
                        messages=[{"role": "user"}, {"role": "assistant"}] * n,
                        assistant_indices=list(range(1, 2 * n, 2)),
                    )
                )
                + "\n"
                for n in (1, 2, 1, 1, 1, 1, 1, 1, 1)
            ).encode()
            (root / "en.jsonl").write_bytes(data)
            (root / "manifest.json").write_text(
                json.dumps(
                    dict(
                        student=STUDENT,
                        student_revision=REVISION,
                        enable_thinking=True,
                        per_source=9,
                        en_stats={"sha256": hashlib.sha256(data).hexdigest()},
                    )
                )
            )
            rows, _ = index_data(root, languages=("en",))
        rows, counts = eligible(rows, [3] * len(rows), 10)
        self.assertEqual(counts, {"en": 9})
        self.assertAlmostEqual(
            sum(objective_weight(r, counts, len(rows)) for r in rows), len(rows)
        )
        seen = {1: [], 2: []}
        for rank in range(2):
            for epoch, local, n in epoch_batches(
                rows, 6, 2, rank, 42, dict.fromkeys(rows, 3), 2
            ):
                self.assertEqual(n, 5)
                seen[epoch].extend(local)
        for order in seen.values():
            self.assertCountEqual(order, rows)
        self.assertNotEqual(seen[1], seen[2])

    def test_cached_launch(self):
        with TemporaryDirectory() as tmp:
            for name in (
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            ):
                (Path(tmp) / name).touch()
            with patch("huggingface_hub.snapshot_download", return_value=tmp) as fetch:
                prefetch("teacher-revision")
                self.assertEqual(fetch.call_count, 2)
                self.assertTrue(
                    all(c.kwargs["local_files_only"] for c in fetch.call_args_list)
                )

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
        torch.manual_seed(7)
        student = Lfm3ForCausalLM(cfg)
        teacher = Lfm3ForCausalLM(cfg).eval().requires_grad_(False)
        gen = GenerationConfig(
            do_sample=True,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=2,
            max_new_tokens=5,
            **SAMPLING,
        )
        prompts = [[1, 4], [1, 8, 7], [1, 2], [1, 6, 9, 10]]
        out = rollout(student, prompts, gen, "cpu")
        samples = [
            (torch.tensor([p + r]), len(p), float(i + 1))
            for i, (p, (r, _)) in enumerate(zip(prompts, out, strict=True))
        ]

        # Independent dense reference, using the original HF forward and hooks.
        def reference(model, ids, start):
            outputs = []
            hooks = [
                layer.register_forward_hook(
                    lambda m, a, y: outputs.append(y[0, start:])
                )
                for layer in model.model.layers
            ]
            outputs.append(
                model.model(ids, use_cache=False).last_hidden_state[0, start:]
            )
            for hook in hooks:
                hook.remove()
            return torch.stack(outputs)

        ref = deepcopy(student)
        dense = sum(
            (reference(ref, ids, i) - reference(teacher, ids, i)).square().mean() * w
            for ids, i, w in samples
        ) / len(samples)
        dense.backward()
        student.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        stages = [Stage(student, i).train() for i in range(2)]
        targets = [Stage(teacher, i).eval() for i in range(2)]
        self.assertEqual(
            sum(len(list(s.parameters())) for s in stages),
            len(list(student.parameters())),
        )
        # Run the real forward/backward schedule, emulating two devices on CPU.
        wires = [Queue(), Queue()]

        def broadcast(tensor, src, group):
            if group == src:
                wires[src].put(tensor.detach().clone())
            else:
                tensor.copy_(wires[src].get(timeout=8))

        for s in stages:
            s.no_sync = nullcontext
        for budget in (16384, 0, samples[0][0].size(1) + samples[1][0].size(1) - 1):
            student.zero_grad(set_to_none=True)
            with (
                patch("oprd_pipeline.dist.broadcast", broadcast),
                ThreadPoolExecutor(2) as pool,
            ):
                jobs = [
                    pool.submit(
                        pipeline,
                        stages[i],
                        targets[i],
                        samples,
                        1 / len(samples),
                        i,
                        i,
                        budget,
                    )
                    for i in range(2)
                ]
                metrics = sum(job.result() for job in jobs)
            torch.testing.assert_close(metrics[1] / len(samples), dense)
            for p, q in zip(student.parameters(), ref.parameters(), strict=True):
                self.assertIsNotNone(p.grad)
                torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-5)
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_split_cmuon(self):
        from test_model import tiny

        torch.manual_seed(42)
        model = tiny(False).bfloat16()
        baseline = deepcopy(model)
        stages = [Stage(model, i) for i in range(2)]
        for p, q in zip(model.parameters(), baseline.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        opts = [
            Local(s, batch_size=2, fused_adam=True, muon_weight_decay=0) for s in stages
        ]
        self.assertIn(
            id(model.model.embed_tokens.weight), [id(p) for p in opts[0].other]
        )
        with patch("oprd_pipeline.dist.all_reduce"):
            clip_pair(list(model.parameters()), None)
            clip_pair(list(baseline.parameters()), None)
        full = Local(baseline, batch_size=2, fused_adam=True, muon_weight_decay=0)
        full.step(1e-4)
        for opt in opts:
            opt.step(1e-4)
        for p, q in zip(model.parameters(), baseline.parameters(), strict=True):
            torch.testing.assert_close(p, q)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        # Each peer starts with a stale, non-owned half.
        peer = deepcopy(model)
        other = [Stage(peer, i) for i in range(2)]
        with torch.no_grad():
            for s in (stages[1], other[0]):
                for p in s.parameters():
                    p.zero_()
        wires = [Queue(), Queue()]

        def broadcast(tensor, src, group):
            if group == src:
                wires[src].put(tensor.clone())
            else:
                tensor.copy_(wires[src].get(timeout=5))

        with (
            patch("oprd_pipeline.dist.broadcast", broadcast),
            ThreadPoolExecutor(2) as pool,
        ):
            jobs = [
                pool.submit(refresh, modules, i, i)
                for i, modules in enumerate((stages, other))
            ]
            for job in jobs:
                job.result()
        for p, q in zip(model.parameters(), peer.parameters(), strict=True):
            torch.testing.assert_close(p, q)

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from prepare import FILTER, marked_messages, encode, sample_shard, shuffled, pack
from probe import budget


class DataTest(unittest.TestCase):
    def setUp(self):
        backend = Tokenizer(
            models.WordLevel({"[UNK]": 0, "why": 1, "reply": 2}, unk_token="[UNK]")
        )
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        self.tok.chat_template = """{% for m in messages %}{{m.role}} {% if m.role == 'assistant' and preserve_thinking %}<think>{{m.reasoning_content|default('')}}</think> {% endif %}{{m.content}} {% endfor %}"""
        self.row = {
            "conversations": [
                {"role": "user", "content": "<think>why</think>", "loss_mask": 0},
                {"role": "assistant", "content": "reply", "reasoning_content": "why"},
                {"role": "user", "content": "why"},
                {"role": "assistant", "content": "<think>why</think>reply"},
            ]
        }

    def test_mask(self):
        ids, mask = encode(self.tok, self.row)
        self.assertEqual(mask[ids == 1].tolist(), [0, 1, 0, 1])
        self.assertEqual(mask.sum(), 2)
        self.assertEqual((ids == 2).sum(), 2)

    def test_reject_entire_dialog(self):
        for bad in [
            {"content": "reply"},
            {"content": "reply", "reasoning_content": "  \n"},
            {"content": "<think>  </think>reply"},
            {"content": "<think>unfinished"},
            {"content": "reply", "reasoning_content": None},
        ]:
            for index in (1, 3):
                with self.subTest(bad=bad, index=index):
                    turns = self.row["conversations"].copy()
                    turns[index] = dict(bad, role="assistant")
                    self.assertIsNone(marked_messages({"conversations": turns}))
        self.assertIsNone(
            marked_messages({"conversations": self.row["conversations"][:1]})
        )
        self.assertIsNone(marked_messages({"conversations": []}))

    def test_shuffle_and_pack(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "shard"
            rows = [
                self.row,
                {"conversations": [{"role": "assistant", "content": "reply"}]},
            ]
            sample_shard(io.BytesIO(json.dumps(rows).encode()), path, 42, 1)
            first = list(shuffled([path], 42))
            self.assertEqual(first, [self.row])
            self.assertEqual(first, list(shuffled([path], 42)))
            n = sum(len(encode(self.tok, r)[0]) for r in first) - 1
            stats = pack(first, self.tok, Path(d), n)
            self.assertEqual(stats["reasoning_tokens"], 2)
            self.assertEqual(stats["conversation_filter"], FILTER)
            self.assertEqual(np.fromfile(Path(d) / "tokens.bin", "<u4").size, n)
            self.assertEqual((Path(d) / "reasoning.bin").stat().st_size, n)

    def test_budget(self):
        rounds, limit = budget(2)
        self.assertEqual(rounds, 18)
        self.assertAlmostEqual(rounds * (64 * limit + 2), 43200)

    def test_schedule(self):
        from packed import schedule

        cursor = 0
        for updates in zip(*(schedule(rank) for rank in range(8)), strict=True):
            step, weight, batch = updates[0]
            self.assertLessEqual(len(batch) * 8 * 16384, 10**6)
            for blocks in zip(*(x[2] for x in updates), strict=True):
                for start, n in blocks:
                    self.assertEqual(cursor, start)
                    self.assertEqual(weight, 1 if cursor < 700_000_000 else 0.05)
                    cursor += n
            if step == 768:
                self.assertEqual(cursor, 700_000_000)
        self.assertEqual(cursor, 10**9)
        self.assertEqual(step, 18 * 64)

    def test_packed(self):
        from packed import Packed

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            stats = pack(
                [self.row] * 2, self.tok, root, len(encode(self.tok, self.row)[0]) * 2
            )
            (root / "manifest.json").write_text(json.dumps(dict(stats, eos=42)))
            data = Packed(root)
            n = int(data.starts[1])
            block = data.block(0, n + 4, 0.05)
            self.assertEqual(block["input_ids"][0, n].item(), 42)
            self.assertEqual(block["position_ids"][0, n:].tolist(), [0, 1, 2, 3])
            self.assertEqual(block["seq_idx"][0, n:].tolist(), [1] * 4)
            self.assertEqual(block["weights"].lt(1).sum(), 2)
            self.assertEqual(data.block(1, 3, 1)["input_ids"][0, 0], data.tokens[0])

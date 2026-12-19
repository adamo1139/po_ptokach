import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from prepare import FILTER, marked_messages, encode, collect, shuffled, pack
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

    def test_tool_calls(self):
        args = {"city": "Łódź", "options": {"days": [1, 2]}}
        raw = json.dumps(args)
        calls = [
            {"id": "a", "function": {"name": "weather", "arguments": raw}},
            {"name": "flat", "arguments": raw},
            {"name": "parsed", "arguments": args},
        ]
        self.row["conversations"][1]["tool_calls"] = calls
        normalized = marked_messages(self.row)[1]["tool_calls"]
        self.assertEqual(
            normalized[0],
            {"id": "a", "function": {"name": "weather", "arguments": args}},
        )
        self.assertEqual(normalized[1]["arguments"], args)
        self.assertEqual(normalized[2], calls[2])
        self.assertEqual(calls[0]["function"]["arguments"], raw)
        for empty in ("", "  ", "null", None, "{}"):
            calls[1]["arguments"] = empty
            self.assertEqual(
                marked_messages(self.row)[1]["tool_calls"][1]["arguments"], {}
            )
        for bad in ("{bad json", "[]", 123, False):
            calls[1]["arguments"] = bad
            self.assertIsNone(marked_messages(self.row))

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
            payload = json.dumps(
                {"conversations": [{"role": "assistant", "content": "reply"}]}
            )
            calls = []

            def opener(name):
                calls.append(name)
                return io.BytesIO(
                    ("[" + payload + "," + json.dumps(self.row) + "]").encode()
                )

            n = len(encode(self.tok, self.row)[0]) - 1
            args = (["a", "b", "c"], opener, self.tok, Path(d), n, 42)
            index, used = collect(*args)
            self.assertEqual(calls, ["b"])
            self.assertEqual(used, calls)
            self.assertEqual(collect(*args), (index, used))
            self.assertEqual(calls, ["b"])
            stats = pack(shuffled(index, n), Path(d), n)
            self.assertEqual(stats["reasoning_tokens"], 2)
            self.assertEqual(stats["conversation_filter"], FILTER)
            self.assertEqual(np.fromfile(Path(d) / "tokens.bin", "<u4").size, n)
            self.assertEqual((Path(d) / "reasoning.bin").stat().st_size, n)

    def test_stop_inside_shard(self):
        class Counted(io.BytesIO):
            def close(self):
                self.read_bytes = self.tell()
                super().close()

        payload = json.dumps([self.row] * 2000).encode()
        stream = Counted(payload)
        n = len(encode(self.tok, self.row)[0])
        with tempfile.TemporaryDirectory() as d:
            index, _ = collect(["only"], lambda _: stream, self.tok, Path(d), n + 1, 42)
            self.assertLess(stream.read_bytes, len(payload))
            self.assertEqual(len(index), 2)
            result = list(shuffled(index, n + 1))
            self.assertEqual(sum(len(x) for x, _ in result), n + 1)
            self.assertTrue(all(m.any() for _, m in result))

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
                [encode(self.tok, self.row)] * 2,
                root,
                len(encode(self.tok, self.row)[0]) * 2,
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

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

    def test_v1_batch_parity(self):
        from huggingface_hub.constants import HF_HUB_CACHE
        from transformers import AutoTokenizer
        from prepare import MODEL, load_engine, encode_batch

        root = (
            Path(HF_HUB_CACHE) / ("models--" + MODEL.replace("/", "--")) / "snapshots"
        )
        snapshot = next(
            (
                p
                for p in root.glob("*")
                if (p / "chat_template.jinja").is_file()
                and (p / "tokenizer.json").is_file()
            ),
            None,
        )
        if snapshot is None or not Path(__file__).with_name(".tok-v1").is_dir():
            self.skipTest("Requires cached LFM3 tokenizer and local tokenizers 1.0.0")
        tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        engine = load_engine(snapshot / "tokenizer.json", 4)
        tool = {
            "conversations": [
                {"role": "user", "content": "Calculate 3+7."},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "  世界 żółć 🌊\n",
                    "tool_calls": [
                        {"function": {"name": "add", "arguments": '{"x":3,"y":7}'}}
                    ],
                },
                {"role": "tool", "content": "10"},
                {
                    "role": "assistant",
                    "content": "10",
                    "reasoning_content": "Check: 3 + 7 = 10.",
                },
            ]
        }
        tool["conversations"][0]["content"] = "\n\nCalculate 3+7."
        schema = {
            "name": "add",
            "description": "add two numbers",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
        }
        tool["conversations"][0]["tools"] = [{"type": "function", "function": schema}]
        system = {
            "conversations": [
                {
                    "role": "system",
                    "content": "instructions",
                    "tools": [{"name": "subtract"}],
                },
                *self.row["conversations"],
            ]
        }
        for dialog, fn in [(tool, schema), (system, {"name": "subtract"})]:
            ids, mask = next(encode_batch(tok, engine, [marked_messages(dialog)]))
            (a,) = np.flatnonzero(ids == engine.token_to_id("<tools>"))
            (b,) = np.flatnonzero(ids == engine.token_to_id("</tools>"))
            self.assertEqual(json.loads(tok.decode(ids[a + 1 : b].tolist())), fn)
            self.assertFalse(mask[a : b + 1].any())
        rows = [self.row, tool, system] * 20
        expected = [encode(tok, row) for row in rows[:3]]
        actual = encode_batch(tok, engine, [marked_messages(row) for row in rows])
        for (x, m), (ids, mask) in zip(expected * 20, actual, strict=True):
            np.testing.assert_array_equal(x, ids)
            np.testing.assert_array_equal(m, mask)
        with tempfile.TemporaryDirectory() as d:
            budget = sum(len(x) for x, _ in expected) * 20
            paths = []
            for threads, batch in [(1, 1), (4, 16)]:
                pool = Path(d) / str(threads)
                pool.mkdir()
                idx, _ = collect(
                    ["only"],
                    lambda _: io.BytesIO(json.dumps(rows).encode()),
                    tok,
                    pool,
                    budget,
                    42,
                    engine=load_engine(snapshot / "tokenizer.json", threads),
                    threads=threads,
                    batch_size=batch,
                )
                paths.append(idx[0][0].read_bytes())
            self.assertEqual(paths[0], paths[1])

    def test_mask(self):
        ids, mask = encode(self.tok, self.row)
        self.assertEqual(mask[ids == 1].tolist(), [2, 1, 2, 1])
        self.assertEqual((mask == 1).sum(), 2)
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
            self.assertGreater(stats["user_tokens"], 0)
            self.assertEqual(stats["conversation_filter"], FILTER)
            self.assertEqual(np.fromfile(Path(d) / "tokens.bin", "<u4").size, n)
            self.assertEqual((Path(d) / "loss_types.bin").stat().st_size, n)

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
            self.assertTrue(all((m == 1).any() for _, m in result))

    def test_budget(self):
        rounds, limit = budget(2)
        self.assertEqual(rounds, 144)
        self.assertAlmostEqual(rounds * (16 * limit + 2), 43200)

    def test_schedule(self):
        from packed import schedule, EXPORTS, SYNC

        self.assertEqual(SYNC, 16)
        saves = {}

        cursor = 0
        for updates in zip(*(schedule(rank) for rank in range(8)), strict=True):
            step, weight, batch = updates[0]
            self.assertLessEqual(len(batch) * 8 * 16384, 10**6)
            for blocks in zip(*(x[2] for x in updates), strict=True):
                for start, n in blocks:
                    self.assertEqual(cursor, start)
                    self.assertEqual(weight, 1 if cursor < 1_400_000_000 else 0.05)
                    cursor += n
            if step % SYNC == 0 and cursor in EXPORTS:
                saves[step] = (cursor, EXPORTS[cursor])
            if step == 1536:
                self.assertEqual(cursor, 1_400_000_000)
        self.assertEqual(cursor, 2_000_000_000)
        self.assertEqual(step, 2304)
        self.assertEqual(
            saves,
            {
                1792: (1_600_000_000, "1600m"),
                2048: (1_800_000_000, "1800m"),
                2304: (2_000_000_000, "final"),
            },
        )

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
            self.assertEqual(block["weights"].eq(0.05).sum(), 2)
            for reasoning_weight in (1.0, 0.05):
                weights = data.block(1, n, reasoning_weight)["weights"][0].numpy()
                types = data.loss_types[1 : n + 1]
                for kind, value in enumerate((1.0, reasoning_weight, 0.2)):
                    self.assertTrue((types == kind).any())
                    np.testing.assert_allclose(weights[types == kind], value)
            self.assertEqual(data.block(1, 3, 1)["input_ids"][0, 0], data.tokens[0])

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from prepare_opd import chain, collect, prefixes, prompt_tokenizer


def dialog(text="first"):
    return {
        "messages": [
            dict(role="system", content="system"),
            dict(role="user", content=text),
            dict(role="assistant", content="answer", reasoning_content="first trace"),
            dict(role="user", content="next"),
            dict(role="assistant", content="<think>second trace</think>second answer"),
        ]
    }


class TestChains(unittest.TestCase):
    def test_prompt_tokenizer(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            path.write_text(
                '{"model":{"type":"WordLevel","vocab":{"hello":0},"unk_token":"hello"}}'
            )
            tok = prompt_tokenizer(path)
            self.assertEqual(
                tok.encode("hello", add_special_tokens=False).ids,
                [tok.token_to_id("hello")],
            )

    def test_prefixes(self):
        rec = chain(dialog())
        first, second = prefixes(rec)
        self.assertEqual(len(first), 2)
        self.assertEqual(second[2]["content"], "answer")
        self.assertEqual(second[-1]["content"], "next")
        self.assertEqual(rec["messages"][-1]["reasoning_content"], "second trace")

    def test_invalid(self):
        row = dialog()
        row["messages"][2]["reasoning_content"] = " "
        self.assertEqual(chain(row), "missing_trace")
        for text in ("<think>oops", "<think> </think>answer", "<think>trace</think>"):
            row = dialog()
            row["messages"][-1]["content"] = text
            self.assertIsInstance(chain(row), str)

    def test_tools(self):
        row = dialog()
        row["messages"][2].update(tool_calls=[dict(name="lookup")], content="")
        row["messages"][3] = dict(role="tool", content="result")
        self.assertEqual(chain(row)["assistant_indices"], [2, 4])

    def test_resume_and_exclusions(self):
        tok = SimpleNamespace(
            encode=lambda s, **kw: SimpleNamespace(ids=list(s.encode()))
        )
        lid = SimpleNamespace(
            predict=lambda xs: ([["__label__eng_Latn"]] * len(xs), [[0.97]] * len(xs))
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "en.jsonl"

            def run(names, seen):
                return collect(
                    enumerate(map(dialog, names)), "en", 2, path, tok, lid, seen
                )

            with self.assertRaises(ValueError):
                run(["a", "a"], set())
            with path.open("ab") as f:
                f.write(b'{"partial"')
            seen = set()
            stats = run(["a", "b"], seen)
            self.assertEqual(len(seen), 2)
            self.assertEqual(stats["assistant_turns"], 4)
            self.assertEqual(
                [
                    json.loads(r)["messages"][1]["content"]
                    for r in path.read_text().splitlines()
                ],
                ["a", "b"],
            )

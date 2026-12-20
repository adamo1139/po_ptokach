import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import prepare_ftpo as f


class FTPOTest(unittest.TestCase):
    def test_prior_fingerprints_and_checksum(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            ids = np.arange(12, dtype="<u4")
            ids.tofile(root / "tokens.bin")
            np.array([0, 8], dtype="<u8").tofile(root / "starts.bin")
            np.array([0, 2, 2, 0, 1, 1, 1, 0, 2, 0, 1, 1], dtype="u1").tofile(
                root / "loss_types.bin"
            )
            meta = dict(
                tokens=12,
                dialogs=2,
                sha256={p.name: f.checksum(p) for p in root.iterdir()},
            )
            index = f.index_previous([root], [meta])
            for part in (ids[:8], ids[8:], ids[1:3], ids[4:7], ids[10:], ids[8:9]):
                self.assertIn(f.digest(part), index)
            (root / "tokens.bin").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                f.index_previous([root], [meta])

    def test_previous_sources(self):
        with TemporaryDirectory() as d:
            paths = [Path(d) / str(i) for i in range(2)]
            for p in paths:
                p.mkdir()
            a = dict(
                source=f.SOURCE,
                source_revision="rev",
                tool_format=f.TOOL_FORMAT,
                conversation_filter=f.FILTER,
                loss_types=dict(user=2, reasoning=1, normal=0),
                tokens=2000000000,
                sha256={"tokens.bin": "old"},
                sampled_shards=["a"],
            )
            b = dict(
                a,
                tokens=500000000,
                excluded_dataset_sha256="old",
                excluded_shards=["a"],
                sampled_shards=["b"],
            )
            for p, m in zip(paths, [a, b]):
                (p / "manifest.json").write_text(json.dumps(m))
            old, new = f.previous(paths)
            self.assertEqual(
                f.fresh_shards(
                    ["a", "b", "c"], old["sampled_shards"] + new["sampled_shards"]
                ),
                ["c"],
            )
            b["source_revision"] = "different"
            (paths[1] / "manifest.json").write_text(json.dumps(b))
            with self.assertRaises(ValueError):
                f.previous(paths)

    def test_positions(self):
        tags = (0, 1, 2, 3, 4)
        ids = np.array([0, 2, 5, 3, 9, 2] + [7] * 18 + [5] + [6] * 20 + [3, 8, 1, 4])
        punctuation = np.arange(10) == 5
        mid, close = f.decisions(ids, tags, punctuation, random.Random(42))
        self.assertEqual((mid, close), (25, 45))
        row = dict(mid=mid, close=close)
        meta = dict(opening=2, closing=3)
        samples = list(f.examples(ids, row, meta, [6, 7], True))
        self.assertEqual(
            samples,
            [
                ("close", 45, 3, [6, 7]),
                ("continue", 25, 6, [3]),
                ("answer", 46, 8, [2]),
            ],
        )
        for _, i, good, bad in samples:
            self.assertEqual(ids[i], good)
            self.assertNotIn(good, bad)
        self.assertEqual(list(f.examples(ids, row, meta, [6, 7], False)), samples[:2])
        ids[24] = 6
        self.assertIsNone(f.decisions(ids, tags, punctuation, random.Random(42)))

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import gzip
import numpy as np
import ftpo_large as large
from prepare_ftpo import MIX, digest
from train_ftpo import batches, epoch_batches


class LargeTest(unittest.TestCase):
    def test_exact_epoch(self):
        rows = [dict(kind=MIX[i % 5]) for i in range(152000)]
        for row in rows[:100000]:
            row["prior_prompt"] = True
        train, held = large.split(rows)
        self.assertTrue(all(i >= 100000 for i in held))
        self.assertEqual(len(train), 150000)
        self.assertEqual(len(held), 2000)
        self.assertEqual(len(set(train + held)), 152000)
        self.assertEqual(
            Counter(rows[i]["kind"] for i in train),
            {"close": 60000, "continue": 60000, "answer": 30000},
        )
        self.assertEqual(len(list(batches(train, 8, 0))), 2344)
        self.assertEqual(
            sorted(i for r in range(8) for b, _ in batches(train, 8, r) for i in b),
            sorted(train),
        )
        with self.assertRaises(ValueError):
            large.split(rows[:-1])

    def test_recovered_three_epochs(self):
        rows = [dict(kind=MIX[i % 5]) for i in range(77018)]
        train, held = large.split(rows, train=75018)
        self.assertEqual(len(train), 75018)
        self.assertEqual(len(held), 2000)
        self.assertTrue(set(train).isdisjoint(held))
        orders = [[], [], []]
        streams = [epoch_batches(train, 8, r, 128, 3) for r in range(8)]
        steps = Counter()
        for ranks in zip(*streams, strict=True):
            epoch, _, n = ranks[0]
            self.assertIn(n, (127, 128))
            self.assertEqual(sum(len(ids) for _, ids, _ in ranks), n)
            steps[epoch] += 1
            for e, ids, total in ranks:
                self.assertEqual((e, total), (epoch, n))
                orders[e - 1].extend(ids)
        self.assertEqual(steps, {1: 587, 2: 587, 3: 587})
        for order in orders:
            self.assertEqual(sorted(order), sorted(train))
        self.assertEqual(len({tuple(order) for order in orders}), 3)

    def test_fallback_cache(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "0.reserve.gz"
            ids = np.arange(32768, dtype="<u4")
            mask = (ids % 3).astype("u1")
            with gzip.open(path, "wb") as stream:
                large.defer(stream, ids, mask)
                large.defer(stream, ids[:8], mask[:8])
            for (x, m), n in zip(large.deferred(path), [32768, 8], strict=True):
                np.testing.assert_array_equal(x, ids[:n])
                np.testing.assert_array_equal(m, mask[:n])

    def test_resume(self):
        tags = (0, 1, 2, 3, 4)
        header = [5, 6]
        ids = np.array([0, 5, 6, 4, 7, 8, 1, 2, 9, 10, 3, 11, 1, 4], dtype="<u4")
        with TemporaryDirectory() as d:
            p = Path(d)
            row = dict(offset=0, length=len(ids), digest=digest(ids).hex())
            with (p / "tokens.bin").open("wb") as out:
                out.write(ids)
                large.checkpoint(p, "a", [row], {"bad": 1}, out, ["version"])
                out.write(ids)
            seen = set()
            result = large.restore(p, ["a", "b"], seen, tags, header, ["version"])
            self.assertEqual(result, ([row], ["a"], Counter(bad=1), len(ids)))
            self.assertEqual(seen, {digest(ids), digest(ids[4:6]), digest(ids[8:10])})
            self.assertEqual((p / "tokens.bin").read_bytes(), ids.tobytes())
            with self.assertRaises(ValueError):
                large.restore(p, ["a", "b"], seen, tags, header, ["changed"])

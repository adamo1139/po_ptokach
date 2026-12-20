import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import prepare_ftpo as f


def scalar_reference(ids, row, meta, logits, allowed, restarts, k):
    import torch

    kind = row["kind"]
    close = meta["closing"]
    pos = row["close"]
    if ids[pos] != close or not torch.isfinite(logits).all():
        raise ValueError("Invalid boundary or nonfinite logits")
    if kind == "close":
        # Ordinary alternatives compete against a demonstrated stop.
        bad = allowed[logits[0, allowed].topk(k).indices].tolist()
    elif kind == "continue":
        # Highest premature close probability among real intermediate boundaries.
        early = logits.float().log_softmax(-1)[:, close]
        pos = row["mids"][int(early.argmax())]
        bad = [close]
    elif kind == "answer":
        pos += 1
        bad = [meta["opening"], close, meta["eos"]]
        # Include a possible untagged restart only when it is a plausible
        # continuation BOTH before and after the close. Never reject the label.
        before, after = logits.topk(min(40, logits.shape[-1])).indices.tolist()
        for token in after:
            if token in restarts and token in before and token != ids[pos]:
                bad.append(token)
                break
    else:
        raise ValueError(kind)
    good = int(ids[pos])
    if good in bad or not bad or not 0 < pos < len(ids):
        raise ValueError("Ambiguous preference")
    return dict(
        kind=kind,
        offset=row["offset"],
        prefix_length=pos,
        chosen=good,
        rejected=bad,
        reasoning_tokens=row["reasoning_tokens"],
    )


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
        mids, close, n = f.decisions(ids, tags, punctuation, random.Random(42))
        self.assertEqual((mids, close, n), ([25], 45, 39))
        ids[24] = 6
        self.assertIsNone(f.decisions(ids, tags, punctuation, random.Random(42)))

    def test_exact_mix_and_workers(self):
        rows = [
            dict(reasoning_tokens=i % 15000, close=i % 15000 + 100)
            for i in range(50000)
        ]
        f.assign(rows)
        self.assertEqual(
            f.Counter(row["kind"] for row in rows),
            {"close": 20000, "continue": 20000, "answer": 10000},
        )
        ordered = sorted(rows, key=lambda r: r["reasoning_tokens"])
        self.assertTrue(
            all(
                sorted(r["kind"] for r in ordered[i : i + 5]) == sorted(f.MIX)
                for i in range(0, len(rows), 5)
            )
        )
        parts = f.partition(rows, 8)
        self.assertEqual(sorted(i for part in parts for i in part), list(range(50000)))
        totals = [sum(rows[i]["close"] for i in part) for part in parts]
        self.assertLess(max(totals) - min(totals), 16000)

    def test_mining_and_publication(self):
        import torch

        ids = np.array([0, 2, 6, 7, 6, 8, 3, 9, 1], dtype="<u4")
        meta = dict(opening=2, closing=3, eos=1, dialogs=5, sha256={})
        rows = [
            dict(
                offset=9 * i,
                kind=kind,
                mids=[3, 5],
                close=6,
                reasoning_tokens=4,
                length=9,
            )
            for i, kind in enumerate(f.MIX)
        ]
        groups = f.partition(rows, 3)
        with TemporaryDirectory() as d:
            folder = Path(d)
            np.tile(ids, 5).tofile(folder / "tokens.bin")
            for rank, indices in enumerate(groups):
                with (folder / f"{rank}.jsonl").open("w") as out:
                    for i in indices:
                        row = rows[i]
                        logits = torch.zeros(len(f.positions(row)), 64)
                        logits[:, 6] = 2
                        logits[:, 7] = 1
                        logits[-1, 3] = 3
                        record = f.choose_pack(
                            [ids], [row], meta, [logits], torch.arange(5, 64), {6, 9}, 2
                        )[0]
                        pos = record["prefix_length"]
                        self.assertEqual(record["chosen"], ids[pos])
                        self.assertNotIn(record["chosen"], record["rejected"])
                        if row["kind"] == "continue":
                            self.assertEqual(pos, 5)
                        elif row["kind"] == "close":
                            self.assertEqual(record["rejected"], [6, 7])
                        else:
                            self.assertEqual(pos, 7)
                            self.assertEqual(record["rejected"], [2, 3, 1, 6])
                        print(json.dumps(dict(dialog=i, **record)), file=out)
            f.publish(folder, meta, rows, folder, groups, 2)
            records = [
                json.loads(line)
                for line in (folder / "pairs.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["dialog"] for r in records], list(range(5)))
            (folder / "0.jsonl").write_text("")
            with self.assertRaises(ValueError):
                f.publish(folder, meta, rows, folder, groups, 2)

    def test_batched_decisions(self):
        import torch

        generator = torch.Generator().manual_seed(7)
        meta = dict(opening=2, closing=3, eos=1)
        allowed = torch.arange(5, 128)
        rows, inputs, logits, expected = [], [], [], []
        for i, kind in enumerate(f.MIX * 8):
            row = dict(
                offset=i * 9,
                kind=kind,
                mids=list(range(1, 2 + i % 4)),
                close=6,
                reasoning_tokens=4,
            )
            ids = np.array([0, 2, 6, 7, 6, 8, 3, 9, 1])
            scores = torch.randn(len(f.positions(row)), 128, generator=generator)
            rows.append(row)
            inputs.append(ids)
            logits.append(scores)
            expected.append(
                scalar_reference(ids, row, meta, scores, allowed, {6, 9, 10, 30}, 4)
            )
        self.assertEqual(
            f.choose_pack(inputs, rows, meta, logits, allowed, {6, 9, 10, 30}, 4),
            expected,
        )
        logits[-1][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            f.choose_pack(inputs, rows, meta, logits, allowed, set(), 4)

    def test_large_packs(self):
        rows = [dict(kind="close", close=32768)] * 2 + [
            dict(kind="close", close=10)
        ] * 257
        packs = list(f.packs(range(len(rows)), rows, 65536, 256))
        self.assertEqual(
            [(len(group), n) for group, n in packs], [(2, 65536), (256, 2560), (1, 10)]
        )

    def test_completed_shard_reused(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            part = root / "2.jsonl"
            part.write_text("done")
            f.worker(2, [], root, root, {}, "cuda", 4, root)
            self.assertEqual(part.read_text(), "done")

    def test_packed_target_logits(self):
        import torch
        from test_model import tiny

        model = tiny().eval()
        reference = tiny(isolate=False).eval()
        inputs = [
            np.array([2, 4, 5, 6, 7, 9]),
            np.array([2, 6, 8, 7]),
            np.array([2, 5, 7, 2, 7]),
        ]
        targets = [[2, 4, 5], [3], [3, 4]]
        with torch.inference_mode():
            actual = f.packed_logits(model, inputs, targets)
            for x, ts, scores in zip(inputs, targets, actual, strict=True):
                expected = reference(
                    torch.tensor(x[: max(ts)])[None],
                    use_cache=False,
                    logits_to_keep=torch.tensor(ts) - 1,
                ).logits[0]
                torch.testing.assert_close(scores, expected, rtol=0.0001, atol=0.00001)

    def test_partial_resume(self):
        rows = [
            dict(kind="close", close=n, offset=0, length=n + 2) for n in [6, 4, 27, 3]
        ]
        self.assertEqual(
            list(f.packs(range(4), rows, 10)), [([0, 1], 10), ([2], 27), ([3], 3)]
        )
        with TemporaryDirectory() as d:
            tmp = Path(d) / "0.tmp"
            valid = (
                json.dumps(
                    dict(
                        dialog=0,
                        kind="close",
                        prefix_length=6,
                        chosen=6,
                        rejected=[2],
                        offset=0,
                    )
                )
                + "\n"
            )
            tmp.write_text(valid + '{"dialog":')
            self.assertEqual(f.resume_prefix(tmp, [0, 1], rows, np.arange(30)), 1)
            self.assertEqual(tmp.read_text(), valid)
            with self.assertRaises(ValueError):
                f.resume_prefix(tmp, [1, 0], rows, np.arange(30))

    def test_audit_labels(self):
        from audit_ftpo import validate_pair

        ids = [0, 2, 6, 7, 6, 8, 3, 9, 1]
        meta = dict(opening=2, closing=3, eos=1, competing_tokens=2)
        for kind, p, bad in [
            ("close", 6, [4, 5]),
            ("continue", 3, [3]),
            ("answer", 7, [2, 3, 1, 6]),
        ]:
            row = dict(offset=0, kind=kind, mids=[3, 5], close=6, reasoning_tokens=4)
            pair = dict(
                dialog=0,
                kind=kind,
                offset=0,
                prefix_length=p,
                chosen=ids[p],
                rejected=bad,
                reasoning_tokens=4,
            )
            self.assertEqual(validate_pair(0, row, ids, pair, meta, range(10), {6}), p)
            for change in (
                dict(dialog=1),
                dict(chosen=0),
                dict(rejected=[ids[p]]),
                dict(rejected=[8, 8]),
                dict(prefix_length=p - 1),
            ):
                with self.assertRaises(ValueError):
                    validate_pair(0, row, ids, pair | change, meta, range(10), {6})

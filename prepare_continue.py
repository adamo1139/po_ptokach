"""Fresh Step conversations, exact 500M targets, whole dialogs in every 32K pack."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

from packed import (
    CONTINUE_CONTEXT as CTX,
    CONTINUE_MODEL,
    CONTINUE_REVISION,
    CONTINUE_SEGMENTS,
    WORKERS,
    WHOLE,
    schedule,
)
from prepare import SOURCE, FILTER, TOOL_FORMAT, batches, encode_batch, load_engine

BUDGET = sum(n for n, _, _ in CONTINUE_SEGMENTS)
SEED = 42


def fresh_shards(names, previous):
    names = sorted(names)
    random.Random(SEED).shuffle(names)
    excluded = set(previous)
    if not excluded or not excluded.issubset(names):
        raise ValueError("Missing or incompatible original shard list")
    return [s for s in names if s not in excluded]


def windows():
    blocks = sorted(
        block
        for rank in range(WORKERS)
        for _, _, batch in schedule(rank, CONTINUE_SEGMENTS, CTX)
        for block in batch
    )
    cursor = 0
    for start, length in blocks:
        if start != cursor or not 0 < length <= CTX:
            raise ValueError("Noncontiguous schedule")
        cursor += length
    if cursor != BUDGET:
        raise ValueError("Incomplete schedule")
    return [length for _, length in blocks]


def complete(ids, mask, tags):
    bos, eos, opening, closing, newline = tags
    if not 2 < len(ids) <= CTX or ids[0] != bos or ids[-2] != eos or ids[-1] != newline:
        return False
    # The complete mask runs must be surrounded by exactly the matching tags.
    trace = mask == 1
    if trace[0] or trace[-1]:
        return False
    edges = np.flatnonzero(trace[:-1] != trace[1:])
    if not len(edges):
        return False
    starts, ends = edges[::2], edges[1::2] + 1
    return (
        np.array_equal(np.flatnonzero(ids == opening), starts)
        and np.array_equal(np.flatnonzero(ids == closing), ends)
        and np.all(ends + 1 < len(ids))
        and np.all(ids[ends + 1] != eos)
    )


def digest(ids):
    return hashlib.sha256(ids).digest()


def original_hashes(root, meta):
    ids = np.memmap(root / "tokens.bin", mode="r", dtype="<u4")
    starts = np.memmap(root / "starts.bin", mode="r", dtype="<u8").astype(np.int64)
    if len(ids) != meta["tokens"] or len(starts) != meta["dialogs"]:
        raise ValueError("Incomplete previous data")
    return {
        digest(ids[a:b])
        for a, b in tqdm(
            zip(starts, np.r_[starts[1:], len(ids)]),
            total=len(starts),
            desc="Index previous conversations",
        )
        if b - a <= CTX
    }


def plan(lengths, limits, seed=SEED):
    """Fill each scheduled block exactly. Return None if more candidates are needed."""
    rng = random.Random(seed)
    buckets = [[] for _ in range(CTX + 1)]
    for i, n in enumerate(lengths):
        if not 0 < n <= CTX:
            raise ValueError("Invalid candidate length")
        buckets[n].append(i)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    for bucket in buckets:
        rng.shuffle(bucket)
    counts = np.bincount(lengths, minlength=CTX + 1)

    def take(n):
        counts[n] -= 1
        return buckets[n].pop()

    def finish(n):
        if not n:
            return []
        if counts[n]:
            return [take(n)]
        # Find two distinct remaining records with complementary lengths.
        half = n // 2
        ok = (counts[1 : half + 1] > 0) & (counts[n - half : n][::-1] > 0)
        if n % 2 == 0 and counts[half] < 2:
            ok[-1] = False
        choices = np.flatnonzero(ok)
        if not len(choices):
            return None
        a = int(rng.choice(choices)) + 1
        return [take(a), take(n - a)]

    result = [None] * len(limits)
    for j in sorted(range(len(limits)), key=limits.__getitem__):
        capacity = limits[j]
        # Randomize the front of the pack. Backtrack instead of cutting its tail.
        for _ in range(64):
            prefix = []
            left = capacity
            while order:
                n = lengths[order.pop()]
                if not counts[n]:
                    continue
                if n > left:
                    break
                prefix.append(take(n))
                left -= n
                if left < 6000:
                    break
            suffix = finish(left)
            if suffix is not None:
                result[j] = prefix + suffix
                rng.shuffle(result[j])
                break
            for i in prefix:
                n = lengths[i]
                buckets[n].append(i)
                counts[n] += 1
            if not order:
                return None
        else:
            return None
    return result


def write_dataset(path, spool, entries, layout, limits, tags):
    starts = []
    count = traces = users = 0
    seen = set()
    with (
        (path / "tokens.bin").open("wb") as ids,
        (path / "loss_types.bin").open("wb") as masks,
    ):
        for indices, limit in tqdm(
            zip(layout, limits, strict=True),
            total=len(limits),
            desc="Write whole packs",
        ):
            begin = count
            for i in indices:
                offset, n, key = entries[i]
                spool.seek(offset)
                buf = spool.read(5 * n)
                x = np.frombuffer(buf, "<u4", n)
                m = np.frombuffer(buf, "u1", n, 4 * n)
                if key in seen or digest(x) != key or not complete(x, m, tags):
                    raise ValueError("Invalid or repeated conversation")
                seen.add(key)
                starts.append(count)
                ids.write(x)
                masks.write(m)
                count += n
                traces += int((m == 1).sum())
                users += int((m == 2).sum())
            if count - begin != limit:
                raise ValueError("Pack length mismatch")
    np.asarray(starts, dtype="<u8").tofile(path / "starts.bin")
    return dict(
        tokens=count,
        dialogs=len(starts),
        dialogs_with_reasoning=len(starts),
        reasoning_tokens=traces,
        user_tokens=users,
        windows=len(layout),
        max_dialog_tokens=max(entries[i][1] for group in layout for i in group),
    )


def build(args, tmp, meta, names, open_shard, tok, engine):
    tags = tuple(
        engine.token_to_id(t)
        for t in ("<|startoftext|>", "<|im_end|>", "<think>", "</think>")
    )
    tags += tuple(engine.encode("\n", add_special_tokens=False).ids)
    if len(tags) != 5 or None in tags or tags[1] != meta["eos"]:
        raise ValueError("Unexpected LFM3 special tokens")
    seen = original_hashes(args.previous, meta)
    entries = []
    used = []
    counts = Counter()
    limits = windows()
    threshold = BUDGET * 5 // 4
    total = 0
    with (
        (tmp / "candidates.tmp").open("w+b") as spool,
        tqdm(
            total=threshold, unit="tok", unit_scale=True, desc="Fresh eligible tokens"
        ) as bar,
    ):
        layout = None
        for name in fresh_shards(names, meta["sampled_shards"]):
            used.append(name)
            bar.set_postfix_str(name)
            with open_shard(name) as stream:
                for batch in batches(
                    stream, random.Random(f"{SEED}/{name}"), 1.0, args.batch_size
                ):
                    valid = []
                    for messages in batch:
                        last = messages[-1]
                        if (
                            last["role"] != "assistant"
                            or not isinstance(last.get("content"), str)
                            or not last["content"].strip()
                        ):
                            counts["unfinished"] += 1
                            continue
                        valid.append(messages)
                    if not valid:
                        continue
                    for x, m in encode_batch(tok, engine, valid):
                        if len(x) > CTX:
                            counts["oversize"] += 1
                            continue
                        if not complete(x, m, tags):
                            counts["malformed"] += 1
                            continue
                        key = digest(x)
                        if key in seen:
                            counts["duplicate"] += 1
                            continue
                        seen.add(key)
                        entries.append((spool.tell(), len(x), key))
                        spool.write(x)
                        spool.write(m)
                        total += len(x)
                        bar.update(len(x))
                    if total >= threshold:
                        layout = plan([n for _, n, _ in entries], limits)
                        if layout is not None:
                            break
                        threshold += 50_000_000
                        bar.total = threshold
            if layout is not None:
                break
        if layout is None:
            layout = plan([n for _, n, _ in entries], limits)
        if layout is None:
            raise ValueError(
                "Fresh shards exhausted without an exact whole-dialog packing"
            )
        stats = write_dataset(tmp, spool, entries, layout, limits, tags)
    (tmp / "candidates.tmp").unlink()
    if stats["tokens"] != BUDGET:
        raise ValueError("Wrong target count")
    stats.update(
        source=SOURCE,
        source_revision=meta["source_revision"],
        seed=SEED,
        excluded_shards=meta["sampled_shards"],
        sampled_shards=used,
        excluded_dataset_sha256=meta["sha256"]["tokens.bin"],
        rejected=dict(counts),
        model=CONTINUE_MODEL,
        model_revision=CONTINUE_REVISION,
        tokenizer=CONTINUE_MODEL,
        tokenizer_revision=CONTINUE_REVISION,
        tokenizers_version="1.0.0",
        tool_format=TOOL_FORMAT,
        conversation_filter=FILTER,
        eos=tags[1],
        loss_types={"normal": 0, "reasoning": 1, "user": 2},
        packing=WHOLE,
        context=CTX,
        sha256={},
    )
    for path in tmp.glob("*.bin"):
        with path.open("rb") as f:
            stats["sha256"][path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    (tmp / "manifest.json").write_text(json.dumps(stats, indent=2))
    card = (
        Path(__file__).with_name("DATASET.md").read_text().split("Raw JSON shards")[0]
    )
    (tmp / "README.md").write_text(
        card
        + """
This continuation dataset excludes the previous 2B run's shards and exact
tokenized conversations. It contains 500M complete targets from fresh
conversations of at most 32,768 tokens. Length matching affects sampling.
Use the continuation schedule in packed.py. Every pack starts and ends at a
conversation boundary, including the shorter tails at 350M, 400M, 450M and 500M.
The manifest records token and loss formats, source revisions and checksums.
"""
    )
    print(json.dumps(stats, indent=2))


def main():
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", type=Path, default=Path("data/2b-tools"))
    parser.add_argument("--out", type=Path, default=Path("data/500m-fresh-32k"))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.out.exists() or min(args.threads, args.batch_size) < 1:
        parser.error(
            "Choose a fresh output directory and positive threads and batch size"
        )
    meta = json.loads((args.previous / "manifest.json").read_text())
    if (
        meta["source"] != SOURCE
        or meta["tokens"] != 2_000_000_000
        or meta.get("tool_format") != TOOL_FORMAT
    ):
        parser.error("Expected the original 2B tools dataset")
    sha = meta["source_revision"]
    tok = AutoTokenizer.from_pretrained(CONTINUE_MODEL, revision=CONTINUE_REVISION)
    engine = load_engine(
        hf_hub_download(CONTINUE_MODEL, "tokenizer.json", revision=CONTINUE_REVISION),
        args.threads,
    )
    info = HfApi().dataset_info(SOURCE, revision=sha)
    names = [
        s.rfilename
        for s in info.siblings
        if s.rfilename.startswith("json/") and s.rfilename.endswith(".json")
    ]
    fs = HfFileSystem()

    def open_shard(name):
        return fs.open(f"datasets/{SOURCE}@{sha}/{name}", "rb", block_size=16 << 20)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        build(args, Path(tmp), meta, names, open_shard, tok, engine)
        Path(tmp).rename(args.out)


if __name__ == "__main__":
    main()

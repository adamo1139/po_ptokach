"""Measure frozen SFT v2 margins on the exact prefixes used by FTPO."""

import argparse
import hashlib
import json
import os
import random
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from prepare_ftpo import WEIGHTS, checksum, packed_logits, packs, partition
from train_ftpo import selection


def margins(logits, records):
    # Gather only the chosen/rejected scores and transfer once per pack.
    ids = [[r["chosen"], *r["rejected"]] for r in records]
    width = max(map(len, ids))
    index = torch.tensor(
        [x + [0] * (width - len(x)) for x in ids], device=logits.device
    )
    scores = logits.gather(1, index).float()
    delta = (scores[:, :1] - scores[:, 1:]).cpu().numpy()
    return [d[: len(x) - 1].tolist() for d, x in zip(delta, ids, strict=True)]


def stats(values):
    # Each record contributes equally, even when it has four rejected tokens.
    counts = np.array([len(v) for v in values])
    d = np.concatenate(values)
    w = np.repeat(1.0 / counts, counts)
    gap = 2 - d
    loss = np.logaddexp(0, gap) * np.clip(gap / 2, 0, 1)
    worst = np.minimum.reduceat(d, np.cumsum(counts) - counts)

    def mean(x):
        return float(np.average(x, weights=w))

    return dict(
        records=len(values),
        comparisons=len(d),
        win=mean(d > 0),
        satisfied=mean(d >= 2),
        positive_loss=mean(d < 2),
        at_margin=mean(d == 2),
        # PyTorch clamp passes the derivative through at its exact lower bound.
        active=mean(d <= 2),
        preference_loss=mean(loss),
        mean_margin=mean(d),
        hard_negatives=int((d < 0).sum()),
        ties=int((d == 0).sum()),
        active_comparisons=int((d <= 2).sum()),
        hard_records=int((worst < 0).sum()),
        active_records=int((worst <= 2).sum()),
        hardest_margin_p10_p50_p90=np.percentile(worst, [10, 50, 90]).tolist(),
    )


def length_bucket(row):
    bins = (0, 512, 2048, 8192, 16384, 32769)
    n = row["reasoning_tokens"]
    return next(f"{lo}-{hi - 1}" for lo, hi in zip(bins, bins[1:]) if lo <= n < hi)


def sample_split(rows, indices, percent, seed):
    """Allocate the rounded split total proportionally by task and length."""
    groups = {}
    for i in indices:
        row = rows[i]
        groups.setdefault((row["kind"], length_bucket(row)), []).append(i)
    target = max(1, (len(indices) * percent + 50) // 100)
    counts = {key: len(group) * percent // 100 for key, group in groups.items()}
    ranked = sorted(groups, key=lambda key: (-(len(groups[key]) * percent % 100), key))
    for key in ranked[: target - sum(counts.values())]:
        counts[key] += 1
    rng = random.Random(seed)
    return sorted(
        i for key in sorted(groups) for i in rng.sample(groups[key], counts[key])
    )


def summarize(rows, scores, indices):
    groups = {}
    for i in indices:
        r = rows[i]
        bucket = length_bucket(r)
        for key in ("all", r["kind"], f"all/{bucket}", f"{r['kind']}/{bucket}"):
            groups.setdefault(key, []).append(scores[i])
    return {key: stats(groups[key]) for key in sorted(groups)}


def checked(line, i, row):
    index, values = json.loads(line)
    if (
        index != i
        or len(values) != len(row["rejected"])
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Invalid cached scores for dialog {i}")
    return values


def resume(path, indices, rows):
    with path.open("a+b") as f:
        f.seek(0)
        for done, i in enumerate(indices):
            start = f.tell()
            line = f.readline()
            if not line.endswith(b"\n"):
                f.truncate(start)
                return done
            checked(line, i, rows[i])
        if f.read(1):
            raise ValueError(f"Extra scores in {path}")
    return len(indices)


def read_pairs(path):
    with (path / "pairs.jsonl").open() as f:
        return [json.loads(line) for line in f]


def worker(rank, args, groups, out):
    from network import install_packed_conv
    from train import verify_packing
    from transformers import AutoModelForCausalLM

    rows = read_pairs(args.data)
    indices = groups[rank]
    path = out / f"gpu-{rank}.jsonl"
    done = resume(path, indices, rows)
    if done == len(indices):
        return
    torch.cuda.set_device(rank)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": rank},
    )
    model.requires_grad_(False)
    install_packed_conv(model)
    verify_packing(model)
    model.eval()
    tokens = np.memmap(args.data / "tokens.bin", mode="r", dtype="<u4")
    lengths = [{"kind": "close", "close": row["prefix_length"]} for row in rows]
    sizes = [rows[i]["prefix_length"] for i in indices]
    with (
        torch.inference_mode(),
        path.open("a") as f,
        tqdm(
            total=sum(sizes),
            initial=sum(sizes[:done]),
            desc=f"Audit GPU {rank}",
            position=rank,
            unit="tok",
            unit_scale=True,
            mininterval=2,
        ) as bar,
    ):
        for group, size in packs(indices[done:], lengths, args.tokens, 256):
            records = [rows[i] for i in group]
            inputs = [
                tokens[r["offset"] : r["offset"] + r["prefix_length"]] for r in records
            ]
            logits = packed_logits(model, inputs, [[len(x)] for x in inputs])
            batch = margins(torch.cat(logits), records)
            for i, values in zip(group, batch, strict=True):
                print(json.dumps([i, values], allow_nan=False), file=f)
            f.flush()
            bar.update(size)


def write_filtered(source, out, rows, split, scores):
    kept, filtered_scores, train = [], {}, []
    for i in split["train"]:
        row = rows[i]
        # Preserve signal for long closures and controls against early stopping.
        threshold = (
            2
            if row["kind"] == "continue"
            or (row["kind"] == "close" and row["reasoning_tokens"] >= 8192)
            else 1
        )
        pairs = [
            (token, gap)
            for token, gap in zip(row["rejected"], scores[i], strict=True)
            if gap < threshold
        ]
        if pairs:
            train.append(len(kept))
            filtered_scores[len(kept)] = [gap for _, gap in pairs]
            kept.append(
                dict(row, dialog=len(kept), rejected=[token for token, _ in pairs])
            )
    if not train:
        raise ValueError("No training records passed margin filtering")
    held = list(range(len(kept), len(kept) + len(split["holdout"])))
    for i in split["holdout"]:
        kept.append(dict(rows[i], dialog=len(kept)))
    manifest = json.loads((source / "manifest.json").read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        (stage / "tokens.bin").symlink_to((source / "tokens.bin").resolve())
        with (stage / "pairs.jsonl").open("w") as f:
            for row in kept:
                print(json.dumps(row), file=f)
        hashes = {
            "tokens.bin": split["sha256"]["tokens.bin"],
            "pairs.jsonl": checksum(stage / "pairs.jsonl"),
        }
        manifest.update(dialogs=len(kept), preferences=len(kept), sha256=hashes)
        for name, value in (
            ("manifest.json", manifest),
            (
                "english.json",
                dict(
                    split,
                    train=train,
                    holdout=held,
                    counts={"english": len(kept)},
                    sha256=hashes,
                ),
            ),
            (
                "signal.json",
                dict(
                    source=split["sha256"],
                    before=summarize(rows, scores, split["train"]),
                    after=summarize(kept, filtered_scores, train),
                ),
            ),
        ):
            (stage / name).write_text(json.dumps(value, indent=2))
        stage.rename(out)
    print(
        f"Saved {len(train):,} training rows and {len(held):,} untouched holdout preferences to {out}"
    )
    print(json.dumps(summarize(kept, filtered_scores, train)["all"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--tokens", type=int, default=int(os.getenv("FTPO_MINE_TOKENS", "65536"))
    )
    parser.add_argument("--percent", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--filter-out", type=Path)
    args = parser.parse_args()
    if args.filter_out and args.filter_out.exists():
        selection(args.filter_out, args.filter_out / "english.json")
        return
    if not 1 <= args.percent <= 100:
        parser.error("--percent must be between 1 and 100")
    workers = torch.cuda.device_count()
    if not workers or args.tokens < 1:
        parser.error("Expected CUDA devices and a positive pack budget")
    split = selection(args.data, args.data / "english.json")
    print("Verifying SFT v2 and mined preferences…", flush=True)
    for name, h in split["sha256"].items():
        if checksum(args.data / name) != h:
            raise ValueError(f"Changed dataset file {name}")
    if checksum(args.model / "model.safetensors") != WEIGHTS:
        raise ValueError("Expected frozen SFT v2 weights")
    rows = read_pairs(args.data)
    tokens = np.memmap(args.data / "tokens.bin", mode="r", dtype="<u4")
    if len(split["train"]) + len(split["holdout"]) != len(rows):
        raise ValueError("Expected the complete English dataset")
    sample = {
        name: sample_split(rows, split[name], args.percent, args.seed)
        for name in ("train", "holdout")
    }
    base_cache = f"{WEIGHTS}-{split['sha256']['pairs.jsonl']}-{workers}-v1"
    scores = {}
    if args.filter_out:
        # Locate the previous sampled audit by its original cache key.
        previous_key = hashlib.sha256(
            (base_cache + json.dumps(sample, sort_keys=True)).encode()
        ).hexdigest()[:16]
        previous_groups = partition(
            [
                {"close": rows[i]["prefix_length"]}
                for i in sorted(sample["train"] + sample["holdout"])
            ],
            workers,
        )
        previous_ids = sorted(sample["train"] + sample["holdout"])
        for rank, group in enumerate(previous_groups):
            path = Path("runs/ftpo-signal") / previous_key / f"gpu-{rank}.jsonl"
            if path.is_file():
                with path.open() as f:
                    for j, line in zip(group, f):
                        if not line.endswith("\n"):
                            break
                        i = previous_ids[j]
                        scores[i] = checked(line, i, rows[i])
        sample = {"train": split["train"], "holdout": []}
        print(f"Reusing {sum(i in scores for i in split['train']):,} training scores")
    ids = sorted(sample["train"] + sample["holdout"])
    for i in ids:
        r = rows[i]
        if (
            r["dialog"] != i
            or not 0 < r["prefix_length"] <= 32768
            or not r["rejected"]
            or tokens[r["offset"] + r["prefix_length"]] != r["chosen"]
        ):
            raise ValueError(f"Invalid prefix {i}")
    ids = [i for i in ids if i not in scores]
    parts = partition([{"close": rows[i]["prefix_length"]} for i in ids], workers)
    groups = [[ids[j] for j in group] for group in parts]
    cache = f"{WEIGHTS}-{split['sha256']['pairs.jsonl']}-{workers}-v1"
    if args.filter_out:
        cache += "-filter-" + json.dumps(ids)
    elif len(ids) != len(rows):
        cache += json.dumps(sample, sort_keys=True)
    key = hashlib.sha256(cache.encode()).hexdigest()[:16]
    out = Path("runs/ftpo-signal") / key
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"Frozen baseline on {workers} GPUs, {len(ids):,}/{len(rows):,} records. Scores in {out}",
        flush=True,
    )
    torch.multiprocessing.spawn(worker, args=(args, groups, out), nprocs=workers)
    for rank, indices in enumerate(groups):
        with (out / f"gpu-{rank}.jsonl").open() as f:
            for i, line in zip(indices, f, strict=True):
                scores[i] = checked(line, i, rows[i])
    if args.filter_out:
        write_filtered(args.data, args.filter_out, rows, split, scores)
        return
    report = dict(
        sampling=dict(percent=args.percent, seed=args.seed, ids=sample),
        revision=args.revision,
        model_sha256=WEIGHTS,
        dataset=split["sha256"],
        selection=checksum(args.data / "english.json"),
    )
    for name in ("train", "holdout"):
        report[name] = summarize(rows, scores, sample[name])
        print(
            f"\n{name:22} records    win  >=2.0   grad%    loss    mean   hard   active   worst margin p10/p50/p90"
        )
        for key, m in report[name].items():
            quantiles = " ".join(f"{v:6.2f}" for v in m["hardest_margin_p10_p50_p90"])
            print(
                f"{key:22} {m['records']:7} {m['win']:6.1%} {m['satisfied']:6.1%} {m['active']:6.1%} {m['preference_loss']:7.4f} "
                f"{m['mean_margin']:7.2f} {m['hard_records']:6} {m['active_records']:8}  {quantiles}"
            )
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print("Saved", out / "summary.json")


if __name__ == "__main__":
    main()

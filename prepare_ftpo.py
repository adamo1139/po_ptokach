"""Fresh Step SFT decision points for token-level reasoning closure preferences."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

from prepare import FILTER, SOURCE, TOOL_FORMAT, batches, encode_batch, load_engine
from prepare_continue import CTX, complete, digest, fresh_shards

MODEL = Path(__file__).resolve().parents[1] / "pica-merge/loopy-pica-1.7B-SFT-v2"
WEIGHTS = "5fc2b895436a09fbd162c9195f029f0cfdde4e4c328a09de5bce1285e548ced1"
SEED = 42


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def previous(paths):
    old, new = [json.loads((p / "manifest.json").read_text()) for p in paths]
    if (old["tokens"], new["tokens"]) != (2_000_000_000, 500_000_000) or (
        old["source_revision"] != new["source_revision"]
        or new["excluded_dataset_sha256"] != old["sha256"]["tokens.bin"]
        or set(old["sampled_shards"]) != set(new["excluded_shards"])
    ):
        raise ValueError("Expected the matching 2B and 500M datasets")
    for m in (old, new):
        if (
            m["source"] != SOURCE
            or not m["sampled_shards"]
            or m["tool_format"] != TOOL_FORMAT
            or m["conversation_filter"] != FILTER
            or m["loss_types"] != {"normal": 0, "reasoning": 1, "user": 2}
        ):
            raise ValueError("Incompatible Step SFT dataset")
    return old, new


def first_user(ids, mask):
    # Compare user content independently of system messages and tool schemas.
    user = mask == 2
    a = int(user.argmax())
    if not user[a]:
        return None
    n = int(user[a:].argmin())
    return digest(ids[a : a + n] if n else ids[a:])


def traces(ids, mask):
    edges = np.flatnonzero(np.diff(mask == 1, prepend=False, append=False))
    return {digest(ids[a:b]) for a, b in edges.reshape(-1, 2)}


def index_previous(paths, manifests):
    seen = set()
    for path, meta in zip(paths, manifests, strict=True):
        for name in ("tokens.bin", "starts.bin", "loss_types.bin"):
            print(f"Checking {path / name}", flush=True)
            if checksum(path / name) != meta["sha256"][name]:
                raise ValueError(f"Bad checksum for {path / name}")
        ids = np.memmap(path / "tokens.bin", mode="r", dtype="<u4")
        masks = np.memmap(path / "loss_types.bin", mode="r", dtype="u1")
        starts = np.fromfile(path / "starts.bin", dtype="<u8").astype(np.int64)
        if (
            len(ids) != len(masks)
            or len(ids) != meta["tokens"]
            or len(starts) != meta["dialogs"]
        ):
            raise ValueError(f"Incomplete dataset {path}")
        for a, b in tqdm(
            zip(starts, np.r_[starts[1:], len(ids)]),
            total=len(starts),
            desc=f"Index {path}",
        ):
            seen.add(first_user(ids[a:b], masks[a:b]))
            seen.add(digest(ids[a:b]))
            seen.update(traces(ids[a:b], masks[a:b]))
    return seen


def decisions(ids, tags, punctuation, rng):
    """Use only the last assistant turn, retaining all prior conversation context."""
    opening, closing = tags[2:4]
    begin = int(np.flatnonzero(ids == opening)[-1]) + 1
    close = int(np.flatnonzero(ids == closing)[-1])
    # Pick a sentence-like boundary with at least 16 reasoning tokens on either side.
    choices = np.flatnonzero(punctuation[ids[begin:close]]) + begin + 1
    choices = choices[(choices >= begin + 16) & (choices <= close - 16)]
    if not len(choices):
        return None
    return (
        sorted(rng.sample(choices.tolist(), min(len(choices), 4))),
        close,
        close - begin,
    )


def collect(args, path, manifests, names, open_shard, tok, engine, seen):
    rng = random.Random(SEED)
    excluded = sorted(set().union(*(m["sampled_shards"] for m in manifests)))
    tags = tuple(
        engine.token_to_id(t)
        for t in ("<|startoftext|>", "<|im_end|>", "<think>", "</think>")
    )
    tags += tuple(engine.encode("\n", add_special_tokens=False).ids)
    if len(tags) != 5 or None in tags or any(tags[1] != m["eos"] for m in manifests):
        raise ValueError("Incompatible tokenizer")
    punctuation = np.zeros(len(tok), dtype=bool)
    # LFM3 byte-level vocabulary represents CJK punctuation as encoded bytes.
    for token, i in tok.get_vocab().items():
        punctuation[i] = token.rstrip("ĊĠ").endswith(
            (".", "!", "?", "。", "！", "？", "ãĢĤ", "ï¼ģ", "ï¼Ł")
        )
    rows, used = [], []
    rejected = Counter()
    offset = 0
    with (
        (path / "tokens.bin").open("wb") as out,
        tqdm(total=args.dialogs, desc="Fresh FTPO dialogs") as bar,
    ):
        for name in fresh_shards(names, excluded):
            used.append(name)
            bar.set_postfix_str(name)
            with open_shard(name) as stream:
                for batch in batches(
                    stream, random.Random(f"{SEED}/{name}"), 1.0, args.batch_size
                ):
                    valid = [
                        m
                        for m in batch
                        if m[-1]["role"] == "assistant"
                        and isinstance(m[-1].get("content"), str)
                        and m[-1]["content"].strip()
                        and not m[-1].get("tool_calls")
                    ]
                    rejected["no_final_text"] += len(batch) - len(valid)
                    if not valid:
                        continue
                    for ids, mask in encode_batch(tok, engine, valid):
                        if not complete(ids, mask, tags):
                            rejected["oversize_or_incomplete"] += 1
                            continue
                        prompt = first_user(ids, mask)
                        key = digest(ids)
                        if prompt is None or prompt in seen or key in seen:
                            rejected["duplicate_or_no_user"] += 1
                            continue
                        reasoning = traces(ids, mask)
                        if not reasoning.isdisjoint(seen):
                            rejected["duplicate_trace"] += 1
                            continue
                        positions = decisions(ids, tags, punctuation, rng)
                        if not positions:
                            rejected["no_intermediate_boundary"] += 1
                            continue
                        mids, close, reasoning_tokens = positions
                        seen.update((prompt, key))
                        seen.update(reasoning)
                        rows.append(
                            dict(
                                offset=offset,
                                length=len(ids),
                                mids=mids,
                                reasoning_tokens=reasoning_tokens,
                                close=close,
                                shard=name,
                            )
                        )
                        out.write(ids)
                        offset += len(ids)
                        bar.update()
                        if len(rows) == args.dialogs:
                            break
                    if len(rows) == args.dialogs:
                        break
            if len(rows) == args.dialogs:
                break
    if len(rows) != args.dialogs:
        raise ValueError("Exhausted unused shards before meeting the requested count")
    rng.shuffle(rows)
    assign(rows)
    with (path / "dialogs.jsonl").open("w") as out:
        for row in rows:
            print(json.dumps(row), file=out)
    meta = dict(
        format="ftpo_candidates_v2",
        eos=tags[1],
        source=SOURCE,
        source_revision=manifests[0]["source_revision"],
        excluded_shards=excluded,
        sampled_shards=used,
        excluded_datasets=[m["sha256"]["tokens.bin"] for m in manifests],
        model="RockTheBoat/loopy-pica-1.7B-SFT-v2",
        model_sha256=WEIGHTS,
        tokenizer_sha256=checksum(args.model / "tokenizer.json"),
        template_sha256=checksum(args.model / "chat_template.jinja"),
        dialogs=len(rows),
        tokens=offset,
        context=CTX,
        seed=SEED,
        opening=tags[2],
        closing=tags[3],
        rejected=dict(rejected),
        sha256={n: checksum(path / n) for n in ("tokens.bin", "dialogs.jsonl")},
    )
    (path / "source.json").write_text(json.dumps(meta, indent=2))


MIX = ("close", "continue", "answer", "continue", "close")


def assign(rows):
    # Every consecutive five examples by final trace length get a 2:2:1 mix.
    order = sorted(range(len(rows)), key=lambda i: rows[i]["reasoning_tokens"])
    rng = random.Random(SEED)
    for start in range(0, len(order), 5):
        group = order[start : start + 5]
        rng.shuffle(group)
        for i, kind in zip(group, MIX):
            rows[i]["kind"] = kind


def partition(rows, workers):
    # Keep one full replica per device and balance estimated prefill cost.
    import heapq

    groups = [[] for _ in range(workers)]
    heap = [(0, r) for r in range(workers)]
    for i in sorted(range(len(rows)), key=lambda i: rows[i]["close"], reverse=True):
        cost, r = heapq.heappop(heap)
        n = rows[i]["close"]
        groups[r].append(i)
        heapq.heappush(heap, (cost + n + n * n // CTX, r))
    return groups


def positions(row):
    if row["kind"] == "continue":
        return row["mids"]
    if row["kind"] == "answer":
        return [row["close"], row["close"] + 1]
    return [row["close"]]


def choose(ids, row, meta, logits, allowed, restarts, k):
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


def worker(rank, groups, path, model_dir, meta, device, k, work):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    part = work / f"{rank}.jsonl"
    if part.exists():
        return
    if device == "cuda":
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    excluded = (
        set(tok.all_special_ids)
        | set(tok.get_added_vocab().values())
        | {meta["opening"], meta["closing"], meta["eos"]}
    )
    allowed = torch.tensor(
        sorted(set(tok.get_vocab().values()) - excluded), device=device
    )
    restarts = set()
    for word in ("Wait", "Hmm", "Maybe", "Perhaps"):
        for prefix in ("", " "):
            enc = tok.encode(prefix + word, add_special_tokens=False)
            if len(enc) == 1:
                restarts.add(enc[0])
    rows = read_rows(path)
    tokens = np.memmap(path / "tokens.bin", mode="r", dtype="<u4")
    tmp = part.with_suffix(".tmp")
    with torch.inference_mode(), tmp.open("w") as out:
        for i in tqdm(
            groups[rank], desc=f"Mine {device}", position=rank, mininterval=2
        ):
            row = rows[i]
            start = row["offset"]
            ids = tokens[start : start + row["length"]]
            targets = positions(row)
            # LFM3 is causal. Logits at t-1 predict target t, including when
            # evaluating multiple candidate positions in the same forward.
            x = torch.tensor(ids[: max(targets)].astype(np.int64), device=device)[None]
            keep = torch.tensor(targets, device=device) - 1
            logits = model(x, use_cache=False, logits_to_keep=keep).logits[0]
            record = choose(ids, row, meta, logits, allowed, restarts, k)
            print(json.dumps(dict(dialog=i, **record)), file=out)
    tmp.replace(part)


def read_rows(path):
    return [
        json.loads(line) for line in (path / "dialogs.jsonl").read_text().splitlines()
    ]


def publish(path, meta, rows, work, groups, k):
    tokens = np.memmap(path / "tokens.bin", mode="r", dtype="<u4")
    records = [None] * len(rows)
    for rank, indices in enumerate(groups):
        with (work / f"{rank}.jsonl").open() as f:
            for i, line in zip(indices, f, strict=True):
                record = json.loads(line)
                row = rows[i]
                pos = record["prefix_length"]
                if (
                    record["dialog"] != i
                    or records[i] is not None
                    or record["kind"] != row["kind"]
                    or record["offset"] != row["offset"]
                    or pos not in positions(row)
                    or (row["kind"] == "answer" and pos != row["close"] + 1)
                    or not 0 < pos < row["length"]
                    or record["chosen"] != tokens[row["offset"] + pos]
                    or not record["rejected"]
                    or record["chosen"] in record["rejected"]
                ):
                    raise ValueError(f"Bad mined preference for dialog {i}")
                records[i] = record
    if len(records) != meta["dialogs"] or None in records:
        raise ValueError("Incomplete mining")
    counts = Counter(r["kind"] for r in records)
    if counts != Counter(MIX[i % 5] for i in range(len(rows))):
        raise ValueError("Wrong preference mix")
    with (path / "pairs.jsonl.tmp").open("w") as out:
        for record in records:
            print(json.dumps(record), file=out)
    (path / "pairs.jsonl.tmp").replace(path / "pairs.jsonl")
    meta["sha256"]["pairs.jsonl"] = checksum(path / "pairs.jsonl")
    meta.update(
        format="ftpo_closure_v2",
        counts=dict(counts),
        competing_tokens=k,
        preferences=len(records),
        workers=len(groups),
        answer_restart_candidates=sum(
            r["kind"] == "answer" and len(r["rejected"]) > 3 for r in records
        ),
    )
    (path / "manifest.tmp").write_text(json.dumps(meta, indent=2))
    (path / "manifest.tmp").replace(path / "manifest.json")
    print(path, dict(counts), flush=True)


def mine(path, model_dir, device, k, workers):
    import torch

    meta = json.loads((path / "source.json").read_text())
    if meta.get("format") != "ftpo_candidates_v2" or meta["model_sha256"] != WEIGHTS:
        raise ValueError(
            "Recollect with prepare_ftpo.py --stage collect in a new directory"
        )
    for name in ("tokens.bin", "dialogs.jsonl"):
        if checksum(path / name) != meta["sha256"][name]:
            raise ValueError(f"Modified input {name}")
    if (
        checksum(model_dir / "tokenizer.json") != meta["tokenizer_sha256"]
        or checksum(model_dir / "chat_template.jinja") != meta["template_sha256"]
        or checksum(model_dir / "model.safetensors") != WEIGHTS
    ):
        raise ValueError("Expected the verified local SFT v2 merge")
    rows = read_rows(path)
    if workers > len(rows) or (workers > 1 and device != "cuda"):
        raise ValueError("Use one CUDA worker per GPU, at most one worker per dialog")
    if device == "cuda" and torch.cuda.device_count() < workers:
        raise ValueError(f"Need {workers} visible GPUs")
    groups = partition(rows, workers)
    # Reuse completed worker files only for identical input, code and options.
    key = (
        checksum(path / "source.json")
        + checksum(Path(__file__))
        + f"-{workers}-{k}-{device}"
    )
    work = path / (".mine-" + hashlib.sha256(key.encode()).hexdigest()[:20])
    work.mkdir(exist_ok=True)
    args = (groups, path, model_dir, meta, device, k, work)
    if workers > 1:
        torch.multiprocessing.spawn(worker, args=args, nprocs=workers)
    else:
        worker(0, *args)
    publish(path, meta, rows, work, groups, k)
    for rank in range(workers):
        (work / f"{rank}.jsonl").unlink()
    work.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/ftpo-50k"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--previous",
        nargs=2,
        type=Path,
        default=[Path("data/2b-tools"), Path("data/500m-fresh-32k")],
    )
    parser.add_argument("--dialogs", type=int, default=50000)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=["all", "collect", "mine"], default="all")
    args = parser.parse_args()
    if min(args.dialogs, args.threads, args.batch_size, args.top_k, args.workers) < 1:
        parser.error("Counts must be positive")
    if (args.out / "manifest.json").exists() or (
        args.stage != "mine" and args.out.exists()
    ):
        parser.error(
            "Choose a fresh --out or use --stage mine on an unmined collection"
        )
    from transformers import AutoTokenizer

    if args.stage != "mine":
        from huggingface_hub import HfApi, HfFileSystem

        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        engine = load_engine(args.model / "tokenizer.json", args.threads)
        manifests = previous(args.previous)
        rev = manifests[0]["source_revision"]
        names = [
            s.rfilename
            for s in HfApi().dataset_info(SOURCE, revision=rev).siblings
            if s.rfilename.startswith("json/") and s.rfilename.endswith(".json")
        ]
        fs = HfFileSystem()

        def open_shard(name):
            return fs.open(f"datasets/{SOURCE}@{rev}/{name}", "rb", block_size=16 << 20)

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            collect(
                args,
                Path(tmp),
                manifests,
                names,
                open_shard,
                tok,
                engine,
                index_previous(args.previous, manifests),
            )
            Path(tmp).rename(args.out)
    if args.stage != "collect":
        mine(args.out, args.model, args.device, args.top_k, args.workers)


if __name__ == "__main__":
    main()

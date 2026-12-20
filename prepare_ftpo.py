"""Fresh Step SFT decision points for token-level reasoning closure preferences."""

import argparse
from collections import Counter
import hashlib
import gzip
import os
from contextlib import closing, nullcontext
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


def index_previous(paths, manifests, prior_prompts=None):
    seen = set()
    if prior_prompts is None:
        prior_prompts = seen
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
            prior_prompts.add(first_user(ids[a:b], masks[a:b]))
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


def encoded_shard(open_shard, name, args, tok, engine, pool, rejected):
    if pool is not None:
        from ftpo_large import screened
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
            encoded = encode_batch(tok, engine, valid)
            if pool is not None:
                encoded = screened(encoded, pool, rejected)
            yield from encoded


def collect(
    args,
    path,
    manifests,
    names,
    open_shard,
    tok,
    engine,
    seen,
    pool=None,
    screening=None,
    prior_prompts=None,
):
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
    order = fresh_shards(names, excluded)
    fresh_count = len(order)
    if prior_prompts is None:
        prior_prompts = set()
    if pool is not None:
        import ftpo_large as large

        header = engine.encode("<|im_start|>user", add_special_tokens=False).ids
        large.index_pilot(manifests[-1], seen, tags, header, prior_prompts)
        order = order + order
        identity = [
            args.dialogs,
            checksum(args.model / "tokenizer.json"),
            checksum(args.model / "chat_template.jinja"),
            *[m["sha256"]["tokens.bin"] for m in manifests],
            screening["language_model"],
        ]
        rows, used, rejected, offset = large.restore(
            path, order, seen, tags, header, identity
        )
    with (
        (path / "tokens.bin").open("ab" if pool is not None else "wb") as out,
        tqdm(total=args.dialogs, initial=len(rows), desc="Fresh FTPO dialogs") as bar,
    ):
        for name in order[len(used) :]:
            if len(rows) == args.dialogs:
                break
            if pool is not None:
                rng = random.Random(f"{SEED}/positions/{name}")
                start, before = len(rows), rejected.copy()
            fallback = len(used) >= fresh_count
            if fallback and len(used) == fresh_count:
                tqdm.write(
                    "Fresh prompts exhausted. Allowing earlier prompts with unseen traces."
                )
            used.append(name)
            bar.set_postfix_str(name)
            encoded = encoded_shard(open_shard, name, args, tok, engine, pool, rejected)
            cache = nullcontext()
            if pool is not None:
                reserve_path = path / f"{(len(used) - 1) % fresh_count:04d}.reserve.gz"
                if fallback:
                    if reserve_path.exists():
                        encoded = large.deferred(reserve_path)
                else:
                    cache = gzip.open(reserve_path, "wb", compresslevel=1)
            with cache as reserve, closing(encoded):
                for ids, mask in encoded:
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
                    if prompt in prior_prompts and not fallback:
                        large.defer(reserve, ids, mask)
                        rejected["deferred_prior_prompt"] += 1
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
                    if pool is not None:
                        rows[-1]["digest"] = key.hex()
                        rows[-1]["prior_prompt"] = prompt in prior_prompts
                    out.write(ids)
                    offset += len(ids)
                    bar.update()
                    if len(rows) == args.dialogs:
                        break
            if pool is not None:
                large.checkpoint(
                    path, name, rows[start:], rejected - before, out, identity
                )
                tqdm.write(
                    f"{'Fallback' if fallback else 'Fresh'} {(len(used) - 1) % fresh_count + 1}/{fresh_count} shards, {len(rows):,} eligible English dialogs"
                )
            if len(rows) == args.dialogs:
                break
    if len(rows) != args.dialogs:
        raise ValueError(
            f"Exhausted unused shards: collected {len(rows):,}/{args.dialogs:,}. No records repeated."
        )
    if pool is not None:
        rng = random.Random(SEED)
        screening["prior_prompt_count"] = sum(row["prior_prompt"] for row in rows)
        screening["shard_passes"] = len(used)
        used = list(dict.fromkeys(used))
        for row in rows:
            del row["digest"]
    write_candidates(
        path,
        args.model,
        manifests,
        excluded,
        used,
        rows,
        offset,
        tags,
        rejected,
        screening,
        rng,
    )


def write_candidates(
    path, model, manifests, excluded, used, rows, offset, tags, rejected, screening, rng
):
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
        tokenizer_sha256=checksum(model / "tokenizer.json"),
        template_sha256=checksum(model / "chat_template.jinja"),
        dialogs=len(rows),
        tokens=offset,
        context=CTX,
        seed=SEED,
        opening=tags[2],
        closing=tags[3],
        rejected=dict(rejected),
        sha256={n: checksum(path / n) for n in ("tokens.bin", "dialogs.jsonl")},
    )
    meta.update(screening or {})
    (path / "source.tmp").write_text(json.dumps(meta, indent=2))
    (path / "source.tmp").replace(path / "source.json")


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


def choose_pack(inputs, rows, meta, logits, allowed, restarts, k):
    """Score each task in batches and transfer only the selected IDs once per pack."""
    import torch

    groups = {}
    for i, (ids, row, scores) in enumerate(zip(inputs, rows, logits, strict=True)):
        if ids[row["close"]] != meta["closing"] or len(scores) != len(positions(row)):
            raise ValueError("Invalid decision boundary")
        groups.setdefault((row["kind"], len(scores)), []).append(i)
    results, checks, layout = [], [], []
    for (kind, count), indices in groups.items():
        scores = torch.cat([logits[i] for i in indices])
        checks.append(torch.isfinite(scores).all())
        if kind == "close":
            subset = scores.index_select(1, allowed)
            selected = allowed[subset.topk(k).indices]
        elif kind == "continue":
            # Compare normalized close probabilities at the candidate boundaries.
            early = scores.float().log_softmax(-1)[:, meta["closing"]]
            selected = early.reshape(-1, count).argmax(-1, keepdim=True)
        elif kind == "answer":
            selected = scores.topk(min(40, scores.shape[-1])).indices.reshape(
                len(indices), -1
            )
        else:
            raise ValueError(kind)
        results.append(selected.flatten())
        layout.append((kind, indices, selected.shape[1]))

    values = torch.cat([torch.stack(checks).all().long().view(1), *results]).tolist()
    if not values[0]:
        raise ValueError("Nonfinite logits")
    cursor = 1
    records = [None] * len(rows)
    for kind, indices, width in layout:
        for i in indices:
            chosen = values[cursor : cursor + width]
            cursor += width
            row, ids = rows[i], inputs[i]
            pos = row["close"]
            if kind == "close":
                bad = chosen
            elif kind == "continue":
                pos = row["mids"][chosen[0]]
                bad = [meta["closing"]]
            else:
                pos += 1
                bad = [meta["opening"], meta["closing"], meta["eos"]]
                before, after = chosen[: width // 2], chosen[width // 2 :]
                # Only reject restarts plausible on both sides of the close.
                for token in after:
                    if token in restarts and token in before and token != ids[pos]:
                        bad.append(token)
                        break
            good = int(ids[pos])
            if good in bad or not bad or not 0 < pos < len(ids):
                raise ValueError("Ambiguous preference")
            records[i] = dict(
                kind=kind,
                offset=row["offset"],
                prefix_length=pos,
                chosen=good,
                rejected=bad,
                reasoning_tokens=row["reasoning_tokens"],
            )
    return records


def packs(indices, rows, limit=16384, max_dialogs=32):
    batch = []
    size = 0
    for i in indices:
        n = max(positions(rows[i]))
        if batch and (size + n > limit or len(batch) >= max_dialogs):
            yield batch, size
            batch, size = [], 0
        batch.append(i)
        size += n
    if batch:
        yield batch, size


def packed_logits(model, inputs, targets):
    """Gather only decision logits. Both attention and convolution reset by dialog."""
    import torch
    from network import forward

    lengths = [max(t) for t in targets]
    cuts = np.cumsum([0, *lengths[:-1]])
    x = np.concatenate([ids[:n] for ids, n in zip(inputs, lengths, strict=True)])
    batch = dict(
        input_ids=torch.from_numpy(x.astype(np.int64))[None],
        position_ids=torch.from_numpy(np.concatenate([np.arange(n) for n in lengths]))[
            None
        ],
        seq_idx=torch.from_numpy(
            np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
        )[None],
    )
    keep = [
        int(offset) + t - 1
        for offset, ts in zip(cuts, targets, strict=True)
        for t in ts
    ]
    keep = torch.tensor(keep, device=model.device)
    hidden = forward(model, batch)
    return model.lm_head(hidden.index_select(0, keep)).split([len(t) for t in targets])


def resume_prefix(tmp, indices, rows, tokens):
    """Check all written records and remove only an incomplete trailing line."""
    if not tmp.exists():
        return 0
    done = 0
    with tmp.open("rb+") as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line.endswith(b"\n"):
                if line:
                    f.truncate(start)
                return done
            r = json.loads(line)
            if done >= len(indices) or r["dialog"] != indices[done]:
                raise ValueError(f"Unexpected dialog in {tmp}")
            validate_record(r, indices[done], rows[indices[done]], tokens)
            done += 1


def validate_record(record, i, row, tokens):
    pos = record["prefix_length"]
    if (
        record["dialog"] != i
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
    fast = device.startswith("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if fast else "sdpa",
        device_map={"": device},
    ).eval()
    if fast:
        from network import install_packed_conv
        from train import verify_packing

        install_packed_conv(model)
        verify_packing(model)
        model.eval()
    excluded = (
        set(tok.all_special_ids)
        | set(tok.get_added_vocab().values())
        | set(meta.get("excluded_negative_ids", []))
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
    indices = groups[rank]
    done = resume_prefix(tmp, indices, rows, tokens)
    lengths = [max(positions(rows[i])) for i in indices]
    limit = int(os.getenv("FTPO_MINE_TOKENS", "65536")) if fast else 1
    cap = int(os.getenv("FTPO_MINE_DIALOGS", "256")) if fast else 1
    if min(limit, cap) < 1:
        raise ValueError("Mining pack limits must be positive")
    if rank == 0 and fast:
        print(
            f"Mining packs up to {limit:,} tokens and {cap} dialogs per GPU", flush=True
        )
    if done:
        tqdm.write(f"{device} recovered {done} complete preferences")
    with (
        torch.inference_mode(),
        tmp.open("a") as out,
        tqdm(
            total=sum(lengths),
            initial=sum(lengths[:done]),
            desc=f"Mine {device}",
            unit="tok",
            unit_scale=True,
            position=rank,
            mininterval=2,
        ) as bar,
    ):
        for group, size in packs(indices[done:], rows, limit, cap):
            inputs = [
                tokens[rows[i]["offset"] : rows[i]["offset"] + rows[i]["length"]]
                for i in group
            ]
            targets = [positions(rows[i]) for i in group]
            if fast:
                logits = packed_logits(model, inputs, targets)
            else:
                x = torch.tensor(inputs[0][:size].astype(np.int64), device=device)[None]
                keep = torch.tensor(targets[0], device=device) - 1
                logits = [model(x, use_cache=False, logits_to_keep=keep).logits[0]]
            records = choose_pack(
                inputs, [rows[i] for i in group], meta, logits, allowed, restarts, k
            )
            del logits
            for i, record in zip(group, records, strict=True):
                print(json.dumps(dict(dialog=i, **record)), file=out)
            out.flush()
            done += len(group)
            status = f"{done}/{len(indices)} dialogs, pack={size:,}"
            if fast:
                status += (
                    f", peak={torch.cuda.max_memory_allocated(rank) / 2**30:.1f}GiB"
                )
            bar.set_postfix_str(status, refresh=False)
            bar.update(size)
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
                validate_record(record, i, row, tokens)
                if records[i] is not None:
                    raise ValueError(f"Duplicate dialog {i}")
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
    # Import compatible worker prefixes only with matching source, GPU count and top-k.
    if device == "cuda":
        import shutil

        for label, code_hash in (
            (
                "packed",
                "3e732ba1465afb1214e86af371f6505687ea69c6e07fe7ec4db5ec3692237483",
            ),
            (
                "sdpa",
                "f31931f485d1647f42d5c0c032910551fb9393e96669100e327443f36cee4ca0",
            ),
        ):
            old_key = (
                checksum(path / "source.json") + code_hash + f"-{workers}-{k}-{device}"
            )
            old = path / (".mine-" + hashlib.sha256(old_key.encode()).hexdigest()[:20])
            imported = 0
            for r in range(workers):
                tmp = work / f"{r}.tmp"
                if tmp.exists() or (work / f"{r}.jsonl").exists():
                    continue
                for suffix in ("jsonl", "tmp"):
                    src = old / f"{r}.{suffix}"
                    if src.is_file():
                        shutil.copyfile(src, tmp)
                        imported += tmp.read_bytes().count(b"\n")
                        break
            if imported:
                print(f"Imported {imported:,} completed {label} records", flush=True)
        meta["backend"] = "flash_attention_2+triton"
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
    parser.add_argument("--english-150k", action="store_true")
    args = parser.parse_args()
    if args.english_150k:
        import ftpo_large as large

        if args.stage != "collect":
            parser.error("--english-150k requires --stage collect")
        args.dialogs = large.TOTAL
        args.out = large.ROOT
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
        if args.english_150k:
            from multiprocessing import get_context

            pilot = json.loads((large.PILOT / "source.json").read_text())
            if (
                pilot["source_revision"] != rev
                or pilot["dialogs"] != 50000
                or pilot["tokenizer_sha256"] != checksum(args.model / "tokenizer.json")
            ):
                raise ValueError("Incompatible pilot dataset")
            manifests = (*manifests, pilot)
            work = args.out.with_suffix(".partial")
            work.mkdir(exist_ok=True)
            screening = large.screen_setup(args.model / "tokenizer.json")
            prior_prompts = set()
            with get_context("fork").Pool(8) as pool:
                collect(
                    args,
                    work,
                    manifests,
                    names,
                    open_shard,
                    tok,
                    engine,
                    index_previous(args.previous, manifests[:2], prior_prompts),
                    pool,
                    screening,
                    prior_prompts,
                )
            for reserve in work.glob("*.reserve.gz"):
                reserve.unlink()
            work.rename(args.out)
            for journal in args.out.glob("*.progress"):
                journal.unlink()
            return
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

"""Stream the raw Step shards, then permute a uniform subset on disk."""

import argparse
import hashlib
import json
import random
import re
import struct
import zlib
from pathlib import Path

import ijson
import numpy as np
from tqdm import tqdm

SOURCE = "stepfun-ai/Step-3.5-Flash-SFT"
MODEL = "LiquidAI/LFM3-1.7B-Base"
START, END = "\ue000TRACE_START\ue000", "\ue000TRACE_END\ue000"


FILTER = "reasoning_every_assistant_v1"


def marked_messages(row):
    """Reject the entire dialog if any assistant turn lacks a trace."""
    messages = []
    assistants = 0
    for turn in row["conversations"]:
        msg = dict(turn)
        if msg["role"] == "assistant":
            assistants += 1
            trace = msg.get("reasoning_content")
            if not isinstance(trace, str) or not trace.strip():
                body = msg.get("content")
                if not isinstance(body, str) or not body.lstrip().startswith("<think>"):
                    return None
                trace, sep, body = body.lstrip()[7:].partition("</think>")
                if not sep or not trace.strip():
                    return None
                msg["content"] = body
            msg["reasoning_content"] = START + trace + END
        messages.append(msg)
    return messages if assistants else None


def encode(tokenizer, row):
    messages = marked_messages(row)
    if messages is None:
        raise ValueError("Missing reasoning on an assistant turn")
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, preserve_thinking=True
    )
    spans = []
    removed = 0
    for m in re.finditer(START + "(.*?)" + END, rendered, re.S):
        start = m.start() - removed
        spans.append((start, start + len(m[1])))
        removed += len(START) + len(END)
    expected = sum(
        bool(t.get("reasoning_content")) for t in messages if t["role"] == "assistant"
    )
    if (
        len(spans) != expected
        or rendered.count(START) != expected
        or rendered.count(END) != expected
    ):
        raise ValueError("Template lost reasoning or marker collision")
    text = rendered.replace(START, "").replace(END, "")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(encoded["input_ids"], dtype="<u4")
    mask = np.zeros(len(ids), dtype=np.uint8)
    if spans:
        left, right = np.asarray(encoded["offset_mapping"]).T
        for a, b in spans:
            selected = (right > a) & (left < b)
            if not selected.any():
                raise ValueError("Reasoning has no mapped tokens")
            mask[selected] = 1
    return ids, mask


def sample_shard(stream, dest, seed, fraction, progress=None):
    position = 0
    rng = random.Random(seed)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as out:
        for row in ijson.items(stream, "item", use_float=True):
            if progress is not None:
                current = stream.tell()
                progress.update(current - position)
                position = current
            if rng.random() < fraction and marked_messages(row) is not None:
                raw = zlib.compress(json.dumps(row, ensure_ascii=False).encode(), 1)
                out.write(struct.pack("<I", len(raw)))
                out.write(raw)
    if progress is not None:
        progress.update(stream.tell() - position)
    tmp.replace(dest)


def shuffled(paths, seed):
    index = []
    for path in paths:
        with path.open("rb") as f:
            while header := f.read(4):
                (size,) = struct.unpack("<I", header)
                index.append((path, f.tell(), size))
                f.seek(size, 1)
    random.Random(seed).shuffle(index)
    for path, pos, size in index:
        with path.open("rb") as f:
            f.seek(pos)
            yield json.loads(zlib.decompress(f.read(size)))


def pack(rows, tokenizer, dest, budget):
    count = dialogs = reasoning = 0
    offsets = []
    with (
        tqdm(
            total=budget,
            desc="Tokenizacja",
            unit="tok",
            unit_scale=True,
            dynamic_ncols=True,
            disable=None,
        ) as progress,
        (dest / "tokens.bin").open("wb") as ids,
        (dest / "reasoning.bin").open("wb") as mask,
    ):
        for row in rows:
            x, m = encode(tokenizer, row)
            if not len(x):
                raise ValueError("Empty tokenized conversation")
            n = min(len(x), budget - count)
            # Do not let the last cut add an entirely prompt-only example.
            if not m[:n].any():
                continue
            offsets.append(count)
            ids.write(x[:n].tobytes())
            mask.write(m[:n].tobytes())
            count += n
            dialogs += 1
            reasoning += int(m[:n].sum())
            progress.set_postfix(rozmowy=dialogs, refresh=False)
            progress.update(n)
            if count == budget:
                np.asarray(offsets, dtype="<u8").tofile(dest / "starts.bin")
                return dict(
                    tokens=count,
                    reasoning_tokens=reasoning,
                    dialogs=dialogs,
                    dialogs_with_reasoning=dialogs,
                    conversation_filter=FILTER,
                )
    raise ValueError(f"Only {count} tokens available. Increase --fraction.")


def main():
    from huggingface_hub import HfApi, HfFileSystem
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=10**9)
    p.add_argument("--fraction", type=float, default=0.125)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--revision", default="main")
    p.add_argument("--source-revision", default="main")
    a = p.parse_args()
    if not 0 < a.fraction <= 1 or a.tokens <= 0:
        p.error("Invalid fraction or token budget")
    print("Ładuję tokenizer i listę plików z Hugging Face…", flush=True)
    api = HfApi()
    model_sha = api.model_info(MODEL, revision=a.revision).sha
    tok = AutoTokenizer.from_pretrained(MODEL, revision=model_sha)
    if not tok.is_fast or tok.eos_token_id is None:
        raise ValueError("Need a fast tokenizer with EOS")
    encode(
        tok,
        {
            "conversations": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "reasoning_content": "test", "content": "Hello"},
            ]
        },
    )
    info = api.dataset_info(SOURCE, revision=a.source_revision, files_metadata=True)
    shards = sorted(
        s.rfilename
        for s in info.siblings
        if s.rfilename.startswith("json/") and s.rfilename.endswith(".json")
    )
    if not shards:
        raise ValueError("Missing raw JSON shards")
    pool = Path("pool") / FILTER / f"{info.sha}-{a.seed}-{a.fraction}"
    pool.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    paths = [pool / f"{i}.dat" for i in range(len(shards))]
    sizes = {s.rfilename: s.size for s in info.siblings}
    total = (
        sum(sizes[name] or 0 for name in shards)
        if all(sizes[name] for name in shards)
        else None
    )
    initial = sum(
        sizes[name] or 0 for name, path in zip(shards, paths) if path.exists()
    )
    with tqdm(
        total=total,
        initial=initial,
        desc="Pobieranie i filtracja",
        unit="B",
        unit_scale=True,
        dynamic_ncols=True,
    ) as progress:
        for i, (name, path) in enumerate(zip(shards, paths), 1):
            if path.exists():
                continue
            progress.set_postfix_str(f"plik {i}/{len(shards)}")
            with fs.open(
                f"datasets/{SOURCE}@{info.sha}/{name}", "rb", block_size=16 << 20
            ) as stream:
                sample_shard(stream, path, f"{a.seed}/{name}", a.fraction, progress)
    a.out.mkdir(parents=True, exist_ok=False)
    stats = pack(shuffled(paths, a.seed), tok, a.out, a.tokens)
    stats.update(
        source=SOURCE,
        source_revision=info.sha,
        seed=a.seed,
        fraction=a.fraction,
        model=MODEL,
        model_revision=model_sha,
        tokenizer=MODEL,
        tokenizer_revision=model_sha,
        eos=tok.eos_token_id,
    )
    print("Obliczam sumy kontrolne…", flush=True)
    stats["sha256"] = {}
    for path in a.out.glob("*.bin"):
        with path.open("rb") as f:
            stats["sha256"][path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    (a.out / "README.md").write_text(Path(__file__).with_name("DATASET.md").read_text())
    (a.out / "manifest.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()

"""Stream randomly ordered Step shards until the target token count is reached."""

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


def normalize_calls(calls):
    """LFM3 expects argument objects in both nested and flat tool calls."""
    if not isinstance(calls, list):
        return None
    result = []
    for call in calls:
        if not isinstance(call, dict):
            return None
        fn = call.get("function", call)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            return None
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args.strip() or "{}")
            except json.JSONDecodeError:
                return None
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return None
        fn = dict(fn, arguments=args)
        result.append(dict(call, function=fn) if "function" in call else fn)
    return result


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
            if msg.get("tool_calls"):
                msg["tool_calls"] = normalize_calls(msg["tool_calls"])
                if msg["tool_calls"] is None:
                    return None
            msg["reasoning_content"] = START + trace + END
        messages.append(msg)
    return messages if assistants else None


def encode(tokenizer, row):
    messages = marked_messages(row)
    if messages is None:
        raise ValueError("Missing reasoning on an assistant turn")
    return encode_messages(tokenizer, messages)


def encode_messages(tokenizer, messages):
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


def collect(shards, open_shard, tokenizer, pool, budget, seed, fraction=1.0):
    """Cache encoded examples by shard, stopping as soon as the budget is met."""
    names = sorted(shards)
    random.Random(seed).shuffle(names)
    index = []
    used = []
    count = 0
    bytes_read = 0
    with tqdm(
        total=budget,
        desc="Pobieranie i tokenizacja",
        unit="tok",
        unit_scale=True,
        dynamic_ncols=True,
        disable=None,
    ) as bar:
        for i, name in enumerate(names):
            path = pool / f"{i}.dat"
            used.append(name)
            bar.set_postfix_str(f"plik {i + 1}/{len(names)}")
            if path.exists():
                with path.open("rb") as f:
                    while header := f.read(8):
                        n, size = struct.unpack("<II", header)
                        index.append((path, f.tell(), size, n))
                        f.seek(size, 1)
                        bar.update(min(n, budget - count))
                        count += n
            else:
                rng = random.Random(f"{seed}/{name}")
                tmp = path.with_suffix(".partial")
                with open_shard(name) as stream, tmp.open("wb") as out:
                    last = 0
                    for row in ijson.items(stream, "item", use_float=True):
                        if stream.tell() - last >= 4 << 20:
                            last = stream.tell()
                            bar.set_postfix_str(
                                f"plik {i + 1}/{len(names)}, JSON {(bytes_read + last) / 1e9:.2f} GB"
                            )
                        if rng.random() >= fraction:
                            continue
                        messages = marked_messages(row)
                        if messages is None:
                            continue
                        x, m = encode_messages(tokenizer, messages)
                        n = len(x)
                        raw = zlib.compress(x.tobytes() + m.tobytes(), 1)
                        out.write(struct.pack("<II", n, len(raw)))
                        index.append((path, out.tell(), len(raw), n))
                        out.write(raw)
                        bar.update(min(n, budget - count))
                        count += n
                        if count >= budget:
                            break
                    bytes_read += stream.tell()
                    bar.set_postfix_str(
                        f"plik {i + 1}/{len(names)}, JSON {bytes_read / 1e9:.2f} GB"
                    )
                tmp.replace(path)
            if count >= budget:
                random.Random(f"{seed}/dialogs").shuffle(index)
                return index, used
    raise ValueError(f"Only {count} eligible tokens available across all shards.")


def shuffled(index, budget):
    # Trim the overshoot from the shuffled tail. If that would leave a
    # prompt-only fragment, trim a different dialog instead.
    excess = sum(entry[3] for entry in index) - budget
    cuts = {}
    for i in reversed(range(len(index))):
        if excess <= 0:
            break
        path, pos, size, n = index[i]
        if excess >= n:
            cuts[i] = 0
            excess -= n
            continue
        with path.open("rb") as f:
            f.seek(pos)
            raw = zlib.decompress(f.read(size))
        mask = np.frombuffer(raw, "u1", offset=4 * n)
        keep = max(n - excess, int(mask.argmax()) + 1)
        cuts[i] = keep
        excess -= n - keep
    if excess:
        raise ValueError(
            "Token budget cannot retain reasoning. Choose a larger --tokens."
        )
    for i, (path, pos, size, n) in enumerate(index):
        keep = cuts.get(i, n)
        if not keep:
            continue
        with path.open("rb") as f:
            f.seek(pos)
            raw = zlib.decompress(f.read(size))
        yield (
            np.frombuffer(raw, "<u4", count=keep),
            np.frombuffer(raw, "u1", offset=4 * n, count=keep),
        )


def pack(rows, dest, budget):
    count = dialogs = reasoning = 0
    offsets = []
    with (
        tqdm(
            total=budget,
            desc="Zapis po tasowaniu",
            unit="tok",
            unit_scale=True,
            dynamic_ncols=True,
            disable=None,
        ) as progress,
        (dest / "tokens.bin").open("wb") as ids,
        (dest / "reasoning.bin").open("wb") as mask,
    ):
        for x, m in rows:
            if not len(x):
                raise ValueError("Empty tokenized conversation")
            n = min(len(x), budget - count)
            if not m[:n].any():
                raise ValueError("Final cut would remove all reasoning")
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
    raise ValueError(f"Only {count} tokens available.")


def main():
    from huggingface_hub import HfApi, HfFileSystem
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=10**9)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--revision", default="main")
    p.add_argument("--source-revision", default="main")
    a = p.parse_args()
    if not 0 < a.fraction <= 1 or a.tokens <= 0:
        p.error("Invalid fraction or token budget")
    if a.out.exists():
        p.error(f"{a.out} already exists. Choose a fresh --out.")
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
    info = api.dataset_info(SOURCE, revision=a.source_revision)
    shards = sorted(
        s.rfilename
        for s in info.siblings
        if s.rfilename.startswith("json/") and s.rfilename.endswith(".json")
    )
    if not shards:
        raise ValueError("Missing raw JSON shards")
    pool = (
        Path("pool")
        / FILTER
        / "encoded-v1"
        / f"{info.sha}-{model_sha}-{a.seed}-{a.fraction}-{a.tokens}"
    )
    pool.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()

    def open_shard(name):
        return fs.open(
            f"datasets/{SOURCE}@{info.sha}/{name}", "rb", block_size=16 << 20
        )

    index, used = collect(shards, open_shard, tok, pool, a.tokens, a.seed, a.fraction)
    a.out.mkdir(parents=True, exist_ok=False)
    stats = pack(shuffled(index, a.tokens), a.out, a.tokens)
    stats.update(
        source=SOURCE,
        sampled_shards=used,
        sampling="shuffled_shards_until_budget_v1",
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

"""Collect intact reasoning conversations for turn-by-turn student rollouts."""

import argparse
from collections import Counter
import hashlib
import os
import json
from pathlib import Path
import random
import re

import ijson
import numpy as np
from tqdm import tqdm

from ftpo_english import LID_REV, NON_EN
from ftpo_large import index_dialog
from prepare import SOURCE
from prepare_ftpo import checksum, index_previous, previous

POLISH = "cpral/Polski_Polish_SFT_poziomka-fun-rp-v12"
STUDENT = "RockTheBoat/loopy-pica-1.7B-SFT-FTPO-21-12-2026"
REVISION = "d2e83abdf662c2df0b3a21e3de9ffadcd51f7ba3"
SFT = [Path("data/2b-tools"), Path("data/500m-fresh-32k")]
FTPO = [Path("data/ftpo-50k"), Path("data/ftpo-en-77k")]


def chain(row):
    messages = row.get("messages") or row.get("conversations")
    if not isinstance(messages, list):
        return "schema"
    out, targets = [], []
    expected = "user"
    for i, raw in enumerate(messages):
        if not isinstance(raw, dict):
            return "schema"
        role = raw.get("role") or raw.get("from")
        role = {"human": "user", "gpt": "assistant", "function": "tool"}.get(role, role)
        body = raw.get("content", raw.get("value"))
        if body is None:
            body = ""
        if isinstance(body, list) and all(
            isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            for part in body
        ):
            body = "".join(part["text"] for part in body)
        if not isinstance(body, str):
            return "non_text"
        msg = dict(raw, role=role, content=body)
        for key in ("from", "value"):
            msg.pop(key, None)
        if role == "system" and i == 0:
            pass
        elif role == "user" and expected == "user" and body.strip():
            expected = "assistant"
        elif role == "tool" and expected in ("tool", "more_tools"):
            expected = "more_tools"
        elif role == "assistant" and expected in ("assistant", "more_tools"):
            trace = next(
                (
                    msg[k]
                    for k in ("reasoning_content", "reasoning", "thinking")
                    if isinstance(msg.get(k), str) and msg[k].strip()
                ),
                "",
            )
            inline = re.fullmatch(r"\s*<think>(.*?)</think>(.*)", body, re.S)
            if inline:
                trace, body = inline.groups()
            if any(t in trace or t in body for t in ("<think>", "</think>")):
                return "malformed_trace"
            if not trace.strip():
                return "missing_trace"
            if not body.strip() and not msg.get("tool_calls"):
                return "missing_answer"
            msg.pop("reasoning", None)
            msg.pop("thinking", None)
            msg.update(reasoning_content=trace, content=body)
            targets.append(i)
            expected = "tool" if msg.get("tool_calls") else "user"
        else:
            return "turn_order"
        out.append(msg)
    if not targets or expected != "user":
        return "unfinished"
    return dict(
        messages=out,
        assistant_indices=targets,
        tools=row.get("tools") or out[0].get("tools"),
    )


def prefixes(record):
    # Source answers are history only. Generate a new response at every boundary.
    for i in record["assistant_indices"]:
        yield record["messages"][:i]


def language_ok(users, lang, lid):
    text = " ".join(" ".join(users).split())
    if NON_EN.search(text):
        return False
    label = "__label__" + ("pol_Latn" if lang == "pl" else "eng_Latn")
    checks = [text] + [u for u in users if len(users) > 1 and len(u.split()) >= 5]
    labels, scores = lid.predict([" ".join(s.split()) for s in checks])
    return all(
        a[0] == label and b[0] >= 0.6 for a, b in zip(labels, scores, strict=True)
    )


def prompt_tokenizer(path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    if hasattr(tok, "compile"):
        tok.truncation = None
        tok.padding = None
        return tok.compile()
    tok.no_truncation()
    tok.no_padding()
    return tok


def exclusions(tok, manifests):
    prompts = set()
    index_previous(SFT, manifests, prompts)
    tags = tuple(
        tok.token_to_id(t)
        for t in ("<|startoftext|>", "<|im_end|>", "<think>", "</think>", "Ċ")
    )
    header = tok.encode("<|im_start|>user", add_special_tokens=False).ids
    for root in FTPO:
        meta = json.loads((root / "source.json").read_text())
        for name in ("tokens.bin", "dialogs.jsonl"):
            if checksum(root / name) != meta["sha256"][name]:
                raise ValueError(f"Bad checksum {root / name}")
        tokens = np.memmap(root / "tokens.bin", mode="r", dtype="<u4")
        with (root / "dialogs.jsonl").open() as f:
            for line in tqdm(f, total=meta["dialogs"], desc=str(root)):
                row = json.loads(line)
                a = row["offset"]
                index_dialog(
                    tokens[a : a + row["length"]], set(), tags, header, prompts
                )
    return prompts


def step_rows(revision, seed):
    from huggingface_hub import HfApi, HfFileSystem

    fs = HfFileSystem()
    names = sorted(
        s.rfilename
        for s in HfApi().dataset_info(SOURCE, revision=revision).siblings
        if s.rfilename.startswith("json/general/") and s.rfilename.endswith(".json")
    )
    random.Random(seed).shuffle(names)
    for name in names:
        with fs.open(
            f"datasets/{SOURCE}@{revision}/{name}", "rb", block_size=16 << 20
        ) as f:
            for i, row in enumerate(ijson.items(f, "item", use_float=True)):
                yield f"{name}:{i}", row


def polish_rows(revision, seed):
    from datasets import load_dataset

    data = load_dataset(POLISH, revision=revision, split="train", streaming=True)
    for i, row in enumerate(data.shuffle(seed=seed, buffer_size=1024)):
        yield str(i), row


def collect(rows, lang, count, path, tok, lid, seen):
    stats = Counter()
    # Persist completed chains so interrupted scans can be replayed deterministically.
    if path.exists():
        with path.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                rec = json.loads(line)
                key = bytes.fromhex(rec["prompt_sha256"])
                if key in seen:
                    raise ValueError("Duplicate or excluded prompt in partial data")
                seen.add(key)
                stats["dialogs"] += 1
                stats["assistant_turns"] += len(rec["assistant_indices"])
                stats["multi_user"] += (
                    sum(m["role"] == "user" for m in rec["messages"]) > 1
                )
    if stats["dialogs"] == count:
        return stats
    with (
        path.open("a", buffering=1) as f,
        tqdm(total=count, initial=stats["dialogs"], desc=lang) as bar,
    ):
        for i, (src, row) in enumerate(rows):
            if i == 0:
                print(lang, "columns", list(row), flush=True)
            rec = chain(row)
            if isinstance(rec, str):
                stats[rec] += 1
                if (
                    i == 999
                    and sum(
                        stats[k]
                        for k in ("schema", "missing_trace", "turn_order", "non_text")
                    )
                    == 1000
                ):
                    raise ValueError(
                        f"No usable {lang} chains in first 1000 rows: {stats}"
                    )
                continue
            users = [m["content"] for m in rec["messages"] if m["role"] == "user"]
            if not language_ok(users, lang, lid):
                stats["language"] += 1
                continue
            ids = tok.encode(users[0], add_special_tokens=False).ids
            key = hashlib.sha256(np.asarray(ids, dtype="<u4")).digest()
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            rec.update(language=lang, source_index=src, prompt_sha256=key.hex())
            print(json.dumps(rec, ensure_ascii=False), file=f)
            stats["dialogs"] += 1
            stats["assistant_turns"] += len(rec["assistant_indices"])
            stats["multi_user"] += len(users) > 1
            bar.update()
            if stats["dialogs"] == count:
                return stats
    raise ValueError(f"Exhausted {lang} before {count} unique chains: {stats}")


def main():
    import fasttext
    from huggingface_hub import HfApi, hf_hub_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/opd-40k"))
    parser.add_argument("--per-source", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_source < 1:
        parser.error("positive count required")
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    manifests = previous(SFT)
    config = root / "sources.json"
    old = json.loads(config.read_text()) if config.exists() else {}
    info = dict(
        student=STUDENT,
        student_revision=REVISION,
        enable_thinking=True,
        seed=args.seed,
        per_source=args.per_source,
        language_model=LID_REV,
        en=SOURCE,
        en_revision=manifests[0]["source_revision"],
        pl=POLISH,
        pl_revision=old.get("pl_revision") or HfApi().dataset_info(POLISH).sha,
    )
    # Older collections recorded a planned teacher. No teacher was used to collect prompts.
    old.pop("teacher", None)
    old.pop("teacher_precision", None)
    if old and old != info:
        raise ValueError("Incompatible collection settings, use a new --out")
    config.write_text(json.dumps(info, indent=2))
    # Hash prompts with the original FTPO tokenizer even if the merged
    # checkpoint reserialized its tokenizer during save_pretrained.
    pin = Path(os.environ.get("OPD_V2_PIN", "model-revision-v2"))
    tokenizer = Path(
        hf_hub_download(
            "RockTheBoat/loopy-pica-1.7B-SFT-v2",
            "tokenizer.json",
            revision=pin.read_text().strip() if pin.exists() else "main",
        )
    )
    if any(
        checksum(tokenizer)
        != json.loads((p / "source.json").read_text())["tokenizer_sha256"]
        for p in FTPO
    ):
        raise ValueError("Prior prompt hashes require matching tokenizer")
    info["exclusion_tokenizer_sha256"] = checksum(tokenizer)
    tok = prompt_tokenizer(tokenizer)
    lid = fasttext.load_model(
        hf_hub_download("HPLT/OpenLID-v3", "openlid-v3.bin", revision=LID_REV)
    )
    seen = exclusions(tok, manifests)
    for lang, reader in (("pl", polish_rows), ("en", step_rows)):
        path = root / f"{lang}.jsonl"
        stats = collect(
            reader(info[f"{lang}_revision"], args.seed),
            lang,
            args.per_source,
            path,
            tok,
            lid,
            seen,
        )
        info[lang + "_stats"] = dict(stats, sha256=checksum(path))
        print(lang, stats, flush=True)
    (root / "manifest.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

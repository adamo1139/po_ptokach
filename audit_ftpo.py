"""Read-only validation of FTPO candidates and mined preferences. No model loads."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, meta, names):
    for name in names:
        with (path / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        check(actual == meta["sha256"][name], f"Checksum mismatch: {name}")


def lengths(values):
    v = np.asarray(values)
    return dict(
        n=len(v),
        median=float(np.median(v)),
        p90=int(np.percentile(v, 90)),
        max=int(v.max()),
        over_6000=int(sum(v > 6000)),
        over_8192=int(sum(v > 8192)),
        over_16384=int(sum(v > 16384)),
    )


def validate_pair(i, row, x, pair, meta, vocab, restarts):
    kind = row["kind"]
    op, cl, eos = meta["opening"], meta["closing"], meta["eos"]
    p, good, bad = pair["prefix_length"], pair["chosen"], pair["rejected"]
    check(
        pair["dialog"] == i
        and pair["offset"] == row["offset"]
        and pair["kind"] == kind
        and pair["reasoning_tokens"] == row["reasoning_tokens"],
        f"Pair alignment at {i}",
    )
    check(
        0 < p < len(x)
        and good == x[p]
        and bad
        and len(set(bad)) == len(bad)
        and good not in bad
        and all(t in vocab for t in bad),
        f"Invalid targets at {i}",
    )
    if kind == "close":
        valid = (
            p == row["close"]
            and good == cl
            and len(bad) == meta["competing_tokens"]
            and not set(bad) & {op, cl, eos}
        )
    elif kind == "continue":
        valid = p in row["mids"] and bad == [cl]
    else:
        valid = (
            p == row["close"] + 1
            and bad[:3] == [op, cl, eos]
            and (len(bad) == 3 or (len(bad) == 4 and bad[3] in restarts))
        )
    check(valid, f"Wrong preference direction at {i}")
    return p


def audit(path, tokenizer, candidates=False, samples=0):
    from tokenizers import Tokenizer

    source = json.loads((path / "source.json").read_text())
    check(source["format"] == "ftpo_candidates_v2", "Unexpected candidate format")
    verify(path, source, ["tokens.bin", "dialogs.jsonl"])
    with tokenizer.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest() == source["tokenizer_sha256"],
            "Wrong tokenizer",
        )
    tok = Tokenizer.from_file(str(tokenizer))
    vocab = set(tok.get_vocab().values())
    specials = set(tok.get_added_tokens_decoder())
    restarts = {
        ids[0]
        for word in ("Wait", "Hmm", "Maybe", "Perhaps")
        for space in ("", " ")
        if len(ids := tok.encode(space + word, add_special_tokens=False).ids) == 1
    }
    op, cl, eos = source["opening"], source["closing"], source["eos"]
    check(
        [op, cl, eos]
        == [tok.token_to_id(t) for t in ("<think>", "</think>", "<|im_end|>")],
        "Tag mismatch",
    )
    used = set(source["sampled_shards"])
    check(used.isdisjoint(source["excluded_shards"]), "Previously sampled shard")
    x = np.memmap(path / "tokens.bin", mode="r", dtype="<u4")
    with (path / "dialogs.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    check(
        len(x) == source["tokens"] and len(rows) == source["dialogs"],
        "Incomplete collection",
    )
    cursor = 0
    for r in sorted(rows, key=lambda r: r["offset"]):
        check(
            r["offset"] == cursor and 0 < r["length"] <= 32768,
            "Broken dialog boundaries",
        )
        cursor += r["length"]
    check(cursor == len(x), "Trailing or missing tokens")
    pairs = None
    if not candidates:
        meta = json.loads((path / "manifest.json").read_text())
        check(
            meta["format"] == "ftpo_closure_v2" and meta["preferences"] == len(rows),
            "Unexpected preference manifest",
        )
        for key in source.keys() - {"format", "sha256"}:
            check(source[key] == meta[key], f"Source mismatch: {key}")
        verify(path, meta, ["pairs.jsonl"])
        check(
            all(meta["sha256"][k] == v for k, v in source["sha256"].items()),
            "Input hash mismatch",
        )
        with (path / "pairs.jsonl").open() as f:
            pairs = [json.loads(line) for line in f]
        check(len(pairs) == len(rows), "Missing or excess pairs")
    counts = Counter()
    traces = []
    seen = set()
    prefixes = set()
    size = []
    rejected = Counter()
    example_counts = Counter()
    extra = 0
    numeric = 0
    for i, r in enumerate(rows):
        offset = r["offset"]
        ids = x[offset : offset + r["length"]]
        digest = hashlib.sha256(ids).digest()
        check(digest not in seen, f"Repeated conversation {i}")
        seen.add(digest)
        n, c = r["reasoning_tokens"], r["close"]
        a = c - n - 1
        check(
            r["shard"] in used
            and a > 0
            and c + 1 < len(ids) - 2
            and ids[-2] == eos
            and ids[c + 1] != eos
            and np.flatnonzero(ids == op)[-1] == a
            and np.flatnonzero(ids == cl)[-1] == c
            and 1 <= len(r["mids"]) <= 4
            and all(a + 17 <= p <= c - 16 for p in r["mids"]),
            f"Bad trace {i}",
        )
        traces.append(n)
        kind = r["kind"]
        counts[kind] += 1
        if pairs is None:
            continue
        pair = pairs[i]
        p = validate_pair(i, r, ids, pair, meta, vocab, restarts)
        key = hashlib.sha256(ids[:p]).digest()
        check(key not in prefixes, f"Duplicate prefix {i}")
        prefixes.add(key)
        size.append(p)
        bad = pair["rejected"]
        if kind == "close":
            check(specials.isdisjoint(bad), f"Special closure competitor at {i}")
            rejected.update(bad)
        if kind == "answer" and len(bad) > 3:
            extra += 1
        if kind == "continue":
            numeric += int(
                tok.id_to_token(int(ids[p - 1])) == "."
                and tok.id_to_token(int(ids[p])).isdigit()
                and tok.id_to_token(int(ids[p - 2])).isdigit()
            )
        if example_counts[kind] < samples:
            print(
                json.dumps(
                    dict(
                        index=i,
                        kind=kind,
                        tail=tok.decode(
                            ids[max(0, p - 48) : p].tolist(), skip_special_tokens=False
                        ),
                        chosen=tok.id_to_token(pair["chosen"]),
                        rejected=[tok.id_to_token(b) for b in bad],
                    ),
                    ensure_ascii=False,
                )
            )
            example_counts[kind] += 1
    expected = Counter(
        ("close", "continue", "answer", "continue", "close")[i % 5]
        for i in range(len(rows))
    )
    check(counts == expected, "Wrong task balance")
    report = dict(
        stage="candidates" if candidates else "mined",
        dialogs=len(seen),
        counts=dict(counts),
        source_shards=len(used),
        excluded_shards=len(set(source["excluded_shards"])),
        reasoning_tokens=lengths(traces),
    )
    if pairs is not None:
        check(
            meta["counts"] == dict(counts)
            and extra == meta["answer_restart_candidates"],
            "Manifest counters differ",
        )
        report.update(
            unique_prefixes=len(prefixes),
            prefix_tokens=lengths(size),
            answer_restart_candidates=extra,
            possible_decimal_splits=numeric,
            common_close_negatives=[
                (tok.id_to_token(i), n) for i, n in rejected.most_common(10)
            ],
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ftpo-50k"))
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--candidates", action="store_true")
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Print this many private excerpts per task locally",
    )
    args = parser.parse_args()
    file = args.tokenizer or Path("../pica-merge/loopy-pica-1.7B-SFT-v2/tokenizer.json")
    if not file.exists() and not args.tokenizer:
        from huggingface_hub import hf_hub_download

        rev = Path("../eval/model-revision-v2").read_text().strip()
        file = Path(
            hf_hub_download(
                "RockTheBoat/loopy-pica-1.7B-SFT-v2",
                "tokenizer.json",
                revision=rev,
                local_files_only=True,
            )
        )
    print(json.dumps(audit(args.data, file, args.candidates, args.samples), indent=2))

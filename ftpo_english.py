"""Screen full FTPO conversations before assigning any records to train or holdout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from multiprocessing import get_context

import numpy as np
import regex as re
from tokenizers import Tokenizer
from tqdm import tqdm

from audit_ftpo import audit

LID_REV = "6b9560483e17e42f48d86cebf22b4b58dffeaa70"
NON_EN = re.compile(
    r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}\p{Cyrillic}\p{Arabic}\p{Hebrew}\p{Devanagari}]"
)
SPLIT = re.compile(
    r"<\|(?:startoftext|im_end|im_start)\|>(?:(?:user|assistant|system|tool)\n)?|</?think>"
)
WORDS = re.compile(r"\p{L}+")
EN = "__label__eng_Latn"


def classify(text, model):
    # Check raw text first, including quoted strings, code, tools and prior turns.
    if NON_EN.search(text):
        return "non_english_script"
    chunks = []
    for span in SPLIT.split(text):
        words = WORDS.findall(span)
        if not words:
            continue
        if len(words) < 4:
            # Abstain on ambiguous short utterances, allow math-only symbols.
            if any(len(w) > 1 for w in words):
                return "short_or_uncertain"
            continue
        # Distribute the remainder so no tiny trailing fragments are scored.
        groups = (len(words) + 127) // 128
        chunks.extend(
            " ".join(words[j * len(words) // groups : (j + 1) * len(words) // groups])
            for j in range(groups)
        )
    if not chunks:
        return "no_prose"
    labels, scores = model.predict(chunks)
    if any(label[0] != EN for label in labels):
        return "non_english_or_mixed"
    if any(score[0] < 0.60 for score in scores):
        return "low_confidence"
    return "english"


def review(entry):
    i, row, rec = entry
    start = row["offset"]
    ids = _tokens[start : start + row["length"]]
    text = _tok.decode(ids.tolist(), skip_special_tokens=False)
    result = classify(text, _model)
    if result == "english":
        bad = [_tok.decode([x], skip_special_tokens=False) for x in rec["rejected"]]
        if any(NON_EN.search(t) or "\ufffd" in t for t in bad):
            result = "non_english_or_partial_negative"
    return i, result


def screen(root, tok, model):
    global _tokens, _tok, _model
    _tok, _model = tok, model
    _tokens = np.memmap(root / "tokens.bin", mode="r", dtype="<u4")
    counts = Counter()
    eligible = []
    with (
        (root / "dialogs.jsonl").open() as dialogs,
        (root / "pairs.jsonl").open() as pairs,
        get_context("fork").Pool(8) as pool,
    ):
        entries = (
            (i, json.loads(line), json.loads(pair))
            for i, (line, pair) in enumerate(zip(dialogs, pairs, strict=True))
        )
        for i, result in tqdm(
            pool.imap(review, entries, chunksize=32),
            total=50000,
            desc="Screen full dialogs",
        ):
            counts[result] += 1
            if result == "english":
                eligible.append(i)
    return eligible, counts


def save(args, eligible, counts):
    meta = json.loads((args.data / "manifest.json").read_text())
    indices = eligible.copy()
    random.Random(3407).shuffle(indices)
    if len(indices) <= 2000:
        raise ValueError("Too few English records")
    selection = dict(
        format="ftpo_english_v1",
        sha256=meta["sha256"],
        language_model=LID_REV,
        threshold=0.6,
        counts=dict(counts),
        train=indices[2000:],
        holdout=indices[:2000],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(selection, f)
    print(
        args.out,
        len(selection["train"]),
        "train",
        len(selection["holdout"]),
        "held out",
    )


def main():
    from huggingface_hub import hf_hub_download
    import fasttext

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ftpo-50k"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("../pica-merge/loopy-pica-1.7B-SFT-v2/tokenizer.json"),
    )
    parser.add_argument("--out", type=Path, default=Path("data/ftpo-english.json"))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    audit(args.data, args.tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    model = fasttext.load_model(
        hf_hub_download("HPLT/OpenLID-v3", "openlid-v3.bin", revision=LID_REV)
    )
    eligible, counts = screen(args.data, tok, model)
    print(dict(counts), flush=True)
    if not args.audit_only:
        save(args, eligible, counts)


if __name__ == "__main__":
    main()

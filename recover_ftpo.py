"""Finalize rigga's completed 66 + 66 shard scan without changing its journals."""

import json
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer
from ftpo_large import (
    HELD,
    LID_REV,
    PILOT,
    ROOT,
    TOTAL,
    restore,
    screening_metadata,
    split,
)
from prepare_ftpo import SEED, checksum, fresh_shards, previous, write_candidates

OUT = Path("data/ftpo-en-77k")


def recover(model):
    if (OUT / "source.json").is_file():
        print(f"Already recovered {OUT}")
        return
    work = ROOT.with_suffix(".partial")
    pilot = json.loads((PILOT / "source.json").read_text())
    manifests = (*previous([Path("data/2b-tools"), Path("data/500m-fresh-32k")]), pilot)
    excluded = sorted(set().union(*(m["sampled_shards"] for m in manifests)))
    order = fresh_shards([f"json/general/chunk_{i}.json" for i in range(100)], excluded)
    if len(order) != 66 or len(list(work.glob("*.progress"))) != 132:
        raise ValueError(f"Expected both completed passes over 66 shards in {work}")
    tokenizer = model / "tokenizer.json"
    identity = [
        TOTAL,
        checksum(tokenizer),
        checksum(model / "chat_template.jinja"),
        *[m["sha256"]["tokens.bin"] for m in manifests],
        LID_REV,
    ]
    tok = Tokenizer.from_file(str(tokenizer))
    tags = tuple(
        tok.token_to_id(t)
        for t in ("<|startoftext|>", "<|im_end|>", "<think>", "</think>")
    ) + tuple(tok.encode("\n", add_special_tokens=False).ids)
    header = tok.encode("<|im_start|>user", add_special_tokens=False).ids
    print("Checking journal order, token offsets and conversation hashes…", flush=True)
    rows, used, rejected, offset = restore(
        work, order * 2, set(), tags, header, identity, readonly=True
    )
    if len(rows) != 77018:
        raise ValueError(f"Expected 77,018 recovered conversations, got {len(rows):,}")
    screening = screening_metadata(tok)
    screening.update(
        prior_prompt_count=sum(r["prior_prompt"] for r in rows),
        shard_passes=len(used),
        original_target=TOTAL,
    )
    for row in rows:
        del row["digest"]
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp)
        shutil.copyfile(work / "tokens.bin", stage / "tokens.bin")
        write_candidates(
            stage,
            model,
            manifests,
            excluded,
            order,
            rows,
            offset,
            tags,
            rejected,
            screening,
            random.Random(SEED),
        )
        train, held = split(rows, train=len(rows) - HELD)
        stage.rename(OUT)
    print(
        f"Recovered {OUT} with {len(train):,} training dialogs and {len(held):,} held out"
    )


if __name__ == "__main__":
    recover(Path(sys.argv[1]))

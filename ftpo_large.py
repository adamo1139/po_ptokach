"""English screening and resumable collection for the 150k SFT v2 run."""

from collections import Counter
import json
import gzip
from pathlib import Path
import random
import numpy as np

from ftpo_english import LID_REV, NON_EN, classify
from prepare_continue import digest
from prepare_ftpo import checksum, MIX

TRAIN = 150_000
HELD = 2_000
TOTAL = TRAIN + HELD
ROOT = Path("data/ftpo-en-150k")
PILOT = Path("data/ftpo-50k")


def ensure_inputs():
    """Fetch only missing exclusion files. Identify the continuation by token hash."""
    from huggingface_hub import HfApi, snapshot_download

    sft = ("manifest.json", "tokens.bin", "loss_types.bin", "starts.bin")
    for path, repo, files in (
        (Path("data/2b-tools"), "RockTheBoat/po_ptokach_2b", sft),
        (Path("data/500m-fresh-32k"), None, sft),
        (
            PILOT,
            "RockTheBoat/po_ptokach_ftpo_50k",
            ("source.json", "dialogs.jsonl", "tokens.bin"),
        ),
    ):
        missing = [n for n in files if not (path / n).is_file()]
        if not missing:
            continue
        revision = None
        if repo is None:
            expected = (
                "aa682587f09df225652a95f09ccb89fd1d1ea95d744e586110b8411f21b32c31"
            )
            api = HfApi()
            for item in api.list_datasets(author="RockTheBoat", search="po_ptokach"):
                info = api.dataset_info(item.id, files_metadata=True)
                if any(
                    f.rfilename == "tokens.bin" and f.lfs and f.lfs.sha256 == expected
                    for f in info.siblings
                ):
                    repo, revision = info.id, info.sha
                    break
            if repo is None:
                raise FileNotFoundError(
                    f"Cannot locate the original 500M dataset on the Hub. Missing {path}: {missing}"
                )
        print(f"Restoring {missing} from {repo}", flush=True)
        snapshot_download(
            repo,
            repo_type="dataset",
            revision=revision,
            local_dir=path,
            allow_patterns=missing,
        )
        for name in missing:
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)


def screen_setup(tokenizer):
    import fasttext
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    global _lid, _tokenizer
    _tokenizer = Tokenizer.from_file(str(tokenizer))
    _lid = fasttext.load_model(
        hf_hub_download("HPLT/OpenLID-v3", "openlid-v3.bin", revision=LID_REV)
    )
    return screening_metadata(_tokenizer)


def screening_metadata(tok):
    excluded = []
    for i in sorted(tok.get_vocab().values()):
        text = tok.decode([i], skip_special_tokens=False)
        if NON_EN.search(text) or "\ufffd" in text:
            excluded.append(i)
    return dict(
        language_model=LID_REV,
        threshold=0.6,
        unit="message_or_reasoning_span",
        excluded_negative_ids=excluded,
    )


def language(ids):
    return classify(_tokenizer.decode(ids.tolist(), skip_special_tokens=False), _lid)


def screened(encoded, pool, rejected):
    if pool is None:
        yield from encoded
        return
    batch = list(encoded)
    labels = pool.map(language, [ids for ids, _ in batch])
    for pair, label in zip(batch, labels, strict=True):
        if label == "english":
            yield pair
        else:
            rejected[label] += 1


def index_dialog(ids, seen, tags, header, prompts=None):
    _, end, opening, closing, newline = tags
    seen.add(digest(ids))
    starts = np.flatnonzero(ids == opening) + 1
    ends = np.flatnonzero(ids == closing)
    for a, b in zip(starts, ends, strict=True):
        seen.add(digest(ids[a:b]))
    indices = np.flatnonzero((ids[:-1] == header[0]) & (ids[1:] == header[1]))
    a = int(indices[0]) + 2
    a += int(ids[a] == newline)
    b = a + int(np.flatnonzero(ids[a:] == end)[0])
    (seen if prompts is None else prompts).add(digest(ids[a:b]))


def index_pilot(meta, seen, tags, header, prompts):
    for name in ("tokens.bin", "dialogs.jsonl"):
        if checksum(PILOT / name) != meta["sha256"][name]:
            raise ValueError(f"Bad pilot file {name}")
    tokens = np.memmap(PILOT / "tokens.bin", mode="r", dtype="<u4")
    with (PILOT / "dialogs.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            a = row["offset"]
            index_dialog(tokens[a : a + row["length"]], seen, tags, header, prompts)


def defer(stream, ids, mask):
    stream.write(len(ids).to_bytes(4, "little"))
    stream.write(ids)
    stream.write(mask)


def deferred(path):
    with gzip.open(path, "rb") as stream:
        while header := stream.read(4):
            n = int.from_bytes(header, "little")
            data = stream.read(n * 5)
            if len(header) != 4 or not 0 < n <= 32768 or len(data) != n * 5:
                raise ValueError(f"Damaged fallback record in {path}")
            yield (
                np.frombuffer(data, dtype="<u4", count=n),
                np.frombuffer(data, dtype="u1", offset=n * 4),
            )


def checkpoint(path, name, rows, rejected, out, identity):
    out.flush()
    tmp = path / "progress.tmp"
    tmp.write_text(
        json.dumps(
            dict(
                identity=identity,
                name=name,
                rows=rows,
                rejected=rejected,
                end=out.tell(),
            )
        )
    )
    tmp.replace(path / f"{len(list(path.glob('*.progress'))):04d}.progress")


def restore(path, order, seen, tags, header, identity, readonly=False):
    rows, used, rejected = [], [], Counter()
    end = 0
    for p in sorted(path.glob("*.progress")):
        data = json.loads(p.read_text())
        if (
            len(used) >= len(order)
            or data["identity"] != identity
            or data["name"] != order[len(used)]
        ):
            raise ValueError("Collection settings changed since last run")
        used.append(data["name"])
        if readonly:
            for row in data["rows"]:
                if (
                    row["offset"] * 4 != end
                    or row["shard"] != data["name"]
                    or not 0 < row["length"] <= 32768
                ):
                    raise ValueError(f"Bad dialog offset or shard in {p}")
                end += row["length"] * 4
            if end != data["end"]:
                raise ValueError(f"Bad journal end in {p}")
        rows.extend(data["rows"])
        rejected.update(data["rejected"])
        end = data["end"]
    if end:
        tokens = np.memmap(
            path / "tokens.bin", mode="r", dtype="<u4", shape=(end // 4,)
        )
        for row in rows:
            a = row["offset"]
            ids = tokens[a : a + row["length"]]
            if digest(ids).hex() != row["digest"]:
                raise ValueError("Damaged partial collection")
            index_dialog(ids, seen, tags, header)
    if readonly:
        if (path / "tokens.bin").stat().st_size != end:
            raise ValueError("Token file size differs from completed journals")
    else:
        with (path / "tokens.bin").open("ab") as f:
            f.truncate(end)
    return rows, used, rejected, end // 4


def split(rows, train=TRAIN, held=HELD):
    if len(rows) != train + held or held % 5 or train <= 0:
        raise ValueError("Expected complete groups of five")
    rng = random.Random(3407)
    training, holdout = [], []
    for kind, count in Counter(MIX).items():
        ids = [i for i, r in enumerate(rows) if r["kind"] == kind]
        if len(ids) != len(rows) // 5 * count + MIX[: len(rows) % 5].count(kind):
            raise ValueError("Wrong task mix")
        rng.shuffle(ids)
        n = held // 5 * count
        ids.sort(key=lambda i: rows[i].get("prior_prompt", False))
        if any(rows[i].get("prior_prompt") for i in ids[:n]):
            raise ValueError("Insufficient fresh prompts for holdout")
        holdout.extend(ids[:n])
        training.extend(ids[n:])
    rng.shuffle(training)
    rng.shuffle(holdout)
    return training, holdout


def finalize(path, tokenizer):
    from audit_ftpo import audit

    report = audit(path, tokenizer)
    print(json.dumps(report, indent=2))
    meta = json.loads((path / "manifest.json").read_text())
    if (meta["language_model"], meta["unit"], meta["threshold"]) != (
        LID_REV,
        "message_or_reasoning_span",
        0.6,
    ):
        raise ValueError("Wrong English filter")
    blocked = set(meta["excluded_negative_ids"])
    with (path / "pairs.jsonl").open() as f:
        records = [json.loads(line) for line in f]
    if any(blocked.intersection(r["rejected"]) for r in records):
        raise ValueError("Invalid negative token")
    with (path / "dialogs.jsonl").open() as f:
        train, held = split(
            [json.loads(line) for line in f], train=meta["dialogs"] - HELD
        )
    selection = dict(
        format="ftpo_english_v2",
        unit=meta["unit"],
        sha256=meta["sha256"],
        language_model=LID_REV,
        threshold=0.6,
        counts={"english": meta["dialogs"]},
        train=train,
        holdout=held,
    )
    tmp = path / "english.tmp"
    tmp.write_text(json.dumps(selection))
    tmp.replace(path / "english.json")
    print(f"{len(train):,} train, {len(held):,} held out")


if __name__ == "__main__":
    import sys

    finalize(Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT, Path(sys.argv[1]))

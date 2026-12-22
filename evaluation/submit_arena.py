"""Review the copied FTPO export locally. Only --publish writes to the Hub."""

import argparse
import json
from pathlib import Path
import re
from huggingface_hub import HfApi

if __package__:
    from .arena import check, metrics, read
else:
    from arena import check, metrics, read

SPACE = "SlayerLab/post-training-arena"
MODEL = "RockTheBoat/loopy-pica-1.7B-SFT-FTPO-21-12-2026"
TITLE = f"[Submission] {MODEL} — SFT + FTPO"
DEST = "evals"


def review(folder):
    files = [
        folder / "entry.json",
        folder / "provenance.json",
        *sorted(folder.glob("results_*.json")),
    ]
    for f in files:
        check(f.is_file() and not f.is_symlink(), f"Missing or linked file: {f}")
        check(
            not re.search(rb"hf_[a-zA-Z0-9]{25,}", f.read_bytes()),
            f"Possible credential in {f}",
        )
    entry, proof = map(read, files[:2])
    identity = proof["identity"]
    check(identity["hf_repo"] == entry["hf_repo"] == MODEL, "Wrong model")
    check(entry["status"] == "self-reported", "Unexpected status")
    reports = {f.stem.removeprefix("results_"): read(f) for f in files[2:]}
    for key in proof["baseline_runs"]:
        check(
            reports.pop(key)["model"] == "RockTheBoat/loopy-pica-1.7B-SFT-v2",
            "Wrong baseline",
        )
    check(
        len(reports) == 18 and len(proof["baseline_runs"]) == 2,
        "Expected 18 runs and 2 baseline files",
    )
    check(all(r["identity"] == identity for r in reports.values()), "Mixed checkpoints")
    check(metrics(reports) == entry["metrics"], "Mismatch between results and entry")
    return entry, identity, [f.name for f in files]


def post(entry, revision):
    link = f"https://huggingface.co/{MODEL}/tree/{revision}/{DEST}"
    return f"""I trained [Loopy Pica 1.7B](https://huggingface.co/{MODEL}) and would like to submit it as **self-reported**. I used 2.5B SFT tokens followed by three epochs of offline FTPO on 75,018 English records.

[Evaluation files and provenance]({link}) · [Training and evaluation code](https://github.com/adamo1139/po_ptokach/tree/0830bbf)

The files contain derived scoring records. English BLiMP is aggregate only. I have SFT v2 comparisons for IFEval and GPQA, but no complete matched baseline or documented SHA256 exclusion of every benchmark test split. Please flag any results that need a rerun or are ineligible.

- ARC columns use log-likelihood scoring. Generated-answer results are separate.
- IFBench strict was 33.00% with the Pica sampler and 25.67% with the Fabryka preset. Parser and token budget also changed.
- IFStruct is provisional. Six API failures counted as wrong. I disconnected Multi-IF stragglers on turns 2 and 3. Failed and affected later turns counted as failures.
- The example is an unedited saved IFEval final answer and contains factual errors.

```json
{json.dumps(entry, ensure_ascii=False, indent=2)}
```"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "runs/arena-v3"
    entry, identity, names = review(folder)
    if not args.publish:
        print(post(entry, "main"))
        return
    api = HfApi(token=True)
    for d in api.get_repo_discussions(SPACE, repo_type="space"):
        if d.title == TITLE:
            print(
                f"Already submitted: https://huggingface.co/spaces/{SPACE}/discussions/{d.num}"
            )
            return
    info = HfApi(token=False).model_info(MODEL, files_metadata=True)
    check(
        any(
            f.rfilename == "model.safetensors"
            and f.lfs
            and f.lfs.sha256 == identity["sha256"]
            for f in info.siblings
        ),
        "Public weights differ",
    )
    commit = api.upload_folder(
        repo_id=MODEL,
        folder_path=folder,
        path_in_repo=DEST,
        allow_patterns=names,
        parent_commit=info.sha,
        commit_message="Add self-reported Arena results and provenance",
    )
    print(f"https://huggingface.co/{MODEL}/tree/{commit.oid}/{DEST}", flush=True)
    thread = api.create_discussion(
        SPACE, repo_type="space", title=TITLE, description=post(entry, commit.oid)
    )
    print(f"https://huggingface.co/spaces/{SPACE}/discussions/{thread.num}")


if __name__ == "__main__":
    main()

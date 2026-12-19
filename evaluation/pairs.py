"""Independent, zero-shot FP32 minimal-pair check. No template or EOS."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download, snapshot_download

PL = "de923efa8d2483d6b13364ee68e65308e990a991"
EN = "877fba0801ffb7cbd8c39c1ff314a46f053f6036"


def pairs(language):
    if language == "pl":
        file = hf_hub_download(
            "jumelet/multiblimp", "pol/data.tsv", repo_type="dataset", revision=PL
        )
        with open(file, encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
                yield row["sen"], row["wrong_sen"]
    else:
        import pyarrow.parquet as pq

        folder = snapshot_download(
            "nyu-mll/blimp",
            revision=EN,
            repo_type="dataset",
            allow_patterns=["*/*.parquet"],
        )
        for path in sorted(Path(folder).glob("*/*.parquet")):
            table = pq.read_table(path, columns=["sentence_good", "sentence_bad"])
            yield from zip(table[0].to_pylist(), table[1].to_pylist(), strict=True)


@torch.inference_mode()
def score(model, tok, texts):
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    sequences = [torch.tensor([tok.bos_token_id, *x], dtype=torch.long) for x in ids]
    batch = torch.nn.utils.rnn.pad_sequence(
        sequences, batch_first=True, padding_value=tok.pad_token_id
    ).to(model.device)
    length = torch.tensor(list(map(len, ids)), device=model.device)
    # Right padding comes after every scored token. Causality isolates it.
    logits = model(input_ids=batch[:, :-1], use_cache=False).logits
    losses = F.cross_entropy(
        logits.flatten(0, 1), batch[:, 1:].reshape(-1), reduction="none"
    ).reshape(batch.size(0), -1)
    valid = torch.arange(losses.size(1), device=model.device)[None, :] < length[:, None]
    return -losses.masked_fill(~valid, 0).sum(1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=["pl", "en"])
    parser.add_argument("--model", default="RockTheBoat/loopy-pica-1.7B-SFT")
    parser.add_argument("--revision")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    rows = list(pairs(a.language))
    expected = 3272 if a.language == "pl" else 67000
    if len(rows) != expected or any(not x or not y for x, y in rows):
        raise ValueError(f"Expected {expected} complete pairs, got {len(rows)}")
    if a.limit is not None:
        if a.limit <= 0:
            parser.error("limit must be positive")
        rows = rows[: a.limit]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model,
            revision=a.revision,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .to(a.device)
        .eval()
    )
    scores = []
    for i in tqdm(range(0, len(rows), 8), desc=a.language, unit="batch"):
        texts = [text for pair in rows[i : i + 8] for text in pair]
        scores.append(score(model, tok, texts))
    scores = torch.cat(scores).view(-1, 2)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite log likelihood")
    wins = int((scores[:, 0] > scores[:, 1]).sum())
    result = dict(
        model=a.model,
        revision=a.revision or getattr(model.config, "_commit_hash", None),
        dataset_revision=PL if a.language == "pl" else EN,
        language=a.language,
        pairs=len(rows),
        correct=wins,
        accuracy_pct=100 * wins / len(rows),
        batch_size=16,
        protocol="independent-fp32-bos-sum",
        limited=a.limit is not None,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()

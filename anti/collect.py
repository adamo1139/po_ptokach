"""Collect AntiDoom loop boundaries on a running vLLM server."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
import json
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

from tqdm import tqdm

PROBE_SIZE = 512
PROBE_TOKENS = 20_000
FIT_TOKENS = 4_000
DATA = "LiquidAI/antidoom-mix-v1.0"


def prompts(dataset, tok, heldout):
    seen = set()
    for row in dataset:
        source = (row["source"] or "").lower()
        if any(
            s in source for s in ("gpqa", "ifeval", "bfcl", "tau", "browse", "search")
        ):
            continue
        turns = row["conversations"]
        if len(turns) != 1 or turns[0]["from"] not in ("human", "user"):
            continue
        text = turns[0]["value"].strip()
        if not text or text in seen:
            continue
        seen.add(text)
        rendered = tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        if not rendered.endswith("<think>"):
            raise ValueError("Missing thinking prefix")
        ids = tok.encode(rendered, add_special_tokens=False)
        if len(ids) > 2000:
            continue
        # Reserve the same first 512 eligible prompts on both checkpoints.
        if heldout:
            heldout -= 1
            continue
        yield ids


def boundary(ids, tok):
    from antidoom.generate import select_rejected_token_index_token_aware
    from antidoom.repetition import find_inner_repetition
    from antidoom.tokens import TokenState

    end = tok.convert_tokens_to_ids("</think>")
    if end in ids:
        ids = ids[: ids.index(end)]
    state = TokenState(prompt="")
    state.append(tok.convert_ids_to_tokens(ids), {})
    found, hit = find_inner_repetition(state.text)
    if not found:
        return None
    i = select_rejected_token_index_token_aware(
        state, hit.start, hit.repeat_start, hit.end, ids
    )
    if i is None or i < 1 or ids[i] in tok.all_special_ids:
        return None
    return ids[: i + 1]


def sample(url, model, prompt, fit, seed):
    body = dict(
        model=model,
        prompt=prompt,
        temperature=0.1 if fit else 0.7,
        top_k=50 if fit else 40,
        top_p=1.0 if fit else 0.95,
        min_p=0.01 if fit else 0.0,
        repetition_penalty=1.0 if fit else 1.05,
        seed=seed,
        max_tokens=FIT_TOKENS if fit else PROBE_TOKENS,
        return_token_ids=True,
        add_special_tokens=False,
    )
    req = Request(
        url + "/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=3600) as response:
        choice = json.load(response)["choices"][0]
    return choice["token_ids"], choice["finish_reason"]


def main():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["probe", "fit"])
    p.add_argument("model")
    p.add_argument("revision")
    p.add_argument("train_python")
    p.add_argument("--workers", type=int)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--target", type=int, default=20000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.workers is None:
        a.workers = PROBE_SIZE if a.mode == "probe" else 128
    if a.target < 32 or a.workers < 1:
        p.error("Need PAIRS >= 32 and WORKERS >= 1")
    if a.mode == "fit" and (a.out.exists() or Path(a.model).is_dir()):
        p.error("Fit requires the original model and a fresh output directory")
    url = f"http://127.0.0.1:{a.port}/v1"
    with urlopen(url + "/models", timeout=10) as response:
        if a.model not in [m["id"] for m in json.load(response)["data"]]:
            p.error("The server is serving a different checkpoint")
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    check = tok.encode(
        " I must check the same calculation again." * 32, add_special_tokens=False
    )
    if not boundary(check, tok):
        raise RuntimeError("AntiDoom did not recognize the synthetic repetition")
    pin = Path("anti-dataset-revision")
    if not pin.exists():
        pin.write_text(HfApi().dataset_info(DATA).sha)
    ds = load_dataset(DATA, split="train", revision=pin.read_text().strip()).shuffle(
        seed=3407
    )
    fit = a.mode == "fit"
    stream = prompts(ds, tok, PROBE_SIZE if fit else 0)
    pairs = []
    counts = Counter(loops=0)
    if not fit:
        end_id = tok.convert_tokens_to_ids("</think>")
        counts.update(unclosed=0, loops_after_4000=0)
    target = a.target if fit else PROBE_SIZE
    with (
        ThreadPoolExecutor(a.workers) as pool,
        tqdm(total=target, unit="pairs" if fit else "prompts") as bar,
    ):
        while bar.n < target:
            batch = list(islice(stream, 256 if fit else target - bar.n))
            if not batch and fit and len(pairs) >= 32:
                print(
                    f"Dataset exhausted. Collected {len(pairs)} of {target} requested pairs."
                )
                break
            if not batch:
                raise RuntimeError(
                    f"Dataset exhausted after {bar.n}/{target}. No training started."
                )
            pending = {
                pool.submit(
                    sample,
                    url,
                    a.model,
                    x,
                    fit,
                    3407 + counts["prompts"] + i,
                ): x
                for i, x in enumerate(batch)
            }
            # Fit keeps deterministic pair order. Probe only needs aggregate counts.
            for f in pending if fit else as_completed(pending):
                ids, finish = f.result()
                counts["prompts"] += 1
                counts["length"] += int(finish == "length")
                pair = boundary(ids, tok)
                if not fit:
                    counts["unclosed"] += int(end_id not in ids)
                    # The last token of the returned prefix starts the loop.
                    counts["loops_after_4000"] += int(
                        pair is not None and len(pair) > 4000
                    )
                if pair:
                    counts["loops"] += 1
                    if fit:
                        pairs.append(pending[f] + pair)
                if not fit or pair:
                    bar.update()
                if bar.n >= target:
                    break
            bar.set_postfix(counts)
    report = dict(
        counts,
        workers=a.workers,
        max_tokens=FIT_TOKENS if fit else PROBE_TOKENS,
        model=a.model,
        revision=a.revision,
        dataset=pin.read_text().strip(),
        detector=Path("anti-revision").read_text().strip(),
        loop_rate=counts["loops"] / counts["prompts"],
    )
    print(json.dumps(report, indent=2))
    if not fit:
        stage = "after" if Path(a.model).is_dir() else "before"
        dest = Path("results") / f"anti-{stage}-{PROBE_TOKENS}.json"
        dest.write_text(json.dumps(report, indent=2))
        return
    input(
        "Stop serve8 in its terminal, then press Enter here to train. Ctrl+C discards the in-memory pairs. "
    )
    cmd = [
        a.train_python,
        "-u",
        str(Path(__file__).with_name("fit.py")),
        a.model,
        a.revision,
        str(a.out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True) as proc:
        for pair in pairs:
            print(json.dumps(pair), file=proc.stdin)
        proc.stdin.close()
        pairs.clear()
        if proc.wait():
            raise SystemExit("FTPO training failed")
    (a.out / "collection.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

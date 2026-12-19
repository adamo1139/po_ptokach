"""Generate with the LFM3 reasoning prefix, score only completed final answers."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
from urllib.request import Request, urlopen

from tqdm import tqdm


GPQA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"


def gpqa_rows():
    with urlopen(GPQA_URL, timeout=90) as response:
        raw = response.read()
    data = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    questions = set()
    rng = random.Random(42)
    rows = []
    for item in data:
        choices = [item["Correct Answer"]] + [
            item[f"Incorrect Answer {i}"] for i in range(1, 4)
        ]
        if not all(x and x.strip() for x in [item["Question"], *choices]):
            raise ValueError("Incomplete GPQA Diamond row")
        questions.add(item["Question"])
        order = list(range(4))
        rng.shuffle(order)
        options = "\n".join(
            f"{letter}. {choices[i]}" for letter, i in zip("ABCD", order)
        )
        prompt = f"{item['Question']}\n\n{options}\n\nGive only the correct letter (A, B, C, or D) in your final answer."
        rows.append({"prompt": prompt, "gold": "ABCD"[order.index(0)]})
    if len(rows) != 198 or len(questions) != 198:
        raise ValueError("Unexpected GPQA Diamond size")
    return rows, hashlib.sha256(raw).hexdigest()


SAMPLING = {
    "ifeval": dict(temperature=0.1, top_k=50, top_p=1.0, repetition_penalty=1.1),
    "gpqa": dict(temperature=1.0, top_k=20, top_p=0.95, repetition_penalty=1.0),
}


def generate(url, model, ids, limit, task):
    body = dict(
        model=model,
        prompt=ids,
        add_special_tokens=False,
        **SAMPLING[task],
        max_tokens=limit,
        skip_special_tokens=False,
        stop=["<|im_end|>"],
    )
    req = Request(
        url + "/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=1800) as response:
        result = json.load(response)
    choice = result["choices"][0]
    reasoning, end, answer = choice["text"].partition("</think>")
    valid = bool(end and reasoning.removeprefix("<think>").strip())
    if not valid or "<think>" in answer or "</think>" in answer:
        answer = ""
    return dict(
        response=answer.strip(),
        finish=choice["finish_reason"],
        reasoning_closed=bool(end),
        reasoning_present=bool(reasoning.removeprefix("<think>").strip()),
        tokens=result["usage"]["completion_tokens"],
    )


def score_ifeval(source, results, out):
    from instruction_following_eval import evaluation_lib as ev
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    answers = {r["prompt"]: r["response"] for r in results}
    scores = {}
    for mode, check in [
        ("strict", ev.test_instruction_following_strict),
        ("loose", ev.test_instruction_following_loose),
    ]:
        outputs = [check(x, answers) for x in ev.read_prompt_list(str(source))]
        ev.write_outputs(str(out / f"{mode}.jsonl"), outputs)
        flags = [f for o in outputs for f in o.follow_instruction_list]
        scores[f"prompt_{mode}"] = sum(
            o.follow_all_instructions for o in outputs
        ) / len(outputs)
        scores[f"instruction_{mode}"] = sum(flags) / len(flags)
    return scores


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["ifeval", "gpqa"])
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--limit", type=int, default=24000)
    a = parser.parse_args()
    url = f"http://127.0.0.1:{a.port}/v1"
    with urlopen(url + "/models", timeout=10) as response:
        served = next(m for m in json.load(response)["data"] if m["id"] == a.model)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    source = Path("google-research/instruction_following_eval/data/input_data.jsonl")
    if a.task == "ifeval":
        rows = [
            json.loads(line) for line in source.read_text().splitlines() if line.strip()
        ]
        if (
            len(set(r["prompt"] for r in rows)) != 541
            or sum(len(r["instruction_id_list"]) for r in rows) != 834
        ):
            raise ValueError("Expected 541 IFEval prompts and 834 instructions")
    else:
        rows, a.dataset_sha256 = gpqa_rows()
        a.dataset_url = GPQA_URL
    prompts = []
    for row in rows:
        rendered = tok.apply_chat_template(
            [dict(role="user", content=row["prompt"])],
            add_generation_prompt=True,
            enable_thinking=True,
            tokenize=False,
        )
        if not rendered.endswith("<think>"):
            raise ValueError("Missing open thinking prefix")
        ids = tok.encode(rendered, add_special_tokens=False)
        if len(ids) + a.limit > served["max_model_len"]:
            raise ValueError("Increase MAX_LEN on the server or lower MAX_TOKENS")
        prompts.append(ids)
    from datetime import datetime

    out = Path("results") / f"{a.task}-thinking-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    (out / "settings.json").write_text(
        json.dumps(
            dict(vars(a), enable_thinking=True, **SAMPLING[a.task]),
            indent=2,
        )
    )
    print(out)
    results = []
    with (
        (out / "answers.jsonl").open("w") as log,
        ThreadPoolExecutor(a.workers) as pool,
    ):
        futures = {
            pool.submit(generate, url, a.model, p, a.limit, a.task): i
            for i, p in enumerate(prompts)
        }
        try:
            for future in tqdm(as_completed(futures), total=len(rows), desc=a.task):
                i = futures[future]
                result = dict(index=i, prompt=rows[i]["prompt"], **future.result())
                if a.task == "gpqa":
                    match = re.fullmatch(r"([A-D])[.)]?", result["response"], re.I)
                    result["correct"] = bool(
                        match and match[1].upper() == rows[i]["gold"]
                    )
                    result["invalid"] = not match
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), file=log, flush=True)
        finally:
            for f in futures:
                f.cancel()
    n = len(results)
    stats = dict(
        total=n,
        truncated=sum(r["finish"] == "length" for r in results),
        missing_final=sum(not r["response"] for r in results),
        unclosed=sum(not r["reasoning_closed"] for r in results),
        empty_reasoning=sum(not r["reasoning_present"] for r in results),
    )
    if a.task == "ifeval":
        stats.update(score_ifeval(source, results, out))
    else:
        stats.update(
            accuracy=sum(r["correct"] for r in results) / n,
            invalid=sum(r["invalid"] for r in results),
        )
    report = json.dumps(stats, indent=2)
    print(report)
    (out / "scores.json").write_text(report + "\n")


if __name__ == "__main__":
    main()

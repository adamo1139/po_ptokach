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


ARC_SPLITS = {"arc-easy": ("ARC-Easy", 2376), "arc-challenge": ("ARC-Challenge", 1172)}


def arc_rows(dataset, expected):
    rows = []
    for item in dataset:
        choices = item["choices"]["text"]
        labels = item["choices"]["label"]
        if not 2 <= len(choices) <= 26 or len(choices) != len(labels):
            raise ValueError(f"Unexpected options for {item['id']}")
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(choices)]
        options = "\n".join(
            f"{letter}. {choice}" for letter, choice in zip(letters, choices)
        )
        prompt = (
            f"{item['question']}\n\n{options}\n\n"
            f"Give only the correct letter ({', '.join(letters)}) in your final answer."
        )
        rows.append(
            dict(
                prompt=prompt,
                gold=letters[labels.index(item["answerKey"])],
                letters=letters,
                dataset_id=item["id"],
            )
        )
    if len(rows) != expected or len({row["dataset_id"] for row in rows}) != expected:
        raise ValueError("Unexpected ARC test split")
    return rows


def gpqa_choice(response, prompt, letters="ABCD"):
    """Match only an explicit final line or a single copied option."""
    text = response.strip()
    if not text:
        return None
    last = text.splitlines()[-1].strip().replace("**", "")
    for pattern in (
        r"(?:the )?(?:correct |final )?answer(?: is|:)\s*([A-D])[.)]?",
        r"<answer>\s*([A-D])\s*</answer>",
        r"\\boxed\{([A-D])\}",
        r"([A-D])[.)]?",
    ):
        match = re.fullmatch(pattern.replace("[A-D]", f"[{letters}]"), last, re.I)
        if match:
            return match[1].upper()
    if (
        re.fullmatch(rf"[{letters}]\. .+", text)
        and text in prompt.rsplit("\n\n", 2)[-2].splitlines()
    ):
        return text[0]
    return None


def grade_gpqa(result, row):
    answer = result["response"]
    letters = row.get("letters", "ABCD")
    strict = re.fullmatch(rf"([{letters}])[.)]?", answer, re.I)
    choice = gpqa_choice(answer, row["prompt"], letters)
    return dict(
        choice=choice,
        correct=choice == row["gold"],
        invalid=choice is None,
        strict_correct=bool(strict and strict[1].upper() == row["gold"]),
    )


def gpqa_scores(results):
    n = len(results)
    hits = sum(r["correct"] for r in results)
    return dict(
        correct=hits,
        accuracy=hits / n,
        strict_accuracy=sum(r["strict_correct"] for r in results) / n,
        invalid=sum(r["invalid"] for r in results),
    )


def rescore_gpqa(run):
    settings = json.loads((run / "settings.json").read_text())
    rows, digest = gpqa_rows()
    if settings["task"] != "gpqa" or settings["dataset_sha256"] != digest:
        raise ValueError("GPQA dataset mismatch")
    # Unicode line separators inside JSON strings are valid prompt text.
    with (run / "answers.jsonl").open(encoding="utf-8") as records:
        saved = [json.loads(line) for line in records]
    saved.sort(key=lambda r: r["index"])
    grades = []
    for i, (r, row) in enumerate(zip(saved, rows, strict=True)):
        if r["index"] != i or r["prompt"] != row["prompt"]:
            raise ValueError(f"Unexpected index or prompt at {i}")
        grades.append(grade_gpqa(r, row))
    report = dict(total=len(rows), **gpqa_scores(grades))
    (run / "scores-rescored.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


SAMPLING = dict(temperature=0.7, top_k=40, top_p=0.95, repetition_penalty=1.05)


def loop_diagnostics(choice, tok, budget):
    from anti.collect import boundary

    ids = choice.get("token_ids")
    if not isinstance(ids, list):
        raise RuntimeError(
            "vLLM must return generated token IDs for the AntiDoom probe"
        )
    close = tok.convert_tokens_to_ids("</think>")
    closed = close in ids
    if closed != ("</think>" in choice["text"]):
        raise RuntimeError("Mismatched reasoning boundary in token IDs and text")
    length = ids.index(close) if closed else len(ids)
    prefix = boundary(ids[:length], tok)
    return dict(
        reasoning_tokens=length,
        reached_budget=length >= budget,
        loop_start_token=len(prefix) if prefix else None,
    )


def loop_summary(results):
    loops = [r for r in results if r["loop_start_token"] is not None]
    return dict(
        loops=len(loops),
        loop_rate=len(loops) / len(results),
        loops_after_4000=sum(r["loop_start_token"] > 4000 for r in loops),
        loops_after_20000=sum(r["loop_start_token"] > 20000 for r in loops),
        reached_budget=sum(r["reached_budget"] for r in results),
        loops_at_budget=sum(r["reached_budget"] for r in loops),
        loops_with_invalid_answer=sum(r["invalid"] for r in loops),
        loops_with_correct_answer=sum(r["correct"] for r in loops),
        mean_reasoning_tokens=sum(r["reasoning_tokens"] for r in results)
        / len(results),
    )


def completion(body, url):
    req = Request(
        url + "/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=14400) as response:
        return json.load(response)


CUE = "</think>\n\nThe correct answer is"


def choice_config(tok):
    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    cue = encode(CUE)
    if encode("</think>") != cue[:1]:
        raise ValueError("Expected a single closing token")
    letters = {}
    for letter in "ABCD":
        full = encode(CUE + " " + letter)
        if full[:-1] != cue or full[-1] in letters:
            raise ValueError("Each answer must have a distinct one-token continuation")
        letters[full[-1]] = letter
    return dict(cue=cue, letters=letters, end=tok.convert_tokens_to_ids("<|im_end|>"))


def constrained_choice(url, model, ids, budget, config):
    """Keep the original reasoning IDs in memory only, then sample one letter."""
    cue, letters, end = config["cue"], config["letters"], config["end"]

    def complete(prompt, limit, **extra):
        result = completion(
            dict(
                model=model,
                prompt=prompt,
                max_tokens=limit,
                add_special_tokens=False,
                skip_special_tokens=False,
                return_token_ids=True,
                **SAMPLING,
                **extra,
            ),
            url,
        )
        choice = result["choices"][0]
        tokens = choice.get("token_ids")
        if (
            not isinstance(tokens, list)
            or len(tokens) != result["usage"]["completion_tokens"]
        ):
            raise RuntimeError("Missing or incomplete vLLM completion token IDs")
        return tokens, choice["finish_reason"]

    tokens, finish = complete(ids, budget, stop_token_ids=[cue[0], end])
    natural = bool(tokens and tokens[-1] == cue[0])
    reason = tokens[:-1] if natural or (tokens and tokens[-1] == end) else tokens
    if cue[0] in reason or end in reason:
        raise RuntimeError("Server ignored the reasoning stop tokens")
    closure = "natural" if natural else "budget" if finish == "length" else "early_stop"
    answer, _ = complete(ids + reason + cue, 1, allowed_token_ids=list(letters))
    if len(answer) != 1 or answer[0] not in letters:
        raise RuntimeError("vLLM did not return one permitted A-D token")
    return dict(
        response=letters[answer[0]],
        tokens=len(tokens) + 1,
        reasoning_tokens=len(reason),
        reasoning_present=bool(reason),
        reasoning_closed=natural,
        closure=closure,
        finish=finish,
    )


def choice_scores(results):
    report = {}
    for kind in ("natural", "budget", "early_stop"):
        subset = [r for r in results if r["closure"] == kind]
        hits = sum(r["correct"] for r in subset)
        report[kind] = dict(
            total=len(subset),
            correct=hits,
            accuracy=hits / len(subset) if subset else None,
        )
    return report


def generate(url, model, ids, limit, budget=None, probe_tok=None):
    body = dict(
        model=model,
        prompt=ids,
        add_special_tokens=False,
        **SAMPLING,
        max_tokens=limit,
        skip_special_tokens=False,
        stop=["<|im_end|>"],
    )
    if probe_tok is not None:
        body["return_token_ids"] = True
    if budget is not None:
        body["thinking_token_budget"] = budget
    result = completion(body, url)
    choice = result["choices"][0]
    reasoning, end, answer = choice["text"].partition("</think>")
    valid = bool(end and reasoning.removeprefix("<think>").strip())
    if not valid or "<think>" in answer or "</think>" in answer:
        answer = ""
    return dict(
        **(
            loop_diagnostics(choice, probe_tok, budget) if probe_tok is not None else {}
        ),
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


def gpqa_budget(limit, probe, close_tokens):
    reserve = 1024 + close_tokens
    if limit is None:
        limit = 20_000 + reserve if probe else 65_536
    return limit, limit - reserve


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["ifeval", "gpqa", *ARC_SPLITS])
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--anti-probe", action="store_true")
    parser.add_argument("--constrained", action="store_true")
    a = parser.parse_args()
    if a.constrained:
        if a.task != "gpqa" or a.anti_probe:
            parser.error("--constrained requires standard GPQA")
        if a.limit is None:
            a.limit = 40000
        a.answer_cue = CUE
    if a.anti_probe and a.task != "gpqa":
        parser.error("--anti-probe requires gpqa")
    if a.limit is None and a.task == "ifeval":
        a.limit = 24000
    a.thinking_token_budget = None
    url = f"http://127.0.0.1:{a.port}/v1"
    with urlopen(url + "/models", timeout=10) as response:
        served = next(m for m in json.load(response)["data"] if m["id"] == a.model)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    probe_tok = tok if a.anti_probe else None
    if a.anti_probe:
        from anti.collect import boundary

        a.detector = Path("anti-revision").read_text().strip()
        check = tok.encode(
            " I must check the same calculation again." * 32, add_special_tokens=False
        )
        if not boundary(check, tok):
            raise RuntimeError("AntiDoom did not recognize the synthetic repetition")
    source = Path("google-research/instruction_following_eval/data/input_data.jsonl")
    if a.task == "ifeval":
        with source.open(encoding="utf-8") as records:
            rows = [json.loads(line) for line in records if line.strip()]
        if (
            len(set(r["prompt"] for r in rows)) != 541
            or sum(len(r["instruction_id_list"]) for r in rows) != 834
        ):
            raise ValueError("Expected 541 IFEval prompts and 834 instructions")
    elif a.task in ARC_SPLITS:
        from datasets import load_dataset
        from huggingface_hub import HfApi

        a.dataset = "allenai/ai2_arc"
        a.dataset_revision = HfApi().dataset_info(a.dataset).sha
        config, expected = ARC_SPLITS[a.task]
        rows = arc_rows(
            load_dataset(a.dataset, config, split="test", revision=a.dataset_revision),
            expected,
        )
        if a.limit is None:
            a.limit = 40000
    else:
        rows, a.dataset_sha256 = gpqa_rows()
        a.dataset_url = GPQA_URL
    if a.workers is None:
        a.workers = len(rows) if a.task == "gpqa" else 128
    if a.task == "gpqa":
        # The forced closing marker also consumes a generated token.
        close = tok.encode("</think>", add_special_tokens=False)
        a.limit, a.thinking_token_budget = gpqa_budget(
            a.limit, a.anti_probe, len(close)
        )
        if a.thinking_token_budget < 1:
            parser.error(
                "GPQA needs room for reasoning, </think> and 1024 answer tokens"
            )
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
    if a.constrained:
        config = choice_config(tok)
        constrained_choice(url, a.model, prompts[0], 8, config)
    elif a.thinking_token_budget is not None:
        probe = generate(url, a.model, prompts[0], 16, 8, probe_tok)
        if not probe["reasoning_closed"]:
            raise RuntimeError(
                "vLLM did not close the short reasoning probe. Restart with the updated serve8 launcher."
            )
    print(
        f"{a.workers} workers, {a.limit} max tokens, thinking budget {a.thinking_token_budget}"
    )
    from datetime import datetime

    name = "gpqa-probe" if a.anti_probe else a.task
    if a.constrained:
        name = "gpqa-constrained"
    out = Path("results") / f"{name}-thinking-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    (out / "settings.json").write_text(
        json.dumps(
            dict(vars(a), enable_thinking=True, **SAMPLING),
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
            (
                pool.submit(
                    constrained_choice, url, a.model, p, a.thinking_token_budget, config
                )
                if a.constrained
                else pool.submit(
                    generate,
                    url,
                    a.model,
                    p,
                    a.limit,
                    a.thinking_token_budget,
                    probe_tok,
                )
            ): i
            for i, p in enumerate(prompts)
        }
        try:
            bar = tqdm(as_completed(futures), total=len(rows), desc=name)
            for future in bar:
                i = futures[future]
                result = dict(index=i, prompt=rows[i]["prompt"], **future.result())
                if a.task != "ifeval":
                    result.update(grade_gpqa(result, rows[i]))
                results.append(result)
                if a.anti_probe:
                    current = loop_summary(results)
                    bar.set_postfix(
                        loops=current["loops"],
                        budget=current["reached_budget"],
                        refresh=False,
                    )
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
        stats.update(gpqa_scores(results))
        if a.constrained:
            stats["by_closure"] = choice_scores(results)
            stats["reasoning_truncated"] = stats.pop("truncated")
            stats["injected_closures"] = stats.pop("unclosed")
            stats["constrained_accuracy"] = stats.pop("accuracy")
            del stats["strict_accuracy"]
        if a.anti_probe:
            stats.update(loop_summary(results))
    report = json.dumps(stats, indent=2)
    print(report)
    (out / "scores.json").write_text(report + "\n")


if __name__ == "__main__":
    main()

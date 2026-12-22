"""Prepare a local Post-Training Arena submission for the December FTPO run."""

import argparse
from datetime import datetime
import gzip
import hashlib
import math
import json
from pathlib import Path
import re
from statistics import mean

MODEL = "ftpo-en-77k-full-3ep"
LABEL = "loopy-pica-ftpo-full"
GPQA = "GPQA Diamond"
LL = {
    "arc-challenge",
    "arc-easy",
    "hellaswag",
    "mathqa",
    "medmcqa",
    "multiblimp-pl",
    "piqa",
    "pubmedqa",
    "social-iqa",
}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        return [json.loads(line) for line in f if line.strip()]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pick(obj, *keys):
    return {k: obj[k] for k in keys if k in obj}


def unique(items, key, n):
    check(
        len(items) == len({str(x[key]) for x in items}) == n,
        "Incomplete or duplicate items",
    )


def fraction(items, key):
    values = [r[key] for r in items]
    check(all(v in (True, False) for v in values), f"Invalid {key}")
    return mean(values)


def result(
    benchmark, metric, score, n, date, harness, settings, deviations, items, **extra
):
    check(0 <= score <= 100 and n > 0, "Invalid score or count")
    check(items is None or len(items) == n, "Wrong sample count")
    return dict(
        model=MODEL,
        benchmark=benchmark,
        metric=metric,
        score=score,
        scale="percent",
        n=n,
        date=date,
        harness=harness,
        settings=settings,
        deviations=deviations + ["Training contamination has not been audited."],
        samples=items,
        **extra,
    )


def thinking(folder):
    config = read(folder / "settings.json")
    task = config["task"]
    stats = read(folder / "scores.json")
    n = {"ifeval": 541, "gpqa": 198, "arc-challenge": 1172, "arc-easy": 2376}[task]
    check(stats["total"] == n and config["enable_thinking"], "Wrong task size or mode")
    items = rows(folder / "answers.jsonl")
    unique(items, "index", n)
    items.sort(key=lambda x: x["index"])
    check([x["index"] for x in items] == list(range(n)), "Bad sample indices")
    if task == "ifeval":
        strict = rows(folder / "strict.jsonl")
        loose = rows(folder / "loose.jsonl")
        unique(strict, "prompt", n)
        unique(loose, "prompt", n)
        for i, (item, s, loose_row) in enumerate(
            zip(items, strict, loose, strict=True)
        ):
            check(
                item["prompt"] == s["prompt"] == loose_row["prompt"],
                f"Prompt mismatch {i}",
            )
            item.update(
                strict=s["follow_instruction_list"],
                loose=loose_row["follow_instruction_list"],
                correct=all(s["follow_instruction_list"]),
            )
        check(
            abs(mean(all(x["loose"]) for x in items) - stats["prompt_loose"]) < 1e-9,
            "Loose score mismatch",
        )
        name, metric, key = "IFEval", "prompt_level_strict_acc", "prompt_strict"
        notes = [
            "Google IFEval checks, custom generation. Missing answers count as failures. Truncated finals scored as returned."
        ]
    else:
        name = GPQA if task == "gpqa" else task
        metric, key = "generative accuracy (flexible final answer)", "accuracy"
        notes = [
            "Generated letters scored with custom extraction. Invalid answers count as wrong. "
            "Strict single-letter accuracy is included separately."
        ]
        if task == "gpqa":
            notes.append(
                f"Forced reasoning closure at {config['thinking_token_budget']} tokens."
            )
    value = fraction(items, "correct")
    check(abs(stats[key] - value) < 1e-9, "Score mismatch")
    settings = pick(
        config,
        "workers",
        "limit",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "thinking_token_budget",
        "dataset_revision",
        "dataset_sha256",
        "enable_thinking",
    )
    settings.update(
        add_special_tokens=False,
        dtype="bfloat16",
        template="native",
        shots=0,
        command=f"PICA_VERSION={'v2' if config['model'] == PARENT else 'ftpo-full'} WORKERS={config['workers']} MAX_TOKENS={config['limit']} bash evaluation/rigga.sh {task}",
    )
    samples = [
        pick(
            i,
            "index",
            "finish",
            "tokens",
            "reasoning_closed",
            "reasoning_present",
            "choice",
            "correct",
            "strict_correct",
            "invalid",
            "strict",
            "loose",
        )
        for i in items
    ]
    date = datetime.strptime(folder.name.split("-")[-2], "%Y%m%d").date().isoformat()
    return result(
        name,
        metric,
        100 * value,
        n,
        date,
        "po_ptokach evaluation/thinking.py, vLLM 0.34.0",
        settings,
        notes,
        samples,
        statistics=stats,
        run=folder.name,
        answers_sha256=digest(folder / "answers.jsonl"),
    )


def likelihood(path):
    d = read(path)
    name = d["benchmark"]["id"]
    key = d["assessment"]["decision_metric"]
    obs = next(x for x in d["observations"] if x["metric"] == key)
    if obs["state"] != "ok":
        return
    file = path.parent / "samples.jsonl"
    check(digest(file) == obs["results_sha256"], "CodeSOTA checksum mismatch")
    samples = rows(file)
    unique(samples, "sample_id", obs["n_scored"])
    check(all(x["state"] == "ok" for x in samples), "Unscored CodeSOTA items")
    score = 100 * fraction([x["scores"] for x in samples], key)
    scale = 1 if obs["unit"] == "percent" else 100
    check(abs(score - scale * obs["value"]) < 1e-7, "CodeSOTA aggregate mismatch")
    data = d["protocol"]["dataset"]
    settings = dict(
        dataset=data,
        inference=d["inference"],
        bos=d["protocol"]["bos"],
        shots=d["protocol"]["num_fewshot"],
        model_id=d["model"]["id"],
        command=f"PICA_VERSION=ftpo-full CODESOTA_TASKS={name} bash evaluation/rigga.sh codesota",
    )
    stderr = d["assessment"]["uncertainty"].get("se")
    return result(
        name,
        "accuracy" if name == "multiblimp-pl" else key,
        score,
        len(samples),
        d["execution"]["finished_at"][:10],
        f"CodeSOTA {d['execution']['source_commit']}",
        settings,
        [
            "Log-likelihood only. LFM3 compatibility changes in the evaluation environment.",
            d["assessment"]["evidence"],
        ],
        samples,
        stderr=None if stderr is None else 100 * stderr,
        observation=obs,
        manifest_sha256=digest(path),
        weights_sha256=d["model"].get("weights_sha256"),
    )


def multi_score(items):
    values = []
    for t, count in enumerate([4501, 4501, 4445], 1):
        turn = [x for x in items if x["turn"] == t]
        unique(turn, "conversation", count)
        for mode in ("strict", "loose"):
            values.append(mean(all(x[mode]) for x in turn))
            values.append(mean(flag for x in turn for flag in x[mode]))
    return round(100 * mean(values), 2)


def fabryka(folder, config):
    task = folder.name
    settings = dict(
        workers=config["workers"],
        parser=config["parser"],
        dtype="bfloat16",
        template="native",
        shots=0,
        command=f"WORKERS={config['workers']} bash evaluation/rigga.sh {task}",
    )
    tool = f"Fabryka {config['revision']}, po_ptokach adapter, vLLM 0.34.0"
    if task == "ifstruct":
        repo = folder / "out/ifstruct"
        file = repo / f"results/{LABEL}.json"
        items = read(file)["samples"]
        unique(items, "seed", 2000)
        check(
            {str(x["seed"]) for x in items}
            == {str(x["seed"]) for x in rows(repo / "data/test.hf.jsonl")},
            "Seed mismatch",
        )
        samples = [
            dict(
                seed=x["seed"],
                passed=x["passed"],
                output_format=x["output_format"],
                api_error=bool(x["details"].get("api_error")),
            )
            for x in items
        ]
        errors = sum(x["api_error"] for x in samples)
        check(
            not any(x["api_error"] and x["passed"] for x in samples),
            "API error marked passed",
        )
        settings.update(
            config["sampling"],
            max_tokens_per_turn=config["max_tokens_per_turn"],
            reasoning=True,
        )
        return result(
            "IFStruct",
            "pass_rate",
            100 * fraction(samples, "passed"),
            len(samples),
            datetime.fromtimestamp(file.stat().st_mtime).date().isoformat(),
            tool,
            settings,
            [
                f"Provisional. Harness exited unsuccessfully. {errors} exhausted API errors counted as failures. "
                "Recomputed from saved samples. Custom sampling and timeout."
            ],
            samples,
            file_sha256=digest(file),
            api_errors=errors,
        )
    base = folder / "results" / LABEL
    report = read(base.with_suffix(".json"))
    file = base.with_suffix(".jsonl.gz")
    check(
        report["model"] == LABEL and report["settings"]["reasoning"],
        "Wrong model or mode",
    )
    samples = [
        pick(
            x,
            "task_id",
            "conversation",
            "turn",
            "language",
            "strict",
            "loose",
            "score",
            "forced_empty",
        )
        for x in rows(file)
    ]
    unique(samples, "task_id", 300 if task == "ifbench" else 13447)
    check(report["n"] == len(samples), "Wrong n")
    settings.update(report["settings"])
    if task == "ifbench":
        score = round(100 * fraction(samples, "score"), 2)
        notes = [
            "Two configurations evaluated. Reference preset 25.67%, Pica preset 33.00%. "
            "Parser, sampling and output budget changed together. Extended HTTP timeout."
        ]
    else:
        score = multi_score(samples)
        forced = sum(x["forced_empty"] for x in samples)
        notes = [
            f"Manually disconnected stragglers on turns 2 and 3. {forced} forced-empty turns "
            "including propagated failures, retained in denominator. Custom sampling."
        ]
    check(score == report["score"], "Fabryka score mismatch")
    return result(
        report["benchmark"],
        report["metric"],
        score,
        len(samples),
        report["date"],
        tool,
        settings,
        notes,
        samples,
        stderr=report["stderr"],
        report=report,
        samples_sha256=digest(file),
    )


def collect(root):
    for task in ("ifeval", "gpqa", "arc-easy", "arc-challenge"):
        for folder in sorted(root.glob(f"{task}-thinking-*")):
            if not (folder / "scores.json").exists():
                continue
            if Path(read(folder / "settings.json")["model"]).name == MODEL:
                yield folder.name, thinking(folder)
    for path in sorted(root.glob("codesota-ftpo-full-*/*/manifest.json")):
        d = read(path)
        if (
            d["benchmark"]["id"] in LL
            and d["model"]["id"].split("@")[0] == f"local/{MODEL}"
        ):
            r = likelihood(path)
            if r:
                yield path.parent.name, r
    for path in sorted(root.glob("fabryka-ftpo-full-*/run.json")):
        config = read(path)
        if Path(config["model"]).name != MODEL or config.get("limit") is not None:
            continue
        for task in ("ifbench", "ifstruct", "multi-if"):
            folder = path.parent / task
            if task == "ifstruct":
                if not (folder / f"out/ifstruct/results/{LABEL}.json").exists():
                    continue
            elif not (folder / f"results/{LABEL}.json").exists():
                continue
            yield f"{task}-{path.parent.name}", fabryka(folder, config)
    path = root / "independent-ftpo-full-en.json"
    if path.exists():
        d = read(path)
        check(
            Path(d["model"]).name == MODEL and not d["limited"] and d["pairs"] == 67000,
            "Wrong BLiMP run",
        )
        check(
            abs(d["accuracy_pct"] - 100 * d["correct"] / d["pairs"]) < 1e-8,
            "BLiMP mismatch",
        )
        yield (
            "blimp",
            result(
                "blimp",
                "acc",
                d["accuracy_pct"],
                d["pairs"],
                datetime.fromtimestamp(path.stat().st_mtime).date().isoformat(),
                "po_ptokach evaluation/pairs.py",
                pick(d, "protocol", "batch_size", "dataset_revision"),
                ["Aggregate only. Independent FP32 likelihood implementation."],
                None,
                correct=d["correct"],
            ),
        )


PARENT = "RockTheBoat/loopy-pica-1.7B-SFT-v2"
FINAL = "ifeval-thinking-20261221-141547"
BASELINE = ("ifeval-thinking-20261220-141939", "gpqa-thinking-20261220-144138")


def identify(model, repo):
    """Match the evaluated single-shard checkpoint to public Hub metadata."""
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    with (model / "model.safetensors").open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        params = sum(
            math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__"
        )
        f.seek(0)
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    candidates = (
        [repo]
        if repo
        else [m.id for m in api.list_models(author="RockTheBoat", search="pica")]
    )
    matches = []
    for candidate in candidates:
        info = api.model_info(candidate, files_metadata=True)
        if any(
            f.rfilename == "model.safetensors" and f.lfs and f.lfs.sha256 == sha
            for f in info.siblings
        ):
            matches.append((info.id, info.sha))
    check(
        len(matches) == 1,
        f"Expected one public weight match, found {matches}. Check --repo.",
    )
    return dict(
        hf_repo=matches[0][0],
        revision=matches[0][1],
        sha256=sha,
        params_b=round(params / 1e9, 2),
    )


def metrics(reports):
    """The Arena indexes strict prompt accuracy as ifeval and ifbench."""
    values = {}

    def add(field, value):
        score = round(value, 2)
        check(
            field not in values or score == values[field],
            f"Conflicting runs for {field}",
        )
        values[field] = score

    for key, r in reports.items():
        name = r["benchmark"]
        field = name.lower().replace("-", "_")
        if key == FINAL:
            add("ifeval", r["score"])
            add("ifeval_strict", r["score"])
            add("ifeval_loose", 100 * r["statistics"]["prompt_loose"])
        elif key == "gpqa-thinking-20261221-143625":
            add("gpqa_diamond", r["score"])
        elif name == "IFBench":
            # Select by protocol, never by score or iteration order.
            settings = r["settings"]
            if settings["max_tokens_per_turn"] == 40000:
                expected = dict(
                    temperature=0.7,
                    top_p=0.95,
                    top_k=40,
                    repetition_penalty=1.05,
                    parser="qwen3",
                )
                check(
                    expected.items() <= settings.items(), "Unexpected IFBench protocol"
                )
                add("ifbench", r["score"])
                add(
                    "ifbench_loose",
                    r["report"]["other_metrics"]["prompt_level_loose_acc"],
                )
            else:
                check(
                    settings["max_tokens_per_turn"] == 32768, "Unknown IFBench budget"
                )
                add("ifbench_fabryka", r["score"])
        elif name in ("Multi-IF", "IFStruct", "blimp") or (
            name in LL and "observation" in r
        ):
            add(field, r["score"])
            if name == "Multi-IF":
                for t in (1, 2, 3):
                    add(
                        f"multi_if_turn_{t}",
                        r["report"]["other_metrics"][f"turn_{t}_overall"],
                    )
        elif name in ("arc-easy", "arc-challenge"):
            add(field + "_generative", r["score"])
    return values


def details(values, baseline, reports):
    lines = []
    for field, label in [
        ("ifeval_loose", "IFEval loose"),
        ("ifbench_loose", "IFBench loose"),
        ("ifbench_fabryka", "IFBench strict, Fabryka preset (32,768 tokens)"),
        ("arc_easy_generative", "ARC-Easy, generated answer"),
        ("arc_challenge_generative", "ARC-Challenge, generated answer"),
        *[(f"multi_if_turn_{t}", f"Multi-IF turn {t}") for t in (1, 2, 3)],
    ]:
        if field in values:
            lines.append(f"{label} {values[field]:.2f}%")
    for run in baseline.values():
        field = {"IFEval": "ifeval", GPQA: "gpqa_diamond"}[run["benchmark"]]
        if field in values:
            lines.append(
                f"{run['benchmark']} before and after FTPO {run['score']:.2f}% → {values[field]:.2f}%"
            )
    for run in reports.values():
        if run["benchmark"] == GPQA:
            lines.append(
                f"GPQA reasoning budget {run['settings']['thinking_token_budget']:,} tokens."
            )
    return lines


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def export(root, model, out, identity, author):
    check(not out.exists(), "Use a fresh output directory to avoid mixing runs")
    training = read(model / "ftpo.json")
    check(
        training["epochs"] == 3 and training["steps"] == 1761, "Unexpected training run"
    )
    reports = dict(collect(root))
    for k, r in reports.items():
        if isinstance(r.get("weights_sha256"), str):
            check(r["weights_sha256"] == identity["sha256"], f"Wrong checkpoint in {k}")
        r["identity"] = identity
    check(FINAL in reports, f"Missing {FINAL}")
    baseline = {}
    for key in BASELINE:
        folder = root / key
        if (folder / "scores.json").exists():
            cfg = read(folder / "settings.json")
            check(cfg["model"] == PARENT, f"Unexpected baseline in {key}")
            baseline[key] = dict(
                thinking(folder), model=PARENT, revision=cfg["revision"]
            )
    settings = reports[FINAL]["settings"]
    sampler = pick(
        settings,
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "enable_thinking",
        "add_special_tokens",
    )
    sampler["max_tokens"] = settings["limit"]
    sampler["eos_token_id"] = read(model / "config.json")["eos_token_id"]
    check(sampler["eos_token_id"] == 124900, "Unexpected EOS")
    answers = rows(root / FINAL / "answers.jsonl")
    example = min(
        (r for r in answers if r["response"].strip() and r["finish"] == "stop"),
        key=lambda x: x["index"],
    )
    repo = identity["hf_repo"]
    inference = f"""import sys
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
model = {repo!r}
revision = {identity["revision"]!r}
tok = AutoTokenizer.from_pretrained(model, revision=revision)
llm = LLM(model=model, revision=revision, dtype='bfloat16', max_model_len=73728, generation_config='vllm')
messages = [dict(role='user', content=sys.argv[1])]
prompt = tok.apply_chat_template(messages, enable_thinking=True, tokenize=False, add_generation_prompt=True)
ids = tok.encode(prompt, add_special_tokens=False)
params = SamplingParams(max_tokens={settings["limit"]}, temperature={sampler["temperature"]}, top_p={sampler["top_p"]}, top_k={sampler["top_k"]}, repetition_penalty={sampler["repetition_penalty"]}, skip_special_tokens=False, stop=['<|im_end|>'])
output = llm.generate([dict(prompt_token_ids=ids)], params)[0].outputs[0].text
print(output.partition('</think>')[2].strip())
"""
    name = repo.split("/")[1]
    caveats = []
    for report in reports.values():
        if report["benchmark"] == "IFStruct" and report.get("api_errors"):
            caveats.append(
                f"IFStruct provisional ({report['api_errors']} API errors counted as failures)."
            )
        if report["benchmark"] == "Multi-IF":
            caveats.append(
                "Multi-IF stragglers disconnected on turns 2 and 3. Failed turns and affected later turns counted as failures."
            )
    values = metrics(reports)
    if "blimp" in values:
        caveats.append(
            "English BLiMP used independent FP32 scoring. Only the aggregate was saved."
        )
    if "ifbench" in values:
        caveats.append("IFBench uses the Pica sampler and a 40,000-token budget.")
    entry = dict(
        family="Loopy Pica 1.7B",
        stage_order=3,
        is_base_only=False,
        color="#0f766e",
        know_how=dict(
            sections=[
                dict(
                    title="Additional scores and SFT v2 comparisons",
                    body="\n".join(details(values, baseline, reports)),
                ),
                dict(
                    title="Evaluation protocols",
                    body="ARC columns use log-likelihood scoring. IFEval and IFBench use strict prompt accuracy.\n"
                    + "\n".join(caveats),
                ),
            ]
        ),
        id=re.sub("[^a-z0-9]+", "-", name.lower()).strip("-"),
        name=name,
        hf_repo=repo,
        author=author,
        org=repo.split("/")[0],
        stage="RL",
        params_b=identity["params_b"],
        base_model="LiquidAI/LFM3-1.7B-Base",
        status="self-reported",
        is_reference=False,
        date=max(r["date"] for r in reports.values()),
        metrics=values,
        sampler=sampler,
        recipe_summary=f"LFM3-1.7B-Base, 2.5B SFT tokens from Step-3.5-Flash-SFT, then three epochs of offline FTPO preference optimization on {training['train']} English records. Merged rank-{training['rank']} LoRA. Benchmark overlap unverified."
        + "".join(" " + note for note in caveats),
        inference_code=inference,
        sample_output=example["response"],
    )
    proof = dict(
        identity=identity,
        training=pick(
            training,
            "train",
            "held_out",
            "rank",
            "lr",
            "steps",
            "epochs",
            "global_batch",
            "revision",
        ),
        sample_source=dict(
            run=FINAL,
            index=example["index"],
            selection="first nonempty stopped final answer in dataset order",
        ),
        baseline_runs=list(baseline),
        notes=[
            "Author measurement. No independent reproduction.",
            "No evidence of pre-training SHA256 exclusion against every benchmark test split.",
            "SFT v2 comparisons only where saved. No full matched step-zero suite.",
            "ARC in entry is CodeSOTA log-likelihood acc_norm. Generative ARC is separate.",
            "These are derived scoring records. Original answers and prompts omitted except the sample.",
            "No combined panel score calculated.",
            "IFStruct and BLiMP dates use local file modification times. Review before publishing.",
            "Sample is the saved final answer. Inference code accepts a prompt as the first argument.",
        ],
    )
    out.mkdir(parents=True)
    dump(out / "entry.json", entry)
    dump(out / "provenance.json", proof)
    for k, r in {**reports, **baseline}.items():
        dump(out / f"results_{k}.json", r)
        print(f"{k}: {r['score']:.2f}%, n={r['n']}")
    print("Entry metrics", entry["metrics"])
    print("Local review only:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("../eval/results"))
    parser.add_argument("--model", type=Path, default=Path("runs") / MODEL)
    parser.add_argument("--repo", help="Optional exact Hugging Face model ID")
    parser.add_argument("--author", default="adamo1139")
    parser.add_argument("--out", type=Path, default=Path("runs/arena"))
    args = parser.parse_args()
    export(
        args.results, args.model, args.out, identify(args.model, args.repo), args.author
    )

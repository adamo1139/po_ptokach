# Loopy Pica evaluation on rigga

See [AntiDoom training and comparison](../anti/README.md) for the post-GPQA experiment.
Run from the trainer checkout. The launcher uses the existing training Python
to check the Hub weight hash against the merge and pins the resolved revision
in `$ROOT/eval/model-revision`. It defaults to the NVMe project directory.
For the equal 2400M/2500M merge, set `export PICA_VERSION=v2` in both
terminals. Run `bash evaluation/rigga.sh download` before serving to prefetch
the verified revision into the shared HF cache. The v2 pin lives in
`$ROOT/eval/model-revision-v2`. Unset the variable to use v1 again.

## FTPO IFEval on rigga

Run `PICA_VERSION=ftpo bash evaluation/rigga.sh serve8`. The first run
checks the uploaded weights against `runs/ftpo-english/model.safetensors`
and pins the Hub revision separately in `$ROOT/eval/model-revision-ftpo`.
Once the server is ready, run `PICA_VERSION=ftpo bash evaluation/rigga.sh ifeval`
in a second terminal. FTPO IFEval defaults to the SFT v2 comparison budget
of 40,000 generated tokens, with 128 workers and natural thinking closure.

## Chat and instruction following

Run `bash evaluation/rigga.sh serve8` to dedicate GPUs 0–7 to a single
OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`. Each GPU serves
a full model replica. Send concurrent requests to exercise all eight.
The default context limit is 73,728 tokens. Set `MAX_LEN` to change it.
Leave it running and use a second terminal in the trainer checkout.

```bash
bash evaluation/rigga.sh ifeval
bash evaluation/rigga.sh gpqa
```

Both runs require reasoning. The client renders the pinned template with
`enable_thinking=True`, passes token IDs to /v1/completions, and scores only
the stripped final answer following a nonempty, closed reasoning block.
Missing answers count as failures. A truncated final answer is scored as
returned. Check the truncation count before interpreting the results.
Each prompt gets one sampled completion.
Both tasks use temperature 0.7, top-p 0.95, top-k 40 and repetition penalty 1.05.
The evaluator discards reasoning text, including truncated reasoning.
IFEval uses 128 concurrent requests and 24,000 generated tokens.
GPQA submits all 198 questions concurrently after a short closure probe.
Its 65,536 generated tokens include up to 64,511 reasoning tokens, a one-token
`</think>` and at least 1,024 available answer tokens if the budget is reached.
[vLLM forces the closing marker](https://docs.vllm.ai/en/v0.34.0/features/reasoning_outputs/)
only when needed. Earlier natural closure leaves more room for the answer.
Override `WORKERS` or
`MAX_TOKENS` per run. Results go to `$ROOT/eval/results/*-thinking-*/`.

[Wróbel SFT-v2](https://huggingface.co/SlayerLab/Wrobel-1.7B-SFT)
reports 66.54% strict and 70.24% loose prompt accuracy, and 78.66% loose
instruction accuracy. They disabled thinking for IFEval. We keep it enabled
for Loopy Pica and use [Google's scorer](https://github.com/google-research/google-research/tree/master/instruction_following_eval)
on all 541 prompts and 834 instructions. The generation limit is our choice.

GPQA Diamond uses the public CSV from [OpenAI Simple Evals](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py).
The runner records its URL and SHA-256 in settings.json. Keep answers.jsonl
private because it contains benchmark questions. Wróbel reports 30.30% zero-shot.
Their exact prompt and scoring procedure are unspecified. Our zero-shot run
shuffles choices with seed 42 and expects a single final letter A–D with
optional trailing period or closing parenthesis. This gives `strict_accuracy`.
The expanded `accuracy` also accepts explicit final lines with answer labels,
XML tags, boxed letters, bold formatting or a single copied option.
Missing and invalid answers count as errors in both metrics.

From the trainer checkout, run
`../eval/.judge/bin/python -m evaluation.rescore ../eval/results/gpqa-thinking-YYYYMMDD-HHMMSS`.
This re-downloads the CSV, checks its hash and every saved prompt, and writes
`scores-rescored.json` alongside the original results. No inference is needed.

## Constrained GPQA diagnostic

With v2 already served, run
`PICA_VERSION=v2 MAX_TOKENS=40000 bash evaluation/rigga.sh gpqa-constrained`.
A small preflight tests the two requests before launching 198 workers.
The first request stops at the closing token, an early end, or 38,975 tokens.
The second reuses the exact reasoning IDs, adds one closing tag and the cue
“The correct answer is”, and samples one allowed space-prefixed letter A–D.
Both requests use the normal sampler. Reasoning IDs stay in memory only.
This regenerates reasoning and can require a second prompt prefill.

Report `constrained_accuracy` separately from ordinary GPQA. The
`by_closure` breakdown distinguishes natural closure, budget exhaustion
and early stops. A valid letter is guaranteed by the constraint and says
nothing about the model's ability to finish on its own.

## Optional base-model retention checks

Stop the eight-replica server before using those GPUs for other jobs.
The serving and CodeSOTA environments are separate. The following commands
use one GPU each and can run in separate terminals.

```bash
GPU=0 bash evaluation/rigga.sh codesota
GPU=1 bash evaluation/rigga.sh en
GPU=2 bash evaluation/rigga.sh serve
```

[Wróbel's model card](https://huggingface.co/SlayerLab/Wrobel-1.7B-Preview)
reports FP32 and batch size 16. The published card does not provide its exact
harness revision or all evaluation inputs. Inspect the results for actual
batch size, precision, dataset versions, sample counts, BOS handling and
task failures before comparing. The separate held-out PL/EN monitor files
are outside this evaluation.

The [Fabryka CodeSOTA runner](https://github.com/slayerlabs/benchmarks-fabryka-ai/blob/main/benchmarks/README.md)
scores zero-shot log likelihood directly. Its [catalog](https://github.com/slayerlabs/benchmarks-fabryka-ai/blob/main/benchmarks/BENCHMARKS.md)
lists the following ten tasks from Wróbel's table as implemented. The launcher
uses explicit task IDs and checks the runner help for optional switches.
If its environment predates LFM3 it installs Transformers 5.24.1 in the
evaluation environment. Record this deviation when reporting results.

| CodeSOTA ID | Metric | Wróbel SFT-v2 |
|---|---|---:|
| multiblimp-pl | acc | 94.35% |
| social-iqa | acc | 44.37% |
| arc-challenge | acc_norm | 51.45% |
| piqa | acc_norm | 73.07% |
| arc-easy | acc | 78.41% |
| medmcqa | acc | 40.64% |
| mathqa | acc_norm | 41.27% |
| hellaswag | acc_norm | 58.45% |
| pubmedqa | acc | 63.30% |
| wikitext-2 | runner byte_perplexity, card bpb (verify units) | 1.640 |

English BLiMP (Wróbel 81.69%) is listed as unimplemented in the published
catalog. The independent `en` check scores all 67,000 pairs from nyu-mll/blimp.
Use `GPU=3 bash evaluation/rigga.sh pl` for an independent Polish cross-check.
Both compare summed sentence log probabilities from a single BOS with no
EOS or chat template. Ties count as errors. They use 16 sentences per batch.
Results in `$ROOT/eval/results/independent-*.json` are separate from CodeSOTA.

The optional [vLLM server](https://docs.liquid.ai/deployment/gpu-inference/vllm)
serves BF16 chat on localhost with a 72K context. Test it with:

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"RockTheBoat/loopy-pica-1.7B-SFT","messages":[{"role":"user","content":"Jak nazywa się stolica Polski?"}],"chat_template_kwargs":{"enable_thinking":true},"max_tokens":24000,"temperature":0.7,"top_k":40,"top_p":0.95,"repetition_penalty":1.05}'
```

## GPQA repetition diagnostic

With the original eight-replica server running, use
`bash evaluation/rigga.sh gpqa-probe` for fresh GPQA Diamond inference.
The command uses GPQA's sampler and 198 workers. By default, 21,025 generated
tokens cover 20,000 thinking tokens, one closing token and 1,024 answer tokens. It runs the same detector as `anti-probe`
only on generated IDs before the first closing tag. It never trains.
The directory `results/gpqa-probe-thinking-*/` contains standard GPQA
outputs and numeric diagnostics. Reasoning text and token IDs are discarded.

`loop_start_token` is the one-based position of the first trainable loop
boundary reported for a response, or null. `loops_at_budget` counts responses
with both a loop and at least the configured number of reasoning tokens.
`reached_budget` measures length and cannot establish how the tag was emitted.
The late-loop counts refer to the detected boundary, not the earliest token
where a shorter run would have detected it. The detector can miss repetition
expressed in different words. These are fresh samples, so use the new
accuracy and loop counts together.

### Fabryka instruction-following suite on rigga

From the trainer checkout run `bash evaluation/rigga.sh serve-if` on GPUs 0–7 (eight replicas).
Once ready, run `bash evaluation/rigga.sh if-suite` in another terminal.
Use `ifbench`, `ifstruct` or `multi-if` individually, or append `--limit 5`
for a smoke test. Both commands default to port 8001. Set PORT on both to change it.

The suite uses the local merged ftpo-en-77k-full-3ep checkpoint and the LFM3
reasoning recipes at Fabryka commit 3e27f7a089c3738dbaca8ead7bc234436f6c861b.
It defaults to 128 workers and uses 40000 generated tokens per turn.
The server and clients share IFEval's sampling.json with temperature 0.7,
top_p 0.95, top_k 40 and repetition penalty 1.05. Restart serve-if after
changing sampling.json because vLLM supplies defaults for omitted fields. We use the same qwen3 parser configuration as serve4 in place of
Fabryka’s deepseek_r1. A chat probe checks for separate reasoning and a
complete final answer before the benchmark starts. The launcher
changes model names, routes NLTK data to private storage, and extends IFBench's
300-second request timeout for slow generations. Scorers run unchanged.
Each invocation stages independent harnesses under eval/results/fabryka-ftpo-full-*.
Look in each task's results/ for summaries or out/limit/ for limited runs.
Multi-IF uses a separate pinned Python environment in eval/.multi-if.

## Post-Training Arena draft for the December FTPO run

From the rigga trainer checkout, activate `.venv-train` and run
`python evaluation/arena.py`. The exporter looks for the evaluated checkpoint
under `runs/ftpo-en-77k-full-3ep` and results in `../eval/results`.
It matches the local weights by SHA256 against public RockTheBoat Pica model
metadata. Use `--repo OWNER/MODEL` to restrict the search and `--author` to
override the default GitHub handle adamo1139. No model download is needed.

Review `runs/arena/entry.json`, `provenance.json` and `results_*.json` before
sharing. Use a fresh `--out` for another export. Nothing is posted.
The draft uses the supplied Arena contract. RL denotes offline FTPO after
SFT v2. The metrics include CodeSOTA ARC-Challenge acc_norm and prompt-level
IFEval scores. Separate result files preserve other protocols and attempts.
No agent panel score is inferred. The included sample is the saved final
answer with the lowest completed IFEval index, independent of correctness.

The proof files contain derived item scores where available. English BLiMP
only has an aggregate. IFStruct counts API failures as wrong. Multi-IF
includes interrupted requests and propagated failures. The two SFT v2
comparisons are included when found. A complete matched baseline and
SHA256 exclusion against every benchmark test split are undocumented.
Ask the maintainers about eligibility before requesting inclusion. Keep
the draft self-reported unless they accept stronger evidence.

Arena UI compatibility was checked against SlayerLab/post-training-arena
commit 9081a30d3960893b806f65bf55b3a30cfee7b759. The table uses `ifeval`
and `ifbench` for strict prompt scores. The main IFBench result uses the
40k Pica sampler regardless of which run scored higher. The detail panel
includes the 32k reference run, loose scores, generated ARC answers' accuracy,
Multi-IF turns and available SFT v2 comparisons. The Space computes coverage
and averages from its supported columns. No score is supplied for missing tasks.

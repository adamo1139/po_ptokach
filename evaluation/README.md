# Loopy Pica evaluation on rigga

Run from the trainer checkout. The launcher uses the existing training Python
to check the Hub weight hash against the merge and pins the resolved revision
in `$ROOT/eval/model-revision`. It defaults to the NVMe project directory.
## Chat and instruction following

Run `bash evaluation/rigga.sh serve8` to dedicate GPUs 0–7 to a single
OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`. Each GPU serves
a full model replica. Send concurrent requests to exercise all eight.
The default context limit is 16,384 tokens. Set `MAX_LEN` to change it.
With the merged template, thinking defaults to enabled. Use the benchmark's
specified `chat_template_kwargs.enable_thinking` and decoding parameters.
Check both final content and truncation before scoring generated answers.

Use [Wróbel SFT](https://huggingface.co/SlayerLab/Wrobel-1.7B-SFT) for
instruction-tuned comparisons. Its evaluation settings still need verification.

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

| CodeSOTA ID | Metric | Wróbel 1.00B WSD |
|---|---|---:|
| multiblimp-pl | acc | 94.41% |
| social-iqa | acc | 44.01% |
| arc-challenge | acc_norm | 50.77% |
| piqa | acc_norm | 71.87% |
| arc-easy | acc | 78.58% |
| medmcqa | acc | 41.79% |
| mathqa | acc_norm | 40.74% |
| hellaswag | acc_norm | 58.46% |
| pubmedqa | acc | 65.40% |
| wikitext-2 | byte_perplexity (lower is better) | 1.615 |

English BLiMP (Wróbel 80.51%) is listed as unimplemented in the published
catalog. The independent `en` check scores all 67,000 pairs from nyu-mll/blimp.
Use `GPU=3 bash evaluation/rigga.sh pl` for an independent Polish cross-check.
Both compare summed sentence log probabilities from a single BOS with no
EOS or chat template. Ties count as errors. They use 16 sentences per batch.
Results in `$ROOT/eval/results/independent-*.json` are separate from CodeSOTA.

The optional [vLLM server](https://docs.liquid.ai/deployment/gpu-inference/vllm)
serves BF16 chat on localhost with a 16K context. Test it with:

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"RockTheBoat/loopy-pica-1.7B-SFT","messages":[{"role":"user","content":"Jak nazywa się stolica Polski?"}],"max_tokens":512,"temperature":0}'
```

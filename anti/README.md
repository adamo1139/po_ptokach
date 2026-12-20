# AntiDoom for Loopy Pica

This is an experimental PyTorch adaptation of [Liquid4All AntiDoom](https://github.com/Liquid4All/antidoom).
It imports the upstream repetition detector and token boundary selector and
implements the [FTPO loss](https://github.com/Liquid4All/antidoom/blob/main/src/antidoom/reference_ftpo_trainer.py)
in a custom training loop. A long generation alone never creates a training pair.

## Optional GPU check

After GPQA, with vLLM stopped, run `bash evaluation/rigga.sh anti-smoke`
in the trainer checkout. This performs two optimizer steps on synthetic
inputs up to 6,000 tokens long, checks for a nonzero synchronized adapter
update and discards all weights. Restart `bash evaluation/rigga.sh serve8`
before collecting real data. Skip this check if the original server is busy.

## After GPQA

Keep the original eight-replica server running. In the client terminal
from the trainer checkout run the probe first.

```bash
bash evaluation/rigga.sh anti-probe
```

The probe submits all 512 held-out prompts concurrently to check for repetition
inside reasoning. Set `WORKERS` to cap in-flight requests.
It reports the fraction with a detectable loop boundary and the number
of length stops separately. It uses the benchmark sampler (0.7, top-p
0.95, top-k 40, repetition penalty 1.05) and a 20,000-token generation cap.
`unclosed` counts outputs that omit `</think>`. `loops_after_4000` counts
detected loop boundaries beyond the original 4,000-token cutoff.
This is a short diagnostic. A low rate may miss loops that start later.
Compare the same prompts before and after training. The diagnostic
cannot identify the cause of previous GPQA timeouts.

```bash
bash evaluation/rigga.sh anti-fit
```

Collection uses the eight serving GPUs and 128 concurrent requests.
The collector shuffles [Liquid's prompt mix](https://huggingface.co/datasets/LiquidAI/antidoom-mix-v1.0)
with seed 3407 and reserves the first 512 eligible unique prompts.
It takes single user prompts up to 2,000 tokens and excludes sources
labelled GPQA or IFEval. This is not a full contamination audit.
The dataset and upstream checkout revisions are recorded in the NVMe eval directory.
Collection deliberately elicits loops at temperature 0.1 with top-k 50,
min-p 0.01 and up to 4,000 generated tokens, based on the
[upstream configuration](https://github.com/Liquid4All/antidoom/blob/main/configs/default.yaml).

The default target is 20,000 loop boundaries. Set `PAIRS=256` for a pilot
in a separate work directory or expect to move the pilot model before a
full run. The collector makes one dataset pass. If fewer pairs are found,
it reports the count before training. Fewer than 32 aborts training.
Only prefix IDs through the rejected token pass to the trainer, in memory.
No generation or pair files are saved. Interrupting loses the collection.

**When prompted**, stop the original vLLM server with Ctrl+C in its own
terminal. Press Enter in the client terminal. Training uses the existing
training venv, one PyTorch DDP process per GPU. The default is GPUs 0–7
with `NCCL_P2P_LEVEL=SYS`. Run `ANTI_GPUS=0,1,2,3 bash evaluation/rigga.sh anti-fit`
to use four GPUs or `ANTI_GPUS=0` for one. The training device list is set
when the collector starts. The output directory must be new. Allow about
4 GB for the BF16 merge and FP32 adapter plus dataset and package caches.

Every update covers 16 prefixes globally. On eight GPUs each rank accumulates
two single-example gradients before synchronizing. A long example is paired
with a short one to balance work across ranks. All ranks use the same
global chosen-win metric to decide when to stop. Prefix IDs are shared via
anonymous CPU memory. Only rank zero writes the final checkpoint.

## Adaptation details

The frozen model supplies reference logits for each prefix. We choose up to
20 high-probability alternative tokens within 1% relative probability cutoff
of the best permissible alternative, excluding whitespace, special tokens
and the rejected ID. This differs from upstream alternative sampling.
Frequency-weighted sampling reduces overrepresented rejected tokens.
There is no additional chosen-token frequency balancing. At most 70% of
the pool and at most 12,000 examples are used, rounded down to batches of 16.
LoRA rank 128, alpha 64 targets attention Q/K/V/O and LFM3 MLP w1/w2/w3.
The tied head and convolution weights stay frozen. AdamW warms up to
1.5e-5 over 10% of one epoch. Training stops early if the 20-step mean
fraction of alternatives beating the rejected token reaches 0.4.
The merged model goes to `$ROOT/eval/loopy-pica-antidoom`.
The `adapter/` subdirectory holds the unmerged LoRA tensors and configuration.
The original Hub checkpoint stays unchanged.

## Compare

Start the merged checkpoint in the server terminal.

```bash
ANTIDOOM=1 bash evaluation/rigga.sh serve8
```

Run the following from the client terminal after startup.

```bash
ANTIDOOM=1 bash evaluation/rigga.sh anti-probe
ANTIDOOM=1 bash evaluation/rigga.sh ifeval
ANTIDOOM=1 bash evaluation/rigga.sh gpqa
```

Inspect `eval/results/anti-before-20000.json` and `eval/results/anti-after-20000.json`
alongside accuracy, invalid answers and truncations. Compare GPQA using
the same forced closure policy and token budget on both checkpoints.

## Fresh Step FTPO dataset

From the trainer checkout on machina, run:

```bash
source ../.venv/bin/activate
python -u prepare_ftpo.py
```

This is a separate dataset for learning when to end reasoning. It does
not start AntiDoom or train adapters. The existing loop trainer expects
one rejected token and would need a reader and loss changes for this format.

The script verifies the two local SFT datasets, skips all their sampled
shards at the pinned Step revision, and compares exact token hashes for
whole conversations, first user messages and individual reasoning traces
against both runs and newly accepted examples. This cannot detect paraphrases.
It streams until it finds 20,000 complete conversations of at most 32,768
tokens with reasoning on every assistant turn. It keeps earlier tools and
turns in context and targets the last text reply. A punctuation boundary
with at least 16 reasoning tokens on either side is required.

The default local merge is `../pica-merge/loopy-pica-1.7B-SFT-v2`.
Use `--stage collect` for CPU preparation alone. Use `--stage mine` after
collection or to restart interrupted mining without downloading again.
Mining runs one frozen BF16 forward per conversation on CUDA by default.
Use `--dialogs 20 --out data/ftpo-pilot` for a small independent test.

In `data/ftpo-fresh`, read `tokens.bin` as little-endian uint32.
For each record in `pairs.jsonl`, the input is
`tokens[offset:offset+prefix_length]` and the target is the next token.
A row contains one chosen ID and a list of rejected IDs. Keep records
with the same dialog ID together when splitting. The defaults produce

- 20,000 close decisions preferring `</think>` over four highest-scoring
  ordinary v2 continuations. These are mined alternatives, not observed loops.
- 20,000 continue decisions preferring the recorded next token over a premature close.
- 10,000 answer decisions preferring the first answer token over reopening
  `<think>`. This does not cover untagged reasoning after closure.

The final manifest records the source revision, shard lists, hashes, and
counts. The source terms described in DATASET.md apply.

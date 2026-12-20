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
python -u prepare_ftpo.py --stage collect
```

The default target is 50,000 conversations for exactly 50,000 preference
records. The collection needs the existing local v2 merge and both previous
SFT datasets. It verifies checksums, skips all previously sampled shards
at the pinned Step revision, and compares exact token hashes for whole
conversations, first user messages and individual reasoning traces against
both runs and newly accepted examples. This cannot detect paraphrases.
Keep the original source terms in DATASET.md in mind.

All conversations are complete, include reasoning in every assistant
turn and fit in 32,768 tokens. The final assistant text response supplies
one decision per conversation. Previous turns and tools stay in context.
Each final trace needs a punctuation boundary at least 16 tokens from
both ends. The collector sorts by final trace length and randomly assigns
the same mix in each consecutive group of five. This matches the length
distributions across tasks without reusing conversations.

Copy the entire `data/ftpo-50k` directory to the same relative path on
rigga. Stop the serving process before using its GPUs. From the updated
trainer checkout on rigga, run `bash mine_ftpo.sh`. The launcher uses the
existing v2 HF revision, NVMe caches, training venv and GPUs 0–7.
Override with e.g. `FTPO_GPUS=0,1`. Every GPU runs an independent frozen
BF16 replica. CUDA mining uses the training FA2 and Triton convolution
paths with independent conversation boundaries. Short prefixes share
forwards up to 16,384 tokens or 32 dialogs. Longer examples run alone.
The progress bar counts input tokens because the longest dialogs run first.
Rerunning the same command after interruption reuses complete records
from each worker for matching inputs and settings, including the original
single-dialog SDPA miner. Partial trailing lines are discarded. The
manifest records the count carried over from SDPA. Kernel rounding can
change near-tied rankings. No training runs here.

The preferences are mined from the supplied demonstrations. They do
not represent observed rollouts or correctness judgments.

- 20,000 close decisions prefer the demonstrated closing tag over four
  high-scoring ordinary continuations.
- 20,000 continue decisions prefer the recorded next token over a premature
  close. The miner takes the most likely premature closing position among
  up to four sampled intermediate boundaries in one causal forward.
- 10,000 answer decisions prefer the first answer token over reopening,
  double closing or immediate message end. The miner also rejects at most
  one tentative restart (Wait, Hmm, Maybe or Perhaps) when it ranks in the
  top 40 before and after the close and differs from the recorded target.
  This heuristic can include a legitimate alternative. The manifest counts
  these cases. No rule forces closure solely because a trace is long.

Read `tokens.bin` as little-endian uint32. For each record in
`pairs.jsonl`, the input is `tokens[offset:offset+prefix_length]`.
The next token is the chosen ID. The rejected field is a list of IDs.
Use one training weight per record, averaging over negatives within it.
The final `manifest.json` records counts and hashes. The original loop
trainer expects one rejected token and needs adaptation before training.

## English-only FTPO pilot

The checked-in `anti/ftpo-english.json` contains only IDs, filtering metadata
and hashes for the existing 50K files. The multilingual dataset stays intact.
Rigga already has the source data, and training reads only the selected
prefixes. The trainer validates hashes, unique IDs and disjoint splits.

The filter rejects Han and several other scripts throughout each conversation,
including tools and code. OpenLID-v3 must identify English with a score of
at least 0.60 separately for each complete prose message, reasoning trace,
and final answer. This gives math and code passages their surrounding context
while keeping a long English trace from outweighing a non-English user turn.
Short ambiguous spans and undecodable rejected tokens are excluded.
The classifier can still miss short foreign phrases within English prose.
The trainer checks the selection version to prevent using the previous
chunk-based index. The split uses a deterministic shuffle of eligible IDs.
To reproduce the index on machina with fasttext 0.9.3 and regex installed,
run `TOKENIZERS_PARALLELISM=false python ftpo_english.py --out /tmp/selection.json`.
The training environment does not need the language model or fasttext.

With vLLM stopped, run from the trainer directory on rigga:

```bash
bash train_ftpo.sh --smoke && bash train_ftpo.sh
```

The smoke test checks two updates on the longest training prefixes and
discards them. The real run starts fresh from the pinned SFT v2 weights.
There are 12,440 unique training examples, with 2,000 more reserved for
future evaluation. One epoch uses 155 batches of 64 and 40 of 63, with no
oversampling, truncation or duplicate padding. FTPO averages over rejected
tokens within each record. The 8-GPU DDP trainer uses LoRA rank 128, alpha 64,
BF16 autocast, frozen adapter-disabled reference scores, a 20-step warmup
to 1.5e-5, then constant LR, AdamW with zero weight decay and clipping at 1.
The training win rate is diagnostic only. W&B project is `loopy pica`.
The merged model and separate adapter go to `runs/ftpo-english`.

## 150,000 English training conversations

Run from the trainer checkout on rigga. Collection activates `.venv-train`,
uses the pinned SFT v2 tokenizer and installs missing CPU wheels in isolated
directories on NVMe. It checks the two SFT datasets and original FTPO pilot
locally and downloads missing exclusion files from the Hub.

```bash
bash ftpo_150k.sh collect
```

The collector streams the remaining 66 Step shards and applies the pilot
English filter before mining. Each completed shard has a journal in
`data/ftpo-en-150k.partial`. Repeat the command to resume. After exhausting
new first prompts, collection automatically fills the remaining slots from
compressed local candidates with previously seen first prompts and fresh
reasoning. The 152,000 conversations have distinct first prompts within this
dataset. Previously indexed conversations and reasoning traces remain
excluded. The holdout requires fresh prompts. If both pools run out the
collector reports the actual count and stops without repeating samples.

With GPUs free, run

```bash
bash ftpo_150k.sh mine && bash ftpo_150k.sh smoke && bash ftpo_150k.sh train
```

Mining excludes invalid byte fragments and blocked scripts from the closure
competitors. The audit checks all pairs before creating the split. Training
uses 60,000 close, 60,000 continue and 30,000 answer records, with a separate
2,000-record holdout in the same proportions. One pass takes 2,344 updates
including 234 warmup steps. The pilot hyperparameters and SFT v2 base stay
the same. Training saves the merged model and adapter to `runs/ftpo-en-150k`
at completion. Only collection and mining support resume.

## Recover the 77,018 English dialogs on rigga

Run `bash ftpo_77k.sh` from the trainer directory with all eight GPUs free.
It checks the 132 journals in `data/ftpo-en-150k.partial` and copies their
token file to `data/ftpo-en-77k`. Keep enough NVMe space for that copy and
the final model. The launcher mines preferences once with SFT v2, audits
the pairs, runs a two-update smoke test, then trains from SFT v2.
Use `bash ftpo_77k.sh train` to run training alone after mining.

Each of three epochs visits 75,018 training records once in a different
order. The 2,000 held-out dialogs stay separate. Batches of 127 or 128
records give 587 updates per epoch and 1,761 total. LR warms up once over
176 updates to 1.5e-5 and stays constant. Only the final merged model and
adapter are saved in `runs/ftpo-en-77k-3ep`. Mining supports resume.

### GPU mining throughput

The miner defaults to 65,536 packed prefix tokens and 256 dialogs per GPU.
Attention and convolution reset at every dialog. A single dialog stays whole
even if it exceeds the pack budget. These caps only affect mining.
The progress bar shows tokens per second, the latest pack size and peak
PyTorch allocations per device. Long prefixes are scheduled first.

To reduce the pack budget on rigga, stop the old miner and run
`FTPO_MINE_TOKENS=32768 bash ftpo_77k.sh`. Keep the GPU count and dataset
unchanged to reuse completed worker records. The miner imports existing
prefixes from the previous 16K miner and validates them before continuing.
Larger packs can change BF16 rounding and the ordering of tied candidates.

### Frozen preference audit

On rigga run `bash ftpo_77k.sh audit`. The default 5% sample covers 3,751
training records and 100 holdout records, proportional by task and reasoning
length within each split. Small bins can round to zero. The report saves
the sampled IDs and seed (3407). Use `bash ftpo_77k.sh audit --percent 100`
for the full baseline. This evaluates the saved choices on
the actual mined prefixes with frozen SFT v2, using the local model cache.
No optimizer, W&B, generation or mining is involved. Each GPU saves resumable
per-dialog margins in `runs/ftpo-signal/<id>/`. The same command with the
same visible GPU count reuses them. Reduce `FTPO_MINE_TOKENS` if needed.

The summary separates training and holdout and groups by task and full final
reasoning length. Each record gets equal weight. Within a record, each
rejected token gets equal weight. The margin is chosen minus rejected logit.
`win` measures strictly positive margins. `>=2.0` measures zero preference
loss. `grad%` measures margins at or below 2. At exactly 2 PyTorch propagates
a gradient through clamp even though the loss is zero. `hard` counts records
with a negative margin and `active` counts records with any margin at or
below 2. Percentiles use the smallest margin in each record. The JSON report
also includes raw comparison counts and ties. Frozen reference regularization
is zero. These teacher-forced statistics cannot establish how often free
generation terminates.

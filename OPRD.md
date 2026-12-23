# Full LFM3 OPRD on Rigga

Use the completed bilingual collection in `data/opd-40k`. Earlier manifests
may name a planned 24B teacher. No teacher was used to collect these prompts.
The launcher pins LiquidAI/LFM3-1.7B in `.cache/oprd-lfm3-teacher.sha`
under the project root. Both the frozen teacher and the FTPO student use BF16.

```bash
bash train_oprd.sh --smoke
bash train_oprd.sh --smoke --smoke-tokens 4096
bash train_oprd.sh
```

The launcher checks the pinned snapshots once before torchrun. All ranks
load from the local cache. Smoke mode logs each rank's current phase and
prints Python stacks after 120 seconds without a phase change. Set
`OPRD_TRACE=1` for the same diagnostics during training.

The smoke check reads the first four global batches of conversations per
language (128 each by default), checks those complete chains and performs two updates capped at
32 generated tokens per turn by default, compares model hashes across all ranks and
prints peak allocated memory. It saves nothing. The full run verifies checksums and checks all conversations. Long rollouts can use more VRAM.

## Rollout backend

The default is one persistent vLLM engine per GPU. The launcher uses the
evaluation environment in `.serve`, installing vLLM 0.34.0 if absent. No HTTP
server is needed. Use `--rollout-backend hf` for the Transformers baseline.
Use the same smoke token cap for both backends. At batch 32 only four
sequences run on each GPU. Compare end-to-end tokens per second on long
generations because short runs emphasize weight transfer and startup.

Before every rollout the trainer shares its current BF16 parameters with its
worker through CUDA IPC. The worker wakes weights, loads them using the vLLM
IPC weight transfer engine, wakes the KV cache and generates directly from
prompt IDs. Prefix caching is disabled. The trainer receives raw token IDs
after level-2 sleep releases worker weights and KV cache. Smoke mode compares
selected embedding rows across processes and checks that all vocabulary rows
of the output head match the input embeddings on every refresh. IPC requires compatible PyTorch
builds and a shared local GPU. Expandable allocator segments are disabled
on this path. A worker error stops the run.

`--vllm-kv-mib` defaults to 2048 per GPU. The worker has its own CUDA context
and allocator, excluded from the trainer's peak allocation figure. Check
device-wide usage too. Logged `weight_sync_mean_s` includes waking the engine,
`vllm_generate_mean_s` measures generation and `sleep_mean_s` measures release.

## Parallelism

Use one node with an even number of visible GPUs. The default pairs are
(0,1), (2,3), (4,5), (6,7). Set `OPRD_GPUS` to change the order for PCIe
locality. Each pair trains one replica. The first GPU owns the tied embedding
and first 12 blocks. The second owns the remaining 12 blocks and final norm.
Each GPU keeps only its teacher stage and optimizer state for its student stage.

All eight GPUs generate independently from full student copies. Each pair
exchanges token IDs once per step. Training pipelines one unpadded trajectory
at a time, overlapping the next first-stage forward with second-stage work only when
the two trajectories together have at most 16,384 tokens. Longer trajectories
run individually without truncation.
The pair exchanges teacher and student boundary activations and the student
boundary gradient. The pipeline drains before the last microbatch. DDP
averages accumulated BF16 gradients across matching stages every step,
then the pair clips the full gradient to norm 1 and runs CMuon and AdamW.
The pair exchanges updated stage weights before the next rollout. This
costs a complete student transfer across the pair per update and avoids
inter-GPU traffic on each generated token. No periodic outer optimizer runs.

## Objective

Based on [OPRD equation 6](https://arxiv.org/abs/2606.06021). Each assistant
turn is sampled once from the current student using original conversation
history and reasoning prefill. The source answer for that turn is withheld.
Both backbones read the identical student trajectory. Match all 24 post-residual
outputs **plus the final normalized representation** so the output norm also
receives gradients. Average squared differences over hidden dimensions,
generated tokens and these 25 sites. No additional vector normalization,
logit loss, forced closure or cached rollout reuse. The 512-token arithmetic
chunks cover every generated position including any generated EOS.

By default both languages run for one epoch. Each epoch reshuffles all eligible
turns and generates fresh responses. Smoke mode always runs two updates.
For two English-only passes on Rigga, run

```bash
bash train_oprd.sh --language en --epochs 2 --out runs/oprd-en-2ep \
  --max-new-tokens 8192 --context 24576 --rollout-backend vllm \
  --global-batch 256 --vllm-kv-mib 4096 --save-every 50
```

Only selected language files are opened and verified. Warmup and checkpoint
intervals use global steps across epochs.

Each conversation has equal
weight within its language, split among its turns. Selected languages share the total objective weight equally. Preflight excludes a whole conversation if
any prompt plus the generation reserve exceeds `--context` (16,384 by default).
The run report records exclusions. The default generation cap is 4,096 tokens.
All rollout backends use temperature 0.7, top-k 40, top-p 0.95 and no
repetition penalty (1.0). The run report and W&B config record this sampler.
Benchmark decoding remains separate in `evaluation/sampling.json`.

## Optimization and outputs

Global batch 32 turns. CMuon updates the projection matrices in groups
of two by default (`--muon-batch`). Fused AdamW updates the tied embedding,
normalization and other remaining parameters. Both use zero weight decay,
up to 15 warmup steps and a constant base LR of 1e-5 thereafter.
The output directory defaults to `runs/oprd-full-lfm3`. It holds `oprd.json`,
full Hugging Face model snapshots every 50 steps and `final/`. These are
weights and tokenizer only. Allow about 3.46 GB per snapshot. Use
`--save-every 0` for final export only. W&B logs weighted objective, unweighted
turn MSE, length, cap rate, closure rate, nonempty answer rate, gradient norm,
LR, throughput and rollout times. Use `--no-wandb` to disable.

## Temporary recovery

Every 10 updates the first pipeline pair writes a rolling checkpoint with
both stages, CMuon and AdamW state, and the completed step. The trainer
replaces `recovery.json` only after both new shards are flushed, then removes
the old shards. Allow room for two copies during rotation. A successful
`final/` export removes the rolling files. Use `--recovery-every 0` to disable
rolling saves independently of permanent exports.

After interruption, repeat the same command with `--resume` and the same
`--out`. This requires a completed rolling checkpoint. The trainer checks
the dataset and settings, restores the optimizer and weights, and continues
at the next global step using the original shuffle and learning-rate schedule.
Rollout sampling restarts with a step-dependent seed, so future responses may
differ from an uninterrupted run. W&B starts a new run at the resumed step.
Smoke tests never write recovery files.

## Diagnosing CUDA allocator failures

For a two-GPU check with the same eight sequences per worker as batch 32 on
eight GPUs, run

```bash
OPRD_GPUS=0,1 bash train_oprd.sh --smoke --rollout-backend vllm-resident --global-batch 8
bash train_oprd.sh --smoke --rollout-backend vllm-resident
```

Resident mode disables vLLM sleep and wake. Only the second GPU of each
pipeline pair runs a worker, with weights and cache allocated throughout
training. Both GPUs still train on all trajectories from their pair. CUDA
IPC refresh and smoke verification run every step. Check memory again with
`--smoke-tokens 4096` before training. Each launch prints the directory under
`runs/oprd-logs` containing per-rank stdout and stderr, including worker errors.


## Backward memory stress test

Add `--smoke --stress-context` to the intended training command. Each pair
replaces up to two adjacent training trajectories with repeated token IDs
at the full context and response limits. The rollouts themselves stay short.
This exercises backward memory after optimizer state allocation on step two.
Ignore quality and throughput metrics for this synthetic test. No weights
are saved.

## Experimental rollout acceleration

The default remains eager vLLM. Add `--cuda-graphs` to capture uniform decode
batches with FULL_DECODE_ONLY. The worker prints its configured capture sizes.
Graph pools can consume extra GPU memory. Test two refreshes with the same
engine count, capacity and cache as training on idle GPUs before switching.
For example, after the current run releases the GPUs, run

```bash
bash train_oprd.sh --smoke --smoke-tokens 512 --cuda-graphs \
  --language en --epochs 2 --max-new-tokens 8192 --context 24576 \
  --rollout-backend vllm --global-batch 256 --vllm-kv-mib 4096
```

Compare with the same command without `--cuda-graphs`. The new `rollout_tok_s`
divides all generated tokens by the longest worker rollout, including prompt
preparation, weight refresh and sleep. `generated_tok_s` includes training too.
Use the full 8192-token smoke cap to measure representative throughput.

`--dflash2 /local/draft` takes a compatible vLLM DFlash2DraftModel directory
for the target with config.json, block_size and safetensors. The integration
uses vLLM's dflash method, with block size minus one draft tokens. Only the
student receives trainer IPC updates. Nonresident workers use sleep level 1
with a drafter so weights survive sleep, increasing CPU memory and PCIe traffic.
Resident mode keeps both models loaded. This path requires GPU validation.

Convert the official [LFM3 text drafter](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2)
on CPU in the trainer environment. This only needs the native checkpoint and
the LiquidAI target tokenizer. Local snapshots can be supplied with
`--source` and `--target`. The output directory must be new.

```bash
.venv-train/bin/python convert_dflash2.py
```

The converter checks 81 tensor shapes, maps attention and MLP names, and sets
interleaved RoPE. The target supplies embeddings and the output head. The
mask ID comes from the target pad token per [LiquidAI's conversion notes](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF#conversion).
The output uses vLLM's Qwen3-style drafter configuration. The student stays LFM3.

On idle GPUs, add `--dflash2 data/lfm3-dflash2-vllm` to the graph smoke command
above. The per-step `draft_tokens` and `draft_accepted` counters sum over engines.
`draft_acceptance` is their accepted/proposed ratio when proposals were reported.
Verify nonzero proposals and compare rollout times against graphs alone before
enabling speculative decoding in training. Shape checks cannot establish
numerical equivalence or speedup.

Acceleration settings may change on `--resume` from the same output directory.
Use the original backend and training arguments. Recovery restores both
optimizer stages and the next batch, with fresh sampling. Existing processes
must finish or exit before resuming on the same GPUs or output directory.

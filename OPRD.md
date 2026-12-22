# OPRD-Vanilla on Rigga

The input is the completed bilingual collection in `data/opd-40k`. Earlier
manifests may name a planned 24B teacher. The collector used no teacher.
The trainer always loads LiquidAI/LFM3-1.7B and records its revision.

```bash
bash train_oprd.sh --smoke
bash train_oprd.sh
```

The launcher uses the training environment, all eight visible GPUs by default
and one independent student and frozen teacher replica per GPU. Set
`OPRD_GPUS=4,5,6,7` to select four devices. The first run pins the teacher
commit in the project's `.cache/oprd-lfm3-teacher.sha`. INT8 uses bitsandbytes
for teacher linear weights. Use `--teacher-precision bf16` to compare.
The smoke run checks the dataset, then performs two updates with at most
32 generated tokens per turn and saves nothing. It does not test peak memory.

## Objective and sampling

Based on [OPRD equation 6](https://arxiv.org/abs/2606.06021), with all
response positions selected. For every assistant turn, render its original
history including previous reasoning, and sample once from the current
student with the reasoning opener prefilled. The source answer for that turn
is withheld. Each rank generates its local batch before the optimizer step.
Both backbones read the identical unpadded student trajectory. Match the
post-residual outputs of every decoder block at the generated token positions.
Average squared differences over hidden dimensions, tokens and layers.
The 512-token arithmetic chunks cover the entire response. Include a generated
EOS. A capped sample contributes its actual tokens without an artificial EOS.
No logit loss, forced closure or cached rollout reuse.

One shuffled pass visits every eligible turn. Each conversation has equal
weight within its language, split among its turns. Each language receives
half the total objective weight. Preflight excludes a whole conversation if
any prompt plus the generation reserve exceeds `--context` (16,384 by default).
The run report records exclusions. Increase context if needed before training.
The default generation cap is 4,096 tokens. Generation uses Transformers
and the sampler in `evaluation/sampling.json`.

Default global batch 32, rank-128 LoRA, AdamW with zero weight decay, up to
40 warmup steps to 1e-5 then constant LR. W&B logs unweighted per-turn MSE,
length, cap rate, reasoning closure rate, nonempty final answer rate, gradient
norm and LR. Use `--no-wandb` to disable. The default `runs/oprd-lfm3` holds
the run report, adapter snapshots every 100 steps, a final adapter and
`merged/` for inference. Snapshots contain weights only. Use a fresh
`--out` for another run.

## Communication and diagnostics

Each rank generates and scores locally. Preflight shares prompt lengths once.
Within each shuffled global batch the scheduler distributes long prompts across
ranks. DDP accumulates locally until the final backward on each rank, then
averages LoRA gradients in buckets. The FP32 gradient payload is 413.5 MiB
per update before collective overhead. Use `--grad-comm bf16` to reduce that
to 206.75 MiB with rounding during communication. The optimizer still uses
FP32 parameters. Only rank zero consumes the reduced metrics.

Compare `rollout_min_s` and `rollout_max_s` with `step_seconds` and
`generated_tok_s` on representative updates. Rollout times include prompt
rendering. Their spread measures uneven work, not NCCL transfer time.
`objective` includes the conversation and language weights used for backward.
`mse` averages over turns without those weights. Following the
[authors' Vanilla instructions](https://github.com/ShenzhiYang2000/OPRD),
neither model's hidden vectors are L2-normalized before taking the MSE.

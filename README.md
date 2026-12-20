# loopy pica

Full-parameter fine-tuning of [LiquidAI/LFM3-1.7B-Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
on a random sample from [Step-3.5-Flash-SFT](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT).
Experimental PyTorch implementation of [MuLoCo](https://github.com/facebookresearch/MuLoCo).
Transformers supplies the model and tokenizer. There is no HF Trainer or DDP.

## Setup

Use a separate environment on each machine. Python 3.11 and PyTorch 2.9.0 are
the CPU test versions. The target GPU setup still needs validation. PyTorch is
pinned because the low-precision matrix update uses its internal Muon function.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements.txt
OMP_NUM_THREADS=1 python -m unittest -v
```

## Continue Loopy Pica SFT on fresh 32K packs

On machina, use the existing preparation environment and tokenizers 1.0.0 install.
Keep the original `data/2b-tools` directory available for exclusion checks.

```bash
source ../.venv/bin/activate
python -u prepare_continue.py
```

The script streams fresh Step shards from the original source revision.
It excludes every previously sampled shard, including the partially consumed
last one. SHA-256 fingerprints of complete token ID sequences exclude exact
duplicates against the previous dataset and within the candidate pool.
Related prompts with different answers can still occur.

The picker requires nonempty reasoning on every assistant turn, matched
reasoning markers and a final nonempty assistant answer. It counts the
entire formatted conversation including tools, delimiters and trailing newline.
It rejects anything over 32,768 tokens. The first progress target is 625M
eligible tokens, providing spare lengths for exact fits. If necessary it
streams more. Selection is length-dependent. No source conversation is
sliced or repeated. Temporary candidates are removed on exit. Allow about
6 GB of disk space for the initial pool and output, plus headroom. There
is no partial download resume for this script.

The final `data/500m-fresh-32k` directory contains exactly 500M targets.
Transfer it to the same relative path on rigga before benchmarking.

```bash
source .venv-train/bin/activate
export NCCL_P2P_LEVEL=SYS OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
torchrun --standalone --nproc-per-node=8 train.py --data data/500m-fresh-32k --benchmark 16
```

For the full run omit `--benchmark 16`. Continued SFT starts from the final
`RockTheBoat/loopy-pica-1.7B-2000M` checkpoint at revision
`4998d2378d4f4cc51dd75d09223521fca7a94546` with fresh optimizers.
Earlier 500M manifests naming the SFT merge remain usable because the
tokenizer files and chat template are identical. The trainer records the
actual initial checkpoint separately from the dataset provenance.
The trainer splits each 32K pack at dialog boundaries with a default target
of 16,384 tokens per microbatch (`--micro-tokens`). Longer dialogs run alone
with saved backbone activations offloaded to CPU during the forward pass.
This preserves full attention and loss masks at the cost of extra PCIe traffic.
Gradients accumulate with the original per-step token denominator.

On rigga, workers finish local GPU work and wait on a CPU Gloo barrier
before the MuLoCo NCCL operations and mid-round recovery reductions.
The arrival timeout is one hour. Each rank prints progress every 16 steps
and its wait time. The launcher uses loopback for this single-host job.

The original schedule is scaled to 576 steps with a 40-step warmup and the
same average batch. MuLoCo synchronizes every 16 steps for 36 rounds. Throughout continued SFT, user content has weight 0.2
and reasoning content has weight 0.3 except for the last 1,024 tokens of
each assistant reasoning trace, which have weight 1.0. Shorter traces get
full weight throughout. Answers, wrappers, system and tool tokens keep
weight 1.0. The trainer applies these weights at read time using the existing
loss types. After warmup the LR stays constant. Both optimizers use zero
weight decay for continued SFT. Permanent exports go to `runs/continue-500m`
at 400M (step 448) and 500M (step 576). The 450M pack boundary is unchanged.
The rolling weights are refreshed every 100 steps and removed on completion.
The reader rejects a pack that would split a conversation.

## Prepare data

```bash
uv pip install --target .tok-v1 --no-deps tokenizers==1.0.0
python -u prepare.py --threads 16 --batch-size 64
```

The extra install is needed once on the preparation machine. Transformers
requires tokenizers 0.23 for chat rendering. The script loads the isolated
1.0.0 engine for native parallel batch encoding. User and reasoning spans are tracked
using LFM3 message and think tags. Startup compares IDs and masks to the offset-based
reference. Compression runs in parallel and preserves input order. Changing
thread count or batch size reuses the same v1 cache. Earlier 0.23 caches stay
separate. An interrupted shard restarts from its beginning.

The sampler shuffles the list of raw JSON shards with seed 42. It opens
one at a time, filtering and tokenizing as it reads. It stops at the first
batch with enough qualifying tokens, then shuffles the
selected conversations locally and trims to exactly 2B targets. Network usage
depends on the rejection rate and read-ahead. The progress bar shows JSON
bytes consumed this run, excluding cached shards and transport overhead.

This is cluster sampling. Topics concentrated in a few shards may be over-
or underrepresented. Use `--fraction 0.5` to randomly consider half the rows
in each shard for broader coverage at the cost of more network traffic.
The manifest records the visited shards. The compressed token cache under
`pool/` resumes by shard with the same seed, revisions, fraction and budget.
The final files take about 10 GB. Allow another 5 GB plus headroom for the
cache, which can be removed after verifying the output.

Keep only conversations with at least one assistant turn and nonblank reasoning
on **every** assistant turn. Accept `reasoning_content` or a leading, closed
`<think>...</think>` block. A missing trace rejects the whole conversation.
System, user and tool messages do not need traces. The trainer checks the
filter version recorded in the manifest.
The initial system or user message can carry a conversation-specific tool list.
The LFM3 template receives that list separately for each conversation and emits
the definitions in the system prompt. The schema-aware cache and `data/2b-tools`
output are separate from older runs. The trainer checks the manifest format.
The manifest pins both upstream revisions. Inspect counts before uploading.
The [dataset terms](DATASET.md) include a noncommercial restriction.

```bash
hf auth login
hf upload RockTheBoat/po_ptokach_2b data/2b-tools . --repo-type dataset
```

## Eight-GPU machine

Use a stable Python 3.11 in a fresh venv. Transformers 5.24.1 can load
precompiled FlashAttention 2 from Hugging Face Kernels for Torch 2.14.1/cu132.
The commands below refuse source builds. The optimized trainer still JITs
other kernels at runtime. To avoid that too, pass `--no-compile --no-liger
--no-fused-loss --no-triton-conv` to train.py.

```bash
uv pip install --only-binary=:all: 'torch==2.14.1+cu132' --index https://download.pytorch.org/whl/cu132
uv pip install --only-binary=:all: -r requirements.txt 'kernels>=0.18.2,<0.19' liger-kernel==0.8.7
python - <<'PY'
import torch
from kernels import get_kernel

print(torch.__version__, torch.version.cuda, torch.cuda.device_count())
fa2 = get_kernel("kernels-community/flash-attn2", version=4)
cu = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
q, k, v = [torch.randn(192, 4, 128, device="cuda", dtype=torch.bfloat16,
                       requires_grad=True) for _ in range(3)]
out = fa2.flash_attn_varlen_func(q, k, v, cu, cu, 128, 128, causal=True)
out.float().square().mean().backward()
assert all(t is not None and torch.isfinite(t).all() for t in (out, q.grad, k.grad, v.grad))
print("Packed BF16 FA2 forward and backward passed")
PY
export NCCL_P2P_LEVEL=SYS
hf download RockTheBoat/po_ptokach_2b --repo-type dataset --local-dir data/2b-tools
nvidia-smi topo -m
OMP_NUM_THREADS=1 python -m unittest -v test_fast
torchrun --standalone --nproc-per-node=8 probe.py
torchrun --standalone --nproc-per-node=8 train.py --benchmark 16
```

The probe times synthetic all-reduces. The benchmark runs the first real round,
including the sharded outer update, without checkpoint writes. It discards the
result. A 12-hour run needs 46,297 aggregate targets/s including I/O. Allow
extra time for loading, checkpoints and export. The first round has more tokens
than an average round. Use its tokens/s, not a fixed seconds-per-round cutoff.
GPU throughput and 24 GiB fit still need measurement. A cold run includes
compilation overhead. Compare a second round (`--benchmark 32`) and the
highest allocated memory across workers (`round/max_peak_GiB`).

### Kernel settings

The defaults use FlashAttention 2, BF16, compiled decoder layers, Liger
RMSNorm and SwiGLU, Liger fused linear cross-entropy, a packed Triton width-7
depthwise convolution, batched CMuon and fused AdamW. The fused loss projects
each distinct loss-weight group separately with sum reduction. This preserves
the denominator and avoids materializing the full sequence's logits.
The convolution checks conversation IDs in both forward and backward.
The standard parameter names are retained for export.

| Benchmark option | Effect |
|---|---|
| `--no-compile` | Run decoder layers eagerly |
| `--no-liger` | Use PyTorch RMSNorm and SwiGLU |
| `--no-fused-loss --chunk 512` | Use chunked PyTorch cross-entropy |
| `--no-triton-conv` | Clear history with zero gaps in the PyTorch convolution path |
| `--muon-batch 1` | Process one independent projection at a time. Default 4 batches same-shaped projections together |
| `--no-fused-adam` | Use ordinary AdamW for non-Muon parameters |
| `--keep-layers 1` | Retain activations for the last block and checkpoint the rest. Default 0 checkpoints all blocks to limit VRAM at 16k |
| `--cuda-graphs` | Request graph capture via Inductor reduce-overhead mode. Variable layouts may skip capture or use extra memory |
| `--no-triton-conv --cudnn-benchmark` | Allow cuDNN algorithm tuning when PyTorch dispatches to cuDNN |

For a reference run without Liger, use both `--no-liger --no-fused-loss`.
To test the Triton convolution on CPU, run
`TRITON_INTERPRET=1 OMP_NUM_THREADS=1 python -m unittest test_fast.FastPath.test_conv`.


```bash
torchrun --standalone --nproc-per-node=8 train.py --out runs/base-2b
```

### CMuon inside MuLoCo

Following [CMuon](https://arxiv.org/abs/2608.02502) and the
[Qwen3.8-Flash-Next optimizer description](https://www.alibabacloud.com/blog/qwen-3-8-flash-next-a-new-architecture-towards-ultimate-cost-efficiency_603501),
split fused parameters by function before orthogonalization. Each LFM3
convolution input projection (6144 × 2048) becomes three 2048 × 2048 row
views for B, C and x. Each gets its own normalization, five Newton–Schulz
iterations and RMS-matched scale based on its own dimensions. Q, K, V and
SwiGLU projections are already separate in this model. The Muon batch size
only controls how many independent projections run together. Outer sync
and model export retain the original parameter layout.

Each worker has a full BF16 model and its own Muon momentum, low bits of
matrix weights and FP32 AdamW state for embeddings, head, norms, convolution
filters and other non-matrix parameters. Every 16 optimizer updates the workers
reduce-scatter FP32 weights, apply Nesterov to the difference between the
previous shared snapshot and the worker mean, then all-gather new weights.
Only the outer snapshot and velocity are sharded. Local optimizer states persist.
The default inner LR uses square-root scaling from the first AdamW SFT phase
in [LFM3 Table 9](https://arxiv.org/pdf/2612.00514#page=19).
The mean global batch is 2B / 2304 ≈ 868,056 tokens per local optimizer step
across eight workers. The 16-step outer interval does not multiply this count.
This gives a shared base LR estimate of `1.8e-5 * sqrt(868055.56 / 12600000)`.
Override the target with `--lr`. The default warms up from 7.38212e-8 on step 1 to 4.72456e-6
on step 64, then stays constant through step 2304. Syncs and the stage transition preserve the schedule. CMuon applies [RMS matching](https://arxiv.org/pdf/2502.16982#page=4) once per
projection, multiplying the base by `0.2 * sqrt(max(rows, cols))` for the
orthogonalized update. This yields coefficients of 4.276e-5 for 2048-square
projections and 8.281e-5 for 7680-wide MLP matrices. Use `--muon-lr` only to
override the base before this multiplier, leaving AdamW at `--lr`. The outer LR is 0.7 and momentum is 0.6. There is no validation loop, automatic LR search or 12-hour cutoff.

| Stage | Targets | Local steps | Sync rounds | Packs per step per GPU | Reasoning weight | User weight |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,400,000,000 | 1536 | 96 | 6–7 | 1 | 0.2 |
| 2 | 600,000,000 | 768 | 48 | 5–6 | 0.05 | 0.2 |

Each pack has 16,384 targets except for one short tail per worker at 1.4B,
1.6B, 1.8B and 2B. Stage 2 has three equal 200M segments of 16 rounds each.
At seven packs the machine consumes 917,504 tokens per update. Each independent
worker uses 114,688 of those. The scheduler varies accumulation to finish both
stages on full sync boundaries. Sum weighted cross-entropy and divide by the number
of targets. User content gets weight 0.2 throughout. System messages, tool
outputs, final answers and standalone wrapper tokens keep weight 1. Regenerate
older datasets with `prepare.py` to produce `loss_types.bin`.

Conversation starts reset positions and insert an EOS input to predict the first
token. Long conversations can span blocks, with one predecessor token carried
over and no cached context. FlashAttention gets variable-length boundaries.
Convolution branches reset history at each conversation. Startup checks
that changing the first conversation leaves the next hidden states unchanged.
Activation checkpointing and fused output projection limit memory.

## Permanent exports

Rank zero publishes three Hugging Face directories after synchronization.
Each includes BF16 weights, config and tokenizer. Allow about 10 GB total.

| Global targets | Step | Round | Directory under --out |
|---:|---:|---:|---|
| 1,600,000,000 | 1792 | 112 | `1600m/` |
| 1,800,000,000 | 2048 | 128 | `1800m/` |
| 2,000,000,000 | 2304 | 144 | `final/` |

## Rolling weights

Every 100 steps from 100 through 2300, the trainer averages the eight local
weights in FP32 and atomically replaces `runs/base-2b/recovery.safetensors`.
This separate reduction leaves training weights, momentum and the regular
16-step sync schedule unchanged. The file contains BF16 parameters plus
step, settings and W&B ID metadata. It takes about 3.22 GiB or 6.44 GiB
during replacement. Allow about 17 GiB total including permanent exports.
Successful completion removes the rolling file. Benchmarks never write it.

To restart after an interruption with the same arguments, append:

```bash
torchrun --standalone --nproc-per-node=8 train.py --resume runs/base-2b/recovery.safetensors
```

The trainer uses the pinned base model, loads the saved weights and starts
at the next step with the original data position and LR schedule. Local
optimizers and outer Nesterov history start fresh. The worker differences
and RNG state are lost. Any already published milestone exports are kept.

## Weights & Biases

Run `wandb login` on the training host or set `WANDB_API_KEY` in the environment.
Rank zero logs one run to `loopy pica` under the default account or
`WANDB_ENTITY`. Benchmarks get separate runs. Each local update records rank
zero loss and pre-clip gradient norm, LR, user and reasoning weights and aggregate token counts.
Each worker clips the accumulated gradient L2 norm to 3.0 before the optimizer step.
Live throughput (`train/estimated_tokens_s`) divides global batch tokens by rank
zero's step time. Live aggregate TFLOP/s (`train/estimated_tflops`) extrapolates that worker's
packed attention and dense FLOPs for the current step. Both exclude outer sync.
Use `round/tokens_s` for measured throughput across workers.
At each outer update, `round/loss` is the weighted loss summed across all
workers divided by the round's total target count. Throughput includes outer
synchronization and excludes checkpoint writes. The estimated `round/tflops` uses
six FLOPs per unique parameter per target plus forward and backward attention
matrix products counted from packed causal positions and sliding windows.
Divide the total across all workers by elapsed round seconds and 1e12.
This estimates useful model throughput without assuming any GPU peak.
Compilation, recomputation and optimizer time count toward elapsed time.
Use `WANDB_MODE=offline` to queue
logs on disk when the training host lacks network access.

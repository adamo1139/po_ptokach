#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv-train/bin/activate
root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
export HF_HOME=/media/nvme_2tb/maked/hf_home
export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/tmp" UV_CACHE_DIR="$root/.cache/uv"
export WANDB_DIR="$root/wandb" WANDB_CACHE_DIR="$root/.cache/wandb"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${OPRD_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
mkdir -p "$TMPDIR" "$WANDB_DIR"
if [[ " $* " != *" --teacher-precision bf16 "* && " $* " != *" --teacher-precision=bf16 "* ]]; then
    python -c "import bitsandbytes" 2>/dev/null || uv pip install --only-binary=:all: --no-deps bitsandbytes
fi
# Pin the same teacher across the smoke check and training.
pin="$root/.cache/oprd-lfm3-teacher.sha"
if [[ ! -s "$pin" ]]; then
    revision=$(python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("LiquidAI/LFM3-1.7B").sha)')
    printf '%s\n' "$revision" > "$pin"
fi
exec torchrun --standalone --nproc-per-node="${#gpus[@]}" train_oprd.py --teacher-revision "$(cat "$pin")" "$@"

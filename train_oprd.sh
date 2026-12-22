#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv-train/bin/activate
root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
export HF_HOME=/media/nvme_2tb/maked/hf_home
export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/tmp" UV_CACHE_DIR="$root/.cache/uv"
export WANDB_DIR="$root/wandb" WANDB_CACHE_DIR="$root/.cache/wandb"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
# CUDA IPC must export the trainer's allocations to another Python process.
if [[ " $* " == *" --rollout-backend hf "* || " $* " == *" --rollout-backend=hf "* ]]; then
    export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
else
    export PYTORCH_ALLOC_CONF=expandable_segments:False
    unset PYTORCH_CUDA_ALLOC_CONF
    if [[ " $* " != *" --vllm-python"* && ! -x .serve/bin/vllm ]]; then
        [[ -x .serve/bin/python ]] || uv venv --python 3.12 .serve
        uv pip install --python .serve/bin/python --only-binary=:all: 'vllm==0.34.0'
    fi
fi
export CUDA_VISIBLE_DEVICES="${OPRD_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
mkdir -p "$TMPDIR" "$WANDB_DIR"
# Pin the same teacher across the smoke check and training.
pin="$root/.cache/oprd-lfm3-teacher.sha"
if [[ ! -s "$pin" ]]; then
    revision=$(python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("LiquidAI/LFM3-1.7B").sha)')
    printf '%s\n' "$revision" > "$pin"
fi
echo "Preparing student and teacher in the shared cache"
python -u -c 'from train_oprd import prefetch; import sys; prefetch(sys.argv[1])' "$(cat "$pin")"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p runs/oprd-logs
logs=$(mktemp -d runs/oprd-logs/run-XXXXXXXX)
echo "Per-rank torchrun logs: $PWD/$logs"
exec torchrun --log-dir "$PWD/$logs" --tee 3 --standalone --nproc-per-node="${#gpus[@]}" train_oprd.py --teacher-revision "$(cat "$pin")" "$@"

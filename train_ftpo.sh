#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv-train/bin/activate
root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
export HF_HOME=/media/nvme_2tb/maked/hf_home
export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/tmp"
export CUDA_CACHE_PATH="$root/.cache/cuda" TRITON_CACHE_DIR="$root/.cache/triton"
export TORCH_HOME="$root/.cache/torch" TORCHINDUCTOR_CACHE_DIR="$root/.cache/inductor"
export WANDB_DIR="$root/wandb" WANDB_CACHE_DIR="$root/.cache/wandb"
export NCCL_P2P_LEVEL=SYS OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${FTPO_GPUS:-0,1,2,3,4,5,6,7}"
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
mkdir -p "$TMPDIR" "$WANDB_DIR"
pin="$root/eval/model-revision-v2"
revision=$(cat "$pin")
model=$(python - "$revision" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("RockTheBoat/loopy-pica-1.7B-SFT-v2",revision=sys.argv[1],local_files_only=True))
PY
)
if [[ ${1:-} == --audit ]]; then
    shift
    exec python -u audit_ftpo_signal.py --model "$model" --revision "$revision" "$@"
fi
exec torchrun --standalone --nproc-per-node="${#gpus[@]}" train_ftpo.py --model "$model" --revision "$revision" "$@"

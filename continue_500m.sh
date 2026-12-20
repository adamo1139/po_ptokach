#!/usr/bin/env bash
# Foreground continued SFT on rigga.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv-train/bin/activate
root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
export HF_HOME=/media/nvme_2tb/maked/hf_home
export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/tmp"
export TORCH_HOME="$root/.cache/torch" TORCHINDUCTOR_CACHE_DIR="$root/.cache/inductor"
export TRITON_CACHE_DIR="$root/.cache/triton" CUDA_CACHE_PATH="$root/.cache/cuda"
export WANDB_CACHE_DIR="$root/.cache/wandb" WANDB_DIR="$root/wandb"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export GLOO_SOCKET_IFNAME=lo
export NCCL_P2P_LEVEL=SYS OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
mkdir -p "$TMPDIR" "$WANDB_DIR"
test -s data/500m-fresh-32k/manifest.json || { echo "Missing data/500m-fresh-32k/manifest.json" >&2; exit 1; }
hf download RockTheBoat/loopy-pica-1.7B-2000M --revision 4998d2378d4f4cc51dd75d09223521fca7a94546
exec torchrun --standalone --nproc-per-node=8 train.py --data data/500m-fresh-32k --out runs/continue-500m "$@"

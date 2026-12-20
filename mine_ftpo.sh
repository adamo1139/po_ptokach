#!/usr/bin/env bash
# Run in the foreground on rigga.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv-train/bin/activate
root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
export HF_HOME=/media/nvme_2tb/maked/hf_home
export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/tmp"
export CUDA_CACHE_PATH="$root/.cache/cuda" TRITON_CACHE_DIR="$root/.cache/triton"
export TORCH_HOME="$root/.cache/torch" TORCHINDUCTOR_CACHE_DIR="$root/.cache/inductor"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${FTPO_GPUS:-0,1,2,3,4,5,6,7}"
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
mkdir -p "$TMPDIR"
case "${1:-}" in
  "") out=data/ftpo-50k; expected=50000 ;;
  --english-77k) out=data/ftpo-en-77k; expected=77018 ;;
  --english-150k) out=data/ftpo-en-150k; expected=152000 ;;
  *) echo "Usage: bash mine_ftpo.sh [--english-150k|--english-77k]" >&2; exit 2 ;;
esac
pin="$root/eval/model-revision-v2"
[[ -s "$pin" ]] || PICA_VERSION=v2 bash evaluation/rigga.sh download
model=$(python - "$(cat "$pin")" "$expected" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("RockTheBoat/loopy-pica-1.7B-SFT-v2",revision=sys.argv[1],local_files_only=sys.argv[2]=="77018"))
PY
)
if [[ $expected == 77018 ]]; then
    PYTHONPATH="$PWD/data/.ftpo-deps${PYTHONPATH:+:$PYTHONPATH}" python -u recover_ftpo.py "$model"
fi
[[ -s $out/source.json ]] || { echo "Missing $out/source.json. Copy the collection first." >&2; exit 1; }
python - "$out/source.json" "$expected" <<'PY'
import json,sys
with open(sys.argv[1]) as f:
    meta=json.load(f)
if meta.get("format") != "ftpo_candidates_v2" or meta["dialogs"] != int(sys.argv[2]):
    raise SystemExit(f"Expected {sys.argv[2]} fresh FTPO candidates")
if int(sys.argv[2]) != 50000 and not meta.get("language_model"):
    raise SystemExit("Expected English-screened conversations")
PY
if [[ ! -s "$out/manifest.json" ]]; then
    python -u prepare_ftpo.py --out "$out" --model "$model" --stage mine --workers "${#gpus[@]}"
fi
if [[ $expected != 50000 ]]; then
    python -u ftpo_large.py "$model/tokenizer.json" "$out"
fi

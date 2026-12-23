#!/usr/bin/env bash
# Keep the rollout environment used by the interrupted run intact.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
export HF_HOME=/media/nvme_2tb/maked/hf_home
export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/tmp" UV_CACHE_DIR="$root/.cache/uv"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
mkdir -p "$TMPDIR" "$UV_CACHE_DIR"
python_bin=.serve/bin/python
if ! "$python_bin" -c 'from importlib.metadata import version; assert version("vllm") == "0.35.0"' 2>/dev/null; then
    python_bin=.serve-dspark/bin/python
    [[ -x "$python_bin" ]] || uv venv --python 3.12 .serve-dspark
    uv pip install --python "$python_bin" --torch-backend=auto 'vllm==0.35.0'
fi
"$python_bin" -c 'from vllm.model_executor.models.lfm3 import Lfm3ForCausalLM; assert Lfm3ForCausalLM.supports_eagle3'
draft=$(.venv-train/bin/python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("rasyosef/LFM3-1.7B-DSpark", allow_patterns=["*.json", "*.safetensors"]))
PY
)
echo "DSpark snapshot $draft"
exec bash train_oprd.sh --smoke --smoke-tokens 1024 --language en --global-batch 256 \
    --context 16384 --rollout-backend vllm --vllm-kv-mib 4096 --cuda-graphs \
    --vllm-python "$python_bin" --dspark "$draft"

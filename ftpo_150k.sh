#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
data=data/ftpo-en-150k
case "${1:-}" in
  collect|collect-more)
    if [[ -s "$data/source.json" ]]; then
        echo "Collection already complete in $data"
        exit 0
    fi
    source .venv-train/bin/activate
    root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
    export HF_HOME=/media/nvme_2tb/maked/hf_home
    export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/tmp"
    export UV_CACHE_DIR="$root/.cache/uv" PIP_CACHE_DIR="$root/.cache/pip"
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
    mkdir -p "$TMPDIR" data
    # Keep extra CPU wheels and the native tokenizer outside the training venv.
    export PYTHONPATH="$PWD/data/.ftpo-deps${PYTHONPATH:+:$PYTHONPATH}"
    if ! python -c 'import fasttext, ijson, jinja2, regex' 2>/dev/null; then
        uv pip install --python "$VIRTUAL_ENV/bin/python" --target data/.ftpo-deps \
            --only-binary=:all: --no-deps fasttext-wheel ijson jinja2 regex
    fi
    if [[ ! -s .tok-v1/tokenizers/__init__.py ]]; then
        uv pip install --python "$VIRTUAL_ENV/bin/python" --target .tok-v1 \
            --only-binary=:all: --no-deps tokenizers==1.0.0
    fi
    python -c 'from ftpo_large import ensure_inputs; ensure_inputs()'
    pin="$root/eval/model-revision-v2"
    [[ -s "$pin" ]] || PICA_VERSION=v2 bash evaluation/rigga.sh download
    model=$(python - "$(cat "$pin")" <<'PYTHON'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("RockTheBoat/loopy-pica-1.7B-SFT-v2", revision=sys.argv[1],
                        allow_patterns=["*.json", "*.jinja"]))
PYTHON
)
    exec python -u prepare_ftpo.py --stage collect --english-150k --model "$model"
    ;;
  mine) exec bash mine_ftpo.sh --english-150k ;;
  train|smoke)
    args=(--data "$data" --selection "$data/english.json" --out runs/ftpo-en-150k)
    if [[ $1 == smoke ]]; then args+=(--smoke); fi
    exec bash train_ftpo.sh "${args[@]}"
    ;;
  *) echo "Usage: bash ftpo_150k.sh collect|collect-more|mine|smoke|train" >&2; exit 2 ;;
esac

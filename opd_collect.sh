#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
export HF_HOME=/media/nvme_2tb/maked/hf_home UV_CACHE_DIR="$root/.cache/uv"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export OPD_V2_PIN="$root/eval/model-revision-v2"
exec uv run --no-project --python 3.11 --index https://download.pytorch.org/whl/cpu --with torch \
    --with datasets --with ijson --with fasttext-wheel --with regex \
    --with tokenizers==1.0.0 --with tqdm --with numpy \
    python -u prepare_opd.py "$@"

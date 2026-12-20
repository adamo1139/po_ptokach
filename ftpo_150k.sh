#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
data=data/ftpo-en-150k
case "${1:-}" in
  collect|collect-more)
    source ../.venv/bin/activate
    if ! python -c 'import fasttext' 2>/dev/null; then
        # Use the existing CPython fastText wheel without replacing venv packages.
        base=$(python -c 'import sys; print(f"{sys.base_prefix}/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")')
        mkdir -p data/.lid
        for lib in "$base"/fasttext "$base"/fasttext_pybind*.so; do
            [[ -e "$lib" ]] || { echo "Install fasttext-wheel in ../.venv" >&2; exit 1; }
            ln -sfn "$lib" data/.lid/
        done
        export PYTHONPATH="$PWD/data/.lid${PYTHONPATH:+:$PYTHONPATH}"
    fi
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
    args=()
    if [[ $1 == collect-more ]]; then args+=(--allow-prior-prompts); fi
    exec python -u prepare_ftpo.py --stage collect --english-150k "${args[@]}"
    ;;
  mine) exec bash mine_ftpo.sh --english-150k ;;
  train|smoke)
    args=(--data "$data" --selection "$data/english.json" --out runs/ftpo-en-150k)
    if [[ $1 == smoke ]]; then args+=(--smoke); fi
    exec bash train_ftpo.sh "${args[@]}"
    ;;
  *) echo "Usage: bash ftpo_150k.sh collect|collect-more|mine|smoke|train" >&2; exit 2 ;;
esac

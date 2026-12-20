#!/usr/bin/env bash
# Recover the exhausted 150k collection and train from SFT v2 on rigga.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
data=data/ftpo-en-77k
case "${1:-run}" in
  run)
    bash ftpo_77k.sh mine
    bash ftpo_77k.sh smoke
    exec bash ftpo_77k.sh train
    ;;
  audit) shift; exec bash train_ftpo.sh --audit --data "$data" "$@" ;;
  mine) exec bash mine_ftpo.sh --english-77k ;;
  smoke|train)
    args=(--data "$data" --selection "$data/english.json" --out runs/ftpo-en-77k-3ep
          --global-batch 128 --epochs 3)
    if [[ $1 == smoke ]]; then args+=(--smoke); fi
    exec bash train_ftpo.sh "${args[@]}"
    ;;
  *) echo "Usage: bash ftpo_77k.sh [run|mine|audit|smoke|train]" >&2; exit 2 ;;
esac

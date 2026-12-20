#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
filtered=data/ftpo-en-77k-hard
bash train_ftpo.sh --audit --data data/ftpo-en-77k --filter-out "$filtered"
exec bash train_ftpo.sh --data "$filtered" --selection "$filtered/english.json" \
    --out runs/ftpo-en-77k-hard --global-batch 32 --epochs 3 --save-each-epoch

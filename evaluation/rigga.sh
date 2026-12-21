#!/usr/bin/env bash
# Run in a subshell on rigga. Leave the training venv untouched.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${ROOT:-/media/nvme_2tb/maked/zakrecona_sroka}
work=$root/eval
export HF_HOME=${HF_HOME:-/media/nvme_2tb/maked/hf_home}
export UV_CACHE_DIR=$root/.cache/uv UV_PYTHON_INSTALL_DIR=$root/.cache/python
export XDG_CACHE_HOME=$root/.cache TMPDIR=$root/tmp VLLM_CACHE_ROOT=$root/.cache/vllm
export CUDA_CACHE_PATH=$root/.cache/cuda TRITON_CACHE_DIR=$root/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$root/.cache/inductor
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
replicas=1
if [[ ${1:-} == serve8 || ${1:-} == serve-if ]]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    replicas=8
elif [[ ${1:-} == serve4 ]]; then
    export CUDA_VISIBLE_DEVICES=4,5,6,7
    replicas=4
elif [[ ${1:-} == anti-fit || ${1:-} == anti-smoke ]]; then
    export CUDA_VISIBLE_DEVICES=${ANTI_GPUS:-0,1,2,3,4,5,6,7}
    export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-SYS}
else
    export CUDA_VISIBLE_DEVICES=${GPU:-0}
fi
case ${1:-} in
    serve-if|if-suite|ifbench|ifstruct|multi-if)
        PICA_VERSION=${PICA_VERSION:-ftpo-full}
        [[ $PICA_VERSION == ftpo-full && ${ANTIDOOM:-0} != 1 ]] || exit 2
        PORT=${PORT:-8001}
        WORKERS=${WORKERS:-128}
        if [[ $1 != serve-if ]]; then export CUDA_VISIBLE_DEVICES=""; fi
        ;;
esac
unset VIRTUAL_ENV
model=RockTheBoat/loopy-pica-1.7B-SFT
pin=model-revision
expected=9f5bc26794a89c772cc2b774aae17134bd09c75e09cedf8317343387044cebac
case ${PICA_VERSION:-v1} in
    v1) ;;
    ftpo-full)
        case ${1:-} in
            serve-if|if-suite|ifbench|ifstruct|multi-if|serve|serve4|serve8|codesota|en|ifeval|arc-easy|arc-challenge|gpqa) ;;
            *) echo "Unsupported ftpo-full command" >&2; exit 2 ;;
        esac
        model=$(realpath "$here/../runs/ftpo-en-77k-full-3ep")
        [[ -s "$model/model.safetensors" && -s "$model/config.json" ]] || {
            echo "Missing final merged checkpoint at $model" >&2; exit 1;
        }
        pin=
        WORKERS=${WORKERS:-198}
        MAX_TOKENS=${MAX_TOKENS:-40000}
        ;;
    v2|ftpo|ftpo-hard)
        case ${1:-} in
            serve|serve4|serve8|codesota|en|ifeval|arc-easy|arc-challenge|gpqa|gpqa-constrained|gpqa-probe|download) ;;
            *) echo "Unsupported $PICA_VERSION command" >&2; exit 2 ;;
        esac
        [[ ${ANTIDOOM:-0} != 1 ]] || { echo "Unset ANTIDOOM for $PICA_VERSION" >&2; exit 2; }
        if [[ $PICA_VERSION == ftpo || $PICA_VERSION == ftpo-hard ]]; then
            model=RockTheBoat/loopy-pica-1.7B-FTPO
            pin=model-revision-ftpo
            merged=ftpo-english
            if [[ $PICA_VERSION == ftpo-hard ]]; then
                model+=-Hard
                pin+=-hard
                merged=ftpo-en-77k-hard
                MAX_TOKENS=${MAX_TOKENS:-40000}
            fi
            if [[ ! -s "$work/$pin" ]]; then
                expected=$(sha256sum "$here/../runs/$merged/model.safetensors")
                expected=${expected%% *}
            fi
            if [[ ${1:-} == ifeval ]]; then
                MAX_TOKENS=${MAX_TOKENS:-40000}
            fi
        else
            model=$model-v2
            pin=model-revision-v2
            expected=5fc2b895436a09fbd162c9195f029f0cfdde4e4c328a09de5bce1285e548ced1
        fi
        ;;
    *) echo "Use PICA_VERSION=v1, v2, ftpo ftpo-hard or ftpo-full" >&2; exit 2 ;;
esac
train_python=$here/../.venv-train/bin/python
suite=$work/benchmarks-fabryka-ai
mkdir -p "$TMPDIR" "$work" "$work/results"
cd "$work"
if [[ ! -x "$train_python" ]]; then
    echo "Missing trainer/.venv-train. Run from the trainer checkout on rigga." >&2
    exit 1
fi
if [[ -n "$pin" && ! -s "$pin" ]]; then
    "$train_python" - "$model" "$expected" "$pin" <<'PY'
from huggingface_hub import HfApi
from pathlib import Path
import sys
info=HfApi().model_info(sys.argv[1],files_metadata=True)
weights=next(f for f in info.siblings if f.rfilename=="model.safetensors")
if not weights.lfs or weights.lfs.sha256!=sys.argv[2]:
    raise ValueError("Hub weights differ from the verified local merge")
Path(sys.argv[3]).write_text(info.sha+"\n")
PY
fi
revision=main
model_revision_args=()
if [[ -n "$pin" ]]; then
    revision=$(cat "$pin")
    model_revision_args=(--revision "$revision" --tokenizer-revision "$revision")
fi
anti_out=$work/loopy-pica-antidoom
if [[ ${ANTIDOOM:-0} == 1 ]]; then
    [[ -s "$anti_out/ftpo.json" ]] || { echo "Missing AntiDoom checkpoint" >&2; exit 1; }
    model=$anti_out
    revision=main
fi
printf 'GPU %s | %s @ %s\n' "$CUDA_VISIBLE_DEVICES" "$model" "$revision"
case "${1:-}" in
    download)
        exec "$train_python" - "$model" "$revision" <<'PYTHON'
from huggingface_hub import snapshot_download
import sys
print(snapshot_download(sys.argv[1], revision=sys.argv[2]))
PYTHON
        ;;
    anti-smoke)
        exec "$train_python" -u "$here/../anti/fit.py" "$model" "$revision" "$anti_out" --smoke
        ;;
    anti-probe|anti-fit|gpqa-probe)
        [[ -d antidoom/.git ]] || git clone --depth 1 https://github.com/Liquid4All/antidoom.git
        git -C antidoom rev-parse HEAD | tee anti-revision
        [[ -x .judge/bin/python ]] || uv venv --python 3.12 .judge
        source .judge/bin/activate
        uv pip install 'transformers==5.24.1' tqdm 'jinja2>=3.1.6' datasets requests pyyaml
        export PYTHONPATH="$work/antidoom/src:$here/.."
        if [[ $1 == gpqa-probe ]]; then
            exec python -u "$here/thinking.py" gpqa "$model" "$revision" --anti-probe \
                --port "${PORT:-8000}" ${WORKERS:+--workers "$WORKERS"} ${MAX_TOKENS:+--limit "$MAX_TOKENS"}
        fi
        exec python -u "$here/../anti/collect.py" "${1#anti-}" "$model" "$revision" "$train_python" \
            --out "$anti_out" --port "${PORT:-8000}" ${WORKERS:+--workers "$WORKERS"} --target "${PAIRS:-20000}"
        ;;
    if-suite|ifbench|ifstruct|multi-if)
        [[ -d "$suite/.git" ]] || git clone https://github.com/slayerlabs/benchmarks-fabryka-ai.git "$suite"
        exec "$train_python" -u "$here/fabryka_if.py" "$1" --port "$PORT" --workers "$WORKERS" --model "$model" "${@:2}"
        ;;
    serve-if|serve|serve4|serve8)
        if [[ ! -x .serve/bin/vllm ]]; then
            [[ -x .serve/bin/python ]] || uv venv --python 3.12 .serve
            source .serve/bin/activate
            uv pip install --only-binary=:all: 'vllm==0.34.0'
        fi
        source .serve/bin/activate
        python - "$replicas" <<'PY'
import sys
import torch
if torch.cuda.device_count() != int(sys.argv[1]):
    raise SystemExit(f"Expected {sys.argv[1]} CUDA devices, saw {torch.cuda.device_count()}")
PY
        reasoning_args=(--reasoning-parser qwen3 --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}')
        if [[ $1 == serve-if ]]; then
            exec vllm serve "$model" --served-model-name pica77kq3 \
              --data-parallel-size "$replicas" --tensor-parallel-size 1 --api-server-count 1 \
              --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --max-model-len "${MAX_LEN:-73728}" \
              --gpu-memory-utilization 0.80 --enforce-eager "${reasoning_args[@]}" \
              --generation-config vllm --override-generation-config "$(<"$here/sampling.json")" --seed 0
        fi
        exec vllm serve "$model" "${model_revision_args[@]}" \
          --data-parallel-size "$replicas" --tensor-parallel-size 1 --api-server-count 1 \
          --host 127.0.0.1 --port "${PORT:-8000}" --dtype bfloat16 \
          --generation-config vllm --max-model-len "${MAX_LEN:-73728}" --gpu-memory-utilization 0.80 --enforce-eager \
          "${reasoning_args[@]}" \
          --enable-auto-tool-choice --tool-call-parser qwen3_coder
        ;;
    ifeval|arc-easy|arc-challenge|gpqa|gpqa-constrained)
        [[ -x .judge/bin/python ]] || uv venv --python 3.12 .judge
        source .judge/bin/activate
        uv pip install 'transformers==5.24.1' tqdm 'jinja2>=3.1.6'
        if [[ $1 == ifeval ]]; then
            if [[ ! -d google-research/.git ]]; then
                git clone --depth 1 --filter=blob:none --sparse https://github.com/google-research/google-research.git
            fi
            git -C google-research sparse-checkout set instruction_following_eval
            git -C google-research rev-parse HEAD | tee results/ifeval-revision
            # NLTK rejects shared writable ancestors on the NVMe mount.
            runtime=${XDG_RUNTIME_DIR:-/run/user/$UID}
            [[ -d $runtime && -O $runtime && -w $runtime ]] || runtime=$HOME
            export PYTHONPATH=$work/google-research NLTK_DATA="$runtime/loopy-pica-nltk"
            mkdir -m 700 -p "$NLTK_DATA"
            uv pip install absl-py langdetect nltk immutabledict
            python - <<'PYTHON'
import os
import nltk
from instruction_following_eval import evaluation_lib

if not nltk.download("punkt_tab", download_dir=os.environ["NLTK_DATA"], raise_on_error=True):
    raise SystemExit("Failed to download punkt_tab")
nltk.sent_tokenize("First sentence. Second sentence.")
PYTHON
        fi
        if [[ $1 == arc-* ]]; then uv pip install datasets; fi
        task=("$1")
        if [[ $1 == gpqa-constrained ]]; then
            task=(gpqa --constrained)
        fi
        exec python -u "$here/thinking.py" "${task[@]}" "$model" "$revision" --port "${PORT:-8000}" \
            ${WORKERS:+--workers "$WORKERS"} ${MAX_TOKENS:+--limit "$MAX_TOKENS"}
        ;;
    pl|en)
        # Independent check, not a result produced by the CodeSOTA runner.
        if [[ "$1" == en ]]; then
            uv pip install --python "$train_python" --only-binary=:all: --target "$work/pairs-deps" --no-deps "pyarrow==20.0.0"
            export PYTHONPATH=$work/pairs-deps
        fi
        exec "$train_python" "$here/pairs.py" "$1" --model "$model" --revision "$revision" \
            --out "$work/results/independent-${PICA_VERSION:-v1}-$1.json"
        ;;
    codesota)
        [[ -d "$suite/.git" ]] || git clone --depth 1 https://github.com/slayerlabs/benchmarks-fabryka-ai.git "$suite"
        cd "$suite/benchmarks"
        git rev-parse HEAD | tee "$work/results/codesota-revision"
        uv sync --extra eval --python 3.12
        source .venv/bin/activate
        # Older CodeSOTA locks predate native Lfm3ForCausalLM.
        lfm3_deps="$work/codesota-lfm3-deps"
        export PYTHONPATH="$lfm3_deps${PYTHONPATH:+:$PYTHONPATH}"
        if ! python -c 'import torch; from transformers import Lfm3ForCausalLM; import numpy; from packaging.version import Version; assert Version("1.22.4") <= Version(numpy.__version__) < Version("2.3"); assert torch.cuda.is_available()'; then
            # Install outside the upstream checkout so its dependency pins do
            # not apply to the LFM3 compatibility layer.
            codesota_python=$(command -v python)
            (
                cd "$work"
                uv --no-config pip install --python "$codesota_python" \
                    --only-binary=:all: --target "$lfm3_deps" --upgrade \
                    'transformers==5.24.1' 'numpy>=1.22.4,<2.3'
                if ! PYTHONPATH="$lfm3_deps" python -c 'import torch; assert torch.cuda.is_available()'; then
                    uv --no-config pip install --python "$codesota_python" \
                        --only-binary=:all: --target "$lfm3_deps" \
                        --index-url https://download.pytorch.org/whl/cu132 'torch==2.14.1+cu132'
                fi
            )
            python -c 'from transformers import Lfm3ForCausalLM'
        fi
        python "$here/prepare_codesota_lm_eval.py" \
            "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" "$lfm3_deps"
        if ! python -c 'import peft'; then
            (
                cd "$work"
                uv --no-config pip install --python "$VIRTUAL_ENV/bin/python" \
                    --only-binary=:all: --target "$lfm3_deps" --no-deps 'peft==0.21.2'
            )
        fi
        python -c 'from lm_eval.models.huggingface import HFLM; import lm_eval.models.hf_vlms as vision; print(vision.__file__)'
        python - <<'PY'
import torch
from transformers import Lfm3ForCausalLM
if not torch.cuda.is_available():
    raise SystemExit("CodeSOTA needs a CUDA torch build. Inspect the active evaluation environment.")
print(torch.__version__, torch.cuda.get_device_name(0))
PY
        uv pip freeze > "$work/results/environment.txt"
        python -m codesota.runner --list | tee "$work/results/catalog.txt"
        python -m codesota.runner --help | tee "$work/results/runner-help.txt"
        helpfile=$work/results/runner-help.txt
        tasks=multiblimp-pl,social-iqa,arc-challenge,piqa,arc-easy,medmcqa,mathqa,hellaswag,pubmedqa,wikitext-2
        destination="$work/results/codesota-${PICA_VERSION:-v1}-$(date -u +%Y%m%d-%H%M%S)"
        mkdir -p "$destination"
        git rev-parse HEAD > "$destination/revision.txt"
        tasks=${CODESOTA_TASKS:-$tasks}
        options=(--model "$model" --out "$destination")
        if [[ ! -d "$model" ]]; then
            options+=(--revision "$revision")
        fi
        if grep -q -- '--batch-size' "$helpfile"; then
            options+=(--batch-size 16)
        else
            echo "Runner has no --batch-size override. Check the recorded batch size before comparing to Wróbel." >&2
        fi
        if grep -q -- '--dtype' "$helpfile"; then
            options+=(--dtype float32)
        fi
        if grep -q -- '--device ' "$helpfile"; then
            options+=(--device cuda)
        fi
        printf '%q ' python -m codesota.runner --benchmarks "$tasks" "${options[@]}" > "$destination/command.txt"
        python -m codesota.runner --benchmarks "$tasks" "${options[@]}" 2>&1 | tee "$destination/runner.log"
        ;;
    *) echo "Usage: GPU=0 bash evaluation/rigga.sh {serve-if|if-suite|ifbench|ifstruct|multi-if|download|serve8|serve4|serve|gpqa-probe|anti-smoke|anti-probe|anti-fit|ifeval|arc-easy|arc-challenge|gpqa|gpqa-constrained|codesota|pl|en}" >&2; exit 2 ;;
esac

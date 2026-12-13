#!/usr/bin/env bash
# Multi-task generalization evaluation across the four test splits.
#
# Pipeline: build evaluation queries (CPU, cached) -> multi-GPU sharded inference -> aggregate metrics.
#
# Usage:
#   bash scripts/eval/eval_generalization.sh
#   MODEL=OursQwen LLM_NAME_OR_PATH=Cloud07/Protein-Evidence-Reasoning-4B bash scripts/eval/eval_generalization.sh
#   TASK=sub DIVISION=d1 bash scripts/eval/eval_generalization.sh
#   TASK=all DIVISION=all TEST_SIZE=0 bash scripts/eval/eval_generalization.sh
#   MODEL=InstructProtein CACHE_DIR=/path/to/cache bash scripts/eval/eval_generalization.sh
#   THINKING=0 NUM_SHARDS=1 SCORING=first_token bash scripts/eval/eval_generalization.sh
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}" || exit 1

detect_gpu_list() {
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        echo "${CUDA_VISIBLE_DEVICES}"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        local count
        count=$(nvidia-smi -L | wc -l)
        if (( count > 0 )); then
            seq -s, 0 $((count - 1))
        else
            echo "0"
        fi
    else
        echo "0"
    fi
}

GPU_LIST="$(detect_gpu_list)"
IFS=',' read -r -a GPU_ARRAY <<< "${GPU_LIST}"

MODEL="${MODEL:-OursQwen}"                   # OursQwen | InstructProtein | ProtT3
TASK="${TASK:-all}"                          # all | go | sub | catalytic | function | ec
DIVISION="${DIVISION:-all}"                  # all | d1 | time | d3 | inter
NUM_SHARDS="${NUM_SHARDS:-${#GPU_ARRAY[@]}}" # Number of parallel GPU shards
BATCH_SIZE="${BATCH_SIZE:-12}"
SEED="${SEED:-2025}"
SCORING="${SCORING:-both}"                   # generate | first_token | both
THINKING="${THINKING:-1}"                    # OursQwen only: 1=reasoning enabled, 0=direct answer
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TEST_SIZE="${TEST_SIZE:-1000}"               # Proteins sampled per division; 0 = full split
ONLY_TASKS="${ONLY_TASKS:-}"                 # Optional space-separated subset, e.g. "go_mf"
MAX_PER_TASK="${MAX_PER_TASK:-}"             # Optional per-task sample cap
NO_VARIANTS="${NO_VARIANTS:-0}"              # 1=disable prompt variants
VARIANTS="${VARIANTS:-}"                     # Optional subset of prompt variants, e.g. "v0"
OUT_DIR="${OUT_DIR:-tmp/eval_generalization}"
LLM_NAME_OR_PATH="${LLM_NAME_OR_PATH:-models/stage3/checkpoint-8372}"

# If LLM_NAME_OR_PATH is a training root containing checkpoint-* subdirectories, pick the latest.
if [[ -d "${LLM_NAME_OR_PATH}" && ! -f "${LLM_NAME_OR_PATH}/adapter_config.json" && ! -f "${LLM_NAME_OR_PATH}/config.json" ]]; then
    LATEST_STEP=$(ls -d "${LLM_NAME_OR_PATH}"/checkpoint-* 2>/dev/null \
        | sed 's/.*checkpoint-//' | sort -n | tail -1) || true
    if [[ -n "${LATEST_STEP:-}" ]]; then
        LLM_NAME_OR_PATH="${LLM_NAME_OR_PATH}/checkpoint-${LATEST_STEP}"
        echo "[config] Using latest checkpoint: ${LLM_NAME_OR_PATH}"
    fi
fi

CACHE_DIR="${CACHE_DIR:-}"                   # InstructProtein model cache directory
PROT3_CHECKPOINT="${PROT3_CHECKPOINT:-}"     # ProtT3 checkpoint path
PROT3_ROOT="${PROT3_ROOT:-${PLM_ROOT}/../ProtT3}"

case "${MODEL}" in
    OursQwen|InstructProtein) PY="${PY:-${PYTHON:-python}}" ;;
    ProtT3)                   PY="${PY:-${PROTT3_PYTHON:-python}}" ;;
    *) echo "[ERROR] Unknown MODEL: ${MODEL}" >&2; exit 1 ;;
esac

if [[ "${DIVISION}" == "all" ]]; then
    DIVISIONS="d1 time d3 inter"
else
    DIVISIONS="${DIVISION}"
fi

if [[ "${TASK}" == "all" ]]; then
    TASK_GROUPS="go sub catalytic function ec"
else
    TASK_GROUPS="${TASK}"
fi

TAG=$([[ "${TEST_SIZE}" -gt 0 ]] && echo "n${TEST_SIZE}" || echo "full")
RUN_DIR="${OUT_DIR}/${TAG}"

export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${RUN_DIR}" logs

echo "[config] model=${MODEL} task=${TASK} divisions=(${DIVISIONS}) split_tag=${TAG} shards=${NUM_SHARDS} scoring=${SCORING}"
echo "[config] thinking=$([[ "${MODEL}" == "OursQwen" && "${THINKING}" != "0" ]] && echo on || echo off/na) max_new_tokens=${MAX_NEW_TOKENS}"
echo "[config] out_dir=${RUN_DIR}"

for DIV in ${DIVISIONS}; do
    MISSING=0
    for G in ${TASK_GROUPS}; do
        [[ -f "${RUN_DIR}/samples_${G}_${DIV}_seed${SEED}.jsonl" ]] || MISSING=1
    done

    if [[ "${MISSING}" -ne 0 ]]; then
        echo "[build] ${DIV}: building evaluation samples (task=${TASK})"
        BUILD_ARGS=(--out_dir "${RUN_DIR}" --task "${TASK}" --division "${DIV}" --seed "${SEED}")
        [[ "${TEST_SIZE}" -gt 0 ]] && BUILD_ARGS+=(--test_size "${TEST_SIZE}")
        [[ -n "${ONLY_TASKS}" ]] && BUILD_ARGS+=(--only_tasks ${ONLY_TASKS})
        [[ -n "${MAX_PER_TASK}" ]] && BUILD_ARGS+=(--max_per_task "${MAX_PER_TASK}")
        [[ "${NO_VARIANTS}" == "1" ]] && BUILD_ARGS+=(--no_variants)
        [[ -n "${VARIANTS}" ]] && BUILD_ARGS+=(--variants ${VARIANTS})
        "${PY}" -m plm.eval.generalization.runner build "${BUILD_ARGS[@]}"
    else
        echo "[build] ${DIV}: reusing existing evaluation samples"
    fi

    echo "[run] ${DIV} / ${MODEL} (${NUM_SHARDS} shards, batch_size=${BATCH_SIZE}, seed=${SEED})"
    PIDS=()
    for i in $(seq 0 $((NUM_SHARDS - 1))); do
        GPU_ID="${GPU_ARRAY[$(( i % ${#GPU_ARRAY[@]} ))]}"
        RUN_ARGS=(--model "${MODEL}" --task "${TASK}" --division "${DIV}" --out_dir "${RUN_DIR}"
                  --seed "${SEED}" --shard_idx "${i}" --num_shards "${NUM_SHARDS}"
                  --batch_size "${BATCH_SIZE}" --scoring "${SCORING}"
                  --max_new_tokens "${MAX_NEW_TOKENS}")
        if [[ "${MODEL}" == "OursQwen" ]]; then
            RUN_ARGS+=(--llm_name_or_path "${LLM_NAME_OR_PATH}")
            [[ "${THINKING}" == "0" ]] && RUN_ARGS+=(--no_thinking)
        fi
        [[ "${MODEL}" == "InstructProtein" && -n "${CACHE_DIR}" ]] && RUN_ARGS+=(--cache_dir "${CACHE_DIR}")
        if [[ "${MODEL}" == "ProtT3" ]]; then
            RUN_ARGS+=(--prott3_checkpoint "${PROT3_CHECKPOINT}" --prott3_root "${PROT3_ROOT}")
        fi

        CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PY}" -m plm.eval.generalization.runner run "${RUN_ARGS[@]}" \
            > "${RUN_DIR}/shard${i}_${MODEL}_${DIV}.log" 2>&1 &
        PIDS+=($!)
    done

    FAILED=0
    for pid in "${PIDS[@]}"; do
        wait "${pid}" || FAILED=1
    done
    if [[ "${FAILED}" -ne 0 ]]; then
        echo "[ERROR] Shard failed for ${DIV}. Check ${RUN_DIR}/shard*_${MODEL}_${DIV}.log" >&2
        exit 1
    fi
done

METRICS_ARGS=(--out_dir "${RUN_DIR}" --model "${MODEL}" --task "${TASK}" --seed "${SEED}"
              --scoring "${SCORING}")
if [[ "${SCORING}" == "generate" || "${SCORING}" == "both" ]]; then
    echo
    echo "[metrics] Free-form generation scoring"
    "${PY}" -m plm.eval.generalization.metrics "${METRICS_ARGS[@]}" --field predict
fi
if [[ "${SCORING}" == "first_token" || "${SCORING}" == "both" ]]; then
    echo
    echo "[metrics] First-token scoring"
    "${PY}" -m plm.eval.generalization.metrics "${METRICS_ARGS[@]}" --field predict_ft
fi

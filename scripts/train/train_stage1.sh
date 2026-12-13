#!/usr/bin/env bash
# Stage 1: Cross-modal projector alignment (ESM-2 and Qwen3-4B frozen).
#
# Usage:
#   bash scripts/train/train_stage1.sh
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/train/train_stage1.sh
#   PER_DEVICE_BATCH_SIZE=2 GLOBAL_BATCH_SIZE=16 bash scripts/train/train_stage1.sh
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
mkdir -p logs

detect_gpus() {
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        tr ',' '\n' <<<"${CUDA_VISIBLE_DEVICES}" | grep -c '[0-9]'
    elif command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -L | wc -l
    else
        echo 1
    fi
}

NUM_GPUS="${NUM_GPUS:-$(detect_gpus)}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-2}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-16}"
OUTPUT_DIR="${OUTPUT_DIR:-models/stage1}"
BASE_MODEL="${BASE_MODEL:-models/base}"
DATASET="${DATASET:-data/train_data/stage1_train.json}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: NUM_GPUS must be a positive integer, got '${NUM_GPUS}'." >&2
    exit 1
fi
if (( GLOBAL_BATCH_SIZE % (PER_DEVICE_BATCH_SIZE * NUM_GPUS) != 0 )); then
    echo "Error: GLOBAL_BATCH_SIZE (${GLOBAL_BATCH_SIZE}) must be divisible by PER_DEVICE_BATCH_SIZE * NUM_GPUS ($((PER_DEVICE_BATCH_SIZE * NUM_GPUS)))." >&2
    exit 1
fi
GRAD_ACCUM=$(( GLOBAL_BATCH_SIZE / (PER_DEVICE_BATCH_SIZE * NUM_GPUS) ))

export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR MASTER_PORT

DS_ARGS=(--master_port "${MASTER_PORT}")
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    DS_ARGS+=(--num_gpus "${NUM_GPUS}")
fi

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
deepspeed "${DS_ARGS[@]}" \
    src/plm/train/train.py \
    --llm_name_or_path "${BASE_MODEL}" \
    --dataset "${DATASET}" \
    --output_dir "${OUTPUT_DIR}" \
    --deepspeed configs/zero3.json \
    --model_max_length 2048 \
    --num_train_epochs 1 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --bf16 True \
    --save_strategy "steps" \
    --save_steps 2000 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --freeze_llm True \
    --train_input_embeddings False \
    --lora_enable False \
    --learning_rate 1e-3 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.03 \
    --gradient_checkpointing False \
    --report_to "tensorboard" \
    --save_only_model True

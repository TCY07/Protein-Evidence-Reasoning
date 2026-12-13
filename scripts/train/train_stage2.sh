#!/usr/bin/env bash
# Stage 2: Fine-grained comprehension training (LoRA SFT + projector).
#
# Usage:
#   bash scripts/train/train_stage2.sh
#   CKPT=models/stage1/checkpoint-6227 bash scripts/train/train_stage2.sh
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train/train_stage2.sh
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
OUTPUT_DIR="${OUTPUT_DIR:-models/stage2}"
DATASET="${DATASET:-data/train_data/stage2_train.json}"
EXTRA_DATASETS="${EXTRA_DATASETS:-data/general_cot/general_cot_train_51k.json,data/train_data/stage1_train_34k.json}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

if [[ -n "${CKPT:-}" ]]; then
    MODEL_PATH="${CKPT}"
elif [[ -f models/stage1/config.json ]]; then
    MODEL_PATH="models/stage1"
else
    MODEL_PATH="$(ls -d models/stage1/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"
fi
if [[ -z "${MODEL_PATH:-}" ]]; then
    echo "Error: Stage 1 checkpoint not found under models/stage1/. Set CKPT=... explicitly." >&2
    exit 1
fi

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
    --llm_name_or_path "${MODEL_PATH}" \
    --dataset "${DATASET}" \
    --extra_datasets "${EXTRA_DATASETS}" \
    --output_dir "${OUTPUT_DIR}" \
    --deepspeed configs/zero2.json \
    --model_max_length 4096 \
    --num_train_epochs 1 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --bf16 True \
    --save_strategy "steps" \
    --save_steps 5000 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --train_input_embeddings False \
    --learning_rate 1e-4 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.03 \
    --gradient_checkpointing True \
    --report_to "tensorboard" \
    --save_only_model True

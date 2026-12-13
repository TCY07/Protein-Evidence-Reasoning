#!/usr/bin/env bash
# Downstream task-specific LoRA fine-tuning starting from the Stage 3 checkpoint.
#
# Usage:
#   TASK=go_mf bash scripts/train/train_finetune.sh
#   TASK=go_mf VARIANT=nothink bash scripts/train/train_finetune.sh
#   TASK=ec CKPT=Cloud07/Protein-Evidence-Reasoning-4B bash scripts/train/train_finetune.sh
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
TASK="${TASK:?Please set TASK, e.g., TASK=go_mf}"
VARIANT="${VARIANT:-nothink}"
CKPT="${CKPT:-models/stage3/checkpoint-8372}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

case "${VARIANT}" in
    cot)     DATA_SUFFIX="";         OUT_ROOT="models/finetune" ;;
    nothink) DATA_SUFFIX="_nothink"; OUT_ROOT="models/finetune_nothink" ;;
    *) echo "Error: unknown VARIANT='${VARIANT}' (expected 'cot' or 'nothink')." >&2; exit 1 ;;
esac

DATASET="${DATASET:-data/train_data/finetune_${TASK}${DATA_SUFFIX}.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUT_ROOT}/${TASK}}"

if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: NUM_GPUS must be a positive integer, got '${NUM_GPUS}'." >&2
    exit 1
fi
if [[ ! -f "${DATASET}" ]]; then
    echo "Error: training data not found at ${DATASET}. Run scripts/data/build_finetune_data.sh first." >&2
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

echo "[finetune] task=${TASK}, variant=${VARIANT}, init=${CKPT}, data=${DATASET}, out=${OUTPUT_DIR}"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
deepspeed "${DS_ARGS[@]}" \
    src/plm/train/train.py \
    --llm_name_or_path "${CKPT}" \
    --dataset "${DATASET}" \
    --output_dir "${OUTPUT_DIR}" \
    --deepspeed configs/zero2.json \
    --model_max_length 4096 \
    --num_train_epochs 3 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --bf16 True \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --lora_enable True \
    --train_input_embeddings False \
    --learning_rate 1e-4 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.03 \
    --gradient_checkpointing True \
    --report_to "tensorboard" \
    --save_only_model True

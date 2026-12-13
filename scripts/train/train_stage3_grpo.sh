#!/usr/bin/env bash
# Stage 3: Evidence-Grounded Reasoning Optimization (ERO via GRPO/DAPO).
#
# Prerequisites:
#   1) python scripts/setup/build_vllm_base.py
#   2) bash scripts/data/build_rl_data.sh
#   3) Stage 2 checkpoint under models/stage2/ (or set CKPT=...)
#
# Usage:
#   bash scripts/train/train_stage3_grpo.sh
#   CKPT=models/stage2/checkpoint-10672 bash scripts/train/train_stage3_grpo.sh
#   STAGE3_STEPS=20 EVAL_STEPS=10 SAVE_STEPS=10 bash scripts/train/train_stage3_grpo.sh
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
PER_DEVICE_COMPLETIONS="${PER_DEVICE_COMPLETIONS:-16}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
NUM_GENERATIONS_EVAL="${NUM_GENERATIONS_EVAL:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
STEPS_PER_GEN="${STEPS_PER_GEN:-${GRAD_ACCUM}}"
RL_TASKS="${RL_TASKS:-}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
OUTPUT_DIR="${OUTPUT_DIR:-models/stage3}"
VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.4}"
VLLM_TP="${VLLM_TP:-1}"
STAGE3_STEPS="${STAGE3_STEPS:-0}"
EVAL_STEPS="${EVAL_STEPS:-400}"
SAVE_STEPS="${SAVE_STEPS:-200}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: NUM_GPUS must be a positive integer, got '${NUM_GPUS}'." >&2
    exit 1
fi
ROLLOUT=$(( PER_DEVICE_COMPLETIONS * NUM_GPUS * STEPS_PER_GEN ))
if (( ROLLOUT % NUM_GENERATIONS != 0 )); then
    echo "Error: rollout completions (${ROLLOUT}) must be divisible by NUM_GENERATIONS (${NUM_GENERATIONS})." >&2
    exit 1
fi
if (( PER_DEVICE_COMPLETIONS % NUM_GENERATIONS != 0 )); then
    echo "Error: PER_DEVICE_COMPLETIONS (${PER_DEVICE_COMPLETIONS}) must be divisible by NUM_GENERATIONS (${NUM_GENERATIONS})." >&2
    exit 1
fi
if (( GRAD_ACCUM % STEPS_PER_GEN != 0 )); then
    echo "Error: GRAD_ACCUM (${GRAD_ACCUM}) must be divisible by STEPS_PER_GEN (${STEPS_PER_GEN})." >&2
    exit 1
fi

if [[ -n "${CKPT:-}" ]]; then
    MODEL_PATH="${CKPT}"
elif [[ -f models/stage2/config.json ]]; then
    MODEL_PATH="models/stage2"
else
    MODEL_PATH="$(ls -d models/stage2/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"
fi
if [[ -z "${MODEL_PATH:-}" ]]; then
    echo "Error: Stage 2 checkpoint not found under models/stage2/. Set CKPT=... explicitly." >&2
    exit 1
fi

EXTRA_ARGS=()
if (( STAGE3_STEPS > 0 )); then
    EXTRA_ARGS+=(--max_steps "${STAGE3_STEPS}")
fi

PER_STEP=$(( PER_DEVICE_COMPLETIONS * NUM_GPUS * GRAD_ACCUM ))
echo "[Stage 3] GPUs=${NUM_GPUS}, completions/step=${PER_STEP} ($(( PER_STEP / NUM_GENERATIONS )) prompts x ${NUM_GENERATIONS} gens)"
echo "[Stage 3] tasks=${RL_TASKS:-all}, lr=${LEARNING_RATE}, init=${MODEL_PATH}, out=${OUTPUT_DIR}"

export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
export COLUMNS="${COLUMNS:-240}"
export MASTER_ADDR MASTER_PORT

DS_ARGS=(--master_port "${MASTER_PORT}")
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    DS_ARGS+=(--num_gpus "${NUM_GPUS}")
fi

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
deepspeed "${DS_ARGS[@]}" \
    src/plm/train/train_grpo.py \
    --llm_name_or_path "${MODEL_PATH}" \
    --dataset data/rl_data/grpo_train.jsonl \
    --eval_dataset data/rl_data/grpo_dev.jsonl \
    --gt_index data/rl_data/gt_index.jsonl \
    --output_dir "${OUTPUT_DIR}" \
    --deepspeed configs/zero3.json \
    --model_max_length 4096 \
    --max_completion_length 1536 \
    --num_generations "${NUM_GENERATIONS}" \
    --num_generations_eval "${NUM_GENERATIONS_EVAL}" \
    --per_device_train_batch_size "${PER_DEVICE_COMPLETIONS}" \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --steps_per_generation "${STEPS_PER_GEN}" \
    --rl_tasks "${RL_TASKS}" \
    --num_train_epochs 1 \
    --learning_rate "${LEARNING_RATE}" \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.03 \
    --beta 0.0 \
    --loss_type dapo \
    --scale_rewards none \
    --mask_truncated_completions True \
    --temperature 1.0 \
    --top_p 1.0 \
    --top_k 50 \
    --use_vllm False \
    --vllm_model_path models/qwen3_decoder_plm \
    --vllm_gpu_memory_utilization "${VLLM_GPU_MEM}" \
    --vllm_tensor_parallel_size "${VLLM_TP}" \
    --bf16 True \
    --eval_strategy "steps" \
    --eval_steps "${EVAL_STEPS}" \
    --save_strategy "steps" \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit 10 \
    --logging_steps 5 \
    --log_completions True \
    --num_completions_to_print 4 \
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --train_input_embeddings False \
    --gradient_checkpointing True \
    --report_to "tensorboard" \
    --save_only_model True \
    "${EXTRA_ARGS[@]}"

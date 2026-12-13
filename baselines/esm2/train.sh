#!/usr/bin/env bash
# Train frozen ESM-2 + classification head baselines on single GPU.
#
# Usage:
#   bash baselines/esm2/train.sh
#   TASKS="ec sub" bash baselines/esm2/train.sh
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
mkdir -p logs

export PYTHONPATH="${PLM_ROOT}/src:${PLM_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

TASKS="${TASKS:-ec sub catalytic}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-1e-3}"

for TASK in ${TASKS}; do
    echo "[train] task=${TASK}"
    python -m baselines.esm2.train \
        --task "${TASK}" \
        --train_json data/aggregated/train_core.json \
        --output_dir models/esm2_baseline \
        --epochs "${EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --lr "${LR}" \
        --bf16
done

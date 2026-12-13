#!/usr/bin/env bash
# Train frozen ProtST + matching head baselines on single GPU.
#
# Usage:
#   bash baselines/protst/train.sh
#   TASKS="go_mf go_bp" bash baselines/protst/train.sh
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
mkdir -p logs

export PYTHONPATH="${PLM_ROOT}/src:${PLM_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

TASKS="${TASKS:-go_bp go_mf go_cc sub ec catalytic}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LR="${LR:-1e-3}"
POS_CAP="${POS_CAP:-10}"

for TASK in ${TASKS}; do
    echo "==================== Training ${TASK} ===================="
    python -m baselines.protst.train \
        --task "${TASK}" \
        --train_json data/aggregated/train_core.json \
        --epochs "${EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --lr "${LR}" \
        --pos_cap "${POS_CAP}"
    echo
done

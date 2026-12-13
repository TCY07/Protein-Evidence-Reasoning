#!/usr/bin/env bash
# Subsample general CoT and Stage 1 data to achieve the 50:30:20 Stage 2 mix ratio
# (domain CoT : general CoT : Stage 1 fragment descriptions).
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
mkdir -p logs

export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"

GENERAL_COT_NUM="${GENERAL_COT_NUM:-51000}"
STAGE1_NUM="${STAGE1_NUM:-34000}"

echo "=== Subsampling general CoT (${GENERAL_COT_NUM} samples) ==="
python -u -m plm.train_data.subsample \
    --input data/general_cot/general_cot_train.json \
    --output data/general_cot/general_cot_train_51k.json \
    --num "${GENERAL_COT_NUM}"

echo "=== Subsampling Stage 1 fragment descriptions (${STAGE1_NUM} samples) ==="
python -u -m plm.train_data.subsample \
    --input data/train_data/stage1_train.json \
    --output data/train_data/stage1_train_34k.json \
    --num "${STAGE1_NUM}"

echo "Done: data/general_cot/general_cot_train_51k.json, data/train_data/stage1_train_34k.json"

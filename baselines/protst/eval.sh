#!/usr/bin/env bash
# Evaluate ProtST matching heads on the shared evaluation sample files.
#
# Usage:
#   ROOT=tmp/eval_finetune_nothink bash baselines/protst/eval.sh
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
mkdir -p logs

export PYTHONPATH="${PLM_ROOT}/src:${PLM_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

ROOT="${ROOT:-tmp/eval_finetune_nothink}"
TASKS="${TASKS:-go_bp go_mf go_cc sub ec catalytic}"
DIVISIONS="${DIVISIONS:-d1 time d3 inter}"

for TASK in ${TASKS}; do
    for DIVISION in ${DIVISIONS}; do
        echo "==================== ${TASK} / ${DIVISION} ===================="
        python -m baselines.protst.eval \
            --task "${TASK}" \
            --division "${DIVISION}" \
            --out_dir "${ROOT}/${TASK}/full"
    done
    echo
done

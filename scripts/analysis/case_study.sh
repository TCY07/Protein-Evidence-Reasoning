#!/usr/bin/env bash
# Run batch inference for the qualitative case study.
#
# Usage:
#   bash scripts/analysis/case_study.sh
#   MODEL_PATH=Cloud07/Protein-Evidence-Reasoning-4B bash scripts/analysis/case_study.sh
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="${MODEL_PATH:-models/stage3/checkpoint-8372}"
INPUT_FILE="${INPUT_FILE:-results/case_study/case_study_input.json}"
OUTPUT_FILE="${OUTPUT_FILE:-tmp/case_study_output.json}"

mkdir -p "$(dirname "${OUTPUT_FILE}")"

python -m plm.infer.chat batch \
    --llm_name_or_path "${MODEL_PATH}" \
    --input "${INPUT_FILE}" \
    --output "${OUTPUT_FILE}" \
    --max_new_tokens 1536

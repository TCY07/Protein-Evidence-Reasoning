#!/usr/bin/env bash
# Build general Chain-of-Thought (CoT) corpus from local Hugging Face cache.
# Prerequisite: python -m plm.train_data.download_general_cot
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
mkdir -p logs
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"

python -u -m plm.train_data.build_general_cot

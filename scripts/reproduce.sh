#!/usr/bin/env bash
# End-to-end reproduction entry point.
#
# Usage:
#   bash scripts/reproduce.sh <command>
#
# Commands:
#   env          Download base models (Qwen3-4B & ESM-2) and assemble models/base + vLLM base
#   data         Download public databases, parse, deduplicate, construct splits, and aggregate
#   train-data   Build Stage 1 slices, teacher distillation, general CoT, RL prompts, and FT data
#   stage1       Stage 1 cross-modal projector alignment
#   stage2       Stage 2 fine-grained comprehension training (LoRA SFT)
#   stage3       Stage 3 evidence-grounded reasoning optimization (GRPO/DAPO)
#   finetune     Downstream per-task LoRA fine-tuning
#   eval         Multi-task generalization evaluation across the four test splits
#   tables       Regenerate paper tables from results/metrics/
#   all          Run env -> data -> train-data -> stage1 -> stage2 -> stage3 -> eval -> tables
#
# Environment variables:
#   PLM_ROOT     Repository root (default: parent of scripts/)
#   PYTHON       Python executable (default: python)
#   DRY_RUN=1    Print commands without executing them
#
# Examples:
#   DRY_RUN=1 bash scripts/reproduce.sh all
#   TASK=go_mf VARIANT=nothink bash scripts/reproduce.sh finetune
#   MODEL=OursQwen TASK=all DIVISION=all bash scripts/reproduce.sh eval
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${PLM_ROOT}"
PY="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"

run() {
    echo "+ $*"
    if [[ "${DRY_RUN}" != "1" ]]; then
        "$@"
    fi
}

DEFAULT_FINETUNE_TASKS="${FINETUNE_TASKS:-go_mf go_bp go_cc ec sub catalytic}"

usage() {
    sed -n '2,28p' "${BASH_SOURCE[0]}" | sed -n 's/^# \{0,1\}//p'
}

case "${1:-}" in
    env)
        run "${PY}" scripts/setup/download_base_models.py
        run "${PY}" scripts/setup/build_base.py
        run "${PY}" scripts/setup/build_vllm_base.py
        ;;
    data)
        run bash scripts/data/run_data_prep.sh
        ;;
    train-data)
        run bash scripts/data/build_train_data.sh
        run bash scripts/data/build_general_cot.sh
        run bash scripts/data/subsample_train_data.sh
        run bash scripts/data/build_rl_data.sh
        run bash scripts/data/build_finetune_data.sh
        ;;
    stage1)
        run bash scripts/train/train_stage1.sh
        ;;
    stage2)
        run bash scripts/train/train_stage2.sh
        ;;
    stage3)
        run bash scripts/train/train_stage3_grpo.sh
        ;;
    finetune)
        if [[ -n "${TASK:-}" ]]; then
            run bash scripts/train/train_finetune.sh
        else
            for task in ${DEFAULT_FINETUNE_TASKS}; do
                echo "[finetune] ${task}"
                TASK="${task}" run bash scripts/train/train_finetune.sh
            done
        fi
        ;;
    eval)
        run bash scripts/eval/eval_generalization.sh
        ;;
    tables)
        run "${PY}" scripts/analysis/render_tables.py
        ;;
    all)
        "${BASH_SOURCE[0]}" env
        "${BASH_SOURCE[0]}" data
        "${BASH_SOURCE[0]}" train-data
        "${BASH_SOURCE[0]}" stage1
        "${BASH_SOURCE[0]}" stage2
        "${BASH_SOURCE[0]}" stage3
        "${BASH_SOURCE[0]}" eval
        "${BASH_SOURCE[0]}" tables
        ;;
    -h|--help|help|"")
        usage
        ;;
    *)
        echo "Unknown command: $1" >&2
        usage >&2
        exit 1
        ;;
esac

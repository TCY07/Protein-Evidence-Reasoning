#!/usr/bin/env bash
# M2 训练数据 [2/3]：蒸馏 step1 获取回答（Qwen3.7-Flash，无 CoT，batch API）。
#
# 直接运行（CPU）：可调用 Qwen batch API（OpenAI 兼容批处理，半价、异步）。
#
# 默认只查询已提交 batch 的状态并收割结果（读 data/train_data/batch/step1_state.jsonl），
# 不扫描训练数据、不提交新任务；不合格的回答直接丢弃并打印数量。
#
# 用法（先在 configs/distill_api.yaml 填好 base_url 与 api_key）：
#   bash scripts/data/distill_step1.sh                        # 只查状态、收割结果（默认）
#   bash scripts/data/distill_step1.sh --submit               # 扫描并提交未提交的任务（全量）
#   bash scripts/data/distill_step1.sh --submit --limit 50    # 试点 50 个蛋白
#   TRAIN_DATA_LIMIT="" bash scripts/data/distill_step1.sh    # 同上，用环境变量触发提交（全量）
#   TRAIN_DATA_LIMIT=50 bash scripts/data/distill_step1.sh    # 同上（试点 50 个）
#
# 前置（仅 --submit 需要）：data/aggregated/train_core.json（scripts/data/run_data_prep.sh 产物）。
# 产物：data/train_data/qa_step1.jsonl（batch 中间文件在 data/train_data/batch/）
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
PY="${PYTHON:-python}"

# 显式设置了 TRAIN_DATA_LIMIT 视为要求提交新任务（空字符串 = 全量，数字 = 试点蛋白数）
ARGS=("$@")
if [ -n "${TRAIN_DATA_LIMIT+x}" ]; then
  ARGS+=(--submit)
  if [ -n "$TRAIN_DATA_LIMIT" ]; then
    ARGS+=(--limit "$TRAIN_DATA_LIMIT")
  fi
fi

echo "=== [2/3] 蒸馏 step1 获取回答（Qwen3.7-Flash，无 CoT，batch）==="
$PY -m plm.train_data.distill_step1 "${ARGS[@]}"

echo "step1 完成：data/train_data/qa_step1.jsonl"

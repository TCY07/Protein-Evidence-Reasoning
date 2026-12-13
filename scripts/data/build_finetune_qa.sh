#!/usr/bin/env bash
# finetune 数据 [1/2]：构造任务样本（任务与评测逐字一致，答案取自 t₀ 注释，纯 CPU，无 API）。
#
# 针对评测任务（go_mf/go_bp/go_cc、sub、catalytic、ec、function）构造微调样本：
# 问题模板与答案口径直接复用评测框架的样本构建器，标注取 train_core 的 t₀ 注释（target）。
# 答案由标注唯一确定，故不调用 teacher 生成答案；teacher 只在下一步伪造 CoT。
#
# 直接运行（CPU）：脚本用流式读取（common.iter_records），内存占用与单条记录同量级。
# 已写入的样本会跳过，重复运行不产生重复行。
#
# 数据量：每个任务最多 1 万条（FINETUNE_PER_TASK_CAP 可改，空字符串则不限）；达到上限的任务
# 不再产出，全部任务填满即停止扫描 train_core。低密度任务（ec / sub）决定扫描深度。
#
# 用法：
#   FINETUNE_LIMIT=50 bash scripts/data/build_finetune_qa.sh   # 试点 50 个蛋白
#   FINETUNE_LIMIT="" bash scripts/data/build_finetune_qa.sh   # 全量（不加 --limit），每任务封顶 1 万
#
# 前置：data/aggregated/train_core.json（scripts/data/run_data_prep.sh 产物）。
# 产物：data/train_data/finetune_qa.jsonl
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
PY="${PYTHON:-python}"

# 试点蛋白数（空字符串则全量：不加 --limit；用 - 而非 :-，避免空串回退默认值）
LIMIT="${FINETUNE_LIMIT-50}"
# 每任务样本数上限（空字符串则不限）
PER_CAP="${FINETUNE_PER_TASK_CAP-10000}"

LIMIT_ARGS=()
if [ -n "$LIMIT" ]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

PER_CAP_ARGS=()
if [ -n "$PER_CAP" ]; then
  PER_CAP_ARGS=(--per-task-cap "$PER_CAP")
fi

echo "=== [1/2] 构造 finetune 任务样本（评测同款任务，答案取自 t₀ 注释，无 API）==="
$PY -m plm.train_data.build_finetune_qa "${LIMIT_ARGS[@]}" "${PER_CAP_ARGS[@]}"

echo "完成：data/train_data/finetune_qa.jsonl"

#!/usr/bin/env bash
# M2 训练数据 [1/3]：Stage1 投影层预训练数据（entry 切片 → 描述文本，确定性构造，纯 CPU，无 API）。
#
# 直接运行（CPU）：脚本用流式读取（common.iter_records），内存占用与单条记录同量级。
#
# 用法：
#   TRAIN_DATA_LIMIT=50 bash scripts/data/build_stage1_data.sh   # 试点 50 个蛋白
#   TRAIN_DATA_LIMIT="" bash scripts/data/build_stage1_data.sh   # 全量（不加 --limit）
#
# 产物：data/train_data/stage1_train.json（+ 第一遍统计缓存 data/train_data/stage1_stats.json）
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
PY="${PYTHON:-python}"

# 试点蛋白数（设为空字符串则全量：不加 --limit；用 - 而非 :-，避免空串回退 50）
LIMIT="${TRAIN_DATA_LIMIT-50}"

LIMIT_ARGS=()
if [ -n "$LIMIT" ]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

echo "=== [1/3] Stage1 投影层预训练数据（entry 切片 → 描述文本，无 API）==="
$PY -m plm.train_data.build_stage1 "${LIMIT_ARGS[@]}"

echo "stage1 完成：data/train_data/stage1_train.json"

#!/usr/bin/env bash
# M3 Stage3 (GRPO) 数据构造：9 个任务的 prompt + reward 参照索引（纯 CPU）。
#
# 数据边界：只读 train_core 的 id / sequence / entries；target（蛋白级 GO / EC / 亚细胞定位 /
# 催化活性 / function / pathway）不进入 prompt，也不进入 reward 参照。脚本会做 prompt 泄漏扫描、
# 题面形态检查（单个 <sequence> 占位符、题面不含残基序列）并把结果写进 stats.json。
#
# 用法：
#   bash scripts/data/build_rl_data.sh                  # 默认采样 9000 个蛋白（混合训练一个 epoch 的量）
#   RL_LIMIT=1000 bash scripts/data/build_rl_data.sh    # 小规模试点
#   RL_LIMIT="" bash scripts/data/build_rl_data.sh      # 全量（约 8.8 万可用蛋白）
#
# 前置：需先有 data/aggregated/train_core.json（scripts/data/run_data_prep.sh 产物）。
# 产物：data/rl_data/grpo_train.jsonl、grpo_dev.jsonl、gt_index.jsonl、stats.json
#       （候选全集保留在 candidates_{train,dev}.jsonl，便于换配额重新下采样）
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
PY="${PYTHON:-python}"

# 全库哈希采样的蛋白数（设为空字符串则全量：不加 --limit；用 - 而非 :-，避免空串回退默认值）。
# 9000 个蛋白按当前产出率给出约 7400 条/任务 × 5 个混合任务，够 4 卡跑满 1000 步且不重复用数据。
LIMIT="${RL_LIMIT-9000}"

LIMIT_ARGS=()
if [ -n "$LIMIT" ]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

echo "=== 构造证据层 prompt + 参照索引（limit=${LIMIT:-全量}）==="
$PY -m plm.train_data.build_rl_prompts "${LIMIT_ARGS[@]}"

echo "完成：data/rl_data/grpo_train.jsonl、grpo_dev.jsonl、gt_index.jsonl、stats.json"

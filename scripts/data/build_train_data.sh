#!/usr/bin/env bash
# M2 训练数据生成编排入口：Stage1 投影层预训练数据 → 蒸馏 step1 → 蒸馏 step2 + 拼接。
#
# 各阶段已解耦为独立脚本（可单独执行某阶段）：
#   scripts/data/build_stage1_data.sh         Stage1 投影层预训练数据（确定性构造，无 API）
#   scripts/data/distill_step1.sh             蒸馏 step1 获取回答（batch API）
#   scripts/data/distill_step2_assemble.sh    蒸馏 step2 伪造 CoT + 拼接最终 SFT 数据
#
# 直接运行（CPU）：各脚本用流式读取，内存占用与单条记录同量级；可调用 Qwen batch API。
# 默认只收割已有 batch 的结果，不提交新的蒸馏任务；提交新任务需显式设置 TRAIN_DATA_LIMIT。
#
# 用法（先在 configs/distill_api.yaml 填好 base_url 与 api_key）：
#   TRAIN_DATA_LIMIT=50 bash scripts/data/build_train_data.sh   # 试点 50 个蛋白（提交新的蒸馏任务）
#   TRAIN_DATA_LIMIT="" bash scripts/data/build_train_data.sh   # 全量（提交新的蒸馏任务）
#   bash scripts/data/build_train_data.sh                       # 只收割已有 batch 结果 + 拼接
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"

# 显式设置了 TRAIN_DATA_LIMIT 视为要求提交新的蒸馏任务（空字符串 = 全量，数字 = 试点蛋白数）
SUBMIT_ARGS=()
if [ -n "${TRAIN_DATA_LIMIT+x}" ]; then
  SUBMIT_ARGS=(--submit)
fi

bash "${PLM_ROOT}/scripts/data/build_stage1_data.sh"
bash "${PLM_ROOT}/scripts/data/distill_step1.sh" "${SUBMIT_ARGS[@]}"
bash "${PLM_ROOT}/scripts/data/distill_step2_assemble.sh" "${SUBMIT_ARGS[@]}"

echo ""
echo "=== 完成 ==="
echo "产物：data/train_data/stage1_train.json / qa_step1.jsonl / cot_step2.jsonl / stage2_train.json"

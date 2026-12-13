#!/usr/bin/env bash
# finetune 数据生成编排入口：构造任务样本 → 蒸馏 CoT → 拼接最终微调数据。
#
# 各阶段已解耦为独立脚本（可单独执行某阶段）：
#   scripts/data/build_finetune_qa.sh     构造任务样本（评测同款任务，答案取自 t₀ 注释，无 API）
#   scripts/data/distill_finetune.sh      蒸馏 CoT（batch API）+ 拼接
#
# 直接运行（CPU）：各脚本用流式读取，内存占用与单条记录同量级；可调用 Qwen batch API。
# 默认只收割已有 batch 的结果，不提交新的蒸馏任务；提交新任务需显式设置 FINETUNE_LIMIT。
# 数据量由 FINETUNE_PER_TASK_CAP 控制（默认每任务 1 万条，见 build_finetune_qa.sh）。
#
# 用法（先在 configs/distill_api.yaml 填好 base_url 与 api_key）：
#   FINETUNE_LIMIT=50 bash scripts/data/build_finetune_data.sh   # 试点 50 个蛋白（提交新的蒸馏任务）
#   FINETUNE_LIMIT="" bash scripts/data/build_finetune_data.sh   # 全量（提交新的蒸馏任务）
#   bash scripts/data/build_finetune_data.sh                     # 只收割已有 batch 结果 + 拼接
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"

# 显式设置了 FINETUNE_LIMIT 视为要求提交新的蒸馏任务（空字符串 = 全量，数字 = 试点蛋白数）
SUBMIT_ARGS=()
if [ -n "${FINETUNE_LIMIT+x}" ]; then
  SUBMIT_ARGS=(--submit)
fi

bash "${PLM_ROOT}/scripts/data/build_finetune_qa.sh"
bash "${PLM_ROOT}/scripts/data/distill_finetune.sh" "${SUBMIT_ARGS[@]}"

echo ""
echo "=== 完成 ==="
echo "产物：data/train_data/finetune_qa.jsonl / finetune_cot.jsonl / finetune_train.json"

#!/usr/bin/env bash
# finetune 数据 [2/2]：蒸馏 CoT（batch API）+ 拼接最终微调数据。
#
# 蒸馏与拼接都只依赖上游 JSONL 且常需一起重跑，故合为一个脚本。
# 直接运行（CPU）：蒸馏需外网调用 Qwen batch API；拼接为纯本地处理。
#
# 默认只收割：查 ft_cot_state.jsonl 中已提交 batch 的状态，把已完成的结果写入 finetune_cot.jsonl
# （不合格的直接丢弃并打印数量），不读 finetune_qa.jsonl、不提交新任务。首次运行需加 --submit。
#
# 用法（先在 configs/distill_api.yaml 填好 base_url 与 api_key）：
#   bash scripts/data/distill_finetune.sh           # 只收割已有 batch 结果 + 拼接
#   bash scripts/data/distill_finetune.sh --submit  # 提交新任务（finetune_qa.jsonl 中全部未完成的）+ 拼接
#
# 前置：需先有 data/train_data/finetune_qa.jsonl（scripts/data/build_finetune_qa.sh 产物）。
# 产物：data/train_data/finetune_cot.jsonl（batch 中间文件在 data/train_data/batch/）、
#       data/train_data/finetune_train.json
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
PY="${PYTHON:-python}"

echo "=== [2/2] 蒸馏 finetune CoT（Qwen3.7-Flash，batch）==="
$PY -m plm.train_data.distill_finetune "$@"

echo "=== [2/2] 拼接最终微调数据 ==="
$PY -m plm.train_data.assemble \
  --cot-file data/train_data/finetune_cot.jsonl \
  --output data/train_data/finetune_train.json

echo "完成：data/train_data/finetune_cot.jsonl、data/train_data/finetune_train.json"

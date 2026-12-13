#!/usr/bin/env bash
# M2 训练数据 [3/3]：蒸馏 step2 伪造 CoT（batch API）+ 拼接最终 SFT 数据。
#
# step2 与 assemble 都只依赖上游 JSONL，且常需一起重跑，故合为一个脚本。
# 直接运行（CPU）：step2 需外网调用 Qwen batch API；assemble 为纯本地拼接。
#
# 默认只收割：查 step2_state.jsonl 中已提交 batch 的状态，把已完成的结果写入 cot_step2.jsonl
# （不合格的直接丢弃并打印数量），不读 qa_step1.jsonl、不提交新任务。首次运行需加 --submit。
#
# 用法（先在 configs/distill_api.yaml 填好 base_url 与 api_key）：
#   bash scripts/data/distill_step2_assemble.sh           # 只收割已有 batch 结果 + 拼接
#   bash scripts/data/distill_step2_assemble.sh --submit  # 提交新任务（qa_step1.jsonl 中全部未完成的）+ 拼接
#
# 前置：需先有 data/train_data/qa_step1.jsonl（scripts/data/distill_step1.sh 产物）。
# 注：step2 不接 --limit，处理 qa_step1.jsonl 中全部未完成任务（上游有多少就蒸馏多少）。
# 产物：data/train_data/cot_step2.jsonl（batch 中间文件在 data/train_data/batch/）、data/train_data/stage2_train.json
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"
PY="${PYTHON:-python}"

echo "=== [3/3] 蒸馏 step2 伪造 CoT（Qwen3.7-Flash，batch）==="
$PY -m plm.train_data.distill_step2 "$@"

echo "=== [3/3] 拼接最终 SFT 数据 ==="
$PY -m plm.train_data.assemble

echo "完成：data/train_data/cot_step2.jsonl、data/train_data/stage2_train.json"

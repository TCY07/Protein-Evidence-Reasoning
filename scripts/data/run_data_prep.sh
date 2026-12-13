#!/usr/bin/env bash
# PLM 数据预处理编排脚本（M1）：下载 → 解析 → 划分 → 聚合 → 报告
# CPU-only data preparation pipeline.
#
# 用法：
#   conda activate PLM
#   bash scripts/data/run_data_prep.sh
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"
export PYTHONPATH="${PLM_ROOT}/src:${PYTHONPATH:-}"   # src-layout：让 plm 包可 import
PY="${PYTHON:-python}"

echo "=== [0/10] 下载原始数据 ==="
$PY -m plm.data.download

echo "=== [1/10] 解析 UniProt 两份 release ==="
$PY -m plm.data.parse_uniprot

echo "=== [2/10] 解析 InterPro 蛋白→entry 映射（带坐标）==="
$PY -m plm.data.parse_protein2ipr

echo "=== [3/10] 解析 InterPro entry 元数据 ==="
$PY -m plm.data.parse_interpro

echo "=== [4/10] 解析 GO 本体 ==="
$PY -m plm.data.parse_obo

echo "=== [5/10] 解析 lineage（带 rank 谱系）==="
$PY -m plm.data.parse_lineage

echo "=== [6/10] 预过滤 + 去冗余 + entry top-K ==="
$PY -m plm.data.build_pool

echo "=== [7/10] D1 序列相似度划分 ==="
$PY -m plm.data.split_d1

echo "=== [8/10] D2 时间划分 ==="
$PY -m plm.data.split_d2

echo "=== [9/10] D3 跨物种划分 ==="
$PY -m plm.data.split_d3

echo "=== [10/10] 交集 + 聚合 + 报告 ==="
$PY -m plm.data.build_intersection
$PY -m plm.data.aggregate
$PY -m plm.data.report

echo ""
echo "=== 完成 ==="
echo "产物：data/splits/（划分）、data/aggregated/（统一 schema）、data/splits/report.json（报告）"

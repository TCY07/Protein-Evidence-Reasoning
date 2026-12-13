"""从 JSON 数组训练数据中随机抽样出更小的子集（流式蓄水池抽样，内存 O(K)）。

用于 Stage2 压缩训练规模：领域 CoT（stage2_train.json）全量保留，通用 CoT 与
Stage1 切片描述按目标配比抽样。抽样对所有样本等概率，源文件内部的类别配比保持不变。

随机性由 --seed 固定，同一输入 + 同一 --num + 同一 seed 结果完全可复现。

用法：
  python -m plm.train_data.subsample \
      --input data/general_cot/general_cot_train.json \
      --output data/general_cot/general_cot_train_51k.json --num 51000
"""
from __future__ import annotations

import argparse
import json
import os
import random

from plm.train_data import common


def reservoir_sample(path: str, k: int, seed: int) -> tuple[list, int]:
    """蓄水池抽样（Algorithm R）：一遍扫描等概率抽取 k 条，返回 (样本, 源文件总条数)。"""
    rng = random.Random(seed)
    reservoir: list = []
    total = 0
    for rec in common.iter_records(path):
        if total < k:
            reservoir.append(rec)
        else:
            j = rng.randrange(total + 1)
            if j < k:
                reservoir[j] = rec
        total += 1
        if total % 100000 == 0:
            print(f"  已扫描 {total} 条", flush=True)
    return reservoir, total


def write_json_array(samples: list, output: str) -> None:
    """按项目统一格式（JSON 数组 / indent=2）写出，先写 .tmp 再改名。"""
    parent = os.path.dirname(output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = output + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write("[\n")
        for i, sample in enumerate(samples):
            if i:
                f.write(",\n")
            dumped = json.dumps(sample, ensure_ascii=False, indent=2)
            f.write("  " + dumped.replace("\n", "\n  "))
        f.write("\n]\n")
    os.replace(tmp_path, output)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="源 JSON 数组文件")
    ap.add_argument("--output", required=True, help="输出文件")
    ap.add_argument("--num", type=int, required=True, help="目标样本数")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（固定以保证可复现）")
    args = ap.parse_args()

    print(f"抽样 {args.input} -> {args.output}（目标 {args.num} 条，seed={args.seed}）")
    samples, total = reservoir_sample(args.input, args.num, args.seed)
    if total <= args.num:
        print(f"[warn] 源文件仅 {total} 条，不足目标 {args.num} 条，已全量输出")
    print(f"源文件 {total} 条 -> 抽样 {len(samples)} 条（{100 * len(samples) / total:.2f}%）")
    write_json_array(samples, args.output)
    print(f"完成：{args.output}")


if __name__ == "__main__":
    main()

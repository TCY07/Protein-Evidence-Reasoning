"""拼接最终 SFT 训练数据：读 cot_step2.jsonl + train_core 序列 → stage2_train.json。

每行 QA 拼成 SupervisedDataset 可读样本：user = "<sequence> <question>"，
assistant = "<think>\n<think内容>\n</think>\n\n<answer>"，protein_sequences = [完整序列]。

流式处理：cot 与 train_core 都流式读，样本边拼边写，不把全量行/样本收进内存；输出先写
.tmp 再改名，无可拼接样本时不动已有输出。

``--tasks`` 只保留指定任务的 cot 行，用于按下游任务分别产出训练数据（如 GO 的三个 aspect）。
``--no-cot`` 丢弃推理链，assistant 段只写空 think 块加答案；此时输入只需含 question 与 answer，
可直接指向 finetune_qa.jsonl 的未蒸馏样本。

用法：python -m plm.train_data.assemble [--cot-file] [--output] [--tasks] [--no-cot]
"""
from __future__ import annotations

import argparse
import json
import os

from plm.data import config
from plm.train_data import common


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cot-file", default=config.TRAIN_DATA_STEP2_COT,
                    help="样本来源；--no-cot 时不读 think 字段，可直接指向 finetune_qa.jsonl")
    ap.add_argument("--output", default=config.STAGE2_TRAIN)
    ap.add_argument("--tasks", default=None,
                    help="只保留这些任务的 cot 行（逗号分隔，如 go_mf,go_bp,go_cc）；默认全部")
    ap.add_argument("--no-cot", action="store_true",
                    help="不写推理链：assistant 段用空 think 块 + 答案")
    args = ap.parse_args()

    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None

    def wanted(row: dict) -> bool:
        return tasks is None or row.get("task") in tasks

    # 先流式读一遍 cot 取所需蛋白 id（不把行收进内存）
    needed = {r["protein_id"] for r in common.iter_jsonl(args.cot_file) if wanted(r)}
    if not needed:
        print(f"assemble: {args.cot_file} 为空，跳过写 {args.output}")
        return

    # 只读所需的蛋白序列（遇到全部后提前停止，避免全量流式读 733MB）
    id2seq: dict[str, str] = {}
    for rec in common.iter_records(config.AGG_TRAIN_CORE):
        pid = rec.get("id", "")
        if pid in needed:
            id2seq[pid] = rec.get("sequence", "")
            if len(id2seq) == len(needed):
                break

    # 再流式读一遍 cot，边拼边写；输出先写 .tmp，全部成功后再改名
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    tmp_path = args.output + ".tmp"
    n = 0
    with open(tmp_path, "w", encoding="utf-8") as f:
        for r in common.iter_jsonl(args.cot_file):
            if not wanted(r):
                continue
            seq = id2seq.get(r["protein_id"])
            if not seq:
                continue
            think = "" if args.no_cot else r["think"]
            sample = {
                "protein_sequences": [seq],
                "message": [
                    {"role": "user", "content": "<sequence> " + r["question"]},
                    {"role": "assistant",
                     "content": f"<think>\n{think}\n</think>\n\n{r['answer']}"},
                ],
            }
            block = json.dumps(sample, ensure_ascii=False, indent=2).replace("\n", "\n  ")
            f.write("[\n  " if n == 0 else ",\n  ")
            f.write(block)
            n += 1
        if n:
            f.write("\n]")
    if not n:
        os.remove(tmp_path)
        print(f"assemble: 无可拼接样本（{args.cot_file} 中的蛋白序列未找到），跳过写 {args.output}")
        return
    os.replace(tmp_path, args.output)
    print(f"assemble: {n} samples -> {args.output}")


if __name__ == "__main__":
    main()

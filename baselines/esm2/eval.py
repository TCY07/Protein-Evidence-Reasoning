"""用训练好的 ESM-2 分类头推理评测样本。

    python -m baselines.esm2.eval --task ec --division d1

读 `runner build` 落盘的评测样本（与 LLM 侧同一份测试蛋白与真值），逐条 argmax 出
类别，写出与 LLM 侧同格式的结果 jsonl，交给 `plm.eval.generalization.metrics` 汇总。
"""

import argparse
import json
import os

import torch

from baselines.esm2.common import (
    MODEL_NAME,
    OUTPUT_DIR,
    classes_for_task,
    group_for_task,
    result_path,
    samples_path,
    supportable_tasks,
)
from baselines.esm2.model import Esm2Classifier
from plm.data import config
from plm.eval.generalization.runner import DIVISIONS
from plm.eval.generalization.schema import Result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ESM-2 分类头推理")
    parser.add_argument("--task", required=True, choices=supportable_tasks())
    parser.add_argument("--division", required=True, choices=list(DIVISIONS))
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--out_dir",
        default="tmp/eval_generalization",
        help="运行目录（与 runner build 的 --out_dir 同一目录，样本与结果都落在这里）",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="分类头权重；默认取训练输出目录下的 {task}/best.pt（见 common.OUTPUT_DIR）",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    return parser.parse_args()


def load_samples(out_dir: str, group: str, division: str, seed: int, task: str) -> list[dict]:
    path = samples_path(out_dir, group, division, seed)
    with open(path, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    return [s for s in samples if s["task"] == task]


def main() -> None:
    args = parse_args()
    group = group_for_task(args.task)
    samples = load_samples(args.out_dir, group, args.division, args.seed, args.task)
    if not samples:
        raise SystemExit(f"{args.out_dir} 下没有 {args.task} 任务的评测样本，请先执行 runner build")

    # 与 runner.run_shard 同款分片协议：按蛋白切分，同一蛋白不跨分片
    proteins = sorted({s["protein_id"] for s in samples})
    mine = set(proteins[args.shard_idx :: args.num_shards])
    selected = [s for s in samples if s["protein_id"] in mine]

    checkpoint = args.checkpoint or os.path.join(OUTPUT_DIR, args.task, "best.pt")
    state = torch.load(checkpoint, map_location="cpu")
    classes = list(state["classes"])
    expected = classes_for_task(args.task)
    if classes != expected:
        raise SystemExit(f"checkpoint 的类别表与评测框架不一致：{classes} != {expected}")

    device = torch.device(args.device)
    model = Esm2Classifier(config.ESM_PATH, n_classes=len(classes)).to(device)
    model.head.load_state_dict(state["head"])
    model.head.eval()
    autocast_dtype = torch.bfloat16 if args.bf16 else None

    print(f"[{MODEL_NAME}] 任务={args.task} 划分={args.division} checkpoint={checkpoint}")
    print(f"[{MODEL_NAME}] 分片 {args.shard_idx}/{args.num_shards}：{len(selected)} 条样本")

    out_path = result_path(args.out_dir, args.task, args.division, args.seed, args.shard_idx)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for start in range(0, len(selected), args.batch_size):
            batch = selected[start : start + args.batch_size]
            encoded = model.tokenizer(
                [s["sequence"] for s in batch],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            logits = model(
                encoded["input_ids"].to(device),
                encoded["attention_mask"].to(device),
                autocast_dtype,
            )
            for sample, index in zip(batch, logits.argmax(dim=-1).tolist()):
                answer = classes[index]
                # 分类器只有一个闭集 argmax：两种口径填同一答案，便于任一口径出数
                result = Result(
                    protein_id=sample["protein_id"],
                    division=args.division,
                    task=sample["task"],
                    kind=sample["kind"],
                    label=sample["label"],
                    predict=answer,
                    predict_ft=answer,
                    raw_output=answer,
                    seed=args.seed,
                    classes=sample["classes"],
                    term=sample.get("term", ""),
                    term_go_id=sample.get("term_go_id", ""),
                )
                f.write(result.to_json_line() + "\n")
                written += 1

    print(f"[{MODEL_NAME}] 结果已写入 {out_path}：{written} 条")


if __name__ == "__main__":
    main()

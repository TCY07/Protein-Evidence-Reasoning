"""训练 ESM-2 冻结编码器上的任务分类头。

    python -m baselines.esm2.train --task ec

标签由评测框架的任务构建器从 train_core 逐条推导，与 LLM 侧评测语义一致；验证集按
蛋白 id 哈希确定性划分，只保存 val 准确率最好的头。
"""

import argparse
import hashlib
import os
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baselines.esm2.common import (
    OUTPUT_DIR,
    VAL_PERMILLE,
    classes_for_task,
    iter_records,
    supportable_tasks,
    task_samples,
)
from baselines.esm2.model import Esm2Classifier
from plm.data import config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 ESM-2 冻结编码器 + 分类头")
    parser.add_argument("--task", required=True, choices=supportable_tasks())
    parser.add_argument("--train_json", default=config.AGG_TRAIN_CORE)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--mlp_hidden", type=int, default=None, help="头用一层 MLP 的隐层宽度（默认纯线性）")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--max_examples", type=int, default=None, help="只取前 N 条蛋白，用于试跑")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true", help="编码器前向用 bf16 加速（头与 loss 保持 fp32）")
    return parser.parse_args()


def collect_examples(args: argparse.Namespace) -> tuple[list[tuple[str, str, int]], list[str]]:
    """流式扫训练聚合产物，按任务推导 (protein_id, sequence, label_idx) 三元组。"""
    classes = classes_for_task(args.task)
    index = {name: i for i, name in enumerate(classes)}
    seen: dict[str, tuple[str, int]] = {}
    for record in iter_records(args.train_json):
        if args.max_examples and len(seen) >= args.max_examples:
            break
        for sample in task_samples(record, args.task):
            if sample.protein_id not in seen:
                seen[sample.protein_id] = (sample.sequence, index[sample.label])
    return [(pid, seq, label) for pid, (seq, label) in seen.items()], classes


def is_val(protein_id: str) -> bool:
    """按蛋白 id 哈希确定性划分验证集（同一蛋白每次都落在同一侧）。"""
    digest = hashlib.md5(protein_id.encode()).hexdigest()
    return int(digest[:8], 16) % 1000 < VAL_PERMILLE


class SequenceDataset(Dataset):
    def __init__(self, examples: list[tuple[str, str, int]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[str, int]:
        _, sequence, label = self.examples[index]
        return sequence, label


def make_collate(tokenizer, max_length: int):
    def collate(batch):
        sequences = [sequence for sequence, _ in batch]
        labels = torch.tensor([label for _, label in batch], dtype=torch.long)
        encoded = tokenizer(
            list(sequences),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return encoded["input_ids"], encoded["attention_mask"], labels

    return collate


def run_epoch(model, loader, optimizer, criterion, device, autocast_dtype=None, train=True):
    """跑一轮，返回 (平均 loss, 准确率)。"""
    model.head.train(train)
    total = correct = 0
    loss_sum = 0.0
    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            logits = model(input_ids, attention_mask, autocast_dtype)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        loss_sum += loss.item() * len(labels)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += len(labels)
    return loss_sum / max(total, 1), correct / max(total, 1)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    examples, classes = collect_examples(args)
    train_examples = [e for e in examples if not is_val(e[0])]
    val_examples = [e for e in examples if is_val(e[0])]
    print(f"[data] 任务={args.task} 类别={classes}")
    print(f"[data] 训练 {len(train_examples)} 条，验证 {len(val_examples)} 条")
    if not train_examples or not val_examples:
        raise SystemExit("训练或验证集为空，检查 --task 与 --train_json")

    device = torch.device(args.device)
    model = Esm2Classifier(
        config.ESM_PATH, n_classes=len(classes), mlp_hidden=args.mlp_hidden, dropout=args.dropout
    ).to(device)
    head_params = sum(p.numel() for p in model.head.parameters())
    print(f"[model] ESM-2 冻结（hidden={model.hidden_size}），可训练参数 {head_params}")

    collate = make_collate(model.tokenizer, args.max_length)
    loaders = {
        "train": DataLoader(
            SequenceDataset(train_examples),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate,
            num_workers=args.num_workers,
        ),
        "val": DataLoader(
            SequenceDataset(val_examples),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=args.num_workers,
        ),
    }
    optimizer = torch.optim.AdamW(
        model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    autocast_dtype = torch.bfloat16 if args.bf16 else None

    out_dir = os.path.join(args.output_dir, args.task)
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best.pt")

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, loaders["train"], optimizer, criterion, device, autocast_dtype, train=True
        )
        val_loss, val_acc = run_epoch(
            model, loaders["val"], None, criterion, device, autocast_dtype, train=False
        )
        print(
            f"[epoch {epoch}/{args.epochs}] train loss={train_loss:.4f} acc={train_acc:.4f} "
            f"| val loss={val_loss:.4f} acc={val_acc:.4f}"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            model.save_head(best_path, classes, args.task, best_val_acc=best_acc, epoch=epoch)
            print(f"  -> 保存 best（val acc={best_acc:.4f}）到 {best_path}")

    print(f"[done] 最佳 val acc={best_acc:.4f}，checkpoint={best_path}")


if __name__ == "__main__":
    main()

"""训练 ProtST 匹配头：编码器冻结，只训练 [蛋白, 文本] 对的二分类头。

embedding 由冻结编码器一次性算出并缓存，三个 aspect 与各有限类任务共用同一份蛋白缓存。

    python -m baselines.protst.train --task go_bp
"""

import argparse
import os
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from plm.data import config

from baselines.protst import common, data
from baselines.protst.encoder import ProtSTEncoder
from baselines.protst.model import PairClassifier, PairDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(common.supportable_tasks()))
    parser.add_argument("--train_json", default=config.AGG_TRAIN_CORE)
    parser.add_argument("--embed_cache", default=common.EMBED_CACHE)
    parser.add_argument("--output_dir", default=common.OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos_cap", type=int, default=data.DEFAULT_POS_CAP)
    parser.add_argument("--max_examples", type=int, default=None, help="只取前 N 个蛋白试跑")
    parser.add_argument("--protein_bs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def build_encoder(device: str) -> ProtSTEncoder:
    return ProtSTEncoder(
        ckpt_path=common.PROTST_CKPT,
        esm_ckpt_path=common.ESM2_650M_CKPT,
        text_model_dir=common.text_model_dir(),
        device=device,
    )


def ensure_embeddings(args, cache, sequences, texts) -> None:
    """补齐缓存里缺的 embedding；全都命中时不加载编码器。"""
    missing_proteins = [pid for pid in sequences if pid not in cache["protein"]]
    missing_texts = [text for text in texts if text not in cache["text"]]
    if not missing_proteins and not missing_texts:
        print("[embed] 缓存已覆盖全部条目，跳过编码器")
        return
    encoder = build_encoder(args.device)
    data.ensure_proteins(encoder, cache, sequences, args.embed_cache, batch_size=args.protein_bs)
    data.ensure_texts(encoder, cache, texts, args.embed_cache)


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for prot, text, target in loader:
        prot, text, target = prot.to(device), text.to(device), target.to(device).float()
        logits = model(prot, text)
        correct += ((logits >= 0).float() == target).sum().item()
        total += target.numel()
    return correct / max(total, 1)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    items, sequences = data.collect_pairs(
        args.train_json, args.task, max_examples=args.max_examples, pos_cap=args.pos_cap
    )
    if not items:
        raise SystemExit(f"任务 {args.task} 没有采到任何训练配对，检查 --train_json")

    train_items = [x for x in items if not common.is_val(x[0])]
    val_items = [x for x in items if common.is_val(x[0])]
    positives = sum(target for _, _, target in items)
    print(f"[data] 任务={args.task} 配对={len(items)}（正例 {positives} / 负例 {len(items) - positives}）"
          f" 训练={len(train_items)} 验证={len(val_items)} 蛋白={len(sequences)}")
    if not train_items or not val_items:
        raise SystemExit("训练或验证集为空，检查 --max_examples 与划分比例")

    cache = data.load_cache(args.embed_cache)
    texts = {text for _, text, _ in items}
    ensure_embeddings(args, cache, sequences, texts)
    protein_index, text_index, protein_emb, text_emb = data.build_tables(cache, items)

    device = torch.device(args.device)
    train_loader = DataLoader(
        PairDataset(train_items, protein_index, text_index, protein_emb, text_emb),
        batch_size=args.batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        PairDataset(val_items, protein_index, text_index, protein_emb, text_emb),
        batch_size=args.batch_size,
    )

    model = PairClassifier(dim=protein_emb.shape[1], hidden=args.hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_acc = 0.0
    out_path = os.path.join(args.output_dir, f"{args.task}_classifier.pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for prot, text, target in train_loader:
            prot, text, target = prot.to(device), text.to(device), target.to(device).float()
            optimizer.zero_grad()
            loss = criterion(model(prot, text), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * target.numel()

        val_acc = evaluate(model, val_loader, device)
        print(f"[epoch {epoch}/{args.epochs}] train loss={total_loss / len(train_items):.4f} "
              f"val acc={val_acc:.4f}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": common.classes_for_task(args.task),
                    "dim": protein_emb.shape[1],
                    "hidden": args.hidden,
                    "dropout": args.dropout,
                    "task": args.task,
                    "best_val_acc": best_acc,
                    "epoch": epoch,
                },
                out_path,
            )

    print(f"[done] 任务={args.task} 最佳 val acc={best_acc:.4f}，checkpoint={out_path}")


if __name__ == "__main__":
    main()

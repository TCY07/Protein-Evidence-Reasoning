"""ProtST 匹配头的推理：读框架落盘的评测样本，写与 LLM 侧同格式的结果。

    python -m baselines.protst.eval --task go_bp --division d1 \
        --out_dir tmp/eval_finetune_nothink/go_bp/full
"""

import argparse
import json
import os

import torch

from plm.eval.generalization.schema import Result

from baselines.protst import common, data
from baselines.protst.model import PairClassifier
from baselines.protst.train import build_encoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(common.supportable_tasks()))
    parser.add_argument("--division", required=True, choices=["d1", "time", "d3", "inter"])
    parser.add_argument("--out_dir", required=True, help="评测样本所在目录（与 runner build 同一目录）")
    parser.add_argument("--embed_cache", default=common.EMBED_CACHE)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--protein_bs", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_samples(out_dir: str, group: str, division: str, seed: int, task: str) -> list[dict]:
    path = common.samples_path(out_dir, group, division, seed)
    with open(path, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    return [s for s in samples if s["task"] == task]


@torch.no_grad()
def score(model, cache, samples, task, device, batch_size) -> list[list[float]]:
    """返回每条样本在其候选文本上的匹配概率，内层顺序与候选文本一致。"""
    protein_vectors, text_vectors, widths = [], [], []
    for sample in samples:
        protein = cache["protein"][sample["protein_id"]]
        texts = common.pair_texts(task, sample)
        widths.append(len(texts))
        for text in texts:
            protein_vectors.append(protein)
            text_vectors.append(cache["text"][text])

    probs: list[float] = []
    for start in range(0, len(protein_vectors), batch_size):
        prot = torch.stack(protein_vectors[start:start + batch_size]).to(device)
        text = torch.stack(text_vectors[start:start + batch_size]).to(device)
        probs.extend(torch.sigmoid(model(prot, text)).tolist())

    grouped, offset = [], 0
    for width in widths:
        grouped.append(probs[offset:offset + width])
        offset += width
    return grouped


def main() -> None:
    args = parse_args()
    group = common.group_for_task(args.task)
    samples = load_samples(args.out_dir, group, args.division, args.seed, args.task)
    if not samples:
        raise SystemExit(f"{args.out_dir} 下没有 {args.task} 任务的评测样本，请先执行 runner build")

    # 与 runner.run_shard 同款分片协议：按蛋白切分，同一蛋白不跨分片
    proteins = sorted({s["protein_id"] for s in samples})
    mine = set(proteins[args.shard_idx::args.num_shards])
    samples = [s for s in samples if s["protein_id"] in mine]

    checkpoint = args.checkpoint or common.classifier_path(args.task)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    classes = list(state["classes"])
    expected = common.classes_for_task(args.task)
    if classes != expected:
        raise SystemExit(f"checkpoint 的类别表与评测框架不一致：{classes} != {expected}")

    cache = data.load_cache(args.embed_cache)
    sequences = {s["protein_id"]: s["sequence"] for s in samples}
    texts = {text for s in samples for text in common.pair_texts(args.task, s)}
    missing = [pid for pid in sequences if pid not in cache["protein"]]
    missing += [text for text in texts if text not in cache["text"]]
    if missing:
        encoder = build_encoder(args.device)
        data.ensure_proteins(encoder, cache, sequences, args.embed_cache, batch_size=args.protein_bs)
        data.ensure_texts(encoder, cache, texts, args.embed_cache)
        del encoder
        torch.cuda.empty_cache()

    device = torch.device(args.device)
    model = PairClassifier(dim=state["dim"], hidden=state["hidden"], dropout=state["dropout"])
    model.load_state_dict(state["model"])
    model.to(device).eval()

    probabilities = score(model, cache, samples, args.task, device, args.batch_size)

    out_path = common.result_path(args.out_dir, group, args.division, args.seed, args.shard_idx)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for sample, scores in zip(samples, probabilities):
            answer = common.decide(args.task, sample["classes"], scores)
            result = Result(
                protein_id=sample["protein_id"],
                division=args.division,
                task=sample["task"],
                kind=sample["kind"],
                label=sample["label"],
                # 匹配头只有一个闭集判定：两种口径填同一答案，便于任一口径出数
                predict=answer,
                predict_ft=answer,
                raw_output=answer,
                seed=args.seed,
                classes=sample["classes"],
                term=sample.get("term", ""),
                term_go_id=sample.get("term_go_id", ""),
                prompt_id=sample.get("prompt_id", ""),
            )
            f.write(result.to_json_line() + "\n")

    print(f"[{common.MODEL_NAME}] 结果已写入 {out_path}：{len(samples)} 条")


if __name__ == "__main__":
    main()

"""构造 finetune 阶段的任务样本：把 train_core 的 t₀ 注释转成「与评测任务同款」的问答对。

针对评测的 8 个细粒度任务构造样本，问题模板与答案口径直接复用评测框架的样本构建器
（``plm.eval.generalization.tasks``），使训练样本的输入输出与评测逐字一致：go_mf/go_bp/go_cc、
sub、catalytic、function、ec。

标注一律取 ``target``（t₀ 快照）：train_core 与 D2 test 有 6.9 万蛋白重叠（PK/LK 场景），
用 current release 注释会把时间维度的评测答案写进训练数据。GO 的命题取 t₀ 的全部 GO 术语
（评测侧此处取的是 t₁ 新增术语），负例仍按评测口径取同 aspect 的 sibling。

与 Stage2 蒸馏的区别：答案由 t₀ 注释唯一确定（Yes/No、类名、清洗后的 FUNCTION 原文），
故不调用 teacher 生成答案，只把答案与「蛋白注释 + entry 证据」一并落盘，供
``distill_finetune`` 用 batch API 伪造 CoT。

流式读 train_core，边构造边追加写 FINETUNE_QA；已写入的 (protein_id, task, question)
跳过，断点续跑不重复。``--per-task-cap`` 给每个任务设样本数上限（含文件中已有行），任务填满后
不再为它产出，全部任务填满即停止扫描。

用法：python -m plm.train_data.build_finetune_qa [--limit N] [--per-task-cap N] [--qa-file PATH]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from plm.data import config
from plm.eval.generalization.tasks import BUILD_TASKS
from plm.eval.generalization.tasks.catalytic import build_catalytic_samples
from plm.eval.generalization.tasks.ec import build_ec_samples
from plm.eval.generalization.tasks.function import build_function_samples
from plm.eval.generalization.tasks.go import ASPECTS, build_go_samples
from plm.eval.generalization.tasks.localization import clean_cc_text
from plm.eval.generalization.tasks.subcellular import build_subcellular_samples
from plm.train_data import common

# 构建域 → 样本构建器（除 go 需额外传 aspects 与 RNG 外，签名统一为 (record)）
BUILDERS = {
    "sub": build_subcellular_samples,
    "catalytic": build_catalytic_samples,
    "function": build_function_samples,
    "ec": build_ec_samples,
}

# 全部细粒度任务名（每任务上限按此列表判断是否已全部填满）
ALL_TASKS = tuple(t for group in BUILD_TASKS.values() for t in group)

# GO aspect 单字母 → 证据文本里的分组标题
ASPECT_LABELS = {
    "F": "Molecular function",
    "P": "Biological process",
    "C": "Cellular component",
}

# 蛋白级注释字段 → 证据文本里的标签
TEXT_FIELDS = (
    ("function", "Function"),
    ("catalytic_activity", "Catalytic activity"),
    ("subcellular", "Subcellular location"),
    ("pathway", "Pathway"),
)


def qa_key(pid: str, task: str, question: str) -> str:
    return f"{pid}||{task}||{question}"


def as_eval_record(record: dict) -> dict:
    """把 train_core 记录裁成评测构建器可读的形态。

    ``labels`` 取 t₀ 注释（target）；``new.GO`` 是评测侧「t₁ 新增术语」的位置，训练侧没有
    「新增」一说，直接填 t₀ 的全部 GO 术语，使正例取自 t₀ 已知注释。
    """
    target = record.get("target") or {}
    return {
        "id": record.get("id", ""),
        "sequence": record.get("sequence", ""),
        "labels": target,
        "new": {"GO": sorted((target.get("GO") or {}).keys())},
    }


def task_samples(record: dict) -> list:
    """该蛋白在全部评测任务上的样本。

    RNG 由蛋白 id 确定性派生，同一蛋白重复运行得到同一组样本。
    """
    rec = as_eval_record(record)
    rng = common.rng_for(rec["id"])
    samples = []
    for group in BUILD_TASKS:
        if group == "go":
            samples += build_go_samples(rec, ASPECTS, rng)
        else:
            samples += BUILDERS[group](rec)
    return samples


def _format_go(go: dict) -> list[str]:
    """t₀ 的 GO 注释 → 按 aspect 分组的证据行（术语按编号排序，输出稳定）。"""
    by_aspect: dict[str, list[str]] = {}
    for go_id, info in sorted(go.items()):
        term = info.get("term", "")
        if term:
            by_aspect.setdefault(info.get("aspect", ""), []).append(f"{term} ({go_id})")
    return [f"  {ASPECT_LABELS[aspect]}: " + "; ".join(by_aspect[aspect])
            for aspect in ("F", "P", "C") if by_aspect.get(aspect)]


def format_annotation_evidence(record: dict) -> str:
    """喂 teacher 的证据文本：蛋白级注释（t₀）+ 物种标记 + 细粒度 entry 证据。

    蛋白级注释来自 ``target``，物种标记取记录顶层的 organism / lineage；entry 证据沿用
    Stage2 的格式化（``common.format_entry_evidence``）。只有非空的字段才出现。
    """
    lines: list[str] = []
    if record.get("organism"):
        lines.append(f"Organism: {record['organism']}")
    if record.get("lineage"):
        lines.append(f"Lineage: {record['lineage']}")

    target = record.get("target") or {}
    annotations = _format_go(target.get("GO") or {})
    ec = [clean_ec for raw in (target.get("EC") or []) if (clean_ec := clean_cc_text(raw))]
    if ec:
        annotations.append("  EC number: " + "; ".join(ec))
    for key, label in TEXT_FIELDS:
        text = clean_cc_text(target.get(key) or "")
        if text:
            annotations.append(f"  {label}: {text}")
    if annotations:
        lines += ["", "Protein-level annotations:", *annotations]

    entries = common.format_entry_evidence(record.get("entries", []))
    if entries:
        lines += ["", "Fine-grained entries:", entries]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="构造 finetune 训练样本（任务与评测逐字一致，答案取自 t₀ 注释，无 API）")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 个蛋白（试点）")
    ap.add_argument("--per-task-cap", type=int, default=None,
                    help="每个任务最多保留的样本数（含文件中已有行），达到上限的任务不再产出")
    ap.add_argument("--qa-file", default=config.FINETUNE_QA)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.qa_file), exist_ok=True)
    # 已写入的样本 key：断点续跑时跳过，重复运行不会写重复行
    done = {qa_key(r["protein_id"], r["task"], r["question"])
            for r in common.iter_jsonl(args.qa_file)}
    # 文件中已有行的任务分布：计入每任务上限，续跑时不会超出
    existing: Counter = Counter(r["task"] for r in common.iter_jsonl(args.qa_file))
    cap = args.per_task_cap

    counts: Counter = Counter()
    n_written = 0
    with open(args.qa_file, "a", encoding="utf-8") as f:
        for record in common.iter_records(config.AGG_TRAIN_CORE, limit=args.limit):
            pid = record.get("id", "")
            fresh = [s for s in task_samples(record)
                     if qa_key(pid, s.task, s.question) not in done]
            if cap is not None:
                fresh = [s for s in fresh if existing[s.task] + counts[s.task] < cap]
            if not fresh:
                continue
            # 证据按蛋白算一次，供该蛋白的全部任务复用
            evidence = format_annotation_evidence(record)
            for sample in fresh:
                # 同一蛋白同一任务可产出多条样本，逐条判上限才能保证不超
                if cap is not None and existing[sample.task] + counts[sample.task] >= cap:
                    continue
                f.write(json.dumps({
                    "protein_id": pid,
                    "task": sample.task,
                    "question": sample.question,
                    "answer": sample.label,
                    "evidence": evidence,
                }, ensure_ascii=False) + "\n")
                done.add(qa_key(pid, sample.task, sample.question))
                counts[sample.task] += 1
                n_written += 1
            # 全部任务都已达到上限，后续蛋白不必再扫
            if cap is not None and all(existing[t] + counts[t] >= cap for t in ALL_TASKS):
                break

    print(f"新增 {n_written} 条样本 -> {args.qa_file}")
    print(f"本次新增分布：{dict(sorted(counts.items()))}")
    if cap is not None:
        print(f"文件累计分布（上限 {cap}）："
              f"{ {t: existing[t] + counts[t] for t in sorted(ALL_TASKS)} }")
    print(f"文件累计 {len(done)} 条")


if __name__ == "__main__":
    main()

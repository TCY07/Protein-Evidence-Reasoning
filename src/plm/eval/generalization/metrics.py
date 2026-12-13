"""指标层：从结果 jsonl 计算各任务的指标，按「泛化维度 × 任务」汇总成宽表。

按任务的 `kind` 分派：二分类与多分类的 F1 直接实现（口径与 sklearn 的 f1_score
一致），生成任务用 `evaluate` 的 corpus BLEU。有限类任务的 micro / macro 两个口径
在宽表与详表里并列输出。解析失败的样本单独计数。

同一命题有 5 条 prompt 变体，故主表按「（划分 × 任务）内跨变体求均值与标准差」输出
（`prompt_summary`）；`--detail` 再逐个变体给出宽表。
"""

import argparse
import json
import os
import statistics
from collections import defaultdict

# 宽表列序：按隔离维度递进，最后是三重的联合约束
DIVISION_ORDER = ("d1", "time", "d3", "inter")

# prompt 变体列序：v0 是锚点（官方模板或现有模板）
PROMPT_ORDER = ("v0", "v1", "v2", "v3", "v4")

# 旧结果文件没有 kind / classes 字段，按二分类的原始口径回退
_LEGACY_CLASSES = ("Yes", "No")


def _division_key(division: str) -> tuple[int, str]:
    if division in DIVISION_ORDER:
        return (DIVISION_ORDER.index(division), "")
    return (len(DIVISION_ORDER), division)


def _f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else 2 * tp / denominator


def _record_classes(record: dict) -> list[str]:
    classes = record.get("classes") or []
    if classes:
        return list(classes)
    return list(_LEGACY_CLASSES) if record.get("kind", "binary") == "binary" else []


def _record_kind(record: dict) -> str:
    return record.get("kind") or "binary"


def _canon(value, classes: list[str]) -> str | None:
    """把取值规范成类别名。

    改动前归档的结果是 int：1 为类别表首项、0 为次项（类别表由 `_LEGACY_CLASSES` 提供）。
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        if value == 1 and classes:
            return classes[0]
        if value == 0 and len(classes) > 1:
            return classes[1]
        return None
    text = str(value).strip()
    return text or None


def compute_binary(records: list[dict], field: str) -> dict:
    """Binary classification metrics: positive class is the first entry of the task's class list (Yes)."""
    tp = fp = fn = tn = unparsed = 0
    for record in records:
        classes = _record_classes(record)
        if not classes:
            unparsed += 1
            continue
        predict = _canon(record.get(field), classes)
        if predict is None:
            unparsed += 1
            continue
        positive = classes[0]
        actual = _canon(record.get("label"), classes) == positive
        predicted = predict == positive
        tp += actual and predicted
        fn += actual and not predicted
        fp += not actual and predicted
        tn += not actual and not predicted

    total = tp + fp + fn + tn
    return {
        "n": total,
        "unparsed": unparsed,
        "score": (tp + tn) / total if total else None,
        "metric": "f1_micro",
        "extra": {"f1_macro": (_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2 if total else None},
    }


def compute_multiclass(records: list[dict], field: str) -> dict:
    """Multiclass metrics: micro-F1 (accuracy) and macro-F1 averaged over all candidate classes."""
    pairs: list[tuple[str, str]] = []
    all_classes: set[str] = set()
    unparsed = 0
    for record in records:
        classes = _record_classes(record)
        all_classes.update(classes)
        predict = _canon(record.get(field), classes)
        actual = _canon(record.get("label"), classes)
        if predict is None or actual is None:
            unparsed += 1
            continue
        pairs.append((actual, predict))

    if not pairs:
        return {"n": 0, "unparsed": unparsed, "score": None, "metric": "f1_macro", "extra": {}}

    labels = sorted(all_classes) if all_classes else sorted(
        {actual for actual, _ in pairs} | {predicted for _, predicted in pairs}
    )
    per_class = {}
    for label in labels:
        tp = sum(actual == label and predicted == label for actual, predicted in pairs)
        fp = sum(actual != label and predicted == label for actual, predicted in pairs)
        fn = sum(actual == label and predicted != label for actual, predicted in pairs)
        support = sum(actual == label for actual, _ in pairs)
        per_class[label] = {"support": support, "f1": _f1(tp, fp, fn)}
    return {
        "n": len(pairs),
        "unparsed": unparsed,
        "score": sum(v["f1"] for v in per_class.values()) / len(per_class),
        "metric": "f1_macro",
        "extra": {
            "f1_micro": sum(a == p for a, p in pairs) / len(pairs),
            "per_class": per_class,
        },
    }


def compute_generation(records: list[dict], field: str) -> dict:
    """生成任务指标：`evaluate` 的 corpus BLEU（13a 分词，开启平滑）。只在自由生成口径下有值。"""
    if field != "predict":
        return {"n": len(records), "unparsed": 0, "score": None, "metric": "bleu", "extra": {}}

    # evaluate 找缓存前会先发 HTTP HEAD，无外网时长时间挂起；它的离线开关是
    # Respect user-configured offline settings if set; otherwise allow normal HF evaluate loading.
    import evaluate

    predictions: list[str] = []
    references: list[list[str]] = []
    unparsed = 0
    for record in records:
        prediction = _canon(record.get(field), [])
        if prediction is None:
            unparsed += 1
            prediction = ""  # 留在 corpus 内占位，否则参考与预测错位
        predictions.append(prediction)
        references.append([record.get("label") or ""])

    # 每个分组都要新建：evaluate 的 compute() 会把数据累加到对象自身的缓冲里
    metric = evaluate.load("bleu")
    # smooth 默认关闭，任一阶 n-gram 的 corpus 级匹配为 0 会让整段 BLEU 归零
    result = metric.compute(predictions=predictions, references=references, smooth=True)
    return {
        "n": len(records),
        "unparsed": unparsed,
        "score": result["bleu"],
        "metric": "bleu",
        "extra": {
            "brevity_penalty": result["brevity_penalty"],
            "length_ratio": result["length_ratio"],
            "translation_length": result["translation_length"],
            "reference_length": result["reference_length"],
        },
    }


def compute_metrics(records: list[dict], field: str = "predict") -> dict:
    """按任务的 kind 分派指标算法。field 选择评分口径列。"""
    kind = _record_kind(records[0])
    if kind == "multiclass":
        return compute_multiclass(records, field)
    if kind == "generation":
        return compute_generation(records, field)
    return compute_binary(records, field)


def summarize(records: list[dict], field: str = "predict") -> dict[str, dict[str, dict]]:
    """按「划分 × 任务」二级分组计算指标，返回 {division: {task: metrics}}。

    每个划分附一行 ALL，只合并二分类任务。
    """
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        grouped[record.get("division", "inter")][record["task"]].append(record)

    summary: dict[str, dict[str, dict]] = {}
    for division, tasks in sorted(grouped.items(), key=lambda kv: _division_key(kv[0])):
        summary[division] = {
            task: compute_metrics(group, field) for task, group in sorted(tasks.items())
        }
        binary = [r for r in tasks.values() for r in r if _record_kind(r) == "binary"]
        if binary:
            summary[division]["ALL"] = compute_binary(binary, field)
    return summary


def _prompt_key(prompt_id: str) -> tuple[int, str]:
    if prompt_id in PROMPT_ORDER:
        return (PROMPT_ORDER.index(prompt_id), "")
    return (len(PROMPT_ORDER), prompt_id)


def prompt_summary(
    records: list[dict], field: str = "predict"
) -> dict[str, dict[str, dict]]:
    """按「划分 × 任务 × prompt 变体」计算指标，再对变体求均值与标准差。

    同一命题的各变体共用一处真值、只差问题文本，故各变体的样本集合一致，均值与标准差
    可跨变体直接比较；解析失败数按变体分别记录，避免把解析崩溃读成能力下降。
    """
    grouped: dict[str, dict[str, dict[str, list[dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for record in records:
        grouped[record.get("division", "inter")][record["task"]][
            record.get("prompt_id", "")
        ].append(record)

    summary: dict[str, dict[str, dict]] = {}
    for division, tasks in sorted(grouped.items(), key=lambda kv: _division_key(kv[0])):
        summary[division] = {}
        for task, variants in sorted(tasks.items()):
            per_prompt = {
                prompt_id: compute_metrics(group, field)
                for prompt_id, group in sorted(
                    variants.items(), key=lambda kv: _prompt_key(kv[0])
                )
            }
            scores = [m["score"] for m in per_prompt.values() if m["score"] is not None]
            anchor = next(iter(per_prompt.values()))
            summary[division][task] = {
                "metric": anchor["metric"],
                "n": anchor["n"],
                "mean": sum(scores) / len(scores) if scores else None,
                "std": statistics.stdev(scores) if len(scores) > 1 else None,
                "per_prompt": {
                    prompt_id: {"score": m["score"], "unparsed": m["unparsed"]}
                    for prompt_id, m in per_prompt.items()
                },
            }
    return summary


def format_prompt_table(summary: dict[str, dict[str, dict]]) -> str:
    """渲染多 prompt 宽表：每列一个泛化维度，单元格为变体间的 mean±std。"""
    divisions = list(summary)
    tasks = sorted({task for table in summary.values() for task in table})
    head = f"{'task':<17}{'metric':<11}" + "".join(f"{name:>23}" for name in divisions)
    lines = [head, "-" * len(head)]
    for task in tasks:
        row = f"{task:<17}{_row_metric(summary, task):<11}"
        for name in divisions:
            m = summary[name].get(task)
            row += f"{_fmt_pm(m['mean'], m['std']) if m else '-':>23}"
        lines.append(row)

    # 解析失败数跨变体累计：它不计入 n（分母），数量大时上面的分数失去代表性
    row = f"{'unparsed':<17}{'':<11}"
    for name in divisions:
        table = summary[name]
        total = sum(
            entry["unparsed"] for m in table.values() for entry in m["per_prompt"].values()
        )
        row += f"{total:>23}" if table else f"{'-':>23}"
    lines.append(row)
    return "\n".join(lines)


def _fmt_pm(mean: float | None, std: float | None) -> str:
    """均值±标准差；可用变体不足 2 条时标准差缺失，只报均值。"""
    if mean is None:
        return "-"
    return f"{mean:.4f}" if std is None else f"{mean:.4f}±{std:.4f}"


def load_results(
    results_dir: str,
    model: str,
    scoring: str | None = None,
    seed: int | None = None,
    task: str | None = None,
) -> list[dict]:
    """合并该模型（可选按任务、评分口径与 seed）的全部 shard 结果文件。"""
    prefix = f"results_{model}_"
    records: list[dict] = []
    for name in sorted(os.listdir(results_dir)):
        if not (name.startswith(prefix) and name.endswith(".jsonl")):
            continue
        if task is not None and f"_{task}_" not in name:
            continue
        if scoring is not None and f"_{scoring}_" not in name:
            continue
        if seed is not None and f"seed{seed}_" not in name:
            continue
        with open(os.path.join(results_dir, name), encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    return records


def format_table(summary: dict[str, dict]) -> str:
    header = f"{'task':<10}{'metric':<10}{'n':>7}{'score':>10}{'unparsed':>10}"
    lines = [header, "-" * len(header)]
    for task, m in summary.items():
        score = "-" if m["score"] is None else f"{m['score']:.4f}"
        lines.append(f"{task:<10}{m['metric']:<10}{m['n']:>7}{score:>10}{m['unparsed']:>10}")
        # score 是主指标，另一个口径紧随其后打印，与逐类 F1 的数值列对齐
        micro, macro = _aggregates(m)
        if m["metric"] == "f1_micro" and macro is not None:
            lines.append(f"    {'f1_macro':<32}{macro:>10.4f}")
        elif m["metric"] == "f1_macro" and micro is not None:
            lines.append(f"    {'f1_micro':<32}{micro:>10.4f}")
        if m["extra"].get("per_class"):
            for label, stats in sorted(m["extra"]["per_class"].items()):
                lines.append(f"    {label:<26}{stats['support']:>6}{stats['f1']:>10.4f}")
        elif "brevity_penalty" in m["extra"]:
            lines.append(
                f"    BP={m['extra']['brevity_penalty']:.4f} "
                f"length_ratio={m['extra']['length_ratio']:.4f}"
            )
    return "\n".join(lines)


def format_wide_table(summary: dict[str, dict[str, dict]]) -> str:
    """渲染主实验宽表：每列一个泛化维度，每行一个任务，并标注该行的主指标。

    每个划分下并列 micro 与 macro 两个口径；生成任务只有单值 BLEU，占 micro 列。
    """
    divisions = list(summary)
    tasks = sorted({task for table in summary.values() for task in table if task != "ALL"})
    if any("ALL" in table for table in summary.values()):
        tasks.append("ALL")

    head = f"{'task':<17}{'metric':<11}" + "".join(f"{name:>27}" for name in divisions)
    sub = f"{'':<17}{'':<11}" + "".join(f"{'n':>7}{'micro':>10}{'macro':>10}" for _ in divisions)
    lines = [head, sub, "-" * len(head)]
    for task in tasks:
        metric = _row_metric(summary, task)
        row = f"{task:<17}{metric:<11}"
        for name in divisions:
            m = summary[name].get(task)
            # score 为 None 表示该格没有可判定的样本，报 `-` 而不是 0 分以免误读为全错
            if m and m["n"] and m["score"] is not None:
                micro, macro = _aggregates(m)
                row += f"{m['n']:>7}{_fmt(micro):>10}{_fmt(macro):>10}"
            else:
                row += f"{'-':>27}"
        lines.append(row)

    # 解析失败数单独列一行，对齐到 n 列：它不计入 n（分母），数量大时上面的分数失去代表性
    row = f"{'unparsed':<17}{'':<11}"
    for name in divisions:
        m = summary[name].get("ALL") or _first(summary[name])
        row += f"{m['unparsed']:>7}" + " " * 20 if m else f"{'-':>27}"
    lines.append(row)
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _aggregates(metrics: dict) -> tuple[float | None, float | None]:
    """一行的 (micro, macro) 两个口径。生成任务只有单值 BLEU，占 micro 列。"""
    if metrics["metric"] == "f1_macro":
        return metrics["extra"].get("f1_micro"), metrics["score"]
    if metrics["metric"] == "f1_micro":
        return metrics["score"], metrics["extra"].get("f1_macro")
    return metrics["score"], None


def _row_metric(summary: dict[str, dict[str, dict]], task: str) -> str:
    for table in summary.values():
        if task in table:
            return table[task]["metric"]
    return ""


def _first(table: dict[str, dict]) -> dict | None:
    for task, m in table.items():
        if task != "ALL":
            return m
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总泛化评测结果")
    parser.add_argument("--out_dir", default="tmp/eval_generalization")
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", default=None, help="仅汇总该构建域的结果文件")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scoring", default=None, help="仅汇总该评分口径的结果文件")
    parser.add_argument("--division", nargs="+", default=None, help="仅汇总这些泛化维度")
    parser.add_argument(
        "--detail", action="store_true", help="改为逐个 prompt 变体输出各自的宽表"
    )
    parser.add_argument(
        "--field",
        default="predict",
        choices=["predict", "predict_ft"],
        help="用哪种评分口径计算指标：predict=自由生成，predict_ft=首 token 判定",
    )
    args = parser.parse_args()

    records = load_results(args.out_dir, args.model, args.scoring, args.seed, args.task)
    if args.division:
        records = [r for r in records if r.get("division") in args.division]
    if not records:
        raise SystemExit(f"{args.out_dir} 下没有 {args.model} 的结果文件")
    print(f"# {args.model}（{len(records)} 条结果，口径：{args.field}）")
    if args.detail:
        prompt_ids = sorted({r.get("prompt_id", "") for r in records}, key=_prompt_key)
        for prompt_id in prompt_ids:
            variant = [r for r in records if r.get("prompt_id", "") == prompt_id]
            label = f"prompt 变体 {prompt_id}" if prompt_id else "无 prompt_id（旧结果）"
            print(f"\n## {label}\n{format_wide_table(summarize(variant, args.field))}")
        return
    print(format_prompt_table(prompt_summary(records, args.field)))


if __name__ == "__main__":
    main()

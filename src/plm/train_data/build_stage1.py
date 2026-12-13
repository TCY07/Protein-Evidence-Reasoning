"""Stage1 投影层预训练数据：entry 序列切片 → entry 属性描述文本（确定性，无 API）。

对 train_core 每蛋白的每个 entry、每个 location 区间切子序列，产一条「切片→描述」样本，
输出 SupervisedDataset 可读的 message + protein_sequences 格式（JSON 数组）。

模板：多组「提问 + 回复格式」成对模板（见 TEMPLATES），按 (蛋白, entry, 位置) 确定性随机选取。

均衡采样：原始切片约 62 万条，且 entry 类型 / 单个 InterPro 术语高度不均衡（三大类占 95%+，
top1 术语超 1.5 万条）。为控制到约 10 万条并缓解不均衡，采用两级下采样（两遍流式）：
  1. 第一遍统计每个 (entry type, entry_id) 的切片频次，缓存到 stage1_stats.json；
  2. 第二遍按「每 entry_id 上限 CAP_ENTRY + 每 type 上限 TYPE_QUOTA」的保留率确定性采样，
     稀有 entry / 稀有 type 全保留，高频 entry / 三大类按比例下采样。

用法：
  python -m plm.train_data.build_stage1 [--limit N] [--output PATH] [--stats-file PATH]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Callable

from plm.data import config
from plm.train_data import common


def _fields(entry: dict) -> tuple[str, str, str, list[str]]:
    """提取 entry 的 (名称, 类型, 清洗后描述, GO 术语名列表)。"""
    name = entry.get("name", "")
    etype = entry.get("type", "").replace("_", " ").capitalize()
    desc = common.remove_citation(entry.get("description", ""))
    go = entry.get("go_terms", {}) or {}
    go_names: list[str] = []
    for cat in ("molecular_function", "biological_process", "cellular_component"):
        for g in go.get(cat, []):
            if g.get("name"):
                go_names.append(g["name"])
    return name, etype, desc, go_names


def _taxa_lines(entry: dict) -> list[str]:
    """taxonomy_distribution / key_species → 行式文本（缺失则空）。"""
    lines: list[str] = []
    taxa = common.format_taxa(entry.get("taxonomy_distribution", []))
    if taxa:
        lines.append(f"Taxonomic distribution: {taxa}.")
    key_sp = common.format_taxa(entry.get("key_species", []))
    if key_sp:
        lines.append(f"Key species: {key_sp}.")
    return lines


# ---------------------------------------------------------------------------
# 回复格式模板：同一 entry 的不同文本组织方式，签名统一为 (entry) -> str。
# 各格式均能正确处理 description / go_terms 缺失的情况。
# ---------------------------------------------------------------------------
def _fmt_structured(entry: dict) -> str:
    name, etype, desc, go_names = _fields(entry)
    out = [f"{name} ({etype})."]
    if desc:
        out.append(f"\nDescription: {desc}")
    if go_names:
        out.append("\nAssociated GO terms: " + ", ".join(go_names) + ".")
    for line in _taxa_lines(entry):
        out.append("\n" + line)
    return "\n".join(out)


def _fmt_paragraph(entry: dict) -> str:
    name, etype, desc, go_names = _fields(entry)
    s = f"This sequence fragment corresponds to the {name}, a {etype}."
    if desc:
        s += " " + desc.strip()
    if go_names:
        s += " It is associated with the GO terms " + ", ".join(go_names) + "."
    extra = " ".join(_taxa_lines(entry))
    if extra:
        s += " " + extra
    return s


def _fmt_list(entry: dict) -> str:
    name, etype, desc, go_names = _fields(entry)
    lines = [f"Entry: {name}", f"Type: {etype}"]
    if desc:
        lines.append(f"Description: {desc}")
    if go_names:
        lines.append("GO terms: " + "; ".join(go_names))
    lines.extend(_taxa_lines(entry))
    return "\n".join(lines)


def _fmt_qa_style(entry: dict) -> str:
    name, etype, desc, go_names = _fields(entry)
    out = [f"It is the {name} ({etype})."]
    if desc:
        out.append(f"It is described as: {desc.strip()}")
    if go_names:
        out.append("Its associated GO terms include " + ", ".join(go_names) + ".")
    out.extend(_taxa_lines(entry))
    return "\n".join(out)


def _fmt_concise(entry: dict) -> str:
    name, etype, desc, go_names = _fields(entry)
    out = [f"{name}: {etype}."]
    if desc:
        out.append(desc.strip())
    if go_names:
        out.append("GO: " + ", ".join(go_names))
    out.extend(_taxa_lines(entry))
    return "\n".join(out)


def _fmt_properties_first(entry: dict) -> str:
    name, etype, desc, go_names = _fields(entry)
    out = [f"This fragment encodes a {etype}."]
    if desc:
        out.append(f"Functional description: {desc.strip()}")
    if go_names:
        out.append("Associated GO terms: " + ", ".join(go_names) + ".")
    out.append(f"The entry is {name}.")
    out.extend(_taxa_lines(entry))
    return "\n".join(out)


# 成对模板：(用户提问, 回复格式函数)。二者风格一致，配套使用。
TEMPLATES: list[tuple[str, Callable[[dict], str]]] = [
    ("What entry does this amino acid sequence fragment represent? State its name, type, and describe it.",
     _fmt_structured),
    ("Identify the entry (domain, family, or site) represented by this sequence fragment and describe its function.",
     _fmt_paragraph),
    ("Annotate this sequence fragment by listing its entry name, type, description, and GO terms.",
     _fmt_list),
    ("What is this sequence fragment, and what does it tell us about the protein?",
     _fmt_qa_style),
    ("Name the entry matching this fragment and briefly summarize its function.",
     _fmt_concise),
    ("Based on this fragment, which entry is present and what functional properties does it confer?",
     _fmt_properties_first),
]


def build_sample(entry: dict, slice_seq: str, rng) -> dict:
    """随机选一组（提问 + 回复格式）模板，产一条样本。rng 须确定性以保可复现。

    assistant 回复前置空 think 块 "<think>\\n\\n</think>\\n\\n"（Qwen3 non-thinking 格式），
    与 CoT 数据的 <think>…</think> 结构保持一致。
    """
    user_template, fmt = rng.choice(TEMPLATES)
    return {
        "protein_sequences": [slice_seq],
        "message": [
            {"role": "user", "content": "<sequence> " + user_template},
            {"role": "assistant", "content": "<think>\n\n</think>\n\n" + fmt(entry)},
        ],
    }


# ---------------------------------------------------------------------------
# 均衡采样：两遍流式（统计 → 按配额采样）
# ---------------------------------------------------------------------------
def _iter_slices(rec: dict, min_slice: int):
    """yield (entry, etype, entry_id, slice_seq, key)，key 用于确定性采样/选模板。"""
    seq = rec.get("sequence", "")
    pid = rec.get("id", "")
    for e in rec.get("entries", []):
        t = e.get("type", "")
        if t not in config.ALLOWED_ENTRY_TYPES:
            continue
        if not (e.get("description") or e.get("go_terms")):
            continue
        eid = e.get("entry_id", "")
        for s, tt in e.get("locations", []):
            sl = common.subsequence(seq, s, tt)
            if len(sl) < min_slice or len(sl) > config.LENGTH_MAX:
                continue
            yield e, t, eid, sl, f"{pid}||{eid}||{s}-{tt}"


def collect_stats(limit: int | None, min_slice: int) -> dict:
    """第一遍：统计每个 (entry type, entry_id) 的切片频次与每 type 总量。"""
    freq_eid: Counter[tuple[str, str]] = Counter()
    freq_type: Counter[str] = Counter()
    for rec in common.iter_records(config.AGG_TRAIN_CORE, limit=limit):
        for _, t, eid, _, _ in _iter_slices(rec, min_slice):
            freq_eid[(t, eid)] += 1
            freq_type[t] += 1
    return {"freq_type": dict(freq_type),
            "freq_eid": {f"{t}\t{eid}": c for (t, eid), c in freq_eid.items()}}


def load_stats(path: str, limit: int | None, min_slice: int) -> dict:
    """读统计缓存；不存在或 limit 非空（抽样）时重新统计。"""
    if limit is None and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            stats = json.load(f)
        return stats
    stats = collect_stats(limit, min_slice)
    if limit is None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    return stats


def compute_rates(stats: dict, cap_entry: int, type_quota: int) -> dict[tuple[str, str], float]:
    """计算每个 (type, entry_id) 的保留率 = 每 entry 上限 × 每 type 上限（级联下采样）。"""
    freq_eid = {tuple(k.split("\t")): v for k, v in stats["freq_eid"].items()}
    # 每 type 在 entry_id 上限截断后的总量
    capped_type: Counter[str] = Counter()
    for (t, eid), f in freq_eid.items():
        capped_type[t] += min(f, cap_entry)
    rates: dict[tuple[str, str], float] = {}
    for (t, eid), f in freq_eid.items():
        p_eid = min(1.0, cap_entry / f)
        p_type = min(1.0, type_quota / capped_type[t]) if capped_type[t] else 1.0
        rates[(t, eid)] = p_eid * p_type
    return rates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 条记录（试点用）")
    ap.add_argument("--output", default=config.STAGE1_TRAIN)
    ap.add_argument("--stats-file", default=config.STAGE1_STATS)
    ap.add_argument("--min-slice", type=int, default=config.MIN_SLICE)
    ap.add_argument("--cap-entry", type=int, default=config.STAGE1_CAP_PER_ENTRY,
                    help="每个 entry_id 最多保留的切片数")
    ap.add_argument("--type-quota", type=int, default=config.STAGE1_TYPE_QUOTA,
                    help="每个 entry type 最多保留的切片数")
    args = ap.parse_args()

    stats = load_stats(args.stats_file, args.limit, args.min_slice)
    rates = compute_rates(stats, args.cap_entry, args.type_quota)

    freq_eid = {tuple(k.split("\t")): v for k, v in stats["freq_eid"].items()}
    expect = sum(f * rates[(t, eid)] for (t, eid), f in freq_eid.items())
    print(f"预期样本数: {expect:.0f}  (cap_entry={args.cap_entry}, type_quota={args.type_quota})")

    samples = []
    for rec in common.iter_records(config.AGG_TRAIN_CORE, limit=args.limit):
        for e, t, eid, sl, key in _iter_slices(rec, args.min_slice):
            if common.rng_for(key).random() >= rates[(t, eid)]:
                continue
            samples.append(build_sample(e, sl, common.rng_for(key + "|tmpl")))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"stage1: samples={len(samples)} -> {args.output}")


if __name__ == "__main__":
    main()

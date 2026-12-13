"""生成 case study 短名单的 Markdown：四个候选的完整输出、真值与逐条目核对。"""

import glob
import json
import os
import re
import sys

sys.path.insert(0, "src")

from plm.reward import parsers  # noqa: E402

P2E = "data/intermediate/protein2entries.json"
ENTRY_INFO = "data/intermediate/entry_info.json"
EVAL_DIR = os.environ.get("EVAL_DIR", "tmp/eval_generalization/full")
SAMPLES = f"{EVAL_DIR}/samples_function_d1_seed2025.jsonl"
RESULT = f"{EVAL_DIR}/results_OursQwen_function_d1_seed2025_*.jsonl"
SHORTLIST = [
    ("Q1RKD6", "v0", "Describe the function of this protein. (d1 function 评测 v0)"),
    ("P80894", "v0", "Describe the function of this protein. (d1 function 评测 v0)"),
    ("Q2RMS3", "v0", "Describe the function of this protein. (d1 function 评测 v0)"),
    ("G5EGN8", "analyze", "Analyze this protein. What information can you infer from its sequence? (新批次)"),
]


def keys_for(name):
    base = re.sub(r"\([^)]*\)", " ", name)
    out = {parsers.name_token_key(base)}
    for part in re.split(r"[,/;]", base):
        k = parsers.name_token_key(part)
        if len(k) >= 2:
            out.add(k)
    return {k for k in out if k}


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = max(a[1], b[1]) - min(a[0], b[0]) + 1
    return inter / union if union else 0.0


def main():
    p2e = json.load(open(P2E))
    einfo = json.load(open(ENTRY_INFO))
    seqs, labels = {}, {}
    for line in open(SAMPLES):
        r = json.loads(line)
        seqs.setdefault(r["protein_id"], r["sequence"])
        labels.setdefault(r["protein_id"], r.get("label", ""))

    old = {}
    for path in glob.glob(RESULT):
        for line in open(path):
            r = json.loads(line)
            if r.get("prompt_id") == "v0":
                old[r["protein_id"]] = r
    new = {(r["pid"], r["qid"]): r for r in json.load(open("tmp/case_study_report.json"))}

    out = ["# Case study 短名单\n"]
    for pid, source, question in SHORTLIST:
        if source == "v0":
            raw = old[pid]["raw_output"]
        else:
            raw = new[(pid, source)]["raw"]
        think, answer = parsers.split_think_answer(raw)
        toks = parsers.tokenize(think)
        own = {}
        for eid in p2e[pid]:
            for k in keys_for(einfo[eid]["name"]):
                own[k] = eid
        mentions = parsers.match_name_mentions(toks, own)
        per = {}
        for i, (eid, _s, end) in enumerate(mentions):
            stop = mentions[i + 1][1] if i + 1 < len(mentions) else len(toks)
            per.setdefault(eid, []).extend(
                (a, b) for a, b, _ in parsers.extract_ranges(toks[end + 1:min(stop, end + 40)])
            )

        out.append(f"\n## {pid}\n")
        out.append(f"- 长度：{len(seqs[pid])} aa")
        out.append(f"- 问题：{question}")
        out.append(f"- UniProt 功能描述：{labels[pid]}\n")
        out.append("**真实注释**\n")
        out.append("| 条目 | 类型 | 真实区间 |")
        out.append("|---|---|---|")
        for eid, locs in p2e[pid].items():
            out.append(f"| {einfo[eid]['name']} | {einfo[eid]['type']} | {locs} |")
        out.append("\n**模型引用的条目与区间核对**\n")
        out.append("| 条目 | 模型给出的区间 | 最佳 IoU |")
        out.append("|---|---|---|")
        for eid, locs in p2e[pid].items():
            pred = per.get(eid, [])
            best = max((max((iou(p, tuple(t)) for t in locs), default=0.0) for p in pred), default=0.0)
            out.append(f"| {einfo[eid]['name']} | {pred if pred else '—'} | {best:.2f} |")
        out.append("\n### 模型 think\n")
        out.append("```text")
        out.append(think.strip())
        out.append("```\n")
        out.append("### 模型最终回答\n")
        out.append(answer.strip() + "\n")

    open("tmp/case_study_shortlist.md", "w", encoding="utf-8").write("\n".join(out))
    print("写入 tmp/case_study_shortlist.md")


if __name__ == "__main__":
    main()

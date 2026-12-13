"""挑选 30 个 case study 候选蛋白，并生成批量推理输入。

筛选：d1 测试集、长度 120–420、3–6 个条目、条目类型为 Domain/Family/超家族、
每个条目至少一段 ≥30 aa 的位置。按「注释架构」去重，每个架构选现有 function 输出
最好的一条（条目/区间核对通过数优先）。
"""

import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, "src")

from plm.reward import parsers  # noqa: E402

P2E = "data/intermediate/protein2entries.json"
ENTRY_INFO = "data/intermediate/entry_info.json"
EVAL_DIR = os.environ.get("EVAL_DIR", "tmp/eval_generalization/full")
SAMPLES = f"{EVAL_DIR}/samples_function_d1_seed2025.jsonl"
RESULT = f"{EVAL_DIR}/results_OursQwen_function_d1_seed2025_*.jsonl"
OUT = "tmp/case_study_candidates.json"
QUESTIONS = [
    ("enzyme", "Is the protein an enzyme? If so, what is its function?"),
    ("analyze", "Analyze this protein. What information can you infer from its sequence?"),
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


def audit(raw, entries, einfo):
    think, _ = parsers.split_think_answer(raw)
    toks = parsers.tokenize(think)
    flat = {}
    for eid in entries:
        for k in keys_for(einfo.get(eid, {}).get("name", "")):
            flat[k] = eid
    mentions = parsers.match_name_mentions(toks, flat)
    per = defaultdict(list)
    for i, (eid, _s, end) in enumerate(mentions):
        stop = mentions[i + 1][1] if i + 1 < len(mentions) else len(toks)
        for s, e, _ in parsers.extract_ranges(toks[end + 1:min(stop, end + 40)]):
            per[eid].append((s, e))
    located = 0
    for eid, preds in per.items():
        truth = [tuple(x) for x in entries[eid]]
        if any(iou(p, t) >= 0.6 for p in preds for t in truth):
            located += 1
    return located, len(per), len(entries)


def main():
    p2e = json.load(open(P2E))
    einfo = json.load(open(ENTRY_INFO))
    seqs, labels = {}, {}
    for line in open(SAMPLES):
        r = json.loads(line)
        seqs.setdefault(r["protein_id"], r["sequence"])
        labels.setdefault(r["protein_id"], r.get("label", ""))

    raw = {}
    for path in glob.glob(RESULT):
        for line in open(path):
            r = json.loads(line)
            if r.get("prompt_id") == "v0":
                raw[r["protein_id"]] = r.get("raw_output", "")

    def eligible(pid):
        ents = p2e.get(pid, {})
        if not 3 <= len(ents) <= 6:
            return False
        if not 120 <= len(seqs[pid]) <= 420:
            return False
        for eid, locs in ents.items():
            if einfo.get(eid, {}).get("type") not in ("Domain", "Family", "Homologous_superfamily"):
                return False
            if not locs or max(b - a + 1 for a, b in locs) < 30:
                return False
        return 60 <= len(labels.get(pid, "")) <= 600

    groups = defaultdict(list)
    for pid in seqs:
        if not eligible(pid):
            continue
        key = tuple(sorted(einfo.get(e, {}).get("name", "") for e in p2e[pid]))
        loc, men, n = audit(raw.get(pid, ""), p2e[pid], einfo)
        groups[key].append((loc / n, loc, -abs(len(seqs[pid]) - 280), pid))

    picked = []
    for key, members in groups.items():
        members.sort(reverse=True)
        picked.append((members[0], key))
    picked.sort(key=lambda x: (x[0][0], x[0][1], x[0][2]), reverse=True)

    chosen = []
    for (score, loc, _l, pid), key in picked:
        if len(chosen) >= 30:
            break
        chosen.append({
            "protein_id": pid,
            "length": len(seqs[pid]),
            "entries": [{"id": e, "name": einfo.get(e, {}).get("name", ""),
                         "type": einfo.get(e, {}).get("type", ""),
                         "locations": p2e[pid][e]} for e in p2e[pid]],
            "label": labels[pid],
            "existing_audit": {"located": loc, "n": len(p2e[pid])},
        })

    for i, c in enumerate(chosen):
        print(f"{i+1:2d} {c['protein_id']:12s} len={c['length']:3d} "
              f"loc={c['existing_audit']['located']}/{c['existing_audit']['n']} | "
              + " ; ".join(e["name"] for e in c["entries"])[:130])

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(chosen, f, ensure_ascii=False, indent=2)

    records = []
    for c in chosen:
        for qid, question in QUESTIONS:
            records.append({
                "protein_id": c["protein_id"],
                "question_id": qid,
                "message": [{"role": "user", "content": "<sequence> " + question}],
                "protein_sequences": [seqs[c["protein_id"]]],
            })
    with open("tmp/case_study_input.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"\n{len(chosen)} proteins, {len(records)} prompts -> tmp/case_study_input.json")


if __name__ == "__main__":
    main()

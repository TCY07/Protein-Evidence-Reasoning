"""从 Stage3 的 d1 function 评测输出中筛选适合做 case study 的样本。

指标：think 中提到的条目名是否属于该蛋白、覆盖了多少真实条目；think 中的残基区间
与真实注释区间的残基级 F1；答案与 UniProt function 描述的实词 unigram F1。
"""

import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, "src")

from plm.reward import parsers  # noqa: E402

EVAL_DIR = os.environ.get("EVAL_DIR", "tmp/eval_generalization/full")
RESULT = f"{EVAL_DIR}/results_OursQwen_function_d1_seed2025_*.jsonl"
SAMPLES = f"{EVAL_DIR}/samples_function_d1_seed2025.jsonl"
P2E = "data/intermediate/protein2entries.json"
ENTRY_INFO = "data/intermediate/entry_info.json"

STOP = set("""a an the of in on for to and or is are was were be been being this that these those
it its as by with from at into within which who whom whose not no can may might could should
protein sequence region domain family function activity has have having also such than then
their they we our figure table shows show suggesting suggests suggest likely probably""".split())


def tokens(text):
    return [w.casefold() for w in re.findall(r"[A-Za-z0-9]+", text)]


def content_f1(pred, gold):
    p = {w for w in tokens(pred) if w not in STOP and len(w) > 2}
    g = {w for w in tokens(gold) if w not in STOP and len(w) > 2}
    if not p or not g:
        return 0.0
    inter = len(p & g)
    prec, rec = inter / len(p), inter / len(g)
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def name_keys(name):
    """条目名 -> 允许匹配的归一化词序列（全名 + 去括号/逗号后缀的别名）。"""
    keys = {parsers.name_token_key(name)}
    base = re.sub(r"\([^)]*\)", " ", name)
    keys.add(parsers.name_token_key(base))
    for part in re.split(r"[,/;]", base):
        if len(parsers.name_token_key(part)) >= 2:
            keys.add(parsers.name_token_key(part))
    return {k for k in keys if k}


def load():
    p2e = json.load(open(P2E))
    einfo = json.load(open(ENTRY_INFO))
    seqs = {}
    for line in open(SAMPLES):
        s = json.loads(line)
        seqs[s["protein_id"]] = s["sequence"]
    rows = defaultdict(list)
    for path in glob.glob(RESULT):
        for line in open(path):
            r = json.loads(line)
            r["sequence"] = seqs.get(r["protein_id"], "")
            rows[r["protein_id"]].append(r)
    return p2e, einfo, rows


def score(pid, variants, p2e, einfo):
    # 同一蛋白的 5 个 prompt 变体，取 v0（与训练问题逐字一致）
    rec = next((r for r in variants if r.get("prompt_id") == "v0"), variants[0])
    raw = rec.get("raw_output", "")
    think, answer = parsers.split_think_answer(raw)
    if not think.strip() or not answer.strip():
        return None

    entries = p2e.get(pid, {})
    if not entries:
        return None
    keys = {}
    gt_ids = set(entries)
    for eid in gt_ids:
        for key in name_keys(einfo.get(eid, {}).get("name", "")):
            keys[key] = eid

    toks = parsers.tokenize(think)
    cited = {value for value, _, _ in parsers.match_name_mentions(toks, keys)}
    # think 中所有出现过的三个以上词的条目式短语无法直接判定，这里只按可匹配名称计
    n_cited = len(cited)
    n_gt = len(gt_ids)
    precision = n_cited / max(1, n_cited)
    recall = n_cited / n_gt

    pred_ranges = [(s, e) for s, e, _ in parsers.extract_ranges(toks)]
    gt_ranges = [tuple(x) for locs in entries.values() for x in locs]
    pred_set = set()
    for s, e in pred_ranges:
        pred_set.update(range(s, e + 1))
    gt_set = set()
    for s, e in gt_ranges:
        gt_set.update(range(s, e + 1))
    inter = len(pred_set & gt_set)
    rp = inter / len(pred_set) if pred_set else 0.0
    rr = inter / len(gt_set) if gt_set else 0.0
    rf1 = 2 * rp * rr / (rp + rr) if rp + rr else 0.0

    return {
        "pid": pid,
        "length": len(rec.get("sequence", "")),
        "n_entries": n_gt,
        "n_cited": n_cited,
        "recall": recall,
        "range_p": rp,
        "range_r": rr,
        "range_f1": rf1,
        "ans_f1": content_f1(answer, rec.get("label", "")),
        "answer_len": len(answer),
        "complete": answer.rstrip().endswith((".", "!", "?")),
        "think": think,
        "answer": answer,
        "label": rec.get("label", ""),
        "raw": raw,
    }


def main():
    p2e, einfo, rows = load()
    out = []
    for pid, variants in rows.items():
        s = score(pid, variants, p2e, einfo)
        if s:
            out.append(s)
    print(f"well-formed: {len(out)} / {len(rows)} proteins")

    for name, cond in [
        ("all", lambda s: True),
        ("len150-450", lambda s: 150 <= s["length"] <= 450),
        ("cited>=3", lambda s: s["n_cited"] >= 3),
        ("recall>=0.5", lambda s: s["recall"] >= 0.5),
        ("rangef1>=0.3", lambda s: s["range_f1"] >= 0.3),
        ("ansf1>=0.25", lambda s: s["ans_f1"] >= 0.25),
        ("complete", lambda s: s["complete"]),
    ]:
        print(f"{name:12s}: {sum(cond(s) for s in out)}")

    cand = [
        s for s in out
        if 150 <= s["length"] <= 450
        and 3 <= s["n_entries"] <= 8
        and s["n_cited"] >= 3
        and s["recall"] >= 0.5
        and s["ans_f1"] >= 0.2
        and s["complete"]
    ]
    cand.sort(key=lambda s: (s["range_f1"], s["ans_f1"], s["recall"]), reverse=True)
    print(f"\ncandidates: {len(cand)}")
    print(f"{'pid':13s} {'len':>4s} {'ent':>3s} {'cit':>3s} {'rec':>5s} {'rF1':>5s} {'aF1':>5s}")
    for s in cand[:40]:
        print(f"{s['pid']:13s} {s['length']:4d} {s['n_entries']:3d} {s['n_cited']:3d} "
              f"{s['recall']:5.2f} {s['range_f1']:5.2f} {s['ans_f1']:5.2f}")

    with open("tmp/case_study_scored.json", "w", encoding="utf-8") as f:
        json.dump(cand, f, ensure_ascii=False, indent=2)
    print("\n写入 tmp/case_study_scored.json")


if __name__ == "__main__":
    main()

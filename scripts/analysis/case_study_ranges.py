"""per-entry 区间核对：把 think 中「条目名 → 紧随其后的区间」与真实注释逐条比对。"""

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


def keys_for(name):
    base = re.sub(r"\([^)]*\)", " ", name)
    out = {parsers.name_token_key(base)}
    for part in re.split(r"[,/;]", base):
        k = parsers.name_token_key(part)
        if len(k) >= 2:
            out.add(k)
    return {k for k in out if k}


def iou(a, b):
    s = max(a[0], b[0])
    e = min(a[1], b[1])
    inter = max(0, e - s + 1)
    union = max(a[1], b[1]) - min(a[0], b[0]) + 1
    return inter / union if union else 0.0


def analyze(pid, raw, entries, einfo, seq_len):
    think, _ = parsers.split_think_answer(raw)
    toks = parsers.tokenize(think)
    flat_keys = {}
    for eid in entries:
        for k in keys_for(einfo.get(eid, {}).get("name", "")):
            flat_keys[k] = eid
    mentions = parsers.match_name_mentions(toks, flat_keys)  # (eid, start, end)

    # 每条 mention 之后、下一条 mention 之前的区间归给它
    per_entry = defaultdict(list)
    for idx, (eid, start, end) in enumerate(mentions):
        stop = mentions[idx + 1][1] if idx + 1 < len(mentions) else len(toks)
        window = toks[end + 1: min(stop, end + 40)]
        for s, e, _ in parsers.extract_ranges(window):
            per_entry[eid].append((s, e))

    exact = mentioned = 0
    for eid, preds in per_entry.items():
        if not preds:
            continue
        mentioned += 1
        truth = [tuple(x) for x in entries[eid]]
        if any(iou(p, t) >= 0.6 for p in preds for t in truth):
            exact += 1
    return exact, mentioned, len(entries), len({e for e, _, _ in mentions})


def main():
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
            rows[r["protein_id"]].append(r)

    scored = []
    for pid, vs in rows.items():
        rec = next((r for r in vs if r.get("prompt_id") == "v0"), vs[0])
        entries = p2e.get(pid, {})
        if not entries:
            continue
        ex, men, n_gt, n_cited = analyze(pid, rec.get("raw_output", ""), entries, einfo,
                                         len(seqs.get(pid, "")))
        if men and n_gt:
            scored.append({
                "pid": pid, "len": len(seqs.get(pid, "")), "n_gt": n_gt,
                "cited": n_cited, "located": ex, "exact": ex / men,
                "loc_cov": ex / n_gt,
            })

    scored.sort(key=lambda x: (x["exact"], x["loc_cov"], -abs(x["n_gt"] - 4)), reverse=True)
    print(f"{'pid':13s} {'len':>4s} {'gt':>3s} {'cit':>3s} {'loc':>3s} {'exact':>5s} {'cov':>5s}")
    for s in scored[:60]:
        print(f"{s['pid']:13s} {s['len']:4d} {s['n_gt']:3d} {s['cited']:3d} {s['located']:3d} "
              f"{s['exact']:5.2f} {s['loc_cov']:5.2f}")
    json.dump(scored, open("tmp/case_study_ranges.json", "w"), indent=2)


if __name__ == "__main__":
    main()

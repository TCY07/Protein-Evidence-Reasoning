"""对 case study 批量输出做逐条核对并排序。

对每条输出给出：条目提名命中（该蛋白真实条目 / 库内其它条目）、逐条目区间 IoU、
答案与 UniProt function 描述的实词 F1、输出是否完整。
"""

import json
import re
import sys
from collections import defaultdict

sys.path.insert(0, "src")

from plm.reward import parsers  # noqa: E402

INPUT = "tmp/case_study_input.json"
OUTPUT = "tmp/case_study_output.json"
P2E = "data/intermediate/protein2entries.json"
ENTRY_INFO = "data/intermediate/entry_info.json"
REPORT = "tmp/case_study_report.json"

STOP = set("""a an the of in on for to and or is are was were be been being this that these those
it its as by with from at into within which who whom whose not no can may might could should
protein sequence region domain family function activity has have having also such than then
their they we our figure table shows show suggesting suggests suggest likely probably""".split())


def content_f1(pred, gold):
    tok = lambda s: {w.casefold() for w in re.findall(r"[A-Za-z0-9]+", s)
                     if w.casefold() not in STOP and len(w) > 2}
    p, g = tok(pred), tok(gold)
    inter = len(p & g)
    if not inter:
        return 0.0
    prec, rec = inter / len(p), inter / len(g)
    return 2 * prec * rec / (prec + rec)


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


def locate(think, entries, einfo, global_keys):
    toks = parsers.tokenize(think)
    own = {}
    for eid in entries:
        for k in keys_for(einfo.get(eid, {}).get("name", "")):
            own[k] = eid
    mentions = parsers.match_name_mentions(toks, own)
    per = defaultdict(list)
    for i, (eid, _s, end) in enumerate(mentions):
        stop = mentions[i + 1][1] if i + 1 < len(mentions) else len(toks)
        for s, e, _ in parsers.extract_ranges(toks[end + 1:min(stop, end + 40)]):
            per[eid].append((s, e))

    located, with_range = 0, 0
    detail = {}
    for eid in entries:
        preds = per.get(eid, [])
        truth = [tuple(x) for x in entries[eid]]
        best = max((max((iou(p, t) for t in truth), default=0.0) for p in preds), default=0.0)
        detail[eid] = {"pred_ranges": preds, "best_iou": round(best, 3)}
        if preds:
            with_range += 1
        if best >= 0.6:
            located += 1

    foreign = {v for v, _, _ in parsers.match_name_mentions(toks, global_keys)} - set(entries)
    return {
        "n_gt": len(entries),
        "n_mentioned": len({e for e, _, _ in mentions}),
        "n_with_range": with_range,
        "n_located": located,
        "foreign": sorted(foreign),
        "detail": detail,
    }


def main():
    p2e = json.load(open(P2E))
    einfo = json.load(open(ENTRY_INFO))
    cand = {c["protein_id"]: c for c in json.load(open("tmp/case_study_candidates.json"))}

    global_keys = {}
    for eid, info in einfo.items():
        for k in keys_for(info.get("name", "")):
            global_keys.setdefault(k, eid)

    inputs = json.load(open(INPUT))
    outputs = json.load(open(OUTPUT))
    assert len(inputs) == len(outputs)
    for a, b in zip(inputs, outputs):
        assert a["protein_id"] == b["protein_id"] and a["question_id"] == b["question_id"]

    rows = []
    for src, out in zip(inputs, outputs):
        pid = src["protein_id"]
        think, answer = parsers.split_think_answer(out.get("response", ""))
        if not think.strip() or not answer.strip():
            continue
        info = locate(think, p2e.get(pid, {}), einfo, global_keys)
        rows.append({
            "pid": pid,
            "qid": src["question_id"],
            "length": cand[pid]["length"],
            "label": cand[pid]["label"],
            **info,
            "ans_f1": round(content_f1(answer, cand[pid]["label"]), 3),
            "complete": answer.rstrip().endswith((".", "!", "?")),
            "think": think,
            "answer": answer,
            "raw": out.get("response", ""),
        })

    rows.sort(key=lambda r: (r["n_located"], r["n_mentioned"], r["ans_f1"]), reverse=True)
    print(f"{'pid':12s} {'q':7s} {'len':>4s} {'gt':>3s} {'men':>3s} {'loc':>3s} {'for':>3s} {'aF1':>5s} ok")
    for r in rows:
        print(f"{r['pid']:12s} {r['qid']:7s} {r['length']:4d} {r['n_gt']:3d} {r['n_mentioned']:3d} "
              f"{r['n_located']:3d} {len(r['foreign']):3d} {r['ans_f1']:5.2f} {r['complete']}")
    json.dump(rows, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n{len(rows)} rows -> {REPORT}")


if __name__ == "__main__":
    main()

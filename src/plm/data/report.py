"""统计报告 + 无泄漏检查，写入 data/splits/report.json。

用法：python -m plm.data.report
"""
from __future__ import annotations

import os
from collections import Counter

from . import common, config


def main() -> None:
    config.ensure_dirs()
    report: dict = {"leak_checks": {}, "counts": {}, "evidence": {}, "entries": {}, "d2": {}}

    pool = common.load_json(config.POOL_JSON)
    train = common.load_json(config.SPLIT_TRAIN_CORE)
    d1 = common.load_json(config.SPLIT_D1_TEST)
    d2 = common.load_json(config.SPLIT_D2_TEST)
    d3 = common.load_json(config.SPLIT_D3_TEST)
    known_t0 = set(common.load_json(config.SPLIT_D2_KNOWN_T0))
    present_t0 = set(common.load_json(config.SPLIT_D2_PRESENT_T0))

    report["counts"] = {
        "pool": len(pool), "train_core": len(train),
        "d1_test": len(d1), "d2_test": len(d2), "d3_test": len(d3),
        "known_t0": len(known_t0), "present_t0": len(present_t0),
        "time_test": len(set(pool) - present_t0),
    }

    train_set, d1_set, d2_set, d3_set = set(train), set(d1), set(d2), set(d3)
    report["leak_checks"] = {
        "train_core ∩ d1_test": len(train_set & d1_set),
        "train_core ∩ d3_test": len(train_set & d3_set),
        "train_core ⊆ known_t0": train_set <= known_t0,
        "train_core ∩ time_test": len(train_set & (set(pool) - present_t0)),
        "d1_test ∩ d3_test": len(d1_set & d3_set),
        "d2_test ∩ train_core (允许，PK/LK 场景)": len(d2_set & train_set),
    }

    # 证据代码分布（train_core 的 old GO 注释）
    old = common.load_json(config.UNIPROT_OLD_JSON)
    ev_counter = Counter()
    aspect_counter = Counter()
    for pid in train:
        for g in old.get(pid, {}).get("GO", {}).values():
            ev_counter[g.get("evidence", "?")] += 1
            aspect_counter[g.get("aspect", "?")] += 1
    iea = ev_counter.get("IEA", 0)
    total = sum(ev_counter.values())
    report["evidence"] = {
        "go_annotations_in_train_target": total,
        "IEA": iea, "non_IEA": total - iea,
        "IEA_ratio": round(iea / total, 4) if total else 0,
        "evidence_breakdown": dict(ev_counter.most_common(20)),
        "aspect_breakdown": dict(aspect_counter),
    }

    # entry 频率
    entry_freq = common.load_json(config.ENTRY_FREQ_JSON)
    top_k = common.load_json(config.TOP_K_ENTRIES_JSON)
    report["entries"] = {
        "distinct_entries_in_pool": len(entry_freq),
        "top_k_kept": len(top_k),
    }

    # D2 新增量
    d2_new = common.load_json(config.D2_NEW_JSON)
    n_new_go = sum(len(v["GO"]) for v in d2_new.values())
    n_new_ec = sum(len(v["EC"]) for v in d2_new.values())
    n_new_text = sum(len(v["text_fields"]) for v in d2_new.values())
    report["d2"] = {"proteins_with_new": len(d2_new),
                    "new_go_terms": n_new_go, "new_ec": n_new_ec, "new_text_fields": n_new_text}

    common.save_json(report, config.REPORT_JSON)
    print("=== 数据预处理统计报告 ===")
    for k, v in report["counts"].items():
        print(f"  {k}: {v}")
    print("leak_checks:", report["leak_checks"])
    print(f"evidence: IEA={report['evidence']['IEA']}, non_IEA={report['evidence']['non_IEA']}, "
          f"IEA_ratio={report['evidence']['IEA_ratio']:.1%}")


if __name__ == "__main__":
    main()

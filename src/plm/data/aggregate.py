"""聚合输出统一 schema：train_core（细粒度证据 + t₀ 答案）与各维度 test（ground-truth 标签）。

关键设计：
  - train_core 的 target = old release 注释（t₀ 已知，避免 D2 未来注释泄漏）
  - D1/D3 test 的 labels = current release 注释
  - D2 test 的 labels = current 注释 + "new" 新增标记（供 NK/LK/PK 评测）

用法：python -m plm.data.aggregate
"""
from __future__ import annotations

import os

from . import common, config


def _labels_from(rec: dict) -> dict:
    return {
        "GO": rec.get("GO", {}),
        "EC": rec.get("EC", []),
        "function": rec.get("function", ""),
        "catalytic_activity": rec.get("catalytic_activity", ""),
        "subcellular": rec.get("subcellular", ""),
        "pathway": rec.get("pathway", ""),
    }


def main() -> None:
    config.ensure_dirs()
    for p in [config.UNIPROT_CURRENT_JSON, config.UNIPROT_OLD_JSON,
              config.ENTRY_MAPPING_JSON, config.ENTRY_INFO_JSON,
              config.TOP_K_ENTRIES_JSON]:
        if not os.path.exists(p):
            print(f"[skip] 未找到 {p}")
            return

    current = common.load_json(config.UNIPROT_CURRENT_JSON)
    old = common.load_json(config.UNIPROT_OLD_JSON)
    p2e = common.load_json(config.ENTRY_MAPPING_JSON)
    entry_info = common.load_json(config.ENTRY_INFO_JSON)
    top_k = set(common.load_json(config.TOP_K_ENTRIES_JSON))
    lineage_map = common.load_json(config.LINEAGE_JSON)
    d2_new = common.load_json(config.D2_NEW_JSON) if os.path.exists(config.D2_NEW_JSON) else {}

    def build_entries(pid: str) -> list:
        entries = []
        for eid, locs in p2e.get(pid, {}).items():
            if eid not in top_k:
                continue
            meta = entry_info.get(eid, {})
            entries.append({
                "entry_id": eid,
                "name": meta.get("name", ""),
                "type": meta.get("type", ""),
                "description": meta.get("description", ""),
                "locations": locs,
                "go_terms": meta.get("go_terms", {}),
                "taxonomy_distribution": meta.get("taxonomy_distribution", []),
                "key_species": meta.get("key_species", []),
            })
        return entries

    def base(pid: str) -> dict:
        cur = current.get(pid, {})
        lineage = lineage_map.get(pid) or cur.get("lineage", "")
        return {
            "id": pid,
            "sequence": cur.get("sequence", ""),
            "length": cur.get("length", 0),
            "organism": cur.get("organism", ""),
            "lineage": lineage,
            "entries": build_entries(pid),
        }

    # ---- train_core：target = old 注释（t₀ 已知）----
    train_ids = common.load_json(config.SPLIT_TRAIN_CORE)
    train_records = []
    for pid in train_ids:
        r = base(pid)
        r["target"] = _labels_from(old.get(pid, {}))
        train_records.append(r)
    common.save_json(train_records, config.AGG_TRAIN_CORE)
    print(f"train_core records: {len(train_records)}")

    # ---- D1 / D3 test：labels = current 注释 ----
    for split, out in [(config.SPLIT_D1_TEST, config.AGG_D1_TEST),
                       (config.SPLIT_D3_TEST, config.AGG_D3_TEST)]:
        ids = common.load_json(split)
        records = [dict(base(pid), labels=_labels_from(current.get(pid, {}))) for pid in ids]
        common.save_json(records, out)
        print(f"{os.path.basename(out)}: {len(records)}")

    # ---- D2 test：labels = current + new 标记 ----
    d2_ids = common.load_json(config.SPLIT_D2_TEST)
    d2_records = []
    for pid in d2_ids:
        r = base(pid)
        r["labels"] = _labels_from(current.get(pid, {}))
        r["new"] = d2_new.get(pid, {"GO": [], "EC": [], "text_fields": []})
        d2_records.append(r)
    common.save_json(d2_records, config.AGG_D2_TEST)
    print(f"{os.path.basename(config.AGG_D2_TEST)}: {len(d2_records)}")


if __name__ == "__main__":
    main()

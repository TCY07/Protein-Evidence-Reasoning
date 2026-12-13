"""D2 时间划分：双 release 全字段 diff，找出 t₀ 后新增的注释（对所有标签统一）。

产出：
  data/splits/d2_test_ids.json        有新增注释的蛋白（D2 评测集）
  data/splits/d2_known_t0_ids.json    t₀ 时已知（old release 有 GO 注释）的蛋白
  data/splits/d2_present_t0_ids.json  t₀ release 中已收录（不论有无注释）的蛋白
  data/intermediate/d2_new.json       {protein: {GO:[..], EC:[..], text_fields:[..]}}

用法：python -m plm.data.split_d2
"""
from __future__ import annotations

import os

from . import common, config

TEXT_FIELDS = ["function", "catalytic_activity", "subcellular", "pathway"]


def diff_record(cur, old):
    """返回 cur 相对 old 的新增注释。cur/old 可为 None（蛋白在对应 release 不存在）。"""
    new = {"GO": [], "EC": [], "text_fields": []}
    cur_go = set(cur["GO"]) if cur else set()
    old_go = set(old["GO"]) if old else set()
    new["GO"] = sorted(cur_go - old_go)
    cur_ec = set(cur.get("EC", [])) if cur else set()
    old_ec = set(old.get("EC", [])) if old else set()
    new["EC"] = sorted(cur_ec - old_ec)
    for field in TEXT_FIELDS:
        cur_txt = (cur.get(field) or "") if cur else ""
        old_txt = (old.get(field) or "") if old else ""
        if cur_txt and cur_txt != old_txt:
            new["text_fields"].append(field)
    return new


def has_new(new) -> bool:
    return bool(new["GO"] or new["EC"] or new["text_fields"])


def main() -> None:
    config.ensure_dirs()
    if not os.path.exists(config.UNIPROT_CURRENT_JSON) or not os.path.exists(config.UNIPROT_OLD_JSON):
        print("[skip] 未找到 uniprot 解析产物，请先运行 parse_uniprot.py")
        return

    current = common.load_json(config.UNIPROT_CURRENT_JSON)
    old = common.load_json(config.UNIPROT_OLD_JSON)
    pool_ids = set(common.load_json(config.POOL_JSON)) if os.path.exists(config.POOL_JSON) else None

    d2_test, known_t0, present_t0, d2_new = [], [], [], {}
    for pid, cur in current.items():
        if pool_ids is not None and pid not in pool_ids:
            continue
        o = old.get(pid)
        new = diff_record(cur, o)
        # t₀ 时已知：old release 已有 GO 注释，train_core 的入选条件
        known_at_t0 = (o is not None) and bool(o.get("GO"))
        if known_at_t0:
            known_t0.append(pid)
        # t₀ release 中已收录：不论有无注释，评测的时间隔离划分据此取补集
        if o is not None:
            present_t0.append(pid)
        if has_new(new):
            d2_test.append(pid)
            d2_new[pid] = new

    common.save_json(d2_test, config.SPLIT_D2_TEST)
    common.save_json(known_t0, config.SPLIT_D2_KNOWN_T0)
    common.save_json(present_t0, config.SPLIT_D2_PRESENT_T0)
    common.save_json(d2_new, config.D2_NEW_JSON)
    print(f"known_at_t0: {len(known_t0)}, present_at_t0: {len(present_t0)}, "
          f"D2 test (new annotations): {len(d2_test)}")


if __name__ == "__main__":
    main()

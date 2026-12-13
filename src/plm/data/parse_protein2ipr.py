"""解析 InterPro protein2ipr.dat → 蛋白→entry 映射（带坐标，Swiss-Prot 子集）。

源文件 protein2ipr.dat.gz 为全量 UniProtKB（含 TrEMBL，约 13.3GB），格式为 tab 分隔 6 列：
  UniProtKB-AC \t InterPro_ID \t entry_name \t 来源库 \t start \t end

本脚本流式读取，用 Swiss-Prot 主 AC 集合（来自 uniprot_current.json）过滤，
产出 {ac: {entry_id: [[start, end], ...]}}（同一 entry 的多条来源库记录合并坐标）。

用法：python -m plm.data.parse_protein2ipr
"""
from __future__ import annotations

import gzip
import os

from . import common, config


def main() -> None:
    config.ensure_dirs()
    if not os.path.exists(config.PROTEIN2IPR_DAT):
        print(f"[skip] 未找到 {config.PROTEIN2IPR_DAT}，请先运行 download.py")
        return
    if not os.path.exists(config.UNIPROT_CURRENT_JSON):
        print(f"[skip] 未找到 {config.UNIPROT_CURRENT_JSON}，请先运行 parse_uniprot.py")
        return

    # 用 Swiss-Prot 主 AC 集合过滤（部分 Swiss-Prot 蛋白 AC 非 [OPQ] 开头，不能用正则）
    sp_keys = set(common.load_json(config.UNIPROT_CURRENT_JSON))
    print(f"Swiss-Prot AC 集合: {len(sp_keys)}")

    p2e: dict[str, dict[str, list[list[int]]]] = {}
    n_lines = 0
    n_kept = 0
    with gzip.open(config.PROTEIN2IPR_DAT, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            n_lines += 1
            if n_lines % 50_000_000 == 0:
                print(f"  ... {n_lines/1e6:.0f}M lines, Swiss-Prot proteins={len(p2e)}", flush=True)
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            ac, entry_id, _name, _src, start_s, end_s = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
            if ac not in sp_keys:
                continue
            try:
                loc = [int(start_s), int(end_s)]
            except ValueError:
                continue
            p2e.setdefault(ac, {}).setdefault(entry_id, []).append(loc)
            n_kept += 1

    common.save_json(p2e, config.ENTRY_MAPPING_JSON)
    print(f"parsed {n_lines} lines -> {len(p2e)} Swiss-Prot proteins, {n_kept} entry locations")


if __name__ == "__main__":
    main()

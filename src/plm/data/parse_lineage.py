"""解析 UniProt lineage TSV → {accession: lineage}（带 rank 谱系）。

源文件 lineage.tsv 来自 UniProt REST 导出（fields=accession,lineage），格式为
两列：Entry \t Taxonomic lineage，首行为表头。lineage 形如
"cellular organisms (no rank), Eukaryota (domain), ..., Chordata (phylum), ..."。

产出扁平 {accession: lineage}，供 D3 门/纲留出（split_d3）与聚合（aggregate）使用。

用法：python -m plm.data.parse_lineage
"""
from __future__ import annotations

import os

from . import common, config


def main() -> None:
    config.ensure_dirs()
    if not os.path.exists(config.LINEAGE_TSV):
        print(f"[skip] 未找到 {config.LINEAGE_TSV}，请先运行 download.py")
        return

    lineage_map: dict[str, str] = {}
    with open(config.LINEAGE_TSV, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            ac, lineage = parts[0], parts[1]
            if ac.lower() in ("entry", "accession"):
                continue  # 表头
            if ac and lineage:
                lineage_map[ac] = lineage

    common.save_json(lineage_map, config.LINEAGE_JSON)
    print(f"parsed {len(lineage_map)} proteins -> {config.LINEAGE_JSON}")


if __name__ == "__main__":
    main()

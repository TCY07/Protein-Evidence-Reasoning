"""D3 跨物种划分：按门（phylum）/纲（class）留出测试物种。

谱系来源：lineage.json 的带 rank lineage（显式 rank，如 "Chordata (phylum)"）。

产出：data/splits/d3_test_ids.json

用法：python -m plm.data.split_d3
"""
from __future__ import annotations

import os
import re
from collections import Counter

from . import common, config

RANK_PAT = re.compile(r"(.+?) \(([^)]+)\)")


def lineage_ranks(lineage: str) -> dict[str, str]:
    """'Eukaryota (domain), ..., Chordata (phylum), ...' -> {rank: name}。"""
    ranks: dict[str, str] = {}
    for token in lineage.split(","):
        m = RANK_PAT.match(token.strip())
        if m:
            ranks[m.group(2).strip()] = m.group(1).strip()
    return ranks


def protein_phylum(lineage: str) -> str:
    """取门（phylum）名，无则退化为纲（class）。"""
    if not lineage:
        return ""
    ranks = lineage_ranks(lineage)
    return ranks.get("phylum") or ranks.get("class") or ""


def main() -> None:
    config.ensure_dirs()
    if not os.path.exists(config.POOL_JSON):
        print("[skip] 未找到 pool.json，请先运行 build_pool.py")
        return

    pool_ids = common.load_json(config.POOL_JSON)
    lineage_map = common.load_json(config.LINEAGE_JSON)

    pid2phylum = {pid: protein_phylum(lineage_map.get(pid, ""))
                  for pid in pool_ids}
    freq = Counter(pid2phylum.values())
    print("phylum 分布（top 15）：")
    for phylum, cnt in freq.most_common(15):
        print(f"  {phylum or '(unknown)'}: {cnt}")

    if config.D3_HOLDOUT_PHYLA:
        holdout = set(config.D3_HOLDOUT_PHYLA)
    else:
        # 自动：留出第 2、3 大的门（保留最大门用于训练，保证训练量）
        ordered = [p for p, _ in freq.most_common()]
        holdout = set(ordered[1:1 + config.D3_AUTO_HOLDOUT_N])
    print("留出门/纲:", holdout)

    d3_test = [pid for pid in pool_ids if pid2phylum[pid] in holdout]
    common.save_json(d3_test, config.SPLIT_D3_TEST)
    print(f"D3 test proteins: {len(d3_test)} ({len(d3_test)/len(pool_ids):.1%} of pool)")


if __name__ == "__main__":
    main()

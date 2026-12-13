"""D1 序列相似度划分：MMseqs2 30% 聚类，留出整个簇作为 test（无同源泄漏）。

产出：data/splits/d1_test_ids.json

用法：python -m plm.data.split_d1
"""
from __future__ import annotations

import os
import random
from collections import defaultdict

from . import common, config


def main() -> None:
    config.ensure_dirs()
    if not os.path.exists(config.POOL_FASTA) or not os.path.exists(config.POOL_JSON):
        print("[skip] 未找到 pool 产物，请先运行 build_pool.py")
        return

    pool_ids = common.load_json(config.POOL_JSON)
    prefix = os.path.join(config.INTERMEDIATE_DIR, "d1")
    common.mmseqs_easy_cluster(config.POOL_FASTA, prefix,
                               config.D1_IDENTITY, config.D1_COVERAGE)

    # 簇归属（member → rep；singleton 自成一簇）
    assign = common.cluster_assignment(prefix + "_cluster.tsv")
    clusters: dict[str, set[str]] = defaultdict(set)
    for pid in pool_ids:
        clusters[assign.get(pid, pid)].add(pid)

    # 随机打散簇，留出整个簇直到达到 D1_TEST_FRACTION
    rng = random.Random(config.SEED)
    reps = list(clusters.keys())
    rng.shuffle(reps)
    target = int(len(pool_ids) * config.D1_TEST_FRACTION)
    held = 0
    test_ids: list[str] = []
    for rep in reps:
        if held >= target:
            break
        members = clusters[rep]
        test_ids.extend(members)
        held += len(members)

    common.save_json(test_ids, config.SPLIT_D1_TEST)
    print(f"total clusters: {len(clusters)}, D1 test proteins: {len(test_ids)} "
          f"({len(test_ids)/len(pool_ids):.1%} of pool)")


if __name__ == "__main__":
    main()

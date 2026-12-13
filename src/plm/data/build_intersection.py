"""交集构造：train_core = pool ∩ (t₀ 已知) − D1.test − D3.test。

train_core 需同时满足：
  D1 约束：不在 D1 留出簇（无同源泄漏）
  D2 约束：t₀ 时已知（old release 有 GO 注释）
  D3 约束：不在留出门/纲

若 eligible 超过目标（2–3 万），按 SEED 下采样到 TRAIN_CORE_TARGET。

用法：python -m plm.data.build_intersection
"""
from __future__ import annotations

import os
import random

from . import common, config


def main() -> None:
    config.ensure_dirs()
    for p in [config.POOL_JSON, config.SPLIT_D1_TEST,
              config.SPLIT_D2_KNOWN_T0, config.SPLIT_D3_TEST]:
        if not os.path.exists(p):
            print(f"[skip] 未找到 {p}，请先运行对应划分脚本")
            return

    pool = common.load_json(config.POOL_JSON)
    d1_test = set(common.load_json(config.SPLIT_D1_TEST))
    d3_test = set(common.load_json(config.SPLIT_D3_TEST))
    known_t0 = set(common.load_json(config.SPLIT_D2_KNOWN_T0))

    eligible = [pid for pid in pool
                if pid in known_t0 and pid not in d1_test and pid not in d3_test]
    print(f"pool={len(pool)}, d1_test={len(d1_test)}, d3_test={len(d3_test)}, "
          f"known_t0={len(known_t0)}")
    print(f"train_core eligible: {len(eligible)}")

    if len(eligible) > config.TRAIN_CORE_TARGET:
        rng = random.Random(config.SEED)
        eligible = rng.sample(eligible, config.TRAIN_CORE_TARGET)
        print(f"downsampled to {len(eligible)} (target {config.TRAIN_CORE_TARGET})")

    common.save_json(eligible, config.SPLIT_TRAIN_CORE)
    print(f"train_core final: {len(eligible)}")


if __name__ == "__main__":
    main()

"""退化基线探针：定位类任务上，模型是否真的优于"无脑答整条链"。

Stage3 的目标是让模型学会**细粒度定位**。reward 曲线上升不足以证明这一点——残基并集口径下
"报一个覆盖整条链的大区间"本就能拿到不低的分数。故本探针把两个数并排算出来：

    模型答案段的 IoU          与        直接答 1..L 的 IoU

**判据：模型必须显著高于退化基线**，否则说明 reward 没有教会定位（无论 loss 多好看）。
判定口径与训练侧完全一致（同一个 `correctness.localization_probe`）。

本脚本是这三个数的唯一来源：它们只在部分样本上成立，不适合用 TRL 的 `log_metric` 上报
（会让各 rank 的 key 集合不一致、集合通信错位）。
归因靠 completions 表里的 ``protein_id`` / ``task`` / ``given_entry`` 三列——这三列由 reward
函数的 ``log_extra`` 落盘，因此表本身自描述。若表里没有这三列（旧版本训练留下的产物），
脚本会明确报错而不是猜。

用法：
    python scripts/eval/probe_localization.py                        # 默认读 models/stage3/completions
    python scripts/eval/probe_localization.py --completions <目录>
    python scripts/eval/probe_localization.py --dump                 # 逐条列出，便于人工核看

产物仅在标准输出，不写文件。
"""
from __future__ import annotations

import argparse
import collections
import glob
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from plm.reward import GroundTruthIndex, parsers                        # noqa: E402
from plm.reward.correctness import localization_probe                   # noqa: E402

KEY_COLUMNS = ("protein_id", "task", "given_entry")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--completions", default="models/stage3/completions")
    ap.add_argument("--data", default="data/rl_data")
    ap.add_argument("--dump", action="store_true", help="逐条打印，便于人工核看")
    args = ap.parse_args()

    try:
        import pandas as pd
    except ImportError:
        print("需要 pandas 读 parquet（PLM 环境已含）", file=sys.stderr)
        return 1

    gt = GroundTruthIndex(os.path.join(args.data, "gt_index.jsonl"))

    files = sorted(glob.glob(os.path.join(args.completions, "*.parquet")))
    if not files:
        print(f"未找到 completion parquet：{args.completions}", file=sys.stderr)
        return 1

    buckets: dict[tuple[str, int], list[tuple[float, float, bool]]] = collections.defaultdict(list)
    for path in files:
        df = pd.read_parquet(path)
        missing = [c for c in KEY_COLUMNS if c not in df.columns]
        if missing:
            print(f"{path} 缺少 {missing}：该产物由未落 log_extra 的旧版本训练写出，"
                  f"completions 表无法回溯样本，本脚本不做猜测", file=sys.stderr)
            return 1
        for _, row in df.iterrows():
            probe = localization_probe(row["completion"], gt.get(row["protein_id"]),
                                      row["task"], row["given_entry"])
            if probe is None:
                continue
            buckets[(row["task"], int(row["step"]))].append(
                (probe[0], probe[1], not parsers.well_formed(row["completion"])))

    print("定位类任务的退化基线对比（残基级 IoU；基线 = 无脑答 1..L）")
    print(f"{'step':>5s} {'task':14s} {'n':>4s} {'模型':>7s} {'基线':>7s} {'差值':>7s} "
          f"{'模型>基线':>10s} {'畸形':>5s} {'判定':>6s}")
    verdict_by_task: dict[str, list[float]] = collections.defaultdict(list)
    for (task, step), rows in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        model = st.mean(r[0] for r in rows)
        naive = st.mean(r[1] for r in rows)
        wins = sum(1 for r in rows if r[0] > r[1] + 1e-9)
        malformed = sum(1 for r in rows if r[2])
        verdict = "OK" if model > naive else "未学到"
        verdict_by_task[task].append(model - naive)
        print(f"{step:5d} {task:14s} {len(rows):4d} {model:7.3f} {naive:7.3f} "
              f"{model - naive:+7.3f} {wins:6d}/{len(rows):<3d} {malformed:5d} {verdict:>6s}")
        if args.dump:
            for r in rows:
                print(f"        model={r[0]:.3f} naive={r[1]:.3f}{'  [畸形]' if r[2] else ''}")

    print()
    if not verdict_by_task:
        print("没有可判定的定位类 completion——检查 --completions 与 --data 是否对得上")
        return 1
    for task, diffs in verdict_by_task.items():
        mean_diff = st.mean(diffs)
        print(f"{task:14s} 平均超出基线 {mean_diff:+.3f}"
              f"  {'→ 定位在学习' if mean_diff > 0 else '→ !!! 模型不优于退化基线，reward 未教会定位'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

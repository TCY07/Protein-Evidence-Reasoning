"""Stage3 (GRPO) 的 reward：逐任务比对答案段的结论与该蛋白的参照集合。

参照集合来自 `GroundTruthIndex`（只含 `entries` 与 `sequence` 派生量，不含蛋白级标注）。
训练入口在 `plm.train.train_grpo`。
"""
from plm.reward import citations, correctness, parsers
from plm.reward.gt_index import GtEntry, GtProtein, GroundTruthIndex

__all__ = [
    "GroundTruthIndex",
    "GtEntry",
    "GtProtein",
    "citations",
    "correctness",
    "parsers",
]

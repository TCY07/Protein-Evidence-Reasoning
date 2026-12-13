"""ESM-2 baseline 与评测框架之间的契约层。

训练标签与评测真值都经「任务构建器」推导，与 LLM 侧共用同一份 label 语义（含
EC 首位跨类丢弃、多定位丢弃等过滤规则），保证两侧可逐条对齐比较。
"""

import os

from plm.data import config
from plm.eval.generalization.runner import iter_json_array
from plm.eval.generalization.tasks import BUILD_TASKS, TASKS
from plm.eval.generalization.tasks.catalytic import build_catalytic_samples
from plm.eval.generalization.tasks.ec import build_ec_samples
from plm.eval.generalization.tasks.subcellular import build_subcellular_samples

# 结果文件名前缀与评分口径：与 metrics.load_results 的 glob/filter 约定一致
MODEL_NAME = "ESM2"
SCORING = "classify"

# 分类头 checkpoint 的输出根目录
OUTPUT_DIR = os.path.join(config.MODEL_DIR, "esm2_baseline")

# 细粒度任务 → 构建域（构建域决定样本文件名与构建器）
GROUP_BY_TASK: dict[str, str] = {
    task: group for group, tasks in BUILD_TASKS.items() for task in tasks
}

_BUILDERS = {
    "ec": build_ec_samples,
    "sub": build_subcellular_samples,
    "catalytic": build_catalytic_samples,
}

# 验证集比例（按蛋白 id 哈希确定性划分）
VAL_PERMILLE = 100


def supportable_tasks() -> tuple[str, ...]:
    """本 baseline 可训练的任务：答案为有限类，且构建器只需单条 record。"""
    return tuple(_BUILDERS)


def classes_for_task(task: str) -> list[str]:
    """任务的类别表。唯一来源是评测框架的注册表，与 LLM 侧同类同序。"""
    return list(TASKS[task].classes)


def group_for_task(task: str) -> str:
    """细粒度任务所属的构建域。"""
    return GROUP_BY_TASK[task]


def as_eval_record(record: dict) -> dict:
    """把聚合记录的标注字段统一到 `labels`。

    train_core 的标注在 `target` 下（t0 快照，避免未来注释泄漏），测试集在 `labels`
    下（当前 release）。任务构建器只读 `labels`，故训练前须做此别名，否则静默得到空标签。
    """
    return {**record, "labels": record.get("target") or record.get("labels") or {}}


def task_samples(record: dict, task: str) -> list:
    """该 record 在指定任务上的全部样本（只用到 sequence 与 label）。"""
    return [s for s in _BUILDERS[task](as_eval_record(record)) if s.task == task]


def iter_records(path: str):
    """流式迭代聚合产物：最大数 GB，不能整体载入内存。"""
    yield from iter_json_array(path)


def samples_path(out_dir: str, group: str, division: str, seed: int) -> str:
    """评测样本文件路径，与 runner.samples_path 同构。"""
    return os.path.join(out_dir, f"samples_{group}_{division}_seed{seed}.jsonl")


def result_path(out_dir: str, task: str, division: str, seed: int, shard_idx: int) -> str:
    """结果文件路径，须能被 metrics.load_results 的 glob/filter 命中。"""
    return os.path.join(
        out_dir,
        f"results_{MODEL_NAME}_{task}_{division}_seed{seed}_{SCORING}_shard{shard_idx}.jsonl",
    )

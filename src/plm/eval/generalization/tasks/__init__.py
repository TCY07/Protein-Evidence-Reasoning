"""任务层：把测试记录转成评测样本，并声明每个任务的评测规格。

一个构建域扫描一次聚合产物即可产出若干细粒度任务：`go` 产出 go_mf/go_bp/go_cc，
`sub` 产出 sub。执行层与指标层都按细粒度任务名分派。
"""

import random
from dataclasses import dataclass
from typing import Callable

from plm.eval.generalization.schema import Sample
from plm.eval.generalization.tasks.catalytic import build_catalytic_samples
from plm.eval.generalization.tasks.ec import EC_CLASSES, build_ec_samples, parse_ec
from plm.eval.generalization.tasks.function import build_function_samples
from plm.eval.generalization.tasks.go import ASPECTS, build_go_samples
from plm.eval.generalization.tasks.localization import (
    SUBCELLULAR_CLASSES,
    parse_localization,
)
from plm.eval.generalization.tasks.subcellular import build_subcellular_samples
from plm.reward.parsers import extract_yesno, split_think_answer

# 首 token 口径下二分类任务的候选答案（首个为正类）
YES_NO_CLASSES = ("Yes", "No")

# 构建域 → 该域产出的细粒度任务
BUILD_TASKS: dict[str, tuple[str, ...]] = {
    "go": tuple(f"go_{key}" for key in ASPECTS),
    "sub": ("sub",),
    "catalytic": ("catalytic",),
    "function": ("function",),
    "ec": ("ec",),
}


def parse_yesno(text: str) -> str | None:
    """解析 Yes/No 判定，只认 think 块之后的内容；无 think 块时整段即答案。"""
    think, answer = split_think_answer(text)
    if think and not answer:
        return None  # think 未闭合，模型尚未给出答案
    return extract_yesno(answer) or extract_yesno(text)


def _parse_text(text: str) -> str | None:
    """生成任务：think 段之后的内容即答案。"""
    think, answer = split_think_answer(text)
    if think and not answer:
        return None
    return answer.strip() or None


def _after_think(parse: Callable[[str], str | None]) -> Callable[[str], str | None]:
    """把解析限定在 think 段之后；think 段内的推演不是作答。"""

    def wrapped(text: str) -> str | None:
        think, answer = split_think_answer(text)
        if think and not answer:
            return None
        return parse(answer)

    return wrapped


@dataclass(frozen=True)
class TaskSpec:
    """一个任务的评测规格：类别空间、答案引导前缀与解析函数。"""

    name: str
    kind: str                              # binary | multiclass | generation
    classes: tuple[str, ...] = ()          # 有限类任务的答案集合；生成任务为空
    lead_in: str = ""                      # 首 token 口径下答案位置前的引导前缀
    parse: Callable[[str], str | None] = _parse_text


# 细粒度任务注册表。指标由 metrics.py 按 kind 分派：二分类报 micro-F1（即 accuracy）
# 与 macro-F1，多分类报 macro-F1，生成任务报 BLEU。
TASKS: dict[str, TaskSpec] = {
    **{
        f"go_{key}": TaskSpec(f"go_{key}", "binary", YES_NO_CLASSES, parse=parse_yesno)
        for key in ASPECTS
    },
    "sub": TaskSpec(
        "sub",
        "multiclass",
        SUBCELLULAR_CLASSES,
        lead_in="The most likely subcellular localization of this protein is the",
        parse=_after_think(parse_localization),
    ),
    "catalytic": TaskSpec("catalytic", "binary", YES_NO_CLASSES, parse=parse_yesno),
    "function": TaskSpec("function", "generation", parse=_parse_text),
    "ec": TaskSpec(
        "ec",
        "multiclass",
        EC_CLASSES,
        lead_in="The enzyme class of this protein is",
        parse=_after_think(parse_ec),
    ),
}


def build_samples_for(
    group: str,
    record: dict,
    rng: random.Random,
    aspects: tuple[str, ...] = ASPECTS,
    n_pos: int = 1,
    n_neg: int = 1,
) -> list[Sample]:
    """按构建域构造一个蛋白上的全部评测样本；无适用命题时返回空列表。

    任务模块只负责命题与真值，评测面（kind / classes / lead_in）在此按注册表统一补全。
    """
    if group == "go":
        samples = build_go_samples(record, aspects, rng, n_pos, n_neg)
    elif group == "sub":
        samples = build_subcellular_samples(record)
    elif group == "catalytic":
        samples = build_catalytic_samples(record)
    elif group == "function":
        samples = build_function_samples(record)
    elif group == "ec":
        samples = build_ec_samples(record)
    else:
        raise ValueError(f"未知构建域：{group}")

    for sample in samples:
        task = TASKS[sample.task]
        sample.kind = task.kind
        sample.classes = list(task.classes)
        sample.lead_in = task.lead_in
    return samples

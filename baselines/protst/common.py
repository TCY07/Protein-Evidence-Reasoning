"""ProtST baseline 与评测框架之间的契约层。

训练标签与评测真值都经「任务构建器」推导，与 LLM 侧共用同一份 label 语义（含 EC 首位跨类
丢弃、多定位丢弃等过滤规则），保证两侧可逐条对齐比较。

ProtST 对每个 (蛋白, 候选文本) 对打一个匹配分。GO 的命题自带一个候选文本（该 GO 术语名），
按阈值判 Yes/No；其余有限类任务用任务自身的类别名作候选，取分最高者。
"""

import hashlib
import os

from plm.data import config
from plm.eval.generalization.runner import iter_json_array
from plm.eval.generalization.tasks import BUILD_TASKS, TASKS
from plm.eval.generalization.tasks.catalytic import build_catalytic_samples
from plm.eval.generalization.tasks.ec import build_ec_samples
from plm.eval.generalization.tasks.subcellular import build_subcellular_samples

# 结果文件名前缀与评分口径：与 metrics.load_results 的 glob/filter 约定一致
MODEL_NAME = "ProtST"
SCORING = "classify"

# 匹配头 checkpoint 与 embedding 缓存的输出根目录
OUTPUT_DIR = os.path.join(config.MODEL_DIR, "protst_baseline")
EMBED_CACHE = os.path.join(OUTPUT_DIR, "embed_cache.pt")

# 权重路径：ProtST 预训练权重、其蛋白侧底座 ESM-2-650M、文本侧底座 PubMedBERT
PROTST_CKPT = os.path.join(config.MODEL_DIR, "protst_esm2.pth")
ESM2_650M_CKPT = os.path.join(config.MODEL_DIR, "esm2_weights", "esm2_t33_650M_UR50D.pt")
_PUBMEDBERT_GLOB = os.path.join(
    os.path.expanduser("~"),
    ".cache/huggingface/hub/models--microsoft--BiomedNLP-PubMedBERT-base-uncased-abstract/snapshots",
)

# GO 三个 aspect 各自是一个任务，均由框架的 go 构建域产出
GO_ASPECTS = ("bp", "mf", "cc")
GO_TASKS = tuple(f"go_{aspect}" for aspect in GO_ASPECTS)

# 催化活性没有天然的候选文本，用两条对举陈述作候选；顺序与 TASKS["catalytic"].classes 的
# ("Yes", "No") 对齐。
CATALYTIC_TEXTS = (
    "This protein has catalytic activity",
    "This protein has no catalytic activity",
)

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

TRAINABLE_TASKS = GO_TASKS + ("sub", "catalytic", "ec")


def supportable_tasks() -> tuple[str, ...]:
    """本 baseline 可训练的任务。"""
    return TRAINABLE_TASKS


def classes_for_task(task: str) -> list[str]:
    """任务的类别表。唯一来源是评测框架的注册表，与 LLM 侧同类同序。"""
    return list(TASKS[task].classes)


def group_for_task(task: str) -> str:
    """细粒度任务所属的构建域。"""
    return GROUP_BY_TASK[task]


def classifier_path(task: str) -> str:
    """某任务的匹配头 checkpoint 路径。"""
    return os.path.join(OUTPUT_DIR, f"{task}_classifier.pt")


def text_model_dir() -> str:
    """PubMedBERT 本地目录；环境变量 PROTST_TEXT_MODEL 优先，否则取 HF 缓存快照。"""
    override = os.environ.get("PROTST_TEXT_MODEL")
    if override:
        return override
    snapshots = sorted(
        (os.path.join(_PUBMEDBERT_GLOB, name) for name in os.listdir(_PUBMEDBERT_GLOB)),
        key=os.path.getmtime,
    )
    if not snapshots:
        raise FileNotFoundError(f"HF 缓存里没有 PubMedBERT 快照：{_PUBMEDBERT_GLOB}")
    return snapshots[-1]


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


def is_val(protein_id: str) -> bool:
    """按蛋白 id 哈希确定性划分验证集（同一蛋白每次都落在同一侧）。"""
    digest = hashlib.md5(protein_id.encode()).hexdigest()
    return int(digest[:8], 16) % 1000 < VAL_PERMILLE


def is_threshold(task: str) -> bool:
    """该任务的判分方式：GO 一条命题只有一个候选文本，按阈值判 Yes/No。"""
    return task in GO_TASKS


def pair_texts(task: str, sample: dict) -> list[str]:
    """该样本要打分的候选文本，顺序与 `sample["classes"]` 对齐。"""
    if task in GO_TASKS:
        return [sample["term"]]
    if task == "catalytic":
        return list(CATALYTIC_TEXTS)
    return list(sample["classes"])


def decide(task: str, classes: list[str], scores: list[float]) -> str:
    """由候选文本的匹配概率得出答案。

    阈值口径下第一个候选为命题本身，概率过半即认作正类（classes[0]）。
    """
    if is_threshold(task):
        return classes[0] if scores[0] >= 0.5 else classes[1]
    return classes[max(range(len(scores)), key=lambda i: scores[i])]


def samples_path(out_dir: str, group: str, division: str, seed: int) -> str:
    """评测样本文件路径，与 runner.samples_path 同构。"""
    return os.path.join(out_dir, f"samples_{group}_{division}_seed{seed}.jsonl")


def result_path(out_dir: str, task: str, division: str, seed: int, shard_idx: int) -> str:
    """结果文件路径，须能被 metrics.load_results 的 glob/filter 命中。

    `task` uses the build-domain name (`go` for GO tasks, `sub` for localization), matching the LLM result files.
    """
    return os.path.join(
        out_dir,
        f"results_{MODEL_NAME}_{task}_{division}_seed{seed}_{SCORING}_shard{shard_idx}.jsonl",
    )

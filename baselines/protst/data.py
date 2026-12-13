"""训练配对构造与 embedding 缓存。

配对即 (蛋白, 候选文本) 及其是否匹配：GO 用蛋白自身 entry 里的术语作正例、同 aspect 的
sibling 术语作负例；有限类任务用真实类别名作正例、其余类别名作负例；催化活性用两条对举
陈述互为正负。负例构造与评测侧样本同源，保证训练与评测的判定语义一致。
"""

import os

import torch

from plm.train_data.common import rng_for
from plm.train_data.questions import (
    DISTRACTOR_TERMS,
    _sibling_distractors,
    extract_entry_go_terms,
)

from baselines.protst import common

# 每个正例配几个负例（GO 恒为 1:1），催化活性的两个候选文本天然互为正负
N_NEGATIVES_BY_TASK = {"sub": 2, "ec": 2}

# 每个蛋白取多少个 GO 正例（一个蛋白可带多个该 aspect 的术语）
DEFAULT_POS_CAP = 10


def _go_pairs(record: dict, aspect: str, rng, pos_cap: int) -> list[tuple[str, str, int]]:
    """GO 配对：正例取该蛋白 entry 里该 aspect 的术语，负例取同 aspect 的 sibling。"""
    terms = extract_entry_go_terms(record)
    if not terms:
        return []
    have_names = {name for _, _, name in terms}

    positives: list[tuple[str, str]] = []
    seen: set[str] = set()
    for term_aspect, go_id, name in terms:
        if term_aspect == aspect and name not in seen:
            seen.add(name)
            positives.append((go_id, name))

    protein_id = record.get("id", "")
    pairs: list[tuple[str, str, int]] = []
    for go_id, name in positives[:pos_cap]:
        pairs.append((protein_id, name, 1))
        negatives = [n for n in _sibling_distractors(go_id) if n not in have_names]
        if not negatives:
            negatives = [n for n in DISTRACTOR_TERMS.get(aspect, []) if n not in have_names]
        if negatives:
            pairs.append((protein_id, rng.choice(negatives), 0))
    return pairs


def _class_pairs(record: dict, task: str, rng, n_negatives: int) -> list[tuple[str, str, int]]:
    """有限类任务配对：正例为真实类别名，负例为其它的类别名。"""
    samples = common.task_samples(record, task)
    if not samples:
        return []
    sample = samples[0]
    classes = common.classes_for_task(task)
    others = [name for name in classes if name != sample.label]
    pairs = [(sample.protein_id, sample.label, 1)]
    for text in rng.sample(others, min(n_negatives, len(others))):
        pairs.append((sample.protein_id, text, 0))
    return pairs


def _catalytic_pairs(record: dict, rng) -> list[tuple[str, str, int]]:
    """催化活性配对：两条对举陈述各成一条，真值决定哪条是正例。"""
    samples = common.task_samples(record, "catalytic")
    if not samples:
        return []
    sample = samples[0]
    positive = 0 if sample.label == "Yes" else 1
    return [
        (sample.protein_id, text, 1 if index == positive else 0)
        for index, text in enumerate(common.CATALYTIC_TEXTS)
    ]


def record_pairs(
    record: dict, task: str, rng, pos_cap: int = DEFAULT_POS_CAP
) -> list[tuple[str, str, int]]:
    """一个蛋白在指定任务上的全部训练配对。"""
    if task in common.GO_TASKS:
        return _go_pairs(record, task.removeprefix("go_"), rng, pos_cap)
    if task == "catalytic":
        return _catalytic_pairs(record, rng)
    return _class_pairs(record, task, rng, N_NEGATIVES_BY_TASK[task])


def collect_pairs(
    train_json: str, task: str, max_examples: int | None = None, pos_cap: int = DEFAULT_POS_CAP
) -> tuple[list[tuple[str, str, int]], dict[str, str]]:
    """流式扫训练聚合产物，返回 (配对列表, 蛋白 id → 序列)。

    max_examples 限制的是产出过配对的蛋白数（试跑用），不是配对数。
    """
    items: list[tuple[str, str, int]] = []
    sequences: dict[str, str] = {}
    for record in common.iter_records(train_json):
        if max_examples and len(sequences) >= max_examples:
            break
        protein_id = record.get("id", "")
        pairs = record_pairs(record, task, rng_for(f"{task}:{protein_id}"), pos_cap)
        if not pairs:
            continue
        sequences.setdefault(protein_id, record.get("sequence", ""))
        items.extend(pairs)
    return items, sequences


# ---------------------------------------------------------------------------
# embedding 缓存
# ---------------------------------------------------------------------------

def load_cache(path: str) -> dict[str, dict[str, torch.Tensor]]:
    """读入增量缓存；文件不存在时返回空缓存。"""
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=False)
    return {"protein": {}, "text": {}}


def ensure_proteins(encoder, cache: dict, sequences: dict[str, str], path: str,
                    batch_size: int = 16, chunk: int = 5000) -> None:
    """把缓存里缺失的蛋白编码补上并落盘。

    编码很慢（全量数万条需数十分钟），故分块进行并逐块落盘：中断后重启不必重头再来。
    """
    missing = [pid for pid in sequences if pid not in cache["protein"]]
    if not missing:
        return
    print(f"[embed] 编码 {len(missing)} 条新蛋白 ...", flush=True)
    for start in range(0, len(missing), chunk):
        block = missing[start:start + chunk]
        features = encoder.encode_proteins([sequences[pid] for pid in block], batch_size=batch_size)
        for pid, feature in zip(block, features):
            cache["protein"][pid] = feature
        _save(cache, path)
        print(f"[embed] 蛋白 {min(start + chunk, len(missing))}/{len(missing)}", flush=True)


def ensure_texts(encoder, cache: dict, texts: set[str], path: str,
                 batch_size: int = 128) -> None:
    """把缓存里缺失的文本编码补上并落盘。"""
    missing = sorted(texts - cache["text"].keys())
    if not missing:
        return
    print(f"[embed] 编码 {len(missing)} 条新文本 ...", flush=True)
    features = encoder.encode_texts(missing, batch_size=batch_size)
    for text, feature in zip(missing, features):
        cache["text"][text] = feature
    _save(cache, path)


def _save(cache: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(cache, path)


def build_tables(cache: dict, items: list[tuple[str, str, int]]):
    """把该任务的配对涉及的 embedding 堆成张量，并给出 id/文本 → 行号 的索引。"""
    protein_ids = sorted({protein_id for protein_id, _, _ in items})
    texts = sorted({text for _, text, _ in items})
    protein_index = {pid: i for i, pid in enumerate(protein_ids)}
    text_index = {text: i for i, text in enumerate(texts)}
    protein_emb = torch.stack([cache["protein"][pid] for pid in protein_ids])
    text_emb = torch.stack([cache["text"][text] for text in texts])
    return protein_index, text_index, protein_emb, text_emb

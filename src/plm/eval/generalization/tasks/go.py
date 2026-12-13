"""GO yes/no 任务：把测试蛋白转成一组判定评测样本。

命题取自测试蛋白在 t1 新增的蛋白级注释（`new.GO`）；prompt 模板复用训练侧
`questions.JUDGEMENT_TEMPLATES`，使评测输入与 Stage2 训练分布逐字一致。
负例取同 aspect 的 sibling 干扰项，与训练时的负例构造同源。
"""

import random

from plm.eval.generalization.schema import Sample
from plm.train_data.questions import JUDGEMENT_TEMPLATES, _load_go_index

ASPECTS = ("mf", "bp", "cc")

# GO 本体 aspect 单字母 → 模板键
_ASPECT_TO_KEY = {"F": "mf", "P": "bp", "C": "cc"}


def _sibling_terms(go_id: str, idx: dict) -> list[tuple[str, str]]:
    """返回 go_id 的 sibling (go_id, 术语名) 列表：同一父项、同 aspect、排除自身。

    与训练侧 `questions._sibling_distractors` 同源，区别是保留 GO id 供结果追溯。
    """
    parents = idx["parents"].get(go_id, [])
    aspect = idx["aspect"].get(go_id, "")
    sib_ids: set[str] = set()
    for parent in parents:
        for child in idx["children"].get(parent, []):
            if child != go_id and idx["aspect"].get(child) == aspect:
                sib_ids.add(child)
    return [(gid, idx["names"][gid]) for gid in sorted(sib_ids) if idx["names"].get(gid)]


def _term_name(go_id: str, labels_go: dict, idx: dict) -> str:
    """取术语名：优先用该蛋白注释里的写法，缺失时回落到 GO 本体索引。"""
    annotated = labels_go.get(go_id) or {}
    return annotated.get("term") or idx["names"].get(go_id, "")


def build_go_samples(
    record: dict,
    aspects: tuple[str, ...] = ASPECTS,
    rng: random.Random = random,
    n_pos: int = 1,
    n_neg: int = 1,
) -> list[Sample]:
    """为一个蛋白构造 GO yes/no 评测样本：每个目标 aspect 取 n_pos 正例 + n_neg 负例。

    正例取自 `new.GO`（t1 新增注释）；负例取自同 aspect 的 sibling，且必须是该
    蛋白自身的 GO 注释里没有的术语。某 aspect 无新增注释或无可用 sibling 时跳过。
    """
    new_go = (record.get("new") or {}).get("GO") or []
    if not new_go:
        return []

    labels_go = (record.get("labels") or {}).get("GO") or {}
    have_names = {v.get("term") for v in labels_go.values() if v.get("term")}
    idx = _load_go_index()

    by_aspect: dict[str, list[str]] = {}
    for go_id in new_go:
        key = _ASPECT_TO_KEY.get(idx["aspect"].get(go_id, ""))
        if key:
            by_aspect.setdefault(key, []).append(go_id)

    samples: list[Sample] = []
    protein_id = record.get("id", "")
    sequence = record.get("sequence", "")
    for key in aspects:
        candidates = by_aspect.get(key) or []
        if not candidates:
            continue
        for go_id in rng.sample(candidates, min(n_pos, len(candidates))):
            term = _term_name(go_id, labels_go, idx)
            samples.append(
                Sample(
                    protein_id=protein_id,
                    sequence=sequence,
                    task=f"go_{key}",
                    term=term,
                    term_go_id=go_id,
                    label="Yes",
                    question=JUDGEMENT_TEMPLATES[key].format(term=term),
                )
            )
            negatives = [
                (gid, name) for gid, name in _sibling_terms(go_id, idx) if name not in have_names
            ]
            for neg_id, neg_name in rng.sample(negatives, min(n_neg, len(negatives))):
                samples.append(
                    Sample(
                        protein_id=protein_id,
                        sequence=sequence,
                        task=f"go_{key}",
                        term=neg_name,
                        term_go_id=neg_id,
                        label="No",
                        question=JUDGEMENT_TEMPLATES[key].format(term=neg_name),
                    )
                )
    return samples

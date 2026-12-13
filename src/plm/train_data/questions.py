"""手写问题模板库（蒸馏 step1 QA 用；属性针对性开放 + 判断 + 选择 + 宽泛开放）。

问题只针对「能从序列 + entry 推理得出」的蛋白属性；不含蛋白名 / ID / 发现时间等
无法从证据推出的信息。

判断/选择题的答案短且可验证（Yes/No 或选项字母），便于后续 RL/评测阶段设计 reward。
- 判断题：命题正负例各半——正例取自 entry 真实 GO term（答案 Yes），负例取自同 aspect 的
  sibling 术语（该蛋白没有，答案 No），避免模型学成「恒答 Yes」。
- 选择题：正确项来自 entry 的 GO term，干扰项优先取 GO 本体 sibling（易混淆负例），不足退回
  固定池；正确项位置随机分布（A/B/C/D 各 ~25%），并记录正确字母。
"""
from __future__ import annotations

import json
import os

from plm.data import config

# 属性针对性开放问题（六类推理目标 → 问题模板）。
ATTRIBUTE_QUESTIONS: dict[str, list[str]] = {
    "go_mf": [
        "What molecular function does this protein perform?",
        "Which molecular activity is this protein most likely to exhibit?",
    ],
    "go_bp": [
        "Which biological process is this protein involved in?",
    ],
    "go_cc": [
        "Where is this protein localized within the cell?",
    ],
    "function": [
        "Describe the function of this protein.",
    ],
    "ec": [
        "What enzymatic activity (EC number) does this protein catalyze?",
    ],
    "catalytic_activity": [
        "Describe the catalytic activity of this protein.",
    ],
    "subcellular": [
        "What is the subcellular localization of this protein?",
    ],
    "pathway": [
        "Which metabolic pathway(s) is this protein involved in?",
    ],
}

# 宽泛开放式问题（不针对具体属性）。
OPEN_QUESTIONS: list[str] = [
    "Analyze this protein. What information can you infer from its sequence?",
    "Based on the amino acid sequence, what can you tell about this protein's function, activity, and cellular role?",
    "Examine this protein sequence and summarize what you can deduce about the protein.",
]

# 判断题模板（命题用 {term} 实例化）。
JUDGEMENT_TEMPLATES: dict[str, str] = {
    "mf": 'Based on its sequence, does this protein exhibit "{term}" activity? Answer only Yes or No.',
    "bp": 'Based on its sequence, is this protein involved in "{term}"? Answer only Yes or No.',
    "cc": 'Based on its sequence, is this protein localized to the "{term}"? Answer only Yes or No.',
}

# 选择题模板（4 选 1，正确项来自 entry 的 GO term）。
CHOICE_TEMPLATES: dict[str, str] = {
    "mf": ("Which molecular function is most likely associated with this protein?\n"
           "A) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer only the letter."),
    "bp": ("Which biological process is this protein most likely involved in?\n"
           "A) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer only the letter."),
    "cc": ("Where is this protein most likely localized?\n"
           "A) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer only the letter."),
}

# 选择题干扰项兜底池（按 aspect 分类，仅在 GO 本体 sibling 不足时使用）。
DISTRACTOR_TERMS: dict[str, list[str]] = {
    "mf": ["transporter activity", "DNA binding", "RNA binding", "oxidoreductase activity",
           "structural constituent of ribosome", "ion channel activity", "helicase activity"],
    "bp": ["signal transduction", "cell adhesion", "protein phosphorylation",
           "carbohydrate metabolic process", "translation", "DNA replication"],
    "cc": ["nucleus", "mitochondrion", "plasma membrane", "cytoplasm",
           "endoplasmic reticulum", "Golgi apparatus", "ribosome"],
}

_ASPECT_TO_CAT = {
    "mf": "molecular_function",
    "bp": "biological_process",
    "cc": "cellular_component",
}

# ---------------------------------------------------------------------------
# GO 本体索引（懒加载，构建 parent→children 反向索引用于取 sibling 干扰项）
# ---------------------------------------------------------------------------
_GO_INDEX: dict | None = None


def _load_go_index() -> dict:
    """懒加载 go_terms.json，构建 id→(name,aspect,parents) 与 parent→children。"""
    global _GO_INDEX
    if _GO_INDEX is not None:
        return _GO_INDEX
    terms: dict = {}
    if os.path.exists(config.GO_TERMS_JSON):
        with open(config.GO_TERMS_JSON, encoding="utf-8") as f:
            terms = json.load(f)
    names: dict[str, str] = {}
    aspect: dict[str, str] = {}
    parents: dict[str, list[str]] = {}
    children: dict[str, list[str]] = {}
    for tid, t in terms.items():
        names[tid] = t.get("name", "")
        aspect[tid] = t.get("aspect", "")
        ps = t.get("is_a", [])
        parents[tid] = ps
        for p in ps:
            children.setdefault(p, []).append(tid)
    _GO_INDEX = {"names": names, "aspect": aspect, "parents": parents, "children": children}
    return _GO_INDEX


def sibling_go_ids(go_id: str) -> list[str]:
    """返回 go_id 的 sibling（同一父项、同 aspect）GO 编号列表，用作易混淆的近义术语。"""
    idx = _load_go_index()
    ps = idx["parents"].get(go_id, [])
    if not ps:
        return []
    aspect = idx["aspect"].get(go_id, "")
    sib_ids: set[str] = set()
    for p in ps:
        for c in idx["children"].get(p, []):
            if c != go_id and idx["aspect"].get(c) == aspect:
                sib_ids.add(c)
    return sorted(sib_ids)


def go_term_aspect(go_id: str) -> str:
    """GO 编号 → aspect（F / P / C）；本体里没有时返回空串。"""
    return _load_go_index()["aspect"].get(go_id, "")


def _sibling_distractors(go_id: str) -> list[str]:
    """返回 go_id 的 sibling 术语名列表，用作易混淆干扰项。"""
    idx = _load_go_index()
    names = [idx["names"][s] for s in sibling_go_ids(go_id) if idx["names"].get(s)]
    return list(dict.fromkeys(names))  # 去重保序


def protein_attribute_keys(record: dict) -> list[str]:
    """返回该蛋白实际存在的推理型属性 key 列表（依据 target，用于决定问什么）。"""
    t = record.get("target", {}) or {}
    keys: list[str] = []
    aspects = {g.get("aspect") for g in (t.get("GO", {}) or {}).values()}
    if "F" in aspects:
        keys.append("go_mf")
    if "P" in aspects:
        keys.append("go_bp")
    if "C" in aspects:
        keys.append("go_cc")
    if t.get("function"):
        keys.append("function")
    if t.get("EC"):
        keys.append("ec")
    if t.get("catalytic_activity"):
        keys.append("catalytic_activity")
    if t.get("subcellular"):
        keys.append("subcellular")
    if t.get("pathway"):
        keys.append("pathway")
    return keys


def extract_entry_go_terms(record: dict) -> list[tuple[str, str, str]]:
    """从蛋白 entries 提取 (aspect, go_id, term_name) 列表（去重，aspect ∈ mf/bp/cc）。"""
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for e in record.get("entries", []):
        go = e.get("go_terms", {}) or {}
        for aspect, cat in _ASPECT_TO_CAT.items():
            for g in go.get(cat, []):
                gid = g.get("id", "")
                name = g.get("name", "")
                if name and (aspect, name) not in seen:
                    seen.add((aspect, name))
                    out.append((aspect, gid, name))
    return out


def build_judgement_question(record: dict, rng) -> tuple[str, str] | None:
    """构建判断题，返回 (问题, ground_truth)。正例（Yes）/负例（No）各半。

    正例命题取自 entry 真实 GO term；负例命题取自同 aspect 的 sibling（该蛋白没有）。
    无负例候选时退化为正例。
    """
    terms = extract_entry_go_terms(record)
    if not terms:
        return None
    have = {name for _, _, name in terms}
    aspect, gid, term = rng.choice(terms)

    if rng.random() < 0.5:
        return (JUDGEMENT_TEMPLATES[aspect].format(term=term), "Yes")

    neg_candidates = [s for s in _sibling_distractors(gid) if s not in have]
    if not neg_candidates:
        return (JUDGEMENT_TEMPLATES[aspect].format(term=term), "Yes")
    neg = rng.choice(neg_candidates)
    return (JUDGEMENT_TEMPLATES[aspect].format(term=neg), "No")


def build_choice_question(record: dict, rng) -> tuple[str, str] | None:
    """构建选择题，返回 (问题, 正确字母)。正确项来自 entry 的 GO term，位置随机分布。"""
    terms = extract_entry_go_terms(record)
    if not terms:
        return None
    aspect, gid, correct = rng.choice(terms)

    # 优先 sibling 干扰项（易混淆负例）
    distractors = [d for d in _sibling_distractors(gid) if d != correct]
    # 不足 3 个时用固定池补齐
    if len(distractors) < 3:
        pool = [t for t in DISTRACTOR_TERMS.get(aspect, [])
                if t != correct and t not in distractors]
        need = 3 - len(distractors)
        distractors += rng.sample(pool, min(need, len(pool)))
    if len(distractors) < 3:
        return None

    opts = [correct] + rng.sample(distractors, 3)
    rng.shuffle(opts)
    letter = "ABCD"[opts.index(correct)]
    q = CHOICE_TEMPLATES[aspect].format(a=opts[0], b=opts[1], c=opts[2], d=opts[3])
    return (q, letter)


def select_questions(record: dict, rng) -> list[tuple[str, str | None]]:
    """为一个蛋白选 1 条问题，返回 [(问题, ground_truth)]：类型均匀随机（判断/选择需 entry
    有 GO term；属性开放需有属性；宽泛兜底，总是可用）。

    ground_truth：开放题为 None；判断题为 "Yes"/"No"；选择题为正确字母 "A"–"D"。
    rng 须为确定性 RNG（见 common.rng_for），保证同一蛋白重复运行选同一问题。
    """
    pool: list[tuple[str, str | None]] = []

    jq = build_judgement_question(record, rng)
    if jq:
        pool.append(jq)
    cq = build_choice_question(record, rng)
    if cq:
        pool.append(cq)

    attrs = protein_attribute_keys(record)
    if attrs:
        pool.append((rng.choice(ATTRIBUTE_QUESTIONS[rng.choice(attrs)]), None))

    pool.append((rng.choice(OPEN_QUESTIONS), None))
    return [rng.choice(pool)]

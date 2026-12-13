"""EC 酶分类号顶层任务：判定蛋白所属的酶大类（EC 首位 1–7）。

EC 号形如 `1.1.1.1`，首位数字即酶大类。一个蛋白可携带多个 EC 号，首位跨大类不一致时
无法唯一归类，该蛋白弃用（与 subcellular 的多定位弃用口径一致）。
"""

import re

from plm.eval.generalization.schema import Sample

# EC 首位 1–7 对应的酶大类（IUBMB 顶层分类）
EC_CLASSES = (
    "Oxidoreductases",
    "Transferases",
    "Hydrolases",
    "Lyases",
    "Isomerases",
    "Ligases",
    "Translocases",
)

EC_QUESTION = "Which enzyme class does this protein belong to?"

# 类名词干匹配：兼容单复数与 `...ase activity` 等短语。顺序敏感，先匹配到的类名优先。
_CLASS_RULES = (
    (r"\boxidoreductas", "Oxidoreductases"),
    (r"\btransferas", "Transferases"),
    (r"\bhydrolas", "Hydrolases"),
    (r"\blyas", "Lyases"),
    (r"\bisomeras", "Isomerases"),
    (r"\bligas", "Ligases"),
    (r"\btranslocas", "Translocases"),
)

# 答案中的 EC 编号（`EC 3` / `EC-3`）与孤立大类数字
_EC_NUMBER = re.compile(r"\bec[\s-]?([1-7])\b")
_BARE_DIGIT = re.compile(r"\b([1-7])\b")


def ec_main_class(ec_number: str) -> str | None:
    """EC 号 → 顶层大类名；首位不是 1–7 时返回 None。"""
    digit = (ec_number or "").strip()[:1]
    return EC_CLASSES[int(digit) - 1] if digit and digit in "1234567" else None


def build_ec_samples(record: dict) -> list[Sample]:
    """为一个蛋白构造一条 EC 顶层分类样本。

    无 EC 注释、或 EC 首位跨大类不一致的蛋白无法唯一归类，返回空列表。
    """
    ec_list = (record.get("labels") or {}).get("EC") or []
    names = {name for ec in ec_list if (name := ec_main_class(ec))}
    if len(names) != 1:
        return []
    class_name = names.pop()
    return [
        Sample(
            protein_id=record.get("id", ""),
            sequence=record.get("sequence", ""),
            task="ec",
            label=class_name,
            question=EC_QUESTION,
            term=class_name,
        )
    ]


def parse_ec(text: str) -> str | None:
    """从答案段解析酶大类：优先类名，其次 `EC n`，再退化为孤立数字 n；解析不出返回 None。

    类名取答案里最先出现者（与 parse_localization 同口径），出现多个时以先提及者为其主张。
    """
    lowered = (text or "").lower()
    hits = []
    for order, (pattern, name) in enumerate(_CLASS_RULES):
        match = re.search(pattern, lowered)
        if match:
            hits.append((match.start(), order, name))
    if hits:
        return min(hits)[2]
    match = _EC_NUMBER.search(lowered)
    if match:
        return EC_CLASSES[int(match.group(1)) - 1]
    match = _BARE_DIGIT.search(lowered)
    if match:
        return EC_CLASSES[int(match.group(1)) - 1]
    return None

"""UniProt CC 亚细胞定位注释 → 10 类定位的映射，同时用于真值构造与生成结果解析。

注释由 Location、Topology、Orientation 与 `Note=` 组成，只有 Location 参与分类，
其余先剔除，避免 `Multi-pass membrane protein` 被当作 plasma membrane。
"""

import re

# 10 类细粒度定位（torchdrug / DeepLoc 派生体系的类名）
SUBCELLULAR_CLASSES = (
    "plasma membrane",
    "cytoplasm",
    "endoplasmic reticulum",
    "golgi",
    "vacuole",
    "mitochondrion",
    "nucleus",
    "peroxisome",
    "chloroplast",
    "extracellular",
)

_ECO = re.compile(r"\{ECO:[^}]*\}")
_PUBMED = re.compile(r"\s*\(PubMed:[^)]*\)")
# 版权段落被 parse_uniprot 当作 CC 续行并入了注释正文
_BOILERPLATE = ("Copyrighted by the UniProt Consortium", "Distributed under the Creative Commons")
_ISOFORM_PREFIX = re.compile(r"^\[[^\]]*\]\s*:?\s*")

# 与定位无关的受控术语：跨膜拓扑（9 个）与膜取向（5 个）
_TOPOLOGY = re.compile(r"^(Single-pass|Multi-pass|Single- pass|Multi- pass)\b", re.IGNORECASE)
_ORIENTATION = re.compile(
    r"^(Cytoplasmic|Periplasmic|Matrix|Lumenal|Extracellular|Vacuolar) side$", re.IGNORECASE
)

# 10 类之外的细胞器：其膜术语不得被泛化的 membrane 规则判为 plasma membrane
_OFF_TARGET = re.compile(
    r"lysosom|endosom|virion|microsom|autophagosom|chromatophore|endomembrane|spindle|midbody",
    re.IGNORECASE,
)

# Location 术语 → 类别；顺序敏感，具体词先于泛化词
_TERM_RULES = (
    (r"golgi", "golgi"),
    (r"endoplasmic reticulum", "endoplasmic reticulum"),
    (r"vacuol", "vacuole"),
    (r"mitochondri", "mitochondrion"),
    (r"peroxisom", "peroxisome"),
    (r"chloroplast|plastid|thylakoid", "chloroplast"),
    (r"nucle", "nucleus"),
    (r"cytosol|cytoskeleton|cytoplasm", "cytoplasm"),
    (r"secreted|extracellular", "extracellular"),
    (r"membrane|cell surface|cell projection|cell junction", "plasma membrane"),
)


def clean_cc_text(text: str) -> str:
    """剥除证据码、文献引用、版权尾行与 `CC   ---...` 分隔线，并把折行压成单行。"""
    lines = []
    for line in (text or "").split("\n"):
        body = line.strip()
        if not body or any(mark in body for mark in _BOILERPLATE):
            continue
        if set(body) <= {"-"}:
            continue
        lines.append(body)
    # 证据码与文献引用可能跨行断开，须先拼接再剥除
    text = _PUBMED.sub("", _ECO.sub("", " ".join(lines)))
    # 剥除证据码后可能留下重复句点（`… diphosphate. {ECO:…}.`）
    text = re.sub(r"\.\s+\.", ".", text)
    return re.sub(r"\s+", " ", text).strip()


def _location_terms(text: str) -> list[str]:
    """还原注释里的 Location 术语列表（剔除拓扑、取向与 Note 自由文本）。"""
    terms = []
    for fragment in re.split(r"[;.]\s+", clean_cc_text(text)):
        part = _ISOFORM_PREFIX.sub("", fragment.strip()).strip(" .:")
        if not part or _TOPOLOGY.match(part) or _ORIENTATION.match(part) or "Note=" in part:
            continue
        # 子定位取逗号前的部分（`Cytoplasm, cytosol` → `Cytoplasm`）
        terms.append(part.split(",")[0].strip())
    return terms


def _classify(term: str) -> str | None:
    if _OFF_TARGET.search(term):
        return None
    for pattern, name in _TERM_RULES:
        if re.search(pattern, term, re.IGNORECASE):
            return name
    return None


def map_localization(text: str) -> str | None:
    """把注释映射到 10 类之一；命中多类或无法归类时返回 None（该蛋白弃用）。"""
    hits = {name for term in _location_terms(text) if (name := _classify(term))}
    return hits.pop() if len(hits) == 1 else None


def parse_localization(text: str) -> str | None:
    """解析答案段里的定位，取最先出现的可识别类别。

    答案是一整句散文（而非注释里的受控术语片段），故不按逗号截断；出现多个定位时
    以最先提及者为其主张。真值构造用要求唯一的 `map_localization`。
    """
    return _first_hit(clean_cc_text(text).lower(), _TERM_RULES)


def _first_hit(text: str, rules: tuple[tuple[str, str], ...]) -> str | None:
    """在文本里按出现位置取首个命中，位置相同时按规则先后取更具体的那个。"""
    hits = []
    for order, (pattern, name) in enumerate(rules):
        match = re.search(pattern, text)
        if match:
            hits.append((match.start(), order, name))
    return min(hits)[2] if hits else None

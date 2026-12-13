"""答案段的文本抽取：切出 think / 答案段，并把答案段映射到可核查的结论。

当前覆盖：

- 条目名（与参照集合的归一化名按词序列匹配）；
- 残基区间（``14-61`` / ``14 to 61`` 等）；
- 列表行（``- 条目名``，``entry_list`` 的答案格式）；
- 判断题的 Yes/No 与选择题的选项字母。

**只按名称识别条目**：条目编号不作为可识别标识——模型能理解的标识就是名称，编号无法从
序列推出，认它只会给判据引入一条与任务无关的通道。

词归一化：casefold + 去尾部复数 ``s``（长度 > 3 且不以 ``ss`` 结尾时），词序列匹配因此
对大小写与单复数不敏感。区间以 token 三元组（数字、连接词、数字）识别，天然排除
``3.1.2.4``（EC 号）与 ``PubMed 22018045``（无连字符）等误匹配；数字 token 须整体为数字，
故 ``4Fe-4S``（铁硫簇）不是端点。

"""
from __future__ import annotations

import re
from dataclasses import dataclass

THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
YES_NO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
CHOICE_LETTERS = "ABCDEFGH"    # 选择题的合法选项字母，长度即选项数上限
CHOICE_RE = re.compile(rf"\b([{CHOICE_LETTERS}])\b")
LIST_ITEM_RE = re.compile(r"^\s*[-*•]\s*\S")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

DASH_TOKENS = {"-", "–", "—", "~"}
RESIDUE_MARKERS = {"residue", "position", "acid", "aa"}   # 归一化后（复数 s 已去）
MIN_RANGE_LEN = 3
WORD = "word"
NUM = "num"
PUNCT = "punct"


@dataclass(frozen=True)
class Token:
    text: str
    norm: str          # 词归一化形式（仅 word / num token 有意义）
    kind: str          # WORD / NUM / PUNCT


def normalize_word(word: str) -> str:
    """词归一化：casefold + 去尾部复数 s。"""
    w = word.casefold()
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def name_token_key(name: str) -> tuple[str, ...]:
    """entry / GO 术语名 → 词序列 key（丢弃标点，逐词归一化）。"""
    return tuple(normalize_word(t) for t in TOKEN_RE.findall(name) if t[0].isalnum())


def tokenize(text: str) -> list[Token]:
    """切成词/数字/标点 token。"""
    tokens: list[Token] = []
    for m in TOKEN_RE.finditer(text):
        raw = m.group(0)
        if raw[0].isalnum():
            # 仅「整体是十进制数」的 token 记为 NUM："4Fe"/"4S"（铁硫簇）等数字开头的词是 WORD，
            # 否则会被当成残基区间的端点。
            # 判据用 isdecimal 而非 isdigit：'③'/'²' 这类 Unicode "digit" 字符 isdigit 为真、
            # int() 却会抛 ValueError，曾因此在训练中途崩掉整个作业。
            kind = NUM if raw.isdecimal() else WORD
            norm = normalize_word(raw)
        else:
            kind, norm = PUNCT, raw
        tokens.append(Token(text=raw, norm=norm, kind=kind))
    return tokens


def split_think_answer(text: str) -> tuple[str, str]:
    """切成 (think, answer)。answer 取 </think> 之后的内容；未闭合时为"（截断输出）。"""
    m = THINK_TAG_RE.search(text)
    if m:
        return m.group(1), text[m.end():].strip()
    open_m = THINK_OPEN_RE.search(text)
    if open_m:
        return text[open_m.end():], ""
    return "", text.strip()


def well_formed(completion: str) -> bool:
    """输出是否具备「推理链 + 答案段」两段结构（reward 的门控条件）。"""
    think, answer = split_think_answer(completion)
    return bool(think.strip()) and bool(answer.strip())


def extract_yesno(text: str) -> str | None:
    """取首个独立出现的 yes/no，返回 "Yes" / "No"；无则 None。"""
    m = YES_NO_RE.search(text)
    return None if m is None else ("Yes" if m.group(1).casefold() == "yes" else "No")


def extract_choice_letter(text: str) -> str | None:
    """取选项字母（``CHOICE_LETTERS`` 内的单字母）。

    先看首个 token 是否为单个选项字母（题面要求 "Answer only the letter." 时的作答形态），
    否则退回全文首个独立的大写选项字母。不匹配小写：英文冠词 "a" 会被误当成选项。
    """
    tokens = TOKEN_RE.findall(text)
    if tokens and len(tokens[0]) == 1 and tokens[0] in CHOICE_LETTERS:
        return tokens[0]
    m = CHOICE_RE.search(text)
    return None if m is None else m.group(1)


def list_items(text: str) -> list[str]:
    """取「- 条目名」形式的列表行，返回各行原文（``entry_list`` 的答案格式）。

    题面要求每行以 "- " 开头、一行一个条目；``*`` / ``•`` 同样按列表行计，避免把等价的
    写法判成"未按格式作答"。列表外的散文行不计入。
    """
    return [line.strip() for line in text.splitlines() if LIST_ITEM_RE.match(line)]


def extract_ranges(tokens: list[Token], *, min_len: int = MIN_RANGE_LEN) -> list[tuple[int, int, int]]:
    """抽残基区间，返回 (start, end, token_index)。

    识别连续三元组 (num, dash, num)，对 "14 - 61"、"14 to 61" 同样成立（连字符可为空白分隔的
    独立 token）。端点不做边界检查：链长不在这里判，模型把端点写到链外时，多出的残基不在真值里，
    按集合口径计入并集并把 IoU 拉低（见 ``iou``），不需要在解析阶段另设一条边界。

    "and" 只在残基/位置标记词之后才算连接词：``between residues 20 and 272`` 是区间，而
    ``between strands 2 and 3``（二级结构元件）不是残基区间。
    """
    out: list[tuple[int, int, int]] = []
    for i in range(len(tokens) - 2):
        a, dash, b = tokens[i], tokens[i + 1], tokens[i + 2]
        if a.kind != NUM or b.kind != NUM:
            continue
        if dash.kind == PUNCT and dash.text in DASH_TOKENS:
            pass
        elif dash.norm == "to":
            pass
        elif dash.norm == "and" and i > 0 and tokens[i - 1].norm in RESIDUE_MARKERS:
            pass
        else:
            continue
        start, end = int(a.text), int(b.text)
        if start < end and end - start + 1 >= min_len:
            out.append((start, end, i))
    return out


def match_name_mentions(tokens: list[Token], keys: dict[tuple[str, ...], str]) -> list[tuple[str, int, int]]:
    """在 token 流上匹配名称词序列，返回 (值, 起始 token 下标, 结束 token 下标)。

    keys 为 {词序列: 值}；匹配在"仅词/数字 token"的视图上进行，因此名称中的标点
    （逗号、斜杠、连字符）可自由对应原文的实际写法。按最长匹配优先，避免子串重复计数。
    """
    if not keys:
        return []
    max_len = max(len(k) for k in keys)
    word_idx = [i for i, t in enumerate(tokens) if t.kind in (WORD, NUM)]
    norms = [tokens[i].norm for i in word_idx]
    mentions: list[tuple[str, int, int]] = []
    i = 0
    while i < len(word_idx):
        for length in range(min(max_len, len(word_idx) - i), 0, -1):
            key = tuple(norms[i:i + length])
            if key in keys:
                mentions.append((keys[key], word_idx[i], word_idx[i + length - 1]))
                i += length
                break
        else:
            i += 1
    return mentions


def interval_union(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """区间并集（输入无需有序，返回按起点升序的不相交区间）。"""
    merged: list[list[int]] = []
    for start, end in sorted(pairs):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def covered_residues(pairs: list[tuple[int, int]]) -> set[int]:
    """区间并集覆盖的残基集合。"""
    out: set[int] = set()
    for start, end in pairs:
        out.update(range(start, end + 1))
    return out


def _intersection_len(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> int:
    """两个已合并区间列表的交集长度（双指针，输入按起点升序且互不相交）。"""
    i = j = 0
    total = 0
    while i < len(left) and j < len(right):
        start, end = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if start <= end:
            total += end - start + 1
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return total


def iou(cited: list[tuple[int, int]], truth: list[tuple[int, int]]) -> float:
    """残基级 IoU = |指出残基 ∩ 真值残基| / |两者并集|。

    区间先取并集（重叠与相邻的段不重复计数），长度按区间端点算而不展开成残基集合：端点可以是任意
    大的整数，超出真值的那部分计入并集，IoU 因此随过报单调下降——报一个远超链长的区间几乎等于
    自认全错。任一侧为空时并集非空而交集为空，结果自然为 0。
    """
    merged_cited = interval_union(cited)
    merged_truth = interval_union(truth)
    inter = _intersection_len(merged_cited, merged_truth)
    union = (sum(e - s + 1 for s, e in merged_cited)
             + sum(e - s + 1 for s, e in merged_truth) - inter)
    if union <= 0:
        return 0.0
    return inter / union


def f1(tp: int, fp: int, fn: int) -> float:
    """集合 F1；tp = 0 时返回 0。"""
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2.0 * precision * recall / (precision + recall)

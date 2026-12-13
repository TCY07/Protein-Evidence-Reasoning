"""reward 参照索引：protein_id → 由该蛋白 ``entries`` 派生出的证据真值。

**边界**：本索引只包含细粒度证据层字段（entry 编号 / 名称 / 类型 / 坐标 / entry 级局部 GO），
不含任何蛋白级属性标注（`train_core` 的 ``target`` 字段不进入这里）。

索引为 JSONL（每行一个蛋白），加载时只把原始行读进内存，蛋白级结构按需解析并缓存——
全量约 9 万个蛋白，逐行解析一次的峰值内存远低于一次性构造成对象。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from plm.reward import parsers

_PAREN_RE = re.compile(r"\(([^)]*)\)")


@dataclass
class GtEntry:
    id: str
    name: str
    type: str
    locations: list[tuple[int, int]] = field(default_factory=list)
    go: list[tuple[str, str]] = field(default_factory=list)   # [(GO id, term name)]
    description: str = ""


@dataclass
class GtProtein:
    """一个蛋白的参照集合（全部由 entries 派生）。"""

    protein_id: str
    length: int
    entries: list[GtEntry]
    # 以下为匹配用派生量（由 prepare 填充）
    ids: set[str] = field(default_factory=set)
    name_keys: dict[tuple[str, ...], str] = field(default_factory=dict)
    loose_keys: dict[tuple[str, ...], str] = field(default_factory=dict)
    keys: dict[tuple[str, ...], str] = field(default_factory=dict)
    loc_by_id: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    entry_by_id: dict[str, GtEntry] = field(default_factory=dict)
    go_ids: set[str] = field(default_factory=set)

    def prepare(self) -> "GtProtein":
        """构建匹配用派生量：严格名 key、蛋白内唯一的别名 key、坐标并集与 GO 集合。

        别名（逗号/斜杠切分、括号内容）只在**该蛋白内唯一**时保留——命中即唯一对应该蛋白的
        某个条目，因此与严格名同等计分。两套 key 合成 ``keys`` 供匹配使用：名称匹配按"最长
        匹配优先"，分成两个字典分别扫会让严格名与别名在同一位置各命中一次，届时只能按编号
        排字典序取舍，正确答案会被归属到错条目上。
        """
        loose_counts: dict[tuple[str, ...], set[str]] = {}
        for entry in self.entries:
            self.ids.add(entry.id)
            self.entry_by_id[entry.id] = entry
            self.loc_by_id[entry.id] = parsers.interval_union(entry.locations)
            for go_id, _ in entry.go:
                self.go_ids.add(go_id)
            key = parsers.name_token_key(entry.name)
            if key:
                self.name_keys[key] = entry.id
            for alias in _alias_keys(entry.name):
                if alias != key:
                    loose_counts.setdefault(alias, set()).add(entry.id)
        for alias, ids in loose_counts.items():
            if len(ids) == 1 and alias not in self.name_keys:
                self.loose_keys[alias] = next(iter(ids))
        self.keys = {**self.loose_keys, **self.name_keys}
        return self


def covering_entry_ids(entries, window: tuple[int, int]) -> set[str]:
    """窗口真值：某一段位置**完整包含**该窗口的条目编号。

    ``entries`` 为 ``(编号, 位置列表)`` 的可迭代——``GtEntry`` 与 ``gt_index`` 的 JSON 行
    都能直接给出，故数据构造与 reward 两侧共用同一份口径。

    这是 ``fragment_entry`` 的参照口径：比"任何区间有重叠"更贴题意，后者会把该蛋白约 2/3
    的条目都算成正确答案（实测 3.60/5.3），题目失去区分度。
    """
    start, end = window
    return {eid for eid, locations in entries for a, b in locations if a <= start and end <= b}


def _alias_keys(name: str) -> list[tuple[str, ...]]:
    """名称的宽松别名候选：逗号/斜杠切分片段、括号内内容、去括号后的主体。"""
    body = name
    for chunk in _PAREN_RE.findall(name):
        body = body.replace(f"({chunk})", " ")
    parts = [body]
    for sep in (",", "/"):
        parts.extend(body.split(sep))
    parts.extend(_PAREN_RE.findall(name))
    keys = []
    for part in parts:
        key = parsers.name_token_key(part)
        if key and len(key) >= 2:
            keys.append(key)
    return keys


class GroundTruthIndex:
    """JSONL 索引的只读访问器（rank-local 实例各持一份）。"""

    def __init__(self, path: str):
        self.path = path
        self._raw: dict[str, str] = {}
        self._cache: dict[str, GtProtein] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self._raw[row["protein_id"]] = line

    def __len__(self) -> int:
        return len(self._raw)

    def get(self, protein_id: str) -> GtProtein | None:
        """取（并缓存）某蛋白的参照集合；索引中没有该蛋白时返回 None。"""
        cached = self._cache.get(protein_id)
        if cached is not None:
            return cached
        raw = self._raw.get(protein_id)
        if raw is None:
            return None
        gt = parse_gt(json.loads(raw)).prepare()
        self._cache[protein_id] = gt
        return gt


def parse_gt(row: dict) -> GtProtein:
    """把 gt_index.jsonl 的一行转成 GtProtein。"""
    entries = [
        GtEntry(
            id=e["id"],
            name=e["name"],
            type=e["type"],
            locations=[tuple(loc) for loc in e.get("locations", [])],
            go=[tuple(g) for g in e.get("go", [])],
        )
        for e in row.get("entries", [])
    ]
    return GtProtein(protein_id=row["protein_id"], length=int(row["length"]), entries=entries)

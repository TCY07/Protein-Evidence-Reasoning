"""解析 InterPro `interpro.xml.gz` → entry 元数据（含 InterPro2GO 与物种分布）。

产出 {entry_id: {name, type, description, go_terms, taxonomy_distribution, key_species}}：
go_terms 按 GO 类别分组、每项含 GO ID 与术语名；taxonomy_distribution / key_species
为 [{name, proteins_count}, ...]（InterPro 记录的谱系分布 / 模式物种）。

用法：python -m plm.data.parse_interpro
"""
from __future__ import annotations

import gzip
import json
import os
import re

from lxml import etree

from . import config

GO_CATEGORIES = {"molecular_function", "biological_process", "cellular_component"}


def abstract_to_text(abstract, entry_names: dict[str, str]) -> str:
    """把 <abstract> 转为纯文本：db_xref 输出其值（EC 编号 / INTERPRO 条目名），
    去掉 <cite> 方括号引文与残留空括号，并压缩空白。"""
    if abstract is None:
        return ""
    for xref in abstract.iter("db_xref"):
        db = xref.get("db", "")
        dbkey = xref.get("dbkey", "")
        if db == "EC":
            xref.text = dbkey
        elif db == "INTERPRO":
            xref.text = entry_names.get(dbkey, dbkey)
    texts = []
    for p in abstract.iter("p"):
        texts.append("".join(p.itertext()))
    text = " ".join(texts)
    text = re.sub(r"\[[^\]]*\]", "", text)   # 去方括号引文（cite、SWISSPROT）
    text = re.sub(r"\(\s*\)", "", text)      # 去残留空括号（非 EC/INTERPRO 的 db_xref）
    text = re.sub(r"\(\s+", "(", text)       # 去 '(' 后前导空白（db_xref 换行残留）
    text = re.sub(r"\s+\)", ")", text)       # 去 ')' 前尾随空白
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_class_list(class_list) -> dict:
    """class_list → {category: [{id, name}, ...]}（仅 GO 分类）。"""
    go: dict[str, list] = {c: [] for c in GO_CATEGORIES}
    if class_list is None:
        return go
    for cls in class_list.findall("classification"):
        if cls.get("class_type") != "GO":
            continue
        category = cls.findtext("category", default="").strip()
        if category not in go:
            continue
        go[category].append({
            "id": cls.get("id", ""),
            "name": cls.findtext("description", default="").strip(),
        })
    return go


def parse_taxon_list(parent) -> list[dict]:
    """<taxonomy_distribution> / <key_species> → [{name, proteins_count}, ...]（缺失返回空）。"""
    out: list[dict] = []
    if parent is None:
        return out
    for td in parent.findall("taxon_data"):
        name = td.get("name", "").strip()
        if not name:
            continue
        try:
            cnt = int(td.get("proteins_count", 0))
        except ValueError:
            cnt = 0
        out.append({"name": name, "proteins_count": cnt})
    return out


def parse_interpro_xml(path: str) -> dict:
    entry_info: dict[str, dict] = {}
    opener = gzip.open if path.endswith(".gz") else open

    # 第一遍：收集 entry_id -> name（供 abstract 里 INTERPRO 交叉引用恢复为条目名）
    entry_names: dict[str, str] = {}
    with opener(path, "rb") as f:
        for _event, elem in etree.iterparse(f, events=("end",), tag="interpro"):
            entry_names[elem.get("id")] = elem.findtext("name", default="").strip()
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]

    # 第二遍：解析 entry 元数据，abstract 用 entry_names 恢复 db_xref
    with opener(path, "rb") as f:
        for _event, elem in etree.iterparse(f, events=("end",), tag="interpro"):
            entry_id = elem.get("id")
            entry_info[entry_id] = {
                "name": elem.findtext("name", default="").strip(),
                "type": elem.get("type", ""),
                "description": abstract_to_text(elem.find("abstract"), entry_names),
                "go_terms": parse_class_list(elem.find("class_list")),
                "taxonomy_distribution": parse_taxon_list(elem.find("taxonomy_distribution")),
                "key_species": parse_taxon_list(elem.find("key_species")),
            }
            # 释放已处理元素，防止内存累积
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]
    return entry_info


def main() -> None:
    config.ensure_dirs()
    src = os.path.join(config.RAW_DIR, "interpro.xml.gz")
    if not os.path.exists(src):
        print(f"[skip] 未找到 {src}，请先运行 download.py")
        return
    entry_info = parse_interpro_xml(src)
    os.makedirs(os.path.dirname(config.ENTRY_INFO_JSON), exist_ok=True)
    with open(config.ENTRY_INFO_JSON, "w") as f:
        json.dump(entry_info, f, ensure_ascii=False, indent=2)
    n_go = sum(1 for e in entry_info.values() if any(e["go_terms"].values()))
    print(f"parsed {len(entry_info)} entries -> {config.ENTRY_INFO_JSON}")
    print(f"  entries with InterPro2GO: {n_go}")


if __name__ == "__main__":
    main()

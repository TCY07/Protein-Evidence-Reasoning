"""解析 go-basic.obo → GO term 元数据（名称 + 命名空间 + is_a 父项）。

产出 {go_id: {name, namespace, is_a: [parent_ids]}}，用于：
  - GO ID → 术语名映射（评测/蒸馏提示词）
  - is_a 层级（Fmax 信息含量 / CAFA NK-LK-PK 的祖先传播）

用法：python -m plm.data.parse_obo
"""
from __future__ import annotations

import json
import os

from . import config

# namespace → aspect 字母
NS2ASPECT = {
    "biological_process": "P",
    "molecular_function": "F",
    "cellular_component": "C",
}


def parse_obo(path: str) -> dict:
    terms: dict[str, dict] = {}
    cur_id = None
    cur_name = None
    cur_ns = None
    cur_parents: list[str] = []

    def _flush():
        nonlocal cur_id
        if cur_id is not None:
            terms[cur_id] = {
                "name": cur_name or "",
                "namespace": cur_ns or "",
                "is_a": cur_parents,
            }

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "[Term]":
                _flush()
                cur_id = cur_name = cur_ns = None
                cur_parents = []
            elif line.startswith("id: "):
                cur_id = line[4:].strip()
            elif line.startswith("name: "):
                cur_name = line[6:].strip()
            elif line.startswith("namespace: "):
                cur_ns = line[11:].strip()
            elif line.startswith("is_a: "):
                # is_a: GO:0000002 ! comment
                cur_parents.append(line[6:].split(" ! ")[0].strip())
        _flush()

    # 附加 aspect 字母
    for t in terms.values():
        t["aspect"] = NS2ASPECT.get(t["namespace"], "")
    return terms


def main() -> None:
    config.ensure_dirs()
    src = os.path.join(config.RAW_DIR, "go-basic.obo")
    if not os.path.exists(src):
        print(f"[skip] 未找到 {src}，请先运行 download.py")
        return
    terms = parse_obo(src)
    os.makedirs(os.path.dirname(config.GO_TERMS_JSON), exist_ok=True)
    with open(config.GO_TERMS_JSON, "w") as f:
        json.dump(terms, f, ensure_ascii=False, indent=2)
    print(f"parsed {len(terms)} GO terms -> {config.GO_TERMS_JSON}")


if __name__ == "__main__":
    main()

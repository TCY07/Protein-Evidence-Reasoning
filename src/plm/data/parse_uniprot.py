"""解析 UniProt Swiss-Prot `.dat`（flat file）→ 每蛋白统一记录（流式写盘）。

自研流式解析器（不依赖 Biopython），关键目的：**保留 GO 证据代码**，
并从两份 release（current / old=t₀ 快照）各产出一份 `{accession: record}` JSON。

record 字段：
  id, sequence, length, organism, lineage(str), taxonomy(list),
  GO: {go_id: {evidence, aspect, term}},
  EC: [ec, ...], function, catalytic_activity, subcellular, pathway,
  entry_created, entry_modified

用法：
  python -m plm.data.parse_uniprot            # 解析两份 release（全部 Swiss-Prot）
"""
from __future__ import annotations

import gzip
import json
import os

from . import config

MONTHS = {m: f"{i:02d}" for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
     "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}


def _ddmonyyyy_to_iso(s: str) -> str:
    """'01-OCT-2024' -> '2024-10-01'。"""
    try:
        d, m, y = s.split("-")
        return f"{y}-{MONTHS.get(m.upper(), m)}-{d}"
    except Exception:
        return s


def parse_dat_to_file(path: str, protein_filter: set[str] | None, out_path: str) -> int:
    """流式解析 .dat（支持 .gz），逐条写 JSON dict 到 out_path，返回保留条数。"""
    opener = gzip.open if path.endswith(".gz") else open

    accs: list[str] = []
    taxonomy: list[str] = []
    comments: dict[str, list[str]] = {}
    cc_topic = None
    ec: list[str] = []
    seq_parts: list[str] = []
    in_seq = False
    dates: dict[str, str] = {}
    organism = ""
    go: dict[str, dict] = {}

    def _emit(out, pid):
        seq = "".join(seq_parts)
        rec = {
            "id": pid,
            "sequence": seq,
            "length": len(seq),
            "organism": organism,
            "lineage": "; ".join(taxonomy),
            "taxonomy": list(taxonomy),
            "GO": go,
            "EC": list(ec),
            "function": "\n".join(comments.get("FUNCTION", [])),
            "catalytic_activity": "\n".join(comments.get("CATALYTIC ACTIVITY", [])),
            "subcellular": "\n".join(comments.get("SUBCELLULAR LOCATION", [])),
            "pathway": "\n".join(comments.get("PATHWAY", [])),
            "entry_created": dates.get("created", ""),
            "entry_modified": dates.get("modified", ""),
        }
        out.write(("," if n_kept[0] else "") + json.dumps(pid, ensure_ascii=False)
                  + ":" + json.dumps(rec, ensure_ascii=False))

    def _reset():
        accs.clear(); taxonomy.clear(); comments.clear(); ec.clear()
        seq_parts.clear(); dates.clear()

    n_kept = [0]
    n_total = 0
    n_lines = 0

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f, \
            open(out_path, "w", encoding="utf-8") as out:
        out.write("{")
        for line in f:
            n_lines += 1
            if n_lines % 5_000_000 == 0:
                print(f"  ... {n_lines/1e6:.0f}M lines, kept={n_kept[0]}", flush=True)

            if line.startswith("//"):
                n_total += 1
                if accs and (protein_filter is None or any(a in protein_filter for a in accs)):
                    _emit(out, accs[0])
                    n_kept[0] += 1
                _reset(); organism = ""; go = {}; cc_topic = None; in_seq = False
                continue

            if in_seq:
                if line.startswith("     ") and not line[:5].strip():
                    # UniProt 序列每 10 残基一个组间空格，需去除全部空白
                    seq_parts.append("".join(line.split()))
                    continue
                in_seq = False

            if line.startswith("AC "):
                accs = [t.rstrip(";") for t in line[5:].split() if t.rstrip(";")]
            elif line.startswith("DT "):
                rest = line[5:].strip()
                d = rest.split(",")[0].strip() if "," in rest else ""
                if "integrated into" in rest:
                    dates["created"] = _ddmonyyyy_to_iso(d)
                elif "entry version" in rest:
                    dates["modified"] = _ddmonyyyy_to_iso(d)
            elif line.startswith("DE "):
                for token in line[5:].split(";"):
                    token = token.strip()
                    if token.startswith("EC="):
                        ec.append(token[3:])
            elif line.startswith("OS "):
                # OS 行长物种名会折行，续行需拼接而非覆盖
                body = line[5:].strip().rstrip(".")
                organism = (organism + " " + body) if organism else body
            elif line.startswith("OC "):
                for t in line[5:].strip().rstrip(".").split(";"):
                    t = t.strip()
                    if t:
                        taxonomy.append(t)
            elif line.startswith("CC "):
                rest = line[5:]
                if rest.startswith("-!- "):
                    body = rest[4:]
                    if ":" in body:
                        topic, text = body.split(":", 1)
                        cc_topic = topic.strip()
                        comments.setdefault(cc_topic, []).append(text.strip())
                    else:
                        cc_topic = None
                elif cc_topic is not None:
                    comments.setdefault(cc_topic, []).append(rest.strip())
            elif line.startswith("DR "):
                parts = [p.strip() for p in line[5:].rstrip(".").split(";")]
                if len(parts) >= 3 and parts[0] == "GO" and parts[1].startswith("GO:"):
                    go_id = parts[1]
                    aspect = parts[2][0] if parts[2] else ""
                    term = parts[2][2:] if len(parts[2]) > 2 else parts[2]
                    evidence = parts[3].split(":")[0] if len(parts) >= 4 else ""
                    go[go_id] = {"evidence": evidence, "aspect": aspect, "term": term}
            elif line.startswith("SQ "):
                in_seq = True

        # 文件末尾兜底
        if accs and (protein_filter is None or any(a in protein_filter for a in accs)):
            _emit(out, accs[0])
            n_kept[0] += 1
        out.write("}")

    print(f"parsed {os.path.basename(path)}: kept {n_kept[0]} / total ~{n_total} records")
    return n_kept[0]


def main() -> None:
    config.ensure_dirs()

    current_dat = os.path.join(config.RAW_DIR, "uniprot_sprot_current.dat.gz")
    old_dat = config.UNIPROT_OLD_DAT

    for path, out in [(current_dat, config.UNIPROT_CURRENT_JSON),
                      (old_dat, config.UNIPROT_OLD_JSON)]:
        if not os.path.exists(path):
            print(f"[skip] 未找到 {path}")
            continue
        print(f"parsing {path} ...")
        parse_dat_to_file(path, None, out)


if __name__ == "__main__":
    main()

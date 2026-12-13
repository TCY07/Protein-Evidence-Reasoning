"""共享工具：JSON 读写、MMseqs2 调用、FASTA 处理。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

MMSEQS = os.environ.get("MMSEQS", "")


def _resolve_mmseqs() -> str:
    """定位 mmseqs 二进制：env 覆盖 → python 同目录（conda env bin）→ PATH。"""
    if MMSEQS:
        return MMSEQS
    sibling = os.path.join(os.path.dirname(sys.executable), "mmseqs")
    if os.path.exists(sibling):
        return sibling
    found = shutil.which("mmseqs")
    return found or "mmseqs"


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"wrote -> {path}")


def write_fasta(records: dict[str, str], path: str) -> None:
    """records: {id: sequence} → FASTA。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for pid, seq in records.items():
            f.write(f">{pid}\n{seq}\n")


def read_fasta_headers(path: str) -> list[str]:
    headers = []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                headers.append(line[1:].strip().split()[0])
    return headers


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def mmseqs_easy_cluster(fasta: str, prefix: str, min_seq_id: float, coverage: float,
                        threads: int = 16) -> None:
    """运行 MMseqs2 easy-cluster，产出 <prefix>_cluster.tsv / _rep_seq.fasta。"""
    tmp = prefix + "_tmp"
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    run([_resolve_mmseqs(), "easy-cluster", fasta, prefix, tmp,
         "--min-seq-id", str(min_seq_id),
         "-c", str(coverage),
         "--cov-mode", "0",
         "--shuffle", "0",
         "--threads", str(threads)])
    # 清理临时目录（MMseqs2 会遗留大量临时文件）
    run(["rm", "-rf", tmp])


def cluster_representatives(cluster_tsv: str) -> set[str]:
    """从 _cluster.tsv（rep \\t member）取所有代表序列 ID（含 singleton，需配合 rep_seq.fasta）。"""
    reps = set()
    with open(cluster_tsv) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts:
                reps.add(parts[0])
    return reps


def cluster_assignment(cluster_tsv: str) -> dict[str, str]:
    """member → rep 映射（用于把蛋白归簇）。"""
    assign: dict[str, str] = {}
    with open(cluster_tsv) as f:
        for line in f:
            rep, member = line.rstrip("\n").split("\t")[:2]
            assign[member] = rep
            assign.setdefault(rep, rep)
    return assign

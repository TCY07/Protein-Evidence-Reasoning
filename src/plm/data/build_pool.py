"""预过滤 + 90% 全局去冗余 + entry 高频统计 → 非冗余池。

产出：
  data/intermediate/pool.json            非冗余池蛋白 ID 列表
  data/intermediate/pool.fasta           非冗余池序列（D1 聚类输入）
  data/intermediate/entry_frequency.json entry → 覆盖蛋白数（降序）
  data/intermediate/top_k_entries.json   高频 entry（top-K）

用法：python -m plm.data.build_pool
"""
from __future__ import annotations

import os

from . import common, config


def main() -> None:
    config.ensure_dirs()
    if not os.path.exists(config.UNIPROT_CURRENT_JSON):
        print(f"[skip] 未找到 {config.UNIPROT_CURRENT_JSON}，请先运行 parse_uniprot.py")
        return

    uniprot = common.load_json(config.UNIPROT_CURRENT_JSON)
    p2e = common.load_json(config.ENTRY_MAPPING_JSON)
    print(f"uniprot records: {len(uniprot)}, entry-mapping proteins: {len(p2e)}")

    # ---- 预过滤：长度 + 有 entry + 有 GO ----
    candidates: dict[str, str] = {}
    for pid, rec in uniprot.items():
        if not (config.LENGTH_MIN <= rec["length"] <= config.LENGTH_MAX):
            continue
        if pid not in p2e or not p2e[pid]:
            continue
        if not rec["GO"]:
            continue
        candidates[pid] = rec["sequence"]
    print(f"candidates after prefilter: {len(candidates)}")

    cand_fasta = os.path.join(config.INTERMEDIATE_DIR, "candidates.fasta")
    # 按长度降序（让长序列优先成为代表，确定性）
    sorted_ids = sorted(candidates, key=lambda p: (-len(candidates[p]), p))
    common.write_fasta({p: candidates[p] for p in sorted_ids}, cand_fasta)

    # ---- 90% 去冗余 ----
    prefix = os.path.join(config.INTERMEDIATE_DIR, "dedup")
    common.mmseqs_easy_cluster(cand_fasta, prefix, config.DEDUP_IDENTITY, config.D1_COVERAGE)
    rep_fasta = prefix + "_rep_seq.fasta"
    pool_ids = common.read_fasta_headers(rep_fasta)
    print(f"non-redundant pool (90% dedup): {len(pool_ids)}")

    # 写出 pool 序列（D1 用）
    pool_seqs = {p: candidates[p] for p in pool_ids if p in candidates}
    common.write_fasta(pool_seqs, config.POOL_FASTA)

    # ---- entry 频率（在非冗余池上统计）----
    entry_freq: dict[str, int] = {}
    for pid in pool_ids:
        for entry in p2e.get(pid, {}):
            entry_freq[entry] = entry_freq.get(entry, 0) + 1
    entry_freq = dict(sorted(entry_freq.items(), key=lambda kv: -kv[1]))

    top_k = list(entry_freq.keys())[:config.TOP_K_ENTRIES]

    common.save_json(pool_ids, config.POOL_JSON)
    common.save_json(entry_freq, config.ENTRY_FREQ_JSON)
    common.save_json(top_k, config.TOP_K_ENTRIES_JSON)
    print(f"distinct entries in pool: {len(entry_freq)}, kept top-K: {len(top_k)}")


if __name__ == "__main__":
    main()

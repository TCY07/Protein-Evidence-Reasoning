# Data Preparation

All data comes from public databases; the preprocessing pipeline is CPU-only.

## Sources

| Source | Role | URL |
|---|---|---|
| UniProtKB/Swiss-Prot (current release) | Sequences and protein-level annotations | `ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.dat.gz` |
| UniProt release `2024_01` | Knowledge cutoff $t_0$ for temporal separation | `ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2024_01/` |
| InterPro `protein2ipr` | Protein-to-entry mapping with residue coordinates | `ftp.ebi.ac.uk/pub/databases/interpro/current_release/protein2ipr.dat.gz` |
| InterPro `interpro.xml` | Entry metadata and entry-level GO terms | `ftp.ebi.ac.uk/pub/databases/interpro/current_release/interpro.xml.gz` |
| GO basic ontology | GO names, aspects, and `is_a` hierarchy | `purl.obolibrary.org/obo/go/go-basic.obo` |
| UniProt REST | Reviewed proteins with taxonomic lineage | `rest.uniprot.org/uniprotkb/stream` |

URLs and paths are configured in `src/plm/data/config.py`.

## Pipeline

```bash
bash scripts/data/run_data_prep.sh
```

| Step | Module | Output |
|---|---|---|
| 0 | `plm.data.download` | `data/raw/` |
| 1 | `plm.data.parse_uniprot` | `data/intermediate/uniprot_{current,old}.json` |
| 2 | `plm.data.parse_protein2ipr` | `data/intermediate/protein2entries.json` |
| 3 | `plm.data.parse_interpro` | `data/intermediate/entry_info.json`, `go_terms.json` |
| 4 | `plm.data.parse_obo` | GO term metadata (merged into `go_terms.json`) |
| 5 | `plm.data.parse_lineage` | `data/intermediate/lineage.json` |
| 6 | `plm.data.build_pool` | `pool.json`, entry frequency, and top-K entries |
| 7 | `plm.data.split_d1` | Sequence-separated split (MMseqs2, $\le 30\%$ identity) |
| 8 | `plm.data.split_d2` | Time-separated split (current vs. `2024_01`) |
| 9 | `plm.data.split_d3` | Species-separated split (phylum/class holdout) |
| 10 | `plm.data.build_intersection`, `aggregate`, `report` | `data/splits/`, `data/aggregated/` |

Key thresholds (`src/plm/data/config.py`): sequence identity $\le 30\%$ with $80\%$ coverage for D1 clustering, global deduplication at $90\%$ identity, protein length 1–1000, top 5,000 InterPro entries, `train_core` target 100,000 proteins, random seed 2025.

## Splits

The training pool satisfies all three separation constraints simultaneously; a single model is evaluated on all four test sets.

| Split | Definition | Size |
|---|---|---|
| `train_core` | pool $\cap$ known at $t_0$ $\setminus$ D1 test $\setminus$ D3 test | ~100k proteins |
| `d1_test` | clusters disjoint from training at 30% sequence identity | 29,964 |
| `time` (`pool \ known_t0`) | proteins absent from the `2024_01` release | 5,759 |
| `d3_test` | held-out taxonomic phyla/classes | 72,934 |
| `inter` | `d1` $\cap$ `time` $\cap$ `d3` | 5,177 |

`data/splits/report.json` records counts and leakage checks for all three constraints. The ID lists are published in `data/splits/` so that the exact evaluation sets can be reconstructed directly.

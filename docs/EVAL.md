# Evaluation

Every evaluation task is posed as a natural-language query. In the zero-shot setting, the model answers directly from the prompt without any task-specific classification head.

## Tasks

| Task | Protein Attribute | Response Form | Metric |
|---|---|---|---|
| `go_mf`, `go_bp`, `go_cc` | GO term association | Yes / No | micro-F1 |
| `ec` | Enzyme class (7 classes) | Class name | macro-F1 (all 7 classes) |
| `sub` | Subcellular localization (10 classes) | Class name | macro-F1 (all 10 classes) |
| `catalytic` | Catalytic activity | Yes / No | micro-F1 |

GO queries pair each protein with a positive term added after the `2024_01` knowledge cutoff and a negative sibling term. Multiclass macro-F1 is computed uniformly over the full candidate class set for every model.

## Test Splits

| Division | Definition | Queries per Task |
|---|---|---|
| `d1` | Sequence-separated (MMseqs2, identity $\le 30\%$) | 2,000 |
| `time` | Annotations added after UniProt `2024_01` | 2,000 (1,678 for `sub`, 1,696 for `ec`) |
| `d3` | Species-separated (held-out phyla/classes) | 2,000 |
| `inter` | Intersection of sequence, time, and species splits | 2,000 |

Each query is evaluated across five prompt variants (`v0`–`v4`). Results are reported as mean $\pm$ standard deviation over the five variants.

## Running Evaluation

```bash
# Single task and split
MODEL=OursQwen LLM_NAME_OR_PATH=Cloud07/Protein-Evidence-Reasoning-4B \
    TASK=sub DIVISION=d1 bash scripts/eval/eval_generalization.sh

# Full benchmark across all tasks and all four splits
MODEL=OursQwen LLM_NAME_OR_PATH=Cloud07/Protein-Evidence-Reasoning-4B \
    TASK=all DIVISION=all TEST_SIZE=0 bash scripts/eval/eval_generalization.sh
```

`eval_generalization.sh` automatically detects visible GPUs, shards inference across them (one process per GPU, no NCCL required), and aggregates metrics via `plm.eval.generalization.metrics`.

## Baselines

All baselines are evaluated on the exact same frozen sample JSONL files and metric functions:

| Baseline | Entry Point | Coverage |
|---|---|---|
| `ESM-2` + head | `baselines/esm2/train.sh`, `baselines/esm2/eval.py` | `ec`, `sub`, `catalytic` |
| `ProtST` + matching head | `baselines/protst/train.sh`, `baselines/protst/eval.sh` | `go_*`, `ec`, `sub`, `catalytic` |
| `InstructProtein` | `MODEL=InstructProtein bash scripts/eval/eval_generalization.sh` | all tasks |
| `ProtT3` | `MODEL=ProtT3 bash scripts/eval/eval_generalization.sh` | all tasks (3 checkpoints) |
| General reasoning LLMs (`GPT-5-mini`, `GPT-6-luna`) | `python -m baselines.gpt.eval_api` | all tasks |

`ProtT3` requires its own virtual environment (`pip install -e ".[prott3]"`) and released checkpoints; pass `PROTT3_ROOT`, `PROTT3_PYTHON`, and `PROT3_CHECKPOINT` as environment variables.

## Regenerating Paper Tables

```bash
python scripts/analysis/render_tables.py
```

This writes `results/tables/{main_4div,finetune_4div,ablation}.tex` from `results/metrics/*.json`.

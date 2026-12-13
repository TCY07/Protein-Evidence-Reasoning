# Reproduction Guide

`scripts/reproduce.sh` provides a single entry point for every stage of the pipeline. Every command honours `PLM_ROOT`, `PYTHON`, `DRY_RUN=1`, and stage-specific environment variables.

```bash
bash scripts/reproduce.sh --help
```

| Command | Description | Compute |
|---|---|---|
| `env` | Download `Qwen3-4B` and `ESM-2 150M`; assemble `models/base` and `models/qwen3_decoder_plm` | CPU / GPU |
| `data` | Download public releases, parse, deduplicate, construct splits, and aggregate | CPU |
| `train-data` | Build Stage 1 slices, distilled reasoning chains, general CoT, RL prompts, and FT data | CPU + API |
| `stage1` | Stage 1 fragment-level projector alignment | Multi-GPU (DeepSpeed) |
| `stage2` | Stage 2 fine-grained comprehension training (LoRA SFT) | Multi-GPU (DeepSpeed) |
| `stage3` | Stage 3 ERO via GRPO/DAPO | Multi-GPU (DeepSpeed + vLLM) |
| `finetune` | Downstream per-task LoRA fine-tuning (6 tasks) | Multi-GPU (DeepSpeed) |
| `eval` | Multi-task generalization evaluation across the four test splits | Multi-GPU (sharded) |
| `tables` | Regenerate paper LaTeX tables from `results/metrics/` | CPU |

## Full Sequence

```bash
export PLM_ROOT=/path/to/Protein-Evidence-Reasoning
export PYTHON=python

bash scripts/reproduce.sh env
bash scripts/reproduce.sh data
# Configure configs/distill_api.yaml (or DASHSCOPE_API_KEY) before distillation
bash scripts/reproduce.sh train-data
bash scripts/reproduce.sh stage1
bash scripts/reproduce.sh stage2
bash scripts/reproduce.sh stage3
bash scripts/reproduce.sh finetune
bash scripts/reproduce.sh eval
bash scripts/reproduce.sh tables
```

## Verification Checks

```bash
# Verify reward parsing and evidence citation matching
python -m plm.reward.selfcheck

# Regenerate LaTeX tables from archived metrics
python scripts/analysis/render_tables.py
```

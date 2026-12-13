# Archived Results

This directory stores the structured evaluation metrics, rendered LaTeX tables, and qualitative case
study outputs reported in the paper:

- `metrics/`: per-cell metrics (`main.{json,csv}`, `finetune.{json,csv}`, `ablation.{json,csv}`)
  across all six tasks and four evaluation splits (sequence-, time-, species-separated, and
  intersection).
- `tables/`: LaTeX tables regenerated from `metrics/` via `python scripts/analysis/render_tables.py`.
- `case_study/`: candidate selection, inputs, model outputs, and reasoning traces for the qualitative
  case study (including Q06GV7).

# Generalizable Protein Understanding through Reasoning over Fine-Grained Evidence

Official implementation of **Generalizable Protein Understanding through Reasoning over Fine-Grained Evidence**.

- **Code**: [https://github.com/TCY07/Protein-Evidence-Reasoning](https://github.com/TCY07/Protein-Evidence-Reasoning)
- **Model Checkpoints**: [https://huggingface.co/Cloud07/Protein-Evidence-Reasoning-4B](https://huggingface.co/Cloud07/Protein-Evidence-Reasoning-4B)

## Overview

This framework couples a frozen protein language model (`ESM-2 150M`) with a reasoning LLM (`Qwen3-4B`) through a lightweight MLP cross-modal projector. Instead of relying on protein-level database labels during general training, the model is trained in three stages using fine-grained functional evidence from InterPro entries:

1. **Stage 1 — Fragment-Level Alignment**: aligns sequence fragments with functional entry descriptions (projector only).
2. **Stage 2 — Fine-Grained Comprehension Training**: LoRA SFT + projector training on reasoning chains linking localized functional evidence to protein-level answers.
3. **Stage 3 — Evidence-Grounded Reasoning Optimization (ERO)**: reinforcement learning (GRPO/DAPO) over verifiable evidence identification and localization tasks.

## Repository Layout

```text
Protein-Evidence-Reasoning/
├── src/plm/
│   ├── data/                    # Public database download, parsing, deduplication, split construction
│   ├── train_data/              # Stage 1 slices, distillation, general CoT, RL prompts, FT data
│   ├── train/                   # Stage 1/2/3 and downstream fine-tuning entry points
│   ├── reward/                  # Stage 3 verifiable reward (parsing, citation matching, correctness)
│   ├── infer/                   # Interactive & batch inference and vLLM rollout
│   ├── model/                   # ESM-2 + MLP projector + Qwen3-4B multimodal architecture
│   └── eval/generalization/     # Multi-task generalization benchmark (tasks, models, runner, metrics)
├── baselines/
│   ├── esm2/                    # Frozen ESM-2 + classification head baseline
│   ├── protst/                  # Frozen ProtST + matching head baseline
│   └── gpt/                     # OpenAI-compatible API evaluation for general reasoning LLMs
├── scripts/
│   ├── setup/                   # Base model download and assembly
│   ├── data/                    # Data preparation and training-corpus construction
│   ├── train/                   # Stage 1/2/3 and downstream fine-tuning scripts
│   ├── eval/                    # Multi-GPU sharded evaluation script
│   ├── analysis/                # Table rendering and case study scripts
│   └── reproduce.sh             # Unified command-line entry point
├── examples/                    # Lightweight runnable test dataset and sample output
├── data/splits/                 # Published protein ID lists and leakage audit report
├── results/                     # Paper metrics, LaTeX tables, and case study outputs
├── configs/                     # DeepSpeed configs and API config template
└── docs/                        # Detailed guides for data, training, evaluation, and reproduction
```

## Installation

Python 3.10+ and a CUDA-enabled PyTorch 2.10 environment are required.

```bash
conda create -n plm python=3.10 -y
conda activate plm

# Install package and core dependencies
pip install -e ".[main]"
# Or equivalently: pip install -r requirements.txt && pip install --no-deps -e .

# Optional extras
pip install -e ".[rl]"        # Stage 3 RL training (TRL + vLLM)
pip install -e ".[protst]"    # ProtST baseline only
```

The `ProtT3` baseline requires an isolated environment due to Transformers version constraints; see [`docs/EVAL.md`](docs/EVAL.md).

## Quickstart (Test Dataset)

A small runnable test set (`examples/test_samples.json`, including protein `Q06GV7` from Figure 5 of the paper) is included to verify installation and demonstrate input/output formats.

```bash
python -m plm.infer.chat batch \
    --llm_name_or_path Cloud07/Protein-Evidence-Reasoning-4B \
    --input examples/test_samples.json \
    --output tmp/example_predictions.json \
    --max_new_tokens 1536
```

- **Input**: JSON list of objects with `message` (containing `<sequence>`) and `protein_sequences` (amino-acid string list).
- **Output**: JSON list with an added `response` field containing the `<think>...</think>` evidence-grounded reasoning trace followed by the final answer. See [`examples/README.md`](examples/README.md) and [`examples/example_output.json`](examples/example_output.json).

## Data Preparation

All training and evaluation datasets are derived from publicly accessible **UniProtKB/Swiss-Prot** (including release `2024_01` for temporal separation), **InterPro**, and **Gene Ontology**.

```bash
bash scripts/reproduce.sh data
```

The exact split ID lists (`train_core`, sequence-, time-, species-separated, and intersection) and leakage checks are provided in `data/splits/` so evaluation sets can be reconstructed without rerunning MMseqs2. See [`docs/DATA.md`](docs/DATA.md).

## Training

All training scripts automatically detect available GPUs via `CUDA_VISIBLE_DEVICES` (or `nvidia-smi`) and adjust gradient accumulation to keep the global batch size constant.

```bash
bash scripts/reproduce.sh env          # Download Qwen3-4B & ESM-2 and assemble base checkpoints
bash scripts/reproduce.sh train-data   # Build Stage 1 slices, distilled CoT, RL prompts, FT data
bash scripts/reproduce.sh stage1       # Stage 1: fragment-level projector alignment
bash scripts/reproduce.sh stage2       # Stage 2: fine-grained comprehension training (LoRA SFT)
bash scripts/reproduce.sh stage3       # Stage 3: ERO via GRPO/DAPO
TASK=go_mf VARIANT=nothink bash scripts/reproduce.sh finetune
```

Use `DRY_RUN=1 bash scripts/reproduce.sh <stage>` to preview commands without executing them. See [`docs/TRAIN.md`](docs/TRAIN.md) and [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Evaluation

Evaluation covers six protein-level tasks (`GO-MF`, `GO-BP`, `GO-CC`, `EC`, 10-class `Subcellular localization`, and `Catalytic activity`) across four generalization splits (`d1` sequence, `time`, `d3` species, and `inter` intersection), averaged over five prompt variants. Binary tasks report micro-F1 and multiclass tasks report macro-F1 averaged over all candidate classes.

```bash
# Full evaluation across all tasks and splits (using released checkpoint or local path)
MODEL=OursQwen LLM_NAME_OR_PATH=Cloud07/Protein-Evidence-Reasoning-4B \
    TASK=all DIVISION=all TEST_SIZE=0 bash scripts/eval/eval_generalization.sh

# Single task and split
MODEL=OursQwen TASK=sub DIVISION=d1 bash scripts/eval/eval_generalization.sh
```

Baselines (`ESM-2`, `ProtST`, `InstructProtein`, `ProtT3`, and OpenAI-compatible general reasoning LLMs such as `GPT-5-mini` / `GPT-6-luna`) are evaluated on the exact same frozen sample files and scoring functions. See [`docs/EVAL.md`](docs/EVAL.md).

## Results

`results/` contains the structured evaluation metrics (`results/metrics/`), rendered LaTeX tables (`results/tables/`), and case study outputs (`results/case_study/`). To regenerate the paper tables from `results/metrics/`:

```bash
python scripts/analysis/render_tables.py
```

## License

MIT License. See [`LICENSE`](LICENSE).

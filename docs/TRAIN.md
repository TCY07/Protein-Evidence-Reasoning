# Training

All training scripts run directly with DeepSpeed on a single node (1 or more GPUs) and automatically detect available GPUs from `CUDA_VISIBLE_DEVICES` or `nvidia-smi`. Environment variables such as `PLM_ROOT`, `NUM_GPUS`, `PER_DEVICE_BATCH_SIZE`, `GLOBAL_BATCH_SIZE`, `CKPT`, `TASK`, and `OUTPUT_DIR` can be overridden from the command line.

## Training Data Construction

### Stage 1: Fragment-Level Alignment Slices

`plm.train_data.build_stage1` extracts annotated sequence fragments (length 20–1000) from training proteins and pairs each fragment with a question–answer template covering entry name, type, description, or entry-level GO terms (99,625 pairs covering 4,497 eligible entries).

### Stage 2: Distilled Reasoning Chains

`plm.train_data.distill_step1` and `distill_step2` generate evidence-grounded reasoning chains using an OpenAI-compatible teacher API (85,751 domain examples). At training time, these are mixed with 51,000 general reasoning examples and 34,000 Stage 1 fragment descriptions (50:30:20 ratio).

Configure the teacher API in `configs/distill_api.yaml` (copied from `configs/distill_api.example.yaml`, or via `DASHSCOPE_API_KEY` / `DASHSCOPE_BASE_URL`):

```bash
TRAIN_DATA_LIMIT="" bash scripts/data/build_train_data.sh
bash scripts/data/build_general_cot.sh
bash scripts/data/subsample_train_data.sh
```

### Stage 3: Verifiable Evidence Prompts

`plm.train_data.build_rl_prompts` builds prompts for nine entry-level verifiable tasks and a ground-truth index (`gt_index.jsonl`) derived strictly from InterPro entries and sequences (no protein-level labels).

```bash
bash scripts/data/build_rl_data.sh
```

## Stage 1: Fragment-Level Alignment

Trains only the cross-modal projector (`ESM-2` and `Qwen3-4B` frozen; global batch size 16, ZeRO-3, `lr=1e-3`, 1 epoch).

```bash
bash scripts/train/train_stage1.sh
```

## Stage 2: Fine-Grained Comprehension Training

Trains LoRA adapters (`r=64`, `alpha=32`, `dropout=0.05`) on `Qwen3-4B` together with the projector (`ESM-2` frozen; max length 4,096, bf16, ZeRO-2, `lr=1e-4`, 1 epoch).

```bash
bash scripts/train/train_stage2.sh
```

## Stage 3: Evidence-Grounded Reasoning Optimization (ERO)

Optimizes LoRA adapters and the projector via GRPO/DAPO (`8` completions per prompt, `lr=5e-6`, cosine schedule, max 1,536 completion tokens, ZeRO-3 with vLLM rollout).

```bash
python scripts/setup/build_vllm_base.py
bash scripts/data/build_rl_data.sh
bash scripts/train/train_stage3_grpo.sh
```

## Downstream Task-Specific Fine-Tuning

Trains one task-specific LoRA adapter per downstream task starting from the Stage 3 checkpoint (default `VARIANT=nothink`, direct-answer format):

```bash
TASK=go_mf VARIANT=nothink bash scripts/train/train_finetune.sh
```

Supported tasks: `go_mf`, `go_bp`, `go_cc`, `ec`, `sub`, `catalytic`.

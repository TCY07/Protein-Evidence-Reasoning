# ProtST Frozen Encoder + Matching Head Baseline

Representation-learning baseline that freezes both towers of `ProtST-ESM2` (protein encoder and
PubMedBERT text encoder) and trains a lightweight matching head over paired embeddings.

| Task | Candidate Texts | Prediction |
|---|---|---|
| `go_bp` / `go_mf` / `go_cc` | Query GO term name | Thresholded binary probability (`Yes` / `No`) |
| `sub` | 10 subcellular localization class names | Highest-scoring class |
| `ec` | 7 top-level enzyme class names | Highest-scoring class |
| `catalytic` | Catalytically active vs. inactive statements | Highest-scoring class |

## Alignment with the Main Evaluation Protocol

1. **Identical ground truth**: training pairs and evaluation labels are constructed from the same
   task builders (`plm.eval.generalization.tasks`).
2. **Identical evaluation samples**: inference reads the shared `samples_*.jsonl` files and reports
   metrics through `plm.eval.generalization.metrics`.

## Standalone Encoder Without `torchdrug` C++ Extensions

To avoid compiled `torch_scatter` / `torch_cluster` ABI dependencies, `encoder.py` directly
assembles the equivalent ProtST architecture from the pretrained checkpoint: `fair-esm` ESM-2-650M
with mean pooling on the protein side and Hugging Face `PubMedBERT` on the text side, each followed
by the corresponding MLP projection head.

## Usage

```bash
export PYTHONPATH="$(pwd)/src:$(pwd):${PYTHONPATH:-}"

# 1) Build shared evaluation samples (skipped if already present)
python -m plm.eval.generalization.runner build --task go --division d1 --out_dir tmp/eval_finetune_nothink/go_bp/full

# 2) Train matching heads (single GPU; tasks share a protein embedding cache)
bash baselines/protst/train.sh
TASKS=go_bp bash baselines/protst/train.sh           # single task

# 3) Run inference (writes results_ProtST_*.jsonl)
bash baselines/protst/eval.sh

# 4) Compute metrics
python -m plm.eval.generalization.metrics --model ProtST --task go --scoring classify --seed 2025 --field predict
```

Training flags (`train.py`): `--epochs` (default 5), `--batch_size` (256), `--lr` (1e-3),
`--pos_cap` (max positive GO terms per protein, default 10). Best checkpoints are saved to
`models/protst_baseline/{task}_classifier.pt`.

## Files

| File | Description |
|---|---|
| `common.py` | Task builders, candidate texts, and shared sample/result path conventions |
| `encoder.py` | Frozen ProtST dual-tower encoder (ESM-2-650M + PubMedBERT) |
| `data.py` | Training pair construction and incremental protein embedding cache |
| `model.py` | `PairClassifier`: 2-layer MLP over concatenated protein/text features |
| `train.py` | Streaming training over `data/aggregated/train_core.json` |
| `eval.py` | Evaluation over shared `samples_*.jsonl` files |
| `train.sh` / `eval.sh` | Single-GPU training and evaluation entry-point scripts |

# Model Checkpoints

Pretrained and trained weights are not stored in this Git repository.

## Released Checkpoint

The trained model checkpoint is publicly hosted on Hugging Face:

- **Hugging Face**: [https://huggingface.co/Cloud07/Protein-Evidence-Reasoning-4B](https://huggingface.co/Cloud07/Protein-Evidence-Reasoning-4B)

You can pass `Cloud07/Protein-Evidence-Reasoning-4B` directly to `--llm_name_or_path` for inference or evaluation, or download it locally via `huggingface-cli download`.

## Local Checkpoint Layout (When Training from Scratch)

| Path | Role |
|---|---|
| `models/Qwen3-4B/` | Reasoning LLM backbone (`Qwen/Qwen3-4B`) |
| `models/esm2_t30/` | Protein encoder (`facebook/esm2_t30_150M_UR50D`) |
| `models/base/` | Assembled multimodal base (`Qwen3-4B` + `ESM-2 150M` + projector + `<sequence>` token) |
| `models/qwen3_decoder_plm/` | Pure Qwen3 decoder aligned to the PLM vocabulary (for Stage 3 vLLM rollout) |
| `models/stage1/` | Stage 1 fragment-level alignment checkpoint |
| `models/stage2/` | Stage 2 fine-grained comprehension checkpoint |
| `models/stage3/` | Stage 3 ERO (GRPO/DAPO) checkpoint |
| `models/finetune_nothink/<task>/` | Task-specific downstream LoRA adapters |

## Obtaining Base Models

```bash
python scripts/setup/download_base_models.py
python scripts/setup/build_base.py
python scripts/setup/build_vllm_base.py
```

For baseline weights (`ProtST`, `ProtT3`, `InstructProtein`), see `baselines/protst/README.md` and `docs/EVAL.md`.

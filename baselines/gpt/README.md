# General Reasoning LLM Baselines (OpenAI-Compatible API)

This module evaluates general-purpose reasoning LLMs (e.g., `GPT-5-mini`, `GPT-6-luna`) on the exact
same frozen evaluation queries produced by `plm.eval.generalization.runner build`.

## Usage

Set your API key via environment variable (never commit keys to the repository):

```bash
export OPENAI_API_KEY="sk-..."
# Optional: export OPENAI_BASE_URL="https://api.openai.com/v1"

python -m baselines.gpt.eval_api \
    --samples tmp/eval_generalization/full/samples_ec_d1_seed2025.jsonl \
    --output tmp/eval_gpt/ec_d1_gpt5_mini.jsonl \
    --model gpt-5-mini \
    --reasoning-effort medium \
    --concurrency 4
```

Predictions are scored under the same binary micro-F1 and multiclass macro-F1 (averaged over all
candidate classes) definitions as `plm.eval.generalization.metrics`.

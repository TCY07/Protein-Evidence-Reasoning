# Test Dataset & Quickstart Inference Example

This directory provides a small, self-contained test dataset (`test_samples.json`) containing three
real protein queries (including `Q06GV7` from Figure 5 of the paper) for verifying installation and
running inference.

## Input format (`test_samples.json`)

A JSON array of query objects. Each object contains:

- `protein_id`: UniProt accession ID (metadata).
- `question_id`: Query tag (metadata).
- `message`: Chat message list where `<sequence>` marks the position of the protein sequence.
- `protein_sequences`: List of amino-acid sequences corresponding to each `<sequence>` placeholder.

## Running batch inference

Using the released Hugging Face checkpoint (`Cloud07/Protein-Evidence-Reasoning-4B`) or a local
checkpoint path:

```bash
python -m plm.infer.chat batch \
    --llm_name_or_path Cloud07/Protein-Evidence-Reasoning-4B \
    --input examples/test_samples.json \
    --output tmp/example_predictions.json \
    --max_new_tokens 1536
```

## Output format (`example_output.json`)

The output is a JSON array mirroring the input objects with an added `response` field containing the
model's `<think>...</think>` reasoning trace over fine-grained functional evidence followed by the
final protein-level answer. See `example_output.json` for a sample output on `Q06GV7`.

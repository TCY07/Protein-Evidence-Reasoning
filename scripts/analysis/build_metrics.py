"""Aggregate per-query evaluation outputs into results/metrics/{main,finetune,ablation}.{json,csv}.

Inputs: evaluation output root (set via --archive or EVAL_ARCHIVE, default: tmp/eval).
Outputs: results/metrics/{main,finetune,ablation}.{json,csv}.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from plm.eval.generalization.metrics import load_results, prompt_summary  # noqa: E402

TASKS = ("go_mf", "go_bp", "go_cc", "ec", "sub", "catalytic")
DIVISIONS = ("d1", "time", "d3", "inter")

MAIN_ROWS = (
    ("ProtT3 (PDB-QA)", "ProtT3", "main"),
    ("ProtT3 (Swiss-Prot)", "ProtT3", "prott3_swiss"),
    ("ProtT3 (OntoProtein)", "ProtT3", "prott3_onto"),
    ("InstructProtein", "InstructProtein", "main"),
    ("Ours (Full)", "OursQwen", "main"),
)

FINETUNE_ROWS = (
    ("ESM-2", "ESM2", "finetune", None),
    ("ProtST", "ProtST", "finetune", None),
    ("InstructProtein (zero-shot)", "InstructProtein", "main", "v0"),
    ("Ours (Full) + fine-tuning", "OursQwen", "finetune", None),
)

ABLATION_ROWS = (
    ("Stage 1", "OursQwen", "ablation/stage1_only"),
    ("Stage 2", "OursQwen", "ablation/no_stage3"),
    ("Full", "OursQwen", "main"),
)


def field_for(task: str) -> str:
    return "predict" if task == "function" else "predict_ft"


def summarize(archive: Path, root: str, model: str, task: str) -> dict:
    path = archive / root / task / "full"
    if not path.is_dir():
        return {}
    records = load_results(str(path), model, seed=2025)
    if not records:
        return {}
    return prompt_summary(records, field_for(task))


def collect(archive: Path, rows) -> list[dict]:
    out: list[dict] = []
    for label, model, root, *rest in rows:
        prompt_id = rest[0] if rest else None
        for task in TASKS:
            summary = summarize(archive, root, model, task)
            for division in DIVISIONS:
                entry = summary.get(division, {}).get(task)
                if not entry:
                    continue
                if prompt_id is not None:
                    score = entry.get("per_prompt", {}).get(prompt_id, {}).get("score")
                    mean, std = score, None
                else:
                    mean, std = entry.get("mean"), entry.get("std")
                out.append(
                    {
                        "method": label,
                        "division": division,
                        "task": task,
                        "mean": mean,
                        "std": std,
                        "n": entry.get("n"),
                        "metric": entry.get("metric"),
                    }
                )
    return out


def write(records: list[dict], out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["method", "division", "task", "mean", "std", "n", "metric"]
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root",
        default=os.environ.get("EVAL_ARCHIVE", str(REPO_ROOT / "tmp" / "eval")),
        help="Evaluation output root directory (default: tmp/eval)",
    )
    parser.add_argument(
        "--out-dir", default=str(REPO_ROOT / "results" / "metrics")
    )
    args = parser.parse_args()

    archive = Path(args.eval_root)
    out_dir = Path(args.out_dir)
    if not archive.is_dir():
        raise SystemExit(f"评测归档目录不存在：{archive}")

    main_records = collect(archive, MAIN_ROWS)
    finetune_records = collect(archive, FINETUNE_ROWS)
    ablation_records = collect(archive, ABLATION_ROWS)

    write(main_records, out_dir, "main")
    write(finetune_records, out_dir, "finetune")
    write(ablation_records, out_dir, "ablation")
    print(f"写入 {out_dir}/main|finetune|ablation.{{json,csv}}")


if __name__ == "__main__":
    main()

"""Render LaTeX tables from results/metrics/*.json.

Outputs:
  - results/tables/main_4div.tex      (Zero-shot 6-task breakdown across 4 test sets)
  - results/tables/finetune_4div.tex  (Task-specific fine-tuning across 4 test sets)
  - results/tables/ablation.tex       (Training stage ablation on sequence-separated split)
"""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = REPO_ROOT / "results" / "metrics"
OUT_DIR = REPO_ROOT / "results" / "tables"

TASKS = ("go_mf", "go_bp", "go_cc", "ec", "sub", "catalytic")
HEAD = ("GO-MF", "GO-BP", "GO-CC", "EC", "Subcell. loc.", "Catalytic")
ABLATION_TASKS = ("go_mf", "ec", "sub", "catalytic")
ABLATION_HEAD = ("GO-MF", "EC", "Subcell. loc.", "Catalytic")

DIVISIONS = (
    ("d1", "Sequence-separated test set"),
    ("time", "Time-separated test set"),
    ("d3", "Species-separated test set"),
    ("inter", "Intersection of the three separations"),
)

MAIN_ROWS = (
    "ProtT3 (PDB-QA)",
    "ProtT3 (Swiss-Prot)",
    "ProtT3 (OntoProtein)",
    "InstructProtein",
    "GPT-5-mini",
    "GPT-6-luna",
    "Ours (Full)",
)
FINETUNE_ROWS = (
    "ESM-2",
    "ProtST",
    "InstructProtein (zero-shot)",
    "Ours (Full) + fine-tuning",
)
ABLATION_ROWS = ("Stage 1", "Stage 2", "Full")


def load(name: str) -> dict[tuple[str, str, str], dict]:
    records = json.loads((METRICS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return {(r["method"], r["division"], r["task"]): r for r in records}


def pct(value: float, digits: int) -> str:
    scaled = Decimal(str(round(value, 4))) * 100
    return str(scaled.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def fmt(entry: dict | None, digits: int = 1, with_std: bool = True) -> str:
    if not entry or entry.get("mean") is None:
        return "---"
    mean = pct(entry["mean"], digits)
    if not with_std or entry.get("std") is None:
        return mean
    return f"{mean}$_{{\\pm {pct(entry['std'], digits)}}}$"


def wide_table(
    rows,
    metrics: dict,
    *,
    digits: int,
    caption: str,
    label: str,
    with_std: bool,
    divisions=DIVISIONS,
) -> str:
    ncols = 1 + len(TASKS)
    colspec = "l" + "c" * len(TASKS)
    out = [
        "\\begin{table*}[ht]",
        f"\\caption{{{caption}}}\\label{{{label}}}",
        "\\tabcolsep=0pt%%",
        "\\small",
        f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{colspec}@{{\\extracolsep{{\\fill}}}}}}",
        "\\toprule",
        "Method & " + " & ".join(HEAD) + " \\\\",
    ]
    for division, title in divisions:
        out.append("\\midrule")
        out.append(f"\\multicolumn{{{ncols}}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for method in rows:
            cells = [
                fmt(metrics.get((method, division, task)), digits, with_std)
                for task in TASKS
            ]
            out.append(f"{method} & " + " & ".join(cells) + " \\\\")
    out += ["\\botrule", "\\end{tabular*}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def ablation_table(metrics: dict) -> str:
    out = [
        "\\begin{table}[t]",
        "\\caption{Ablation study on the sequence-separated test set (F1 $\\times$ 100, standard deviation in subscript). "
        "\\textit{Stage 1}: model trained after Stage 1; \\textit{Stage 2}: model trained after Stage 2; "
        "\\textit{Full}: the complete three-stage model.}\\label{ablation_micro}",
        "\\centering\\scriptsize",
        "\\setlength{\\tabcolsep}{0pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcccc@{}}",
        "\\toprule",
        "Variant & " + " & ".join(ABLATION_HEAD) + " \\\\",
        "\\midrule",
    ]
    for method in ABLATION_ROWS:
        cells = [fmt(metrics.get((method, "d1", task)), digits=1, with_std=True) for task in ABLATION_TASKS]
        out.append(f"{method} & " + " & ".join(cells) + " \\\\")
    out += ["\\botrule", "\\end{tabular*}", "\\end{table}"]
    return "\n".join(out) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    main_caption = (
        "Zero-shot performance on the four test sets across six tasks (F1 $\\times$ 100). "
        "Values are the mean over the five prompt variants, with the standard deviation as a subscript. "
        "Binary tasks report micro-F1 and multiclass tasks (EC, subcellular localization) report macro-F1 "
        "averaged over all candidate classes."
    )
    (OUT_DIR / "main_4div.tex").write_text(
        wide_table(
            MAIN_ROWS,
            load("main"),
            digits=1,
            caption=main_caption,
            label="main_results",
            with_std=True,
        ),
        encoding="utf-8",
    )

    finetune_caption = (
        "Fine-tuned performance on the four test sets across six tasks (F1 $\\times$ 100). "
        "ESM-2 and ProtST attach task-specific heads, and our model uses a separate LoRA adapter per task; "
        "all supervised methods share the training pool and evaluation samples. "
        "InstructProtein is shown zero-shot under its official prompt for reference."
    )
    (OUT_DIR / "finetune_4div.tex").write_text(
        wide_table(
            FINETUNE_ROWS,
            load("finetune"),
            digits=2,
            caption=finetune_caption,
            label="fine-tune",
            with_std=False,
        ),
        encoding="utf-8",
    )

    (OUT_DIR / "ablation.tex").write_text(
        ablation_table(load("ablation")),
        encoding="utf-8",
    )
    print(f"Wrote tables to {OUT_DIR}")


if __name__ == "__main__":
    main()

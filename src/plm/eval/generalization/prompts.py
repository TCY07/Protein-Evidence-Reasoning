"""评测 prompt 变体集：每个任务 5 条，用于多 prompt 的均值/方差评测。

v0 是锚点：有官方模板的任务（GO、sub）取 InstructProtein 官方评测脚本里的逐字模板，
其余任务沿用现有模板。v1–v4 是同义改写，只改变问题措辞，不改变命题、真值与答案空间。

变体自带 `answer_lead_in`（答案引导前缀）时覆盖任务默认值——官方模板把引导前缀写在
`Output:` 之后（`Based on the record, the answer is` / `The protein is located in`），
逐字纳入时须一并带上；变体不指定时沿用任务默认前缀（见 `tasks.TASKS` 的 `lead_in`）。

多 prompt 评测按 (任务, 变体) 分别打分，再由指标层给出均值和标准差。
"""

from dataclasses import dataclass, replace

from plm.eval.generalization.schema import Sample


@dataclass(frozen=True)
class PromptVariant:
    """一条 prompt 变体。

    question 含 `{term}` 占位符（不引用术语的变体不含该占位符，格式化时无副作用）；
    answer_lead_in 为 None 表示沿用任务默认的答案引导前缀。
    """

    id: str
    question: str
    answer_lead_in: str | None = None


# 官方模板自带的答案引导前缀（InstructProtein benchmarks/scripts）
_OFFICIAL_GO_LEAD_IN = "Based on the record, the answer is"
_OFFICIAL_SUB_LEAD_IN = "The protein is located in"

# GO 判定：官方模板对所有 aspect 共用同一问句
_GO_VARIANTS = (
    PromptVariant("v0", "Does the protein associate with {term}?", _OFFICIAL_GO_LEAD_IN),
    PromptVariant("v1", "Based on the amino acid sequence, is this protein associated with {term}? Answer only Yes or No."),
    PromptVariant("v2", 'Does this protein have the property "{term}"? Reply with a single word: Yes or No.'),
    PromptVariant("v3", "Given only its sequence, determine whether {term} applies to this protein. Answer Yes or No."),
    PromptVariant("v4", "Is {term} one of the annotations of this protein? Answer only Yes or No."),
)

PROMPT_VARIANTS: dict[str, tuple[PromptVariant, ...]] = {
    **{f"go_{key}": _GO_VARIANTS for key in ("mf", "bp", "cc")},
    "sub": (
        PromptVariant("v0", "What cellular components is the protein located in?", _OFFICIAL_SUB_LEAD_IN),
        PromptVariant("v1", "Where is this protein localized within the cell?"),
        PromptVariant("v2", "Which subcellular compartment does this protein localize to? Answer with the compartment name only."),
        PromptVariant("v3", "Based on its sequence, predict the subcellular localization of this protein."),
        PromptVariant("v4", "Identify the cellular component this protein is associated with."),
    ),
    "catalytic": (
        PromptVariant("v0", "Is this protein likely to be catalytically active? Answer with yes or no."),
        PromptVariant("v1", "Based on its sequence, does this protein have catalytic activity? Answer only Yes or No."),
        PromptVariant("v2", "Does this protein catalyze a chemical reaction? Reply with a single word: Yes or No."),
        PromptVariant("v3", "Determine whether this protein is catalytically active. Answer Yes or No."),
        PromptVariant("v4", "Is this protein an enzyme with catalytic activity? Answer only Yes or No."),
    ),
    "function": (
        PromptVariant("v0", "Describe the function of this protein."),
        PromptVariant("v1", "What is the biological function of this protein?"),
        PromptVariant("v2", "Based on the amino acid sequence, describe what this protein does."),
        PromptVariant("v3", "Provide a description of this protein's molecular function."),
        PromptVariant("v4", "Summarize the functional role of this protein from its sequence."),
    ),
    "ec": (
        PromptVariant("v0", "Which enzyme class does this protein belong to?"),
        PromptVariant("v1", "Based on its sequence, what is the enzyme class of this protein?"),
        PromptVariant("v2", "Classify this protein into one of the seven enzyme classes (EC 1-7)."),
        PromptVariant("v3", "What is the top-level EC classification of this protein?"),
        PromptVariant("v4", "Determine the primary enzyme class of this protein from its sequence."),
    ),
}


def expand_variants(
    samples: list[Sample], only: tuple[str, ...] | None = None
) -> list[Sample]:
    """把每条命题展开成 prompt 变体样本，只有问题文本与引导前缀不同。

    ``only`` 限定展开哪些变体（如 ``("v0",)`` 只取官方模板），默认展开全部。

    同一命题的各变体共用 protein_id / label / term，指标层据此按变体分组后可直接求
    均值与标准差，无需对齐样本集合。
    """
    known = {variant.id for variants in PROMPT_VARIANTS.values() for variant in variants}
    if only is not None and (unknown := set(only) - known):
        raise ValueError(f"未知 prompt 变体：{sorted(unknown)}；可选 {sorted(known)}")

    expanded: list[Sample] = []
    for sample in samples:
        for variant in PROMPT_VARIANTS[sample.task]:
            if only is not None and variant.id not in only:
                continue
            expanded.append(
                replace(
                    sample,
                    question=variant.question.format(term=sample.term),
                    lead_in=(
                        sample.lead_in if variant.answer_lead_in is None else variant.answer_lead_in
                    ),
                    prompt_id=variant.id,
                )
            )
    return expanded

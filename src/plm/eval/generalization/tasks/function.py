"""功能描述任务：根据序列生成蛋白的功能描述文本。

参考文本取自清洗后的 `CC -!- FUNCTION` 注释，作为 BLEU 的唯一参考。
"""

from plm.eval.generalization.schema import Sample
from plm.eval.generalization.tasks.localization import clean_cc_text
from plm.train_data.questions import ATTRIBUTE_QUESTIONS

QUESTION = ATTRIBUTE_QUESTIONS["function"][0]


def build_function_samples(record: dict) -> list[Sample]:
    """为一个蛋白构造一条功能描述生成样本；无 function 注释时返回空列表。"""
    reference = clean_cc_text(((record.get("labels") or {}).get("function")) or "")
    if not reference:
        return []
    return [
        Sample(
            protein_id=record.get("id", ""),
            sequence=record.get("sequence", ""),
            task="function",
            label=reference,
            question=QUESTION,
        )
    ]

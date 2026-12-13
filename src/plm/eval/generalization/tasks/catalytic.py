"""催化活性任务：判断蛋白是否具有催化活性。

真值为 `CC -!- CATALYTIC ACTIVITY` 注释是否非空；负例是「无注释」而非「经证实无活性」。
"""

from plm.eval.generalization.schema import Sample

QUESTION = "Is this protein likely to be catalytically active? Answer with yes or no."


def build_catalytic_samples(record: dict) -> list[Sample]:
    """为一个蛋白构造一条催化活性判定样本（有注释与无注释的蛋白都会产出）。"""
    has_activity = bool(((record.get("labels") or {}).get("catalytic_activity")) or "")
    return [
        Sample(
            protein_id=record.get("id", ""),
            sequence=record.get("sequence", ""),
            task="catalytic",
            label="Yes" if has_activity else "No",
            question=QUESTION,
        )
    ]

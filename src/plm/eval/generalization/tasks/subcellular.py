"""Subcellular localization task: 10-class localization (sub)."""

from plm.eval.generalization.schema import Sample
from plm.eval.generalization.tasks.localization import map_localization
from plm.train_data.questions import ATTRIBUTE_QUESTIONS

SUB_QUESTION = ATTRIBUTE_QUESTIONS["subcellular"][0]


def build_subcellular_samples(record: dict) -> list[Sample]:
    """Build a 10-class subcellular localization sample for a protein.

    Returns an empty list if the protein has multiple or unmapped localizations.
    """
    class_name = map_localization(((record.get("labels") or {}).get("subcellular")) or "")
    if class_name is None:
        return []

    protein_id = record.get("id", "")
    sequence = record.get("sequence", "")
    return [
        Sample(
            protein_id=protein_id,
            sequence=sequence,
            task="sub",
            label=class_name,
            question=SUB_QUESTION,
            term=class_name,
        ),
    ]

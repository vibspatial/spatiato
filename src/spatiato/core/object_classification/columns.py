"""Table names that the Object Classification core modules share.

The user names an annotation column; its prediction and confidence columns,
and the colors of each, are derived from that name, so two classifications
never share a column. See `docs/development/annotation_columns.md` for the
whole contract.
"""

from __future__ import annotations

CLASSIFIER_CONFIG_KEY = "classifier_config"
"""The `uns` key mapping each prediction column to the entry of the classifier that wrote it."""


def prediction_column(annotation_column: str) -> str:
    """Return the prediction column of the annotation column `annotation_column`."""
    return f"{annotation_column}_pred"


def prediction_confidence_column(pred_class_column: str) -> str:
    """Return the confidence column that goes with the prediction column `pred_class_column`."""
    return f"{pred_class_column}_confidence"

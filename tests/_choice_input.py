"""Choose in a `SearchableChoiceInput` as a user does, shared by the widget tests."""

from __future__ import annotations

from spatiato.widgets.common.inputs import SearchableChoiceInput


def choose(choice_input: SearchableChoiceInput, text: str) -> None:
    """Type `text` in the input and press Return."""
    choice_input.setText(text)
    choice_input.returnPressed.emit()

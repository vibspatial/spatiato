from __future__ import annotations

from html import unescape

import pytest
from qtpy.QtWidgets import QDialog, QLabel, QPushButton

from spatiato.widgets.object_classification.remove_class_dialog import build_remove_class_dialog


@pytest.mark.parametrize(
    ("count", "has_more_regions", "question"),
    [
        (1, False, '1 object has "CD8+". Remove the class and clear its annotation?'),
        (1234, False, '1,234 objects have "CD8+". Remove the class and clear their annotations?'),
        (1, True, '1 object in the whole table has "CD8+". Remove the class and clear its annotation?'),
        (1234, True, '1,234 objects in the whole table have "CD8+". Remove the class and clear their annotations?'),
    ],
)
def test_the_question_says_how_many_objects_lose_their_class(
    qtbot, count: int, has_more_regions: bool, question: str
) -> None:
    dialog = build_remove_class_dialog("CD8+", count, has_more_regions=has_more_regions)
    qtbot.addWidget(dialog)

    assert question in unescape(dialog.findChild(QLabel, "remove_class_question").text())


@pytest.mark.parametrize(
    ("button_name", "result"),
    [
        ("remove_class_confirm_button", QDialog.DialogCode.Accepted),
        ("remove_class_cancel_button", QDialog.DialogCode.Rejected),
    ],
)
def test_only_remove_accepts(qtbot, button_name: str, result: QDialog.DialogCode) -> None:
    dialog = build_remove_class_dialog("CD8+", 2)
    qtbot.addWidget(dialog)

    dialog.findChild(QPushButton, button_name).click()

    assert dialog.result() == result


def test_return_cancels(qtbot) -> None:
    dialog = build_remove_class_dialog("CD8+", 2)
    qtbot.addWidget(dialog)

    assert dialog.findChild(QPushButton, "remove_class_cancel_button").isDefault()

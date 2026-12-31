"""The question before a class that objects have is removed.

Removing a class also clears the annotations of its objects, so the widget
asks first. A class that no object has is removed without a question::

    ┌ Remove Class ───────────────────────────────────┐
    │  Remove Class?                                  │
    │  1,234 objects have "CD8+". Remove the class    │
    │  and clear their annotations?                   │
    │                                                 │
    │                          [ Remove ] [ Cancel ]  │
    └─────────────────────────────────────────────────┘

Only "Remove" removes the class. "Cancel" is the default button, so pressing
Return removes nothing. This module only asks; the widget changes the table.
"""

from __future__ import annotations

from qtpy.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from spatiato.widgets.common.status_card import set_status_card
from spatiato.widgets.common.stylesheets import SECONDARY_BUTTON_STYLESHEET, WARNING_BUTTON_STYLESHEET


def confirm_remove_class(
    class_name: str, count: int, parent: QWidget | None = None, *, has_more_regions: bool = False
) -> bool:
    """Ask whether to remove a class that `count` objects have, which clears their annotations.

    The count is that of the whole table. With `has_more_regions`, the
    question says so: some of the objects can then be in another region.
    """
    dialog = build_remove_class_dialog(class_name, count, parent, has_more_regions=has_more_regions)
    return dialog.exec() == QDialog.DialogCode.Accepted


def build_remove_class_dialog(
    class_name: str, count: int, parent: QWidget | None = None, *, has_more_regions: bool = False
) -> QDialog:
    """Return the dialog of `confirm_remove_class(...)`; Cancel is its default button."""
    where = " in the whole table" if has_more_regions else ""
    if count == 1:
        question = f'1 object{where} has "{class_name}". Remove the class and clear its annotation?'
    else:
        question = f'{count:,} objects{where} have "{class_name}". Remove the class and clear their annotations?'

    dialog = QDialog(parent)
    dialog.setWindowTitle("Remove Class")
    dialog.setModal(True)
    dialog.setMinimumWidth(420)

    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(10)

    warning_card = QLabel()
    warning_card.setObjectName("remove_class_question")
    warning_card.setWordWrap(True)
    set_status_card(warning_card, title="Remove Class?", lines=[question], kind="warning")
    layout.addWidget(warning_card)

    button_row = QHBoxLayout()
    button_row.setSpacing(10)
    button_row.addStretch(1)
    remove_button = QPushButton("Remove")
    remove_button.setObjectName("remove_class_confirm_button")
    remove_button.setStyleSheet(WARNING_BUTTON_STYLESHEET)
    remove_button.clicked.connect(dialog.accept)
    cancel_button = QPushButton("Cancel")
    cancel_button.setObjectName("remove_class_cancel_button")
    cancel_button.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)
    cancel_button.clicked.connect(dialog.reject)
    cancel_button.setDefault(True)
    button_row.addWidget(remove_button)
    button_row.addWidget(cancel_button)
    layout.addLayout(button_row)
    return dialog

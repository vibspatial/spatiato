from __future__ import annotations

from spatiato.widgets.common.stylesheets import build_input_control_stylesheet
from spatiato.widgets.common.theme import (
    WIDGET_DISABLED_TEXT_COLOR,
    WIDGET_PANEL_MUTED_COLOR,
    WIDGET_TEXT_COLOR,
    WIDGET_TEXT_MUTED_COLOR,
    WIDGET_TEXT_SECONDARY_COLOR,
)

INPUT_CONTROL_STYLESHEET = build_input_control_stylesheet("QComboBox")
# The card of an element shows under the element's row, in the box of its
# section's element list, so the card has no box of its own.
ELEMENT_CARD_STYLESHEET = "QFrame[spatiatoViewerDetailPanel='true'] { background: transparent; border: 0px; }"
SUMMARY_LABEL_STYLESHEET = f"color: {WIDGET_TEXT_SECONDARY_COLOR}; font-weight: 500;"
EMPTY_STATE_STYLESHEET = f"color: {WIDGET_TEXT_MUTED_COLOR}; font-weight: 500;"
# A container that lets the card background show through, such as a list of
# loaded layers.
TRANSPARENT_PANEL_STYLESHEET = "QWidget { background: transparent; }"
# A small heading inside a card, such as the count of loaded layers. Give the
# label `set_small_text(...)` too: the type scale sets its size.
SUBSECTION_LABEL_STYLESHEET = f"color: {WIDGET_TEXT_MUTED_COLOR}; font-weight: 600;"
# A button on the line of a small heading, such as "Remove all": flat until
# hovered, in the heading's font, so that the line reads as one. Give the
# button `set_small_text(...)` too.
SUBSECTION_BUTTON_STYLESHEET = (
    "QPushButton { background: transparent; border: 0px; border-radius: 4px; padding: 2px 6px; "
    f"color: {WIDGET_TEXT_MUTED_COLOR}; font-weight: 600; }}"
    f"QPushButton:hover {{ background-color: {WIDGET_PANEL_MUTED_COLOR}; color: {WIDGET_TEXT_COLOR}; }}"
    f"QPushButton:disabled {{ color: {WIDGET_DISABLED_TEXT_COLOR}; }}"
)

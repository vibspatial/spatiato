from __future__ import annotations

from spatiato.widgets.shared_styles import (
    WIDGET_TEXT_MUTED_COLOR,
    WIDGET_TEXT_SECONDARY_COLOR,
    build_input_control_stylesheet,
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
# A small heading inside a card, such as the count of loaded layers.
SUBSECTION_LABEL_STYLESHEET = f"color: {WIDGET_TEXT_MUTED_COLOR}; font-size: 11px; font-weight: 600;"

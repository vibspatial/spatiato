"""The segmented control: a choice of exactly one of a few options."""

from __future__ import annotations

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QPushButton, QSizePolicy, QWidget

from spatiato.widgets.common.theme import (
    WIDGET_BORDER_COLOR,
    WIDGET_BORDER_STRONG_COLOR,
    WIDGET_DISABLED_TEXT_COLOR,
    WIDGET_PANEL_MUTED_COLOR,
    WIDGET_SURFACE_COLOR,
    WIDGET_TEXT_COLOR,
    WIDGET_TEXT_MUTED_COLOR,
)

# The dynamic property that marks a segmented control's track, so that its rule
# reaches no other frame.
_SEGMENTED_CONTROL_PROPERTY = "spatiatoSegmentedControl"
# The track is inset like an input field, and as high: its border, margins and
# segments add up to the border, padding and minimum height of an input field.
# The padding replaces the one napari gives a frame.
_SEGMENTED_TRACK_STYLESHEET = (
    f"QFrame[{_SEGMENTED_CONTROL_PROPERTY}='true'] {{"
    f"background-color: {WIDGET_SURFACE_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    "border-radius: 8px; "
    "padding: 0px;}"
)
_SEGMENTED_TRACK_MARGIN = 2
# The segments are push buttons: a tool button adds a margin of its own around
# its text, which would make the control higher than an input field. The
# selected segment is a lighter neutral, not the accent: the accent marks the
# active layer's row and an open section's header.
_SEGMENT_STYLESHEET = (
    "QPushButton {"
    "background: transparent; "
    "border: 1px solid transparent; "
    "border-radius: 6px; "
    f"color: {WIDGET_TEXT_MUTED_COLOR}; "
    "font-weight: 500; "
    "padding: 1px 10px; "
    "min-height: 20px;}"
    f"QPushButton:hover {{ color: {WIDGET_TEXT_COLOR}; }}"
    "QPushButton:checked {"
    f"background-color: {WIDGET_PANEL_MUTED_COLOR}; "
    f"border-color: {WIDGET_BORDER_STRONG_COLOR}; "
    f"color: {WIDGET_TEXT_COLOR}; "
    "font-weight: 600;}"
    f"QPushButton:focus {{ border-color: {WIDGET_TEXT_COLOR}; }}"
    f"QPushButton:disabled {{ color: {WIDGET_DISABLED_TEXT_COLOR}; }}"
)


class SegmentedControl(QFrame):
    """A choice of exactly one of a few options, shown as segments of one track.

    The control lays out and styles its segments, which share its width, and
    keeps exactly one of them checked once one is: checking a segment, by a
    click or with `setChecked(True)`, unchecks the others, and the checked
    segment cannot be unchecked. Its owner adds the segments with
    `add_segment(...)`, checks one, and connects their ``toggled`` signals.
    """

    def __init__(self, parent: QWidget | None = None, *, accessible_name: str) -> None:
        super().__init__(parent)
        self.setProperty(_SEGMENTED_CONTROL_PROPERTY, True)
        self.setStyleSheet(_SEGMENTED_TRACK_STYLESHEET)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(accessible_name)
        self._layout = QHBoxLayout(self)
        margin = _SEGMENTED_TRACK_MARGIN
        self._layout.setContentsMargins(margin, margin, margin, margin)
        self._layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

    def add_segment(self, text: str) -> QPushButton:
        """Add a segment that shows `text` after the others, and return it."""
        segment = QPushButton(text, self)
        segment.setCheckable(True)
        segment.setCursor(Qt.CursorShape.PointingHandCursor)
        # Only the Tab key gives a segment focus, so that a click leaves no focus border.
        segment.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        segment.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        segment.setStyleSheet(_SEGMENT_STYLESHEET)
        self._group.addButton(segment)
        self._layout.addWidget(segment)
        return segment

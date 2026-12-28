"""The scroll area of a dock widget's page, whose content keeps one width whether or not the page scrolls."""

from __future__ import annotations

from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtWidgets import QScrollArea, QScrollBar, QStyle


class _ScrollBarSpaceReserver(QObject):
    """Keep the width of the vertical scroll bar free beside the content while the scroll bar is hidden.

    A scroll bar that takes room narrows the content when it appears, so every card, button and
    plot on the page would reflow when the page grows past the dock or shrinks back. A margin of
    the scroll bar's width, while the scroll bar is hidden, keeps the content one width. A scroll
    bar that floats over the content, as macOS shows it without napari's style sheet, takes no
    room, and nothing is reserved.

    The reserver is a child of the scroll area, so it lives as long as the scroll area does.
    """

    def __init__(self, scroll_area: QScrollArea) -> None:
        super().__init__(scroll_area)
        self._scroll_area = scroll_area
        self._reserved_width = 0
        scroll_bar = scroll_area.verticalScrollBar()
        scroll_bar.rangeChanged.connect(self._update)
        # Whether the scroll bar floats depends on its style, which napari's style sheet sets
        # once the page is docked, after it was built.
        scroll_bar.installEventFilter(self)
        self._update()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.StyleChange, QEvent.Type.Polish):
            self._update()
        return False

    def _update(self, *_args: object) -> None:
        scroll_bar = self._scroll_area.verticalScrollBar()
        shown_as_needed = self._scroll_area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
        hidden = scroll_bar.maximum() <= scroll_bar.minimum()
        reserved_width = _scroll_bar_room(scroll_bar) if shown_as_needed and hidden else 0
        if reserved_width != self._reserved_width:
            self._reserved_width = reserved_width
            self._scroll_area.setViewportMargins(0, 0, reserved_width, 0)


def _scroll_bar_room(scroll_bar: QScrollBar) -> int:
    """Return the width that a shown vertical scroll bar takes from the content beside it.

    As in Qt's own layout of a scroll area: the scroll bar's width, less the part that overlaps
    the content. A scroll bar that floats over the content overlaps it whole.
    """
    overlap = scroll_bar.style().pixelMetric(QStyle.PixelMetric.PM_ScrollView_ScrollBarOverlap, None, scroll_bar)
    return max(scroll_bar.sizeHint().width() - overlap, 0)


def reserve_scroll_bar_space(scroll_area: QScrollArea) -> None:
    """Keep the content of `scroll_area` one width, whether or not its vertical scroll bar shows."""
    _ScrollBarSpaceReserver(scroll_area)

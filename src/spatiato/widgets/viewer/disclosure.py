from __future__ import annotations

from qtpy.QtCore import QEvent, QSignalBlocker, QSize, Qt, Signal
from qtpy.QtWidgets import QFrame, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from spatiato.widgets.common.icons import DISCLOSURE_CHEVRON_SIZE, create_disclosure_chevron_icon
from spatiato.widgets.common.text import format_tooltip
from spatiato.widgets.common.theme import (
    WIDGET_ACCENT_BORDER_COLOR,
    WIDGET_ACCENT_SOFT_COLOR,
    WIDGET_BORDER_COLOR,
    WIDGET_BORDER_STRONG_COLOR,
    WIDGET_PANEL_COLOR,
    WIDGET_PANEL_MUTED_COLOR,
    WIDGET_PANEL_SUBTLE_COLOR,
    WIDGET_TEXT_COLOR,
    WIDGET_TEXT_SECONDARY_COLOR,
)

# A section draws no box of its own: its header is a bar, and its elements sit
# in one `_DisclosureElementList` below it.
_SECTION_STYLESHEET = "QFrame[spatiatoViewerDisclosureSection='true'] {background: transparent; border: 0px;}"
# The header bar of a section shows the accent while the section is open.
_SECTION_HEADER_STYLESHEET = (
    "QToolButton {"
    f"background-color: {WIDGET_PANEL_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    "border-radius: 6px; "
    f"color: {WIDGET_TEXT_COLOR}; "
    "font-weight: 600; "
    "padding: 3px 8px; "
    "min-height: 22px; "
    "text-align: left;}"
    f"QToolButton:hover {{ background-color: {WIDGET_PANEL_MUTED_COLOR}; border-color: {WIDGET_BORDER_STRONG_COLOR}; }}"
    f"QToolButton:checked {{ background-color: {WIDGET_ACCENT_SOFT_COLOR}; border-color: {WIDGET_ACCENT_BORDER_COLOR}; }}"
)
_ELEMENT_LIST_STYLESHEET = (
    "QWidget[spatiatoViewerElementList='true'] {"
    f"background-color: {WIDGET_PANEL_SUBTLE_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    "border-radius: 8px;}"
)
_ELEMENT_DISCLOSURE_STYLESHEET = "QFrame[spatiatoViewerDisclosureRow='true'] {background: transparent; border: 0px;}"
# An element's toggle is a flat row in its list. While the element is open, its
# name is white and semibold, without a fill: the accent fill marks an open
# section's header and the active layer's row, and a third fill would compete with them.
_ELEMENT_TOGGLE_STYLESHEET = (
    "QToolButton {"
    "background: transparent; "
    "border: 0px; "
    "border-radius: 5px; "
    f"color: {WIDGET_TEXT_SECONDARY_COLOR}; "
    "font-weight: 500; "
    "padding: 3px 8px; "
    "min-height: 20px; "
    "text-align: left;}"
    f"QToolButton:hover {{ background-color: {WIDGET_PANEL_MUTED_COLOR}; color: {WIDGET_TEXT_COLOR}; }}"
    f"QToolButton:checked {{ color: {WIDGET_TEXT_COLOR}; font-weight: 600; }}"
)
_DISCLOSURE_CONTENT_STYLESHEET = "QWidget { background: transparent; }"


class _ElidedToolButton(QToolButton):
    """Tool button that elides visible text and only shows a tooltip when shortened."""

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        max_size_hint_width: int = 320,
    ) -> None:
        super().__init__(parent)
        self._full_text = text
        self._max_size_hint_width = max_size_hint_width
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setIconSize(QSize(DISCLOSURE_CHEVRON_SIZE, DISCLOSURE_CHEVRON_SIZE))
        self.set_chevron_expanded(False)
        self._update_elided_text()

    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str) -> None:
        self._full_text = text
        self._update_elided_text()

    def sizeHint(self) -> QSize:
        return self._capped_size(super().sizeHint())

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), 48), hint.height())

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._update_elided_text()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        # The font follows napari's font size setting, so the text may fit differently.
        if event.type() == QEvent.Type.FontChange:
            self._update_elided_text()

    def refresh_elision(self) -> None:
        self._update_elided_text()

    def set_chevron_expanded(self, expanded: bool) -> None:
        self.setIcon(create_disclosure_chevron_icon(expanded=expanded))

    def _capped_size(self, hint: QSize) -> QSize:
        return QSize(min(hint.width(), self._max_size_hint_width), hint.height())

    def _update_elided_text(self) -> None:
        available_width = self.contentsRect().width()
        if available_width <= 0:
            available_width = self._max_size_hint_width
        available_width = min(available_width, self._max_size_hint_width)
        text_width = max(0, available_width - 42)
        elided_text = self.fontMetrics().elidedText(
            self._full_text,
            Qt.TextElideMode.ElideRight,
            text_width,
        )
        if self.text() != elided_text:
            super().setText(elided_text)
        self.setToolTip(format_tooltip(self._full_text) if elided_text != self._full_text else "")


class _CollapsibleSectionWidget(QFrame):
    """Top-level collapsible section for viewer element categories."""

    def __init__(
        self,
        *,
        title: str,
        object_name: str,
        toggle_object_name: str,
        expanded: bool = False,
    ) -> None:
        super().__init__()
        self._title = title
        self.setObjectName(object_name)
        self.setProperty("spatiatoViewerDisclosureSection", True)
        self.setStyleSheet(_SECTION_STYLESHEET)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.toggle_button = _ElidedToolButton()
        self.toggle_button.setObjectName(toggle_object_name)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle_button.setStyleSheet(_SECTION_HEADER_STYLESHEET)
        self.toggle_button.toggled.connect(self._on_toggled)

        self.content_widget = QWidget()
        self.content_widget.setObjectName(f"{object_name}_content")
        self.content_widget.setStyleSheet(_DISCLOSURE_CONTENT_STYLESHEET)
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(8)

        layout.addWidget(self.toggle_button)
        layout.addWidget(self.content_widget)
        self.set_expanded(expanded)

    def is_expanded(self) -> bool:
        return self.toggle_button.isChecked()

    def set_count(self, count: int) -> None:
        self.toggle_button.set_full_text(f"{self._title} ({count})")
        self._update_accessible_text()

    def set_expanded(self, expanded: bool) -> None:
        with QSignalBlocker(self.toggle_button):
            self.toggle_button.setChecked(expanded)
        self._sync_expanded_state(expanded)

    def _on_toggled(self, expanded: bool) -> None:
        self._sync_expanded_state(expanded)

    def _sync_expanded_state(self, expanded: bool) -> None:
        self.content_widget.setVisible(expanded)
        self.toggle_button.set_chevron_expanded(expanded)
        self.toggle_button.refresh_elision()
        self._update_accessible_text()

    def _update_accessible_text(self) -> None:
        state = "expanded" if self.is_expanded() else "collapsed"
        self.toggle_button.setAccessibleName(f"{self.toggle_button.full_text()} section, {state}")


class _DisclosureElementList(QWidget):
    """The rounded box that holds the `_DisclosureElementWidget` rows of one section.

    The owner adds the rows to `rows_layout`. An open row's detail widget shows
    inside this box, under its row, so it needs no box of its own.
    """

    def __init__(self, *, object_name: str) -> None:
        super().__init__()
        self.setObjectName(object_name)
        self.setProperty("spatiatoViewerElementList", True)
        # A plain `QWidget` paints a style sheet background only with this attribute.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(_ELEMENT_LIST_STYLESHEET)

        self.rows_layout = QVBoxLayout(self)
        self.rows_layout.setContentsMargins(4, 4, 4, 4)
        self.rows_layout.setSpacing(1)


class _DisclosureElementWidget(QFrame):
    """Compact element row with an expandable detail widget."""

    expanded_changed = Signal(bool)

    def __init__(
        self,
        *,
        title: str,
        object_name: str,
        toggle_object_name: str,
        detail_widget: QWidget,
        expanded: bool = False,
    ) -> None:
        super().__init__()
        self.title = title
        self.detail_widget = detail_widget
        self.setObjectName(object_name)
        self.setProperty("spatiatoViewerDisclosureRow", True)
        self.setStyleSheet(_ELEMENT_DISCLOSURE_STYLESHEET)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.toggle_button = _ElidedToolButton(title)
        self.toggle_button.setObjectName(toggle_object_name)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle_button.setStyleSheet(_ELEMENT_TOGGLE_STYLESHEET)
        self.toggle_button.toggled.connect(self._on_toggled)

        layout.addWidget(self.toggle_button)
        layout.addWidget(self.detail_widget)
        self.set_expanded(expanded)

    def is_expanded(self) -> bool:
        return self.toggle_button.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        with QSignalBlocker(self.toggle_button):
            self.toggle_button.setChecked(expanded)
        self._sync_expanded_state(expanded)

    def _on_toggled(self, expanded: bool) -> None:
        self._sync_expanded_state(expanded)
        self.expanded_changed.emit(expanded)

    def _sync_expanded_state(self, expanded: bool) -> None:
        self.detail_widget.setVisible(expanded)
        self.toggle_button.set_chevron_expanded(expanded)
        self.toggle_button.refresh_elision()
        state = "expanded" if expanded else "collapsed"
        self.toggle_button.setAccessibleName(f"{self.title} element, {state}")

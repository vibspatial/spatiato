"""Input fields for narrow docks: a compact combo box, and line edits with a compact width hint."""

from __future__ import annotations

from qtpy.QtCore import QSize, Qt, QTimer
from qtpy.QtGui import QPalette
from qtpy.QtWidgets import (
    QComboBox,
    QLineEdit,
    QSizePolicy,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QWidget,
)

from spatiato.widgets.common.text import format_tooltip

# QLineEdit.sizeHint makes room for this many "x" characters of text.
_QT_LINE_EDIT_HINT_CHARACTERS = 17


class CompactComboBox(QComboBox):
    """Combo box with a capped width hint for long item names."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        minimum_contents_length: int = 12,
    ) -> None:
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(minimum_contents_length)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.currentIndexChanged.connect(self._update_current_text_tooltip)
        self._update_current_text_tooltip()

    def sizeHint(self) -> QSize:
        return self._capped_size_hint(super().sizeHint())

    def minimumSizeHint(self) -> QSize:
        return self._capped_size_hint(super().minimumSizeHint())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_current_text_tooltip()

    def paintEvent(self, event) -> None:
        del event
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        option.currentText = self._elided_current_text(option)
        if self.currentIndex() < 0 and self.placeholderText():
            placeholder_color = option.palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
            option.palette.setColor(QPalette.ColorRole.ButtonText, placeholder_color)
            option.palette.setColor(QPalette.ColorRole.Text, placeholder_color)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)

    def _capped_size_hint(self, hint: QSize) -> QSize:
        cap_width = self.fontMetrics().horizontalAdvance("M" * max(1, self.minimumContentsLength())) + 48
        return QSize(min(hint.width(), cap_width), hint.height())

    def _elided_current_text(self, option: QStyleOptionComboBox | None = None) -> str:
        if option is None:
            option = QStyleOptionComboBox()
            self.initStyleOption(option)

        current_text = option.currentText
        if not current_text and self.currentIndex() < 0:
            current_text = self.placeholderText()

        text_rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        available_width = max(0, text_rect.width())
        return self.fontMetrics().elidedText(current_text, Qt.TextElideMode.ElideRight, available_width)

    def _update_current_text_tooltip(self, _index: int | None = None) -> None:
        current_text = self.currentText()
        if not current_text:
            self.setToolTip("")
            return

        elided_text = self._elided_current_text()
        self.setToolTip(format_tooltip(current_text) if elided_text != current_text else "")


class CompactLineEdit(QLineEdit):
    """Line edit whose width hint can make room for fewer characters than Qt's.

    The width hint makes room for `preferred_contents_length` "x" characters.
    Below Qt's 17, a form of several fields fits a narrow dock also with a wide
    default font. The default, 17, and larger values give Qt's own hint. The line
    edit still grows into the width its layout gives it.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        preferred_contents_length: int = _QT_LINE_EDIT_HINT_CHARACTERS,
    ) -> None:
        if preferred_contents_length < 1:
            raise ValueError("preferred_contents_length must be at least 1.")
        super().__init__(parent)
        self._preferred_contents_length = preferred_contents_length

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        removed_characters = max(0, _QT_LINE_EDIT_HINT_CHARACTERS - self._preferred_contents_length)
        return QSize(hint.width() - self.fontMetrics().horizontalAdvance("x") * removed_characters, hint.height())


class CompleterPopupLineEdit(CompactLineEdit):
    """Line edit that can open its completer popup when entered."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        preferred_contents_length: int = _QT_LINE_EDIT_HINT_CHARACTERS,
    ) -> None:
        super().__init__(parent, preferred_contents_length=preferred_contents_length)
        self._show_completion_popup_on_entry = False
        self._accepted_completion_text_to_clear: str | None = None
        self._completion_clear_timer = QTimer(self)
        self._completion_clear_timer.setSingleShot(True)
        self._completion_clear_timer.timeout.connect(self._clear_reinserted_completion)

    def set_completion_popup_on_entry_enabled(self, enabled: bool) -> None:
        self._show_completion_popup_on_entry = enabled

    def clear_after_accepted_completion(self, expected_text: str) -> None:
        """Clear search text that produced an accepted completion.

        This is opt-in because some consumers use the completed text as a
        persistent selection. Only text contained in the accepted completion
        is cleared immediately. A guarded deferred clear also handles Qt
        writing the activated completion again after consumer callbacks return.
        """
        normalized_expected_text = expected_text.strip().casefold()
        normalized_current_text = self.text().strip().casefold()
        if normalized_current_text and normalized_current_text in normalized_expected_text:
            self.clear()

        self._accepted_completion_text_to_clear = expected_text
        self._completion_clear_timer.start(0)

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.show_completion_popup()

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        self.show_completion_popup()

    def show_completion_popup(self) -> None:
        if not self._show_completion_popup_on_entry or not self.isEnabled():
            return

        completer = self.completer()
        if completer is None:
            return

        model = completer.model()
        if model is None or model.rowCount() == 0:
            return

        completer.setCompletionPrefix(self.text())
        completer.complete()

    def _clear_reinserted_completion(self) -> None:
        """Clear the completion Qt may rewrite after activation callbacks.

        On Qt's Cocoa path, popup activation writes the selected item before
        emitting ``QCompleter.activated`` and may write it again after connected
        callbacks return. A consumer clearing synchronously during its callback
        is therefore overwritten. The single-shot timer invokes this method on
        the next event-loop turn. Only the accepted completion is cleared, so
        newer, unrelated input is preserved.
        """
        expected_text = self._accepted_completion_text_to_clear
        self._accepted_completion_text_to_clear = None
        self._completion_clear_timer.stop()
        if expected_text is None:
            return
        if self.text().strip().casefold() == expected_text.strip().casefold():
            self.clear()

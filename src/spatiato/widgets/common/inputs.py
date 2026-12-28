"""Input fields for narrow docks: a compact combo box, line edits with a compact width hint, and a searchable choice."""

from __future__ import annotations

from collections.abc import Sequence

from qtpy.QtCore import QPointF, QRect, QRectF, QSize, QStringListModel, Qt, QTimer, Signal
from qtpy.QtGui import QFontMetricsF, QPainter, QPalette
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import (
    QComboBox,
    QCompleter,
    QLineEdit,
    QSizePolicy,
    QStyle,
    QStyleOptionComboBox,
    QStyleOptionFrame,
    QStylePainter,
    QWidget,
)

from spatiato._resources import get_combo_arrow_path
from spatiato.widgets.common.stylesheets import (
    COMPLETER_POPUP_STYLESHEET,
    INPUT_DROP_DOWN_ARROW_SIZE,
    INPUT_DROP_DOWN_WIDTH,
    SEARCHABLE_CHOICE_INPUT_STYLESHEET,
)
from spatiato.widgets.common.text import format_tooltip

# QLineEdit.sizeHint makes room for this many "x" characters of text.
_QT_LINE_EDIT_HINT_CHARACTERS = 17
# The ways the user moves the focus into a field with the keyboard: Tab and Shift+Tab.
_KEYBOARD_FOCUS_REASONS = frozenset({Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason})


def resolve_typed_choice(text: str, choices: Sequence[str]) -> str | None:
    """Return the choice that `text` names, or `None` when it names no choice or several.

    Text names a choice when it is the choice, in any case and with or without
    spaces at its ends, or when it is part of exactly one choice, in any case.
    A choice picked in a completer list matches as it is, also with spaces at
    its ends.
    """
    if text in choices:
        return text
    normalized_text = text.strip()
    if not normalized_text:
        return None
    if normalized_text in choices:
        return normalized_text

    folded_text = normalized_text.casefold()
    same_name = [choice for choice in choices if choice.casefold() == folded_text]
    if same_name:
        return same_name[0] if len(same_name) == 1 else None
    containing = [choice for choice in choices if folded_text in choice.casefold()]
    return containing[0] if len(containing) == 1 else None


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
    """Line edit that can open its completer popup when the user enters it: with a click, Tab or Shift+Tab."""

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
        # Entering the field lists the choices: with a click, in `mousePressEvent`,
        # or with the keyboard, here. Focus that comes back on its own does not:
        # when the field's own list closes after a pick, or when the window is
        # activated again, the list would open unasked.
        if event.reason() in _KEYBOARD_FOCUS_REASONS:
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


class SearchableChoiceInput(CompleterPopupLineEdit):
    """Line edit that picks one of a list of choices, found by searching.

    It replaces a combo box where the list can be long, such as the coordinate
    systems of a SpatialData object, and has a combo box's chevron, so that it
    reads as a list. On entry the field selects its text and lists every
    choice; typing narrows the list to the choices that contain the text, in
    any case. The user accepts a choice by picking it in the list, or with
    Return when the text names one choice, in any case, or is part of exactly
    one choice. Other text goes back to the accepted choice on Return or when
    the field loses focus.

    `value_changed` is emitted with the choice only when the user accepts a
    choice other than the current one. `set_choices(...)` and `set_value(...)`
    set the field from code and emit nothing, so a slot that refuses a choice
    can put the previous one back with `set_value(...)`.

    `description`, when given, is the tooltip. A choice that does not fit the
    field goes in the tooltip too, on the line above it.
    """

    value_changed = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        placeholder_text: str = "",
        description: str = "",
        preferred_contents_length: int = _QT_LINE_EDIT_HINT_CHARACTERS,
    ) -> None:
        super().__init__(parent, preferred_contents_length=preferred_contents_length)
        self._choices: tuple[str, ...] = ()
        self._value: str | None = None
        self._description = description

        self._choices_model = QStringListModel(self)
        completer = QCompleter(self._choices_model, self)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setMaxVisibleItems(10)
        completer.popup().setStyleSheet(COMPLETER_POPUP_STYLESHEET)
        self.setCompleter(completer)

        # On macOS, Qt can write a picked choice into the field again after the
        # `activated` slots return, also when a `value_changed` slot refused the
        # choice. The value is therefore shown once more on the next turn.
        self._show_value_timer = QTimer(self)
        self._show_value_timer.setSingleShot(True)
        self._show_value_timer.timeout.connect(self._show_value)
        # The click that gives the focus places the cursor after `focusInEvent`,
        # so the text is selected on the next turn, for typing to replace it.
        self._select_all_timer = QTimer(self)
        self._select_all_timer.setSingleShot(True)
        self._select_all_timer.timeout.connect(self._select_all_from_start)

        completer.activated[str].connect(self._accept_picked_text)
        self.returnPressed.connect(self._accept_typed_text)
        self.editingFinished.connect(self._show_value)

        self._chevron = QSvgRenderer(str(get_combo_arrow_path()), self)

        self.setPlaceholderText(placeholder_text)
        self.setStyleSheet(SEARCHABLE_CHOICE_INPUT_STYLESHEET)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._update_tooltip()

    def choices(self) -> tuple[str, ...]:
        """Return the choices, in their order in the list."""
        return self._choices

    def value(self) -> str | None:
        """Return the accepted choice, or `None` when there is none."""
        return self._value

    def set_choices(self, choices: Sequence[str], *, value: str | None) -> None:
        """Replace the choices and show `value`, one of them, or no choice for `None`."""
        choices = tuple(choices)
        if len(set(choices)) != len(choices):
            raise ValueError(f"The choices must be unique; got {list(choices)!r}.")
        self._choices = choices
        self._choices_model.setStringList(list(choices))
        self.set_value(value)

    def set_value(self, value: str | None) -> None:
        """Show `value`, one of the choices, or no choice for `None`."""
        if value is not None and value not in self._choices:
            raise ValueError(f"{value!r} is not one of the choices {list(self._choices)!r}.")
        self._value = value
        self._show_value()

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self._select_all_timer.start(0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_tooltip()

    def paintEvent(self, event) -> None:
        # Without the focus, a choice that does not fit ends in "…", as in a
        # combo box. With the focus, the field is a plain line edit for typing.
        elided_text = self._elided_text()
        if self.hasFocus() or elided_text == self.text():
            super().paintEvent(event)
        else:
            self._paint_text(elided_text)
        painter = QPainter(self)
        self._chevron.render(painter, self.chevron_rect())
        painter.end()

    def chevron_rect(self) -> QRectF:
        """Return where the chevron is painted: where a combo box paints its arrow.

        That is the middle of the drop-down area, inside the 1-pixel border at
        the right; the style sheet's right padding keeps the text out of it.
        """
        border_width = 1
        drop_down_left = self.width() - border_width - INPUT_DROP_DOWN_WIDTH
        return QRectF(
            drop_down_left + (INPUT_DROP_DOWN_WIDTH - INPUT_DROP_DOWN_ARROW_SIZE) / 2,
            (self.height() - INPUT_DROP_DOWN_ARROW_SIZE) / 2,
            INPUT_DROP_DOWN_ARROW_SIZE,
            INPUT_DROP_DOWN_ARROW_SIZE,
        )

    def show_completion_popup(self) -> None:
        if not self.isEnabled() or not self._choices:
            return

        completer = self.completer()
        # While the field shows the accepted choice, list every choice; once
        # the user types, list the choices that contain the text.
        completer.setCompletionPrefix("" if self.text() == self._value_text() else self.text())
        completer.complete()

    def _accept_picked_text(self, text: str) -> None:
        self._accept(text)
        self._show_value_timer.start(0)

    def _accept_typed_text(self) -> None:
        self._accept(self.text())

    def _accept(self, text: str) -> None:
        choice = resolve_typed_choice(text, self._choices)
        if choice is None or choice == self._value:
            self._show_value()
            return

        self._value = choice
        self._show_value()
        self.value_changed.emit(choice)

    def _show_value(self) -> None:
        text = self._value_text()
        if self.text() != text:
            self.setText(text)
        # Qt's completer writes a picked choice again, with the cursor at its
        # end, after the `activated` slots return. The field scrolls to keep
        # the cursor in view, so a long choice would show its end, also after
        # the field loses the focus.
        self.setCursorPosition(0)
        self._update_tooltip()

    def _select_all_from_start(self) -> None:
        # Selecting backwards leaves the cursor, and so the view, at the start.
        self.setSelection(len(self.text()), -len(self.text()))

    def _value_text(self) -> str:
        return "" if self._value is None else self._value

    def _update_tooltip(self) -> None:
        """Show the description, and the whole choice when it is wider than the field."""
        text = self._value_text()
        lines = []
        if text and self.fontMetrics().horizontalAdvance(text) > self._text_rect().width():
            lines.append(text)
        if self._description:
            lines.append(self._description)
        self.setToolTip(format_tooltip("\n".join(lines)) if lines else "")

    def _elided_text(self) -> str:
        return self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self._text_rect().width())

    def _paint_text(self, text: str) -> None:
        """Paint the field as QLineEdit does, with `text` in place of its own."""
        painter = QPainter(self)
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_PanelLineEdit, option, painter, self)
        painter.setPen(self.palette().color(QPalette.ColorRole.Text))
        # On the baseline where QLineEdit puts it, at the exact, fractional ascent.
        text_rect = self._text_rect()
        painter.drawText(QPointF(text_rect.x(), text_rect.y() + QFontMetricsF(self.font()).ascent()), text)
        painter.end()

    def _text_rect(self) -> QRect:
        """Return where QLineEdit draws its text.

        That is one line high, in the middle of the contents inside the text
        margins, with the 2 pixels QLineEdit keeps on each side of its text.
        """
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        contents = self.style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, self)
        contents = contents.marginsRemoved(self.textMargins())
        line_height = self.fontMetrics().height()
        return QRect(
            contents.x() + 2,
            contents.y() + (contents.height() - line_height + 1) // 2,
            contents.width() - 4,
            line_height,
        )

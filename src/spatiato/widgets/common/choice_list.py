"""A list of choices that the user adds from a search field, such as the channels of an image."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial

from qtpy.QtCore import QSize, QStringListModel, Qt, Signal
from qtpy.QtGui import QFontMetricsF, QMouseEvent
from qtpy.QtWidgets import (
    QCompleter,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from spatiato.widgets.common.inputs import CompleterPopupLineEdit, resolve_typed_choice
from spatiato.widgets.common.labels import _ElidedLabel
from spatiato.widgets.common.layer_row import (
    _ACTIVE_PROPERTY,
    _ROW_BUTTON_SIZE,
    _ROW_BUTTON_STYLESHEET,
    _ROW_STYLESHEET,
)
from spatiato.widgets.common.root_style import set_small_text
from spatiato.widgets.common.stylesheets import (
    COMPLETER_POPUP_STYLESHEET,
    LIST_BOX_PROPERTY,
    LIST_BOX_STYLESHEET,
    SUBSECTION_BUTTON_STYLESHEET,
    SUBSECTION_LABEL_STYLESHEET,
    build_input_control_stylesheet,
)
from spatiato.widgets.common.text import format_tooltip
from spatiato.widgets.common.theme import WIDGET_ACCENT_TEXT_COLOR, WIDGET_TEXT_COLOR, WIDGET_TEXT_MUTED_COLOR

# The box shows this many rows; with more, it keeps its height and scrolls.
_MAX_VISIBLE_ROWS = 8
# Lets the box and the rows show through: the root style of a dock gives every
# widget the surface color.
_TRANSPARENT_STYLESHEET = "QWidget { background: transparent; }"
# A row starts with its name, so its left margin is wider than its right one.
_ROW_MARGINS = (8, 2, 4, 2)
_ROW_SPACING = 10
_NAME_STYLESHEET = f"color: {WIDGET_TEXT_COLOR};"
_DETAIL_STYLESHEET = f"color: {WIDGET_TEXT_MUTED_COLOR};"
# A detail that says what to do next is in the accent text color.
_NEXT_STEP_DETAIL_STYLESHEET = f"color: {WIDGET_ACCENT_TEXT_COLOR};"
# napari's style gives a label a 1-pixel frame, and with a frame QLabel indents
# its text by half an "x" unless its indent is set. `_ElidedLabel` elides to the
# width inside the frame, so an indented label would cut off the end of its text.
_ELIDED_LABEL_INDENT = 0


class SearchableChoiceList(QWidget):
    """A list of choices that the user adds one by one from a search field.

    It replaces a column of checkboxes where the user picks several of many
    names, such as channels or coordinate systems. The widget has two parts,
    so that a form can put the search field next to its label and the list
    across the form, under it::

        form.addRow(create_form_label("Channels"), channels.search_field)
        form.addRow(channels)

    `search_field` offers the choices not added yet. It lists them on entry,
    and narrows the list to the choices that contain the typed text, in any
    case. The user adds a choice by picking it in the list, or with Return
    when the text names one choice that is not added, in any case, or is part
    of exactly one of them. After each addition the field is empty and its
    list stays closed, so that it does not cover the row just added. Typing
    or a click in the field lists the remaining choices again.

    The list has a header and a box of rows. The header counts the added
    choices ("2 of 3 channels", or "No channels added"), followed by the note
    set with `set_count_note(...)`, and has an "Add all" button while some
    choices are not added and a "Remove all" button while some are. The box
    has one row per added choice, in the order of the choices, not of the
    additions: the choice, the detail set with `set_detail(...)`, and a ×
    that removes the choice. It shows at most 8 rows and then scrolls.

    In a list made with `selectable=True`, one added choice can be selected,
    with the highlight of the active layer's row. A click on a row selects
    it. A choice the user adds is selected. "Add all" keeps the selection, or
    selects the first choice when there is none. Removing the selected
    choice selects the one after it, or else the one before it.

    The list emits `changed(values, selected)`:

    - `values`: a `tuple[str, ...]` of the added choices, the rows, in the
      order of the choices, not of the additions.
    - `selected`: the selected row as a `str`, or `None` when no row is
      selected. It is always `None` in a list without selection. The signal
      declares it as `object` so that it can carry `None`.

    It is emitted once for each user action that changes the rows, the
    selection or both, after the list shows the change. One signal carries
    both because one action can change both: a slot always gets the whole
    new state. It is not emitted when an action changes nothing, nor for
    `set_choices(...)`, `set_values(...)` and `set_selected_value(...)`.
    Those set the list from code, so a slot that refuses a change can put
    the previous values back.

    For example, with the choices ("DAPI", "CD3", "CD8") in a selectable
    list where "DAPI" is added and selected, these actions, one after the
    other, emit::

        add "CD8"                  (("DAPI", "CD8"), "CD8")
        click the "DAPI" row       (("DAPI", "CD8"), "DAPI")
        click the "DAPI" row       nothing: it is selected already
        remove "CD8"               (("DAPI",), "DAPI")
        "Add all"                  (("DAPI", "CD3", "CD8"), "DAPI")
        remove "DAPI"              (("CD3", "CD8"), "CD3")
        "Remove all"               ((), None)
    """

    # (values, selected): see the class docstring.
    changed = Signal(tuple, object)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        noun: str,
        placeholder_text: str,
        empty_placeholder_text: str | None = None,
        selectable: bool = False,
    ) -> None:
        """Make an empty list.

        `noun` names the choices in the plural, as in "2 of 3 channels".
        `placeholder_text` is the hint of the search field while it has
        choices to offer; `empty_placeholder_text` its hint when the list has
        no choices, by default "No <noun> to add". The owner can change the
        latter with `set_empty_placeholder_text(...)`.
        """
        super().__init__(parent)
        self._noun = noun
        self._placeholder_text = placeholder_text
        self._empty_placeholder_text = f"No {noun} to add" if empty_placeholder_text is None else empty_placeholder_text
        self._selectable = selectable
        self._choices: tuple[str, ...] = ()
        self._values: tuple[str, ...] = ()
        self._selected_value: str | None = None
        self._details: dict[str, tuple[str, bool]] = {}
        self._count_note: str | None = None
        self._rows_by_value: dict[str, _ChoiceRow] = {}
        self.setStyleSheet(_TRANSPARENT_STYLESHEET)

        # The owner lays the field out, so it has no parent until a layout takes it.
        self.search_field = CompleterPopupLineEdit()
        self.search_field.setObjectName("choice_list_search_field")
        self.search_field.setStyleSheet(build_input_control_stylesheet("QLineEdit"))
        self.search_field.setMinimumWidth(0)
        self.search_field.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.search_field.set_completion_popup_on_entry_enabled(True)

        self._remaining_model = QStringListModel(self.search_field)
        completer = QCompleter(self._remaining_model, self.search_field)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setMaxVisibleItems(10)
        completer.popup().setStyleSheet(COMPLETER_POPUP_STYLESHEET)
        self.search_field.setCompleter(completer)

        completer.activated[str].connect(self._add_picked_text)
        self.search_field.returnPressed.connect(self._add_typed_text)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        self.count_label = _ElidedLabel("")
        self.count_label.setObjectName("choice_list_count_label")
        self.count_label.setIndent(_ELIDED_LABEL_INDENT)
        self.count_label.setStyleSheet(SUBSECTION_LABEL_STYLESHEET)
        set_small_text(self.count_label)

        self.add_all_button = QPushButton("Add all")
        self.add_all_button.setObjectName("choice_list_add_all_button")
        self.add_all_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_all_button.setStyleSheet(SUBSECTION_BUTTON_STYLESHEET)
        set_small_text(self.add_all_button)
        self.add_all_button.setToolTip(format_tooltip(f"Add all {noun}"))
        self.add_all_button.clicked.connect(self._add_all)

        self.remove_all_button = QPushButton("Remove all")
        self.remove_all_button.setObjectName("choice_list_remove_all_button")
        self.remove_all_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_all_button.setStyleSheet(SUBSECTION_BUTTON_STYLESHEET)
        set_small_text(self.remove_all_button)
        self.remove_all_button.setToolTip(format_tooltip(f"Remove all {noun}"))
        self.remove_all_button.clicked.connect(self._remove_all)
        # A button that hides after its click must not hold the focus then (see
        # `_RowScrollArea`): a click does not focus these buttons, on any platform,
        # as macOS's style already does; Tab still reaches them.
        self.add_all_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.remove_all_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)

        # The count takes the room the buttons leave, and ends in "…" when it does not fit.
        header_layout.addWidget(self.count_label, 1)
        header_layout.addWidget(self.add_all_button)
        header_layout.addWidget(self.remove_all_button)

        self.list_box = QWidget()
        self.list_box.setObjectName("choice_list_box")
        self.list_box.setProperty(LIST_BOX_PROPERTY, True)
        self.list_box.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.list_box.setStyleSheet(LIST_BOX_STYLESHEET)
        box_layout = QVBoxLayout(self.list_box)
        box_layout.setContentsMargins(4, 4, 4, 4)
        box_layout.setSpacing(0)

        rows_widget = QWidget()
        self._rows_layout = QVBoxLayout(rows_widget)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(1)
        # Keeps the rows at the top while the scroll area is taller than they are.
        self._rows_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.scroll_area = _RowScrollArea(self._rows_layout)
        self.scroll_area.setObjectName("choice_list_scroll_area")
        self.scroll_area.setWidget(rows_widget)
        box_layout.addWidget(self.scroll_area)

        layout.addLayout(header_layout)
        layout.addWidget(self.list_box)

        self._refresh()

    @property
    def is_selectable(self) -> bool:
        """Return whether one added choice can be selected."""
        return self._selectable

    @property
    def rows(self) -> list[_ChoiceRow]:
        """Return the rows, in the order of the choices."""
        return [self._rows_by_value[value] for value in self._values]

    def row_for(self, value: str) -> _ChoiceRow:
        """Return the row of `value`, an added choice."""
        self._check_added(value)
        return self._rows_by_value[value]

    def choices(self) -> tuple[str, ...]:
        """Return the choices, in their order."""
        return self._choices

    def values(self) -> tuple[str, ...]:
        """Return the added choices, in the order of the choices."""
        return self._values

    def selected_value(self) -> str | None:
        """Return the selected choice, or `None` when none is selected."""
        return self._selected_value

    def set_choices(self, choices: Sequence[str], *, values: Sequence[str], selected: str | None = None) -> None:
        """Replace the choices, add `values`, some of them, and select `selected`, one of `values`, or none.

        The details of the choices that stay added stay; the others go.
        """
        choices = tuple(choices)
        if len(set(choices)) != len(choices):
            raise ValueError(f"The choices must be unique; got {list(choices)!r}.")
        ordered_values = self._validated_values(choices, values, selected)
        self._choices = choices
        self._apply(ordered_values, selected)

    def set_values(self, values: Sequence[str], *, selected: str | None = None) -> None:
        """Add `values`, some of the choices, in place of the added ones, and select `selected`, or none."""
        self._apply(self._validated_values(self._choices, values, selected), selected)

    def set_selected_value(self, value: str | None) -> None:
        """Select `value`, an added choice, or none for `None`."""
        if not self._selectable:
            raise ValueError("This list has no selection.")
        if value is not None:
            self._check_added(value)
        self._selected_value = value
        self._apply_selection()

    def set_detail(self, value: str, detail: str | None, *, next_step: bool = False) -> None:
        """Show `detail` after the added choice `value`, or no detail for `None`.

        With `next_step`, the detail says what the user has to do next, such
        as "Choose a labels element", and is in the accent text color.
        Removing the choice removes its detail.
        """
        self._check_added(value)
        if detail is None:
            self._details.pop(value, None)
        else:
            self._details[value] = (detail, next_step)
        self._rows_by_value[value].set_detail(detail, next_step=next_step)

    def set_count_note(self, note: str | None) -> None:
        """End the header's count with `note`, as in "60 of 60 coordinate systems · 3 to complete", or with none."""
        self._count_note = note
        self._refresh_header()

    def set_empty_placeholder_text(self, text: str) -> None:
        """Make `text` the hint of the search field while the list has no choices, such as why it has none."""
        self._empty_placeholder_text = text
        self._refresh_placeholder()

    def _validated_values(
        self,
        choices: tuple[str, ...],
        values: Sequence[str],
        selected: str | None,
    ) -> tuple[str, ...]:
        """Return `values` in the order of `choices`, after checking them and `selected`."""
        values = tuple(values)
        if len(set(values)) != len(values):
            raise ValueError(f"The added choices must be unique; got {list(values)!r}.")
        for value in values:
            if value not in choices:
                raise ValueError(f"{value!r} is not one of the choices {list(choices)!r}.")
        if selected is not None:
            if not self._selectable:
                raise ValueError("This list has no selection.")
            if selected not in values:
                raise ValueError(f"{selected!r} is not one of the added choices {list(values)!r}.")
        added = set(values)
        return tuple(choice for choice in choices if choice in added)

    def _check_added(self, value: str) -> None:
        if value not in self._rows_by_value:
            raise ValueError(f"{value!r} is not one of the added choices {list(self._values)!r}.")

    def _remaining_choices(self) -> tuple[str, ...]:
        added = set(self._values)
        return tuple(choice for choice in self._choices if choice not in added)

    def _apply(self, values: tuple[str, ...], selected: str | None) -> None:
        self._values = values
        self._selected_value = selected
        for value in tuple(self._details):
            if value not in values:
                del self._details[value]
        self._refresh()

    def _change_by_user(self, values: tuple[str, ...], selected: str | None) -> None:
        """Show `values` and `selected`, and emit `changed` once if either changed."""
        previous_values = self._values
        previous_selected = self._selected_value
        self._apply(values, selected if self._selectable else None)
        if self._values != previous_values or self._selected_value != previous_selected:
            self.changed.emit(self._values, self._selected_value)

    def _add(self, value: str) -> None:
        if value not in self._remaining_choices():
            return
        added = {*self._values, value}
        values = tuple(choice for choice in self._choices if choice in added)
        self._change_by_user(values, value)

    def _add_picked_text(self, text: str) -> None:
        # With the list open, Return reaches the field before the completer, so
        # the choice can be added already.
        self._add(text)
        # Qt can write the picked choice into the field again after this slot returns.
        self.search_field.clear_after_accepted_completion(text)

    def _add_typed_text(self) -> None:
        value = resolve_typed_choice(self.search_field.text(), self._remaining_choices())
        if value is None:
            return
        self._add(value)
        self.search_field.clear()

    def _add_all(self, _checked: bool = False) -> None:
        selected = self._selected_value
        if selected is None and self._choices:
            selected = self._choices[0]
        self._change_by_user(self._choices, selected)

    def _remove_all(self, _checked: bool = False) -> None:
        self._change_by_user((), None)

    def _remove(self, value: str) -> None:
        if value not in self._values:
            return
        index = self._values.index(value)
        values = self._values[:index] + self._values[index + 1 :]
        selected = self._selected_value
        if selected == value:
            # The row after it takes its place, or else the row before it.
            selected = values[min(index, len(values) - 1)] if values else None
        self._change_by_user(values, selected)

    def _select(self, value: str) -> None:
        if not self._selectable or value not in self._values:
            return
        self._change_by_user(self._values, value)

    def _refresh(self) -> None:
        self._remaining_model.setStringList(list(self._remaining_choices()))
        self._refresh_placeholder()
        self._refresh_header()
        self._reconcile_rows()

    def _refresh_placeholder(self) -> None:
        if not self._choices:
            self.search_field.setPlaceholderText(self._empty_placeholder_text)
        elif len(self._values) == len(self._choices):
            self.search_field.setPlaceholderText(f"All {self._noun} added")
        else:
            self.search_field.setPlaceholderText(self._placeholder_text)

    def _refresh_header(self) -> None:
        if self._values:
            count_text = f"{len(self._values)} of {len(self._choices)} {self._noun}"
        else:
            count_text = f"No {self._noun} added"
        if self._count_note is not None:
            count_text = f"{count_text} · {self._count_note}"
        self.count_label.set_full_text(count_text)
        self.add_all_button.setVisible(len(self._values) < len(self._choices))
        self.remove_all_button.setVisible(bool(self._values))

    def _reconcile_rows(self) -> None:
        for value in tuple(self._rows_by_value):
            if value in self._values:
                continue
            row = self._rows_by_value.pop(value)
            self._rows_layout.removeWidget(row)
            row.deleteLater()

        for value in self._values:
            if value in self._rows_by_value:
                continue
            row = _ChoiceRow(value, selectable=self._selectable)
            row.remove_requested.connect(partial(self._remove, value))
            row.clicked.connect(partial(self._select, value))
            self._rows_by_value[value] = row

        for index, value in enumerate(self._values):
            row = self._rows_by_value[value]
            detail, next_step = self._details.get(value, (None, False))
            row.set_detail(detail, next_step=next_step)
            if self._rows_layout.indexOf(row) != index:
                self._rows_layout.removeWidget(row)
                self._rows_layout.insertWidget(index, row)

        self._apply_selection()
        self.list_box.setVisible(bool(self._values))
        self.scroll_area.updateGeometry()

    def _apply_selection(self) -> None:
        for value, row in self._rows_by_value.items():
            row.set_selected(value == self._selected_value)


class _ChoiceRow(QWidget):
    """One added choice: its name, a detail after it, and a × that asks to remove it.

    A selectable row asks to be selected when it is clicked, outside the ×.
    """

    remove_requested = Signal()
    clicked = Signal()

    def __init__(self, value: str, *, selectable: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.value = value
        self._selectable = selectable
        self._selected = False
        self._detail: str | None = None
        self._detail_is_next_step = False
        self.setObjectName("choice_list_row")
        if selectable:
            # A plain `QWidget` paints a style sheet background only with this attribute,
            # and follows the pointer for the `:hover` rule only with the other.
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
            self.setProperty(_ACTIVE_PROPERTY, False)
            self.setStyleSheet(_ROW_STYLESHEET)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(*_ROW_MARGINS)
        layout.setSpacing(_ROW_SPACING)

        self.name_label = _NameLabel(value, self)
        self.name_label.setObjectName("choice_list_row_name")
        self.name_label.setStyleSheet(_NAME_STYLESHEET)
        self.name_label.setAccessibleName(value)

        self.detail_label = _ElidedLabel("", self)
        self.detail_label.setObjectName("choice_list_row_detail")
        self.detail_label.setIndent(_ELIDED_LABEL_INDENT)
        self.detail_label.setStyleSheet(_DETAIL_STYLESHEET)

        self.remove_button = QPushButton("×", self)
        self.remove_button.setObjectName("choice_list_row_remove_button")
        self.remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_button.setFixedSize(_ROW_BUTTON_SIZE)
        self.remove_button.setStyleSheet(_ROW_BUTTON_STYLESHEET)
        self.remove_button.setAccessibleName(f"Remove {value}")
        self.remove_button.setToolTip(format_tooltip(f"Remove {value}"))
        self.remove_button.clicked.connect(lambda _checked=False: self.remove_requested.emit())
        # The × goes with its row, so a click does not focus it, as the header's buttons.
        self.remove_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)

        # The detail takes the room the name leaves; without a detail, it is empty room.
        layout.addWidget(self.name_label)
        layout.addWidget(self.detail_label, 1)
        layout.addWidget(self.remove_button)

    @property
    def is_selected(self) -> bool:
        """Return whether the row is highlighted as the selected choice."""
        return self._selected

    @property
    def detail(self) -> str | None:
        """Return the detail after the name, or `None` when there is none."""
        return self._detail

    @property
    def detail_is_next_step(self) -> bool:
        """Return whether the detail says what to do next."""
        return self._detail_is_next_step

    def set_detail(self, detail: str | None, *, next_step: bool) -> None:
        """Show `detail` after the name, in the accent text color for a next step, or no detail for `None`."""
        next_step = next_step and detail is not None
        if (detail, next_step) == (self._detail, self._detail_is_next_step):
            return
        self._detail = detail
        self._detail_is_next_step = next_step
        text = "" if detail is None else detail
        self.detail_label.set_full_text(text)
        self.detail_label.setAccessibleName(text)
        self.detail_label.setStyleSheet(_NEXT_STEP_DETAIL_STYLESHEET if next_step else _DETAIL_STYLESHEET)

    def set_selected(self, selected: bool) -> None:
        """Highlight the row as the selected choice, or stop highlighting it."""
        if selected == self._selected:
            return
        if selected and not self._selectable:
            raise ValueError("This row cannot be selected.")
        self._selected = selected
        self.setProperty(_ACTIVE_PROPERTY, selected)
        # A style sheet applies a changed property only when the widget is polished again.
        self.style().unpolish(self)
        self.style().polish(self)
        self.name_label.setAccessibleDescription("Selected" if selected else "")
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        # The × takes its own presses. Accepting a left press makes the row receive its release.
        if self._selectable and event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        # As for a button, a press counts as a click only when it is released over the row.
        if (
            self._selectable
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
        ):
            event.accept()
            self.clicked.emit()
            return
        super().mouseReleaseEvent(event)


class _NameLabel(_ElidedLabel):
    """The name of a row: as wide as its text, and elided only when the row is too narrow for it."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setIndent(_ELIDED_LABEL_INDENT)

    def sizeHint(self) -> QSize:
        # Eliding and painting measure the text in fractions of a pixel; the
        # whole-pixel advance can be the fraction short, which elides the name.
        text_width = math.ceil(QFontMetricsF(self.font()).horizontalAdvance(self.full_text()))
        margins = self.contentsMargins()
        return QSize(text_width + margins.left() + margins.right(), super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())


class _RowScrollArea(QScrollArea):
    """Scroll area as tall as its first rows, at most `_MAX_VISIBLE_ROWS`, so that more rows scroll.

    The height follows the rows' size hints, so it also follows the font.
    """

    def __init__(self, rows_layout: QVBoxLayout, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._rows_layout = rows_layout
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        # The rows need no keyboard focus, and a click on a row or its × must not
        # put the focus here: the list box hides with its last row, and Qt then
        # moves the focus it holds to the next field as if Tab were pressed,
        # which opens that field's list.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def sizeHint(self) -> QSize:
        # The width of the rows' text is no reason for a wider dock: the names elide.
        return QSize(super().minimumSizeHint().width(), self._visible_rows_height())

    def minimumSizeHint(self) -> QSize:
        return QSize(super().minimumSizeHint().width(), self._visible_rows_height())

    def _visible_rows_height(self) -> int:
        count = min(self._rows_layout.count(), _MAX_VISIBLE_ROWS)
        if count == 0:
            return 0
        height = 0
        for index in range(count):
            # The row's own hint: its layout item counts a row as empty until it
            # shows, which Qt does one turn after the row is added.
            height += self._rows_layout.itemAt(index).widget().sizeHint().height()
        margins = self._rows_layout.contentsMargins()
        height += self._rows_layout.spacing() * (count - 1) + margins.top() + margins.bottom()
        return height + 2 * self.frameWidth()

"""The list of the classes of an annotation column, where the user adds, renames, removes and activates them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

from matplotlib.colors import to_hex
from qtpy.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
from qtpy.QtGui import QFocusEvent, QKeyEvent, QMouseEvent
from qtpy.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from spatiato.widgets.common.choice_list import (
    _ELIDED_LABEL_INDENT,
    _NAME_STYLESHEET,
    _ROW_MARGINS,
    _TRANSPARENT_STYLESHEET,
    _NameLabel,
    _RowScrollArea,
)
from spatiato.widgets.common.labels import _ElidedLabel
from spatiato.widgets.common.layer_row import (
    _ACTIVE_PROPERTY,
    _ROW_BUTTON_SIZE,
    _ROW_BUTTON_STYLESHEET,
    _ROW_STYLESHEET,
)
from spatiato.widgets.common.root_style import set_small_text
from spatiato.widgets.common.stylesheets import (
    LIST_BOX_PROPERTY,
    LIST_BOX_STYLESHEET,
    SUBSECTION_LABEL_STYLESHEET,
    build_input_control_stylesheet,
)
from spatiato.widgets.common.text import format_tooltip
from spatiato.widgets.common.theme import (
    WIDGET_ACCENT_BORDER_COLOR,
    WIDGET_PANEL_COLOR,
    WIDGET_TEXT_COLOR,
    WIDGET_TEXT_MUTED_COLOR,
    WIDGET_WARNING_TEXT_COLOR,
)

_ROW_SPACING = 8
_SWATCH_SIZE = 12
_MUTED_STYLESHEET = f"color: {WIDGET_TEXT_MUTED_COLOR};"
_HEADER_WARNING_STYLESHEET = f"color: {WIDGET_WARNING_TEXT_COLOR}; font-weight: 600;"
# Without the padding and the minimum height of a form's fields, so that a row
# keeps its height while its name is edited.
_NAME_EDITOR_STYLESHEET = (
    "QLineEdit {"
    f"background-color: {WIDGET_PANEL_COLOR}; "
    f"border: 1px solid {WIDGET_ACCENT_BORDER_COLOR}; "
    "border-radius: 4px; "
    f"color: {WIDGET_TEXT_COLOR}; "
    "padding: 0px 2px; "
    "min-height: 0px;}"
)
_ADD_FIELD_PLACEHOLDER = "Add a class"
_NO_COLUMN_PLACEHOLDER = "Choose a column first"


@dataclass(frozen=True)
class AnnotationClass:
    """What the class list shows of one class.

    Parameters
    ----------
    name
        The class, such as "CD8+".
    color
        Its color, as stored with the annotation column: any color matplotlib
        knows.
    count
        How many objects have the class.
    count_tooltip
        What the count includes, shown when the pointer is on it. By default
        only the number of objects, such as "8 objects".
    predicted_count
        For how many objects the classifier predicts the class, or `None` when
        the column has no predictions. Either every class of the list has one,
        or none has.
    predicted_count_tooltip
        As `count_tooltip`. By default the number of objects, and that the
        annotated ones are included.
    """

    name: str
    color: str
    count: int
    count_tooltip: str | None = None
    predicted_count: int | None = None
    predicted_count_tooltip: str | None = None


class AnnotationClassList(QWidget):
    """The classes of an annotation column, with the active class: the one that objects get next.

    The widget has two parts, so that a form can put the field next to its
    label and the list across the form, under it::

        form.addRow(create_form_label("Classes"), class_list.add_field)
        form.addRow(class_list)

    The list has a row per class: its number, its color, its name, how many
    objects have it, for how many it is predicted, and a ×. It shows at most 8
    rows and then scrolls::

        3 classes              Annotations   Predictions
        1  ■ CD8+                      120        58,217   ×
        2  ■ other                     200       331,402   ×
        3  ■ unsure                      0             0   ×

        17,505 objects predicted as "debris", not in the list

    Without predictions, the Predictions column is not there: zeros would look
    like a result. The line under the list shows only when the predictions
    have a class that the annotations do not have: one that was removed after
    the training, or one of an exported classifier.

    **The list does not change the table.** It asks its owner, which edits the
    table and then calls `set_classes(...)` with the classes the table has::

        the user                          the list emits
        types "NK" and presses Return     add_requested("NK")
        renames "other" to "negative"     rename_requested("other", "negative")
        clicks the × of "other"           remove_requested("other")

    An owner that refuses, or first asks the user to confirm, does not call
    `set_classes(...)`, and the list stays as it is. A name the user types
    loses the spaces at its ends, and is never empty.

    **The active class** is the list's own. A click on a row makes its class
    active, as does `activate_number(...)`, for a number key. For example,
    with the classes CD8+, other and unsure::

        active before    what happens                  active after
        CD8+             the user clicks "other"       other
        CD8+             the user adds "NK"            NK
        other            "other" is renamed            the same class, with its new name
        other            "other" is removed            unsure, which takes its place
        unsure           "unsure" is removed           other, now the last class
        CD8+             "other" is removed            CD8+

    `active_class_changed(name)` is emitted when the user makes another class
    active: with a click, a number, or the name of a class in the field. It is
    not emitted for a change that `set_classes(...)` makes, such as the first
    class of a column becoming active: the caller reads `active_class` then.

    Typing the name of a class the column already has makes that class active,
    and does not ask to add it.

    A double-click on a row edits the class name in place. Return, or leaving
    the editor, renames the class; Escape keeps the old name, as do an empty
    name and leaving the editor with a name that another class has. The header
    warns about such a name while it is typed, and Return then does nothing.
    """

    add_requested = Signal(str)
    # (class name, new class name)
    rename_requested = Signal(str, str)
    remove_requested = Signal(str)
    active_class_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._has_column = False
        self._has_predictions = False
        self._class_names: tuple[str, ...] = ()
        self._active_class: str | None = None
        self._rows_by_name: dict[str, _ClassRow] = {}
        self.setStyleSheet(_TRANSPARENT_STYLESHEET)

        # The owner lays the field out, so it has no parent until a layout takes it.
        self.add_field = QLineEdit()
        self.add_field.setObjectName("class_list_add_field")
        self.add_field.setStyleSheet(build_input_control_stylesheet("QLineEdit"))
        self.add_field.setMinimumWidth(0)
        self.add_field.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.add_field.setToolTip(format_tooltip("Type the name of a class and press Return to add it."))
        self.add_field.returnPressed.connect(self._add_typed_class)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.header_label = _ElidedLabel("")
        self.header_label.setObjectName("class_list_header")
        self.header_label.setIndent(_ELIDED_LABEL_INDENT)
        set_small_text(self.header_label)

        self._count_column = _CountColumn()
        self.annotations_header = _CountLabel(self._count_column)
        self.annotations_header.setObjectName("class_list_annotations_header")
        self.annotations_header.set_text("Annotations")
        self.annotations_header.setToolTip(format_tooltip("How many objects have the class."))
        self._predicted_count_column = _CountColumn()
        self.predictions_header = _CountLabel(self._predicted_count_column)
        self.predictions_header.setObjectName("class_list_predictions_header")
        self.predictions_header.set_text("Predictions")
        self.predictions_header.setToolTip(
            format_tooltip("For how many objects the classifier predicts the class, annotated objects included.")
        )
        for column_header in (self.annotations_header, self.predictions_header):
            column_header.setStyleSheet(SUBSECTION_LABEL_STYLESHEET)
            set_small_text(column_header)

        self._header_layout = QHBoxLayout()
        self._header_layout.setContentsMargins(0, 0, 0, 0)
        # As in a row, so that the headers are above their counts.
        self._header_layout.setSpacing(_ROW_SPACING)
        self._header_layout.addWidget(self.header_label, 1)
        self._header_layout.addWidget(self.annotations_header)
        self._header_layout.addWidget(self.predictions_header)

        self.list_box = QWidget()
        self.list_box.setObjectName("class_list_box")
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
        self._rows_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.scroll_area = _RowScrollArea(self._rows_layout)
        self.scroll_area.setObjectName("class_list_scroll_area")
        self.scroll_area.setWidget(rows_widget)
        box_layout.addWidget(self.scroll_area)
        # The rows get narrower when the scroll bar shows.
        self.scroll_area.viewport().installEventFilter(self)

        self.unlisted_predictions_label = _ElidedLabel("")
        self.unlisted_predictions_label.setObjectName("class_list_unlisted_predictions")
        self.unlisted_predictions_label.setIndent(_ELIDED_LABEL_INDENT)
        self.unlisted_predictions_label.setStyleSheet(_MUTED_STYLESHEET)
        self.unlisted_predictions_label.hide()
        set_small_text(self.unlisted_predictions_label)

        layout.addLayout(self._header_layout)
        layout.addWidget(self.list_box)
        layout.addWidget(self.unlisted_predictions_label)

        # A new row gets its place on the next turn, before this timer runs.
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.timeout.connect(self._scroll_to_active_row)

        self._refresh()

    @property
    def class_names(self) -> tuple[str, ...]:
        """Return the classes, in the order of their numbers."""
        return self._class_names

    @property
    def active_class(self) -> str | None:
        """Return the active class, or `None` when there are no classes."""
        return self._active_class

    @property
    def rows(self) -> list[_ClassRow]:
        """Return the rows, in the order of the classes."""
        return [self._rows_by_name[name] for name in self._class_names]

    def row_for(self, class_name: str) -> _ClassRow:
        """Return the row of a class."""
        return self._rows_by_name[class_name]

    def set_classes(
        self,
        classes: Sequence[AnnotationClass] | None,
        *,
        unlisted_predictions: Mapping[str, int] | None = None,
        new_column: bool = False,
    ) -> None:
        """Show the classes the annotation column has now, or `None` while no column is chosen.

        `unlisted_predictions` has the classes that only the predictions have,
        each with its number of objects, for the line under the list.

        Without a column, the field is disabled. A column without classes,
        also one the user still has to create, has an empty sequence.

        The active class stays active. When it is gone, the class that has its
        place now becomes active, or else the last class (see the class
        docstring). With `new_column`, the classes are those of another column
        than before, and the first one becomes active.
        """
        shown_classes = () if classes is None else tuple(classes)
        names = tuple(shown_class.name for shown_class in shown_classes)
        if len(set(names)) != len(names):
            raise ValueError(f"The classes must be unique; got {list(names)!r}.")
        have_predictions = {shown_class.predicted_count is not None for shown_class in shown_classes}
        if len(have_predictions) > 1:
            raise ValueError("Either every class has a predicted count, or none has.")

        if new_column or classes is None:
            # What the user was typing was meant for the other column.
            self._cancel_rename()
            self.add_field.clear()
        previous_active = None if new_column else self._active_class
        if not names:
            self._active_class = None
        elif previous_active is None:
            self._active_class = names[0]
        elif previous_active not in names:
            position = self._class_names.index(previous_active)
            self._active_class = names[min(position, len(names) - 1)]

        if self._active_class != previous_active:
            self._scroll_timer.start(0)
        self._has_column = classes is not None
        self._class_names = names
        self._has_predictions = have_predictions == {True}
        self._reconcile_rows(shown_classes)
        self._show_unlisted_predictions(unlisted_predictions or {})
        self._refresh()

    def activate_number(self, number: int) -> bool:
        """Make the class with this number active, as a click on its row does; return whether there is one."""
        if not 1 <= number <= len(self._class_names):
            return False
        self._activate(self._class_names[number - 1])
        return True

    def _activate(self, class_name: str) -> None:
        if class_name not in self._class_names or class_name == self._active_class:
            return
        self._active_class = class_name
        self._apply_active_class()
        self._scroll_timer.start(0)
        self.active_class_changed.emit(class_name)

    def _add_typed_class(self) -> None:
        name = self.add_field.text().strip()
        if not name:
            return
        self._finish_rename()
        if name not in self._class_names:
            self.add_requested.emit(name)
        # The owner has called `set_classes(...)` by now. When it refused the
        # class, the text stays, so that the user can change it or try again.
        if name in self._class_names:
            self.add_field.clear()
            self._activate(name)

    def _on_row_clicked(self, class_name: str) -> None:
        # A click on a row does not take the focus from an open name editor.
        if self._rows_by_name[class_name].is_renaming:
            return
        self._finish_rename()
        self._activate(class_name)

    def _on_remove_clicked(self, class_name: str) -> None:
        if self._rows_by_name[class_name].is_renaming:
            self._cancel_rename()
        self._finish_rename()
        if class_name in self._class_names:
            self.remove_requested.emit(class_name)

    def _on_row_double_clicked(self, class_name: str) -> None:
        self._finish_rename()
        # Finishing another rename can have changed the classes.
        row = self._rows_by_name.get(class_name)
        if row is not None:
            row.start_rename()

    def _on_name_submitted(self) -> None:
        """Rename the class, unless another class has the name: the editor then stays open."""
        if self._typed_name_in_use() is None:
            self._finish_rename()

    def _finish_rename(self) -> None:
        """Close the open name editor, if any, and ask for the new name unless it is empty, the old one, or in use."""
        row = self._renaming_row()
        if row is None:
            return
        new_name = row.name_editor.text().strip()
        self._cancel_rename()
        if new_name and new_name not in self._class_names:
            self.rename_requested.emit(row.class_name, new_name)

    def _cancel_rename(self) -> None:
        """Close the open name editor, if any, and keep the old name."""
        row = self._renaming_row()
        if row is not None:
            row.cancel_rename()
            self._refresh_header()

    def _renaming_row(self) -> _ClassRow | None:
        """Return the row whose name is being edited: one at most."""
        for row in self._rows_by_name.values():
            if row.is_renaming:
                return row
        return None

    def _typed_name_in_use(self) -> str | None:
        """Return the name in the open editor when another class has it, else `None`."""
        row = self._renaming_row()
        if row is None:
            return None
        name = row.name_editor.text().strip()
        return name if name != row.class_name and name in self._class_names else None

    def _reconcile_rows(self, classes: Sequence[AnnotationClass]) -> None:
        """Make, order and remove the rows; the row of a class that stays is kept, also while its name is edited."""
        for name in tuple(self._rows_by_name):
            if name in self._class_names:
                continue
            row = self._rows_by_name.pop(name)
            row.cancel_rename()
            self._rows_layout.removeWidget(row)
            self._count_column.remove(row.count_label)
            self._predicted_count_column.remove(row.predicted_count_label)
            row.deleteLater()

        number_length = len(str(len(classes)))
        for index, shown_class in enumerate(classes):
            row = self._rows_by_name.get(shown_class.name)
            if row is None:
                row = self._make_row(shown_class.name)
                self._rows_by_name[shown_class.name] = row
            row.set_number(index + 1, length=number_length)
            row.set_color(shown_class.color)
            row.set_count(shown_class.count, tooltip=shown_class.count_tooltip)
            row.set_predicted_count(shown_class.predicted_count, tooltip=shown_class.predicted_count_tooltip)
            if self._rows_layout.indexOf(row) != index:
                self._rows_layout.removeWidget(row)
                self._rows_layout.insertWidget(index, row)
                # Qt would show a new row one turn later, and only then make room
                # for it: too late for `_scroll_to_active_row`.
                row.show()

    def _make_row(self, class_name: str) -> _ClassRow:
        row = _ClassRow(class_name, self._count_column, self._predicted_count_column)
        row.clicked.connect(partial(self._on_row_clicked, class_name))
        row.double_clicked.connect(partial(self._on_row_double_clicked, class_name))
        row.remove_button.clicked.connect(lambda _checked=False: self._on_remove_clicked(class_name))
        row.name_editor.textChanged.connect(lambda _text: self._refresh_header())
        row.name_editor.submitted.connect(self._on_name_submitted)
        row.name_editor.left.connect(self._finish_rename)
        row.name_editor.cancelled.connect(self._cancel_rename)
        return row

    def _refresh(self) -> None:
        self.add_field.setEnabled(self._has_column)
        self.add_field.setPlaceholderText(_ADD_FIELD_PLACEHOLDER if self._has_column else _NO_COLUMN_PLACEHOLDER)
        self._refresh_header()
        self._apply_active_class()
        self.header_label.setVisible(self._has_column)
        self.list_box.setVisible(bool(self._class_names))
        self.scroll_area.updateGeometry()

    def _show_unlisted_predictions(self, counts: Mapping[str, int]) -> None:
        """Say under the list how many objects are predicted as a class that has no row."""
        total = sum(counts.values())
        if total == 0:
            self.unlisted_predictions_label.hide()
            return
        objects = "1 object" if total == 1 else f"{total:,} objects"
        class_names = [f'"{class_name}"' for class_name, count in counts.items() if count > 0]
        names = class_names[0] if len(class_names) == 1 else f"{', '.join(class_names[:-1])} or {class_names[-1]}"
        self.unlisted_predictions_label.set_full_text(f"{objects} predicted as {names}, not in the list")
        self.unlisted_predictions_label.show()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Resize and watched is self.scroll_area.viewport():
            self._align_column_headers()
        return super().eventFilter(watched, event)

    def _align_column_headers(self) -> None:
        """End the headers where the counts of the rows end: before the ×, and before the scroll bar if there is one."""
        viewport = self.scroll_area.viewport()
        rows_right = viewport.mapTo(self, viewport.rect().topRight()).x() + 1
        right_margin = self.width() - rows_right + _ROW_MARGINS[2] + _ROW_BUTTON_SIZE.width() + _ROW_SPACING
        self._header_layout.setContentsMargins(0, 0, right_margin, 0)

    def _refresh_header(self) -> None:
        name_in_use = self._typed_name_in_use()
        # The warning takes the whole line.
        has_column_headers = bool(self._class_names) and name_in_use is None
        self.annotations_header.setVisible(has_column_headers)
        self.predictions_header.setVisible(has_column_headers and self._has_predictions)
        if name_in_use is not None:
            self.header_label.setStyleSheet(_HEADER_WARNING_STYLESHEET)
            self.header_label.set_full_text(f'"{name_in_use}" is already a class')
            return
        self.header_label.setStyleSheet(SUBSECTION_LABEL_STYLESHEET)
        count = len(self._class_names)
        if count == 0:
            text = "No classes yet"
        elif count == 1:
            text = "1 class"
        else:
            text = f"{count} classes"
        self.header_label.set_full_text(text)

    def _apply_active_class(self) -> None:
        for class_name, row in self._rows_by_name.items():
            row.set_active(class_name == self._active_class)

    def _scroll_to_active_row(self) -> None:
        if self._active_class is not None:
            self.scroll_area.ensureWidgetVisible(self._rows_by_name[self._active_class], 0, 0)


class _ClassRow(QWidget):
    """One class: its number, color, name and counts, a ×, and an editor in place of the name while it is renamed."""

    clicked = Signal()
    double_clicked = Signal()

    def __init__(
        self,
        class_name: str,
        count_column: _CountColumn,
        predicted_count_column: _CountColumn,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.class_name = class_name
        self._active = False
        self._color = ""
        self.setObjectName("class_list_row")
        # A plain `QWidget` paints a style sheet background only with this attribute,
        # and follows the pointer for the `:hover` rule only with the other.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setProperty(_ACTIVE_PROPERTY, False)
        self.setStyleSheet(_ROW_STYLESHEET)
        self.setToolTip(format_tooltip("Double-click to rename"))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(*_ROW_MARGINS)
        layout.setSpacing(_ROW_SPACING)

        self.number_label = _NumberLabel(self)
        self.number_label.setObjectName("class_list_row_number")
        self.number_label.setStyleSheet(_MUTED_STYLESHEET)

        self.swatch = QLabel(self)
        self.swatch.setObjectName("class_list_row_swatch")
        self.swatch.setFixedSize(_SWATCH_SIZE, _SWATCH_SIZE)

        self.name_label = _NameLabel(class_name, self)
        self.name_label.setObjectName("class_list_row_name")
        self.name_label.setStyleSheet(_NAME_STYLESHEET)
        self.name_label.setAccessibleName(class_name)

        self.name_editor = _NameEditor(self)
        self.name_editor.setObjectName("class_list_row_name_editor")
        self.name_editor.setStyleSheet(_NAME_EDITOR_STYLESHEET)
        self.name_editor.setAccessibleName(f"New name of {class_name}")
        self.name_editor.hide()

        self.count_label = _CountLabel(count_column, self)
        self.count_label.setObjectName("class_list_row_count")
        self.count_label.setStyleSheet(_MUTED_STYLESHEET)

        self.predicted_count_label = _CountLabel(predicted_count_column, self)
        self.predicted_count_label.setObjectName("class_list_row_predicted_count")
        self.predicted_count_label.setStyleSheet(_MUTED_STYLESHEET)
        self.predicted_count_label.hide()

        self.remove_button = QPushButton("×", self)
        self.remove_button.setObjectName("class_list_row_remove_button")
        self.remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_button.setFixedSize(_ROW_BUTTON_SIZE)
        self.remove_button.setStyleSheet(_ROW_BUTTON_STYLESHEET)
        self.remove_button.setAccessibleName(f"Remove {class_name}")
        self.remove_button.setToolTip(format_tooltip(f"Remove {class_name}"))
        # The × can go with its row, so a click must not focus it: Qt would then
        # move the focus to the next field, as if Tab were pressed.
        self.remove_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)

        layout.addWidget(self.number_label)
        layout.addWidget(self.swatch)
        layout.addWidget(self.name_label)
        layout.addWidget(self.name_editor, 1)
        # Takes the room a short name leaves, so that the counts end at one x. The
        # open editor has a stretch of its own, and takes that room instead.
        layout.addStretch(0)
        layout.addWidget(self.count_label)
        layout.addWidget(self.predicted_count_label)
        layout.addWidget(self.remove_button)

    @property
    def is_active(self) -> bool:
        """Return whether the row is highlighted as the active class."""
        return self._active

    @property
    def is_renaming(self) -> bool:
        """Return whether the row shows the name editor."""
        return not self.name_editor.isHidden()

    @property
    def color(self) -> str:
        """Return the color of the swatch, as "#rrggbb"."""
        return self._color

    def set_number(self, number: int, *, length: int) -> None:
        """Show the number of the class, in the room that a number of `length` digits takes."""
        self.number_label.set_number(number, length=length)

    def set_color(self, color: str) -> None:
        """Show the color of the class: any color matplotlib knows, of which Qt knows only some."""
        color = to_hex(color)
        if color == self._color:
            return
        self._color = color
        self.swatch.setStyleSheet(f"background-color: {color}; border-radius: 3px;")

    def set_count(self, count: int, *, tooltip: str | None = None) -> None:
        """Show how many objects have the class, with `tooltip`, or else the number of objects, as its tooltip."""
        self.count_label.set_text(f"{count:,}")
        objects = "1 object" if count == 1 else f"{count:,} objects"
        self.count_label.setAccessibleName(f"{objects} with class {self.class_name}")
        self.count_label.setToolTip(format_tooltip(objects if tooltip is None else tooltip))

    def set_predicted_count(self, count: int | None, *, tooltip: str | None = None) -> None:
        """Show for how many objects the class is predicted, or nothing without predictions."""
        self.predicted_count_label.setVisible(count is not None)
        if count is None:
            self.predicted_count_label.set_text("")
            return
        self.predicted_count_label.set_text(f"{count:,}")
        objects = "1 object" if count == 1 else f"{count:,} objects"
        self.predicted_count_label.setAccessibleName(f"{objects} predicted as {self.class_name}")
        self.predicted_count_label.setToolTip(
            format_tooltip(f"{objects}, annotated objects included" if tooltip is None else tooltip)
        )

    def set_active(self, active: bool) -> None:
        """Highlight the row as the active class, or stop highlighting it."""
        if active == self._active:
            return
        self._active = active
        self.setProperty(_ACTIVE_PROPERTY, active)
        # A style sheet applies a changed property only when the widget is polished again.
        self.style().unpolish(self)
        self.style().polish(self)
        self.name_label.setAccessibleDescription("Active class" if active else "")
        self.update()

    def start_rename(self) -> None:
        """Show the editor in place of the name, with the whole name selected."""
        # The row keeps its height.
        self.name_editor.setFixedHeight(self.contentsRect().height() - _ROW_MARGINS[1] - _ROW_MARGINS[3])
        self.name_editor.setText(self.class_name)
        self.name_label.hide()
        self.name_editor.show()
        self.name_editor.setFocus(Qt.FocusReason.OtherFocusReason)
        self.name_editor.selectAll()

    def cancel_rename(self) -> None:
        """Show the name again; without an open editor, nothing changes."""
        if not self.is_renaming:
            return
        self.name_editor.close_silently()
        self.name_label.show()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        # The × and the editor take their own presses. Accepting a left press
        # makes the row receive its release.
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        # As for a button, a press counts as a click only when it is released over the row.
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            event.accept()
            self.clicked.emit()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            self.double_clicked.emit()
            return
        super().mouseDoubleClickEvent(event)


class _NumberLabel(QLabel):
    """The number of a row, right-aligned in the width of the longest number, so that the names start at one x."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._length = 1
        self.setIndent(_ELIDED_LABEL_INDENT)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)

    def set_number(self, number: int, *, length: int) -> None:
        self.setText(str(number))
        if length != self._length:
            self._length = length
            self.updateGeometry()

    def sizeHint(self) -> QSize:
        margins = self.contentsMargins()
        width = self.fontMetrics().horizontalAdvance("0" * self._length) + 1
        return QSize(width + margins.left() + margins.right(), super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()


class _CountColumn:
    """Gives a header and the counts under it one width, that of the widest, so that they line up."""

    def __init__(self) -> None:
        self._labels: list[_CountLabel] = []
        self._width: int | None = None

    def add(self, label: _CountLabel) -> None:
        self._labels.append(label)
        self.update_width()

    def remove(self, label: _CountLabel) -> None:
        self._labels.remove(label)
        self.update_width()

    def update_width(self) -> None:
        """Measure the texts again at the next layout: a text or the font changed."""
        self._width = None
        for label in self._labels:
            label.updateGeometry()

    def width(self) -> int:
        if self._width is None:
            self._width = max(label.text_width() for label in self._labels)
        return self._width


class _CountLabel(QLabel):
    """A count or the header above it, right-aligned in the width of its column."""

    def __init__(self, column: _CountColumn, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._column = column
        self.setIndent(_ELIDED_LABEL_INDENT)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        column.add(self)

    def set_text(self, text: str) -> None:
        if text != self.text():
            self.setText(text)
            self._column.update_width()

    def text_width(self) -> int:
        return super().sizeHint().width()

    def sizeHint(self) -> QSize:
        return QSize(self._column.width(), super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        # The font follows napari's font size setting.
        if event.type() == QEvent.Type.FontChange:
            self._column.update_width()


class _NameEditor(QLineEdit):
    """Editor of a class name that tells apart how the user ends the edit."""

    submitted = Signal()
    left = Signal()
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._closing = False
        self.setMinimumWidth(0)

    def close_silently(self) -> None:
        """Hide the editor without emitting `left`, and leave the focus nowhere if the editor had it."""
        self._closing = True
        # Hiding a widget with the focus moves the focus on, as if Tab were
        # pressed: to the × of the row, where the space bar would remove the class.
        self.clearFocus()
        self.hide()
        self._closing = False

    def event(self, event: QEvent) -> bool:
        # Otherwise a shortcut of napari on Escape would run instead of `keyPressEvent`.
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Escape:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            self.submitted.emit()
            return
        if event.key() == Qt.Key.Key_Escape:
            event.accept()
            self.cancelled.emit()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        # The user comes back from the editor's own context menu, or from another window.
        comes_back = event.reason() in (Qt.FocusReason.PopupFocusReason, Qt.FocusReason.ActiveWindowFocusReason)
        if not self._closing and not comes_back:
            self.left.emit()

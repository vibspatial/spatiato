from __future__ import annotations

from dataclasses import replace

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QFormLayout, QLineEdit, QWidget

from spatiato.widgets.common.labels import create_form_label
from spatiato.widgets.object_classification.class_list import AnnotationClass, AnnotationClassList

_CLASSES = (
    AnnotationClass("CD8+", "#1f77b4", 1234),
    AnnotationClass("other", "#ff7f0e", 1),
    AnnotationClass("unsure", "#2ca02c", 0),
)


def _with_predictions(classes: tuple[AnnotationClass, ...], *counts: int) -> tuple[AnnotationClass, ...]:
    return tuple(replace(shown, predicted_count=count) for shown, count in zip(classes, counts, strict=True))


class _Page(QWidget):
    """A form that owns a class list as the widget does: it changes the classes the list asks to change.

    With `refuses`, it changes nothing. `asked` records what the list asked,
    and `activated` the classes that it said the user made active. A test
    keeps the page: pytest-qt holds widgets weakly, and the page owns the list.
    """

    def __init__(self, classes: tuple[AnnotationClass, ...] | None, *, refuses: bool = False) -> None:
        super().__init__()
        self.classes = classes
        self.refuses = refuses
        self.asked: list[tuple[str, ...]] = []
        self.activated: list[str] = []

        self.class_list = AnnotationClassList()
        self.other_field = QLineEdit()
        form = QFormLayout(self)
        form.addRow(create_form_label("Classes"), self.class_list.add_field)
        form.addRow(self.class_list)
        form.addRow(create_form_label("Other"), self.other_field)

        self.class_list.add_requested.connect(self._add)
        self.class_list.rename_requested.connect(self._rename)
        self.class_list.remove_requested.connect(self._remove)
        self.class_list.active_class_changed.connect(self.activated.append)
        self.class_list.set_classes(classes)

    def _add(self, name: str) -> None:
        self.asked.append(("add", name))
        self._change((*self.classes, AnnotationClass(name, "#d62728", 0)))

    def _rename(self, name: str, new_name: str) -> None:
        self.asked.append(("rename", name, new_name))
        classes = []
        for shown in self.classes:
            classes.append(AnnotationClass(new_name, shown.color, shown.count) if shown.name == name else shown)
        self._change(tuple(classes))

    def _remove(self, name: str) -> None:
        self.asked.append(("remove", name))
        self._change(tuple(shown for shown in self.classes if shown.name != name))

    def _change(self, classes: tuple[AnnotationClass, ...]) -> None:
        if self.refuses:
            return
        self.classes = classes
        self.class_list.set_classes(classes)


def _page(qtbot, classes: tuple[AnnotationClass, ...] | None = _CLASSES, *, refuses: bool = False) -> _Page:
    page = _Page(classes, refuses=refuses)
    qtbot.addWidget(page)
    with qtbot.waitActive(page):
        page.show()
        page.activateWindow()
    return page


def _add(qtbot, page: _Page, text: str) -> None:
    field = page.class_list.add_field
    field.setFocus()
    field.setText(text)
    qtbot.keyClick(field, Qt.Key.Key_Return)


def _click(qtbot, page: _Page, class_name: str) -> None:
    row = page.class_list.row_for(class_name)
    qtbot.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.name_label.geometry().center())


def _start_rename(qtbot, page: _Page, class_name: str) -> QLineEdit:
    """Double-click the name as Qt delivers it: a click, then the double-click and its release."""
    row = page.class_list.row_for(class_name)
    position = row.name_label.geometry().center()
    qtbot.mouseClick(row, Qt.MouseButton.LeftButton, pos=position)
    qtbot.mouseDClick(row, Qt.MouseButton.LeftButton, pos=position)
    assert row.is_renaming
    assert QApplication.focusWidget() is row.name_editor
    return row.name_editor


# What the list shows


def test_class_list_shows_a_row_per_class_and_makes_the_first_one_active(qtbot) -> None:
    page = _page(qtbot)
    class_list = page.class_list

    shown = []
    for row in class_list.rows:
        shown.append((row.number_label.text(), row.color, row.name_label.full_text(), row.count_label.text()))

    assert shown == [
        ("1", "#1f77b4", "CD8+", "1,234"),
        ("2", "#ff7f0e", "other", "1"),
        ("3", "#2ca02c", "unsure", "0"),
    ]
    assert class_list.header_label.full_text() == "3 classes"
    assert class_list.active_class == "CD8+"
    assert [row.is_active for row in class_list.rows] == [True, False, False]
    # Set from code: the list asks nothing and says nothing.
    assert page.asked == []
    assert page.activated == []


def test_class_list_shows_new_colors_and_counts_in_the_same_rows(qtbot) -> None:
    page = _page(qtbot)
    rows = page.class_list.rows

    # matplotlib knows "tab:red", and Qt does not.
    page.class_list.set_classes((AnnotationClass("CD8+", "tab:red", 1235), *_CLASSES[1:]))

    assert page.class_list.rows == rows
    assert rows[0].color == "#d62728"
    assert rows[0].count_label.text() == "1,235"


def test_class_list_shows_the_given_count_tooltip_or_else_the_number_of_objects(qtbot) -> None:
    page = _page(qtbot)
    labels = [row.count_label for row in page.class_list.rows]

    for label, objects in zip(labels, ("1,234 objects", "1 object", "0 objects"), strict=True):
        assert f">{objects}<" in label.toolTip()

    given = AnnotationClass("CD8+", "#1f77b4", 1234, count_tooltip="1,234 objects in the whole table, 12 in cells")
    page.class_list.set_classes((given, *_CLASSES[1:]))
    assert ">1,234 objects in the whole table, 12 in cells<" in labels[0].toolTip()

    # The same row goes back to the number of objects.
    page.class_list.set_classes(_CLASSES)
    assert ">1,234 objects<" in labels[0].toolTip()


def test_class_list_shows_predicted_counts_only_with_predictions(qtbot) -> None:
    page = _page(qtbot)
    class_list = page.class_list
    predicted_labels = [row.predicted_count_label for row in class_list.rows]

    assert class_list.annotations_header.isVisible()
    assert not class_list.predictions_header.isVisible()
    assert not any(label.isVisible() for label in predicted_labels)

    class_list.set_classes(_with_predictions(_CLASSES, 58217, 1, 0))

    assert class_list.predictions_header.isVisible()
    assert all(label.isVisible() for label in predicted_labels)
    assert [label.text() for label in predicted_labels] == ["58,217", "1", "0"]
    assert [row.count_label.text() for row in class_list.rows] == ["1,234", "1", "0"]
    assert ">58,217 objects, annotated objects included<" in predicted_labels[0].toolTip()
    assert ">1 object, annotated objects included<" in predicted_labels[1].toolTip()

    given = AnnotationClass("CD8+", "#1f77b4", 1, predicted_count=2, predicted_count_tooltip="2 objects in all")
    class_list.set_classes((given,))
    assert ">2 objects in all<" in predicted_labels[0].toolTip()

    class_list.set_classes(_CLASSES)

    assert not class_list.predictions_header.isVisible()
    assert not predicted_labels[0].isVisible()


def test_class_list_refuses_predicted_counts_of_only_some_classes(qtbot) -> None:
    page = _page(qtbot)

    with pytest.raises(ValueError, match="Either every class has a predicted count, or none has"):
        page.class_list.set_classes((*_with_predictions(_CLASSES[:1], 5), _CLASSES[1]))


@pytest.mark.parametrize(
    ("counts", "text"),
    [
        ({"debris": 17505}, '17,505 objects predicted as "debris", not in the list'),
        ({"debris": 1}, '1 object predicted as "debris", not in the list'),
        ({"debris": 2, "NK": 3}, '5 objects predicted as "debris" or "NK", not in the list'),
        ({"debris": 2, "B": 0, "NK": 3, "T": 1}, '6 objects predicted as "debris", "NK" or "T", not in the list'),
    ],
)
def test_class_list_says_which_predicted_classes_have_no_row(qtbot, counts: dict[str, int], text: str) -> None:
    page = _page(qtbot)
    label = page.class_list.unlisted_predictions_label
    assert not label.isVisible()

    page.class_list.set_classes(_CLASSES, unlisted_predictions=counts)

    assert label.isVisible()
    assert label.full_text() == text

    page.class_list.set_classes(_CLASSES, unlisted_predictions={"debris": 0})
    assert not label.isVisible()


@pytest.mark.parametrize("n_classes", [2, 12], ids=["all rows show", "with the scroll bar"])
def test_class_list_puts_the_headers_above_their_counts(qtbot, n_classes: int) -> None:
    """The counts end at one x in every row, below the end of their header, also when a count gets longer."""
    classes = tuple(AnnotationClass(f"class {number}", "#1f77b4", number) for number in range(n_classes))
    page = _page(qtbot, _with_predictions(classes, *range(n_classes)))
    class_list = page.class_list
    page.resize(430, 600)

    def right_edges(labels: list[QWidget]) -> set[int]:
        return {label.mapTo(class_list, label.rect().topRight()).x() for label in labels}

    def is_aligned() -> bool:
        annotated = right_edges([class_list.annotations_header, *(row.count_label for row in class_list.rows)])
        predicted = right_edges(
            [class_list.predictions_header, *(row.predicted_count_label for row in class_list.rows)]
        )
        return len(annotated) == 1 and len(predicted) == 1 and annotated != predicted

    qtbot.waitUntil(is_aligned)
    assert (class_list.scroll_area.verticalScrollBar().maximum() > 0) == (n_classes == 12)

    # Wider than the header.
    class_list.set_classes(_with_predictions(classes, *[123456789012] * n_classes))
    label = class_list.rows[0].predicted_count_label
    qtbot.waitUntil(lambda: is_aligned() and label.width() >= label.text_width())
    assert class_list.predictions_header.width() == label.width()


def test_class_list_without_a_column_or_without_classes_says_so(qtbot) -> None:
    page = _page(qtbot, None)
    class_list = page.class_list

    assert not class_list.add_field.isEnabled()
    assert class_list.add_field.placeholderText() == "Choose a column first"
    assert not class_list.header_label.isVisible()
    assert not class_list.list_box.isVisible()

    class_list.set_classes(())

    assert class_list.add_field.isEnabled()
    assert class_list.add_field.placeholderText() == "Add a class"
    assert class_list.header_label.isVisible()
    assert class_list.header_label.full_text() == "No classes yet"
    assert not class_list.list_box.isVisible()
    assert class_list.active_class is None


def test_class_list_refuses_duplicate_classes(qtbot) -> None:
    page = _page(qtbot)

    with pytest.raises(ValueError, match="must be unique"):
        page.class_list.set_classes((_CLASSES[0], _CLASSES[0]))

    assert page.class_list.class_names == ("CD8+", "other", "unsure")


def test_class_list_scrolls_to_a_class_added_below_the_eighth_row(qtbot) -> None:
    classes = tuple(AnnotationClass(f"class {number}", "#1f77b4", 0) for number in range(1, 13))
    page = _page(qtbot, classes)
    class_list = page.class_list
    row_height = class_list.rows[0].sizeHint().height()

    assert class_list.scroll_area.height() == 8 * row_height + 7

    _add(qtbot, page, "last")

    scroll_bar = class_list.scroll_area.verticalScrollBar()
    qtbot.waitUntil(lambda: scroll_bar.maximum() > 0 and scroll_bar.value() == scroll_bar.maximum())


# Adding a class


def test_class_list_adds_a_typed_class_without_the_spaces_at_its_ends_and_makes_it_active(qtbot) -> None:
    page = _page(qtbot)

    _add(qtbot, page, "  NK cell ")

    assert page.asked == [("add", "NK cell")]
    assert page.class_list.active_class == "NK cell"
    assert page.activated == ["NK cell"]
    # The field is ready for the next class.
    assert page.class_list.add_field.text() == ""
    assert QApplication.focusWidget() is page.class_list.add_field


def test_class_list_makes_the_first_class_of_a_column_active(qtbot) -> None:
    page = _page(qtbot, ())

    _add(qtbot, page, "NK")

    assert page.class_list.active_class == "NK"
    assert page.class_list.row_for("NK").is_active
    assert page.class_list.header_label.full_text() == "1 class"


def test_class_list_makes_a_typed_class_that_exists_active(qtbot) -> None:
    page = _page(qtbot)

    _add(qtbot, page, "other")

    assert page.asked == []
    assert page.activated == ["other"]
    assert page.class_list.add_field.text() == ""


def test_class_list_does_not_add_a_class_without_a_name(qtbot) -> None:
    page = _page(qtbot)

    _add(qtbot, page, "   ")

    assert page.asked == []


def test_class_list_keeps_the_typed_name_when_its_owner_refuses_it(qtbot) -> None:
    page = _page(qtbot, refuses=True)

    _add(qtbot, page, "NK")

    assert page.asked == [("add", "NK")]
    assert page.class_list.add_field.text() == "NK"
    assert page.class_list.active_class == "CD8+"
    assert page.activated == []


# The active class


def test_class_list_makes_a_clicked_class_active(qtbot) -> None:
    page = _page(qtbot)

    _click(qtbot, page, "other")
    _click(qtbot, page, "other")

    assert page.class_list.active_class == "other"
    assert [row.is_active for row in page.class_list.rows] == [False, True, False]
    # The second click changes nothing.
    assert page.activated == ["other"]


def test_class_list_makes_the_class_with_a_number_active(qtbot) -> None:
    page = _page(qtbot)

    assert page.class_list.activate_number(3)
    assert page.class_list.active_class == "unsure"
    assert not page.class_list.activate_number(4)
    assert not page.class_list.activate_number(0)
    assert page.class_list.active_class == "unsure"
    assert page.activated == ["unsure"]


@pytest.mark.parametrize(
    ("active", "removed", "expected_active"),
    [("other", "other", "unsure"), ("unsure", "unsure", "other"), ("CD8+", "other", "CD8+")],
    ids=["the next class", "the class before the last one", "another class is removed"],
)
def test_class_list_has_an_active_class_after_a_class_is_removed(
    qtbot,
    active: str,
    removed: str,
    expected_active: str,
) -> None:
    page = _page(qtbot)
    _click(qtbot, page, active)

    qtbot.mouseClick(page.class_list.row_for(removed).remove_button, Qt.MouseButton.LeftButton)

    assert page.asked == [("remove", removed)]
    assert page.class_list.active_class == expected_active
    assert page.class_list.row_for(expected_active).is_active


def test_class_list_makes_the_first_class_of_another_column_active(qtbot) -> None:
    page = _page(qtbot)
    _click(qtbot, page, "other")
    page.class_list.add_field.setText("half a na")
    editor = _start_rename(qtbot, page, "other")
    editor.setText("negative")

    page.class_list.set_classes((AnnotationClass("CD14+", "#1f77b4", 0), _CLASSES[1]), new_column=True)

    assert page.class_list.active_class == "CD14+"
    # What was typed was meant for the other column.
    assert page.class_list.add_field.text() == ""
    assert not page.class_list.row_for("other").is_renaming
    assert page.asked == []


# Removing a class


def test_class_list_keeps_a_class_its_owner_does_not_remove(qtbot) -> None:
    page = _page(qtbot, refuses=True)

    qtbot.mouseClick(page.class_list.row_for("CD8+").remove_button, Qt.MouseButton.LeftButton)

    assert page.asked == [("remove", "CD8+")]
    assert page.class_list.class_names == ("CD8+", "other", "unsure")
    assert page.activated == []


def test_class_list_keeps_the_focus_when_its_last_class_is_removed(qtbot) -> None:
    page = _page(qtbot, _CLASSES[:1])
    page.other_field.setFocus()

    qtbot.mouseClick(page.class_list.row_for("CD8+").remove_button, Qt.MouseButton.LeftButton)

    assert page.class_list.active_class is None
    assert not page.class_list.list_box.isVisible()
    assert QApplication.focusWidget() is page.other_field


def test_class_list_removes_a_class_while_its_name_is_edited(qtbot) -> None:
    page = _page(qtbot, refuses=True)
    editor = _start_rename(qtbot, page, "other")
    editor.setText("unsure")

    qtbot.mouseClick(page.class_list.row_for("other").remove_button, Qt.MouseButton.LeftButton)

    # Only the removal is asked, and the warning goes with the editor.
    assert page.asked == [("remove", "other")]
    assert not page.class_list.row_for("other").is_renaming
    assert page.class_list.header_label.full_text() == "3 classes"


# Renaming a class


def test_class_list_renames_a_class_in_place_with_return(qtbot) -> None:
    page = _page(qtbot)
    row = page.class_list.row_for("other")
    row_height = row.height()

    editor = _start_rename(qtbot, page, "other")
    qtbot.wait(20)

    assert editor.selectedText() == "other"
    assert not row.name_label.isVisible()
    assert row.height() == row_height

    # Typing replaces the selected name; the space at its end goes.
    qtbot.keyClicks(editor, "negative ")
    qtbot.keyClick(editor, Qt.Key.Key_Return)

    assert page.asked == [("rename", "other", "negative")]
    assert page.class_list.class_names == ("CD8+", "negative", "unsure")
    # The first click of the double-click made the class active, and it stays active.
    assert page.class_list.active_class == "negative"
    assert page.activated == ["other"]


def test_class_list_leaves_the_focus_nowhere_after_a_rename(qtbot) -> None:
    page = _page(qtbot, refuses=True)
    editor = _start_rename(qtbot, page, "other")
    editor.setText("negative")

    qtbot.keyClick(editor, Qt.Key.Key_Return)

    # Qt would otherwise move the focus on, to a ×.
    assert page.asked == [("rename", "other", "negative")]
    assert QApplication.focusWidget() is None


def test_class_list_keeps_the_old_name_with_escape(qtbot) -> None:
    page = _page(qtbot)
    editor = _start_rename(qtbot, page, "other")
    editor.setText("negative")

    qtbot.keyClick(editor, Qt.Key.Key_Escape)

    assert page.asked == []
    assert not page.class_list.row_for("other").is_renaming
    assert page.class_list.row_for("other").name_label.isVisible()


@pytest.mark.parametrize("typed", ["", "   ", "other", " other "], ids=["empty", "spaces", "same", "same with spaces"])
def test_class_list_does_not_rename_to_an_empty_or_the_same_name(qtbot, typed: str) -> None:
    page = _page(qtbot)
    editor = _start_rename(qtbot, page, "other")
    editor.setText(typed)

    qtbot.keyClick(editor, Qt.Key.Key_Return)

    assert page.asked == []
    assert not page.class_list.row_for("other").is_renaming


def test_class_list_renames_when_the_user_leaves_the_editor(qtbot) -> None:
    page = _page(qtbot)
    editor = _start_rename(qtbot, page, "other")
    editor.setText("negative")

    page.other_field.setFocus()

    assert page.asked == [("rename", "other", "negative")]
    assert QApplication.focusWidget() is page.other_field


def test_class_list_renames_and_activates_when_the_user_clicks_another_class(qtbot) -> None:
    page = _page(qtbot)
    editor = _start_rename(qtbot, page, "other")
    editor.setText("negative")

    _click(qtbot, page, "unsure")

    assert page.asked == [("rename", "other", "negative")]
    assert page.class_list.active_class == "unsure"


def test_class_list_warns_about_a_name_in_use_and_keeps_the_editor_open(qtbot) -> None:
    page = _page(qtbot)
    header = page.class_list.header_label
    editor = _start_rename(qtbot, page, "other")

    editor.setText("CD8+ ")
    qtbot.keyClick(editor, Qt.Key.Key_Return)

    assert header.full_text() == '"CD8+" is already a class'
    assert page.class_list.row_for("other").is_renaming
    # The warning takes the whole line.
    assert not page.class_list.annotations_header.isVisible()

    editor.setText("CD8+ dim")

    assert header.full_text() == "3 classes"
    assert page.class_list.annotations_header.isVisible()

    editor.setText("CD8+")
    page.other_field.setFocus()

    # Leaving the editor keeps the old name.
    assert not page.class_list.row_for("other").is_renaming
    assert header.full_text() == "3 classes"
    assert page.asked == []


def test_class_list_keeps_an_open_editor_when_the_counts_change(qtbot) -> None:
    page = _page(qtbot)
    editor = _start_rename(qtbot, page, "other")
    editor.setText("negat")

    page.class_list.set_classes((_CLASSES[0], AnnotationClass("other", "#ff7f0e", 2), _CLASSES[2]))

    assert page.class_list.row_for("other").is_renaming
    assert editor.text() == "negat"
    assert QApplication.focusWidget() is editor
    assert page.asked == []


def test_class_list_closes_the_editor_of_a_class_that_is_gone(qtbot) -> None:
    page = _page(qtbot)
    editor = _start_rename(qtbot, page, "other")
    editor.setText("CD8+")

    page.class_list.set_classes((_CLASSES[0], _CLASSES[2]))

    assert page.asked == []
    assert page.class_list.header_label.full_text() == "2 classes"

from html import unescape

import pytest
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QFocusEvent
from qtpy.QtWidgets import QApplication, QLineEdit, QSizePolicy, QStyle, QStyleOptionFrame

from spatiato.widgets.common.inputs import (
    CompactComboBox,
    CompactLineEdit,
    CompleterPopupLineEdit,
    SearchableChoiceInput,
)


def test_compact_combo_box_uses_compact_width_policy(qtbot) -> None:
    combo = CompactComboBox(minimum_contents_length=12)
    qtbot.addWidget(combo)

    assert combo.sizeAdjustPolicy() == CompactComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    assert combo.minimumContentsLength() == 12
    assert combo.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Expanding


def test_compact_combo_box_elides_long_current_text_and_sets_tooltip(qtbot) -> None:
    combo = CompactComboBox(minimum_contents_length=4)
    combo.addItems(["short", "very_long_item_name_" * 5])
    combo.resize(120, 36)
    qtbot.addWidget(combo)

    combo.setCurrentIndex(0)
    combo._update_current_text_tooltip()

    assert combo.toolTip() == ""
    assert combo._elided_current_text() == "short"

    combo.setCurrentIndex(1)
    combo._update_current_text_tooltip()

    assert combo.toolTip() != ""
    assert combo._elided_current_text() != combo.currentText()


def test_compact_combo_box_uses_placeholder_text_when_current_index_is_unbound(qtbot) -> None:
    combo = CompactComboBox(minimum_contents_length=6)
    combo.setPlaceholderText("Choose segmentation mask")
    combo.addItems(["first"])
    combo.setCurrentIndex(-1)
    combo.resize(180, 36)
    qtbot.addWidget(combo)

    assert combo.currentText() == ""
    assert combo._elided_current_text().startswith("Choose segmentation")
    assert combo.toolTip() == ""


def test_compact_line_edit_default_preferred_contents_length_keeps_qt_width_hint(qtbot) -> None:
    line_edit = CompactLineEdit()
    plain_line_edit = QLineEdit()
    qtbot.addWidget(line_edit)
    qtbot.addWidget(plain_line_edit)

    assert line_edit.sizeHint() == plain_line_edit.sizeHint()


@pytest.mark.parametrize("line_edit_type", [CompactLineEdit, CompleterPopupLineEdit])
def test_compact_line_edit_width_hint_makes_room_for_preferred_contents_length(qtbot, line_edit_type) -> None:
    line_edit = line_edit_type(preferred_contents_length=12)
    plain_line_edit = QLineEdit()
    qtbot.addWidget(line_edit)
    qtbot.addWidget(plain_line_edit)

    # Qt's hint makes room for 17 "x" characters, so 5 fewer narrow it by 5 "x" widths.
    x_width = line_edit.fontMetrics().horizontalAdvance("x")
    assert line_edit.sizeHint().width() == plain_line_edit.sizeHint().width() - 5 * x_width
    assert line_edit.sizeHint().height() == plain_line_edit.sizeHint().height()
    assert line_edit.minimumSizeHint() == plain_line_edit.minimumSizeHint()


def test_compact_line_edit_keeps_qt_width_hint_for_preferred_contents_length_above_qt_default(qtbot) -> None:
    line_edit = CompactLineEdit(preferred_contents_length=30)
    plain_line_edit = QLineEdit()
    qtbot.addWidget(line_edit)
    qtbot.addWidget(plain_line_edit)

    assert line_edit.sizeHint() == plain_line_edit.sizeHint()


def test_compact_line_edit_rejects_preferred_contents_length_below_one(qtbot) -> None:
    with pytest.raises(ValueError, match="preferred_contents_length"):
        CompactLineEdit(preferred_contents_length=0)


def test_completer_line_edit_clears_text_reinserted_after_accepted_completion(qtbot) -> None:
    line_edit = CompleterPopupLineEdit()
    qtbot.addWidget(line_edit)
    line_edit.setText("AP")

    line_edit.clear_after_accepted_completion("DAPI")

    assert line_edit.text() == ""

    # Match Cocoa Qt's final write after activated callbacks return.
    line_edit.setText("DAPI")
    line_edit._completion_clear_timer.timeout.emit()

    assert line_edit.text() == ""


def test_completer_line_edit_preserves_unrelated_text_after_accepted_completion(qtbot) -> None:
    line_edit = CompleterPopupLineEdit()
    qtbot.addWidget(line_edit)
    line_edit.setText("AP")

    line_edit.clear_after_accepted_completion("DAPI")
    line_edit.setText("CD3")
    line_edit._completion_clear_timer.timeout.emit()

    assert line_edit.text() == "CD3"


def _choice_input(qtbot, choices: tuple[str, ...], *, value: str | None) -> tuple[SearchableChoiceInput, list[str]]:
    choice_input = SearchableChoiceInput(placeholder_text="Search coordinate systems")
    qtbot.addWidget(choice_input)
    choice_input.set_choices(choices, value=value)
    emitted: list[str] = []
    choice_input.value_changed.connect(emitted.append)
    return choice_input, emitted


def _type_and_return(choice_input: SearchableChoiceInput, text: str) -> None:
    choice_input.setText(text)
    choice_input.returnPressed.emit()


def test_searchable_choice_input_set_from_code_shows_the_value_and_emits_nothing(qtbot) -> None:
    choice_input, emitted = _choice_input(qtbot, ("global", "local"), value="global")

    assert choice_input.choices() == ("global", "local")
    assert choice_input.value() == "global"
    assert choice_input.text() == "global"
    assert choice_input.placeholderText() == "Search coordinate systems"

    choice_input.set_value("local")
    choice_input.set_choices(("aligned",), value=None)

    assert choice_input.value() is None
    assert choice_input.text() == ""
    assert emitted == []


def test_searchable_choice_input_rejects_a_value_outside_its_choices_and_duplicate_choices(qtbot) -> None:
    choice_input, _emitted = _choice_input(qtbot, ("global", "local"), value=None)

    with pytest.raises(ValueError, match="not one of the choices"):
        choice_input.set_value("aligned")
    with pytest.raises(ValueError, match="must be unique"):
        choice_input.set_choices(("global", "global"), value=None)


@pytest.mark.parametrize(
    ("typed_text", "expected_choice"),
    [("local", "local"), ("  LOCAL ", "local"), ("cal", "local"), ("ALIGN", "aligned_cells")],
    ids=["exact", "other case", "part of one choice", "part of one choice in other case"],
)
def test_searchable_choice_input_accepts_text_that_names_one_choice_on_return(
    qtbot,
    typed_text: str,
    expected_choice: str,
) -> None:
    choice_input, emitted = _choice_input(qtbot, ("global", "local", "aligned_cells"), value="global")

    _type_and_return(choice_input, typed_text)

    assert choice_input.value() == expected_choice
    assert choice_input.text() == expected_choice
    assert emitted == [expected_choice]


@pytest.mark.parametrize("typed_text", ["", "unknown", "l"], ids=["empty", "no match", "part of several choices"])
def test_searchable_choice_input_puts_back_the_value_for_other_text(qtbot, typed_text: str) -> None:
    choice_input, emitted = _choice_input(qtbot, ("global", "local"), value="global")

    _type_and_return(choice_input, typed_text)

    assert choice_input.value() == "global"
    assert choice_input.text() == "global"

    choice_input.setText(typed_text)
    choice_input.editingFinished.emit()

    assert choice_input.text() == "global"
    assert emitted == []


def test_searchable_choice_input_does_not_emit_for_the_current_choice(qtbot) -> None:
    choice_input, emitted = _choice_input(qtbot, ("global", "local"), value="global")

    _type_and_return(choice_input, "GLOBAL")

    assert choice_input.text() == "global"
    assert emitted == []


def test_searchable_choice_input_keeps_the_value_a_refusing_slot_puts_back(qtbot) -> None:
    choice_input = SearchableChoiceInput()
    qtbot.addWidget(choice_input)
    choice_input.set_choices(("global", "local"), value="global")
    choice_input.value_changed.connect(lambda _choice: choice_input.set_value("global"))

    choice_input.completer().activated[str].emit("local")

    assert choice_input.value() == "global"
    assert choice_input.text() == "global"

    # Match Cocoa Qt's write of the picked choice after the activated slots return.
    choice_input.setText("local")
    choice_input._show_value_timer.timeout.emit()

    assert choice_input.text() == "global"


def test_searchable_choice_input_lists_every_choice_while_it_shows_the_value(qtbot) -> None:
    choice_input, _emitted = _choice_input(qtbot, ("global", "local", "aligned"), value="global")
    completer = choice_input.completer()

    choice_input.show_completion_popup()

    assert completer.completionPrefix() == ""
    assert completer.completionCount() == 3

    choice_input.setText("al")
    choice_input.show_completion_popup()

    assert completer.completionPrefix() == "al"
    assert completer.completionCount() == 3
    choice_input.setText("loc")
    choice_input.show_completion_popup()

    assert completer.completionCount() == 1
    assert completer.currentCompletion() == "local"


def test_searchable_choice_input_keeps_its_text_out_of_the_chevron(qtbot) -> None:
    choice_input, _emitted = _choice_input(qtbot, ("global",), value="global")
    choice_input.resize(200, 32)
    option = QStyleOptionFrame()
    choice_input.initStyleOption(option)

    text_area = choice_input.style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, choice_input)
    chevron = choice_input.chevron_rect()

    assert text_area.right() < chevron.left()
    assert chevron.right() < choice_input.width()


def test_searchable_choice_input_lists_every_choice_on_a_click_on_the_chevron(qtbot) -> None:
    choice_input, _emitted = _choice_input(qtbot, ("global", "local"), value="global")
    choice_input.resize(200, 32)
    with qtbot.waitExposed(choice_input):
        choice_input.show()

    qtbot.mouseClick(choice_input, Qt.MouseButton.LeftButton, pos=choice_input.chevron_rect().center().toPoint())

    assert choice_input.completer().popup().isVisible()
    assert choice_input.completer().completionCount() == 2


@pytest.mark.parametrize(
    ("reason", "lists_choices"),
    [
        (Qt.FocusReason.TabFocusReason, True),
        (Qt.FocusReason.BacktabFocusReason, True),
        (Qt.FocusReason.ShortcutFocusReason, False),
        (Qt.FocusReason.PopupFocusReason, False),
        (Qt.FocusReason.ActiveWindowFocusReason, False),
        (Qt.FocusReason.OtherFocusReason, False),
    ],
    ids=lambda value: value.name if isinstance(value, Qt.FocusReason) else str(value),
)
def test_searchable_choice_input_lists_its_choices_when_the_keyboard_moves_the_focus_in(
    qtbot,
    reason: Qt.FocusReason,
    lists_choices: bool,
) -> None:
    # Focus that comes back on its own, as when the list closes after a pick, opens nothing.
    choice_input, _emitted = _choice_input(qtbot, ("global", "local"), value="global")
    choice_input.resize(200, 32)
    with qtbot.waitExposed(choice_input):
        choice_input.show()
    choice_input.completer().popup().hide()

    QApplication.sendEvent(choice_input, QFocusEvent(QEvent.Type.FocusIn, reason))

    assert choice_input.completer().popup().isVisible() is lists_choices


_LONG_CHOICE = "cell_labels_global_single_scale_region_of_interest_1"


def test_searchable_choice_input_shows_the_start_of_a_long_picked_choice(qtbot) -> None:
    choice_input, emitted = _choice_input(qtbot, ("global", _LONG_CHOICE), value="global")
    choice_input.resize(160, 32)

    choice_input.completer().activated[str].emit(_LONG_CHOICE)
    # Match Qt's write of the picked choice, with the cursor at its end, after the activated slots return.
    choice_input.setText(_LONG_CHOICE)
    choice_input._show_value_timer.timeout.emit()

    assert emitted == [_LONG_CHOICE]
    assert choice_input.text() == _LONG_CHOICE
    assert choice_input.cursorPosition() == 0


def test_searchable_choice_input_selects_its_text_from_the_start_on_entry(qtbot) -> None:
    choice_input, _emitted = _choice_input(qtbot, (_LONG_CHOICE,), value=_LONG_CHOICE)
    choice_input.resize(160, 32)

    choice_input._select_all_timer.timeout.emit()

    assert choice_input.selectedText() == _LONG_CHOICE
    assert choice_input.cursorPosition() == 0


def test_searchable_choice_input_ends_a_choice_that_does_not_fit_in_an_ellipsis(qtbot) -> None:
    choice_input, _emitted = _choice_input(qtbot, ("global", _LONG_CHOICE), value="global")
    choice_input.resize(160, 32)

    assert choice_input._elided_text() == "global"

    choice_input.set_value(_LONG_CHOICE)
    elided_text = choice_input._elided_text()

    assert elided_text.endswith("…")
    assert _LONG_CHOICE.startswith(elided_text.removesuffix("…"))


def test_searchable_choice_input_shows_a_long_value_in_its_tooltip(qtbot) -> None:
    long_name = "coordinate_system_of_a_very_long_region_of_interest_name"
    choice_input, _emitted = _choice_input(qtbot, ("global", long_name), value="global")
    choice_input.resize(160, 32)

    choice_input.set_value("global")

    assert choice_input.toolTip() == ""

    choice_input.set_value(long_name)

    assert long_name in unescape(choice_input.toolTip()).replace("&#8203;", "").replace("\u200b", "")


def test_searchable_choice_input_shows_its_description_below_a_long_value_in_its_tooltip(qtbot) -> None:
    choice_input = SearchableChoiceInput(description="Select a labels element.")
    qtbot.addWidget(choice_input)
    choice_input.resize(160, 32)
    choice_input.set_choices(("blobs", _LONG_CHOICE), value="blobs")

    def tooltip_text() -> str:
        return unescape(choice_input.toolTip()).replace("&#8203;", "").replace("\u200b", "")

    assert "Select a labels element." in tooltip_text()
    assert "blobs" not in tooltip_text()

    choice_input.set_value(_LONG_CHOICE)

    assert tooltip_text().index(_LONG_CHOICE) < tooltip_text().index("Select a labels element.")


def test_searchable_choice_input_accepts_a_picked_choice_with_spaces_at_its_ends_as_it_is(qtbot) -> None:
    choice_input, emitted = _choice_input(qtbot, ("local", " local "), value="local")

    choice_input.completer().activated[str].emit(" local ")

    assert choice_input.value() == " local "
    assert emitted == [" local "]

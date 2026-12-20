import pytest
from qtpy.QtWidgets import QLineEdit, QSizePolicy

from spatiato.widgets.common.inputs import CompactComboBox, CompactLineEdit, CompleterPopupLineEdit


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

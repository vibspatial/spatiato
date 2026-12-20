import gc
import weakref
from collections.abc import Iterator

import pytest
from napari.settings import get_settings
from napari.utils.theme import decrease, increase
from qtpy.QtCore import QObject
from qtpy.QtGui import QPixmap
from qtpy.QtWidgets import QLabel, QLineEdit, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from spatiato._resources import get_combo_arrow_path, get_logo_path
from spatiato.widgets.shared_styles import (
    HEADER_LOGO_WIDTH,
    LOGO_NAVY_COLOR,
    WIDGET_TEXT_MUTED_COLOR,
    CompactComboBox,
    CompactLineEdit,
    CompleterPopupLineEdit,
    SegmentedControl,
    apply_widget_root_style,
    build_input_control_stylesheet,
    create_header_logo,
    format_feedback_identifier,
    format_tooltip,
    set_small_text,
)


@pytest.fixture
def restore_napari_font_size() -> Iterator[None]:
    """Restore napari's font size setting after a test changes it."""
    appearance = get_settings().appearance
    previous_font_size = appearance.font_size
    try:
        yield
    finally:
        appearance.font_size = previous_font_size


def _type_scale_point_sizes(font_size: int) -> tuple[float, float]:
    """Return the point sizes of a tool button's text and of small text for napari's `font_size`.

    They are one napari step above and one below `font_size`.
    """
    napari_size = f"{font_size}pt"
    body_size = float(increase(napari_size, "1").removesuffix("pt"))
    small_size = float(decrease(napari_size, "1").removesuffix("pt"))
    return body_size, small_size


def test_widget_root_style_sizes_text_from_napari_font_size_and_follows_changes(
    qtbot, restore_napari_font_size: None
) -> None:
    root = QWidget()
    qtbot.addWidget(root)
    apply_widget_root_style(root)
    tool_button = QToolButton(root)
    tool_button.setText("Labels (2)")
    small_label = QLabel("1 colored layer", root)
    small_label.setStyleSheet("color: #aeb6c2; font-weight: 600;")
    set_small_text(small_label)
    tool_button.ensurePolished()
    small_label.ensurePolished()

    appearance = get_settings().appearance
    body_size, small_size = _type_scale_point_sizes(appearance.font_size)
    assert tool_button.font().pointSizeF() == pytest.approx(body_size)
    assert small_label.font().pointSizeF() == pytest.approx(small_size)

    # Nothing in Python refers to the root's follower: the root keeps it alive.
    gc.collect()
    appearance.font_size += 4

    body_size, small_size = _type_scale_point_sizes(appearance.font_size)
    assert tool_button.font().pointSizeF() == pytest.approx(body_size)
    assert small_label.font().pointSizeF() == pytest.approx(small_size)


def test_set_small_text_restyles_a_widget_that_is_already_styled(qtbot, restore_napari_font_size: None) -> None:
    appearance = get_settings().appearance
    # A size the label's default font does not have, so that the change shows.
    appearance.font_size = 20
    root = QWidget()
    qtbot.addWidget(root)
    apply_widget_root_style(root)
    label = QLabel("2 channels", root)
    label.ensurePolished()
    _body_size, small_size = _type_scale_point_sizes(appearance.font_size)
    assert label.font().pointSizeF() != pytest.approx(small_size)

    set_small_text(label)

    assert label.font().pointSizeF() == pytest.approx(small_size)


def test_widget_root_style_stops_following_napari_font_size_once_the_root_is_deleted(
    qtbot, restore_napari_font_size: None
) -> None:
    root = QWidget()
    apply_widget_root_style(root)
    follower = root.findChild(QObject)
    assert follower is not None
    follower_ref = weakref.ref(follower)
    del follower

    with qtbot.waitSignal(root.destroyed):
        root.deleteLater()
    del root
    gc.collect()

    # napari's event held the follower weakly, so a change no longer reaches the deleted root.
    assert follower_ref() is None
    get_settings().appearance.font_size += 1


def test_build_input_control_stylesheet_suffixes_each_selector_individually() -> None:
    stylesheet = build_input_control_stylesheet("QComboBox, QLineEdit")

    assert "QComboBox:disabled, QLineEdit:disabled" in stylesheet
    assert "QComboBox:focus, QLineEdit:focus" in stylesheet
    assert "QComboBox, QLineEdit:disabled" not in stylesheet
    assert "QComboBox, QLineEdit:focus" not in stylesheet


def test_compact_combo_box_uses_compact_width_policy(qtbot) -> None:
    combo = CompactComboBox(minimum_contents_length=12)
    qtbot.addWidget(combo)

    assert combo.sizeAdjustPolicy() == CompactComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    assert combo.minimumContentsLength() == 12
    assert combo.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Expanding


def test_create_header_logo_shows_packaged_logo_at_header_width(qtbot) -> None:
    assert get_logo_path().is_file()

    logo_label = create_header_logo("test_header_logo")
    qtbot.addWidget(logo_label)

    pixmap = logo_label.pixmap()
    assert logo_label.objectName() == "test_header_logo"
    assert pixmap is not None and not pixmap.isNull()
    assert round(pixmap.width() / pixmap.devicePixelRatio()) == HEADER_LOGO_WIDTH


def test_logo_svg_uses_navy_that_header_logo_recolors() -> None:
    # If the logo's navy changes, the header would silently draw it unreadable on the dark widget surface.
    assert LOGO_NAVY_COLOR in get_logo_path().read_text(encoding="utf-8")


def test_combo_box_style_draws_the_packaged_chevron_in_the_muted_text_color(qtbot) -> None:
    arrow_path = get_combo_arrow_path()

    assert f'QComboBox::down-arrow {{ image: url("{arrow_path.as_posix()}")' in build_input_control_stylesheet(
        "QComboBox"
    )
    # A style sheet that cannot load the image draws no arrow at all.
    assert not QPixmap(str(arrow_path)).isNull()
    # The chevron is a file, so the style sheet's colors do not reach it.
    assert WIDGET_TEXT_MUTED_COLOR in arrow_path.read_text(encoding="utf-8")


def test_segmented_control_keeps_exactly_one_segment_checked(qtbot) -> None:
    control = SegmentedControl(accessible_name="Display mode")
    qtbot.addWidget(control)
    overlay = control.add_segment("Overlay")
    stack = control.add_segment("Stack")
    overlay.setChecked(True)
    toggles: list[tuple[str, bool]] = []
    overlay.toggled.connect(lambda checked: toggles.append(("Overlay", checked)))
    stack.toggled.connect(lambda checked: toggles.append(("Stack", checked)))

    stack.click()

    assert (overlay.isChecked(), stack.isChecked()) == (False, True)
    # The control unchecks the other segment before it checks the clicked one.
    assert toggles == [("Overlay", False), ("Stack", True)]

    # The checked segment cannot be unchecked, by a click or in code.
    stack.click()
    stack.setChecked(False)

    assert (overlay.isChecked(), stack.isChecked()) == (False, True)
    assert control.accessibleName() == "Display mode"


def test_segmented_control_is_as_high_as_an_input_field(qtbot) -> None:
    root = QWidget()
    qtbot.addWidget(root)
    apply_widget_root_style(root)
    layout = QVBoxLayout(root)
    control = SegmentedControl(accessible_name="Display mode")
    control.add_segment("Overlay").setChecked(True)
    control.add_segment("Stack")
    line_edit = CompactLineEdit()
    line_edit.setStyleSheet(build_input_control_stylesheet("QLineEdit"))
    layout.addWidget(control)
    layout.addWidget(line_edit)
    root.show()
    qtbot.waitExposed(root)

    assert control.height() == line_edit.height()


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


def test_format_tooltip_preserves_line_breaks_and_adds_soft_wrap_points() -> None:
    tooltip = format_tooltip("Image: very_long_identifier_name\nCoordinate system: global/test")

    assert "<br>" in tooltip
    assert "max-width: 360px" in tooltip
    assert "_&#8203;" in tooltip
    assert "/&#8203;" in tooltip


def test_format_feedback_identifier_respects_compact_max_length() -> None:
    display_name, was_shortened = format_feedback_identifier("identifier_" + "x" * 80, max_length=32)

    assert was_shortened is True
    assert len(display_name) == 32
    assert "…" in display_name


def test_format_feedback_identifier_rejects_too_small_max_length() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        format_feedback_identifier("identifier", max_length=3)

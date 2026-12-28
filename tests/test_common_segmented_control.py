from qtpy.QtWidgets import QVBoxLayout, QWidget

from spatiato.widgets.common.inputs import CompactLineEdit
from spatiato.widgets.common.root_style import apply_widget_root_style
from spatiato.widgets.common.segmented_control import SegmentedControl
from spatiato.widgets.common.stylesheets import build_input_control_stylesheet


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
    with qtbot.waitExposed(root):
        root.show()

    assert control.height() == line_edit.height()

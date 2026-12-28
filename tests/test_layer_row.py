from __future__ import annotations

from collections.abc import Callable
from html import unescape

import numpy as np
import pytest
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import QPoint, Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import QCheckBox, QWidget

from spatiato.viewer.adapter import BaseLayerBinding, ImageLayerBinding, LabelsLayerBinding, ShapesLayerBinding
from spatiato.widgets.common.image_layer_row import _ImageLayerRow
from spatiato.widgets.common.layer_row import _LayerRow, _LoadLayerRow
from spatiato.widgets.common.theme import WIDGET_ACCENT_BORDER_COLOR, WIDGET_ACCENT_SOFT_COLOR


def _labels_binding() -> LabelsLayerBinding:
    return LabelsLayerBinding(
        layer=Labels(np.zeros((4, 4), dtype=np.int32)),
        element_name="blobs_labels",
        coordinate_system="global",
        sdata_id=1,
    )


def _shapes_binding() -> ShapesLayerBinding:
    return ShapesLayerBinding(
        layer=Shapes([np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0]])], shape_type="polygon"),
        element_name="regions",
        coordinate_system="global",
        sdata_id=1,
    )


def _point_radius_shapes_binding() -> ShapesLayerBinding:
    return ShapesLayerBinding(
        layer=Points(np.zeros((2, 2))),
        element_name="circles",
        coordinate_system="global",
        sdata_id=1,
        shapes_rendering_mode="points",
    )


LAYER_BINDING_CASES = [
    pytest.param(_labels_binding, id="labels"),
    pytest.param(_shapes_binding, id="shapes"),
    pytest.param(_point_radius_shapes_binding, id="point-radius-shapes"),
]


def _make_row(binding: BaseLayerBinding) -> _LayerRow:
    return _LayerRow(binding, display_label="cells", accessibility_label="layer cells")


def _layout_widgets(row: QWidget) -> list[object]:
    layout = row.layout()
    return [layout.itemAt(index).widget() for index in range(layout.count())]


def _tab_order(row: QWidget, widgets: list[QWidget]) -> list[QWidget]:
    """Return `widgets` in the order the Tab key reaches them, following the row's focus chain."""
    order = []
    widget = row.nextInFocusChain()
    while widget is not row:
        if widget in widgets:
            order.append(widget)
        widget = widget.nextInFocusChain()
    return order


@pytest.mark.parametrize("make_binding", LAYER_BINDING_CASES)
def test_layer_row_emits_identity_free_intent_without_mutating_the_layer(
    qtbot,
    make_binding: Callable[[], BaseLayerBinding],
) -> None:
    binding = make_binding()
    row = _make_row(binding)
    visibility_requests: list[bool] = []
    removal_requests: list[str] = []
    qtbot.addWidget(row)
    row.visibility_change_requested.connect(visibility_requests.append)
    row.remove_requested.connect(lambda: removal_requests.append("remove"))

    row.visibility_button.click()
    row.remove_button.click()

    assert row.binding is binding
    assert row.layer_label.text() == "cells"
    assert "layer cells" in row.visibility_button.toolTip()
    assert row.remove_button.accessibleName() == "Remove layer cells from viewer"
    assert visibility_requests == [False]
    assert removal_requests == ["remove"]
    assert binding.layer.visible is True


@pytest.mark.parametrize("make_binding", LAYER_BINDING_CASES)
def test_layer_row_renders_native_visibility_events_until_disposed(
    qtbot,
    make_binding: Callable[[], BaseLayerBinding],
) -> None:
    binding = make_binding()
    row = _make_row(binding)
    visibility_requests: list[bool] = []
    qtbot.addWidget(row)
    row.visibility_change_requested.connect(visibility_requests.append)

    assert row.visibility_button.isChecked()

    binding.layer.visible = False

    assert not row.visibility_button.isChecked()
    assert "Show layer cells" in row.visibility_button.toolTip()
    assert visibility_requests == []

    row.dispose()
    row.dispose()
    binding.layer.visible = True

    assert not row.visibility_button.isChecked()


def test_layer_row_refreshes_its_presentation_from_the_layer(qtbot) -> None:
    """An owner refreshes the row after an assignment that emits no napari event."""
    binding = _labels_binding()
    row = _make_row(binding)
    qtbot.addWidget(row)

    row.visibility_button.click()
    assert not row.visibility_button.isChecked()

    row.refresh_presentation()

    assert row.visibility_button.isChecked()


def test_layer_row_changes_its_label_and_accessible_names(qtbot) -> None:
    binding = _labels_binding()
    row = _make_row(binding)
    qtbot.addWidget(row)

    row.set_display_label("nuclei", accessibility_label="layer nuclei")

    assert row.display_label == "nuclei"
    assert row.accessibility_label == "layer nuclei"
    assert row.layer_label.text() == "nuclei"
    assert row.layer_label.accessibleName() == "layer nuclei"
    assert row.remove_button.accessibleName() == "Remove layer nuclei from viewer"
    assert "Remove layer nuclei from viewer" in row.remove_button.toolTip()
    assert row.visibility_button.accessibleName() == "Hide layer nuclei"
    assert "Hide layer nuclei" in row.visibility_button.toolTip()

    binding.layer.visible = False

    assert row.visibility_button.accessibleName() == "Show layer nuclei"


def test_layer_row_shows_and_clears_a_warning(qtbot) -> None:
    row = _make_row(_labels_binding())
    qtbot.addWidget(row)
    message = "Source `obs: celltype` is no longer available."

    assert row.warning_label.isHidden()
    assert row.warning_message is None

    row.set_warning(message)

    assert not row.warning_label.isHidden()
    assert row.warning_message == message
    assert '"obs: celltype" is no longer available.' in unescape(row.warning_label.toolTip())
    assert row.warning_label.accessibleName() == f"Warning: {message}"
    assert row.layer_label.text() == "cells"

    row.set_warning(None)

    assert row.warning_label.isHidden()
    assert row.warning_message is None
    assert row.warning_label.toolTip() == ""


def test_layer_row_places_added_controls_between_the_label_and_the_warning(qtbot) -> None:
    """Controls are laid out in the order they are added; the owner connects their signals."""
    row = _make_row(_shapes_binding())
    qtbot.addWidget(row)
    fill_checkbox = QCheckBox("Fill")
    other_control = QCheckBox("Other")
    fill_requests: list[bool] = []
    fill_checkbox.toggled.connect(fill_requests.append)

    row.add_control(fill_checkbox)
    row.add_control(other_control)
    fill_checkbox.click()

    assert _layout_widgets(row) == [
        row.visibility_button,
        row.layer_label,
        fill_checkbox,
        other_control,
        row.warning_label,
        row.remove_button,
    ]
    assert fill_checkbox.parent() is row
    assert fill_requests == [True]


def test_layer_row_reaches_added_controls_with_tab_in_their_layout_order(qtbot) -> None:
    """The Tab key goes from the eye button through the controls to the remove button."""
    row = _make_row(_shapes_binding())
    qtbot.addWidget(row)
    fill_checkbox = QCheckBox("Fill")
    other_control = QCheckBox("Other")

    row.add_control(fill_checkbox)
    row.add_control(other_control)

    widgets = [row.visibility_button, fill_checkbox, other_control, row.remove_button]
    assert _tab_order(row, widgets) == widgets


def test_layer_row_has_neutral_object_names(qtbot) -> None:
    row = _make_row(_labels_binding())
    qtbot.addWidget(row)

    assert row.objectName() == "layer_row"
    assert row.visibility_button.objectName() == "layer_visibility_button"
    assert row.layer_label.objectName() == "layer_label"
    assert row.warning_label.objectName() == "layer_warning_label"
    assert row.remove_button.objectName() == "layer_remove_button"


def test_image_layer_row_is_a_layer_row_with_its_color_button_as_a_control(qtbot) -> None:
    """The image row keeps its object names, and its color button sits, and takes Tab focus, where it did."""
    layer = Image(np.zeros((4, 4)), colormap="#00FFFF")
    binding = ImageLayerBinding(
        layer=layer,
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=0,
        channel_name="DAPI",
    )
    row = _ImageLayerRow(binding, display_label="DAPI", accessibility_label="channel DAPI")
    qtbot.addWidget(row)

    assert isinstance(row, _LayerRow)
    assert row.objectName() == "image_layer_row"
    assert row.visibility_button.objectName() == "image_layer_visibility_button"
    assert row.layer_label.objectName() == "image_layer_label"
    assert row.color_button.objectName() == "image_layer_color_button"
    assert row.remove_button.objectName() == "image_layer_remove_button"
    assert _layout_widgets(row) == [
        row.visibility_button,
        row.layer_label,
        row.color_button,
        row.warning_label,
        row.remove_button,
    ]
    widgets = [row.visibility_button, row.color_button, row.remove_button]
    assert _tab_order(row, widgets) == widgets


def test_image_layer_row_with_its_color_button_is_as_high_as_a_layer_row(qtbot) -> None:
    # The color button's style sheet sizes its box inside the border; a box of the
    # full height would make the row taller than the rows without a color button.
    binding = ImageLayerBinding(
        layer=Image(np.zeros((4, 4)), colormap="#00FFFF"),
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=0,
        channel_name="DAPI",
    )
    container = QWidget()
    qtbot.addWidget(container)
    image_row = _ImageLayerRow(binding, display_label="DAPI", accessibility_label="channel DAPI", parent=container)
    layer_row = _LayerRow(_labels_binding(), display_label="cells", accessibility_label="layer cells", parent=container)
    with qtbot.waitExposed(container):
        container.show()

    assert image_row.color_button.height() == image_row.remove_button.height()
    assert image_row.sizeHint().height() == layer_row.sizeHint().height()


def test_layer_row_requests_activation_for_a_left_click_outside_its_buttons_and_controls(qtbot) -> None:
    binding = _labels_binding()
    row = _make_row(binding)
    qtbot.addWidget(row)
    checkbox = QCheckBox("Fill")
    row.add_control(checkbox)
    row.set_warning("Source `obs: celltype` is no longer available.")
    with qtbot.waitExposed(row):
        row.show()
    activations: list[str] = []
    row.activation_requested.connect(lambda: activations.append("activate"))

    qtbot.mouseClick(row.layer_label, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(row.warning_label, Qt.MouseButton.LeftButton)

    assert activations == ["activate", "activate"]

    # The buttons and controls take their own clicks, a right click is no
    # click, and a press released outside the row is none either.
    for widget in (row.visibility_button, checkbox, row.remove_button):
        qtbot.mouseClick(widget, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(row.layer_label, Qt.MouseButton.RightButton)
    qtbot.mousePress(row.layer_label, Qt.MouseButton.LeftButton)
    qtbot.mouseRelease(row, Qt.MouseButton.LeftButton, pos=QPoint(row.width() + 10, row.height() + 10))

    assert activations == ["activate", "activate"]
    # The row only asks: it neither highlights itself nor changes the layer,
    # also not for the click on its eye button.
    assert not row.is_active
    assert binding.layer.visible is True


def test_layer_row_is_highlighted_only_while_it_is_active(qtbot) -> None:
    # In a parent, as in a card: a window paints its own background differently.
    container = QWidget()
    container.setStyleSheet("QWidget { background: transparent; }")
    qtbot.addWidget(container)
    row = _make_row(_labels_binding())
    row.setParent(container)
    with qtbot.waitExposed(container):
        container.show()

    def colors() -> tuple[str, str]:
        # Two points in the row's margins, beside the eye button and beside the
        # remove button, as the parent paints them: a grab of the row itself
        # always fills its background. The left one is on the accent bar.
        image = container.grab().toImage()
        middle = row.height() // 2
        left = row.mapTo(container, QPoint(1, middle)) * image.devicePixelRatio()
        right = row.mapTo(container, QPoint(row.width() - 2, middle)) * image.devicePixelRatio()
        return QColor(image.pixel(left)).name(), QColor(image.pixel(right)).name()

    assert not row.is_active
    inactive_colors = colors()
    assert WIDGET_ACCENT_BORDER_COLOR not in inactive_colors
    assert WIDGET_ACCENT_SOFT_COLOR not in inactive_colors

    row.set_active(True)

    assert row.is_active
    assert colors() == (WIDGET_ACCENT_BORDER_COLOR, WIDGET_ACCENT_SOFT_COLOR)
    assert row.layer_label.accessibleDescription() == "Active layer"

    row.set_active(False)

    assert not row.is_active
    assert colors() == inactive_colors
    assert row.layer_label.accessibleDescription() == ""


def test_load_layer_row_asks_to_load_the_layer_it_names(qtbot) -> None:
    row = _LoadLayerRow(accessibility_label="labels layer cells", text="Not in viewer")
    qtbot.addWidget(row)
    requests: list[str] = []
    row.load_requested.connect(lambda: requests.append("load"))

    row.load_button.click()

    assert requests == ["load"]
    assert row.status_label.full_text() == "Not in viewer"
    assert row.status_label.accessibleName() == "Not in viewer"
    assert row.load_button.text() == "Load"
    assert row.load_button.accessibleName() == "Load labels layer cells in viewer"
    assert "Load labels layer cells in viewer" in row.load_button.toolTip()


def test_load_layer_row_has_the_height_and_label_position_of_a_layer_row(qtbot) -> None:
    # The two rows take turns in one place: when the layer loads, its text stays where it was.
    container = QWidget()
    qtbot.addWidget(container)
    load_row = _LoadLayerRow(accessibility_label="labels layer cells", parent=container)
    layer_row = _LayerRow(_labels_binding(), display_label="cells", accessibility_label="layer cells", parent=container)
    with qtbot.waitExposed(container):
        container.show()

    assert load_row.sizeHint().height() == layer_row.sizeHint().height()
    assert load_row.status_label.x() == layer_row.layer_label.x()


def test_load_layer_row_without_eye_slot_starts_its_text_at_its_left_margin(qtbot) -> None:
    row = _LoadLayerRow(accessibility_label="channel 0", reserve_eye_slot=False)
    qtbot.addWidget(row)
    with qtbot.waitExposed(row):
        row.show()

    assert row.status_label.x() == row.layout().contentsMargins().left()


def test_load_layer_row_puts_its_controls_between_its_text_and_load(qtbot) -> None:
    color_control = QCheckBox("Color")
    other_control = QCheckBox("Other")
    row = _LoadLayerRow(accessibility_label="channel 0", controls=(color_control, other_control))
    qtbot.addWidget(row)
    with qtbot.waitExposed(row):
        row.show()

    widgets = [row.status_label, color_control, other_control, row.load_button]
    left_edges = [widget.mapTo(row, QPoint(0, 0)).x() for widget in widgets]
    assert left_edges == sorted(left_edges)
    assert len(set(left_edges)) == len(left_edges)
    # The Tab key goes through the controls in the order given, then to "Load".
    focusable_widgets = [color_control, other_control, row.load_button]
    assert _tab_order(row, focusable_widgets) == focusable_widgets

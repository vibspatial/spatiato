"""Helpers for tests that show a napari `ViewerModel`'s layers in napari's Qt layer list and click its rows."""

from __future__ import annotations

from napari._qt.containers import QtLayerList
from napari.components import ViewerModel
from napari.layers import Layer
from qtpy.QtCore import QModelIndex, QPoint, Qt
from qtpy.QtTest import QTest


def show_layer_list(qtbot, viewer: ViewerModel) -> QtLayerList:
    """Show the layers of `viewer` in napari's Qt layer list, as napari's window does."""
    layer_list = QtLayerList(viewer.layers)
    qtbot.addWidget(layer_list)
    layer_list.resize(300, 300)
    layer_list.show()
    return layer_list


def click_layer_list_row(layer_list: QtLayerList, layer: Layer) -> None:
    """Click the row of `layer` with the left mouse button."""
    QTest.mouseClick(layer_list.viewport(), Qt.MouseButton.LeftButton, pos=_row_center(layer_list, layer))


def is_selected_in_napari_and_layer_list(viewer: ViewerModel, layer_list: QtLayerList, layer: Layer) -> bool:
    """Return whether `layer` is napari's active layer and the only selected and the current row of the list."""
    selected_layers = [_row_layer(layer_list, index) for index in layer_list.selectionModel().selectedRows()]
    return (
        viewer.layers.selection.active is layer
        and selected_layers == [layer]
        and _row_layer(layer_list, layer_list.currentIndex()) is layer
    )


def _row_layer(layer_list: QtLayerList, index: QModelIndex) -> Layer:
    # napari's layer list shows the layers in reverse through a proxy model.
    proxy = layer_list.model()
    return proxy.sourceModel().getItem(proxy.mapToSource(index))


def _row_center(layer_list: QtLayerList, layer: Layer) -> QPoint:
    model = layer_list.model()
    for row in range(model.rowCount()):
        index = model.index(row, 0)
        if _row_layer(layer_list, index) is layer:
            return layer_list.visualRect(index).center()
    raise AssertionError(f"{layer.name} has no row in the layer list")

"""The number keys 1 to 9 of the class list, next to napari's own use of them on a labels layer."""

from __future__ import annotations

import numpy as np
import pytest
from napari.layers import Labels
from napari.utils.key_bindings import KeymapHandler
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDockWidget, QLineEdit, QMainWindow, QVBoxLayout, QWidget

from spatiato.widgets.object_classification.number_keys import ClassNumberKeys


class _LabelsWithPaintKey(Labels):
    """A labels layer whose class has napari's 2 key; napari itself binds it only once a viewer is opened."""

    class_keymap = {"2": lambda layer: setattr(layer, "mode", "paint")}


class _Canvas(QWidget):
    """Hand the keys it gets to the layer's key bindings, as napari's canvas does."""

    def __init__(self, layer: Labels) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._handler = KeymapHandler()
        self._handler.keymap_providers = [layer]

    def keyPressEvent(self, event) -> None:
        self._handler.press_key(event.text())


class _Window(QMainWindow):
    """A window with a canvas, and a docked panel that owns the number keys and a text field."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = _LabelsWithPaintKey(np.ones((4, 4), dtype=np.int32))
        self.layer.mode = "pick"
        self.canvas = _Canvas(self.layer)
        self.setCentralWidget(self.canvas)
        self.panel = QWidget()
        self.field = QLineEdit()
        QVBoxLayout(self.panel).addWidget(self.field)
        self.dock = QDockWidget()
        self.dock.setWidget(self.panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.numbers: list[int] = []
        self.keys = ClassNumberKeys(self.panel, self.numbers.append)


@pytest.fixture
def window(qtbot) -> _Window:
    window = _Window()
    qtbot.addWidget(window)
    with qtbot.waitActive(window):
        window.show()
        window.activateWindow()
    return window


def _press_on_canvas(qtbot, window: _Window, key: Qt.Key) -> None:
    window.canvas.setFocus()
    qtbot.keyClick(window.canvas, key)


def test_napari_has_its_number_keys_until_ours_are_enabled(qtbot, window: _Window) -> None:
    """The control for the tests below: without our keys, 2 does select napari's paint tool."""
    _press_on_canvas(qtbot, window, Qt.Key.Key_2)

    assert window.numbers == []
    assert window.layer.mode == "paint"


def test_enabled_keys_are_used_once_and_do_not_reach_napari(qtbot, window: _Window) -> None:
    window.keys.enable(window.layer)

    _press_on_canvas(qtbot, window, Qt.Key.Key_2)
    _press_on_canvas(qtbot, window, Qt.Key.Key_9)

    assert window.numbers == [2, 9]
    assert window.layer.mode == "pick"


def test_enabled_keys_also_work_when_the_panel_is_a_window_of_its_own(qtbot, window: _Window) -> None:
    window.keys.enable(window.layer)
    window.dock.setFloating(True)
    assert window.panel.window() is not window
    window.activateWindow()

    _press_on_canvas(qtbot, window, Qt.Key.Key_2)

    assert window.numbers == [2]
    assert window.layer.mode == "pick"


def test_a_text_field_with_the_focus_keeps_its_digits(qtbot, window: _Window) -> None:
    window.keys.enable(window.layer)

    window.field.setFocus()
    qtbot.keyClick(window.field, Qt.Key.Key_2)

    assert window.field.text() == "2"
    assert window.numbers == []


def test_disabling_gives_napari_its_keys_back(qtbot, window: _Window) -> None:
    window.keys.enable(window.layer)
    window.keys.disable()

    _press_on_canvas(qtbot, window, Qt.Key.Key_2)

    assert window.numbers == []
    assert window.layer.mode == "paint"


def test_enabling_for_another_layer_releases_the_previous_one(window: _Window) -> None:
    other_layer = Labels(np.ones((4, 4), dtype=np.int32))
    window.keys.enable(window.layer)
    assert window.layer.keymap

    window.keys.enable(other_layer)

    assert not window.layer.keymap
    assert other_layer.keymap


def test_the_layer_gets_its_keys_back_when_the_panel_is_destroyed(window: _Window) -> None:
    window.keys.enable(window.layer)

    # Qt has deleted the shortcuts by then, so this may not use them.
    window.keys.shortcuts.clear()
    window.keys.release_layer(window.panel)

    assert not window.layer.keymap

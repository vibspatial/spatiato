"""The number keys 1 to 9, which make a class of the annotation column active."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import QWidget

_NUMBERS = range(1, 10)


class ClassNumberKeys:
    """Call `on_number` for the number keys 1 to 9, in place of napari's own use of them.

    On a labels layer, napari uses 1 to 7 for its tools: 1 erases and 2
    paints. A number key must not start painting over the labels while the user
    annotates, so while these keys are enabled, napari does not use them. That
    takes two bindings per key, because a key pressed on napari's canvas takes
    another route when the panel, the widget's dock, is a window of its own::

        panel docked in napari
            key -> Qt shortcut of the window -> on_number
                   (the canvas never sees the key)

        panel in a window of its own
            key -> canvas -> key binding on the layer -> on_number
                   (the Qt shortcut belongs to the panel's window)

    So `on_number` is called once either way. A text field with the focus keeps
    its digits.

    The keys start disabled, and napari then has its own keys. Its tools stay
    available as buttons at all times.
    """

    def __init__(self, parent: QWidget, on_number: Callable[[int], None]) -> None:
        self._on_number = on_number
        self._layer: Any | None = None
        self.shortcuts: list[QShortcut] = []
        for number in _NUMBERS:
            shortcut = QShortcut(QKeySequence(str(number)), parent)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.setEnabled(False)
            shortcut.activated.connect(partial(on_number, number))
            self.shortcuts.append(shortcut)

    def enable(self, layer: Any) -> None:
        """Take the number keys, also those pressed on `layer`, a napari layer."""
        if layer is self._layer:
            return
        self._release_layer()
        self._layer = layer
        for number in _NUMBERS:
            layer.bind_key(str(number), partial(self._on_layer_key, number), overwrite=True)
        for shortcut in self.shortcuts:
            shortcut.setEnabled(True)

    def disable(self) -> None:
        """Give the number keys back to napari."""
        self._release_layer()
        for shortcut in self.shortcuts:
            shortcut.setEnabled(False)

    def release_layer(self, *args: object) -> None:
        """Give the layer its keys back when the widget is destroyed; Qt has then deleted the shortcuts.

        Takes and ignores arguments, for `QObject.destroyed`.
        """
        del args
        self._release_layer()

    def _release_layer(self) -> None:
        if self._layer is None:
            return
        for number in _NUMBERS:
            self._layer.bind_key(str(number), None)
        self._layer = None

    def _on_layer_key(self, number: int, layer: Any) -> None:
        del layer
        self._on_number(number)

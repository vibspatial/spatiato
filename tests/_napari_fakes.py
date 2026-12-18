"""Fakes of napari's event emitter and layer selection, for the test fakes of napari's viewer."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace


class EventEmitter:
    """An event emitter that, as napari's, calls each callback with an event holding the emitted `value`.

    As napari's, `disconnect` ignores a callback that is not connected.
    """

    def __init__(self) -> None:
        self._callbacks: list[Callable[[object], None]] = []

    def connect(self, callback: Callable[[object], None]) -> None:
        self._callbacks.append(callback)

    def disconnect(self, callback: Callable[[object], None]) -> None:
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def emit(self, value: object | None = None) -> None:
        event = SimpleNamespace(value=value)
        for callback in tuple(self._callbacks):
            callback(event)


class ActiveLayerSelection:
    """A layer selection that, as napari's, reports a change of the active layer in `events.active`.

    napari reports only a change: making the active layer active again
    reports nothing.
    """

    def __init__(self) -> None:
        self.events = SimpleNamespace(active=EventEmitter())
        self._active: object | None = None

    @property
    def active(self) -> object | None:
        return self._active

    @active.setter
    def active(self, layer: object | None) -> None:
        if layer is self._active:
            return
        self._active = layer
        self.events.active.emit(layer)

    def select_only(self, layer: object) -> None:
        self.active = layer

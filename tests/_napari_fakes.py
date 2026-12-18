"""Fakes of napari's event emitter, layer selection, layer list and viewer, shared by the tests."""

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


class ProxyActiveDummySelection(ActiveLayerSelection):
    """A layer selection whose active layer reads back wrapped, as through napari's plugin proxy."""

    @ActiveLayerSelection.active.setter
    def active(self, layer: object | None) -> None:
        if layer is getattr(self._active, "__wrapped__", None):
            return
        self._active = None if layer is None else SimpleNamespace(__wrapped__=layer)
        self.events.active.emit(layer)


class SilentInsertDummyLayers(list):
    """A layer list that, as napari's, reports a removed layer in `events.removed`.

    Unlike napari's, `insert` and `append` report nothing: the viewer's
    `add_layer` reports an added layer.
    """

    def __init__(self, *, selection: ActiveLayerSelection | None = None) -> None:
        super().__init__()
        self.selection = ActiveLayerSelection() if selection is None else selection
        self.events = SimpleNamespace(
            inserted=EventEmitter(),
            removed=EventEmitter(),
            reordered=EventEmitter(),
        )

    def remove(self, layer: object) -> None:
        super().remove(layer)
        self.events.removed.emit(layer)


class NonActivatingDummyViewer:
    """A viewer whose `add_layer` reports the new layer in `layers.events.inserted`.

    Unlike napari's, it does not make the new layer active.
    """

    def __init__(self) -> None:
        self.layers = SilentInsertDummyLayers()

    def add_layer(self, layer: object) -> object:
        self.layers.append(layer)
        self.layers.events.inserted.emit(layer)
        return layer


class AutoActivatingDummyViewer(NonActivatingDummyViewer):
    """A viewer whose `add_layer` also makes the new layer active, as napari's does."""

    def add_layer(self, layer: object) -> object:
        self.layers.append(layer)
        self.layers.events.inserted.emit(layer)
        self.layers.selection.active = layer
        return layer


class ProxyActiveAutoActivatingDummyViewer(AutoActivatingDummyViewer):
    """An `AutoActivatingDummyViewer` whose active layer reads back wrapped, as through napari's plugin proxy."""

    def __init__(self) -> None:
        self.layers = SilentInsertDummyLayers(selection=ProxyActiveDummySelection())

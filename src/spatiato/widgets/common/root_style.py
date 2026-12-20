"""The style of a dock widget's root: its surface, and the type scale, which follows napari's font size."""

from __future__ import annotations

from napari.settings import get_settings
from napari.utils.theme import decrease, increase
from qtpy.QtCore import QObject, Qt
from qtpy.QtGui import QColor, QPalette
from qtpy.QtWidgets import QWidget

from spatiato.widgets.common.theme import WIDGET_SURFACE_COLOR

WIDGET_SURFACE_STYLESHEET = f"background-color: {WIDGET_SURFACE_COLOR};"
# The dynamic property that `set_small_text(...)` sets; the type scale selects on it.
TEXT_SIZE_PROPERTY = "spatiatoTextSize"


def build_type_scale_stylesheet(font_size: int) -> str:
    """Return the font sizes of our widgets for napari's font size setting `font_size`, in points.

    napari's style sheet sizes the text of most widgets, such as a label, a
    button, a combo box or a line edit, one step above its font size, but not
    the text of a `QToolButton`. The type scale gives a tool button that size
    too, and a widget marked with `set_small_text(...)` one step below napari's
    font size, about the size of a status card's title. A style sheet of our
    own sets no font size.
    """
    napari_size = f"{font_size}pt"
    # napari's step: one point at 96 dpi, and as much at macOS's 72 dpi.
    body_size = increase(napari_size, "1")
    small_size = decrease(napari_size, "1")
    return f"QToolButton {{ font-size: {body_size}; }}*[{TEXT_SIZE_PROPERTY}='small'] {{ font-size: {small_size}; }}"


def set_small_text(widget: QWidget) -> None:
    """Give the text of `widget` the small size of the type scale."""
    widget.setProperty(TEXT_SIZE_PROPERTY, "small")
    # Qt matches a property selector when it styles a widget, so a widget it has
    # styled already is styled again; any other gets the size when it shows.
    if widget.testAttribute(Qt.WidgetAttribute.WA_WState_Polished):
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)


def _build_widget_root_stylesheet(font_size: int) -> str:
    # The surface color applies to every descendant, as it does in a style sheet without a selector.
    return f"* {{ {WIDGET_SURFACE_STYLESHEET} }}{build_type_scale_stylesheet(font_size)}"


class _NapariFontSizeFollower(QObject):
    """Rebuild the style sheet of a widget root whenever napari's font size setting changes.

    The follower is a child of the root, so it lives as long as the root does.
    napari's event holds it weakly and drops it once the root is deleted.
    """

    def __init__(self, root: QWidget) -> None:
        super().__init__(root)
        self._root = root
        appearance = get_settings().appearance
        self._apply(appearance.font_size)
        appearance.events.font_size.connect(self._on_font_size_changed)

    def _on_font_size_changed(self, event: object) -> None:
        self._apply(event.value)

    def _apply(self, font_size: int) -> None:
        self._root.setStyleSheet(_build_widget_root_stylesheet(font_size))


def apply_widget_root_style(widget: QWidget) -> None:
    """Give the root of a dock widget its surface color and the type scale, which follows napari's font size.

    The root's style sheet holds the font sizes of all the widgets in it: a
    widget's own style sheet sets none, so that they change with napari's
    setting, also while the widget shows.
    """
    widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    widget.setAutoFillBackground(True)
    palette = widget.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(WIDGET_SURFACE_COLOR))
    widget.setPalette(palette)
    _NapariFontSizeFollower(widget)


def apply_scroll_content_surface(widget: QWidget) -> None:
    widget.setAutoFillBackground(True)
    palette = widget.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(WIDGET_SURFACE_COLOR))
    widget.setPalette(palette)
    widget.setStyleSheet(WIDGET_SURFACE_STYLESHEET)

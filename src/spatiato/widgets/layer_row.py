"""A row that presents one loaded napari layer in a widget card."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from qtpy.QtCore import QSignalBlocker, QSize, Qt, Signal
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton, QToolButton, QWidget

from spatiato.viewer.adapter import BaseLayerBinding
from spatiato.widgets.shared_styles import (
    WARNING_ICON_SIZE,
    WIDGET_BORDER_COLOR,
    WIDGET_PANEL_MUTED_COLOR,
    WIDGET_SELECTION_COLOR,
    WIDGET_TEXT_COLOR,
    _ElidedLabel,
    create_visibility_eye_icon,
    create_warning_icon,
    format_tooltip,
)

# The eye and remove buttons are flat until hovered. The style also replaces
# napari's padding of a push button, which would make the row taller.
_ROW_BUTTON_STYLESHEET = (
    "QToolButton, QPushButton {"
    "background: transparent; "
    "border: 1px solid transparent; "
    "border-radius: 5px; "
    "padding: 2px;}"
    f"QToolButton:hover, QPushButton:hover {{ background-color: {WIDGET_PANEL_MUTED_COLOR}; "
    f"border-color: {WIDGET_BORDER_COLOR}; }}"
    f"QToolButton:focus, QPushButton:focus {{ border-color: {WIDGET_TEXT_COLOR}; }}"
)

# The dynamic property that marks the row of napari's active layer.
_ACTIVE_PROPERTY = "spatiatoActiveLayer"
# Only the row has the property, so the rules color the row and none of its
# widgets. The rule for an inactive row also keeps out the background of an
# outer style sheet.
_ROW_STYLESHEET = (
    f"QWidget[{_ACTIVE_PROPERTY}='false'] {{ background: transparent; }}"
    f"QWidget[{_ACTIVE_PROPERTY}='true'] {{ background-color: {WIDGET_SELECTION_COLOR}; border-radius: 6px; }}"
)


class _LayerRow(QWidget):
    """Present one loaded layer and bridge user intent with live napari state.

    A row shows an eye toggle, the layer's label and a remove button. Between
    the label and the remove button it can hold extra controls, added with
    `add_control(...)`, and a warning, set with `set_warning(...)`. It accepts
    the binding of any layer type: labels, shapes, points or images.

    A row keeps its construction-time binding for its entire lifetime. Its owner
    must dispose this row and construct another one when the binding changes.
    Its label can change, with `set_display_label(...)`.

    The row only asks; its owner changes napari. Each user action emits an
    intent signal without identity: the owner binds its own identity when it
    connects the signal, checks the live binding, and only then acts. How the
    row learns the result differs per action:

    Eye (``visibility_change_requested``)
        The owner assigns ``layer.visible``. napari then emits
        ``layer.events.visible``, and every row bound to that layer reads the
        accepted value and refreshes itself. Owners do not emit napari events,
        or show a requested value as though napari had already accepted it.

    Remove (``remove_requested``)
        The owner removes the layer through ``ViewerAdapter``. The row shows
        nothing for it: its owner disposes it once the layer is gone.

    Click on the row (``activation_requested``)
        A left click outside the buttons and controls. The owner makes the
        layer napari's active layer through ``ViewerAdapter``. Which layer is
        active is not stored on any layer: napari keeps it in the viewer's
        layer list, as ``viewer.layers.selection.active``, and the row has no
        reference to the viewer. So the row is told: its owner calls
        `set_active(...)` whenever napari's active layer changes.

    Added controls
        A control emits intent, and the owner, which connects its signals,
        changes the layer.

    When an assignment changes nothing or is rejected, napari may emit no
    event, so the owner calls `refresh_presentation()`. Presentation updates
    use ``QSignalBlocker`` where needed, so that showing napari's state never
    emits another request.
    """

    remove_requested = Signal()
    visibility_change_requested = Signal(bool)
    activation_requested = Signal()

    # Prefix of the object names of the row and its widgets. A subclass sets its
    # own, so its rows keep object names of their own.
    _object_name_prefix: ClassVar[str] = "layer"

    def __init__(
        self,
        binding: BaseLayerBinding,
        *,
        display_label: str,
        accessibility_label: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.binding = binding
        self.display_label = display_label
        self.accessibility_label = accessibility_label
        self._warning_message: str | None = None
        self._controls: list[QWidget] = []
        self._disposed = False
        self._active = False
        prefix = self._object_name_prefix
        self.setObjectName(f"{prefix}_row")
        # A plain `QWidget` paints a style sheet background only with this attribute.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty(_ACTIVE_PROPERTY, False)
        self.setStyleSheet(_ROW_STYLESHEET)

        self._row_layout = QHBoxLayout(self)
        # Inset the widgets from the row's edges. The highlight of the active row is
        # the row's background, and without the inset the eye and remove buttons would
        # cover it at both ends of the row.
        self._row_layout.setContentsMargins(4, 2, 4, 2)
        self._row_layout.setSpacing(8)

        self.visibility_button = QToolButton(self)
        self.visibility_button.setObjectName(f"{prefix}_visibility_button")
        self.visibility_button.setCheckable(True)
        self.visibility_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.visibility_button.setFixedSize(28, 22)
        self.visibility_button.setIconSize(QSize(16, 16))
        self.visibility_button.setStyleSheet(_ROW_BUTTON_STYLESHEET)

        self.layer_label = _ElidedLabel(display_label, self)
        self.layer_label.setObjectName(f"{prefix}_label")

        self.warning_label = QLabel(self)
        self.warning_label.setObjectName(f"{prefix}_warning_label")
        self.warning_label.setPixmap(create_warning_icon().pixmap(QSize(WARNING_ICON_SIZE, WARNING_ICON_SIZE)))
        self.warning_label.hide()

        self.remove_button = QPushButton("×")
        self.remove_button.setObjectName(f"{prefix}_remove_button")
        self.remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_button.setFixedSize(28, 22)
        self.remove_button.setStyleSheet(_ROW_BUTTON_STYLESHEET)
        self.remove_button.clicked.connect(lambda _checked=False: self.remove_requested.emit())
        self._apply_accessibility_label()

        self.visibility_button.toggled.connect(self._on_visibility_toggled)

        self._row_layout.addWidget(self.visibility_button)
        self._row_layout.addWidget(self.layer_label, 1)
        self._row_layout.addWidget(self.warning_label)
        self._row_layout.addWidget(self.remove_button)

        self.binding.layer.events.visible.connect(self._on_layer_visible_changed)
        self._apply_visibility(self.binding.layer.visible)

    @property
    def warning_message(self) -> str | None:
        """Return the warning shown on the row, or `None` when there is none."""
        return self._warning_message

    @property
    def is_active(self) -> bool:
        """Return whether the row is highlighted as the row of napari's active layer."""
        return self._active

    def set_active(self, active: bool) -> None:
        """Highlight the row as the row of napari's active layer, or stop highlighting it."""
        if active == self._active:
            return
        self._active = active
        self.setProperty(_ACTIVE_PROPERTY, active)
        # A style sheet applies a changed property only when the widget is polished again.
        self.style().unpolish(self)
        self.style().polish(self)
        self.layer_label.setAccessibleDescription("Active layer" if active else "")
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        # The buttons and controls take their own presses, so a press here is on
        # the label, the warning icon or the space between them. Accepting a
        # left press makes the row receive its release.
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        # As for a button, a press counts as a click only when it is released over the row.
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            event.accept()
            self.activation_requested.emit()
            return
        super().mouseReleaseEvent(event)

    def add_control(self, control: QWidget) -> None:
        """Add `control` to the row, between the label and the warning.

        Controls are laid out, and reached with the Tab key, in the order they
        are added. The row only lays the control out: the owner or subclass
        that adds it connects its signals.
        """
        previous = self._controls[-1] if self._controls else self.visibility_button
        self._row_layout.insertWidget(self._row_layout.indexOf(self.warning_label), control)
        # Qt orders Tab focus by when a widget became a child of the row, so a
        # control added now would come after the remove button. Put it after the
        # previous control, or the eye button, and before the remove button.
        QWidget.setTabOrder(previous, control)
        QWidget.setTabOrder(control, self.remove_button)
        self._controls.append(control)

    def set_warning(self, message: str | None) -> None:
        """Show `message` as a warning icon with a tooltip, or remove the warning for `None`."""
        self._warning_message = message
        if message is None:
            self.warning_label.setToolTip("")
            self.warning_label.setAccessibleName("")
            self.warning_label.hide()
            return
        self.warning_label.setToolTip(format_tooltip(message))
        self.warning_label.setAccessibleName(f"Warning: {message}")
        self.warning_label.show()

    def set_display_label(self, display_label: str, *, accessibility_label: str) -> None:
        """Show `display_label`, and name the row's widgets for assistive technology with `accessibility_label`.

        The owner calls this when the label of a row it keeps changes. The row
        updates the label text, the label's accessible name, and the accessible
        names and tooltips of the eye and remove buttons.
        """
        self.display_label = display_label
        self.accessibility_label = accessibility_label
        self.layer_label.set_full_text(display_label)
        self._apply_accessibility_label()
        self._apply_visibility(self.binding.layer.visible)

    def refresh_presentation(self) -> None:
        """Render the row from the authoritative live layer."""
        self._apply_visibility(self.binding.layer.visible)

    def dispose(self) -> None:
        """Idempotently disconnect this row from its napari layer."""
        if self._disposed:
            return
        self._disposed = True
        self._disconnect_layer_events()

    def _apply_accessibility_label(self) -> None:
        # The eye button's texts also name the row; `_apply_visibility(...)` sets them.
        self.layer_label.setAccessibleName(self.accessibility_label)
        remove_message = f"Remove {self.accessibility_label} from viewer"
        self.remove_button.setAccessibleName(remove_message)
        self.remove_button.setToolTip(format_tooltip(remove_message))

    def _disconnect_layer_events(self) -> None:
        """Disconnect the napari layer events the row listens to; a subclass extends it."""
        self._disconnect_layer_event(self.binding.layer.events.visible, self._on_layer_visible_changed)

    @staticmethod
    def _disconnect_layer_event(event: Any, callback: Callable[[object], None]) -> None:
        try:
            event.disconnect(callback)
        except (TypeError, RuntimeError, ValueError):
            pass

    def _on_layer_visible_changed(self, _event: object) -> None:
        self._apply_visibility(self.binding.layer.visible)

    def _on_visibility_toggled(self, visible: bool) -> None:
        self.visibility_change_requested.emit(visible)

    def _apply_visibility(self, visible: bool) -> None:
        # Reflect napari state without turning this programmatic eye update into
        # another owner visibility-change request.
        with QSignalBlocker(self.visibility_button):
            self.visibility_button.setChecked(visible)
        self.visibility_button.setIcon(create_visibility_eye_icon(visible=visible))
        action = "Hide" if visible else "Show"
        message = f"{action} {self.accessibility_label}"
        self.visibility_button.setAccessibleName(message)
        self.visibility_button.setToolTip(format_tooltip(message))

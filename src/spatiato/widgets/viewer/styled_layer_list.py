"""The list of loaded styled layers of one labels or shapes element, shared by their cards."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING

from qtpy.QtCore import QSignalBlocker, Qt, Signal
from qtpy.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from spatiato.core._color_source import ShapeColumnColorSourceSpec, TableColorSourceSpec, format_var_matrix_label
from spatiato.viewer.adapter import LabelsLayerBinding, ShapesLayerBinding
from spatiato.widgets.common.layer_row import _LayerRow
from spatiato.widgets.common.root_style import set_small_text
from spatiato.widgets.common.stylesheets import CHECKBOX_STYLESHEET
from spatiato.widgets.common.text import format_tooltip
from spatiato.widgets.viewer.styles import (
    EMPTY_STATE_STYLESHEET,
    SUBSECTION_BUTTON_STYLESHEET,
    SUBSECTION_LABEL_STYLESHEET,
    TRANSPARENT_PANEL_STYLESHEET,
)

if TYPE_CHECKING:
    from napari.layers import Layer

type StyleSpec = TableColorSourceSpec | ShapeColumnColorSourceSpec
type StyledLayerBinding = LabelsLayerBinding | ShapesLayerBinding

_MAX_VISIBLE_STYLED_LAYER_ROWS = 10


def _row_accessibility_label(display_label: str) -> str:
    return f"colored layer {display_label}"


def _fill_checkbox_name(display_label: str) -> str:
    """Return the accessible name and tooltip of the Fill checkbox of the row labelled `display_label`."""
    return f"Fill shapes of {_row_accessibility_label(display_label)}"


def _has_fill_checkbox(binding: StyledLayerBinding) -> bool:
    """Return whether the row of `binding` gets a Fill checkbox: only a layer rendered as `Shapes` can fill."""
    return isinstance(binding, ShapesLayerBinding) and binding.shapes_rendering_mode == "shapes"


def _source_kind_label(style_spec: StyleSpec) -> str:
    """Return where the values of `style_spec` come from: `obs`, `vars (<matrix>)` or `column`."""
    if isinstance(style_spec, ShapeColumnColorSourceSpec):
        return "column"
    if style_spec.source_kind == "obs_column":
        return "obs"
    return f"vars ({format_var_matrix_label(style_spec.var_layer)})"


class _StyledLayerList(QWidget):
    """List the styled layers of one element that are loaded in the viewer.

    The list shows a count, a "Remove all" button, and one `_LayerRow` per
    styled layer, in napari layer order. A row's label starts with the picked
    value and then says where it comes from, such as `leiden · obs` or
    `CD3 · vars (counts)`, so the value stays visible when the label is elided.
    When the element has more than one linked table, the labels of table
    sources end with the table name, as in `leiden · obs · table_multi`; the
    owning card sets this with `set_show_table_names(...)`. Like every row
    label, a label that is elided shows its full text on hover.

    The list never loads, removes or changes napari layers. The owning card
    tells it what to show:

    `set_styled_bindings(...)`
        The complete set of live styled bindings, after every membership
        change. A row is kept while its binding object is unchanged; a row
        whose binding changed is disposed and built again.
    `set_show_table_names(...)`
        Whether the labels of table sources end with the table name. A kept
        row gets a new label.
    `set_active_layer(...)`
        napari's active layer, whenever it changes. The list highlights the
        row of that layer, also a row built later, and no other.
    `set_styled_source_warning(...)`
        A "source no longer available" warning for one loaded source, or
        `None` to clear it. The list keeps the warnings by spec and applies
        them again on every reconcile, because a row is rebuilt whenever its
        binding object changes. A warning is dropped when its source is no
        longer loaded.

    The list forwards the user's intent to the card. It forwards a row's
    intent only once it has checked that the row still holds the binding it
    was built for:

    `visibility_requested(style_spec, visible)`
        The row's eye.
    `remove_requested(style_spec)`
        The row's ×.
    `fill_requested(style_spec, fill)`
        The row's Fill checkbox.
    `activation_requested(binding)`
        A click on the row. It carries the binding, not the `style_spec`:
        every card sends a click the same way, so the Viewer widget makes the
        binding's layer active without knowing which card or row it came
        from.
    `remove_all_requested()`
        The list's "Remove all" button, while the list has rows.

    The row of a shapes layer rendered as `Shapes` also has a Fill checkbox.
    It shows the binding's `fill`: whenever the list keeps a row, it sets the
    checkbox from the binding again, so a click that changed no binding, for
    example a failed restyle, does not leave the checkbox flipped. A Fill
    change that succeeds replaces the binding and so rebuilds the row; when
    the old checkbox had keyboard focus, the new one gets it.
    """

    remove_requested = Signal(object)
    remove_all_requested = Signal()
    visibility_requested = Signal(object, bool)
    fill_requested = Signal(object, bool)
    activation_requested = Signal(object)

    def __init__(self, *, element_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.element_name = element_name
        self._rows_by_spec: dict[StyleSpec, _LayerRow] = {}
        self._fill_checkboxes_by_spec: dict[StyleSpec, QCheckBox] = {}
        self._spec_order: list[StyleSpec] = []
        self._bindings: tuple[StyledLayerBinding, ...] = ()
        self._show_table_names = False
        self._warnings_by_spec: dict[StyleSpec, str] = {}
        self._active_layer: Layer | None = None
        self.setObjectName(f"viewer_widget_styled_layers_{element_name}")
        self.setStyleSheet(TRANSPARENT_PANEL_STYLESHEET)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        summary_layout = QHBoxLayout()
        summary_layout.setContentsMargins(0, 0, 0, 0)
        summary_layout.setSpacing(8)

        self.count_label = QLabel()
        self.count_label.setObjectName(f"viewer_widget_styled_layer_count_{element_name}")
        self.count_label.setStyleSheet(SUBSECTION_LABEL_STYLESHEET)
        set_small_text(self.count_label)

        self.remove_all_button = QPushButton("Remove all")
        self.remove_all_button.setObjectName(f"viewer_widget_remove_all_styled_layers_button_{element_name}")
        self.remove_all_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_all_button.setStyleSheet(SUBSECTION_BUTTON_STYLESHEET)
        set_small_text(self.remove_all_button)
        self.remove_all_button.setToolTip(format_tooltip("Remove all colored layers of this element"))
        self.remove_all_button.clicked.connect(self._emit_remove_all_requested)

        summary_layout.addWidget(self.count_label)
        summary_layout.addStretch(1)
        summary_layout.addWidget(self.remove_all_button)

        self.empty_label = QLabel("No colored layers in viewer")
        self.empty_label.setObjectName(f"viewer_widget_no_styled_layers_label_{element_name}")
        self.empty_label.setStyleSheet(EMPTY_STATE_STYLESHEET)

        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName(f"viewer_widget_styled_layer_scroll_area_{element_name}")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setStyleSheet("QScrollArea { border: 0px; background: transparent; }")

        self.list_widget = QWidget()
        self.list_widget.setObjectName(f"viewer_widget_styled_layer_list_{element_name}")
        self.list_widget.setStyleSheet(TRANSPARENT_PANEL_STYLESHEET)
        self.list_layout = QVBoxLayout(self.list_widget)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(6)
        self.scroll_area.setWidget(self.list_widget)

        layout.addLayout(summary_layout)
        layout.addWidget(self.empty_label)
        layout.addWidget(self.scroll_area)

        self._refresh_presentation()

    @property
    def rows(self) -> list[_LayerRow]:
        """Return the rows in napari layer order."""
        return [self._rows_by_spec[spec] for spec in self._spec_order]

    @property
    def loaded_specs(self) -> tuple[StyleSpec, ...]:
        """Return the specs of the loaded styled layers, in napari layer order."""
        return tuple(self._spec_order)

    def row_for(self, style_spec: StyleSpec) -> _LayerRow | None:
        """Return the row of `style_spec`, or `None` when its layer is not loaded."""
        return self._rows_by_spec.get(style_spec)

    def fill_checkbox_for(self, style_spec: StyleSpec) -> QCheckBox | None:
        """Return the Fill checkbox of the row of `style_spec`, or `None` for a row without one."""
        return self._fill_checkboxes_by_spec.get(style_spec)

    def warning_for(self, style_spec: StyleSpec) -> str | None:
        """Return the warning of `style_spec`, or `None` when it has none."""
        return self._warnings_by_spec.get(style_spec)

    @property
    def warnings(self) -> dict[StyleSpec, str]:
        """Return the warnings of the loaded sources, by spec; a copy."""
        return dict(self._warnings_by_spec)

    def validate_styled_bindings(self, bindings: Sequence[StyledLayerBinding]) -> None:
        """Raise `ValueError` unless every binding has a spec and no two have the same one."""
        seen_specs: set[StyleSpec] = set()
        for binding in bindings:
            style_spec = binding.style_spec
            if style_spec is None:
                raise ValueError(f"A styled layer of `{self.element_name}` has no color source.")
            if style_spec in seen_specs:
                raise ValueError(
                    f"Found multiple live styled layers for `{self.element_name}` "
                    f"and source `{style_spec.source_label}`."
                )
            seen_specs.add(style_spec)

    def set_styled_bindings(self, bindings: Sequence[StyledLayerBinding]) -> None:
        """Render one complete snapshot of the live styled bindings, in napari layer order.

        The snapshot is validated with `validate_styled_bindings(...)` before
        any row changes.
        """
        ordered_bindings = tuple(bindings)
        self.validate_styled_bindings(ordered_bindings)
        self._bindings = ordered_bindings
        self._reconcile_rows()

    def set_show_table_names(self, show: bool) -> None:
        """End the labels of table-source rows with their table name, or stop doing so."""
        if show == self._show_table_names:
            return
        self._show_table_names = show
        self._reconcile_rows()

    def set_styled_source_warning(self, style_spec: StyleSpec, message: str | None) -> None:
        """Show `message` on the row of `style_spec`, or clear its warning for `None`.

        A warning for a source that is not loaded is ignored.
        """
        row = self._rows_by_spec.get(style_spec)
        if row is None:
            return
        if message is None:
            self._warnings_by_spec.pop(style_spec, None)
        else:
            self._warnings_by_spec[style_spec] = message
        row.set_warning(message)

    def set_active_layer(self, layer: Layer | None) -> None:
        """Highlight the row of `layer`, napari's active layer, and no other; `None` highlights none."""
        self._active_layer = layer
        self._apply_active_layer()

    def refresh_row_presentation(self, style_spec: StyleSpec, binding: StyledLayerBinding) -> None:
        """Refresh the row of `style_spec` only when it holds `binding`."""
        row = self._rows_by_spec.get(style_spec)
        if row is not None and row.binding is binding:
            row.refresh_presentation()
            self._sync_fill_checkbox(style_spec, binding)

    def dispose(self) -> None:
        """Disconnect every row from its napari layer."""
        for row in self._rows_by_spec.values():
            row.dispose()

    def _display_label(self, style_spec: StyleSpec) -> str:
        # The picked value comes first, because a label is elided from the right.
        parts = [style_spec.value_key, _source_kind_label(style_spec)]
        if self._show_table_names and isinstance(style_spec, TableColorSourceSpec):
            parts.append(style_spec.table_name)
        return " · ".join(parts)

    def _reconcile_rows(self) -> None:
        bindings_by_spec: dict[StyleSpec, StyledLayerBinding] = {}
        next_specs: list[StyleSpec] = []
        for binding in self._bindings:
            style_spec = binding.style_spec
            assert style_spec is not None
            bindings_by_spec[style_spec] = binding
            next_specs.append(style_spec)

        # The specs of replaced rows whose Fill checkbox had keyboard focus.
        refocus_specs: set[StyleSpec] = set()
        for style_spec in tuple(self._rows_by_spec):
            row = self._rows_by_spec[style_spec]
            if bindings_by_spec.get(style_spec) is row.binding:
                continue
            fill_checkbox = self._fill_checkboxes_by_spec.pop(style_spec, None)
            # `focusWidget()` names the window's focused widget also while the
            # window is inactive.
            if fill_checkbox is not None and fill_checkbox.window().focusWidget() is fill_checkbox:
                refocus_specs.add(style_spec)
            self._rows_by_spec.pop(style_spec)
            row.dispose()
            self.list_layout.removeWidget(row)
            row.deleteLater()

        for style_spec in next_specs:
            binding = bindings_by_spec[style_spec]
            display_label = self._display_label(style_spec)
            row = self._rows_by_spec.get(style_spec)
            if row is None:
                row = _LayerRow(
                    binding,
                    display_label=display_label,
                    accessibility_label=_row_accessibility_label(display_label),
                    parent=self.list_widget,
                )
                row.remove_requested.connect(partial(self._emit_remove_requested, binding))
                row.visibility_change_requested.connect(partial(self._emit_visibility_requested, binding))
                row.activation_requested.connect(partial(self._emit_activation_requested, binding))
                if _has_fill_checkbox(binding):
                    self._add_fill_checkbox(row, style_spec, binding, display_label)
                self._rows_by_spec[style_spec] = row
            else:
                if row.display_label != display_label:
                    row.set_display_label(display_label, accessibility_label=_row_accessibility_label(display_label))
                    self._name_fill_checkbox(style_spec, display_label)
                row.refresh_presentation()
                self._sync_fill_checkbox(style_spec, binding)

        for style_spec in tuple(self._warnings_by_spec):
            if style_spec not in bindings_by_spec:
                del self._warnings_by_spec[style_spec]
        for style_spec, row in self._rows_by_spec.items():
            row.set_warning(self._warnings_by_spec.get(style_spec))

        for row in self._rows_by_spec.values():
            self.list_layout.removeWidget(row)
        for style_spec in next_specs:
            self.list_layout.addWidget(self._rows_by_spec[style_spec])

        self._spec_order = next_specs
        self._apply_active_layer()
        self._refresh_presentation()

        for style_spec in refocus_specs:
            fill_checkbox = self._fill_checkboxes_by_spec.get(style_spec)
            if fill_checkbox is None:
                # The rebuilt row has no checkbox, for example a layer now
                # rendered as `Points`: Qt moves the focus.
                continue
            # The layout shows a newly added row only later; a hidden widget
            # cannot take focus.
            self._rows_by_spec[style_spec].show()
            fill_checkbox.setFocus(Qt.FocusReason.OtherFocusReason)

    def _add_fill_checkbox(
        self,
        row: _LayerRow,
        style_spec: StyleSpec,
        binding: StyledLayerBinding,
        display_label: str,
    ) -> None:
        """Add a Fill checkbox to `row`, checked from `binding.fill`, that sends `fill_requested` for `binding`."""
        fill_checkbox = QCheckBox("Fill")
        fill_checkbox.setObjectName("styled_layer_fill_checkbox")
        fill_checkbox.setStyleSheet(CHECKBOX_STYLESHEET)
        row.add_control(fill_checkbox)
        self._fill_checkboxes_by_spec[style_spec] = fill_checkbox
        self._name_fill_checkbox(style_spec, display_label)
        self._sync_fill_checkbox(style_spec, binding)
        fill_checkbox.toggled.connect(partial(self._emit_fill_requested, binding))

    def _name_fill_checkbox(self, style_spec: StyleSpec, display_label: str) -> None:
        """Name the Fill checkbox of `style_spec` after its row, which is labelled `display_label`."""
        fill_checkbox = self._fill_checkboxes_by_spec.get(style_spec)
        if fill_checkbox is None:
            return
        name = _fill_checkbox_name(display_label)
        fill_checkbox.setAccessibleName(name)
        fill_checkbox.setToolTip(format_tooltip(name))

    def _sync_fill_checkbox(self, style_spec: StyleSpec, binding: StyledLayerBinding) -> None:
        """Set the Fill checkbox of `style_spec` from `binding.fill`, without sending an intent."""
        fill_checkbox = self._fill_checkboxes_by_spec.get(style_spec)
        if fill_checkbox is None or not isinstance(binding, ShapesLayerBinding):
            return
        with QSignalBlocker(fill_checkbox):
            fill_checkbox.setChecked(binding.fill)

    def _emit_remove_requested(self, expected_binding: StyledLayerBinding) -> None:
        style_spec = expected_binding.style_spec
        row = self._rows_by_spec.get(style_spec) if style_spec is not None else None
        if row is None or row.binding is not expected_binding:
            return
        self.remove_requested.emit(style_spec)

    def _emit_visibility_requested(self, expected_binding: StyledLayerBinding, visible: bool) -> None:
        style_spec = expected_binding.style_spec
        row = self._rows_by_spec.get(style_spec) if style_spec is not None else None
        if row is None or row.binding is not expected_binding:
            return
        self.visibility_requested.emit(style_spec, visible)

    def _emit_fill_requested(self, expected_binding: StyledLayerBinding, fill: bool) -> None:
        style_spec = expected_binding.style_spec
        row = self._rows_by_spec.get(style_spec) if style_spec is not None else None
        if row is None or row.binding is not expected_binding:
            return
        assert style_spec is not None
        self.fill_requested.emit(style_spec, fill)
        # A Fill change that succeeds replaces the binding, and so the row,
        # before `emit()` returns. Any other outcome keeps this row and its
        # binding, so the checkbox shows the binding's state again.
        if self._rows_by_spec.get(style_spec) is row:
            self._sync_fill_checkbox(style_spec, expected_binding)

    def _emit_activation_requested(self, expected_binding: StyledLayerBinding) -> None:
        style_spec = expected_binding.style_spec
        row = self._rows_by_spec.get(style_spec) if style_spec is not None else None
        if row is None or row.binding is not expected_binding:
            return
        self.activation_requested.emit(expected_binding)

    def _emit_remove_all_requested(self, _checked: bool = False) -> None:
        if not self._spec_order:
            return
        self.remove_all_requested.emit()

    def _apply_active_layer(self) -> None:
        for row in self._rows_by_spec.values():
            row.set_active(self._active_layer is not None and row.binding.layer is self._active_layer)

    def _refresh_presentation(self) -> None:
        count = len(self._spec_order)
        self.count_label.setText(f"{count} colored layer" if count == 1 else f"{count} colored layers")
        self.empty_label.setVisible(count == 0)
        self.scroll_area.setVisible(count > 0)
        self.remove_all_button.setVisible(count > 0)
        self._set_scroll_height(self.rows)

    def _set_scroll_height(self, rows: list[_LayerRow]) -> None:
        visible_rows = rows[:_MAX_VISIBLE_STYLED_LAYER_ROWS]
        if not visible_rows:
            self.list_widget.setMinimumHeight(0)
            self.scroll_area.setFixedHeight(0)
            return

        spacing = self.list_layout.spacing()
        margins = self.list_layout.contentsMargins()
        vertical_margins = margins.top() + margins.bottom()
        content_height = sum(row.sizeHint().height() for row in rows)
        content_height += spacing * max(0, len(rows) - 1)
        content_height += vertical_margins
        self.list_widget.setMinimumHeight(content_height)

        visible_height = sum(row.sizeHint().height() for row in visible_rows)
        visible_height += spacing * max(0, len(visible_rows) - 1)
        visible_height += vertical_margins
        visible_height += self.scroll_area.frameWidth() * 2
        # A maximum alone allows the parent layout to compress the viewport and
        # introduce a scrollbar before the configured row cap is reached.
        self.scroll_area.setFixedHeight(visible_height)

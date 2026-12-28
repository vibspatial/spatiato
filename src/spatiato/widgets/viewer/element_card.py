"""The part of the labels and shapes cards of the Viewer widget that the two share."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar

from qtpy.QtCore import QSignalBlocker, QStringListModel, Qt, Signal
from qtpy.QtWidgets import (
    QCompleter,
    QFormLayout,
    QFrame,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from spatiato.core._color_source import ShapeColorSourceKind, TableColorSourceKind
from spatiato.viewer.adapter import LabelsLayerBinding, ShapesLayerBinding
from spatiato.widgets.common.inputs import CompactComboBox, CompleterPopupLineEdit
from spatiato.widgets.common.labels import create_form_label
from spatiato.widgets.common.layer_row import _LayerRow, _LoadLayerRow
from spatiato.widgets.common.stylesheets import COMPLETER_POPUP_STYLESHEET, build_input_control_stylesheet
from spatiato.widgets.common.text import format_tooltip
from spatiato.widgets.common.theme import WIDGET_WARNING_TEXT_COLOR
from spatiato.widgets.viewer._table_color_sources import ColorSourceKindEntry, LinkedTableColorSources
from spatiato.widgets.viewer.styled_layer_list import StyledLayerBinding, StyleSpec, _StyledLayerList
from spatiato.widgets.viewer.styles import (
    ELEMENT_CARD_STYLESHEET,
    INPUT_CONTROL_STYLESHEET,
    TRANSPARENT_PANEL_STYLESHEET,
)

if TYPE_CHECKING:
    from napari.layers import Layer

type ColorSourceKind = ShapeColorSourceKind | TableColorSourceKind

_OBS_SOURCE_PLACEHOLDER = "Search and add obs columns"
_VAR_SOURCE_PLACEHOLDER = "Search and add vars"
_NO_COLOR_SOURCES_LABEL = "No color sources"
_NO_LINKED_TABLES_LABEL = "No linked tables"
_MEMBERSHIP_WARNING_STYLESHEET = f"color: {WIDGET_WARNING_TEXT_COLOR}; font-weight: 600;"


@dataclass(frozen=True)
class _ElementCardObjectNames:
    """The object-name prefixes of a card's widgets; the element name is appended to each."""

    card: str
    membership_warning: str
    primary_container: str
    primary_load_button: str
    linked_table_combo: str
    color_source_kind_combo: str
    color_source_value_input: str


class _ElementCardWidget(QFrame):
    """Render the card of one labels or shapes element and emit its user intent.

    The card shows the primary layer of the element, the controls to pick a
    color source, and the list of styled layers of the element that are loaded
    in the viewer. It does not call ``ViewerAdapter`` or mutate napari layers.
    Its signals carry intent to ``ViewerWidget``:

    - ``primary_load_requested`` carries the element name when the user clicks
      "Load" while no primary layer is loaded;
    - ``primary_remove_requested`` and ``primary_visibility_requested`` carry
      intent for the primary row;
    - ``styled_source_add_requested`` carries the element name and the spec of
      a source as soon as the user accepts a value in the search field. There
      is no apply button;
    - ``styled_source_remove_requested``, ``styled_sources_remove_all_requested``
      and ``styled_source_visibility_requested`` carry intent for the rows of
      the loaded list;
    - ``layer_activation_requested`` carries the binding of the primary or
      styled row the user clicked, to make its layer napari's active layer.

    The Viewer passes napari's active layer to `set_active_layer(...)`
    whenever it changes, and the card highlights the row of that layer, also a
    row built later.

    The "Linked table" and "Color source" combos only choose which sources the
    search field offers. Sources that are already loaded are left out.

    The card holds its rows in two places, and whoever builds a row also
    connects its signals::

        _ElementCardWidget
        ├── primary_container: the primary row, built by the card,
        │   or the "Not in viewer" row with its "Load" button
        └── styled_layer_list (_StyledLayerList): one row per loaded
            styled layer, built by the list

    A row is built for one binding: when the binding changes, the row is
    disposed and a new one is built. So a row's signals are connected once,
    when it is built, and ``partial`` adds the binding it was built for. The
    card, or its loaded list, forwards a row's intent only while that row
    still holds that binding. This rejects delayed signals from a disposed or
    replaced row.

    A click on a row reaches ``layer_activation_requested`` in one of two
    ways::

        primary row: activation_requested()
            → card: _emit_primary_activation_requested(binding) checks the row
            → card: layer_activation_requested(binding)

        loaded row: activation_requested()
            → list: _emit_activation_requested(binding) checks the row
            → list: activation_requested(binding)
            → card: layer_activation_requested(binding), forwarded unchanged

    The card cannot connect the primary row to the list's
    ``activation_requested``: the primary row is not in the list, so the list
    never sees its clicks. The row's own ``activation_requested`` carries no
    binding, so the card checks the click and adds the binding itself. The
    eye and × buttons are connected the same way; for those, the card also
    adds the element name when it forwards the list's signals.

    ``ViewerWidget`` validates the active context and performs each mutation.
    Visibility changes return through the layer's native ``visible`` event to
    the row. Membership changes return through the adapter's membership signal
    for the element type: the Viewer re-queries the live layers of the element
    and calls `set_loaded_bindings(...)`.

    A subclass sets the class attributes ``_element_kind``, ``_binding_type``
    and ``_object_names``. By default the "Color source" combo offers the
    entries and sources of the selected linked table; a subclass that offers
    sources of its own extends `_kind_entries()` and `_sources_for()`. This
    ``__init__`` builds the widgets but calls none of the methods a subclass
    overrides, because a subclass may need to set its own state first. The
    subclass calls `_initialize_controls()` at the end of its own ``__init__``.
    """

    primary_load_requested = Signal(str)
    primary_remove_requested = Signal(str)
    primary_visibility_requested = Signal(str, bool)
    styled_source_add_requested = Signal(str, object)
    styled_source_remove_requested = Signal(str, object)
    styled_sources_remove_all_requested = Signal(str)
    styled_source_visibility_requested = Signal(str, object, bool)
    layer_activation_requested = Signal(object)

    # "labels" or "shapes", used in the primary row's accessible name and in
    # validation errors.
    _element_kind: ClassVar[str]
    _binding_type: ClassVar[type[LabelsLayerBinding] | type[ShapesLayerBinding]]
    _object_names: ClassVar[_ElementCardObjectNames]

    def __init__(
        self,
        *,
        element_name: str,
        linked_tables: dict[str, LinkedTableColorSources],
    ) -> None:
        super().__init__()
        self.element_name = element_name
        self._linked_tables = linked_tables
        # The sources of the selected "Color source" entry, and those of them
        # that are not loaded, which the search field offers.
        self._kind_sources: list[StyleSpec] = []
        self._available_sources: list[StyleSpec] = []
        self._active_source_kind: ColorSourceKind | None = None
        self._primary_row: _LayerRow | None = None
        self._membership_error: str | None = None
        self._active_layer: Layer | None = None
        object_names = self._object_names
        self.setObjectName(f"{object_names.card}{element_name}")
        self.setProperty("spatiatoViewerDetailPanel", True)
        self.setStyleSheet(ELEMENT_CARD_STYLESHEET)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 10)
        layout.setSpacing(8)

        self.membership_warning_label = QLabel()
        self.membership_warning_label.setObjectName(f"{object_names.membership_warning}{element_name}")
        self.membership_warning_label.setWordWrap(True)
        self.membership_warning_label.setStyleSheet(_MEMBERSHIP_WARNING_STYLESHEET)
        self.membership_warning_label.hide()

        form_layout = QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setHorizontalSpacing(8)
        form_layout.setVerticalSpacing(6)
        # Left-align the labels, as the other forms do: on macOS the default aligns them right.
        form_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # Stretch the fields to the card's width. The default differs per platform:
        # on macOS fields keep their size hint, and the primary layer row, whose
        # label has no width of its own, would shrink to its buttons.
        form_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        primary_label = create_form_label("Primary layer")
        self.primary_container = QWidget()
        self.primary_container.setObjectName(f"{object_names.primary_container}{element_name}")
        self.primary_container.setStyleSheet(TRANSPARENT_PANEL_STYLESHEET)
        self.primary_layout = QVBoxLayout(self.primary_container)
        self.primary_layout.setContentsMargins(0, 0, 0, 0)
        self.primary_layout.setSpacing(0)

        # While the primary layer is not loaded, a row in the shape of its layer row
        # stands in for it, so the form does not move when the layer loads.
        self.primary_load_row = _LoadLayerRow(
            accessibility_label=f"{self._element_kind} layer {element_name}",
            parent=self.primary_container,
        )
        self.primary_load_row.load_requested.connect(self._emit_primary_load_request)
        self.primary_load_button = self.primary_load_row.load_button
        self.primary_load_button.setObjectName(f"{object_names.primary_load_button}{element_name}")
        self.primary_layout.addWidget(self.primary_load_row)

        linked_table_label = create_form_label("Linked table")
        self.linked_table_combo = CompactComboBox(minimum_contents_length=8)
        self.linked_table_combo.setObjectName(f"{object_names.linked_table_combo}{element_name}")
        self.linked_table_combo.setStyleSheet(INPUT_CONTROL_STYLESHEET)
        self._fill_linked_table_combo(list(linked_tables), preferred_table_name=None)

        color_source_kind_label = create_form_label("Color source")
        self.color_source_kind_combo = CompactComboBox(minimum_contents_length=8)
        self.color_source_kind_combo.setObjectName(f"{object_names.color_source_kind_combo}{element_name}")
        self.color_source_kind_combo.setStyleSheet(INPUT_CONTROL_STYLESHEET)

        self.color_source_value_label = create_form_label("Value source")
        self.color_source_value_input = CompleterPopupLineEdit()
        self.color_source_value_input.setObjectName(f"{object_names.color_source_value_input}{element_name}")
        self.color_source_value_input.setStyleSheet(build_input_control_stylesheet("QLineEdit"))
        self.color_source_value_input.setMinimumWidth(0)
        self.color_source_value_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.color_source_value_input.setEnabled(False)

        self._color_source_completer_model = QStringListModel(self.color_source_value_input)
        self._color_source_completer = QCompleter(self._color_source_completer_model, self.color_source_value_input)
        self._color_source_completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._color_source_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._color_source_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self._color_source_completer.setMaxVisibleItems(10)
        self._color_source_completer.popup().setStyleSheet(COMPLETER_POPUP_STYLESHEET)
        self.color_source_value_input.setCompleter(self._color_source_completer)

        form_layout.addRow(primary_label, self.primary_container)
        form_layout.addRow(linked_table_label, self.linked_table_combo)
        form_layout.addRow(color_source_kind_label, self.color_source_kind_combo)
        form_layout.addRow(self.color_source_value_label, self.color_source_value_input)

        self.styled_layer_list = _StyledLayerList(element_name=element_name, parent=self)
        self.styled_layer_list.set_show_table_names(len(linked_tables) > 1)

        layout.addWidget(self.membership_warning_label)
        layout.addLayout(form_layout)
        layout.addWidget(self.styled_layer_list)

        self.linked_table_combo.currentIndexChanged.connect(self._refresh_color_source_controls)
        self.color_source_kind_combo.currentIndexChanged.connect(self._refresh_color_source_controls)
        self._color_source_completer.activated[str].connect(self._request_source_from_text)
        self.color_source_value_input.returnPressed.connect(self._request_source_from_input)
        self.styled_layer_list.remove_requested.connect(self._emit_styled_source_remove_requested)
        self.styled_layer_list.remove_all_requested.connect(self._emit_styled_sources_remove_all_requested)
        self.styled_layer_list.visibility_requested.connect(self._emit_styled_source_visibility_requested)
        self.styled_layer_list.activation_requested.connect(self.layer_activation_requested)

    @property
    def element_kind(self) -> str:
        """Return the kind of element the card shows: `"labels"` or `"shapes"`."""
        return self._element_kind

    @property
    def linked_tables(self) -> dict[str, LinkedTableColorSources]:
        """Return the color sources of each linked table, by table name, as last set; a copy."""
        return dict(self._linked_tables)

    @property
    def selected_table_name(self) -> str | None:
        if not self.linked_table_combo.isEnabled():
            return None

        table_name = self.linked_table_combo.currentText()
        return table_name if table_name in self._linked_tables else None

    @property
    def selected_kind_entry(self) -> ColorSourceKindEntry | None:
        """Return the selected "Color source" entry, or `None` when the card offers none."""
        entry = self.color_source_kind_combo.currentData()
        return entry if isinstance(entry, ColorSourceKindEntry) else None

    @property
    def selected_source_kind(self) -> ColorSourceKind | None:
        entry = self.selected_kind_entry
        return None if entry is None else entry.source_kind

    @property
    def selected_color_source(self) -> StyleSpec | None:
        """Return the source the search field's text names, among the sources it offers."""
        return self._resolve_source_text(self.color_source_value_input.text())

    @property
    def available_source_names(self) -> tuple[str, ...]:
        """Return the names the search field offers: the sources of the selected entry that are not loaded."""
        return tuple(self._color_source_completer_model.stringList())

    @property
    def primary_row(self) -> _LayerRow | None:
        return self._primary_row

    @property
    def styled_rows(self) -> list[_LayerRow]:
        """Return the rows of the loaded styled layers, in napari layer order."""
        return self.styled_layer_list.rows

    @property
    def loaded_styled_specs(self) -> tuple[StyleSpec, ...]:
        """Return the specs of the loaded styled layers, in napari layer order."""
        return self.styled_layer_list.loaded_specs

    def set_linked_tables(self, linked_tables: dict[str, LinkedTableColorSources]) -> None:
        previous_table_name = self.selected_table_name
        previous_kind_entry = self.selected_kind_entry
        previous_source_identity = (
            self.selected_color_source.identity if self.selected_color_source is not None else None
        )

        self._linked_tables = linked_tables
        table_names = list(linked_tables)
        with QSignalBlocker(self.linked_table_combo):
            # Rebuild linked-table choices after the sdata table set changed,
            # then restore the previous selection when it is still valid.
            self._fill_linked_table_combo(table_names, preferred_table_name=previous_table_name)

        self.styled_layer_list.set_show_table_names(len(table_names) > 1)
        self._refresh_color_source_controls(
            preferred_kind_entry=previous_kind_entry,
            preferred_source_identity=previous_source_identity,
        )

    def set_loaded_bindings(
        self,
        *,
        primary_binding: StyledLayerBinding | None,
        styled_bindings: Sequence[StyledLayerBinding],
    ) -> None:
        """Render one complete snapshot of the live layers of this element.

        ``ViewerWidget`` builds the snapshot from the layers in napari for the
        active SpatialData object, element and coordinate system. This method
        does not query ``ViewerAdapter`` or inspect the napari viewer.

        The snapshot is validated before any row changes: every binding must
        be of the card's binding type and for this element, the primary binding
        primary, every styled binding styled with a source the card accepts,
        and no two styled bindings may have the same source. Rows whose binding
        object is unchanged are kept, new bindings get new rows, and the rows
        of absent bindings are disposed. This method never loads, removes or
        mutates napari layers.
        """
        ordered_bindings = tuple(styled_bindings)
        self._validate_bindings(primary_binding, ordered_bindings)
        self.styled_layer_list.validate_styled_bindings(ordered_bindings)

        self.set_membership_error(None)
        current_primary_row = self._primary_row
        if current_primary_row is not None and current_primary_row.binding is not primary_binding:
            self._primary_row = None
            current_primary_row.dispose()
            self.primary_layout.removeWidget(current_primary_row)
            current_primary_row.deleteLater()

        if primary_binding is not None:
            if self._primary_row is None:
                # Build the row for this binding and connect its signals once, now. A kept
                # row keeps its connections; a new binding gets a new row.
                row = _LayerRow(
                    primary_binding,
                    display_label=self.element_name,
                    accessibility_label=f"{self._element_kind} layer {self.element_name}",
                    parent=self.primary_container,
                )
                row.remove_requested.connect(partial(self._emit_primary_remove_requested, primary_binding))
                row.visibility_change_requested.connect(
                    partial(self._emit_primary_visibility_requested, primary_binding)
                )
                row.activation_requested.connect(partial(self._emit_primary_activation_requested, primary_binding))
                self._primary_row = row
                self.primary_layout.addWidget(row)
                self._apply_active_layer_to_primary_row()
            else:
                self._primary_row.refresh_presentation()

        self.styled_layer_list.set_styled_bindings(ordered_bindings)
        self._refresh_available_sources()
        self._refresh_primary_presentation()

    def set_membership_error(self, message: str | None) -> None:
        """Set or clear a card-scoped error about the live layers of this element."""
        self._membership_error = message
        self.membership_warning_label.setText(message or "")
        self.membership_warning_label.setToolTip(format_tooltip(message) if message else "")
        self.membership_warning_label.setVisible(message is not None)
        self.primary_container.setEnabled(message is None)
        self.styled_layer_list.setEnabled(message is None)
        self._refresh_value_input_enabled()

    @property
    def styled_source_warnings(self) -> dict[StyleSpec, str]:
        """Return the warnings on the rows of the loaded styled layers, by spec; a copy."""
        return self.styled_layer_list.warnings

    def set_styled_source_warning(self, style_spec: StyleSpec, message: str | None) -> None:
        """Show `message` on the row of `style_spec`, or clear its warning for `None`."""
        self.styled_layer_list.set_styled_source_warning(style_spec, message)

    def set_active_layer(self, layer: Layer | None) -> None:
        """Highlight the row of `layer`, napari's active layer, and no other; `None` highlights none."""
        self._active_layer = layer
        self._apply_active_layer_to_primary_row()
        self.styled_layer_list.set_active_layer(layer)

    def refresh_primary_presentation(self, binding: StyledLayerBinding) -> None:
        """Refresh the primary row only when it holds `binding`."""
        row = self._primary_row
        if row is not None and row.binding is binding:
            row.refresh_presentation()

    def refresh_styled_source_presentation(self, style_spec: StyleSpec, binding: StyledLayerBinding) -> None:
        """Refresh the row of `style_spec` only when it holds `binding`."""
        self.styled_layer_list.refresh_row_presentation(style_spec, binding)

    def finish_styled_source_add(self, style_spec: StyleSpec, *, succeeded: bool) -> None:
        """Clear the search field after `style_spec` was loaded; keep it when the load failed."""
        if succeeded:
            self.color_source_value_input.clear_after_accepted_completion(style_spec.display_name)

    def dispose(self) -> None:
        """Disconnect every row from its napari layer."""
        if self._primary_row is not None:
            self._primary_row.dispose()
        self.styled_layer_list.dispose()

    def _initialize_controls(self) -> None:
        """Fill the color-source controls and show the primary row's state.

        A subclass calls this at the end of its ``__init__``, once the state
        its overrides read is set.
        """
        self._refresh_color_source_controls()
        self._refresh_primary_presentation()

    def _kind_entries(self) -> list[ColorSourceKindEntry]:
        """Return the entries of the "Color source" combo, in order: those of the selected linked table.

        A subclass that offers sources of its own adds their entries.
        """
        linked_table = self._selected_linked_table()
        return [] if linked_table is None else linked_table.kind_entries()

    def _sources_for(self, kind_entry: ColorSourceKindEntry) -> list[StyleSpec]:
        """Return the sources that `kind_entry` offers, loaded or not: those of the selected linked table."""
        linked_table = self._selected_linked_table()
        return [] if linked_table is None else list(linked_table.sources_for(kind_entry))

    def _value_field_text(self, source_kind: ColorSourceKind | None) -> tuple[str, str]:
        """Return the form label and the placeholder of the search field for `source_kind`."""
        if source_kind == "obs_column":
            return "Observation", _OBS_SOURCE_PLACEHOLDER
        if source_kind == "var":
            return "Var", _VAR_SOURCE_PLACEHOLDER
        return "Value source", _NO_COLOR_SOURCES_LABEL

    def _validate_bindings(
        self,
        primary_binding: StyledLayerBinding | None,
        styled_bindings: Sequence[StyledLayerBinding],
    ) -> None:
        """Raise `ValueError` unless every binding has this card's type, the expected role and this element.

        The style spec is not checked here: a binding checks its own spec when
        it is created.
        """
        kind = self._element_kind
        if primary_binding is not None:
            if not isinstance(primary_binding, self._binding_type):
                raise ValueError(f"The primary binding of {kind} `{self.element_name}` is not a {kind} binding.")
            if primary_binding.role != "primary":
                raise ValueError(f"The primary {kind} binding must have the role `primary`.")
            if primary_binding.element_name != self.element_name:
                raise ValueError(f"The primary {kind} binding is not for {kind} `{self.element_name}`.")
        for binding in styled_bindings:
            if not isinstance(binding, self._binding_type):
                raise ValueError(f"A styled binding of {kind} `{self.element_name}` is not a {kind} binding.")
            if binding.role != "styled":
                raise ValueError(f"Every styled {kind} binding must have the role `styled`.")
            if binding.element_name != self.element_name:
                raise ValueError(f"A styled {kind} binding is not for {kind} `{self.element_name}`.")

    def _fill_linked_table_combo(self, table_names: list[str], *, preferred_table_name: str | None) -> None:
        self.linked_table_combo.clear()
        if table_names:
            self.linked_table_combo.addItems(table_names)
            self.linked_table_combo.setEnabled(True)
            next_index = table_names.index(preferred_table_name) if preferred_table_name in table_names else 0
            self.linked_table_combo.setCurrentIndex(next_index)
        else:
            self.linked_table_combo.addItem(_NO_LINKED_TABLES_LABEL)
            self.linked_table_combo.setEnabled(False)
            self.linked_table_combo.setCurrentIndex(0)

    def _refresh_color_source_controls(
        self,
        _index: int | None = None,
        *,
        preferred_kind_entry: ColorSourceKindEntry | None = None,
        preferred_source_identity: tuple[object, ...] | None = None,
    ) -> None:
        current_kind_entry = preferred_kind_entry if preferred_kind_entry is not None else self.selected_kind_entry
        current_source_kind = None if current_kind_entry is None else current_kind_entry.source_kind
        if preferred_source_identity is not None:
            selected_source_identity = preferred_source_identity
        elif self._active_source_kind == current_source_kind:
            selected_source = self.selected_color_source
            selected_source_identity = selected_source.identity if selected_source is not None else None
        else:
            selected_source_identity = None

        self._rebuild_color_source_kind_combo(preferred_kind_entry=current_kind_entry)
        kind_entry = self.selected_kind_entry
        source_kind = self.selected_source_kind

        value_label_text, placeholder_text = self._value_field_text(source_kind)
        self.color_source_value_label.setText(value_label_text)

        self._kind_sources = [] if kind_entry is None else self._sources_for(kind_entry)
        self._refresh_available_sources()

        with QSignalBlocker(self.color_source_value_input):
            matching_source = None
            if selected_source_identity is not None:
                for source in self._available_sources:
                    if source.identity == selected_source_identity:
                        matching_source = source
                        break
            if matching_source is not None:
                self.color_source_value_input.setText(matching_source.display_name)
            else:
                self.color_source_value_input.clear()
            self.color_source_value_input.setPlaceholderText(placeholder_text)

        self.color_source_value_input.set_completion_popup_on_entry_enabled(source_kind is not None)
        self._active_source_kind = source_kind
        self._refresh_value_input_enabled()

    def _refresh_available_sources(self) -> None:
        """Offer the sources of the selected entry that are not loaded."""
        loaded_specs = set(self.styled_layer_list.loaded_specs)
        self._available_sources = [source for source in self._kind_sources if source not in loaded_specs]
        self._color_source_completer_model.setStringList([source.display_name for source in self._available_sources])

    def _refresh_value_input_enabled(self) -> None:
        # The field stays enabled when every source of the entry is loaded, as
        # the image card's channel search does: it then offers no completions.
        self.color_source_value_input.setEnabled(
            self._membership_error is None and self.selected_source_kind is not None and bool(self._kind_sources)
        )

    def _refresh_primary_presentation(self) -> None:
        self.primary_load_row.setVisible(self._primary_row is None)

    def _apply_active_layer_to_primary_row(self) -> None:
        row = self._primary_row
        if row is not None:
            row.set_active(self._active_layer is not None and row.binding.layer is self._active_layer)

    def _selected_linked_table(self) -> LinkedTableColorSources | None:
        table_name = self.selected_table_name
        return None if table_name is None else self._linked_tables[table_name]

    def _rebuild_color_source_kind_combo(
        self,
        *,
        preferred_kind_entry: ColorSourceKindEntry | None = None,
    ) -> None:
        kind_entries = self._kind_entries()

        with QSignalBlocker(self.color_source_kind_combo):
            self.color_source_kind_combo.clear()
            if not kind_entries:
                self.color_source_kind_combo.addItem(_NO_COLOR_SOURCES_LABEL, None)
                self.color_source_kind_combo.setCurrentIndex(0)
                self.color_source_kind_combo.setEnabled(False)
                return

            next_index = 0
            for kind_entry in kind_entries:
                if kind_entry == preferred_kind_entry:
                    next_index = self.color_source_kind_combo.count()
                self.color_source_kind_combo.addItem(kind_entry.label, kind_entry)

            self.color_source_kind_combo.setCurrentIndex(next_index)
            self.color_source_kind_combo.setEnabled(True)

    def _resolve_source_text(self, text: str) -> StyleSpec | None:
        """Return the offered source named `text`: an exact match, else the only case-insensitive one."""
        normalized_text = text.strip()
        if not normalized_text:
            return None

        for source in self._available_sources:
            if source.display_name == normalized_text:
                return source

        casefolded_text = normalized_text.casefold()
        matches = [source for source in self._available_sources if source.display_name.casefold() == casefolded_text]
        return matches[0] if len(matches) == 1 else None

    def _request_source_from_input(self) -> None:
        self._request_source_from_text(self.color_source_value_input.text())

    def _request_source_from_text(self, text: str) -> None:
        if not self.color_source_value_input.isEnabled():
            return
        source = self._resolve_source_text(text)
        if source is None:
            return
        self.styled_source_add_requested.emit(self.element_name, source)

    def _emit_primary_load_request(self, _checked: bool = False) -> None:
        if self._primary_row is not None:
            return
        self.primary_load_requested.emit(self.element_name)

    def _emit_primary_remove_requested(self, expected_binding: StyledLayerBinding) -> None:
        if self._primary_row is None or self._primary_row.binding is not expected_binding:
            return
        self.primary_remove_requested.emit(self.element_name)

    def _emit_primary_visibility_requested(self, expected_binding: StyledLayerBinding, visible: bool) -> None:
        if self._primary_row is None or self._primary_row.binding is not expected_binding:
            return
        self.primary_visibility_requested.emit(self.element_name, visible)

    def _emit_primary_activation_requested(self, expected_binding: StyledLayerBinding) -> None:
        if self._primary_row is None or self._primary_row.binding is not expected_binding:
            return
        self.layer_activation_requested.emit(expected_binding)

    def _emit_styled_source_remove_requested(self, style_spec: StyleSpec) -> None:
        self.styled_source_remove_requested.emit(self.element_name, style_spec)

    def _emit_styled_sources_remove_all_requested(self) -> None:
        self.styled_sources_remove_all_requested.emit(self.element_name)

    def _emit_styled_source_visibility_requested(self, style_spec: StyleSpec, visible: bool) -> None:
        self.styled_source_visibility_requested.emit(self.element_name, style_spec, visible)

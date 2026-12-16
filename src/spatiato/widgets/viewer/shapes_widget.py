from __future__ import annotations

from qtpy.QtCore import Signal

from spatiato.core._color_source import ShapeColumnColorSourceSpec
from spatiato.viewer.adapter import ShapesLayerBinding
from spatiato.widgets.viewer._table_color_sources import ColorSourceKindEntry, LinkedTableColorSources
from spatiato.widgets.viewer.element_card import ColorSourceKind, _ElementCardObjectNames, _ElementCardWidget
from spatiato.widgets.viewer.styled_layer_list import StyleSpec

_SHAPE_COLUMN_KIND_ENTRY = ColorSourceKindEntry(label="Shapes column", source_kind="shape_column")
_SHAPE_COLUMN_SOURCE_PLACEHOLDER = "Search and add shapes columns"


class _ShapesCardWidget(_ElementCardWidget):
    """Render one shapes card and emit shapes-layer user intent.

    Besides the color sources of the element's linked tables, the card offers
    the element's own columns: when the element has columns that can color it,
    the "Color source" combo lists "Shapes column" first, whichever table is
    selected and also when the element has no linked table. A styled layer is
    colored by a `ShapeColumnColorSourceSpec` or a `TableColorSourceSpec`.
    Membership changes return through ``ViewerAdapter.shapes_layers_changed``.
    See `_ElementCardWidget` for the controls, the signals and the reconcile.

    Besides the signals of `_ElementCardWidget`, the card forwards the Fill
    checkbox of a styled row as ``styled_source_fill_requested`` (shapes name,
    spec, fill); the loaded list has checked that the row still holds the
    binding it was built for.
    """

    styled_source_fill_requested = Signal(str, object, bool)

    _element_kind = "shapes"
    _binding_type = ShapesLayerBinding
    _object_names = _ElementCardObjectNames(
        card="viewer_widget_shapes_card_",
        title="viewer_widget_shapes_card_title_",
        membership_warning="viewer_widget_shapes_membership_warning_",
        primary_container="viewer_widget_shapes_primary_container_",
        primary_load_button="viewer_widget_load_shapes_button_",
        linked_table_combo="viewer_widget_shapes_linked_table_combo_",
        color_source_kind_combo="viewer_widget_shapes_color_source_kind_combo_",
        color_source_value_input="viewer_widget_shapes_color_source_value_input_",
    )

    def __init__(
        self,
        *,
        shapes_name: str,
        shape_column_color_sources: list[ShapeColumnColorSourceSpec],
        linked_tables: dict[str, LinkedTableColorSources],
    ) -> None:
        super().__init__(element_name=shapes_name, linked_tables=linked_tables)
        self._shape_column_color_sources = list(shape_column_color_sources)
        self.styled_layer_list.fill_requested.connect(self._emit_styled_source_fill_requested)
        self._initialize_controls()

    @property
    def shapes_name(self) -> str:
        return self.element_name

    def _emit_styled_source_fill_requested(self, style_spec: StyleSpec, fill: bool) -> None:
        self.styled_source_fill_requested.emit(self.element_name, style_spec, fill)

    def _kind_entries(self) -> list[ColorSourceKindEntry]:
        table_entries = super()._kind_entries()
        if not self._shape_column_color_sources:
            return table_entries
        return [_SHAPE_COLUMN_KIND_ENTRY, *table_entries]

    def _sources_for(self, kind_entry: ColorSourceKindEntry) -> list[StyleSpec]:
        if kind_entry.source_kind == "shape_column":
            return list(self._shape_column_color_sources)
        return super()._sources_for(kind_entry)

    def _value_field_text(self, source_kind: ColorSourceKind | None) -> tuple[str, str]:
        if source_kind == "shape_column":
            return "Shapes column", _SHAPE_COLUMN_SOURCE_PLACEHOLDER
        return super()._value_field_text(source_kind)

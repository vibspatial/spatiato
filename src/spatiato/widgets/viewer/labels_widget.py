from __future__ import annotations

from spatiato.core._color_source import TableColorSourceSpec
from spatiato.viewer.adapter import LabelsLayerBinding
from spatiato.widgets.viewer._table_color_sources import LinkedTableColorSources
from spatiato.widgets.viewer.element_card import _ElementCardObjectNames, _ElementCardWidget
from spatiato.widgets.viewer.styled_layer_list import StyledLayerBinding, StyleSpec


class _LabelsCardWidget(_ElementCardWidget):
    """Render one labels card and emit labels-layer user intent.

    The card offers only the color sources of the element's linked tables, the
    base card's default: the "Color source" combo lists the entries of the
    selected linked table, and every styled layer is colored by a
    `TableColorSourceSpec`. Membership
    changes return through ``ViewerAdapter.labels_layers_changed``. See
    `_ElementCardWidget` for the controls, the signals and the reconcile.
    """

    _element_kind = "labels"
    _binding_type = LabelsLayerBinding
    _object_names = _ElementCardObjectNames(
        card="viewer_widget_labels_card_",
        title="viewer_widget_labels_card_title_",
        membership_warning="viewer_widget_labels_membership_warning_",
        primary_container="viewer_widget_labels_primary_container_",
        primary_load_button="viewer_widget_load_labels_button_",
        linked_table_combo="viewer_widget_linked_table_combo_",
        color_source_kind_combo="viewer_widget_color_source_kind_combo_",
        color_source_value_input="viewer_widget_color_source_value_input_",
    )

    def __init__(
        self,
        *,
        labels_name: str,
        linked_tables: dict[str, LinkedTableColorSources],
    ) -> None:
        super().__init__(element_name=labels_name, linked_tables=linked_tables)
        self._initialize_controls()

    @property
    def labels_name(self) -> str:
        return self.element_name

    def _binding_role(self, binding: StyledLayerBinding) -> str:
        assert isinstance(binding, LabelsLayerBinding)
        return binding.labels_role

    def _validate_style_spec(self, style_spec: StyleSpec | None) -> None:
        if not isinstance(style_spec, TableColorSourceSpec):
            raise ValueError("Every styled labels binding must be styled by a table source.")

from __future__ import annotations

from dataclasses import replace
from html import unescape

import numpy as np
import pytest
from napari.layers import Labels, Points, Shapes

from spatiato.core._color_source import ShapeColumnColorSourceSpec, TableColorSourceSpec
from spatiato.viewer.adapter import LabelsLayerBinding, ShapesLayerBinding, ShapesRenderingMode
from spatiato.widgets.viewer._table_color_sources import LinkedTableColorSources
from spatiato.widgets.viewer.labels_widget import _LabelsCardWidget
from spatiato.widgets.viewer.shapes_widget import _ShapesCardWidget
from spatiato.widgets.viewer.styled_layer_list import _StyledLayerList

CELL_TYPE = TableColorSourceSpec(table_name="table", source_kind="obs_column", value_key="cell_type")
GENE_A = TableColorSourceSpec(table_name="table", source_kind="var", value_key="GeneA")
OTHER_CELL_TYPE = TableColorSourceSpec(table_name="other_table", source_kind="obs_column", value_key="cell_type")
AREA_COLUMN = ShapeColumnColorSourceSpec(source_kind="shape_column", value_key="area")
RADIUS_COLUMN = ShapeColumnColorSourceSpec(source_kind="shape_column", value_key="radius")


def _styled_binding(style_spec: TableColorSourceSpec, *, labels_name: str = "cells") -> LabelsLayerBinding:
    return LabelsLayerBinding(
        layer=Labels(np.zeros((4, 4), dtype=np.int32)),
        element_name=labels_name,
        coordinate_system="global",
        sdata_id=1,
        role="styled",
        style_spec=style_spec,
    )


def _styled_shapes_binding(
    style_spec: TableColorSourceSpec | ShapeColumnColorSourceSpec,
    *,
    fill: bool = False,
    shapes_rendering_mode: ShapesRenderingMode = "shapes",
) -> ShapesLayerBinding:
    layer = (
        Shapes([np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0]])], shape_type="polygon")
        if shapes_rendering_mode == "shapes"
        else Points(np.array([[0.0, 0.0], [2.0, 2.0]]))
    )
    return ShapesLayerBinding(
        layer=layer,
        element_name="cells",
        coordinate_system="global",
        sdata_id=1,
        role="styled",
        style_spec=style_spec,
        shapes_rendering_mode=shapes_rendering_mode,
        fill=fill,
    )


def _tooltip_text(widget) -> str:
    return unescape(widget.toolTip()).replace("​", "")


def _linked_table(table_name: str) -> LinkedTableColorSources:
    return LinkedTableColorSources(
        table_name=table_name,
        obs_sources=(TableColorSourceSpec(table_name=table_name, source_kind="obs_column", value_key="cell_type"),),
        var_names=(),
        var_layers=(),
    )


def _row_labels(styled_list: _StyledLayerList) -> list[str]:
    return [row.display_label for row in styled_list.rows]


def test_styled_layer_list_reconciles_rows_in_snapshot_order(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    cell_type = _styled_binding(CELL_TYPE)
    gene_a = _styled_binding(GENE_A)

    styled_list.set_styled_bindings([cell_type, gene_a])
    cell_type_row, gene_a_row = styled_list.rows

    assert _row_labels(styled_list) == ["cell_type · obs", "GeneA · vars (X)"]
    assert styled_list.loaded_specs == (CELL_TYPE, GENE_A)
    assert styled_list.count_label.text() == "2 colored layers"

    # A new order keeps the rows; a new binding object for a source rebuilds its row.
    replaced_gene_a = replace(gene_a)
    styled_list.set_styled_bindings([replaced_gene_a, cell_type])

    assert styled_list.rows[1] is cell_type_row
    assert styled_list.rows[0] is not gene_a_row
    assert styled_list.rows[0].binding is replaced_gene_a

    # The disposed row no longer follows its layer.
    gene_a.layer.visible = False
    assert gene_a_row.visibility_button.isChecked()


def test_styled_layer_list_rejects_a_snapshot_with_a_source_twice_before_changing_rows(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    cell_type = _styled_binding(CELL_TYPE)
    styled_list.set_styled_bindings([cell_type])
    row = styled_list.rows[0]

    with pytest.raises(ValueError, match="multiple live styled layers for `cells` and source `obs: cell_type`"):
        styled_list.set_styled_bindings([_styled_binding(GENE_A), cell_type, _styled_binding(CELL_TYPE)])

    assert styled_list.rows == [row]


def test_styled_layer_list_forwards_intent_only_from_the_current_row(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    removals: list[TableColorSourceSpec] = []
    visibility: list[tuple[TableColorSourceSpec, bool]] = []
    remove_all: list[str] = []
    styled_list.remove_requested.connect(removals.append)
    styled_list.visibility_requested.connect(lambda spec, visible: visibility.append((spec, visible)))
    styled_list.remove_all_requested.connect(lambda: remove_all.append("all"))
    binding = _styled_binding(CELL_TYPE)
    styled_list.set_styled_bindings([binding])
    stale_row = styled_list.rows[0]

    stale_row.visibility_button.click()
    stale_row.remove_button.click()
    styled_list.remove_all_button.click()

    assert visibility == [(CELL_TYPE, False)]
    assert removals == [CELL_TYPE]
    assert remove_all == ["all"]
    # The list never changes the layer itself.
    assert binding.layer.visible is True

    styled_list.set_styled_bindings([replace(binding)])
    stale_row.remove_button.click()

    assert removals == [CELL_TYPE]


def test_styled_layer_list_forwards_a_row_click_with_its_binding_only_from_the_current_row(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    activations: list[LabelsLayerBinding] = []
    styled_list.activation_requested.connect(activations.append)
    binding = _styled_binding(CELL_TYPE)
    styled_list.set_styled_bindings([binding])
    stale_row = styled_list.rows[0]

    stale_row.activation_requested.emit()

    assert activations == [binding]

    styled_list.set_styled_bindings([replace(binding)])
    stale_row.activation_requested.emit()

    assert activations == [binding]


def test_styled_layer_list_highlights_the_row_of_the_active_layer_also_when_built_later(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    cell_type = _styled_binding(CELL_TYPE)
    gene_a = _styled_binding(GENE_A)
    styled_list.set_styled_bindings([cell_type])

    styled_list.set_active_layer(gene_a.layer)

    assert [row.is_active for row in styled_list.rows] == [False]

    styled_list.set_styled_bindings([cell_type, gene_a])

    assert [row.is_active for row in styled_list.rows] == [False, True]

    styled_list.set_active_layer(cell_type.layer)

    assert [row.is_active for row in styled_list.rows] == [True, False]

    # A rebuilt row is highlighted when its layer is the active one.
    styled_list.set_styled_bindings([replace(cell_type), gene_a])

    assert [row.is_active for row in styled_list.rows] == [True, False]

    styled_list.set_active_layer(None)

    assert [row.is_active for row in styled_list.rows] == [False, False]


def test_labels_card_forwards_row_clicks_and_highlights_the_row_of_the_active_layer(qtbot) -> None:
    card = _LabelsCardWidget(labels_name="cells", linked_tables={})
    qtbot.addWidget(card)
    activations: list[LabelsLayerBinding] = []
    card.layer_activation_requested.connect(activations.append)
    primary = LabelsLayerBinding(
        layer=Labels(np.zeros((4, 4), dtype=np.int32)),
        element_name="cells",
        coordinate_system="global",
        sdata_id=1,
    )
    styled = _styled_binding(CELL_TYPE)
    card.set_active_layer(primary.layer)

    card.set_loaded_bindings(primary_binding=primary, styled_bindings=[styled])

    assert card.primary_row.is_active
    assert [row.is_active for row in card.styled_rows] == [False]

    card.primary_row.activation_requested.emit()
    card.styled_rows[0].activation_requested.emit()

    assert activations == [primary, styled]

    card.set_active_layer(styled.layer)

    assert not card.primary_row.is_active
    assert [row.is_active for row in card.styled_rows] == [True]

    # A click on a replaced primary row is dropped.
    stale_primary_row = card.primary_row
    card.set_loaded_bindings(primary_binding=replace(primary), styled_bindings=[styled])
    stale_primary_row.activation_requested.emit()

    assert activations == [primary, styled]


def test_styled_layer_list_keeps_warnings_by_source_across_row_rebuilds(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    binding = _styled_binding(CELL_TYPE)
    styled_list.set_styled_bindings([binding])
    message = "Source `obs: cell_type` is no longer available."

    styled_list.set_styled_source_warning(CELL_TYPE, message)

    assert styled_list.rows[0].warning_message == message

    # A new binding object, for example after a Fill change, rebuilds the row.
    replaced = replace(binding)
    styled_list.set_styled_bindings([replaced])

    assert styled_list.rows[0].binding is replaced
    assert styled_list.rows[0].warning_message == message

    styled_list.set_styled_source_warning(CELL_TYPE, None)

    assert styled_list.rows[0].warning_message is None
    assert styled_list.warning_for(CELL_TYPE) is None


def test_styled_layer_list_drops_the_warning_of_a_source_that_is_no_longer_loaded(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    styled_list.set_styled_bindings([_styled_binding(CELL_TYPE)])
    styled_list.set_styled_source_warning(CELL_TYPE, "Gone.")
    # A warning for a source without a row is ignored.
    styled_list.set_styled_source_warning(GENE_A, "Gone too.")

    styled_list.set_styled_bindings([])
    styled_list.set_styled_bindings([_styled_binding(CELL_TYPE), _styled_binding(GENE_A)])

    assert [row.warning_message for row in styled_list.rows] == [None, None]


def test_styled_layer_list_labels_rows_with_the_value_first(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)

    styled_list.set_styled_bindings(
        [
            _styled_binding(CELL_TYPE),
            _styled_binding(GENE_A),
            _styled_binding(replace(GENE_A, var_layer="counts")),
        ]
    )

    assert _row_labels(styled_list) == ["cell_type · obs", "GeneA · vars (X)", "GeneA · vars (counts)"]
    assert styled_list.rows[0].remove_button.accessibleName() == "Remove colored layer cell_type · obs from viewer"


def test_styled_layer_list_ends_table_source_labels_with_their_table_name_on_request(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    styled_list.set_styled_bindings([_styled_binding(CELL_TYPE), _styled_binding(OTHER_CELL_TYPE)])

    assert _row_labels(styled_list) == ["cell_type · obs", "cell_type · obs"]
    rows = styled_list.rows

    styled_list.set_show_table_names(True)

    assert styled_list.rows == rows
    assert _row_labels(styled_list) == ["cell_type · obs · table", "cell_type · obs · other_table"]
    assert styled_list.rows[0].remove_button.accessibleName() == (
        "Remove colored layer cell_type · obs · table from viewer"
    )


def test_labels_card_shows_table_names_in_rows_only_with_several_linked_tables(qtbot) -> None:
    card = _LabelsCardWidget(
        labels_name="cells",
        linked_tables={"table": _linked_table("table"), "other_table": _linked_table("other_table")},
    )
    qtbot.addWidget(card)

    card.set_loaded_bindings(primary_binding=None, styled_bindings=[_styled_binding(CELL_TYPE)])

    assert [row.display_label for row in card.styled_rows] == ["cell_type · obs · table"]
    row = card.styled_rows[0]

    card.set_linked_tables({"table": _linked_table("table")})

    assert card.styled_rows == [row]
    assert [row.display_label for row in card.styled_rows] == ["cell_type · obs"]


def test_labels_card_rejects_bindings_of_another_element_before_changing_rows(qtbot) -> None:
    card = _LabelsCardWidget(labels_name="cells", linked_tables={"table": _linked_table("table")})
    qtbot.addWidget(card)
    card.set_loaded_bindings(primary_binding=None, styled_bindings=[_styled_binding(CELL_TYPE)])
    row = card.styled_rows[0]

    with pytest.raises(ValueError, match="not for labels `cells`"):
        card.set_loaded_bindings(
            primary_binding=None,
            styled_bindings=[_styled_binding(GENE_A, labels_name="nuclei")],
        )

    assert card.styled_rows == [row]


def test_shapes_card_lists_shapes_column_first_and_accepts_either_spec_type(qtbot) -> None:
    card = _ShapesCardWidget(
        shapes_name="cells",
        shape_column_color_sources=[AREA_COLUMN],
        linked_tables={"table": _linked_table("table")},
    )
    qtbot.addWidget(card)

    assert [card.color_source_kind_combo.itemText(index) for index in range(card.color_source_kind_combo.count())] == [
        "Shapes column",
        "Observations",
    ]
    assert card.available_source_names == ("area",)

    card.set_loaded_bindings(
        primary_binding=None,
        styled_bindings=[_styled_shapes_binding(AREA_COLUMN), _styled_shapes_binding(CELL_TYPE)],
    )

    assert [row.display_label for row in card.styled_rows] == ["area · column", "cell_type · obs"]
    assert card.loaded_styled_specs == (AREA_COLUMN, CELL_TYPE)
    assert card.available_source_names == ()


def test_shapes_card_rejects_a_labels_binding_before_changing_rows(qtbot) -> None:
    card = _ShapesCardWidget(shapes_name="cells", shape_column_color_sources=[AREA_COLUMN], linked_tables={})
    qtbot.addWidget(card)
    card.set_loaded_bindings(primary_binding=None, styled_bindings=[_styled_shapes_binding(AREA_COLUMN)])
    row = card.styled_rows[0]

    with pytest.raises(ValueError, match="is not a shapes binding"):
        card.set_loaded_bindings(primary_binding=None, styled_bindings=[_styled_binding(CELL_TYPE)])

    assert card.styled_rows == [row]


def test_styled_layer_list_adds_a_fill_checkbox_only_to_rows_rendered_as_shapes(qtbot) -> None:
    shapes_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(shapes_list)
    labels_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(labels_list)

    shapes_list.set_styled_bindings(
        [
            _styled_shapes_binding(AREA_COLUMN, fill=True),
            _styled_shapes_binding(RADIUS_COLUMN, shapes_rendering_mode="points"),
        ]
    )
    labels_list.set_styled_bindings([_styled_binding(CELL_TYPE)])

    fill_checkbox = shapes_list.fill_checkbox_for(AREA_COLUMN)
    assert fill_checkbox is not None
    assert fill_checkbox.text() == "Fill"
    assert fill_checkbox.objectName() == "styled_layer_fill_checkbox"
    assert fill_checkbox.isChecked()
    assert fill_checkbox.parent() is shapes_list.row_for(AREA_COLUMN)
    # A layer rendered as `Points` is always filled, and a labels layer has no Fill.
    assert shapes_list.fill_checkbox_for(RADIUS_COLUMN) is None
    assert labels_list.fill_checkbox_for(CELL_TYPE) is None


def test_styled_layer_list_names_the_fill_checkbox_after_its_row(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    styled_list.set_styled_bindings([_styled_shapes_binding(CELL_TYPE)])
    fill_checkbox = styled_list.fill_checkbox_for(CELL_TYPE)

    assert fill_checkbox.accessibleName() == "Fill shapes of colored layer cell_type · obs"
    assert "Fill shapes of colored layer cell_type · obs" in _tooltip_text(fill_checkbox)

    # A kept row that is relabelled renames its checkbox.
    styled_list.set_show_table_names(True)

    assert styled_list.fill_checkbox_for(CELL_TYPE) is fill_checkbox
    assert fill_checkbox.accessibleName() == "Fill shapes of colored layer cell_type · obs · table"
    assert "Fill shapes of colored layer cell_type · obs · table" in _tooltip_text(fill_checkbox)


def test_styled_layer_list_forwards_fill_intent_only_from_the_current_row(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    fill_requests: list[tuple[object, bool]] = []
    styled_list.fill_requested.connect(lambda spec, fill: fill_requests.append((spec, fill)))
    binding = _styled_shapes_binding(AREA_COLUMN)
    styled_list.set_styled_bindings([binding])
    stale_checkbox = styled_list.fill_checkbox_for(AREA_COLUMN)

    stale_checkbox.click()

    assert fill_requests == [(AREA_COLUMN, True)]
    # Nothing replaced the binding, so the checkbox shows its state again.
    assert not stale_checkbox.isChecked()

    styled_list.set_styled_bindings([replace(binding)])
    stale_checkbox.click()

    assert fill_requests == [(AREA_COLUMN, True)]


def test_styled_layer_list_sets_the_fill_checkbox_of_a_kept_row_from_its_binding(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    binding = _styled_shapes_binding(AREA_COLUMN)
    styled_list.set_styled_bindings([binding])
    fill_checkbox = styled_list.fill_checkbox_for(AREA_COLUMN)

    # A click that changed no binding leaves the checkbox flipped until the list sets it again.
    fill_checkbox.blockSignals(True)
    fill_checkbox.setChecked(True)
    fill_checkbox.blockSignals(False)
    styled_list.set_styled_bindings([binding])

    assert styled_list.fill_checkbox_for(AREA_COLUMN) is fill_checkbox
    assert not fill_checkbox.isChecked()

    fill_checkbox.blockSignals(True)
    fill_checkbox.setChecked(True)
    fill_checkbox.blockSignals(False)
    styled_list.refresh_row_presentation(AREA_COLUMN, binding)

    assert not fill_checkbox.isChecked()


def test_styled_layer_list_moves_focus_to_the_fill_checkbox_of_a_rebuilt_row(qtbot) -> None:
    styled_list = _StyledLayerList(element_name="cells")
    qtbot.addWidget(styled_list)
    binding = _styled_shapes_binding(AREA_COLUMN)
    styled_list.set_styled_bindings([binding])
    with qtbot.waitExposed(styled_list):
        styled_list.show()
    old_checkbox = styled_list.fill_checkbox_for(AREA_COLUMN)
    old_checkbox.setFocus()
    qtbot.waitUntil(lambda: styled_list.window().focusWidget() is old_checkbox)

    # A successful Fill change replaces the binding, which rebuilds the row.
    styled_list.set_styled_bindings([replace(binding, fill=True)])

    new_checkbox = styled_list.fill_checkbox_for(AREA_COLUMN)
    assert new_checkbox is not old_checkbox
    assert new_checkbox.isChecked()
    qtbot.waitUntil(lambda: styled_list.window().focusWidget() is new_checkbox)


def test_styled_layer_list_and_card_return_their_warnings_as_a_copy(qtbot) -> None:
    card = _ShapesCardWidget(shapes_name="cells", shape_column_color_sources=[AREA_COLUMN], linked_tables={})
    qtbot.addWidget(card)
    card.set_loaded_bindings(
        primary_binding=None,
        styled_bindings=[_styled_shapes_binding(AREA_COLUMN), _styled_shapes_binding(CELL_TYPE)],
    )
    card.set_styled_source_warning(AREA_COLUMN, "Gone.")

    assert card.styled_layer_list.warnings == {AREA_COLUMN: "Gone."}
    assert card.styled_source_warnings == {AREA_COLUMN: "Gone."}

    card.styled_source_warnings[CELL_TYPE] = "Changed outside the card."
    card.styled_layer_list.warnings.clear()

    assert card.styled_source_warnings == {AREA_COLUMN: "Gone."}
    assert card.styled_rows[1].warning_message is None


def test_shapes_card_forwards_the_fill_intent_with_its_name(qtbot) -> None:
    card = _ShapesCardWidget(shapes_name="cells", shape_column_color_sources=[AREA_COLUMN], linked_tables={})
    qtbot.addWidget(card)
    fill_requests: list[tuple[str, object, bool]] = []
    card.styled_source_fill_requested.connect(
        lambda shapes_name, spec, fill: fill_requests.append((shapes_name, spec, fill))
    )
    card.set_loaded_bindings(primary_binding=None, styled_bindings=[_styled_shapes_binding(AREA_COLUMN)])

    card.styled_layer_list.fill_checkbox_for(AREA_COLUMN).click()

    assert fill_requests == [("cells", AREA_COLUMN, True)]
    # Only the shapes card has Fill.
    labels_card = _LabelsCardWidget(labels_name="blobs_labels", linked_tables={})
    qtbot.addWidget(labels_card)
    assert not hasattr(labels_card, "styled_source_fill_requested")

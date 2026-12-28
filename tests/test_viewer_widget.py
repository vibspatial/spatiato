from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from html import unescape
from types import SimpleNamespace

import anndata as ad
import dask
import dask.array as da
import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from _choice_input import choose
from _napari_fakes import ActiveLayerSelection, EventEmitter
from matplotlib.colors import to_rgba
from napari.components import ViewerModel
from napari.layers import Image, Labels, Points, Shapes
from napari.utils._proxies import PublicOnlyProxy
from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import QComboBox, QCompleter, QLabel
from shapely.geometry import LineString, Point, Polygon
from spatialdata import SpatialData
from spatialdata.models import ShapesModel, TableModel
from spatialdata.transformations import Identity

import spatiato._app_state as app_state_module
import spatiato.widgets.common.overlay_color_button as overlay_color_button_module
import spatiato.widgets.viewer.widget as viewer_widget_module
from spatiato._app_state import (
    OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
    SPATIAL_QUERY_ANNOTATION_SOURCE,
    PrimaryShapesLayerRemovalRequest,
    ShapesElementReloadedEvent,
    ShapesElementWrittenEvent,
    TableChangeKind,
    TableStateChangedEvent,
)
from spatiato._points_value_index import PointsValueSelection, PointsValueTable
from spatiato.core._color_source import ShapeColumnColorSourceSpec, TableColorSourceSpec
from spatiato.core.persistence import TableComponentPath
from spatiato.viewer.adapter import ImageLayerBinding, PointsLayerIdentity
from spatiato.viewer.shapes_styling import SHAPES_FACE_ALPHA
from spatiato.widgets.common.inputs import SearchableChoiceInput
from spatiato.widgets.common.labels import _ElidedLabel
from spatiato.widgets.common.overlay_color_button import OverlayColorButton
from spatiato.widgets.common.scroll_area import _ScrollBarSpaceReserver
from spatiato.widgets.common.segmented_control import SegmentedControl
from spatiato.widgets.common.status_card import STATUS_CARD_PALETTE
from spatiato.widgets.common.theme import WIDGET_MIN_WIDTH
from spatiato.widgets.viewer._table_color_sources import LinkedTableColorSources
from spatiato.widgets.viewer.disclosure import _CollapsibleSectionWidget, _ElidedToolButton
from spatiato.widgets.viewer.image_widget import _ImageCardWidget
from spatiato.widgets.viewer.points_controller import PointsController, PointsLoadRequest
from spatiato.widgets.viewer.tiled_points_controller import TiledPointsController
from spatiato.widgets.viewer.widget import ViewerWidget


def _table_event(
    sdata: object,
    *paths: TableComponentPath,
    table_name: str = "table",
    source: str = "test",
    change_kind: TableChangeKind = "updated",
    regions: tuple[str, ...] = (),
) -> TableStateChangedEvent:
    return TableStateChangedEvent(
        sdata=sdata,
        table_name=table_name,
        paths=frozenset(paths),
        regions=regions,
        change_kind=change_kind,
        source=source,
    )


class DummyLayers(list):
    def __init__(self) -> None:
        super().__init__()
        self.selection = ActiveLayerSelection()
        self.events = SimpleNamespace(
            inserted=EventEmitter(),
            removed=EventEmitter(),
            reordered=EventEmitter(),
        )

    def insert(self, index: int, layer: object) -> None:
        # Napari's layer list emits `inserted`; `list.insert` emits nothing.
        super().insert(index, layer)
        self.events.inserted.emit(layer)


class DummyViewer:
    def __init__(self) -> None:
        self.layers = DummyLayers()

    def add_layer(self, layer: object) -> object:
        self.layers.append(layer)
        self.layers.events.inserted.emit(layer)
        return layer


_FEEDBACK_BACKGROUND_BY_KIND = {kind: palette["background"] for kind, palette in STATUS_CARD_PALETTE.items()}


def _assert_action_feedback_card(widget: ViewerWidget, *, title: str, kind: str) -> None:
    assert title in widget.global_action_feedback_label.text()
    assert f"background-color: {_FEEDBACK_BACKGROUND_BY_KIND[kind]}" in widget.global_action_feedback_label.styleSheet()
    assert not widget.global_action_feedback_label.isHidden()


def _label_text(label) -> str:
    return unescape(label.text())


def _tooltip_text(label) -> str:
    return unescape(label.toolTip()).replace("&#8203;", "").replace("\u200b", "")


def _patch_coordinate_system_names(monkeypatch, coordinate_systems: list[str]) -> None:
    monkeypatch.setattr(
        viewer_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: list(coordinate_systems),
    )
    monkeypatch.setattr(
        app_state_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: list(coordinate_systems),
    )


def _combo_texts(combo: QComboBox) -> list[str]:
    return [combo.itemText(index) for index in range(combo.count())]


def _color_source_kinds(card: object) -> list[str | None]:
    """Return the source kind of each "Color source" entry; `None` for a placeholder such as "No color sources"."""
    combo = card.color_source_kind_combo
    source_kinds: list[str | None] = []
    for index in range(combo.count()):
        kind_entry = combo.itemData(index)
        source_kinds.append(None if kind_entry is None else kind_entry.source_kind)
    return source_kinds


def _select_color_source_kind(card: object, source_kind: str) -> None:
    """Select the first "Color source" entry of `source_kind`."""
    source_kinds = _color_source_kinds(card)
    assert source_kind in source_kinds
    card.color_source_kind_combo.setCurrentIndex(source_kinds.index(source_kind))


def _patch_linked_tables(
    monkeypatch,
    sources_for_table: Callable[[str], list[TableColorSourceSpec]] | None = None,
    var_layers_by_table: dict[str, tuple[str | None, ...]] | None = None,
) -> None:
    """Give each linked table of a fake SpatialData its color sources; its vars read only `X`, unless given."""

    def from_table(sdata: object, table_name: str) -> LinkedTableColorSources:
        sources = [] if sources_for_table is None else sources_for_table(table_name)
        return LinkedTableColorSources(
            table_name=table_name,
            obs_sources=tuple(source for source in sources if source.source_kind == "obs_column"),
            var_names=tuple(source.value_key for source in sources if source.source_kind == "var"),
            var_layers=(var_layers_by_table or {}).get(table_name, (None,)),
        )

    monkeypatch.setattr(LinkedTableColorSources, "from_table", staticmethod(from_table))


def _patch_viewer_widget_labels_tables(
    monkeypatch,
    *,
    labels_names: list[str],
    table_names_by_label: dict[str, list[str]],
    color_sources_by_table: dict[str, list[TableColorSourceSpec]] | None = None,
) -> None:
    _patch_linked_tables(monkeypatch, lambda table_name: list((color_sources_by_table or {}).get(table_name, [])))
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_shapes_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_points_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_labels_in_coordinate_system",
        lambda sdata, coordinate_system: list(labels_names),
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: list(table_names_by_label.get(labels_name, [])),
    )


def _make_shapes_sdata(geodataframe: gpd.GeoDataFrame, shapes_name: str = "cells") -> SimpleNamespace:
    shapes = ShapesModel.parse(geodataframe, transformations={"global": Identity()})
    return SimpleNamespace(shapes={shapes_name: shapes}, tables={})


def _points_dataframe(data: dict[str, object]) -> dd.DataFrame:
    with dask.config.set({"dataframe.convert-string": False}):
        return dd.from_pandas(pd.DataFrame(data), npartitions=1)


def _make_points_sdata(points_name: str = "transcripts") -> SimpleNamespace:
    return SimpleNamespace(
        points={
            points_name: _points_dataframe(
                {
                    "x": [0.0, 1.0, 2.0],
                    "y": [3.0, 4.0, 5.0],
                    "gene": ["AAMP", "AXL", "MALAT1"],
                    "target": ["T1", "T2", "T3"],
                    "score": [0.1, 0.2, 0.3],
                }
            )
        }
    )


def _make_colorable_shapes_sdata(
    *,
    shapes_name: str = "cells",
    cell_type_colors: list[str] | None = None,
    duplicate_index: bool = False,
    include_unsupported_geometry: bool = False,
) -> SimpleNamespace:
    geometries = [
        Polygon([(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]),
        Polygon([(5, 0), (9, 0), (9, 4), (5, 4), (5, 0)]),
    ]
    if include_unsupported_geometry:
        geometries[1] = LineString([(5, 0), (9, 4)])

    data: dict[str, object] = {
        "cell_type": pd.Categorical(["T", "B"], categories=["T", "B"]),
        "score": [0.0, 1.0],
        "free_text": ["alpha", "beta"],
    }
    if cell_type_colors is not None:
        data["cell_type_colors"] = cell_type_colors

    index = ["cell_1", "cell_1"] if duplicate_index else ["cell_1", "cell_2"]
    geodataframe = gpd.GeoDataFrame(data, geometry=geometries, index=index)
    return _make_shapes_sdata(geodataframe, shapes_name=shapes_name)


def _add_color_source(card: object, source_kind: str, value_text: str) -> None:
    """Type `value_text` in a labels or shapes card's search field for `source_kind` and press Enter."""
    _select_color_source_kind(card, source_kind)
    card.color_source_value_input.setText(value_text)
    card.color_source_value_input.returnPressed.emit()


def _add_shape_column(card: object, value_key: str) -> None:
    """Add the styled layer of one of a shapes element's own columns through its card."""
    _add_color_source(card, "shape_column", value_key)


def _row_labels(rows: list[object]) -> list[str]:
    """Return the full labels of layer rows; the shown text is elided in a narrow widget."""
    return [row.display_label for row in rows]


def _add_cell_type_column(sdata: SpatialData, *, colors: list[str] | None = None) -> None:
    table = sdata["table"]
    table.obs["cell_type"] = ["odd" if instance_id % 2 else "even" for instance_id in table.obs["instance_id"]]
    table.obs["cell_type"] = table.obs["cell_type"].astype("category")
    if colors is not None:
        table.uns["cell_type_colors"] = colors


def _make_points_load_request(sdata: object) -> PointsLoadRequest:
    value_table = PointsValueTable(
        values=pd.DataFrame(
            {
                "value_id": pd.Series([0], dtype="uint32"),
                "value": ["AAMP"],
                "n_points": pd.Series([2], dtype="uint64"),
            }
        ),
        index_column="gene",
        total_count=2,
    )
    selection = PointsValueSelection(
        coordinates=np.asarray([[3.0, 0.0], [4.0, 1.0]], dtype="float32"),
        features=pd.DataFrame(
            {
                "gene": pd.Categorical(["AAMP", "AAMP"], categories=["AAMP"]),
                "value_id": pd.Series([0, 0], dtype="uint32"),
            }
        ),
        index_column="gene",
        selected_values=("AAMP",),
        selected_value_ids=(0,),
        selection_mode="values",
        total_count=2,
        render_point_budget=100_000,
        is_sampled=False,
        warning=None,
    )
    return PointsLoadRequest(
        identity=PointsLayerIdentity(
            sdata=sdata,
            points_name="transcripts",
            coordinate_system="global",
            index_column="gene",
        ),
        selection=selection,
        value_table=value_table,
    )


@pytest.fixture(autouse=True)
def _disable_experimental_tiled_points_by_default(monkeypatch) -> None:
    monkeypatch.delenv(viewer_widget_module._EXPERIMENTAL_TILED_POINTS_ENV, raising=False)


def test_viewer_widget_can_be_instantiated(qtbot) -> None:
    widget = ViewerWidget()

    qtbot.addWidget(widget)

    assert widget is not None
    assert widget.findChild(QLabel, "viewer_widget_header_logo") is not None
    # The page keeps one width whether or not it scrolls.
    assert widget.scroll_area.findChild(_ScrollBarSpaceReserver) is not None
    assert widget.app_state.sdata is None
    assert not widget.empty_state_label.isHidden()
    assert "No SpatialData Loaded" in _label_text(widget.summary_label)
    assert "No SpatialData loaded." in _label_text(widget.summary_label)
    assert widget.coordinate_system_input.choices() == ()
    assert not widget.coordinate_system_input.isEnabled()
    assert isinstance(widget.coordinate_system_input, SearchableChoiceInput)
    assert widget.image_cards == []
    assert widget.labels_cards == []
    assert widget.shape_cards == []
    assert widget.points_visualization_backend == "in-memory"
    assert isinstance(widget._points_controller, PointsController)


def test_viewer_widget_tiled_points_backend_is_opt_in(qtbot, monkeypatch) -> None:
    monkeypatch.setenv(viewer_widget_module._EXPERIMENTAL_TILED_POINTS_ENV, "1")

    widget = ViewerWidget()
    qtbot.addWidget(widget)

    assert widget.points_visualization_backend == "tiled-cache"
    assert isinstance(widget._points_controller, TiledPointsController)


def test_viewer_widget_explicit_points_backend_overrides_environment(qtbot, monkeypatch) -> None:
    monkeypatch.setenv(viewer_widget_module._EXPERIMENTAL_TILED_POINTS_ENV, "true")

    widget = ViewerWidget(experimental_tiled_points=False)
    qtbot.addWidget(widget)

    assert widget.points_visualization_backend == "in-memory"
    assert isinstance(widget._points_controller, PointsController)


def test_elided_label_only_shows_tooltip_when_text_is_truncated(qtbot, monkeypatch) -> None:
    label = _ElidedLabel("blobs_multiscale_image")

    qtbot.addWidget(label)

    class _FakeRect:
        def __init__(self, width: int) -> None:
            self._width = width

        def width(self) -> int:
            return self._width

    class _FakeFontMetrics:
        def elidedText(self, text: str, mode: object, width: int) -> str:
            del mode
            return text if width >= len(text) else "blobs_multiscale…"

    monkeypatch.setattr(label, "fontMetrics", lambda: _FakeFontMetrics())
    monkeypatch.setattr(label, "contentsRect", lambda: _FakeRect(400))
    label._update_elided_text()

    assert label.toolTip() == ""

    monkeypatch.setattr(label, "contentsRect", lambda: _FakeRect(10))
    label._update_elided_text()

    tooltip = unescape(label.toolTip()).replace("&#8203;", "").replace("\u200b", "")
    assert "blobs_multiscale_image" in tooltip
    assert "..." in label.text() or "\u2026" in label.text()


def test_elided_tool_button_only_shows_tooltip_when_text_is_truncated(qtbot, monkeypatch) -> None:
    button = _ElidedToolButton("blobs_image_long_name_blobs_image_long_name")

    qtbot.addWidget(button)

    class _FakeRect:
        def __init__(self, width: int) -> None:
            self._width = width

        def width(self) -> int:
            return self._width

    class _FakeFontMetrics:
        def elidedText(self, text: str, mode: object, width: int) -> str:
            del mode
            return text if width >= len(text) else "blobs_image..."

    monkeypatch.setattr(button, "fontMetrics", lambda: _FakeFontMetrics())
    monkeypatch.setattr(button, "contentsRect", lambda: _FakeRect(400))
    button.refresh_elision()

    assert button.toolTip() == ""

    monkeypatch.setattr(button, "contentsRect", lambda: _FakeRect(20))
    button.refresh_elision()

    tooltip = unescape(button.toolTip()).replace("&#8203;", "").replace("\u200b", "")
    assert "blobs_image_long_name_blobs_image_long_name" in tooltip
    assert "collapsed" not in tooltip
    assert "..." in button.text() or "\u2026" in button.text()


def test_elided_label_elides_again_when_its_font_grows(qtbot) -> None:
    label = _ElidedLabel("blobs_multiscale_image")
    qtbot.addWidget(label)
    label.setFixedWidth(label.fontMetrics().horizontalAdvance("blobs_multiscale_image") + 8)
    label.show()
    assert label.text() == "blobs_multiscale_image"

    # As when napari's font size setting grows: the width stays, the font changes.
    font = label.font()
    font.setPointSizeF(font.pointSizeF() * 2)
    label.setFont(font)

    assert "\u2026" in label.text()
    assert label.toolTip() != ""


def test_elided_tool_button_elides_again_when_its_font_grows(qtbot) -> None:
    button = _ElidedToolButton("blobs_image")
    qtbot.addWidget(button)
    # The button leaves 42 px of its width for the chevron and the padding.
    button.setFixedWidth(button.fontMetrics().horizontalAdvance("blobs_image") + 42 + 8)
    button.show()
    assert button.text() == "blobs_image"

    font = button.font()
    font.setPointSizeF(font.pointSizeF() * 2)
    button.setFont(font)

    assert "\u2026" in button.text()
    assert button.toolTip() != ""


def test_viewer_disclosure_toggle_uses_compact_metrics(qtbot) -> None:
    section = _CollapsibleSectionWidget(
        title="Images",
        object_name="test_viewer_section",
        toggle_object_name="test_viewer_section_toggle",
    )

    qtbot.addWidget(section)

    assert "min-height: 22px" in section.toggle_button.styleSheet()
    assert "padding: 3px 8px" in section.toggle_button.styleSheet()


def test_overlay_color_button_uses_color_dialog_selection(qtbot, monkeypatch) -> None:
    button = OverlayColorButton("#00FFFF")
    selected_colors: list[str] = []

    qtbot.addWidget(button)
    button.color_selected.connect(selected_colors.append)

    monkeypatch.setattr(
        overlay_color_button_module.QColorDialog,
        "getColor",
        lambda *args, **kwargs: QColor("#123456"),
    )

    button.choose_color()

    assert button.current_color == "#123456"
    assert "background: #123456" in button.styleSheet()
    assert "Current color" in button.toolTip()
    assert selected_colors == ["#123456"]


def test_overlay_color_button_programmatic_gradient_is_silent_and_keeps_picker_seed(
    qtbot,
) -> None:
    button = OverlayColorButton("#00FFFF")
    selected_colors: list[str] = []

    qtbot.addWidget(button)
    button.color_selected.connect(selected_colors.append)

    button.set_colormap_preview(
        "viridis",
        ("#440154", "#31688E", "#35B779", "#FDE725"),
    )

    assert button.current_color == "#00FFFF"
    assert button.gradient_name == "viridis"
    assert "qlineargradient" in button.styleSheet()
    assert "viridis" in _tooltip_text(button)
    assert "viridis" in button.accessibleName()
    assert selected_colors == []


def test_image_card_reconstructs_overlay_row_for_replacement_binding(
    qtbot,
) -> None:
    first_layer = Image(np.zeros((8, 8)), colormap="#00FFFF")
    second_layer = Image(np.zeros((8, 8)), colormap="#FF00FF")
    stable_layer = Image(np.zeros((8, 8)), colormap="#FFFF00")
    first_binding = ImageLayerBinding(
        layer=first_layer,
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=0,
        channel_name="DAPI",
    )
    second_binding = ImageLayerBinding(
        layer=second_layer,
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=0,
        channel_name="DAPI",
    )
    stable_binding = ImageLayerBinding(
        layer=stable_layer,
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=1,
        channel_name="CD3",
    )
    card = _ImageCardWidget(
        image_name="image",
        channel_names=["DAPI", "CD3"],
    )

    qtbot.addWidget(card)
    card.set_loaded_image_bindings(
        stack_binding=None,
        overlay_bindings=[first_binding, stable_binding],
    )
    first_row, stable_row = card.overlay_rows

    assert first_row.visibility_button.isChecked()
    assert first_row.color_button.current_color == "#00FFFF"

    card.set_loaded_image_bindings(
        stack_binding=None,
        overlay_bindings=[first_binding, stable_binding],
    )

    current_rows = card.overlay_rows
    assert current_rows[0] is first_row
    assert current_rows[1] is stable_row

    card.set_loaded_image_bindings(
        stack_binding=None,
        overlay_bindings=[second_binding, stable_binding],
    )
    second_row, current_stable_row = card.overlay_rows

    assert second_row is not first_row
    assert second_row.binding is second_binding
    assert current_stable_row is stable_row
    assert second_row.visibility_button.isChecked()
    assert second_row.color_button.current_color == "#FF00FF"

    stale_visibility_requests: list[tuple[str, int, bool]] = []
    stale_color_requests: list[tuple[str, int, str]] = []
    stale_remove_requests: list[tuple[str, int]] = []
    card.overlay_channel_visibility_requested.connect(
        lambda image_name, channel_index, visible: stale_visibility_requests.append(
            (image_name, channel_index, visible)
        )
    )
    card.overlay_channel_color_requested.connect(
        lambda image_name, channel_index, color: stale_color_requests.append((image_name, channel_index, color))
    )
    card.overlay_channel_remove_requested.connect(
        lambda image_name, channel_index: stale_remove_requests.append((image_name, channel_index))
    )
    first_row.visibility_change_requested.emit(False)
    first_row.color_change_requested.emit("#123456")
    first_row.remove_requested.emit()

    assert stale_visibility_requests == []
    assert stale_color_requests == []
    assert stale_remove_requests == []

    first_layer.visible = False
    first_layer.colormap = "#123456"

    assert second_row.visibility_button.isChecked()
    assert second_row.color_button.current_color == "#FF00FF"

    second_layer.visible = False
    second_layer.colormap = "viridis"

    assert not second_row.visibility_button.isChecked()
    assert second_row.color_button.gradient_name == "viridis"

    card.dispose()
    second_layer.visible = True
    second_layer.colormap = "#ABCDEF"

    assert not second_row.visibility_button.isChecked()
    assert second_row.color_button.gradient_name == "viridis"


def _overlay_binding(channel_index: int, channel_name: str) -> ImageLayerBinding:
    return ImageLayerBinding(
        layer=Image(np.zeros((8, 8))),
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=channel_index,
        channel_name=channel_name,
    )


def test_image_card_forwards_row_clicks_and_highlights_the_row_of_the_active_layer(qtbot) -> None:
    dapi = _overlay_binding(0, "DAPI")
    cd3 = _overlay_binding(1, "CD3")
    stack = ImageLayerBinding(
        layer=Image(np.zeros((2, 8, 8))),
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="stack",
    )
    card = _ImageCardWidget(image_name="image", channel_names=["DAPI", "CD3"])
    qtbot.addWidget(card)
    activations: list[ImageLayerBinding] = []
    card.layer_activation_requested.connect(activations.append)
    card.set_active_layer(cd3.layer)

    card.set_loaded_image_bindings(stack_binding=None, overlay_bindings=[dapi, cd3])
    dapi_row, cd3_row = card.overlay_rows

    assert [row.is_active for row in card.overlay_rows] == [False, True]

    dapi_row.activation_requested.emit()
    card.set_active_layer(dapi.layer)

    assert activations == [dapi]
    assert [row.is_active for row in card.overlay_rows] == [True, False]

    # The Stack row replaces the channel rows; a click on a removed row is dropped.
    card.set_active_layer(stack.layer)
    card.set_loaded_image_bindings(stack_binding=stack, overlay_bindings=())
    dapi_row.activation_requested.emit()
    card.stack_row.activation_requested.emit()

    assert card.stack_row.is_active
    assert activations == [dapi, stack]


def test_image_card_reconciles_membership_atomically_and_tracks_appearances(qtbot) -> None:
    overlay_layer = Image(np.zeros((8, 8)), colormap="#00FFFF")
    overlay_binding = ImageLayerBinding(
        layer=overlay_layer,
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=0,
        channel_name="DAPI",
    )
    stack_binding = ImageLayerBinding(
        layer=Image(np.zeros((2, 8, 8))),
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="stack",
    )
    card = _ImageCardWidget(
        image_name="image",
        channel_names=["DAPI"],
    )
    qtbot.addWidget(card)

    card.set_loaded_image_bindings(
        stack_binding=None,
        overlay_bindings=[overlay_binding],
    )
    overlay_row = card.overlay_rows[0]
    assert card.overlay_toggle.isChecked()

    with pytest.raises(ValueError, match="stack binding"):
        card.set_loaded_image_bindings(
            stack_binding=overlay_binding,
            overlay_bindings=(),
        )
    with pytest.raises(ValueError, match="Every overlay binding"):
        card.set_loaded_image_bindings(
            stack_binding=None,
            overlay_bindings=[stack_binding],
        )
    with pytest.raises(ValueError, match="both stack and overlay"):
        card.set_loaded_image_bindings(
            stack_binding=stack_binding,
            overlay_bindings=[overlay_binding],
        )

    assert card.loaded_stack_binding is None
    assert card.overlay_rows == [overlay_row]

    card.set_loaded_image_bindings(
        stack_binding=None,
        overlay_bindings=(),
    )
    assert card.overlay_toggle.isChecked()

    card.set_loaded_image_bindings(
        stack_binding=stack_binding,
        overlay_bindings=(),
    )
    assert card.loaded_stack_binding is stack_binding
    assert card.stack_toggle.isChecked()

    first_stack_row = card.stack_row
    assert first_stack_row is not None
    replacement_stack_binding = ImageLayerBinding(
        layer=Image(np.zeros((2, 8, 8))),
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="stack",
    )
    stale_stack_requests: list[tuple[str, bool]] = []
    card.stack_visibility_requested.connect(
        lambda image_name, visible: stale_stack_requests.append((image_name, visible))
    )
    card.set_loaded_image_bindings(
        stack_binding=replacement_stack_binding,
        overlay_bindings=(),
    )

    assert card.stack_row is not first_stack_row
    assert card.loaded_stack_binding is replacement_stack_binding

    first_stack_row.visibility_change_requested.emit(False)

    assert stale_stack_requests == []

    card.set_loaded_image_bindings(
        stack_binding=None,
        overlay_bindings=(),
    )
    assert card.loaded_stack_binding is None
    assert card.stack_toggle.isChecked()


def test_image_card_rejects_bindings_of_another_image_before_changing_rows(qtbot) -> None:
    overlay_binding = ImageLayerBinding(
        layer=Image(np.zeros((8, 8))),
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=0,
        channel_name="DAPI",
    )
    other_overlay_binding = ImageLayerBinding(
        layer=Image(np.zeros((8, 8))),
        element_name="other_image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=1,
        channel_name="CD3",
    )
    other_stack_binding = ImageLayerBinding(
        layer=Image(np.zeros((2, 8, 8))),
        element_name="other_image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="stack",
    )
    card = _ImageCardWidget(image_name="image", channel_names=["DAPI", "CD3"])
    qtbot.addWidget(card)
    card.set_loaded_image_bindings(stack_binding=None, overlay_bindings=[overlay_binding])
    overlay_row = card.overlay_rows[0]

    with pytest.raises(ValueError, match="An overlay binding is not for image `image`"):
        card.set_loaded_image_bindings(
            stack_binding=None,
            overlay_bindings=[overlay_binding, other_overlay_binding],
        )
    with pytest.raises(ValueError, match="The stack binding is not for image `image`"):
        card.set_loaded_image_bindings(stack_binding=other_stack_binding, overlay_bindings=())

    assert card.loaded_stack_binding is None
    assert card.overlay_rows == [overlay_row]


def test_viewer_widget_refreshes_cards_when_shared_sdata_changes(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    assert widget.app_state.sdata is sdata_blobs
    assert widget.empty_state_label.isHidden()
    assert widget.coordinate_system_input.choices() == ("global",)
    assert len(widget.image_cards) == 2
    assert len(widget.labels_cards) == 2
    assert len(widget.shape_cards) == 3
    assert [card.image_name for card in widget.image_cards] == ["blobs_image", "blobs_multiscale_image"]
    assert [card.labels_name for card in widget.labels_cards] == ["blobs_labels", "blobs_multiscale_labels"]
    assert [card.shapes_name for card in widget.shape_cards] == [
        "blobs_circles",
        "blobs_multipolygons",
        "blobs_polygons",
    ]
    assert widget.image_cards[0].channel_names == ["0", "1", "2"]
    assert widget.image_cards[0].overlay_toggle.text() == "Overlay"
    assert widget.image_cards[0].overlay_toggle.isChecked()
    assert widget.image_cards[0].stack_toggle.text() == "Stack"
    assert not widget.image_cards[0].stack_toggle.isChecked()
    assert widget.image_cards[0].available_channel_names == ("0", "1", "2")
    assert widget.image_cards[0].loaded_overlay_channel_indices == ()
    assert widget.image_cards[0].selected_count_label.text() == "0 channels"
    assert not widget.image_cards[0].no_selected_channels_label.isHidden()
    assert len(widget.image_rows) == 2
    assert len(widget.labels_rows) == 2
    assert len(widget.shape_rows) == 3
    assert widget.images_section_toggle.text() == "Images (2)"
    assert widget.labels_section_toggle.text() == "Labels (2)"
    assert widget.shapes_section_toggle.text() == "Shapes (3)"
    assert not widget.images_group.is_expanded()
    assert not widget.labels_group.is_expanded()
    assert not widget.shapes_group.is_expanded()
    assert widget.image_rows[0].detail_widget.isHidden()
    assert widget.labels_rows[0].detail_widget.isHidden()
    assert widget.shape_rows[0].detail_widget.isHidden()
    assert widget.shape_cards[0].primary_row is None
    assert not widget.shape_cards[0].primary_load_row.isHidden()
    assert widget.shape_cards[0].primary_load_button.isEnabled()
    assert widget.labels_cards[0].linked_table_combo.count() == 1
    assert widget.labels_cards[0].linked_table_combo.itemText(0) == "table"
    assert widget.labels_cards[0].linked_table_combo.sizeAdjustPolicy() == (
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    assert widget.labels_cards[1].linked_table_combo.count() == 1
    assert widget.labels_cards[1].linked_table_combo.itemText(0) == "No linked tables"
    assert not widget.labels_cards[1].linked_table_combo.isEnabled()
    assert "Current View" in _label_text(widget.summary_label)
    assert '"global":' in _label_text(widget.summary_label)
    assert widget.summary_label.toolTip() == ""


def test_viewer_widget_summary_card_shortens_long_coordinate_system(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    coordinate_system = "global_long_coordinate_system_name_" + "x" * 80
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    _patch_coordinate_system_names(monkeypatch, [coordinate_system])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_shapes_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_points_in_coordinate_system", lambda sdata, coordinate_system: [])

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    summary = _label_text(widget.summary_label)
    assert "Current View" in summary
    assert coordinate_system not in summary
    assert "…" in summary
    assert "0 image element(s)" in summary
    tooltip = _tooltip_text(widget.summary_label)
    assert coordinate_system in tooltip
    assert 'In coordinate system "' in tooltip


def _patch_points_only_sdata(monkeypatch) -> None:
    """Make the Viewer widget see one points element, `transcripts`, and no other element."""
    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_shapes_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module, "_get_points_in_coordinate_system", lambda sdata, coordinate_system: ["transcripts"]
    )


def _record_points_value_loading(monkeypatch, widget: ViewerWidget) -> list[str]:
    """Record each points value load of `widget`; a recorded load leaves the values ready."""
    loads: list[str] = []
    value_source = object()

    def record_value_loading() -> bool:
        loads.append(widget.points_widget.selected_points_name())
        return True

    monkeypatch.setattr(widget._points_controller, "load_value_source", record_value_loading)
    monkeypatch.setattr(
        PointsController,
        "current_value_source",
        property(lambda controller: value_source if loads else None),
    )
    return loads


def test_viewer_widget_points_section_loads_values_only_when_opened(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = _make_points_sdata()

    qtbot.addWidget(widget)
    _patch_points_only_sdata(monkeypatch)
    loads = _record_points_value_loading(monkeypatch, widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    assert widget.points_section_toggle.text() == "Points (1)"
    assert widget.points_empty_label.isHidden()
    assert not widget.points_widget.isHidden()
    assert widget.points_widget.selected_points_name() == "transcripts"
    assert widget.points_widget.selected_index_column() == "gene"
    assert [
        widget.points_widget.index_column_combo.itemText(index)
        for index in range(widget.points_widget.index_column_combo.count())
    ] == ["gene", "target"]
    assert not widget.points_group.is_expanded()
    assert loads == []

    widget.points_section_toggle.click()

    assert loads == ["transcripts"]

    widget.points_section_toggle.click()
    widget.points_section_toggle.click()

    assert loads == ["transcripts"]


def test_viewer_widget_open_points_section_loads_values_with_the_spatialdata_object(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = _make_points_sdata()

    qtbot.addWidget(widget)
    _patch_points_only_sdata(monkeypatch)
    loads = _record_points_value_loading(monkeypatch, widget)
    widget.points_section_toggle.click()

    assert loads == []

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    assert loads == ["transcripts"]


def test_viewer_widget_opt_in_tiled_points_starts_cache_descriptor_loading(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer, experimental_tiled_points=True)
    fake_sdata = _make_points_sdata()
    bound_sources: list[tuple[object, str | None, str | None, str | None]] = []

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_shapes_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module, "_get_points_in_coordinate_system", lambda sdata, coordinate_system: ["transcripts"]
    )

    def record_binding(sdata, points_name, coordinate_system, value_column) -> bool:
        bound_sources.append((sdata, points_name, coordinate_system, value_column))
        return True

    monkeypatch.setattr(widget._points_controller, "bind_source", record_binding)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    assert bound_sources[-1] == (fake_sdata, "transcripts", "global", "gene")


def test_viewer_widget_points_add_update_request_calls_controller(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    recorded_requests: list[tuple[object, int]] = []

    qtbot.addWidget(widget)

    monkeypatch.setattr(
        widget._points_controller,
        "load_selection",
        lambda values, *, render_point_budget, random_state=42: (
            recorded_requests.append((values, render_point_budget)) or True
        ),
    )
    widget.points_widget.set_points_names(["transcripts"])
    widget.points_widget.set_index_columns(["gene"])
    widget.points_widget.set_value_source(
        SimpleNamespace(value_table=SimpleNamespace(values=pd.DataFrame({"value": ["AAMP", "AXL"]})))
    )
    widget.points_widget.render_controller_state(
        SimpleNamespace(
            can_load_values=True,
            can_visualize=True,
            is_loading=False,
            is_loading_values=False,
            status_message="Points: ready.",
            status_kind="success",
        )
    )
    widget.points_widget.value_input.setText("AAMP")
    widget.points_widget.add_value_button.click()
    widget.points_widget.value_input.setText("AXL")
    widget.points_widget.add_value_button.click()
    widget.points_widget.render_point_budget_input.setText("50_000")

    widget.points_widget.add_update_button.click()

    assert recorded_requests == [(("AAMP", "AXL"), 50_000)]


def test_viewer_widget_opt_in_tiled_points_add_update_calls_cache_controller(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer, experimental_tiled_points=True)
    recorded_requests: list[tuple[object, int]] = []

    qtbot.addWidget(widget)

    monkeypatch.setattr(
        widget._points_controller,
        "apply_selection",
        lambda values, *, render_point_budget: recorded_requests.append((values, render_point_budget)) or True,
    )
    widget.points_widget.set_points_names(["transcripts"])
    widget.points_widget.set_index_columns(["gene"])
    widget.points_widget.set_value_source(
        SimpleNamespace(value_table=SimpleNamespace(values=pd.DataFrame({"value": ["AAMP", "AXL"]})))
    )
    widget.points_widget.render_controller_state(
        SimpleNamespace(
            can_load_values=True,
            can_visualize=True,
            is_loading=False,
            is_loading_values=False,
            status_message="Points: ready.",
            status_kind="success",
        )
    )
    widget.points_widget.value_input.setText("AAMP")
    widget.points_widget.add_value_button.click()
    widget.points_widget.value_input.setText("AXL")
    widget.points_widget.add_value_button.click()
    widget.points_widget.render_point_budget_input.setText("50_000")

    widget.points_widget.add_update_button.click()

    assert recorded_requests == [(("AAMP", "AXL"), 50_000)]


def test_viewer_widget_on_points_loaded_applies_layer_and_status(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    load_request = _make_points_load_request(fake_sdata)

    qtbot.addWidget(widget)

    widget._on_points_loaded(load_request)

    assert len(viewer.layers) == 1
    layer = viewer.layers[0]
    assert layer.name == "transcripts: gene=AAMP"
    assert viewer.layers.selection.active is layer
    assert "Points Layer Created" in widget.global_action_feedback_label.text()
    assert "2 point" in widget.global_action_feedback_label.text()
    assert not widget.global_action_feedback_label.isHidden()


def test_viewer_widget_opt_in_cache_values_populate_existing_points_panel(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer, experimental_tiled_points=True)

    qtbot.addWidget(widget)

    widget._on_points_values_loaded(("AAMP", "AXL"))

    assert widget.points_widget._value_completer_model.stringList() == ["AAMP", "AXL"]
    assert len(viewer.layers) == 0


def test_viewer_widget_progressive_disclosure_expands_sections_and_elements(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_image_row = widget.image_rows[0]
    second_image_row = widget.image_rows[1]
    first_labels_row = widget.labels_rows[0]
    first_shape_row = widget.shape_rows[0]

    assert widget.images_group.content_widget.isHidden()
    assert widget.labels_group.content_widget.isHidden()
    assert widget.shapes_group.content_widget.isHidden()
    assert first_image_row.detail_widget.isHidden()
    assert first_labels_row.detail_widget.isHidden()
    assert first_shape_row.detail_widget.isHidden()
    assert widget.images_section_toggle.arrowType() == Qt.ArrowType.NoArrow
    assert not widget.images_section_toggle.icon().isNull()

    widget.images_section_toggle.click()

    assert widget.images_group.is_expanded()
    assert not widget.images_group.content_widget.isHidden()
    assert first_image_row.detail_widget.isHidden()

    first_image_row.toggle_button.click()

    assert first_image_row.is_expanded()
    assert not first_image_row.detail_widget.isHidden()
    assert widget.image_cards[0].overlay_toggle.isChecked()

    second_image_row.toggle_button.click()

    assert first_image_row.is_expanded()
    assert not first_image_row.detail_widget.isHidden()
    assert second_image_row.is_expanded()
    assert not second_image_row.detail_widget.isHidden()

    widget.labels_section_toggle.click()
    first_labels_row.toggle_button.click()

    assert widget.labels_group.is_expanded()
    assert first_labels_row.is_expanded()
    assert not first_labels_row.detail_widget.isHidden()
    assert widget.labels_cards[0].linked_table_combo.currentText() == "table"

    widget.shapes_section_toggle.click()
    first_shape_row.toggle_button.click()

    assert widget.shapes_group.is_expanded()
    assert first_shape_row.is_expanded()
    assert not first_shape_row.detail_widget.isHidden()
    assert widget.shape_cards[0].primary_load_button.isEnabled()


def test_viewer_widget_expanded_detail_panels_fit_current_minimum_width(qtbot, monkeypatch, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    monkeypatch.setattr(widget._points_controller, "load_value_source", lambda: None)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    scrollbar_width = widget.scroll_area.verticalScrollBar().sizeHint().width()
    content_margins = widget.content_layout.contentsMargins()
    content_width = WIDGET_MIN_WIDTH - scrollbar_width - content_margins.left() - content_margins.right()

    for group, element_list, row, card in (
        (widget.images_group, widget.images_section, widget.image_rows[0], widget.image_cards[0]),
        (widget.labels_group, widget.labels_section, widget.labels_rows[0], widget.labels_cards[0]),
        (widget.shapes_group, widget.shapes_section, widget.shape_rows[0], widget.shape_cards[0]),
    ):
        # A card shows in its row, inside the section's element list.
        available_detail_width = content_width
        for layout in (group.layout(), element_list.rows_layout, row.layout()):
            margins = layout.contentsMargins()
            available_detail_width -= margins.left() + margins.right()

        assert card.minimumSizeHint().width() <= available_detail_width
        assert card.sizeHint().width() <= available_detail_width

    points_group_margins = widget.points_group.layout().contentsMargins()
    available_points_width = content_width - points_group_margins.left() - points_group_margins.right()

    assert widget.points_widget.minimumSizeHint().width() <= available_points_width
    assert widget.points_widget.sizeHint().width() <= available_points_width


def test_viewer_widget_progressive_disclosure_actions_still_load_layers(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    widget.images_section_toggle.click()
    widget.image_rows[0].toggle_button.click()
    widget.image_cards[0].stack_toggle.setChecked(True)
    widget.image_cards[0].stack_load_button.click()

    assert len(viewer.layers) == 1
    assert viewer.layers[0].name == "blobs_image"

    widget.labels_section_toggle.click()
    widget.labels_rows[0].toggle_button.click()
    widget.labels_cards[0].primary_load_button.click()

    assert len(viewer.layers) == 2
    assert viewer.layers[1].name == "blobs_labels"

    widget.shapes_section_toggle.click()
    widget.shape_rows[0].toggle_button.click()
    widget.shape_cards[0].primary_load_button.click()

    assert len(viewer.layers) == 3
    assert viewer.layers[2].name == "blobs_circles"


def test_viewer_widget_shapes_empty_state_appears_when_no_shapes(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_shapes_in_coordinate_system", lambda sdata, coordinate_system: [])

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    assert widget.shapes_section_toggle.text() == "Shapes (0)"
    assert not widget.shapes_empty_label.isHidden()
    assert widget.shapes_section.isHidden()
    assert widget.shape_cards == []
    assert widget.shape_rows == []


def test_viewer_widget_preserves_expanded_shape_rows_across_refreshes(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    widget.shapes_section_toggle.click()
    widget.shape_rows[0].toggle_button.click()
    expanded_shapes_name = widget.shape_cards[0].shapes_name

    widget.refresh_from_sdata(sdata_blobs)

    refreshed_row = widget.shape_rows[0]
    refreshed_card = widget.shape_cards[0]
    assert refreshed_card.shapes_name == expanded_shapes_name
    assert refreshed_row.is_expanded()
    assert not refreshed_row.detail_widget.isHidden()


def test_viewer_widget_labels_cards_expose_table_driven_coloring_controls(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]
    second_card = widget.labels_cards[1]

    assert not hasattr(first_card, "add_update_button")
    assert not hasattr(first_card, "action_hint_label")
    assert not first_card.primary_load_row.isHidden()
    assert first_card.primary_row is None
    assert first_card.styled_layer_list.count_label.text() == "0 colored layers"
    assert not first_card.styled_layer_list.empty_label.isHidden()
    assert first_card.styled_layer_list.empty_label.text() == "No colored layers in viewer"
    assert first_card.styled_layer_list.remove_all_button.isHidden()

    # "Observations" is selected first; there is no "No color source" entry.
    assert _combo_texts(first_card.color_source_kind_combo) == ["Observations", "Vars (X)"]
    assert first_card.color_source_kind_combo.isEnabled()
    assert first_card.selected_source_kind == "obs_column"
    assert first_card.color_source_value_label.text() == "Observation"
    assert first_card.color_source_value_input.isEnabled()
    assert first_card.color_source_value_input.text() == ""
    assert first_card.color_source_value_input.placeholderText() == "Search and add obs columns"
    assert first_card.color_source_value_input.completer().model().stringList() == ["instance_id"]
    assert first_card.color_source_value_input.completer().completionMode() == QCompleter.CompletionMode.PopupCompletion
    assert first_card.color_source_value_input.completer().maxVisibleItems() == 10
    assert first_card.selected_color_source is None

    _select_color_source_kind(first_card, "var")
    assert first_card.color_source_value_label.text() == "Var"
    assert first_card.color_source_value_input.isEnabled()
    assert first_card.color_source_value_input.text() == ""
    assert first_card.color_source_value_input.placeholderText() == "Search and add vars"
    assert first_card.color_source_value_input.completer().model().stringList() == [
        "channel_0_sum",
        "channel_1_sum",
        "channel_2_sum",
    ]
    first_card.color_source_value_input.show_completion_popup()
    assert first_card.color_source_value_input.completer().completionPrefix() == ""
    assert first_card.color_source_value_input.completer().completionModel().rowCount() == 3
    first_card.color_source_value_input.completer().popup().hide()
    assert first_card.selected_color_source is None

    first_card.color_source_value_input.setText("channel_1_sum")
    assert first_card.selected_color_source == TableColorSourceSpec(
        table_name="table", source_kind="var", value_key="channel_1_sum"
    )
    # Typing a value loads nothing until it is accepted.
    assert len(viewer.layers) == 0

    assert _combo_texts(second_card.color_source_kind_combo) == ["No color sources"]
    assert not second_card.color_source_kind_combo.isEnabled()
    assert "var" not in _color_source_kinds(second_card)
    assert second_card.selected_source_kind is None
    assert second_card.selected_color_source is None
    assert not second_card.color_source_value_input.isEnabled()
    assert not second_card.primary_load_row.isHidden()


def test_viewer_widget_labels_card_offers_the_vars_of_every_matrix(qtbot, sdata_blobs) -> None:
    table = sdata_blobs["table"]
    table.layers["raw"] = table.X.copy()
    table.layers["counts"] = table.X.copy()
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    assert _combo_texts(card.color_source_kind_combo) == [
        "Observations",
        "Vars (X)",
        "Vars (counts)",
        "Vars (raw)",
    ]

    card.color_source_kind_combo.setCurrentIndex(2)
    assert card.selected_source_kind == "var"
    assert card.selected_kind_entry.var_layer == "counts"
    # Every matrix has the same vars.
    assert card.color_source_value_input.completer().model().stringList() == [
        "channel_0_sum",
        "channel_1_sum",
        "channel_2_sum",
    ]
    card.color_source_value_input.setText("channel_1_sum")
    assert card.selected_color_source == TableColorSourceSpec(
        table_name="table",
        source_kind="var",
        value_key="channel_1_sum",
        var_layer="counts",
    )

    # Choosing another matrix keeps the typed var.
    card.color_source_kind_combo.setCurrentIndex(1)
    assert card.selected_kind_entry.label == "Vars (X)"
    assert card.selected_kind_entry.var_layer is None
    assert card.color_source_value_input.text() == "channel_1_sum"
    assert card.selected_color_source.var_layer is None

    # A refresh of the linked tables keeps the matrix and the var.
    card.color_source_kind_combo.setCurrentIndex(3)
    widget._refresh_cards_linked_tables("table", {})
    assert card.selected_kind_entry.var_layer == "raw"
    assert card.color_source_value_input.text() == "channel_1_sum"
    assert card.selected_color_source.var_layer == "raw"


def test_viewer_widget_labels_card_offers_only_the_layers_of_a_table_without_x(qtbot, sdata_blobs) -> None:
    table = sdata_blobs["table"]
    table.layers["counts"] = table.X.copy()
    table.X = None
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    assert _combo_texts(card.color_source_kind_combo) == ["Observations", "Vars (counts)"]

    _select_color_source_kind(card, "var")
    card.color_source_value_input.setText("channel_0_sum")
    assert card.selected_color_source.var_layer == "counts"


def test_viewer_widget_labels_card_repopulates_color_sources_when_linked_table_changes(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: ["labels"]
    )
    monkeypatch.setattr(
        viewer_widget_module, "get_annotating_table_names", lambda sdata, labels_name: ["table_a", "table_b"]
    )
    _patch_linked_tables(
        monkeypatch,
        lambda table_name: (
            [TableColorSourceSpec(table_name=table_name, source_kind="obs_column", value_key="cell_type")]
            if table_name == "table_a"
            else [TableColorSourceSpec(table_name=table_name, source_kind="var", value_key="GeneA")]
        ),
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    card = widget.labels_cards[0]

    assert _combo_texts(card.color_source_kind_combo) == ["Observations"]
    assert "var" not in _color_source_kinds(card)
    assert card.selected_source_kind == "obs_column"
    assert card.color_source_value_input.isEnabled()
    assert card.color_source_value_input.completer().model().stringList() == ["cell_type"]
    assert card.color_source_value_input.text() == ""
    assert card.color_source_value_input.placeholderText() == "Search and add obs columns"
    assert card.selected_color_source is None

    card.linked_table_combo.setCurrentIndex(1)
    assert _combo_texts(card.color_source_kind_combo) == ["Vars (X)"]
    assert "obs_column" not in _color_source_kinds(card)
    assert card.selected_source_kind == "var"
    assert card.color_source_value_input.isEnabled()
    assert card.color_source_value_input.completer().model().stringList() == ["GeneA"]
    assert card.color_source_value_input.text() == ""
    assert card.color_source_value_input.placeholderText() == "Search and add vars"
    assert card.selected_color_source is None

    card.color_source_value_input.setText("GeneA")
    assert card.selected_color_source == TableColorSourceSpec(
        table_name="table_b", source_kind="var", value_key="GeneA"
    )


def test_viewer_widget_ignores_non_feature_matrix_write_events(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    table_names_by_label = {"labels": ["table"]}

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    _patch_viewer_widget_labels_tables(
        monkeypatch,
        labels_names=["labels"],
        table_names_by_label=table_names_by_label,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    card = widget.labels_cards[0]
    table_names_by_label["labels"] = ["table", "new_table"]

    widget._on_table_state_changed(object())

    assert _combo_texts(card.linked_table_combo) == ["table"]
    assert card.selected_table_name == "table"


def test_viewer_widget_ignores_feature_matrix_writes_for_other_sdata(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    other_sdata = object()
    table_names_by_label = {"labels": ["table"]}

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    _patch_viewer_widget_labels_tables(
        monkeypatch,
        labels_names=["labels"],
        table_names_by_label=table_names_by_label,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    card = widget.labels_cards[0]
    table_names_by_label["labels"] = ["table", "new_table"]

    widget.app_state.record_table_mutation(
        _table_event(
            other_sdata,
            TableComponentPath("obsm", ("features",)),
            table_name="new_table",
            source="feature_extraction",
        )
    )

    assert _combo_texts(card.linked_table_combo) == ["table"]
    assert card.selected_table_name == "table"


def test_viewer_widget_refreshes_labels_card_linked_tables_from_feature_matrix_event(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    table_names_by_label = {"labels": ["table"]}

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    _patch_viewer_widget_labels_tables(
        monkeypatch,
        labels_names=["labels"],
        table_names_by_label=table_names_by_label,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    card = widget.labels_cards[0]
    row = widget.labels_rows[0]
    row.set_expanded(True)
    table_names_by_label["labels"] = ["new_table", "table"]

    widget.app_state.record_table_mutation(
        _table_event(
            fake_sdata,
            TableComponentPath("obsm", ("features",)),
            table_name="new_table",
            source="feature_extraction",
        )
    )

    assert _combo_texts(card.linked_table_combo) == ["new_table", "table"]
    assert card.selected_table_name == "table"
    assert row.is_expanded()
    assert len(viewer.layers) == 0


def test_viewer_widget_selects_first_linked_table_when_event_creates_first_table(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    table_names_by_label = {"labels": []}
    color_sources_by_table: dict[str, list[TableColorSourceSpec]] = {}

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    _patch_viewer_widget_labels_tables(
        monkeypatch,
        labels_names=["labels"],
        table_names_by_label=table_names_by_label,
        color_sources_by_table=color_sources_by_table,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    card = widget.labels_cards[0]
    assert _combo_texts(card.linked_table_combo) == ["No linked tables"]
    assert card.selected_table_name is None
    assert not card.linked_table_combo.isEnabled()
    assert _combo_texts(card.color_source_kind_combo) == ["No color sources"]
    assert not card.color_source_kind_combo.isEnabled()
    assert card.selected_source_kind is None

    table_names_by_label["labels"] = ["new_table"]
    color_sources_by_table["new_table"] = [
        TableColorSourceSpec(
            table_name="new_table",
            source_kind="obs_column",
            value_key="cell_type",
        )
    ]
    widget.app_state.record_table_mutation(
        _table_event(
            fake_sdata,
            TableComponentPath("obsm", ("features",)),
            table_name="new_table",
            source="feature_extraction",
        )
    )

    assert _combo_texts(card.linked_table_combo) == ["new_table"]
    assert card.linked_table_combo.isEnabled()
    assert card.selected_table_name == "new_table"
    assert _combo_texts(card.color_source_kind_combo) == ["Observations"]
    assert card.color_source_kind_combo.isEnabled()
    assert card.selected_source_kind == "obs_column"
    assert len(viewer.layers) == 0


def test_viewer_widget_preserves_labels_card_color_source_selection_after_event(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    table_names_by_label = {"labels": ["table"]}
    color_sources_by_table = {
        "table": [
            TableColorSourceSpec(
                table_name="table",
                source_kind="obs_column",
                value_key="cell_type",
            )
        ]
    }

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    _patch_viewer_widget_labels_tables(
        monkeypatch,
        labels_names=["labels"],
        table_names_by_label=table_names_by_label,
        color_sources_by_table=color_sources_by_table,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    card = widget.labels_cards[0]
    _select_color_source_kind(card, "obs_column")
    card.color_source_value_input.setText("cell_type")
    assert card.selected_color_source == color_sources_by_table["table"][0]

    table_names_by_label["labels"] = ["new_table", "table"]
    color_sources_by_table["new_table"] = [
        TableColorSourceSpec(
            table_name="new_table",
            source_kind="obs_column",
            value_key="other_type",
        )
    ]
    widget.app_state.record_table_mutation(
        _table_event(
            fake_sdata,
            TableComponentPath("obsm", ("features",)),
            table_name="new_table",
            source="feature_extraction",
        )
    )

    assert card.selected_table_name == "table"
    assert card.selected_source_kind == "obs_column"
    assert card.selected_color_source == color_sources_by_table["table"][0]
    assert card.color_source_value_input.text() == "cell_type"


def test_viewer_widget_refreshes_table_color_sources_when_user_class_is_created(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    table_names_by_label = {"labels": ["table"]}
    color_sources_by_table = {
        "table": [
            TableColorSourceSpec(
                table_name="table",
                source_kind="obs_column",
                value_key="cell_type",
            )
        ]
    }

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    _patch_viewer_widget_labels_tables(
        monkeypatch,
        labels_names=["labels"],
        table_names_by_label=table_names_by_label,
        color_sources_by_table=color_sources_by_table,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    card = widget.labels_cards[0]
    _select_color_source_kind(card, "obs_column")
    assert card._color_source_completer_model.stringList() == ["cell_type"]

    color_sources_by_table["table"] = [
        *color_sources_by_table["table"],
        TableColorSourceSpec(
            table_name="table",
            source_kind="obs_column",
            value_key="user_class",
        ),
    ]

    widget.app_state.record_table_mutation(
        _table_event(
            fake_sdata,
            TableComponentPath("obs", ("user_class",)),
            TableComponentPath("uns", ("user_class_colors",)),
            source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
            change_kind="created",
        )
    )

    assert card._color_source_completer_model.stringList() == ["cell_type", "user_class"]
    assert card.selected_table_name == "table"
    assert card.selected_source_kind == "obs_column"
    assert len(viewer.layers) == 0


def test_viewer_widget_skips_linked_table_refresh_for_updated_user_class_annotation(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    refresh_calls: list[str] = []
    emitted_events: list[object] = []

    qtbot.addWidget(widget)
    widget.app_state.sdata = fake_sdata
    monkeypatch.setattr(
        widget,
        "_refresh_cards_linked_tables",
        lambda changed_table_name, discovered_tables: refresh_calls.append(changed_table_name),
    )
    widget.app_state.table_state_changed.connect(emitted_events.append)

    event = _table_event(
        fake_sdata,
        TableComponentPath("obs", ("user_class",)),
        TableComponentPath("uns", ("user_class_colors",)),
        source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
    )
    widget.app_state.record_table_mutation(event)

    assert emitted_events == [event]
    assert widget.app_state.is_table_dirty(fake_sdata, "table")
    assert refresh_calls == []


def test_viewer_widget_ignores_classification_table_events_for_other_sdata(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    other_sdata = object()
    table_names_by_label = {"labels": ["table"]}
    color_sources_by_table = {
        "table": [
            TableColorSourceSpec(
                table_name="table",
                source_kind="obs_column",
                value_key="cell_type",
            )
        ]
    }

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    _patch_viewer_widget_labels_tables(
        monkeypatch,
        labels_names=["labels"],
        table_names_by_label=table_names_by_label,
        color_sources_by_table=color_sources_by_table,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    card = widget.labels_cards[0]
    _select_color_source_kind(card, "obs_column")
    color_sources_by_table["table"] = [
        *color_sources_by_table["table"],
        TableColorSourceSpec(
            table_name="table",
            source_kind="obs_column",
            value_key="user_class",
        ),
    ]

    widget.app_state.record_table_mutation(
        _table_event(
            other_sdata,
            TableComponentPath("obs", ("user_class",)),
            source="object_classification",
        )
    )

    assert card._color_source_completer_model.stringList() == ["cell_type"]


def test_viewer_widget_discovers_each_linked_table_once_per_pass(qtbot, monkeypatch) -> None:
    """The labels and shapes cards of one rebuild or refresh share the color sources of each linked table.

    A table is discovered once per pass, however many elements it annotates,
    and every card linked to it holds the same object. A rebuild discovers the
    tables again; a table change discovers again only the table it names.
    """
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    table_names_by_element = {
        "labels_a": ["table"],
        "labels_b": ["table", "other_table"],
        "shapes_a": ["table"],
    }

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_points_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_labels_in_coordinate_system",
        lambda sdata, coordinate_system: ["labels_a", "labels_b"],
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_shapes_in_coordinate_system",
        lambda sdata, coordinate_system: ["shapes_a"],
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, element_name: list(table_names_by_element[element_name]),
    )
    monkeypatch.setattr(viewer_widget_module, "get_shape_column_color_source_options", lambda sdata, shapes_name: [])
    _patch_linked_tables(monkeypatch)
    build_table_sources = LinkedTableColorSources.from_table
    discovered_tables: list[str] = []

    def count_discovery(sdata: object, table_name: str) -> LinkedTableColorSources:
        discovered_tables.append(table_name)
        return build_table_sources(sdata, table_name)

    monkeypatch.setattr(LinkedTableColorSources, "from_table", staticmethod(count_discovery))

    def assert_cards_share_table() -> LinkedTableColorSources:
        labels_a, labels_b = widget.labels_cards
        (shapes_a,) = widget.shape_cards
        table_sources = labels_a._linked_tables["table"]
        assert labels_b._linked_tables["table"] is table_sources
        assert shapes_a._linked_tables["table"] is table_sources
        return table_sources

    # Building the cards.
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    assert sorted(discovered_tables) == ["other_table", "table"]
    built_table_sources = assert_cards_share_table()
    built_other_table_sources = widget.labels_cards[1].linked_tables["other_table"]

    # Refreshing the labels and shapes cards after a change to `table`.
    discovered_tables.clear()
    widget.app_state.record_table_mutation(_table_event(fake_sdata, TableComponentPath("obs", ("cell_type",))))

    assert discovered_tables == ["table"]
    refreshed_table_sources = assert_cards_share_table()
    assert refreshed_table_sources is not built_table_sources
    assert widget.labels_cards[1].linked_tables["other_table"] is built_other_table_sources

    # Rebuilding only the shapes cards after a shapes write.
    discovered_tables.clear()
    widget.app_state.emit_shapes_element_written(
        ShapesElementWrittenEvent(sdata=fake_sdata, shapes_name="shapes_a", coordinate_system="global")
    )

    assert discovered_tables == ["table"]


@pytest.mark.parametrize(
    ("event_type", "emitter_name"),
    [
        (ShapesElementWrittenEvent, "emit_shapes_element_written"),
        (ShapesElementReloadedEvent, "emit_shapes_element_reloaded"),
    ],
)
def test_viewer_widget_refreshes_only_shapes_section_from_shapes_element_event(
    qtbot,
    monkeypatch,
    event_type,
    emitter_name,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    names = {
        "images": ["image"],
        "labels": ["labels"],
        "shapes": ["shape_a"],
        "points": ["points"],
    }

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(
        viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: names["images"]
    )
    monkeypatch.setattr(
        viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: names["labels"]
    )
    monkeypatch.setattr(
        viewer_widget_module, "_get_shapes_in_coordinate_system", lambda sdata, coordinate_system: names["shapes"]
    )
    monkeypatch.setattr(
        viewer_widget_module, "_get_points_in_coordinate_system", lambda sdata, coordinate_system: names["points"]
    )
    monkeypatch.setattr(viewer_widget_module, "get_image_channel_names_from_sdata", lambda sdata, image_name: ["c0"])
    monkeypatch.setattr(viewer_widget_module, "get_annotating_table_names", lambda sdata, element_name: [])
    _patch_linked_tables(monkeypatch)
    monkeypatch.setattr(viewer_widget_module, "get_shape_column_color_source_options", lambda sdata, shapes_name: [])

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    assert [card.shapes_name for card in widget.shape_cards] == ["shape_a"]
    image_rows = widget.image_rows
    labels_rows = widget.labels_rows

    def fail_if_rebuilt(*args, **kwargs):
        del args, kwargs
        raise AssertionError("non-shapes sections should not be rebuilt")

    monkeypatch.setattr(widget, "_rebuild_image_cards", fail_if_rebuilt)
    monkeypatch.setattr(widget, "_rebuild_labels_cards", fail_if_rebuilt)
    monkeypatch.setattr(widget, "_refresh_points_section", fail_if_rebuilt)
    names["shapes"] = ["shape_a", "new_regions"]

    getattr(widget.app_state, emitter_name)(
        event_type(
            sdata=fake_sdata,
            shapes_name="new_regions",
            coordinate_system="global",
        )
    )

    assert [card.shapes_name for card in widget.shape_cards] == ["shape_a", "new_regions"]
    assert widget.image_rows == image_rows
    assert widget.labels_rows == labels_rows
    assert widget.shapes_section_title.full_text() == "Shapes (2)"
    assert widget.shapes_empty_label.isHidden()
    assert not widget.shapes_section.isHidden()
    assert "2 shapes element(s)" in widget.summary_label.text()
    assert len(viewer.layers) == 0


def test_viewer_widget_ignores_shapes_element_events_for_other_sdata_or_coordinate_system(
    qtbot,
    monkeypatch,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    other_sdata = object()
    shapes_names = ["shape_a"]

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global", "local"])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_shapes_in_coordinate_system",
        lambda sdata, coordinate_system: list(shapes_names),
    )
    monkeypatch.setattr(viewer_widget_module, "_get_points_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "get_annotating_table_names", lambda sdata, element_name: [])
    _patch_linked_tables(monkeypatch)
    monkeypatch.setattr(viewer_widget_module, "get_shape_column_color_source_options", lambda sdata, shapes_name: [])

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    assert widget.app_state.coordinate_system == "global"
    assert [card.shapes_name for card in widget.shape_cards] == ["shape_a"]

    shapes_names[:] = ["shape_a", "new_regions"]
    widget.app_state.emit_shapes_element_written(
        ShapesElementWrittenEvent(
            sdata=other_sdata,
            shapes_name="new_regions",
            coordinate_system="global",
        )
    )
    widget.app_state.emit_shapes_element_written(
        ShapesElementWrittenEvent(
            sdata=fake_sdata,
            shapes_name="new_regions",
            coordinate_system="local",
        )
    )

    assert [card.shapes_name for card in widget.shape_cards] == ["shape_a"]
    assert widget.shapes_section_title.full_text() == "Shapes (1)"
    assert "1 shapes element(s)" in widget.summary_label.text()


def test_viewer_widget_image_mode_segments_are_mutually_exclusive(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    image_card = widget.image_cards[0]

    assert isinstance(image_card.display_mode_control, SegmentedControl)
    assert image_card.layout().itemAt(0).widget() is image_card.display_mode_control
    mode_layout = image_card.display_mode_control.layout()
    assert mode_layout.itemAt(0).widget() is image_card.overlay_toggle
    assert mode_layout.itemAt(1).widget() is image_card.stack_toggle
    assert image_card.overlay_toggle.isChecked()
    assert not image_card.stack_toggle.isChecked()
    assert not image_card.channel_panel.isHidden()
    assert image_card.channel_section_label.text() == "Channels"
    assert image_card.stack_load_button.text() == "Load"
    assert image_card.stack_load_row.status_label.full_text() == "Stack not in viewer"
    assert not image_card.stack_load_row.isVisibleTo(image_card)
    assert not hasattr(image_card, "add_update_button")
    assert not hasattr(image_card, "add_update_requested")

    image_card.overlay_toggle.setChecked(False)

    assert image_card.overlay_toggle.isChecked()
    assert not image_card.stack_toggle.isChecked()

    image_card.stack_toggle.setChecked(True)

    assert not image_card.overlay_toggle.isChecked()
    assert image_card.stack_toggle.isChecked()
    assert image_card.channel_panel.isHidden()
    assert image_card.stack_load_row.isVisibleTo(image_card)
    assert image_card.stack_load_button.isEnabled()

    image_card.overlay_toggle.setChecked(True)

    assert image_card.overlay_toggle.isChecked()
    assert not image_card.stack_toggle.isChecked()
    assert not image_card.channel_panel.isHidden()
    assert not image_card.stack_load_row.isVisibleTo(image_card)


def test_viewer_widget_overlay_composer_keeps_many_channels_searchable(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    many_channels = [f"c{i}" for i in range(12)]

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: ["image"]
    )
    monkeypatch.setattr(
        viewer_widget_module, "get_image_channel_names_from_sdata", lambda sdata, image_name: many_channels
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)

    assert image_card.available_channel_names == tuple(many_channels)
    assert image_card.loaded_overlay_channel_indices == ()
    assert image_card.selected_count_label.text() == "0 channels"
    assert not image_card.no_selected_channels_label.isHidden()
    assert image_card.channel_scroll_area.isHidden()
    assert image_card.channel_scroll_area.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
    assert image_card.channel_search_input.completer().completionMode() == (QCompleter.CompletionMode.PopupCompletion)


def test_image_card_overlay_viewport_grows_through_ten_rows_then_scrolls(qtbot) -> None:
    channel_names = [f"channel_{index}" for index in range(12)]
    bindings = [
        ImageLayerBinding(
            layer=Image(np.zeros((8, 8))),
            element_name="image",
            coordinate_system="global",
            sdata_id=1,
            image_display_mode="overlay",
            channel_index=index,
            channel_name=channel_name,
        )
        for index, channel_name in enumerate(channel_names)
    ]
    card = _ImageCardWidget(
        image_name="image",
        channel_names=channel_names,
    )
    qtbot.addWidget(card)
    card.show()

    viewport_heights: list[int] = []
    for channel_count in (1, 3, 10):
        card.set_loaded_image_bindings(
            stack_binding=None,
            overlay_bindings=bindings[:channel_count],
        )
        qtbot.wait(1)
        viewport_heights.append(card.channel_scroll_area.height())

    assert viewport_heights[0] < viewport_heights[1] < viewport_heights[2]
    assert card.channel_scroll_area.verticalScrollBar().maximum() == 0

    card.set_loaded_image_bindings(
        stack_binding=None,
        overlay_bindings=bindings[:11],
    )
    qtbot.wait(1)

    assert card.channel_scroll_area.height() == viewport_heights[2]
    assert card.channel_scroll_area.verticalScrollBar().maximum() > 0


def test_viewer_widget_surfaces_duplicate_channel_names_and_disables_overlay(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: ["image"]
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "get_image_channel_names_from_sdata",
        lambda sdata, image_name: (_ for _ in ()).throw(
            ValueError(
                "Image element `image` exposes duplicate channel names (`dup`), "
                "which spatiato does not support. "
                "Update the channel names in the SpatialData object with "
                "`sdata.set_channel_names(...)`."
            )
        ),
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    image_card = widget.image_cards[0]

    assert image_card.channel_names == []
    assert image_card.channel_error is not None
    assert not image_card.overlay_toggle.isEnabled()
    assert not image_card.channel_warning_label.isHidden()
    assert "sdata.set_channel_names(...)" in image_card.channel_warning_label.text()
    assert "duplicate channel names" in image_card.channel_warning_label.toolTip()


def test_viewer_widget_filters_cards_by_selected_coordinate_system(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global", "local"])
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_labels_in_coordinate_system",
        lambda sdata, coordinate_system: ["labels_global"] if coordinate_system == "global" else ["labels_local"],
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_images_in_coordinate_system",
        lambda sdata, coordinate_system: ["image_global"] if coordinate_system == "global" else ["image_local"],
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_shapes_in_coordinate_system",
        lambda sdata, coordinate_system: ["shape_global"] if coordinate_system == "global" else ["shape_local"],
    )
    monkeypatch.setattr(viewer_widget_module, "get_shape_column_color_source_options", lambda sdata, shapes_name: [])
    monkeypatch.setattr(
        viewer_widget_module, "get_image_channel_names_from_sdata", lambda sdata, image_name: ["c0", "c1"]
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table_global"] if labels_name == "labels_global" else ["table_local"],
    )
    _patch_linked_tables(monkeypatch)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    assert widget.coordinate_system_input.choices() == ("global", "local")
    assert widget.app_state.coordinate_system == "global"
    assert [card.image_name for card in widget.image_cards] == ["image_global"]
    assert [card.labels_name for card in widget.labels_cards] == ["labels_global"]
    assert [card.shapes_name for card in widget.shape_cards] == ["shape_global"]

    with qtbot.waitSignal(widget.app_state.coordinate_system_changed) as blocker:
        choose(widget.coordinate_system_input, "local")

    assert blocker.args[0].previous_coordinate_system == "global"
    assert blocker.args[0].coordinate_system == "local"
    assert blocker.args[0].source == "viewer_widget"
    assert widget.app_state.coordinate_system == "local"
    assert [card.image_name for card in widget.image_cards] == ["image_local"]
    assert [card.labels_name for card in widget.labels_cards] == ["labels_local"]
    assert [card.shapes_name for card in widget.shape_cards] == ["shape_local"]


def test_viewer_widget_refreshes_from_shared_coordinate_system_changes(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global", "local"])
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_labels_in_coordinate_system",
        lambda sdata, coordinate_system: ["labels_global"] if coordinate_system == "global" else ["labels_local"],
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_images_in_coordinate_system",
        lambda sdata, coordinate_system: ["image_global"] if coordinate_system == "global" else ["image_local"],
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_shapes_in_coordinate_system",
        lambda sdata, coordinate_system: ["shape_global"] if coordinate_system == "global" else ["shape_local"],
    )
    monkeypatch.setattr(viewer_widget_module, "get_shape_column_color_source_options", lambda sdata, shapes_name: [])
    monkeypatch.setattr(
        viewer_widget_module, "get_image_channel_names_from_sdata", lambda sdata, image_name: ["c0", "c1"]
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table_global"] if labels_name == "labels_global" else ["table_local"],
    )
    _patch_linked_tables(monkeypatch)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    changed = widget.app_state.set_coordinate_system("local", source="object_classification_widget")

    assert changed is True
    assert widget.coordinate_system_input.value() == "local"
    assert [card.image_name for card in widget.image_cards] == ["image_local"]
    assert [card.labels_name for card in widget.labels_cards] == ["labels_local"]
    assert [card.shapes_name for card in widget.shape_cards] == ["shape_local"]


def test_viewer_widget_builds_the_cards_once_when_spatialdata_is_set(qtbot, monkeypatch) -> None:
    """Setting a SpatialData object that changes the coordinate system rebuilds the cards once.

    `set_sdata(...)` emits `coordinate_system_changed` and then
    `sdata_changed`; the cards are rebuilt for the second. The coordinate
    system change still clears the action feedback.
    """
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    first_sdata = object()
    second_sdata = object()
    coordinate_systems_by_sdata = {first_sdata: ["global"], second_sdata: ["local"]}

    qtbot.addWidget(widget)

    def get_coordinate_systems(sdata: object) -> list[str]:
        return list(coordinate_systems_by_sdata[sdata])

    monkeypatch.setattr(viewer_widget_module, "get_coordinate_system_names_from_sdata", get_coordinate_systems)
    monkeypatch.setattr(app_state_module, "get_coordinate_system_names_from_sdata", get_coordinate_systems)
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_labels_in_coordinate_system",
        lambda sdata, coordinate_system: [f"labels_{coordinate_system}"],
    )
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_shapes_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_points_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "get_annotating_table_names", lambda sdata, labels_name: [])
    _patch_linked_tables(monkeypatch)
    refresh_content = widget._refresh_coordinate_system_content
    refreshed_coordinate_systems: list[str | None] = []

    def count_refresh() -> None:
        refreshed_coordinate_systems.append(widget.app_state.coordinate_system)
        refresh_content()

    monkeypatch.setattr(widget, "_refresh_coordinate_system_content", count_refresh)

    # A first load.
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(first_sdata)

    assert refreshed_coordinate_systems == ["global"]
    assert widget.coordinate_system_input.value() == "global"
    assert [card.labels_name for card in widget.labels_cards] == ["labels_global"]

    # Replacing the SpatialData object with one in another coordinate system.
    widget._set_action_feedback(title="Labels Layer Created", lines=["Created."], kind="success")
    refreshed_coordinate_systems.clear()
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(second_sdata, discard_current=True)

    assert refreshed_coordinate_systems == ["local"]
    assert widget.coordinate_system_input.value() == "local"
    assert [card.labels_name for card in widget.labels_cards] == ["labels_local"]
    assert widget.global_action_feedback_label.isHidden()

    # Clearing the SpatialData object.
    refreshed_coordinate_systems.clear()
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(None, discard_current=True)

    assert refreshed_coordinate_systems == []
    assert widget.labels_cards == []
    assert widget.coordinate_system_input.choices() == ()


def test_viewer_widget_coordinate_system_switch_prunes_old_spatiato_layers(qtbot, monkeypatch) -> None:
    global_layer = Image(np.zeros((2, 2), dtype=np.float32), name="global_layer")
    local_layer = Image(np.zeros((2, 2), dtype=np.float32), name="local_layer")
    external_layer = Image(np.zeros((2, 2), dtype=np.float32), name="external_layer")
    viewer = DummyViewer()
    viewer.layers.extend([global_layer, local_layer, external_layer])
    widget = ViewerWidget(viewer)
    fake_sdata = object()

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global", "local"])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    widget.app_state.viewer_adapter.register_image_layer(
        global_layer,
        sdata=fake_sdata,
        image_name="global_image",
        coordinate_system="global",
    )
    widget.app_state.viewer_adapter.register_image_layer(
        local_layer,
        sdata=fake_sdata,
        image_name="local_image",
        coordinate_system="local",
    )
    widget._set_action_feedback(
        title="Labels Layer Created",
        lines=['Created labels layer for "global_image".'],
        kind="success",
    )

    with qtbot.waitSignal(widget.app_state.coordinate_system_changed):
        choose(widget.coordinate_system_input, "local")

    assert widget.app_state.coordinate_system == "local"
    assert widget.global_action_feedback_label.text() == ""
    assert widget.global_action_feedback_label.isHidden()
    assert list(viewer.layers) == [local_layer, external_layer]
    assert widget.app_state.viewer_adapter.layer_bindings.get_binding(global_layer) is None
    assert widget.app_state.viewer_adapter.layer_bindings.get_binding(local_layer) is not None
    assert widget.app_state.viewer_adapter.layer_bindings.get_binding(external_layer) is None


def test_viewer_widget_open_spatialdata_loads_selected_store(qtbot, monkeypatch, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    recorded_paths: list[str] = []
    recorded_sdata: list[object] = []
    original_set_sdata = widget.app_state.set_sdata

    qtbot.addWidget(widget)

    monkeypatch.setattr(
        viewer_widget_module.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: "/tmp/example.zarr",
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "read_zarr",
        lambda path: recorded_paths.append(path) or sdata_blobs,
    )

    def wrapped_set_sdata(sdata: object, *, discard_current: bool = False) -> None:
        recorded_sdata.append(sdata)
        original_set_sdata(sdata, discard_current=discard_current)

    monkeypatch.setattr(widget.app_state, "set_sdata", wrapped_set_sdata)
    widget._set_action_feedback("Old error", is_error=True)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.open_sdata_button.click()

    assert recorded_paths == ["/tmp/example.zarr"]
    assert recorded_sdata == [sdata_blobs]
    assert widget.app_state.sdata is sdata_blobs
    assert widget.coordinate_system_input.choices() == ("global",)
    assert widget.global_action_feedback_label.text() == ""
    assert widget.global_action_feedback_label.isHidden()


def test_viewer_widget_cancelled_spatialdata_replacement_preserves_current_session(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    widget.app_state.set_sdata(sdata_blobs)

    monkeypatch.setattr(
        viewer_widget_module.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: "/tmp/replacement.zarr",
    )
    monkeypatch.setattr(viewer_widget_module, "confirm_spatialdata_replacement", lambda _parent: False)

    def fail_if_read(_path: str) -> object:
        raise AssertionError("Cancel must stop before reading the replacement store.")

    monkeypatch.setattr(
        viewer_widget_module,
        "read_zarr",
        fail_if_read,
    )

    widget.open_sdata_button.click()

    assert widget.app_state.sdata is sdata_blobs


def test_viewer_widget_confirmed_spatialdata_replacement_loads_new_session(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    widget.app_state.set_sdata(sdata_blobs)
    replacement_sdata = SpatialData()

    monkeypatch.setattr(
        viewer_widget_module.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: "/tmp/replacement.zarr",
    )
    monkeypatch.setattr(viewer_widget_module, "confirm_spatialdata_replacement", lambda _parent: True)
    monkeypatch.setattr(viewer_widget_module, "read_zarr", lambda _path: replacement_sdata)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.open_sdata_button.click()

    assert widget.app_state.sdata is replacement_sdata


def test_viewer_widget_open_spatialdata_opens_table_matrices_lazily(
    qtbot,
    monkeypatch,
    tmp_path,
    sdata_blobs: SpatialData,
) -> None:
    """Open reads a real store with harpy's reader, so table matrices are Dask arrays."""
    store_path = tmp_path / "blobs.zarr"
    sdata_blobs.write(store_path)
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    monkeypatch.setattr(
        viewer_widget_module.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: str(store_path),
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.open_sdata_button.click()

    sdata = widget.app_state.sdata
    assert sdata is not None
    assert sdata.is_backed()
    table = sdata.tables["table"]
    assert isinstance(table.X, da.Array)
    assert sorted(table.obsm.keys()) == ["features_1", "features_2"]
    for key in table.obsm:
        assert isinstance(table.obsm[key], da.Array)


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_viewer_widget_open_spatialdata_shows_error_when_loading_fails(
    qtbot,
    monkeypatch,
    error_type: type[Exception],
) -> None:
    """Open reports any failure of the reader as feedback, not only `OSError` and `ValueError`."""
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    monkeypatch.setattr(
        viewer_widget_module.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: "/tmp/example.zarr",
    )

    def raise_read_error(path: str) -> object:
        raise error_type(f"bad store at {path}")

    monkeypatch.setattr(viewer_widget_module, "read_zarr", raise_read_error)

    widget.open_sdata_button.click()

    assert widget.app_state.sdata is None
    assert "Could not load SpatialData store" in widget.global_action_feedback_label.text()
    assert "bad store at /tmp/example.zarr" in widget.global_action_feedback_label.text()
    assert not widget.global_action_feedback_label.isHidden()


def test_viewer_widget_primary_labels_load_button_loads_and_activates_layer(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]

    first_card.primary_load_button.click()

    assert len(viewer.layers) == 1
    assert viewer.layers.selection.active is viewer.layers[0]
    _assert_action_feedback_card(widget, title="Labels Layer Created", kind="success")
    assert 'Created labels layer for "blobs_labels"' in widget.global_action_feedback_label.text()
    assert first_card.primary_row is not None
    assert first_card.primary_row.binding.layer is viewer.layers[0]
    assert first_card.primary_load_row.isHidden()
    # Loading the primary layer adds no colored layer.
    assert first_card.styled_rows == []


def test_viewer_widget_labels_completer_requests_one_styled_source(qtbot, monkeypatch, sdata_blobs) -> None:
    """Accepting a completion loads the source at once, without any button click."""
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_layer = object()
    recorded_calls: list[tuple[object, str, str, TableColorSourceSpec]] = []
    activated_layers: list[object] = []

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "ensure_styled_labels_loaded",
        lambda sdata, labels_name, coordinate_system, style_spec: (
            recorded_calls.append((sdata, labels_name, coordinate_system, style_spec))
            or SimpleNamespace(
                layer=fake_layer,
                created=True,
                value_kind="continuous",
                palette_source=None,
                coercion_applied=False,
            )
        ),
    )
    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "activate_layer",
        lambda layer: activated_layers.append(layer) or True,
    )

    first_card = widget.labels_cards[0]
    _select_color_source_kind(first_card, "var")
    first_card.color_source_value_input.setText("channel_1")
    first_card.color_source_value_input.completer().activated[str].emit("channel_1_sum")
    # Match Cocoa Qt's final write after activated callbacks return.
    first_card.color_source_value_input.setText("channel_1_sum")
    first_card.color_source_value_input._completion_clear_timer.timeout.emit()

    assert recorded_calls == [
        (
            sdata_blobs,
            "blobs_labels",
            "global",
            TableColorSourceSpec(table_name="table", source_kind="var", value_key="channel_1_sum"),
        )
    ]
    assert activated_layers == [fake_layer]
    assert first_card.color_source_value_input.text() == ""
    _assert_action_feedback_card(widget, title="Colored Layer Created", kind="success")


def test_viewer_widget_labels_accepted_source_loads_its_layer_and_row(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    _add_cell_type_column(sdata_blobs, colors=["#ff0000", "#00ff00"])

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]
    assert first_card.available_source_names == ("instance_id", "cell_type")

    _add_color_source(first_card, "obs_column", "cell_type")

    assert len(viewer.layers) == 1
    layer = viewer.layers[0]
    assert layer.name == "blobs_labels[obs: cell_type]"
    assert viewer.layers.selection.active is layer
    binding = widget.app_state.viewer_adapter.layer_bindings.get_binding(layer)
    assert binding is not None
    assert binding.role == "styled"
    _assert_action_feedback_card(widget, title="Colored Layer Created", kind="success")
    assert 'Created colored layer "obs: cell_type"' in widget.global_action_feedback_label.text()
    assert "stored categorical palette" in widget.global_action_feedback_label.text()
    assert first_card.color_source_value_input.text() == ""
    assert _row_labels(first_card.styled_rows) == ["cell_type · obs"]
    assert first_card.styled_rows[0].binding is binding
    assert first_card.styled_layer_list.count_label.text() == "1 colored layer"
    assert first_card.styled_layer_list.empty_label.isHidden()
    assert not first_card.styled_layer_list.remove_all_button.isHidden()
    # The primary layer is not loaded as a side effect.
    assert first_card.primary_row is None
    # A loaded source is no longer offered, so it cannot be accepted again.
    assert first_card.available_source_names == ("instance_id",)

    _add_color_source(first_card, "obs_column", "cell_type")

    assert list(viewer.layers) == [layer]
    assert first_card.color_source_value_input.text() == "cell_type"


def test_viewer_widget_styled_overlay_missing_palette_uses_info_card(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    table = sdata_blobs["table"]
    table.obs["cell_type"] = ["odd" if instance_id % 2 else "even" for instance_id in table.obs["instance_id"]]
    table.obs["cell_type"] = table.obs["cell_type"].astype("category")

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]
    _select_color_source_kind(first_card, "obs_column")
    first_card.color_source_value_input.setText("cell_type")

    first_card.color_source_value_input.returnPressed.emit()

    _assert_action_feedback_card(widget, title="Colored Layer Created", kind="info")
    assert "no stored palette was present" in widget.global_action_feedback_label.text()


def test_viewer_widget_styled_overlay_instance_key_uses_success_card(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]
    _select_color_source_kind(first_card, "obs_column")
    first_card.color_source_value_input.setText("instance_id")

    first_card.color_source_value_input.returnPressed.emit()

    _assert_action_feedback_card(widget, title="Colored Layer Created", kind="success")
    assert 'Created colored layer "obs: instance_id"' in widget.global_action_feedback_label.text()
    assert "Used instance colors." in widget.global_action_feedback_label.text()
    binding = widget.app_state.viewer_adapter.layer_bindings.get_binding(viewer.layers[0])
    assert binding is not None
    # The spec names the instance key column; the column's name alone makes it
    # color instances.
    assert binding.style_spec == TableColorSourceSpec(
        table_name="table", source_kind="obs_column", value_key="instance_id"
    )


def test_viewer_widget_styled_overlay_invalid_palette_uses_warning_card(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    table = sdata_blobs["table"]
    table.obs["cell_type"] = ["odd"] * table.n_obs
    table.obs["cell_type"] = table.obs["cell_type"].astype("category")
    table.uns["cell_type_colors"] = ["#ff0000", "#00ff00"]

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]
    _select_color_source_kind(first_card, "obs_column")
    first_card.color_source_value_input.setText("cell_type")

    first_card.color_source_value_input.returnPressed.emit()

    _assert_action_feedback_card(widget, title="Colored Layer Created With Warning", kind="warning")
    assert "stored categorical palette was invalid" in widget.global_action_feedback_label.text()


def test_viewer_widget_styled_overlay_string_coercion_uses_warning_card(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    table = sdata_blobs["table"]
    table.obs["sample_type"] = ["odd" if instance_id % 2 else "even" for instance_id in table.obs["instance_id"]]

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]
    _select_color_source_kind(first_card, "obs_column")
    first_card.color_source_value_input.setText("sample_type")

    first_card.color_source_value_input.returnPressed.emit()

    _assert_action_feedback_card(widget, title="Colored Layer Created With Warning", kind="warning")
    assert "Coerced string values to categorical" in widget.global_action_feedback_label.text()


def test_viewer_widget_labels_search_ignores_text_that_names_no_offered_source(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]
    _add_color_source(first_card, "obs_column", "not_a_column")

    assert len(viewer.layers) == 0
    assert first_card.color_source_value_input.text() == "not_a_column"
    assert widget.global_action_feedback_label.isHidden()

    # A unique case-insensitive match is accepted.
    _add_color_source(first_card, "obs_column", "INSTANCE_ID")

    assert [layer.name for layer in viewer.layers] == ["blobs_labels[obs: instance_id]"]


def test_viewer_widget_failed_first_styled_labels_load_shows_error_and_no_row(
    qtbot,
    sdata_blobs,
) -> None:
    """A source whose first coloring fails leaves no layer and no row, and stays offered."""
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    table = sdata_blobs["table"]
    table.obs["score"] = np.linspace(0.0, 1.0, table.n_obs)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.labels_cards[0]
    assert "score" in first_card.available_source_names
    # The column changes after it was discovered, and can no longer color a layer.
    table.obs["score"] = np.nan

    _add_color_source(first_card, "obs_column", "score")

    assert len(viewer.layers) == 0
    assert first_card.styled_rows == []
    assert "score" in first_card.available_source_names
    assert first_card.color_source_value_input.text() == "score"
    _assert_action_feedback_card(widget, title="Colored Layer Error", kind="error")


def test_viewer_widget_labels_loaded_source_returns_to_the_completer_after_removal(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    _add_cell_type_column(sdata_blobs)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    _add_color_source(card, "obs_column", "cell_type")
    _add_color_source(card, "var", "channel_0_sum")

    assert _row_labels(card.styled_rows) == ["cell_type · obs", "channel_0_sum · vars (X)"]
    assert card.available_source_names == ("channel_1_sum", "channel_2_sum")
    _select_color_source_kind(card, "obs_column")
    assert card.available_source_names == ("instance_id",)

    card.styled_rows[0].remove_button.click()

    assert [layer.name for layer in viewer.layers] == ["blobs_labels[vars (X): channel_0_sum]"]
    assert _row_labels(card.styled_rows) == ["channel_0_sum · vars (X)"]
    assert card.available_source_names == ("instance_id", "cell_type")
    _assert_action_feedback_card(widget, title="Colored Layer Removed", kind="success")
    assert 'Removed colored layer "obs: cell_type"' in widget.global_action_feedback_label.text()


def test_viewer_widget_labels_rows_follow_napari_removal_and_reorder(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    _add_cell_type_column(sdata_blobs)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    _add_color_source(card, "obs_column", "cell_type")
    _add_color_source(card, "obs_column", "instance_id")
    cell_type_layer, instance_layer = viewer.layers
    cell_type_row, instance_row = card.styled_rows

    viewer.layers[:] = [instance_layer, cell_type_layer]
    viewer.layers.events.reordered.emit()

    assert _row_labels(card.styled_rows) == ["instance_id · obs", "cell_type · obs"]
    # Rows whose binding is unchanged are kept.
    assert card.styled_rows == [instance_row, cell_type_row]

    viewer.layers.remove(instance_layer)
    viewer.layers.events.removed.emit(instance_layer)

    assert card.styled_rows == [cell_type_row]
    assert "instance_id" in card.available_source_names


def test_viewer_widget_labels_remove_all_removes_only_styled_layers(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    _add_cell_type_column(sdata_blobs)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    card.primary_load_button.click()
    primary_layer = viewer.layers[0]
    _add_color_source(card, "obs_column", "cell_type")
    _add_color_source(card, "var", "channel_0_sum")
    primary_row = card.primary_row

    card.styled_layer_list.remove_all_button.click()

    assert list(viewer.layers) == [primary_layer]
    assert card.styled_rows == []
    assert card.primary_row is primary_row
    assert card.styled_layer_list.count_label.text() == "0 colored layers"
    assert not card.styled_layer_list.empty_label.isHidden()
    _assert_action_feedback_card(widget, title="Colored Layers Removed", kind="success")


def test_viewer_widget_labels_primary_row_follows_load_visibility_and_removal(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    card.primary_load_button.click()
    layer = viewer.layers[0]
    row = card.primary_row

    # The row shows the element name, not the layer name.
    layer.name = "renamed in napari"
    assert row.display_label == "blobs_labels"
    assert row.remove_button.accessibleName() == "Remove labels layer blobs_labels from viewer"

    row.visibility_button.click()
    assert layer.visible is False
    assert not row.visibility_button.isChecked()

    layer.visible = True
    assert row.visibility_button.isChecked()

    row.remove_button.click()

    assert len(viewer.layers) == 0
    assert card.primary_row is None
    assert not card.primary_load_row.isHidden()
    _assert_action_feedback_card(widget, title="Labels Layer Removed", kind="success")

    # A primary layer removed in napari also brings the load button back.
    card.primary_load_button.click()
    layer = viewer.layers[0]
    assert card.primary_row is not None
    viewer.layers.remove(layer)
    viewer.layers.events.removed.emit(layer)

    assert card.primary_row is None
    assert not card.primary_load_row.isHidden()


def test_viewer_widget_labels_styled_row_visibility_follows_intent_and_napari(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    _add_color_source(card, "obs_column", "instance_id")
    layer = viewer.layers[0]
    row = card.styled_rows[0]

    row.visibility_button.click()

    assert layer.visible is False
    assert not row.visibility_button.isChecked()
    assert "Show colored layer instance_id · obs" in _tooltip_text(row.visibility_button)

    layer.visible = True

    assert row.visibility_button.isChecked()


def test_viewer_widget_labels_cards_show_layers_loaded_before_the_widget(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    app_state = app_state_module.get_or_create_app_state(viewer)
    app_state.set_sdata(sdata_blobs)
    spec = TableColorSourceSpec(table_name="table", source_kind="obs_column", value_key="instance_id")
    primary_layer = app_state.viewer_adapter.ensure_labels_loaded(sdata_blobs, "blobs_labels", "global").layer
    styled_layer = app_state.viewer_adapter.ensure_styled_labels_loaded(
        sdata_blobs, "blobs_labels", "global", spec
    ).layer

    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    card = widget.labels_cards[0]

    assert card.primary_row is not None
    assert card.primary_row.binding.layer is primary_layer
    assert card.primary_load_row.isHidden()
    assert [row.binding.layer for row in card.styled_rows] == [styled_layer]
    assert card.loaded_styled_specs == (spec,)
    assert "instance_id" not in card.available_source_names


def test_viewer_widget_rebuild_and_clear_dispose_labels_rows(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    card.primary_load_button.click()
    _add_color_source(card, "obs_column", "instance_id")
    primary_layer, styled_layer = viewer.layers
    stale_primary_row = card.primary_row
    stale_styled_row = card.styled_rows[0]

    widget._rebuild_labels_cards(sdata_blobs, ["blobs_labels", "blobs_multiscale_labels"], {})
    current_card = widget.labels_cards[0]
    primary_layer.visible = False
    styled_layer.visible = False

    assert stale_primary_row.visibility_button.isChecked()
    assert stale_styled_row.visibility_button.isChecked()
    assert not current_card.primary_row.visibility_button.isChecked()
    assert not current_card.styled_rows[0].visibility_button.isChecked()

    current_primary_row = current_card.primary_row
    current_styled_row = current_card.styled_rows[0]
    widget._clear_cards()
    primary_layer.visible = True
    styled_layer.visible = True

    assert not current_primary_row.visibility_button.isChecked()
    assert not current_styled_row.visibility_button.isChecked()


def test_viewer_widget_reports_duplicate_styled_labels_membership_without_replacing_rows(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    _add_color_source(card, "obs_column", "instance_id")
    first_row = card.styled_rows[0]
    spec = first_row.binding.style_spec

    duplicate_layer = Labels(np.zeros((8, 8), dtype=np.int32), name="duplicate")
    viewer.layers.append(duplicate_layer)
    widget.app_state.viewer_adapter.register_labels_layer(
        duplicate_layer,
        sdata=sdata_blobs,
        labels_name="blobs_labels",
        coordinate_system="global",
        role="styled",
        style_spec=spec,
    )

    assert card.styled_rows == [first_row]
    assert not card.membership_warning_label.isHidden()
    assert "multiple live styled layers" in card.membership_warning_label.text()
    assert not card.styled_layer_list.isEnabled()
    assert not card.color_source_value_input.isEnabled()
    assert "multiple live styled layers" in widget.global_action_feedback_label.text()

    viewer.layers.remove(duplicate_layer)
    viewer.layers.events.removed.emit(duplicate_layer)

    assert card.membership_warning_label.isHidden()
    assert card.styled_layer_list.isEnabled()
    assert card.color_source_value_input.isEnabled()


def test_viewer_widget_primary_labels_removal_removes_neither_of_two_live_primary_layers(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.labels_cards[0]
    card.primary_load_button.click()
    primary_layer = viewer.layers[0]
    duplicate_layer = Labels(np.zeros((8, 8), dtype=np.int32), name="duplicate")
    viewer.layers.append(duplicate_layer)
    widget.app_state.viewer_adapter.register_labels_layer(
        duplicate_layer,
        sdata=sdata_blobs,
        labels_name="blobs_labels",
        coordinate_system="global",
    )

    # The membership error disables the primary row, so send the intent as a
    # row clicked just before the duplicate appeared would.
    card.primary_remove_requested.emit("blobs_labels")

    assert list(viewer.layers) == [primary_layer, duplicate_layer]
    _assert_action_feedback_card(widget, title="Labels Layer Error", kind="error")
    assert "multiple live primary layers" in widget.global_action_feedback_label.text()


_CELL_TYPE_PATH = TableComponentPath("obs", ("cell_type",))


def _show_labels_with_styled_layers(
    qtbot,
    sdata: SpatialData,
    *sources: tuple[str, str],
) -> tuple[DummyViewer, ViewerWidget, object]:
    """Show `sdata` in a Viewer widget, and load a styled layer of `blobs_labels` for each source kind and name."""
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)
    card = widget.labels_cards[0]
    for source_kind, value_text in sources:
        _add_color_source(card, source_kind, value_text)
    return viewer, widget, card


def _layer_named(viewer: DummyViewer, name: str) -> Labels:
    return next(layer for layer in viewer.layers if layer.name == name)


def _record_styled_labels_restyles(monkeypatch, widget: ViewerWidget) -> list[str]:
    """Record the value key of each `ensure_styled_labels_loaded(...)` call of the widget's adapter."""
    calls: list[str] = []
    adapter = widget.app_state.viewer_adapter
    ensure_styled_labels_loaded = adapter.ensure_styled_labels_loaded

    def record(sdata, labels_name, coordinate_system, style_spec):
        calls.append(style_spec.value_key)
        return ensure_styled_labels_loaded(sdata, labels_name, coordinate_system, style_spec)

    monkeypatch.setattr(adapter, "ensure_styled_labels_loaded", record)
    return calls


def test_viewer_widget_restyles_a_styled_labels_layer_when_its_obs_column_changes(qtbot, sdata_blobs) -> None:
    _add_cell_type_column(sdata_blobs)
    table = sdata_blobs["table"]
    table.obs["score"] = np.linspace(0.0, 1.0, table.n_obs)
    viewer, widget, card = _show_labels_with_styled_layers(
        qtbot, sdata_blobs, ("obs_column", "cell_type"), ("obs_column", "score")
    )
    cell_type_layer = _layer_named(viewer, "blobs_labels[obs: cell_type]")
    score_layer = _layer_named(viewer, "blobs_labels[obs: score]")
    cell_type_colormap = cell_type_layer.colormap
    score_colormap = score_layer.colormap
    rows = card.styled_rows
    feedback = widget.global_action_feedback_label.text()

    table.obs["cell_type"] = pd.Categorical(["odd"] * table.n_obs)
    widget.app_state.record_table_mutation(_table_event(sdata_blobs, _CELL_TYPE_PATH, regions=("blobs_labels",)))

    assert cell_type_layer.colormap is not cell_type_colormap
    assert set(cell_type_layer.features["cell_type"].dropna()) == {"odd"}
    assert score_layer.colormap is score_colormap
    assert list(viewer.layers) == [cell_type_layer, score_layer]
    assert card.styled_rows == rows
    # A successful restyle shows no feedback.
    assert widget.global_action_feedback_label.text() == feedback


def test_viewer_widget_leaves_styled_labels_layers_alone_for_table_changes_they_do_not_read(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    _add_cell_type_column(sdata_blobs)
    _viewer, widget, _card = _show_labels_with_styled_layers(
        qtbot, sdata_blobs, ("obs_column", "cell_type"), ("var", "channel_0_sum")
    )
    restyles = _record_styled_labels_restyles(monkeypatch, widget)

    for event in (
        # Another column.
        _table_event(sdata_blobs, TableComponentPath("obs", ("instance_id",)), regions=("blobs_labels",)),
        # The column, for another labels element.
        _table_event(sdata_blobs, _CELL_TYPE_PATH, regions=("other_labels",)),
        # The column, in another table.
        _table_event(sdata_blobs, _CELL_TYPE_PATH, table_name="other_table", regions=("blobs_labels",)),
        # Paths that no styled layer reads, whatever the kind of change.
        _table_event(
            sdata_blobs,
            TableComponentPath("obsm", ("canonical_centers",)),
            TableComponentPath("uns", ("spatial_coordinates", "canonical_centers")),
            change_kind="rebuilt",
            regions=("blobs_labels",),
        ),
        _table_event(sdata_blobs, TableComponentPath("obsm", ("features",)), change_kind="removed"),
        # A var source reads no path that a table event can report.
        _table_event(sdata_blobs, TableComponentPath("obs", ("channel_0_sum",)), regions=("blobs_labels",)),
    ):
        widget.app_state.record_table_mutation(event)

    assert restyles == []


def test_viewer_widget_restyles_a_styled_labels_layer_when_the_palette_of_its_column_changes(
    qtbot,
    sdata_blobs,
) -> None:
    _add_cell_type_column(sdata_blobs, colors=["#ff0000", "#00ff00"])
    table = sdata_blobs["table"]
    odd_instance = int(next(instance_id for instance_id in table.obs["instance_id"] if instance_id % 2))
    viewer, widget, _card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    layer = viewer.layers[0]

    assert np.allclose(layer.colormap.map(odd_instance), to_rgba("#00ff00"))

    table.uns["cell_type_colors"] = ["#0000ff", "#ffff00"]
    # A palette change has no regions: the stored colors are shared by every element.
    widget.app_state.record_table_mutation(_table_event(sdata_blobs, TableComponentPath("uns", ("cell_type_colors",))))

    assert np.allclose(layer.colormap.map(odd_instance), to_rgba("#ffff00"))


def test_viewer_widget_restyles_a_styled_labels_layer_when_the_palette_changes_with_rows_of_another_element(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    _add_cell_type_column(sdata_blobs)
    _viewer, widget, _card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    restyles = _record_styled_labels_restyles(monkeypatch, widget)

    # As an annotation of another element with an existing class: no row of
    # `blobs_labels` changed.
    widget.app_state.record_table_mutation(_table_event(sdata_blobs, _CELL_TYPE_PATH, regions=("other_labels",)))
    assert restyles == []

    # As an annotation of another element with a new class: no row of
    # `blobs_labels` changed either, but the palette they share did.
    widget.app_state.record_table_mutation(
        _table_event(
            sdata_blobs,
            _CELL_TYPE_PATH,
            TableComponentPath("uns", ("cell_type_colors",)),
            regions=("other_labels",),
        )
    )
    assert restyles == ["cell_type"]


def test_viewer_widget_restyles_a_styled_labels_layer_in_place_when_its_column_changes_kind(
    qtbot,
    sdata_blobs,
) -> None:
    _add_cell_type_column(sdata_blobs)
    table = sdata_blobs["table"]
    viewer, widget, card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    layer = viewer.layers[0]
    row = card.styled_rows[0]

    table.obs["cell_type"] = np.linspace(0.0, 1.0, table.n_obs)
    widget.app_state.record_table_mutation(_table_event(sdata_blobs, _CELL_TYPE_PATH, regions=("blobs_labels",)))

    assert list(viewer.layers) == [layer]
    assert card.styled_rows == [row]
    assert layer.features["cell_type"].dtype == np.float64


def test_viewer_widget_table_restyle_keeps_a_name_the_user_gave_the_layer(qtbot, sdata_blobs) -> None:
    _add_cell_type_column(sdata_blobs)
    viewer, widget, _card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    layer = viewer.layers[0]
    colormap = layer.colormap
    layer.name = "my cell types"

    widget.app_state.record_table_mutation(_table_event(sdata_blobs, _CELL_TYPE_PATH, regions=("blobs_labels",)))

    assert layer.colormap is not colormap
    assert layer.name == "my cell types"


def test_viewer_widget_warns_on_the_row_when_a_table_restyle_fails_and_clears_it_after_a_restyle(
    qtbot,
    sdata_blobs,
) -> None:
    _add_cell_type_column(sdata_blobs)
    table = sdata_blobs["table"]
    viewer, widget, card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    layer = viewer.layers[0]
    colormap = layer.colormap
    style_spec = card.styled_rows[0].binding.style_spec
    feedback = widget.global_action_feedback_label.text()
    cell_types = table.obs["cell_type"].copy()
    event = _table_event(sdata_blobs, _CELL_TYPE_PATH, regions=("blobs_labels",))

    # A column that holds only missing values can no longer color a layer.
    table.obs["cell_type"] = np.nan
    widget.app_state.record_table_mutation(event)

    assert list(viewer.layers) == [layer]
    assert layer.colormap is colormap
    warning = card.styled_layer_list.warning_for(style_spec)
    assert warning is not None
    assert "cannot color a layer" in warning
    assert card.styled_rows[0].warning_message == warning
    # A failed restyle shows no feedback card either: the row warning is enough.
    assert widget.global_action_feedback_label.text() == feedback

    table.obs["cell_type"] = cell_types
    widget.app_state.record_table_mutation(event)

    assert card.styled_layer_list.warning_for(style_spec) is None
    assert card.styled_rows[0].warning_message is None
    assert layer.colormap is not colormap


def test_viewer_widget_warns_on_the_row_when_a_reported_column_is_gone(qtbot, sdata_blobs) -> None:
    _add_cell_type_column(sdata_blobs)
    table = sdata_blobs["table"]
    viewer, widget, card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    layer = viewer.layers[0]
    style_spec = card.styled_rows[0].binding.style_spec

    del table.obs["cell_type"]
    widget.app_state.record_table_mutation(
        _table_event(sdata_blobs, _CELL_TYPE_PATH, change_kind="reloaded", regions=("blobs_labels",))
    )

    assert list(viewer.layers) == [layer]
    warning = card.styled_layer_list.warning_for(style_spec)
    assert warning is not None
    assert "not available" in warning


def test_viewer_widget_restyles_annotation_changes_once_after_the_last_click(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    monkeypatch.setattr(ViewerWidget, "_ANNOTATION_RESTYLE_DELAY_MS", 0)
    _add_cell_type_column(sdata_blobs)
    _viewer, widget, _card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    restyles = _record_styled_labels_restyles(monkeypatch, widget)

    # Three clicks before the delay ends restyle the layer once, after the last one.
    for _ in range(3):
        widget.app_state.record_table_mutation(
            _table_event(
                sdata_blobs,
                _CELL_TYPE_PATH,
                source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
                regions=("blobs_labels",),
            )
        )

    assert restyles == []
    qtbot.waitUntil(lambda: restyles == ["cell_type"])
    qtbot.wait(20)
    assert restyles == ["cell_type"]

    # Events from other sources restyle at once.
    widget.app_state.record_table_mutation(
        _table_event(sdata_blobs, _CELL_TYPE_PATH, source=SPATIAL_QUERY_ANNOTATION_SOURCE, regions=("blobs_labels",))
    )

    assert restyles == ["cell_type", "cell_type"]


def test_viewer_widget_skips_a_pending_annotation_restyle_of_a_removed_layer(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    monkeypatch.setattr(ViewerWidget, "_ANNOTATION_RESTYLE_DELAY_MS", 0)
    _add_cell_type_column(sdata_blobs)
    viewer, widget, card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    restyles = _record_styled_labels_restyles(monkeypatch, widget)

    widget.app_state.record_table_mutation(
        _table_event(
            sdata_blobs,
            _CELL_TYPE_PATH,
            source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
            regions=("blobs_labels",),
        )
    )
    card.styled_rows[0].remove_button.click()

    assert len(viewer.layers) == 0
    qtbot.wait(20)
    # Restyling the removed layer would load a new one.
    assert restyles == []
    assert len(viewer.layers) == 0


def test_viewer_widget_shapes_save_keeps_a_pending_labels_restyle(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    monkeypatch.setattr(ViewerWidget, "_ANNOTATION_RESTYLE_DELAY_MS", 0)
    _add_cell_type_column(sdata_blobs)
    _viewer, widget, _card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    restyles = _record_styled_labels_restyles(monkeypatch, widget)

    widget.app_state.record_table_mutation(
        _table_event(
            sdata_blobs,
            _CELL_TYPE_PATH,
            source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
            regions=("blobs_labels",),
        )
    )
    # A save in Shapes Annotation before the delay ends rebuilds the shapes cards.
    widget.app_state.emit_shapes_element_written(
        ShapesElementWrittenEvent(sdata=sdata_blobs, shapes_name="blobs_polygons", coordinate_system="global")
    )

    assert restyles == []
    qtbot.waitUntil(lambda: restyles == ["cell_type"])


def test_viewer_widget_full_refresh_drops_a_pending_labels_restyle(qtbot, monkeypatch, sdata_blobs) -> None:
    monkeypatch.setattr(ViewerWidget, "_ANNOTATION_RESTYLE_DELAY_MS", 0)
    _add_cell_type_column(sdata_blobs)
    viewer, widget, _card = _show_labels_with_styled_layers(qtbot, sdata_blobs, ("obs_column", "cell_type"))
    restyles = _record_styled_labels_restyles(monkeypatch, widget)

    widget.app_state.record_table_mutation(
        _table_event(
            sdata_blobs,
            _CELL_TYPE_PATH,
            source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
            regions=("blobs_labels",),
        )
    )
    # The full refresh, as after a coordinate-system change or a new SpatialData
    # object. Those usually also remove the layer; here it stays, so a restyle
    # that was not dropped would still find it.
    widget._refresh_coordinate_system_content()

    assert len(viewer.layers) == 1
    qtbot.wait(20)
    assert restyles == []


class _SpatialDataWithTables(SimpleNamespace):
    """A fake SpatialData object that reads a table by name, as `sdata[table_name]`."""

    def __getitem__(self, key: str) -> object:
        return self.tables[key]


_TABLE_CELL_TYPE = TableColorSourceSpec(table_name="table", source_kind="obs_column", value_key="cell_type")


def _make_table_backed_shapes_sdata(shapes_name: str = "cells") -> _SpatialDataWithTables:
    """Return a fake SpatialData object whose table `table` annotates the two polygons of `shapes_name`.

    The table's `obs["cell_type"]` puts them in `T` and `B`, with the stored
    palette `uns["cell_type_colors"]`: red and green. The polygons have a
    `score` column of their own.
    """
    geodataframe = gpd.GeoDataFrame(
        {"instance_id": ["cell_1", "cell_2"], "score": [0.0, 1.0]},
        geometry=[
            Polygon([(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]),
            Polygon([(5, 0), (9, 0), (9, 4), (5, 4), (5, 0)]),
        ],
        index=["cell_1", "cell_2"],
    )
    geodataframe.index.name = "instance_id"
    table = TableModel.parse(
        ad.AnnData(
            obs=pd.DataFrame(
                {
                    "region": pd.Categorical([shapes_name, shapes_name]),
                    "instance_id": ["cell_1", "cell_2"],
                    "cell_type": pd.Categorical(["T", "B"], categories=["T", "B"]),
                },
                index=["obs_1", "obs_2"],
            )
        ),
        region=shapes_name,
        region_key="region",
        instance_key="instance_id",
    )
    table.uns["cell_type_colors"] = ["#ff0000", "#00ff00"]
    return _SpatialDataWithTables(
        shapes={shapes_name: ShapesModel.parse(geodataframe, transformations={"global": Identity()})},
        tables={"table": table},
    )


def _record_styled_shapes_restyles(monkeypatch, widget: ViewerWidget) -> list[bool]:
    """Record the `fill` of each `ensure_styled_shapes_loaded(...)` call of the widget's adapter."""
    calls: list[bool] = []
    adapter = widget.app_state.viewer_adapter
    ensure_styled_shapes_loaded = adapter.ensure_styled_shapes_loaded

    def record(sdata, shapes_name, coordinate_system, style_spec, *, fill=False):
        calls.append(fill)
        return ensure_styled_shapes_loaded(sdata, shapes_name, coordinate_system, style_spec, fill=fill)

    monkeypatch.setattr(adapter, "ensure_styled_shapes_loaded", record)
    return calls


def _annotation_event(sdata: object, regions: tuple[str, ...]) -> TableStateChangedEvent:
    """Return the event of an annotation click in Object Classification, which changes `obs/cell_type` here."""
    return _table_event(sdata, _CELL_TYPE_PATH, source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE, regions=regions)


def test_viewer_widget_restyles_a_styled_shapes_layer_when_its_obs_column_changes_and_keeps_its_fill(qtbot) -> None:
    sdata = _make_table_backed_shapes_sdata()
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    adapter = widget.app_state.viewer_adapter
    _add_color_source(card, "obs_column", "cell_type")
    layer = viewer.layers[0]
    card.styled_layer_list.fill_checkbox_for(_TABLE_CELL_TYPE).click()
    binding = adapter.layer_bindings.get_binding(layer)
    assert binding.fill is True
    rows = card.styled_rows
    face_color = layer.face_color.copy()
    feedback = widget.global_action_feedback_label.text()

    # Both cells become `B`, green.
    sdata.tables["table"].obs["cell_type"] = pd.Categorical(["B", "B"], categories=["T", "B"])
    # An event for the rows of another element leaves the layer alone.
    widget.app_state.record_table_mutation(_table_event(sdata, _CELL_TYPE_PATH, regions=("nuclei",)))

    np.testing.assert_allclose(layer.face_color, face_color)

    widget.app_state.record_table_mutation(_table_event(sdata, _CELL_TYPE_PATH, regions=("cells",)))

    assert list(viewer.layers) == [layer]
    np.testing.assert_allclose(layer.face_color[:, :3], np.tile(to_rgba("#00ff00")[:3], (2, 1)))
    # The layer keeps its Fill, and with it its binding and its row.
    np.testing.assert_allclose(layer.face_color[:, 3], np.full(len(layer.data), SHAPES_FACE_ALPHA))
    assert adapter.layer_bindings.get_binding(layer) is binding
    assert card.styled_rows == rows
    # A successful restyle shows no feedback.
    assert widget.global_action_feedback_label.text() == feedback


def test_viewer_widget_table_events_leave_shapes_column_layers_alone(qtbot, monkeypatch) -> None:
    sdata = _make_table_backed_shapes_sdata()
    _viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_shape_column(card, "score")
    linked_table = card.linked_tables["table"]
    restyles = _record_styled_shapes_restyles(monkeypatch, widget)

    # Even an event for paths named like the shapes column: a shapes column is not table data.
    widget.app_state.record_table_mutation(
        _table_event(
            sdata,
            TableComponentPath("obs", ("score",)),
            TableComponentPath("uns", ("score_colors",)),
            regions=("cells",),
        )
    )

    assert restyles == []
    # The linked tables of the card are still refreshed after the restyle.
    assert card.linked_tables["table"] is not linked_table


def test_viewer_widget_warns_on_a_shapes_row_when_a_table_restyle_fails_and_clears_it_after_a_restyle(
    qtbot,
) -> None:
    sdata = _make_table_backed_shapes_sdata()
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_color_source(card, "obs_column", "cell_type")
    layer = viewer.layers[0]
    face_color = layer.face_color.copy()
    feedback = widget.global_action_feedback_label.text()
    table = sdata.tables["table"]
    cell_types = table.obs["cell_type"].copy()
    event = _table_event(sdata, _CELL_TYPE_PATH, regions=("cells",))

    # A column that holds only missing values can no longer color a layer.
    table.obs["cell_type"] = np.nan
    widget.app_state.record_table_mutation(event)

    assert list(viewer.layers) == [layer]
    np.testing.assert_allclose(layer.face_color, face_color)
    warning = card.styled_layer_list.warning_for(_TABLE_CELL_TYPE)
    assert warning is not None
    assert card.styled_rows[0].warning_message == warning
    # A failed restyle shows no feedback card either: the row warning is enough.
    assert widget.global_action_feedback_label.text() == feedback

    table.obs["cell_type"] = cell_types
    widget.app_state.record_table_mutation(event)

    assert card.styled_layer_list.warning_for(_TABLE_CELL_TYPE) is None
    assert card.styled_rows[0].warning_message is None


def test_viewer_widget_shapes_save_keeps_a_pending_shapes_restyle(qtbot, monkeypatch) -> None:
    monkeypatch.setattr(ViewerWidget, "_ANNOTATION_RESTYLE_DELAY_MS", 0)
    sdata = _make_table_backed_shapes_sdata()
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_color_source(card, "obs_column", "cell_type")
    layer = viewer.layers[0]
    restyles = _record_styled_shapes_restyles(monkeypatch, widget)

    widget.app_state.record_table_mutation(_annotation_event(sdata, regions=("cells",)))
    # A save in Shapes Annotation before the delay ends rebuilds the shapes cards,
    # and the styled layer.
    widget.app_state.emit_shapes_element_written(
        ShapesElementWrittenEvent(sdata=sdata, shapes_name="cells", coordinate_system="global")
    )

    assert widget.shape_cards[0] is not card
    assert restyles == []
    rebuilt_layer = viewer.layers[0]
    assert rebuilt_layer is not layer
    # The pending restyle finds the rebuilt layer through the rebuilt card, and
    # restyles it rather than loading another one.
    qtbot.waitUntil(lambda: restyles == [False])
    assert list(viewer.layers) == [rebuilt_layer]


def test_viewer_widget_pending_annotation_restyle_keeps_a_fill_change_made_during_the_delay(
    qtbot,
    monkeypatch,
) -> None:
    monkeypatch.setattr(ViewerWidget, "_ANNOTATION_RESTYLE_DELAY_MS", 0)
    sdata = _make_table_backed_shapes_sdata()
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    adapter = widget.app_state.viewer_adapter
    _add_color_source(card, "obs_column", "cell_type")
    layer = viewer.layers[0]
    restyles = _record_styled_shapes_restyles(monkeypatch, widget)

    widget.app_state.record_table_mutation(_annotation_event(sdata, regions=("cells",)))
    # The user fills the layer before the delay ends.
    card.styled_layer_list.fill_checkbox_for(_TABLE_CELL_TYPE).click()

    assert restyles == [True]
    qtbot.waitUntil(lambda: len(restyles) == 2)
    # The pending restyle reads `fill` from the binding when it runs.
    assert restyles == [True, True]
    assert adapter.layer_bindings.get_binding(layer).fill is True
    np.testing.assert_allclose(layer.face_color[:, 3], np.full(len(layer.data), SHAPES_FACE_ALPHA))
    assert card.styled_layer_list.fill_checkbox_for(_TABLE_CELL_TYPE).isChecked()


def test_viewer_widget_skips_a_pending_annotation_restyle_of_a_removed_shapes_layer(qtbot, monkeypatch) -> None:
    monkeypatch.setattr(ViewerWidget, "_ANNOTATION_RESTYLE_DELAY_MS", 0)
    sdata = _make_table_backed_shapes_sdata()
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_color_source(card, "obs_column", "cell_type")
    restyles = _record_styled_shapes_restyles(monkeypatch, widget)

    widget.app_state.record_table_mutation(_annotation_event(sdata, regions=("cells",)))
    card.styled_rows[0].remove_button.click()

    assert len(viewer.layers) == 0
    qtbot.wait(20)
    # Restyling the removed layer would load a new one.
    assert restyles == []
    assert len(viewer.layers) == 0


def test_viewer_widget_full_refresh_drops_a_pending_shapes_restyle(qtbot, monkeypatch) -> None:
    monkeypatch.setattr(ViewerWidget, "_ANNOTATION_RESTYLE_DELAY_MS", 0)
    sdata = _make_table_backed_shapes_sdata()
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_color_source(card, "obs_column", "cell_type")
    restyles = _record_styled_shapes_restyles(monkeypatch, widget)

    widget.app_state.record_table_mutation(_annotation_event(sdata, regions=("cells",)))
    # As in the labels test: the layer stays, so a restyle that was not dropped would still find it.
    widget._refresh_coordinate_system_content()

    assert len(viewer.layers) == 1
    qtbot.wait(20)
    assert restyles == []


def test_viewer_widget_refreshes_only_the_cards_linked_to_the_changed_table(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    table_names_by_label = {"labels_a": ["table", "old_table"], "labels_b": ["other_table"]}
    qtbot.addWidget(widget)
    _patch_coordinate_system_names(monkeypatch, ["global"])
    _patch_viewer_widget_labels_tables(
        monkeypatch,
        labels_names=["labels_a", "labels_b"],
        table_names_by_label=table_names_by_label,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    labels_a, labels_b = widget.labels_cards
    table_sources = labels_a.linked_tables["table"]
    other_table_sources = labels_b.linked_tables["other_table"]

    # `old_table` no longer annotates `labels_a`: it leaves that card, and the card keeps its other table.
    table_names_by_label["labels_a"] = ["table"]
    widget.app_state.record_table_mutation(
        _table_event(fake_sdata, TableComponentPath("obs", ("cell_type",)), table_name="old_table")
    )

    assert list(labels_a.linked_tables) == ["table"]
    assert labels_a.linked_tables["table"] is table_sources
    # A card that the changed table does not annotate is not refreshed.
    assert labels_b.linked_tables["other_table"] is other_table_sources


def test_viewer_widget_load_image_stack_creates_layer_and_live_row(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.image_cards[0]

    first_card.stack_toggle.setChecked(True)
    first_card.stack_load_button.click()

    assert len(viewer.layers) == 1
    layer = viewer.layers[0]
    assert layer.name == "blobs_image"
    binding = widget.app_state.viewer_adapter.layer_bindings.get_binding(layer)
    assert binding is not None
    assert binding.image_display_mode == "stack"
    assert viewer.layers.selection.active is layer
    assert first_card.stack_row is not None
    assert not first_card.stack_load_row.isVisibleTo(first_card)
    _assert_action_feedback_card(widget, title="Image Layer Created", kind="success")
    assert 'Created image layer for "blobs_image" in stack mode' in widget.global_action_feedback_label.text()


def test_viewer_widget_loaded_stack_has_no_update_action(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.image_cards[0]

    first_card.stack_toggle.setChecked(True)
    first_card.stack_load_button.click()
    first_layer = viewer.layers[0]

    assert len(viewer.layers) == 1
    assert viewer.layers[0] is first_layer
    assert first_card.stack_row is not None
    assert not first_card.stack_load_row.isVisibleTo(first_card)


def test_viewer_widget_mode_switch_is_presentation_only_until_first_overlay_is_accepted(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.image_cards[0]
    card.stack_toggle.setChecked(True)
    card.stack_load_button.click()
    stack_layer = viewer.layers[0]

    card.overlay_toggle.setChecked(True)

    assert list(viewer.layers) == [stack_layer]
    assert card.overlay_toggle.isChecked()
    assert not card.channel_panel.isHidden()

    card.channel_search_input.setText("1")
    card.channel_search_input.returnPressed.emit()

    assert len(viewer.layers) == 1
    assert viewer.layers[0] is not stack_layer
    binding = widget.app_state.viewer_adapter.layer_bindings.get_binding(viewer.layers[0])
    assert isinstance(binding, ImageLayerBinding)
    assert binding.image_display_mode == "overlay"
    assert binding.channel_index == 1
    assert card.loaded_stack_binding is None
    assert card.loaded_overlay_channel_indices == (1,)
    assert card.overlay_toggle.isChecked()


def test_viewer_widget_explicit_stack_load_replaces_overlays_after_mode_switch(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    card = widget.image_cards[0]
    card.overlay_toggle.setChecked(True)
    for channel_name in ("0", "2"):
        card.channel_search_input.setText(channel_name)
        card.channel_search_input.returnPressed.emit()
    overlay_layers = list(viewer.layers)

    card.stack_toggle.setChecked(True)

    assert list(viewer.layers) == overlay_layers
    assert card.stack_toggle.isChecked()
    assert card.stack_load_row.isVisibleTo(card)

    card.stack_load_button.click()

    assert len(viewer.layers) == 1
    assert viewer.layers[0] not in overlay_layers
    binding = widget.app_state.viewer_adapter.layer_bindings.get_binding(viewer.layers[0])
    assert isinstance(binding, ImageLayerBinding)
    assert binding.image_display_mode == "stack"
    assert card.loaded_overlay_channel_indices == ()
    assert card.loaded_stack_binding is binding
    assert card.stack_row is not None
    assert not card.stack_load_row.isVisibleTo(card)


def test_viewer_widget_overlay_composer_requests_one_channel_with_default_color(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    fake_layer = object()
    recorded_calls: list[tuple[object, str, str, int, str]] = []
    activated_layers: list[object] = []

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: ["image"]
    )
    monkeypatch.setattr(
        viewer_widget_module,
        "get_image_channel_names_from_sdata",
        lambda sdata, image_name: ["c0", "c1", "c2"],
    )
    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "ensure_image_overlay_channel_loaded",
        lambda sdata, image_name, coordinate_system, *, channel, channel_color: (
            recorded_calls.append((sdata, image_name, coordinate_system, channel, channel_color))
            or SimpleNamespace(
                layers=(fake_layer,),
                primary_layer=fake_layer,
                mode="overlay",
                created=True,
                channels=(channel,),
                channel_names=("c2",),
            )
        ),
    )
    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "activate_layer",
        lambda layer: activated_layers.append(layer) or True,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)
    image_card.channel_search_input.setText("c")
    image_card.channel_search_input.completer().activated[str].emit("c2")
    # Match Cocoa Qt's final write after activated callbacks return.
    image_card.channel_search_input.setText("c2")
    image_card.channel_search_input._completion_clear_timer.timeout.emit()

    assert recorded_calls == [(fake_sdata, "image", "global", 2, "#00FFFF")]
    assert activated_layers == [fake_layer]
    assert image_card.channel_search_input.text() == ""
    assert image_card.loaded_overlay_channel_indices == ()


def test_viewer_widget_overlay_composer_preserves_input_when_add_fails(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "ensure_image_overlay_channel_loaded",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("Could not load this channel.")),
    )
    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)
    image_card.channel_search_input.setText("1")

    image_card.channel_search_input.returnPressed.emit()

    assert image_card.channel_search_input.text() == "1"
    assert image_card.loaded_overlay_channel_indices == ()
    _assert_action_feedback_card(widget, title="Image Overlay Error", kind="error")
    assert "Could not load this channel." in widget.global_action_feedback_label.text()


def test_viewer_widget_overlay_composer_adds_reuses_and_removes_live_channels(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    image_card = widget.image_cards[0]

    image_card.overlay_toggle.setChecked(True)
    image_card.channel_search_input.setText("0")
    image_card.channel_search_input.returnPressed.emit()
    image_card.channel_search_input.setText("2")
    image_card.channel_search_input.returnPressed.emit()

    assert len(viewer.layers) == 2
    first_layers = list(viewer.layers)
    assert [layer.name for layer in first_layers] == ["blobs_image[0]", "blobs_image[2]"]
    assert viewer.layers.selection.active is first_layers[1]
    assert image_card.loaded_overlay_channel_indices == (0, 2)
    assert image_card.loaded_overlay_channel_names == ("0", "2")
    assert image_card.available_channel_names == ("1",)
    assert image_card.selected_count_label.text() == "2 channels"
    assert 'Created image overlay for "blobs_image"' in widget.global_action_feedback_label.text()

    image_card.channel_search_input.setText("2")
    image_card.channel_search_input.returnPressed.emit()

    assert len(viewer.layers) == 2
    assert list(viewer.layers) == first_layers

    image_card.channel_search_input.setText("0")
    image_card.overlay_rows[0].remove_button.click()

    assert len(viewer.layers) == 1
    assert viewer.layers[0].name == "blobs_image[2]"
    assert image_card.channel_search_input.text() == ""
    assert image_card.loaded_overlay_channel_indices == (2,)
    assert image_card.available_channel_names == ("0", "1")


def test_viewer_widget_overlay_row_syncs_visibility_and_colormap_bidirectionally(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)
    image_card.channel_search_input.setText("0")
    image_card.channel_search_input.returnPressed.emit()

    layer = viewer.layers[0]
    row = image_card.overlay_rows[0]
    assert row.visibility_button.isChecked()
    assert "Hide channel 0" in _tooltip_text(row.visibility_button)
    assert row.color_button.current_color == "#00FFFF"
    visibility_presentations: list[bool] = []
    original_apply_visibility = row._apply_visibility

    def record_visibility_presentation(visible: bool) -> None:
        visibility_presentations.append(visible)
        original_apply_visibility(visible)

    row._apply_visibility = record_visibility_presentation  # type: ignore[method-assign]

    row.visibility_button.click()

    assert layer.visible is False
    assert not row.visibility_button.isChecked()
    assert "Show channel 0" in _tooltip_text(row.visibility_button)
    assert image_card.loaded_overlay_channel_indices == (0,)
    assert visibility_presentations == [False]

    layer.visible = True

    assert row.visibility_button.isChecked()
    assert "Hide channel 0" in _tooltip_text(row.visibility_button)
    assert visibility_presentations == [False, True]

    monkeypatch.setattr(
        overlay_color_button_module.QColorDialog,
        "getColor",
        lambda *args, **kwargs: QColor("#123456"),
    )
    row.color_button.choose_color()

    assert layer.colormap.name == "#123456"
    assert row.color_button.current_color == "#123456"
    assert row.color_button.gradient_name is None
    assert visibility_presentations == [False, True]

    layer.colormap = "viridis"

    assert row.color_button.gradient_name == "viridis"
    assert "qlineargradient" in row.color_button.styleSheet()
    assert "viridis" in _tooltip_text(row.color_button)
    assert visibility_presentations == [False, True]


def test_viewer_widget_overlay_row_click_activates_its_layer_and_highlights_the_active_row(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)
    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)
    for channel_name in ("0", "2"):
        image_card.channel_search_input.setText(channel_name)
        image_card.channel_search_input.returnPressed.emit()
    first_row, second_row = image_card.overlay_rows
    first_layer, second_layer = first_row.binding.layer, second_row.binding.layer

    # The channel loaded last is active, and its row is highlighted.
    assert viewer.layers.selection.active is second_layer
    assert [row.is_active for row in image_card.overlay_rows] == [False, True]

    first_row.activation_requested.emit()

    assert viewer.layers.selection.active is first_layer
    assert [row.is_active for row in image_card.overlay_rows] == [True, False]
    # A click changes nothing else.
    assert list(viewer.layers) == [first_layer, second_layer]
    assert first_layer.visible and second_layer.visible

    # A layer made active in napari's layer list is highlighted too.
    viewer.layers.selection.select_only(second_layer)

    assert [row.is_active for row in image_card.overlay_rows] == [False, True]


def test_viewer_widget_highlights_the_active_channel_row_behind_napari_plugin_proxy(qtbot, sdata_blobs) -> None:
    viewer = ViewerModel()
    # napari hands a plugin widget its viewer wrapped in a `PublicOnlyProxy`,
    # which wraps every napari object read through it, such as an image layer.
    widget = ViewerWidget(PublicOnlyProxy(viewer))
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)
    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)
    for channel_name in ("0", "2"):
        image_card.channel_search_input.setText(channel_name)
        image_card.channel_search_input.returnPressed.emit()
    first_row, second_row = image_card.overlay_rows

    assert viewer.layers.selection.active is second_row.binding.layer
    assert [row.is_active for row in image_card.overlay_rows] == [False, True]

    first_row.activation_requested.emit()

    assert viewer.layers.selection.active is first_row.binding.layer
    assert [row.is_active for row in image_card.overlay_rows] == [True, False]

    viewer.layers.selection.active = second_row.binding.layer

    assert [row.is_active for row in image_card.overlay_rows] == [False, True]


def test_viewer_widget_overlay_property_intent_skips_equal_live_values(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)
    image_card.channel_search_input.setText("0")
    image_card.channel_search_input.returnPressed.emit()
    layer = viewer.layers[0]
    visible_events: list[object] = []
    colormap_events: list[object] = []
    layer.events.visible.connect(visible_events.append)
    layer.events.colormap.connect(colormap_events.append)

    image_card.overlay_channel_visibility_requested.emit(
        image_card.image_name,
        0,
        True,
    )
    image_card.overlay_channel_color_requested.emit(
        image_card.image_name,
        0,
        "#00FFFF",
    )

    assert visible_events == []
    assert colormap_events == []


def test_viewer_widget_overlay_property_failure_restores_live_row_state(
    qtbot,
    monkeypatch,
) -> None:
    class _RejectingPresentationLayer:
        def __init__(self) -> None:
            self.events = SimpleNamespace(
                visible=EventEmitter(),
                colormap=EventEmitter(),
            )
            self._visible = True
            self._colormap = SimpleNamespace(
                name="#00FFFF",
                colors=np.asarray(
                    [
                        [0.0, 0.0, 0.0, 1.0],
                        [0.0, 1.0, 1.0, 1.0],
                    ]
                ),
            )

        @property
        def visible(self) -> bool:
            return self._visible

        @visible.setter
        def visible(self, value: bool) -> None:
            del value
            raise ValueError("visibility rejected")

        @property
        def colormap(self) -> object:
            return self._colormap

        @colormap.setter
        def colormap(self, value: str) -> None:
            del value
            raise ValueError("colormap rejected")

    layer = _RejectingPresentationLayer()
    binding = ImageLayerBinding(
        layer=layer,  # type: ignore[arg-type]
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="overlay",
        channel_index=0,
        channel_name="DAPI",
    )
    card = _ImageCardWidget(
        image_name="image",
        channel_names=["DAPI"],
    )
    card.set_loaded_image_bindings(
        stack_binding=None,
        overlay_bindings=[binding],
    )
    widget = ViewerWidget()
    widget._image_cards = [card]
    card.overlay_channel_visibility_requested.connect(widget._change_image_overlay_channel_visibility)
    card.overlay_channel_color_requested.connect(widget._change_image_overlay_channel_color)
    monkeypatch.setattr(
        widget,
        "_resolve_live_overlay_binding",
        lambda image_name, channel_index: binding,
    )

    qtbot.addWidget(widget)
    qtbot.addWidget(card)

    row = card.overlay_rows[0]
    row.visibility_button.click()

    assert row.visibility_button.isChecked()
    assert "visibility rejected" in widget.global_action_feedback_label.text()

    monkeypatch.setattr(
        overlay_color_button_module.QColorDialog,
        "getColor",
        lambda *args, **kwargs: QColor("#123456"),
    )
    row.color_button.choose_color()

    assert row.color_button.current_color == "#00FFFF"
    assert "colormap rejected" in widget.global_action_feedback_label.text()


def test_viewer_widget_rebuild_disposes_stale_overlay_rows(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)
    image_card.channel_search_input.setText("0")
    image_card.channel_search_input.returnPressed.emit()
    layer = viewer.layers[0]
    stale_row = image_card.overlay_rows[0]

    widget._rebuild_image_cards(
        sdata_blobs,
        ["blobs_image", "blobs_multiscale_image"],
    )
    current_row = widget.image_cards[0].overlay_rows[0]
    layer.visible = False

    assert stale_row.visibility_button.isChecked()
    assert not current_row.visibility_button.isChecked()


def test_viewer_widget_overlay_membership_hydrates_and_tracks_napari_side_removal(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    app_state = app_state_module.get_or_create_app_state(viewer)
    app_state.set_sdata(sdata_blobs)
    result = app_state.viewer_adapter.ensure_image_overlay_channel_loaded(
        sdata_blobs,
        "blobs_image",
        "global",
        channel=1,
        channel_color="#FF00FF",
    )

    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    image_card = widget.image_cards[0]

    assert image_card.loaded_overlay_channel_indices == (1,)
    assert image_card.available_channel_names == ("0", "2")
    assert image_card.overlay_toggle.isChecked()

    layer = result.primary_layer
    viewer.layers.remove(layer)
    viewer.layers.events.removed.emit(layer)

    assert image_card.loaded_overlay_channel_indices == ()
    assert image_card.available_channel_names == ("0", "1", "2")
    assert image_card.overlay_toggle.isChecked()


def test_viewer_widget_reports_mixed_stack_and_overlay_membership_without_mutating_layers(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    image_card = widget.image_cards[0]
    image_card.overlay_toggle.setChecked(True)
    image_card.channel_search_input.setText("0")
    image_card.channel_search_input.returnPressed.emit()
    image_card.channel_search_input.setText("2")
    image_card.channel_search_input.returnPressed.emit()

    stack_layer = Image(np.zeros((2, 8, 8)), name="blobs_image")
    viewer.layers.append(stack_layer)
    widget.app_state.viewer_adapter.register_image_layer(
        stack_layer,
        image_name="blobs_image",
        coordinate_system="global",
        sdata=sdata_blobs,
        image_display_mode="stack",
    )

    assert [layer.name for layer in viewer.layers] == ["blobs_image[0]", "blobs_image[2]", "blobs_image"]

    assert image_card.loaded_overlay_channel_indices == (0, 2)
    assert image_card.loaded_stack_binding is None
    assert [layer.name for layer in viewer.layers] == [
        "blobs_image[0]",
        "blobs_image[2]",
        "blobs_image",
    ]
    assert "cannot have both live stack and overlay bindings" in widget.global_action_feedback_label.text()


def test_viewer_widget_reports_duplicate_stack_membership_without_replacing_safe_state(
    qtbot,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    image_card = widget.image_cards[0]
    first_stack = Image(np.zeros((2, 8, 8)), name="blobs_image")
    viewer.layers.append(first_stack)
    widget.app_state.viewer_adapter.register_image_layer(
        first_stack,
        image_name="blobs_image",
        coordinate_system="global",
        sdata=sdata_blobs,
        image_display_mode="stack",
    )
    first_binding = image_card.loaded_stack_binding

    second_stack = Image(np.zeros((2, 8, 8)), name="blobs_image duplicate")
    viewer.layers.append(second_stack)
    widget.app_state.viewer_adapter.register_image_layer(
        second_stack,
        image_name="blobs_image",
        coordinate_system="global",
        sdata=sdata_blobs,
        image_display_mode="stack",
    )

    assert image_card.loaded_stack_binding is first_binding
    assert list(viewer.layers) == [first_stack, second_stack]
    assert "multiple live stack bindings" in widget.global_action_feedback_label.text()


def test_viewer_widget_hydrates_and_tracks_stack_membership(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    app_state = app_state_module.get_or_create_app_state(viewer)
    app_state.set_sdata(sdata_blobs)
    result = app_state.viewer_adapter.ensure_image_loaded(
        sdata_blobs,
        "blobs_image",
        "global",
        mode="stack",
    )

    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    image_card = widget.image_cards[0]

    assert image_card.loaded_stack_binding is not None
    assert image_card.loaded_stack_binding.layer is result.primary_layer
    assert image_card.stack_toggle.isChecked()
    assert image_card.stack_row is not None
    assert image_card.stack_row.layer_label.text() == "Stack"
    assert not image_card.stack_load_row.isVisibleTo(image_card)

    layer = result.primary_layer
    stale_row = image_card.stack_row
    viewer.layers.remove(layer)
    viewer.layers.events.removed.emit(layer)

    assert image_card.loaded_stack_binding is None
    assert image_card.stack_row is None
    assert image_card.stack_toggle.isChecked()
    assert image_card.stack_load_row.isVisibleTo(image_card)

    layer.visible = False
    layer.colormap = "#123456"

    assert stale_row.visibility_button.isChecked()
    assert stale_row.color_button.current_color != "#123456"


def test_viewer_widget_stack_row_syncs_visibility_colormap_and_removal(
    qtbot,
    monkeypatch,
    sdata_blobs,
) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    image_card = widget.image_cards[0]
    image_card.stack_toggle.setChecked(True)
    image_card.stack_load_button.click()
    layer = viewer.layers[0]
    row = image_card.stack_row
    assert row is not None
    assert row.binding.layer is layer
    assert row.visibility_button.isChecked()
    assert not row.color_button.isHidden()

    visibility_presentations: list[bool] = []
    original_apply_visibility = row._apply_visibility

    def record_visibility_presentation(visible: bool) -> None:
        visibility_presentations.append(visible)
        original_apply_visibility(visible)

    row._apply_visibility = record_visibility_presentation  # type: ignore[method-assign]
    row.visibility_change_requested.emit(True)

    assert layer.visible is True
    assert visibility_presentations == [True]

    row.visibility_button.click()

    assert layer.visible is False
    assert not row.visibility_button.isChecked()
    assert visibility_presentations == [True, False]

    layer.visible = True

    assert row.visibility_button.isChecked()
    assert visibility_presentations == [True, False, True]

    color_presentations: list[str] = []
    original_set_color = row.color_button.set_color

    def record_color_presentation(color: str) -> None:
        color_presentations.append(color)
        original_set_color(color)

    row.color_button.set_color = record_color_presentation  # type: ignore[method-assign]
    current_color = row.color_button.current_color
    original_colormap = layer.colormap
    row.color_change_requested.emit(current_color)

    assert layer.colormap is original_colormap
    assert color_presentations == [current_color]

    monkeypatch.setattr(
        overlay_color_button_module.QColorDialog,
        "getColor",
        lambda *args, **kwargs: QColor("#123456"),
    )
    row.color_button.choose_color()

    assert layer.colormap.name == "#123456"
    assert row.color_button.current_color == "#123456"

    layer.colormap = "viridis"

    assert row.color_button.gradient_name == "viridis"
    assert "qlineargradient" in row.color_button.styleSheet()

    row.remove_button.click()

    assert list(viewer.layers) == []
    assert image_card.stack_row is None
    assert image_card.stack_toggle.isChecked()
    assert image_card.stack_load_row.isVisibleTo(image_card)
    assert "Removed Stack" in widget.global_action_feedback_label.text()


def test_image_card_rgb_stack_row_has_no_colormap_control(qtbot) -> None:
    layer = Image(np.zeros((8, 8, 3)), rgb=True)
    binding = ImageLayerBinding(
        layer=layer,
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="stack",
    )
    card = _ImageCardWidget(
        image_name="image",
        channel_names=["R", "G", "B"],
    )
    qtbot.addWidget(card)

    card.set_loaded_image_bindings(
        stack_binding=binding,
        overlay_bindings=(),
    )

    row = card.stack_row
    assert row is not None
    assert row.layer_label.text() == "RGB stack"
    assert row.color_button.isHidden()
    assert not row.visibility_button.isHidden()
    assert not row.remove_button.isHidden()
    assert card.loaded_stack_binding is binding


def test_viewer_widget_stack_property_failure_restores_live_row_state(
    qtbot,
    monkeypatch,
) -> None:
    class _RejectingStackLayer:
        rgb = False

        def __init__(self) -> None:
            self.events = SimpleNamespace(
                visible=EventEmitter(),
                colormap=EventEmitter(),
            )
            self._visible = True
            self._colormap = SimpleNamespace(
                name="#00FFFF",
                colors=np.asarray(
                    [
                        [0.0, 0.0, 0.0, 1.0],
                        [0.0, 1.0, 1.0, 1.0],
                    ]
                ),
            )

        @property
        def visible(self) -> bool:
            return self._visible

        @visible.setter
        def visible(self, value: bool) -> None:
            del value
            raise ValueError("visibility rejected")

        @property
        def colormap(self) -> object:
            return self._colormap

        @colormap.setter
        def colormap(self, value: str) -> None:
            del value
            raise ValueError("colormap rejected")

    layer = _RejectingStackLayer()
    binding = ImageLayerBinding(
        layer=layer,  # type: ignore[arg-type]
        element_name="image",
        coordinate_system="global",
        sdata_id=1,
        image_display_mode="stack",
    )
    card = _ImageCardWidget(
        image_name="image",
        channel_names=["DAPI"],
    )
    card.set_loaded_image_bindings(
        stack_binding=binding,
        overlay_bindings=(),
    )
    widget = ViewerWidget()
    widget._image_cards = [card]
    card.stack_visibility_requested.connect(widget._change_image_stack_visibility)
    card.stack_color_requested.connect(widget._change_image_stack_color)
    monkeypatch.setattr(
        widget,
        "_resolve_exact_live_stack_binding",
        lambda image_name: binding,
    )
    qtbot.addWidget(widget)
    qtbot.addWidget(card)

    row = card.stack_row
    assert row is not None
    row.visibility_button.click()

    assert row.visibility_button.isChecked()
    assert "visibility rejected" in widget.global_action_feedback_label.text()

    monkeypatch.setattr(
        overlay_color_button_module.QColorDialog,
        "getColor",
        lambda *args, **kwargs: QColor("#123456"),
    )
    row.color_button.choose_color()

    assert row.color_button.current_color == "#00FFFF"
    assert "colormap rejected" in widget.global_action_feedback_label.text()


def test_viewer_widget_load_image_stack_uses_selected_coordinate_system(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    fake_layer = Shapes([np.asarray([(0, 0), (0, 1), (1, 1), (1, 0)], dtype=float)], shape_type="polygon")
    recorded_calls: list[tuple[object, str, str, str]] = []
    activated_layers: list[object] = []

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global", "local"])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_images_in_coordinate_system",
        lambda sdata, coordinate_system: ["image_global"] if coordinate_system == "global" else ["image_local"],
    )
    monkeypatch.setattr(
        viewer_widget_module, "get_image_channel_names_from_sdata", lambda sdata, image_name: ["c0", "c1"]
    )
    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "ensure_image_loaded",
        lambda sdata, image_name, coordinate_system, *, mode, channels=None, channel_colors=None: (
            recorded_calls.append((sdata, image_name, coordinate_system, mode))
            or SimpleNamespace(
                layers=(fake_layer,),
                primary_layer=fake_layer,
                mode=mode,
                created=True,
                channels=tuple(channels or ()),
            )
        ),
    )
    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "activate_layer",
        lambda layer: activated_layers.append(layer) or True,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    choose(widget.coordinate_system_input, "local")
    image_card = widget.image_cards[0]

    image_card.stack_toggle.setChecked(True)
    image_card.stack_load_button.click()

    assert recorded_calls == [(fake_sdata, "image_local", "local", "stack")]
    assert activated_layers == [fake_layer]


def test_viewer_widget_shapes_card_exposes_shape_column_controls(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]

    # Without a linked table, the card still offers the element's own columns,
    # and opens on them.
    assert _combo_texts(card.color_source_kind_combo) == ["Shapes column"]
    assert card.color_source_kind_combo.isEnabled()
    assert card.selected_source_kind == "shape_column"
    assert _combo_texts(card.linked_table_combo) == ["No linked tables"]
    assert not card.linked_table_combo.isEnabled()
    assert card.color_source_value_label.text() == "Shapes column"
    assert card.color_source_value_input.isEnabled()
    assert card.color_source_value_input.text() == ""
    assert card.color_source_value_input.placeholderText() == "Search and add shapes columns"
    assert card.available_source_names == ("cell_type", "score", "free_text")
    assert card.color_source_value_input.completer().maxVisibleItems() == 10
    card.color_source_value_input.show_completion_popup()
    assert card.color_source_value_input.completer().completionPrefix() == ""
    assert card.color_source_value_input.completer().completionModel().rowCount() == 3
    card.color_source_value_input.completer().popup().hide()

    card.color_source_value_input.setText("cell_type")
    assert card.selected_color_source == ShapeColumnColorSourceSpec(source_kind="shape_column", value_key="cell_type")

    card.color_source_value_input.setText("not_a_shape_column")
    assert card.selected_color_source is None


def test_viewer_widget_shapes_card_disables_color_source_when_no_sources(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    geodataframe = gpd.GeoDataFrame(
        geometry=[
            Polygon([(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]),
        ],
        index=["cell_1"],
    )
    sdata = _make_shapes_sdata(geodataframe)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]

    assert _combo_texts(card.linked_table_combo) == ["No linked tables"]
    assert not card.linked_table_combo.isEnabled()
    assert _combo_texts(card.color_source_kind_combo) == ["No color sources"]
    assert not card.color_source_kind_combo.isEnabled()
    assert card.selected_source_kind is None
    assert card.selected_color_source is None
    assert not card.color_source_value_input.isEnabled()
    assert card.available_source_names == ()
    # The primary layer can still be loaded.
    assert not card.primary_load_row.isHidden()
    assert card.primary_load_button.isEnabled()


def test_viewer_widget_shapes_card_omits_shape_column_when_only_table_sources(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    geodataframe = gpd.GeoDataFrame(
        geometry=[
            Polygon([(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]),
        ],
        index=["cell_1"],
    )
    sdata = _make_shapes_sdata(geodataframe)
    table_source = TableColorSourceSpec(
        table_name="table",
        source_kind="obs_column",
        value_key="cell_type",
    )

    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, element_name: ["table"] if element_name == "cells" else [],
    )
    _patch_linked_tables(monkeypatch, lambda table_name: [table_source])
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]

    assert _combo_texts(card.color_source_kind_combo) == ["Observations"]
    assert "shape_column" not in _color_source_kinds(card)
    assert card.color_source_kind_combo.isEnabled()
    assert card.selected_source_kind == "obs_column"
    assert card.color_source_value_input.isEnabled()
    assert card.available_source_names == ("cell_type",)


def test_viewer_widget_shape_column_selector_hides_geometry_and_palette_columns(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]
    _select_color_source_kind(card, "shape_column")

    assert "geometry" not in card._color_source_completer_model.stringList()
    assert "cell_type_colors" not in card._color_source_completer_model.stringList()


def test_viewer_widget_shapes_card_exposes_linked_table_sources(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    color_sources_by_table = {
        "table_a": [
            TableColorSourceSpec(
                table_name="table_a",
                source_kind="obs_column",
                value_key="cell_type",
            )
        ],
        "table_b": [
            TableColorSourceSpec(
                table_name="table_b",
                source_kind="var",
                value_key="GeneA",
            )
        ],
    }

    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, element_name: ["table_a", "table_b"] if element_name == "cells" else [],
    )
    _patch_linked_tables(monkeypatch, lambda table_name: list(color_sources_by_table[table_name]))
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]

    assert _combo_texts(card.linked_table_combo) == ["table_a", "table_b"]
    assert card.selected_table_name == "table_a"
    # "Shapes column" comes first, whichever table is selected.
    assert _combo_texts(card.color_source_kind_combo) == ["Shapes column", "Observations"]
    assert card.selected_source_kind == "shape_column"
    assert "var" not in _color_source_kinds(card)

    _select_color_source_kind(card, "obs_column")
    assert card.color_source_value_label.text() == "Observation"
    assert card.color_source_value_input.isEnabled()
    assert card.color_source_value_input.text() == ""
    assert card.color_source_value_input.placeholderText() == "Search and add obs columns"
    assert card.available_source_names == ("cell_type",)
    assert card.color_source_value_input.completer().completionMode() == QCompleter.CompletionMode.PopupCompletion
    assert card.color_source_value_input.completer().maxVisibleItems() == 10
    assert card.selected_color_source is None

    card.color_source_value_input.setText("cell_type")
    assert card.selected_color_source == color_sources_by_table["table_a"][0]

    card.linked_table_combo.setCurrentIndex(1)
    assert _combo_texts(card.color_source_kind_combo) == ["Shapes column", "Vars (X)"]
    assert "obs_column" not in _color_source_kinds(card)
    # The selected entry is gone, so the combo falls back to its first entry.
    assert card.selected_source_kind == "shape_column"
    assert card.selected_color_source is None

    _select_color_source_kind(card, "var")
    assert card.color_source_value_label.text() == "Var"
    assert card.color_source_value_input.isEnabled()
    assert card.color_source_value_input.text() == ""
    assert card.color_source_value_input.placeholderText() == "Search and add vars"
    assert card.available_source_names == ("GeneA",)
    assert card.selected_color_source is None

    card.color_source_value_input.show_completion_popup()
    assert card.color_source_value_input.completer().completionPrefix() == ""
    assert card.color_source_value_input.completer().completionModel().rowCount() == 1
    card.color_source_value_input.completer().popup().hide()
    card.color_source_value_input.setText("GeneA")
    assert card.selected_color_source == color_sources_by_table["table_b"][0]


def test_viewer_widget_shapes_card_reads_the_selected_var_from_the_selected_layer(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    var_source = TableColorSourceSpec(table_name="table", source_kind="var", value_key="GeneA")
    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, element_name: ["table"] if element_name == "cells" else [],
    )
    _patch_linked_tables(monkeypatch, lambda table_name: [var_source], {"table": (None, "counts")})
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]
    assert _combo_texts(card.color_source_kind_combo) == [
        "Shapes column",
        "Vars (X)",
        "Vars (counts)",
    ]

    card.color_source_kind_combo.setCurrentIndex(2)
    card.color_source_value_input.setText("GeneA")

    assert card.selected_kind_entry.var_layer == "counts"
    assert card.selected_color_source == replace(var_source, var_layer="counts")


def test_viewer_widget_shapes_card_loads_a_table_source_on_pick(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    table_source = TableColorSourceSpec(
        table_name="table",
        source_kind="obs_column",
        value_key="cell_type",
    )
    recorded_calls: list[tuple[object, str, str, TableColorSourceSpec, bool]] = []
    adapter = widget.app_state.viewer_adapter

    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, element_name: ["table"] if element_name == "cells" else [],
    )
    _patch_linked_tables(monkeypatch, lambda table_name: [table_source])

    def ensure_styled_shapes_loaded(
        sdata_arg: object,
        shapes_name: str,
        coordinate_system: str,
        style_spec: TableColorSourceSpec,
        *,
        fill: bool = False,
    ) -> SimpleNamespace:
        # The fake sdata has no table, so load a layer as the adapter would.
        recorded_calls.append((sdata_arg, shapes_name, coordinate_system, style_spec, fill))
        layer = Shapes([np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0]])], shape_type="polygon")
        viewer.layers.append(layer)
        adapter.register_shapes_layer(
            layer,
            shapes_name=shapes_name,
            coordinate_system=coordinate_system,
            sdata=sdata_arg,
            role="styled",
            style_spec=style_spec,
        )
        return SimpleNamespace(
            layer=layer,
            created=True,
            value_kind="categorical",
            palette_source="stored",
            coercion_applied=False,
            skipped_geometry_count=0,
            unannotated_source_shape_count=1,
            unannotated_rendered_shape_count=1,
            shapes_rendering_mode="points",
        )

    monkeypatch.setattr(adapter, "ensure_styled_shapes_loaded", ensure_styled_shapes_loaded)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]
    _add_color_source(card, "obs_column", "cell_type")

    # A new styled layer starts unfilled.
    assert recorded_calls == [(sdata, "cells", "global", table_source, False)]
    assert viewer.layers.selection.active is viewer.layers[0]
    assert _row_labels(card.styled_rows) == ["cell_type · obs"]
    assert card.color_source_value_input.text() == ""
    assert card.available_source_names == ()
    _assert_action_feedback_card(widget, title="Colored Layer Created", kind="info")
    assert 'Created colored layer "obs: cell_type"' in widget.global_action_feedback_label.text()
    assert (
        "Rendered point-radius shapes as napari points for faster display."
        in widget.global_action_feedback_label.text()
    )
    assert "Used the stored categorical palette." in widget.global_action_feedback_label.text()
    assert "Rendered 1 shape transparent because it has no row in the linked table." in (
        widget.global_action_feedback_label.text()
    )


def test_viewer_widget_shapes_card_requests_the_shape_column_it_accepts(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    requests: list[tuple[str, object]] = []

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]
    card.styled_source_add_requested.connect(lambda shapes_name, spec: requests.append((shapes_name, spec)))

    _add_shape_column(card, "score")

    assert requests == [("cells", ShapeColumnColorSourceSpec(source_kind="shape_column", value_key="score"))]


def test_viewer_widget_shapes_card_loads_a_shape_column_and_shows_its_row(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]
    _add_shape_column(card, "cell_type")

    assert len(viewer.layers) == 1
    layer = viewer.layers[0]
    assert layer.name == "cells[column: cell_type]"
    binding = widget.app_state.viewer_adapter.layer_bindings.get_binding(layer)
    assert binding is not None
    assert binding.element_type == "shapes"
    assert binding.role == "styled"
    assert binding.style_spec == ShapeColumnColorSourceSpec(
        source_kind="shape_column",
        value_key="cell_type",
    )
    # A new styled layer starts unfilled.
    assert binding.fill is False
    np.testing.assert_allclose(layer.face_color[:, 3], np.zeros(len(layer.data)))
    _assert_action_feedback_card(widget, title="Colored Layer Created", kind="success")
    assert 'Created colored layer "column: cell_type"' in widget.global_action_feedback_label.text()
    assert "Used the stored categorical palette." in widget.global_action_feedback_label.text()
    # The row appears, and the loaded source is no longer offered.
    assert _row_labels(card.styled_rows) == ["cell_type · column"]
    assert card.color_source_value_input.text() == ""
    assert card.available_source_names == ("score", "free_text")


def test_viewer_widget_styled_shapes_feedback_reports_missing_palette(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=None)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    _add_shape_column(widget.shape_cards[0], "cell_type")

    _assert_action_feedback_card(widget, title="Colored Layer Created", kind="info")
    assert "no stored palette was present" in widget.global_action_feedback_label.text()


def test_viewer_widget_styled_shapes_feedback_reports_invalid_palette(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "not-a-color"])

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    _add_shape_column(widget.shape_cards[0], "cell_type")

    _assert_action_feedback_card(widget, title="Colored Layer Created With Warning", kind="warning")
    assert "stored categorical palette was invalid" in widget.global_action_feedback_label.text()


def test_viewer_widget_styled_shapes_feedback_reports_string_coercion(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    _add_shape_column(widget.shape_cards[0], "free_text")

    _assert_action_feedback_card(widget, title="Colored Layer Created With Warning", kind="warning")
    assert "Coerced string values to categorical" in widget.global_action_feedback_label.text()


def test_viewer_widget_styled_shapes_allows_duplicate_source_index(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"], duplicate_index=True)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    _add_shape_column(widget.shape_cards[0], "cell_type")

    assert len(viewer.layers) == 1
    assert viewer.layers[0].features["index"].to_list() == ["cell_1", "cell_1"]
    assert viewer.layers[0].features["cell_type"].to_list() == ["T", "B"]
    _assert_action_feedback_card(widget, title="Colored Layer Created", kind="success")


def test_viewer_widget_table_backed_styled_shapes_alignment_error_is_feedback(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    style_spec = TableColorSourceSpec(
        table_name="table",
        source_kind="obs_column",
        value_key="cell_type",
    )

    def raise_alignment_error(*args: object, **kwargs: object) -> None:
        raise ValueError("Every selected-region table instance must exist in the shapes instance column.")

    monkeypatch.setattr(
        viewer_widget_module,
        "get_annotating_table_names",
        lambda sdata, element_name: ["table"] if element_name == "cells" else [],
    )
    _patch_linked_tables(monkeypatch, lambda table_name: [style_spec])
    monkeypatch.setattr(widget.app_state.viewer_adapter, "ensure_styled_shapes_loaded", raise_alignment_error)
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    card = widget.shape_cards[0]
    _add_color_source(card, "obs_column", "cell_type")

    _assert_action_feedback_card(widget, title="Colored Layer Error", kind="error")
    assert "Every selected-region table instance must exist" in widget.global_action_feedback_label.text()
    # The source stays offered, and the search field keeps its text.
    assert card.styled_rows == []
    assert card.available_source_names == ("cell_type",)
    assert card.color_source_value_input.text() == "cell_type"


def test_viewer_widget_styled_shapes_feedback_reports_skipped_geometry(qtbot) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    sdata = _make_colorable_shapes_sdata(
        cell_type_colors=["red", "blue"],
        include_unsupported_geometry=True,
    )

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)

    _add_shape_column(widget.shape_cards[0], "cell_type")

    _assert_action_feedback_card(widget, title="Colored Layer Created With Warning", kind="warning")
    assert "Skipped 1 empty, invalid, or unsupported geometries" in widget.global_action_feedback_label.text()


def test_viewer_widget_primary_shapes_load_button_loads_and_activates_layer(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.shape_cards[0]

    first_card.primary_load_button.click()

    assert len(viewer.layers) == 1
    layer = viewer.layers[0]
    assert layer.name == "blobs_circles"
    binding = widget.app_state.viewer_adapter.layer_bindings.get_binding(layer)
    assert binding is not None
    assert binding.element_type == "shapes"
    assert binding.element_name == "blobs_circles"
    assert binding.coordinate_system == "global"
    assert viewer.layers.selection.active is layer
    np.testing.assert_allclose(layer.face_color, np.asarray([to_rgba("#00FFFF")] * len(layer.data)))
    _assert_action_feedback_card(widget, title="Shapes Layer Created", kind="success")
    assert 'Created shapes layer for "blobs_circles".' in widget.global_action_feedback_label.text()
    assert "Rendered point-radius shapes as napari points for faster display." in (
        widget.global_action_feedback_label.text()
    )
    # The point-radius layer is a napari `Points` layer, and it gets the primary row.
    assert binding.shapes_rendering_mode == "points"
    assert first_card.primary_row is not None
    assert first_card.primary_row.binding is binding
    assert first_card.primary_load_row.isHidden()


def test_viewer_widget_load_primary_shapes_layer_reuses_existing_layer(qtbot, sdata_blobs) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)

    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata_blobs)

    first_card = widget.shape_cards[0]

    first_card.primary_load_button.click()
    first_layer = viewer.layers[0]
    first_row = first_card.primary_row

    widget._load_primary_layer("blobs_circles")

    assert len(viewer.layers) == 1
    assert viewer.layers[0] is first_layer
    assert first_card.primary_row is first_row
    _assert_action_feedback_card(widget, title="Shapes Layer Updated", kind="success")


def test_viewer_widget_primary_shapes_load_uses_selected_coordinate_system(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    fake_layer = object()
    recorded_calls: list[tuple[object, str, str]] = []
    activated_layers: list[object] = []

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global", "local"])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module,
        "_get_shapes_in_coordinate_system",
        lambda sdata, coordinate_system: ["shape_global"] if coordinate_system == "global" else ["shape_local"],
    )
    monkeypatch.setattr(viewer_widget_module, "get_shape_column_color_source_options", lambda sdata, shapes_name: [])
    monkeypatch.setattr(viewer_widget_module, "get_annotating_table_names", lambda sdata, element_name: [])
    _patch_linked_tables(monkeypatch)
    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "ensure_shapes_loaded",
        lambda sdata, shapes_name, coordinate_system: (
            recorded_calls.append((sdata, shapes_name, coordinate_system))
            or SimpleNamespace(
                layer=fake_layer,
                created=True,
                value_kind=None,
                palette_source=None,
                coercion_applied=False,
                skipped_geometry_count=0,
                shapes_rendering_mode="shapes",
            )
        ),
    )
    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "activate_layer",
        lambda layer: activated_layers.append(layer) or True,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    choose(widget.coordinate_system_input, "local")
    shape_card = widget.shape_cards[0]

    shape_card.primary_load_button.click()

    assert recorded_calls == [(fake_sdata, "shape_local", "local")]
    assert activated_layers == [fake_layer]


def test_viewer_widget_primary_shapes_load_reports_skipped_geometry_warning(qtbot, monkeypatch) -> None:
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    fake_sdata = object()
    fake_layer = object()

    qtbot.addWidget(widget)

    _patch_coordinate_system_names(monkeypatch, ["global"])
    monkeypatch.setattr(viewer_widget_module, "_get_labels_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(viewer_widget_module, "_get_images_in_coordinate_system", lambda sdata, coordinate_system: [])
    monkeypatch.setattr(
        viewer_widget_module, "_get_shapes_in_coordinate_system", lambda sdata, coordinate_system: ["cells"]
    )
    monkeypatch.setattr(viewer_widget_module, "get_shape_column_color_source_options", lambda sdata, shapes_name: [])
    monkeypatch.setattr(viewer_widget_module, "get_annotating_table_names", lambda sdata, element_name: [])
    _patch_linked_tables(monkeypatch)
    monkeypatch.setattr(
        widget.app_state.viewer_adapter,
        "ensure_shapes_loaded",
        lambda sdata, shapes_name, coordinate_system: SimpleNamespace(
            layer=fake_layer,
            created=True,
            value_kind=None,
            palette_source=None,
            coercion_applied=False,
            skipped_geometry_count=2,
            shapes_rendering_mode="shapes",
        ),
    )
    monkeypatch.setattr(widget.app_state.viewer_adapter, "activate_layer", lambda layer: True)
    widget.app_state.viewer_adapter.register_shapes_layer(
        fake_layer,
        sdata=fake_sdata,
        shapes_name="cells",
        coordinate_system="global",
        skipped_geometry_count=2,
    )

    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(fake_sdata)

    widget.shape_cards[0].primary_load_button.click()

    _assert_action_feedback_card(widget, title="Shapes Layer Created With Warning", kind="warning")
    assert "point-radius shapes as napari points" not in widget.global_action_feedback_label.text()
    assert "Skipped 2 empty, invalid, or unsupported geometries" in widget.global_action_feedback_label.text()


def _show_shapes_card(qtbot, sdata: object) -> tuple[DummyViewer, ViewerWidget, object]:
    """Show `sdata` in a Viewer widget, and return its first shapes card."""
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)
    return viewer, widget, widget.shape_cards[0]


def test_viewer_widget_shapes_row_click_activates_its_layer_and_highlights_the_active_row(qtbot) -> None:
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    card.primary_load_button.click()
    _add_shape_column(card, "score")
    primary_row = card.primary_row
    score_row = card.styled_rows[0]

    # The layer loaded last is active, and its row is highlighted.
    assert viewer.layers.selection.active is score_row.binding.layer
    assert not primary_row.is_active
    assert score_row.is_active

    primary_row.activation_requested.emit()

    assert viewer.layers.selection.active is primary_row.binding.layer
    assert primary_row.is_active
    assert not score_row.is_active

    # A layer made active in napari's layer list is highlighted too.
    viewer.layers.selection.select_only(score_row.binding.layer)

    assert not primary_row.is_active
    assert score_row.is_active

    # A click whose binding is no longer the one registered for its layer is dropped.
    card.layer_activation_requested.emit(replace(primary_row.binding))

    assert viewer.layers.selection.active is score_row.binding.layer


def test_viewer_widget_shapes_cards_rebuilt_after_a_save_highlight_the_active_layer(qtbot) -> None:
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    _viewer, widget, card = _show_shapes_card(qtbot, sdata)
    card.primary_load_button.click()
    _add_shape_column(card, "score")
    card.primary_row.activation_requested.emit()

    # The save rebuilds the shapes cards, and the colored layer; the primary layer stays active.
    widget.app_state.emit_shapes_element_written(
        ShapesElementWrittenEvent(sdata=sdata, shapes_name="cells", coordinate_system="global")
    )

    new_card = widget.shape_cards[0]
    assert new_card is not card
    assert new_card.primary_row.is_active
    assert [row.is_active for row in new_card.styled_rows] == [False]


class _RecordingRemovalParticipant:
    """A primary shapes layer removal participant that records each request and answers with `answer(request)`."""

    def __init__(self, answer: Callable[[PrimaryShapesLayerRemovalRequest], bool]) -> None:
        self.requests: list[PrimaryShapesLayerRemovalRequest] = []
        self._answer = answer

    def prepare_primary_shapes_layer_removal(self, request: PrimaryShapesLayerRemovalRequest) -> bool:
        self.requests.append(request)
        return self._answer(request)


def _register_removal_participant(
    widget: ViewerWidget,
    answer: Callable[[PrimaryShapesLayerRemovalRequest], bool],
) -> _RecordingRemovalParticipant:
    """Register a recording removal participant on the widget's app state, in place of the Annotation widget."""
    participant = _RecordingRemovalParticipant(answer)
    widget.app_state.register_primary_shapes_layer_removal_participant(participant)
    return participant


def test_viewer_widget_shapes_primary_row_follows_load_visibility_and_removal(qtbot) -> None:
    viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata())
    card.primary_load_button.click()
    layer = viewer.layers[0]
    row = card.primary_row

    # The row shows the element name, not the layer name.
    layer.name = "renamed in napari"
    assert row.display_label == "cells"
    assert row.remove_button.accessibleName() == "Remove shapes layer cells from viewer"

    row.visibility_button.click()
    assert layer.visible is False
    assert not row.visibility_button.isChecked()

    layer.visible = True
    assert row.visibility_button.isChecked()

    row.remove_button.click()

    assert len(viewer.layers) == 0
    assert card.primary_row is None
    assert not card.primary_load_row.isHidden()
    _assert_action_feedback_card(widget, title="Shapes Layer Removed", kind="success")
    assert 'Removed shapes layer for "cells" from the viewer.' in widget.global_action_feedback_label.text()

    # A primary layer removed in napari also brings the load button back.
    card.primary_load_button.click()
    layer = viewer.layers[0]
    assert card.primary_row is not None
    viewer.layers.remove(layer)
    viewer.layers.events.removed.emit(layer)

    assert card.primary_row is None
    assert not card.primary_load_row.isHidden()


def test_viewer_widget_shapes_styled_rows_follow_visibility_removal_and_remove_all(qtbot) -> None:
    viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"]))
    card.primary_load_button.click()
    primary_layer = viewer.layers[0]
    primary_row = card.primary_row
    _add_shape_column(card, "cell_type")
    _add_shape_column(card, "score")
    cell_type_layer = viewer.layers[1]

    assert _row_labels(card.styled_rows) == ["cell_type · column", "score · column"]
    assert card.available_source_names == ("free_text",)

    row = card.styled_rows[0]
    row.visibility_button.click()
    assert cell_type_layer.visible is False
    assert not row.visibility_button.isChecked()
    cell_type_layer.visible = True
    assert row.visibility_button.isChecked()

    row.remove_button.click()

    assert [layer.name for layer in viewer.layers] == ["cells", "cells[column: score]"]
    assert _row_labels(card.styled_rows) == ["score · column"]
    assert card.available_source_names == ("cell_type", "free_text")
    _assert_action_feedback_card(widget, title="Colored Layer Removed", kind="success")
    assert 'Removed colored layer "column: cell_type" from shapes element "cells".' in (
        widget.global_action_feedback_label.text()
    )

    card.styled_layer_list.remove_all_button.click()

    assert list(viewer.layers) == [primary_layer]
    assert card.styled_rows == []
    assert card.primary_row is primary_row
    _assert_action_feedback_card(widget, title="Colored Layers Removed", kind="success")
    assert 'Removed all colored layers of shapes element "cells".' in widget.global_action_feedback_label.text()


def test_viewer_widget_failed_first_styled_shapes_load_shows_error_and_no_row(qtbot) -> None:
    """A column whose first coloring fails leaves no layer and no row, and stays offered."""
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    assert "score" in card.available_source_names
    # The column changes after it was discovered, and can no longer color a layer.
    sdata.shapes["cells"]["score"] = np.nan

    _add_shape_column(card, "score")

    assert len(viewer.layers) == 0
    assert card.styled_rows == []
    assert "score" in card.available_source_names
    assert card.color_source_value_input.text() == "score"
    _assert_action_feedback_card(widget, title="Colored Layer Error", kind="error")


def test_viewer_widget_shapes_cards_show_layers_loaded_before_the_widget(qtbot) -> None:
    viewer = DummyViewer()
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    app_state = app_state_module.get_or_create_app_state(viewer)
    app_state.set_sdata(sdata)
    spec = ShapeColumnColorSourceSpec(source_kind="shape_column", value_key="cell_type")
    primary_layer = app_state.viewer_adapter.ensure_shapes_loaded(sdata, "cells", "global").layer
    styled_layer = app_state.viewer_adapter.ensure_styled_shapes_loaded(sdata, "cells", "global", spec).layer

    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    card = widget.shape_cards[0]

    assert card.primary_row is not None
    assert card.primary_row.binding.layer is primary_layer
    assert card.primary_load_row.isHidden()
    assert [row.binding.layer for row in card.styled_rows] == [styled_layer]
    assert card.loaded_styled_specs == (spec,)
    assert "cell_type" not in card.available_source_names


def test_viewer_widget_shapes_card_shows_rows_of_point_radius_layers(qtbot) -> None:
    geodataframe = gpd.GeoDataFrame(
        {"radius": [1.0, 2.0], "cell_type": pd.Categorical(["T", "B"], categories=["T", "B"])},
        geometry=[Point(0, 0), Point(5, 5)],
        index=["cell_1", "cell_2"],
    )
    viewer, _widget, card = _show_shapes_card(qtbot, _make_shapes_sdata(geodataframe))

    card.primary_load_button.click()
    _add_shape_column(card, "cell_type")

    primary_layer, styled_layer = viewer.layers
    assert isinstance(primary_layer, Points)
    assert isinstance(styled_layer, Points)
    assert card.primary_row.binding.layer is primary_layer
    assert [row.binding.layer for row in card.styled_rows] == [styled_layer]
    assert _row_labels(card.styled_rows) == ["cell_type · column"]
    # A layer rendered as `Points` is always filled, so its row has no Fill checkbox.
    spec = ShapeColumnColorSourceSpec(source_kind="shape_column", value_key="cell_type")
    assert card.styled_layer_list.fill_checkbox_for(spec) is None


def test_viewer_widget_reports_duplicate_primary_shapes_membership_without_replacing_rows(qtbot) -> None:
    viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata())
    card.primary_load_button.click()
    primary_row = card.primary_row

    duplicate_layer = Shapes([np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0]])], shape_type="polygon", name="duplicate")
    viewer.layers.append(duplicate_layer)
    widget.app_state.viewer_adapter.register_shapes_layer(
        duplicate_layer,
        sdata=widget.app_state.sdata,
        shapes_name="cells",
        coordinate_system="global",
    )

    assert card.primary_row is primary_row
    assert not card.membership_warning_label.isHidden()
    assert "multiple live primary layers" in card.membership_warning_label.text()
    assert not card.primary_container.isEnabled()
    assert not card.styled_layer_list.isEnabled()
    assert not card.color_source_value_input.isEnabled()
    _assert_action_feedback_card(widget, title="Shapes Membership Error", kind="error")

    viewer.layers.remove(duplicate_layer)
    viewer.layers.events.removed.emit(duplicate_layer)

    assert card.membership_warning_label.isHidden()
    assert card.primary_container.isEnabled()
    assert card.color_source_value_input.isEnabled()


def test_viewer_widget_primary_shapes_removal_removes_neither_of_two_live_primary_layers(qtbot) -> None:
    viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata())
    card.primary_load_button.click()
    primary_layer = viewer.layers[0]
    duplicate_layer = Shapes([np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0]])], shape_type="polygon", name="duplicate")
    viewer.layers.append(duplicate_layer)
    widget.app_state.viewer_adapter.register_shapes_layer(
        duplicate_layer,
        sdata=widget.app_state.sdata,
        shapes_name="cells",
        coordinate_system="global",
    )

    participant = _register_removal_participant(widget, lambda _request: True)

    # The membership error disables the primary row, so send the intent as a
    # row clicked just before the duplicate appeared would.
    card.primary_remove_requested.emit("cells")

    assert list(viewer.layers) == [primary_layer, duplicate_layer]
    _assert_action_feedback_card(widget, title="Shapes Layer Error", kind="error")
    assert "multiple live primary layers" in widget.global_action_feedback_label.text()
    # The error comes before the question: nobody is asked about a layer that is not removed.
    assert participant.requests == []


def test_viewer_widget_primary_shapes_removal_asks_the_removal_participant_first(qtbot) -> None:
    viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata())
    card.primary_load_button.click()
    layer = viewer.layers[0]
    row = card.primary_row
    answers = [False, True]
    participant = _register_removal_participant(widget, lambda _request: answers.pop(0))
    feedback = widget.global_action_feedback_label.text()

    row.remove_button.click()

    (request,) = participant.requests
    assert request.sdata is widget.app_state.sdata
    assert request.shapes_name == "cells"
    assert request.coordinate_system == "global"
    assert request.layer is layer
    # A no keeps the layer and the row, and shows nothing.
    assert list(viewer.layers) == [layer]
    assert card.primary_row is row
    assert widget.global_action_feedback_label.text() == feedback

    row.remove_button.click()

    assert len(participant.requests) == 2
    assert len(viewer.layers) == 0
    assert card.primary_row is None
    _assert_action_feedback_card(widget, title="Shapes Layer Removed", kind="success")


def test_viewer_widget_primary_shapes_removal_removes_nothing_when_the_layer_changes_during_the_question(
    qtbot,
) -> None:
    viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata())
    card.primary_load_button.click()
    layer = viewer.layers[0]
    adapter = widget.app_state.viewer_adapter
    feedback = widget.global_action_feedback_label.text()
    replacements: list[object] = []

    def replace_layer_and_accept(request: PrimaryShapesLayerRemovalRequest) -> bool:
        # The question's dialog runs an event loop, in which the primary layer can
        # be replaced, as a reload does. The user then accepts removing the old one.
        adapter.remove_shapes_layer(request.sdata, request.shapes_name, request.coordinate_system)
        result = adapter.ensure_shapes_loaded(request.sdata, request.shapes_name, request.coordinate_system)
        replacements.append(result.layer)
        return True

    _register_removal_participant(widget, replace_layer_and_accept)

    card.primary_row.remove_button.click()

    (replacement,) = replacements
    assert replacement is not layer
    assert list(viewer.layers) == [replacement]
    assert card.primary_row.binding.layer is replacement
    assert widget.global_action_feedback_label.text() == feedback


def test_viewer_widget_primary_shapes_removal_asks_nothing_without_a_live_primary_layer(qtbot) -> None:
    _viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata())
    participant = _register_removal_participant(widget, lambda _request: True)

    # As a row clicked just before its layer was removed in napari.
    card.primary_remove_requested.emit("cells")

    assert participant.requests == []
    assert card.primary_row is None


def test_viewer_widget_primary_labels_removal_never_asks_the_removal_participant(qtbot, sdata_blobs) -> None:
    viewer, widget, card = _show_labels_with_styled_layers(qtbot, sdata_blobs)
    card.primary_load_button.click()
    participant = _register_removal_participant(widget, lambda _request: False)

    card.primary_row.remove_button.click()

    assert participant.requests == []
    assert len(viewer.layers) == 0
    _assert_action_feedback_card(widget, title="Labels Layer Removed", kind="success")


def test_viewer_widget_rebuilds_and_clear_dispose_shapes_rows(qtbot) -> None:
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    card.primary_load_button.click()
    _add_shape_column(card, "cell_type")
    primary_layer, styled_layer = viewer.layers
    stale_rows = [card.primary_row, card.styled_rows[0]]

    # The full rebuild, for example on a coordinate-system change.
    widget._rebuild_shapes_cards(sdata, ["cells"], {})
    rebuilt_card = widget.shape_cards[0]
    primary_layer.visible = False
    styled_layer.visible = False

    assert all(row.visibility_button.isChecked() for row in stale_rows)
    assert not rebuilt_card.primary_row.visibility_button.isChecked()
    assert not rebuilt_card.styled_rows[0].visibility_button.isChecked()

    # The rebuild of the shapes section alone, after a save in Shapes Annotation.
    stale_rows = [rebuilt_card.primary_row, rebuilt_card.styled_rows[0]]
    widget.app_state.emit_shapes_element_written(
        ShapesElementWrittenEvent(sdata=sdata, shapes_name="cells", coordinate_system="global")
    )
    written_card = widget.shape_cards[0]
    # The save also replaces the styled layer with one rebuilt in its place.
    assert viewer.layers[0] is primary_layer
    assert viewer.layers[1] is not styled_layer
    styled_layer = viewer.layers[1]
    primary_layer.visible = True
    styled_layer.visible = True

    assert written_card is not rebuilt_card
    assert not any(row.visibility_button.isChecked() for row in stale_rows)
    assert written_card.primary_row.visibility_button.isChecked()
    assert written_card.styled_rows[0].visibility_button.isChecked()

    stale_rows = [written_card.primary_row, written_card.styled_rows[0]]
    widget._clear_cards()
    primary_layer.visible = False
    styled_layer.visible = False

    assert all(row.visibility_button.isChecked() for row in stale_rows)


def _shape_column(value_key: str) -> ShapeColumnColorSourceSpec:
    return ShapeColumnColorSourceSpec(source_kind="shape_column", value_key=value_key)


def test_viewer_widget_fill_checkbox_fills_only_its_layer_and_keeps_it(qtbot) -> None:
    viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"]))
    adapter = widget.app_state.viewer_adapter
    _add_shape_column(card, "cell_type")
    _add_shape_column(card, "score")
    cell_type_layer, score_layer = viewer.layers
    # A restyle keeps a name the user gave the layer in napari.
    cell_type_layer.name = "renamed in napari"
    feedback = widget.global_action_feedback_label.text()

    card.styled_layer_list.fill_checkbox_for(_shape_column("cell_type")).click()

    assert list(viewer.layers) == [cell_type_layer, score_layer]
    assert cell_type_layer.name == "renamed in napari"
    assert adapter.layer_bindings.get_binding(cell_type_layer).fill is True
    np.testing.assert_allclose(cell_type_layer.face_color[:, 3], np.full(len(cell_type_layer.data), SHAPES_FACE_ALPHA))
    np.testing.assert_allclose(score_layer.face_color[:, 3], np.zeros(len(score_layer.data)))
    # The binding was replaced, so the row was rebuilt with its new state.
    assert card.styled_layer_list.fill_checkbox_for(_shape_column("cell_type")).isChecked()
    assert not card.styled_layer_list.fill_checkbox_for(_shape_column("score")).isChecked()
    # A Fill change shows no status card.
    assert widget.global_action_feedback_label.text() == feedback

    card.styled_layer_list.fill_checkbox_for(_shape_column("cell_type")).click()

    assert adapter.layer_bindings.get_binding(cell_type_layer).fill is False
    np.testing.assert_allclose(cell_type_layer.face_color[:, 3], np.zeros(len(cell_type_layer.data)))
    assert not card.styled_layer_list.fill_checkbox_for(_shape_column("cell_type")).isChecked()


def test_viewer_widget_failed_fill_change_keeps_the_layer_and_shows_the_row_warning(qtbot) -> None:
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    adapter = widget.app_state.viewer_adapter
    _add_shape_column(card, "score")
    layer = viewer.layers[0]
    binding = adapter.layer_bindings.get_binding(layer)
    feedback = widget.global_action_feedback_label.text()
    # The column changes after it was loaded, and can no longer color a layer.
    sdata.shapes["cells"]["score"] = np.nan
    fill_checkbox = card.styled_layer_list.fill_checkbox_for(_shape_column("score"))

    fill_checkbox.click()

    assert list(viewer.layers) == [layer]
    assert adapter.layer_bindings.get_binding(layer) is binding
    assert card.styled_layer_list.fill_checkbox_for(_shape_column("score")) is fill_checkbox
    assert not fill_checkbox.isChecked()
    assert card.styled_rows[0].warning_message is not None
    assert widget.global_action_feedback_label.text() == feedback

    # A later Fill change that succeeds clears the warning.
    sdata.shapes["cells"]["score"] = [0.0, 1.0]
    fill_checkbox.click()

    assert adapter.layer_bindings.get_binding(layer).fill is True
    assert card.styled_rows[0].warning_message is None


def test_viewer_widget_fill_intent_for_the_current_state_restyles_nothing(qtbot, monkeypatch) -> None:
    viewer, widget, card = _show_shapes_card(qtbot, _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"]))
    adapter = widget.app_state.viewer_adapter
    _add_shape_column(card, "cell_type")
    layer = viewer.layers[0]
    binding = adapter.layer_bindings.get_binding(layer)
    restyles: list[object] = []
    monkeypatch.setattr(adapter, "ensure_styled_shapes_loaded", lambda *args, **kwargs: restyles.append(args))

    card.styled_source_fill_requested.emit("cells", _shape_column("cell_type"), False)

    assert restyles == []
    assert adapter.layer_bindings.get_binding(layer) is binding
    assert not card.styled_layer_list.fill_checkbox_for(_shape_column("cell_type")).isChecked()


def _fail_a_fill_change(card: object, sdata: SimpleNamespace, shapes_name: str) -> None:
    """Give the loaded `score` row of `shapes_name` a warning, through a Fill change that fails."""
    sdata.shapes[shapes_name]["score"] = np.nan
    card.styled_layer_list.fill_checkbox_for(_shape_column("score")).click()
    assert card.styled_source_warnings


@pytest.mark.parametrize(
    ("event_type", "emitter_name"),
    [
        (ShapesElementWrittenEvent, "emit_shapes_element_written"),
        (ShapesElementReloadedEvent, "emit_shapes_element_reloaded"),
    ],
)
def test_viewer_widget_shapes_save_or_reload_keeps_the_row_warnings_of_loaded_layers(
    qtbot,
    event_type,
    emitter_name,
) -> None:
    cells = _make_colorable_shapes_sdata(shapes_name="cells", cell_type_colors=["red", "blue"])
    nuclei = _make_colorable_shapes_sdata(shapes_name="nuclei", cell_type_colors=["red", "blue"])
    sdata = SimpleNamespace(shapes={**cells.shapes, **nuclei.shapes}, tables={})
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)
    cards = {card.shapes_name: card for card in widget.shape_cards}
    for shapes_name, card in cards.items():
        _add_shape_column(card, "score")
        _fail_a_fill_change(card, sdata, shapes_name)
    warnings = {shapes_name: card.styled_source_warnings for shapes_name, card in cards.items()}

    # Saving or reloading `cells` rebuilds every shapes card.
    getattr(widget.app_state, emitter_name)(event_type(sdata=sdata, shapes_name="cells", coordinate_system="global"))

    new_cards = {card.shapes_name: card for card in widget.shape_cards}
    assert all(new_cards[shapes_name] is not card for shapes_name, card in cards.items())
    # The other element's warning is carried over.
    assert new_cards["nuclei"].styled_source_warnings == warnings["nuclei"]
    assert new_cards["nuclei"].styled_rows[0].warning_message == warnings["nuclei"][_shape_column("score")]
    # The saved element's layer is rebuilt, and the rebuild fails as the Fill change
    # did: its column still holds only missing values. So the layer is removed, and
    # with it its row and its warning.
    assert len(new_cards["cells"].styled_rows) == 0
    assert new_cards["cells"].styled_source_warnings == {}


def test_viewer_widget_full_refresh_drops_the_shapes_row_warnings(qtbot) -> None:
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    _viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_shape_column(card, "score")
    _fail_a_fill_change(card, sdata, "cells")

    # The full refresh, as after a coordinate-system change or a new SpatialData
    # object. Those also remove the layers; here the layer stays, which shows
    # that the full refresh itself carries no warning over.
    widget._refresh_coordinate_system_content()

    new_card = widget.shape_cards[0]
    assert new_card is not card
    assert len(new_card.styled_rows) == 1
    assert new_card.styled_source_warnings == {}


def _make_edited_colorable_shapes_element() -> gpd.GeoDataFrame:
    """Return the `cells` element of `_make_colorable_shapes_sdata()` after a save that deleted `cell_1` and added two shapes."""
    geodataframe = gpd.GeoDataFrame(
        {
            "cell_type": pd.Categorical(["B", "T", "B"], categories=["T", "B"]),
            "score": [1.0, 0.5, 0.0],
            "free_text": ["beta", "gamma", "delta"],
            "cell_type_colors": ["blue", "red", "blue"],
        },
        geometry=[
            Polygon([(5, 0), (9, 0), (9, 4), (5, 4), (5, 0)]),
            Polygon([(10, 0), (14, 0), (14, 4), (10, 4), (10, 0)]),
            Polygon([(15, 0), (19, 0), (19, 4), (15, 4), (15, 0)]),
        ],
        index=["cell_2", "cell_3", "cell_4"],
    )
    return ShapesModel.parse(geodataframe, transformations={"global": Identity()})


def _make_table_backed_shapes_element(instance_ids: list[str]) -> gpd.GeoDataFrame:
    """Return the `cells` element of `_make_table_backed_shapes_sdata()` with one square per instance, as after a save."""
    geodataframe = gpd.GeoDataFrame(
        {"instance_id": instance_ids, "score": [float(position) for position in range(len(instance_ids))]},
        geometry=[
            Polygon([(5 * position, 0), (5 * position + 4, 0), (5 * position + 4, 4), (5 * position, 4)])
            for position in range(len(instance_ids))
        ],
        index=instance_ids,
    )
    geodataframe.index.name = "instance_id"
    return ShapesModel.parse(geodataframe, transformations={"global": Identity()})


def _emit_cells_written(widget: ViewerWidget, sdata: object) -> None:
    """Report a save of the `cells` element in Shapes Annotation."""
    widget.app_state.emit_shapes_element_written(
        ShapesElementWrittenEvent(sdata=sdata, shapes_name="cells", coordinate_system="global")
    )


@pytest.mark.parametrize(
    ("event_type", "emitter_name"),
    [
        (ShapesElementWrittenEvent, "emit_shapes_element_written"),
        (ShapesElementReloadedEvent, "emit_shapes_element_reloaded"),
    ],
)
def test_viewer_widget_shapes_save_or_reload_rebuilds_the_styled_layers_of_the_element_in_their_place(
    qtbot,
    event_type,
    emitter_name,
) -> None:
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    adapter = widget.app_state.viewer_adapter
    card.primary_load_button.click()
    _add_shape_column(card, "cell_type")
    _add_shape_column(card, "score")
    primary_layer, cell_type_layer, score_layer = viewer.layers
    primary_binding = adapter.layer_bindings.get_binding(primary_layer)
    card.styled_layer_list.fill_checkbox_for(_shape_column("cell_type")).click()
    # A name the user gave the layer in napari.
    cell_type_layer.name = "my cell types"
    feedback = widget.global_action_feedback_label.text()
    sdata.shapes["cells"] = _make_edited_colorable_shapes_element()

    getattr(widget.app_state, emitter_name)(event_type(sdata=sdata, shapes_name="cells", coordinate_system="global"))

    new_card = widget.shape_cards[0]
    rebuilt_cell_type_layer, rebuilt_score_layer = viewer.layers[1:]
    assert rebuilt_cell_type_layer is not cell_type_layer
    assert rebuilt_score_layer is not score_layer
    # Built from the current geometry: one shape deleted and two added.
    assert len(rebuilt_cell_type_layer.data) == 3
    assert len(rebuilt_score_layer.data) == 3
    assert rebuilt_cell_type_layer.name == "my cell types"
    # The rows show the rebuilt layers, and the filled one keeps its Fill.
    assert [row.binding.layer for row in new_card.styled_rows] == [rebuilt_cell_type_layer, rebuilt_score_layer]
    assert adapter.layer_bindings.get_binding(rebuilt_cell_type_layer).fill is True
    assert new_card.styled_layer_list.fill_checkbox_for(_shape_column("cell_type")).isChecked()
    assert not new_card.styled_layer_list.fill_checkbox_for(_shape_column("score")).isChecked()
    # The Viewer leaves the primary layer to Shapes Annotation.
    assert viewer.layers[0] is primary_layer
    assert adapter.layer_bindings.get_binding(primary_layer) is primary_binding
    # A rebuild that succeeds shows no status card.
    assert new_card.styled_source_warnings == {}
    assert widget.global_action_feedback_label.text() == feedback


def test_viewer_widget_shapes_save_rebuilds_a_table_backed_layer_or_removes_it_when_the_table_has_rows_of_deleted_shapes(
    qtbot,
) -> None:
    sdata = _make_table_backed_shapes_sdata()
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_color_source(card, "obs_column", "cell_type")
    _add_shape_column(card, "score")
    table_layer, score_layer = viewer.layers

    # A save that adds a shape, which has no table row.
    sdata.shapes["cells"] = _make_table_backed_shapes_element(["cell_1", "cell_2", "cell_3"])
    _emit_cells_written(widget, sdata)

    rebuilt_table_layer, rebuilt_score_layer = viewer.layers
    assert rebuilt_table_layer is not table_layer
    assert len(rebuilt_table_layer.data) == 3
    assert widget.shape_cards[0].styled_source_warnings == {}

    # A save that deletes `cell_1`. Shapes Annotation does not update the table,
    # which still has a row for it, so the table no longer matches the shapes.
    sdata.shapes["cells"] = _make_table_backed_shapes_element(["cell_2", "cell_3"])
    _emit_cells_written(widget, sdata)

    new_card = widget.shape_cards[0]
    # The table-backed layer cannot be rebuilt, so it is removed, and with it its row.
    assert rebuilt_table_layer not in viewer.layers
    assert [row.binding.style_spec for row in new_card.styled_rows] == [_shape_column("score")]
    # The failure does not stop the element's shapes-column layer from being rebuilt.
    assert len(viewer.layers) == 1
    assert viewer.layers[0] is not rebuilt_score_layer
    assert len(viewer.layers[0].data) == 2
    assert new_card.styled_source_warnings == {}
    # One status card names the removed layer and the table's error.
    feedback = widget.global_action_feedback_label.text()
    assert "Colored Layer Removed" in feedback
    assert "not present" in feedback

    # Once the table no longer has a row for `cell_1`, the source can be picked again.
    table = sdata.tables["table"]
    sdata.tables["table"] = table[(table.obs["instance_id"] != "cell_1").to_numpy()].copy()
    _add_color_source(new_card, "obs_column", "cell_type")

    assert len(viewer.layers) == 2
    assert len(viewer.layers[1].data) == 2


def test_viewer_widget_shapes_reload_without_the_colored_column_removes_the_layer_and_shows_a_status_card(
    qtbot,
) -> None:
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_shape_column(card, "score")
    # A save in Shapes Annotation keeps every column, but a reload can lose one
    # when the store changed on disk. `drop` keeps the element's transformations.
    sdata.shapes["cells"] = sdata.shapes["cells"].drop(columns=["score"])

    widget.app_state.emit_shapes_element_reloaded(
        ShapesElementReloadedEvent(sdata=sdata, shapes_name="cells", coordinate_system="global")
    )

    new_card = widget.shape_cards[0]
    assert list(viewer.layers) == []
    assert len(new_card.styled_rows) == 0
    assert new_card.styled_source_warnings == {}
    feedback = widget.global_action_feedback_label.text()
    assert "Colored Layer Removed" in feedback
    assert "score" in feedback


def test_viewer_widget_shapes_save_clears_the_warning_of_a_layer_it_rebuilds(qtbot) -> None:
    sdata = _make_colorable_shapes_sdata(cell_type_colors=["red", "blue"])
    viewer, widget, card = _show_shapes_card(qtbot, sdata)
    _add_shape_column(card, "score")
    _fail_a_fill_change(card, sdata, "cells")
    layer = viewer.layers[0]
    # The saved element's column has values again.
    sdata.shapes["cells"]["score"] = [0.0, 1.0]

    _emit_cells_written(widget, sdata)

    new_card = widget.shape_cards[0]
    assert viewer.layers[0] is not layer
    # The carried-over warning is cleared by the rebuild.
    assert new_card.styled_source_warnings == {}
    assert new_card.styled_rows[0].warning_message is None


def test_viewer_widget_shapes_save_leaves_the_styled_layers_of_other_elements_alone(qtbot) -> None:
    cells = _make_colorable_shapes_sdata(shapes_name="cells", cell_type_colors=["red", "blue"])
    nuclei = _make_colorable_shapes_sdata(shapes_name="nuclei", cell_type_colors=["red", "blue"])
    sdata = SimpleNamespace(shapes={**cells.shapes, **nuclei.shapes}, tables={})
    viewer = DummyViewer()
    widget = ViewerWidget(viewer)
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget.app_state.sdata_changed):
        widget.app_state.set_sdata(sdata)
    cards = {card.shapes_name: card for card in widget.shape_cards}
    _add_shape_column(cards["cells"], "score")
    _add_shape_column(cards["nuclei"], "score")
    cells_layer, nuclei_layer = viewer.layers

    _emit_cells_written(widget, sdata)

    assert viewer.layers[0] is not cells_layer
    assert viewer.layers[1] is nuclei_layer


def test_viewer_widget_shares_app_state_for_same_viewer(qtbot) -> None:
    viewer = DummyViewer()
    first = ViewerWidget(viewer)
    second = ViewerWidget(viewer)

    qtbot.addWidget(first)
    qtbot.addWidget(second)

    assert first.app_state is second.app_state

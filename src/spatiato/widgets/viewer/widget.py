from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd
from harpy.io import read_zarr
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_object_dtype, is_string_dtype
from qtpy.QtCore import QSignalBlocker, Qt, QTimer
from qtpy.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QLabel,
    QLayout,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from spatiato._app_state import (
    OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
    SET_SDATA_COORDINATE_SYSTEM_SOURCE,
    CoordinateSystemChangedEvent,
    PrimaryShapesLayerRemovalRequest,
    ShapesElementReloadedEvent,
    ShapesElementWrittenEvent,
    SpatiatoAppState,
    TableStateChangedEvent,
    get_or_create_app_state,
)
from spatiato.core._color_source import TableColorSourceSpec
from spatiato.core.color_source_options import get_shape_column_color_source_options
from spatiato.core.persistence import TableComponentPath
from spatiato.core.spatialdata import (
    get_annotating_table_names,
    get_coordinate_system_names_from_sdata,
    get_image_channel_names_from_sdata,
    get_spatialdata_image_options_for_coordinate_system_from_sdata,
    get_spatialdata_labels_options_for_coordinate_system_from_sdata,
    get_spatialdata_points_options_for_coordinate_system_from_sdata,
    get_spatialdata_shapes_options_for_coordinate_system_from_sdata,
)
from spatiato.viewer.adapter import BaseLayerBinding, ImageLayerBinding, LabelsLayerBinding, ShapesLayerBinding
from spatiato.viewer.points_styling import PointsLoadResult
from spatiato.widgets.common.icons import create_header_logo
from spatiato.widgets.common.image_layer_row import (
    _normalized_color_or_none,
    _solid_color_from_layer,
)
from spatiato.widgets.common.inputs import CompactComboBox
from spatiato.widgets.common.labels import create_form_label
from spatiato.widgets.common.root_style import apply_scroll_content_surface, apply_widget_root_style
from spatiato.widgets.common.status_card import StatusCardKind, set_status_card
from spatiato.widgets.common.stylesheets import ACTION_BUTTON_STYLESHEET
from spatiato.widgets.common.text import format_feedback_identifier
from spatiato.widgets.common.theme import WIDGET_MIN_WIDTH
from spatiato.widgets.spatialdata_replacement_dialog import confirm_spatialdata_replacement
from spatiato.widgets.viewer._table_color_sources import LinkedTableColorSources
from spatiato.widgets.viewer.disclosure import (
    _CollapsibleSectionWidget,
    _DisclosureElementList,
    _DisclosureElementWidget,
)
from spatiato.widgets.viewer.image_widget import _ImageCardWidget
from spatiato.widgets.viewer.labels_widget import _LabelsCardWidget
from spatiato.widgets.viewer.points_controller import PointsController, PointsLoadRequest, PointsValueSource
from spatiato.widgets.viewer.points_widget import PointsValueWidget
from spatiato.widgets.viewer.shapes_widget import _ShapesCardWidget
from spatiato.widgets.viewer.status_card import (
    _ViewerStatusCardSpec,
    build_image_loaded_card_spec,
    build_points_layer_card_spec,
    build_primary_labels_loaded_card_spec,
    build_primary_shapes_loaded_card_spec,
    build_styled_labels_card_spec,
    build_styled_shapes_card_spec,
    build_styled_shapes_removed_card_spec,
    build_viewer_feedback_card_spec,
)
from spatiato.widgets.viewer.styled_layer_list import StyledLayerBinding, StyleSpec
from spatiato.widgets.viewer.styles import (
    EMPTY_STATE_STYLESHEET,
    INPUT_CONTROL_STYLESHEET,
)
from spatiato.widgets.viewer.tiled_points_controller import TiledPointsController

if TYPE_CHECKING:
    import napari
    from spatialdata import SpatialData


_SUMMARY_COORDINATE_SYSTEM_MAX_LENGTH = 32
_EXPERIMENTAL_TILED_POINTS_ENV = "SPATIATO_EXPERIMENTAL_TILED_POINTS"
_TRUE_ENV_VALUES = frozenset({"1", "on", "true", "yes"})


def _experimental_tiled_points_enabled(explicit: bool | None) -> bool:
    """Resolve the process-start opt-in, allowing an explicit override."""
    if explicit is not None:
        return explicit
    return os.environ.get(_EXPERIMENTAL_TILED_POINTS_ENV, "").strip().casefold() in _TRUE_ENV_VALUES


class ViewerWidget(QWidget):
    """Shared viewer widget backed by `SpatiatoAppState` and `ViewerAdapter`.

    Points use the in-memory backend by default. Pass
    ``experimental_tiled_points=True`` or set
    ``SPATIATO_EXPERIMENTAL_TILED_POINTS=1`` before starting napari to opt
    into the cache-backed tiled renderer for this widget's lifetime.
    """

    # Styled labels and shapes layers that annotation clicks in Object
    # Classification change are restyled once, this long after the last
    # click, instead of once per click.
    _ANNOTATION_RESTYLE_DELAY_MS = 300

    def __init__(
        self,
        napari_viewer: napari.Viewer | None = None,
        *,
        experimental_tiled_points: bool | None = None,
    ) -> None:
        super().__init__()
        self.setObjectName("viewer_widget")
        apply_widget_root_style(self)
        self.setMinimumWidth(WIDGET_MIN_WIDTH)
        self._app_state = get_or_create_app_state(napari_viewer)
        self._experimental_tiled_points = _experimental_tiled_points_enabled(experimental_tiled_points)
        if self._experimental_tiled_points:
            self._points_controller = TiledPointsController(
                self._app_state.viewer_adapter,
                on_state_changed=self._on_points_controller_state_changed,
                on_values_loaded=self._on_points_values_loaded,
            )
        else:
            self._points_controller = PointsController(
                on_state_changed=self._on_points_controller_state_changed,
                on_value_source_loaded=self._on_points_value_source_loaded,
                on_points_loaded=self._on_points_loaded,
            )
        self._last_points_load_request: PointsLoadRequest | None = None
        self._last_points_load_result: PointsLoadResult | None = None
        self._labels_cards: list[_LabelsCardWidget] = []
        # The styled labels and shapes layers that annotation clicks in Object
        # Classification changed, in practice layers colored by `user_class`.
        # They are restyled when the timer fires. Each is keyed by the element
        # name and the color source spec, which together identify one styled
        # layer: SpatialData requires element names to be unique across element
        # types. The dict is used as an ordered set, so repeated clicks add a
        # layer once.
        self._pending_annotation_restyles: dict[tuple[str, StyleSpec], None] = {}
        self._annotation_restyle_timer = QTimer(self)
        self._annotation_restyle_timer.setSingleShot(True)
        self._annotation_restyle_timer.timeout.connect(self._restyle_pending_annotation_layers)
        self._image_cards: list[_ImageCardWidget] = []
        self._shape_cards: list[_ShapesCardWidget] = []
        self._labels_rows: list[_DisclosureElementWidget] = []
        self._image_rows: list[_DisclosureElementWidget] = []
        self._shape_rows: list[_DisclosureElementWidget] = []
        self._expanded_labels_names: set[str] = set()
        self._expanded_image_names: set[str] = set()
        self._expanded_shapes_names: set[str] = set()

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("viewer_widget_scroll_area")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setStyleSheet("QScrollArea { border: 0px; background: transparent; }")

        self.scroll_content = QWidget()
        self.scroll_content.setObjectName("viewer_widget_scroll_content")
        apply_scroll_content_surface(self.scroll_content)
        self.content_layout = QVBoxLayout(self.scroll_content)
        self.content_layout.setContentsMargins(12, 12, 12, 12)
        self.content_layout.setSpacing(10)

        header_logo = create_header_logo("viewer_widget_header_logo")

        self.open_sdata_button = QPushButton("Load SpatialData")
        self.open_sdata_button.setObjectName("viewer_widget_open_sdata_button")
        self.open_sdata_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_sdata_button.setMinimumHeight(28)
        self.open_sdata_button.setStyleSheet(ACTION_BUTTON_STYLESHEET)
        self.open_sdata_button.clicked.connect(self._open_spatialdata)

        self.empty_state_label = QLabel(
            'No SpatialData loaded. Use "Interactive(sdata)" for now; an in-widget open action will follow later.'
        )
        self.empty_state_label.setObjectName("viewer_widget_empty_state")
        self.empty_state_label.setWordWrap(True)
        self.empty_state_label.setStyleSheet(EMPTY_STATE_STYLESHEET)

        self.summary_label = QLabel("No SpatialData loaded.")
        self.summary_label.setObjectName("viewer_widget_summary")
        self.summary_label.setWordWrap(True)

        selector_layout = QFormLayout()
        selector_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # Stretch the fields on every platform: macOS's default keeps them at their size hint.
        selector_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        selector_layout.setHorizontalSpacing(12)
        selector_layout.setVerticalSpacing(10)

        self.coordinate_system_combo = CompactComboBox()
        self.coordinate_system_combo.setObjectName("viewer_widget_coordinate_system_combo")
        self.coordinate_system_combo.currentIndexChanged.connect(self._on_coordinate_system_changed)
        self.coordinate_system_combo.setStyleSheet(INPUT_CONTROL_STYLESHEET)
        selector_layout.addRow(create_form_label("Coordinate system"), self.coordinate_system_combo)

        self.global_action_feedback_label = QLabel("")
        self.global_action_feedback_label.setObjectName("viewer_widget_action_feedback")
        self.global_action_feedback_label.setWordWrap(True)
        self.global_action_feedback_label.hide()

        self.images_empty_label = QLabel("No images available in the selected coordinate system.")
        self.images_empty_label.setObjectName("viewer_widget_images_empty_state")
        self.images_empty_label.setWordWrap(True)
        self.images_empty_label.setStyleSheet(EMPTY_STATE_STYLESHEET)

        self.images_section = _DisclosureElementList(object_name="viewer_widget_images_section")
        self.images_section_layout = self.images_section.rows_layout
        self.images_group = _CollapsibleSectionWidget(
            title="Images",
            object_name="viewer_widget_images_group",
            toggle_object_name="viewer_widget_images_section_toggle",
            expanded=False,
        )
        self.images_group.content_layout.addWidget(self.images_empty_label)
        self.images_group.content_layout.addWidget(self.images_section)
        self.images_section_toggle = self.images_group.toggle_button
        self.images_section_title = self.images_section_toggle

        self.labels_empty_label = QLabel("No labels available in the selected coordinate system.")
        self.labels_empty_label.setObjectName("viewer_widget_labels_empty_state")
        self.labels_empty_label.setWordWrap(True)
        self.labels_empty_label.setStyleSheet(EMPTY_STATE_STYLESHEET)

        self.labels_section = _DisclosureElementList(object_name="viewer_widget_labels_section")
        self.labels_section_layout = self.labels_section.rows_layout
        self.labels_group = _CollapsibleSectionWidget(
            title="Labels",
            object_name="viewer_widget_labels_group",
            toggle_object_name="viewer_widget_labels_section_toggle",
            expanded=False,
        )
        self.labels_group.content_layout.addWidget(self.labels_empty_label)
        self.labels_group.content_layout.addWidget(self.labels_section)
        self.labels_section_toggle = self.labels_group.toggle_button
        self.labels_section_title = self.labels_section_toggle

        self.shapes_empty_label = QLabel("No shapes available in the selected coordinate system.")
        self.shapes_empty_label.setObjectName("viewer_widget_shapes_empty_state")
        self.shapes_empty_label.setWordWrap(True)
        self.shapes_empty_label.setStyleSheet(EMPTY_STATE_STYLESHEET)

        self.shapes_section = _DisclosureElementList(object_name="viewer_widget_shapes_section")
        self.shapes_section_layout = self.shapes_section.rows_layout
        self.shapes_group = _CollapsibleSectionWidget(
            title="Shapes",
            object_name="viewer_widget_shapes_group",
            toggle_object_name="viewer_widget_shapes_section_toggle",
            expanded=False,
        )
        self.shapes_group.content_layout.addWidget(self.shapes_empty_label)
        self.shapes_group.content_layout.addWidget(self.shapes_section)
        self.shapes_section_toggle = self.shapes_group.toggle_button
        self.shapes_section_title = self.shapes_section_toggle

        self.points_empty_label = QLabel("No points available in the selected coordinate system.")
        self.points_empty_label.setObjectName("viewer_widget_points_empty_state")
        self.points_empty_label.setWordWrap(True)
        self.points_empty_label.setStyleSheet(EMPTY_STATE_STYLESHEET)

        self.points_widget = PointsValueWidget()
        self.points_widget.source_changed.connect(self._on_points_source_changed)
        self.points_widget.add_update_requested.connect(self._add_or_update_points_selection)
        self.points_group = _CollapsibleSectionWidget(
            title="Points",
            object_name="viewer_widget_points_group",
            toggle_object_name="viewer_widget_points_section_toggle",
            expanded=False,
        )
        self.points_group.content_layout.addWidget(self.points_empty_label)
        self.points_group.content_layout.addWidget(self.points_widget)
        self.points_section_toggle = self.points_group.toggle_button
        self.points_section_title = self.points_section_toggle
        self.points_section_toggle.toggled.connect(self._on_points_section_toggled)

        self.content_layout.addWidget(header_logo)
        self.content_layout.addWidget(self.open_sdata_button)
        self.content_layout.addWidget(self.empty_state_label)
        self.content_layout.addWidget(self.summary_label)
        self.content_layout.addLayout(selector_layout)
        self.content_layout.addWidget(self.global_action_feedback_label)
        # The sections sit closer together than the rest of the content.
        sections_layout = QVBoxLayout()
        sections_layout.setContentsMargins(0, 0, 0, 0)
        sections_layout.setSpacing(6)
        sections_layout.addWidget(self.images_group)
        sections_layout.addWidget(self.labels_group)
        sections_layout.addWidget(self.shapes_group)
        sections_layout.addWidget(self.points_group)
        self.content_layout.addLayout(sections_layout)
        self.content_layout.addStretch(1)

        self.scroll_area.setWidget(self.scroll_content)
        root_layout.addWidget(self.scroll_area)

        self._app_state.sdata_changed.connect(self._on_sdata_changed)
        self._app_state.coordinate_system_changed.connect(self._on_app_state_coordinate_system_changed)
        # Accepted AnnData table-component changes can alter which tables are
        # linked to labels or shapes elements. Listen through shared app state
        # so the Viewer can refresh those cards without depending on the widget
        # that produced the change.
        self._app_state.table_state_changed.connect(self._on_table_state_changed)
        # Annotation can create/update shapes elements inside the active sdata;
        # refresh only the Viewer shapes section when that happens.
        self._app_state.shapes_element_written.connect(self._on_shapes_element_written)
        self._app_state.shapes_element_reloaded.connect(self._on_shapes_element_reloaded)
        self._app_state.viewer_adapter.image_layers_changed.connect(self._on_image_layers_changed)
        self._app_state.viewer_adapter.labels_layers_changed.connect(self._on_labels_layers_changed)
        self._app_state.viewer_adapter.shapes_layers_changed.connect(self._on_shapes_layers_changed)
        # The cards highlight the row of napari's active layer, whether a row
        # click or napari's layer list made it active.
        self._app_state.viewer_adapter.active_layer_changed.connect(self._on_active_layer_changed)
        self.refresh_from_sdata(self._app_state.sdata)

    def closeEvent(self, event: Any) -> None:
        """Stop points work and pending restyles before the panel is destroyed."""
        self._points_controller.shutdown()
        self._cancel_pending_annotation_restyles()
        super().closeEvent(event)

    @property
    def app_state(self) -> SpatiatoAppState:
        """Return the shared Spatiato app state for this widget."""
        return self._app_state

    @property
    def points_visualization_backend(self) -> Literal["in-memory", "tiled-cache"]:
        """Return the points backend fixed for this widget's lifetime."""
        return "tiled-cache" if self._experimental_tiled_points else "in-memory"

    @property
    def labels_cards(self) -> list[_LabelsCardWidget]:
        """Return the currently visible labels cards."""
        return list(self._labels_cards)

    @property
    def image_cards(self) -> list[_ImageCardWidget]:
        """Return the currently visible image cards."""
        return list(self._image_cards)

    @property
    def shape_cards(self) -> list[_ShapesCardWidget]:
        """Return the currently visible shapes cards."""
        return list(self._shape_cards)

    @property
    def image_rows(self) -> list[_DisclosureElementWidget]:
        """Return the currently visible compact image rows."""
        return list(self._image_rows)

    @property
    def labels_rows(self) -> list[_DisclosureElementWidget]:
        """Return the currently visible compact labels rows."""
        return list(self._labels_rows)

    @property
    def shape_rows(self) -> list[_DisclosureElementWidget]:
        """Return the currently visible compact shapes rows."""
        return list(self._shape_rows)

    def _on_sdata_changed(self, sdata: SpatialData | None) -> None:
        """Refresh the widget when the shared loaded `SpatialData` changes."""
        self.refresh_from_sdata(sdata)

    def _on_coordinate_system_changed(self, index: int) -> None:
        """Publish explicit user coordinate-system changes to shared app state."""
        coordinate_system = self.coordinate_system_combo.itemData(index)
        changed = self._app_state.set_coordinate_system(
            coordinate_system if isinstance(coordinate_system, str) else None,
            source="viewer_widget",
        )
        # changed is True
        #     → app state emits coordinate_system_changed
        #     → the shared event handler synchronizes all widgets
        #
        # changed is False
        #     → no event is emitted
        #     → this initiating widget must restore its own combo
        if not changed:
            self._sync_coordinate_system_combo_selection(self._app_state.coordinate_system)

    def _on_app_state_coordinate_system_changed(self, event: CoordinateSystemChangedEvent) -> None:
        """Refresh the combo and cards when the shared coordinate system changes.

        A change made by `set_sdata(...)` only clears the action feedback:
        `sdata_changed` follows it, and `refresh_from_sdata(...)` then
        refreshes the combo and the cards once, for the new SpatialData object.
        """
        self._clear_action_feedback()
        if event.source == SET_SDATA_COORDINATE_SYSTEM_SOURCE:
            return
        self._sync_coordinate_system_combo_selection(self._app_state.coordinate_system)
        self._refresh_coordinate_system_content()

    def _on_table_state_changed(self, event: object) -> None:
        """Restyle the styled labels and shapes layers the change affects, and refresh the linked-table controls of its table."""
        if not isinstance(event, TableStateChangedEvent):
            return
        if event.sdata is not self._app_state.sdata:
            return
        self._restyle_styled_layers_for_table_event(event)
        # Existing `user_class` edits change row values and palette entries,
        # but they do not change which table color sources the Viewer can
        # discover. The object-classification widget refreshes the active
        # labels layer directly, so rebuilding every linked-table control here
        # only delays that row-scoped visual update. Keep refreshing for the
        # initial `created` event, when `user_class` first becomes available as
        # a Viewer color source.
        if event.source == OBJECT_CLASSIFICATION_ANNOTATION_SOURCE and event.change_kind == "updated":
            return

        # The labels and shapes cards share one discovery of the changed table.
        self._refresh_cards_linked_tables(event.table_name, discovered_tables={})

    def _restyle_styled_layers_for_table_event(self, event: TableStateChangedEvent) -> None:
        """Restyle the live styled labels and shapes layers that read data the event changed.

        A layer is restyled when `_table_event_changes_styled_layer(...)` says
        the event changed data it reads; other layers are left alone, and no
        data is read to decide. A shapes layer colored by one of its element's
        own columns reads no table data, so no table event restyles it.

        Annotation clicks are restyled together, once,
        `_ANNOTATION_RESTYLE_DELAY_MS` after the last one, not once per click.
        The user annotates in Object Classification, whose own labels layer
        recolors the clicked label at once, so that annotating stays
        responsive. A styled layer here only has to follow the annotations,
        not keep up with each click. A restyle recolors every label or shape of
        the layer, so grouping the clicks also keeps it from slowing down
        annotation.
        """
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            return

        changed_layers: list[tuple[str, StyleSpec]] = []
        for card in (*self._labels_cards, *self._shape_cards):
            try:
                _, styled_bindings = self._get_live_card_bindings(card, sdata, coordinate_system)
            except ValueError:
                # The card shows this membership error already.
                continue
            for binding in styled_bindings:
                style_spec = binding.style_spec
                # A styled binding always has a spec: `_split_live_bindings(...)` checks it.
                if style_spec is not None and _table_event_changes_styled_layer(
                    event,
                    element_name=card.element_name,
                    style_spec=style_spec,
                ):
                    changed_layers.append((card.element_name, style_spec))

        if not changed_layers:
            return
        if event.source == OBJECT_CLASSIFICATION_ANNOTATION_SOURCE:
            for changed_layer in changed_layers:
                self._pending_annotation_restyles[changed_layer] = None
            self._annotation_restyle_timer.start(self._ANNOTATION_RESTYLE_DELAY_MS)
            return
        for element_name, style_spec in changed_layers:
            self._restyle_styled_layer(element_name, style_spec)

    def _restyle_pending_annotation_layers(self) -> None:
        """Restyle, once each, the styled labels and shapes layers that annotation clicks changed."""
        pending_layers = tuple(self._pending_annotation_restyles)
        self._pending_annotation_restyles.clear()
        for element_name, style_spec in pending_layers:
            self._restyle_styled_layer(element_name, style_spec)

    def _cancel_pending_annotation_restyles(self) -> None:
        """Drop the pending annotation restyles: on the full refresh of the cards, when the cards are cleared, or when the widget closes."""
        self._annotation_restyle_timer.stop()
        self._pending_annotation_restyles.clear()

    def _restyle_styled_layer(self, element_name: str, style_spec: StyleSpec) -> None:
        """Restyle the live styled layer of one source of a labels or shapes element, after a table change."""
        card = self._find_card(element_name)
        if isinstance(card, _ShapesCardWidget):
            self._restyle_styled_shapes_layer(element_name, style_spec)
        elif isinstance(card, _LabelsCardWidget) and isinstance(style_spec, TableColorSourceSpec):
            # A styled labels layer is always colored by a table source: `LabelsLayerBinding` checks it.
            self._restyle_styled_labels_layer(element_name, style_spec)

    def _restyle_styled_labels_layer(self, labels_name: str, style_spec: TableColorSourceSpec) -> None:
        """Restyle the live styled labels layer of one source from the current table, and set its row warning.

        A layer that is no longer live is skipped: restyling it would load a
        new one. A successful restyle shows no feedback and clears the row's
        warning. A failed one keeps the layer and its last colors, and shows
        the error as the row's warning.
        """
        card = self._find_card(labels_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if not isinstance(card, _LabelsCardWidget) or sdata is None or not coordinate_system:
            return
        try:
            binding = self._resolve_live_styled_binding(card, style_spec)
        except ValueError:
            # The card shows this membership error already.
            return
        if binding is None:
            return

        try:
            self._app_state.viewer_adapter.ensure_styled_labels_loaded(
                sdata, labels_name, coordinate_system, style_spec
            )
        except ValueError as error:
            card.set_styled_source_warning(style_spec, str(error))
            return
        card.set_styled_source_warning(style_spec, None)

    def _restyle_styled_shapes_layer(
        self,
        shapes_name: str,
        style_spec: StyleSpec,
        *,
        fill: bool | None = None,
    ) -> None:
        """Restyle the live styled shapes layer of one source from the current data, and set its row warning.

        As in `_restyle_styled_labels_layer(...)`, a layer that is no longer
        live is skipped, a successful restyle shows no feedback and clears the
        row's warning, and a failed one keeps the layer and its last colors and
        shows the error as the row's warning. `fill` is recorded on the
        binding: a restyle with another `fill` replaces the binding, which
        rebuilds the layer's row. Without `fill`, as after a table change, the
        layer keeps the `fill` of its binding, read here, when the restyle
        runs. So a Fill change made while a restyle was pending is kept.
        """
        card = self._find_card(shapes_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if not isinstance(card, _ShapesCardWidget) or sdata is None or not coordinate_system:
            return
        try:
            binding = self._resolve_live_styled_binding(card, style_spec)
        except ValueError:
            # The card shows this membership error already.
            return
        if not isinstance(binding, ShapesLayerBinding):
            # No live layer for this source: a shapes card holds only shapes bindings.
            return
        if fill is None:
            fill = binding.fill

        try:
            self._app_state.viewer_adapter.ensure_styled_shapes_loaded(
                sdata, shapes_name, coordinate_system, style_spec, fill=fill
            )
        except ValueError as error:
            card.set_styled_source_warning(style_spec, str(error))
            return
        card.set_styled_source_warning(style_spec, None)

    def _on_shapes_element_written(self, event: object) -> None:
        """Refresh the shapes cards, and rebuild the element's styled layers, after a save in Shapes Annotation."""
        if not isinstance(event, ShapesElementWrittenEvent):
            return
        self._refresh_shapes_section_for_shared_event(event)

    def _on_shapes_element_reloaded(self, event: object) -> None:
        """Refresh the shapes cards, and rebuild the element's styled layers, after a reload in Shapes Annotation."""
        if not isinstance(event, ShapesElementReloadedEvent):
            return
        self._refresh_shapes_section_for_shared_event(event)

    def _refresh_shapes_section_for_shared_event(
        self,
        event: ShapesElementWrittenEvent | ShapesElementReloadedEvent,
    ) -> None:
        """Rebuild the shapes cards, then the styled layers of the written element, for an event in the active state.

        The event is ignored unless it is for the active SpatialData object
        and coordinate system. The cards are rebuilt first, so the layer
        rebuild clears the warnings carried over to the new cards.
        """
        if event.sdata is not self._app_state.sdata:
            return
        if event.coordinate_system != self._app_state.coordinate_system:
            return

        self._refresh_shapes_section()
        self._rebuild_styled_shapes_layers(event.shapes_name)

    def _rebuild_styled_shapes_layers(self, shapes_name: str) -> None:
        """Rebuild every live styled layer of one shapes element from its current geometry, or remove it.

        A styled shapes layer holds the element's geometry as it was when the
        layer was built. A save or reload event does not say what changed, so
        every styled layer of the element is replaced by a new one in its
        place, with `ViewerAdapter.rebuild_styled_shapes_layer()`. The primary
        layer is left alone: Shapes Annotation keeps it in sync.

        A rebuild that succeeds clears the row's warning and shows no status
        card. A layer whose rebuild fails is removed: it would keep the
        geometry from before the write, and a later restyle would color that
        geometry with the rows of the new element. One status card names the
        removed layers and their errors. A failure does not stop the rebuild
        of the element's other styled layers. A card with a membership error
        is skipped: it shows that error already.
        """
        card = self._find_card(shapes_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if not isinstance(card, _ShapesCardWidget) or sdata is None or not coordinate_system:
            return
        try:
            _, styled_bindings = self._get_live_card_bindings(card, sdata, coordinate_system)
        except ValueError:
            # The card shows this membership error already.
            return

        # The specs are read before the first rebuild, which replaces a binding and
        # rebuilds its row; the adapter looks each layer up again by spec.
        style_specs: list[StyleSpec] = []
        for binding in styled_bindings:
            # A styled binding always has a spec: `_split_live_bindings(...)` checks it.
            if binding.style_spec is not None:
                style_specs.append(binding.style_spec)

        adapter = self._app_state.viewer_adapter
        failures: list[tuple[StyleSpec, str]] = []
        for style_spec in style_specs:
            try:
                adapter.rebuild_styled_shapes_layer(sdata, shapes_name, coordinate_system, style_spec=style_spec)
            except ValueError as error:
                adapter.remove_styled_shapes_layer(sdata, shapes_name, coordinate_system, style_spec=style_spec)
                failures.append((style_spec, str(error)))
                continue
            card.set_styled_source_warning(style_spec, None)
        if failures:
            self._apply_status_card_spec(
                self.global_action_feedback_label,
                build_styled_shapes_removed_card_spec(shapes_name, failures),
            )

    def _open_spatialdata(self, _checked: bool = False) -> None:
        selected_path = QFileDialog.getExistingDirectory(
            self,
            "Load SpatialData",
            "",
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks,
        )
        if not selected_path:
            return

        if self._app_state.sdata is not None and not confirm_spatialdata_replacement(self):
            return

        try:
            # harpy's reader opens every table matrix lazily, as Dask arrays
            # that read from the store; `obs`, `var` and `uns` are read into memory.
            sdata = read_zarr(selected_path)
        except Exception as error:  # noqa: BLE001 - this UI boundary must report every load failure.
            self._set_action_feedback(
                title="SpatialData Load Error",
                lines=[f"Could not load SpatialData store: {error}"],
                kind="error",
            )
            return

        self._app_state.set_sdata(sdata, discard_current=True)
        self._clear_action_feedback()

    def refresh_from_sdata(self, sdata: SpatialData | None) -> None:
        """Refresh the viewer widget from the currently loaded `SpatialData`."""
        with QSignalBlocker(self.coordinate_system_combo):
            self.coordinate_system_combo.clear()

            if sdata is None:
                self.empty_state_label.show()
                set_status_card(
                    self.summary_label,
                    title="No SpatialData Loaded",
                    lines=["No SpatialData loaded."],
                    kind="info",
                )
                self.coordinate_system_combo.setEnabled(False)
                self._clear_cards()
                self._update_section_empty_states([], [], [], [])
                return

            coordinate_systems = get_coordinate_system_names_from_sdata(sdata)
            for coordinate_system in coordinate_systems:
                self.coordinate_system_combo.addItem(coordinate_system, coordinate_system)

            self.empty_state_label.hide()
            self.coordinate_system_combo.setEnabled(bool(coordinate_systems))

        self._sync_coordinate_system_combo_selection(self._app_state.coordinate_system)
        self._refresh_coordinate_system_content()

    def _refresh_coordinate_system_content(self) -> None:
        # The full refresh, after a SpatialData load or a coordinate-system
        # change, usually removes the layers of the pending annotation restyles
        # (after annotation clicks in Object Classification), so it drops them,
        # in both of its branches. A pending restyle of a layer that stays is
        # dropped too, and the next matching table event restyles it. The
        # rebuilds of the labels and shapes cards keep them: a save or reload in
        # Shapes Annotation rebuilds the shapes cards alone, and must not drop a
        # restyle that is still waiting.
        self._cancel_pending_annotation_restyles()
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system

        if sdata is None or not coordinate_system:
            self._clear_cards()
            self._update_section_empty_states([], [], [], [])
            if sdata is None:
                set_status_card(
                    self.summary_label,
                    title="No SpatialData Loaded",
                    lines=["No SpatialData loaded."],
                    kind="info",
                )
            else:
                set_status_card(
                    self.summary_label,
                    title="Current View",
                    lines=["No coordinate system selected."],
                    kind="info",
                )
            return

        labels_names = _get_labels_in_coordinate_system(sdata, coordinate_system)
        image_names = _get_images_in_coordinate_system(sdata, coordinate_system)
        shapes_names = _get_shapes_in_coordinate_system(sdata, coordinate_system)
        points_names = _get_points_in_coordinate_system(sdata, coordinate_system)

        self._set_coordinate_system_summary(
            coordinate_system,
            image_names=image_names,
            labels_names=labels_names,
            shapes_names=shapes_names,
            points_names=points_names,
        )
        self._rebuild_image_cards(sdata, image_names)
        # The labels and shapes cards share one discovery of each linked table.
        discovered_tables: dict[str, LinkedTableColorSources] = {}
        self._rebuild_labels_cards(sdata, labels_names, discovered_tables)
        self._rebuild_shapes_cards(sdata, shapes_names, discovered_tables)
        self._refresh_points_section(sdata, points_names)
        self._update_section_empty_states(image_names, labels_names, shapes_names, points_names)

    def _refresh_shapes_section(self) -> None:
        """Rebuild only the shapes cards, after a save or reload of a shapes element in Shapes Annotation.

        The loaded layers stay while the cards are rebuilt, so the warnings on
        their rows are carried over to the new cards, by shapes name and spec.
        A warning whose layer is no longer loaded is dropped. Afterwards,
        `_rebuild_styled_shapes_layers(...)` replaces the styled layers of the
        written element and clears their warnings, or removes the layers it
        cannot rebuild. The full refresh,
        after a coordinate-system change or a new SpatialData object, drops
        every warning instead.

        Nothing rebuilds only the labels cards: the full refresh is the only
        thing that rebuilds them, so they need no carry-over. Their other
        refreshes, of their rows or their linked tables, keep the existing
        cards and with them the warnings.
        """
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            return

        warnings_by_shapes_name = {card.shapes_name: card.styled_source_warnings for card in self._shape_cards}

        image_names = _get_images_in_coordinate_system(sdata, coordinate_system)
        labels_names = _get_labels_in_coordinate_system(sdata, coordinate_system)
        shapes_names = _get_shapes_in_coordinate_system(sdata, coordinate_system)
        points_names = _get_points_in_coordinate_system(sdata, coordinate_system)

        self._set_coordinate_system_summary(
            coordinate_system,
            image_names=image_names,
            labels_names=labels_names,
            shapes_names=shapes_names,
            points_names=points_names,
        )
        self._rebuild_shapes_cards(sdata, shapes_names, discovered_tables={})
        # Each new card was refreshed while it was built, so its rows exist; a
        # card ignores a warning for a source without a row.
        for card in self._shape_cards:
            for style_spec, message in warnings_by_shapes_name.get(card.shapes_name, {}).items():
                card.set_styled_source_warning(style_spec, message)
        self.shapes_group.set_count(len(shapes_names))
        self.shapes_empty_label.setVisible(not shapes_names)
        self.shapes_section.setVisible(bool(shapes_names))

    def _set_coordinate_system_summary(
        self,
        coordinate_system: str,
        *,
        image_names: list[str],
        labels_names: list[str],
        shapes_names: list[str],
        points_names: list[str],
    ) -> None:
        display_coordinate_system, coordinate_system_shortened = format_feedback_identifier(
            coordinate_system,
            max_length=_SUMMARY_COORDINATE_SYSTEM_MAX_LENGTH,
        )
        full_summary = (
            f'In coordinate system "{coordinate_system}": '
            f"{len(image_names)} image element(s), {len(labels_names)} labels element(s), "
            f"{len(shapes_names)} shapes element(s), and {len(points_names)} points element(s)."
        )
        set_status_card(
            self.summary_label,
            title="Current View",
            lines=[
                f'"{display_coordinate_system}": '
                f"{len(image_names)} image element(s), {len(labels_names)} labels element(s), "
                f"{len(shapes_names)} shapes element(s), and {len(points_names)} points element(s)."
            ],
            kind="info",
            tooltip_message=full_summary if coordinate_system_shortened else None,
        )

    def _rebuild_image_cards(self, sdata: SpatialData, image_names: list[str]) -> None:
        _dispose_cards(self._image_cards)
        _clear_layout(self.images_section_layout)
        self._image_cards = []
        self._image_rows = []
        self._expanded_image_names.intersection_update(image_names)

        for image_name in image_names:
            channel_error = None
            channel_names: list[str] = []
            try:
                channel_names = get_image_channel_names_from_sdata(sdata, image_name)
            except ValueError as error:
                channel_error = str(error)
            card = _ImageCardWidget(
                image_name=image_name,
                channel_names=channel_names,
                channel_error=channel_error,
            )
            # Stack and Overlay intentionally have separate load intents:
            # Stack loads only through its explicit pending action, while
            # accepting a composer channel immediately requests one focused
            # Overlay load. Do not route them through an aggregate image
            # Add/Update request.
            card.stack_load_requested.connect(self._load_image_stack)
            # Image cards emit intent only. ViewerWidget owns validation and
            # adapter mutations; adapter lifecycle reconciliation renders the
            # resulting live membership back into each card.
            card.overlay_channel_add_requested.connect(self._add_image_overlay_channel)
            card.overlay_channel_remove_requested.connect(self._remove_image_overlay_channel)
            card.overlay_channels_remove_all_requested.connect(self._remove_all_image_overlay_channels)
            card.overlay_channel_visibility_requested.connect(self._change_image_overlay_channel_visibility)
            card.overlay_channel_color_requested.connect(self._change_image_overlay_channel_color)
            card.stack_remove_requested.connect(self._remove_image_stack_layer)
            card.stack_visibility_requested.connect(self._change_image_stack_visibility)
            card.stack_color_requested.connect(self._change_image_stack_color)
            card.layer_activation_requested.connect(self._activate_card_layer)
            card.set_active_layer(self._app_state.viewer_adapter.get_active_layer())
            row = _DisclosureElementWidget(
                title=image_name,
                object_name=f"viewer_widget_image_row_{image_name}",
                toggle_object_name=f"viewer_widget_image_row_toggle_{image_name}",
                detail_widget=card,
                expanded=image_name in self._expanded_image_names,
            )
            row.expanded_changed.connect(
                lambda expanded, *, name=image_name: self._on_image_row_expanded(
                    name,
                    expanded,
                )
            )
            self.images_section_layout.addWidget(row)
            self._image_cards.append(card)
            self._image_rows.append(row)
            self._refresh_image_card_membership(card)

    def _rebuild_labels_cards(
        self,
        sdata: SpatialData,
        labels_names: list[str],
        discovered_tables: dict[str, LinkedTableColorSources],
    ) -> None:
        _dispose_cards(self._labels_cards)
        _clear_layout(self.labels_section_layout)
        self._labels_cards = []
        self._labels_rows = []
        self._expanded_labels_names.intersection_update(labels_names)

        for labels_name in labels_names:
            table_names = get_annotating_table_names(sdata, labels_name)
            card = _LabelsCardWidget(
                labels_name=labels_name,
                linked_tables=_get_linked_tables(sdata, table_names, discovered_tables),
            )
            self._connect_card(card)
            row = _DisclosureElementWidget(
                title=labels_name,
                object_name=f"viewer_widget_labels_row_{labels_name}",
                toggle_object_name=f"viewer_widget_labels_row_toggle_{labels_name}",
                detail_widget=card,
                expanded=labels_name in self._expanded_labels_names,
            )
            row.expanded_changed.connect(
                lambda expanded, *, name=labels_name: self._on_labels_row_expanded(
                    name,
                    expanded,
                )
            )
            self.labels_section_layout.addWidget(row)
            self._labels_cards.append(card)
            self._labels_rows.append(row)
            self._refresh_card_membership(card)

    def _refresh_cards_linked_tables(
        self,
        changed_table_name: str,
        discovered_tables: dict[str, LinkedTableColorSources],
    ) -> None:
        """Refresh the linked-table sources of the labels and shapes cards that `changed_table_name` annotates now or did before."""
        sdata = self._app_state.sdata
        if sdata is None:
            return

        for card in (*self._labels_cards, *self._shape_cards):
            table_names = get_annotating_table_names(sdata, card.element_name)
            current_linked_tables = card.linked_tables
            if changed_table_name not in table_names and changed_table_name not in current_linked_tables:
                continue
            card.set_linked_tables(
                _get_linked_tables_after_table_change(
                    sdata, table_names, current_linked_tables, changed_table_name, discovered_tables
                )
            )

    def _connect_card(self, card: _LabelsCardWidget | _ShapesCardWidget) -> None:
        """Connect the intent signals of a labels or shapes card to their handlers, and pass it the active layer.

        The handlers serve both card types, except the Fill handler, which only
        a shapes card has a signal for.
        """
        card.primary_load_requested.connect(self._load_primary_layer)
        card.primary_remove_requested.connect(self._remove_primary_layer)
        card.primary_visibility_requested.connect(self._change_primary_visibility)
        card.styled_source_add_requested.connect(self._add_styled_source)
        card.styled_source_remove_requested.connect(self._remove_styled_source)
        card.styled_sources_remove_all_requested.connect(self._remove_all_styled_sources)
        card.styled_source_visibility_requested.connect(self._change_styled_visibility)
        card.layer_activation_requested.connect(self._activate_card_layer)
        if isinstance(card, _ShapesCardWidget):
            card.styled_source_fill_requested.connect(self._change_styled_shapes_fill)
        card.set_active_layer(self._app_state.viewer_adapter.get_active_layer())

    def _rebuild_shapes_cards(
        self,
        sdata: SpatialData,
        shapes_names: list[str],
        discovered_tables: dict[str, LinkedTableColorSources],
    ) -> None:
        # This leaves the pending annotation restyles alone: it also runs after
        # every save and reload in Shapes Annotation, which must not drop a
        # restyle that is still waiting. The full refresh drops them; see
        # `_refresh_coordinate_system_content(...)`.
        _dispose_cards(self._shape_cards)
        _clear_layout(self.shapes_section_layout)
        self._shape_cards = []
        self._shape_rows = []
        self._expanded_shapes_names.intersection_update(shapes_names)

        for shapes_name in shapes_names:
            table_names = get_annotating_table_names(sdata, shapes_name)
            card = _ShapesCardWidget(
                shapes_name=shapes_name,
                shape_column_color_sources=get_shape_column_color_source_options(sdata, shapes_name),
                linked_tables=_get_linked_tables(sdata, table_names, discovered_tables),
            )
            self._connect_card(card)
            row = _DisclosureElementWidget(
                title=shapes_name,
                object_name=f"viewer_widget_shapes_row_{shapes_name}",
                toggle_object_name=f"viewer_widget_shapes_row_toggle_{shapes_name}",
                detail_widget=card,
                expanded=shapes_name in self._expanded_shapes_names,
            )
            row.expanded_changed.connect(
                lambda expanded, *, name=shapes_name: self._on_shapes_row_expanded(
                    name,
                    expanded,
                )
            )
            self.shapes_section_layout.addWidget(row)
            self._shape_cards.append(card)
            self._shape_rows.append(row)
            self._refresh_card_membership(card)

    def _refresh_points_section(self, sdata: SpatialData, points_names: list[str]) -> None:
        self.points_widget.set_points_names(points_names)
        self._refresh_points_index_columns(sdata)
        self._bind_points_source()

    def _refresh_points_index_columns(self, sdata: SpatialData | None) -> None:
        points_name = self.points_widget.selected_points_name()
        index_columns = [] if sdata is None or points_name is None else _get_points_index_columns(sdata, points_name)
        self.points_widget.set_index_columns(index_columns)

    def _on_points_source_changed(self) -> None:
        sdata = self._app_state.sdata
        self._refresh_points_index_columns(sdata)
        self._bind_points_source()

    def _bind_points_source(self) -> None:
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        points_name = self.points_widget.selected_points_name()
        index_column = self.points_widget.selected_index_column()

        changed = self._points_controller.bind_source(
            sdata,
            points_name,
            coordinate_system,
            index_column,
        )
        if self._experimental_tiled_points:
            if not changed:
                self.points_widget.render_controller_state(self._points_controller)
            return

        if changed:
            self._last_points_load_request = None
            self._last_points_load_result = None
        # Only the Points section uses the values, so they load while it is
        # open. Loading them for every SpatialData object would run Dask over
        # all points in the background, and slow down other loads meanwhile.
        if changed and self._points_controller.can_load_values and self.points_group.is_expanded():
            self._points_controller.load_value_source()
        else:
            self.points_widget.render_controller_state(self._points_controller)

    def _on_points_section_toggled(self, expanded: bool) -> None:
        """Load the values of the bound points source when the Points section opens, unless they are loaded."""
        if not expanded or self._experimental_tiled_points:
            return
        controller = self._points_controller
        if controller.current_value_source is None and controller.can_load_values:
            controller.load_value_source()

    def _add_or_update_points_selection(self, values: Sequence[str] | Literal["all"], render_point_budget: int) -> None:
        if self._experimental_tiled_points:
            self._points_controller.apply_selection(
                values,
                render_point_budget=render_point_budget,
            )
            return

        self._last_points_load_request = None
        self._last_points_load_result = None
        self._points_controller.load_selection(
            values,
            render_point_budget=render_point_budget,
        )

    def _on_points_controller_state_changed(self) -> None:
        self.points_widget.render_controller_state(self._points_controller)
        if self._last_points_load_request is not None and self._last_points_load_result is not None:
            self._render_points_loaded_status(self._last_points_load_request, self._last_points_load_result)

    def _on_points_value_source_loaded(self, value_source: PointsValueSource) -> None:
        self.points_widget.set_value_source(value_source)

    def _on_points_values_loaded(self, values: tuple[str, ...]) -> None:
        self.points_widget.set_available_values(values)

    def _on_points_loaded(self, request: PointsLoadRequest) -> None:
        try:
            result = self._app_state.viewer_adapter._ensure_points_layer_from_selection(
                request.identity,
                selection=request.selection,
                categorical_colors=request.selected_value_colors or None,
            )
        except ValueError as error:
            self._set_action_feedback(
                title="Points Layer Error",
                lines=[str(error)],
                kind="error",
            )
            return

        self._last_points_load_request = request
        self._last_points_load_result = result
        self._app_state.viewer_adapter.activate_layer(result.layer)
        self._render_points_loaded_status(request, result)

    def _render_points_loaded_status(
        self,
        request: PointsLoadRequest,
        result: PointsLoadResult,
    ) -> None:
        self._apply_status_card_spec(
            self.global_action_feedback_label,
            build_points_layer_card_spec(request, result),
        )

    def _on_image_row_expanded(
        self,
        image_name: str,
        expanded: bool,
    ) -> None:
        if expanded:
            self._expanded_image_names.add(image_name)
            return

        self._expanded_image_names.discard(image_name)

    def _on_labels_row_expanded(
        self,
        labels_name: str,
        expanded: bool,
    ) -> None:
        if expanded:
            self._expanded_labels_names.add(labels_name)
            return

        self._expanded_labels_names.discard(labels_name)

    def _on_shapes_row_expanded(
        self,
        shapes_name: str,
        expanded: bool,
    ) -> None:
        if expanded:
            self._expanded_shapes_names.add(shapes_name)
            return

        self._expanded_shapes_names.discard(shapes_name)

    def _on_labels_layers_changed(self) -> None:
        """Re-query the live labels layers of every card after the adapter reports a change."""
        for card in self._labels_cards:
            self._refresh_card_membership(card)

    def _refresh_card_membership(self, card: _LabelsCardWidget | _ShapesCardWidget) -> None:
        """Pass the live bindings of the card's element to the card, or show why they are not valid."""
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            card.set_loaded_bindings(primary_binding=None, styled_bindings=())
            return

        try:
            primary_binding, styled_bindings = self._get_live_card_bindings(card, sdata, coordinate_system)
            card.set_loaded_bindings(primary_binding=primary_binding, styled_bindings=styled_bindings)
        except ValueError as error:
            message = str(error)
            card.set_membership_error(message)
            self._set_action_feedback(
                title=f"{card.element_kind.capitalize()} Membership Error",
                lines=[message],
                kind="error",
            )

    def _get_live_card_bindings(
        self,
        card: _LabelsCardWidget | _ShapesCardWidget,
        sdata: SpatialData,
        coordinate_system: str,
    ) -> tuple[StyledLayerBinding | None, Sequence[StyledLayerBinding]]:
        """Return the live bindings of the card's element, with `_get_live_labels_bindings(...)` or its shapes twin.

        Raises
        ------
        ValueError
            If the element's live layers are not valid; see `_split_live_bindings(...)`.
        """
        if isinstance(card, _LabelsCardWidget):
            return self._get_live_labels_bindings(sdata, card.labels_name, coordinate_system)
        return self._get_live_shapes_bindings(sdata, card.shapes_name, coordinate_system)

    def _get_live_labels_bindings(
        self,
        sdata: SpatialData,
        labels_name: str,
        coordinate_system: str,
    ) -> tuple[LabelsLayerBinding | None, list[LabelsLayerBinding]]:
        """Return the live labels bindings of one element: the primary one, and the styled ones in viewer order.

        A binding is live when its layer is in the napari viewer now and its
        registered binding is for `sdata`, `labels_name` and
        `coordinate_system`. This leaves out:

        - labels layers that Spatiato has not registered, for example ones
          loaded directly in napari;
        - registered bindings whose layer is not in the viewer;
        - layers of another SpatialData object or coordinate system.

        Neither the labels cards nor this widget keep a list of loaded layers:
        the viewer and the binding registry are the only record, and the user
        can change them at any time in napari, by removing or reordering
        layers. Every caller that needs the element's layers, to render a card
        or to act on a row's intent, therefore reads them here.

        Raises
        ------
        ValueError
            If more than one primary layer, or more than one styled layer for
            the same source, is loaded for the element.
        """
        adapter = self._app_state.viewer_adapter
        bindings: list[LabelsLayerBinding] = []
        for layer in adapter.get_loaded_labels_layers(sdata, labels_name, coordinate_system):
            binding = adapter.layer_bindings.get_binding(layer)
            if isinstance(binding, LabelsLayerBinding):
                bindings.append(binding)
        return _split_live_bindings(
            bindings,
            element_kind="labels",
            element_name=labels_name,
            coordinate_system=coordinate_system,
        )

    def _on_active_layer_changed(self, active_layer: napari.layers.Layer | None) -> None:
        """Highlight the row of napari's new active layer in every card."""
        for card in (*self._image_cards, *self._labels_cards, *self._shape_cards):
            card.set_active_layer(active_layer)

    def _activate_card_layer(self, binding: BaseLayerBinding) -> None:
        """Make the layer of a clicked row napari's active layer.

        The card has checked that the row still holds `binding`. The click is
        ignored when the binding is no longer registered for its layer, for
        example because the layer was removed and the card's refresh is still
        to come. napari's active-layer event then highlights the row.
        """
        adapter = self._app_state.viewer_adapter
        if adapter.layer_bindings.get_binding(binding.layer) is not binding:
            return
        adapter.activate_layer(binding.layer)

    def _find_card(self, element_name: str) -> _LabelsCardWidget | _ShapesCardWidget | None:
        """Return the labels or shapes card of `element_name`.

        SpatialData requires element names to be unique across element types,
        so the name identifies one card.
        """
        for card in (*self._labels_cards, *self._shape_cards):
            if card.element_name == element_name:
                return card
        return None

    def _resolve_live_primary_binding(
        self,
        card: _LabelsCardWidget | _ShapesCardWidget,
    ) -> StyledLayerBinding | None:
        """Resolve the primary layer of the card's element against the Viewer's current live context."""
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            return None

        primary_binding, _ = self._get_live_card_bindings(card, sdata, coordinate_system)
        return primary_binding

    def _resolve_live_styled_binding(
        self,
        card: _LabelsCardWidget | _ShapesCardWidget,
        style_spec: StyleSpec,
    ) -> StyledLayerBinding | None:
        """Resolve the styled layer of one source of the card's element against the Viewer's current live context."""
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            return None

        _, styled_bindings = self._get_live_card_bindings(card, sdata, coordinate_system)
        return next((binding for binding in styled_bindings if binding.style_spec == style_spec), None)

    # The four methods below call the adapter's labels or shapes method for the
    # card's element kind, so that the handlers after them serve both cards.

    def _ensure_card_primary_loaded(
        self,
        card: _LabelsCardWidget | _ShapesCardWidget,
        sdata: SpatialData,
        coordinate_system: str,
    ) -> tuple[napari.layers.Layer, _ViewerStatusCardSpec]:
        """Load the primary layer of the card's element, and return it with its status card."""
        adapter = self._app_state.viewer_adapter
        if isinstance(card, _LabelsCardWidget):
            labels_result = adapter.ensure_labels_loaded(sdata, card.labels_name, coordinate_system)
            return labels_result.layer, build_primary_labels_loaded_card_spec(card.labels_name, labels_result)
        shapes_result = adapter.ensure_shapes_loaded(sdata, card.shapes_name, coordinate_system)
        return shapes_result.layer, build_primary_shapes_loaded_card_spec(card.shapes_name, shapes_result)

    def _ensure_card_styled_loaded(
        self,
        card: _LabelsCardWidget | _ShapesCardWidget,
        sdata: SpatialData,
        coordinate_system: str,
        style_spec: StyleSpec,
    ) -> tuple[napari.layers.Layer, _ViewerStatusCardSpec]:
        """Load the styled layer of one source of the card's element, and return it with its status card."""
        adapter = self._app_state.viewer_adapter
        if isinstance(card, _LabelsCardWidget):
            labels_spec = _labels_style_spec(style_spec)
            labels_result = adapter.ensure_styled_labels_loaded(sdata, card.labels_name, coordinate_system, labels_spec)
            return labels_result.layer, build_styled_labels_card_spec(card.labels_name, labels_spec, labels_result)
        shapes_result = adapter.ensure_styled_shapes_loaded(sdata, card.shapes_name, coordinate_system, style_spec)
        return shapes_result.layer, build_styled_shapes_card_spec(card.shapes_name, style_spec, shapes_result)

    def _remove_card_primary_layer(
        self,
        card: _LabelsCardWidget | _ShapesCardWidget,
        sdata: SpatialData,
        coordinate_system: str,
    ) -> napari.layers.Layer | None:
        """Remove the primary layer of the card's element; return `None` when none is loaded."""
        adapter = self._app_state.viewer_adapter
        if isinstance(card, _LabelsCardWidget):
            return adapter.remove_labels_layer(sdata, card.labels_name, coordinate_system)
        return adapter.remove_shapes_layer(sdata, card.shapes_name, coordinate_system)

    def _remove_card_styled_layer(
        self,
        card: _LabelsCardWidget | _ShapesCardWidget,
        sdata: SpatialData,
        coordinate_system: str,
        style_spec: StyleSpec,
    ) -> napari.layers.Layer | None:
        """Remove the styled layer of one source of the card's element; return `None` when none is loaded."""
        adapter = self._app_state.viewer_adapter
        if isinstance(card, _LabelsCardWidget):
            return adapter.remove_styled_labels_layer(
                sdata, card.labels_name, coordinate_system, style_spec=_labels_style_spec(style_spec)
            )
        return adapter.remove_styled_shapes_layer(sdata, card.shapes_name, coordinate_system, style_spec=style_spec)

    def _load_primary_layer(self, element_name: str) -> None:
        """Load the primary labels or shapes layer of one element, and select it."""
        card = self._find_card(element_name)
        if card is None:
            return
        kind = card.element_kind
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            self._set_action_feedback(
                title=f"{kind.capitalize()} Load Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        try:
            layer, status_card_spec = self._ensure_card_primary_loaded(card, sdata, coordinate_system)
        except ValueError as error:
            self._set_action_feedback(title=f"{kind.capitalize()} Load Error", lines=[str(error)], kind="error")
            return

        self._app_state.viewer_adapter.activate_layer(layer)
        self._apply_status_card_spec(self.global_action_feedback_label, status_card_spec)

    def _remove_primary_layer(self, element_name: str) -> None:
        """Remove the primary labels or shapes layer of one element, leaving its styled layers.

        The live primary layer is resolved first, so that it is known before
        anything is removed, and two live primary layers show an error
        instead of one of them being removed. A primary shapes layer may hold
        unsaved edits of Shapes Annotation, so the user may be asked first;
        see `_confirm_primary_shapes_layer_removal(...)`.
        """
        card = self._find_card(element_name)
        if card is None:
            return
        kind = card.element_kind
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            self._set_action_feedback(
                title=f"{kind.capitalize()} Layer Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        try:
            binding = self._resolve_live_primary_binding(card)
        except ValueError as error:
            self._set_action_feedback(title=f"{kind.capitalize()} Layer Error", lines=[str(error)], kind="error")
            return
        if binding is None:
            self._refresh_card_membership(card)
            return
        if isinstance(card, _ShapesCardWidget) and not self._confirm_primary_shapes_layer_removal(
            card, binding.layer, sdata, coordinate_system
        ):
            return

        try:
            removed_layer = self._remove_card_primary_layer(card, sdata, coordinate_system)
        except (TypeError, RuntimeError, ValueError) as error:
            self._set_action_feedback(
                title=f"{kind.capitalize()} Layer Error",
                lines=[f"Could not remove the {kind} layer: {error}"],
                kind="error",
            )
            return

        if removed_layer is None:
            self._refresh_card_membership(card)
            return
        display_name, _ = format_feedback_identifier(element_name)
        self._set_action_feedback(
            title=f"{kind.capitalize()} Layer Removed",
            lines=[f'Removed {kind} layer for "{display_name}" from the viewer.'],
            kind="success",
        )

    def _confirm_primary_shapes_layer_removal(
        self,
        card: _ShapesCardWidget,
        layer: napari.layers.Layer,
        sdata: SpatialData,
        coordinate_system: str,
    ) -> bool:
        """Return whether `layer`, the live primary layer of the card's element, may be removed now.

        Shapes Annotation may have unsaved edits in the layer, so the app
        state's removal participant is asked first. A no keeps the layer and
        shows nothing: the user chose to keep the edits. A yes counts only
        while `layer` is still the element's live primary layer, because the
        question may show a modal dialog, whose event loop still runs timers
        and worker callbacks. When it no longer is, the card is refreshed
        instead.
        """
        request = PrimaryShapesLayerRemovalRequest(
            sdata=sdata,
            shapes_name=card.shapes_name,
            coordinate_system=coordinate_system,
            layer=layer,
        )
        if not self._app_state.request_primary_shapes_layer_removal(request):
            return False

        if self._app_state.sdata is not sdata or self._app_state.coordinate_system != coordinate_system:
            # The full refresh has rebuilt the cards for the new state already.
            return False
        live_card = self._find_card(card.shapes_name)
        if live_card is None:
            return False
        try:
            live_binding = self._resolve_live_primary_binding(live_card)
        except ValueError:
            # Refreshing the card shows the membership error.
            live_binding = None
        if live_binding is None or live_binding.layer is not layer:
            self._refresh_card_membership(live_card)
            return False
        return True

    def _change_primary_visibility(self, element_name: str, visible: bool) -> None:
        """Apply primary-row intent; napari's ``visible`` event renders it."""
        card = self._find_card(element_name)
        if card is None:
            return
        kind = card.element_kind

        try:
            binding = self._resolve_live_primary_binding(card)
        except ValueError as error:
            self._set_action_feedback(title=f"{kind.capitalize()} Layer Error", lines=[str(error)], kind="error")
            return
        if binding is None:
            self._refresh_card_membership(card)
            return

        layer = binding.layer
        try:
            if layer.visible == visible:
                card.refresh_primary_presentation(binding)
                return
            layer.visible = visible
        except (TypeError, RuntimeError, ValueError) as error:
            card.refresh_primary_presentation(binding)
            self._set_action_feedback(
                title=f"{kind.capitalize()} Layer Error",
                lines=[f"Could not update {kind} layer visibility: {error}"],
                kind="error",
            )

    def _add_styled_source(self, element_name: str, style_spec: StyleSpec) -> None:
        """Load the colored layer of one source as soon as the labels or shapes card accepts it."""
        card = self._find_card(element_name)
        if card is None:
            return
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            card.finish_styled_source_add(style_spec, succeeded=False)
            self._set_action_feedback(
                title="Colored Layer Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        adapter = self._app_state.viewer_adapter
        try:
            primary_binding, styled_bindings = self._get_live_card_bindings(card, sdata, coordinate_system)
            existing_binding = next(
                (binding for binding in styled_bindings if binding.style_spec == style_spec),
                None,
            )
            if existing_binding is not None:
                # The source is already loaded: show its row and select its
                # layer rather than restyle it. This normally never runs,
                # because the card's search offers only sources that are not
                # loaded. It guards against a card whose rows are behind
                # napari: loading the source would restyle the loaded layer in
                # place, and the card only adds new layers.
                card.set_loaded_bindings(primary_binding=primary_binding, styled_bindings=styled_bindings)
                card.finish_styled_source_add(style_spec, succeeded=True)
                adapter.activate_layer(existing_binding.layer)
                return

            layer, status_card_spec = self._ensure_card_styled_loaded(card, sdata, coordinate_system, style_spec)
        except ValueError as error:
            card.finish_styled_source_add(style_spec, succeeded=False)
            self._set_action_feedback(title="Colored Layer Error", lines=[str(error)], kind="error")
            return

        card.finish_styled_source_add(style_spec, succeeded=True)
        adapter.activate_layer(layer)
        self._apply_status_card_spec(self.global_action_feedback_label, status_card_spec)

    def _remove_styled_source(self, element_name: str, style_spec: StyleSpec) -> None:
        """Remove the colored layer of one source, leaving the element's other layers."""
        card = self._find_card(element_name)
        if card is None:
            return
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            self._set_action_feedback(
                title="Colored Layer Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        try:
            removed_layer = self._remove_card_styled_layer(card, sdata, coordinate_system, style_spec)
        except ValueError as error:
            self._set_action_feedback(title="Colored Layer Error", lines=[str(error)], kind="error")
            return

        if removed_layer is None:
            self._refresh_card_membership(card)
            return
        display_name, _ = format_feedback_identifier(element_name)
        self._set_action_feedback(
            title="Colored Layer Removed",
            lines=[
                f'Removed colored layer "{style_spec.source_label}" from {card.element_kind} element "{display_name}".'
            ],
            kind="success",
        )

    def _remove_all_styled_sources(self, element_name: str) -> None:
        """Remove every colored layer of one element, leaving its primary layer."""
        card = self._find_card(element_name)
        if card is None:
            return
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            self._set_action_feedback(
                title="Colored Layer Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        try:
            _, styled_bindings = self._get_live_card_bindings(card, sdata, coordinate_system)
            missing_target = False
            for binding in tuple(styled_bindings):
                assert binding.style_spec is not None
                removed_layer = self._remove_card_styled_layer(card, sdata, coordinate_system, binding.style_spec)
                missing_target = missing_target or removed_layer is None
        except ValueError as error:
            self._set_action_feedback(title="Colored Layer Error", lines=[str(error)], kind="error")
            return

        if missing_target:
            self._refresh_card_membership(card)
        if styled_bindings:
            display_name, _ = format_feedback_identifier(element_name)
            self._set_action_feedback(
                title="Colored Layers Removed",
                lines=[f'Removed all colored layers of {card.element_kind} element "{display_name}".'],
                kind="success",
            )

    def _change_styled_visibility(
        self,
        element_name: str,
        style_spec: StyleSpec,
        visible: bool,
    ) -> None:
        """Apply styled-row intent; napari's ``visible`` event renders it."""
        card = self._find_card(element_name)
        if card is None:
            return

        try:
            binding = self._resolve_live_styled_binding(card, style_spec)
        except ValueError as error:
            self._set_action_feedback(title="Colored Layer Error", lines=[str(error)], kind="error")
            return
        if binding is None:
            self._refresh_card_membership(card)
            return

        layer = binding.layer
        try:
            if layer.visible == visible:
                card.refresh_styled_source_presentation(style_spec, binding)
                return
            layer.visible = visible
        except (TypeError, RuntimeError, ValueError) as error:
            card.refresh_styled_source_presentation(style_spec, binding)
            self._set_action_feedback(
                title="Colored Layer Error",
                lines=[f"Could not update colored layer visibility: {error}"],
                kind="error",
            )

    def _change_styled_shapes_fill(self, shapes_name: str, style_spec: StyleSpec, fill: bool) -> None:
        """Fill the shapes of one colored layer with their colors, or only color their edges.

        The change restyles the layer from the current data. A successful one
        replaces the binding, which rebuilds the row with its new state, and
        shows no status card; a failed one shows the error as the row's
        warning. The loaded list sets the Fill checkbox back from the binding
        on every other outcome.
        """
        card = self._find_card(shapes_name)
        if not isinstance(card, _ShapesCardWidget):
            return

        try:
            binding = self._resolve_live_styled_binding(card, style_spec)
        except ValueError as error:
            self._set_action_feedback(title="Colored Layer Error", lines=[str(error)], kind="error")
            return
        if binding is None:
            self._refresh_card_membership(card)
            return
        if not isinstance(binding, ShapesLayerBinding) or binding.shapes_rendering_mode != "shapes":
            return
        if binding.fill == fill:
            return

        self._restyle_styled_shapes_layer(shapes_name, style_spec, fill=fill)

    def _on_shapes_layers_changed(self) -> None:
        """Re-query the live shapes layers of every card after the adapter reports a change."""
        for card in self._shape_cards:
            self._refresh_card_membership(card)

    def _get_live_shapes_bindings(
        self,
        sdata: SpatialData,
        shapes_name: str,
        coordinate_system: str,
    ) -> tuple[ShapesLayerBinding | None, list[ShapesLayerBinding]]:
        """Return the live shapes bindings of one element: the primary one, and the styled ones in viewer order.

        A binding is live by the same rule as in `_get_live_labels_bindings(...)`.
        The layers of point-radius shapes, rendered as napari `Points` layers,
        are included.

        Raises
        ------
        ValueError
            If more than one primary layer, or more than one styled layer for
            the same source, is loaded for the element.
        """
        adapter = self._app_state.viewer_adapter
        bindings: list[ShapesLayerBinding] = []
        for layer in adapter.get_loaded_shapes_layers(sdata, shapes_name, coordinate_system):
            binding = adapter.layer_bindings.get_binding(layer)
            if isinstance(binding, ShapesLayerBinding):
                bindings.append(binding)
        return _split_live_bindings(
            bindings,
            element_kind="shapes",
            element_name=shapes_name,
            coordinate_system=coordinate_system,
        )

    def _load_image_stack(self, image_name: str) -> None:
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system

        if sdata is None or not coordinate_system:
            self._set_action_feedback(
                title="Image Load Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        try:
            result = self._app_state.viewer_adapter.ensure_image_loaded(
                sdata,
                image_name,
                coordinate_system,
                mode="stack",
            )
        except ValueError as error:
            self._set_action_feedback(title="Image Load Error", lines=[str(error)], kind="error")
            return

        self._app_state.viewer_adapter.activate_layer(result.primary_layer)
        self._apply_status_card_spec(
            self.global_action_feedback_label,
            build_image_loaded_card_spec(image_name, result),
        )

    def _on_image_layers_changed(self) -> None:
        """Re-query complete image membership after adapter lifecycle changes."""
        for card in self._image_cards:
            self._refresh_image_card_membership(card)

    def _refresh_image_card_membership(self, card: _ImageCardWidget) -> None:
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if sdata is None or not coordinate_system:
            card.set_loaded_image_bindings(
                stack_binding=None,
                overlay_bindings=(),
            )
            return

        try:
            stack_binding, overlay_bindings = self._get_live_image_bindings(
                sdata,
                card.image_name,
                coordinate_system,
                channel_names=card.channel_names,
            )
            card.set_loaded_image_bindings(
                stack_binding=stack_binding,
                overlay_bindings=overlay_bindings,
            )
        except ValueError as error:
            message = str(error)
            card.set_image_membership_error(message)
            self._set_action_feedback(
                title="Image Membership Error",
                lines=[message],
                kind="error",
            )

    def _get_live_image_bindings(
        self,
        sdata: SpatialData,
        image_name: str,
        coordinate_system: str,
        *,
        channel_names: Sequence[str],
    ) -> tuple[ImageLayerBinding | None, list[ImageLayerBinding]]:
        """Return the live image bindings of one image: the Stack one, and the Overlay ones in viewer order.

        A binding is live when its layer is in the napari viewer now and its
        registered binding is for `sdata`, `image_name` and
        `coordinate_system`, with display mode Stack or Overlay. This leaves
        out:

        - image layers that Spatiato has not registered, for example ones
          loaded directly in napari;
        - registered bindings whose layer is not in the viewer;
        - layers of another SpatialData object or coordinate system;
        - bindings with no Stack or Overlay display mode.

        Neither the image cards nor this widget keep a list of loaded layers:
        the viewer and the binding registry are the only record, and the user
        can change them at any time in napari, by removing or reordering
        layers. Every caller that needs the image's layers, to render a card or
        to act on a row's intent, therefore reads them here.

        Raises
        ------
        ValueError
            If an Overlay binding has no valid channel index, an index that
            `channel_names` does not have, or a channel name that does not
            match `channel_names`; if two Overlay bindings have the same
            channel; if more than one Stack binding is live; or if Stack and
            Overlay bindings are live together.
        """
        adapter = self._app_state.viewer_adapter
        stack_bindings: list[ImageLayerBinding] = []
        overlay_bindings: list[ImageLayerBinding] = []
        seen_channel_indices: set[int] = set()

        for layer in adapter.get_loaded_image_layers(sdata, image_name):
            binding = adapter.layer_bindings.get_binding(layer)
            if not isinstance(binding, ImageLayerBinding):
                continue
            if binding.sdata_id != id(sdata):
                continue
            if binding.element_name != image_name:
                continue
            if binding.coordinate_system != coordinate_system:
                continue
            if binding.image_display_mode == "stack":
                stack_bindings.append(binding)
                continue
            if binding.image_display_mode != "overlay":
                continue

            channel_index = binding.channel_index
            channel_name = binding.channel_name
            if not isinstance(channel_index, int) or channel_index < 0:
                raise ValueError(f"Overlay binding for image `{image_name}` has no valid channel index.")
            if channel_index >= len(channel_names):
                raise ValueError(
                    f"Overlay binding for image `{image_name}` references channel index "
                    f"{channel_index}, but the image has {len(channel_names)} channels."
                )
            if channel_name != channel_names[channel_index]:
                raise ValueError(
                    f"Overlay binding for image `{image_name}` and channel index {channel_index} "
                    "does not match the current channel name."
                )
            if channel_index in seen_channel_indices:
                raise ValueError(
                    f"Found multiple live overlay bindings for image `{image_name}`, "
                    f"coordinate system `{coordinate_system}`, and channel index {channel_index}."
                )

            seen_channel_indices.add(channel_index)
            overlay_bindings.append(binding)

        if len(stack_bindings) > 1:
            raise ValueError(
                f"Found multiple live stack bindings for image `{image_name}` "
                f"and coordinate system `{coordinate_system}`."
            )
        if stack_bindings and overlay_bindings:
            raise ValueError(
                f"Image `{image_name}` cannot have both live stack and overlay bindings "
                f"in coordinate system `{coordinate_system}`."
            )

        stack_binding = stack_bindings[0] if stack_bindings else None
        return stack_binding, overlay_bindings

    def _find_image_card(self, image_name: str) -> _ImageCardWidget | None:
        return next(
            (card for card in self._image_cards if card.image_name == image_name),
            None,
        )

    def _resolve_live_overlay_binding(
        self,
        image_name: str,
        channel_index: int,
    ) -> ImageLayerBinding | None:
        """Resolve one channel against the Viewer's current live context."""
        card = self._find_image_card(image_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if card is None or sdata is None or not coordinate_system:
            return None

        _, bindings = self._get_live_image_bindings(
            sdata,
            image_name,
            coordinate_system,
            channel_names=card.channel_names,
        )
        return next(
            (binding for binding in bindings if binding.channel_index == channel_index),
            None,
        )

    def _resolve_exact_live_stack_binding(
        self,
        image_name: str,
    ) -> ImageLayerBinding | None:
        """Resolve the Stack row against the Viewer's current live context."""
        card = self._find_image_card(image_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if card is None or sdata is None or not coordinate_system:
            return None

        stack_binding, _ = self._get_live_image_bindings(
            sdata,
            image_name,
            coordinate_system,
            channel_names=card.channel_names,
        )
        row = card.stack_row
        if stack_binding is not None and row is not None and row.binding is stack_binding:
            return stack_binding

        self._refresh_image_card_membership(card)
        return None

    def _change_image_stack_visibility(
        self,
        image_name: str,
        visible: bool,
    ) -> None:
        """Apply Stack-row intent; napari's ``visible`` event renders it."""
        card = self._find_image_card(image_name)
        if card is None:
            return

        try:
            binding = self._resolve_exact_live_stack_binding(image_name)
        except ValueError as error:
            self._set_action_feedback(
                title="Image Stack Error",
                lines=[str(error)],
                kind="error",
            )
            return
        if binding is None:
            return

        layer = binding.layer
        try:
            if layer.visible == visible:
                card.refresh_stack_presentation(binding)
                return
            layer.visible = visible
        except (TypeError, RuntimeError, ValueError) as error:
            card.refresh_stack_presentation(binding)
            self._set_action_feedback(
                title="Image Stack Error",
                lines=[f"Could not update Stack visibility: {error}"],
                kind="error",
            )

    def _change_image_stack_color(
        self,
        image_name: str,
        color: str,
    ) -> None:
        """Apply Stack-row intent; napari's ``colormap`` event renders it."""
        card = self._find_image_card(image_name)
        if card is None:
            return

        try:
            binding = self._resolve_exact_live_stack_binding(image_name)
        except ValueError as error:
            self._set_action_feedback(
                title="Image Stack Error",
                lines=[str(error)],
                kind="error",
            )
            return
        if binding is None:
            return

        layer = binding.layer
        if layer.rgb:
            card.refresh_stack_presentation(binding)
            return

        normalized_color = _normalized_color_or_none(color)
        if normalized_color is None:
            card.refresh_stack_presentation(binding)
            self._set_action_feedback(
                title="Image Stack Error",
                lines=[f'Could not update Stack color: "{color}" is not a valid color.'],
                kind="error",
            )
            return

        try:
            if _solid_color_from_layer(layer) == normalized_color:
                card.refresh_stack_presentation(binding)
                return
            layer.colormap = normalized_color
        except (TypeError, RuntimeError, ValueError) as error:
            card.refresh_stack_presentation(binding)
            self._set_action_feedback(
                title="Image Stack Error",
                lines=[f"Could not update Stack color: {error}"],
                kind="error",
            )

    def _remove_image_stack_layer(self, image_name: str) -> None:
        """Remove the exact current Stack binding while preserving other images."""
        card = self._find_image_card(image_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if card is None or sdata is None or not coordinate_system:
            self._set_action_feedback(
                title="Image Stack Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        binding: ImageLayerBinding | None = None
        try:
            binding = self._resolve_exact_live_stack_binding(image_name)
            if binding is None:
                return
            removed_layer = self._app_state.viewer_adapter.remove_image_stack_layer(
                sdata,
                image_name,
                coordinate_system,
            )
        except (TypeError, RuntimeError, ValueError) as error:
            if binding is not None:
                card.refresh_stack_presentation(binding)
            self._set_action_feedback(
                title="Image Stack Error",
                lines=[f"Could not remove Stack: {error}"],
                kind="error",
            )
            return

        if removed_layer is None:
            self._refresh_image_card_membership(card)
            return
        self._set_action_feedback(
            title="Image Stack Updated",
            lines=[f'Removed Stack for image "{image_name}" from the viewer.'],
            kind="success",
        )

    def _change_image_overlay_channel_visibility(
        self,
        image_name: str,
        channel_index: int,
        visible: bool,
    ) -> None:
        """Apply row intent; the napari ``visible`` event renders the result."""
        card = self._find_image_card(image_name)
        if card is None:
            return

        try:
            binding = self._resolve_live_overlay_binding(
                image_name,
                channel_index,
            )
        except ValueError as error:
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=[str(error)],
                kind="error",
            )
            return

        if binding is None:
            self._refresh_image_card_membership(card)
            return

        layer = binding.layer
        try:
            if layer.visible == visible:
                card.refresh_overlay_channel_presentation(channel_index, binding)
                return
            layer.visible = visible
        except (TypeError, RuntimeError, ValueError) as error:
            card.refresh_overlay_channel_presentation(channel_index, binding)
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=[f"Could not update channel visibility: {error}"],
                kind="error",
            )
            return

    def _change_image_overlay_channel_color(
        self,
        image_name: str,
        channel_index: int,
        color: str,
    ) -> None:
        """Apply row intent; the napari ``colormap`` event renders the result."""
        card = self._find_image_card(image_name)
        if card is None:
            return

        try:
            binding = self._resolve_live_overlay_binding(
                image_name,
                channel_index,
            )
        except ValueError as error:
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=[str(error)],
                kind="error",
            )
            return

        if binding is None:
            self._refresh_image_card_membership(card)
            return

        normalized_color = _normalized_color_or_none(color)
        if normalized_color is None:
            card.refresh_overlay_channel_presentation(channel_index, binding)
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=[f'Could not update channel color: "{color}" is not a valid color.'],
                kind="error",
            )
            return

        layer = binding.layer
        try:
            if _solid_color_from_layer(layer) == normalized_color:
                card.refresh_overlay_channel_presentation(channel_index, binding)
                return
            layer.colormap = normalized_color
        except (TypeError, RuntimeError, ValueError) as error:
            card.refresh_overlay_channel_presentation(channel_index, binding)
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=[f"Could not update channel color: {error}"],
                kind="error",
            )
            return

    def _add_image_overlay_channel(
        self,
        image_name: str,
        channel_index: int,
        channel_color: str,
    ) -> None:
        """Handle one card add intent through the focused adapter operation."""
        card = self._find_image_card(image_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if card is None or sdata is None or not coordinate_system:
            if card is not None:
                card.finish_overlay_channel_add(channel_index, succeeded=False)
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        try:
            _, live_bindings = self._get_live_image_bindings(
                sdata,
                image_name,
                coordinate_system,
                channel_names=card.channel_names,
            )
            existing_binding = next(
                (binding for binding in live_bindings if binding.channel_index == channel_index),
                None,
            )
            if existing_binding is not None:
                card.set_loaded_image_bindings(
                    stack_binding=None,
                    overlay_bindings=live_bindings,
                )
                card.finish_overlay_channel_add(channel_index, succeeded=True)
                self._app_state.viewer_adapter.activate_layer(existing_binding.layer)
                return

            result = self._app_state.viewer_adapter.ensure_image_overlay_channel_loaded(
                sdata,
                image_name,
                coordinate_system,
                channel=channel_index,
                channel_color=channel_color,
            )
        except ValueError as error:
            card.finish_overlay_channel_add(channel_index, succeeded=False)
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=[str(error)],
                kind="error",
            )
            return

        card.finish_overlay_channel_add(channel_index, succeeded=True)
        self._app_state.viewer_adapter.activate_layer(result.primary_layer)
        self._apply_status_card_spec(
            self.global_action_feedback_label,
            build_image_loaded_card_spec(image_name, result),
        )

    def _remove_image_overlay_channel(
        self,
        image_name: str,
        channel_index: int,
    ) -> None:
        """Handle one card removal intent while preserving sibling layers."""
        card = self._find_image_card(image_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if card is None or sdata is None or not coordinate_system:
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        card.cache_overlay_channel_color(channel_index)
        try:
            removed_layer = self._app_state.viewer_adapter.remove_image_overlay_channel(
                sdata,
                image_name,
                coordinate_system,
                channel_index=channel_index,
            )
        except ValueError as error:
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=[str(error)],
                kind="error",
            )
            return

        if removed_layer is None:
            self._refresh_image_card_membership(card)
            return

        card.finish_overlay_channel_remove(channel_index, succeeded=True)
        self._set_action_feedback(
            title="Image Overlay Updated",
            lines=[f'Removed channel "{card.channel_names[channel_index]}" from the viewer.'],
            kind="success",
        )

    def _remove_all_image_overlay_channels(self, image_name: str) -> None:
        """Handle remove-all intent for one image's current overlay bindings."""
        card = self._find_image_card(image_name)
        sdata = self._app_state.sdata
        coordinate_system = self._app_state.coordinate_system
        if card is None or sdata is None or not coordinate_system:
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=["Load a SpatialData object and select a coordinate system first."],
                kind="error",
            )
            return

        try:
            _, bindings = self._get_live_image_bindings(
                sdata,
                image_name,
                coordinate_system,
                channel_names=card.channel_names,
            )
            card.cache_all_overlay_channel_colors()
            missing_target = False
            for binding in tuple(bindings):
                assert binding.channel_index is not None
                removed_layer = self._app_state.viewer_adapter.remove_image_overlay_channel(
                    sdata,
                    image_name,
                    coordinate_system,
                    channel_index=binding.channel_index,
                )
                missing_target = missing_target or removed_layer is None
                card.finish_overlay_channel_remove(
                    binding.channel_index,
                    succeeded=removed_layer is not None,
                )
        except ValueError as error:
            self._set_action_feedback(
                title="Image Overlay Error",
                lines=[str(error)],
                kind="error",
            )
            return

        if missing_target:
            self._refresh_image_card_membership(card)
        if bindings:
            self._set_action_feedback(
                title="Image Overlay Updated",
                lines=[f'Removed all overlay channels for image "{image_name}".'],
                kind="success",
            )

    def _update_section_empty_states(
        self,
        image_names: list[str],
        labels_names: list[str],
        shapes_names: list[str],
        points_names: list[str],
    ) -> None:
        self.images_group.set_count(len(image_names))
        self.labels_group.set_count(len(labels_names))
        self.shapes_group.set_count(len(shapes_names))
        self.points_group.set_count(len(points_names))
        self.images_empty_label.setVisible(not image_names)
        self.labels_empty_label.setVisible(not labels_names)
        self.shapes_empty_label.setVisible(not shapes_names)
        self.points_empty_label.setVisible(not points_names)
        self.images_section.setVisible(bool(image_names))
        self.labels_section.setVisible(bool(labels_names))
        self.shapes_section.setVisible(bool(shapes_names))
        self.points_widget.setVisible(bool(points_names))

    def _clear_cards(self) -> None:
        # Also for `refresh_from_sdata(None)`, which clears the cards without the full refresh.
        self._cancel_pending_annotation_restyles()
        _dispose_cards(self._image_cards)
        _dispose_cards(self._labels_cards)
        _dispose_cards(self._shape_cards)
        _clear_layout(self.images_section_layout)
        _clear_layout(self.labels_section_layout)
        _clear_layout(self.shapes_section_layout)
        self._image_cards = []
        self._labels_cards = []
        self._shape_cards = []
        self._image_rows = []
        self._labels_rows = []
        self._shape_rows = []
        self._expanded_image_names.clear()
        self._expanded_labels_names.clear()
        self._expanded_shapes_names.clear()
        self.points_widget.set_points_names([])
        self.points_widget.set_index_columns([])
        self.points_widget.set_value_source(None)
        self._last_points_load_request = None
        self._last_points_load_result = None
        self._points_controller.bind_source(None, None, None, None)

    def _set_action_feedback(
        self,
        message: str | None = None,
        *,
        title: str | None = None,
        lines: list[str] | None = None,
        kind: StatusCardKind | None = None,
        is_error: bool | None = None,
        tooltip_message: str | None = None,
    ) -> None:
        """Render viewer action feedback as the shared status-card pattern."""
        self._apply_status_card_spec(
            self.global_action_feedback_label,
            build_viewer_feedback_card_spec(
                message,
                title=title,
                lines=lines,
                kind=kind,
                is_error=is_error,
                tooltip_message=tooltip_message,
            ),
        )

    def _apply_status_card_spec(self, label: QLabel, spec: _ViewerStatusCardSpec | None) -> None:
        if spec is None:
            label.clear()
            label.setToolTip("")
            label.setStyleSheet("")
            label.hide()
            return

        set_status_card(
            label,
            title=spec.title,
            lines=list(spec.lines),
            kind=spec.kind,
            tooltip_message=spec.tooltip_message,
        )

    def _clear_action_feedback(self) -> None:
        self._apply_status_card_spec(self.global_action_feedback_label, None)

    def _sync_coordinate_system_combo_selection(self, coordinate_system: str | None) -> None:
        with QSignalBlocker(self.coordinate_system_combo):
            if coordinate_system is None:
                self.coordinate_system_combo.setCurrentIndex(-1)
                return

            index = self.coordinate_system_combo.findData(coordinate_system)
            self.coordinate_system_combo.setCurrentIndex(index)


def _get_linked_tables(
    sdata: SpatialData,
    table_names: list[str],
    discovered_tables: dict[str, LinkedTableColorSources],
) -> dict[str, LinkedTableColorSources]:
    """Return the color sources of each table linked to one card, by table name.

    Discovering a table's color sources classifies every `obs` column, which
    is slow for a large table. One table often annotates several elements,
    and each of their cards needs its sources. `discovered_tables` lets the
    cards of one rebuild or refresh (one pass) share them: it holds the tables
    discovered so far in the pass, and the tables discovered here are added
    to it.

    For example, take a table that annotates two sections in the same
    coordinate system, `labels_section_1` and `labels_section_2`. It is
    discovered once, for the `labels_section_1` card, and the
    `labels_section_2` card gets the same object from `discovered_tables`.
    Sections in different coordinate systems never share: the cards are built
    only for the elements of the active coordinate system. The labels and
    shapes cards of a pass share the dictionary, so a table that annotates
    both labels and shapes elements is also discovered once.

    Each pass starts with an empty dictionary, so it reads the tables as they
    are then. The dictionary is not a cache kept between passes.
    """
    linked_tables: dict[str, LinkedTableColorSources] = {}
    for table_name in table_names:
        if table_name not in discovered_tables:
            discovered_tables[table_name] = LinkedTableColorSources.from_table(sdata, table_name)
        linked_tables[table_name] = discovered_tables[table_name]
    return linked_tables


def _get_linked_tables_after_table_change(
    sdata: SpatialData,
    table_names: list[str],
    current_linked_tables: dict[str, LinkedTableColorSources],
    changed_table_name: str,
    discovered_tables: dict[str, LinkedTableColorSources],
) -> dict[str, LinkedTableColorSources]:
    """Return the color sources of each table linked to one card after a change to `changed_table_name`.

    Only the changed table is discovered again, once per pass through
    `discovered_tables`, as `_get_linked_tables(...)` does. The card keeps the
    sources it holds for its other linked tables: the event names the one table
    that changed.

    A linked table the card holds no sources for is discovered as well. This is
    not the usual path: a card gets all its tables when it is built, and a
    table linked later normally comes with its own table event. It happens
    when a table is linked without an event, for example from the console. Say
    the `blobs_labels` card holds sources for `table`, and the console adds
    `table_b`, which also annotates `blobs_labels`. When an event for `table`
    then refreshes the card, `table_b` is in `table_names` but not in
    `current_linked_tables`, so there is nothing to keep, and it is discovered.
    """
    linked_tables: dict[str, LinkedTableColorSources] = {}
    for table_name in table_names:
        current_sources = current_linked_tables.get(table_name)
        if table_name != changed_table_name and current_sources is not None:
            linked_tables[table_name] = current_sources
            continue
        if table_name not in discovered_tables:
            discovered_tables[table_name] = LinkedTableColorSources.from_table(sdata, table_name)
        linked_tables[table_name] = discovered_tables[table_name]
    return linked_tables


def _paths_read_by(style_spec: StyleSpec) -> frozenset[TableComponentPath]:
    """Return the table paths whose change can change the colors of a layer styled by `style_spec`.

    An `obs` source reads its column, and the palette stored for it in
    `uns["<column>_colors"]`, which `resolve_table_categorical_palette(...)`
    reads. A var source reads `X[:, var]` or `layers[<layer>][:, var]`, but
    `TableComponentPath` cannot name `X` or `layers` yet, so no table event can
    report a change to them, and a var source reads no path here. Return those
    paths once `TableComponentPath` accepts them. A shapes-column source reads
    no path either: a shapes column is not table data.
    """
    if style_spec.source_kind == "obs_column":
        return frozenset(
            {
                TableComponentPath("obs", (style_spec.value_key,)),
                TableComponentPath("uns", (f"{style_spec.value_key}_colors",)),
            }
        )
    return frozenset()


def _table_event_changes_styled_layer(
    event: TableStateChangedEvent,
    *,
    element_name: str,
    style_spec: StyleSpec,
) -> bool:
    """Return whether `event` changed data that the styled layer of `style_spec` on `element_name` reads.

    `element_name` is a labels or shapes element. The event must be about the
    spec's table and list a path the layer reads (`_paths_read_by(...)`). A
    changed palette, in `uns`, counts for every element, since the table's
    elements share it. Changed values, such as an `obs` column, count only
    when `element_name` is in `event.regions`: the elements whose rows
    changed. Only the spec and the event are compared; no data is read.

    For example, a table annotates labels `blobs` and shapes `cells`, and both
    have a layer styled by `user_class`. In Object Classification, a click that
    assigns an existing class to a label of `blobs` changes `obs/user_class`
    with regions `("blobs",)`: only the `blobs` layer is restyled, since no row
    of `cells` changed. A click that assigns a new class also adds its color to
    `uns["user_class_colors"]`, so the `cells` layer is restyled too, although
    its colors stay the same: existing classes keep their colors, and only rows
    of `blobs` have the new class. Telling these apart needs the data, which
    this rule does not read, so it accepts the extra restyle.
    """
    paths_read = _paths_read_by(style_spec)
    # A source that reads no table path is never changed by a table event: a
    # var source for now, and a shapes column, which has no `table_name`.
    if not paths_read or not isinstance(style_spec, TableColorSourceSpec):
        return False
    if style_spec.table_name != event.table_name:
        return False
    for path in event.paths & paths_read:
        if path.component == "uns":
            # The stored palette: shared by every element the table annotates.
            return True
        if element_name in event.regions:
            # The values changed, but only in the rows of the elements in `event.regions`.
            return True
    return False


def _clear_layout(layout: QLayout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        child_layout = item.layout()
        if widget is not None:
            widget.deleteLater()
        elif child_layout is not None:
            _clear_layout(child_layout)


def _dispose_cards(cards: Sequence[_ImageCardWidget | _LabelsCardWidget | _ShapesCardWidget]) -> None:
    """Disconnect the rows of `cards` from their napari layers before the cards are replaced or cleared."""
    for card in tuple(cards):
        card.dispose()


def _labels_style_spec(style_spec: StyleSpec) -> TableColorSourceSpec:
    """Return `style_spec` as the table source a labels layer is colored by.

    Raises
    ------
    ValueError
        If `style_spec` is not a table source.
    """
    if not isinstance(style_spec, TableColorSourceSpec):
        raise ValueError("A labels layer can only be colored by a table source.")
    return style_spec


def _split_live_bindings[B: (LabelsLayerBinding, ShapesLayerBinding)](
    bindings: Iterable[B],
    *,
    element_kind: str,
    element_name: str,
    coordinate_system: str,
) -> tuple[B | None, list[B]]:
    """Split the live bindings of one labels or shapes element into its primary binding and its styled bindings.

    `bindings` are in viewer order, and the styled bindings keep that order.
    `element_kind` is `"labels"` or `"shapes"`, used in the error messages.

    Raises
    ------
    ValueError
        If more than one primary binding, or more than one styled binding for
        the same source, is given, or a styled binding has no spec.
    """
    primary_bindings: list[B] = []
    styled_bindings: list[B] = []
    seen_specs: set[StyleSpec] = set()

    for binding in bindings:
        if binding.role == "primary":
            primary_bindings.append(binding)
            continue

        style_spec = binding.style_spec
        if style_spec is None:
            raise ValueError(f"A styled layer of {element_kind} `{element_name}` has no color source.")
        if style_spec in seen_specs:
            raise ValueError(
                f"Found multiple live styled layers for {element_kind} `{element_name}`, "
                f"coordinate system `{coordinate_system}`, and source `{style_spec.source_label}`."
            )
        seen_specs.add(style_spec)
        styled_bindings.append(binding)

    if len(primary_bindings) > 1:
        raise ValueError(
            f"Found multiple live primary layers for {element_kind} `{element_name}` "
            f"and coordinate system `{coordinate_system}`."
        )
    primary_binding = primary_bindings[0] if primary_bindings else None
    return primary_binding, styled_bindings


def _get_labels_in_coordinate_system(sdata: SpatialData, coordinate_system: str) -> list[str]:
    return [
        option.labels_name
        for option in get_spatialdata_labels_options_for_coordinate_system_from_sdata(
            sdata=sdata,
            coordinate_system=coordinate_system,
        )
    ]


def _get_images_in_coordinate_system(sdata: SpatialData, coordinate_system: str) -> list[str]:
    return [
        option.image_name
        for option in get_spatialdata_image_options_for_coordinate_system_from_sdata(
            sdata=sdata,
            coordinate_system=coordinate_system,
        )
    ]


def _get_shapes_in_coordinate_system(sdata: SpatialData, coordinate_system: str) -> list[str]:
    return [
        option.shapes_name
        for option in get_spatialdata_shapes_options_for_coordinate_system_from_sdata(
            sdata=sdata,
            coordinate_system=coordinate_system,
        )
    ]


def _get_points_in_coordinate_system(sdata: SpatialData, coordinate_system: str) -> list[str]:
    return [
        option.points_name
        for option in get_spatialdata_points_options_for_coordinate_system_from_sdata(
            sdata=sdata,
            coordinate_system=coordinate_system,
        )
    ]


def _get_points_index_columns(sdata: SpatialData, points_name: str) -> list[str]:
    points = getattr(sdata, "points", {}).get(points_name)
    if points is None:
        return []

    meta = getattr(points, "_meta", points)
    columns = list(getattr(meta, "columns", ()))
    index_columns: list[str] = []
    for column in columns:
        column_name = str(column)
        if column_name in {"x", "y"}:
            continue

        dtype = getattr(meta[column], "dtype", None)
        if dtype is None or is_bool_dtype(dtype) or is_numeric_dtype(dtype):
            continue
        if isinstance(dtype, pd.CategoricalDtype) or is_string_dtype(dtype) or is_object_dtype(dtype):
            index_columns.append(column_name)

    return index_columns

"""Child widget for creating or editing SpatialData Shapes elements."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from napari.layers import Shapes
from napari.layers.base._base_constants import ActionType
from napari.utils.events import Event
from qtpy.QtCore import QSignalBlocker, Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from spatialdata.transformations import get_transformation

from spatiato._app_state import (
    ShapesElementReloadedEvent,
    ShapesElementWrittenEvent,
    SpatiatoAppState,
    get_or_create_app_state,
)
from spatiato.core.shapes_annotation import (
    DEFAULT_SHAPES_INDEX_NAME,
    DEFAULT_SHAPES_INDEX_PREFIX,
    AnnotateShapesElementResult,
    CreateShapesElementRequest,
    EditShapesElementRequest,
    create_shapes_element_from_napari_shapes_layer,
    edit_shapes_element_from_napari_shapes_layer,
    validate_existing_shapes_source_geodataframe,
)
from spatiato.core.spatialdata import (
    get_annotating_table_names,
    get_coordinate_system_names_from_sdata,
    get_spatialdata_shapes_options_for_coordinate_system_from_sdata,
)
from spatiato.core.spatialdata_io import (
    load_shapes_element_from_store,
    shapes_element_exists_in_store,
)
from spatiato.core.validation import (
    normalize_spatialdata_name,
    spatialdata_element_name_exists,
)
from spatiato.viewer.adapter import ShapesLayerBinding
from spatiato.widgets.annotation.models import (
    AnnotationContext,
    ShapesAnnotationTarget,
    ShapesAnnotationTargetMode,
)
from spatiato.widgets.shapes_annotation._create_holes import (
    _apply_create_holes_plan,
    _create_holes_plan_from_selection,
)
from spatiato.widgets.shapes_annotation._edit_guard import _AnnotationLayerEditGuard
from spatiato.widgets.shapes_annotation._identity_feature_defaults import _AnnotationIdentityFeatureDefaultGuard
from spatiato.widgets.shapes_annotation._snapshot import (
    _annotation_layer_snapshots_equal,
    _capture_annotation_layer_snapshot,
    _empty_annotation_layer_snapshot,
    _ShapesAnnotationLayerSnapshot,
)
from spatiato.widgets.shapes_annotation.status_card import (
    _ShapesAnnotationStatusCardSpec,
    build_annotation_coordinate_system_missing_card_spec,
    build_annotation_create_layer_error_card_spec,
    build_annotation_create_target_ready_card_spec,
    build_annotation_edit_warning_card_spec,
    build_annotation_existing_shapes_opened_card_spec,
    build_annotation_existing_target_ready_card_spec,
    build_annotation_invalid_shapes_name_card_spec,
    build_annotation_layer_ready_card_spec,
    build_annotation_no_coordinate_systems_card_spec,
    build_annotation_no_spatialdata_card_spec,
    build_annotation_open_shapes_error_card_spec,
    build_annotation_reload_shapes_error_card_spec,
    build_annotation_reload_shapes_success_card_spec,
    build_annotation_save_error_card_spec,
    build_annotation_save_success_card_spec,
    build_annotation_save_unavailable_card_spec,
    build_annotation_shapes_name_exists_card_spec,
    build_annotation_shapes_unavailable_card_spec,
    build_annotation_target_missing_card_spec,
    build_create_holes_error_card_spec,
    build_create_holes_success_card_spec,
)
from spatiato.widgets.shared_styles import (
    ACTION_BUTTON_STYLESHEET,
    SECONDARY_BUTTON_STYLESHEET,
    WARNING_BUTTON_STYLESHEET,
    build_input_control_stylesheet,
    create_form_label,
    format_tooltip,
    set_status_card,
)

if TYPE_CHECKING:
    import geopandas as gpd
    import napari
    from spatialdata import SpatialData


_SOURCE = "shapes_annotation_widget"
_INPUT_CONTROL_STYLESHEET = build_input_control_stylesheet("QComboBox, QLineEdit")
_ANNOTATION_FIELD_MIN_WIDTH = 180
_STATUS_IDENTIFIER_MAX_LENGTH = 32
_DEFAULT_NEW_SHAPES_NAME = "new_shapes"
_CREATE_LAYER_TOOLTIP = "Create an editable annotation Shapes layer for the selected coordinate system."
_CREATE_HOLES_TOOLTIP = (
    "Select one shell polygon and one or more polygons fully inside it, then click Create holes. "
    "Shift-click polygons to add them to the selection. The largest selected polygon becomes the shell; "
    "selected inner polygons become holes."
)
_CREATE_HOLES_RESTORED_ERROR = "Holes could not be created. The original annotations were restored."
_SAVE_SHAPES_TOOLTIP = "Save the current annotation layer back to the selected SpatialData shapes element."
_RELOAD_SHAPES_TOOLTIP = "Reload the selected Shapes element from its backing zarr store."
_ShapesAnnotationContextChangeReason = Literal["coordinate_system", "shapes_target"]
_ShapesAnnotationDiscardReason = Literal["coordinate_system", "shapes_target", "reload", "remove_layer"]
_PRE_MUTATION_DATA_ACTIONS = frozenset(
    {
        ActionType.ADDING,
        ActionType.REMOVING,
        ActionType.CHANGING,
    }
)


# Temporary private alias for source compatibility while the public model moves
# to `widgets.annotation.models` as the shared parent-child contract.
_ShapesAnnotationTarget = ShapesAnnotationTarget


@dataclass(frozen=True)
class _ActivePrimaryShapesCandidate:
    """Compatible primary Shapes layer selected through napari's active layer."""

    layer: Shapes
    shapes_name: str
    coordinate_system: str


@dataclass(frozen=True)
class _ShapesAnnotationSession:
    """Locked save target and source metadata for one annotation session.

    Attributes
    ----------
    mode
        Whether the active layer belongs to create-new or edit-existing
        annotation workflow.
    shapes_name
        The locked `sdata.shapes[...]` element name this session saves to.
    coordinate_system
        The locked coordinate system whose transformed coordinates are shown in
        the editable napari layer and used when saving.
    source_shapes_index_feature_name
        Feature column on the napari layer that stores each row's source
        GeoDataFrame index value. SpatialData keeps row identity in the
        GeoDataFrame index; napari keeps it in `layer.features`.
    source_geodataframe
        Defensive snapshot of the source GeoDataFrame for edit-existing
        sessions. It is used to preserve non-geometry columns and source index
        metadata when saving edits. Create-new sessions keep this as `None`
        because there is no source GeoDataFrame before the first save. After
        first save, the saved element can be treated as the source for later
        overwrite saves.
    source_geodataframe_index_name
        Derived name of the source GeoDataFrame index, if any. It is exposed as
        a property so the session keeps `source_geodataframe` as the single
        source of truth for source index metadata.
    table_linked
        Whether one or more SpatialData tables annotate this shapes element.
        Linked tables do not block editing, but the widget can warn that row
        additions or deletions may leave tables out of sync.
    target
        Parent-context Shapes target derived from the locked session mode and
        name. It introduces no independently mutable selection state.
    """

    mode: ShapesAnnotationTargetMode
    shapes_name: str
    coordinate_system: str
    source_shapes_index_feature_name: str
    source_geodataframe: gpd.GeoDataFrame | None = None
    table_linked: bool = False

    @property
    def target(self) -> ShapesAnnotationTarget:
        """Return the parent-context target represented by this session."""
        if self.mode == "create_new":
            return ShapesAnnotationTarget.create_new()
        return ShapesAnnotationTarget.edit_existing(self.shapes_name)

    @property
    def source_geodataframe_index_name(self) -> str | None:
        if self.source_geodataframe is None:
            return None
        return self.source_geodataframe.index.name


@dataclass(frozen=True)
class _AnnotationLayerReadiness:
    """Readiness of the widget-owned annotation layer for annotation actions.

    Attributes
    ----------
    actionable
        Whether the current widget-owned layer has enough locked session state
        to run actions such as Save shapes and Create holes.
    status
        Optional status-card message that explains the current readiness.
    """

    actionable: bool
    status: _ShapesAnnotationStatusCardSpec | None = None


class ShapesAnnotation(QWidget):
    """Context-driven child for editing one parent-selected Shapes target.

    | State                                    | Authoritative class  | Meaning                                                   |
    |------------------------------------------|----------------------|-----------------------------------------------------------|
    | ``AnnotationWidget._annotation_context`` | ``AnnotationWidget`` | Committed selection and dirty state shared with consumers |
    | ``_annotation_session``                  | ``ShapesAnnotation`` | Locked save target and metadata for the active workflow   |
    | ``_annotation_layer``                    | ``ShapesAnnotation`` | Live editable napari Shapes layer                         |
    | ``_annotation_clean_snapshot``           | ``ShapesAnnotation`` | Baseline used to derive whether the live layer is dirty   |

    ``_last_reported_dirty_state`` only deduplicates child-to-parent
    notifications.

    Shapes-name validation remains child-owned. For create-new, the proposed
    name belongs to this widget's input and is not part of the parent-owned
    ``ShapesAnnotationTarget``. For edit-existing, the parent filters the
    selectable elements, while this child verifies that the selected element
    is still usable when opening it. Core Shapes conversion then validates the
    GeoDataFrame and geometry contract.

    The parent applies its committed selection through
    ``apply_annotation_context()``. While a layer is active, the incoming
    context must describe its locked child session. Before committing a Shapes
    target or coordinate system that does not describe that session, the parent
    must close it through ``try_close_edit_session()``. If the session is dirty,
    the user may cancel that transition.

    Before the Viewer removes a primary shapes layer itself, the parent asks
    ``confirm_primary_shapes_layer_removal()``. It only asks the user and
    changes no state; when the Viewer then removes the layer this widget
    edits, ``_on_viewer_layer_removed()`` ends the session, as for a removal
    from napari's layer list.
    """

    edit_session_dirty_changed = Signal(bool)
    shapes_target_change_requested = Signal(object)
    edit_session_saved = Signal(object)

    def __init__(self, napari_viewer: napari.Viewer | None = None) -> None:
        super().__init__()
        self.setObjectName("shapes_annotation_widget")

        self._viewer = napari_viewer
        self._app_state = get_or_create_app_state(napari_viewer)
        self._annotation_context = AnnotationContext(
            sdata=None,
            coordinate_system=None,
            shapes_target=None,
            has_unsaved_shapes_changes=False,
        )
        self._coordinate_systems: list[str] = []
        self._available_existing_shapes_names: list[str] = []
        self._validated_shapes_name: str | None = None
        self._annotation_session: _ShapesAnnotationSession | None = None
        self._annotation_layer: Shapes | None = None
        self._annotation_edit_guard = _AnnotationLayerEditGuard(
            warning_callback=self._set_annotation_edit_warning,
            polygon_edit_finished_callback=self._reset_annotation_edit_warning,
            can_space_pan_draw=self._can_annotation_layer_space_pan_draw,
        )
        self._annotation_identity_feature_default_guard = _AnnotationIdentityFeatureDefaultGuard()
        self._annotation_clean_snapshot: _ShapesAnnotationLayerSnapshot | None = None
        self._last_reported_dirty_state = False
        # Suppress layer-removal and active-layer callbacks during layer
        # transitions owned by this widget.
        self._is_handling_widget_owned_layer_transition = False
        # Ignore primary-shapes registration events emitted by open operations
        # that this widget started itself.
        self._is_handling_widget_owned_registration = False
        self._is_handling_active_layer_change = False

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(10)
        self.content_layout = root_layout

        self.status_label = QLabel()
        self.status_label.setObjectName("shapes_annotation_status_label")
        self.status_label.setWordWrap(True)

        form_layout = QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form_layout.setHorizontalSpacing(12)
        form_layout.setVerticalSpacing(10)

        self.new_shapes_name_label = create_form_label("New shapes name")
        self.new_shapes_name_label.setObjectName("shapes_annotation_new_shapes_name_label")

        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("shapes_annotation_new_shapes_name_edit")
        self.name_edit.setPlaceholderText(_DEFAULT_NEW_SHAPES_NAME)
        self.name_edit.setStyleSheet(_INPUT_CONTROL_STYLESHEET)
        self.name_edit.setMinimumWidth(_ANNOTATION_FIELD_MIN_WIDTH)

        form_layout.addRow(self.new_shapes_name_label, self.name_edit)

        button_grid = QGridLayout()
        button_grid.setContentsMargins(0, 0, 0, 0)
        button_grid.setHorizontalSpacing(8)
        button_grid.setVerticalSpacing(8)

        self.create_layer_button = QPushButton("Create layer")
        self.create_layer_button.setObjectName("shapes_annotation_create_layer_button")
        self.create_layer_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.create_layer_button.setStyleSheet(ACTION_BUTTON_STYLESHEET)
        self.create_layer_button.setToolTip(format_tooltip(_CREATE_LAYER_TOOLTIP))

        self.create_holes_button = QPushButton("Create holes")
        self.create_holes_button.setObjectName("shapes_annotation_create_holes_button")
        self.create_holes_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.create_holes_button.setStyleSheet(ACTION_BUTTON_STYLESHEET)
        self.create_holes_button.setToolTip(format_tooltip(_CREATE_HOLES_TOOLTIP))

        self.save_shapes_button = QPushButton("Save shapes")
        self.save_shapes_button.setObjectName("shapes_annotation_save_shapes_button")
        self.save_shapes_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_shapes_button.setStyleSheet(ACTION_BUTTON_STYLESHEET)
        self.save_shapes_button.setToolTip(format_tooltip(_SAVE_SHAPES_TOOLTIP))

        self.reload_shapes_button = QPushButton("Reload shapes")
        self.reload_shapes_button.setObjectName("shapes_annotation_reload_shapes_button")
        self.reload_shapes_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reload_shapes_button.setStyleSheet(ACTION_BUTTON_STYLESHEET)
        self.reload_shapes_button.setToolTip(format_tooltip(_RELOAD_SHAPES_TOOLTIP))

        button_grid.addWidget(self.create_layer_button, 0, 0)
        button_grid.addWidget(self.create_holes_button, 0, 1)
        button_grid.addWidget(self.save_shapes_button, 1, 0)
        button_grid.addWidget(self.reload_shapes_button, 1, 1)
        button_grid.setColumnStretch(0, 1)
        button_grid.setColumnStretch(1, 1)

        self.content_layout.addLayout(form_layout)
        self.content_layout.addLayout(button_grid)
        self.content_layout.addWidget(self.status_label)

        self._app_state.viewer_adapter.primary_shapes_layer_registered.connect(self._on_primary_shapes_layer_registered)
        self.name_edit.textChanged.connect(self._on_shapes_name_changed)
        self.create_layer_button.clicked.connect(self._on_create_layer_clicked)
        self.create_holes_button.clicked.connect(self._on_create_holes_clicked)
        self.save_shapes_button.clicked.connect(self._on_save_shapes_clicked)
        self.reload_shapes_button.clicked.connect(self._on_reload_shapes_clicked)
        viewer_layers = getattr(napari_viewer, "layers", None)
        layer_events = getattr(viewer_layers, "events", None)
        layer_inserted_event = getattr(layer_events, "inserted", None)
        layer_inserted_connect = getattr(layer_inserted_event, "connect", None)
        if callable(layer_inserted_connect):
            layer_inserted_connect(self._on_viewer_layer_inserted)
        layer_removed_event = getattr(layer_events, "removed", None)
        layer_removed_connect = getattr(layer_removed_event, "connect", None)
        if callable(layer_removed_connect):
            layer_removed_connect(self._on_viewer_layer_removed)
        selection = getattr(viewer_layers, "selection", None)
        active_layer_event = getattr(getattr(selection, "events", None), "active", None)
        active_layer_connect = getattr(active_layer_event, "connect", None)
        if callable(active_layer_connect):
            active_layer_connect(self._on_active_layer_changed)
        self._set_create_name_controls_visible(False)
        self._refresh_create_layer_state()

    @property
    def app_state(self) -> SpatiatoAppState:
        """Return the shared per-viewer Spatiato app state."""
        return self._app_state

    @property
    def _annotation_shapes_name(self) -> str | None:
        session = self._annotation_session
        return None if session is None else session.shapes_name

    @property
    def _annotation_coordinate_system(self) -> str | None:
        session = self._annotation_session
        return None if session is None else session.coordinate_system

    @property
    def selected_spatialdata(self) -> SpatialData | None:
        """Return the parent-supplied SpatialData object backing this child."""
        return self._annotation_context.sdata

    @property
    def selected_coordinate_system(self) -> str | None:
        """Return the selected coordinate system."""
        return self._annotation_context.coordinate_system

    @property
    def validated_shapes_name(self) -> str | None:
        """Return the currently validated shapes element name."""
        return self._validated_shapes_name

    @property
    def has_unsaved_changes(self) -> bool:
        """Return whether the active Shapes edit session differs from its clean snapshot."""
        return self._annotation_layer_has_unsaved_changes()

    def apply_annotation_context(self, context: AnnotationContext) -> None:
        """Adopt a context already committed by the Annotation parent.

        This method never prompts or changes parent-owned selectors. The parent
        must close an incompatible active session before supplying a different
        coordinate system or Shapes target. An existing target in a committed
        parent context has already passed the shared GeoDataFrame edit-validity
        check; the child validates only the rendered napari layer and binding.
        """
        if context.sdata is not None and context.sdata is not self._app_state.sdata:
            raise ValueError("Annotation context SpatialData must match the shared app state.")
        # Coordinate-system availability is validated centrally by
        # SpatiatoAppState. This defensive boundary check does not repeat that
        # validation; it ensures the child received the same parent-committed
        # shared value.
        if context.coordinate_system != self._app_state.coordinate_system:
            raise ValueError("Annotation context coordinate system must match the shared app state.")

        # App-state sdata replacement removes registered layers before this
        # child receives its new context, so clear stale annotation UI state when our tracked
        # layer has already disappeared from the Spatiato binding registry.
        if (
            self._annotation_layer is not None
            and self._app_state.viewer_adapter.layer_bindings.get_binding(self._annotation_layer) is None
        ):
            self._clear_annotation_state()

        next_coordinate_system = context.coordinate_system
        next_target = context.shapes_target
        session = self._annotation_session
        context_preserves_active_session = (
            session is not None
            and next_coordinate_system == session.coordinate_system
            and next_target == session.target
        )
        if self._annotation_layer is not None and not context_preserves_active_session:
            raise RuntimeError(
                "Cannot apply an annotation context that does not match the active Shapes edit session. "
                "Close the active edit session before applying another context."
            )

        previous_coordinate_system = self._annotation_context.coordinate_system
        previous_target = self._annotation_context.shapes_target
        self._annotation_context = context
        sdata = context.sdata
        self._coordinate_systems = [] if sdata is None else get_coordinate_system_names_from_sdata(sdata)
        if sdata is None or next_coordinate_system is None:
            self._available_existing_shapes_names = []
        else:
            # Parent selector refresh and child layer adoption share this cheap
            # names-only view. The parent validates a requested existing target
            # before it commits the AnnotationContext supplied here.
            self._available_existing_shapes_names = [
                option.shapes_name
                for option in get_spatialdata_shapes_options_for_coordinate_system_from_sdata(
                    sdata=sdata,
                    coordinate_system=next_coordinate_system,
                )
            ]

        self._set_create_name_controls_visible(next_target is not None and next_target.mode == "create_new")
        self._refresh_create_layer_state()
        selection_changed = previous_coordinate_system != next_coordinate_system or previous_target != next_target
        if (
            selection_changed
            and next_target is not None
            and next_target.mode == "edit_existing"
            and self._annotation_layer is None
        ):
            self._open_existing_annotation_layer()

    def _on_shapes_name_changed(self, _text: str) -> None:
        self._refresh_create_layer_state()

    def show_shapes_target_validation_error(self, message: str) -> None:
        """Show why the parent rejected an existing Shapes target."""
        self._apply_status_card_spec(build_annotation_open_shapes_error_card_spec(message))

    def _on_active_layer_changed(self, event: object) -> None:
        """Observe every active-layer change; later adoption only cares about compatible Shapes layers."""
        if self._is_handling_active_layer_change:
            return
        if self._is_handling_widget_owned_layer_transition:
            # `_discard_annotation_layer(...)` may call
            # `ensure_shapes_loaded(...)` to reload a clean copy of the old
            # saved layer before `_clear_annotation_state()` runs. That reload
            # can transiently activate the old layer; do not treat it as a
            # user-driven active-layer switch.
            return

        layer = getattr(event, "value", None)
        if layer is None or layer is self._annotation_layer:
            return

        self._is_handling_active_layer_change = True
        try:
            self._maybe_adopt_active_shapes_layer(layer)
        finally:
            self._is_handling_active_layer_change = False

    def _maybe_adopt_active_shapes_layer(self, layer: object) -> None:
        candidate = self._active_primary_shapes_candidate(layer)
        if candidate is None:
            return
        current_layer = self._annotation_layer
        target = _ShapesAnnotationTarget.edit_existing(candidate.shapes_name)
        self.shapes_target_change_requested.emit(target)
        if self._annotation_context.shapes_target != target or self._annotation_layer is current_layer:
            if current_layer is not None:
                # The user cancelled the dirty-session switch while we are
                # inside napari's active-layer-change handling for the
                # layer the user just clicked. If we reactivate the old
                # annotation layer immediately, Qt may still finish the
                # original click afterward and leave the new layer selected
                # visually. Defer reactivation of the old layer to the
                # next event-loop turn so cancel keeps napari and the
                # widget on the old layer.
                QTimer.singleShot(0, lambda: self._app_state.viewer_adapter.activate_layer(current_layer))
            self._refresh_create_layer_state()
            return

        # In the happy path this is still `None`: we either had no session or
        # the parent just closed a clean one. Keep the guard so a future context
        # side effect cannot open the same layer twice.
        if self._annotation_layer is None:
            self._open_existing_annotation_layer()

    def _active_primary_shapes_candidate(self, layer: object) -> _ActivePrimaryShapesCandidate | None:
        if not isinstance(layer, Shapes):
            return None

        sdata = self._app_state.sdata
        coordinate_system = self._annotation_context.coordinate_system
        if sdata is None or coordinate_system is None:
            return None

        binding = self._app_state.viewer_adapter.layer_bindings.get_binding(layer)
        if not isinstance(binding, ShapesLayerBinding):
            return None

        if (
            binding.element_type != "shapes"
            or binding.sdata_id != id(sdata)
            or binding.coordinate_system != coordinate_system
            or binding.role != "primary"
            or binding.shapes_rendering_mode != "shapes"
            or binding.style_spec is not None
            or binding.element_name not in self._available_existing_shapes_names
        ):
            return None

        return _ActivePrimaryShapesCandidate(
            layer=layer,
            shapes_name=binding.element_name,
            coordinate_system=coordinate_system,
        )

    def _on_primary_shapes_layer_registered(self, binding: object) -> None:
        if self._is_handling_widget_owned_registration:
            return
        if self._is_handling_widget_owned_layer_transition:
            # `_discard_annotation_layer(...)` may call
            # `ensure_shapes_loaded(...)` to reload a clean copy of the old
            # saved layer. That internal reload registers the layer before the
            # dirty session has been cleared, so the registration repair must
            # not adopt it.
            return
        if not isinstance(binding, ShapesLayerBinding):
            return

        active_layer = getattr(getattr(getattr(self._viewer, "layers", None), "selection", None), "active", None)
        # napari may expose the active layer through a PublicOnlyProxy in
        # plugin widgets; Spatiato bindings keep the real layer object.
        active_layer = getattr(active_layer, "__wrapped__", active_layer)
        if binding.layer is active_layer:
            # Catch primary shapes loaded through the Viewer widget's "Load in
            # viewer" button. `ensure_shapes_loaded(...)` calls
            # `_add_layer_to_viewer(...)` before `register_shapes_layer(...)`.
            # Napari can make that inserted layer active immediately, so
            # `_on_active_layer_changed` sees it before the binding exists and
            # rejects it as unbound. Once this registration signal fires, the
            # binding exists. Repair adoption here because the Viewer widget's
            # later
            # `activate_layer(...)` call may set `selection.active` to the
            # already-active layer. Napari returns early in that case, so it
            # may not emit a second active event for `_on_active_layer_changed`;
            # catch that missed active-layer adoption here.
            self._maybe_adopt_active_shapes_layer(binding.layer)
            return

        if self._annotation_layer is not None or self._annotation_session is not None:
            return

        sdata = self._app_state.sdata
        target = self._annotation_context.shapes_target
        coordinate_system = self._annotation_context.coordinate_system
        if (
            sdata is None
            or target is None
            or target.mode != "edit_existing"
            or target.existing_shapes_name is None
            or coordinate_system is None
        ):
            return

        if (
            binding.sdata_id != id(sdata)
            or binding.element_name != target.existing_shapes_name
            or binding.coordinate_system != coordinate_system
            or binding.role != "primary"
        ):
            return

        self._refresh_create_layer_state()
        self._open_existing_annotation_layer()

    def _on_viewer_layer_inserted(self, event: object) -> None:
        """Notice Shapes layers created or imported through napari's own UI."""
        layer = getattr(event, "value", None)
        if not isinstance(layer, Shapes):
            return

        # This hook lets Annotation react when the user creates or imports a
        # Shapes layer through napari itself (a native Shapes layer).
        # Spatiato-managed insertions are filtered out by the deferred
        # `layer_bindings.get_binding(layer)` check in
        # `_maybe_adopt_native_shapes_layer(...)`.
        # Spatiato-managed shapes paths in `ViewerAdapter` call
        # `_add_layer_to_viewer(self._viewer, layer)` before
        # `self.register_shapes_layer(...)`. `_add_layer_to_viewer(...)` emits
        # this raw insertion event, but Annotation should not adopt layers that
        # were added by the ViewerAdapter. `QTimer.singleShot(0, ...)` queues the
        # callback for the end of the current Qt event-loop turn, giving Spatiato
        # time to register its own binding before we decide whether this is still
        # an unbound native napari layer.
        QTimer.singleShot(0, lambda layer=layer: self._maybe_adopt_native_shapes_layer(layer))

    def _maybe_adopt_native_shapes_layer(self, layer: object) -> None:
        if not isinstance(layer, Shapes):
            return
        if not self._viewer_contains_layer(layer):
            return
        if self._app_state.viewer_adapter.layer_bindings.get_binding(layer) is not None:
            return
        if getattr(layer, "ndim", 2) != 2:
            return

        sdata = self._app_state.sdata
        coordinate_system = self._annotation_context.coordinate_system
        if sdata is None or coordinate_system is None:
            return

        current_layer = self._annotation_layer
        create_target = _ShapesAnnotationTarget.create_new()
        self.shapes_target_change_requested.emit(create_target)
        if current_layer is not None and self._annotation_layer is current_layer:
            self._remove_pending_native_shapes_layer(layer)
            if self._viewer_contains_layer(current_layer):
                # Native file imports are inserted before Annotation can
                # ask whether to discard. If the user cancels, remove that
                # pending import and defer reactivation of the
                # kept dirty annotation layer until napari finishes the
                # insertion/removal event handling.
                QTimer.singleShot(0, lambda: self._app_state.viewer_adapter.activate_layer(current_layer))
            self._refresh_create_layer_state()
            return
        if self._annotation_context.shapes_target != create_target:
            # A directly constructed context-driven child has no parent to
            # accept target changes; leave the native napari layer untouched.
            return

        if not self._viewer_contains_layer(layer):
            return
        if self._app_state.viewer_adapter.layer_bindings.get_binding(layer) is not None:
            return

        shapes_name = self._unique_new_shapes_name_for_native_layer(layer)
        self._adopt_native_shapes_layer(layer, shapes_name=shapes_name, coordinate_system=coordinate_system)

    def _remove_pending_native_shapes_layer(self, layer: Shapes) -> None:
        if not self._viewer_contains_layer(layer):
            return
        if self._app_state.viewer_adapter.layer_bindings.get_binding(layer) is not None:
            return

        layers = getattr(self._viewer, "layers", None)
        remove_layer = getattr(layers, "remove", None)
        if not callable(remove_layer):
            return

        # Removing the pending import is widget-owned cleanup after the user
        # cancels adoption, so suppress layer-removal/active-layer callbacks
        # that should not reset or switch the still-dirty annotation session.
        with self._suppress_widget_owned_layer_transition_callbacks():
            remove_layer(layer)

    @contextmanager
    def _suppress_widget_owned_layer_transition_callbacks(self) -> Generator[None]:
        """Ignore layer callbacks caused by widget-owned layer transitions."""
        previous_layer_transition_guard = self._is_handling_widget_owned_layer_transition
        self._is_handling_widget_owned_layer_transition = True
        try:
            yield
        finally:
            self._is_handling_widget_owned_layer_transition = previous_layer_transition_guard

    @contextmanager
    def _suppress_widget_owned_registration_callbacks(self) -> Generator[None]:
        """Ignore registration callbacks emitted by widget-owned operations."""
        previous_registration_guard = self._is_handling_widget_owned_registration
        self._is_handling_widget_owned_registration = True
        try:
            yield
        finally:
            self._is_handling_widget_owned_registration = previous_registration_guard

    def _viewer_contains_layer(self, layer: object) -> bool:
        layers = getattr(self._viewer, "layers", None)
        if layers is None:
            return False
        try:
            return any(candidate is layer for candidate in layers)
        except TypeError:
            return False

    def _unique_new_shapes_name_for_native_layer(self, layer: Shapes) -> str:
        sdata = self._app_state.sdata
        if sdata is None:
            return _DEFAULT_NEW_SHAPES_NAME

        try:
            base_name = normalize_spatialdata_name(getattr(layer, "name", ""), "Shapes element name")
        except ValueError:
            base_name = _DEFAULT_NEW_SHAPES_NAME

        shapes_name = base_name
        suffix = 1
        while spatialdata_element_name_exists(sdata, shapes_name):
            shapes_name = f"{base_name}_{suffix}"
            suffix += 1
        return shapes_name

    def _adopt_native_shapes_layer(self, layer: Shapes, *, shapes_name: str, coordinate_system: str) -> None:
        sdata = self._app_state.sdata
        if sdata is None:
            return

        with QSignalBlocker(self.name_edit):
            self.name_edit.setText(shapes_name)
        layer.name = shapes_name
        # Normalize native napari layers into Annotation's visual contract before
        # registering the layer and capturing the clean annotation baseline.
        self._app_state.viewer_adapter.apply_primary_shapes_layer_style(layer)
        with self._suppress_widget_owned_layer_transition_callbacks():
            layer = self._app_state.viewer_adapter.normalize_native_shapes_layer_for_annotation(
                layer,
                source_shapes_index_feature_name=DEFAULT_SHAPES_INDEX_NAME,
            )

        with self._suppress_widget_owned_registration_callbacks():
            self._app_state.viewer_adapter.register_shapes_layer(
                layer,
                sdata=sdata,
                shapes_name=shapes_name,
                coordinate_system=coordinate_system,
                shapes_rendering_mode="shapes",
                source_shapes_index_feature_name=DEFAULT_SHAPES_INDEX_NAME,
            )

        self._annotation_layer = layer
        self._annotation_edit_guard.attach(layer)
        self._annotation_identity_feature_default_guard.attach(
            layer,
            feature_name=DEFAULT_SHAPES_INDEX_NAME,
        )
        self._annotation_session = _ShapesAnnotationSession(
            mode="create_new",
            shapes_name=shapes_name,
            coordinate_system=coordinate_system,
            source_shapes_index_feature_name=DEFAULT_SHAPES_INDEX_NAME,
        )
        self._annotation_clean_snapshot = self._initial_native_layer_clean_snapshot(layer)
        self._connect_annotation_dirty_events(layer)
        self._set_create_name_controls_visible(True)
        self._app_state.viewer_adapter.activate_layer(layer)
        self._refresh_create_layer_state()

    def _initial_native_layer_clean_snapshot(self, layer: Shapes) -> _ShapesAnnotationLayerSnapshot:
        # Empty native layers should be clean as they are, including any empty
        # feature schema. Non-empty native/imported layers are unsaved Spatiato
        # annotations, so compare them against an empty baseline and mark them
        # dirty immediately until the user saves them.
        if len(layer.data) == 0:
            return _capture_annotation_layer_snapshot(layer)
        return _empty_annotation_layer_snapshot()

    def _on_create_layer_clicked(self) -> None:
        if self._annotation_layer is not None:
            return

        self._refresh_create_layer_state()
        target = self._annotation_context.shapes_target
        if target is None or target.mode != "create_new":
            return

        self._open_create_new_annotation_layer()

    def _open_create_new_annotation_layer(self) -> None:
        sdata = self._app_state.sdata
        shapes_name = self._validated_shapes_name
        coordinate_system = self._annotation_context.coordinate_system
        if sdata is None or shapes_name is None or coordinate_system is None:
            return

        try:
            layer = self._app_state.viewer_adapter.create_empty_primary_shapes_layer(
                sdata,
                shapes_name,
                coordinate_system,
                source_shapes_index_feature_name=DEFAULT_SHAPES_INDEX_NAME,
            )
        except ValueError as error:
            self._apply_status_card_spec(build_annotation_create_layer_error_card_spec(str(error)))
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        self._annotation_layer = layer
        self._annotation_edit_guard.attach(layer)
        self._annotation_identity_feature_default_guard.attach(
            layer,
            feature_name=DEFAULT_SHAPES_INDEX_NAME,
        )
        self._annotation_session = _ShapesAnnotationSession(
            mode="create_new",
            shapes_name=shapes_name,
            coordinate_system=coordinate_system,
            source_shapes_index_feature_name=DEFAULT_SHAPES_INDEX_NAME,
        )
        self._annotation_clean_snapshot = _capture_annotation_layer_snapshot(layer)
        self._connect_annotation_dirty_events(layer)
        self._set_create_name_controls_visible(True)
        self._app_state.viewer_adapter.activate_layer(layer)
        self._refresh_create_layer_state()

    def _open_existing_annotation_layer(self) -> None:
        sdata = self._app_state.sdata
        target = self._annotation_context.shapes_target
        coordinate_system = self._annotation_context.coordinate_system
        shapes_name = self._validated_shapes_name
        if (
            sdata is None
            or coordinate_system is None
            or target is None
            or target.mode != "edit_existing"
            or shapes_name is None
        ):
            return

        load_result = None
        try:
            # AnnotationWidget validated this selected source before committing
            # the context and releasing any previous edit session. Do not repeat
            # that potentially expensive GeoDataFrame validation in the child.
            source_geodataframe = sdata.shapes[shapes_name]
            # `ensure_shapes_loaded(...)` emits `primary_shapes_layer_registered`
            # when it creates/registers a layer. This widget handles that
            # signal by calling `_open_existing_annotation_layer(...)` for
            # matching selected targets, so suppress the emitted event while
            # this method is already setting up the session.
            with self._suppress_widget_owned_registration_callbacks():
                load_result = self._app_state.viewer_adapter.ensure_shapes_loaded(
                    sdata,
                    shapes_name,
                    coordinate_system,
                )
            layer = load_result.layer
            binding = self._validate_opened_existing_shapes_layer(
                layer,
                source_row_count=len(source_geodataframe),
                shapes_name=shapes_name,
                coordinate_system=coordinate_system,
            )
        except ValueError as error:
            if load_result is not None and load_result.created:
                self._app_state.viewer_adapter.remove_shapes_layer(sdata, shapes_name, coordinate_system)
            self._apply_status_card_spec(build_annotation_open_shapes_error_card_spec(str(error)))
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        self._adopt_existing_annotation_layer(
            sdata=sdata,
            source_geodataframe=source_geodataframe,
            layer=layer,
            binding=binding,
            shapes_name=shapes_name,
            coordinate_system=coordinate_system,
        )

    def _adopt_existing_annotation_layer(
        self,
        *,
        sdata: SpatialData,
        source_geodataframe: gpd.GeoDataFrame,
        layer: Shapes,
        binding: ShapesLayerBinding,
        shapes_name: str,
        coordinate_system: str,
    ) -> None:
        """Adopt one validated primary Shapes layer as a clean edit session."""
        self._disconnect_annotation_dirty_events()
        self._annotation_edit_guard.disconnect()
        self._annotation_identity_feature_default_guard.disconnect()
        self._annotation_layer = layer
        self._annotation_edit_guard.attach(layer)
        self._annotation_identity_feature_default_guard.attach(
            layer,
            feature_name=binding.source_shapes_index_feature_name,
        )
        self._annotation_session = _ShapesAnnotationSession(
            mode="edit_existing",
            shapes_name=shapes_name,
            coordinate_system=coordinate_system,
            source_shapes_index_feature_name=binding.source_shapes_index_feature_name,
            source_geodataframe=source_geodataframe.copy(deep=True),
            table_linked=bool(get_annotating_table_names(sdata, shapes_name)),
        )
        self._annotation_clean_snapshot = _capture_annotation_layer_snapshot(layer)
        self._connect_annotation_dirty_events(layer)
        self._app_state.viewer_adapter.activate_layer(layer)
        self._refresh_create_layer_state()

    def _validate_opened_existing_shapes_layer(
        self,
        layer: object,
        *,
        source_row_count: int,
        shapes_name: str,
        coordinate_system: str,
    ) -> ShapesLayerBinding:
        if not isinstance(layer, Shapes):
            raise ValueError(
                "This shapes element is rendered as points and cannot be edited as polygon annotations yet."
            )

        binding = self._app_state.viewer_adapter.layer_bindings.get_binding(layer)
        if not isinstance(binding, ShapesLayerBinding):
            raise ValueError("Opened shapes layer is missing its Spatiato shapes binding.")

        if (
            binding.element_type != "shapes"
            or binding.element_name != shapes_name
            or binding.coordinate_system != coordinate_system
            or binding.sdata_id != id(self._app_state.sdata)
            or binding.role != "primary"
            or binding.shapes_rendering_mode != "shapes"
            or binding.style_spec is not None
        ):
            raise ValueError("Opened shapes layer is not a compatible primary shapes layer.")

        if binding.skipped_geometry_count:
            raise ValueError(
                "This shapes element cannot be edited because one or more source geometries were skipped while loading."
            )

        # `validate_existing_shapes_source_geodataframe(...)` already rejects
        # MultiPolygons explicitly. This binding check is the rendered-layer
        # guardrail: every source row must still map to exactly one napari row,
        # with no splitting, skipped rows, or reordering.
        if list(binding.source_row_id_by_rendered_row) != list(range(source_row_count)):
            raise ValueError(
                "This shapes element cannot be edited because one source row does not map to exactly one napari shape."
            )

        if binding.source_shapes_index_feature_name not in layer.features.columns:
            raise ValueError("Opened shapes layer is missing the source row identity feature column.")

        return binding

    def _on_save_shapes_clicked(self) -> None:
        readiness = self._refresh_save_shapes_state()
        if not readiness.actionable:
            if readiness.status is not None:
                self._apply_status_card_spec(readiness.status)
            return
        # `_refresh_save_shapes_state()` derives this enabled state from the
        # exact current/clean snapshot comparison. A direct or stale invocation
        # of this slot must not rewrite an unchanged Shapes element.
        if not self.save_shapes_button.isEnabled():
            return

        sdata = self._app_state.sdata
        layer = self._annotation_layer
        session = self._annotation_session
        if sdata is None or layer is None or session is None:
            return

        try:
            # The locked session mode is the save contract. Create-new gets one
            # guarded first save (`overwrite=False`); after success the session
            # is rebuilt as edit-existing so later saves overwrite through the
            # edit path.
            if session.mode == "create_new":
                request = CreateShapesElementRequest(
                    sdata=sdata,
                    shapes_name=session.shapes_name,
                    coordinate_system=session.coordinate_system,
                    overwrite=False,
                    index_name=DEFAULT_SHAPES_INDEX_NAME,
                    index_prefix=DEFAULT_SHAPES_INDEX_PREFIX,
                )
                result = create_shapes_element_from_napari_shapes_layer(request, layer)
            else:
                if session.source_geodataframe is None:
                    raise ValueError("Existing shapes session is missing its source GeoDataFrame metadata.")
                request = EditShapesElementRequest(
                    sdata=sdata,
                    shapes_name=session.shapes_name,
                    coordinate_system=session.coordinate_system,
                    source_geodataframe=session.source_geodataframe,
                    source_shapes_index_feature_name=session.source_shapes_index_feature_name,
                    index_prefix=DEFAULT_SHAPES_INDEX_PREFIX,
                )
                result = edit_shapes_element_from_napari_shapes_layer(request, layer)
            self._update_annotation_session_after_successful_save(
                sdata=sdata,
                layer=layer,
                result=result,
                previous_session=session,
            )
        except ValueError as error:
            self._refresh_save_shapes_state()
            self._apply_status_card_spec(build_annotation_save_error_card_spec(str(error)))
            return

        # Promote the parent target before refreshing the now-clean child.
        # Otherwise the dirty=False notification would be published against
        # the parent's still-current create-new target.
        self.edit_session_saved.emit(_ShapesAnnotationTarget.edit_existing(result.shapes_name))
        self._refresh_save_shapes_state()
        self._app_state.emit_shapes_element_written(
            ShapesElementWrittenEvent(
                sdata=sdata,
                shapes_name=result.shapes_name,
                coordinate_system=result.coordinate_system,
                source=_SOURCE,
            )
        )
        self._apply_status_card_spec(
            build_annotation_save_success_card_spec(
                result=result,
                table_linked=self._annotation_session.table_linked if self._annotation_session is not None else False,
            )
        )

    def _on_reload_shapes_clicked(self) -> None:
        """Reload the selected persisted Shapes element into the live edit session."""
        if not self._refresh_reload_shapes_state():
            return

        sdata = self._app_state.sdata
        target = self._annotation_context.shapes_target
        coordinate_system = self._annotation_context.coordinate_system
        if (
            sdata is None
            or target is None
            or target.mode != "edit_existing"
            or target.existing_shapes_name is None
            or coordinate_system is None
        ):
            return

        if self._annotation_layer_has_unsaved_changes():
            if not self._confirm_discard_annotation_layer(reason="reload"):
                return

        shapes_name = target.existing_shapes_name
        previous_live_element = sdata.shapes.get(shapes_name)

        def validate_reload_candidate(candidate: gpd.GeoDataFrame) -> None:
            validate_existing_shapes_source_geodataframe(candidate)
            available_coordinate_systems = set(get_transformation(candidate, get_all=True))
            if coordinate_system not in available_coordinate_systems:
                available = ", ".join(f"`{name}`" for name in sorted(available_coordinate_systems)) or "none"
                raise ValueError(
                    f"Coordinate system `{coordinate_system}` is not available for persisted Shapes element "
                    f"`{shapes_name}`. Available coordinate systems: {available}."
                )

        try:
            reloaded_geodataframe = load_shapes_element_from_store(
                sdata,
                shapes_name,
                validate_before_install=validate_reload_candidate,
            )
            # Keep the old editable layer registered until the replacement has
            # been completely built and registered. These guards prevent the
            # child from treating that widget-owned swap as a user layer change.
            with (
                self._suppress_widget_owned_layer_transition_callbacks(),
                self._suppress_widget_owned_registration_callbacks(),
            ):
                load_result = self._app_state.viewer_adapter.replace_primary_shapes_layer(
                    sdata,
                    shapes_name,
                    coordinate_system,
                )
            layer = load_result.layer
            binding = self._validate_opened_existing_shapes_layer(
                layer,
                source_row_count=len(reloaded_geodataframe),
                shapes_name=shapes_name,
                coordinate_system=coordinate_system,
            )
            self._adopt_existing_annotation_layer(
                sdata=sdata,
                source_geodataframe=reloaded_geodataframe,
                layer=layer,
                binding=binding,
                shapes_name=shapes_name,
                coordinate_system=coordinate_system,
            )
        except Exception as error:  # noqa: BLE001
            if previous_live_element is not None:
                sdata.shapes[shapes_name] = previous_live_element
            self._refresh_save_shapes_state()
            self._apply_status_card_spec(build_annotation_reload_shapes_error_card_spec(str(error)))
            return

        self._app_state.emit_shapes_element_reloaded(
            ShapesElementReloadedEvent(
                sdata=sdata,
                shapes_name=shapes_name,
                coordinate_system=coordinate_system,
                source=_SOURCE,
            )
        )
        self._apply_status_card_spec(
            build_annotation_reload_shapes_success_card_spec(
                shapes_name=shapes_name,
                coordinate_system=coordinate_system,
                row_count=len(reloaded_geodataframe),
            )
        )

    def _on_create_holes_clicked(self) -> None:
        readiness = self._refresh_save_shapes_state()
        if not readiness.actionable:
            if readiness.status is not None:
                self._apply_status_card_spec(readiness.status)
            return

        layer = self._annotation_layer
        session = self._annotation_session
        if layer is None or session is None:
            return

        try:
            plan = _create_holes_plan_from_selection(layer)
            applied = _apply_create_holes_plan(layer, plan)
        except ValueError as error:
            self._apply_status_card_spec(build_create_holes_error_card_spec(str(error)))
            return

        if not applied:
            self._refresh_save_shapes_state()
            self._apply_status_card_spec(build_create_holes_error_card_spec(_CREATE_HOLES_RESTORED_ERROR))
            return

        hole_count = len(plan.hole_row_indices)
        self._refresh_save_shapes_state()
        self._apply_status_card_spec(
            build_create_holes_success_card_spec(
                hole_count=hole_count,
                table_linked=session.table_linked,
            )
        )

    def _update_annotation_session_after_successful_save(
        self,
        *,
        sdata: SpatialData,
        layer: Shapes,
        result: AnnotateShapesElementResult,
        previous_session: _ShapesAnnotationSession,
    ) -> None:
        saved_geodataframe = validate_existing_shapes_source_geodataframe(sdata.shapes[result.shapes_name])
        source_shapes_index_feature_name = previous_session.source_shapes_index_feature_name
        if previous_session.mode == "create_new":
            source_shapes_index_feature_name = DEFAULT_SHAPES_INDEX_NAME
            # The typed create-new name has now been consumed by the saved
            # element, so reset the hidden field before it is shown again.
            self._clear_consumed_new_shapes_name()

        # Bring the Spatiato registry back in sync with the just-saved
        # SpatialData element. The same live layer can now represent a
        # different row count and source-index feature name than when it was
        # first registered.
        self._app_state.viewer_adapter.sync_primary_shapes_layer_binding(
            layer,
            sdata=sdata,
            shapes_name=result.shapes_name,
            coordinate_system=result.coordinate_system,
            source_row_id_by_rendered_row=range(len(saved_geodataframe)),
            source_shapes_index_feature_name=source_shapes_index_feature_name,
        )

        self._annotation_session = _ShapesAnnotationSession(
            mode="edit_existing",
            shapes_name=result.shapes_name,
            coordinate_system=result.coordinate_system,
            source_shapes_index_feature_name=source_shapes_index_feature_name,
            source_geodataframe=saved_geodataframe.copy(deep=True),
            table_linked=bool(get_annotating_table_names(sdata, result.shapes_name)),
        )
        self._annotation_identity_feature_default_guard.attach(
            layer,
            feature_name=source_shapes_index_feature_name,
        )
        self._annotation_clean_snapshot = _capture_annotation_layer_snapshot(layer)

    def _clear_consumed_new_shapes_name(self) -> None:
        with QSignalBlocker(self.name_edit):
            self.name_edit.clear()

    def _on_viewer_layer_removed(self, event: object) -> None:
        # Coordinate-system and shapes-target changes can remove the annotation
        # layer programmatically through `_discard_annotation_layer(...)` or
        # `_close_clean_annotation_session(...)`; those paths own cleanup, so
        # ignore the layer-removal event they emit. A removal from napari's
        # layer list, and the Viewer's removal of a primary shapes layer after
        # `confirm_primary_shapes_layer_removal(...)`, rely on this handler for
        # the cleanup.
        if self._is_handling_widget_owned_layer_transition:
            return

        layer = getattr(event, "value", None)
        if layer is not self._annotation_layer:
            return

        # The adapter also listens for layer removals, but callback order is not
        # part of the contract. Unregister defensively in case the widget
        # observes this event first.
        self._app_state.viewer_adapter.unregister_layer(layer)
        self._clear_annotation_state()
        self.shapes_target_change_requested.emit(_ShapesAnnotationTarget.create_new())
        self._refresh_create_layer_state()

    def _set_create_name_controls_visible(self, is_visible: bool) -> None:
        self.new_shapes_name_label.setVisible(is_visible)
        self.name_edit.setVisible(is_visible)
        self.name_edit.setEnabled(is_visible and self._annotation_layer is None)

    def _refresh_create_layer_state(self) -> None:
        """Update layer-creation readiness from current sdata, coordinate system, and name."""
        sdata = self._app_state.sdata
        coordinate_system = self._annotation_context.coordinate_system
        target = self._annotation_context.shapes_target
        self._validated_shapes_name = None
        self.create_layer_button.setText("Create layer")

        if self._annotation_layer is not None:
            self._validated_shapes_name = self._annotation_shapes_name
            self.create_layer_button.setEnabled(False)
            readiness = self._refresh_save_shapes_state()
            self._apply_status_card_spec(readiness.status)
            return

        if sdata is None:
            self._apply_status_card_spec(build_annotation_no_spatialdata_card_spec())
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        if not self._coordinate_systems:
            self._apply_status_card_spec(build_annotation_no_coordinate_systems_card_spec())
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        if coordinate_system is None:
            self._apply_status_card_spec(build_annotation_coordinate_system_missing_card_spec())
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        if target is None:
            self._apply_status_card_spec(build_annotation_target_missing_card_spec())
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        if target.mode == "edit_existing":
            shapes_name = target.existing_shapes_name
            if (
                shapes_name is None
                or shapes_name not in sdata.shapes
                or shapes_name not in self._available_existing_shapes_names
            ):
                self._apply_status_card_spec(build_annotation_shapes_unavailable_card_spec())
                self.create_layer_button.setEnabled(False)
                self._refresh_save_shapes_state()
                return

            self._validated_shapes_name = shapes_name
            self._apply_status_card_spec(
                build_annotation_existing_target_ready_card_spec(
                    shapes_name=shapes_name,
                    coordinate_system=coordinate_system,
                )
            )
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        try:
            shapes_name = normalize_spatialdata_name(self.name_edit.text(), "Shapes element name")
        except ValueError as error:
            self._apply_status_card_spec(build_annotation_invalid_shapes_name_card_spec(str(error)))
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        if spatialdata_element_name_exists(sdata, shapes_name):
            self._apply_status_card_spec(build_annotation_shapes_name_exists_card_spec(shapes_name))
            self.create_layer_button.setEnabled(False)
            self._refresh_save_shapes_state()
            return

        self._validated_shapes_name = shapes_name
        self._apply_status_card_spec(
            build_annotation_create_target_ready_card_spec(
                shapes_name=shapes_name,
                coordinate_system=coordinate_system,
            )
        )
        self.create_layer_button.setEnabled(True)
        self._refresh_save_shapes_state()

    def _refresh_save_shapes_state(self) -> _AnnotationLayerReadiness:
        """Update action button readiness for the widget-owned annotation layer."""
        readiness = self._evaluate_annotation_layer_readiness()
        self.create_holes_button.setEnabled(readiness.actionable)
        self._refresh_reload_shapes_state()
        self._refresh_save_and_dirty_state(layer_actionable=readiness.actionable)
        return readiness

    def _refresh_save_and_dirty_state(
        self,
        *,
        layer_actionable: bool,
    ) -> None:
        """Refresh Save readiness and parent dirty state from one snapshot comparison."""
        dirty = self._annotation_layer_has_unsaved_changes()
        self.save_shapes_button.setEnabled(layer_actionable and dirty)
        self._publish_dirty_state_if_changed(dirty)

    def _refresh_reload_shapes_state(self) -> bool:
        """Update whether the selected existing Shapes element can be reloaded."""
        sdata = self._app_state.sdata
        target = self._annotation_context.shapes_target
        if target is None or target.mode != "edit_existing" or target.existing_shapes_name is None:
            self.reload_shapes_button.setEnabled(False)
            self.reload_shapes_button.setToolTip(
                format_tooltip("Save a new Shapes element before reloading it from its backing store.")
            )
            return False
        if sdata is None or not sdata.is_backed():
            self.reload_shapes_button.setEnabled(False)
            self.reload_shapes_button.setToolTip(
                format_tooltip("Reload shapes is available only for SpatialData opened from a zarr store.")
            )
            return False

        shapes_name = target.existing_shapes_name
        try:
            exists_on_disk = shapes_element_exists_in_store(sdata, shapes_name)
        except ValueError as error:
            self.reload_shapes_button.setEnabled(False)
            self.reload_shapes_button.setToolTip(format_tooltip(str(error)))
            return False
        if not exists_on_disk:
            self.reload_shapes_button.setEnabled(False)
            self.reload_shapes_button.setToolTip(
                format_tooltip(f'Shapes element "{shapes_name}" is not available in the backing store.')
            )
            return False

        self.reload_shapes_button.setEnabled(True)
        self.reload_shapes_button.setToolTip(format_tooltip(_RELOAD_SHAPES_TOOLTIP))
        return True

    def _publish_dirty_state_if_changed(self, dirty: bool) -> None:
        """Notify the parent only when the snapshot-derived dirty state changes."""
        if dirty == self._last_reported_dirty_state:
            return
        self._last_reported_dirty_state = dirty
        # Child → parent: AnnotationWidget owns the shared context and must
        # republish this Shapes edit-session state to its other consumers.
        self.edit_session_dirty_changed.emit(dirty)

    def _connect_annotation_dirty_events(self, layer: Shapes) -> None:
        """Observe geometry mutations on the active annotation layer.

        Spatiato currently provides no feature-only Shapes editing
        workflow. Napari emits a completed data event after updating
        row-aligned features during shape additions and removals, so listening
        to features as well would duplicate the snapshot comparison.

        Features remain part of the authoritative clean snapshot and are
        therefore still checked when an edit session is closed.
        """
        if layer is not self._annotation_layer:
            raise RuntimeError("Dirty events can only be connected for the active Shapes annotation layer.")

        layer.events.data.connect(self._on_annotation_layer_content_changed)

    def _disconnect_annotation_dirty_events(self) -> None:
        """Disconnect events before the active annotation layer is cleared."""
        layer = self._annotation_layer
        if layer is None:
            return
        layer.events.data.disconnect(self._on_annotation_layer_content_changed)

    def _on_annotation_layer_content_changed(self, event: Event) -> None:
        """Evaluate dirty state after a completed geometry mutation.

        This callback observes only the active annotation layer's ``data``
        emitter. Pre-mutation actions are ignored; completed geometry changes
        use the exact geometry-and-features comparison against the clean layer
        snapshot. Napari updates row-aligned features before emitting the
        completed data event, so a separate features listener would repeat the
        same comparison for ordinary shape additions and removals.
        """
        if event.type != "data":
            raise ValueError(f"Unexpected Shapes annotation event type: {event.type!r}.")
        if event.action in _PRE_MUTATION_DATA_ACTIONS:
            return

        # A completed geometry edit changes only dirty-dependent state:
        # Save-button readiness and the dirty state published to the parent.
        # Evaluate layer actionability in memory, but do not call
        # _refresh_save_shapes_state(), because that broader refresh also checks
        # Reload availability in the backing store.
        readiness = self._evaluate_annotation_layer_readiness()
        self._refresh_save_and_dirty_state(layer_actionable=readiness.actionable)

    def _evaluate_annotation_layer_readiness(self) -> _AnnotationLayerReadiness:
        """Return whether the widget-owned annotation layer can be edited and saved."""
        layer = self._annotation_layer
        if layer is None:
            return _AnnotationLayerReadiness(actionable=False)

        if self._app_state.sdata is None:
            return _AnnotationLayerReadiness(
                actionable=False,
                status=build_annotation_save_unavailable_card_spec("Load a SpatialData object before saving shapes."),
            )

        if self._annotation_shapes_name is None or self._annotation_coordinate_system is None:
            return _AnnotationLayerReadiness(
                actionable=False,
                status=build_annotation_save_unavailable_card_spec(
                    "The annotation layer is missing its locked save target."
                ),
            )

        if not self._annotation_layer_binding_matches():
            return _AnnotationLayerReadiness(
                actionable=False,
                status=build_annotation_save_unavailable_card_spec(
                    "The annotation layer is no longer registered as the widget-owned primary shapes layer."
                ),
            )

        session = self._annotation_session
        if session is None:
            return _AnnotationLayerReadiness(
                actionable=False,
                status=build_annotation_save_unavailable_card_spec(
                    "The annotation layer is missing its locked save session."
                ),
            )

        if session.mode == "edit_existing":
            if session.source_geodataframe is None:
                return _AnnotationLayerReadiness(
                    actionable=False,
                    status=build_annotation_save_unavailable_card_spec(
                        "The edit session is missing its source shapes metadata."
                    ),
                )

            return _AnnotationLayerReadiness(
                actionable=True,
                status=build_annotation_existing_shapes_opened_card_spec(
                    shapes_name=session.shapes_name,
                    coordinate_system=session.coordinate_system,
                    table_linked=session.table_linked,
                ),
            )

        return _AnnotationLayerReadiness(actionable=True, status=build_annotation_layer_ready_card_spec())

    def _annotation_layer_binding_matches(self) -> bool:
        layer = self._annotation_layer
        sdata = self._app_state.sdata
        if layer is None or sdata is None:
            return False

        binding = self._app_state.viewer_adapter.layer_bindings.get_binding(layer)
        source_shapes_index_feature_name = (
            self._annotation_session.source_shapes_index_feature_name
            if self._annotation_session is not None
            else DEFAULT_SHAPES_INDEX_NAME
        )
        return (
            isinstance(binding, ShapesLayerBinding)
            and binding.element_type == "shapes"
            and binding.element_name == self._annotation_shapes_name
            and binding.coordinate_system == self._annotation_coordinate_system
            and binding.sdata_id == id(sdata)
            and binding.role == "primary"
            and binding.shapes_rendering_mode == "shapes"
            and binding.style_spec is None
            and binding.source_shapes_index_feature_name == source_shapes_index_feature_name
        )

    def _can_annotation_layer_space_pan_draw(self, layer: Shapes) -> bool:
        if layer is not self._annotation_layer:
            return False
        if not self._annotation_layer_binding_matches():
            return False

        active_layer = self._viewer.layers.selection.active
        # napari may expose the active layer through a PublicOnlyProxy in
        # plugin widgets; compare against the underlying layer when present.
        active_layer = getattr(active_layer, "__wrapped__", active_layer)
        return active_layer is layer

    def _apply_status_card_spec(self, spec: _ShapesAnnotationStatusCardSpec | None) -> None:
        if spec is None:
            self.status_label.clear()
            self.status_label.setToolTip("")
            self.status_label.setStyleSheet("")
            return

        set_status_card(
            self.status_label,
            title=spec.title,
            lines=list(spec.lines),
            kind=spec.kind,
            tooltip_message=spec.tooltip_message,
        )

    def _set_annotation_edit_warning(self, message: str) -> None:
        self._apply_status_card_spec(build_annotation_edit_warning_card_spec(message))

    def _reset_annotation_edit_warning(self) -> None:
        readiness = self._refresh_save_shapes_state()
        self._apply_status_card_spec(readiness.status)

    def _confirm_discard_annotation_layer(self, *, reason: _ShapesAnnotationDiscardReason) -> bool:
        if reason == "coordinate_system":
            message = "Changing coordinate system will discard the current unsaved shape annotations."
            discard_button_text = "Discard annotations"
        elif reason == "shapes_target":
            message = "Switching shapes target will discard the current unsaved shape annotations."
            discard_button_text = "Discard annotations"
        elif reason == "reload":
            shapes_name = self._annotation_shapes_name or "the selected Shapes element"
            message = f'Reloading "{shapes_name}" from disk will discard the current unsaved shape annotations.'
            discard_button_text = "Discard annotations and reload"
        elif reason == "remove_layer":
            shapes_name = self._annotation_shapes_name or "the selected Shapes element"
            message = f'Removing "{shapes_name}" from the viewer will discard the current unsaved shape annotations.'
            discard_button_text = "Discard annotations and remove"
        else:
            raise ValueError(f"Unknown annotation discard reason: {reason!r}.")

        dialog = QDialog(self)
        dialog.setWindowTitle("Discard Unsaved Shapes Annotations")
        dialog.setModal(True)
        dialog.setMinimumWidth(560)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        warning_card = QLabel()
        warning_card.setWordWrap(True)
        set_status_card(
            warning_card,
            title="Discard Unsaved Annotations",
            lines=[message],
            kind="warning",
        )
        layout.addWidget(warning_card)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        button_row.addStretch(1)

        discard_button = QPushButton(discard_button_text)
        cancel_button = QPushButton("Cancel")

        discard_button.setStyleSheet(WARNING_BUTTON_STYLESHEET)
        cancel_button.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)

        button_row.addWidget(discard_button)
        button_row.addWidget(cancel_button)
        layout.addLayout(button_row)

        discard_button.clicked.connect(dialog.accept)
        cancel_button.clicked.connect(dialog.reject)
        cancel_button.setDefault(True)

        return dialog.exec() == QDialog.DialogCode.Accepted

    def _remove_annotation_layer(self) -> None:
        sdata = self._app_state.sdata
        if sdata is None or self._annotation_shapes_name is None or self._annotation_coordinate_system is None:
            return
        self._app_state.viewer_adapter.remove_shapes_layer(
            sdata,
            self._annotation_shapes_name,
            self._annotation_coordinate_system,
        )

    def try_close_edit_session(self, *, reason: _ShapesAnnotationContextChangeReason) -> bool:
        """Close the current edit session when its discard is accepted.

        Parameters
        ----------
        reason
            Selection change that requires releasing the session. It chooses
            the existing coordinate-system or Shapes-target warning text.

        Returns
        -------
        bool
            ``False`` only when a dirty session exists and the user cancels.
            In that case the layer and session remain untouched. ``True``
            means there was no session, a clean session was released, or the
            user accepted discard and cleanup completed.
        """
        if reason not in ("coordinate_system", "shapes_target"):
            raise ValueError(f"Unknown annotation context-change reason: {reason!r}.")
        if self._annotation_layer is None:
            return True

        if self._annotation_layer_has_unsaved_changes():
            if not self._confirm_discard_annotation_layer(reason=reason):
                return False
            self._discard_annotation_layer()
            return True

        self._close_clean_annotation_session()
        return True

    def confirm_primary_shapes_layer_removal(self, layer: napari.layers.Layer) -> bool:
        """Return whether the Viewer may remove a primary shapes layer.

        Ask the user only when ``layer`` is the layer this widget edits and it
        has unsaved edits, and return the answer; otherwise return ``True``
        without asking.

        Unlike ``try_close_edit_session()``, this changes no state, also when
        the user accepts: the Viewer removes the layer afterwards, and
        ``_on_viewer_layer_removed()`` then ends the session. Closing the
        session here first would make that handler ignore the removal and
        leave the removed element as the target.
        """
        if layer is not self._annotation_layer or not self._annotation_layer_has_unsaved_changes():
            return True
        return self._confirm_discard_annotation_layer(reason="remove_layer")

    def _discard_annotation_layer(self) -> None:
        """Discard the active annotation session, reloading saved layers when needed."""
        sdata = self._app_state.sdata
        shapes_name = self._annotation_shapes_name
        coordinate_system = self._annotation_coordinate_system
        session = self._annotation_session
        # Discarding edit-existing removes the dirty napari layer and reloads
        # its persisted Shapes geometry. Create-new has no persisted element
        # to restore, so its temporary layer is only removed.
        reload_on_discard = session is not None and session.mode == "edit_existing"

        with self._suppress_widget_owned_layer_transition_callbacks():
            self._remove_annotation_layer()
            if reload_on_discard and sdata is not None and shapes_name is not None and coordinate_system is not None:
                try:
                    self._app_state.viewer_adapter.ensure_shapes_loaded(sdata, shapes_name, coordinate_system)
                except ValueError as error:
                    self._apply_status_card_spec(build_annotation_reload_shapes_error_card_spec(str(error)))
            self._clear_annotation_state()

    def _close_clean_annotation_session(self) -> None:
        """Release a clean annotation session without dirty discard/reload work.

        A clean ``create_new`` session still owns a temporary napari layer with
        no persisted Shapes element behind it, so closing the session removes
        that layer. For ``edit_existing``, closing clears the widget's session,
        edit guards, and layer reference, but leaves the already-persisted
        primary Shapes layer loaded in the viewer. A create-new session that
        was saved has already been changed to ``edit_existing`` and therefore
        follows that same keep-the-layer path.
        """
        session = self._annotation_session
        should_remove_layer = (
            self._annotation_layer is not None and session is not None and session.mode == "create_new"
        )

        with self._suppress_widget_owned_layer_transition_callbacks():
            if should_remove_layer:
                self._remove_annotation_layer()
            self._clear_annotation_state()

    def _annotation_layer_has_unsaved_changes(self) -> bool:
        layer = self._annotation_layer
        clean_snapshot = self._annotation_clean_snapshot
        if layer is None or clean_snapshot is None:
            return False

        try:
            current_snapshot = _capture_annotation_layer_snapshot(layer)
        except ValueError:
            return True
        return not _annotation_layer_snapshots_equal(current_snapshot, clean_snapshot)

    def _clear_annotation_state(self) -> None:
        # `_annotation_layer` is the single source of truth for dirty-event
        # ownership, so disconnect its events before clearing that reference.
        self._disconnect_annotation_dirty_events()
        self._annotation_edit_guard.disconnect()
        self._annotation_identity_feature_default_guard.disconnect()
        self._annotation_session = None
        self._annotation_layer = None
        self._annotation_clean_snapshot = None
        self._refresh_save_and_dirty_state(layer_actionable=False)
        self._set_create_name_controls_visible(
            self._annotation_context.shapes_target is not None
            and self._annotation_context.shapes_target.mode == "create_new"
        )

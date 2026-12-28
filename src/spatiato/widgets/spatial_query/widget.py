"""Context-driven Spatial Query child widget shell."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from qtpy.QtCore import QSignalBlocker, Qt
from qtpy.QtWidgets import (
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from spatiato._app_state import (
    SPATIAL_QUERY_ANNOTATION_SOURCE,
    ShapesElementReloadedEvent,
    SpatiatoAppState,
    TableBusyStateChangedEvent,
    TableReloadRequest,
    TableStateChangedEvent,
    format_table_busy_message,
    get_or_create_app_state,
)
from spatiato.core.object_classification.annotation import USER_CLASS_COLUMN
from spatiato.core.object_classification.classifier import (
    PRED_CLASS_COLUMN,
    PRED_CONFIDENCE_COLUMN,
)
from spatiato.core.persistence import TableComponentPath
from spatiato.core.spatial_query import (
    CanonicalCenterQueryResult,
    SpatialAnnotationValue,
    SpatialAnnotationValueKind,
    apply_spatial_annotation,
    get_compatible_spatial_annotation_column_names,
    prepare_spatial_annotation,
    require_compatible_spatial_annotation_column,
    summarize_spatial_annotation,
    validate_and_resolve_spatial_annotation_value_kind,
)
from spatiato.core.spatial_query.canonical_centers import (
    CANONICAL_CENTERS_PATHS,
    CanonicalCentersStatus,
    canonical_centers_status,
    is_canonical_query_labels,
)
from spatiato.core.spatialdata import (
    get_annotating_table_names,
    get_spatialdata_labels_options_for_coordinate_system_from_sdata,
    get_table_metadata,
)
from spatiato.core.validation import normalize_spatialdata_dataframe_column_name
from spatiato.widgets.annotation.models import AnnotationContext
from spatiato.widgets.common.inputs import CompactComboBox, SearchableChoiceInput
from spatiato.widgets.common.labels import create_form_label
from spatiato.widgets.common.status_card import set_status_card
from spatiato.widgets.common.stylesheets import MAIN_ACTION_BUTTON_STYLESHEET, build_input_control_stylesheet
from spatiato.widgets.common.text import format_tooltip
from spatiato.widgets.persistence.controls import TablePersistenceControls
from spatiato.widgets.spatial_query.controller import CanonicalCentersChangeResult, SpatialQueryController
from spatiato.widgets.spatial_query.status_card import (
    _SpatialQueryStatusCardSpec,
    build_spatial_annotation_failure_status_card_spec,
    build_spatial_annotation_outcome_status_card_spec,
    build_spatial_query_controller_status_card_spec,
    build_spatial_query_status_card_spec,
)
from spatiato.widgets.spatial_query.viewer_styling import (
    load_and_style_spatial_annotation_labels,
    load_and_style_unannotated_spatial_annotation_labels,
)

if TYPE_CHECKING:
    import napari
    from anndata import AnnData
    from spatialdata import SpatialData

type _TargetColumnMode = Literal["existing", "new"]
type _AnnotationAction = Literal["set", "remove"]


@dataclass(frozen=True)
class _AnnotationColumnResolution:
    """Validated destination column selection and categorical value kind.

    `error_is_next_step` tells that `error` asks for the next choice, such as
    a column name, rather than reporting a problem with the input.
    """

    mode: _TargetColumnMode | None
    column_name: str | None
    error: str | None
    value_kind: SpatialAnnotationValueKind | None = None
    error_is_next_step: bool = False

    def __post_init__(self) -> None:
        if self.mode not in (None, "existing", "new"):
            raise ValueError(f"Unsupported annotation column mode: {self.mode!r}.")
        if self.value_kind not in (None, "string", "positive_integer"):
            raise ValueError(f"Unsupported spatial annotation value kind: {self.value_kind!r}.")

        if self.error is None:
            if self.error_is_next_step:
                raise ValueError("A ready annotation column resolution cannot ask for a next step.")
            if self.mode is None or self.column_name is None or self.value_kind is None:
                raise ValueError("A ready annotation column resolution requires a mode, column name, and value kind.")
            if not self.column_name:
                raise ValueError("Annotation column name must not be empty.")
            return

        if self.error == "":
            raise ValueError("Annotation column resolution error must not be empty.")
        if self.mode is not None or self.column_name is not None or self.value_kind is not None:
            raise ValueError("An invalid annotation column resolution must contain only an error.")

    @property
    def is_ready(self) -> bool:
        return self.error is None

    @property
    def description(self) -> str | None:
        if self.mode is None or self.column_name is None:
            return None

        label = "Existing" if self.mode == "existing" else "New"
        return f'{label} column "{self.column_name}"'


@dataclass(frozen=True)
class _AnnotationMutationResolution:
    """Validated Set/Remove action and normalized annotation value.

    `error_is_next_step` tells that `error` asks for the next choice, such as
    a value, rather than reporting a problem with the input.
    """

    action: _AnnotationAction | None
    value: SpatialAnnotationValue
    error: str | None
    error_is_next_step: bool = False

    def __post_init__(self) -> None:
        if self.action not in (None, "set", "remove"):
            raise ValueError(f"Unsupported spatial annotation action: {self.action!r}.")

        if self.error is not None:
            if self.error == "":
                raise ValueError("Annotation mutation resolution error must not be empty.")
            if self.action is not None or self.value is not None:
                raise ValueError("An invalid annotation mutation resolution must contain only an error.")
            return

        if self.error_is_next_step:
            raise ValueError("A ready annotation mutation resolution cannot ask for a next step.")
        if self.action is None:
            raise ValueError("A ready annotation mutation resolution requires an action.")
        if self.action == "remove":
            if self.value is not None:
                raise ValueError("Remove annotation must not carry an annotation value.")
            return

        if isinstance(self.value, str):
            if not self.value:
                raise ValueError("String annotation value must not be empty.")
            return
        if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value <= 0:
            raise ValueError("Set annotation requires a non-empty string or positive integer value.")

    @property
    def is_ready(self) -> bool:
        return self.error is None

    @property
    def description(self) -> str | None:
        if not self.is_ready or self.action is None:
            return None
        if self.action == "remove":
            return "Action: Remove annotation. Existing matched values will be cleared."
        value = f'"{self.value}"' if isinstance(self.value, str) else str(self.value)
        return f"Action: Set annotation to {value}. Different matched values will be replaced."


@dataclass(frozen=True)
class _SpatialQueryRunIntent:
    """Immutable UI and domain inputs accepted by one Apply action."""

    sdata: SpatialData
    shapes_name: str
    coordinate_system: str
    labels_name: str
    table_name: str
    column_mode: _TargetColumnMode
    column_name: str
    annotation_action: _AnnotationAction
    annotation_value: SpatialAnnotationValue

    def __post_init__(self) -> None:
        if self.annotation_action == "remove":
            if self.column_mode != "existing" or self.annotation_value is not None:
                raise ValueError("Remove annotation requires an existing target and no annotation value.")
        elif self.annotation_action == "set":
            if self.annotation_value is None:
                raise ValueError("Set annotation requires a typed annotation value.")
        else:
            raise ValueError(f"Unsupported spatial annotation action: {self.annotation_action!r}.")


_PREFERRED_ANNOTATION_COLUMN_NAME = "spatial_annotation"
_OBJECT_CLASSIFICATION_COLUMNS = frozenset((USER_CLASS_COLUMN, PRED_CLASS_COLUMN, PRED_CONFIDENCE_COLUMN))
_INPUT_CONTROL_STYLESHEET = build_input_control_stylesheet("QComboBox, QLineEdit, QSpinBox")
_FIELD_MIN_WIDTH = 180
CANONICAL_CENTERS_SOURCE = "spatial_query_canonical_centers"


class SpatialQuery(QWidget):
    """Query a Labels element against the polygons of a saved Shapes element.

    The widget finds Labels instances whose canonical centers are contained by
    the selected Shapes geometry. It selects the relevant SpatialData, Shapes,
    Labels, table, and annotation-column inputs and orchestrates the
    center-calculation and containment-query work.

    As a child of ``AnnotationWidget``, this independently embeddable widget
    receives coordinate-system and Shapes state only through
    ``apply_annotation_context()``. Apply annotation captures one immutable
    column, action, and value intent and delegates sequential center
    calculation and containment work to its controller. The child records the
    canonical-centers and annotation table changes and applies the captured
    annotation immediately after a non-empty accepted query result.

    Canonical centers status lifecycle
    ----------------------------------
    configuration-time status
    (Labels selection change, table selection change, selected-table reload,
    or canonical centers calculated for the selected table)
        → produced by ``_check_canonical_centers_status()``
        → stored on the widget for status-card information
        → not trusted to start later work

    Run-time status
        → checked again by ``_run_spatial_query()`` for every accepted Run
        → passed directly to ``SpatialQueryController.start_spatial_query()``,
          which calculates the centers first when they are not valid

    Table reload lifecycle
    ----------------------
    pre-reload ``TableReloadRequest``
        → ``prepare_for_table_reload()`` invalidates accepted or active Run work
        → happens before in-memory table components are replaced from disk

    post-reload ``TableStateChangedEvent``
        → invalidates the Run again, as a defense
        → refreshes compatible columns and the canonical centers status
        → reapplies Existing-column or neutral New-column Labels styling
    """

    def __init__(self, napari_viewer: napari.Viewer | None = None) -> None:
        super().__init__()
        self.setObjectName("spatial_query_widget")

        self._app_state = get_or_create_app_state(napari_viewer)
        self._annotation_context = AnnotationContext(
            sdata=None,
            coordinate_system=None,
            shapes_target=None,
            has_unsaved_shapes_changes=False,
        )
        self._canonical_centers_status: CanonicalCentersStatus | None = None
        self._layer_styling_error: str | None = None
        self._active_run_intent: _SpatialQueryRunIntent | None = None
        self._status_card_spec: _SpatialQueryStatusCardSpec | None = None
        # Whether the new column name is one the widget suggested, which it may
        # replace, or one the user typed or cleared, which it keeps as a draft.
        self._new_column_name_is_suggested = True
        self._controller = SpatialQueryController(
            table_busy_marker=self._app_state,
            on_state_changed=self._on_controller_state_changed,
            on_canonical_centers_changed=self._on_canonical_centers_changed,
            on_query_ready=self._on_query_ready,
        )

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(10)

        # The Annotation parent aligns the labels of this form with its own.
        self.form_layout = QFormLayout()
        self.form_layout.setContentsMargins(0, 0, 0, 0)
        self.form_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.form_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form_layout.setHorizontalSpacing(12)
        self.form_layout.setVerticalSpacing(10)

        self.labels_input = self._create_choice_input(
            "spatial_query_labels_input",
            "Select a supported 2D labels element.",
            placeholder_text="Choose a labels element",
        )
        self.table_input = self._create_choice_input(
            "spatial_query_table_input",
            "Select a table that annotates the labels element.",
        )
        self.column_mode_combo = self._create_combo(
            "spatial_query_column_mode_combo",
            "Choose whether to annotate an existing categorical column or create a new one.",
        )
        self.column_mode_combo.addItem("Existing column", "existing")
        self.column_mode_combo.addItem("New column", "new")

        self.existing_column_input = self._create_choice_input(
            "spatial_query_existing_column_input",
            "Select an existing categorical column with string or positive-integer categories.",
            placeholder_text="Choose an existing column",
        )
        self.new_column_edit = QLineEdit()
        self.new_column_edit.setObjectName("spatial_query_new_column_edit")
        self.new_column_edit.setAccessibleName("New annotation column name")
        # The field holds a free name, which the user may change; see
        # `_refresh_columns`. The placeholder only shows once it is cleared.
        self.new_column_edit.setPlaceholderText("Enter a column name")
        self.new_column_edit.setMinimumWidth(_FIELD_MIN_WIDTH)
        self.new_column_edit.setStyleSheet(_INPUT_CONTROL_STYLESHEET)
        self.new_column_edit.setToolTip(
            format_tooltip(
                "Enter a new string-categorical annotation column. It is created only after an effective Apply."
            )
        )

        self.annotation_action_combo = self._create_combo(
            "spatial_query_annotation_action_combo",
            "Choose whether matched labeled objects receive or lose an annotation.",
        )
        self.annotation_action_combo.addItem("Set annotation", "set")
        self.annotation_action_combo.addItem("Remove annotation", "remove")

        self.annotation_value_edit = QLineEdit()
        self.annotation_value_edit.setObjectName("spatial_query_annotation_value_edit")
        self.annotation_value_edit.setAccessibleName("Annotation value")
        self.annotation_value_edit.setPlaceholderText("Enter annotation value")
        self.annotation_value_edit.setMinimumWidth(_FIELD_MIN_WIDTH)
        self.annotation_value_edit.setStyleSheet(_INPUT_CONTROL_STYLESHEET)
        self.annotation_value_edit.setToolTip(
            format_tooltip("Enter the non-empty string annotation assigned to every matched labeled object.")
        )

        self.annotation_class_spinbox = QSpinBox()
        self.annotation_class_spinbox.setObjectName("spatial_query_annotation_class_spinbox")
        self.annotation_class_spinbox.setAccessibleName("Positive integer annotation value")
        self.annotation_class_spinbox.setRange(1, 2_147_483_647)
        self.annotation_class_spinbox.setValue(1)
        self.annotation_class_spinbox.setMinimumWidth(_FIELD_MIN_WIDTH)
        self.annotation_class_spinbox.setStyleSheet(_INPUT_CONTROL_STYLESHEET)
        self.annotation_class_spinbox.setToolTip(
            format_tooltip("Choose the positive integer class assigned to every matched labeled object.")
        )

        self.annotation_value_stack = QStackedWidget()
        self.annotation_value_stack.setObjectName("spatial_query_annotation_value_stack")
        self.annotation_value_stack.addWidget(self.annotation_value_edit)
        self.annotation_value_stack.addWidget(self.annotation_class_spinbox)

        self.existing_column_label = create_form_label("Existing column")
        self.new_column_label = create_form_label("New column name")
        self.annotation_value_label = create_form_label("Annotation value")
        self.form_layout.addRow(create_form_label("Labels"), self.labels_input)
        self.form_layout.addRow(create_form_label("Table"), self.table_input)
        self.form_layout.addRow(create_form_label("Target mode"), self.column_mode_combo)
        self.form_layout.addRow(self.existing_column_label, self.existing_column_input)
        self.form_layout.addRow(self.new_column_label, self.new_column_edit)
        self.form_layout.addRow(create_form_label("Action"), self.annotation_action_combo)
        self.form_layout.addRow(self.annotation_value_label, self.annotation_value_stack)
        root_layout.addLayout(self.form_layout)

        self.status_label = QLabel()
        self.status_label.setObjectName("spatial_query_status_label")
        self.status_label.setWordWrap(True)
        root_layout.addWidget(self.status_label)

        self.run_button = QPushButton("Apply annotation")
        self.run_button.setObjectName("spatial_query_run_button")
        self.run_button.setAccessibleName("Apply annotation")
        self.run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_button.setStyleSheet(MAIN_ACTION_BUTTON_STYLESHEET)
        self.run_button.setToolTip(
            format_tooltip(
                "Find labeled objects inside the selected saved Shapes geometry and apply the configured annotation."
            )
        )

        root_layout.addWidget(self.run_button)
        self.persistence_controls = TablePersistenceControls(
            self._app_state,
            write_content_description="spatial annotations",
            reload_source="spatial_query",
            parent=self,
        )
        root_layout.addWidget(self.persistence_controls)

        self.labels_input.value_changed.connect(self._on_labels_changed)
        self.table_input.value_changed.connect(self._on_table_changed)
        self.column_mode_combo.currentIndexChanged.connect(self._on_column_mode_changed)
        self.existing_column_input.value_changed.connect(self._on_existing_column_changed)
        self.new_column_edit.textChanged.connect(self._on_new_column_changed)
        self.annotation_action_combo.currentIndexChanged.connect(self._on_annotation_action_changed)
        self.annotation_value_edit.textChanged.connect(self._on_annotation_value_changed)
        self.annotation_class_spinbox.valueChanged.connect(self._on_annotation_value_changed)
        self.run_button.clicked.connect(self._run_spatial_query)
        self._app_state.viewer_adapter.primary_labels_layers_changed.connect(self._on_primary_labels_layers_changed)
        self._app_state.table_state_changed.connect(self._on_table_state_changed)
        self._app_state.table_busy_state_changed.connect(self._on_table_busy_state_changed)
        self._app_state.shapes_element_reloaded.connect(self._on_shapes_element_reloaded)
        self.destroyed.connect(self._controller.shutdown)

        self._set_column_control_visibility()
        self._refresh_labels()
        self._refresh_tables(preferred_table=None)
        self._refresh_columns(
            preferred_mode=None,
            preferred_existing_column=None,
            preferred_new_column="",
        )
        self._bind_persistence_controls()
        self._refresh_controls_and_status()

        # A reload initiated by any widget can replace the table consumed by
        # Spatial Query. Register the child with shared app state so it can
        # invalidate accepted or active Run work before that replacement.
        self._app_state.register_table_reload_participant(self)
        app_state = self._app_state
        participant = self
        self.destroyed.connect(
            lambda *_args, app_state=app_state, participant=participant: app_state.unregister_table_reload_participant(
                participant
            )
        )

    @property
    def app_state(self) -> SpatiatoAppState:
        """Return the shared per-viewer Spatiato app state."""
        return self._app_state

    @property
    def annotation_context(self) -> AnnotationContext:
        """Return the latest parent-supplied Annotation context."""
        return self._annotation_context

    @property
    def selected_spatialdata(self) -> SpatialData | None:
        return self._annotation_context.sdata

    @property
    def selected_coordinate_system(self) -> str | None:
        return self._annotation_context.coordinate_system

    @property
    def selected_labels_name(self) -> str | None:
        return self.labels_input.value()

    @property
    def selected_table_name(self) -> str | None:
        return self.table_input.value()

    @property
    def selected_column_mode(self) -> _TargetColumnMode | None:
        value = self.column_mode_combo.currentData()
        return cast(_TargetColumnMode, value) if value in ("existing", "new") else None

    @property
    def selected_column_name(self) -> str | None:
        resolution = self._resolve_annotation_column()
        return resolution.column_name if resolution.is_ready else None

    @property
    def selected_annotation_action(self) -> _AnnotationAction | None:
        value = self.annotation_action_combo.currentData()
        return cast(_AnnotationAction, value) if value in ("set", "remove") else None

    @property
    def selected_annotation_value(self) -> SpatialAnnotationValue:
        column_resolution = self._resolve_annotation_column()
        mutation_resolution = self._resolve_annotation_mutation(column_resolution)
        return mutation_resolution.value if mutation_resolution.is_ready else None

    @property
    def centers_status(self) -> CanonicalCentersStatus | None:
        """Return the canonical centers status checked for the current labels/table selection."""
        return self._canonical_centers_status

    def apply_annotation_context(self, context: AnnotationContext) -> None:
        """Adopt parent context, refreshing selectors only when their dependencies change.

        SpatialData identity and coordinate-system changes clear the labels
        selection and its complete dependent state. Shapes-target and
        dirty-state changes affect Run readiness only and therefore reuse the
        current selections and canonical centers status.
        """
        if not isinstance(context, AnnotationContext):
            raise TypeError("Spatial Query requires an AnnotationContext.")

        previous_context = self._annotation_context
        context_changed = (
            context.sdata is not previous_context.sdata
            or context.coordinate_system != previous_context.coordinate_system
            or context.shapes_target != previous_context.shapes_target
            or context.has_unsaved_shapes_changes != previous_context.has_unsaved_shapes_changes
        )
        selection_dependencies_changed = (
            context.sdata is not previous_context.sdata
            or context.coordinate_system != previous_context.coordinate_system
        )
        if context_changed:
            self._invalidate_run()
        self._annotation_context = context

        if selection_dependencies_changed:
            # Labels choices belong to one SpatialData and coordinate system.
            # Rebuild them and clear every dependent table/column selection
            # instead of carrying those choices into another display context.
            self._refresh_labels()
            self._clear_labels_selection_and_dependents()
            self._refresh_controls_and_status()
            return

        # Changes to the selected Shapes target or its dirty state may enable
        # or disable Run, but they do not affect the selected Labels, table, or
        # canonical centers status. Refresh only the controls and status to
        # avoid checking the centers again, which reads the whole matrix.
        self._refresh_controls_and_status()

    def _create_combo(self, object_name: str, tooltip: str) -> CompactComboBox:
        combo = CompactComboBox()
        combo.setObjectName(object_name)
        combo.setAccessibleName(object_name.replace("spatial_query_", "").replace("_", " "))
        combo.setMinimumWidth(_FIELD_MIN_WIDTH)
        combo.setStyleSheet(_INPUT_CONTROL_STYLESHEET)
        combo.setToolTip(format_tooltip(tooltip))
        return combo

    def _create_choice_input(
        self,
        object_name: str,
        description: str,
        *,
        placeholder_text: str = "",
    ) -> SearchableChoiceInput:
        choice_input = SearchableChoiceInput(placeholder_text=placeholder_text, description=description)
        choice_input.setObjectName(object_name)
        choice_input.setAccessibleName(object_name.replace("spatial_query_", "").replace("_", " "))
        choice_input.setMinimumWidth(_FIELD_MIN_WIDTH)
        return choice_input

    def _refresh_labels(self) -> None:
        options = []
        sdata = self.selected_spatialdata
        coordinate_system = self.selected_coordinate_system
        if sdata is not None and coordinate_system is not None:
            candidates = get_spatialdata_labels_options_for_coordinate_system_from_sdata(
                sdata=sdata,
                coordinate_system=coordinate_system,
            )
            for option in candidates:
                # Expose only 2-D integer labels: the query compares the
                # centers' y and x with 2-D shapes.
                if is_canonical_query_labels(sdata, option.labels_name):
                    options.append(option)

        self.labels_input.set_choices([option.labels_name for option in options], value=None)
        self.labels_input.setEnabled(bool(options))

    def _clear_labels_selection_and_dependents(self) -> None:
        """Clear labels-owned UI state without checking or changing the canonical centers."""
        self.labels_input.set_value(None)
        self._refresh_tables(preferred_table=None)
        self._refresh_columns(
            preferred_mode=None,
            preferred_existing_column=None,
            preferred_new_column="",
        )
        self._canonical_centers_status = None
        self._layer_styling_error = None
        self._bind_persistence_controls()

    def _on_primary_labels_layers_changed(self) -> None:
        """Clear the selection when its corresponding primary layer disappears."""
        sdata = self.selected_spatialdata
        coordinate_system = self.selected_coordinate_system
        labels_name = self.selected_labels_name
        if sdata is None or coordinate_system is None or labels_name is None:
            return

        loaded_layer = self._app_state.viewer_adapter.get_loaded_primary_labels_layer(
            sdata,
            labels_name,
            coordinate_system,
        )
        if loaded_layer is not None:
            return

        self._invalidate_run()
        self._clear_labels_selection_and_dependents()
        self._refresh_controls_and_status()

    def _on_table_state_changed(self, value: object) -> None:
        """Adopt restored table components after one successful shared reload."""
        if not isinstance(value, TableStateChangedEvent):
            return
        # Ordinary change events recorded by `_on_canonical_centers_changed()`
        # and `_on_query_ready()` need no adoption here. Only a successful
        # `change_kind="reloaded"` event reaches the post-reload adoption
        # logic below.
        if value.change_kind != "reloaded":
            return
        if value.sdata is not self.selected_spatialdata or value.table_name != self.selected_table_name:
            return

        # `prepare_for_table_reload()` already invalidated the Run before the
        # reload. Invalidating it again here does not rely on that hook: a
        # late result from the old table is discarded either way.
        self._invalidate_run()
        previous_mode = self.selected_column_mode
        previous_existing_column = self._selected_existing_column_name()
        previous_new_column = self.new_column_edit.text()
        self._refresh_columns(
            preferred_mode=previous_mode,
            preferred_existing_column=previous_existing_column,
            preferred_new_column=previous_new_column,
        )
        self._check_canonical_centers_status()
        self._layer_styling_error = None
        self._apply_explicit_labels_styling()
        self._refresh_controls_and_status()

    def _on_shapes_element_reloaded(self, value: object) -> None:
        """Reject work that captured geometry replaced by an exact Shapes reload."""
        if not isinstance(value, ShapesElementReloadedEvent):
            return
        intent = self._active_run_intent
        if intent is None:
            return
        if (
            value.sdata is not intent.sdata
            or value.shapes_name != intent.shapes_name
            or value.coordinate_system != intent.coordinate_system
        ):
            return

        self._invalidate_run()
        self._refresh_controls_and_status()

    def prepare_for_table_reload(self, request: TableReloadRequest) -> None:
        """Invalidate Spatial Query work before its selected table is reloaded.

        While a Run's centers job writes the table, the controller keeps the
        table busy, so no reload gets here. The query only computes in a
        worker; its annotation is written to the table on the main thread. So
        a reload does not wait for the query: it invalidates the Run here
        instead. The Run's result, computed from the table being replaced, is
        discarded and never written to the table.

        This is a defense, see `TableReloadParticipant`: the widget also
        invalidates the Run when it receives the `reloaded` event.
        """
        if request.sdata is not self.selected_spatialdata or request.table_name != self.selected_table_name:
            return
        self._invalidate_run()

    def _bind_persistence_controls(self) -> None:
        """Bind shared persistence controls to the exact Labels/table selection."""
        self.persistence_controls.bind(
            self.selected_spatialdata,
            self.selected_table_name,
            self.selected_labels_name,
        )

    def _refresh_tables(self, preferred_table: str | None) -> None:
        table_names: list[str] = []
        sdata = self.selected_spatialdata
        labels_name = self.selected_labels_name
        if sdata is not None and labels_name is not None:
            table_names = get_annotating_table_names(sdata, labels_name)

        # Take the preferred table when it is there, else the first.
        next_table = None
        if preferred_table in table_names:
            next_table = preferred_table
        elif table_names:
            next_table = table_names[0]
        self.table_input.set_choices(table_names, value=next_table)
        self.table_input.setEnabled(bool(table_names))
        # The empty field says why it is empty.
        if labels_name is None:
            self.table_input.setPlaceholderText("Choose labels first")
        else:
            self.table_input.setPlaceholderText("No table annotates these labels")

    def _refresh_columns(
        self,
        *,
        preferred_mode: _TargetColumnMode | None,
        preferred_existing_column: str | None,
        preferred_new_column: str,
    ) -> None:
        sdata = self.selected_spatialdata
        table_name = self.selected_table_name
        column_names = (
            []
            if sdata is None or table_name is None
            else get_compatible_spatial_annotation_column_names(sdata, table_name)
        )

        preferred_conventional_column = (
            _PREFERRED_ANNOTATION_COLUMN_NAME if _PREFERRED_ANNOTATION_COLUMN_NAME in column_names else None
        )
        if preferred_mode == "existing" and preferred_existing_column in column_names:
            next_mode: _TargetColumnMode = "existing"
            next_existing_column = preferred_existing_column
        elif preferred_mode != "new" and preferred_conventional_column is not None:
            next_mode = "existing"
            next_existing_column = preferred_conventional_column
        else:
            next_mode = "new"
            next_existing_column = None

        # A draft the user typed is kept when the caller keeps it; otherwise the
        # field holds the first free name, which follows the table.
        if self._new_column_name_is_suggested or not preferred_new_column:
            self._new_column_name_is_suggested = True
            new_column = _free_annotation_column_name(
                None if sdata is None or table_name is None else sdata.tables[table_name]
            )
        else:
            new_column = preferred_new_column

        with QSignalBlocker(self.column_mode_combo):
            self.column_mode_combo.setCurrentIndex(self.column_mode_combo.findData(next_mode))
        self.existing_column_input.set_choices(column_names, value=next_existing_column)
        with QSignalBlocker(self.new_column_edit):
            self.new_column_edit.setText(new_column)

        self.column_mode_combo.setEnabled(table_name is not None)
        self.existing_column_input.setEnabled(bool(column_names))
        self.new_column_edit.setEnabled(table_name is not None)
        self._set_column_control_visibility()
        self._reset_annotation_input_for_target()

    def _on_table_busy_state_changed(self, value: object) -> None:
        """Disable or enable Run while a job writes the selected table."""
        if not isinstance(value, TableBusyStateChangedEvent):
            return
        if value.sdata is not self.selected_spatialdata or value.table_name != self.selected_table_name:
            return
        if not value.is_busy:
            # The job that wrote the table may have changed its canonical centers.
            self._check_canonical_centers_status()
        self._refresh_controls_and_status()

    def _check_canonical_centers_status(self) -> None:
        """Check the selected table's canonical centers, for the status card; this reads the whole matrix."""
        self._canonical_centers_status = None
        sdata = self.selected_spatialdata
        labels_name = self.selected_labels_name
        table_name = self.selected_table_name
        if sdata is None or labels_name is None or table_name is None:
            return
        self._canonical_centers_status = canonical_centers_status(sdata, table_name=table_name)

    def _on_labels_changed(self, labels_name: str) -> None:
        del labels_name
        self._invalidate_run()
        previous_table = self.selected_table_name
        previous_mode = self.selected_column_mode
        previous_existing_column = self._selected_existing_column_name()
        previous_new_column = self.new_column_edit.text()
        self._layer_styling_error = None
        self._refresh_tables(previous_table)
        same_table_context = previous_table is not None and self.selected_table_name == previous_table
        # A New-column draft belongs to its table. Preserve it only when the
        # refreshed labels selection still resolves to that exact table.
        self._refresh_columns(
            preferred_mode=previous_mode if same_table_context else None,
            preferred_existing_column=previous_existing_column if same_table_context else None,
            preferred_new_column=previous_new_column if same_table_context else "",
        )
        self._bind_persistence_controls()
        self._check_canonical_centers_status()
        self._apply_explicit_labels_styling()
        self._refresh_controls_and_status()

    def _on_table_changed(self, table_name: str) -> None:
        del table_name
        self._invalidate_run()
        self._layer_styling_error = None
        self._refresh_columns(
            preferred_mode=None,
            preferred_existing_column=None,
            preferred_new_column="",
        )
        self._bind_persistence_controls()
        self._check_canonical_centers_status()
        # This callback represents an explicit user table choice. Programmatic
        # table refreshes set the input from code, which emits nothing, and
        # therefore do not reclaim the shared primary layer's presentation.
        self._apply_explicit_labels_styling()
        self._refresh_controls_and_status()

    def _on_column_mode_changed(self, index: int) -> None:
        del index
        self._invalidate_run()
        self._layer_styling_error = None
        self._set_column_control_visibility()
        if self.selected_column_mode == "new":
            self.existing_column_input.set_value(None)
        self._reset_annotation_input_for_target()
        self._apply_explicit_labels_styling()
        self._refresh_controls_and_status()

    def _on_existing_column_changed(self, column_name: str) -> None:
        del column_name
        self._invalidate_run()
        self._layer_styling_error = None
        self._reset_annotation_input_for_target()
        self._apply_explicit_labels_styling()
        self._refresh_controls_and_status()

    def _on_new_column_changed(self, text: str) -> None:
        del text
        # The widget sets the name with the signal blocked, so this is the user's name.
        self._new_column_name_is_suggested = False
        self._invalidate_run()
        self._refresh_controls_and_status()

    def _on_annotation_action_changed(self, index: int) -> None:
        """Update the UI after switching between Set and Remove annotation."""
        del index
        self._invalidate_run()
        self._sync_annotation_input_controls(self._resolve_annotation_column())
        self._refresh_controls_and_status()

    def _on_annotation_value_changed(self, value: object) -> None:
        del value
        self._invalidate_run()
        self._refresh_controls_and_status()

    def _run_spatial_query(self) -> None:
        """Start Spatial Query from the current UI selections.

        Validate the current UI selections
            ↓
        check the canonical centers status again
            ↓
        capture the accepted selections in a frozen Run-intent record
            ↓
        ask the controller to start the query
        """
        # One centers job at a time: a detached one still writing blocks a new Run.
        if self._controller.is_running or self._controller.has_job_in_flight:
            return

        self._status_card_spec = None
        sdata = self.selected_spatialdata
        shapes_name = self._annotation_context.saved_shapes_name
        coordinate_system = self.selected_coordinate_system
        labels_name = self.selected_labels_name
        table_name = self.selected_table_name
        column_resolution = self._resolve_annotation_column()
        mutation_resolution = self._resolve_annotation_mutation(column_resolution)
        if (
            sdata is None
            or shapes_name is None
            or coordinate_system is None
            or labels_name is None
            or table_name is None
            or self._annotation_context.has_unsaved_shapes_changes
            or not column_resolution.is_ready
            or column_resolution.mode is None
            or column_resolution.column_name is None
            or not mutation_resolution.is_ready
            or mutation_resolution.action is None
        ):
            self._refresh_controls_and_status()
            return

        # The canonical centers may have changed since the configuration status
        # was checked. Do not start work from that displayed status; check it
        # again for this Run.
        centers_status = canonical_centers_status(sdata, table_name=table_name)
        self._canonical_centers_status = centers_status
        self._active_run_intent = _SpatialQueryRunIntent(
            sdata=sdata,
            shapes_name=shapes_name,
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            table_name=table_name,
            column_mode=column_resolution.mode,
            column_name=column_resolution.column_name,
            annotation_action=mutation_resolution.action,
            annotation_value=mutation_resolution.value,
        )
        self._status_card_spec = build_spatial_query_controller_status_card_spec(
            message="Starting annotation.",
            kind="info",
            is_running=True,
        )
        operation_accepted = self._controller.start_spatial_query(
            sdata,
            centers_status,
            labels_name=labels_name,
            shapes_name=shapes_name,
            coordinate_system=coordinate_system,
            # Returned with a centers change, to record it as persisted.
            dirty_snapshot=self._app_state.snapshot_table_dirty_state(sdata, table_name),
        )
        if operation_accepted:
            return

        self._active_run_intent = None
        self._status_card_spec = None
        self._refresh_controls_and_status()

    def _on_canonical_centers_changed(self, result: CanonicalCentersChangeResult) -> None:
        """Record canonical centers that harpy calculated, also for a detached job.

        Recorded while the job's SpatialData is still selected, as Feature
        Extraction does.
        """
        sdata = self.selected_spatialdata
        if result.sdata is not sdata:
            return

        event = TableStateChangedEvent(
            sdata=sdata,
            table_name=result.table_name,
            paths=CANONICAL_CENTERS_PATHS,
            regions=result.regions,
            change_kind=result.change_kind,
            source=CANONICAL_CENTERS_SOURCE,
        )
        if sdata.is_backed():
            # harpy has already written the centers to the store, so memory and
            # store agree. Record the change as persisted: this marks nothing
            # dirty. With the launch snapshot, it also clears a canonical path
            # that was dirty at launch and has not changed since. That is rare:
            # for example, centers recorded as unsaved before the SpatialData
            # was written to a store.
            self._app_state.record_persisted_table_change(event, result.dirty_snapshot)
        else:
            # Without a store, the centers exist only in memory. Record the
            # change as an unsaved mutation: this marks its paths dirty.
            self._app_state.record_table_mutation(event)

        if result.table_name == self.selected_table_name:
            self._check_canonical_centers_status()

    def _on_query_ready(self, result: CanonicalCenterQueryResult) -> None:
        """Apply the captured annotation intent to one accepted query result."""
        intent = self._active_run_intent
        if intent is None or not self._run_intent_matches_current_selection(intent):
            self._invalidate_run()
            return

        try:
            preparation = prepare_spatial_annotation(
                intent.sdata,
                query_result=result,
                column_name=intent.column_name,
                column_mode=intent.column_mode,
            )
            summary = summarize_spatial_annotation(
                preparation,
                intent.annotation_value,
            )
            apply_result = apply_spatial_annotation(
                intent.sdata,
                preparation,
                summary,
            )
            if apply_result.annotation_changed != (summary.changed_count > 0):
                raise RuntimeError("Spatial annotation Apply returned an inconsistent mutation result.")
        except Exception as error:  # noqa: BLE001 - Qt callback boundary must report domain failures.
            message = str(error).strip() or f"{type(error).__name__} while applying the annotation."
            self._status_card_spec = build_spatial_annotation_failure_status_card_spec(message)
            self._refresh_controls_and_status()
            return

        if not apply_result.annotation_changed:
            self._status_card_spec = build_spatial_annotation_outcome_status_card_spec(summary)
            self._refresh_controls_and_status()
            return

        changed_paths = {TableComponentPath("obs", (intent.column_name,))}
        if apply_result.palette_changed:
            changed_paths.add(TableComponentPath("uns", (f"{intent.column_name}_colors",)))
        self._app_state.record_table_mutation(
            TableStateChangedEvent(
                sdata=intent.sdata,
                table_name=intent.table_name,
                paths=frozenset(changed_paths),
                regions=(intent.labels_name,),
                change_kind="created" if intent.column_mode == "new" else "updated",
                source=SPATIAL_QUERY_ANNOTATION_SOURCE,
            )
        )

        if intent.column_mode == "new":
            # Promote the newly created column only after its atomic table
            # mutation and shared table event have both been accepted. The
            # refresh blocks child signals, so it cannot launch or invalidate
            # an operation while the query worker is finishing.
            self._refresh_columns(
                preferred_mode="existing",
                preferred_existing_column=intent.column_name,
                preferred_new_column="",
            )

        self._layer_styling_error = None
        self._apply_existing_column_styling()
        self._status_card_spec = build_spatial_annotation_outcome_status_card_spec(
            summary,
            layer_styling_error=self._layer_styling_error,
        )
        self._refresh_controls_and_status()

    def _run_intent_matches_current_selection(self, intent: _SpatialQueryRunIntent) -> bool:
        column_resolution = self._resolve_annotation_column()
        mutation_resolution = self._resolve_annotation_mutation(column_resolution)
        return (
            self.selected_spatialdata is intent.sdata
            and self.selected_coordinate_system == intent.coordinate_system
            and self._annotation_context.saved_shapes_name == intent.shapes_name
            and not self._annotation_context.has_unsaved_shapes_changes
            and self.selected_labels_name == intent.labels_name
            and self.selected_table_name == intent.table_name
            and column_resolution.mode == intent.column_mode
            and column_resolution.column_name == intent.column_name
            and column_resolution.is_ready
            and mutation_resolution.action == intent.annotation_action
            and mutation_resolution.value == intent.annotation_value
            and mutation_resolution.is_ready
        )

    def _invalidate_run(self) -> None:
        """Invalidate the accepted Run and return to configuration status.

        This deliberately hides the cancelled Run's execution outcome: the
        status card should describe the newly selected inputs instead. Active
        cancellation refreshes the widget through the controller callback.
        When no controller operation is active, the caller must refresh the
        controls and status after applying its configuration change.
        """
        self._active_run_intent = None
        self._status_card_spec = None
        self._controller.cancel_active_operation()

    def _on_controller_state_changed(self) -> None:
        status_spec = self._status_card_spec
        if status_spec is None:
            if self._controller.is_running:
                raise RuntimeError("A running Spatial Query operation must expose execution status.")
        elif status_spec.source == "controller":
            # The controller emits state changes while the worker is active and
            # again after `finished` clears it. Rebuild its card so Running
            # becomes Complete or Failed. An annotation-outcome card skips this
            # branch because `finished` must not overwrite the final Apply result.
            self._status_card_spec = build_spatial_query_controller_status_card_spec(
                message=self._controller.status_message,
                kind=self._controller.status_kind,
                is_running=self._controller.is_running,
            )
        if not self._controller.is_running:
            self._active_run_intent = None
        self._refresh_controls_and_status()

    def _apply_explicit_labels_styling(self) -> None:
        if self.selected_column_mode == "existing" and self._selected_existing_column_name() is not None:
            self._apply_existing_column_styling()
            return

        sdata = self.selected_spatialdata
        coordinate_system = self.selected_coordinate_system
        labels_name = self.selected_labels_name
        if sdata is None or coordinate_system is None or labels_name is None:
            return
        try:
            load_and_style_unannotated_spatial_annotation_labels(
                self._app_state.viewer_adapter,
                sdata=sdata,
                coordinate_system=coordinate_system,
                labels_name=labels_name,
            )
        except (KeyError, TypeError, ValueError) as error:
            self._layer_styling_error = str(error)

    def _apply_existing_column_styling(self) -> None:
        sdata = self.selected_spatialdata
        coordinate_system = self.selected_coordinate_system
        labels_name = self.selected_labels_name
        table_name = self.selected_table_name
        column_name = self._selected_existing_column_name()
        if (
            sdata is None
            or coordinate_system is None
            or labels_name is None
            or table_name is None
            or column_name is None
        ):
            return
        try:
            load_and_style_spatial_annotation_labels(
                self._app_state.viewer_adapter,
                sdata=sdata,
                coordinate_system=coordinate_system,
                labels_name=labels_name,
                table_name=table_name,
                column_name=column_name,
            )
        except (KeyError, TypeError, ValueError) as error:
            self._layer_styling_error = str(error)

    def _resolve_annotation_column(self) -> _AnnotationColumnResolution:
        """Resolve the selected Existing or New annotation column.

        For New mode with an empty draft:

        ```text
        empty draft
            ↓
        preferred "spatial_annotation" column exists?
            ├── no
            │      → request a New-column name
            │
            └── yes
                   ↓
               compatible?
                   ├── yes
                   │      → request a New-column name because the user
                   │        explicitly chose New mode
                   │
                   └── no
                          → explain why the conventional column was excluded
                          → request another Existing column or a different
                            New-column name
        ```

        Placeholder text is visual guidance only and never becomes a column
        name.
        """
        mode = self.selected_column_mode
        sdata = self.selected_spatialdata
        table_name = self.selected_table_name
        if table_name is None or sdata is None:
            return _AnnotationColumnResolution(
                mode=None,
                column_name=None,
                error="Choose a linked table before configuring the annotation target.",
                error_is_next_step=True,
            )
        if mode == "existing":
            column_name = self._selected_existing_column_name()
            if column_name is None:
                return _AnnotationColumnResolution(
                    mode=None,
                    column_name=None,
                    error="Choose a compatible existing categorical column.",
                    error_is_next_step=True,
                )
            try:
                table = sdata.tables[table_name]
                if column_name not in table.obs.columns:
                    raise ValueError(f"Existing annotation column `{column_name}` is not present.")
                value_kind = validate_and_resolve_spatial_annotation_value_kind(
                    table.obs[column_name],
                    column_name=column_name,
                )
            except (KeyError, TypeError, ValueError) as error:
                return _AnnotationColumnResolution(
                    mode=None,
                    column_name=None,
                    error=str(error),
                )
            return _AnnotationColumnResolution(
                mode=mode,
                column_name=column_name,
                error=None,
                value_kind=value_kind,
            )
        if mode != "new":
            return _AnnotationColumnResolution(
                mode=None,
                column_name=None,
                error="Choose Existing column or New column.",
                error_is_next_step=True,
            )

        table = sdata.tables[table_name]
        new_column_draft = self.new_column_edit.text()
        if not new_column_draft.strip():
            # The user cleared the suggested name. Still explain when the
            # conventional column exists but was excluded as incompatible.
            if _PREFERRED_ANNOTATION_COLUMN_NAME in table.obs.columns:
                try:
                    require_compatible_spatial_annotation_column(
                        table,
                        _PREFERRED_ANNOTATION_COLUMN_NAME,
                    )
                except ValueError:
                    return _AnnotationColumnResolution(
                        mode=None,
                        column_name=None,
                        error=(
                            f'Existing annotation column "{_PREFERRED_ANNOTATION_COLUMN_NAME}" cannot be used because '
                            "an annotation column must be categorical, with only strings or positive integers. "
                            "Choose another compatible Existing column or enter a different New-column name."
                        ),
                    )
            return _AnnotationColumnResolution(
                mode=None,
                column_name=None,
                error="Enter a new annotation column name.",
                error_is_next_step=True,
            )

        try:
            column_name = normalize_spatialdata_dataframe_column_name(
                new_column_draft,
                "Annotation column name",
            )
        except ValueError as error:
            return _AnnotationColumnResolution(
                mode=None,
                column_name=None,
                error=str(error),
            )

        table_metadata = get_table_metadata(sdata, table_name)
        if column_name in (table_metadata.region_key, table_metadata.instance_key):
            return _AnnotationColumnResolution(
                mode=None,
                column_name=None,
                error=f'Annotation column "{column_name}" cannot be a table linkage column.',
            )
        if column_name in _OBJECT_CLASSIFICATION_COLUMNS:
            return _AnnotationColumnResolution(
                mode=None,
                column_name=None,
                error=(
                    f'New annotation column "{column_name}" is reserved for Object Classification. '
                    "Enter a different New-column name."
                ),
            )
        if column_name in table.obs.columns:
            try:
                require_compatible_spatial_annotation_column(table, column_name)
            except ValueError:
                return _AnnotationColumnResolution(
                    mode=None,
                    column_name=None,
                    error=(
                        f'Annotation column "{column_name}" already exists but cannot be used because an annotation '
                        "column must be categorical, with only strings or positive integers. Choose another "
                        "compatible Existing column or enter a different New-column name."
                    ),
                )
            return _AnnotationColumnResolution(
                mode=None,
                column_name=None,
                error=f'New annotation column "{column_name}" already exists.',
            )
        return _AnnotationColumnResolution(
            mode=mode,
            column_name=column_name,
            error=None,
            value_kind="string",
        )

    def _resolve_annotation_mutation(
        self,
        column_resolution: _AnnotationColumnResolution,
    ) -> _AnnotationMutationResolution:
        if not column_resolution.is_ready:
            return _AnnotationMutationResolution(
                action=None,
                value=None,
                error="Choose a valid annotation column before configuring its value.",
                error_is_next_step=True,
            )

        action = self.selected_annotation_action
        if action == "remove":
            if column_resolution.mode != "existing":
                return _AnnotationMutationResolution(
                    action=None,
                    value=None,
                    error="Remove annotation is available only for an existing column.",
                )
            return _AnnotationMutationResolution(action="remove", value=None, error=None)
        if action != "set":
            return _AnnotationMutationResolution(
                action=None,
                value=None,
                error="Choose Set annotation or Remove annotation.",
                error_is_next_step=True,
            )

        if column_resolution.value_kind == "string":
            value = self.annotation_value_edit.text().strip()
            if not value:
                return _AnnotationMutationResolution(
                    action=None,
                    value=None,
                    error="Enter a non-empty annotation value.",
                    error_is_next_step=True,
                )
            return _AnnotationMutationResolution(action="set", value=value, error=None)
        if column_resolution.value_kind == "positive_integer":
            return _AnnotationMutationResolution(
                action="set",
                value=int(self.annotation_class_spinbox.value()),
                error=None,
            )
        raise ValueError(f"Unsupported spatial annotation value kind: {column_resolution.value_kind!r}.")

    def _reset_annotation_input_for_target(self) -> None:
        """Reset action/value drafts after the selected annotation column changes."""
        with QSignalBlocker(self.annotation_action_combo):
            set_index = self.annotation_action_combo.findData("set")
            if set_index >= 0:
                self.annotation_action_combo.setCurrentIndex(set_index)
        with QSignalBlocker(self.annotation_value_edit):
            self.annotation_value_edit.clear()
        with QSignalBlocker(self.annotation_class_spinbox):
            self.annotation_class_spinbox.setValue(1)
        self._sync_annotation_input_controls(self._resolve_annotation_column())

    def _sync_annotation_input_controls(
        self,
        column_resolution: _AnnotationColumnResolution,
    ) -> None:
        """Show only actions and the value editor supported by the current column."""
        remove_index = self.annotation_action_combo.findData("remove")
        with QSignalBlocker(self.annotation_action_combo):
            if column_resolution.mode == "existing" and remove_index < 0:
                self.annotation_action_combo.addItem("Remove annotation", "remove")
            elif column_resolution.mode != "existing" and remove_index >= 0:
                self.annotation_action_combo.removeItem(remove_index)
            if self.annotation_action_combo.currentIndex() < 0 and self.annotation_action_combo.count():
                self.annotation_action_combo.setCurrentIndex(0)

        column_ready = column_resolution.is_ready
        self.annotation_action_combo.setEnabled(column_ready)
        if column_resolution.value_kind == "positive_integer":
            self.annotation_value_stack.setCurrentWidget(self.annotation_class_spinbox)
        else:
            self.annotation_value_stack.setCurrentWidget(self.annotation_value_edit)

        show_value = column_ready and self.selected_annotation_action == "set"
        self.annotation_value_label.setVisible(show_value)
        self.annotation_value_stack.setVisible(show_value)
        self.annotation_value_stack.setEnabled(show_value)

    def _refresh_controls_and_status(self) -> None:
        """Refresh Run readiness and status without checking the canonical centers again."""
        if (
            self.selected_labels_name is not None
            and self.selected_table_name is not None
            and self._canonical_centers_status is None
        ):
            raise RuntimeError("The complete Spatial Query selection has no canonical centers status.")

        column_resolution = self._resolve_annotation_column()
        self._sync_annotation_input_controls(column_resolution)
        mutation_resolution = self._resolve_annotation_mutation(column_resolution)
        # A detached centers job still writing blocks a new Run, without a Run
        # the widget is attached to: the status says why.
        waiting_for_centers_job = self._controller.has_job_in_flight and not self._controller.is_running
        # Another job, for example Feature Extraction, writes the selected
        # table: a Run waits for it (`table_busy_state_changed` refreshes this).
        table_name = self.selected_table_name
        busy_reasons = self._app_state.table_busy_reasons(self.selected_spatialdata, table_name)
        table_busy_message = (
            format_table_busy_message(table_name, busy_reasons) if busy_reasons and table_name is not None else None
        )
        self.run_button.setEnabled(
            self._canonical_centers_status is not None
            and self._annotation_context.saved_shapes_name is not None
            and not self._annotation_context.has_unsaved_shapes_changes
            and column_resolution.is_ready
            and mutation_resolution.is_ready
            and not self._controller.is_running
            and not self._controller.has_job_in_flight
            and table_busy_message is None
        )

        status_spec = self._status_card_spec
        if status_spec is None:
            status_spec = build_spatial_query_status_card_spec(
                has_spatialdata=self.selected_spatialdata is not None,
                coordinate_system=self.selected_coordinate_system,
                saved_shapes_name=self._annotation_context.saved_shapes_name,
                has_unsaved_shapes_changes=self._annotation_context.has_unsaved_shapes_changes,
                labels_name=self.selected_labels_name,
                table_name=self.selected_table_name,
                centers_status=self._canonical_centers_status,
                annotation_column_error=column_resolution.error,
                annotation_column_error_is_next_step=column_resolution.error_is_next_step,
                annotation_column_description=column_resolution.description,
                annotation_mutation_error=mutation_resolution.error if column_resolution.is_ready else None,
                annotation_mutation_error_is_next_step=mutation_resolution.error_is_next_step,
                annotation_mutation_description=mutation_resolution.description,
                layer_styling_error=self._layer_styling_error,
                waiting_for_centers_job=waiting_for_centers_job,
                table_busy_message=table_busy_message,
            )
        self._apply_status_card_spec(self.status_label, status_spec)

    def _set_column_control_visibility(self) -> None:
        existing = self.selected_column_mode == "existing"
        self.existing_column_label.setVisible(existing)
        self.existing_column_input.setVisible(existing)
        self.new_column_label.setVisible(not existing)
        self.new_column_edit.setVisible(not existing)

    def _selected_existing_column_name(self) -> str | None:
        return self.existing_column_input.value()

    @staticmethod
    def _apply_status_card_spec(label: QLabel, spec: _SpatialQueryStatusCardSpec) -> None:
        set_status_card(
            label,
            title=spec.title,
            lines=list(spec.lines),
            kind=spec.kind,
            tooltip_message=spec.tooltip_message,
        )


def _free_annotation_column_name(table: AnnData | None) -> str:
    """Return the conventional annotation column name, or else with the first number suffix that `table` lacks.

    Without a table, the conventional name itself.
    """
    column_name = _PREFERRED_ANNOTATION_COLUMN_NAME
    if table is None:
        return column_name

    suffix = 1
    while column_name in table.obs.columns:
        column_name = f"{_PREFERRED_ANNOTATION_COLUMN_NAME}_{suffix}"
        suffix += 1
    return column_name

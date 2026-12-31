from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from qtpy.QtCore import Qt
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from spatiato._app_state import (
    OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
    SPATIAL_QUERY_ANNOTATION_SOURCE,
    CoordinateSystemChangedEvent,
    SpatiatoAppState,
    TableReloadRequest,
    TableStateChangedEvent,
    get_or_create_app_state,
)
from spatiato.core.class_palette import resolve_table_categorical_palette
from spatiato.core.feature_matrix_metadata import (
    FeatureMatrixMetadataState,
    inspect_feature_matrix_metadata,
    register_feature_matrix_metadata,
)
from spatiato.core.object_classification.annotation import (
    AddClass,
    AnnotationStateChange,
    ClassEdit,
    RemoveClass,
    RenameClass,
    count_annotation_classes,
    count_predicted_classes,
    create_annotation_column,
    edit_annotation_classes,
    get_annotation_column_names,
    get_number_class_column_names,
)
from spatiato.core.object_classification.classifier import (
    validate_classification_columns,
    validate_own_prediction_columns,
)
from spatiato.core.object_classification.classifier_export import DEFAULT_CLASSIFIER_EXPORT_SUFFIX
from spatiato.core.object_classification.columns import prediction_column, prediction_confidence_column
from spatiato.core.persistence import TableComponentPath
from spatiato.core.spatialdata import (
    SpatialDataLabelsOption,
    SpatialDataTableMetadata,
    get_annotating_table_names,
    get_coordinate_system_names_from_sdata,
    get_spatialdata_labels_options_for_coordinate_system_from_sdata,
    get_table,
    get_table_metadata,
    get_table_obsm_keys,
    validate_table_binding,
)
from spatiato.core.validation import normalize_spatialdata_dataframe_column_name
from spatiato.viewer.labels_styling import apply_neutral_labels_style
from spatiato.widgets.common.icons import create_header_logo
from spatiato.widgets.common.inputs import CompactComboBox, CompactLineEdit, SearchableChoiceInput
from spatiato.widgets.common.labels import _ElidedLabel, align_form_label_widths, create_form_label
from spatiato.widgets.common.root_style import apply_scroll_content_surface, apply_widget_root_style
from spatiato.widgets.common.scroll_area import reserve_scroll_bar_space
from spatiato.widgets.common.status_card import StatusCardKind, set_status_card
from spatiato.widgets.common.stylesheets import ACTION_BUTTON_STYLESHEET as _ACTION_BUTTON_STYLESHEET
from spatiato.widgets.common.stylesheets import CHECKBOX_STYLESHEET as _CHECKBOX_STYLESHEET
from spatiato.widgets.common.stylesheets import MAIN_ACTION_BUTTON_STYLESHEET, build_input_control_stylesheet
from spatiato.widgets.common.text import format_tooltip
from spatiato.widgets.common.theme import WIDGET_MIN_WIDTH as _WIDGET_MIN_WIDTH
from spatiato.widgets.common.theme import WIDGET_TEXT_COLOR, WIDGET_TEXT_MUTED_COLOR
from spatiato.widgets.object_classification.annotation_controller import (
    AnnotationController,
    ObjectAnnotationChange,
)
from spatiato.widgets.object_classification.class_list import AnnotationClass, AnnotationClassList
from spatiato.widgets.object_classification.controller import (
    DEFAULT_PREDICTION_SCOPE,
    DEFAULT_TRAINING_SCOPE,
    ClassifierController,
    ClassifierScopeMode,
    ClassifierTableStateChange,
)
from spatiato.widgets.object_classification.feature_matrix_registration import (
    _build_feature_matrix_registration_button_state,
)
from spatiato.widgets.object_classification.number_keys import ClassNumberKeys
from spatiato.widgets.object_classification.remove_class_dialog import confirm_remove_class
from spatiato.widgets.object_classification.status_card import (
    _LabelsLayerPreparationResult,
    _ObjectClassificationStatusCardSpec,
    build_object_classification_classifier_feedback_card_spec,
    build_object_classification_classifier_preparation_card_spec,
    build_object_classification_selection_status_card_spec,
    build_object_classification_warning_status_card_spec,
)
from spatiato.widgets.object_classification.viewer_styling import (
    COLOR_BY_ANNOTATIONS,
    COLOR_BY_CONFIDENCE,
    COLOR_BY_PREDICTIONS,
    ClassStateError,
    ColorBy,
    ViewerStylingController,
    color_by_column,
)
from spatiato.widgets.persistence.controls import TablePersistenceControls

if TYPE_CHECKING:
    import napari
    from spatialdata import SpatialData


_ASSIGN_CLASS_SHORTCUT = "A"
_CLEAR_CLASS_SHORTCUT = "R"
# A choice next to column names. SpatialData allows no spaces in a column name,
# so no column it can save has this one.
_CREATE_COLUMN_CHOICE = "Create column..."
_ANNOTATIONS_PLACEHOLDER = "Choose or create a column"
_NO_TABLE_PLACEHOLDER = "Choose a table first"
_COLOR_BY_TEXTS: dict[ColorBy, str] = {
    COLOR_BY_ANNOTATIONS: "Annotations",
    COLOR_BY_PREDICTIONS: "Predictions",
    COLOR_BY_CONFIDENCE: "Confidence",
}
_INPUT_CONTROL_STYLESHEET = build_input_control_stylesheet("QComboBox, QLineEdit")
_TABLE_WIDE_TRAINING_SCOPE_LABEL = "All eligible annotated rows in table"
_TABLE_WIDE_PREDICTION_SCOPE_LABEL = "All eligible rows in table"
_SELECTED_SEGMENTATION_TRAINING_SCOPE_LABEL = "Selected labels element only"


class ObjectClassificationWidget(QWidget):
    """Annotate the objects of a labels element with named classes, and train a classifier on them.

    The user chooses a coordinate system, a labels element, a table that
    annotates it, and an annotation column of that table. The table comes from
    the `SpatialData` object of the shared app state, and the labels layer from
    the shared `ViewerAdapter`.

    **The annotation column** is the user's choice: the widget never chooses
    one itself, because any categorical column with names, such as `leiden`,
    can be one, and a stray click would edit it. The user's choice stays when
    another table is chosen that has the column too::

        column chosen    the user chooses a table      column chosen then
        -                with only "cd8"               -
        cd8              with "cd8" and "leiden"       cd8
        cd8              without "cd8"                 -

    The widget trains one model at a time, for the chosen column. Another
    column drops the model, without calling anything stale.

    **What an edit does to the model**::

        an object gets or loses a class        stale
        a class that objects have is removed   stale
        a class is renamed                     stale: the model has the old name
        a class is added                       stays: no object has it yet
        a class that no object has is removed  stays

    Object Classification and Spatial Query edit the same columns, so an edit
    in Spatial Query is followed here too. The rules for the columns
    themselves are in `docs/development/annotation_columns.md`.
    """

    def __init__(self, napari_viewer: napari.Viewer | None = None) -> None:
        super().__init__()
        self.setObjectName("object_classification_widget")
        apply_widget_root_style(self)
        self.setMinimumWidth(_WIDGET_MIN_WIDTH)
        self._viewer = napari_viewer
        # The napari viewer identifies which shared Spatiato session this widget
        # belongs to. We use it to attach to the per-viewer SpatiatoAppState.
        self._app_state = get_or_create_app_state(napari_viewer)
        self._annotation_controller = AnnotationController(
            self._app_state.viewer_adapter,
            on_selected_instance_changed=self._on_selected_instance_changed,
            on_annotation_changed=self._on_annotation_changed,
        )
        self._classifier_controller = ClassifierController(
            on_state_changed=self._on_classifier_state_changed,
            on_table_state_changed=self._on_classifier_table_state_changed,
            on_prediction_state_changed=self._on_classifier_prediction_state_changed,
            timer_parent=self,
        )
        # If the widget is destroyed while classifier debounce/training is still
        # pending, shut down async classifier callbacks before they can update
        # deleted Qt controls.
        # Also, capture the controller directly
        # (via classifier_controller = self._classifier_controller) so the destruction
        # callback does not need to access attributes through `self` while Qt is
        # tearing down the widget object.
        classifier_controller = self._classifier_controller
        self.destroyed.connect(classifier_controller.shutdown)
        self._viewer_styling_controller = ViewerStylingController(
            self._app_state.viewer_adapter,
        )
        self.persistence_controls = TablePersistenceControls(
            self._app_state,
            write_content_description="annotations, predictions, and classifier metadata",
            reload_source="object_classification",
            parent=self,
        )
        self._coordinate_systems: list[str] = []
        self._selected_coordinate_system: str | None = None
        self._label_options: list[SpatialDataLabelsOption] = []
        self._selected_label_option: SpatialDataLabelsOption | None = None
        self._is_preparing_labels_layer = False
        self._is_handling_coordinate_system_change = False
        self._labels_layer_preparation_result = _LabelsLayerPreparationResult(kind="none")
        self._table_names: list[str] = []
        self._selected_table_name: str | None = None
        self._table_binding_error: str | None = None
        self._annotation_column_names: list[str] = []
        # Categorical columns that are not offered because their classes are numbers.
        self._left_out_column_names: list[str] = []
        # The column the user chose. It is kept while no table is chosen, for the
        # next table; `_usable_annotation_column` is the one to work with.
        self._selected_annotation_column: str | None = None
        self._is_creating_annotation_column = False
        self._annotation_column_error: str | None = None
        # The choice whose classes the class list shows.
        self._listed_annotation_choice: str | None = None
        self._feature_matrix_keys: list[str] = []
        self._selected_feature_key: str | None = None
        self._selected_training_scope: ClassifierScopeMode = DEFAULT_TRAINING_SCOPE
        self._selected_prediction_scope: ClassifierScopeMode = DEFAULT_PREDICTION_SCOPE
        self._auto_train_enabled = False
        self._is_deferring_classifier_control_updates = False
        self._layer_styling_error: str | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("object_classification_scroll_area")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet("QScrollArea { border: 0px; background: transparent; }")
        reserve_scroll_bar_space(self.scroll_area)

        self.scroll_content = QWidget()
        self.scroll_content.setObjectName("object_classification_scroll_content")
        apply_scroll_content_surface(self.scroll_content)

        content_layout = QVBoxLayout(self.scroll_content)
        content_layout.setContentsMargins(12, 12, 12, 12)
        content_layout.setSpacing(10)
        self.scroll_area.setWidget(self.scroll_content)
        layout.addWidget(self.scroll_area)

        title = create_header_logo("object_classification_header_logo")

        selector_layout = QFormLayout()
        selector_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # Stretch the fields on every platform: macOS's default keeps them at their size hint.
        selector_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        selector_layout.setHorizontalSpacing(12)
        selector_layout.setVerticalSpacing(10)
        self.coordinate_system_input = SearchableChoiceInput(placeholder_text="Search coordinate systems")
        self.coordinate_system_input.setObjectName("object_classification_coordinate_system_input")
        self.coordinate_system_input.value_changed.connect(self._on_coordinate_system_changed)

        self.segmentation_input = SearchableChoiceInput(placeholder_text="Choose a labels element")
        self.segmentation_input.setObjectName("segmentation_mask_input")
        self.segmentation_input.value_changed.connect(self._on_segmentation_changed)

        self.table_input = SearchableChoiceInput()
        self.table_input.setObjectName("annotation_table_input")
        self.table_input.value_changed.connect(self._on_table_changed)

        self.annotation_column_input = SearchableChoiceInput(
            placeholder_text=_NO_TABLE_PLACEHOLDER,
            description="The table column with the class of each object.",
        )
        self.annotation_column_input.setObjectName("annotation_column_input")
        self.annotation_column_input.value_changed.connect(self._on_annotation_column_changed)

        self.new_column_name_label = self._create_form_label("New column name")
        self.new_column_name_input = CompactLineEdit()
        self.new_column_name_input.setObjectName("new_annotation_column_name_input")
        self.new_column_name_input.setPlaceholderText("For example cell_type")
        self.new_column_name_input.setStyleSheet(_INPUT_CONTROL_STYLESHEET)
        self._set_tooltip(
            self.new_column_name_input,
            "The column is added to the table with its first class.",
        )

        self.feature_matrix_input = SearchableChoiceInput()
        self.feature_matrix_input.setObjectName("feature_matrix_input")
        self.feature_matrix_input.value_changed.connect(self._on_feature_matrix_changed)

        self.register_feature_matrix_button = QPushButton("Register feature matrix")
        self.register_feature_matrix_button.setObjectName("register_feature_matrix_button")
        self.register_feature_matrix_button.clicked.connect(self._register_selected_feature_matrix_metadata)
        self.register_feature_matrix_button.setEnabled(False)
        self.register_feature_matrix_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.register_feature_matrix_button.setStyleSheet(_ACTION_BUTTON_STYLESHEET)
        self.feature_matrix_registration_row = QWidget()
        self.feature_matrix_registration_row.setObjectName("feature_matrix_registration_row")
        feature_matrix_registration_layout = QHBoxLayout(self.feature_matrix_registration_row)
        feature_matrix_registration_layout.setContentsMargins(0, 0, 0, 0)
        feature_matrix_registration_layout.setSpacing(0)
        feature_matrix_registration_layout.addWidget(self.register_feature_matrix_button, 1)

        self.training_scope_combo = CompactComboBox()
        self.training_scope_combo.setObjectName("training_scope_combo")
        self.training_scope_combo.addItem(_TABLE_WIDE_TRAINING_SCOPE_LABEL, "all")
        self.training_scope_combo.addItem(
            _SELECTED_SEGMENTATION_TRAINING_SCOPE_LABEL,
            "selected_segmentation_only",
        )
        self.training_scope_combo.setCurrentIndex(self.training_scope_combo.findData(DEFAULT_TRAINING_SCOPE))
        self.training_scope_combo.currentIndexChanged.connect(self._on_training_scope_changed)
        self.training_scope_combo.setStyleSheet(_INPUT_CONTROL_STYLESHEET)

        self.prediction_scope_combo = CompactComboBox()
        self.prediction_scope_combo.setObjectName("prediction_scope_combo")
        self.prediction_scope_combo.addItem(
            _SELECTED_SEGMENTATION_TRAINING_SCOPE_LABEL,
            "selected_segmentation_only",
        )
        self.prediction_scope_combo.addItem(_TABLE_WIDE_PREDICTION_SCOPE_LABEL, "all")
        self.prediction_scope_combo.setCurrentIndex(self.prediction_scope_combo.findData(DEFAULT_PREDICTION_SCOPE))
        self.prediction_scope_combo.currentIndexChanged.connect(self._on_prediction_scope_changed)
        self.prediction_scope_combo.setStyleSheet(_INPUT_CONTROL_STYLESHEET)

        self.color_by_combo = CompactComboBox()
        self.color_by_combo.setObjectName("color_by_combo")
        for color_by, text in _COLOR_BY_TEXTS.items():
            self.color_by_combo.addItem(text, color_by)
        self.color_by_combo.setCurrentIndex(self.color_by_combo.findData(COLOR_BY_ANNOTATIONS))
        self.color_by_combo.currentIndexChanged.connect(self._on_color_by_changed)
        self.color_by_combo.setStyleSheet(_INPUT_CONTROL_STYLESHEET)

        self.class_list = AnnotationClassList()
        self.class_list.setObjectName("annotation_class_list")
        self.class_list.add_requested.connect(self._on_class_add_requested)
        self.class_list.rename_requested.connect(self._on_class_rename_requested)
        self.class_list.remove_requested.connect(self._on_class_remove_requested)
        self.class_list.active_class_changed.connect(self._on_active_class_changed)
        self.number_keys = ClassNumberKeys(self, self.class_list.activate_number)
        # As for the classifier controller above: the callback must not need the
        # widget, which Qt is tearing down.
        self.destroyed.connect(self.number_keys.release_layer)

        self.picked_object_label = self._create_form_label("Picked object")
        self.picked_object_value = _ElidedLabel("")
        self.picked_object_value.setObjectName("picked_object_value")
        self.picked_object_value.setIndent(0)

        self.class_action_row = QWidget()
        self.class_action_row.setObjectName("class_action_row")
        class_action_layout = QHBoxLayout(self.class_action_row)
        class_action_layout.setContentsMargins(0, 0, 0, 0)
        class_action_layout.setSpacing(8)
        self.retrain_action_row = QWidget()
        self.retrain_action_row.setObjectName("retrain_action_row")
        retrain_action_layout = QHBoxLayout(self.retrain_action_row)
        retrain_action_layout.setContentsMargins(0, 0, 0, 0)
        retrain_action_layout.setSpacing(8)
        self.auto_train_checkbox = QCheckBox("Auto-train classifier")
        self.auto_train_checkbox.setObjectName("auto_train_checkbox")
        self.auto_train_checkbox.setChecked(False)
        self.auto_train_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.auto_train_checkbox.setStyleSheet(_CHECKBOX_STYLESHEET)
        self.auto_train_checkbox.toggled.connect(self._on_auto_train_toggled)
        self._update_auto_train_tooltip()

        self.retrain_button = QPushButton("Train classifier")
        self.retrain_button.setObjectName("retrain_button")
        self.retrain_button.clicked.connect(self._retrain_classifier)
        self.retrain_button.setEnabled(False)
        self.retrain_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.retrain_button.setMinimumHeight(28)
        self.retrain_button.setStyleSheet(MAIN_ACTION_BUTTON_STYLESHEET)

        self.export_classifier_button = QPushButton("Export classifier")
        self.export_classifier_button.setObjectName("export_classifier_button")
        self.export_classifier_button.clicked.connect(self._export_classifier)
        self.export_classifier_button.setEnabled(False)
        self.export_classifier_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_classifier_button.setMinimumHeight(28)
        self.export_classifier_button.setStyleSheet(_ACTION_BUTTON_STYLESHEET)

        self.warning_status = QLabel()
        self.warning_status.setObjectName("warning_status")
        self.warning_status.setWordWrap(True)
        self.warning_status.hide()

        self.selection_status = QLabel()
        self.selection_status.setObjectName("selection_status")
        self.selection_status.setWordWrap(True)

        self.apply_class_button = QPushButton(f"Assign ({_ASSIGN_CLASS_SHORTCUT})")
        self.apply_class_button.setObjectName("apply_class_button")
        self.apply_class_button.clicked.connect(self._apply_current_class)
        self.apply_class_button.setEnabled(False)
        self.apply_class_button.setAccessibleName("Assign")
        self.apply_class_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_class_button.setMinimumHeight(28)
        self.apply_class_button.setStyleSheet(_ACTION_BUTTON_STYLESHEET)

        self.clear_class_button = QPushButton(f"Clear ({_CLEAR_CLASS_SHORTCUT})")
        self.clear_class_button.setObjectName("clear_class_button")
        self.clear_class_button.clicked.connect(self._clear_current_class)
        self.clear_class_button.setEnabled(False)
        self.clear_class_button.setAccessibleName("Clear")
        self.clear_class_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_class_button.setMinimumHeight(28)
        self.clear_class_button.setStyleSheet(_ACTION_BUTTON_STYLESHEET)
        class_action_layout.addWidget(self.apply_class_button, 1)
        class_action_layout.addWidget(self.clear_class_button, 1)
        retrain_action_layout.addWidget(self.retrain_button, 1)
        retrain_action_layout.addWidget(self.export_classifier_button, 1)
        self._annotation_shortcuts = self._create_annotation_shortcuts()

        self.annotation_feedback = QLabel()
        self.annotation_feedback.setObjectName("annotation_feedback")
        self.annotation_feedback.setWordWrap(True)
        self.annotation_feedback.hide()

        self.classifier_feedback = QLabel()
        self.classifier_feedback.setObjectName("classifier_feedback")
        self.classifier_feedback.setWordWrap(True)
        self.classifier_feedback.hide()

        self.classifier_preparation_status = QLabel()
        self.classifier_preparation_status.setObjectName("classifier_preparation_status")
        self.classifier_preparation_status.setWordWrap(True)
        self.classifier_preparation_status.hide()

        selector_layout.addRow(self._create_form_label("Coordinate system"), self.coordinate_system_input)
        selector_layout.addRow(self._create_form_label("Labels element"), self.segmentation_input)
        selector_layout.addRow(self._create_form_label("Table"), self.table_input)
        selector_layout.addRow(self._create_form_label("Annotations"), self.annotation_column_input)
        selector_layout.addRow(self.new_column_name_label, self.new_column_name_input)
        selector_layout.addRow(self._create_form_label("Color by"), self.color_by_combo)
        selector_layout.addRow(self._create_form_label("Classes"), self.class_list.add_field)
        selector_layout.addRow(self.class_list)
        selector_layout.addRow(self.picked_object_label, self.picked_object_value)
        selector_layout.addRow(self.class_action_row)
        selector_layout.addRow(self._create_form_label("Feature matrix"), self.feature_matrix_input)
        selector_layout.addRow(self._create_form_label("Feature metadata"), self.feature_matrix_registration_row)
        selector_layout.addRow(self._create_form_label("Training scope"), self.training_scope_combo)
        selector_layout.addRow(self._create_form_label("Prediction scope"), self.prediction_scope_combo)
        # Rows come and go, and the fields must not move with them.
        align_form_label_widths(self, [selector_layout])

        content_layout.addWidget(title)
        content_layout.addLayout(selector_layout)
        content_layout.addWidget(self.auto_train_checkbox)
        content_layout.addWidget(self.retrain_action_row)
        content_layout.addWidget(self.classifier_preparation_status)
        content_layout.addWidget(self.persistence_controls)
        content_layout.addWidget(self.selection_status)
        content_layout.addWidget(self.annotation_feedback)
        content_layout.addWidget(self.classifier_feedback)
        content_layout.addWidget(self.warning_status)
        content_layout.addStretch(1)

        self._app_state.sdata_changed.connect(self._on_sdata_changed)
        self._app_state.coordinate_system_changed.connect(self._on_app_state_coordinate_system_changed)
        self._app_state.viewer_adapter.primary_labels_layers_changed.connect(self._on_primary_labels_layers_changed)
        self._app_state.table_state_changed.connect(self._on_table_state_changed)
        self.refresh_from_sdata(self._app_state.sdata)
        # A table reload may be initiated by any widget that exposes the shared
        # persistence controls, not only by Object Classification. Register the
        # widget with app state so every accepted reload gives it a pre-reload
        # opportunity to freeze classifier work before the live table is
        # replaced. Handling only this widget's Reload button would miss
        # reloads initiated elsewhere.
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
        """Return the shared Spatiato app state for this widget."""
        return self._app_state

    def _create_annotation_shortcuts(self) -> list[QShortcut]:
        apply_shortcut = QShortcut(QKeySequence(_ASSIGN_CLASS_SHORTCUT), self)
        apply_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        apply_shortcut.activated.connect(self._trigger_apply_class_shortcut)

        clear_shortcut = QShortcut(QKeySequence(_CLEAR_CLASS_SHORTCUT), self)
        clear_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        clear_shortcut.activated.connect(self._trigger_clear_class_shortcut)

        return [apply_shortcut, clear_shortcut]

    def _create_form_label(self, text: str) -> QLabel:
        return create_form_label(text)

    def _set_tooltip(self, widget: QWidget, message: str) -> None:
        widget.setToolTip(format_tooltip(message))

    @property
    def selected_segmentation_name(self) -> str | None:
        """Return the currently selected labels element name."""
        return None if self._selected_label_option is None else self._selected_label_option.labels_name

    @property
    def selected_spatialdata(self) -> SpatialData | None:
        """Return the loaded SpatialData object backing the current widget state."""
        return self._app_state.sdata

    @property
    def selected_coordinate_system(self) -> str | None:
        """Return the currently selected coordinate system."""
        return self._selected_coordinate_system

    @property
    def selected_table_name(self) -> str | None:
        """Return the currently selected annotation table name."""
        return self._selected_table_name

    @property
    def selected_annotation_column(self) -> str | None:
        """Return the annotation column the user chose, or `None`, also while a new column has no class yet."""
        return self._selected_annotation_column

    @property
    def _usable_table_name(self) -> str | None:
        """Return the selected table, or `None` without one that can annotate the labels element."""
        return None if self._table_binding_error is not None else self.selected_table_name

    @property
    def _usable_annotation_column(self) -> str | None:
        """Return the chosen annotation column, or `None` without one that the usable table has, and that is valid."""
        if self._usable_table_name is None or self._annotation_column_error is not None:
            return None
        return self._selected_annotation_column

    @property
    def selected_feature_key(self) -> str | None:
        """Return the currently selected feature matrix key from `adata.obsm`."""
        return self._selected_feature_key

    @property
    def selected_training_scope(self) -> ClassifierScopeMode:
        """Return the current classifier training-scope selection."""
        return self._selected_training_scope

    @property
    def selected_prediction_scope(self) -> ClassifierScopeMode:
        """Return the current classifier prediction-scope selection."""
        return self._selected_prediction_scope

    @property
    def selected_instance_id(self) -> int | None:
        """Return the currently picked segmentation instance id."""
        return self._annotation_controller.selected_instance_id

    @property
    def selected_color_by(self) -> ColorBy:
        """Return the current labels-layer coloring mode."""
        return self._viewer_styling_controller.color_by

    @property
    def selected_table_metadata(self) -> SpatialDataTableMetadata | None:
        """Return the linkage metadata for the current table selection."""
        if self.selected_spatialdata is None or self.selected_table_name is None:
            return None

        return get_table_metadata(self.selected_spatialdata, self.selected_table_name)

    def refresh_from_sdata(self, sdata: SpatialData | None) -> None:
        """Refresh the widget from the shared Spatiato SpatialData state."""
        if sdata is None:
            self._clear_selection_inputs()
            self._bind_current_selection()
            return

        self._refresh_coordinate_systems()
        self._refresh_label_options()
        self._refresh_table_names()
        self._prepare_selected_labels_layer()
        self._bind_current_selection(classifier_dirty_reason="the labels element selection changed")

    def _on_sdata_changed(self, sdata: SpatialData | None) -> None:
        # The user chose the column of the previous SpatialData.
        self._forget_annotation_column()
        self.refresh_from_sdata(sdata)

    def _on_app_state_coordinate_system_changed(self, event: CoordinateSystemChangedEvent) -> None:
        del event
        self._is_handling_coordinate_system_change = True
        try:
            # Read the coordinate system from the authoritative app state, not from the event.
            # Rebuild the choices too: `set_sdata(...)` emits this event before
            # `sdata_changed`, while the input still lists the previous SpatialData.
            self._refresh_coordinate_systems()
            self._refresh_label_options()
            # Coordinate-system switches intentionally clear the selected
            # segmentation instead of trying to preserve or auto-reload it in
            # the new coordinate system
            # (e.g. the case where a segmentation mask would be in two coordinate systems).
            # this is consistent with the viewer widget, where we also clear the napari viewer when switching coordinate system.
            self._clear_selected_segmentation()
            self._labels_layer_preparation_result = _LabelsLayerPreparationResult(kind="none")
            self._bind_current_selection(classifier_dirty_reason="the coordinate system changed")
        finally:
            self._is_handling_coordinate_system_change = False

    def _on_table_state_changed(self, event: object) -> None:
        if not isinstance(event, TableStateChangedEvent):
            return
        if event.sdata is not self.selected_spatialdata:
            return

        # A successful persistence reload is a table-wide lifecycle event, not
        # an Object Classification mutation source. Adopt it before the
        # feature-extraction and Spatial Query source filters below can return.
        if event.change_kind == "reloaded":
            self._adopt_reloaded_table_state(event)
            return
        if event.source == SPATIAL_QUERY_ANNOTATION_SOURCE:
            self._consume_spatial_query_annotation(event)
            return
        if event.source != "feature_extraction":
            return

        feature_keys = tuple(path.keys[0] for path in event.paths if path.component == "obsm")
        if not feature_keys:
            return

        previous_effective_table_name = self._usable_table_name
        previous_table_name = self.selected_table_name
        previous_table_names = tuple(self._table_names)
        previous_feature_key = self.selected_feature_key
        previous_annotation_column = self.selected_annotation_column
        self.persistence_controls.clear_feedback()
        # Prefer the event table only when the widget had no table context yet;
        # otherwise a newly created table must not steal an existing selection.
        preferred_table_name = event.table_name if previous_table_name is None and not previous_table_names else None
        self._refresh_table_names(preferred_table_name=preferred_table_name)

        next_table_binding_error = self._validate_selected_table_binding()
        next_effective_table_name = None if next_table_binding_error is not None else self.selected_table_name

        if next_effective_table_name != previous_effective_table_name:
            self._bind_current_selection(classifier_dirty_reason="the annotation table changed")
            return
        if self.selected_feature_key != previous_feature_key:
            self._bind_current_selection(classifier_dirty_reason="the feature matrix changed")
            return
        if self.selected_annotation_column != previous_annotation_column:
            self._bind_current_selection()
            return

        if (
            event.table_name == previous_table_name
            and event.change_kind == "updated"
            and previous_feature_key in feature_keys
        ):
            self._classifier_controller.invalidate_for_feature_matrix_overwrite(previous_feature_key)

        self._update_selection_status()

    def prepare_for_table_reload(self, request: TableReloadRequest) -> None:
        """Freeze classifier work before a consumed table is reloaded.

        Classifier jobs only compute in a worker; their results are written to
        the table on the main thread. So they never make the table busy, and a
        reload does not wait for them: it cancels them here instead. A
        cancelled job's result, computed from the table being replaced, is
        discarded and never written to the table.

        This is a defense, see `TableReloadParticipant`: the controller also
        cancels these jobs when the widget receives the `reloaded` event
        (`reset_after_reload()`).
        """
        if request.sdata is not self.selected_spatialdata or request.table_name != self.selected_table_name:
            return
        self._classifier_controller.freeze_for_reload()

    def _adopt_reloaded_table_state(self, event: TableStateChangedEvent) -> None:
        """Rebind Object Classification from one successfully restored table."""
        if event.table_name != self.selected_table_name:
            return
        self._refresh_annotation_columns()
        self._refresh_feature_matrix_keys()
        self._bind_current_selection()
        self._classifier_controller.reset_after_reload()

    def _consume_spatial_query_annotation(self, event: TableStateChangedEvent) -> None:
        """Follow an annotation made in Spatial Query, which edits the same columns.

        Any edit there can add a column to choose from. Only an edit of the
        chosen column changes the labels and what the classifier learns from.
        """
        if event.table_name != self.selected_table_name:
            return
        # Refreshing drops the chosen column when it can no longer be one.
        column_name = self.selected_annotation_column
        self._refresh_annotation_columns()
        edited_chosen_column = column_name is not None and TableComponentPath("obs", (column_name,)) in event.paths
        if not edited_chosen_column:
            # The labels and the model do not depend on the edit; only the
            # choices can have changed.
            self._update_selection_status()
            return

        # The event says which components changed, not which objects. So read
        # and validate the table again, and color all labels again.
        self._bind_current_selection()
        if self._usable_annotation_column is None:
            return
        self._mark_model_stale("the annotations changed")
        self._update_selection_status()

    def _refresh_label_options(self) -> None:
        """Refresh segmentation choices from the selected coordinate system."""
        previous_identity = None if self._selected_label_option is None else self._selected_label_option.identity
        if self.selected_spatialdata is None or self.selected_coordinate_system is None:
            self._label_options = []
        else:
            self._label_options = get_spatialdata_labels_options_for_coordinate_system_from_sdata(
                sdata=self.selected_spatialdata,
                coordinate_system=self.selected_coordinate_system,
            )

        # If the previously selected label is still available after a refresh,
        # keep it selected instead of resetting the user back to the first item.
        # When nothing was selected yet, stay explicitly unbound so opening the
        # widget does not auto-load or auto-bind the first segmentation.
        self._selected_label_option = self._find_label_option(previous_identity)
        self.segmentation_input.set_choices(
            [option.display_name for option in self._label_options],
            value=None if self._selected_label_option is None else self._selected_label_option.display_name,
        )
        self.segmentation_input.setEnabled(bool(self._label_options))

    def _clear_selection_inputs(self) -> None:
        self._coordinate_systems = []
        self._selected_coordinate_system = None
        self._label_options = []
        self._selected_label_option = None
        self._labels_layer_preparation_result = _LabelsLayerPreparationResult(kind="none")
        self._table_names = []
        self._selected_table_name = None
        self._table_binding_error = None
        self._forget_annotation_column()
        self._refresh_annotation_columns()
        self._feature_matrix_keys = []
        self._selected_feature_key = None

        self.coordinate_system_input.set_choices((), value=None)
        self.coordinate_system_input.setEnabled(False)

        for choice_input in (self.segmentation_input, self.table_input, self.feature_matrix_input):
            choice_input.set_choices((), value=None)
            choice_input.setEnabled(False)

        self._apply_status_card_spec(self.classifier_preparation_status, None)
        self._set_annotation_feedback("")
        self._apply_status_card_spec(self.classifier_feedback, None)
        self.persistence_controls.clear_feedback()

    def _on_primary_labels_layers_changed(self) -> None:
        if self._is_preparing_labels_layer or self._is_handling_coordinate_system_change:
            return
        # A labels-layer insert/remove only changes live viewer availability,
        # not the shared SpatialData selection model. React narrow here:
        # clear the current segmentation if *its* live layer disappeared, or
        # rebind only if the selected segmentation was previously missing and
        # has now become available.
        self._labels_layer_preparation_result = _LabelsLayerPreparationResult(kind="none")
        if self._selected_segmentation_layer_was_removed():
            self._clear_selected_segmentation()
            self._bind_current_selection()
            return
        # If the form still points at a selected segmentation but the
        # controllers are currently unbound (for example because no live labels
        # layer was available a moment ago), then a newly inserted matching
        # labels layer should rebind the controllers. This lets the widget
        # recover when the selected segmentation becomes available again
        # without forcing a full auto-load pass on every labels-layer change.
        if self._selected_segmentation_layer_became_available():
            self._bind_current_selection()

    def _selected_segmentation_layer_was_removed(self) -> bool:
        if (
            self.selected_spatialdata is None
            or self.selected_segmentation_name is None
            or self.selected_coordinate_system is None
        ):
            return False

        loaded_layer = self._app_state.viewer_adapter.get_loaded_primary_labels_layer(
            self.selected_spatialdata,
            self.selected_segmentation_name,
            self.selected_coordinate_system,
        )
        return loaded_layer is None

    def _selected_segmentation_layer_became_available(self) -> bool:
        if (
            self.selected_spatialdata is None
            or self.selected_segmentation_name is None
            or self.selected_coordinate_system is None
            # This helper is only for the "selected in the form, but not
            # currently bound to a live labels layer" case. If annotation is
            # already bound to some labels layer, then nothing has "become
            # available" from the controller's perspective, so we can return early
            # without rebinding.
            or self._annotation_controller.labels_layer is not None
        ):
            return False

        loaded_layer = self._app_state.viewer_adapter.get_loaded_primary_labels_layer(
            self.selected_spatialdata,
            self.selected_segmentation_name,
            self.selected_coordinate_system,
        )
        return loaded_layer is not None

    def _clear_selected_segmentation(self) -> None:
        self.segmentation_input.set_value(None)
        self._selected_label_option = None
        self._refresh_table_names()

    def _refresh_coordinate_systems(self) -> None:
        if self.selected_spatialdata is None:
            self._coordinate_systems = []
        else:
            self._coordinate_systems = get_coordinate_system_names_from_sdata(self.selected_spatialdata)

        self.coordinate_system_input.set_choices(self._coordinate_systems, value=self._app_state.coordinate_system)
        self.coordinate_system_input.setEnabled(bool(self._coordinate_systems))
        self._selected_coordinate_system = self.coordinate_system_input.value()

    def _on_coordinate_system_changed(self, coordinate_system: str) -> None:
        # Publish the UI choice to shared app state. `_on_app_state_coordinate_system_changed(...)`
        # owns local selection and downstream refresh so all sources follow one path.
        changed = self._app_state.set_coordinate_system(coordinate_system, source="object_classification_widget")
        # changed is True
        #     → app state emits coordinate_system_changed
        #     → the shared event handler synchronizes all widgets
        #
        # changed is False
        #     → no event is emitted
        #     → this initiating widget must restore its own input
        if not changed:
            self.coordinate_system_input.set_value(self._app_state.coordinate_system)

    def _on_segmentation_changed(self, display_name: str) -> None:
        self._selected_label_option = self._get_label_option(display_name)
        self._refresh_table_names()
        self._prepare_selected_labels_layer()
        self._bind_current_selection(classifier_dirty_reason="the labels element selection changed")

    def _get_label_option(self, display_name: str) -> SpatialDataLabelsOption:
        for option in self._label_options:
            if option.display_name == display_name:
                return option

        raise ValueError(f"Labels element `{display_name}` is not one of the labels options.")

    def _find_label_option(self, identity: tuple[int, str] | None) -> SpatialDataLabelsOption | None:
        if identity is None:
            return None

        for option in self._label_options:
            if option.identity == identity:
                return option

        return None

    def _prepare_selected_labels_layer(self) -> _LabelsLayerPreparationResult:
        self._labels_layer_preparation_result = _LabelsLayerPreparationResult(kind="none")

        if (
            self.selected_spatialdata is None
            or self.selected_segmentation_name is None
            or self.selected_coordinate_system is None
        ):
            return self._labels_layer_preparation_result

        self._is_preparing_labels_layer = True
        try:
            existing_layer = self._app_state.viewer_adapter.get_loaded_primary_labels_layer(
                self.selected_spatialdata,
                self.selected_segmentation_name,
                self.selected_coordinate_system,
            )
            if existing_layer is not None:
                if self._app_state.viewer_adapter.layer_bindings.get_binding(existing_layer) is None:
                    self._app_state.viewer_adapter.register_labels_layer(
                        existing_layer,
                        sdata=self.selected_spatialdata,
                        labels_name=self.selected_segmentation_name,
                        coordinate_system=self.selected_coordinate_system,
                    )
                activated = self._app_state.viewer_adapter.activate_layer(existing_layer)
                if activated:
                    self._labels_layer_preparation_result = _LabelsLayerPreparationResult(
                        kind="activated",
                        labels_name=self.selected_segmentation_name,
                        coordinate_system=self.selected_coordinate_system,
                    )
                return self._labels_layer_preparation_result

            try:
                result = self._app_state.viewer_adapter.ensure_labels_loaded(
                    self.selected_spatialdata,
                    self.selected_segmentation_name,
                    self.selected_coordinate_system,
                )
            except ValueError as error:
                self._labels_layer_preparation_result = _LabelsLayerPreparationResult(kind="error", error=str(error))
                return self._labels_layer_preparation_result

            self._app_state.viewer_adapter.activate_layer(result.layer)
            self._labels_layer_preparation_result = _LabelsLayerPreparationResult(
                kind="loaded",
                labels_name=self.selected_segmentation_name,
                coordinate_system=self.selected_coordinate_system,
            )
            return self._labels_layer_preparation_result
        finally:
            self._is_preparing_labels_layer = False

    def _refresh_table_names(self, *, preferred_table_name: str | None = None) -> None:
        previous_table_name = self.selected_table_name

        if self.selected_spatialdata is None or self.selected_segmentation_name is None:
            self._table_names = []
        else:
            self._table_names = get_annotating_table_names(self.selected_spatialdata, self.selected_segmentation_name)

        # Keep the previous table, else take the preferred one, else the first.
        next_table_name = None
        if previous_table_name in self._table_names:
            next_table_name = previous_table_name
        elif preferred_table_name in self._table_names:
            next_table_name = preferred_table_name
        elif self._table_names:
            next_table_name = self._table_names[0]

        self.table_input.set_choices(self._table_names, value=next_table_name)
        self.table_input.setEnabled(bool(self._table_names))
        self._selected_table_name = next_table_name
        self._refresh_annotation_columns()
        self._refresh_feature_matrix_keys()

    def _on_table_changed(self, table_name: str) -> None:
        self._selected_table_name = table_name
        self._refresh_annotation_columns()
        self._refresh_feature_matrix_keys()
        self._bind_current_selection(classifier_dirty_reason="the annotation table changed")

    def _refresh_annotation_columns(self) -> None:
        """Read the columns to choose from, and drop the chosen one when the table does not have it.

        Without a table, the chosen column is kept: the next table can have it.
        """
        if self.selected_spatialdata is None or self.selected_table_name is None:
            self._annotation_column_names = []
            self._left_out_column_names = []
            self.annotation_column_input.setPlaceholderText(_NO_TABLE_PLACEHOLDER)
            self.annotation_column_input.set_choices((), value=None)
            self.annotation_column_input.setEnabled(False)
            return

        self._annotation_column_names = [
            column_name
            for column_name in get_annotation_column_names(self.selected_spatialdata, self.selected_table_name)
            if column_name != _CREATE_COLUMN_CHOICE
        ]
        self._left_out_column_names = get_number_class_column_names(self.selected_spatialdata, self.selected_table_name)
        if self._selected_annotation_column not in self._annotation_column_names:
            self._selected_annotation_column = None

        self.annotation_column_input.setPlaceholderText(_ANNOTATIONS_PLACEHOLDER)
        self.annotation_column_input.set_choices(
            [*self._annotation_column_names, _CREATE_COLUMN_CHOICE],
            value=_CREATE_COLUMN_CHOICE if self._is_creating_annotation_column else self._selected_annotation_column,
        )

    def _forget_annotation_column(self) -> None:
        """Choose no annotation column, and drop a new one that has no class yet."""
        self._selected_annotation_column = None
        self._is_creating_annotation_column = False
        self.new_column_name_input.clear()

    def _on_annotation_column_changed(self, choice: str) -> None:
        self._is_creating_annotation_column = choice == _CREATE_COLUMN_CHOICE
        self._selected_annotation_column = None if self._is_creating_annotation_column else choice
        self.new_column_name_input.clear()
        self._bind_current_selection()
        if self._is_creating_annotation_column:
            self.new_column_name_input.setFocus()

    def _refresh_feature_matrix_keys(self) -> None:
        previous_feature_key = self.selected_feature_key

        if self.selected_spatialdata is None or self.selected_table_name is None:
            self._feature_matrix_keys = []
        else:
            self._feature_matrix_keys = get_table_obsm_keys(self.selected_spatialdata, self.selected_table_name)

        # Keep the previous feature matrix, else take the first.
        next_feature_key = None
        if previous_feature_key in self._feature_matrix_keys:
            next_feature_key = previous_feature_key
        elif self._feature_matrix_keys:
            next_feature_key = self._feature_matrix_keys[0]

        self.feature_matrix_input.set_choices(self._feature_matrix_keys, value=next_feature_key)
        self.feature_matrix_input.setEnabled(bool(self._feature_matrix_keys))
        self._selected_feature_key = next_feature_key

    def _on_feature_matrix_changed(self, feature_key: str) -> None:
        self._selected_feature_key = feature_key
        self._bind_classifier(dirty_reason="the feature matrix changed")
        self._refresh_layer_styling()
        self._update_selection_status()

    def _on_training_scope_changed(self, index: int) -> None:
        self._set_selected_training_scope(index)
        self._bind_current_selection(classifier_dirty_reason="the training scope changed")

    def _on_prediction_scope_changed(self, index: int) -> None:
        self._set_selected_prediction_scope(index)
        self._bind_current_selection(classifier_dirty_reason="the prediction scope changed")

    def _on_auto_train_toggled(self, checked: bool) -> None:
        self._auto_train_enabled = bool(checked)
        self._update_auto_train_tooltip()
        self._update_classifier_controls()

    def _on_color_by_changed(self, index: int) -> None:
        color_by = self.color_by_combo.itemData(index)
        if not isinstance(color_by, str):
            return

        self._viewer_styling_controller.set_color_by(color_by)
        self._refresh_layer_styling()

    def _set_selected_training_scope(self, index: int) -> None:
        training_scope = self.training_scope_combo.itemData(index)
        if training_scope in ("selected_segmentation_only", "all"):
            self._selected_training_scope = training_scope
            return

        self._selected_training_scope = DEFAULT_TRAINING_SCOPE

    def _set_selected_prediction_scope(self, index: int) -> None:
        prediction_scope = self.prediction_scope_combo.itemData(index)
        if prediction_scope in ("selected_segmentation_only", "all"):
            self._selected_prediction_scope = prediction_scope
            return

        self._selected_prediction_scope = DEFAULT_PREDICTION_SCOPE

    def _validate_selected_table_binding(self) -> str | None:
        """Return why the selected table cannot annotate the labels element, or `None` when it can."""
        if (
            self.selected_spatialdata is None
            or self.selected_segmentation_name is None
            or self.selected_table_name is None
        ):
            return None

        try:
            validate_table_binding(self.selected_spatialdata, self.selected_segmentation_name, self.selected_table_name)
        except ValueError as error:
            return str(error)

        return None

    def _validate_selected_annotation_column(self) -> str | None:
        """Return why the chosen annotation column cannot be used, or `None` when it can, or without one."""
        if (
            self.selected_spatialdata is None
            or self._usable_table_name is None
            or self._selected_annotation_column is None
        ):
            return None

        try:
            validate_classification_columns(
                self.selected_spatialdata,
                self._usable_table_name,
                self._selected_annotation_column,
            )
        except ValueError as error:
            return str(error)

        return None

    def _bind_classifier(self, *, dirty_reason: str | None) -> None:
        """Bind the classifier to the current selection, and mark its model stale when that changed.

        `dirty_reason` says what the user changed, for the status card. With
        `None`, the model is not marked stale here. The model belongs to the
        annotation column, so another column never makes it stale::

            bound until now     selected now        is the model stale?
            cd8, features_1     cd8, features_2     yes
            cd8, features_1     cd8, features_1     no, nothing changed
            cd8                 cd14                no, cd14 has no model yet
            no column           cd8                 no, cd8 has no model yet
        """
        annotation_column = self._usable_annotation_column
        previous_annotation_column = self._classifier_controller.annotation_column
        context_changed = self._classifier_controller.bind(
            self.selected_spatialdata,
            self.selected_segmentation_name,
            self._usable_table_name,
            self.selected_feature_key,
            training_scope=self.selected_training_scope,
            prediction_scope=self.selected_prediction_scope,
            annotation_column=annotation_column,
        )
        if (
            dirty_reason is not None
            and context_changed
            and annotation_column is not None
            and annotation_column == previous_annotation_column
        ):
            self._classifier_controller.mark_dirty(reason=dirty_reason)

    def _bind_current_selection(self, *, classifier_dirty_reason: str | None = None) -> None:
        """Rebind every controller to the current widget selection.

        This is the central handoff point from widget-level selection state to
        the controllers. Whenever the selected segmentation, table, annotation
        column, or feature matrix changes, we call this helper so each
        controller updates which in-memory ``SpatialData`` object, table and
        column it should operate on.

        Importantly, the controllers do not own independent copies of
        ``SpatialData`` or ``AnnData``. They receive references to the current
        in-memory objects and resolve the selected table from that authoritative
        state. Rebinding here therefore "refreshes" controller state by
        updating those references, not by materializing new table objects.

        Binding only reads the table. It also:

        - checks that the selected table can annotate the selected labels
          element, and that the chosen annotation column is valid, with its
          predictions
        - marks the model stale when the selection changed in a way that
          invalidates it (`classifier_dirty_reason`)
        - lists the classes, colors the labels and refreshes the status cards

        What happens when something is wrong::

            the table cannot annotate     no controller gets the table; the labels
            the labels element            are neutral, and the status card says why
            the annotation column, or     no controller gets the column; the table
            its predictions, are invalid  can still be written and reloaded
            the stored colors are missing each class is shown in a default color;
            or do not fit the classes     the table keeps what it has
        """
        self._table_binding_error = self._validate_selected_table_binding()
        self._annotation_column_error = self._validate_selected_annotation_column()

        self._annotation_controller.bind(
            self.selected_spatialdata,
            self.selected_segmentation_name,
            self._usable_table_name,
            self.selected_coordinate_system,
            annotation_column=self._usable_annotation_column,
        )
        self._bind_classifier(dirty_reason=classifier_dirty_reason)
        self._viewer_styling_controller.bind(
            self.selected_spatialdata,
            self.selected_segmentation_name,
            self._usable_table_name,
            self.selected_coordinate_system,
            annotation_column=self._usable_annotation_column,
        )
        self._refresh_class_list()
        self.persistence_controls.bind(
            self.selected_spatialdata,
            self.selected_table_name,
            self.selected_segmentation_name,
            binding_error=self._table_binding_error,
        )
        self._annotation_controller.activate_layer()
        self._refresh_layer_styling()
        self._set_annotation_feedback("")
        self.persistence_controls.clear_feedback()
        self._update_selection_status()

    def _update_selection_status(self) -> None:
        # The widget inspects feature metadata only to drive registration UI
        # state. Classifier training eligibility is owned by the controller.
        feature_matrix_metadata_state = self._selected_feature_matrix_metadata_state()
        self._update_warning_status_card()
        self._update_selection_status_card()
        self._update_feature_matrix_metadata_controls(feature_matrix_metadata_state)
        self._update_annotation_controls()
        self._update_color_by_controls()
        self._update_classifier_controls()
        self.persistence_controls.refresh()

    def _selected_feature_matrix_metadata_state(self) -> FeatureMatrixMetadataState | None:
        if (
            self.selected_spatialdata is None
            or self.selected_table_name is None
            or self.selected_feature_key is None
            or self._table_binding_error is not None
        ):
            return None

        table = get_table(self.selected_spatialdata, self.selected_table_name)
        return inspect_feature_matrix_metadata(table, self.selected_feature_key)

    def _register_selected_feature_matrix_metadata(self) -> None:
        if (
            self.selected_spatialdata is None
            or self.selected_table_name is None
            or self.selected_feature_key is None
            or self._table_binding_error is not None
        ):
            self._update_selection_status()
            return

        table = get_table(self.selected_spatialdata, self.selected_table_name)
        feature_matrix_metadata_state = inspect_feature_matrix_metadata(table, self.selected_feature_key)
        # Re-check the live metadata state at click time. The button may still
        # reflect an older UI state, but registration must never overwrite
        # metadata that was added or changed elsewhere.
        if feature_matrix_metadata_state.status != "unregistered":
            self._update_selection_status()
            return

        # Registration is an all-or-nothing UI action: if the core helper
        # rejects the matrix, show the error without marking persistence dirty
        # or making the classifier stale.
        try:
            register_feature_matrix_metadata(table, self.selected_feature_key)
        except ValueError as error:
            feature_matrix_metadata_state = self._selected_feature_matrix_metadata_state()
            self._update_feature_matrix_metadata_controls(feature_matrix_metadata_state)
            self._update_classifier_controls()
            self.persistence_controls.refresh()
            set_status_card(
                self.warning_status,
                title="Feature Metadata Warning",
                lines=[str(error)],
                kind="warning",
            )
            return

        self._record_table_mutation(
            frozenset(
                {
                    TableComponentPath(
                        "uns",
                        ("feature_matrices", self.selected_feature_key),
                    )
                }
            ),
            regions=(),
            source="object_classification_feature_metadata",
        )
        self._classifier_controller.mark_dirty(reason="feature matrix metadata registered")
        self._update_selection_status()

    def _update_warning_status_card(self) -> None:
        """Refresh the shared warning slot used by object-classification setup."""
        if self._table_binding_error is not None:
            # The primary selection status already reports the blocking table
            # error. Clear this secondary slot so it cannot retain a stale
            # feature-metadata or layer-styling warning for the rejected table.
            self._apply_status_card_spec(self.warning_status, None)
            return

        feature_metadata_warning_message = None
        if self._layer_styling_error is None:
            feature_matrix_metadata_state = self._selected_feature_matrix_metadata_state()
            feature_metadata_warning_message = _build_feature_matrix_registration_button_state(
                feature_matrix_metadata_state
            ).warning_message

        spec = build_object_classification_warning_status_card_spec(
            layer_styling_error=self._layer_styling_error,
            selected_table_name=self.selected_table_name,
            feature_matrix_count=len(self.feature_matrix_input.choices()),
            feature_metadata_warning_message=feature_metadata_warning_message,
        )
        self._apply_status_card_spec(self.warning_status, spec)

    def _update_feature_matrix_metadata_controls(
        self,
        feature_matrix_metadata_state: FeatureMatrixMetadataState | None,
    ) -> None:
        self.feature_matrix_input.setEnabled(self._table_binding_error is None and bool(self._feature_matrix_keys))
        if self._table_binding_error is not None:
            self.register_feature_matrix_button.setEnabled(False)
            self._set_tooltip(self.register_feature_matrix_button, self._table_binding_error)
            return

        state = _build_feature_matrix_registration_button_state(feature_matrix_metadata_state)
        self.register_feature_matrix_button.setEnabled(state.enabled)
        self._set_tooltip(self.register_feature_matrix_button, state.tooltip)

    def _update_selection_status_card(self) -> None:
        spec = build_object_classification_selection_status_card_spec(
            has_spatialdata=self._app_state.sdata is not None,
            selected_coordinate_system=self.selected_coordinate_system,
            selected_segmentation_name=self.selected_segmentation_name,
            labels_layer_loaded=self._annotation_controller.labels_layer is not None,
            labels_layer_preparation_result=self._labels_layer_preparation_result,
            selected_table_name=self.selected_table_name,
            table_binding_error=self._table_binding_error,
            annotation_column_error=self._annotation_column_error,
            selected_annotation_column=self.selected_annotation_column,
            is_creating_annotation_column=self._is_creating_annotation_column,
            left_out_column_names=self._left_out_column_names,
            has_classes=bool(self.class_list.class_names),
            missing_table_row_message=self._annotation_controller.missing_table_row_message,
            selected_instance_id=self.selected_instance_id,
            instance_key_name=self._selected_instance_key_name(),
            current_class=self._annotation_controller.current_class,
        )
        self._apply_status_card_spec(self.selection_status, spec)

    def _refresh_class_list(self) -> None:
        """List the classes of the chosen column as the table has them now, and take or give back the number keys."""
        column_name = self._usable_annotation_column
        is_creating = self._is_creating_annotation_column and self._usable_table_name is not None
        listed_choice = _CREATE_COLUMN_CHOICE if is_creating else column_name
        classes: list[AnnotationClass] | None = None
        unlisted_predictions: dict[str, int] = {}
        if is_creating:
            classes = []
        elif column_name is not None:
            classes, unlisted_predictions = self._read_listed_classes(column_name)

        self.class_list.set_classes(
            classes,
            unlisted_predictions=unlisted_predictions,
            new_column=listed_choice != self._listed_annotation_choice,
        )
        self._listed_annotation_choice = listed_choice
        # Without its rows and its header, the list would still take a space of the form.
        self.class_list.setVisible(classes is not None)

        labels_layer = self._annotation_controller.labels_layer
        if classes and labels_layer is not None:
            self.number_keys.enable(labels_layer)
        else:
            self.number_keys.disable()

    def _read_listed_classes(self, column_name: str) -> tuple[list[AnnotationClass], dict[str, int]]:
        """Return the classes to list with their counts, and the predictions of classes that are not in the list.

        The list has a row for each class of the annotations. The predictions keep
        the classes of the last training, so the two can differ. For example,
        after a training with CD8+, other and debris, the user removes "debris"
        and adds "unsure"::

            class     annotated     predicted     what the list shows
            CD8+      120           58,217        120 and 58,217
            other     200           331,402       200 and 331,402
            unsure    0             not a class   0 and 0
            debris    not a class   17,505        no row, but the line under the list

        "unsure" shows 0 predictions, and not an empty place: no object is
        predicted as it. That stays so until the classifier is trained with
        objects that have the class.

        When no object has a prediction at all, the predicted counts are `None`
        and the list has no Predictions column: zeros would look like a result.
        """
        sdata = self.selected_spatialdata
        table_name = self._usable_table_name
        assert sdata is not None and table_name is not None
        # Whole-table counts, since removing a class clears it in the whole table.
        # When the table has more regions, the tooltips also count the selected one.
        counts = count_annotation_classes(sdata, table_name, column_name)
        predicted_counts = count_predicted_classes(sdata, table_name, column_name)
        # A prediction column can also be empty: its predictions were cleared.
        has_predictions = any(predicted_counts.values())

        labels_name = self.selected_segmentation_name
        has_more_regions = labels_name is not None and len(self._table_regions()) > 1
        region_counts: dict[str, int] = {}
        region_predicted_counts: dict[str, int] = {}
        if has_more_regions:
            region_counts = count_annotation_classes(sdata, table_name, column_name, region=labels_name)
            region_predicted_counts = count_predicted_classes(sdata, table_name, column_name, region=labels_name)

        def tooltip(count: int, region_count: int) -> str:
            objects = "1 object" if count == 1 else f"{count:,} objects"
            return f"{objects} in the whole table, {region_count:,} in {labels_name}"

        _, colors = resolve_table_categorical_palette(
            table=get_table(sdata, table_name),
            column_name=column_name,
            categories=list(counts),
        )
        classes: list[AnnotationClass] = []
        for (class_name, count), color in zip(counts.items(), colors, strict=True):
            # 0 for a class that the predictions do not have, such as "unsure" in the docstring.
            predicted_count = predicted_counts.get(class_name, 0) if has_predictions else None
            count_tooltip = None
            predicted_count_tooltip = None
            if has_more_regions:
                count_tooltip = tooltip(count, region_counts[class_name])
            if has_more_regions and predicted_count is not None:
                region_text = tooltip(predicted_count, region_predicted_counts.get(class_name, 0))
                predicted_count_tooltip = f"{region_text}, annotated objects included"
            classes.append(
                AnnotationClass(
                    name=class_name,
                    color=color,
                    count=count,
                    count_tooltip=count_tooltip,
                    predicted_count=predicted_count,
                    predicted_count_tooltip=predicted_count_tooltip,
                )
            )

        unlisted_predictions: dict[str, int] = {}
        for class_name, count in predicted_counts.items():
            if class_name not in counts and count > 0:
                unlisted_predictions[class_name] = count
        return classes, unlisted_predictions

    def _update_annotation_controls(self) -> None:
        self.annotation_column_input.setEnabled(self._usable_table_name is not None)
        is_creating = self._is_creating_annotation_column and self._usable_table_name is not None
        self.new_column_name_label.setVisible(is_creating)
        self.new_column_name_input.setVisible(is_creating)

        active_class = self.class_list.active_class
        has_classes = active_class is not None
        self.picked_object_label.setVisible(has_classes)
        self.picked_object_value.setVisible(has_classes)
        self.class_action_row.setVisible(has_classes)
        self._update_picked_object()

        can_assign = has_classes and self._annotation_controller.can_annotate
        can_clear = can_assign and self._annotation_controller.current_class is not None
        self.apply_class_button.setEnabled(can_assign)
        self.clear_class_button.setEnabled(can_clear)
        self._set_tooltip(
            self.apply_class_button,
            self._annotation_action_tooltip(
                enabled=can_assign,
                ready_message=f'Give the picked object the class "{active_class}".',
                unavailable_message="Click an object of the table in the viewer before giving it a class.",
                shortcut_hint=_ASSIGN_CLASS_SHORTCUT,
            ),
        )
        self._set_tooltip(
            self.clear_class_button,
            self._annotation_action_tooltip(
                enabled=can_clear,
                ready_message="Clear the class of the picked object.",
                unavailable_message="Click an object that has a class before clearing it.",
                shortcut_hint=_CLEAR_CLASS_SHORTCUT,
            ),
        )

    def _update_picked_object(self) -> None:
        """Show the picked object and its class, such as "12 · CD8+"."""
        instance_id = self.selected_instance_id
        current_class = self._annotation_controller.current_class
        color = WIDGET_TEXT_COLOR
        if instance_id is None:
            text = "Click an object in the viewer"
            color = WIDGET_TEXT_MUTED_COLOR
        elif self._annotation_controller.missing_table_row_message is not None:
            text = f"{instance_id} · not in the table"
        elif current_class is None:
            text = f"{instance_id} · no class"
        else:
            text = f"{instance_id} · {current_class}"
        self.picked_object_value.setStyleSheet(f"color: {color};")
        self.picked_object_value.set_full_text(text)

    def _on_active_class_changed(self, class_name: str) -> None:
        del class_name
        self._update_annotation_controls()

    def _on_class_add_requested(self, class_name: str) -> None:
        if self._is_creating_annotation_column:
            self._create_annotation_column(class_name)
            return
        # No object has the class yet, so what the model learned still holds.
        self._edit_classes(AddClass(class_name), stale_reason=None)

    def _on_class_rename_requested(self, class_name: str, new_class_name: str) -> None:
        self._edit_classes(RenameClass(class_name, new_class_name), stale_reason="a class was renamed")

    def _on_class_remove_requested(self, class_name: str) -> None:
        sdata = self.selected_spatialdata
        table_name = self._usable_table_name
        column_name = self._usable_annotation_column
        if sdata is None or table_name is None or column_name is None:
            return
        try:
            self._validate_before_annotating()
            # Without the class, the edit below refuses and says why.
            count = count_annotation_classes(sdata, table_name, column_name).get(class_name, 0)
        except ValueError as error:
            self._set_annotation_feedback(str(error), kind="error")
            return
        has_more_regions = len(self._table_regions()) > 1
        if count > 0 and not confirm_remove_class(class_name, count, self, has_more_regions=has_more_regions):
            return
        self._edit_classes(
            RemoveClass(class_name),
            stale_reason="a class was removed" if count > 0 else None,
        )

    def _create_annotation_column(self, first_class: str) -> None:
        """Add the new column to the table with its first class, and choose it."""
        sdata = self.selected_spatialdata
        table_name = self._usable_table_name
        if sdata is None or table_name is None:
            return
        try:
            column_name = normalize_spatialdata_dataframe_column_name(
                self.new_column_name_input.text(), "New column name"
            )
            # The table can have predictions for this column already, or a column of
            # the user's own that a classifier would have to write over.
            validate_own_prediction_columns(get_table(sdata, table_name), table_name, column_name)
            state_change = create_annotation_column(sdata, table_name, column_name, first_class)
        except ValueError as error:
            self._set_annotation_feedback(str(error), kind="error")
            return

        self._is_creating_annotation_column = False
        self._selected_annotation_column = column_name
        self.new_column_name_input.clear()
        self._record_table_mutation(
            _annotation_change_paths(column_name, state_change),
            regions=self._table_regions(),
            # The Viewer now has a column more to color by.
            change_kind="created",
            source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
        )
        self._refresh_annotation_columns()
        self._bind_current_selection()

    def _edit_classes(self, edit: ClassEdit, *, stale_reason: str | None) -> None:
        """Change the classes of the chosen column, and show the result.

        When the edit is not possible, the feedback card says why and nothing
        changes. With `stale_reason`, the edit makes the model stale.
        """
        sdata = self.selected_spatialdata
        table_name = self._usable_table_name
        column_name = self._usable_annotation_column
        if sdata is None or table_name is None or column_name is None:
            return
        try:
            validate_classification_columns(sdata, table_name, column_name)
            state_change = edit_annotation_classes(sdata, table_name, column_name, edit)
        except ValueError as error:
            self._set_annotation_feedback(str(error), kind="error")
            return
        if not state_change.changed:
            return

        self._record_table_mutation(
            _annotation_change_paths(column_name, state_change),
            # The classes are those of the whole table.
            regions=self._table_regions(),
            change_kind="updated",
            source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
        )
        self._set_annotation_feedback("")
        self._refresh_class_list()
        self._refresh_layer_styling()
        if stale_reason is not None:
            self._mark_model_stale(stale_reason)
        self._update_selection_status()

    def _mark_model_stale(self, reason: str) -> None:
        """Mark the model stale, and train again when "Auto-train" is on.

        The caller calls `_update_selection_status()` afterwards. Both calls
        below report a new classifier status. The feedback card follows at
        once, but the other classifier controls, which are slow to refresh,
        wait for the caller.
        """
        with self._defer_classifier_control_updates():
            self._classifier_controller.mark_dirty(reason=reason)
            if self._auto_train_enabled:
                self._classifier_controller.schedule_retrain()

    def _table_regions(self) -> tuple[str, ...]:
        """Return all the labels elements the selected table annotates."""
        metadata = self.selected_table_metadata
        return () if metadata is None else metadata.regions

    def _annotation_action_tooltip(
        self,
        *,
        enabled: bool,
        ready_message: str,
        unavailable_message: str,
        shortcut_hint: str,
    ) -> str:
        message = ready_message if enabled else unavailable_message
        return f"{message} Shortcut: {shortcut_hint}."

    def _trigger_apply_class_shortcut(self) -> None:
        if not self.apply_class_button.isEnabled():
            return

        self._apply_current_class()

    def _trigger_clear_class_shortcut(self) -> None:
        if not self.clear_class_button.isEnabled():
            return

        self._clear_current_class()

    def _apply_current_class(self) -> None:
        class_name = self.class_list.active_class
        if class_name is None:
            return
        try:
            self._validate_before_annotating()
            warning_message = self._annotation_controller.apply_class(class_name)
        except ValueError as error:
            self._set_annotation_feedback(str(error), kind="error")
            return

        if warning_message is not None:
            self._set_annotation_feedback(warning_message, kind="warning")
            self._update_selection_status()
            return

        self._set_annotation_feedback(
            f'Assigned class "{class_name}" to {self._selected_instance_key_name()} {self.selected_instance_id}.',
            kind="success",
        )
        self._update_selection_status()

    def _validate_before_annotating(self) -> None:
        """Raise when the chosen column or its predictions became invalid since the widget bound them."""
        column_name = self._usable_annotation_column
        if self.selected_spatialdata is None or self._usable_table_name is None or column_name is None:
            return
        validate_classification_columns(self.selected_spatialdata, self._usable_table_name, column_name)

    def _clear_current_class(self) -> None:
        try:
            self._validate_before_annotating()
            warning_message = self._annotation_controller.clear_current_class()
        except ValueError as error:
            self._set_annotation_feedback(str(error), kind="error")
            return

        if warning_message is not None:
            self._set_annotation_feedback(warning_message, kind="warning")
            self._update_selection_status()
            return

        self._set_annotation_feedback(
            f"Cleared the class of {self._selected_instance_key_name()} {self.selected_instance_id}.",
            kind="success",
        )
        self._update_selection_status()

    def _set_annotation_feedback(self, message: str, *, kind: StatusCardKind = "success") -> None:
        if not message:
            self.annotation_feedback.setText("")
            self.annotation_feedback.setVisible(False)
            return

        title_by_kind = {
            "error": "Annotation Error",
            "warning": "Annotation Warning",
            "success": "Annotation Updated",
        }
        set_status_card(
            self.annotation_feedback,
            title=title_by_kind.get(kind, "Annotation"),
            lines=[message],
            kind=kind,
        )

    def _apply_status_card_spec(
        self,
        label: QLabel,
        spec: _ObjectClassificationStatusCardSpec | None,
    ) -> None:
        if spec is None:
            label.setText("")
            label.setToolTip("")
            label.setVisible(False)
            return

        set_status_card(
            label,
            title=spec.title,
            lines=list(spec.lines),
            kind=spec.kind,
            tooltip_message=spec.tooltip_message,
        )

    def _update_classifier_feedback(self) -> None:
        is_visible = (
            self.selected_spatialdata is not None
            and self.selected_segmentation_name is not None
            and self._usable_annotation_column is not None
            and self.selected_feature_key is not None
        )
        spec = build_object_classification_classifier_feedback_card_spec(
            is_visible=is_visible,
            message=self._classifier_controller.status_message,
            kind=self._classifier_controller.status_kind,
        )
        self._apply_status_card_spec(self.classifier_feedback, spec)

    def _selected_instance_key_name(self) -> str:
        instance_key_name = self._annotation_controller.selected_instance_key_name
        if instance_key_name is not None:
            return instance_key_name

        return "label value"

    def _update_color_by_controls(self) -> None:
        annotation_column = self._usable_annotation_column
        self.color_by_combo.setEnabled(annotation_column is not None)
        if self._table_binding_error is not None:
            tooltip = self._table_binding_error
        elif self._annotation_column_error is not None:
            tooltip = self._annotation_column_error
        elif annotation_column is None:
            tooltip = "Choose an annotation column before coloring the labels by it."
        else:
            tooltip = f'Color the labels by "{color_by_column(self.selected_color_by, annotation_column)}".'

        self._set_tooltip(self.color_by_combo, tooltip)

    def _update_classifier_controls(self) -> None:
        self.auto_train_checkbox.setEnabled(self._table_binding_error is None)
        self._update_auto_train_tooltip()
        can_configure_scope = (
            self.selected_spatialdata is not None
            and self.selected_segmentation_name is not None
            and self.selected_table_name is not None
            and self._table_binding_error is None
            and not self._classifier_controller.is_training
        )
        self.training_scope_combo.setEnabled(can_configure_scope)
        self.prediction_scope_combo.setEnabled(can_configure_scope)

        if (
            self.selected_spatialdata is None
            or self.selected_segmentation_name is None
            or self.selected_table_name is None
        ):
            training_scope_tooltip = (
                "Choose a labels element and annotation table before configuring classifier training scope."
            )
            prediction_scope_tooltip = (
                "Choose a labels element and annotation table before configuring classifier prediction scope."
            )
        elif self._table_binding_error is not None:
            training_scope_tooltip = self._table_binding_error
            prediction_scope_tooltip = self._table_binding_error
        elif self._classifier_controller.is_training:
            training_scope_tooltip = "A classifier training job is currently running."
            prediction_scope_tooltip = "A classifier training job is currently running."
        elif self.selected_training_scope == "all":
            training_scope_tooltip = (
                "Train on eligible labeled rows from all annotated labels elements in the selected table."
            )
            prediction_scope_tooltip = self._prediction_scope_tooltip()
        else:
            training_scope_tooltip = "Train only on eligible labeled rows from the selected labels element."
            prediction_scope_tooltip = self._prediction_scope_tooltip()

        self._set_tooltip(self.training_scope_combo, training_scope_tooltip)
        self._set_tooltip(self.prediction_scope_combo, prediction_scope_tooltip)
        classifier_preparation_summary = self._classifier_controller.describe_current_preparation()
        classifier_preparation_spec = build_object_classification_classifier_preparation_card_spec(
            selected_segmentation_name=self.selected_segmentation_name,
            selected_table_name=self.selected_table_name,
            selected_feature_key=self.selected_feature_key,
            table_binding_error=self._table_binding_error,
            summary=classifier_preparation_summary,
        )
        self._apply_status_card_spec(self.classifier_preparation_status, classifier_preparation_spec)

        can_retrain = (
            classifier_preparation_summary is not None
            and classifier_preparation_summary.eligible
            and not self._classifier_controller.is_training
        )
        self.retrain_button.setEnabled(can_retrain)
        can_export = self._classifier_controller.can_export_classifier
        self.export_classifier_button.setEnabled(can_export)

        if self.selected_spatialdata is None or self.selected_table_name is None:
            tooltip = "Choose a labels element and annotation table to enable classifier training."
        elif self._table_binding_error is not None:
            tooltip = self._table_binding_error
        elif self._annotation_column_error is not None:
            tooltip = self._annotation_column_error
        elif self._usable_annotation_column is None:
            tooltip = "Choose an annotation column before training the classifier."
        elif self.selected_feature_key is None:
            tooltip = "Choose a feature matrix before training the classifier."
        elif self._classifier_controller.is_training:
            tooltip = "A classifier training job is currently running."
        elif (
            classifier_preparation_summary is not None
            and classifier_preparation_summary.training_blocker_reason is not None
        ):
            tooltip = classifier_preparation_summary.training_blocker_reason
        elif self._classifier_controller.is_dirty:
            tooltip = "The classifier model is stale. Click Train classifier to refresh predictions."
        else:
            tooltip = (
                "Train the classifier using the current annotations and feature matrix, then write predictions "
                "for the selected prediction scope."
            )

        self._set_tooltip(self.retrain_button, tooltip)

        export_unavailable_reason = self._classifier_controller.classifier_export_unavailable_reason
        if can_export:
            export_tooltip = "Save the current fitted classifier and its feature schema to a joblib artifact."
        elif export_unavailable_reason:
            export_tooltip = export_unavailable_reason
        else:
            export_tooltip = "Train a classifier before exporting it."

        self._set_tooltip(self.export_classifier_button, export_tooltip)

    def _prediction_scope_tooltip(self) -> str:
        if self.selected_prediction_scope == "all":
            return (
                "Write predictions for all eligible rows in the selected table. In-scope rows with invalid "
                "features will be cleared."
            )

        return "Write predictions only for eligible rows from the selected labels element."

    def _on_selected_instance_changed(self, instance_id: int | None) -> None:
        del instance_id
        self._set_annotation_feedback("")
        self._update_selection_status_card()
        self._update_annotation_controls()

    def _on_annotation_changed(self, change: ObjectAnnotationChange) -> None:
        column_name = self._usable_annotation_column
        assert column_name is not None
        self._record_table_mutation(
            _annotation_change_paths(column_name, change.state_change),
            regions=() if self.selected_segmentation_name is None else (self.selected_segmentation_name,),
            # The column exists already, so the Viewer has no new column to color by.
            change_kind="updated",
            source=OBJECT_CLASSIFICATION_ANNOTATION_SOURCE,
        )
        self._refresh_class_list()
        self._refresh_annotated_object(change)
        self._mark_model_stale("the annotations changed")
        self._update_selection_status()

    def _on_classifier_table_state_changed(self, change: ClassifierTableStateChange) -> None:
        # Record every classifier-owned table mutation for persistence and
        # shared table-state notification. Prediction-specific labels-layer
        # styling is refreshed separately through
        # `_on_classifier_prediction_state_changed()`.
        self._record_table_mutation(
            change.paths,
            regions=change.regions,
            source=change.source,
        )
        # _record_table_mutation() synchronously publishes table_state_changed;
        # the shared handler refreshes persistence controls for this table.

    def _on_classifier_prediction_state_changed(self) -> None:
        # Prediction changes are the classifier-owned table changes that affect
        # labels-layer coloring/features, and the predicted counts of the classes.
        self._refresh_class_list()
        self._refresh_layer_styling()

    def _on_classifier_state_changed(self) -> None:
        self._update_classifier_feedback()
        if self._is_deferring_classifier_control_updates:
            return
        self._update_classifier_controls()

    @contextmanager
    def _defer_classifier_control_updates(self) -> Generator[None]:
        """Defer expensive classifier-control refreshes during annotation updates."""
        previous = self._is_deferring_classifier_control_updates
        self._is_deferring_classifier_control_updates = True
        try:
            yield
        finally:
            self._is_deferring_classifier_control_updates = previous

    def _retrain_classifier(self) -> None:
        if not self._classifier_controller.can_retrain:
            self._update_classifier_controls()
            return

        self._classifier_controller.mark_dirty(reason="the user requested classifier training")
        self._classifier_controller.retrain_now()
        self._update_selection_status()

    def _export_classifier(self) -> None:
        selected_path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export classifier",
            str(self._default_classifier_export_path()),
            "Spatiato classifier (*.spatiato-classifier.joblib);;Joblib files (*.joblib);;All files (*)",
        )
        if not selected_path:
            return

        path = self._normalize_classifier_export_path(Path(selected_path))
        try:
            bundle = self._classifier_controller.export_classifier(path)
        except Exception as error:  # noqa: BLE001 - this UI boundary must report every export failure, also a failed file write.
            self._set_classifier_export_feedback(str(error), error=True)
            self._update_classifier_controls()
            return

        self._set_classifier_export_feedback(
            f'Exported classifier with {bundle.n_features} feature columns to "{path}".',
            error=False,
        )
        self._update_classifier_controls()

    def _default_classifier_export_path(self) -> Path:
        # A table can have a classifier per annotation column.
        names = (
            self.selected_table_name or "classifier",
            self.selected_annotation_column or "annotations",
            self.selected_feature_key or "features",
        )
        stem = "_".join(_sanitize_export_stem(name) for name in names)
        return Path.cwd() / f"{stem}{DEFAULT_CLASSIFIER_EXPORT_SUFFIX}"

    def _normalize_classifier_export_path(self, path: Path) -> Path:
        if str(path).endswith(".joblib"):
            return path
        return path.with_name(f"{path.name}{DEFAULT_CLASSIFIER_EXPORT_SUFFIX}")

    def _set_classifier_export_feedback(self, message: str, *, error: bool) -> None:
        set_status_card(
            self.classifier_feedback,
            title="Classifier Export Error" if error else "Classifier Exported",
            lines=[message],
            kind="error" if error else "success",
        )

    def _refresh_layer_styling(self) -> None:
        if self._table_binding_error is not None:
            layer = self._annotation_controller.labels_layer
            if layer is not None:
                # The labels layer is already loaded. Replace any previous
                # table-backed colors with the shared neutral style because
                # the rejected table cannot provide trustworthy class values.
                apply_neutral_labels_style(layer)
            self._layer_styling_error = None
            self._update_warning_status_card()
            return

        try:
            self._viewer_styling_controller.refresh()
        except ClassStateError as error:
            self._layer_styling_error = str(error)
            self._update_warning_status_card()
            return

        self._layer_styling_error = None
        self._update_warning_status_card()

    def _refresh_annotated_object(self, change: ObjectAnnotationChange) -> None:
        """Refresh labels after one annotation, preferring row-scoped updates.

        To keep annotation responsive, try the narrowest safe viewer update
        before falling back to a full layer refresh:

        - colored by annotations: update the color and the feature row of the object
        - colored by predictions or confidence: update only its feature row
        - other modes or unsafe layer state: perform a full refresh
        """
        color_by = self._viewer_styling_controller.color_by
        if color_by == COLOR_BY_ANNOTATIONS:
            try:
                row_scoped_refresh_applied = self._viewer_styling_controller.refresh_annotated_object(change)
            except ClassStateError as error:
                self._layer_styling_error = str(error)
                self._update_warning_status_card()
                return
            if row_scoped_refresh_applied:
                self._layer_styling_error = None
                self._update_warning_status_card()
                return
            # Full refresh recovery for stale/missing feature state where the
            # edited label cannot be matched reliably for a row-scoped update.
            logger.warning(
                "Row-scoped annotation refresh was unavailable for instance "
                f"`{change.instance_id}`; falling back to full labels-layer styling refresh."
            )
            self._refresh_layer_styling()
            return

        if color_by in (COLOR_BY_PREDICTIONS, COLOR_BY_CONFIDENCE):
            # An annotation does not change these colors, only the object's
            # class in the layer features.
            feature_refresh_applied = self._viewer_styling_controller.refresh_annotated_object_features(change)
            if feature_refresh_applied:
                return
            logger.warning(
                "Row-scoped annotation feature refresh was unavailable for instance "
                f"`{change.instance_id}`; falling back to full labels-layer styling refresh."
            )
            self._refresh_layer_styling()
            return

        self._refresh_layer_styling()

    def _update_auto_train_tooltip(self) -> None:
        if self._table_binding_error is not None:
            tooltip = self._table_binding_error
        elif self._auto_train_enabled:
            tooltip = "Automatically train the classifier after each annotation."
        else:
            tooltip = "Keep predictions stale while annotating; click Train classifier to update predictions."

        self._set_tooltip(self.auto_train_checkbox, tooltip)

    def _record_table_mutation(
        self,
        paths: frozenset[TableComponentPath],
        *,
        regions: tuple[str, ...],
        change_kind: Literal["created", "updated", "removed", "rebuilt"] = "updated",
        source: str,
    ) -> None:
        if (
            self.selected_spatialdata is None
            or self.selected_table_name is None
            or self._table_binding_error is not None
        ):
            return

        self._app_state.record_table_mutation(
            TableStateChangedEvent(
                sdata=self.selected_spatialdata,
                table_name=self.selected_table_name,
                paths=paths,
                regions=regions,
                change_kind=change_kind,
                source=source,
            )
        )
        self.persistence_controls.clear_feedback()


def _annotation_change_paths(column_name: str, change: AnnotationStateChange) -> frozenset[TableComponentPath]:
    """Return the parts of the table that an edit of an annotation column changed."""
    pred_class_column = prediction_column(column_name)
    paths: set[TableComponentPath] = set()
    if change.annotation_changed:
        paths.add(TableComponentPath("obs", (column_name,)))
    if change.palette_changed:
        paths.add(TableComponentPath("uns", (f"{column_name}_colors",)))
    if change.prediction_changed:
        paths.add(TableComponentPath("obs", (pred_class_column,)))
    if change.prediction_confidence_changed:
        paths.add(TableComponentPath("obs", (prediction_confidence_column(pred_class_column),)))
    if change.prediction_palette_changed:
        paths.add(TableComponentPath("uns", (f"{pred_class_column}_colors",)))
    return frozenset(paths)


def _sanitize_export_stem(value: str) -> str:
    normalized = "".join(
        character if character.isascii() and (character.isalnum() or character in ("-", "_")) else "_"
        for character in value
    )
    return normalized.strip("_") or "classifier"

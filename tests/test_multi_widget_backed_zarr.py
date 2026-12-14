from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from harpy.table.canonical_centers import CANONICAL_OBSM_KEY
from matplotlib.colors import to_rgba
from napari.layers import Labels, Shapes
from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtWidgets import QCheckBox
from spatialdata import SpatialData, read_zarr

import spatiato.widgets.object_classification.controller as classifier_module
import spatiato.widgets.persistence.controls as persistence_controls_module
from spatiato._app_state import SPATIAL_QUERY_ANNOTATION_SOURCE, TableStateChangedEvent, get_or_create_app_state
from spatiato.core.feature_matrix_metadata import register_feature_matrix_metadata
from spatiato.core.object_classification.annotation import (
    USER_CLASS_COLORS_KEY,
    USER_CLASS_COLUMN,
)
from spatiato.core.persistence import TableComponentPath, persist_table_components
from spatiato.core.spatial_query import CanonicalCenterQueryResult
from spatiato.core.spatial_query.canonical_centers import (
    CANONICAL_CENTERS_PATHS,
    canonical_centers_status,
    compute_canonical_centers,
    read_canonical_centers_region,
)
from spatiato.core.table_matrix import read_matrix
from spatiato.viewer._styling import MISSING_CATEGORICAL_COLOR
from spatiato.widgets.annotation.models import AnnotationContext, ShapesAnnotationTarget
from spatiato.widgets.annotation.widget import AnnotationWidget
from spatiato.widgets.feature_extraction.controller import FeatureExtractionResult
from spatiato.widgets.feature_extraction.widget import FeatureExtractionWidget
from spatiato.widgets.object_classification.controller import CLASSIFIER_CONFIG_KEY
from spatiato.widgets.object_classification.widget import ObjectClassificationWidget
from spatiato.widgets.spatial_query.widget import SpatialQuery
from spatiato.widgets.viewer.widget import ViewerWidget


class _EventEmitter:
    def __init__(self) -> None:
        self._callbacks: list[Callable[[object], None]] = []

    def connect(self, callback: Callable[[object], None]) -> None:
        self._callbacks.append(callback)

    def disconnect(self, callback: Callable[[object], None]) -> None:
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def emit(self, value: object | None = None) -> None:
        event = SimpleNamespace(value=value)
        for callback in tuple(self._callbacks):
            callback(event)


class _Selection:
    def __init__(self) -> None:
        self.active: object | None = None

    def select_only(self, layer: object) -> None:
        self.active = layer


class _Layers(list):
    def __init__(self) -> None:
        super().__init__()
        self.selection = _Selection()
        self.events = SimpleNamespace(
            inserted=_EventEmitter(),
            removed=_EventEmitter(),
            reordered=_EventEmitter(),
        )

    def insert(self, index: int, layer: object) -> None:
        # Napari's layer list emits `inserted`; `list.insert` emits nothing.
        super().insert(index, layer)
        self.events.inserted.emit(layer)

    def remove(self, layer: object) -> None:
        super().remove(layer)
        self.events.removed.emit(layer)


class _Viewer:
    def __init__(self) -> None:
        self.layers = _Layers()

    def add_layer(self, layer: object) -> object:
        self.layers.append(layer)
        self.layers.events.inserted.emit(layer)
        return layer


class _ActiveLayerSelection:
    """A selection that reports a change of the active layer, as napari's does."""

    def __init__(self) -> None:
        self.events = SimpleNamespace(active=_EventEmitter())
        self._active: object | None = None

    @property
    def active(self) -> object | None:
        return self._active

    @active.setter
    def active(self, layer: object | None) -> None:
        # napari reports only a change: making the active layer active again sends nothing.
        if layer is self._active:
            return
        self._active = layer
        self.events.active.emit(layer)

    def select_only(self, layer: object) -> None:
        self.active = layer


class _NapariLikeLayers(_Layers):
    """A layer list that, as napari's, makes an inserted layer active and reports active-layer changes."""

    def __init__(self) -> None:
        super().__init__()
        self.selection = _ActiveLayerSelection()

    def insert(self, index: int, layer: object) -> None:
        super().insert(index, layer)
        self.selection.active = layer


class _NapariLikeViewer(_Viewer):
    """A viewer that, as napari does, makes a newly added layer active and reports active-layer changes.

    Shapes Annotation learns which layer is active only from
    `layers.selection.events.active`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = _NapariLikeLayers()

    def add_layer(self, layer: object) -> object:
        super().add_layer(layer)
        self.layers.selection.active = layer
        return layer


class _DeferredWorker(QObject):
    returned = Signal(object)
    errored = Signal(object)
    finished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.started = False
        self.quit_called = False

    def start(self) -> None:
        self.started = True

    def quit(self) -> None:
        self.quit_called = True


def _annotation_context(sdata: SpatialData) -> AnnotationContext:
    return AnnotationContext(
        sdata=sdata,
        coordinate_system="global",
        shapes_target=ShapesAnnotationTarget.edit_existing("blobs_circles"),
        has_unsaved_shapes_changes=False,
    )


def _select_spatial_query_labels(widget: SpatialQuery) -> None:
    index = widget.labels_combo.findData("blobs_labels")
    assert index >= 0
    widget.labels_combo.setCurrentIndex(index)
    assert widget.selected_table_name == "table"


def _select_object_classification_labels(widget: ObjectClassificationWidget) -> None:
    assert widget.segmentation_combo.count() > 0
    widget.segmentation_combo.setCurrentIndex(0)
    assert widget.selected_segmentation_name == "blobs_labels"
    assert widget.selected_table_name == "table"


def _configure_feature_extraction(widget: FeatureExtractionWidget, *, feature_key: str = "features") -> None:
    widget._coordinate_system_checkboxes["global"].setChecked(True)
    card = widget._triplet_card_widgets_by_coordinate_system["global"]
    card.segmentation_combo.setCurrentIndex(0)
    feature_checkbox = widget.findChild(QCheckBox, "feature_checkbox_area")
    assert feature_checkbox is not None
    feature_checkbox.setChecked(True)
    widget.output_key_line_edit.setText(feature_key)
    assert widget.selected_table_name == "table"
    assert widget.calculate_button.isEnabled()


def _install_canonical_centers(sdata: SpatialData) -> None:
    """Have harpy calculate the table's canonical centers; for backed SpatialData it also writes them."""
    if canonical_centers_status(sdata, table_name="table").state != "valid":
        compute_canonical_centers(sdata, table_name="table")


def _canonical_query_result(sdata: SpatialData) -> CanonicalCenterQueryResult:
    _install_canonical_centers(sdata)
    region = read_canonical_centers_region(sdata, table_name="table", labels_name="blobs_labels")
    return CanonicalCenterQueryResult(
        canonical_centers=region,
        matched_instance_ids=np.sort(region.instance_ids)[:2],
    )


def _table_event(
    sdata: SpatialData,
    *,
    paths: frozenset[TableComponentPath],
    source: str,
    change_kind: str = "updated",
) -> TableStateChangedEvent:
    return TableStateChangedEvent(
        sdata=sdata,
        table_name="table",
        paths=paths,
        regions=("blobs_labels",),
        change_kind=change_kind,
        source=source,
    )


def _assert_color(layer: Labels, value: int, expected: str) -> None:
    assert np.allclose(
        layer.colormap.map(value),
        np.asarray(to_rgba(expected), dtype=np.float32),
    )


def _dense_array(value: object) -> np.ndarray:
    # `read_matrix(...)` loads any table matrix, lazy, backed or in memory, as
    # NumPy or SciPy; a sparse result is then made dense.
    matrix = read_matrix(value)
    toarray = getattr(matrix, "toarray", None)
    return np.asarray(toarray() if callable(toarray) else matrix)


def test_mixed_table_mutations_share_dirty_controls_and_round_trip_declared_components(
    qtbot,
    backed_sdata_blobs: SpatialData,
) -> None:
    """One shared write persists mixed producer state and cleans every bound control."""
    viewer = _Viewer()
    app_state = get_or_create_app_state(viewer)
    app_state.set_sdata(backed_sdata_blobs)
    spatial_query = SpatialQuery(viewer)
    object_classification = ObjectClassificationWidget(viewer)
    qtbot.addWidget(spatial_query)
    qtbot.addWidget(object_classification)
    spatial_query.apply_annotation_context(_annotation_context(backed_sdata_blobs))
    _select_spatial_query_labels(spatial_query)
    _select_object_classification_labels(object_classification)

    table = backed_sdata_blobs.tables["table"]
    original_x = _dense_array(table.X).copy()
    original_var = table.var.copy(deep=True)
    original_features = np.asarray(table.obsm["features_1"]).copy()

    # These untracked local values prove component persistence does not fall
    # back to rewriting unrelated obsm/uns state.
    table.obsm["untracked_local"] = np.full((table.n_obs, 1), 99.0)
    table.uns["untracked_local"] = {"value": 99}

    # harpy writes canonical centers itself, so they are a persisted change and
    # no part of the shared Write below.
    _install_canonical_centers(backed_sdata_blobs)
    app_state.record_persisted_table_change(
        _table_event(
            backed_sdata_blobs,
            paths=CANONICAL_CENTERS_PATHS,
            source="spatial_query_canonical_centers",
            change_kind="created",
        )
    )
    assert not app_state.is_table_dirty(backed_sdata_blobs, "table")

    table.obs[USER_CLASS_COLUMN] = pd.Categorical(
        [1 if index % 2 == 0 else pd.NA for index in range(table.n_obs)],
        categories=[1],
    )
    table.uns[USER_CLASS_COLORS_KEY] = ["#ff0000"]
    app_state.record_table_mutation(
        _table_event(
            backed_sdata_blobs,
            paths=frozenset(
                {
                    TableComponentPath("obs", (USER_CLASS_COLUMN,)),
                    TableComponentPath("uns", (USER_CLASS_COLORS_KEY,)),
                }
            ),
            source=SPATIAL_QUERY_ANNOTATION_SOURCE,
            change_kind="created",
        )
    )

    table.uns[CLASSIFIER_CONFIG_KEY] = {"status": "stale", "reason": "integration test"}
    app_state.record_table_mutation(
        _table_event(
            backed_sdata_blobs,
            paths=frozenset({TableComponentPath("uns", (CLASSIFIER_CONFIG_KEY,))}),
            source="object_classification_classifier",
            change_kind="created",
        )
    )

    assert spatial_query.persistence_controls.write_button.isEnabled()
    assert object_classification.persistence_controls.write_button.isEnabled()

    assert spatial_query.persistence_controls.write_table_state()

    assert not spatial_query.persistence_controls.write_button.isEnabled()
    assert not object_classification.persistence_controls.write_button.isEnabled()
    assert not app_state.is_table_dirty(backed_sdata_blobs, "table")

    reopened = read_zarr(backed_sdata_blobs.path)
    reopened_table = reopened.tables["table"]
    assert CANONICAL_OBSM_KEY in reopened_table.obsm
    assert USER_CLASS_COLUMN in reopened_table.obs
    assert reopened_table.uns[USER_CLASS_COLORS_KEY] == ["#ff0000"]
    assert reopened_table.uns[CLASSIFIER_CONFIG_KEY] == {
        "status": "stale",
        "reason": "integration test",
    }
    assert "untracked_local" not in reopened_table.obsm
    assert "untracked_local" not in reopened_table.uns
    np.testing.assert_array_equal(_dense_array(reopened_table.X), original_x)
    pd.testing.assert_frame_equal(reopened_table.var, original_var)
    np.testing.assert_array_equal(np.asarray(reopened_table.obsm["features_1"]), original_features)


def test_feature_acknowledgement_preserves_other_and_newer_dirty_components(
    qtbot,
    backed_sdata_blobs: SpatialData,
) -> None:
    """A persisted Feature Extraction acknowledgement cannot clean another producer or a newer token."""
    viewer = _Viewer()
    app_state = get_or_create_app_state(viewer)
    app_state.set_sdata(backed_sdata_blobs)
    spatial_query = SpatialQuery(viewer)
    object_classification = ObjectClassificationWidget(viewer)
    qtbot.addWidget(spatial_query)
    qtbot.addWidget(object_classification)
    spatial_query.apply_annotation_context(_annotation_context(backed_sdata_blobs))
    _select_spatial_query_labels(spatial_query)
    _select_object_classification_labels(object_classification)

    table = backed_sdata_blobs.tables["table"]
    annotation_event = _table_event(
        backed_sdata_blobs,
        paths=frozenset({TableComponentPath("obs", ("review_state",))}),
        source=SPATIAL_QUERY_ANNOTATION_SOURCE,
        change_kind="created",
    )
    table.obs["review_state"] = pd.Categorical(["kept"] * table.n_obs)
    app_state.record_table_mutation(annotation_event)

    feature_paths = frozenset(
        {
            TableComponentPath("obsm", ("features_1",)),
            TableComponentPath("uns", ("feature_matrices", "features_1")),
        }
    )
    feature_event = _table_event(
        backed_sdata_blobs,
        paths=feature_paths,
        source="feature_extraction",
    )
    table.uns.setdefault("feature_matrices", {})["features_1"] = {
        "feature_columns": ["a", "b", "c", "d"],
    }
    app_state.record_table_mutation(feature_event)
    captured = app_state.snapshot_table_dirty_state(backed_sdata_blobs, "table")
    persist_table_components(
        backed_sdata_blobs,
        table_name="table",
        paths=feature_paths,
    )
    app_state.record_persisted_table_change(feature_event, captured)

    assert app_state.snapshot_table_dirty_state(backed_sdata_blobs, "table").paths == annotation_event.paths
    assert spatial_query.persistence_controls.write_button.isEnabled()
    assert object_classification.persistence_controls.write_button.isEnabled()

    app_state.record_table_mutation(feature_event)
    stale_snapshot = app_state.snapshot_table_dirty_state(backed_sdata_blobs, "table")
    table.obsm["features_1"] = np.full_like(np.asarray(table.obsm["features_1"]), 7.0)
    app_state.record_table_mutation(feature_event)
    persist_table_components(
        backed_sdata_blobs,
        table_name="table",
        paths=feature_paths,
    )
    app_state.record_persisted_table_change(feature_event, stale_snapshot)

    remaining_paths = app_state.snapshot_table_dirty_state(backed_sdata_blobs, "table").paths
    assert annotation_event.paths <= remaining_paths
    assert feature_paths <= remaining_paths

    assert object_classification.persistence_controls.write_table_state()
    assert not spatial_query.persistence_controls.write_button.isEnabled()
    assert not object_classification.persistence_controls.write_button.isEnabled()


def test_shared_reload_is_guarded_then_adopted_once_by_all_bound_workflows(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    """A reload waits for Feature Extraction's job, then prepares every workflow once and publishes one ``reloaded`` event."""
    viewer = _Viewer()
    app_state = get_or_create_app_state(viewer)
    app_state.set_sdata(backed_sdata_blobs)
    spatial_query = SpatialQuery(viewer)
    object_classification = ObjectClassificationWidget(viewer)
    feature_extraction = FeatureExtractionWidget(viewer)
    qtbot.addWidget(spatial_query)
    qtbot.addWidget(object_classification)
    qtbot.addWidget(feature_extraction)
    spatial_query.apply_annotation_context(_annotation_context(backed_sdata_blobs))
    _select_spatial_query_labels(spatial_query)
    _select_object_classification_labels(object_classification)
    _configure_feature_extraction(feature_extraction, feature_key="features_1")

    # Give Spatial Query an accepted Run, so the test can check that a refused
    # reload keeps it and an accepted reload invalidates it. The stubbed
    # controller accepts without starting a worker, so the Run stays attached.
    # Start it before Feature Extraction's job: while that job keeps the table
    # busy, Spatial Query's Run button is disabled.
    spatial_query.new_column_edit.setText("late_annotation")
    spatial_query.annotation_value_edit.setText("tumor")
    monkeypatch.setattr(
        spatial_query._controller,
        "start_spatial_query",
        lambda *args, **kwargs: True,
    )
    qtbot.mouseClick(spatial_query.run_button, Qt.MouseButton.LeftButton)
    assert spatial_query._active_run_intent is not None

    worker = _DeferredWorker()
    monkeypatch.setattr(
        feature_extraction._feature_extraction_controller,
        "_create_feature_extraction_worker",
        lambda _job: worker,
    )
    monkeypatch.setattr(feature_extraction, "_confirm_regional_update", lambda *_args: True)
    monkeypatch.setattr(feature_extraction, "_confirm_full_replacement", lambda *_args: True)
    feature_extraction.calculate_button.click()
    assert worker.started
    assert not spatial_query.run_button.isEnabled()

    freeze_calls: list[str] = []
    real_freeze = object_classification._classifier_controller.freeze_for_reload

    def record_freeze() -> None:
        freeze_calls.append("freeze")
        real_freeze()

    monkeypatch.setattr(
        object_classification._classifier_controller,
        "freeze_for_reload",
        record_freeze,
    )

    table = backed_sdata_blobs.tables["table"]
    # harpy writes canonical centers to the store, so the reload keeps them.
    _install_canonical_centers(backed_sdata_blobs)
    table.obs["temporary_annotation"] = pd.Categorical(["temporary"] * table.n_obs)
    del table.obsm["features_1"]
    dirty_event = _table_event(
        backed_sdata_blobs,
        paths=frozenset(
            {
                TableComponentPath("obs", ("temporary_annotation",)),
                TableComponentPath("obsm", ("features_1",)),
            }
        ),
        source="integration_test",
    )
    app_state.record_table_mutation(dirty_event)
    monkeypatch.setattr(
        spatial_query.persistence_controls,
        "_prompt_dirty_reload_decision",
        lambda: persistence_controls_module._DirtyReloadDecision.RELOAD_DISCARD,
    )
    reload_events: list[TableStateChangedEvent] = []
    app_state.table_state_changed.connect(
        lambda event: reload_events.append(event) if event.change_kind == "reloaded" else None
    )

    # Feature Extraction's job is still writing (its `_DeferredWorker` has not
    # finished), so the table is busy: Reload is disabled, the click does
    # nothing, and no workflow has invalidated its work.
    assert not spatial_query.persistence_controls.reload_button.isEnabled()
    spatial_query.persistence_controls.reload_button.click()

    assert reload_events == []
    assert spatial_query._active_run_intent is not None
    assert freeze_calls == []
    assert CANONICAL_OBSM_KEY in table.obsm
    assert "temporary_annotation" in table.obs
    assert "features_1" not in table.obsm

    worker.finished.emit()
    spatial_query.persistence_controls.reload_button.click()

    assert len(reload_events) == 1
    assert spatial_query._active_run_intent is None
    assert freeze_calls == ["freeze"]
    assert CANONICAL_OBSM_KEY in table.obsm
    assert "temporary_annotation" not in table.obs
    assert "features_1" in table.obsm
    assert spatial_query.centers_status is not None
    assert spatial_query.centers_status.state == "valid"
    assert object_classification.selected_table_name == "table"
    assert feature_extraction.selected_table_name == "table"
    assert feature_extraction.selected_feature_key == "features_1"
    assert not app_state.is_table_dirty(backed_sdata_blobs, "table")
    labels_layer = app_state.viewer_adapter.get_loaded_primary_labels_layer(
        backed_sdata_blobs,
        "blobs_labels",
        "global",
    )
    assert labels_layer is not None
    _assert_color(labels_layer, 1, MISSING_CATEGORICAL_COLOR)


def test_later_object_classification_styling_wins_on_shared_primary_labels_layer(
    qtbot,
    backed_sdata_blobs: SpatialData,
) -> None:
    """The latest explicit workflow styling action owns the shared primary Labels presentation."""
    table = backed_sdata_blobs.tables["table"]
    table.obs["spatial_annotation"] = pd.Categorical(
        ["region"] * table.n_obs,
        categories=["region"],
    )
    table.uns["spatial_annotation_colors"] = ["#0000ff"]
    table.obs[USER_CLASS_COLUMN] = pd.Categorical(
        [1] * table.n_obs,
        categories=[1],
    )
    table.uns[USER_CLASS_COLORS_KEY] = ["#ff0000"]

    viewer = _Viewer()
    app_state = get_or_create_app_state(viewer)
    app_state.set_sdata(backed_sdata_blobs)
    object_classification = ObjectClassificationWidget(viewer)
    spatial_query = SpatialQuery(viewer)
    qtbot.addWidget(object_classification)
    qtbot.addWidget(spatial_query)
    _select_object_classification_labels(object_classification)
    spatial_query.apply_annotation_context(_annotation_context(backed_sdata_blobs))
    _select_spatial_query_labels(spatial_query)
    spatial_query.column_mode_combo.setCurrentIndex(spatial_query.column_mode_combo.findData("existing"))
    spatial_query.existing_column_combo.setCurrentIndex(
        spatial_query.existing_column_combo.findData("spatial_annotation")
    )

    labels_layer = app_state.viewer_adapter.get_loaded_primary_labels_layer(
        backed_sdata_blobs,
        "blobs_labels",
        "global",
    )
    assert labels_layer is not None
    assert len([layer for layer in viewer.layers if isinstance(layer, Labels)]) == 1
    _assert_color(labels_layer, 1, "#0000ff")

    # This is the widget callback used after accepted classifier prediction
    # state changes; its selected Color-by mode deliberately restyles the same
    # primary layer and therefore becomes the visible owner.
    object_classification._on_classifier_prediction_state_changed()

    _assert_color(labels_layer, 1, "#ff0000")


def test_spatialdata_replacement_ignores_late_query_classifier_and_feature_callbacks(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    backed_sdata_blobs: SpatialData,
    sdata_blobs: SpatialData,
) -> None:
    """Old-session work may finish only against its captured store and cannot publish into the replacement."""
    replacement_path = tmp_path / "replacement.zarr"
    sdata_blobs.write(replacement_path)
    replacement = read_zarr(replacement_path)
    old_table = backed_sdata_blobs.tables["table"]
    register_feature_matrix_metadata(
        old_table,
        "features_1",
        feature_columns=["a", "b", "c", "d"],
    )
    instance_ids = old_table.obs["instance_id"].to_numpy(dtype=np.int64)
    old_table.obs[USER_CLASS_COLUMN] = pd.Categorical(
        [
            1 if int(instance_id) in {1, 2} else 2 if int(instance_id) in {24, 25} else pd.NA
            for instance_id in instance_ids
        ],
        categories=[1, 2],
    )

    viewer = _Viewer()
    app_state = get_or_create_app_state(viewer)
    app_state.set_sdata(backed_sdata_blobs)
    viewer_widget = ViewerWidget(viewer)
    spatial_query = SpatialQuery(viewer)
    object_classification = ObjectClassificationWidget(viewer)
    feature_extraction = FeatureExtractionWidget(viewer)
    qtbot.addWidget(viewer_widget)
    qtbot.addWidget(spatial_query)
    qtbot.addWidget(object_classification)
    qtbot.addWidget(feature_extraction)
    spatial_query.apply_annotation_context(_annotation_context(backed_sdata_blobs))
    _select_spatial_query_labels(spatial_query)
    _select_object_classification_labels(object_classification)
    old_query_result = _canonical_query_result(backed_sdata_blobs)
    spatial_query.new_column_edit.setText("late_annotation")
    spatial_query.annotation_value_edit.setText("late")
    monkeypatch.setattr(
        spatial_query._controller,
        "start_spatial_query",
        lambda *args, **kwargs: True,
    )
    qtbot.mouseClick(spatial_query.run_button, Qt.MouseButton.LeftButton)
    assert spatial_query._active_run_intent is not None

    classifier_worker = _DeferredWorker()
    classifier_jobs: list[object] = []

    def create_classifier_worker(job: object) -> _DeferredWorker:
        classifier_jobs.append(job)
        return classifier_worker

    monkeypatch.setattr(
        object_classification._classifier_controller,
        "_create_training_worker",
        create_classifier_worker,
    )
    object_classification.retrain_button.click()
    assert len(classifier_jobs) == 1
    assert classifier_worker.started

    _configure_feature_extraction(feature_extraction, feature_key="late_features")
    worker = _DeferredWorker()
    feature_jobs: list[object] = []

    def create_feature_worker(job: object) -> _DeferredWorker:
        feature_jobs.append(job)
        return worker

    monkeypatch.setattr(
        feature_extraction._feature_extraction_controller,
        "_create_feature_extraction_worker",
        create_feature_worker,
    )
    feature_extraction.calculate_button.click()
    assert len(feature_jobs) == 1
    job_id = feature_jobs[0].job_id

    app_state.set_sdata(replacement, discard_current=True)
    table_events: list[TableStateChangedEvent] = []
    app_state.table_state_changed.connect(table_events.append)

    old_table.obsm["late_features"] = np.ones((old_table.n_obs, 1), dtype=np.float64)
    persist_table_components(
        backed_sdata_blobs,
        table_name="table",
        paths=frozenset({TableComponentPath("obsm", ("late_features",))}),
    )
    worker.returned.emit(
        FeatureExtractionResult(
            job_id=job_id,
            labels_names=("blobs_labels",),
            table_name="table",
            feature_key="late_features",
            regions=("blobs_labels",),
            change_kind="created",
        )
    )
    worker.finished.emit()
    spatial_query._on_query_ready(old_query_result)
    classifier_job = classifier_jobs[0]
    classifier_worker.returned.emit(
        classifier_module.ClassifierTrainingResult(
            training_timestamp="2026-07-28T12:00:00+00:00",
            predicted_row_positions=classifier_job.prediction_scope.table_row_positions,
            pred_classes=np.ones(
                classifier_job.prediction_scope.table_row_positions.shape,
                dtype=np.int64,
            ),
            pred_confidences=np.full(
                classifier_job.prediction_scope.table_row_positions.shape,
                0.9,
                dtype=np.float64,
            ),
            n_training_labels=classifier_job.summary.labeled_count,
            class_labels_seen=classifier_job.summary.class_labels,
        )
    )
    classifier_worker.finished.emit()

    assert table_events == []
    assert app_state.sdata is replacement
    assert "late_features" not in replacement.tables["table"].obsm
    assert "late_annotation" not in replacement.tables["table"].obs
    assert classifier_module.PRED_CLASS_COLUMN not in replacement.tables["table"].obs
    assert classifier_module.PRED_CONFIDENCE_COLUMN not in replacement.tables["table"].obs
    assert "late_features" in read_zarr(backed_sdata_blobs.path).tables["table"].obsm


def _show_viewer_and_annotation(
    qtbot,
    sdata: SpatialData,
) -> tuple[_NapariLikeViewer, ViewerWidget, AnnotationWidget]:
    """Show `sdata` in a Viewer widget and an Annotation widget that share one napari-like viewer."""
    viewer = _NapariLikeViewer()
    get_or_create_app_state(viewer).set_sdata(sdata)
    viewer_widget = ViewerWidget(viewer)
    qtbot.addWidget(viewer_widget)
    annotation_widget = AnnotationWidget(viewer)
    qtbot.addWidget(annotation_widget)
    return viewer, viewer_widget, annotation_widget


def _edit_shapes_in_annotation(annotation_widget: AnnotationWidget, shapes_name: str) -> Shapes:
    """Pick `shapes_name` in Shapes Annotation, which loads its primary layer, and return that layer."""
    combo = annotation_widget.shapes_combo
    combo.setCurrentIndex(combo.findText(shapes_name))
    layer = annotation_widget.shapes_annotation._annotation_layer
    assert isinstance(layer, Shapes)
    return layer


def _shapes_card(viewer_widget: ViewerWidget, shapes_name: str):
    return next(card for card in viewer_widget.shape_cards if card.shapes_name == shapes_name)


def test_shapes_annotation_reload_shows_no_membership_error_in_the_viewer(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    """A reload swaps the primary layer; the Viewer must never see the old and the new layer at once."""
    _viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    previous_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    assert _shapes_card(viewer_widget, "blobs_polygons").primary_row.binding.layer is previous_layer
    # A membership error from two primary layers would be cleared again by the
    # next valid snapshot, and the reload rebuilds the cards, so record every
    # status card the Viewer widget shows during the reload.
    feedback_titles: list[str | None] = []
    set_action_feedback = viewer_widget._set_action_feedback

    def record_feedback(*args: object, **kwargs: object) -> None:
        feedback_titles.append(kwargs.get("title"))
        set_action_feedback(*args, **kwargs)

    monkeypatch.setattr(viewer_widget, "_set_action_feedback", record_feedback)

    shapes_annotation.reload_shapes_button.click()

    reloaded_layer = shapes_annotation._annotation_layer
    assert isinstance(reloaded_layer, Shapes)
    assert reloaded_layer is not previous_layer
    assert "Shapes Membership Error" not in feedback_titles
    card = _shapes_card(viewer_widget, "blobs_polygons")
    assert card.membership_warning_label.isHidden()
    assert card.primary_row.binding.layer is reloaded_layer


@pytest.mark.parametrize("accept", [False, True], ids=["cancel", "accept"])
def test_load_in_viewer_asks_shapes_annotation_before_switching_from_unsaved_edits(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
    accept: bool,
) -> None:
    """The Viewer's "Load in viewer" asks Shapes Annotation before it discards unsaved edits of another element.

    The situation:

    1. Shapes Annotation edits one shapes element and has unsaved changes.
    2. In the Viewer widget, "Load in viewer" on the card of a different shapes
       element loads that element's primary layer.
    3. napari makes the newly loaded layer the active one.
    4. Shapes Annotation follows the active primary shapes layer: it switches its
       target to that element (`_maybe_adopt_active_shapes_layer(...)`), which
       discards the current session and its unsaved edits.

    So Shapes Annotation must ask before it switches. The test checks that:

    - it asks exactly once, although the Viewer widget then activates the layer
      that napari already made active;
    - cancelling keeps the unsaved edits, the target and the active layer;
    - accepting switches the target to the loaded element.
    """
    # Shapes Annotation adopts only primary layers rendered as `Shapes`, so the
    # point-radius `blobs_circles` would not ask: load a copy of the polygons.
    backed_sdata_blobs.shapes["other_polygons"] = backed_sdata_blobs.shapes["blobs_polygons"].copy()
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    edited_layer.add_polygons(np.asarray([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]]))
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
    discard_reasons: list[str] = []

    def answer_discard(*, reason: str) -> bool:
        discard_reasons.append(reason)
        return accept

    monkeypatch.setattr(shapes_annotation, "_confirm_discard_annotation_layer", answer_discard)

    _shapes_card(viewer_widget, "other_polygons").primary_load_button.click()
    # After a cancel, Shapes Annotation makes its own layer active again on the
    # next event-loop turn.
    qtbot.wait(10)

    assert discard_reasons == ["shapes_target"]
    other_layer = _shapes_card(viewer_widget, "other_polygons").primary_row.binding.layer
    assert other_layer in viewer.layers
    if accept:
        assert shapes_annotation._annotation_layer is other_layer
        assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing(
            "other_polygons"
        )
        assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    else:
        assert shapes_annotation._annotation_layer is edited_layer
        assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing(
            "blobs_polygons"
        )
        assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
        assert viewer.layers.selection.active is edited_layer


def _record_discard_questions(
    monkeypatch: pytest.MonkeyPatch,
    annotation_widget: AnnotationWidget,
    *,
    accept: bool,
) -> list[str]:
    """Answer Shapes Annotation's discard questions with `accept`, and return the reason of each one."""
    discard_reasons: list[str] = []

    def answer_discard(*, reason: str) -> bool:
        discard_reasons.append(reason)
        return accept

    monkeypatch.setattr(annotation_widget.shapes_annotation, "_confirm_discard_annotation_layer", answer_discard)
    return discard_reasons


@pytest.mark.parametrize("accept", [False, True], ids=["cancel", "accept"])
def test_removing_the_edited_primary_shapes_layer_asks_before_discarding_unsaved_edits(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
    accept: bool,
) -> None:
    """The primary row's remove button asks Shapes Annotation before it removes a layer with unsaved edits.

    Removing the layer that Shapes Annotation edits ends its edit session, and
    unsaved edits are lost. The test checks that:

    - the remove button asks exactly once, with the "remove_layer" reason;
    - cancelling keeps the layer, its row, the edits and the target, and the
      Viewer shows nothing;
    - accepting removes the layer, after which Shapes Annotation has no unsaved
      edits, its target is create-new, and loading the element again opens a
      new edit session.

    Those last checks also hold without the question, since a removal from
    napari's layer list cleans up the same way: the recorded question is what
    guards it.
    """
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    edited_layer.add_polygons(np.asarray([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]]))
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
    discard_reasons = _record_discard_questions(monkeypatch, annotation_widget, accept=accept)
    row = _shapes_card(viewer_widget, "blobs_polygons").primary_row
    feedback = viewer_widget.global_action_feedback_label.text()

    row.remove_button.click()

    assert discard_reasons == ["remove_layer"]
    card = _shapes_card(viewer_widget, "blobs_polygons")
    if not accept:
        assert edited_layer in viewer.layers
        assert card.primary_row is row
        assert shapes_annotation._annotation_layer is edited_layer
        assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing(
            "blobs_polygons"
        )
        assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
        assert viewer_widget.global_action_feedback_label.text() == feedback
        return

    assert edited_layer not in viewer.layers
    assert card.primary_row is None
    assert "Shapes Layer Removed" in viewer_widget.global_action_feedback_label.text()
    assert shapes_annotation._annotation_layer is None
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.create_new()
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False

    # Loading the element again opens a new edit session on its new layer.
    card.primary_load_button.click()

    loaded_layer = card.primary_row.binding.layer
    assert loaded_layer is not edited_layer
    assert shapes_annotation._annotation_layer is loaded_layer
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing("blobs_polygons")
    assert discard_reasons == ["remove_layer"]


def test_removing_the_edited_primary_shapes_layer_without_unsaved_edits_asks_nothing(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    # A question would be cancelled, and the layer kept.
    discard_reasons = _record_discard_questions(monkeypatch, annotation_widget, accept=False)

    _shapes_card(viewer_widget, "blobs_polygons").primary_row.remove_button.click()

    assert discard_reasons == []
    assert edited_layer not in viewer.layers
    assert shapes_annotation._annotation_layer is None
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.create_new()


def test_removing_another_primary_shapes_layer_keeps_unsaved_edits_without_asking(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    edited_layer.add_polygons(np.asarray([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]]))
    discard_reasons = _record_discard_questions(monkeypatch, annotation_widget, accept=False)
    # The point-radius `blobs_circles` is loaded as a `Points` layer, which Shapes
    # Annotation does not adopt, so loading it while edits are unsaved asks
    # nothing either. An element rendered as `Shapes` would ask to switch first.
    circles_card = _shapes_card(viewer_widget, "blobs_circles")
    circles_card.primary_load_button.click()
    circles_layer = circles_card.primary_row.binding.layer
    assert discard_reasons == []

    circles_card.primary_row.remove_button.click()

    assert discard_reasons == []
    assert circles_layer not in viewer.layers
    assert circles_card.primary_row is None
    assert shapes_annotation._annotation_layer is edited_layer
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True


def test_shapes_annotation_save_and_reload_rebuild_a_styled_shapes_layer_in_the_viewer(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    """A save or reload in Shapes Annotation rebuilds the Viewer's styled layers of the element.

    The test checks that each rebuild:

    - replaces the styled layer with one built from the written geometry, in
      the same place;
    - leaves Shapes Annotation's edit session alone, and its layer the active
      one, although napari makes every inserted layer active;
    - shows no membership error and no error card.
    """
    # A column to color the styled layer with. It is added before the edit session
    # opens, so the save writes it to the store, and the reload reads it back.
    polygons = backed_sdata_blobs.shapes["blobs_polygons"]
    polygons["score"] = np.linspace(0.0, 1.0, len(polygons))
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    card = _shapes_card(viewer_widget, "blobs_polygons")
    # "Shapes column" is the first color source entry of an element with colorable columns.
    card.color_source_value_input.setText("score")
    card.color_source_value_input.returnPressed.emit()
    styled_layer = card.styled_rows[0].binding.layer
    assert list(viewer.layers) == [edited_layer, styled_layer]
    # Loading the styled layer made it active; the user goes back to the edited layer.
    viewer.layers.selection.active = edited_layer
    edited_layer.add_polygons(np.asarray([[0.0, 0.0], [0.0, 20.0], [20.0, 20.0], [20.0, 0.0]]))
    feedback_titles: list[str | None] = []
    set_action_feedback = viewer_widget._set_action_feedback

    def record_feedback(*args: object, **kwargs: object) -> None:
        feedback_titles.append(kwargs.get("title"))
        set_action_feedback(*args, **kwargs)

    monkeypatch.setattr(viewer_widget, "_set_action_feedback", record_feedback)

    shapes_annotation.save_shapes_button.click()

    saved_styled_layer = _shapes_card(viewer_widget, "blobs_polygons").styled_rows[0].binding.layer
    assert saved_styled_layer is not styled_layer
    assert list(viewer.layers) == [edited_layer, saved_styled_layer]
    assert len(saved_styled_layer.data) == len(polygons) + 1
    assert shapes_annotation._annotation_layer is edited_layer
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing("blobs_polygons")
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    assert viewer.layers.selection.active is edited_layer

    shapes_annotation.reload_shapes_button.click()

    reloaded_layer = shapes_annotation._annotation_layer
    assert isinstance(reloaded_layer, Shapes)
    assert reloaded_layer is not edited_layer
    reloaded_styled_layer = _shapes_card(viewer_widget, "blobs_polygons").styled_rows[0].binding.layer
    assert reloaded_styled_layer is not saved_styled_layer
    assert set(viewer.layers) == {reloaded_layer, reloaded_styled_layer}
    assert len(reloaded_styled_layer.data) == len(polygons) + 1
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    assert viewer.layers.selection.active is reloaded_layer

    assert not any(title is not None and "Error" in title for title in feedback_titles)
    assert _shapes_card(viewer_widget, "blobs_polygons").styled_source_warnings == {}

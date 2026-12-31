from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from qtpy.QtCore import QObject, QTimer
from sklearn.ensemble import RandomForestClassifier

import spatiato.core.object_classification.classifier as _classifier_core
from spatiato.core.class_palette import read_class_values
from spatiato.core.feature_matrix_metadata import (
    CUSTOM_OBSM_SOURCE_KIND,
    FeatureMatrixMetadataState,
    feature_matrix_n_features,
    inspect_feature_matrix_metadata,
    normalize_feature_columns,
    normalize_feature_matrix_source_kind,
)
from spatiato.core.object_classification.classifier import (
    ObjectClassificationStateError,
    PredictionClasses,
    PredictionStateChange,
    ScopePredictions,
    _get_feature_metadata,
    _normalize_prediction_regions,
    _predict_classes_and_confidences,
    _read_rows_with_finite_features,
    _resolve_region_row_positions,
    build_classifier_config_entry,
    clear_predictions_for_row_positions,
    get_classifier_config_entry,
    prediction_classes_from_annotations,
    store_classifier_config_entry,
    validate_own_prediction_columns,
    write_classifier_predictions,
)
from spatiato.core.object_classification.classifier_export import (
    ClassifierExportBundle,
    ClassifierModelSnapshot,
    ClassLabel,
    build_classifier_export_bundle,
    write_classifier_export_bundle,
)
from spatiato.core.object_classification.columns import (
    CLASSIFIER_CONFIG_KEY,
    prediction_column,
    prediction_confidence_column,
)
from spatiato.core.persistence import TableComponentPath
from spatiato.core.spatialdata import SpatialDataTableMetadata, get_table, get_table_metadata


def _resolve_thread_worker() -> Any:
    try:
        from napari.qt.threading import thread_worker
    except Exception:  # pragma: no cover - fallback for sandboxed test imports  # noqa: BLE001
        from superqt.utils import thread_worker

    return thread_worker


if TYPE_CHECKING:
    from anndata import AnnData
    from spatialdata import SpatialData

thread_worker = _resolve_thread_worker()

BoolArray = _classifier_core.BoolArray
TableRowPositions = _classifier_core.TableRowPositions

DEFAULT_RETRAIN_DEBOUNCE_MS = 300
MIN_LABELED_SAMPLES = 2
ClassifierTrainingBlockerKind = Literal["metadata", "data"]
_CLASSIFIER_TRAINING_BLOCKER_KINDS: tuple[ClassifierTrainingBlockerKind, ...] = ("metadata", "data")
RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "random_state": 0,
    "n_jobs": -2,
}

ClassifierScopeMode = Literal["selected_segmentation_only", "all"]
ClassifierTableStateChangeSource = Literal["object_classification_inference"]
DEFAULT_TRAINING_SCOPE: ClassifierScopeMode = "all"
DEFAULT_PREDICTION_SCOPE: ClassifierScopeMode = "selected_segmentation_only"


@dataclass(frozen=True)
class ClassifierTableStateChange:
    """Carry an accepted classifier table change to the widget.

    The classifier controller knows the authoritative paths, affected regions,
    and source of a mutation. In particular, inference may affect every region
    in the resolved prediction scope rather than only the segmentation
    currently selected in the widget. This callback payload preserves that
    context so the widget can publish an accurate ``TableStateChangedEvent``
    without reconstructing or guessing the classifier's mutation scope.
    """

    paths: frozenset[TableComponentPath]
    regions: tuple[str, ...]
    source: ClassifierTableStateChangeSource


@dataclass(frozen=True)
class ResolvedClassifierScope:
    """Resolved classifier scope for one training or prediction selection.

    ``regions`` is the resolved semantic scope requested by the user, expressed
    as table region names. ``table_row_positions`` contains every table row
    position in those regions, ascending. Whether a row has finite features is
    known only in the worker, which reads the feature values and skips the
    rows without.
    """

    mode: ClassifierScopeMode
    regions: tuple[str, ...]
    table_row_positions: TableRowPositions

    @property
    def n_rows_in_regions(self) -> int:
        return int(self.table_row_positions.size)


@dataclass(frozen=True)
class ResolvedClassifierScopes:
    """Resolved training and prediction scopes for the current controller state."""

    training: ResolvedClassifierScope
    prediction: ResolvedClassifierScope


@dataclass(frozen=True)
class ClassifierPreparationSummary:
    """Describe the classifier inputs before a job, from `obs` and `uns` only.

    It reads no feature values: the column count comes from the matrix's shape.
    A job's outcome, such as the rows it used after skipping those without
    finite features, is not stored here: it goes into the classifier config
    entry directly (`_build_widget_config_entry(...)`).

    Parameters
    ----------
    training_scope
        The training scope: its labels elements and their table rows.
    prediction_scope
        The prediction scope: its labels elements and their table rows.
    labeled_count
        Labeled rows in the training scope, also those without finite features.
        The worker skips those, so the training result's `n_training_labels`
        can be lower.
    class_labels
        The classes of those labeled rows; the training result's
        `class_labels_seen` can have fewer.
    n_features
        Column count of the feature matrix, from its shape; `None` when the
        matrix is missing or cannot be used.
    training_blocker_reason
        Why Train is not allowed now, shown to the user; `None` when it is.
    training_blocker_kind
        What blocks Train: `"metadata"`, the feature metadata is missing or
        does not match, and nothing changes; or `"data"`, the selection or
        the labels do not allow training, and Train clears the predictions of
        the prediction scope and records the reason. `None` when Train is
        allowed.
    training_blocker_is_next_step
        Whether the blocker only waits for the user's next step, such as
        choosing a feature matrix or labeling more objects, rather than a
        problem with the input. It sets the tone of the preparation card.
    """

    training_scope: ResolvedClassifierScope
    prediction_scope: ResolvedClassifierScope
    labeled_count: int
    class_labels: tuple[ClassLabel, ...]
    n_features: int | None
    training_blocker_reason: str | None = None
    training_blocker_kind: ClassifierTrainingBlockerKind | None = None
    training_blocker_is_next_step: bool = False

    def __post_init__(self) -> None:
        if (
            self.training_blocker_kind is not None
            and self.training_blocker_kind not in _CLASSIFIER_TRAINING_BLOCKER_KINDS
        ):
            raise ValueError(f"Unsupported classifier training blocker kind: {self.training_blocker_kind!r}.")
        if (self.training_blocker_reason is None) != (self.training_blocker_kind is None):
            raise ValueError("A training blocker needs both a reason and a kind, or neither.")
        if self.training_blocker_is_next_step and self.training_blocker_reason is None:
            raise ValueError("Only a training blocker can be a next step.")

    @property
    def eligible(self) -> bool:
        return self.training_blocker_kind is None

    @property
    def training_row_count(self) -> int:
        return self.training_scope.n_rows_in_regions

    @property
    def prediction_row_count(self) -> int:
        return self.prediction_scope.n_rows_in_regions

    @property
    def training_region_count(self) -> int:
        return len(self.training_scope.regions)


@dataclass(frozen=True)
class ClassifierWorkerInput:
    """What a classifier worker reads: the feature matrix, the rows to read, and the training labels.

    The input carries the feature matrix object and the row positions to read,
    not copies. The worker reads only the labeled rows of the training scope
    and the rows of the prediction scope, with `read_matrix_rows(...)`, which
    returns only those rows. For a lazy or backed matrix, it reads only the
    stored chunks or blocks that contain one of them, and a backed CSC matrix
    whole. An unlabeled row is read only to be predicted.

    The two sets of positions differ in kind: for training only the labeled
    rows of the scope, for prediction every row of the scope. For example,
    training and prediction both use one region of the annotation column
    `cd8`, and row 1 has a missing feature value::

        row  cd8     features        training                prediction
        0    CD8+    fine            used                    predicted
        1    other   missing value   labeled, but skipped    skipped
        2    -       fine            not labeled, not used   predicted
        3    other   fine            used                    predicted

        training scope, every row     0, 1, 2, 3
        labeled_training_positions    0, 1, 3
        prediction_scope_positions    0, 1, 2, 3

    The worker finds out that row 1 lacks a feature value when it reads the
    row, so the input still contains it. The rows that remain for prediction
    are the `predicted_positions` of `ClassifierTrainingResult`: 0, 2, 3.

    Parameters
    ----------
    feature_key
        Key of the feature matrix in `table.obsm`, for messages.
    feature_matrix
        The matrix object from `table.obsm[feature_key]`, as attached: NumPy,
        SciPy, Dask, or a backed handle.
    labeled_training_positions
        Table row positions of every labeled row in the training scope,
        including rows without finite features: the worker reads them and
        skips those.
    train_labels
        Class of each row in the annotation column, aligned with
        `labeled_training_positions`: names, or integers.
    train_row_regions
        Region of each row, aligned with `labeled_training_positions` (rows
        without finite features included), so the worker can name a labels
        element whose labeled rows it all skipped.
    prediction_scope_positions
        Table row positions of every row in the prediction scope, including
        rows without finite features: the worker reads them and skips those.
    prediction_row_regions
        Region of each row, aligned with `prediction_scope_positions` (rows
        without finite features included), so the worker can name a labels
        element whose rows it all skipped.

    Notes
    -----
    Accepted on purpose: the worker may read the matrix while Feature
    Extraction rewrites the same key.

    - Unbacked, harpy installs a new matrix, and the job still reads the old
      one.
    - Backed, the job reads from the store that harpy is rewriting, so it may
      read a mix of old and new values, or fail.

    This needs the user to recalculate the very key the classifier uses while
    training on it, which is rare. The outcome is always visible, never
    silently wrong:

    - the job is still running when Feature Extraction ends: the "updated"
      event reaches `invalidate_for_feature_matrix_overwrite(...)`, which
      discards the job's result, so nothing wrong reaches the table;
    - the job finished first: its predictions, possibly made from mixed
      values, stay in the table, and the same call marks the model stale;
      the next Train replaces the predictions (it does not retrain by itself);
    - the read failed: `_on_worker_errored(...)` shows "training failed: …"
      and marks the model stale, leaving the table as it was.

    It is not prevented: that would need the job to keep the table busy, so
    that Write and Reload wait for every training run, or Train to wait for a
    busy table, which does not cover Feature Extraction starting during a job.
    """

    feature_key: str
    feature_matrix: Any
    labeled_training_positions: TableRowPositions
    train_labels: np.ndarray
    train_row_regions: np.ndarray
    prediction_scope_positions: TableRowPositions
    prediction_row_regions: np.ndarray

    def __post_init__(self) -> None:
        # The worker applies one mask per scope to these arrays, so they must
        # align. The positions are not checked against the matrix's shape:
        # `read_matrix_rows(...)` checks that they lie within it.
        n_train_rows = len(self.labeled_training_positions)
        if len(self.train_labels) != n_train_rows or len(self.train_row_regions) != n_train_rows:
            raise ValueError("`train_labels` and `train_row_regions` must align with `labeled_training_positions`.")
        if len(self.prediction_row_regions) != len(self.prediction_scope_positions):
            raise ValueError("`prediction_row_regions` must align with `prediction_scope_positions`.")

    @classmethod
    def from_summary(
        cls,
        summary: ClassifierPreparationSummary,
        table: AnnData,
        *,
        annotation_column: str,
        feature_key: str,
        region_key: str,
    ) -> ClassifierWorkerInput:
        """Derive what the worker reads from the summary's scopes, on the main thread.

        Only `obs` is read here, for the labels and the regions; the feature
        matrix is passed on as the object attached at `table.obsm[feature_key]`.
        `prediction_scope_positions` is the prediction scope's positions array
        itself, and `labeled_training_positions` are the labeled rows of the
        training scope, with their labels.
        """
        class_values = _get_annotation_class_values(table.obs, annotation_column)
        training_class_values = class_values.iloc[summary.training_scope.table_row_positions]
        labeled_mask = training_class_values.notna().to_numpy()
        label_dtype = np.int64 if pd.api.types.is_integer_dtype(class_values.dtype) else object
        labeled_training_positions = summary.training_scope.table_row_positions[labeled_mask]
        prediction_scope_positions = summary.prediction_scope.table_row_positions
        row_regions = np.asarray(table.obs[region_key].to_numpy(), dtype=object)
        return cls(
            feature_key=feature_key,
            feature_matrix=table.obsm[feature_key],
            labeled_training_positions=labeled_training_positions,
            train_labels=training_class_values.iloc[labeled_mask].to_numpy(dtype=label_dtype),
            train_row_regions=row_regions[labeled_training_positions],
            prediction_scope_positions=prediction_scope_positions,
            prediction_row_regions=row_regions[prediction_scope_positions],
        )


@dataclass(frozen=True)
class ClassifierJob:
    """One launched classifier job, kept on the main thread.

    The worker gets only `worker_input`; the main thread keeps the rest, and
    combines it with the worker's result.

    Parameters
    ----------
    job_id
        Identity of the job; a result of an older job is ignored.
    feature_key
        Key of the feature matrix in `table.obsm`.
    table_name
        Table the job reads, and writes its predictions to.
    annotation_column
        The column of that table the job learns from. Its predictions go to
        `prediction_column(annotation_column)`.
    summary
        The summary the job was launched from: the scopes, and the labeled
        count and classes before any row is skipped.
    worker_input
        What the worker reads, derived from `summary` by
        `ClassifierWorkerInput.from_summary(...)`; `None` when the summary is
        not eligible, for a job that never reaches a worker.
    """

    job_id: int
    feature_key: str
    table_name: str
    annotation_column: str
    summary: ClassifierPreparationSummary
    worker_input: ClassifierWorkerInput | None = None

    @property
    def pred_class_column(self) -> str:
        return prediction_column(self.annotation_column)

    @property
    def training_scope(self) -> ResolvedClassifierScope:
        return self.summary.training_scope

    @property
    def prediction_scope(self) -> ResolvedClassifierScope:
        return self.summary.prediction_scope


@dataclass(frozen=True)
class ClassifierTrainingResult:
    """What a classifier worker computed when it trained.

    `training_timestamp`, `n_training_labels` and `class_labels_seen` are
    recorded as is, under the same names, in the classifier config entry's
    `model_provenance` (`_build_model_provenance(...)`).

    Parameters
    ----------
    training_timestamp
        When the model was trained, as an ISO 8601 timestamp in UTC.
    predicted_positions
        Table row positions of the rows that got a prediction: the rows of the
        prediction scope with finite features. The other rows of the scope
        were skipped, and get no prediction.
    predicted_classes
        Predicted class of each row, aligned with `predicted_positions`.
    predicted_confidences
        Probability of that class for each row, aligned with
        `predicted_positions`.
    n_training_labels
        Labeled rows the model was trained on: the summary's `labeled_count`,
        minus those without finite features.
    class_labels_seen
        The classes of those labeled rows.
    n_skipped_labeled_rows
        Labeled rows not used for training, because they lack finite features.
    n_skipped_prediction_rows
        Rows of the prediction scope that got no prediction, for the same
        reason.
    prediction_regions_without_features
        Labels elements of the prediction scope whose rows were all skipped.
    estimator
        The fitted classifier, kept for export. `None` in a result built
        without one, as in tests; the model then cannot be exported.
    """

    training_timestamp: str
    predicted_positions: TableRowPositions
    predicted_classes: np.ndarray
    predicted_confidences: np.ndarray
    n_training_labels: int
    class_labels_seen: tuple[ClassLabel, ...]
    n_skipped_labeled_rows: int = 0
    n_skipped_prediction_rows: int = 0
    prediction_regions_without_features: tuple[str, ...] = ()
    estimator: RandomForestClassifier | None = None

    def __post_init__(self) -> None:
        # As for `ClassifierWorkerInput`: the arrays must align. `ScopePredictions`
        # checks this again before the write, with the positions against the scope.
        n_predicted = len(self.predicted_positions)
        if len(self.predicted_classes) != n_predicted or len(self.predicted_confidences) != n_predicted:
            raise ValueError("`predicted_classes` and `predicted_confidences` must align with `predicted_positions`.")


@dataclass(frozen=True)
class ClassifierIneligibleResult:
    """What a classifier worker found when too few rows were usable after skipping those without finite features.

    Nothing was trained; `reason` says why, with the counts of the usable rows.
    """

    reason: str


ClassifierWorkerResult = ClassifierTrainingResult | ClassifierIneligibleResult


@thread_worker(start_thread=False, ignore_errors=True)
def _run_classifier_job(worker_input: ClassifierWorkerInput) -> ClassifierWorkerResult:
    return _fit_classifier_job(worker_input)


# Keep the synchronous fit/predict logic separate from the `@thread_worker`
# wrapper above: `_run_classifier_job(...)` returns a worker object, while this
# function directly computes and returns the eventual result.
def _fit_classifier_job(worker_input: ClassifierWorkerInput) -> ClassifierWorkerResult:
    # Rows without finite features (a NaN or ±inf in any column) are skipped:
    # labels elements without calculated features, table rows without an
    # object in the labels element, or undefined features.
    train_features, train_finite = _read_rows_with_finite_features(
        worker_input.feature_matrix, worker_input.labeled_training_positions
    )
    train_labels = worker_input.train_labels[train_finite]
    n_training_labels = int(train_finite.sum())
    class_labels_seen = tuple(np.unique(train_labels).tolist())

    # The summary counted every labeled row; check again with the rows used.
    training_reason = _training_rows_ineligible_reason(worker_input, n_training_labels, class_labels_seen, train_finite)
    if training_reason is not None:
        return ClassifierIneligibleResult(reason=training_reason)

    prediction_scope_positions = worker_input.prediction_scope_positions
    predict_features, predict_finite = _read_rows_with_finite_features(
        worker_input.feature_matrix, prediction_scope_positions
    )
    prediction_regions_without_features = _regions_without_finite_rows(
        worker_input.prediction_row_regions, predict_finite
    )
    if not predict_finite.any():
        reason = (
            f'Feature matrix "{worker_input.feature_key}" has no usable rows in the prediction scope: '
            f"all {prediction_scope_positions.size} row(s) have non-finite or missing values."
            f"{_regions_without_features_note(prediction_regions_without_features)}"
        )
        return ClassifierIneligibleResult(reason=reason)

    classifier = RandomForestClassifier(**RANDOM_FOREST_PARAMS)
    classifier.fit(train_features, train_labels)
    predicted_classes, predicted_confidences = _predict_classes_and_confidences(classifier, predict_features)

    return ClassifierTrainingResult(
        training_timestamp=datetime.now(UTC).isoformat(),
        predicted_positions=np.asarray(prediction_scope_positions[predict_finite], dtype=np.int64),
        predicted_classes=predicted_classes,
        predicted_confidences=predicted_confidences,
        n_training_labels=n_training_labels,
        class_labels_seen=class_labels_seen,
        n_skipped_labeled_rows=int((~train_finite).sum()),
        n_skipped_prediction_rows=int((~predict_finite).sum()),
        prediction_regions_without_features=prediction_regions_without_features,
        estimator=classifier,
    )


def _regions_without_finite_rows(row_regions: np.ndarray, finite: BoolArray) -> tuple[str, ...]:
    """Return the regions, in order of appearance, whose rows all lack finite features."""
    regions_with_finite_rows = set(row_regions[finite].tolist())
    return tuple(str(region) for region in pd.unique(row_regions) if region not in regions_with_finite_rows)


def _regions_without_features_note(regions: tuple[str, ...]) -> str:
    if not regions:
        return ""
    names = ", ".join(f'"{region}"' for region in regions)
    return f" Labels element(s) {names} have no rows with finite features; were features calculated for them?"


def _training_rows_ineligible_reason(
    worker_input: ClassifierWorkerInput,
    n_training_labels: int,
    class_labels_seen: tuple[ClassLabel, ...],
    train_finite: BoolArray,
) -> str | None:
    """Return why the labeled rows with finite features cannot train a classifier, or `None`."""
    note = _regions_without_features_note(_regions_without_finite_rows(worker_input.train_row_regions, train_finite))
    if n_training_labels < MIN_LABELED_SAMPLES:
        return (
            f"Need at least {MIN_LABELED_SAMPLES} labeled samples with finite features before training the "
            f"classifier: {n_training_labels} of {train_finite.size} labeled row(s) have finite features.{note}"
        )
    if len(class_labels_seen) < 2:
        return (
            "Need at least two labeled classes with finite features before training the classifier: "
            f"the {n_training_labels} labeled row(s) with finite features cover {len(class_labels_seen)} "
            f"class(es).{note}"
        )
    return None


def _feature_matrix_metadata_training_blocker_reason(
    metadata_state: FeatureMatrixMetadataState,
) -> str | None:
    if metadata_state.status == "registered_valid":
        return None
    if metadata_state.status == "unregistered":
        return f'Register feature metadata for "{metadata_state.feature_key}" before training the classifier.'
    if metadata_state.status == "registered_mismatched":
        if not metadata_state.error:
            raise ValueError("Feature matrix metadata state 'registered_mismatched' must include an error message.")
        detail = metadata_state.error
        return f'Feature matrix "{metadata_state.feature_key}" has mismatched metadata. {detail}'
    if metadata_state.status == "invalid_matrix":
        if not metadata_state.error:
            raise ValueError("Feature matrix metadata state 'invalid_matrix' must include an error message.")
        detail = metadata_state.error
        return f'Feature matrix "{metadata_state.feature_key}" cannot be used for training. {detail}'
    if metadata_state.status == "missing_matrix":
        if not metadata_state.error:
            raise ValueError("Feature matrix metadata state 'missing_matrix' must include an error message.")
        return metadata_state.error
    raise ValueError(f"Unsupported feature matrix metadata status: {metadata_state.status!r}.")


class ClassifierController:
    """Manage debounced background classifier retraining for the active table."""

    def __init__(
        self,
        *,
        debounce_interval_ms: int = DEFAULT_RETRAIN_DEBOUNCE_MS,
        on_state_changed: Callable[[], None] | None = None,
        on_table_state_changed: Callable[[ClassifierTableStateChange], None] | None = None,
        on_prediction_state_changed: Callable[[], None] | None = None,
        # In the widget, pass the widget as parent so Qt destroys the debounce
        # timer with the UI. Tests and non-widget callers can leave this as None.
        timer_parent: QObject | None = None,
    ) -> None:
        self._debounce_interval_ms = max(0, int(debounce_interval_ms))
        self._on_state_changed = on_state_changed
        self._on_table_state_changed = on_table_state_changed
        self._on_prediction_state_changed = on_prediction_state_changed
        self._is_shutdown = False

        self._selected_spatialdata: SpatialData | None = None
        self._selected_labels_name: str | None = None
        self._selected_table_name: str | None = None
        # `None` while no annotation column is chosen: there is then nothing to train on.
        self._selected_annotation_column: str | None = None
        self._selected_feature_key: str | None = None
        self._selected_training_scope: ClassifierScopeMode = DEFAULT_TRAINING_SCOPE
        self._selected_prediction_scope: ClassifierScopeMode = DEFAULT_PREDICTION_SCOPE
        # TODO: clean up. There is overlap between the above class attributes and spatialdatatablemetadata.
        self._selected_table_metadata: SpatialDataTableMetadata | None = None

        self._latest_requested_job_id = 0
        self._active_worker_job_id: int | None = None
        self._active_worker: Any | None = None
        # A snapshot exists only when there is an exportable fitted model.
        # Reasons for missing export state stay separate so the snapshot type
        # never has to represent both success and failure.
        self._model_snapshot: ClassifierModelSnapshot | None = None
        self._model_snapshot_missing_reason: str | None = None
        self._is_dirty = False

        self._status_message = "Classifier: choose an annotation table and feature matrix."
        self._status_kind = "warning"

        self._debounce_timer = QTimer(timer_parent)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(self._debounce_interval_ms)
        self._debounce_timer.timeout.connect(self._launch_scheduled_retrain)

    @property
    def status_message(self) -> str:
        """Return the latest user-facing classifier status message."""
        return self._status_message

    @property
    def status_kind(self) -> str:
        """Return the latest status level: info, warning, success, or error."""
        return self._status_kind

    @property
    def annotation_column(self) -> str | None:
        """Return the annotation column the classifier learns from, or `None` while none is chosen."""
        return self._selected_annotation_column

    @property
    def is_training(self) -> bool:
        """Return whether a classifier worker is currently active."""
        return self._active_worker is not None

    @property
    def is_dirty(self) -> bool:
        """Return whether the current classifier outputs are stale."""
        return self._is_dirty

    @property
    def can_retrain(self) -> bool:
        """Return whether the current classifier inputs support a retrain request."""
        if self._is_shutdown or self.is_training:
            return False

        summary = self._prepare_classifier_summary()
        return summary is not None and summary.eligible

    @property
    def can_export_classifier(self) -> bool:
        """Return whether the current fitted classifier snapshot can be exported."""
        try:
            self._validate_export_ready()
        except ValueError:
            return False
        return True

    @property
    def classifier_export_unavailable_reason(self) -> str | None:
        """Return the current reason classifier export is unavailable, if any."""
        try:
            self._validate_export_ready()
        except ValueError as error:
            return str(error)
        return None

    def bind(
        self,
        sdata: SpatialData | None,
        labels_name: str | None,
        table_name: str | None,
        feature_key: str | None,
        training_scope: ClassifierScopeMode = DEFAULT_TRAINING_SCOPE,
        prediction_scope: ClassifierScopeMode = DEFAULT_PREDICTION_SCOPE,
        *,
        annotation_column: str | None,
    ) -> bool:
        """Bind the controller to the currently selected SpatialData inputs; return whether any of them changed.

        The classifier learns from `annotation_column`, a categorical column
        whose classes are names or positive integers; the table does not need
        to have it yet. Its predictions go to the columns derived from that
        name (`prediction_column(...)`). Without an annotation column there
        is nothing to train on, as without a table.

        Binding another column drops the model, as binding another table
        does. The new column has no model yet, so none is stale, also when the
        previous one was.

        Binding is read-only with respect to prediction state. Existing
        prediction columns are validated by the widget's table-state boundary,
        while absent prediction columns remain absent until a successful
        prediction write creates them.
        """
        if self._is_shutdown:
            return False

        next_table_metadata = None
        if sdata is not None and table_name is not None:
            next_table_metadata = get_table_metadata(sdata, table_name)

        normalized_training_scope = _normalize_scope_mode(training_scope)
        normalized_prediction_scope = _normalize_scope_mode(prediction_scope)
        annotation_column_changed = annotation_column != self._selected_annotation_column
        context_changed = (
            sdata is not self._selected_spatialdata
            or labels_name != self._selected_labels_name
            or table_name != self._selected_table_name
            or annotation_column_changed
            or feature_key != self._selected_feature_key
            or normalized_training_scope != self._selected_training_scope
            or normalized_prediction_scope != self._selected_prediction_scope
        )

        self._selected_spatialdata = sdata
        self._selected_labels_name = labels_name
        self._selected_table_name = table_name
        self._selected_annotation_column = annotation_column
        self._selected_feature_key = feature_key
        self._selected_training_scope = normalized_training_scope
        self._selected_prediction_scope = normalized_prediction_scope
        self._selected_table_metadata = next_table_metadata

        if context_changed:
            self._cancel_pending_and_active_jobs()
            self._clear_model_snapshot("the classifier selection changed")

        table = self._get_bound_table()
        if table is None:
            self._is_dirty = False
            self._set_status(self._unbound_message(), kind="info")
            return context_changed

        # Binding the same inputs again changes nothing, so the status still holds.
        if annotation_column_changed:
            self._is_dirty = False
            self._update_status_for_new_annotation_column(table)
        elif context_changed:
            self._update_idle_status()
        return context_changed

    def mark_dirty(self, reason: str | None = None) -> None:
        """Invalidate older asynchronous work and mark classifier outputs stale."""
        if self._is_shutdown:
            return

        # mark_dirty() is also the asynchronous job-invalidation boundary:
        #
        # a pending or active classifier job captures the current inputs
        #     ↓
        # an annotation, feature matrix, or other classifier input changes
        #     ↓
        # invalidate the captured job identity
        #     ↓
        # any late result fails the identity guard in _on_worker_returned()
        #
        # Auto-train being disabled prevents a replacement job from starting;
        # it does not guarantee that no older job is still pending or running.
        # That older work must still be invalidated.
        self._invalidate_async_jobs()

        if self._get_bound_table() is None:
            self._is_dirty = False
            self._clear_model_snapshot()
            self._set_status(self._unbound_message(), kind="info")
            return

        self._is_dirty = True
        self._clear_model_snapshot("the classifier was marked stale")
        self._update_idle_status(reason=reason)

    def retrain_now(self) -> bool:
        """Immediately retrain the classifier for the current inputs."""
        return self.schedule_retrain(immediate=True)

    def schedule_retrain(self, *, immediate: bool = False) -> bool:
        """Schedule a background retraining job for the current classifier inputs."""
        if self._is_shutdown:
            return False

        if self._get_bound_table() is None:
            self._set_status(self._unbound_message(), kind="info")
            return False
        if self._selected_feature_key is None:
            self._set_status("Classifier: choose a feature matrix before training.", kind="info")
            return False

        summary = self._prepare_classifier_summary()
        if summary is None:
            self._set_status(self._unbound_message(), kind="info")
            return False
        if summary.training_blocker_kind == "metadata":
            self._set_status(f"Classifier: {summary.training_blocker_reason}", kind="warning")
            return False

        self._latest_requested_job_id += 1
        self._debounce_timer.stop()
        self._cancel_active_worker()
        self._is_dirty = True
        self._clear_model_snapshot("classifier training was started")

        if immediate or self._debounce_interval_ms == 0:
            self._launch_retrain_job(self._latest_requested_job_id)
        else:
            self._debounce_timer.start()
            self._set_status("Classifier: model is stale. Classifier training is scheduled.", kind="info")

        return True

    def shutdown(self, *args: object) -> None:
        """Stop async classifier work and detach widget callbacks.

        Shutdown is terminal and idempotent. It is used when the owning widget is
        being destroyed, so pending timer or worker signals must not call back
        into Qt objects that may already be gone.

        Extra positional arguments are ignored so this method can be connected
        directly to Qt signals such as ``QObject.destroyed``.
        """
        del args

        if self._is_shutdown:
            return

        self._is_shutdown = True
        self._latest_requested_job_id += 1
        self._debounce_timer.stop()
        self._cancel_active_worker()
        self._on_state_changed = None
        self._on_table_state_changed = None
        self._on_prediction_state_changed = None

    def freeze_for_reload(self) -> None:
        """Cancel pending async work so reload cannot apply stale classifier results."""
        if self._is_shutdown:
            return

        self._invalidate_async_jobs()
        self._clear_model_snapshot("the table is being reloaded")
        self._update_idle_status()

    def invalidate_for_feature_matrix_overwrite(self, feature_key: str) -> bool:
        """Invalidate pending work when the selected feature matrix was overwritten in place.

        This also catches a job that read the matrix while Feature Extraction
        rewrote it, which is accepted on purpose (see `ClassifierJob`).
        """
        if self._is_shutdown:
            return False

        if self._get_bound_table() is None or self._selected_feature_key != feature_key:
            return False

        self._invalidate_async_jobs()
        self._is_dirty = True
        self._clear_model_snapshot(f'feature matrix "{feature_key}" was overwritten')
        self._update_idle_status(reason=f'feature matrix "{feature_key}" was overwritten')
        return True

    def reset_after_reload(self) -> None:
        """Recompute classifier state from the reloaded table without retraining."""
        if self._is_shutdown:
            return

        self._invalidate_async_jobs()
        self._clear_model_snapshot("the table was reloaded from disk")
        table = self._get_bound_table()
        if table is None:
            self._is_dirty = False
            self._set_status(self._unbound_message(), kind="info")
            return

        self._is_dirty = False
        self._update_status_from_reloaded_table(table)

    def describe_current_preparation(self) -> ClassifierPreparationSummary | None:
        """Return a side-effect-free summary of the currently bound classifier state."""
        if self._is_shutdown:
            return None

        return self._prepare_classifier_summary()

    def export_classifier(self, path: str | Path) -> ClassifierExportBundle:
        """Export the current fitted classifier snapshot to a joblib artifact."""
        self._validate_export_ready()
        assert self._model_snapshot is not None
        bundle = build_classifier_export_bundle(self._model_snapshot)
        write_classifier_export_bundle(path, bundle)
        return bundle

    def _launch_scheduled_retrain(self) -> None:
        if self._is_shutdown:
            return

        self._launch_retrain_job(self._latest_requested_job_id)

    def _launch_retrain_job(self, job_id: int) -> None:
        if self._is_shutdown:
            return

        if job_id != self._latest_requested_job_id:
            return

        job = self._prepare_classifier_job(job_id)
        if job is None:
            return

        summary = job.summary
        if summary.training_blocker_reason is not None:
            if summary.training_blocker_kind == "metadata":
                self._set_status(f"Classifier: {summary.training_blocker_reason}", kind="warning")
                return
            self._apply_ineligible_state(job, reason=summary.training_blocker_reason)
            return

        worker = self._create_training_worker(job)
        self._active_worker = worker
        self._active_worker_job_id = job_id
        # Only `job.worker_input` goes to the worker, which trains in its own
        # thread. The job itself stays with these handlers, which Qt runs on
        # the main thread when the worker's signals arrive; they combine the
        # job with the worker's result.
        worker.returned.connect(partial(self._on_worker_returned, job))
        worker.errored.connect(partial(self._on_worker_errored, job))
        worker.finished.connect(partial(self._on_worker_finished, job))
        self._set_status(
            (
                f"Classifier: training RandomForest on {summary.labeled_count} labeled objects "
                f"across {len(summary.class_labels)} classes from {summary.training_row_count} "
                f"rows in {summary.training_region_count} region(s). "
                f"Prediction scope contains {summary.prediction_row_count} row(s)."
            ),
            kind="info",
        )
        worker.start()

    def _prepare_classifier_summary(self) -> ClassifierPreparationSummary | None:
        table = self._get_bound_table()
        metadata = self._selected_table_metadata
        annotation_column = self._selected_annotation_column
        if (
            table is None
            or metadata is None
            or annotation_column is None
            or self._selected_labels_name is None
            or self._selected_table_name is None
        ):
            return None

        scopes = self._resolve_classifier_scopes(table, metadata)
        prediction_scope = scopes.prediction
        training_scope = scopes.training
        if self._selected_feature_key is None:
            return ClassifierPreparationSummary(
                training_scope=training_scope,
                prediction_scope=prediction_scope,
                training_blocker_reason="Choose a feature matrix before training the classifier.",
                labeled_count=0,
                class_labels=(),
                n_features=None,
                training_blocker_kind="data",
                training_blocker_is_next_step=True,
            )

        feature_matrix_metadata_state = inspect_feature_matrix_metadata(table, self._selected_feature_key)
        feature_matrix_metadata_blocker_reason = _feature_matrix_metadata_training_blocker_reason(
            feature_matrix_metadata_state
        )
        if feature_matrix_metadata_blocker_reason is not None:
            return ClassifierPreparationSummary(
                training_scope=training_scope,
                prediction_scope=prediction_scope,
                training_blocker_reason=feature_matrix_metadata_blocker_reason,
                labeled_count=0,
                class_labels=(),
                n_features=feature_matrix_metadata_state.n_features,
                training_blocker_kind="metadata",
            )

        try:
            # The summary runs on every refresh, so it reads only the matrix's
            # shape and dtype, never its values: a lazy or backed matrix stays
            # unread. Rows without finite features are skipped by the worker.
            n_features = feature_matrix_n_features(table.obsm[self._selected_feature_key], table.n_obs)
        except KeyError:
            return ClassifierPreparationSummary(
                training_scope=training_scope,
                prediction_scope=prediction_scope,
                training_blocker_reason=f'Feature matrix "{self._selected_feature_key}" is not available in ".obsm".',
                labeled_count=0,
                class_labels=(),
                n_features=None,
                training_blocker_kind="data",
            )
        except ValueError as error:
            return ClassifierPreparationSummary(
                training_scope=training_scope,
                prediction_scope=prediction_scope,
                training_blocker_reason=str(error),
                labeled_count=0,
                class_labels=(),
                n_features=None,
                training_blocker_kind="data",
            )

        if prediction_scope.n_rows_in_regions == 0:
            return ClassifierPreparationSummary(
                training_scope=training_scope,
                prediction_scope=prediction_scope,
                training_blocker_reason=(
                    f'No table rows for labels element "{self._selected_labels_name}" were found in '
                    f'"{self._selected_table_name}".'
                ),
                labeled_count=0,
                class_labels=(),
                n_features=n_features,
                training_blocker_kind="data",
            )

        if n_features == 0:
            return ClassifierPreparationSummary(
                training_scope=training_scope,
                prediction_scope=prediction_scope,
                training_blocker_reason=f'Feature matrix "{self._selected_feature_key}" does not contain any columns.',
                labeled_count=0,
                class_labels=(),
                n_features=0,
                training_blocker_kind="data",
            )

        class_values = _get_annotation_class_values(table.obs, annotation_column)
        labeled_class_values = class_values.iloc[training_scope.table_row_positions].dropna()
        class_labels = tuple(sorted(labeled_class_values.unique().tolist()))
        summary = ClassifierPreparationSummary(
            training_scope=training_scope,
            prediction_scope=prediction_scope,
            labeled_count=len(labeled_class_values),
            class_labels=class_labels,
            n_features=n_features,
        )

        if summary.labeled_count < MIN_LABELED_SAMPLES:
            summary = ClassifierPreparationSummary(
                training_blocker_reason=(
                    f"Need at least {MIN_LABELED_SAMPLES} labeled samples before training the classifier. "
                    f"Resolved {summary.training_row_count} training row(s) across "
                    f"{summary.training_region_count} region(s); {summary.labeled_count} row(s) are labeled. "
                    f"Prediction scope contains {summary.prediction_row_count} row(s)."
                ),
                training_scope=summary.training_scope,
                prediction_scope=summary.prediction_scope,
                labeled_count=summary.labeled_count,
                class_labels=summary.class_labels,
                n_features=summary.n_features,
                training_blocker_kind="data",
                training_blocker_is_next_step=True,
            )
        elif len(summary.class_labels) < 2:
            summary = ClassifierPreparationSummary(
                training_blocker_reason=(
                    "Need at least two labeled classes before training the classifier. "
                    f"Resolved {summary.training_row_count} training row(s) across "
                    f"{summary.training_region_count} region(s); {summary.labeled_count} row(s) are labeled "
                    f"across {len(summary.class_labels)} class(es). "
                    f"Prediction scope contains {summary.prediction_row_count} row(s)."
                ),
                training_scope=summary.training_scope,
                prediction_scope=summary.prediction_scope,
                labeled_count=summary.labeled_count,
                class_labels=summary.class_labels,
                n_features=summary.n_features,
                training_blocker_kind="data",
                training_blocker_is_next_step=True,
            )

        return summary

    def _prepare_classifier_job(self, job_id: int) -> ClassifierJob | None:
        table = self._get_bound_table()
        annotation_column = self._selected_annotation_column
        if (
            table is None
            or annotation_column is None
            or self._selected_labels_name is None
            or self._selected_table_name is None
        ):
            self._set_status(self._unbound_message(), kind="info")
            return None

        summary = self._prepare_classifier_summary()
        if summary is None:
            self._set_status(self._unbound_message(), kind="info")
            return None

        feature_key = "" if self._selected_feature_key is None else self._selected_feature_key
        job = ClassifierJob(
            job_id=job_id,
            feature_key=feature_key,
            table_name=self._selected_table_name,
            annotation_column=annotation_column,
            summary=summary,
        )
        if not summary.eligible or self._selected_feature_key is None or self._selected_table_metadata is None:
            return job

        # Only the worker reads feature values. Here, on the main thread, only
        # `obs` is read: the labels and the region of each row.
        worker_input = ClassifierWorkerInput.from_summary(
            summary,
            table,
            annotation_column=annotation_column,
            feature_key=feature_key,
            region_key=self._selected_table_metadata.region_key,
        )
        return replace(job, worker_input=worker_input)

    def _apply_ineligible_state(self, job: ClassifierJob, *, reason: str) -> None:
        """Clear the scope's predictions and record why the classifier is not trained.

        `reason` comes from the job's summary when it blocks Train before the
        worker starts, or from a worker that found too few usable rows
        (`ClassifierIneligibleResult`). It is recorded in the entry of the
        prediction column only when that column exists.
        """
        table = self._get_bound_table()
        if table is None:
            self._set_status(f"Classifier: {reason}", kind="warning")
            return
        if not self._can_write_predictions(table, job):
            return

        prediction_state_change = self._clear_predictions_of_job(table, job)
        self._clear_model_snapshot("the latest classifier inputs are not trainable")

        # `_clear_predictions_of_job(...)` above only empties existing
        # prediction columns; it never creates them. So when the prediction
        # column does not exist, nothing was written, and there is no column
        # for a `classifier_config` entry to describe: skip the entry and the
        # table event.
        if job.pred_class_column in table.obs:
            store_classifier_config_entry(
                table,
                _build_widget_config_entry(
                    job,
                    prediction_timestamp=datetime.now(UTC).isoformat(),
                    reason=reason,
                    model_provenance=None,
                ),
            )
            self._notify_prediction_table_state_changed(job, prediction_state_change)
        self._is_dirty = True
        self._set_status(f"Classifier: {reason}", kind="warning")

    def _can_write_predictions(self, table: AnnData, job: ClassifierJob) -> bool:
        """Return whether the job may write its prediction columns; if not, the status says why.

        The widget checks this too when it binds the table, but the table can
        have changed since: a column of the user's own is never written over.
        """
        try:
            validate_own_prediction_columns(table, job.table_name, job.annotation_column)
        except ObjectClassificationStateError as error:
            self._is_dirty = True
            self._clear_model_snapshot("its predictions could not be written")
            self._set_status(f"Classifier: {error}", kind="error")
            return False
        return True

    def _is_current_job(self, job: ClassifierJob) -> bool:
        """Return whether `job` is the latest requested job and its worker is still the active one."""
        return job.job_id == self._latest_requested_job_id and job.job_id == self._active_worker_job_id

    def _on_worker_returned(self, job: ClassifierJob, result: ClassifierWorkerResult) -> None:
        if self._is_shutdown or not self._is_current_job(job):
            return

        table = self._get_bound_table()
        if table is None:
            return

        if isinstance(result, ClassifierIneligibleResult):
            self._apply_ineligible_state(job, reason=result.reason)
            return
        if not self._can_write_predictions(table, job):
            return

        # The prediction column gets the classes the annotation column has now,
        # which can differ from those it had when the job started.
        column_classes = prediction_classes_from_annotations(table, job.annotation_column)
        apply_result = write_classifier_predictions(
            table,
            table_name=job.table_name,
            feature_key=job.feature_key,
            prediction_regions=job.prediction_scope.regions,
            pred_class_column=job.pred_class_column,
            column_classes=column_classes,
            predictions=ScopePredictions(
                prediction_scope_positions=job.prediction_scope.table_row_positions,
                predicted_positions=result.predicted_positions,
                predicted_classes=result.predicted_classes,
                predicted_confidences=result.predicted_confidences,
            ),
        )
        model_provenance = _build_model_provenance(feature_key=job.feature_key, summary=job.summary, training=result)
        store_classifier_config_entry(
            table,
            _build_widget_config_entry(
                job,
                prediction_timestamp=result.training_timestamp,
                reason=None,
                model_provenance=model_provenance,
            ),
        )
        self._store_model_snapshot(table, job, result, column_classes, model_provenance)
        self._notify_prediction_table_state_changed(job, apply_result.prediction_state_change)
        self._is_dirty = False
        self._set_status(_trained_status_message(result, apply_result.n_predicted_rows), kind="success")

    def _on_worker_errored(self, job: ClassifierJob, error: Exception) -> None:
        if self._is_shutdown or not self._is_current_job(job):
            return

        # A failed training wrote no prediction column, so the table, and the
        # classifier config entry describing those columns, stay as they were.
        self._is_dirty = True
        self._clear_model_snapshot("classifier training failed")
        self._set_status(f"Classifier: training failed: {error}", kind="error")

    def _on_worker_finished(self, job: ClassifierJob) -> None:
        if self._is_shutdown:
            return

        if job.job_id != self._active_worker_job_id:
            return

        self._active_worker = None
        self._active_worker_job_id = None
        if self._on_state_changed is not None:
            self._on_state_changed()

    def _cancel_pending_and_active_jobs(self) -> None:
        self._debounce_timer.stop()
        self._cancel_active_worker()

    def _invalidate_async_jobs(self) -> None:
        self._latest_requested_job_id += 1
        self._cancel_pending_and_active_jobs()

    def _cancel_active_worker(self) -> None:
        if self._active_worker is None:
            return

        quit_worker = getattr(self._active_worker, "quit", None)
        if callable(quit_worker):
            quit_worker()
        self._active_worker = None
        self._active_worker_job_id = None

    def _create_training_worker(self, job: ClassifierJob) -> Any:
        return _run_classifier_job(job.worker_input)

    def _store_model_snapshot(
        self,
        table: AnnData,
        job: ClassifierJob,
        result: ClassifierTrainingResult,
        column_classes: PredictionClasses,
        model_provenance: dict[str, object],
    ) -> None:
        feature_key = job.feature_key
        if result.estimator is None:
            self._clear_model_snapshot("the latest training result did not include a fitted estimator")
            return

        try:
            feature_metadata = _get_feature_metadata(table, feature_key)
            feature_columns = normalize_feature_columns(feature_metadata)
            source_kind = normalize_feature_matrix_source_kind(feature_metadata)
            # Export relies on `.uns["feature_matrices"]` for column order, so
            # ensure that metadata still matches the live `.obsm` matrix shape.
            _classifier_core._validate_current_feature_matrix_matches_columns(
                table,
                feature_key,
                feature_columns,
                custom_obsm=source_kind == CUSTOM_OBSM_SOURCE_KIND,
            )
        except ValueError as error:
            self._clear_model_snapshot(str(error))
            return

        # The annotations can have classes that no training row had; the model
        # does not know those.
        annotation_colors = dict(zip(column_classes.classes, column_classes.colors, strict=True))
        self._model_snapshot = ClassifierModelSnapshot(
            estimator=result.estimator,
            annotation_column=job.annotation_column,
            class_colors={label: annotation_colors[label] for label in result.class_labels_seen},
            model_provenance=deepcopy(model_provenance),
            feature_metadata=deepcopy(feature_metadata),
            feature_key=feature_key,
        )
        self._model_snapshot_missing_reason = None

    def _clear_model_snapshot(self, reason: str | None = None) -> None:
        self._model_snapshot = None
        self._model_snapshot_missing_reason = reason

    def _validate_export_ready(self) -> None:
        table = self._get_bound_table()
        if table is None:
            choice = "column" if self._is_missing_only_annotation_column() else "table"
            raise ValueError(f"Choose an annotation {choice} before exporting a classifier.")
        if self._selected_feature_key is None:
            raise ValueError("Choose a feature matrix before exporting a classifier.")
        if self.is_training:
            raise ValueError("A classifier training job is currently running.")
        if self._is_dirty:
            raise ValueError("The classifier model is stale. Train it again before exporting.")
        if self._model_snapshot is None:
            if self._model_snapshot_missing_reason:
                raise ValueError(f"Classifier export is unavailable because {self._model_snapshot_missing_reason}")
            raise ValueError("No fitted classifier model is available to export. Train the classifier first.")

        snapshot = self._model_snapshot
        if self._selected_feature_key != snapshot.feature_key:
            raise ValueError(
                f'The selected feature matrix "{self._selected_feature_key}" does not match the fitted model '
                f'feature matrix "{snapshot.feature_key}".'
            )
        current_feature_metadata = _get_feature_metadata(table, snapshot.feature_key)
        current_feature_columns = normalize_feature_columns(current_feature_metadata)
        current_source_kind = normalize_feature_matrix_source_kind(current_feature_metadata)
        if current_feature_columns != snapshot.feature_columns:
            raise ValueError(
                "Current feature metadata no longer matches the fitted model snapshot. "
                "Train the classifier again before exporting."
            )
        # Export relies on `.uns["feature_matrices"]` for column order, so
        # ensure that metadata still matches the live `.obsm` matrix shape.
        _classifier_core._validate_current_feature_matrix_matches_columns(
            table,
            snapshot.feature_key,
            snapshot.feature_columns,
            custom_obsm=current_source_kind == CUSTOM_OBSM_SOURCE_KIND,
        )

    def _get_bound_table(self) -> AnnData | None:
        """Return the table to train on, or `None` while no table or no annotation column is chosen."""
        if (
            self._selected_spatialdata is None
            or self._selected_table_name is None
            or self._selected_annotation_column is None
        ):
            return None

        return get_table(self._selected_spatialdata, self._selected_table_name)

    def _is_missing_only_annotation_column(self) -> bool:
        """Return whether a table is chosen, but no annotation column."""
        return (
            self._selected_spatialdata is not None
            and self._selected_table_name is not None
            and self._selected_annotation_column is None
        )

    def _unbound_message(self) -> str:
        """Return the status while there is no table, or no annotation column, to train on."""
        if self._is_missing_only_annotation_column():
            return "Classifier: choose an annotation column."
        return "Classifier: choose an annotation table and feature matrix."

    def _clear_predictions_of_job(self, table: AnnData, job: ClassifierJob) -> PredictionStateChange:
        """Clear the predictions of the job's prediction scope, in the prediction columns it would have written."""
        if self._selected_table_metadata is None:
            return PredictionStateChange(
                pred_class_changed=False,
                pred_confidence_changed=False,
                palette_changed=False,
            )

        prediction_scope_positions = _resolve_region_row_positions(
            table.obs,
            self._selected_table_metadata.region_key,
            job.prediction_scope.regions,
        )
        return clear_predictions_for_row_positions(
            table,
            prediction_scope_positions,
            pred_class_column=job.pred_class_column,
        )

    def _count_predicted_rows(self, table: AnnData, pred_class_column: str, prediction_regions: tuple[str, ...]) -> int:
        """Return how many rows of `prediction_regions` hold a prediction."""
        if self._selected_table_metadata is None or pred_class_column not in table.obs:
            return 0
        positions = _resolve_region_row_positions(
            table.obs, self._selected_table_metadata.region_key, prediction_regions
        )
        return int(table.obs[pred_class_column].iloc[positions].notna().sum())

    def _set_status(self, message: str, *, kind: str) -> None:
        self._status_message = message
        self._status_kind = kind
        if self._is_shutdown:
            return

        if self._on_state_changed is not None:
            self._on_state_changed()

    def _notify_table_state_changed(
        self,
        paths: frozenset[TableComponentPath],
        *,
        regions: tuple[str, ...],
        source: ClassifierTableStateChangeSource,
    ) -> None:
        if self._is_shutdown:
            return

        if self._on_table_state_changed is not None:
            self._on_table_state_changed(
                ClassifierTableStateChange(
                    paths=paths,
                    regions=regions,
                    source=source,
                )
            )

    def _notify_prediction_table_state_changed(
        self,
        job: ClassifierJob,
        prediction_state_change: PredictionStateChange,
    ) -> None:
        if self._is_shutdown:
            return

        changed_paths = {
            TableComponentPath("uns", (CLASSIFIER_CONFIG_KEY,)),
        }
        if prediction_state_change.pred_class_changed:
            changed_paths.add(TableComponentPath("obs", (job.pred_class_column,)))
        if prediction_state_change.pred_confidence_changed:
            changed_paths.add(TableComponentPath("obs", (prediction_confidence_column(job.pred_class_column),)))
        if prediction_state_change.palette_changed:
            changed_paths.add(TableComponentPath("uns", (f"{job.pred_class_column}_colors",)))

        self._notify_table_state_changed(
            frozenset(changed_paths),
            regions=job.prediction_scope.regions,
            source="object_classification_inference",
        )
        if prediction_state_change.changed and self._on_prediction_state_changed is not None:
            self._on_prediction_state_changed()

    def _update_idle_status(self, *, reason: str | None = None) -> None:
        if self._get_bound_table() is None:
            self._set_status(self._unbound_message(), kind="info")
            return

        if self._selected_feature_key is None:
            self._set_status("Classifier: choose a feature matrix to enable training.", kind="info")
            return

        if self.is_training:
            return

        if self._is_dirty:
            if reason is None:
                self._set_status(
                    "Classifier: model is stale. Click Train classifier to refresh predictions.",
                    kind="warning",
                )
            else:
                self._set_status(f"Classifier: model is stale because {reason}", kind="warning")
            return

        self._set_status("Classifier: model is up to date.", kind="success")

    def _update_status_for_new_annotation_column(self, table: AnnData) -> None:
        """Say that there is no model for the annotation column yet, and which predictions of it the table has."""
        annotation_column = self._selected_annotation_column
        assert annotation_column is not None
        if self._selected_feature_key is None:
            self._set_status("Classifier: choose a feature matrix to enable training.", kind="info")
            return

        pred_class_column = prediction_column(annotation_column)
        predicted_count = int(table.obs[pred_class_column].notna().sum()) if pred_class_column in table.obs else 0
        if predicted_count == 0:
            self._set_status(
                f'Classifier: no trained model for "{annotation_column}". Click Train classifier to train one.',
                kind="info",
            )
            return
        objects = "1 object" if predicted_count == 1 else f"{predicted_count:,} objects"
        self._set_status(
            f'Classifier: the table has predictions of "{annotation_column}" for {objects}. '
            "Click Train classifier to predict again.",
            kind="info",
        )

    def _update_status_from_reloaded_table(self, table: AnnData) -> None:
        if self._selected_feature_key is None or self._selected_annotation_column is None:
            self._set_status("Classifier: choose a feature matrix to enable training.", kind="info")
            return

        # Only the widget's own entry counts: a table whose prediction column
        # headless `apply_classifier(...)` wrote last is as if nothing was
        # trained here.
        pred_class_column = prediction_column(self._selected_annotation_column)
        entry = get_classifier_config_entry(table, pred_class_column)
        if entry is None or entry.get("source") != "widget":
            self._is_dirty = True
            self._set_status(
                "Classifier: no trained model for this table. Click Train classifier to train one.",
                kind="info",
            )
            return

        mismatches: list[str] = []
        entry_feature_key = entry.get("feature_key")
        if isinstance(entry_feature_key, str) and entry_feature_key != self._selected_feature_key:
            mismatches.append(
                f'loaded predictions use feature matrix "{entry_feature_key}" but "{self._selected_feature_key}" is selected'
            )

        entry_prediction_scope = entry.get("prediction_scope")
        if not isinstance(entry_prediction_scope, str):
            mismatches.append("loaded predictions do not describe their prediction scope")
        elif entry_prediction_scope != self._selected_prediction_scope:
            mismatches.append(
                f'loaded predictions use prediction scope "{entry_prediction_scope}" but "{self._selected_prediction_scope}" is selected'
            )

        entry_prediction_regions = _normalize_prediction_regions(entry.get("prediction_regions"))
        if self._selected_labels_name is not None and self._selected_labels_name not in entry_prediction_regions:
            mismatches.append(f'loaded predictions do not cover labels element "{self._selected_labels_name}"')

        model_provenance = entry.get("model_provenance")
        if isinstance(model_provenance, Mapping):
            mismatches.extend(self._reloaded_model_mismatches(table, model_provenance))

        if mismatches:
            self._is_dirty = True
            self._set_status(f"Classifier: model is stale because {'; '.join(mismatches)}.", kind="warning")
            return

        if isinstance(model_provenance, Mapping):
            # Counted from the table, which holds the predictions themselves.
            predicted_count = self._count_predicted_rows(table, pred_class_column, entry_prediction_regions)
            self._set_status(
                f"Classifier: model is up to date. Loaded predictions for {predicted_count} objects from disk.",
                kind="success",
            )
            return

        # Without `model_provenance`, the entry records that nothing was
        # trained and the prediction scope was cleared, so the model is stale,
        # as it was before the reload.
        self._is_dirty = True
        reason = entry.get("reason")
        if isinstance(reason, str) and reason:
            self._set_status(f"Classifier: {reason}", kind="warning")
            return

        self._update_idle_status()

    def _reloaded_model_mismatches(self, table: AnnData, model_provenance: Mapping[str, object]) -> list[str]:
        """Compare how a reloaded model was trained with the current selection and feature matrix.

        Annotations changed since training are not detected, nor other feature
        columns of the same width: the entry does not record which labels and
        columns the model was trained on. Compare those too once
        https://github.com/vibspatial/spatiato/issues/133 is resolved.
        """
        mismatches: list[str] = []
        training_scope = model_provenance.get("training_scope")
        if not isinstance(training_scope, str):
            mismatches.append("loaded predictions do not describe their training scope")
        elif training_scope != self._selected_training_scope:
            mismatches.append(
                f'loaded predictions use training scope "{training_scope}" but "{self._selected_training_scope}" is selected'
            )

        trained_n_features = model_provenance.get("n_features")
        if self._selected_feature_key is None or not isinstance(trained_n_features, (int, np.integer)):
            return mismatches
        try:
            # Only the matrix's shape is read.
            n_features = feature_matrix_n_features(table.obsm[self._selected_feature_key], table.n_obs)
        except (KeyError, ValueError):
            # The summary reports a missing or unusable matrix.
            return mismatches
        if n_features != int(trained_n_features):
            mismatches.append(
                f"loaded predictions were made from {int(trained_n_features)} feature column(s) but "
                f'feature matrix "{self._selected_feature_key}" has {n_features}'
            )
        return mismatches

    def _resolve_classifier_scopes(
        self,
        table: AnnData,
        metadata: SpatialDataTableMetadata,
    ) -> ResolvedClassifierScopes:
        def resolve_one_scope(scope_mode: ClassifierScopeMode) -> ResolvedClassifierScope:
            if scope_mode == "selected_segmentation_only":
                regions: tuple[str, ...] = () if self._selected_labels_name is None else (self._selected_labels_name,)
            elif scope_mode == "all":
                regions = metadata.regions
            else:  # pragma: no cover - guarded by _normalize_scope_mode
                raise ValueError(f"Unsupported classifier scope mode: {scope_mode!r}")

            return ResolvedClassifierScope(
                mode=scope_mode,
                regions=regions,
                table_row_positions=_resolve_region_row_positions(table.obs, metadata.region_key, regions),
            )

        return ResolvedClassifierScopes(
            training=resolve_one_scope(self._selected_training_scope),
            prediction=resolve_one_scope(self._selected_prediction_scope),
        )


def _normalize_scope_mode(scope_mode: ClassifierScopeMode | str) -> ClassifierScopeMode:
    if scope_mode in ("selected_segmentation_only", "all"):
        return scope_mode
    raise ValueError(f"Unsupported classifier scope mode: {scope_mode!r}")


def _trained_status_message(result: ClassifierTrainingResult, n_predicted_rows: int) -> str:
    message = f"Classifier: model is up to date. Updated predictions for {n_predicted_rows} objects."
    if result.n_skipped_prediction_rows:
        message += (
            f" Skipped {result.n_skipped_prediction_rows} row(s) without finite features, "
            "which get no prediction."
            f"{_regions_without_features_note(result.prediction_regions_without_features)}"
        )
    if result.n_skipped_labeled_rows:
        message += (
            f" {result.n_skipped_labeled_rows} labeled row(s) without finite features were not used for training."
        )
    return message


def _build_model_provenance(
    *,
    feature_key: str,
    summary: ClassifierPreparationSummary,
    training: ClassifierTrainingResult,
) -> dict[str, object]:
    """Return how the trained model was obtained: the table holds no estimator.

    Where each key comes from:

    - `feature_key`: the job's feature key;
    - `model_type`, `rf_params`: the model the worker fits;
    - `training_scope`, `training_regions`: the summary's training scope, as
      its mode and its labels elements (as the entry's `prediction_scope` and
      `prediction_regions` do for the prediction scope);
    - `n_features`: the summary's column count;
    - `training_timestamp`, `n_training_labels`, `class_labels_seen`: the
      training result's fields of the same name.
    """
    return {
        "feature_key": feature_key,
        "model_type": "RandomForestClassifier",
        "rf_params": dict(RANDOM_FOREST_PARAMS),
        "training_scope": summary.training_scope.mode,
        "training_regions": list(summary.training_scope.regions),
        "n_features": summary.n_features,
        "training_timestamp": training.training_timestamp,
        "n_training_labels": training.n_training_labels,
        "class_labels_seen": list(training.class_labels_seen),
    }


def _build_widget_config_entry(
    job: ClassifierJob,
    *,
    prediction_timestamp: str,
    reason: str | None,
    model_provenance: dict[str, object] | None,
) -> dict[str, object]:
    """Return the widget's `uns["classifier_config"]` entry, for the prediction column of the job.

    `model_provenance` is `None` when nothing was trained, with `reason`
    saying why.
    """
    return build_classifier_config_entry(
        source="widget",
        pred_class_column=job.pred_class_column,
        annotation_column=job.annotation_column,
        feature_key=job.feature_key,
        prediction_regions=job.prediction_scope.regions,
        prediction_timestamp=prediction_timestamp,
        prediction_scope=job.prediction_scope.mode,
        classifier_path=None,
        reason=reason,
        model_provenance=model_provenance,
    )


def _get_annotation_class_values(obs: pd.DataFrame, annotation_column: str) -> pd.Series:
    """Return the class of each row in the annotation column, all missing when the table does not have it yet."""
    if annotation_column not in obs:
        return pd.Series(pd.NA, index=obs.index, dtype="Int64", name=annotation_column)

    return read_class_values(obs[annotation_column], column_name=annotation_column)

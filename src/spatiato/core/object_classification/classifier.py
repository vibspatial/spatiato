from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import dask.array as da
import numpy as np
import pandas as pd
from harpy.table._metadata import _FEATURE_MATRICES_KEY
from matplotlib.colors import to_rgba
from numpy.typing import NDArray

from spatiato.core.class_palette import (
    next_unused_default_color,
    normalize_color_sequence,
    resolve_table_categorical_palette,
)
from spatiato.core.feature_matrix_metadata import (
    CUSTOM_OBSM_SOURCE_KIND,
    feature_matrix_n_features,
    normalize_feature_columns,
    normalize_feature_matrix_source_kind,
)
from spatiato.core.object_classification.annotation import USER_CLASS_COLUMN, read_annotation_classes
from spatiato.core.object_classification.classifier_export import ClassifierExportBundle
from spatiato.core.object_classification.columns import (
    CLASSIFIER_CONFIG_KEY,
    prediction_column,
    prediction_confidence_column,
)
from spatiato.core.spatialdata import get_table, get_table_metadata
from spatiato.core.table_matrix import read_matrix_rows
from spatiato.core.validation import normalize_spatialdata_dataframe_column_name

try:
    from scipy.sparse import issparse
except ImportError:  # pragma: no cover - scipy is expected in the plugin env

    def issparse(value: object) -> bool:
        return False


if TYPE_CHECKING:
    from anndata import AnnData
    from spatialdata import SpatialData


BoolArray = NDArray[np.bool_]
TableRowPositions = NDArray[np.int64]


# The prediction columns of earlier versions. Only Spatial Query still knows
# them, as names it does not annotate.
PRED_CLASS_COLUMN = "pred_class"
PRED_CONFIDENCE_COLUMN = prediction_confidence_column(PRED_CLASS_COLUMN)
ClassifierConfigSource = Literal["widget", "apply_classifier"]


class ObjectClassificationStateError(ValueError):
    """Raised when existing Object Classification columns violate their contract."""


def validate_object_classification_table_state(table: AnnData, table_name: str) -> None:
    """Validate the integer `user_class` column and its prediction columns without mutation.

    The prediction columns must be those of `user_class`, not columns of the
    user's own (`validate_own_prediction_columns(...)`).
    """
    if USER_CLASS_COLUMN in table.obs:
        _validate_categorical_class_column(table.obs[USER_CLASS_COLUMN], column_name=USER_CLASS_COLUMN)
    validate_own_prediction_columns(table, table_name, USER_CLASS_COLUMN)


def validate_classification_columns(sdata: SpatialData, table_name: str, annotation_column: str) -> None:
    """Validate an annotation column and its prediction columns without mutation.

    The prediction and confidence columns are derived from the annotation
    column (`prediction_column(...)`). When they exist, a classifier that
    learned from the annotation column must have written them: their
    `uns["classifier_config"]` entry records that annotation column. Otherwise
    they are columns of the user's own, and a classifier does not write over
    them.

    Raises
    ------
    ValueError
        If the annotation column cannot be an annotation column
        (`get_annotation_column_names(...)`).
    ObjectClassificationStateError
        If the prediction columns are not this annotation column's, or are
        invalid (`validate_prediction_columns(...)`).
    """
    read_annotation_classes(sdata, table_name, annotation_column)
    validate_own_prediction_columns(get_table(sdata, table_name), table_name, annotation_column)


def validate_own_prediction_columns(table: AnnData, table_name: str, annotation_column: str) -> None:
    """Raise when the prediction columns exist and are not the annotation column's own, or are invalid.

    The table does not need to have the annotation column itself.

    Raises
    ------
    ObjectClassificationStateError
        As for `validate_classification_columns(...)`.
    """
    pred_class_column = prediction_column(annotation_column)
    pred_confidence_column = prediction_confidence_column(pred_class_column)
    if pred_class_column not in table.obs and pred_confidence_column not in table.obs:
        return

    entry = get_classifier_config_entry(table, pred_class_column)
    if entry is None or entry.get("annotation_column") != annotation_column:
        raise ObjectClassificationStateError(
            f"Table `{table_name}` has a column `{pred_class_column}` or `{pred_confidence_column}` that no "
            f"classifier of `{annotation_column}` wrote: `uns['classifier_config']` has no entry for "
            f"`{pred_class_column}` that records `{annotation_column}`. A classifier of `{annotation_column}` "
            "does not write over it; rename or remove it first."
        )
    validate_prediction_columns(table, pred_class_column)


def validate_prediction_columns(table: AnnData, pred_class_column: str) -> None:
    """Validate a prediction column and its confidence column without mutation.

    Both exist or neither does. The prediction column is categorical, with
    classes of any kind; the confidence column holds finite floats between 0
    and 1, missing exactly where the prediction is.
    """
    pred_confidence_column = prediction_confidence_column(pred_class_column)
    has_pred_class = pred_class_column in table.obs
    has_pred_confidence = pred_confidence_column in table.obs
    if not has_pred_class and not has_pred_confidence:
        return
    if has_pred_class != has_pred_confidence:
        missing_column = pred_confidence_column if has_pred_class else pred_class_column
        raise ObjectClassificationStateError(
            "Object Classification state is invalid: "
            f"`{pred_class_column}` and `{pred_confidence_column}` must either both exist or both be absent. "
            f"Missing column: `{missing_column}`."
        )

    pred_class = table.obs[pred_class_column]
    pred_confidence = table.obs[pred_confidence_column]
    if not isinstance(pred_class.dtype, pd.CategoricalDtype):
        raise ObjectClassificationStateError(
            "Object Classification state is invalid: "
            f"`{pred_class_column}` must use a categorical dtype. Observed dtype: `{pred_class.dtype}`."
        )
    if not pd.api.types.is_float_dtype(pred_confidence.dtype):
        raise ObjectClassificationStateError(
            "Object Classification state is invalid: "
            f"`{pred_confidence_column}` must use a floating-point dtype with values between 0 and 1. "
            f"Observed dtype: `{pred_confidence.dtype}`."
        )

    pred_class_missing = pred_class.isna().to_numpy(dtype=bool, copy=False)
    pred_confidence_missing = pred_confidence.isna().to_numpy(dtype=bool, copy=False)
    mismatched_missingness = pred_class_missing != pred_confidence_missing
    if bool(mismatched_missingness.any()):
        raise ObjectClassificationStateError(
            "Object Classification state is invalid: "
            f"`{pred_confidence_column}` must be missing exactly when `{pred_class_column}` is missing. "
            f"Found {int(mismatched_missingness.sum())} mismatched row(s)."
        )

    confidence_values = pred_confidence.loc[~pred_confidence_missing].to_numpy(dtype=np.float64, copy=False)
    if confidence_values.size and (
        not bool(np.isfinite(confidence_values).all())
        or bool(((confidence_values < 0.0) | (confidence_values > 1.0)).any())
    ):
        raise ObjectClassificationStateError(
            "Object Classification state is invalid: "
            f"non-missing `{pred_confidence_column}` values must be finite floating-point values between 0 and 1."
        )


def _validate_categorical_class_column(values: pd.Series, *, column_name: str) -> None:
    if not isinstance(values.dtype, pd.CategoricalDtype):
        raise ObjectClassificationStateError(
            "Object Classification state is invalid: "
            f"`{column_name}` must use a categorical dtype with positive integer categories. "
            f"Observed dtype: `{values.dtype}`."
        )

    for category in values.cat.categories:
        if isinstance(category, (bool, np.bool_)) or not isinstance(category, (int, np.integer)) or int(category) <= 0:
            raise ObjectClassificationStateError(
                "Object Classification state is invalid: "
                f"`{column_name}` must use a categorical dtype with positive integer categories. "
                f"Observed invalid category: `{category!r}`. Rows without a class must be stored as missing values."
            )


@dataclass(frozen=True)
class PredictionClasses:
    """The classes a prediction column gets, with their colors.

    Two functions decide which classes these are, one for each way of
    predicting: `prediction_classes_from_annotations(...)` for a classifier
    that was just trained on the table's annotations, and
    `prediction_classes_from_column_and_classifier(...)` for an exported
    classifier. See `docs/development/annotation_columns.md` for the whole
    contract.

    Parameters
    ----------
    classes
        The categories of the prediction column, in order, without repeats.
    colors
        The color of each class, aligned with `classes`.
    """

    classes: tuple[object, ...]
    colors: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.colors) != len(self.classes):
            raise ValueError("`colors` must align with `classes`.")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("`classes` must not repeat a class.")


@dataclass(frozen=True)
class ScopePredictions:
    """The result of one prediction run, for every row of its prediction scope.

    The scope is every row that was asked for. A row with a missing or
    infinite feature value cannot be predicted, so it is in the scope but not
    among the predicted rows. For example, region A is predicted, and row 1
    has a missing feature value::

        row  region  features        in the scope   predicted
        0    A       0.4, 1.2        yes            CD8+  (0.9)
        1    A       missing, 0.8    yes            no
        2    A       0.7, 0.3        yes            other (0.6)
        3    B       0.5, 0.9        no             no

        prediction_scope_positions   0, 1, 2
        predicted_positions          0, 2
        predicted_classes            CD8+, other
        predicted_confidences        0.9, 0.6

    Both sets of positions are needed, because rows 1 and 3 are treated
    differently although neither got a prediction: row 1 is in the scope and
    loses its old prediction, row 3 is outside the scope and keeps it.

    Parameters
    ----------
    prediction_scope_positions
        Table row positions of every row of the prediction scope.
    predicted_positions
        Table row positions of the rows that got a prediction: some, all or
        none of `prediction_scope_positions`.
    predicted_classes
        Predicted class of each row, aligned with `predicted_positions`.
    predicted_confidences
        Probability of that class for each row, aligned with
        `predicted_positions`.
    """

    prediction_scope_positions: TableRowPositions
    predicted_positions: TableRowPositions
    predicted_classes: np.ndarray
    predicted_confidences: np.ndarray

    def __post_init__(self) -> None:
        n_predicted = len(self.predicted_positions)
        if len(self.predicted_classes) != n_predicted or len(self.predicted_confidences) != n_predicted:
            raise ValueError("`predicted_classes` and `predicted_confidences` must align with `predicted_positions`.")
        if not bool(np.isin(self.predicted_positions, self.prediction_scope_positions).all()):
            raise ValueError("`predicted_positions` must be a subset of `prediction_scope_positions`.")


@dataclass(frozen=True)
class PredictionStateChange:
    """Describe the effective prediction-column and palette mutations."""

    pred_class_changed: bool
    pred_confidence_changed: bool
    palette_changed: bool

    @property
    def changed(self) -> bool:
        return self.pred_class_changed or self.pred_confidence_changed or self.palette_changed


@dataclass(frozen=True)
class ClassifierApplyResult:
    """Summary of predictions applied to a table."""

    table_name: str
    feature_key: str
    prediction_regions: tuple[str, ...]
    n_predicted_rows: int
    n_skipped_feature_invalid_rows: int
    pred_class_column: str
    pred_confidence_column: str
    prediction_state_change: PredictionStateChange
    applied_at: str


def build_classifier_config_entry(
    *,
    source: ClassifierConfigSource,
    pred_class_column: str,
    annotation_column: str,
    feature_key: str,
    prediction_regions: Sequence[str],
    prediction_timestamp: str,
    prediction_scope: str | None,
    classifier_path: str | None,
    reason: str | None,
    model_provenance: Mapping[str, object] | None,
) -> dict[str, object]:
    """Return one entry of `uns["classifier_config"]`.

    `uns["classifier_config"]` maps each prediction class column to one
    entry: who last wrote that column, and how. The Object Classification
    widget and `apply_classifier(...)` both write the entry of
    `prediction_column(annotation_column)`. Whoever writes a column replaces
    its entry (`store_classifier_config_entry(...)`), so no writer removes
    another's entry. The prediction counts are not stored: the class column
    within `prediction_regions` holds them. The entry also records the
    confidence column, `prediction_confidence_column(pred_class_column)`, so
    it describes itself.

    Parameters
    ----------
    source
        Who wrote the columns: `"widget"` or `"apply_classifier"`.
    pred_class_column
        The column of predicted classes, and the entry's key.
    annotation_column
        The annotation column whose prediction column `pred_class_column` is.
        The table does not need to have it: a classifier can be applied to a
        table without annotations.
    feature_key
        The `obsm` key of the matrix the predictions were computed from.
    prediction_regions
        The labels elements whose rows this writer cleared and predicted.
    prediction_timestamp
        When the columns were written, in ISO 8601.
    prediction_scope
        The widget's prediction scope mode; `None` for `apply_classifier(...)`.
    classifier_path
        The exported classifier file `apply_classifier(...)` applied, if
        given; `None` for the widget.
    reason
        Why no model was trained, or `None`.
    model_provenance
        How the model was obtained, or `None` when no model was trained:
        `feature_key` (the key the model was trained on), `model_type`,
        `rf_params`, `training_scope`, `training_regions`, `n_features`,
        `training_timestamp`, `n_training_labels` and `class_labels_seen`.
        The export bundle carries the same mapping.
    """
    return {
        "source": source,
        "pred_class_column": pred_class_column,
        "pred_confidence_column": prediction_confidence_column(pred_class_column),
        "annotation_column": annotation_column,
        "feature_key": feature_key,
        "prediction_regions": list(prediction_regions),
        "prediction_timestamp": prediction_timestamp,
        "prediction_scope": prediction_scope,
        "classifier_path": classifier_path,
        "reason": reason,
        "model_provenance": None if model_provenance is None else deepcopy(dict(model_provenance)),
    }


def store_classifier_config_entry(table: AnnData, entry: dict[str, object]) -> None:
    """Store `entry` in `uns["classifier_config"]`, under its prediction class column.

    It replaces the entry of whoever wrote that column before, and leaves the
    entries of other columns alone.
    """
    table.uns.setdefault(CLASSIFIER_CONFIG_KEY, {})[entry["pred_class_column"]] = entry


def get_classifier_config_entry(table: AnnData, pred_class_column: str) -> Mapping[str, object] | None:
    """Return the `uns["classifier_config"]` entry of `pred_class_column`, or `None`."""
    config = table.uns.get(CLASSIFIER_CONFIG_KEY)
    if not isinstance(config, Mapping):
        return None
    entry = config.get(pred_class_column)
    return entry if isinstance(entry, Mapping) else None


def resolve_annotation_column_to_predict(
    sdata: SpatialData,
    bundle: ClassifierExportBundle,
    *,
    table_name: str,
    annotation_column: str | None,
) -> str:
    """Return the annotation column whose prediction columns an exported classifier writes.

    It is `annotation_column`, or the bundle's when that is `None`. The table
    does not need to have the column: a new sample has no annotations yet.
    What the table does have is checked here, before anything is read,
    calculated or written:

    - the annotation column must be one that can be annotated, with class
      names;
    - the prediction columns must be this annotation column's own, not columns
      of the user's.

    The widget still annotates `user_class` with integers, so a classifier
    with integer classes applies to that column only.

    Raises
    ------
    ValueError
        If the name is invalid, if the column cannot be an annotation column,
        or if the classifier has integer classes and the column is not
        `user_class`.
    ObjectClassificationStateError
        If the prediction columns are not this annotation column's, or are
        invalid.
    """
    column_name = normalize_spatialdata_dataframe_column_name(
        bundle.annotation_column if annotation_column is None else annotation_column,
        "annotation_column",
    )
    table = get_table(sdata, table_name)
    if get_classifier_config_entry(table, column_name) is not None:
        raise ValueError(
            f"`{column_name}` is a prediction column of table `{table_name}`, not an annotation column. "
            "Name the annotation column; the prediction column is derived from it."
        )

    class_labels = bundle.class_labels_seen
    if all(isinstance(label, str) for label in class_labels):
        if column_name in table.obs:
            read_annotation_classes(sdata, table_name, column_name)
    elif column_name != USER_CLASS_COLUMN:
        raise ValueError(
            f"The classifier has integer classes, {list(class_labels)}, but the classes of an annotation column "
            f"are names. It can only be applied to `{USER_CLASS_COLUMN}`, not to `{column_name}`."
        )
    elif column_name in table.obs:
        _validate_categorical_class_column(table.obs[column_name], column_name=column_name)
    validate_own_prediction_columns(table, table_name, column_name)
    return column_name


def apply_classifier(
    sdata: SpatialData,
    bundle: ClassifierExportBundle,
    *,
    table_name: str,
    annotation_column: str | None = None,
    feature_key: str | None = None,
    prediction_regions: Sequence[str] | None = None,
    classifier_path: str | Path | None = None,
) -> ClassifierApplyResult:
    """Apply an exported classifier bundle to an existing compatible feature matrix.

    The predictions go to the prediction columns of `annotation_column`, by
    default the bundle's (`resolve_annotation_column_to_predict(...)`).
    """
    resolved_table_name = _normalize_nonempty_str(table_name, "table_name")
    resolved_feature_key = (
        bundle.feature_key if feature_key is None else _normalize_nonempty_str(feature_key, "feature_key")
    )
    resolved_annotation_column = resolve_annotation_column_to_predict(
        sdata, bundle, table_name=resolved_table_name, annotation_column=annotation_column
    )
    pred_class_column = prediction_column(resolved_annotation_column)

    table = get_table(sdata, resolved_table_name)
    metadata = get_table_metadata(sdata, resolved_table_name)
    _validate_feature_matrix_compatible_with_bundle(table, resolved_feature_key, bundle)
    feature_matrix = table.obsm[resolved_feature_key]
    _validate_estimator_matches_feature_matrix(
        bundle,
        feature_matrix_n_features(feature_matrix, table.n_obs),
        resolved_feature_key,
    )

    # Resolve the requested regions against the table metadata so typos fail instead of being skipped silently.
    resolved_prediction_regions = _resolve_prediction_regions(prediction_regions, metadata.regions)
    prediction_scope_positions = _resolve_region_row_positions(
        table.obs,
        metadata.region_key,
        resolved_prediction_regions,
    )
    # Only the rows of the scope are read; those without finite features are skipped.
    predict_features, scope_finite = _read_rows_with_finite_features(feature_matrix, prediction_scope_positions)
    predicted_positions = np.asarray(prediction_scope_positions[scope_finite], dtype=np.int64)

    if predicted_positions.size:
        predicted_classes, predicted_confidences = _predict_classes_and_confidences(bundle.estimator, predict_features)
    else:
        predicted_classes = np.array([], dtype=np.int64)
        predicted_confidences = np.array([], dtype=np.float64)

    result = write_classifier_predictions(
        table,
        table_name=resolved_table_name,
        feature_key=resolved_feature_key,
        prediction_regions=resolved_prediction_regions,
        pred_class_column=pred_class_column,
        column_classes=prediction_classes_from_column_and_classifier(
            table,
            pred_class_column,
            classifier_class_colors=bundle.class_colors,
            annotation_column=resolved_annotation_column,
        ),
        predictions=ScopePredictions(
            prediction_scope_positions=prediction_scope_positions,
            predicted_positions=predicted_positions,
            predicted_classes=predicted_classes,
            predicted_confidences=predicted_confidences,
        ),
    )
    store_classifier_config_entry(
        table,
        build_classifier_config_entry(
            source="apply_classifier",
            pred_class_column=result.pred_class_column,
            annotation_column=resolved_annotation_column,
            feature_key=result.feature_key,
            prediction_regions=result.prediction_regions,
            prediction_timestamp=result.applied_at,
            prediction_scope=None,
            classifier_path=None if classifier_path is None else str(classifier_path),
            reason=None,
            model_provenance=bundle.model_provenance,
        ),
    )
    return result


def prediction_classes_from_annotations(table: AnnData, annotation_column: str) -> PredictionClasses:
    """Return the classes of the annotation column, with their colors, as those of its predictions.

    This is the rule for a classifier that was just trained on the
    annotations: the prediction column follows the annotation column. A class
    removed from the annotations also leaves the predictions, on every row.
    """
    annotation_colors = _annotation_class_colors(table, annotation_column)
    return PredictionClasses(classes=tuple(annotation_colors), colors=tuple(annotation_colors.values()))


def prediction_classes_from_column_and_classifier(
    table: AnnData,
    pred_class_column: str,
    *,
    classifier_class_colors: Mapping[Any, str],
    annotation_column: str,
) -> PredictionClasses:
    """Return the classes a prediction column gets from an exported classifier, with their colors.

    The function decides two things, and writes nothing:

    - **Classes:** those the prediction column has, then the classifier's
      other classes.
    - **Colors:** a class keeps the color it has in the table; a class that is
      new to the table gets its color from the classifier.

    Both parts below use one example. A classifier that knows `CD8+`, `CD14+`
    and `NK` is applied to region A only. The table already has predictions of
    `CD8+` and `unsure`, and `unsure` was since removed from the annotations.

    **Classes**

    An exported classifier predicts only the regions it is asked to, and the
    other regions keep their predictions. So the classes the column has must
    stay: `write_prediction_state(...)`, which writes the predictions, drops
    every prediction whose class is not among the returned ones::

                     prediction column
        row  region  before applying  after applying  what happens
        0    A       CD8+             CD14+           predicted again
        1    A       unsure           CD8+            predicted again
        2    B       CD8+             CD8+            kept, not in region A
        3    B       unsure           unsure          kept, not in region A

        classes the column has          CD8+, unsure
        + classifier's other classes    CD14+, NK
        = returned classes              CD8+, unsure, CD14+, NK

    Without `unsure` among the classes, row 3 would lose its prediction. `NK`
    is among them although no object is predicted as `NK`.

    **Colors**

    Each class takes the first of these colors that it has:

    1. its color in the annotation column, if the table has that column;
    2. its color in the prediction column, unless another class has it;
    3. its color in the classifier, unless another class has it;
    4. the first default color that no class has, neither in the annotations
       nor in the predictions.

    "Step" is the number in this list that gives the class its color::

                          colors before applying            after applying
        class    annotations  predictions  classifier    predictions  step
        CD8+     yellow       yellow       blue          yellow       1
        unsure   -            magenta      -             magenta      2
        CD14+    -            -            red           red          3
        NK       -            -            yellow        cyan         4

    `NK` cannot have yellow, because `CD8+` has it. The first default color
    that no class has is cyan.

    Prediction colors that do not fit the classes, for example because their
    number differs, are not used.

    Parameters
    ----------
    table
        The table the classifier is applied to.
    pred_class_column
        The prediction column. The table does not need to have it yet.
    classifier_class_colors
        The classes the classifier knows, each with its color
        (`ClassifierExportBundle.class_colors`).
    annotation_column
        The annotation column, for the colors of its classes. The table does
        not need to have it.
    """
    existing_columns = _read_existing_prediction_columns(table, pred_class_column)
    existing_classes: list[object] = [] if existing_columns is None else existing_columns[0].cat.categories.tolist()
    classes = list(existing_classes)
    for class_value in classifier_class_colors:
        if class_value not in classes:
            classes.append(class_value)

    # One source of colors at a time, for all classes, so that a class never
    # takes a color that a later class has in a source that comes first.
    class_colors: dict[object, str] = {}
    if annotation_column in table.obs:
        class_colors = _annotation_class_colors(table, annotation_column)
    palette_source, pred_palette = resolve_table_categorical_palette(
        table=table,
        column_name=pred_class_column,
        categories=existing_classes,
    )
    if palette_source == "stored":
        _add_free_class_colors(class_colors, dict(zip(existing_classes, pred_palette, strict=True)))
    _add_free_class_colors(class_colors, classifier_class_colors)
    for class_value in classes:
        if class_value not in class_colors:
            class_colors[class_value] = next_unused_default_color(list(class_colors.values()))

    # `class_colors` also has the annotation classes that are not predicted.
    return PredictionClasses(
        classes=tuple(classes),
        colors=tuple(class_colors[class_value] for class_value in classes),
    )


def _add_free_class_colors(class_colors: dict[object, str], candidates: Mapping[Any, str]) -> None:
    """Add to `class_colors` the candidates whose class has no color yet, and whose color no class has."""
    used_colors = {to_rgba(color) for color in class_colors.values()}
    for class_value, color in candidates.items():
        if class_value not in class_colors and to_rgba(color) not in used_colors:
            class_colors[class_value] = color
            used_colors.add(to_rgba(color))


def _annotation_class_colors(table: AnnData, annotation_column: str) -> dict[object, str]:
    """Return the color of each class of the annotation column, in the column's order."""
    annotation_values = table.obs[annotation_column]
    if not isinstance(annotation_values.dtype, pd.CategoricalDtype):
        raise ObjectClassificationStateError(
            f"Annotation column `{annotation_column}` must use a categorical dtype. "
            f"Observed dtype: `{annotation_values.dtype}`."
        )
    annotation_classes = annotation_values.cat.categories.tolist()
    _, colors = resolve_table_categorical_palette(
        table=table,
        column_name=annotation_column,
        categories=annotation_classes,
    )
    return dict(zip(annotation_classes, colors, strict=True))


def write_classifier_predictions(
    table: AnnData,
    *,
    table_name: str,
    feature_key: str,
    prediction_regions: tuple[str, ...],
    column_classes: PredictionClasses,
    predictions: ScopePredictions,
    pred_class_column: str,
) -> ClassifierApplyResult:
    """Write one prediction result (`write_prediction_state(...)`) and summarize it.

    `table_name`, `feature_key` and `prediction_regions` only go into the
    summary.
    """
    prediction_state_change = write_prediction_state(
        table,
        pred_class_column,
        column_classes=column_classes,
        predictions=predictions,
    )

    return ClassifierApplyResult(
        table_name=table_name,
        feature_key=feature_key,
        prediction_regions=prediction_regions,
        n_predicted_rows=int(predictions.predicted_positions.size),
        n_skipped_feature_invalid_rows=int(
            predictions.prediction_scope_positions.size - predictions.predicted_positions.size
        ),
        pred_class_column=pred_class_column,
        pred_confidence_column=prediction_confidence_column(pred_class_column),
        prediction_state_change=prediction_state_change,
        applied_at=datetime.now(UTC).isoformat(),
    )


def _validate_feature_matrix_compatible_with_bundle(
    table: AnnData,
    feature_key: str,
    bundle: ClassifierExportBundle,
) -> None:
    """Validate that a target feature matrix can be used with a classifier bundle.

    The target matrix source kind does not need to match the bundle source
    kind. For example, a classifier trained from Harpy-generated metadata can
    be applied to a custom `.obsm` matrix when both declare the exact same
    ordered `feature_columns` schema and the live matrix width matches that
    schema.

    Matching dimensions alone are not sufficient. A bundle expecting
    `("area", "mean")` is compatible with a target custom matrix declaring
    `("area", "mean")`, but not with one declaring `("mean", "area")`, even
    though both matrices have two columns. The estimator must receive the same
    feature meaning in each column position that it saw during training.
    """
    if feature_key not in table.obsm:
        raise ValueError(f"Feature matrix `{feature_key}` is not available in `.obsm`.")
    feature_metadata = _get_feature_metadata(table, feature_key)
    target_source_kind = normalize_feature_matrix_source_kind(feature_metadata)
    custom_obsm_involved = (
        bundle.source_kind == CUSTOM_OBSM_SOURCE_KIND or target_source_kind == CUSTOM_OBSM_SOURCE_KIND
    )
    target_feature_columns = normalize_feature_columns(feature_metadata)
    if target_feature_columns != bundle.feature_columns:
        if custom_obsm_involved:
            raise ValueError(
                f"Custom feature matrix `{feature_key}` columns do not match the classifier bundle feature schema. "
                "Custom matrices require the same `feature_columns` in the same order. "
                "Register/select a matching matrix or retrain the classifier."
            )
        raise ValueError(f"Feature matrix `{feature_key}` columns do not match the classifier bundle feature schema.")

    _validate_current_feature_matrix_matches_columns(
        table,
        feature_key,
        target_feature_columns,
        custom_obsm=custom_obsm_involved,
    )


def _validate_current_feature_matrix_matches_columns(
    table: AnnData,
    feature_key: str,
    feature_columns: tuple[str, ...],
    *,
    custom_obsm: bool = False,
) -> None:
    try:
        n_features = feature_matrix_n_features(table.obsm[feature_key], table.n_obs)
    except KeyError as error:
        raise ValueError(f"Feature matrix `{feature_key}` is not available in `.obsm`.") from error

    if n_features != len(feature_columns):
        raise ValueError(
            _format_feature_matrix_width_mismatch_error(
                feature_key,
                n_features=n_features,
                metadata_n_features=len(feature_columns),
                custom_obsm=custom_obsm,
            )
        )


def _validate_estimator_matches_feature_matrix(
    bundle: ClassifierExportBundle,
    n_features: int,
    feature_key: str,
) -> None:
    estimator_feature_count = getattr(bundle.estimator, "n_features_in_", None)
    if estimator_feature_count is not None and int(estimator_feature_count) != n_features:
        raise ValueError(
            f"Feature matrix `{feature_key}` has {n_features} column(s), but the classifier "
            f"estimator expects {int(estimator_feature_count)} feature column(s)."
        )


def _format_feature_matrix_width_mismatch_error(
    feature_key: str,
    *,
    n_features: int,
    metadata_n_features: int,
    custom_obsm: bool,
) -> str:
    if custom_obsm:
        return (
            f"Custom feature matrix `{feature_key}` has {n_features} column(s), but its metadata describes "
            f"{metadata_n_features} feature column(s). Custom matrices require the live `.obsm` width to match "
            "the registered `feature_columns`. Register/select a matching matrix or retrain the classifier."
        )
    return (
        f"Feature matrix `{feature_key}` has {n_features} column(s), but its metadata describes "
        f"{metadata_n_features} feature column(s)."
    )


def _resolve_prediction_regions(
    prediction_regions: Sequence[str] | None,
    table_regions: tuple[str, ...],
) -> tuple[str, ...]:
    if prediction_regions is None:
        return table_regions
    if isinstance(prediction_regions, str):
        prediction_regions = (prediction_regions,)

    normalized_regions = tuple(dict.fromkeys(str(region) for region in prediction_regions))
    if not normalized_regions:
        raise ValueError("prediction_regions must contain at least one region when provided.")
    if any(not region for region in normalized_regions):
        raise ValueError("prediction_regions must not contain empty region names.")

    missing_regions = sorted(set(normalized_regions).difference(table_regions))
    if missing_regions:
        raise ValueError(f"Table does not contain prediction region(s): {missing_regions}.")
    return normalized_regions


def _predict_classes_and_confidences(estimator: Any, features: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return each row's predicted class and its probability, with one pass over the forest.

    For a single-output classifier, `predict(...)` is
    `classes_[argmax(predict_proba(...))]`, so calling both would run every
    tree twice.
    """
    pred_proba = np.asarray(estimator.predict_proba(features), dtype=np.float64)
    best = np.argmax(pred_proba, axis=1)
    # The classes keep the kind the estimator learned: names or integers.
    predicted_classes = np.asarray(estimator.classes_).take(best)
    return predicted_classes, pred_proba.max(axis=1)


def _normalize_nonempty_str(value: str, name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{name} must not be empty.")
    return normalized


def _get_finite_feature_row_mask(feature_matrix: Any) -> BoolArray:
    if issparse(feature_matrix):
        finite_data_mask = np.isfinite(feature_matrix.data)
        if bool(finite_data_mask.all()):
            return np.ones(feature_matrix.shape[0], dtype=bool)

        invalid_rows = np.unique(feature_matrix.tocoo().row[~finite_data_mask])
        valid_row_mask = np.ones(feature_matrix.shape[0], dtype=bool)
        valid_row_mask[invalid_rows] = False
        return valid_row_mask

    finite_feature_mask = np.isfinite(np.asarray(feature_matrix, dtype=np.float64))
    return np.asarray(finite_feature_mask.all(axis=1), dtype=bool)


def _read_rows_with_finite_features(matrix: Any, positions: TableRowPositions) -> tuple[Any, BoolArray]:
    """Read the rows at `positions` into memory, and return those whose features are all finite, with that mask.

    This is the only place where Object Classification reads feature values:
    in the widget's classifier worker, and in headless `apply_classifier(...)`.
    The widget's main thread reads none.
    """
    # As in `feature_matrix_n_features(...)`, a 1-D matrix counts as one column.
    if isinstance(matrix, (np.ndarray, da.Array)) and matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    # The feature values of these rows are read into memory here.
    rows = read_matrix_rows(matrix, positions)
    if not issparse(rows):
        rows = np.asarray(rows, dtype=np.float64)
    finite = _get_finite_feature_row_mask(rows)
    return rows[finite], finite


def _resolve_region_row_positions(obs: pd.DataFrame, region_key: str, regions: tuple[str, ...]) -> TableRowPositions:
    if not regions:
        return np.array([], dtype=np.int64)
    if len(regions) == 1:
        region_mask = (obs[region_key] == regions[0]).to_numpy(dtype=bool, copy=False)
    else:
        region_mask = obs[region_key].isin(regions).to_numpy(dtype=bool, copy=False)
    return np.asarray(np.flatnonzero(region_mask), dtype=np.int64)


def _normalize_prediction_regions(value: object) -> tuple[str, ...]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            return ()
        value = value.tolist()
    if isinstance(value, (list, tuple)) and all(isinstance(region, str) for region in value):
        return tuple(value)
    return ()


def _get_feature_metadata(table: AnnData, feature_key: str) -> dict[str, object]:
    feature_matrices = table.uns.get(_FEATURE_MATRICES_KEY)
    if not isinstance(feature_matrices, Mapping):
        raise ValueError(
            f"Feature matrix `{feature_key}` is missing Harpy metadata in `.uns[{_FEATURE_MATRICES_KEY!r}]`."
        )

    feature_metadata = feature_matrices.get(feature_key)
    if not isinstance(feature_metadata, Mapping):
        raise ValueError(
            f"Feature matrix `{feature_key}` is missing Harpy metadata in "
            f"`.uns[{_FEATURE_MATRICES_KEY!r}][{feature_key!r}]`."
        )
    normalize_feature_matrix_source_kind(feature_metadata)
    return dict(feature_metadata)


def clear_predictions_for_row_positions(
    table: AnnData,
    prediction_scope_positions: TableRowPositions,
    *,
    pred_class_column: str,
) -> PredictionStateChange:
    """Clear stale predictions when no replacement result can be produced.

    Object Classification uses this boundary when its current inputs are not
    eligible for training. Existing predictions for the affected rows must not
    remain visible as though they were current. Clearing assigns missing class
    and confidence values. The classes of the prediction column and their
    colors stay as they are.

    If prediction state is already absent, clearing is a no-op: requesting a
    clear must not create prediction columns.

    Parameters
    ----------
    table
        AnnData table containing the prediction state.
    prediction_scope_positions
        Table row positions of every row of the prediction scope, whose
        existing predictions must be cleared.
    pred_class_column
        Observation column containing categorical prediction classes. Its
        confidence column is `prediction_confidence_column(pred_class_column)`.

    Returns
    -------
    PredictionStateChange
        Flags identifying the prediction columns that changed; the palette
        never changes.
    """
    existing_columns = _read_existing_prediction_columns(table, pred_class_column)
    # Clearing removes existing prediction values; it must not create the
    # class or confidence column merely because clear was requested.
    if existing_columns is None:
        return PredictionStateChange(
            pred_class_changed=False,
            pred_confidence_changed=False,
            palette_changed=False,
        )

    current_pred_class, current_pred_confidence = existing_columns
    replacement_pred_class = current_pred_class.copy()
    replacement_pred_confidence = current_pred_confidence.copy()
    replacement_pred_class.iloc[prediction_scope_positions] = pd.NA
    replacement_pred_confidence.iloc[prediction_scope_positions] = np.nan

    pred_class_changed = not replacement_pred_class.equals(current_pred_class)
    pred_confidence_changed = not replacement_pred_confidence.equals(current_pred_confidence)
    if pred_class_changed:
        table.obs[pred_class_column] = replacement_pred_class
    if pred_confidence_changed:
        table.obs[prediction_confidence_column(pred_class_column)] = replacement_pred_confidence
    return PredictionStateChange(
        pred_class_changed=pred_class_changed,
        pred_confidence_changed=pred_confidence_changed,
        palette_changed=False,
    )


def write_prediction_state(
    table: AnnData,
    pred_class_column: str,
    *,
    column_classes: PredictionClasses,
    predictions: ScopePredictions,
) -> PredictionStateChange:
    """Write one prediction result for a scope into the prediction columns.

    1. Start from the existing prediction and confidence columns, or from new
       ones without predictions.
    2. A row whose class is not among `column_classes` loses its class and its
       confidence, also outside the scope.
    3. The prediction column gets exactly `column_classes` as its categories,
       in that order.
    4. Every row of the scope loses its old prediction, also a row that gets
       no new one because it lacks finite features. Otherwise its old
       prediction would look like a result of this run.
    5. The predicted rows get their new class and confidence. The other rows
       of the scope stay empty.
    6. Only what changed is stored, the colors of `column_classes` included.

    So a row outside the scope keeps its prediction, unless step 2 applies.
    See `docs/development/annotation_columns.md` for the whole contract.

    Parameters
    ----------
    table
        AnnData table that holds, or gets, the prediction columns.
    pred_class_column
        The column of predicted classes. The confidences go to
        `prediction_confidence_column(pred_class_column)`, and the colors to
        `uns[f"{pred_class_column}_colors"]`.
    column_classes
        The classes of the prediction column after the write, with their
        colors. Every predicted class must be one of them.
    predictions
        The scope, and the predictions of its rows.

    Returns
    -------
    PredictionStateChange
        Whether the classes, the confidences and the colors changed.
    """
    unknown_classes = set(predictions.predicted_classes.tolist()).difference(column_classes.classes)
    if unknown_classes:
        raise ValueError(f"Predicted classes {sorted(map(str, unknown_classes))} are not among `column_classes`.")

    categories = list(column_classes.classes)
    colors = list(column_classes.colors)
    pred_confidence_column = prediction_confidence_column(pred_class_column)
    colors_key = _pred_class_colors_key(pred_class_column)

    # 1. Start from the existing columns, or from new ones without predictions.
    existing_columns = _read_existing_prediction_columns(table, pred_class_column)
    if existing_columns is None:
        pred_class = pd.Series(
            pd.Categorical([pd.NA] * table.n_obs, categories=categories),
            index=table.obs.index,
            name=pred_class_column,
        )
        pred_confidence = pd.Series(
            np.full(table.n_obs, np.nan, dtype=np.float64),
            index=table.obs.index,
            name=pred_confidence_column,
        )
    else:
        pred_class = existing_columns[0].copy()
        pred_confidence = existing_columns[1].copy()

    # 2. Drop the predictions whose class the column no longer has.
    has_dropped_class = pred_class.notna() & ~pred_class.isin(categories)
    dropped_positions = np.flatnonzero(has_dropped_class.to_numpy(dtype=bool))
    pred_class.iloc[dropped_positions] = pd.NA
    pred_confidence.iloc[dropped_positions] = np.nan

    # 3. Give the column its classes. No row has a class that goes away here.
    pred_class = pred_class.cat.set_categories(categories)

    # 4. Clear the scope.
    pred_class.iloc[predictions.prediction_scope_positions] = pd.NA
    pred_confidence.iloc[predictions.prediction_scope_positions] = np.nan

    # 5. Write the predicted rows.
    if predictions.predicted_positions.size:
        pred_class.iloc[predictions.predicted_positions] = predictions.predicted_classes
        pred_confidence.iloc[predictions.predicted_positions] = predictions.predicted_confidences

    # 6. Store only what changed.
    pred_class_changed = existing_columns is None or not pred_class.equals(existing_columns[0])
    pred_confidence_changed = existing_columns is None or not pred_confidence.equals(existing_columns[1])
    palette_changed = normalize_color_sequence(table.uns.get(colors_key)) != colors
    if pred_class_changed:
        table.obs[pred_class_column] = pred_class
    if pred_confidence_changed:
        table.obs[pred_confidence_column] = pred_confidence
    if palette_changed:
        table.uns[colors_key] = colors

    return PredictionStateChange(
        pred_class_changed=pred_class_changed,
        pred_confidence_changed=pred_confidence_changed,
        palette_changed=palette_changed,
    )


def _read_existing_prediction_columns(
    table: AnnData,
    pred_class_column: str,
) -> tuple[pd.Series, pd.Series] | None:
    """Return the prediction column and its confidence column, or `None` when neither exists.

    The values themselves are not checked; `validate_prediction_columns(...)`
    does that.
    """
    pred_confidence_column = prediction_confidence_column(pred_class_column)
    has_pred_class = pred_class_column in table.obs
    has_pred_confidence = pred_confidence_column in table.obs
    if not has_pred_class and not has_pred_confidence:
        return None
    if has_pred_class != has_pred_confidence:
        raise ObjectClassificationStateError(
            f"`{pred_class_column}` and `{pred_confidence_column}` must either both exist or both be absent."
        )

    current_pred_class = table.obs[pred_class_column]
    if not isinstance(current_pred_class.dtype, pd.CategoricalDtype):
        raise ObjectClassificationStateError(
            f"`{pred_class_column}` must use a categorical dtype before predictions can be updated."
        )
    current_pred_confidence = table.obs[pred_confidence_column]
    if not pd.api.types.is_float_dtype(current_pred_confidence.dtype):
        raise ObjectClassificationStateError(
            f"`{pred_confidence_column}` must use a floating-point dtype before predictions can be updated."
        )
    return current_pred_class, current_pred_confidence


def _pred_class_colors_key(column_name: str) -> str:
    return f"{column_name}_colors"

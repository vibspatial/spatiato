"""Primary-label viewer styling used by object classification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

from spatiato.core.class_palette import (
    DEFAULT_NEUTRAL_COLOR,
    read_class_values,
    read_classes,
    resolve_table_categorical_palette,
)
from spatiato.core.object_classification.columns import prediction_column, prediction_confidence_column
from spatiato.core.spatialdata import (
    SpatialDataTableMetadata,
    get_table,
    get_table_metadata,
)
from spatiato.viewer._styling import MISSING_CONTINUOUS_COLOR
from spatiato.viewer.adapter import ViewerAdapter
from spatiato.viewer.labels_colormap import (
    _TRANSPARENT_RGBA,
    CompactLabelColormap,
    compact_categorical_label_colormap_from_values,
    compact_continuous_label_colormap_from_values,
)
from spatiato.viewer.labels_styling import _build_labels_features, _get_region_rows_by_instance

if TYPE_CHECKING:
    from anndata import AnnData
    from napari.layers import Labels
    from spatialdata import SpatialData

    from spatiato.widgets.object_classification.annotation_controller import ObjectAnnotationChange

# What the labels layer is colored by. The column each stands for follows from
# the annotation column, see `color_by_column(...)`.
ColorBy = Literal["annotations", "predictions", "confidence"]
COLOR_BY_ANNOTATIONS: ColorBy = "annotations"
COLOR_BY_PREDICTIONS: ColorBy = "predictions"
COLOR_BY_CONFIDENCE: ColorBy = "confidence"
COLOR_BY_OPTIONS: tuple[ColorBy, ...] = (
    COLOR_BY_ANNOTATIONS,
    COLOR_BY_PREDICTIONS,
    COLOR_BY_CONFIDENCE,
)

PRED_CONFIDENCE_COLORMAP = "plasma"


def color_by_column(color_by: ColorBy, annotation_column: str) -> str:
    """Return the table column the labels are colored by, such as `cd8_pred` for the predictions of `cd8`."""
    if color_by == COLOR_BY_ANNOTATIONS:
        return annotation_column
    pred_class_column = prediction_column(annotation_column)
    if color_by == COLOR_BY_PREDICTIONS:
        return pred_class_column
    return prediction_confidence_column(pred_class_column)


class ClassStateError(ValueError):
    """Raised when Object Classification class state is invalid for styling."""


class ViewerStylingController:
    """Manage labels-layer styling from an annotation column and its predictions.

    The colors of the classes, in the annotations and in the predictions, are
    those stored in the table; see `docs/development/annotation_columns.md`.
    """

    def __init__(self, viewer_adapter: ViewerAdapter) -> None:
        self._viewer_adapter = viewer_adapter
        self._labels_layer: Any | None = None
        self._selected_spatialdata: SpatialData | None = None
        self._selected_labels_name: str | None = None
        self._selected_coordinate_system: str | None = None
        self._selected_table_name: str | None = None
        self._selected_table_metadata: SpatialDataTableMetadata | None = None
        # `None` while no annotation column is chosen: the labels are then neutral.
        self._selected_annotation_column: str | None = None
        self._color_by: ColorBy = COLOR_BY_ANNOTATIONS

    @property
    def color_by(self) -> ColorBy:
        """Return the current labels-layer coloring mode."""
        return self._color_by

    @property
    def labels_layer(self) -> Any | None:
        """Return the currently styled labels layer, if any."""
        return self._labels_layer

    def bind(
        self,
        sdata: SpatialData | None,
        labels_name: str | None,
        table_name: str | None,
        coordinate_system: str | None = None,
        *,
        annotation_column: str | None,
    ) -> None:
        """Bind styling to the selected labels layer, and to an annotation column of the selected table.

        The classes of the column are names or positive integers. The table
        does not need to have the column, or its predictions, yet. Without an
        annotation column, a label with a table row is neutral, and one
        without is transparent, as it is with a column.
        """
        next_layer = None
        if sdata is not None and labels_name is not None:
            next_layer = self._viewer_adapter.get_loaded_primary_labels_layer(
                sdata,
                labels_name,
                coordinate_system,
            )

        next_table_metadata = None
        if sdata is not None and table_name is not None:
            next_table_metadata = get_table_metadata(sdata, table_name)

        self._labels_layer = next_layer
        self._selected_spatialdata = sdata
        self._selected_labels_name = labels_name
        self._selected_coordinate_system = coordinate_system
        self._selected_table_name = table_name
        self._selected_table_metadata = next_table_metadata
        self._selected_annotation_column = annotation_column

    def set_color_by(self, color_by: ColorBy) -> None:
        """Set the active coloring mode for the bound labels layer."""
        if color_by not in COLOR_BY_OPTIONS:
            raise ValueError(f"Unsupported color mode `{color_by}`.")

        self._color_by = color_by

    def refresh(self) -> None:
        """Refresh labels-layer colors and features from the current table state."""
        if self._labels_layer is None:
            return

        feature_rows = self._get_region_feature_rows()
        self.refresh_layer_colors(feature_rows=feature_rows)
        self.refresh_layer_features(feature_rows=feature_rows)

    def refresh_layer_colors(self, *, feature_rows: pd.DataFrame | None = None) -> None:
        """Apply the current `color_by` mode to the bound labels layer.

        Direct annotation happy paths should use row-scoped refresh helpers
        instead. Prediction color repainting should reach this full refresh path
        when the classifier actually writes predictions, via
        `ObjectClassificationWidget._on_classifier_prediction_state_changed()`.
        """
        if self._labels_layer is None:
            return

        if feature_rows is None:
            feature_rows = self._get_region_feature_rows()

        default_color = self._get_not_in_table_color()
        if self._selected_annotation_column is None:
            # There are no classes to color by, so only show which labels have a
            # table row. Every object gets a missing value and is drawn neutral; a
            # label without a row is not in the series and gets `default_color`.
            missing_values = pd.Series(
                pd.Categorical([pd.NA] * len(feature_rows), categories=[]),
                index=feature_rows.index,
            )
            self._labels_layer.colormap = compact_categorical_label_colormap_from_values(
                missing_values,
                categories=[],
                palette=[],
                default_color=default_color,
                missing_color=DEFAULT_NEUTRAL_COLOR,
                background_value=0,
            )
            return

        color_column = self._column(self._color_by)
        if self._color_by == COLOR_BY_CONFIDENCE:
            self._labels_layer.colormap = compact_continuous_label_colormap_from_values(
                feature_rows[color_column],
                colormap_name=PRED_CONFIDENCE_COLORMAP,
                missing_color=MISSING_CONTINUOUS_COLOR,
                default_color=default_color,
                value_range=(0.0, 1.0),
            )
        else:
            class_values_by_instance = feature_rows[color_column]

            # Object-classification values are classes, not colors. Resolve
            # them through the class palette stored in table `.uns`; generic
            # styled-labels coloring intentionally uses a separate color path.
            class_color_lookup = self._get_class_color_lookup(
                color_column,
                observed_class_values=class_values_by_instance,
            )

            categories = list(class_color_lookup)
            class_values = pd.Series(
                pd.Categorical(
                    class_values_by_instance,
                    categories=categories,
                ),
                index=class_values_by_instance.index,
                name=class_values_by_instance.name,
            )
            self._labels_layer.colormap = compact_categorical_label_colormap_from_values(
                class_values,
                categories=categories,
                palette=[class_color_lookup[category] for category in categories],
                default_color=default_color,
                missing_color=DEFAULT_NEUTRAL_COLOR,
                background_value=0,
            )

    def refresh_layer_features(self, *, feature_rows: pd.DataFrame | None = None) -> None:
        """Expose current label and prediction values as napari layer features."""
        if self._labels_layer is None:
            return

        if feature_rows is None:
            feature_rows = self._get_region_feature_rows()

        instance_key = "instance_id"  # defensive fallback for the no metadata case.
        if self._selected_table_metadata is not None:
            instance_key = self._selected_table_metadata.instance_key
        self._labels_layer.features = _build_labels_features(
            feature_rows,
            instance_key=instance_key,
        )

    def refresh_annotated_object(self, change: ObjectAnnotationChange) -> bool:
        """Refresh the color and the features of one object whose class changed.

        Returns ``True`` when the row-scoped update was fully applied. Returns
        ``False`` when the caller should fall back to a normal full refresh.
        """
        if self._labels_layer is None or self._color_by != COLOR_BY_ANNOTATIONS:
            return False

        feature_rows = self._build_annotated_object_features(change)
        if feature_rows is None:
            return False

        self._refresh_compact_annotated_object(change, feature_rows)
        return True

    def _refresh_compact_annotated_object(
        self,
        change: ObjectAnnotationChange,
        feature_rows: pd.DataFrame,
    ) -> bool:
        colormap = getattr(self._labels_layer, "colormap", None)
        if not isinstance(colormap, CompactLabelColormap):
            raise RuntimeError(
                "Cannot update the color of one annotated object: the labels layer is not using CompactLabelColormap."
            )

        refresh = self._labels_layer.refresh

        instance_id = int(change.instance_id)
        class_name = change.class_name
        if class_name is None:
            # Clearing the class does not remove the object from the table: its row
            # stays, without a class. Color it as unlabeled (neutral), not
            # as an object without a table row (transparent).
            result = colormap.set_label_missing(instance_id)
        else:
            class_color_lookup = self._get_valid_annotation_color_lookup()
            if class_color_lookup is None:
                raise RuntimeError("Cannot update the color of one annotated object without the annotation column.")
            class_color = class_color_lookup.get(class_name)
            if class_color is None:
                raise RuntimeError(
                    f"Cannot update the color of one annotated object: class `{class_name}` has no color."
                )
            result = colormap.set_label_value(instance_id, class_name, value_color=class_color)

        self._labels_layer.features = feature_rows
        if result.texture_table_changed or _colors_labels_by_label_id_on_gpu(self._labels_layer):
            # Vispy rebuilds and uploads its color lookup texture only on a
            # colormap event:
            # - a brand-new class appends a texture-code -> RGBA row;
            # - for 8/16-bit labels the texture maps label ids to RGBA directly,
            #   so every edit changes it.
            # For larger dtypes, existing-class edits only change the texture
            # codes of the edited label, which the refresh below recodes.
            self._labels_layer.events.colormap()
        # The colormap object was updated in place; repaint the layer without
        # asking napari to recompute the layer extent.
        refresh(extent=False)
        return True

    def refresh_annotated_object_features(self, change: ObjectAnnotationChange) -> bool:
        """Refresh the features of one object whose class changed, without repainting label colors.

        This is the direct-annotation fast path for coloring by predictions or
        confidence: annotation changes the annotation column, while those
        colors are refreshed only when the classifier writes predictions.
        """
        if self._labels_layer is None:
            return False

        feature_rows = self._build_annotated_object_features(change)
        if feature_rows is None:
            return False

        self._labels_layer.features = feature_rows
        return True

    def _build_annotated_object_features(self, change: ObjectAnnotationChange) -> pd.DataFrame | None:
        features = getattr(self._labels_layer, "features", None)
        if not isinstance(features, pd.DataFrame) or features.empty:
            return None
        annotation_column = self._column(COLOR_BY_ANNOTATIONS)
        if "index" not in features or annotation_column not in features:
            return None

        feature_index = pd.to_numeric(features["index"], errors="coerce")
        matching_rows = feature_index == int(change.instance_id)
        if int(matching_rows.sum()) != 1:
            return None

        updated_features = features.copy()
        updated_features.loc[matching_rows, annotation_column] = (
            pd.NA if change.class_name is None else change.class_name
        )
        return updated_features

    def _get_valid_annotation_color_lookup(self) -> dict[str | int, np.ndarray] | None:
        table = self._get_bound_table()
        annotation_column = self._column(COLOR_BY_ANNOTATIONS)
        if table is None or annotation_column not in table.obs:
            return None

        return self._get_class_color_lookup(annotation_column)

    def _column(self, color_by: ColorBy) -> str:
        """Return the column that `color_by` stands for, for the bound annotation column."""
        if self._selected_annotation_column is None:
            raise RuntimeError("Bind an annotation column before styling labels.")
        return color_by_column(color_by, self._selected_annotation_column)

    def _get_bound_table(self) -> AnnData | None:
        if self._selected_spatialdata is None or self._selected_table_name is None:
            return None

        return get_table(self._selected_spatialdata, self._selected_table_name)

    def _get_not_in_table_color(self) -> Any:
        """Return the color for labels without a row in the bound table.

        Those labels are transparent, matching generic styled-labels coloring.
        Without a bound table there are no rows to contrast with, so every
        foreground label stays neutral instead of disappearing.
        """
        if self._selected_table_metadata is None or self._get_bound_table() is None:
            return DEFAULT_NEUTRAL_COLOR
        return _TRANSPARENT_RGBA

    def _get_region_rows_by_instance(self) -> pd.DataFrame:
        table = self._get_bound_table()
        metadata = self._selected_table_metadata
        if table is None or metadata is None or self._selected_labels_name is None:
            return pd.DataFrame(index=pd.Index([], dtype="int64", name="index"))

        region_rows, _ = _get_region_rows_by_instance(table, metadata, self._selected_labels_name)
        return region_rows

    def _get_region_feature_rows(self) -> pd.DataFrame:
        """Return normalized labels features for the selected segmentation region.

        The returned rows are indexed by label/instance id and include the
        annotation column, its prediction column and its confidence column,
        also those the table does not have yet, without values. Without an
        annotation column, the rows have no columns. This is scoped to the
        currently selected labels element, not necessarily the complete table.
        """
        region_rows = self._get_region_rows_by_instance()
        feature_rows = pd.DataFrame(index=region_rows.index.astype("int64", copy=False))
        feature_rows.index.name = "index"
        if self._selected_annotation_column is None:
            return feature_rows

        for class_column in (self._column(COLOR_BY_ANNOTATIONS), self._column(COLOR_BY_PREDICTIONS)):
            if class_column in region_rows:
                try:
                    feature_rows[class_column] = read_class_values(region_rows[class_column], column_name=class_column)
                except ValueError as error:
                    raise ClassStateError(str(error)) from error
            else:
                feature_rows[class_column] = pd.Series(
                    pd.NA,
                    index=feature_rows.index,
                    dtype="Int64",
                )

        confidence_column = self._column(COLOR_BY_CONFIDENCE)
        if confidence_column in region_rows:
            feature_rows[confidence_column] = _to_numeric_values(
                region_rows[confidence_column],
                confidence_column,
            )
        else:
            feature_rows[confidence_column] = pd.Series(
                np.nan,
                index=feature_rows.index,
                dtype="float64",
            )

        return feature_rows

    def _get_class_color_lookup(
        self,
        class_column: str,
        *,
        observed_class_values: pd.Series | None = None,
    ) -> dict[str | int, np.ndarray]:
        """Return the RGBA of each class of an annotation or prediction column, without mutating table state.

        The colors are those stored with the column itself. When they are
        missing or do not fit the classes, each class gets the default color
        of its position, for display only.
        """
        table = self._get_bound_table()
        observed_classes: set[str | int] = set()
        if observed_class_values is not None:
            observed_classes = set(observed_class_values.dropna().unique().tolist())

        if table is None or class_column not in table.obs:
            if not observed_classes:
                return {}
            raise ClassStateError(
                f"Cannot style labels by `{class_column}` because the selected table is unavailable or does "
                "not contain the required categorical class column."
            )

        try:
            classes = read_classes(table.obs[class_column], column_name=class_column)
        except ValueError as error:
            raise ClassStateError(str(error)) from error
        unknown_classes = observed_classes.difference(classes)
        if unknown_classes:
            raise ClassStateError(
                f"Cannot style labels by `{class_column}` because observed classes "
                f"{sorted(map(str, unknown_classes))} are not declared as categories in the selected table column."
            )

        _, colors = resolve_table_categorical_palette(
            table=table,
            column_name=class_column,
            categories=classes,
        )
        return {class_value: _rgba_array(color) for class_value, color in zip(classes, colors, strict=True)}


def _colors_labels_by_label_id_on_gpu(layer: Labels) -> bool:
    """Return whether napari colors this labels layer by label id on the GPU.

    For 8- and 16-bit labels, napari uploads the label ids unchanged and vispy
    looks up each label's RGBA in a texture built from the colormap, which is
    rebuilt only on `layer.events.colormap`. Larger dtypes are recoded to
    texture codes on the CPU for every refreshed slice.
    """
    return np.dtype(layer.data.dtype).itemsize <= 2


def _to_numeric_values(values: pd.Series, column_name: str) -> pd.Series:
    numeric_values = pd.to_numeric(values, errors="coerce").astype("float64")
    numeric_values.name = column_name
    return numeric_values


def _rgba_array(color: Any) -> np.ndarray:
    return np.asarray(to_rgba(color), dtype=np.float32)

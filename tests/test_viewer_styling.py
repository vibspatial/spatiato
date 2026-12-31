from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from matplotlib import colormaps
from matplotlib.colors import to_rgba
from napari.utils.colormaps import DirectLabelColormap
from spatialdata import SpatialData

import spatiato.widgets.object_classification.viewer_styling as viewer_styling_module
from spatiato.core.class_palette import (
    DEFAULT_NEUTRAL_COLOR,
    default_categorical_colors,
)
from spatiato.core.object_classification.annotation import AnnotationStateChange
from spatiato.viewer.labels_colormap import CompactLabelColormap
from spatiato.widgets.object_classification.annotation_controller import ObjectAnnotationChange
from spatiato.widgets.object_classification.viewer_styling import (
    COLOR_BY_ANNOTATIONS,
    COLOR_BY_CONFIDENCE,
    COLOR_BY_OPTIONS,
    COLOR_BY_PREDICTIONS,
    ViewerStylingController,
    color_by_column,
)

# The annotation column of these tests, and what is derived from its name.
COLUMN = "cell_type"
COLORS_KEY = "cell_type_colors"
PRED_CLASS_COLUMN = "cell_type_pred"
PRED_CONFIDENCE_COLUMN = "cell_type_pred_confidence"
PRED_CLASS_COLORS_KEY = "cell_type_pred_colors"

# The colors the classes are stored with, unless a test gives others.
CLASS_COLORS = {"CD8+": "#e41a1c", "other": "#377eb8", "NK": "#4daf4a"}


def _annotation_change(instance_id: int, class_name: str | None) -> ObjectAnnotationChange:
    return ObjectAnnotationChange(
        instance_id=instance_id,
        class_name=class_name,
        state_change=AnnotationStateChange(annotation_changed=True, palette_changed=False),
    )


class _FakeEventEmitter:
    def __init__(self) -> None:
        self.call_count = 0

    def __call__(self) -> None:
        self.call_count += 1


class _FakeLabelsEvents:
    def __init__(self) -> None:
        self.colormap = _FakeEventEmitter()


class _FakeLabelsLayer:
    def __init__(self, dtype: type[np.integer] = np.int32) -> None:
        self.data = np.zeros((1, 1), dtype=dtype)
        self.colormap: DirectLabelColormap | None = None
        self.features = pd.DataFrame()
        self.refresh_count = 0
        self.refresh_kwargs: list[dict[str, Any]] = []
        self.events = _FakeLabelsEvents()

    def refresh(self, **kwargs: Any) -> None:
        self.refresh_kwargs.append(kwargs)
        self.refresh_count += 1


class _FakeViewerAdapter:
    def __init__(self, layer: _FakeLabelsLayer) -> None:
        self._layer = layer

    def get_loaded_primary_labels_layer(self, *args: Any, **kwargs: Any) -> _FakeLabelsLayer:
        del args, kwargs
        return self._layer


def _make_controller(
    sdata: SpatialData,
    layer: _FakeLabelsLayer,
    annotation_column: str | None = COLUMN,
) -> ViewerStylingController:
    controller = ViewerStylingController(_FakeViewerAdapter(layer))
    controller.bind(sdata, "blobs_labels", "table", annotation_column=annotation_column)
    return controller


def _feature_rows(
    class_by_instance: dict[int, str | None],
    *,
    pred_class_by_instance: dict[int, str | None] | None = None,
    pred_confidence_by_instance: dict[int, float] | None = None,
) -> pd.DataFrame:
    instance_ids = sorted(class_by_instance)
    pred_class_by_instance = pred_class_by_instance or {}
    pred_confidence_by_instance = pred_confidence_by_instance or {}
    index = pd.Index(instance_ids, name="index", dtype="int64")
    return pd.DataFrame(
        {
            COLUMN: pd.Series(
                [class_by_instance[instance_id] for instance_id in instance_ids],
                index=index,
                dtype="string",
            ),
            PRED_CLASS_COLUMN: pd.Series(
                [pred_class_by_instance.get(instance_id, pd.NA) for instance_id in instance_ids],
                index=index,
                dtype="string",
            ),
            PRED_CONFIDENCE_COLUMN: pd.Series(
                [pred_confidence_by_instance.get(instance_id, np.nan) for instance_id in instance_ids],
                index=index,
                dtype="float64",
            ),
        },
        index=index,
    )


def _set_classes(
    sdata: SpatialData,
    class_by_instance: dict[int, str],
    *,
    categories: list[str],
    colors: list[str] | None = None,
) -> None:
    table = sdata["table"]
    values = [
        class_by_instance.get(int(instance_id), pd.NA) if str(region) == "blobs_labels" else pd.NA
        for region, instance_id in zip(table.obs["region"], table.obs["instance_id"], strict=True)
    ]
    table.obs[COLUMN] = pd.Series(
        pd.Categorical(values, categories=categories),
        index=table.obs.index,
        name=COLUMN,
    )
    table.uns[COLORS_KEY] = colors or [CLASS_COLORS[name] for name in categories]


def _set_pred_classes(
    sdata: SpatialData,
    class_by_instance: dict[int, str],
    *,
    categories: list[str],
    colors: list[str] | None = None,
) -> None:
    table = sdata["table"]
    values = [
        class_by_instance.get(int(instance_id), pd.NA) if str(region) == "blobs_labels" else pd.NA
        for region, instance_id in zip(table.obs["region"], table.obs["instance_id"], strict=True)
    ]
    table.obs[PRED_CLASS_COLUMN] = pd.Series(
        pd.Categorical(values, categories=categories),
        index=table.obs.index,
        name=PRED_CLASS_COLUMN,
    )
    table.uns[PRED_CLASS_COLORS_KEY] = colors or [CLASS_COLORS[name] for name in categories]


def _expected_rgba(color: str) -> np.ndarray:
    return np.asarray(to_rgba(color), dtype=np.float32)


def _expected_class_rgba(class_name: str) -> np.ndarray:
    return _expected_rgba(CLASS_COLORS[class_name])


def test_refresh_reuses_one_region_feature_snapshot(monkeypatch: pytest.MonkeyPatch, sdata_blobs: SpatialData) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({1: None, 5: "CD8+", 6: None})
    calls = 0

    def fake_feature_rows() -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return feature_rows.copy()

    monkeypatch.setattr(controller, "_get_region_feature_rows", fake_feature_rows)

    controller.refresh()

    assert calls == 1
    assert isinstance(layer.colormap, CompactLabelColormap)
    assert len(layer.colormap.color_dict) <= 3
    np.testing.assert_allclose(layer.colormap.map(0), np.zeros(4, dtype=np.float32))
    np.testing.assert_allclose(layer.colormap.map(5), _expected_class_rgba("CD8+"))
    np.testing.assert_allclose(layer.colormap.map(6), _expected_rgba(DEFAULT_NEUTRAL_COLOR))
    np.testing.assert_allclose(layer.colormap.map(99), np.zeros(4, dtype=np.float32))
    assert layer.refresh_count == 0
    assert COLUMN in layer.features.columns


def test_annotation_color_lookup_does_not_read_the_values_of_all_rows(
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({1: None, 5: "CD8+", 6: None})

    def fail_reading_values(*args: Any, **kwargs: Any) -> pd.Series:
        del args, kwargs
        raise AssertionError("the color lookup should not read the values of all rows of the table")

    monkeypatch.setattr(viewer_styling_module, "read_class_values", fail_reading_values)

    controller.refresh_layer_colors(feature_rows=feature_rows)

    assert isinstance(layer.colormap, CompactLabelColormap)
    np.testing.assert_allclose(layer.colormap.map(5), _expected_class_rgba("CD8+"))
    np.testing.assert_allclose(layer.colormap.map(6), _expected_rgba(DEFAULT_NEUTRAL_COLOR))


def test_annotation_coloring_uses_missing_palette_fallback_without_table_mutation(
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+", "other"])
    table = sdata_blobs["table"]
    table.uns.pop(COLORS_KEY)
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)

    controller.refresh_layer_colors(feature_rows=_feature_rows({5: "CD8+"}))

    assert COLORS_KEY not in table.uns
    np.testing.assert_allclose(layer.colormap.map(5), _expected_rgba(default_categorical_colors(2)[0]))


def test_coloring_without_annotated_objects_draws_labels_neutral(sdata_blobs: SpatialData) -> None:
    _set_classes(sdata_blobs, {}, categories=[])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({1: None, 5: None, 6: None})

    controller.refresh_layer_colors(feature_rows=feature_rows)

    assert isinstance(layer.colormap, CompactLabelColormap)
    np.testing.assert_allclose(layer.colormap.map(0), np.zeros(4, dtype=np.float32))
    np.testing.assert_allclose(layer.colormap.map(1), _expected_rgba(DEFAULT_NEUTRAL_COLOR))


def test_absent_class_and_prediction_sources_remain_read_only_and_neutral(
    sdata_blobs: SpatialData,
) -> None:
    table = sdata_blobs["table"]
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)

    controller.refresh()
    controller.set_color_by(COLOR_BY_PREDICTIONS)
    controller.set_color_by(COLOR_BY_CONFIDENCE)

    assert COLUMN not in table.obs
    assert PRED_CLASS_COLUMN not in table.obs
    assert PRED_CONFIDENCE_COLUMN not in table.obs
    assert PRED_CLASS_COLORS_KEY not in table.uns
    assert isinstance(layer.colormap, CompactLabelColormap)


def test_pred_class_color_lookup_does_not_read_the_values_of_all_rows(
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
) -> None:
    _set_pred_classes(sdata_blobs, {5: "other", 6: "other"}, categories=["other"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    controller.set_color_by(COLOR_BY_PREDICTIONS)
    feature_rows = _feature_rows(
        {1: None, 5: None, 6: None},
        pred_class_by_instance={1: None, 5: "other", 6: "other"},
    )

    def fail_reading_values(*args: Any, **kwargs: Any) -> pd.Series:
        del args, kwargs
        raise AssertionError("the color lookup should not read the values of all rows of the table")

    monkeypatch.setattr(viewer_styling_module, "read_class_values", fail_reading_values)

    controller.refresh_layer_colors(feature_rows=feature_rows)

    assert isinstance(layer.colormap, CompactLabelColormap)
    np.testing.assert_allclose(layer.colormap.map(1), _expected_rgba(DEFAULT_NEUTRAL_COLOR))
    np.testing.assert_allclose(layer.colormap.map(5), _expected_class_rgba("other"))


def test_pred_class_coloring_uses_the_stored_prediction_colors(
    sdata_blobs: SpatialData,
) -> None:
    """The predictions show the colors of `cell_type_pred_colors`, also where the annotations have another color."""
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"], colors=["#123456"])
    _set_pred_classes(
        sdata_blobs,
        {5: "CD8+", 6: "other"},
        categories=["CD8+", "other"],
        colors=["#aa0000", "#00bb00"],
    )
    table = sdata_blobs["table"]
    previous_pred_palette = list(table.uns[PRED_CLASS_COLORS_KEY])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    controller.set_color_by(COLOR_BY_PREDICTIONS)

    controller.refresh_layer_colors(
        feature_rows=_feature_rows(
            {5: "CD8+", 6: None},
            pred_class_by_instance={5: "CD8+", 6: "other"},
        )
    )

    np.testing.assert_allclose(layer.colormap.map(5), _expected_rgba("#aa0000"))
    np.testing.assert_allclose(layer.colormap.map(6), _expected_rgba("#00bb00"))
    assert table.uns[PRED_CLASS_COLORS_KEY] == previous_pred_palette


def test_color_by_column_follows_from_the_annotation_column() -> None:
    assert color_by_column(COLOR_BY_ANNOTATIONS, "cd8") == "cd8"
    assert color_by_column(COLOR_BY_PREDICTIONS, "cd8") == "cd8_pred"
    assert color_by_column(COLOR_BY_CONFIDENCE, "cd8") == "cd8_pred_confidence"


def _set_named_classes(sdata: SpatialData) -> None:
    """Annotate `cd8` with class names, and predict it.

    object  cd8     cd8_pred
    5       CD8+    CD8+
    6       -       other
    others  -       -
    """
    table = sdata["table"]
    annotations = {5: "CD8+"}
    predictions = {5: "CD8+", 6: "other"}
    is_blob = table.obs["region"].astype(str) == "blobs_labels"
    instance_ids = table.obs["instance_id"].where(is_blob)
    table.obs["cd8"] = pd.Categorical(instance_ids.map(annotations), categories=["CD8+", "other"])
    table.uns["cd8_colors"] = ["#e41a1c", "#377eb8"]
    table.obs["cd8_pred"] = pd.Categorical(instance_ids.map(predictions), categories=["CD8+", "other"])
    table.uns["cd8_pred_colors"] = ["#e41a1c", "#377eb8"]


def test_coloring_by_class_names_uses_the_stored_colors(sdata_blobs: SpatialData) -> None:
    _set_named_classes(sdata_blobs)
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer, annotation_column="cd8")

    controller.refresh()

    np.testing.assert_allclose(layer.colormap.map(5), _expected_rgba("#e41a1c"))
    np.testing.assert_allclose(layer.colormap.map(6), _expected_rgba(DEFAULT_NEUTRAL_COLOR))

    controller.set_color_by(COLOR_BY_PREDICTIONS)
    controller.refresh()

    np.testing.assert_allclose(layer.colormap.map(5), _expected_rgba("#e41a1c"))
    np.testing.assert_allclose(layer.colormap.map(6), _expected_rgba("#377eb8"))
    np.testing.assert_allclose(layer.colormap.map(1), _expected_rgba(DEFAULT_NEUTRAL_COLOR))

    features = layer.features.set_index("index")
    assert {"cd8", "cd8_pred", "cd8_pred_confidence"} <= set(features.columns)
    assert COLUMN not in features
    assert features.loc[5, "cd8"] == "CD8+"
    assert pd.isna(features.loc[6, "cd8"])
    assert features.loc[6, "cd8_pred"] == "other"


@pytest.mark.parametrize("stored_colors", [None, ["#000000"]], ids=["missing", "too_few"])
def test_pred_class_coloring_shows_default_colors_without_usable_stored_colors(
    sdata_blobs: SpatialData, stored_colors: list[str] | None
) -> None:
    """Default colors are for display only: the table is not changed."""
    _set_named_classes(sdata_blobs)
    table = sdata_blobs["table"]
    if stored_colors is None:
        del table.uns["cd8_pred_colors"]
    else:
        table.uns["cd8_pred_colors"] = stored_colors
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer, annotation_column="cd8")
    controller.set_color_by(COLOR_BY_PREDICTIONS)

    controller.refresh()

    np.testing.assert_allclose(layer.colormap.map(5), _expected_rgba(default_categorical_colors(2)[0]))
    np.testing.assert_allclose(layer.colormap.map(6), _expected_rgba(default_categorical_colors(2)[1]))
    assert table.uns.get("cd8_pred_colors") == stored_colors


def test_styling_before_bind_fails(sdata_blobs: SpatialData) -> None:
    controller = ViewerStylingController(_FakeViewerAdapter(_FakeLabelsLayer()))

    with pytest.raises(RuntimeError, match="Bind an annotation column"):
        controller._column(COLOR_BY_ANNOTATIONS)


def test_annotation_color_lookup_rejects_invalid_table_state(sdata_blobs: SpatialData) -> None:
    table = sdata_blobs["table"]
    table.obs[COLUMN] = pd.Series(1, index=table.obs.index, name=COLUMN, dtype="int64")
    table.uns[COLORS_KEY] = ["#e41a1c"]
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({1: None, 5: "CD8+"})

    with pytest.raises(viewer_styling_module.ClassStateError, match="categorical dtype"):
        controller.refresh_layer_colors(feature_rows=feature_rows)

    assert layer.colormap is None


def test_refresh_layer_methods_still_work_without_precomputed_feature_rows(
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({1: None, 5: "CD8+"})
    calls = 0

    def fake_feature_rows() -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return feature_rows.copy()

    monkeypatch.setattr(controller, "_get_region_feature_rows", fake_feature_rows)

    controller.refresh_layer_colors()
    controller.refresh_layer_features()

    assert calls == 2
    assert isinstance(layer.colormap, CompactLabelColormap)
    assert COLUMN in layer.features.columns


def test_pred_class_coloring_uses_neutral_fallback_for_missing_predictions(sdata_blobs: SpatialData) -> None:
    _set_classes(sdata_blobs, {}, categories=[])
    _set_pred_classes(sdata_blobs, {5: "other", 6: "other"}, categories=["other"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    controller.set_color_by(COLOR_BY_PREDICTIONS)
    feature_rows = _feature_rows(
        {1: None, 5: None, 6: None},
        pred_class_by_instance={1: None, 5: "other", 6: "other"},
    )

    controller.refresh_layer_colors(feature_rows=feature_rows)

    assert isinstance(layer.colormap, CompactLabelColormap)
    assert len(layer.colormap.color_dict) <= 3
    np.testing.assert_allclose(layer.colormap.map(0), np.zeros(4, dtype=np.float32))
    np.testing.assert_allclose(layer.colormap.map(1), _expected_rgba(DEFAULT_NEUTRAL_COLOR))
    np.testing.assert_allclose(layer.colormap.map(5), layer.colormap.map(6))
    np.testing.assert_allclose(layer.colormap.map(99), np.zeros(4, dtype=np.float32))
    assert layer.refresh_count == 0
    assert not np.allclose(layer.colormap.map(1), layer.colormap.map(0))


def test_pred_confidence_coloring_uses_compact_continuous_colormap_without_explicit_refresh(
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {}, categories=[])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    controller.set_color_by(COLOR_BY_CONFIDENCE)
    feature_rows = _feature_rows(
        {1: None, 5: None, 6: None},
        pred_confidence_by_instance={1: 0.0, 5: 1.0},
    )

    controller.refresh_layer_colors(feature_rows=feature_rows)

    assert isinstance(layer.colormap, CompactLabelColormap)
    expected_colors = np.asarray(
        colormaps[viewer_styling_module.PRED_CONFIDENCE_COLORMAP](np.asarray([0.0, 1.0])),
        dtype=np.float32,
    )
    np.testing.assert_allclose(layer.colormap.map(1), expected_colors[0])
    np.testing.assert_allclose(layer.colormap.map(5), expected_colors[1])
    np.testing.assert_allclose(layer.colormap.map(6), _expected_rgba(viewer_styling_module.MISSING_CONTINUOUS_COLOR))
    np.testing.assert_allclose(layer.colormap.map(0), np.zeros(4, dtype=np.float32))
    np.testing.assert_allclose(layer.colormap.map(99), np.zeros(4, dtype=np.float32))
    assert layer.refresh_count == 0


@pytest.mark.parametrize("color_by", COLOR_BY_OPTIONS)
def test_coloring_without_bound_table_keeps_all_labels_neutral(sdata_blobs: SpatialData, color_by: str) -> None:
    layer = _FakeLabelsLayer()
    controller = ViewerStylingController(_FakeViewerAdapter(layer))
    controller.bind(sdata_blobs, "blobs_labels", None, annotation_column=COLUMN)
    controller.set_color_by(color_by)

    controller.refresh()

    assert isinstance(layer.colormap, CompactLabelColormap)
    np.testing.assert_allclose(layer.colormap.map(0), np.zeros(4, dtype=np.float32))
    np.testing.assert_allclose(layer.colormap.map(1), _expected_rgba(DEFAULT_NEUTRAL_COLOR))
    np.testing.assert_allclose(layer.colormap.map(99), _expected_rgba(DEFAULT_NEUTRAL_COLOR))


@pytest.mark.parametrize("color_by", COLOR_BY_OPTIONS)
def test_coloring_without_annotation_column_shows_which_labels_have_a_table_row(
    sdata_blobs: SpatialData, color_by: str
) -> None:
    """Before a column is chosen, a label with a table row is neutral and one without is transparent."""
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer, annotation_column=None)
    controller.set_color_by(color_by)

    controller.refresh()

    assert isinstance(layer.colormap, CompactLabelColormap)
    np.testing.assert_allclose(layer.colormap.map(5), _expected_rgba(DEFAULT_NEUTRAL_COLOR))
    np.testing.assert_allclose(layer.colormap.map(6), _expected_rgba(DEFAULT_NEUTRAL_COLOR))
    np.testing.assert_allclose(layer.colormap.map(99), np.zeros(4, dtype=np.float32))
    obs = sdata_blobs["table"].obs
    assert set(layer.features["index"]) == set(obs.loc[obs["region"] == "blobs_labels", "instance_id"])
    assert COLUMN not in layer.features


def test_row_scoped_annotation_inserts_compact_label_and_refreshes_layer(
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({1: None, 5: "CD8+", 6: None})
    controller.refresh_layer_colors(feature_rows=feature_rows)
    controller.refresh_layer_features(feature_rows=feature_rows)
    original_colormap = layer.colormap

    def fail_full_feature_rows() -> pd.DataFrame:
        raise AssertionError("compact sparse annotation refresh must not rebuild all feature rows")

    monkeypatch.setattr(controller, "_get_region_feature_rows", fail_full_feature_rows)

    handled = controller.refresh_annotated_object(_annotation_change(instance_id=6, class_name="CD8+"))

    assert handled is True
    assert layer.colormap is original_colormap
    assert layer.refresh_count == 1
    assert layer.refresh_kwargs == [{"extent": False}]
    assert layer.events.colormap.call_count == 0
    assert layer.features.set_index("index").loc[6, COLUMN] == "CD8+"
    assert isinstance(layer.colormap, CompactLabelColormap)
    np.testing.assert_allclose(layer.colormap.map(6), _expected_class_rgba("CD8+"))
    mapping = layer.colormap._compact_mapping
    assert 6 in mapping.label_ids
    assert bool(np.all(mapping.label_ids[1:] > mapping.label_ids[:-1]))


def test_row_scoped_annotation_clear_uses_missing_color_and_refreshes_layer(
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({1: None, 5: "CD8+", 6: None})
    controller.refresh_layer_colors(feature_rows=feature_rows)
    controller.refresh_layer_features(feature_rows=feature_rows)
    original_colormap = layer.colormap

    def fail_full_feature_rows() -> pd.DataFrame:
        raise AssertionError("compact sparse annotation refresh must not rebuild all feature rows")

    monkeypatch.setattr(controller, "_get_region_feature_rows", fail_full_feature_rows)

    handled = controller.refresh_annotated_object(_annotation_change(instance_id=5, class_name=None))

    assert handled is True
    assert layer.colormap is original_colormap
    assert layer.refresh_count == 1
    assert layer.refresh_kwargs == [{"extent": False}]
    assert layer.events.colormap.call_count == 0
    assert pd.isna(layer.features.set_index("index").loc[5, COLUMN])
    assert isinstance(layer.colormap, CompactLabelColormap)
    mapping = layer.colormap._compact_mapping
    position = int(np.searchsorted(mapping.label_ids, 5))
    assert int(mapping.label_ids[position]) == 5
    assert int(mapping.texture_codes[position]) == mapping.missing_texture_code
    np.testing.assert_allclose(layer.colormap.map(5), _expected_rgba(DEFAULT_NEUTRAL_COLOR))
    np.testing.assert_allclose(layer.colormap.map(99), np.zeros(4, dtype=np.float32))


def test_row_scoped_annotation_clear_uses_reserved_missing_color_when_all_rows_were_labeled(
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+", 6: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({5: "CD8+", 6: "CD8+"})
    controller.refresh_layer_colors(feature_rows=feature_rows)
    controller.refresh_layer_features(feature_rows=feature_rows)
    original_colormap = layer.colormap
    assert isinstance(original_colormap, CompactLabelColormap)
    original_texture_count = len(original_colormap._compact_mapping.texture_rgba)
    assert original_colormap._compact_mapping.missing_texture_code is not None

    handled = controller.refresh_annotated_object(_annotation_change(instance_id=5, class_name=None))

    assert handled is True
    assert layer.colormap is original_colormap
    assert layer.events.colormap.call_count == 0
    assert layer.refresh_kwargs == [{"extent": False}]
    assert len(layer.colormap._compact_mapping.texture_rgba) == original_texture_count
    np.testing.assert_allclose(layer.colormap.map(5), _expected_rgba(DEFAULT_NEUTRAL_COLOR))
    np.testing.assert_allclose(layer.colormap.map(6), _expected_class_rgba("CD8+"))
    np.testing.assert_allclose(layer.colormap.map(99), np.zeros(4, dtype=np.float32))


def test_row_scoped_annotation_updates_existing_compact_label(
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+", "other"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({5: "CD8+"})
    controller.refresh_layer_colors(feature_rows=feature_rows)
    controller.refresh_layer_features(feature_rows=feature_rows)
    original_colormap = layer.colormap
    _set_classes(sdata_blobs, {5: "other"}, categories=["CD8+", "other"])

    handled = controller.refresh_annotated_object(_annotation_change(instance_id=5, class_name="other"))

    assert handled is True
    assert layer.colormap is original_colormap
    assert layer.refresh_kwargs == [{"extent": False}]
    assert layer.events.colormap.call_count == 0
    assert isinstance(layer.colormap, CompactLabelColormap)
    assert 5 in layer.colormap._compact_mapping.label_ids
    np.testing.assert_allclose(layer.colormap.map(5), _expected_class_rgba("other"))


@pytest.mark.parametrize(
    ("dtype", "expected_colormap_events"),
    [
        (np.uint8, 1),
        (np.int8, 1),
        (np.uint16, 1),
        (np.int16, 1),
        (np.int32, 0),
        (np.uint32, 0),
        (np.int64, 0),
    ],
)
@pytest.mark.parametrize("class_name", ["other", None], ids=["existing_class", "clear"])
def test_row_scoped_annotation_notifies_colormap_for_label_id_textures(
    sdata_blobs: SpatialData,
    dtype: type[np.integer],
    expected_colormap_events: int,
    class_name: str | None,
) -> None:
    # 8/16-bit labels are colored by label id in a vispy lookup texture that is
    # only rebuilt on a colormap event, so even edits that reuse an existing
    # texture row must emit one. Larger dtypes are recoded by the refresh.
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+", "other"])
    layer = _FakeLabelsLayer(dtype)
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({5: "CD8+"})
    controller.refresh_layer_colors(feature_rows=feature_rows)
    controller.refresh_layer_features(feature_rows=feature_rows)
    assert isinstance(layer.colormap, CompactLabelColormap)
    original_texture_count = len(layer.colormap._compact_mapping.texture_rgba)

    handled = controller.refresh_annotated_object(_annotation_change(instance_id=5, class_name=class_name))

    assert handled is True
    assert len(layer.colormap._compact_mapping.texture_rgba) == original_texture_count
    assert layer.events.colormap.call_count == expected_colormap_events
    assert layer.refresh_kwargs == [{"extent": False}]


def test_row_scoped_annotation_appends_new_class_texture(
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({5: "CD8+", 6: None})
    controller.refresh_layer_colors(feature_rows=feature_rows)
    controller.refresh_layer_features(feature_rows=feature_rows)
    assert isinstance(layer.colormap, CompactLabelColormap)
    original_texture_count = len(layer.colormap._compact_mapping.texture_rgba)
    _set_classes(sdata_blobs, {5: "CD8+", 6: "NK"}, categories=["CD8+", "NK"])

    handled = controller.refresh_annotated_object(_annotation_change(instance_id=6, class_name="NK"))

    assert handled is True
    assert layer.refresh_kwargs == [{"extent": False}]
    assert layer.events.colormap.call_count == 1
    assert isinstance(layer.colormap, CompactLabelColormap)
    mapping = layer.colormap._compact_mapping
    assert len(mapping.texture_rgba) == original_texture_count + 1
    assert mapping.value_texture_codes is not None
    assert mapping.value_texture_codes["NK"] == len(mapping.texture_rgba) - 1
    assert 6 in mapping.label_ids
    np.testing.assert_allclose(layer.colormap.map(6), _expected_class_rgba("NK"))


def test_row_scoped_annotation_requires_compact_colormap(
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({5: "CD8+"})
    controller.refresh_layer_features(feature_rows=feature_rows)
    layer.colormap = DirectLabelColormap(
        color_dict={
            None: np.zeros(4, dtype=np.float32),
            0: np.zeros(4, dtype=np.float32),
            5: _expected_rgba("#ff0000"),
        },
        background_value=0,
    )

    with pytest.raises(RuntimeError, match="CompactLabelColormap"):
        controller.refresh_annotated_object(_annotation_change(instance_id=5, class_name="CD8+"))

    assert layer.refresh_count == 0
    assert layer.events.colormap.call_count == 0
    assert isinstance(layer.colormap, DirectLabelColormap)


def test_row_scoped_feature_only_refresh_keeps_prediction_colormap(
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    _set_pred_classes(sdata_blobs, {5: "other", 6: "other"}, categories=["other"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    controller.set_color_by(COLOR_BY_PREDICTIONS)
    feature_rows = _feature_rows(
        {1: None, 5: "CD8+", 6: None},
        pred_class_by_instance={1: None, 5: "other", 6: "other"},
    )
    controller.refresh_layer_colors(feature_rows=feature_rows)
    controller.refresh_layer_features(feature_rows=feature_rows)
    original_colormap = layer.colormap
    original_refresh_count = layer.refresh_count

    def fail_full_feature_rows() -> pd.DataFrame:
        raise AssertionError("feature-only annotation refresh must not rebuild all feature rows")

    monkeypatch.setattr(controller, "_get_region_feature_rows", fail_full_feature_rows)

    handled = controller.refresh_annotated_object_features(_annotation_change(instance_id=6, class_name="CD8+"))

    assert handled is True
    assert layer.colormap is original_colormap
    assert layer.refresh_count == original_refresh_count
    assert layer.features.set_index("index").loc[6, COLUMN] == "CD8+"
    assert pd.isna(layer.features.set_index("index").loc[1, COLUMN])


def test_row_scoped_annotation_returns_false_for_missing_feature_row(sdata_blobs: SpatialData) -> None:
    _set_classes(sdata_blobs, {5: "CD8+"}, categories=["CD8+"])
    layer = _FakeLabelsLayer()
    controller = _make_controller(sdata_blobs, layer)
    feature_rows = _feature_rows({1: None, 5: "CD8+", 6: None})
    controller.refresh_layer_colors(feature_rows=feature_rows)
    controller.refresh_layer_features(feature_rows=feature_rows)
    original_color_keys = set(layer.colormap.color_dict)
    original_features = layer.features.copy()

    handled = controller.refresh_annotated_object(_annotation_change(instance_id=99, class_name="CD8+"))

    assert handled is False
    assert set(layer.colormap.color_dict) == original_color_keys
    pd.testing.assert_frame_equal(layer.features, original_features)

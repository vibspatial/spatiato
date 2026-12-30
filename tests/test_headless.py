from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from spatialdata import SpatialData, read_zarr
from spatialdata.transformations import Identity, set_transformation

from spatiato import headless
from spatiato.core.feature_matrix_metadata import (
    HARPY_ADD_FEATURE_MATRIX_SOURCE_KIND,
    register_feature_matrix_metadata,
)
from spatiato.core.object_classification.annotation import add_annotation_class, create_annotation_column
from spatiato.core.object_classification.classifier import CLASSIFIER_CONFIG_KEY, ObjectClassificationStateError
from spatiato.core.object_classification.classifier_export import (
    CLASSIFIER_EXPORT_SCHEMA_VERSION,
    ClassifierExportBundle,
    write_classifier_export_bundle,
)

_FEATURE_MATRICES_KEY = "feature_matrices"
_MISSING = object()


def _set_deterministic_features(
    sdata: SpatialData,
    *,
    table_name: str = "table",
    feature_key: str = "features_1",
) -> None:
    table = sdata[table_name]
    instance_ids = table.obs["instance_id"].to_numpy(dtype=np.int64)
    first_feature = (instance_ids > 13).astype(np.float64)
    second_feature = instance_ids.astype(np.float64) / instance_ids.max()
    table.obsm[feature_key] = np.column_stack([first_feature, second_feature])


def _set_feature_metadata(
    sdata: SpatialData,
    *,
    table_name: str = "table",
    feature_key: str = "features_1",
    feature_columns: tuple[str, ...] = ("is_large", "instance_fraction"),
    features: tuple[str, ...] = ("synthetic_size", "synthetic_position"),
    source_image: object = None,
    source_channels: object = _MISSING,
) -> None:
    table = sdata[table_name]
    metadata = {
        "feature_columns": list(feature_columns),
        "schema_version": 2,
        "features": list(features),
        "source_kind": HARPY_ADD_FEATURE_MATRIX_SOURCE_KIND,
        "regions": {"blobs_labels": {"image_element": source_image, "coordinate_system": "global"}},
    }
    if source_channels is not _MISSING:
        metadata["source_channels"] = source_channels
    table.uns.setdefault(_FEATURE_MATRICES_KEY, {})[feature_key] = metadata


def _make_classifier_bundle(
    sdata: SpatialData,
    *,
    table_name: str = "table",
    feature_key: str = "features_1",
) -> ClassifierExportBundle:
    table = sdata[table_name]
    feature_matrix = np.asarray(table.obsm[feature_key], dtype=np.float64)
    train_labels = np.where(feature_matrix[:, 0] > 0.5, "other", "CD8+")
    classifier = RandomForestClassifier(n_estimators=25, random_state=0, n_jobs=1)
    classifier.fit(feature_matrix, train_labels)
    model_provenance = {
        "feature_key": feature_key,
        "model_type": "RandomForestClassifier",
        "rf_params": {"n_estimators": 25, "random_state": 0, "n_jobs": 1},
        "training_scope": "all",
        "training_regions": list(_table_regions(table)),
        "n_features": int(feature_matrix.shape[1]),
        "training_timestamp": "2026-05-05T09:00:00+00:00",
        "n_training_labels": int(table.n_obs),
        "class_labels_seen": ["CD8+", "other"],
    }
    return ClassifierExportBundle(
        schema_version=CLASSIFIER_EXPORT_SCHEMA_VERSION,
        created_at="2026-05-05T09:05:00+00:00",
        spatiato_version="0.0.0-test",
        sklearn_version=None,
        estimator=classifier,
        annotation_column="cd8",
        class_colors={"CD8+": "#111111", "other": "#222222"},
        model_provenance=model_provenance,
        source_feature_metadata=dict(table.uns[_FEATURE_MATRICES_KEY][feature_key]),
    )


def _make_custom_obsm_classifier_bundle(sdata: SpatialData) -> ClassifierExportBundle:
    _set_deterministic_features(sdata)
    register_feature_matrix_metadata(
        sdata["table"],
        "features_1",
        feature_columns=("is_large", "instance_fraction"),
    )
    return _make_classifier_bundle(sdata)


def _with_integer_classes(bundle: ClassifierExportBundle, sdata: SpatialData) -> ClassifierExportBundle:
    """Return the bundle as the widget exports it: trained on the integers in `user_class`."""
    feature_matrix = np.asarray(sdata["table"].obsm["features_1"], dtype=np.float64)
    classifier = RandomForestClassifier(n_estimators=25, random_state=0, n_jobs=1)
    classifier.fit(feature_matrix, np.where(feature_matrix[:, 0] > 0.5, 2, 1))
    return replace(
        bundle,
        estimator=classifier,
        annotation_column="user_class",
        class_colors={1: "#111111", 2: "#222222"},
        model_provenance={**bundle.model_provenance, "class_labels_seen": [1, 2]},
    )


def _set_earlier_predictions(sdata: SpatialData, *, table_name: str) -> None:
    """Predict every row as "unsure", as an earlier classifier of `cd8` did."""
    table = sdata[table_name]
    table.obs["cd8_pred"] = pd.Categorical(["unsure"] * table.n_obs, categories=["unsure"])
    table.obs["cd8_pred_confidence"] = pd.Series(np.full(table.n_obs, 0.55), index=table.obs.index, dtype="float64")
    table.uns[CLASSIFIER_CONFIG_KEY] = {"cd8_pred": {"annotation_column": "cd8"}}


def _make_area_classifier_bundle() -> ClassifierExportBundle:
    classifier = RandomForestClassifier(n_estimators=10, random_state=0, n_jobs=1)
    classifier.fit(np.array([[0.0], [100.0]], dtype=np.float64), np.array(["CD8+", "other"]))
    return ClassifierExportBundle(
        schema_version=CLASSIFIER_EXPORT_SCHEMA_VERSION,
        created_at="2026-05-05T09:05:00+00:00",
        spatiato_version="0.0.0-test",
        sklearn_version=None,
        estimator=classifier,
        annotation_column="cd8",
        class_colors={"CD8+": "#111111", "other": "#222222"},
        model_provenance={
            "feature_key": "area_features",
            "model_type": "RandomForestClassifier",
            "rf_params": {"n_estimators": 10, "random_state": 0, "n_jobs": 1},
            "training_scope": "all",
            "training_regions": ["source_labels"],
            "n_features": 1,
            "training_timestamp": "2026-05-05T09:00:00+00:00",
            "n_training_labels": 2,
            "class_labels_seen": ["CD8+", "other"],
        },
        source_feature_metadata={
            "feature_columns": ["area"],
            "schema_version": 2,
            "source_channels": None,
            "features": ["area"],
            "source_kind": HARPY_ADD_FEATURE_MATRIX_SOURCE_KIND,
            "regions": {"source_labels": {"image_element": None, "coordinate_system": "global"}},
        },
    )


def _table_regions(table) -> tuple[str, ...]:
    regions = table.obs["region"]
    if isinstance(regions.dtype, pd.CategoricalDtype):
        return tuple(str(region) for region in regions.cat.categories)
    return tuple(str(region) for region in pd.unique(regions))


def _set_invalid_feature_rows_for_region(
    sdata: SpatialData,
    *,
    region_name: str,
    table_name: str = "table_multi",
    feature_key: str = "features_1",
) -> None:
    table = sdata[table_name]
    feature_matrix = np.asarray(table.obsm[feature_key], dtype=np.float64).copy()
    region_mask = (table.obs["region"].astype("string") == region_name).to_numpy(dtype=bool, copy=False)
    feature_matrix[region_mask, :] = np.nan
    table.obsm[feature_key] = feature_matrix


def test_apply_classifier_from_path_writes_predictions_and_config_entry(
    tmp_path: Path,
    sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    bundle = _make_classifier_bundle(sdata_blobs)
    classifier_path = tmp_path / "classifier.spatiato-classifier.joblib"
    write_classifier_export_bundle(classifier_path, bundle)

    result = headless.apply_classifier_from_path(sdata_blobs, classifier_path, table_name="table")

    table = sdata_blobs["table"]
    feature_matrix = np.asarray(table.obsm["features_1"], dtype=np.float64)
    expected_classes = bundle.estimator.predict(feature_matrix)
    expected_confidences = bundle.estimator.predict_proba(feature_matrix).max(axis=1)
    assert set(table.uns[CLASSIFIER_CONFIG_KEY]) == {"cd8_pred"}
    entry = table.uns[CLASSIFIER_CONFIG_KEY]["cd8_pred"]

    assert result.table_name == "table"
    assert result.feature_key == "features_1"
    assert result.prediction_regions == ("blobs_labels",)
    assert result.n_predicted_rows == table.n_obs
    assert result.n_skipped_feature_invalid_rows == 0
    assert table.obs["cd8_pred"].tolist() == expected_classes.tolist()
    assert np.allclose(table.obs["cd8_pred_confidence"].to_numpy(dtype=np.float64), expected_confidences)
    assert entry == {
        "source": "apply_classifier",
        "pred_class_column": "cd8_pred",
        "pred_confidence_column": "cd8_pred_confidence",
        "annotation_column": "cd8",
        "feature_key": "features_1",
        "prediction_regions": ["blobs_labels"],
        "prediction_timestamp": result.applied_at,
        "prediction_scope": None,
        "classifier_path": str(classifier_path),
        "reason": None,
        "model_provenance": bundle.model_provenance,
    }


def test_write_classifier_export_bundle_rejects_missing_source_kind(tmp_path: Path) -> None:
    bundle = _make_area_classifier_bundle()
    source_feature_metadata = dict(bundle.source_feature_metadata)
    del source_feature_metadata["source_kind"]
    invalid_bundle = replace(bundle, source_feature_metadata=source_feature_metadata)

    with pytest.raises(ValueError, match="source_kind"):
        write_classifier_export_bundle(tmp_path / "missing-source-kind.spatiato-classifier.joblib", invalid_bundle)


def test_apply_classifier_writes_to_the_prediction_columns_of_the_given_annotation_column(
    sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    classifier = _make_classifier_bundle(sdata_blobs)
    table = sdata_blobs["table"]
    # The predictions of the classifier's own column, which this apply leaves alone.
    _set_earlier_predictions(sdata_blobs, table_name="table")
    cd8_entry = dict(table.uns[CLASSIFIER_CONFIG_KEY]["cd8_pred"])

    result = headless.apply_classifier(
        sdata_blobs,
        classifier=classifier,
        table_name="table",
        annotation_column="cd8_second_try",
    )

    assert result.pred_class_column == "cd8_second_try_pred"
    assert result.pred_confidence_column == "cd8_second_try_pred_confidence"
    assert list(table.obs["cd8_second_try_pred"].cat.categories) == ["CD8+", "other"]
    assert "cd8_second_try_pred_confidence" in table.obs
    entry = table.uns[CLASSIFIER_CONFIG_KEY]["cd8_second_try_pred"]
    assert entry["classifier_path"] is None
    assert entry["annotation_column"] == "cd8_second_try"
    assert entry["pred_class_column"] == "cd8_second_try_pred"
    assert entry["pred_confidence_column"] == "cd8_second_try_pred_confidence"
    # No annotation column appears, and the other predictions are untouched.
    assert "cd8_second_try" not in table.obs
    assert table.obs["cd8_pred"].eq("unsure").all()
    assert table.obs["cd8_pred_confidence"].eq(0.55).all()
    assert table.uns[CLASSIFIER_CONFIG_KEY]["cd8_pred"] == cd8_entry


def test_apply_classifier_with_integer_classes_writes_the_predictions_of_user_class(
    sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    classifier = _with_integer_classes(_make_classifier_bundle(sdata_blobs), sdata_blobs)
    table = sdata_blobs["table"]
    table.obs["user_class"] = pd.Categorical([pd.NA] * table.n_obs, categories=[2])
    table.uns["user_class_colors"] = ["#aaaaaa"]

    result = headless.apply_classifier(sdata_blobs, classifier=classifier, table_name="table")

    assert result.pred_class_column == "user_class_pred"
    assert list(table.obs["user_class_pred"].cat.categories) == [1, 2]
    assert table.uns["user_class_pred_colors"] == ["#111111", "#aaaaaa"]


def test_apply_classifier_rejects_integer_classes_for_a_named_column(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    classifier = _with_integer_classes(_make_classifier_bundle(sdata_blobs), sdata_blobs)

    with pytest.raises(ValueError, match="only be applied to `user_class`, not to `cd8`"):
        headless.apply_classifier(sdata_blobs, classifier=classifier, table_name="table", annotation_column="cd8")

    assert "cd8_pred" not in sdata_blobs["table"].obs


def test_apply_classifier_rejects_a_column_that_cannot_be_an_annotation_column(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    classifier = _make_classifier_bundle(sdata_blobs)
    table = sdata_blobs["table"]
    # Integer classes, as the widget writes them.
    table.obs["user_class"] = pd.Categorical([1] * table.n_obs, categories=[1])
    _set_earlier_predictions(sdata_blobs, table_name="table")
    columns_before = table.obs.copy()

    with pytest.raises(ValueError, match="user_class"):
        headless.apply_classifier(
            sdata_blobs, classifier=classifier, table_name="table", annotation_column="user_class"
        )
    with pytest.raises(ValueError, match="`cd8_pred` is a prediction column"):
        headless.apply_classifier(sdata_blobs, classifier=classifier, table_name="table", annotation_column="cd8_pred")

    pd.testing.assert_frame_equal(table.obs, columns_before)


@pytest.mark.parametrize("column_name", ["cd8_pred", "cd8_pred_confidence"])
def test_apply_classifier_does_not_overwrite_a_column_of_the_user(sdata_blobs: SpatialData, column_name: str) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    table = sdata_blobs["table"]
    table.obs[column_name] = "mine"
    columns_before = table.obs.copy()

    with pytest.raises(ObjectClassificationStateError, match=column_name):
        headless.apply_classifier(sdata_blobs, classifier=_make_classifier_bundle(sdata_blobs), table_name="table")
    # The columns are checked before the features are calculated.
    with pytest.raises(ObjectClassificationStateError, match=column_name):
        headless.apply_classifier_with_feature_extraction(
            sdata_blobs,
            classifier=_make_area_classifier_bundle(),
            table_name="table",
            labels_name="blobs_labels",
            feature_key="computed_area",
            coordinate_system="global",
        )

    pd.testing.assert_frame_equal(table.obs, columns_before)
    assert "computed_area" not in table.obsm
    assert CLASSIFIER_CONFIG_KEY not in table.uns


def test_apply_classifier_gives_the_classifiers_colors_to_classes_that_are_new_to_the_table(
    sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    classifier = _make_classifier_bundle(sdata_blobs)
    table = sdata_blobs["table"]

    headless.apply_classifier(sdata_blobs, classifier=classifier, table_name="table")

    assert list(table.obs["cd8_pred"].cat.categories) == ["CD8+", "other"]
    assert table.uns["cd8_pred_colors"] == ["#111111", "#222222"]

    # The table has these classes now, so other colors do not replace theirs.
    other_colors = replace(classifier, class_colors={"CD8+": "#333333", "other": "#444444"})
    headless.apply_classifier(sdata_blobs, classifier=other_colors, table_name="table")

    assert table.uns["cd8_pred_colors"] == ["#111111", "#222222"]


def test_apply_classifier_uses_the_colors_of_the_annotations_before_its_own(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    classifier = _make_classifier_bundle(sdata_blobs)
    table = sdata_blobs["table"]
    # The annotations have "other", in another color than the classifier.
    table.obs["cd8"] = pd.Categorical([pd.NA] * table.n_obs, categories=["other"])
    table.uns["cd8_colors"] = ["#aaaaaa"]

    headless.apply_classifier(sdata_blobs, classifier=classifier, table_name="table")

    assert list(table.obs["cd8_pred"].cat.categories) == ["CD8+", "other"]
    assert table.uns["cd8_pred_colors"] == ["#111111", "#aaaaaa"]


def test_apply_classifier_replaces_the_entry_of_its_prediction_column_and_keeps_other_entries(
    sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    classifier = _make_classifier_bundle(sdata_blobs)
    other_entry = {"source": "apply_classifier", "pred_class_column": "other_class"}
    sdata_blobs["table"].uns[CLASSIFIER_CONFIG_KEY] = {
        "cd8_pred": {"source": "widget", "annotation_column": "cd8"},
        "other_class": other_entry,
    }

    headless.apply_classifier(sdata_blobs, classifier=classifier, table_name="table")

    config = sdata_blobs["table"].uns[CLASSIFIER_CONFIG_KEY]
    assert config["cd8_pred"]["source"] == "apply_classifier"
    assert config["other_class"] == other_entry


def test_apply_classifier_rejects_spatialdata_invalid_annotation_column_names(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    classifier = _make_classifier_bundle(sdata_blobs)

    with pytest.raises(ValueError, match="annotation_column must be a valid SpatialData dataframe column name"):
        headless.apply_classifier(
            sdata_blobs,
            classifier=classifier,
            table_name="table",
            annotation_column="headless class",
        )

    with pytest.raises(ValueError, match="Name cannot be '_index'"):
        headless.apply_classifier(
            sdata_blobs,
            classifier=classifier,
            table_name="table",
            annotation_column="_index",
        )


def test_compute_features_for_classifier_uses_target_mapping(sdata_blobs: SpatialData) -> None:
    classifier = _make_area_classifier_bundle()

    resolved_target = headless.compute_features_for_classifier(
        sdata_blobs,
        classifier=classifier,
        target=headless.HeadlessFeatureTarget(
            table_name="table",
            feature_key="computed_area",
            triplets=(
                headless.FeatureExtractionTriplet(
                    coordinate_system="global",
                    labels_name="blobs_labels",
                    image_name=None,
                ),
            ),
        ),
    )

    assert resolved_target.table_name == "table"
    assert resolved_target.feature_key == "computed_area"
    assert len(resolved_target.triplets) == 1
    assert "computed_area" in sdata_blobs["table"].obsm
    metadata = sdata_blobs["table"].uns[_FEATURE_MATRICES_KEY]["computed_area"]
    assert list(metadata["feature_columns"]) == ["area"]
    assert metadata["regions"] == {"blobs_labels": {"image_element": None, "coordinate_system": "global"}}
    assert metadata["source_channels"] is None


def test_compute_features_for_classifier_rejects_explicit_triplet_channels(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(
        sdata_blobs,
        feature_columns=("mean__1", "mean__0"),
        features=("mean",),
        source_image="blobs_image",
        source_channels=["1", "0"],
    )
    classifier = _make_classifier_bundle(sdata_blobs)

    with pytest.raises(ValueError, match="does not accept explicit channels"):
        headless.compute_features_for_classifier(
            sdata_blobs,
            classifier=classifier,
            target=headless.HeadlessFeatureTarget(
                table_name="table",
                feature_key="computed_features",
                triplets=(
                    headless.FeatureExtractionTriplet(
                        coordinate_system="global",
                        labels_name="blobs_labels",
                        image_name="blobs_image",
                        channels=("0",),
                    ),
                ),
            ),
        )

    assert "computed_features" not in sdata_blobs["table"].obsm


def test_compute_features_for_classifier_rejects_custom_obsm_bundle(sdata_blobs: SpatialData) -> None:
    classifier = _make_custom_obsm_classifier_bundle(sdata_blobs)

    with pytest.raises(ValueError, match="headless.apply_classifier"):
        headless.compute_features_for_classifier(
            sdata_blobs,
            classifier=classifier,
            target=headless.HeadlessFeatureTarget(
                table_name="table",
                feature_key="computed_features",
                triplets=(
                    headless.FeatureExtractionTriplet(
                        coordinate_system="global",
                        labels_name="blobs_labels",
                        image_name=None,
                    ),
                ),
            ),
        )

    assert "computed_features" not in sdata_blobs["table"].obsm


def test_apply_classifier_with_feature_extraction_uses_classifier_source_channels(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(
        sdata_blobs,
        feature_columns=("mean__1", "mean__0"),
        features=("mean",),
        source_image="blobs_image",
        source_channels=["1", "0"],
    )
    classifier = _make_classifier_bundle(sdata_blobs)

    result = headless.apply_classifier_with_feature_extraction(
        sdata_blobs,
        classifier=classifier,
        table_name="table",
        labels_name="blobs_labels",
        feature_key="computed_features",
        coordinate_system="global",
        image_name="blobs_image",
    )

    assert result.feature_key == "computed_features"
    assert "cd8_pred" in sdata_blobs["table"].obs
    assert "cd8_pred_confidence" in sdata_blobs["table"].obs
    metadata = sdata_blobs["table"].uns[_FEATURE_MATRICES_KEY]["computed_features"]
    assert list(metadata["feature_columns"]) == ["mean__1", "mean__0"]
    assert list(metadata["source_channels"]) == ["1", "0"]


def test_apply_classifier_with_feature_extraction_rejects_custom_obsm_bundle(sdata_blobs: SpatialData) -> None:
    classifier = _make_custom_obsm_classifier_bundle(sdata_blobs)

    with pytest.raises(ValueError, match="register_feature_matrix_metadata"):
        headless.apply_classifier_with_feature_extraction(
            sdata_blobs,
            classifier=classifier,
            table_name="table",
            labels_name="blobs_labels",
            feature_key="computed_features",
            coordinate_system="global",
        )

    assert "computed_features" not in sdata_blobs["table"].obsm


def test_apply_classifier_accepts_custom_obsm_bundle_with_existing_compatible_matrix(
    sdata_blobs: SpatialData,
) -> None:
    classifier = _make_custom_obsm_classifier_bundle(sdata_blobs)

    result = headless.apply_classifier(sdata_blobs, classifier=classifier, table_name="table")

    assert result.feature_key == "features_1"
    assert result.n_predicted_rows == sdata_blobs["table"].n_obs
    assert "cd8_pred" in sdata_blobs["table"].obs


def test_apply_classifier_with_feature_extraction_rejects_missing_source_channels(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(
        sdata_blobs,
        feature_columns=("mean__1", "mean__0"),
        features=("mean",),
        source_image="blobs_image",
    )
    classifier = _make_classifier_bundle(sdata_blobs)

    with pytest.raises(ValueError, match="does not contain `source_channels`"):
        headless.apply_classifier_with_feature_extraction(
            sdata_blobs,
            classifier=classifier,
            table_name="table",
            labels_name="blobs_labels",
            feature_key="computed_features",
            coordinate_system="global",
            image_name="blobs_image",
        )

    assert "computed_features" not in sdata_blobs["table"].obsm


def test_compute_features_for_classifier_rejects_spatialdata_invalid_feature_key(sdata_blobs: SpatialData) -> None:
    classifier = _make_area_classifier_bundle()

    with pytest.raises(ValueError, match="target\\.feature_key must be a valid SpatialData name"):
        headless.compute_features_for_classifier(
            sdata_blobs,
            classifier=classifier,
            target=headless.HeadlessFeatureTarget(
                table_name="table",
                feature_key="features tst",
                triplets=(headless.FeatureExtractionTriplet("global", "blobs_labels", None),),
            ),
        )

    assert "features tst" not in sdata_blobs["table"].obsm


def test_compute_features_for_classifier_returns_normalized_target(sdata_blobs: SpatialData) -> None:
    bundle = _make_area_classifier_bundle()
    table = sdata_blobs["table"]

    resolved_target = headless.compute_features_for_classifier(
        sdata_blobs,
        bundle,
        target=headless.HeadlessFeatureTarget(
            table_name=" table ",
            feature_key=" computed_area ",
            triplets=(headless.FeatureExtractionTriplet("global", "blobs_labels", None),),
            overwrite_feature_key=True,
        ),
    )

    assert resolved_target.table_name == "table"
    assert resolved_target.feature_key == "computed_area"
    assert resolved_target.overwrite_feature_key is True
    metadata = table.uns[_FEATURE_MATRICES_KEY]["computed_area"]
    assert list(metadata["feature_columns"]) == ["area"]


def test_compute_features_for_classifier_requires_overwrite_for_existing_matrix(sdata_blobs: SpatialData) -> None:
    bundle = _make_area_classifier_bundle()
    target = headless.HeadlessFeatureTarget(
        table_name="table",
        feature_key="computed_area",
        triplets=(headless.FeatureExtractionTriplet("global", "blobs_labels", None),),
    )
    headless.compute_features_for_classifier(sdata_blobs, bundle, target=target)

    with pytest.raises(ValueError, match="already exists"):
        headless.compute_features_for_classifier(sdata_blobs, bundle, target=target)


def test_compute_features_for_classifier_replaces_custom_matrix_when_overwriting(sdata_blobs: SpatialData) -> None:
    bundle = _make_area_classifier_bundle()
    table = sdata_blobs["table"]
    table.obsm["computed_area"] = np.zeros((table.n_obs, 3), dtype=np.float64)

    headless.compute_features_for_classifier(
        sdata_blobs,
        bundle,
        target=headless.HeadlessFeatureTarget(
            table_name="table",
            feature_key="computed_area",
            triplets=(headless.FeatureExtractionTriplet("global", "blobs_labels", None),),
            overwrite_feature_key=True,
        ),
    )

    assert table.obsm["computed_area"].shape == (table.n_obs, 1)
    assert list(table.uns[_FEATURE_MATRICES_KEY]["computed_area"]["feature_columns"]) == ["area"]


def test_apply_classifier_with_feature_extraction_writes_predictions(sdata_blobs: SpatialData) -> None:
    classifier = _make_area_classifier_bundle()

    result = headless.apply_classifier_with_feature_extraction(
        sdata_blobs,
        classifier=classifier,
        table_name="table",
        labels_name="blobs_labels",
        feature_key="computed_area",
        coordinate_system="global",
        annotation_column="with_features",
    )

    table = sdata_blobs["table"]
    assert result.feature_key == "computed_area"
    assert result.pred_class_column == "with_features_pred"
    assert "computed_area" in table.obsm
    assert "with_features_pred" in table.obs
    assert "with_features_pred_confidence" in table.obs
    assert table.uns[CLASSIFIER_CONFIG_KEY]["with_features_pred"]["feature_key"] == "computed_area"


def test_apply_classifier_with_feature_extraction_rejects_incompatible_feature_columns(
    sdata_blobs: SpatialData,
) -> None:
    bundle = _make_area_classifier_bundle()
    bundle.source_feature_metadata["feature_columns"] = ["not_area"]

    with pytest.raises(ValueError, match="do not match"):
        headless.apply_classifier_with_feature_extraction(
            sdata_blobs,
            bundle,
            table_name="table",
            labels_name="blobs_labels",
            feature_key="computed_area",
            coordinate_system="global",
        )

    assert "cd8_pred" not in sdata_blobs["table"].obs
    assert CLASSIFIER_CONFIG_KEY not in sdata_blobs["table"].uns


def test_apply_classifier_with_feature_extraction_requires_explicit_ambiguous_coordinate_system(
    sdata_blobs: SpatialData,
) -> None:
    bundle = _make_area_classifier_bundle()
    set_transformation(sdata_blobs.labels["blobs_labels"], Identity(), to_coordinate_system="also_global")

    with pytest.raises(ValueError, match="Pass `coordinate_system` explicitly"):
        headless.apply_classifier_with_feature_extraction(
            sdata_blobs,
            bundle,
            table_name="table",
            labels_name="blobs_labels",
            feature_key="computed_features",
        )


def test_apply_classifier_from_path_persists_backed_prediction_state(
    tmp_path: Path,
    backed_sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(backed_sdata_blobs)
    _set_feature_metadata(backed_sdata_blobs)
    bundle = _make_classifier_bundle(backed_sdata_blobs)
    classifier_path = tmp_path / "classifier.spatiato-classifier.joblib"
    write_classifier_export_bundle(classifier_path, bundle)
    # Not saved yet; the write of `obs` takes the annotations with it.
    create_annotation_column(backed_sdata_blobs, "table", "cd8", "other")
    add_annotation_class(backed_sdata_blobs, "table", "cd8", "unsure")

    result = headless.apply_classifier_from_path(backed_sdata_blobs, classifier_path, table_name="table")

    table = backed_sdata_blobs["table"]
    reread = read_zarr(backed_sdata_blobs.path)
    disk_table = reread["table"]
    entry = disk_table.uns[CLASSIFIER_CONFIG_KEY]["cd8_pred"]

    assert result.table_name == "table"
    assert "cd8_pred" in disk_table.obs
    assert "cd8_pred_confidence" in disk_table.obs
    assert list(disk_table.uns["cd8_pred_colors"]) == list(table.uns["cd8_pred_colors"])
    assert list(disk_table.obs["cd8"].cat.categories) == ["other", "unsure"]
    assert list(disk_table.uns["cd8_colors"]) == list(table.uns["cd8_colors"])
    assert disk_table.obs["cd8_pred"].tolist() == table.obs["cd8_pred"].tolist()
    assert np.allclose(
        disk_table.obs["cd8_pred_confidence"].to_numpy(dtype=np.float64),
        table.obs["cd8_pred_confidence"].to_numpy(dtype=np.float64),
    )
    # The whole entry round-trips through the store, including its `None` fields.
    assert entry["source"] == "apply_classifier"
    assert entry["classifier_path"] == str(classifier_path)
    assert entry["feature_key"] == "features_1"
    assert entry["pred_class_column"] == "cd8_pred"
    assert entry["pred_confidence_column"] == "cd8_pred_confidence"
    assert entry["prediction_scope"] is None
    assert entry["reason"] is None
    assert entry["model_provenance"]["class_labels_seen"].tolist() == ["CD8+", "other"]


def test_apply_classifier_with_feature_extraction_from_path_persists_backed_feature_and_prediction_state(
    tmp_path: Path,
    backed_sdata_blobs: SpatialData,
) -> None:
    bundle = _make_area_classifier_bundle()
    classifier_path = tmp_path / "classifier.spatiato-classifier.joblib"
    write_classifier_export_bundle(classifier_path, bundle)

    result = headless.apply_classifier_with_feature_extraction_from_path(
        backed_sdata_blobs,
        classifier_path,
        table_name="table",
        labels_name="blobs_labels",
        annotation_column="with_features",
    )

    reread = read_zarr(backed_sdata_blobs.path)
    disk_table = reread["table"]

    assert result.feature_key == "area_features"
    assert "area_features" in disk_table.obsm
    assert disk_table.obsm["area_features"].shape == backed_sdata_blobs["table"].obsm["area_features"].shape
    assert list(disk_table.uns[_FEATURE_MATRICES_KEY]["area_features"]["feature_columns"]) == list(
        bundle.feature_columns
    )
    assert "with_features_pred" in disk_table.obs
    assert "with_features_pred_confidence" in disk_table.obs
    entry = disk_table.uns[CLASSIFIER_CONFIG_KEY]["with_features_pred"]
    assert entry["classifier_path"] == str(classifier_path)
    assert entry["feature_key"] == "area_features"


def test_apply_classifier_rejects_missing_feature_key(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    bundle = _make_classifier_bundle(sdata_blobs)

    with pytest.raises(ValueError, match="not available in `.obsm`"):
        headless.apply_classifier(sdata_blobs, bundle, table_name="table", feature_key="missing_features")


def test_apply_classifier_rejects_missing_feature_metadata(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    bundle = _make_classifier_bundle(sdata_blobs)
    sdata_blobs["table"].uns.pop(_FEATURE_MATRICES_KEY)

    with pytest.raises(ValueError, match="missing Harpy metadata"):
        headless.apply_classifier(sdata_blobs, bundle, table_name="table")


def test_apply_classifier_rejects_feature_matrix_shape_drift(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    bundle = _make_classifier_bundle(sdata_blobs)
    table = sdata_blobs["table"]
    table.obsm["features_1"] = np.column_stack(
        [np.asarray(table.obsm["features_1"], dtype=np.float64), np.zeros(table.n_obs)]
    )

    with pytest.raises(ValueError, match="metadata"):
        headless.apply_classifier(sdata_blobs, bundle, table_name="table")


def test_apply_classifier_rejects_custom_feature_matrix_shape_drift_with_custom_message(
    sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs)
    table = sdata_blobs["table"]
    register_feature_matrix_metadata(
        table,
        "features_1",
        feature_columns=("is_large", "instance_fraction"),
    )
    bundle = _make_classifier_bundle(sdata_blobs)
    # Simulate stale custom metadata: the registered schema still has two
    # feature columns, but `np.column_stack(...)` adds a third live `.obsm`
    # column below.
    table.obsm["features_1"] = np.column_stack(
        [np.asarray(table.obsm["features_1"], dtype=np.float64), np.zeros(table.n_obs)]
    )

    with pytest.raises(ValueError, match="live `.obsm` width"):
        headless.apply_classifier(sdata_blobs, bundle, table_name="table")


def test_apply_classifier_rejects_feature_column_order_mismatch(sdata_blobs: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs)
    _set_feature_metadata(sdata_blobs)
    bundle = _make_classifier_bundle(sdata_blobs)
    sdata_blobs["table"].uns[_FEATURE_MATRICES_KEY]["features_1"]["feature_columns"] = [
        "instance_fraction",
        "is_large",
    ]

    with pytest.raises(ValueError, match="do not match"):
        headless.apply_classifier(sdata_blobs, bundle, table_name="table")


def test_apply_classifier_rejects_custom_feature_column_order_mismatch_with_custom_message(
    sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs)
    table = sdata_blobs["table"]
    register_feature_matrix_metadata(
        table,
        "features_1",
        feature_columns=("is_large", "instance_fraction"),
    )
    bundle = _make_classifier_bundle(sdata_blobs)
    table.uns[_FEATURE_MATRICES_KEY]["features_1"]["feature_columns"] = [
        "instance_fraction",
        "is_large",
    ]

    with pytest.raises(ValueError, match="same `feature_columns` in the same order"):
        headless.apply_classifier(sdata_blobs, bundle, table_name="table")


def test_apply_classifier_rejects_custom_target_feature_order_mismatch_with_custom_message(
    sdata_blobs: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs)
    # Build the bundle from Harpy-style metadata with feature columns
    # `is_large`, `instance_fraction`.
    _set_feature_metadata(sdata_blobs)
    bundle = _make_classifier_bundle(sdata_blobs)
    register_feature_matrix_metadata(
        sdata_blobs["table"],
        "features_1",
        feature_columns=("instance_fraction", "is_large"),
        overwrite=True,
    )

    with pytest.raises(ValueError, match="same `feature_columns` in the same order"):
        headless.apply_classifier(sdata_blobs, bundle, table_name="table")


def test_apply_classifier_selected_region_leaves_other_regions_unchanged(
    sdata_blobs_multi_region: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs_multi_region, table_name="table_multi")
    _set_feature_metadata(sdata_blobs_multi_region, table_name="table_multi")
    bundle = _make_classifier_bundle(sdata_blobs_multi_region, table_name="table_multi")
    table = sdata_blobs_multi_region["table_multi"]
    _set_earlier_predictions(sdata_blobs_multi_region, table_name="table_multi")

    result = headless.apply_classifier(
        sdata_blobs_multi_region,
        bundle,
        table_name="table_multi",
        prediction_regions=["blobs_labels"],
    )

    region_values = table.obs["region"].astype("string")
    selected_rows = region_values == "blobs_labels"
    hidden_rows = region_values == "blobs_labels_2"

    assert result.prediction_regions == ("blobs_labels",)
    assert result.n_predicted_rows == int(selected_rows.sum())
    assert table.obs.loc[selected_rows, "cd8_pred"].isin(["CD8+", "other"]).all()
    assert table.obs.loc[selected_rows, "cd8_pred_confidence"].between(0.0, 1.0).all()
    assert table.obs.loc[hidden_rows, "cd8_pred"].eq("unsure").all()
    assert table.obs.loc[hidden_rows, "cd8_pred_confidence"].eq(0.55).all()


def test_apply_classifier_clears_invalid_rows_in_prediction_scope(
    sdata_blobs_multi_region: SpatialData,
) -> None:
    _set_deterministic_features(sdata_blobs_multi_region, table_name="table_multi")
    _set_feature_metadata(sdata_blobs_multi_region, table_name="table_multi")
    bundle = _make_classifier_bundle(sdata_blobs_multi_region, table_name="table_multi")
    _set_invalid_feature_rows_for_region(sdata_blobs_multi_region, region_name="blobs_labels_2")
    table = sdata_blobs_multi_region["table_multi"]
    _set_earlier_predictions(sdata_blobs_multi_region, table_name="table_multi")

    result = headless.apply_classifier(sdata_blobs_multi_region, bundle, table_name="table_multi")

    region_values = table.obs["region"].astype("string")
    valid_rows = region_values == "blobs_labels"
    invalid_rows = region_values == "blobs_labels_2"

    assert result.prediction_regions == ("blobs_labels", "blobs_labels_2")
    assert result.n_predicted_rows == int(valid_rows.sum())
    assert result.n_skipped_feature_invalid_rows == int(invalid_rows.sum())
    assert table.obs.loc[valid_rows, "cd8_pred"].notna().all()
    assert table.obs.loc[valid_rows, "cd8_pred_confidence"].between(0.0, 1.0).all()
    assert table.obs.loc[invalid_rows, "cd8_pred"].isna().all()
    assert table.obs.loc[invalid_rows, "cd8_pred_confidence"].isna().all()


def test_apply_classifier_predicts_the_same_from_a_lazy_matrix(sdata_blobs_multi_region: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs_multi_region, table_name="table_multi")
    _set_feature_metadata(sdata_blobs_multi_region, table_name="table_multi")
    bundle = _make_classifier_bundle(sdata_blobs_multi_region, table_name="table_multi")
    table = sdata_blobs_multi_region["table_multi"]
    values = np.asarray(table.obsm["features_1"], dtype=np.float64)

    headless.apply_classifier(sdata_blobs_multi_region, bundle, table_name="table_multi")
    in_memory_classes = table.obs["cd8_pred"].astype("string").tolist()
    in_memory_confidences = table.obs["cd8_pred_confidence"].to_numpy(dtype=np.float64)

    table.obsm["features_1"] = da.from_array(values, chunks=(7, -1))
    headless.apply_classifier(sdata_blobs_multi_region, bundle, table_name="table_multi")

    assert table.obs["cd8_pred"].astype("string").tolist() == in_memory_classes
    np.testing.assert_array_equal(table.obs["cd8_pred_confidence"].to_numpy(dtype=np.float64), in_memory_confidences)


def _fail_for_the_second_region(block: np.ndarray, block_info: dict | None = None) -> np.ndarray:
    # Called for every computed block; the second chunk holds the rows of "blobs_labels_2".
    if block_info is not None and block_info[0]["chunk-location"][0] == 1:
        raise AssertionError("rows outside the prediction scope must not be read")
    return block


def test_apply_classifier_reads_only_the_prediction_rows(sdata_blobs_multi_region: SpatialData) -> None:
    _set_deterministic_features(sdata_blobs_multi_region, table_name="table_multi")
    _set_feature_metadata(sdata_blobs_multi_region, table_name="table_multi")
    bundle = _make_classifier_bundle(sdata_blobs_multi_region, table_name="table_multi")
    table = sdata_blobs_multi_region["table_multi"]
    region_values = table.obs["region"].astype("string").to_numpy()
    n_first_region = int((region_values == "blobs_labels").sum())
    # Test setup: the fixture keeps each region's rows contiguous, one chunk per region.
    assert (region_values[:n_first_region] == "blobs_labels").all()
    values = np.asarray(table.obsm["features_1"], dtype=np.float64)
    table.obsm["features_1"] = da.from_array(values, chunks=(n_first_region, -1)).map_blocks(
        _fail_for_the_second_region,
        dtype=values.dtype,
    )

    result = headless.apply_classifier(
        sdata_blobs_multi_region,
        bundle,
        table_name="table_multi",
        prediction_regions=["blobs_labels"],
    )

    assert result.n_predicted_rows == n_first_region
    assert table.obs["cd8_pred"].iloc[:n_first_region].notna().all()


def test_headless_module_avoids_direct_interactive_classifier_imports() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "spatiato" / "headless.py").read_text()
    import_modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            import_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            import_modules.add(node.module)

    assert "spatiato.widgets.object_classification.controller" not in import_modules
    assert not any(module.startswith("spatiato.widgets") for module in import_modules)
    assert "napari" not in import_modules
    assert "qtpy" not in import_modules
    assert "thread_worker" not in source
    assert "spatiato.widgets.feature_extraction.controller" not in import_modules

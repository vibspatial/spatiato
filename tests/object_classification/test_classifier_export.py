from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from spatiato.core.feature_matrix_metadata import HARPY_ADD_FEATURE_MATRIX_SOURCE_KIND
from spatiato.core.object_classification.classifier_export import (
    CLASSIFIER_EXPORT_BUNDLE_TYPE,
    CLASSIFIER_EXPORT_SCHEMA_VERSION,
    ClassifierExportBundle,
    read_classifier_export_bundle,
    write_classifier_export_bundle,
)

_MISSING = object()


def _make_bundle(
    *,
    source_channels: object = _MISSING,
    classes: Sequence[object] = ("CD8+", "other"),
) -> ClassifierExportBundle:
    feature_columns = ["mean__CD3", "mean__CD8a"]
    estimator = RandomForestClassifier(n_estimators=5, random_state=0, n_jobs=1)
    estimator.fit(np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64), np.array(classes))
    source_feature_metadata: dict[str, object] = {
        "feature_columns": feature_columns,
        "features": ["mean"],
        "source_kind": HARPY_ADD_FEATURE_MATRIX_SOURCE_KIND,
    }
    if source_channels is not _MISSING:
        source_feature_metadata["source_channels"] = source_channels

    return ClassifierExportBundle(
        schema_version=CLASSIFIER_EXPORT_SCHEMA_VERSION,
        created_at="2026-05-05T09:05:00+00:00",
        spatiato_version="0.0.0-test",
        sklearn_version=None,
        estimator=estimator,
        annotation_column="cd8",
        class_colors=dict(zip(classes, ["#111111", "#222222"], strict=True)),
        model_provenance={
            "feature_key": "features_cd3_cd8a",
            "model_type": "RandomForestClassifier",
            "rf_params": {"n_estimators": 5, "random_state": 0, "n_jobs": 1},
            "training_scope": "all",
            "training_regions": ["labels"],
            "n_features": 2,
            "training_timestamp": "2026-05-05T09:00:00+00:00",
            "n_training_labels": 2,
            "class_labels_seen": list(classes),
        },
        source_feature_metadata=source_feature_metadata,
    )


# The widget exports integer classes until its classes have names.
@pytest.mark.parametrize("classes", [("CD8+", "other"), (1, 2)])
def test_classifier_export_bundle_keeps_its_classes_and_colors(tmp_path: Path, classes: tuple[object, ...]) -> None:
    path = tmp_path / "classifier.spatiato-classifier.joblib"

    write_classifier_export_bundle(path, _make_bundle(classes=classes))
    loaded = read_classifier_export_bundle(path)

    assert loaded.schema_version == 3
    assert loaded.annotation_column == "cd8"
    assert loaded.class_labels_seen == classes
    assert loaded.class_colors == {classes[0]: "#111111", classes[1]: "#222222"}
    assert loaded.estimator.classes_.tolist() == list(classes)


@pytest.mark.parametrize("schema_version", [1, 2])
def test_read_classifier_export_bundle_refuses_an_older_schema_version(tmp_path: Path, schema_version: int) -> None:
    path = tmp_path / "old.spatiato-classifier.joblib"
    # An older version lacks other fields too; the version is checked first.
    joblib.dump({"bundle_type": CLASSIFIER_EXPORT_BUNDLE_TYPE, "schema_version": schema_version}, path)

    with pytest.raises(
        ValueError, match=f"Unsupported classifier export schema version: {schema_version}. Expected 3."
    ):
        read_classifier_export_bundle(path)


@pytest.mark.parametrize("missing", ["annotation_column", "class_colors"])
def test_read_classifier_export_bundle_refuses_a_missing_field(tmp_path: Path, missing: str) -> None:
    path = tmp_path / "damaged.spatiato-classifier.joblib"
    write_classifier_export_bundle(path, _make_bundle())
    payload = joblib.load(path)
    del payload[missing]
    joblib.dump(payload, path)

    with pytest.raises(ValueError, match=f"missing .*`{missing}`"):
        read_classifier_export_bundle(path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"annotation_column": ""}, "missing the name of its annotation column"),
        ({"class_colors": {"CD8+": "#111111"}}, "one color for each class"),
        ({"class_colors": {"other": "#222222", "CD8+": "#111111"}}, "in the same order"),
        ({"class_colors": {"CD8+": "#111111", "other": "no color"}}, "invalid color for class 'other'"),
    ],
)
def test_write_classifier_export_bundle_refuses_an_invalid_column_or_colors(
    tmp_path: Path,
    changes: dict[str, object],
    message: str,
) -> None:
    path = tmp_path / "invalid.spatiato-classifier.joblib"

    with pytest.raises(ValueError, match=message):
        write_classifier_export_bundle(path, replace(_make_bundle(), **changes))
    assert not path.exists()


@pytest.mark.parametrize(
    ("class_labels_seen", "message"),
    [
        (["CD8+", "unsure"], "do not match the fitted estimator"),
        (["CD8+", 2], "only class names, or only integers"),
        ([True, False], "only class names, or only integers"),
        (["CD8+", ""], "only class names, or only integers"),
    ],
)
def test_write_classifier_export_bundle_refuses_invalid_classes(
    tmp_path: Path,
    class_labels_seen: list[object],
    message: str,
) -> None:
    bundle = _make_bundle()
    bundle.model_provenance["class_labels_seen"] = class_labels_seen

    with pytest.raises(ValueError, match=message):
        write_classifier_export_bundle(tmp_path / "invalid.spatiato-classifier.joblib", bundle)


def test_classifier_export_bundle_source_channels_missing_is_none() -> None:
    assert _make_bundle().source_channels is None
    assert _make_bundle(source_channels=None).source_channels is None


def test_classifier_export_bundle_source_channels_casts_sequence_to_tuple() -> None:
    bundle = _make_bundle(source_channels=["CD3", "CD8a"])

    assert bundle.source_channels == ("CD3", "CD8a")


def test_classifier_export_bundle_source_channels_casts_numpy_array() -> None:
    bundle = _make_bundle(source_channels=np.array(["CD3", "CD8a"]))

    assert bundle.source_channels == ("CD3", "CD8a")


def test_classifier_export_bundle_source_channels_rejects_non_sequence() -> None:
    with pytest.raises(ValueError, match="sequence"):
        _ = _make_bundle(source_channels="CD3").source_channels


def test_classifier_export_bundle_source_channels_rejects_multidimensional_array() -> None:
    with pytest.raises(ValueError, match="1-dimensional"):
        _ = _make_bundle(source_channels=np.array([["CD3", "CD8a"]])).source_channels

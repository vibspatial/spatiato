"""The contract of docs/development/annotation_columns.md, over several edits, trainings and reloads.

`test_annotation.py` and `test_classifier.py` test each function on its own.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from harpy.io import read_zarr
from matplotlib.colors import to_rgba
from pytestqt.qtbot import QtBot
from sklearn.ensemble import RandomForestClassifier
from spatialdata import SpatialData

import spatiato.widgets.object_classification.controller as controller_module
from spatiato.core.class_palette import default_categorical_colors
from spatiato.core.feature_matrix_metadata import register_feature_matrix_metadata
from spatiato.core.object_classification.annotation import (
    add_annotation_class,
    create_annotation_column,
    get_annotation_column_names,
    remove_annotation_class,
    rename_annotation_class,
    set_annotation_class_for_rows,
)
from spatiato.core.object_classification.classifier import (
    PredictionClasses,
    ScopePredictions,
    prediction_classes_from_annotations,
    prediction_classes_from_column_and_classifier,
    validate_classification_columns,
    write_prediction_state,
)
from spatiato.core.object_classification.classifier_export import (
    ClassifierModelSnapshot,
    build_classifier_export_bundle,
    write_classifier_export_bundle,
)
from spatiato.core.object_classification.columns import CLASSIFIER_CONFIG_KEY
from spatiato.core.spatial_query import (
    CanonicalCenterQueryResult,
    apply_spatial_annotation,
    compute_canonical_centers,
    prepare_spatial_annotation,
    read_canonical_centers_region,
    summarize_spatial_annotation,
)
from spatiato.headless import apply_classifier_from_path
from spatiato.widgets.object_classification.controller import ClassifierController

TABLE_NAME = "table"


def _class_colors(sdata: SpatialData, column_name: str) -> dict[str, str]:
    """Return the color of each class of a column, in order; there must be one color per class."""
    table = sdata[TABLE_NAME]
    if column_name not in table.obs:
        return {}
    classes = table.obs[column_name].cat.categories.tolist()
    colors = [str(color) for color in table.uns[f"{column_name}_colors"]]
    return dict(zip(classes, colors, strict=True))


def _row_classes(sdata: SpatialData, column_name: str) -> list[str | None]:
    """Return the class of each row, `None` for a row without one."""
    table = sdata[TABLE_NAME]
    if column_name not in table.obs:
        return [None] * table.n_obs
    return [None if pd.isna(value) else str(value) for value in table.obs[column_name]]


def _write_cd8_predictions(
    sdata: SpatialData,
    column_classes: PredictionClasses,
    predictions: Mapping[int, str | None],
) -> bool:
    """Write the class of each row of the scope, `None` for a skipped row; return whether anything changed."""
    table = sdata[TABLE_NAME]
    predicted_rows = {position: name for position, name in predictions.items() if name is not None}
    state_change = write_prediction_state(
        table,
        "cd8_pred",
        column_classes=column_classes,
        predictions=ScopePredictions(
            prediction_scope_positions=np.asarray(list(predictions), dtype=np.int64),
            predicted_positions=np.asarray(list(predicted_rows), dtype=np.int64),
            predicted_classes=np.asarray(list(predicted_rows.values()), dtype=object),
            predicted_confidences=np.full(len(predicted_rows), 0.9),
        ),
    )
    table.uns[CLASSIFIER_CONFIG_KEY] = {"cd8_pred": {"annotation_column": "cd8"}}
    return state_change.changed


def _train(sdata: SpatialData) -> bool:
    """Predict every row, with the classes of `cd8` in turn; return whether anything changed."""
    table = sdata[TABLE_NAME]
    column_classes = prediction_classes_from_annotations(table, "cd8")
    classes = column_classes.classes
    predictions = {position: str(classes[position % len(classes)]) for position in range(table.n_obs)}
    return _write_cd8_predictions(sdata, column_classes, predictions)


def test_classes_and_colors_step_by_step(sdata_blobs: SpatialData) -> None:
    """Follow the example of docs/development/annotation_columns.md; change both together."""
    yellow, cyan, magenta = default_categorical_colors(3)

    create_annotation_column(sdata_blobs, TABLE_NAME, "cd8", "CD8+")
    add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "other")
    _train(sdata_blobs)
    assert _class_colors(sdata_blobs, "cd8") == {"CD8+": yellow, "other": cyan}
    assert _class_colors(sdata_blobs, "cd8_pred") == {"CD8+": yellow, "other": cyan}

    remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "other")
    assert _class_colors(sdata_blobs, "cd8") == {"CD8+": yellow}
    assert _class_colors(sdata_blobs, "cd8_pred") == {"CD8+": yellow, "other": cyan}

    add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "unsure")
    assert _class_colors(sdata_blobs, "cd8") == {"CD8+": yellow, "unsure": magenta}
    assert _class_colors(sdata_blobs, "cd8_pred") == {"CD8+": yellow, "other": cyan}

    rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+", "CD8 T cell")
    assert _class_colors(sdata_blobs, "cd8") == {"CD8 T cell": yellow, "unsure": magenta}
    assert _class_colors(sdata_blobs, "cd8_pred") == {"CD8 T cell": yellow, "other": cyan}

    _train(sdata_blobs)
    assert _class_colors(sdata_blobs, "cd8") == {"CD8 T cell": yellow, "unsure": magenta}
    assert _class_colors(sdata_blobs, "cd8_pred") == {"CD8 T cell": yellow, "unsure": magenta}


CLASS_NAMES = ("other", "CD8+", "unsure", "CD14+")
N_SEQUENCES = 300
N_STEPS = 10
# Fewer, because fitting and files take time; longer, to apply a classifier
# that was trained earlier in the same sequence.
N_SEQUENCES_WITH_CLASSIFIERS = 30
N_STEPS_WITH_CLASSIFIERS = 25

# The annotation colors, the class of each row, and the prediction of each row.
type _State = tuple[dict[str, str], list[str | None], list[str | None]]


class _RandomEdits:
    """Make random edits of the column `cd8`, and check the contract after each.

    The checks know nothing about how the functions work. They compare the
    table before and after a step with what the step should do.
    """

    def __init__(self, sdata: SpatialData, seed: int) -> None:
        self.sdata = sdata
        self.rng = random.Random(seed)
        table = sdata[TABLE_NAME]
        for column_name in ("cd8", "cd8_pred", "cd8_pred_confidence"):
            if column_name in table.obs:
                del table.obs[column_name]
            table.uns.pop(f"{column_name}_colors", None)
        table.uns.pop(CLASSIFIER_CONFIG_KEY, None)
        self.steps = [f"seed {seed}"]
        # A classifier can be applied before the table has any annotations.
        for _ in range(self.rng.choice([0, 1, 2])):
            self._apply_exported_classifier(self.rng.sample(CLASS_NAMES, 2))
        first_class = self.rng.choice(CLASS_NAMES)
        if self.rng.random() < 0.5:
            self._annotate_in_spatial_query(first_class)
        else:
            self.steps.append(f"create {first_class}")
            create_annotation_column(sdata, TABLE_NAME, "cd8", first_class)
        self._check_colors()

    def step(self) -> None:
        classes = list(_class_colors(self.sdata, "cd8"))
        unused_names = [name for name in CLASS_NAMES if name not in classes]
        choices = ["apply an exported classifier", "annotate in Spatial Query"]
        if unused_names:
            choices.append("add")
        if classes:
            choices.extend(["remove", "annotate", "train"])
        if classes and unused_names:
            choices.append("rename")

        choice = self.rng.choice(choices)
        if choice == "add":
            self._add(self.rng.choice(unused_names))
        elif choice == "remove":
            self._remove(self.rng.choice(classes))
        elif choice == "rename":
            self._rename(self.rng.choice(classes), self.rng.choice(unused_names))
        elif choice == "annotate":
            self._annotate(self.rng.choice(classes))
        elif choice == "annotate in Spatial Query":
            # Any name, also one that is not a class yet, or none to clear the rows.
            self._annotate_in_spatial_query(self.rng.choice([*CLASS_NAMES, None]))
        elif choice == "train":
            self._train(classes)
        else:
            self._apply_exported_classifier(self.rng.sample(CLASS_NAMES, 2))
        self._check_colors()

    def _add(self, name: str) -> None:
        self.steps.append(f"add {name}")
        colors, rows, predictions = self._state()
        add_annotation_class(self.sdata, TABLE_NAME, "cd8", name)
        new_colors, new_rows, new_predictions = self._state()
        self._check(list(new_colors) == [*colors, name], "the class is not at the end of the list")
        self._check({**new_colors, **colors} == new_colors, "another class changed color")
        self._check(new_rows == rows, "a row changed")
        self._check(new_predictions == predictions, "a prediction changed")

    def _remove(self, name: str) -> None:
        self.steps.append(f"remove {name}")
        colors, rows, predictions = self._state()
        remove_annotation_class(self.sdata, TABLE_NAME, "cd8", name)
        new_colors, new_rows, new_predictions = self._state()
        del colors[name]
        self._check(list(new_colors.items()) == list(colors.items()), "another class changed color or place")
        self._check(new_rows == [None if row == name else row for row in rows], "the wrong rows changed")
        self._check(new_predictions == predictions, "a prediction changed")

    def _rename(self, name: str, new_name: str) -> None:
        self.steps.append(f"rename {name} to {new_name}")
        colors, rows, predictions = self._state()
        rename_annotation_class(self.sdata, TABLE_NAME, "cd8", name, new_name)
        new_colors, new_rows, new_predictions = self._state()
        expected_colors = [(new_name if key == name else key, color) for key, color in colors.items()]
        self._check(list(new_colors.items()) == expected_colors, "a class changed color or place")
        self._check(new_rows == [new_name if row == name else row for row in rows], "the wrong rows changed")
        # Predictions that already had the new name are of a removed class.
        expected_predictions: list[str | None] = []
        for prediction in predictions:
            if prediction == new_name:
                expected_predictions.append(None)
            else:
                expected_predictions.append(new_name if prediction == name else prediction)
        self._check(new_predictions == expected_predictions, "the wrong predictions changed")

    def _annotate(self, name: str) -> None:
        n_obs = self.sdata[TABLE_NAME].n_obs
        positions = self.rng.sample(range(n_obs), 5)
        self.steps.append(f"annotate rows {positions} as {name}")
        colors, rows, predictions = self._state()
        mask = pd.Series(np.isin(np.arange(n_obs), positions), index=self.sdata[TABLE_NAME].obs.index)
        set_annotation_class_for_rows(self.sdata, TABLE_NAME, "cd8", mask, name)
        for position in positions:
            rows[position] = name
        self._check(self._state() == (colors, rows, predictions), "more changed than these rows")

    def _annotate_in_spatial_query(self, name: str | None) -> None:
        """Give matched rows a class by typing its name, or clear them; creates the column when it is missing."""
        region = read_canonical_centers_region(self.sdata, table_name=TABLE_NAME, labels_name="blobs_labels")
        matched = self.rng.sample(range(len(region.instance_ids)), 5)
        positions = sorted(int(position) for position in region.row_positions[matched])
        self.steps.append(f"in Spatial Query, annotate rows {positions} as {name}")
        colors, rows, predictions = self._state()
        preparation = prepare_spatial_annotation(
            self.sdata,
            query_result=CanonicalCenterQueryResult(
                canonical_centers=region, matched_instance_ids=np.sort(region.instance_ids[matched])
            ),
            column_name="cd8",
            column_mode="existing" if "cd8" in self.sdata[TABLE_NAME].obs else "new",
        )
        apply_spatial_annotation(self.sdata, preparation, summarize_spatial_annotation(preparation, name))
        new_colors, new_rows, new_predictions = self._state()
        expected_classes = [*colors] if name is None or name in colors else [*colors, name]
        self._check(list(new_colors) == expected_classes, "the classes are not the old ones and the typed one")
        self._check({**new_colors, **colors} == new_colors, "another class changed color")
        for position in positions:
            rows[position] = name
        self._check(new_rows == rows, "the wrong rows changed")
        self._check(new_predictions == predictions, "a prediction changed")

    def _train(self, classes: list[str]) -> None:
        new_predictions = self._random_predictions(classes)
        self.steps.append(f"train, predicting {len(new_predictions)} rows")
        state_before = self._state()
        column_classes = prediction_classes_from_annotations(self.sdata[TABLE_NAME], "cd8")
        _write_cd8_predictions(self.sdata, column_classes, new_predictions)
        self._check_trained(state_before, new_predictions)

    def _check_trained(self, state_before: _State, new_predictions: Mapping[int, str | None]) -> None:
        colors, rows, predictions = state_before
        for position, prediction in enumerate(predictions):
            if prediction not in colors:
                predictions[position] = None
        for position, prediction in new_predictions.items():
            predictions[position] = prediction
        self._check(self._state() == (colors, rows, predictions), "the wrong rows or annotations changed")
        prediction_colors = _class_colors(self.sdata, "cd8_pred")
        self._check(
            list(prediction_colors.items()) == list(colors.items()),
            "the predictions do not have the classes and colors of the annotations",
        )

    def _apply_exported_classifier(self, classes: list[str]) -> None:
        new_predictions = self._random_predictions(classes)
        class_colors = self._random_colors(classes)
        self.steps.append(f"apply a classifier of {class_colors}, predicting {len(new_predictions)} rows")
        state_before = self._state()
        prediction_colors_before = _class_colors(self.sdata, "cd8_pred")
        column_classes = prediction_classes_from_column_and_classifier(
            self.sdata[TABLE_NAME],
            "cd8_pred",
            classifier_class_colors=class_colors,
            annotation_column="cd8",
        )
        _write_cd8_predictions(self.sdata, column_classes, new_predictions)
        self._check_applied(state_before, prediction_colors_before, class_colors, new_predictions)

    def _check_applied(
        self,
        state_before: _State,
        prediction_colors: Mapping[str, str],
        class_colors: Mapping[str, str],
        new_predictions: Mapping[int, str | None],
    ) -> None:
        """Check a table after a classifier with `class_colors`; `prediction_colors` are those from before."""
        colors, rows, predictions = state_before
        for position, prediction in new_predictions.items():
            predictions[position] = prediction
        self._check(self._state() == (colors, rows, predictions), "the wrong rows or annotations changed")
        new_prediction_colors = _class_colors(self.sdata, "cd8_pred")
        new_classes = [name for name in class_colors if name not in prediction_colors]
        self._check(
            list(new_prediction_colors) == [*prediction_colors, *new_classes],
            "the predictions lost a class",
        )
        self._check(
            {**new_prediction_colors, **prediction_colors} == new_prediction_colors,
            "a class of the predictions changed color",
        )
        table_colors = {to_rgba(color) for color in [*colors.values(), *prediction_colors.values()]}
        for name in new_classes:
            if name not in colors and to_rgba(class_colors[name]) not in table_colors:
                self._check(
                    new_prediction_colors[name] == class_colors[name],
                    f"{name} did not get its color in the classifier",
                )

    def _check_colors(self) -> None:
        """Check that a color stands for one class, in the annotations and the predictions together."""
        colors = {name: to_rgba(color) for name, color in _class_colors(self.sdata, "cd8").items()}
        prediction_colors = {name: to_rgba(color) for name, color in _class_colors(self.sdata, "cd8_pred").items()}
        for name, color in colors.items():
            if name in prediction_colors:
                self._check(prediction_colors[name] == color, f"{name} has another color in the predictions")
        all_colors = {**prediction_colors, **colors}
        self._check(len(set(all_colors.values())) == len(all_colors), "two classes have the same color")
        validate_classification_columns(self.sdata, TABLE_NAME, "cd8")

    def _random_predictions(self, classes: list[str]) -> dict[int, str | None]:
        """Return a class for each row of the scope: every row, or the first half."""
        n_obs = self.sdata[TABLE_NAME].n_obs
        return dict(enumerate(self.rng.choices(classes, k=self.rng.choice([n_obs, n_obs // 2]))))

    def _random_colors(self, classes: list[str]) -> dict[str, str]:
        return dict(zip(classes, self.rng.sample(default_categorical_colors(6), len(classes)), strict=True))

    def _state(self) -> _State:
        """Return the annotation colors, the class of each row, and the prediction of each row."""
        return (
            _class_colors(self.sdata, "cd8"),
            _row_classes(self.sdata, "cd8"),
            _row_classes(self.sdata, "cd8_pred"),
        )

    def _check(self, holds: bool, problem: str) -> None:
        assert holds, f"{problem}, after: {' -> '.join(self.steps)}"


def test_random_edits_keep_the_contract(sdata_blobs: SpatialData) -> None:
    """Edit, train and apply in any order; the seeds are fixed, so every run is the same."""
    compute_canonical_centers(sdata_blobs, table_name=TABLE_NAME)
    for seed in range(N_SEQUENCES):
        edits = _RandomEdits(sdata_blobs, seed)
        for _ in range(N_STEPS):
            edits.step()


FEATURE_KEY = "features_1"
REGIONS = ("blobs_labels", "blobs_labels_2")


# Few trees: the tests fit many classifiers, and do not need good ones.
FOREST_PARAMS = {"n_estimators": 3, "random_state": 0, "n_jobs": 1}


def _fit(features: np.ndarray, classes: Sequence[str]) -> RandomForestClassifier:
    return RandomForestClassifier(**FOREST_PARAMS).fit(features, np.asarray(classes))


def _export_classifier(
    path: Path, estimator: RandomForestClassifier, class_colors: Mapping[str, str], feature_metadata: dict[str, object]
) -> None:
    """Export a classifier of `cd8` to a file, as the widget does."""
    classes = [str(name) for name in estimator.classes_]
    snapshot = ClassifierModelSnapshot(
        estimator=estimator,
        annotation_column="cd8",
        class_colors={name: class_colors[name] for name in classes},
        model_provenance={
            "feature_key": FEATURE_KEY,
            "model_type": "RandomForestClassifier",
            "rf_params": dict(FOREST_PARAMS),
            "training_scope": "all",
            "training_regions": ["blobs_labels"],
            "n_features": estimator.n_features_in_,
            "training_timestamp": "2026-05-05T09:00:00+00:00",
            "n_training_labels": 10,
            "class_labels_seen": classes,
        },
        feature_metadata=feature_metadata,
        feature_key=FEATURE_KEY,
    )
    write_classifier_export_bundle(path, build_classifier_export_bundle(snapshot))


class _RandomEditsWithClassifiers(_RandomEdits):
    """The same edits and checks, with real classifiers instead of made-up predictions.

    - Train: let the widget's controller train on the annotated rows, predict
      one region or all, and export the classifier to a file.
    - Apply: read a file and apply it to one region or all. The file is one
      that was exported earlier in the sequence, whose classes may have been
      renamed or removed since, or one from another sample.

    The expected predictions come from a classifier that the test fits itself,
    on the rows the controller should have used.
    """

    def __init__(self, sdata: SpatialData, seed: int, export_dir: Path, qtbot: QtBot) -> None:
        self.qtbot = qtbot
        self.controller = ClassifierController(debounce_interval_ms=0)
        self.export_dir = export_dir
        # The classifiers trained in this sequence, with their files and colors.
        self.exports: list[tuple[Path, RandomForestClassifier, dict[str, str]]] = []
        self.n_trained = 0
        self.n_applied_own = 0
        super().__init__(sdata, seed)

    def _train(self, classes: list[str]) -> None:
        # As a user does: first annotate some rows of the classes without any.
        for name in classes:
            if name not in _row_classes(self.sdata, "cd8"):
                self._annotate(name)
        table = self.sdata[TABLE_NAME]
        annotated_rows: dict[int, str] = {}
        for position, name in enumerate(_row_classes(self.sdata, "cd8")):
            if name is not None and np.isfinite(table.obsm[FEATURE_KEY][position]).all():
                annotated_rows[position] = name

        regions = self._random_regions()
        self.steps.append(f"train on {annotated_rows}, predicting {regions}")
        state_before = self._state()
        prediction_colors_before = _class_colors(self.sdata, "cd8_pred")
        self._train_in_controller(regions)
        if len(set(annotated_rows.values())) < 2:
            # The annotated rows have one class, and a classifier needs two.
            self._check(self.controller.status_kind == "warning", self.controller.status_message)
            self._check_not_trained(state_before, prediction_colors_before, regions)
            return

        self._check(self.controller.status_kind == "success", self.controller.status_message)
        estimator = _fit(table.obsm[FEATURE_KEY][list(annotated_rows)], list(annotated_rows.values()))
        self._check_trained(state_before, self._expected_predictions(estimator, regions))
        path = self._new_export_path()
        self.controller.export_classifier(path)
        self.exports.append((path, estimator, self._learned_class_colors(estimator, state_before[0])))
        self.n_trained += 1

    def _train_in_controller(self, regions: tuple[str, ...]) -> None:
        """Train as the widget does, on the annotations of both regions, and wait for the worker."""
        self.controller.bind(
            self.sdata,
            regions[0],
            TABLE_NAME,
            FEATURE_KEY,
            training_scope="all",
            prediction_scope="all" if regions == REGIONS else "selected_segmentation_only",
            annotation_column="cd8",
        )
        self.controller.retrain_now()
        self.qtbot.waitUntil(lambda: not self.controller.is_training, timeout=5000)

    def _check_not_trained(
        self, state_before: _State, prediction_colors_before: Mapping[str, str], regions: Sequence[str]
    ) -> None:
        """Check that only the predictions of the regions are gone, and no class or color."""
        colors, rows, predictions = state_before
        for position in np.flatnonzero(self.sdata[TABLE_NAME].obs["region"].isin(regions)):
            predictions[position] = None
        self._check(self._state() == (colors, rows, predictions), "the wrong rows or annotations changed")
        self._check(
            _class_colors(self.sdata, "cd8_pred") == prediction_colors_before,
            "the predictions changed classes or colors",
        )

    def _apply_exported_classifier(self, classes: list[str]) -> None:
        if self.n_trained > 0 and self.rng.random() < 0.7:
            path, estimator, class_colors = self.rng.choice(self.exports)
            self.n_applied_own += 1
        else:
            features = np.random.default_rng(self.rng.randrange(1000)).normal(size=(20, 2))
            path = self._new_export_path()
            estimator = _fit(features, classes * 10)
            class_colors = self._learned_class_colors(estimator, self._random_colors(classes))
            feature_metadata = self.sdata[TABLE_NAME].uns["feature_matrices"][FEATURE_KEY]
            _export_classifier(path, estimator, class_colors, feature_metadata)
        regions = self._random_regions()
        self.steps.append(f"apply {path.name}, a classifier of {class_colors}, to {regions}")
        new_predictions = self._expected_predictions(estimator, regions)
        state_before = self._state()
        prediction_colors_before = _class_colors(self.sdata, "cd8_pred")
        apply_classifier_from_path(self.sdata, path, table_name=TABLE_NAME, prediction_regions=regions)
        self._check_applied(state_before, prediction_colors_before, class_colors, new_predictions)

    def _new_export_path(self) -> Path:
        return self.export_dir / f"{self.steps[0]}, step {len(self.steps)}.joblib"

    def _learned_class_colors(
        self, estimator: RandomForestClassifier, class_colors: Mapping[str, str]
    ) -> dict[str, str]:
        """Return the color of each class the classifier learned, in its order."""
        return {str(name): class_colors[str(name)] for name in estimator.classes_}

    def _expected_predictions(self, estimator: RandomForestClassifier, regions: Sequence[str]) -> dict[int, str | None]:
        """Ask the classifier for the class of each row of the regions, `None` for a row with a NaN feature."""
        table = self.sdata[TABLE_NAME]
        predictions: dict[int, str | None] = {}
        for position in np.flatnonzero(table.obs["region"].isin(regions)):
            features = table.obsm[FEATURE_KEY][[position]]
            predictions[int(position)] = str(estimator.predict(features)[0]) if np.isfinite(features).all() else None
        return predictions

    def _random_regions(self) -> tuple[str, ...]:
        return self.rng.choice([REGIONS, REGIONS[:1], REGIONS[1:]])


def _use_table_with_two_regions(sdata: SpatialData, features: np.ndarray) -> None:
    """Give the tests the table of both regions, with these features."""
    sdata.tables[TABLE_NAME] = sdata.tables.pop("table_multi")
    sdata[TABLE_NAME].obsm[FEATURE_KEY] = features
    register_feature_matrix_metadata(sdata[TABLE_NAME], FEATURE_KEY, feature_columns=("a", "b"), overwrite=True)


def test_random_edits_with_classifiers_keep_the_contract(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, sdata_blobs_multi_region: SpatialData, tmp_path: Path
) -> None:
    """The random edits, with training and export in `ClassifierController`, and `apply_classifier_from_path(...)`."""
    monkeypatch.setattr(controller_module, "RANDOM_FOREST_PARAMS", FOREST_PARAMS)
    n_obs = sdata_blobs_multi_region["table_multi"].n_obs
    features = np.random.default_rng(0).normal(size=(n_obs, 2))
    # One row of each region cannot be predicted.
    features[[3, n_obs - 3], 0] = np.nan
    _use_table_with_two_regions(sdata_blobs_multi_region, features)
    compute_canonical_centers(sdata_blobs_multi_region, table_name=TABLE_NAME)

    n_trained = 0
    n_applied_own = 0
    for seed in range(N_SEQUENCES_WITH_CLASSIFIERS):
        edits = _RandomEditsWithClassifiers(sdata_blobs_multi_region, seed, tmp_path, qtbot)
        for _ in range(N_STEPS_WITH_CLASSIFIERS):
            edits.step()
        n_trained += edits.n_trained
        n_applied_own += edits.n_applied_own

    # The sequences do reach the steps this test is for.
    assert n_trained > N_SEQUENCES_WITH_CLASSIFIERS // 2
    assert n_applied_own > N_SEQUENCES_WITH_CLASSIFIERS // 2


def test_train_export_and_apply_to_another_sample(
    sdata_blobs: SpatialData, sdata_blobs_multi_region: SpatialData, tmp_path: Path
) -> None:
    """Follow the color example of docs/development/annotation_columns.md, from training to applying."""
    yellow, cyan, magenta = default_categorical_colors(3)
    blue, red = "#0000ff", "#ff0000"

    # The first sample: train on three classes, and export.
    table = sdata_blobs[TABLE_NAME]
    class_of_row = [("CD8+", "CD14+", "NK")[position % 3] for position in range(table.n_obs)]
    table.obsm[FEATURE_KEY] = np.asarray([[position % 3, 0.0] for position in range(table.n_obs)])
    register_feature_matrix_metadata(table, FEATURE_KEY, feature_columns=("a", "b"), overwrite=True)
    create_annotation_column(sdata_blobs, TABLE_NAME, "cd8", "CD8+")
    add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD14+")
    add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "NK")
    table.uns["cd8_colors"] = [blue, red, yellow]
    for name in ("CD8+", "CD14+", "NK"):
        rows = pd.Series([row_class == name for row_class in class_of_row], index=table.obs.index)
        set_annotation_class_for_rows(sdata_blobs, TABLE_NAME, "cd8", rows, name)
    estimator = _fit(table.obsm[FEATURE_KEY], _row_classes(sdata_blobs, "cd8"))
    column_classes = prediction_classes_from_annotations(table, "cd8")
    class_colors = {str(name): color for name, color in zip(column_classes.classes, column_classes.colors, strict=True)}
    path = tmp_path / "cd8.joblib"
    _export_classifier(path, estimator, class_colors, table.uns["feature_matrices"][FEATURE_KEY])

    # The second sample: "CD8+" is annotated, and "unsure" is only in the predictions.
    other_table = sdata_blobs_multi_region["table_multi"]
    features = np.asarray([[position % 3, 0.0] for position in range(other_table.n_obs)])
    features[4] = np.nan
    _use_table_with_two_regions(sdata_blobs_multi_region, features)
    create_annotation_column(sdata_blobs_multi_region, TABLE_NAME, "cd8", "CD8+")
    add_annotation_class(sdata_blobs_multi_region, TABLE_NAME, "cd8", "other")
    add_annotation_class(sdata_blobs_multi_region, TABLE_NAME, "cd8", "unsure")
    remove_annotation_class(sdata_blobs_multi_region, TABLE_NAME, "cd8", "other")
    _train(sdata_blobs_multi_region)
    remove_annotation_class(sdata_blobs_multi_region, TABLE_NAME, "cd8", "unsure")
    predictions_before = _row_classes(sdata_blobs_multi_region, "cd8_pred")
    assert _class_colors(sdata_blobs_multi_region, "cd8_pred") == {"CD8+": yellow, "unsure": magenta}

    apply_classifier_from_path(
        sdata_blobs_multi_region, path, table_name=TABLE_NAME, prediction_regions=["blobs_labels"]
    )

    # Row 4 cannot be predicted, and the rows of the other region keep their predictions.
    in_first_region = sdata_blobs_multi_region[TABLE_NAME].obs["region"] == "blobs_labels"
    expected_predictions: list[str | None] = []
    for position, applies in enumerate(in_first_region):
        if not applies:
            expected_predictions.append(predictions_before[position])
        elif position == 4:
            expected_predictions.append(None)
        else:
            expected_predictions.append(("CD8+", "CD14+", "NK")[position % 3])
    assert _row_classes(sdata_blobs_multi_region, "cd8_pred") == expected_predictions
    assert list(_class_colors(sdata_blobs_multi_region, "cd8_pred").items()) == [
        ("CD8+", yellow),
        ("unsure", magenta),
        ("CD14+", red),
        ("NK", cyan),
    ]
    assert _class_colors(sdata_blobs_multi_region, "cd8") == {"CD8+": yellow}
    validate_classification_columns(sdata_blobs_multi_region, TABLE_NAME, "cd8")


def test_classes_colors_and_predictions_survive_a_write_and_a_read(sdata_blobs: SpatialData, tmp_path: Path) -> None:
    # "unsure" and "CD4+" have no row, the classes are not in alphabetical
    # order, and "no_classes" lost its only class.
    create_annotation_column(sdata_blobs, TABLE_NAME, "cd8", "other")
    for name in ("unsure", "CD8+", "CD4+"):
        add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", name)
    rows = pd.Series(np.arange(sdata_blobs[TABLE_NAME].n_obs) < 3, index=sdata_blobs[TABLE_NAME].obs.index)
    set_annotation_class_for_rows(sdata_blobs, TABLE_NAME, "cd8", rows, "CD8+")
    create_annotation_column(sdata_blobs, TABLE_NAME, "no_classes", "x")
    remove_annotation_class(sdata_blobs, TABLE_NAME, "no_classes", "x")
    _train(sdata_blobs)
    # The predictions still have "unsure".
    remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "unsure")

    sdata_blobs.write(tmp_path / "sdata.zarr")
    reloaded = read_zarr(tmp_path / "sdata.zarr")

    assert get_annotation_column_names(reloaded, TABLE_NAME) == ["cd8", "no_classes"]
    for column_name in ("cd8", "cd8_pred", "no_classes"):
        colors = list(_class_colors(sdata_blobs, column_name).items())
        assert list(_class_colors(reloaded, column_name).items()) == colors
        assert _row_classes(reloaded, column_name) == _row_classes(sdata_blobs, column_name)
    validate_classification_columns(reloaded, TABLE_NAME, "cd8")

    # The edits go on where they were: "unsure" gets its color back, and the
    # same training again changes nothing after the first one.
    add_annotation_class(reloaded, TABLE_NAME, "cd8", "unsure")
    assert _class_colors(reloaded, "cd8")["unsure"] == _class_colors(reloaded, "cd8_pred")["unsure"]
    add_annotation_class(reloaded, TABLE_NAME, "no_classes", "y")
    assert _train(reloaded)
    assert not _train(reloaded)

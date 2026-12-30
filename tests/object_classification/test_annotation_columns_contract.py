"""The contract of docs/development/annotation_columns.md, over several edits, trainings and reloads.

`test_annotation.py` and `test_classifier.py` test each function on its own.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from harpy.io import read_zarr
from matplotlib.colors import to_rgba
from spatialdata import SpatialData

from spatiato.core.class_palette import default_categorical_colors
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
from spatiato.core.object_classification.columns import CLASSIFIER_CONFIG_KEY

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
    predicted_classes: Sequence[str],
) -> bool:
    """Predict the first rows as `predicted_classes`; return whether anything changed."""
    table = sdata[TABLE_NAME]
    positions = np.arange(len(predicted_classes), dtype=np.int64)
    state_change = write_prediction_state(
        table,
        "cd8_pred",
        column_classes=column_classes,
        predictions=ScopePredictions(
            prediction_scope_positions=positions,
            predicted_positions=positions,
            predicted_classes=np.asarray(predicted_classes, dtype=object),
            predicted_confidences=np.full(len(positions), 0.9),
        ),
    )
    table.uns[CLASSIFIER_CONFIG_KEY] = {"cd8_pred": {"annotation_column": "cd8"}}
    return state_change.changed


def _train(sdata: SpatialData) -> bool:
    """Predict every row, with the classes of `cd8` in turn; return whether anything changed."""
    table = sdata[TABLE_NAME]
    column_classes = prediction_classes_from_annotations(table, "cd8")
    classes = column_classes.classes
    predicted_classes = [str(classes[position % len(classes)]) for position in range(table.n_obs)]
    return _write_cd8_predictions(sdata, column_classes, predicted_classes)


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
        self.steps.append(f"create {first_class}")
        create_annotation_column(sdata, TABLE_NAME, "cd8", first_class)
        self._check_colors()

    def step(self) -> None:
        classes = list(_class_colors(self.sdata, "cd8"))
        unused_names = [name for name in CLASS_NAMES if name not in classes]
        choices = ["apply an exported classifier"]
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

    def _train(self, classes: list[str]) -> None:
        predicted_classes = self._random_predictions(classes)
        self.steps.append(f"train, predicting {len(predicted_classes)} rows")
        colors, rows, predictions = self._state()
        column_classes = prediction_classes_from_annotations(self.sdata[TABLE_NAME], "cd8")
        _write_cd8_predictions(self.sdata, column_classes, predicted_classes)
        for position, prediction in enumerate(predictions):
            if prediction not in classes:
                predictions[position] = None
        predictions[: len(predicted_classes)] = predicted_classes
        self._check(self._state() == (colors, rows, predictions), "the wrong rows or annotations changed")
        prediction_colors = _class_colors(self.sdata, "cd8_pred")
        self._check(
            list(prediction_colors.items()) == list(colors.items()),
            "the predictions do not have the classes and colors of the annotations",
        )

    def _apply_exported_classifier(self, classes: list[str]) -> None:
        predicted_classes = self._random_predictions(classes)
        class_colors = dict(zip(classes, self.rng.sample(default_categorical_colors(6), len(classes)), strict=True))
        self.steps.append(f"apply a classifier of {class_colors}, predicting {len(predicted_classes)} rows")
        colors, rows, predictions = self._state()
        prediction_colors = _class_colors(self.sdata, "cd8_pred")
        column_classes = prediction_classes_from_column_and_classifier(
            self.sdata[TABLE_NAME],
            "cd8_pred",
            classifier_class_colors=class_colors,
            annotation_column="cd8",
        )
        _write_cd8_predictions(self.sdata, column_classes, predicted_classes)
        predictions[: len(predicted_classes)] = predicted_classes
        self._check(self._state() == (colors, rows, predictions), "the wrong rows or annotations changed")
        new_prediction_colors = _class_colors(self.sdata, "cd8_pred")
        new_classes = [name for name in classes if name not in prediction_colors]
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

    def _random_predictions(self, classes: list[str]) -> list[str]:
        """Return a class for each row of the scope: every row, or the first half."""
        n_obs = self.sdata[TABLE_NAME].n_obs
        return self.rng.choices(classes, k=self.rng.choice([n_obs, n_obs // 2]))

    def _state(self) -> tuple[dict[str, str], list[str | None], list[str | None]]:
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
    for seed in range(N_SEQUENCES):
        edits = _RandomEdits(sdata_blobs, seed)
        for _ in range(N_STEPS):
            edits.step()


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

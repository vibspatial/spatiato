"""Use the Object Classification widget in any order, and check after each action that it shows the table.

`test_annotation_columns_contract.py` makes random edits with the functions
below the widget, and checks the table. These tests make random actions in the
widget itself, on two tables and two annotation columns, and check what the
widget shows and remembers: a mistake there often depends on the actions before.
"""

from __future__ import annotations

import random
import shutil
from copy import deepcopy
from dataclasses import dataclass, field
from html import unescape
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _choice_input import choose
from harpy.io import read_zarr
from matplotlib.colors import to_rgba
from napari.components import ViewerModel
from napari.layers import Labels
from pytestqt.qtbot import QtBot
from spatialdata import SpatialData
from spatialdata.transformations import Identity, set_transformation

import spatiato.widgets.object_classification.controller as controller_module
import spatiato.widgets.object_classification.widget as widget_module
from spatiato._app_state import SPATIAL_QUERY_ANNOTATION_SOURCE, TableStateChangedEvent, get_or_create_app_state
from spatiato.core.class_palette import DEFAULT_NEUTRAL_COLOR
from spatiato.core.feature_matrix_metadata import register_feature_matrix_metadata
from spatiato.core.object_classification.classifier import validate_classification_columns
from spatiato.core.persistence import TableComponentPath
from spatiato.core.spatial_query import (
    CanonicalCenterQueryResult,
    apply_spatial_annotation,
    compute_canonical_centers,
    prepare_spatial_annotation,
    read_canonical_centers_region,
    summarize_spatial_annotation,
)
from spatiato.datasets import blobs_multi_region
from spatiato.widgets.object_classification.viewer_styling import (
    COLOR_BY_ANNOTATIONS,
    COLOR_BY_CONFIDENCE,
    COLOR_BY_OPTIONS,
    COLOR_BY_PREDICTIONS,
    ViewerStylingController,
)
from spatiato.widgets.object_classification.widget import ObjectClassificationWidget
from spatiato.widgets.persistence.controls import _DirtyReloadDecision

# Few, because each step updates a real widget, and writing the table to disk takes a second.
N_SEQUENCES = 6
N_STEPS = 60

CREATE_COLUMN = "Create column..."
COLUMN_NAMES = ("cd8", "cd14")
CLASS_NAMES = ("positive", "negative", "unsure", "NK", "other", "debris")
FEATURE_KEYS = ("features_1", "features_2")
SCOPES = ("selected_segmentation_only", "all")
# `table` annotates the first labels element, `table_multi` both.
REGIONS_OF_TABLE = {"table": ("blobs_labels",), "table_multi": ("blobs_labels", "blobs_labels_2")}
# An object of both labels elements that no table has.
INSTANCE_WITHOUT_ROW = 5
TRANSPARENT = (0.0, 0.0, 0.0, 0.0)


@dataclass
class _Column:
    """An annotation column and its predictions, as the table has them; a row without a value has `None`."""

    colors: dict[str, str]
    rows: list[str | None]
    prediction_colors: dict[str, str] = field(default_factory=dict)
    predictions: list[str | None] = field(default_factory=list)
    confidences: list[float | None] = field(default_factory=list)


# The annotation columns of each table, by the names of the table and the column.
type _Tables = dict[str, dict[str, _Column]]


def _read_values(obs: pd.DataFrame, column_name: str) -> list:
    if column_name not in obs:
        return [None] * len(obs)
    return [None if pd.isna(value) else value for value in obs[column_name]]


def _read_colors(sdata: SpatialData, table_name: str, column_name: str) -> dict[str, str]:
    """Return the color of each class, in order; there must be one color per class."""
    table = sdata[table_name]
    if column_name not in table.obs:
        return {}
    classes = table.obs[column_name].cat.categories.tolist()
    return dict(zip(classes, [str(color) for color in table.uns[f"{column_name}_colors"]], strict=True))


def _read_tables(sdata: SpatialData) -> _Tables:
    return {
        table_name: {
            column_name: _Column(
                colors=_read_colors(sdata, table_name, column_name),
                rows=_read_values(sdata[table_name].obs, column_name),
                prediction_colors=_read_colors(sdata, table_name, f"{column_name}_pred"),
                predictions=_read_values(sdata[table_name].obs, f"{column_name}_pred"),
                confidences=_read_values(sdata[table_name].obs, f"{column_name}_pred_confidence"),
            )
            for column_name in COLUMN_NAMES
            if column_name in sdata[table_name].obs
        }
        for table_name in REGIONS_OF_TABLE
    }


def _open_widget(qtbot: QtBot, sdata: SpatialData) -> ObjectClassificationWidget:
    viewer = ViewerModel()
    get_or_create_app_state(viewer).set_sdata(sdata)
    widget = ObjectClassificationWidget(viewer)
    qtbot.addWidget(widget)
    return widget


def _labels_layer(widget: ObjectClassificationWidget) -> Labels:
    layer = widget._annotation_controller.labels_layer
    assert isinstance(layer, Labels)
    return layer


class _RandomActions:
    """Use the widget as a user does, in random order, and check everything after each action.

    The test keeps its own idea of what the tables, the choices and the model
    should be. Each action changes that first by what the user expects of it,
    and `_check_everything` compares it with the tables and the widget. So an
    action that changes too much is found too, such as an edit of `cd8` that
    also changes `cd14`.

    What the model should be::

        none         no annotation column is chosen
        new          the column was chosen or made, and not trained since
        up to date   trained, and nothing changed since
        stale        trained or not, and something it depends on changed
        reloaded     the table was read from disk, which says what it was
    """

    def __init__(self, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, sdata: SpatialData, seed: int) -> None:
        self.qtbot = qtbot
        self.monkeypatch = monkeypatch
        self.sdata = sdata
        self.rng = random.Random(seed)
        self.steps = [f"seed {seed}"]
        self.done: set[str] = set()

        self.tables = _read_tables(sdata)
        self.tables_on_disk = deepcopy(self.tables)
        self.unsaved_tables: set[str] = set()
        self.column_name: str | None = None
        self.model = "none"

        self.widget = _open_widget(qtbot, sdata)
        self.labels_name = "blobs_labels"
        self.table_name = "table_multi"
        self.feature_key = "features_1"
        self.training_scope = self.widget.selected_training_scope
        self.prediction_scope = self.widget.selected_prediction_scope
        self.color_by = COLOR_BY_ANNOTATIONS
        choose(self.widget.segmentation_input, self.labels_name)
        choose(self.widget.table_input, self.table_name)
        choose(self.widget.feature_matrix_input, self.feature_key)
        self._check_everything()

    # The actions

    def step(self) -> None:
        columns = self.tables[self.table_name]
        # The actions a user makes most are listed more than once.
        actions = [
            self._choose_labels,
            self._choose_table,
            self._choose_features,
            self._choose_training_scope,
            self._choose_prediction_scope,
            self._choose_color_by,
            self._annotate_in_spatial_query,
            self._annotate_in_spatial_query,
            self._write,
            self._reload,
        ]
        if len(columns) < len(COLUMN_NAMES):
            actions.extend([self._create_column] * 4)
        if any(column_name != self.column_name for column_name in columns):
            actions.extend([self._choose_column] * (3 if self.column_name is not None else 8))
        if self.column_name is not None:
            actions.extend([self._add_class] * 2)
            if columns[self.column_name].colors:
                actions.extend([self._assign, self._rename_class, self._train] * 5)
                actions.extend([self._remove_class, self._clear] * 2)
        if self.model == "up to date":
            # Rare otherwise, and the only moment at which a reload drops a model that can be used.
            actions.extend([self._reload] * 5)
        # Half of the time an action that this sequence did not make yet, so that it reaches all of them.
        new_actions = [action for action in actions if action.__name__ not in self.done]
        action = self.rng.choice(new_actions if new_actions and self.rng.random() < 0.5 else actions)
        n_steps = len(self.steps)
        action()
        if len(self.steps) > n_steps:
            self.done.add(action.__name__)
        self._check_everything()

    def _choose_labels(self) -> None:
        labels_name = self._another(["blobs_labels", "blobs_labels_2"], self.labels_name)
        self.steps.append(f"choose labels {labels_name}")
        self.labels_name = labels_name
        # The widget keeps the table when it can, and else takes the first.
        if labels_name not in REGIONS_OF_TABLE[self.table_name]:
            self.table_name = "table_multi"
        self._expect_changed_selection()
        choose(self.widget.segmentation_input, labels_name)

    def _choose_table(self) -> None:
        if self.labels_name == "blobs_labels_2":
            return
        table_name = self._another(list(REGIONS_OF_TABLE), self.table_name)
        self.steps.append(f"choose table {table_name}")
        self.table_name = table_name
        self._expect_changed_selection()
        choose(self.widget.table_input, table_name)

    def _choose_features(self) -> None:
        self.feature_key = self._another(FEATURE_KEYS, self.feature_key)
        self.steps.append(f"choose feature matrix {self.feature_key}")
        self._expect_changed_selection()
        choose(self.widget.feature_matrix_input, self.feature_key)

    def _choose_training_scope(self) -> None:
        self.training_scope = self._another(SCOPES, self.training_scope)
        self.steps.append(f"choose training scope {self.training_scope}")
        self._expect_changed_selection()
        combo = self.widget.training_scope_combo
        combo.setCurrentIndex(combo.findData(self.training_scope))

    def _choose_prediction_scope(self) -> None:
        self.prediction_scope = self._another(SCOPES, self.prediction_scope)
        self.steps.append(f"choose prediction scope {self.prediction_scope}")
        self._expect_changed_selection()
        combo = self.widget.prediction_scope_combo
        combo.setCurrentIndex(combo.findData(self.prediction_scope))

    def _choose_color_by(self) -> None:
        self.color_by = self._another(COLOR_BY_OPTIONS, self.color_by)
        self.steps.append(f"color by {self.color_by}")
        combo = self.widget.color_by_combo
        combo.setCurrentIndex(combo.findData(self.color_by))

    def _choose_column(self) -> None:
        self.column_name = self._another(list(self.tables[self.table_name]), self.column_name)
        self.steps.append(f"choose column {self.column_name}")
        self.model = "new"
        choose(self.widget.annotation_column_input, self.column_name)

    def _create_column(self) -> None:
        columns = self.tables[self.table_name]
        column_name = self.rng.choice([name for name in COLUMN_NAMES if name not in columns])
        first_class = self.rng.choice(CLASS_NAMES)
        self.steps.append(f"create column {column_name} with class {first_class}")
        choose(self.widget.annotation_column_input, CREATE_COLUMN)
        self.widget.new_column_name_input.setText(column_name)
        self._type_class(first_class)

        n_obs = self.sdata[self.table_name].n_obs
        columns[column_name] = self._new_column(n_obs)
        columns[column_name].colors[first_class] = self._stored_color(self.table_name, column_name, first_class)
        self.unsaved_tables.add(self.table_name)
        self.column_name = column_name
        self.model = "new"

    def _add_class(self) -> None:
        self._add(self.rng.choice(CLASS_NAMES))

    def _add(self, name: str) -> None:
        """Type the name of a class; one that the column has already only becomes active."""
        self.steps.append(f"add class {name}")
        self._type_class(name)
        column = self._chosen_column()
        if name not in column.colors:
            column.colors[name] = self._stored_color(self.table_name, self.column_name, name)
            self.unsaved_tables.add(self.table_name)
        self._check(self.widget.class_list.active_class == name, "the typed class is not active")

    def _rename_class(self) -> None:
        column = self._chosen_column()
        unused_names = [name for name in CLASS_NAMES if name not in column.colors]
        if not unused_names:
            return
        name = self.rng.choice(list(column.colors))
        new_name = self.rng.choice(unused_names)
        self.steps.append(f"rename class {name} to {new_name}")
        column.colors = {new_name if key == name else key: color for key, color in column.colors.items()}
        column.rows = [new_name if row == name else row for row in column.rows]
        # Predictions that had the new name already are of a removed class: they are cleared.
        column.prediction_colors = {
            new_name if key == name else key: color
            for key, color in column.prediction_colors.items()
            if key != new_name
        }
        for position, prediction in enumerate(column.predictions):
            if prediction == new_name:
                column.predictions[position] = None
                column.confidences[position] = None
            elif prediction == name:
                column.predictions[position] = new_name
        self._expect_stale_model()

        row = self.widget.class_list.row_for(name)
        row.double_clicked.emit()
        row.name_editor.setText(new_name)
        row.name_editor.submitted.emit()

    def _remove_class(self) -> None:
        """Click the × of a class; when objects have it, answer the question with Remove or Cancel."""
        column = self._chosen_column()
        name = self.rng.choice(list(column.colors))
        count = column.rows.count(name)
        confirmed = self.rng.random() < 0.7
        self.steps.append(f"remove class {name}, that {count} objects have, and {'confirm' if confirmed else 'cancel'}")
        questions: list[tuple[str, int]] = []

        def confirm(class_name: str, count: int, *args: object, **kwargs: object) -> bool:
            questions.append((class_name, count))
            return confirmed

        self.monkeypatch.setattr(widget_module, "confirm_remove_class", confirm)
        if count == 0 or confirmed:
            del column.colors[name]
            column.rows = [None if row == name else row for row in column.rows]
            self.unsaved_tables.add(self.table_name)
            if count > 0:
                self._expect_stale_model()

        self.widget.class_list.row_for(name).remove_button.click()
        self._check(questions == ([(name, count)] if count > 0 else []), f"the user was asked {questions}")

    def _assign(self) -> None:
        self._annotate(self.rng.choice(list(self._chosen_column().colors)))

    def _annotate(self, name: str) -> None:
        """Give a few objects a class, choosing the class with a click or its number key."""
        column = self._chosen_column()
        instance_ids = self.rng.sample(self._instance_ids_of_layer(), 4)
        self.steps.append(f"assign {name} to {instance_ids}")
        if self.rng.random() < 0.5:
            self.widget.class_list.row_for(name).clicked.emit()
        else:
            self.widget.class_list.activate_number(list(column.colors).index(name) + 1)
        for instance_id in instance_ids:
            self._expect_class_of_object(instance_id, name)
            _labels_layer(self.widget).selected_label = instance_id
            self.widget.apply_class_button.click()
            self._check_drawn_labels()

    def _clear(self) -> None:
        instance_id = self.rng.choice(self._instance_ids_of_layer())
        self.steps.append(f"clear the class of {instance_id}")
        self._expect_class_of_object(instance_id, None)
        _labels_layer(self.widget).selected_label = instance_id
        self.widget.clear_class_button.click()

    def _train(self) -> None:
        """Click "Train classifier" and wait for the predictions."""
        if not self.widget.retrain_button.isEnabled():
            # As a user does: first annotate some objects of two classes.
            for name in self.rng.sample(CLASS_NAMES, 2):
                self._add(name)
                self._annotate(name)
            self._check_everything()
        self.steps.append("train")
        column = self._chosen_column()
        self.widget.retrain_button.click()
        self.qtbot.waitUntil(lambda: not self.widget._classifier_controller.is_training, timeout=20000)

        trained = _read_tables(self.sdata)[self.table_name][self.column_name]
        in_scope = self._rows_in_scope(self.prediction_scope)
        for position, prediction in enumerate(column.predictions):
            if in_scope[position]:
                self._check(trained.predictions[position] in column.colors, f"row {position} was not predicted")
                column.predictions[position] = trained.predictions[position]
                column.confidences[position] = trained.confidences[position]
            elif prediction not in column.colors:
                column.predictions[position] = None
                column.confidences[position] = None
        column.prediction_colors = dict(column.colors)
        self.unsaved_tables.add(self.table_name)
        self.model = "up to date"

    def _annotate_in_spatial_query(self) -> None:
        """Annotate as Spatial Query does, in any table and column, and send the event that it sends."""
        table_name = self.rng.choice(list(REGIONS_OF_TABLE))
        labels_name = self.rng.choice(REGIONS_OF_TABLE[table_name])
        column_name = self.rng.choice(COLUMN_NAMES)
        is_new = column_name not in self.tables[table_name]
        name = self.rng.choice(CLASS_NAMES if is_new else [*CLASS_NAMES, None])
        region = read_canonical_centers_region(self.sdata, table_name=table_name, labels_name=labels_name)
        matched = self.rng.sample(range(len(region.instance_ids)), 6)
        self.steps.append(
            f"in Spatial Query, give 6 objects of {labels_name} in {table_name} class {name} of {column_name}"
        )
        preparation = prepare_spatial_annotation(
            self.sdata,
            query_result=CanonicalCenterQueryResult(
                canonical_centers=region, matched_instance_ids=np.sort(region.instance_ids[matched])
            ),
            column_name=column_name,
            column_mode="new" if is_new else "existing",
        )
        result = apply_spatial_annotation(self.sdata, preparation, summarize_spatial_annotation(preparation, name))
        if not result.annotation_changed:
            return

        columns = self.tables[table_name]
        if is_new:
            columns[column_name] = self._new_column(self.sdata[table_name].n_obs)
        if name is not None and name not in columns[column_name].colors:
            columns[column_name].colors[name] = self._stored_color(table_name, column_name, name)
        for position in region.row_positions[matched]:
            columns[column_name].rows[int(position)] = name
        self.unsaved_tables.add(table_name)
        if (table_name, column_name) == (self.table_name, self.column_name):
            self._expect_stale_model()

        paths = {TableComponentPath("obs", (column_name,))}
        if result.palette_changed:
            paths.add(TableComponentPath("uns", (f"{column_name}_colors",)))
        self.widget.app_state.record_table_mutation(
            TableStateChangedEvent(
                sdata=self.sdata,
                table_name=table_name,
                paths=frozenset(paths),
                regions=(labels_name,),
                change_kind="created" if is_new else "updated",
                source=SPATIAL_QUERY_ANNOTATION_SOURCE,
            )
        )

    def _write(self) -> None:
        if self.table_name not in self.unsaved_tables:
            return
        self.steps.append(f"write {self.table_name}")
        self._expect_written_table()
        self.widget.persistence_controls.write_button.click()

    def _reload(self) -> None:
        """Reload the table; with unsaved changes, answer the question with Write, Discard or Cancel."""
        decision = self.rng.choice(list(_DirtyReloadDecision))
        is_unsaved = self.table_name in self.unsaved_tables
        self.steps.append(f"reload {self.table_name}{f' and {decision.name}' if is_unsaved else ''}")
        questions: list[str] = []

        def ask() -> _DirtyReloadDecision:
            questions.append("asked")
            return decision

        self.monkeypatch.setattr(self.widget.persistence_controls, "_prompt_dirty_reload_decision", ask)
        if is_unsaved and decision is _DirtyReloadDecision.WRITE:
            self._expect_written_table()
        if not is_unsaved or decision is not _DirtyReloadDecision.CANCEL:
            self.tables[self.table_name] = deepcopy(self.tables_on_disk[self.table_name])
            self.unsaved_tables.discard(self.table_name)
            if self.column_name not in self.tables[self.table_name]:
                self.column_name = None
            self.model = "none" if self.column_name is None else "reloaded"

        self.widget.persistence_controls.reload_button.click()
        self._check(bool(questions) == is_unsaved, "the question about unsaved changes is wrong")

    # What an action should change

    def _expect_changed_selection(self) -> None:
        """The model was trained on another selection; a column that the table does not have is dropped."""
        if self.column_name not in self.tables[self.table_name]:
            self.column_name = None
        self.model = "none" if self.column_name is None else "stale"

    def _expect_stale_model(self) -> None:
        self.unsaved_tables.add(self.table_name)
        self.model = "stale"

    def _expect_written_table(self) -> None:
        self.tables_on_disk[self.table_name] = deepcopy(self.tables[self.table_name])
        self.unsaved_tables.discard(self.table_name)

    def _expect_class_of_object(self, instance_id: int, name: str | None) -> None:
        obs = self.sdata[self.table_name].obs
        positions = np.flatnonzero((obs["region"] == self.labels_name) & (obs["instance_id"] == instance_id))
        rows = self._chosen_column().rows
        for position in positions:
            if rows[position] != name:
                rows[position] = name
                self._expect_stale_model()

    # The checks

    def _check_everything(self) -> None:
        self._check_tables()
        self._check_choices()
        self._check_class_list()
        self._check_model()
        self._check_drawn_labels()

    def _check_tables(self) -> None:
        """Check that the action changed what it should, and nothing else in any table."""
        tables = _read_tables(self.sdata)
        for table_name, columns in self.tables.items():
            self._check(tables[table_name].keys() == columns.keys(), f"{table_name} has other columns")
            for column_name, column in columns.items():
                actual = tables[table_name][column_name]
                self._check(
                    list(actual.colors.items()) == list(column.colors.items()),
                    f"{column_name} of {table_name} has classes {actual.colors}, not {column.colors}",
                )
                self._check(actual == column, f"{column_name} of {table_name} is {actual}, not {column}")
                validate_classification_columns(self.sdata, table_name, column_name)

    def _check_choices(self) -> None:
        widget = self.widget
        self._check(widget.selected_segmentation_name == self.labels_name, "another labels element is chosen")
        self._check(widget.table_input.value() == self.table_name, "another table is chosen")
        self._check(widget.feature_matrix_input.value() == self.feature_key, "another feature matrix is chosen")
        self._check(widget.annotation_column_input.value() == self.column_name, "another column is chosen")
        columns = [name for name in self.sdata[self.table_name].obs if name in COLUMN_NAMES]
        self._check(
            widget.annotation_column_input.choices() == (*columns, CREATE_COLUMN), "the columns to choose are wrong"
        )
        # Every part of the widget has to work on the chosen column.
        for controller in (
            widget._annotation_controller,
            widget._classifier_controller,
            widget._viewer_styling_controller,
        ):
            bound = (
                controller._selected_labels_name,
                controller._selected_table_name,
                controller._selected_annotation_column,
            )
            self._check(
                bound == (self.labels_name, self.table_name, self.column_name),
                f"{type(controller).__name__} is bound to {bound}",
            )
        self._check(
            widget.persistence_controls.write_button.isEnabled() == (self.table_name in self.unsaved_tables),
            "the Write button does not follow the unsaved changes",
        )

    def _check_class_list(self) -> None:
        class_list = self.widget.class_list
        if self.column_name is None:
            self._check(class_list.isHidden() and class_list.class_names == (), "classes without a column")
            return
        column = self._chosen_column()
        self._check(not class_list.isHidden(), "the class list is hidden")
        self._check(class_list.class_names == tuple(column.colors), f"the list has {class_list.class_names}")
        self._check((class_list.active_class in column.colors) == bool(column.colors), "no class is active")
        for name, color in column.colors.items():
            row = class_list.row_for(name)
            self._check(to_rgba(row.color) == to_rgba(color), f"{name} has another color in the list")
            self._check(row.count_label.text() == str(column.rows.count(name)), f"the count of {name} is wrong")

        predicted = [name for name in column.predictions if name is not None]
        self._check(
            class_list.predictions_header.isHidden() == (not predicted or not column.colors),
            "the Predictions header does not follow the predictions",
        )
        for name in column.colors:
            label = class_list.row_for(name).predicted_count_label
            self._check(label.isHidden() == (not predicted), f"the predicted count of {name} is there or not")
            if predicted:
                self._check(label.text() == str(predicted.count(name)), f"the predicted count of {name} is wrong")
        n_unlisted = sum(name not in column.colors for name in predicted)
        unlisted_label = class_list.unlisted_predictions_label
        self._check(unlisted_label.isHidden() == (n_unlisted == 0), "the unlisted predictions are named or not")
        if n_unlisted > 0:
            objects = "1 object" if n_unlisted == 1 else f"{n_unlisted} objects"
            text = unlisted_label.full_text()
            self._check(text.startswith(f"{objects} predicted as"), f"{n_unlisted} predictions are not listed: {text}")

    def _check_model(self) -> None:
        """Check the classifier card, and whether the model can be trained and exported."""
        widget = self.widget
        card = unescape(widget.classifier_feedback.text())
        if self.model == "none":
            self._check(widget.classifier_feedback.isHidden(), f"without a column, the card says {card}")
        elif self.model == "new":
            has_predictions = any(prediction is not None for prediction in self._chosen_column().predictions)
            message = "the table has predictions of" if has_predictions else "no trained model for"
            self._check(message in card, f"the card should say {message!r}, not {card}")
        elif self.model in ("up to date", "stale"):
            self._check(f"model is {self.model}" in card, f"the model is {self.model}, but the card says {card}")
        self._check(
            widget.export_classifier_button.isEnabled() == (self.model == "up to date"),
            f"the model is {self.model}, but the Export button is not right",
        )

        annotated: list[str] = []
        if self.column_name is not None:
            in_scope = self._rows_in_scope(self.training_scope)
            annotated = [
                row
                for row, is_in_scope in zip(self._chosen_column().rows, in_scope, strict=True)
                if is_in_scope and row is not None
            ]
        can_train = len(annotated) >= controller_module.MIN_LABELED_SAMPLES and len(set(annotated)) >= 2
        self._check(widget.retrain_button.isEnabled() == can_train, f"{annotated}, but the Train button is not right")

    def _check_drawn_labels(self) -> None:
        """Check the color of every label, and that drawing it again from scratch changes nothing.

        One click recolors one object, and most other actions recolor them all.
        """
        layer = _labels_layer(self.widget)
        label_ids = np.asarray([0, INSTANCE_WITHOUT_ROW, *self._instance_ids_with_row()], dtype=layer.data.dtype)
        drawn = layer.colormap.map(label_ids)

        redrawn_layer = Labels(np.asarray(layer.data))
        controller = ViewerStylingController(
            SimpleNamespace(get_loaded_primary_labels_layer=lambda *args, **kwargs: redrawn_layer)
        )
        controller.bind(self.sdata, self.labels_name, self.table_name, "global", annotation_column=self.column_name)
        controller.set_color_by(self.color_by)
        controller.refresh()
        self._check(
            np.allclose(drawn, redrawn_layer.colormap.map(label_ids), atol=1e-6),
            "drawing the labels again changes their colors",
        )
        features, redrawn_features = layer.features, redrawn_layer.features
        self._check(list(features.columns) == list(redrawn_features.columns), "the layer has other features")
        for column_name in features:
            values = _read_values(features, column_name)
            self._check(
                values == _read_values(redrawn_features, column_name),
                f"drawing the labels again changes the feature {column_name}",
            )

        if self.column_name is not None and self.color_by == COLOR_BY_CONFIDENCE:
            return
        for label_id, color in zip(label_ids.tolist(), drawn, strict=True):
            expected = self._expected_color(label_id)
            self._check(np.allclose(color, to_rgba(expected), atol=1e-6), f"label {label_id} is not drawn {expected}")

    def _expected_color(self, label_id: int) -> object:
        """Return the color of a label by annotations or predictions, from the table."""
        if label_id not in self._instance_ids_with_row():
            return TRANSPARENT
        if self.column_name is None:
            return DEFAULT_NEUTRAL_COLOR
        obs = self.sdata[self.table_name].obs
        (position,) = np.flatnonzero((obs["region"] == self.labels_name) & (obs["instance_id"] == label_id))
        column = self._chosen_column()
        if self.color_by == COLOR_BY_PREDICTIONS:
            name, colors = column.predictions[position], column.prediction_colors
        else:
            name, colors = column.rows[position], column.colors
        return DEFAULT_NEUTRAL_COLOR if name is None else colors[name]

    def check_a_new_widget_shows_the_same(self) -> None:
        """Open a second widget with the same choices: nothing may depend on how the first one got there."""
        self.steps.append("open a new widget")
        new_widget = _open_widget(self.qtbot, self.sdata)
        choose(new_widget.segmentation_input, self.labels_name)
        choose(new_widget.table_input, self.table_name)
        choose(new_widget.feature_matrix_input, self.feature_key)
        if self.column_name is not None:
            choose(new_widget.annotation_column_input, self.column_name)
        for combo_name, value in (
            ("training_scope_combo", self.training_scope),
            ("prediction_scope_combo", self.prediction_scope),
            ("color_by_combo", self.color_by),
        ):
            combo = getattr(new_widget, combo_name)
            combo.setCurrentIndex(combo.findData(value))

        shown, newly_shown = self._shown(self.widget), self._shown(new_widget)
        for part, value in shown.items():
            self._check(value == newly_shown[part], f"a new widget shows {part} {newly_shown[part]}, not {value}")

    def _shown(self, widget: ObjectClassificationWidget) -> dict[str, object]:
        """Return what the user sees that does not depend on the picked object or the model."""
        layer = _labels_layer(widget)
        label_ids = np.asarray([INSTANCE_WITHOUT_ROW, *self._instance_ids_with_row()], dtype=layer.data.dtype)
        return {
            "columns": widget.annotation_column_input.choices(),
            "column": widget.annotation_column_input.value(),
            "classes": [
                (row.class_name, row.color, row.count_label.text(), row.count_label.toolTip())
                for row in widget.class_list.rows
            ],
            "predictions": [
                (row.predicted_count_label.text(), row.predicted_count_label.toolTip())
                for row in widget.class_list.rows
                if not row.predicted_count_label.isHidden()
            ],
            "unlisted predictions": widget.class_list.unlisted_predictions_label.isHidden()
            or widget.class_list.unlisted_predictions_label.full_text(),
            "colors": layer.colormap.map(label_ids).round(5).tolist(),
            "enabled": [
                control.isEnabled()
                for control in (widget.color_by_combo, widget.retrain_button, widget.annotation_column_input)
            ],
            "hidden": [
                part.isHidden()
                for part in (
                    widget.class_list,
                    widget.new_column_name_input,
                    widget.picked_object_value,
                    widget.class_action_row,
                    widget.selection_status,
                )
            ],
            "preparation": widget.classifier_preparation_status.text(),
        }

    # Helpers

    def _type_class(self, name: str) -> None:
        self.widget.class_list.add_field.setText(name)
        self.widget.class_list.add_field.returnPressed.emit()

    def _chosen_column(self) -> _Column:
        return self.tables[self.table_name][self.column_name]

    def _new_column(self, n_obs: int) -> _Column:
        return _Column(colors={}, rows=[None] * n_obs, predictions=[None] * n_obs, confidences=[None] * n_obs)

    def _stored_color(self, table_name: str, column_name: str, class_name: str) -> str:
        """Return the color that a new class got; which one is for the tests of the functions below the widget."""
        colors = _read_colors(self.sdata, table_name, column_name)
        self._check(class_name in colors, f"{table_name} has no class {class_name} in {column_name}")
        return colors[class_name]

    def _rows_in_scope(self, scope: str) -> list[bool]:
        regions = self.sdata[self.table_name].obs["region"]
        return [scope == "all" or region == self.labels_name for region in regions]

    def _instance_ids_with_row(self) -> list[int]:
        obs = self.sdata[self.table_name].obs
        return obs.loc[obs["region"] == self.labels_name, "instance_id"].tolist()

    def _instance_ids_of_layer(self) -> list[int]:
        return [INSTANCE_WITHOUT_ROW, *self._instance_ids_with_row()]

    def _another(self, choices: list[str] | tuple[str, ...], current: str | None) -> str:
        return self.rng.choice([choice for choice in choices if choice != current])

    def _check(self, holds: bool, problem: str) -> None:
        assert holds, f"{problem}, after: {' -> '.join(self.steps)}"


@pytest.fixture(scope="module")
def store_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a small store with two labels elements in one coordinate system, and the two tables."""
    blobs = blobs_multi_region()
    set_transformation(blobs["blobs_labels_2"], Identity(), "global")
    tables = {}
    for table_name in REGIONS_OF_TABLE:
        table = blobs[table_name]
        tables[table_name] = table[table.obs["instance_id"] != INSTANCE_WITHOUT_ROW].copy()
        for feature_key in FEATURE_KEYS:
            n_features = tables[table_name].obsm[feature_key].shape[1]
            register_feature_matrix_metadata(
                tables[table_name], feature_key, feature_columns=[f"feature_{index}" for index in range(n_features)]
            )
    sdata = SpatialData(
        labels={"blobs_labels": blobs["blobs_labels"], "blobs_labels_2": blobs["blobs_labels_2"]}, tables=tables
    )
    for table_name in REGIONS_OF_TABLE:
        compute_canonical_centers(sdata, table_name=table_name)
    path = tmp_path_factory.mktemp("random_actions") / "blobs.zarr"
    sdata.write(path)
    return path


@pytest.mark.parametrize("seed", range(N_SEQUENCES))
def test_random_actions_leave_the_widget_showing_the_table(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, store_path: Path, tmp_path: Path, seed: int
) -> None:
    """Use the widget in any order; the seeds are fixed, so every run is the same."""
    monkeypatch.setattr(controller_module, "RANDOM_FOREST_PARAMS", {"n_estimators": 3, "random_state": 0, "n_jobs": 1})
    shutil.copytree(store_path, tmp_path / "blobs.zarr")
    actions = _RandomActions(qtbot, monkeypatch, read_zarr(tmp_path / "blobs.zarr"), seed)

    for _ in range(N_STEPS):
        actions.step()
    actions.check_a_new_widget_shows_the_same()

    # The sequence does reach the actions that this test is for.
    missed = {
        "_choose_column",
        "_assign",
        "_rename_class",
        "_remove_class",
        "_train",
        "_annotate_in_spatial_query",
        "_write",
        "_reload",
    } - actions.done
    assert not missed, f"seed {seed} never reached {sorted(missed)}"

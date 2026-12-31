"""Choosing, creating and editing annotation columns in the Object Classification widget.

`test_annotation_columns_contract.py` tests the contract of
docs/development/annotation_columns.md on the functions below the widget.
`test_train_remove_and_rename_a_class_and_train_again` follows the same rules
through the widget, with a real model. The tests after it act while a training
still runs.
"""

from __future__ import annotations

from collections.abc import Callable
from html import unescape

import numpy as np
import pandas as pd
import pytest
from _choice_input import choose
from matplotlib.colors import to_rgba
from napari.components import ViewerModel
from napari.layers import Labels
from pytestqt.qtbot import QtBot
from qtpy.QtCore import QObject, Signal
from spatialdata import SpatialData

import spatiato.widgets.object_classification.controller as controller_module
import spatiato.widgets.object_classification.widget as widget_module
from spatiato._app_state import SPATIAL_QUERY_ANNOTATION_SOURCE, TableStateChangedEvent, get_or_create_app_state
from spatiato.core.class_palette import DEFAULT_NEUTRAL_COLOR, default_categorical_colors
from spatiato.core.feature_matrix_metadata import register_feature_matrix_metadata
from spatiato.core.object_classification.annotation import (
    add_annotation_class,
    create_annotation_column,
    set_annotation_class_for_rows,
)
from spatiato.core.object_classification.classifier import validate_classification_columns
from spatiato.core.persistence import TableComponentPath
from spatiato.widgets.object_classification.viewer_styling import COLOR_BY_PREDICTIONS
from spatiato.widgets.object_classification.widget import ObjectClassificationWidget

LABELS_NAME = "blobs_labels"
CREATE_COLUMN = "Create column..."


def _annotate(
    sdata: SpatialData, column_name: str, class_of_instance: dict[int, str], *, table_name: str = "table"
) -> None:
    """Add an annotation column with the classes "CD8+" and "other", and give these objects a class."""
    create_annotation_column(sdata, table_name, column_name, "CD8+")
    add_annotation_class(sdata, table_name, column_name, "other")
    obs = sdata[table_name].obs
    for instance_id, class_name in class_of_instance.items():
        rows = (obs["region"] == LABELS_NAME) & (obs["instance_id"] == instance_id)
        set_annotation_class_for_rows(sdata, table_name, column_name, rows, class_name)


def _open_widget(qtbot: QtBot, sdata: SpatialData) -> ObjectClassificationWidget:
    """Open the widget and choose the labels element, which also chooses its first table."""
    viewer = ViewerModel()
    get_or_create_app_state(viewer).set_sdata(sdata)
    widget = ObjectClassificationWidget(viewer)
    qtbot.addWidget(widget)
    choose(widget.segmentation_input, LABELS_NAME)
    return widget


def _labels_layer(widget: ObjectClassificationWidget) -> Labels:
    layer = widget._annotation_controller.labels_layer
    assert isinstance(layer, Labels)
    return layer


def _add_class(widget: ObjectClassificationWidget, name: str) -> None:
    widget.class_list.add_field.setText(name)
    widget.class_list.add_field.returnPressed.emit()


def _assign(widget: ObjectClassificationWidget, instance_id: int, class_name: str) -> None:
    _labels_layer(widget).selected_label = instance_id
    widget.class_list.row_for(class_name).clicked.emit()
    widget.apply_class_button.click()


def _counts(widget: ObjectClassificationWidget) -> dict[str, str]:
    """Return the count shown for each class in the list."""
    return {name: widget.class_list.row_for(name).count_label.text() for name in widget.class_list.class_names}


def _predicted_counts(widget: ObjectClassificationWidget) -> dict[str, str]:
    """Return the predicted count shown for each class in the list; empty when the list shows none."""
    counts: dict[str, str] = {}
    for name in widget.class_list.class_names:
        label = widget.class_list.row_for(name).predicted_count_label
        if not label.isHidden():
            counts[name] = label.text()
    return counts


def _record_events(widget: ObjectClassificationWidget) -> list[TableStateChangedEvent]:
    events: list[TableStateChangedEvent] = []
    widget.app_state.table_state_changed.connect(events.append)
    return events


def _pretend_trained(widget: ObjectClassificationWidget) -> None:
    """Have a model that is up to date, so that only an edit can make it stale."""
    widget._classifier_controller._is_dirty = False


def _spatial_query_event(sdata: SpatialData, column_name: str) -> TableStateChangedEvent:
    return TableStateChangedEvent(
        sdata=sdata,
        table_name="table",
        paths=frozenset({TableComponentPath("obs", (column_name,))}),
        regions=(LABELS_NAME,),
        change_kind="updated",
        source=SPATIAL_QUERY_ANNOTATION_SOURCE,
    )


def _status(widget: ObjectClassificationWidget) -> str:
    return unescape(widget.selection_status.text())


def _feedback(widget: ObjectClassificationWidget) -> str:
    return unescape(widget.annotation_feedback.text())


# Choosing a column


def test_the_widget_never_chooses_a_column_itself(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})

    widget = _open_widget(qtbot, sdata_blobs)

    assert widget.annotation_column_input.choices() == ("cd8", CREATE_COLUMN)
    assert widget.annotation_column_input.value() is None
    assert widget.selected_annotation_column is None
    assert "Choose the column to annotate, or create one." in _status(widget)
    # Nothing to annotate with yet, and the objects of the table are neutral.
    assert widget.class_list.isHidden()
    assert widget.class_action_row.isHidden()
    assert not widget.apply_class_button.isEnabled()
    assert not widget.retrain_button.isEnabled()
    np.testing.assert_allclose(_labels_layer(widget).colormap.map(5), to_rgba(DEFAULT_NEUTRAL_COLOR), atol=1e-6)


def test_a_column_with_number_classes_is_left_out_and_named(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    table = sdata_blobs["table"]
    table.obs["user_class"] = pd.Categorical([1] * table.n_obs, categories=[1, 2])

    widget = _open_widget(qtbot, sdata_blobs)

    assert widget.annotation_column_input.choices() == (CREATE_COLUMN,)
    assert 'Left out: "user_class", whose classes are numbers.' in _status(widget)


def test_choosing_a_column_lists_its_classes_and_colors_its_objects(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+", 6: "CD8+", 8: "other"})
    widget = _open_widget(qtbot, sdata_blobs)

    choose(widget.annotation_column_input, "cd8")

    assert _counts(widget) == {"CD8+": "2", "other": "1"}
    assert widget.class_list.active_class == "CD8+"
    yellow, cyan = default_categorical_colors(2)
    np.testing.assert_allclose(_labels_layer(widget).colormap.map(5), to_rgba(yellow), atol=1e-6)
    np.testing.assert_allclose(_labels_layer(widget).colormap.map(8), to_rgba(cyan), atol=1e-6)


def test_the_chosen_column_stays_with_another_table_that_has_it(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    sdata_blobs.tables["table_b"] = sdata_blobs["table"].copy()
    sdata_blobs.tables["table_c"] = sdata_blobs["table"].copy()
    del sdata_blobs["table_c"].obs["cd8"]
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.table_input, "table")
    choose(widget.annotation_column_input, "cd8")

    choose(widget.table_input, "table_b")
    assert widget.selected_annotation_column == "cd8"

    choose(widget.table_input, "table_c")
    assert widget.selected_annotation_column is None

    # The choice was dropped, so the widget does not choose it again itself.
    choose(widget.table_input, "table")
    assert widget.selected_annotation_column is None


def test_new_spatialdata_drops_the_chosen_column(
    qtbot: QtBot, sdata_blobs: SpatialData, sdata_blobs_multi_region: SpatialData
) -> None:
    _annotate(sdata_blobs, "cd8", {})
    _annotate(sdata_blobs_multi_region, "cd8", {}, table_name="table_multi")
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")

    widget.app_state.set_sdata(sdata_blobs_multi_region, discard_current=True)
    choose(widget.segmentation_input, LABELS_NAME)
    choose(widget.table_input, "table_multi")

    assert "cd8" in widget.annotation_column_input.choices()
    assert widget.selected_annotation_column is None


def test_a_column_with_invalid_predictions_cannot_be_used(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    """`cd8_pred` is a column of the user's own, which a classifier must not write over."""
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    table = sdata_blobs["table"]
    table.obs["cd8_pred"] = pd.Categorical(["mine"] * table.n_obs)
    widget = _open_widget(qtbot, sdata_blobs)

    choose(widget.annotation_column_input, "cd8")

    assert "Annotations Invalid" in _status(widget)
    assert "cd8_pred" in _status(widget)
    assert widget.class_list.isHidden()
    assert not widget.retrain_button.isEnabled()
    # The user can still choose another column.
    assert widget.annotation_column_input.isEnabled()


def test_switching_columns_drops_the_model_and_calls_nothing_stale(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    _annotate(sdata_blobs, "cd14", {})
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")
    widget._classifier_controller.mark_dirty(reason="the annotations changed")

    choose(widget.annotation_column_input, "cd14")

    assert widget._classifier_controller.is_dirty is False
    assert "stale" not in widget.classifier_feedback.text()
    assert 'no trained model for "cd14"' in unescape(widget.classifier_feedback.text())
    assert _counts(widget) == {"CD8+": "0", "other": "0"}


# Creating a column


def test_a_new_column_is_written_with_its_first_class(qtbot: QtBot, sdata_blobs_multi_region: SpatialData) -> None:
    table = sdata_blobs_multi_region["table_multi"]
    widget = _open_widget(qtbot, sdata_blobs_multi_region)
    choose(widget.table_input, "table_multi")
    events = _record_events(widget)

    choose(widget.annotation_column_input, CREATE_COLUMN)

    assert not widget.new_column_name_input.isHidden()
    assert "Name the new column" in _status(widget)
    widget.new_column_name_input.setText("cd8")
    # Nothing is written before the column has a class.
    assert "cd8" not in table.obs
    assert events == []

    _add_class(widget, "CD8+")

    assert table.obs["cd8"].cat.categories.tolist() == ["CD8+"]
    assert widget.new_column_name_input.isHidden()
    assert widget.annotation_column_input.value() == "cd8"
    assert widget.annotation_column_input.choices() == ("cd8", CREATE_COLUMN)
    assert widget.class_list.active_class == "CD8+"
    assert len(events) == 1
    assert events[0].change_kind == "created"
    assert events[0].paths == {TableComponentPath("obs", ("cd8",)), TableComponentPath("uns", ("cd8_colors",))}
    assert set(events[0].regions) == set(table.obs["region"].unique())


@pytest.mark.parametrize(
    ("column_name", "message"),
    [
        ("", "New column name"),
        ("T cells", "must contain only alphanumeric characters, underscores, dots and hyphens"),
        ("region", 'already has a column "region"'),
        ("CD8", "differ only in upper and lower case"),
    ],
)
def test_a_refused_new_column_changes_nothing_and_keeps_what_was_typed(
    qtbot: QtBot, sdata_blobs: SpatialData, column_name: str, message: str
) -> None:
    _annotate(sdata_blobs, "cd8", {})
    columns = list(sdata_blobs["table"].obs.columns)
    widget = _open_widget(qtbot, sdata_blobs)
    events = _record_events(widget)
    choose(widget.annotation_column_input, CREATE_COLUMN)
    widget.new_column_name_input.setText(column_name)

    _add_class(widget, "CD8+")

    assert message in _feedback(widget)
    assert list(sdata_blobs["table"].obs.columns) == columns
    assert events == []
    assert widget.new_column_name_input.text() == column_name
    assert not widget.new_column_name_input.isHidden()


def test_a_new_column_does_not_take_a_prediction_column_of_the_user(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    table = sdata_blobs["table"]
    table.obs["cd8_pred"] = pd.Categorical(["mine"] * table.n_obs)
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, CREATE_COLUMN)
    widget.new_column_name_input.setText("cd8")

    _add_class(widget, "CD8+")

    assert "cd8_pred" in _feedback(widget)
    assert "cd8" not in table.obs


# Editing the classes


def test_adding_a_class_makes_it_active_and_keeps_the_model(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")
    _pretend_trained(widget)
    events = _record_events(widget)

    _add_class(widget, "unsure")

    assert _counts(widget) == {"CD8+": "1", "other": "0", "unsure": "0"}
    assert widget.class_list.active_class == "unsure"
    assert widget._classifier_controller.is_dirty is False
    assert [event.change_kind for event in events] == ["updated"]


def test_renaming_a_class_makes_the_model_stale(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")
    _labels_layer(widget).selected_label = 5
    _pretend_trained(widget)

    widget.class_list.rename_requested.emit("CD8+", "CD8 T cell")

    assert _counts(widget) == {"CD8 T cell": "1", "other": "0"}
    assert widget.picked_object_value.full_text() == "5 · CD8 T cell"
    assert "stale because a class was renamed" in widget.classifier_feedback.text()


def test_removing_a_class_no_object_has_does_not_ask(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, sdata_blobs: SpatialData
) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")
    _pretend_trained(widget)

    def fail_asking(*args: object, **kwargs: object) -> bool:
        raise AssertionError("no object loses its class, so there is nothing to ask")

    monkeypatch.setattr(widget_module, "confirm_remove_class", fail_asking)

    widget.class_list.row_for("other").remove_button.click()

    assert _counts(widget) == {"CD8+": "1"}
    assert widget._classifier_controller.is_dirty is False


@pytest.mark.parametrize("confirmed", [True, False])
def test_removing_a_class_that_objects_have_asks_first(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, sdata_blobs: SpatialData, confirmed: bool
) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+", 6: "CD8+", 8: "other"})
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")
    _labels_layer(widget).selected_label = 5
    _pretend_trained(widget)
    events = _record_events(widget)
    asked: list[tuple[str, int]] = []

    def answer(class_name: str, count: int, parent: object, *, has_more_regions: bool) -> bool:
        del parent
        assert has_more_regions is False
        asked.append((class_name, count))
        return confirmed

    monkeypatch.setattr(widget_module, "confirm_remove_class", answer)

    widget.class_list.row_for("CD8+").remove_button.click()

    assert asked == [("CD8+", 2)]
    if confirmed:
        assert _counts(widget) == {"other": "1"}
        assert widget.picked_object_value.full_text() == "5 · no class"
        assert "stale because a class was removed" in widget.classifier_feedback.text()
        assert len(events) == 1
        for instance_id in (5, 6):
            color = _labels_layer(widget).colormap.map(instance_id)
            np.testing.assert_allclose(color, to_rgba(DEFAULT_NEUTRAL_COLOR), atol=1e-6)
    else:
        assert _counts(widget) == {"CD8+": "2", "other": "1"}
        assert widget.picked_object_value.full_text() == "5 · CD8+"
        assert widget._classifier_controller.is_dirty is False
        assert events == []


def test_counts_are_those_of_the_whole_table_and_say_so(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, sdata_blobs_multi_region: SpatialData
) -> None:
    """With several regions, the count tooltip and the remove question say that the count is of all of them."""
    sdata = sdata_blobs_multi_region
    _annotate(sdata, "cd8", {5: "CD8+", 6: "CD8+"}, table_name="table_multi")
    in_other_region = sdata["table_multi"].obs["region"] != LABELS_NAME
    set_annotation_class_for_rows(
        sdata, "table_multi", "cd8", in_other_region & (in_other_region.cumsum() <= 3), "CD8+"
    )
    widget = _open_widget(qtbot, sdata)
    choose(widget.table_input, "table_multi")
    choose(widget.annotation_column_input, "cd8")

    def tooltip(class_name: str) -> str:
        return widget.class_list.row_for(class_name).count_label.toolTip().replace("&#8203;", "")

    assert _counts(widget) == {"CD8+": "5", "other": "0"}
    assert "5 objects in the whole table, 2 in blobs_labels" in tooltip("CD8+")
    assert "0 objects in the whole table, 0 in blobs_labels" in tooltip("other")

    _assign(widget, 8, "other")
    assert "1 object in the whole table, 1 in blobs_labels" in tooltip("other")

    asked: list[tuple[str, int, bool]] = []

    def cancel(class_name: str, count: int, parent: object, *, has_more_regions: bool) -> bool:
        del parent
        asked.append((class_name, count, has_more_regions))
        return False

    monkeypatch.setattr(widget_module, "confirm_remove_class", cancel)
    widget.class_list.row_for("CD8+").remove_button.click()
    assert asked == [("CD8+", 5, True)]


def test_the_count_tooltip_names_no_region_when_the_table_has_one(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+", 6: "CD8+"})
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")

    tooltip = widget.class_list.row_for("CD8+").count_label.toolTip()
    assert "2 objects" in tooltip
    assert "whole table" not in tooltip


def test_predicted_counts_are_those_of_the_whole_table_and_say_so(
    qtbot: QtBot, sdata_blobs_multi_region: SpatialData
) -> None:
    """The other region still has "debris", a class that the annotations do not have."""
    sdata = sdata_blobs_multi_region
    _annotate(sdata, "cd8", {5: "CD8+"}, table_name="table_multi")
    table = sdata["table_multi"]
    in_region = (table.obs["region"] == LABELS_NAME).to_numpy()
    n_here, n_elsewhere = int(in_region.sum()), int((~in_region).sum())
    predictions = np.where(in_region, "CD8+", "debris").astype(object)
    predictions[np.flatnonzero(~in_region)[0]] = "CD8+"
    table.obs["cd8_pred"] = pd.Categorical(predictions, categories=["CD8+", "debris"])
    table.obs["cd8_pred_confidence"] = 0.5
    table.uns["cd8_pred_colors"] = list(default_categorical_colors(2))
    table.uns["classifier_config"] = {"cd8_pred": {"annotation_column": "cd8"}}
    widget = _open_widget(qtbot, sdata)
    choose(widget.table_input, "table_multi")

    choose(widget.annotation_column_input, "cd8")

    assert _counts(widget) == {"CD8+": "1", "other": "0"}
    assert _predicted_counts(widget) == {"CD8+": str(n_here + 1), "other": "0"}
    tooltip = widget.class_list.row_for("CD8+").predicted_count_label.toolTip().replace("&#8203;", "")
    assert f"{n_here + 1} objects in the whole table, {n_here} in blobs_labels, annotated objects included" in tooltip
    unlisted_label = widget.class_list.unlisted_predictions_label
    assert unlisted_label.full_text() == f'{n_elsewhere - 1} objects predicted as "debris", not in the list'


def test_cleared_predictions_show_no_counts(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    """The prediction column is there, but no object has a prediction: zeros would look like a result."""
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    table = sdata_blobs["table"]
    table.obs["cd8_pred"] = pd.Categorical([None] * table.n_obs, categories=["CD8+", "other"])
    table.obs["cd8_pred_confidence"] = np.nan
    table.uns["cd8_pred_colors"] = list(default_categorical_colors(2))
    table.uns["classifier_config"] = {"cd8_pred": {"annotation_column": "cd8"}}
    widget = _open_widget(qtbot, sdata_blobs)

    choose(widget.annotation_column_input, "cd8")

    assert _counts(widget) == {"CD8+": "1", "other": "0"}
    assert _predicted_counts(widget) == {}


def test_removing_the_last_class_asks_for_classes_again(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    create_annotation_column(sdata_blobs, "table", "cd8", "CD8+")
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")

    widget.class_list.row_for("CD8+").remove_button.click()

    assert widget.selected_annotation_column == "cd8"
    assert "Add the classes to annotate, at least two." in _status(widget)
    assert widget.class_action_row.isHidden()
    assert not widget.number_keys.shortcuts[0].isEnabled()


def test_edits_check_a_column_that_was_changed_outside_the_widget(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    table = sdata_blobs["table"]
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")
    events = _record_events(widget)
    table.obs["cd8"] = table.obs["cd8"].astype(object)

    _add_class(widget, "unsure")
    assert "cd8" in _feedback(widget)
    widget.class_list.row_for("CD8+").remove_button.click()
    assert "cd8" in _feedback(widget)
    _assign(widget, 6, "other")
    assert "cd8" in _feedback(widget)

    assert table.obs["cd8"].dropna().tolist() == ["CD8+"]
    assert events == []


def test_edits_check_predictions_that_were_changed_outside_the_widget(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    """The annotation column is still valid, but `cd8_pred` is now a column of the user's own."""
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    table = sdata_blobs["table"]
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")
    events = _record_events(widget)
    table.obs["cd8_pred"] = pd.Categorical(["mine"] * table.n_obs)

    _add_class(widget, "unsure")
    assert "cd8_pred" in _feedback(widget)
    widget._set_annotation_feedback("")
    _assign(widget, 6, "other")
    assert "cd8_pred" in _feedback(widget)
    widget._set_annotation_feedback("")
    _labels_layer(widget).selected_label = 5
    widget.clear_class_button.click()
    assert "cd8_pred" in _feedback(widget)

    assert table.obs["cd8"].cat.categories.tolist() == ["CD8+", "other"]
    assert table.obs["cd8"].dropna().tolist() == ["CD8+"]
    assert events == []


def test_number_keys_choose_a_class_only_with_a_column_that_has_classes(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {})
    widget = _open_widget(qtbot, sdata_blobs)
    second_key = widget.number_keys.shortcuts[1]
    assert not second_key.isEnabled()

    choose(widget.annotation_column_input, "cd8")
    assert second_key.isEnabled()
    second_key.activated.emit()
    assert widget.class_list.active_class == "other"
    assert _labels_layer(widget).keymap

    choose(widget.annotation_column_input, CREATE_COLUMN)
    assert not second_key.isEnabled()
    assert not _labels_layer(widget).keymap


# Following Spatial Query


def test_a_column_created_in_spatial_query_can_be_chosen(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    widget = _open_widget(qtbot, sdata_blobs)
    _annotate(sdata_blobs, "niche", {5: "CD8+"})

    widget.app_state.record_table_mutation(_spatial_query_event(sdata_blobs, "niche"))

    assert widget.annotation_column_input.choices() == ("niche", CREATE_COLUMN)
    assert widget.selected_annotation_column is None


def test_a_spatial_query_edit_of_the_chosen_column_is_followed(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    _annotate(sdata_blobs, "cd14", {})
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")
    _labels_layer(widget).selected_label = 6
    _pretend_trained(widget)

    # An edit of another column changes nothing here.
    widget.app_state.record_table_mutation(_spatial_query_event(sdata_blobs, "cd14"))
    assert widget._classifier_controller.is_dirty is False

    obs = sdata_blobs["table"].obs
    add_annotation_class(sdata_blobs, "table", "cd8", "NK")
    set_annotation_class_for_rows(sdata_blobs, "table", "cd8", obs["instance_id"] == 6, "NK")
    widget.app_state.record_table_mutation(_spatial_query_event(sdata_blobs, "cd8"))

    assert _counts(widget) == {"CD8+": "1", "other": "0", "NK": "1"}
    assert widget.picked_object_value.full_text() == "6 · NK"
    assert "stale because the annotations changed" in widget.classifier_feedback.text()


def test_the_chosen_column_is_dropped_when_it_can_no_longer_be_one(qtbot: QtBot, sdata_blobs: SpatialData) -> None:
    _annotate(sdata_blobs, "cd8", {5: "CD8+"})
    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.annotation_column_input, "cd8")

    del sdata_blobs["table"].obs["cd8"]
    widget.app_state.record_table_mutation(_spatial_query_event(sdata_blobs, "cd8"))

    assert widget.selected_annotation_column is None
    assert widget._classifier_controller.annotation_column is None
    assert widget.class_list.isHidden()
    np.testing.assert_allclose(_labels_layer(widget).colormap.map(5), to_rgba(DEFAULT_NEUTRAL_COLOR), atol=1e-6)


# The whole route


def _class_colors(sdata: SpatialData, column_name: str) -> dict[str, str]:
    """Return the color of each class of a column, in order; there must be one color per class."""
    table = sdata["table"]
    classes = table.obs[column_name].cat.categories.tolist()
    return dict(zip(classes, table.uns[f"{column_name}_colors"], strict=True))


def _object_classes(sdata: SpatialData, column_name: str) -> dict[int, str]:
    """Return the class of each object that has one."""
    obs = sdata["table"].obs
    values = obs.set_index("instance_id")[column_name].dropna()
    return {int(instance_id): str(class_name) for instance_id, class_name in values.items()}


def _check_widget_shows_the_table(widget: ObjectClassificationWidget, sdata: SpatialData) -> None:
    """Check the class list, and the colors of the objects by annotations and by predictions."""
    validate_classification_columns(sdata, "table", "cd8")
    colors = _class_colors(sdata, "cd8")
    annotated = list(_object_classes(sdata, "cd8").values())
    assert widget.class_list.class_names == tuple(colors)
    assert _counts(widget) == {name: str(annotated.count(name)) for name in colors}
    predicted = list(_object_classes(sdata, "cd8_pred").values()) if "cd8_pred" in sdata["table"].obs else []
    assert _predicted_counts(widget) == ({name: str(predicted.count(name)) for name in colors} if predicted else {})
    unlisted = [name for name in predicted if name not in colors]
    unlisted_label = widget.class_list.unlisted_predictions_label
    assert unlisted_label.isHidden() == (not unlisted)
    if unlisted:
        assert unlisted_label.full_text().startswith(f"{len(unlisted)} objects predicted as")
    for name, color in colors.items():
        assert to_rgba(widget.class_list.row_for(name).color) == to_rgba(color)

    shown_column = "cd8_pred" if widget.selected_color_by == COLOR_BY_PREDICTIONS else "cd8"
    shown_colors = _class_colors(sdata, shown_column)
    shown_classes = _object_classes(sdata, shown_column)
    colormap = _labels_layer(widget).colormap
    for instance_id in sdata["table"].obs["instance_id"]:
        class_name = shown_classes.get(int(instance_id))
        color = DEFAULT_NEUTRAL_COLOR if class_name is None else shown_colors[class_name]
        np.testing.assert_allclose(colormap.map(int(instance_id)), to_rgba(color), atol=1e-6)


def _train(qtbot: QtBot, widget: ObjectClassificationWidget) -> None:
    widget.retrain_button.click()
    qtbot.waitUntil(lambda: "model is up to date" in widget.classifier_feedback.text(), timeout=20000)


def test_train_remove_and_rename_a_class_and_train_again(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, sdata_blobs: SpatialData
) -> None:
    """Follow docs/development/annotation_columns.md through the widget, with a real model.

    The features tell three groups of objects apart, so the model predicts
    each object as its group is annotated::

        step                       annotation classes          prediction classes
        train                      CD8+, other, unsure         CD8+, other, unsure
        remove unsure              CD8+, other                 CD8+, other, unsure
        rename CD8+ to CD8 T cell  CD8 T cell, other           CD8 T cell, other, unsure
        add NK                     CD8 T cell, other, NK       CD8 T cell, other, unsure
        annotate NK and train      CD8 T cell, other, NK       CD8 T cell, other, NK
    """
    monkeypatch.setattr(controller_module, "RANDOM_FOREST_PARAMS", {"n_estimators": 10, "random_state": 0, "n_jobs": 1})
    monkeypatch.setattr(widget_module, "confirm_remove_class", lambda *args, **kwargs: True)
    table = sdata_blobs["table"]
    instance_ids = [int(instance_id) for instance_id in table.obs["instance_id"]]
    group_of_instance = {instance_id: position % 3 for position, instance_id in enumerate(instance_ids)}
    table.obsm["features_1"] = np.asarray([[position % 3, 0.0] for position in range(table.n_obs)])
    register_feature_matrix_metadata(table, "features_1", feature_columns=("a", "b"), overwrite=True)

    def predictions_of(*class_of_group: str) -> dict[int, str]:
        return {instance_id: class_of_group[group] for instance_id, group in group_of_instance.items()}

    widget = _open_widget(qtbot, sdata_blobs)
    choose(widget.feature_matrix_input, "features_1")
    choose(widget.annotation_column_input, CREATE_COLUMN)
    widget.new_column_name_input.setText("cd8")
    for name in ("CD8+", "other", "unsure"):
        _add_class(widget, name)
        _check_widget_shows_the_table(widget, sdata_blobs)
    # Three objects of each group.
    for instance_id in instance_ids[:9]:
        _assign(widget, instance_id, ("CD8+", "other", "unsure")[group_of_instance[instance_id]])
        _check_widget_shows_the_table(widget, sdata_blobs)
    first, second, third = _class_colors(sdata_blobs, "cd8").values()

    _train(qtbot, widget)
    widget.color_by_combo.setCurrentIndex(widget.color_by_combo.findData(COLOR_BY_PREDICTIONS))
    _check_widget_shows_the_table(widget, sdata_blobs)
    assert _class_colors(sdata_blobs, "cd8_pred") == {"CD8+": first, "other": second, "unsure": third}
    assert _object_classes(sdata_blobs, "cd8_pred") == predictions_of("CD8+", "other", "unsure")

    widget.class_list.row_for("unsure").remove_button.click()
    _check_widget_shows_the_table(widget, sdata_blobs)
    assert "stale because a class was removed" in widget.classifier_feedback.text()
    assert _class_colors(sdata_blobs, "cd8") == {"CD8+": first, "other": second}
    assert _class_colors(sdata_blobs, "cd8_pred") == {"CD8+": first, "other": second, "unsure": third}
    assert _object_classes(sdata_blobs, "cd8_pred") == predictions_of("CD8+", "other", "unsure")

    widget.class_list.rename_requested.emit("CD8+", "CD8 T cell")
    _check_widget_shows_the_table(widget, sdata_blobs)
    assert _class_colors(sdata_blobs, "cd8") == {"CD8 T cell": first, "other": second}
    assert _class_colors(sdata_blobs, "cd8_pred") == {"CD8 T cell": first, "other": second, "unsure": third}
    assert _object_classes(sdata_blobs, "cd8_pred") == predictions_of("CD8 T cell", "other", "unsure")

    _add_class(widget, "NK")
    _check_widget_shows_the_table(widget, sdata_blobs)
    new_color = _class_colors(sdata_blobs, "cd8")["NK"]
    # The predictions still show the color of "unsure".
    assert new_color not in {first, second, third}

    for instance_id in instance_ids[:9]:
        if group_of_instance[instance_id] == 2:
            _assign(widget, instance_id, "NK")
    _train(qtbot, widget)
    _check_widget_shows_the_table(widget, sdata_blobs)
    expected_colors = {"CD8 T cell": first, "other": second, "NK": new_color}
    assert list(_class_colors(sdata_blobs, "cd8").items()) == list(expected_colors.items())
    assert list(_class_colors(sdata_blobs, "cd8_pred").items()) == list(expected_colors.items())
    assert _object_classes(sdata_blobs, "cd8_pred") == predictions_of("CD8 T cell", "other", "NK")


# While a training runs


class _HeldWorker(QObject):
    """Train when the job starts, as the real worker does, but hand over the result only in `finish()`.

    The real worker trains in a thread of its own, so its result can also
    arrive after the widget stopped it; `quit()` does nothing here either.
    """

    returned = Signal(object)
    errored = Signal(object)
    finished = Signal()

    def __init__(self, worker_input: controller_module.ClassifierWorkerInput) -> None:
        super().__init__()
        self._worker_input = worker_input

    def start(self) -> None:
        self._result = controller_module._fit_classifier_job(self._worker_input)

    def quit(self) -> None:
        pass

    def finish(self) -> None:
        self.returned.emit(self._result)
        self.finished.emit()


def _start_held_training(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, sdata: SpatialData
) -> tuple[ObjectClassificationWidget, _HeldWorker]:
    """Annotate `cd8`, click "Train classifier", and return the widget while the training still runs.

    Objects at even positions in the table are like those annotated "CD8+",
    the others like those annotated "other". No object has the class "unsure".
    `cd14` and `table_b` are there to be chosen instead. The labels are
    colored by predictions, so that a result that is used also shows.
    """
    monkeypatch.setattr(controller_module, "RANDOM_FOREST_PARAMS", {"n_estimators": 10, "random_state": 0, "n_jobs": 1})
    monkeypatch.setattr(widget_module, "confirm_remove_class", lambda *args, **kwargs: True)
    table = sdata["table"]
    for feature_key in ("features_1", "features_2"):
        table.obsm[feature_key] = np.asarray([[position % 2, 0.0] for position in range(table.n_obs)])
        register_feature_matrix_metadata(table, feature_key, feature_columns=("a", "b"), overwrite=True)
    instance_ids = [int(instance_id) for instance_id in table.obs["instance_id"]]
    _annotate(sdata, "cd8", {instance_ids[position]: ("CD8+", "other")[position % 2] for position in range(6)})
    add_annotation_class(sdata, "table", "cd8", "unsure")
    _annotate(sdata, "cd14", {})
    sdata.tables["table_b"] = table.copy()

    widget = _open_widget(qtbot, sdata)
    choose(widget.table_input, "table")
    choose(widget.feature_matrix_input, "features_1")
    choose(widget.annotation_column_input, "cd8")
    widget.color_by_combo.setCurrentIndex(widget.color_by_combo.findData(COLOR_BY_PREDICTIONS))

    workers: list[_HeldWorker] = []

    def create_worker(job: controller_module.ClassifierJob) -> _HeldWorker:
        workers.append(_HeldWorker(job.worker_input))
        return workers[-1]

    monkeypatch.setattr(widget._classifier_controller, "_create_training_worker", create_worker)
    widget.retrain_button.click()
    (worker,) = workers
    assert widget._classifier_controller.is_training
    return widget, worker


def _assign_a_class(widget: ObjectClassificationWidget) -> None:
    _assign(widget, int(widget.selected_spatialdata["table"].obs["instance_id"].iloc[6]), "unsure")


def _clear_a_class(widget: ObjectClassificationWidget) -> None:
    _labels_layer(widget).selected_label = int(widget.selected_spatialdata["table"].obs["instance_id"].iloc[0])
    widget.clear_class_button.click()


def _annotate_in_spatial_query(widget: ObjectClassificationWidget) -> None:
    sdata = widget.selected_spatialdata
    instance_ids = sdata["table"].obs["instance_id"]
    rows = instance_ids == instance_ids.iloc[6]
    set_annotation_class_for_rows(sdata, "table", "cd8", rows, "unsure")
    widget.app_state.record_table_mutation(_spatial_query_event(sdata, "cd8"))


@pytest.mark.parametrize(
    ("act", "card_text"),
    [
        pytest.param(_assign_a_class, "stale because the annotations changed", id="assign a class"),
        pytest.param(_clear_a_class, "stale because the annotations changed", id="clear a class"),
        pytest.param(
            _annotate_in_spatial_query, "stale because the annotations changed", id="annotate in Spatial Query"
        ),
        pytest.param(
            lambda widget: widget.class_list.rename_requested.emit("CD8+", "CD8 T cell"),
            "stale because a class was renamed",
            id="rename a class",
        ),
        pytest.param(
            lambda widget: widget.class_list.row_for("other").remove_button.click(),
            "stale because a class was removed",
            id="remove a class that objects have",
        ),
        pytest.param(
            lambda widget: choose(widget.feature_matrix_input, "features_2"),
            "stale because the feature matrix changed",
            id="choose another feature matrix",
        ),
        pytest.param(
            lambda widget: choose(widget.annotation_column_input, "cd14"),
            'no trained model for "cd14"',
            id="choose another column",
        ),
        pytest.param(
            lambda widget: choose(widget.table_input, "table_b"),
            "stale because the annotation table changed",
            id="choose another table",
        ),
    ],
)
def test_a_training_is_ignored_when_what_it_learned_from_changed(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
    act: Callable[[ObjectClassificationWidget], None],
    card_text: str,
) -> None:
    """The action is made while the training runs; its result then changes nothing in the tables or the widget."""
    widget, worker = _start_held_training(qtbot, monkeypatch, sdata_blobs)

    def shown() -> tuple:
        instance_ids = sdata_blobs["table"].obs["instance_id"]
        colors = [tuple(_labels_layer(widget).colormap.map(int(instance_id))) for instance_id in instance_ids]
        buttons = (widget.retrain_button.isEnabled(), widget.export_classifier_button.isEnabled())
        return widget.classifier_feedback.text(), _counts(widget), buttons, colors

    act(widget)

    assert not widget._classifier_controller.is_training
    assert card_text in unescape(widget.classifier_feedback.text())
    shown_before_the_result = shown()
    obs_before_the_result = {name: sdata_blobs[name].obs.copy() for name in ("table", "table_b")}
    events = _record_events(widget)

    worker.finish()

    assert shown() == shown_before_the_result
    assert not widget.export_classifier_button.isEnabled()
    assert events == []
    for table_name, obs in obs_before_the_result.items():
        assert "cd8_pred" not in obs
        pd.testing.assert_frame_equal(sdata_blobs[table_name].obs, obs)
        assert "cd8_pred_colors" not in sdata_blobs[table_name].uns
        assert "classifier_config" not in sdata_blobs[table_name].uns


@pytest.mark.parametrize(
    ("act", "class_names"),
    [
        pytest.param(lambda widget: _add_class(widget, "NK"), ["CD8+", "other", "unsure", "NK"], id="add a class"),
        pytest.param(
            lambda widget: widget.class_list.row_for("unsure").remove_button.click(),
            ["CD8+", "other"],
            id="remove a class no object has",
        ),
    ],
)
def test_a_training_is_used_when_only_a_class_without_objects_changed(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
    act: Callable[[ObjectClassificationWidget], None],
    class_names: list[str],
) -> None:
    """The training goes on, and the predictions get the classes that the column has when the result arrives."""
    widget, worker = _start_held_training(qtbot, monkeypatch, sdata_blobs)

    act(widget)

    assert widget._classifier_controller.is_training
    assert "training RandomForest" in widget.classifier_feedback.text()
    assert "cd8_pred" not in sdata_blobs["table"].obs

    worker.finish()

    assert not widget._classifier_controller.is_training
    assert "model is up to date" in widget.classifier_feedback.text()
    assert widget.export_classifier_button.isEnabled()
    assert list(_class_colors(sdata_blobs, "cd8")) == class_names
    assert list(_class_colors(sdata_blobs, "cd8_pred").items()) == list(_class_colors(sdata_blobs, "cd8").items())
    instance_ids = sdata_blobs["table"].obs["instance_id"]
    assert _object_classes(sdata_blobs, "cd8_pred") == {
        int(instance_id): ("CD8+", "other")[position % 2] for position, instance_id in enumerate(instance_ids)
    }
    _check_widget_shows_the_table(widget, sdata_blobs)

"""The Viewer widget and Shapes Annotation working on the same shapes layers of a backed zarr store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _napari_fakes import AutoActivatingDummyViewer, SilentInsertDummyLayers
from _napari_layer_list import click_layer_list_row, is_selected_in_napari_and_layer_list, show_layer_list
from matplotlib.colors import to_rgba
from napari.components import ViewerModel
from napari.layers import Shapes
from napari_builtins.io import csv_to_layer_data
from qtpy.QtCore import Qt
from spatialdata import SpatialData

from spatiato._app_state import get_or_create_app_state
from spatiato.viewer.shapes_styling import PRIMARY_SHAPES_EDGE_COLOR, PRIMARY_SHAPES_OPACITY
from spatiato.widgets.annotation.models import ShapesAnnotationTarget
from spatiato.widgets.annotation.widget import AnnotationWidget
from spatiato.widgets.viewer.widget import ViewerWidget


class _NapariLikeLayers(SilentInsertDummyLayers):
    """A layer list that, as napari's, reports an inserted layer in `events.inserted` and makes it active."""

    def insert(self, index: int, layer: object) -> None:
        super().insert(index, layer)
        self.events.inserted.emit(layer)
        self.selection.active = layer


class _NapariLikeViewer(AutoActivatingDummyViewer):
    """A viewer that, as napari does, makes a newly added or inserted layer active.

    Shapes Annotation learns which layer is active only from
    `layers.selection.events.active`, through the adapter.
    """

    def __init__(self) -> None:
        self.layers = _NapariLikeLayers()


def _show_viewer_and_annotation(
    qtbot,
    sdata: SpatialData,
) -> tuple[_NapariLikeViewer, ViewerWidget, AnnotationWidget]:
    """Show `sdata` in a Viewer widget and an Annotation widget that share one napari-like viewer."""
    viewer = _NapariLikeViewer()
    get_or_create_app_state(viewer).set_sdata(sdata)
    viewer_widget = ViewerWidget(viewer)
    qtbot.addWidget(viewer_widget)
    annotation_widget = AnnotationWidget(viewer)
    qtbot.addWidget(annotation_widget)
    return viewer, viewer_widget, annotation_widget


def _edit_shapes_in_annotation(annotation_widget: AnnotationWidget, shapes_name: str) -> Shapes:
    """Pick `shapes_name` in Shapes Annotation, which loads its primary layer, and return that layer."""
    combo = annotation_widget.shapes_combo
    combo.setCurrentIndex(combo.findText(shapes_name))
    layer = annotation_widget.shapes_annotation._annotation_layer
    assert isinstance(layer, Shapes)
    return layer


def _shapes_card(viewer_widget: ViewerWidget, shapes_name: str):
    return next(card for card in viewer_widget.shape_cards if card.shapes_name == shapes_name)


def test_shapes_annotation_reload_shows_no_membership_error_in_the_viewer(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    """A reload swaps the primary layer; the Viewer must never see the old and the new layer at once."""
    _viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    previous_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    assert _shapes_card(viewer_widget, "blobs_polygons").primary_row.binding.layer is previous_layer
    # A membership error from two primary layers would be cleared again by the
    # next valid snapshot, and the reload rebuilds the cards, so record every
    # status card the Viewer widget shows during the reload.
    feedback_titles: list[str | None] = []
    set_action_feedback = viewer_widget._set_action_feedback

    def record_feedback(*args: object, **kwargs: object) -> None:
        feedback_titles.append(kwargs.get("title"))
        set_action_feedback(*args, **kwargs)

    monkeypatch.setattr(viewer_widget, "_set_action_feedback", record_feedback)

    shapes_annotation.reload_shapes_button.click()

    reloaded_layer = shapes_annotation._annotation_layer
    assert isinstance(reloaded_layer, Shapes)
    assert reloaded_layer is not previous_layer
    assert "Shapes Membership Error" not in feedback_titles
    card = _shapes_card(viewer_widget, "blobs_polygons")
    assert card.membership_warning_label.isHidden()
    assert card.primary_row.binding.layer is reloaded_layer


@pytest.mark.parametrize("accept", [False, True], ids=["cancel", "accept"])
def test_load_in_viewer_asks_shapes_annotation_before_switching_from_unsaved_edits(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
    accept: bool,
) -> None:
    """The Viewer's "Load in viewer" asks Shapes Annotation before it discards unsaved edits of another element.

    The situation:

    1. Shapes Annotation edits one shapes element and has unsaved changes.
    2. In the Viewer widget, "Load in viewer" on the card of a different shapes
       element loads that element's primary layer.
    3. napari makes the newly loaded layer the active one.
    4. Shapes Annotation follows the active primary shapes layer: it switches its
       target to that element (`_maybe_adopt_active_shapes_layer(...)`), which
       discards the current session and its unsaved edits.

    So Shapes Annotation must ask before it switches. The test checks that:

    - it asks exactly once, although the Viewer widget then activates the layer
      that napari already made active;
    - cancelling keeps the unsaved edits, the target and the active layer;
    - accepting switches the target to the loaded element.
    """
    # Shapes Annotation adopts only primary layers rendered as `Shapes`, so the
    # point-radius `blobs_circles` would not ask: load a copy of the polygons.
    backed_sdata_blobs.shapes["other_polygons"] = backed_sdata_blobs.shapes["blobs_polygons"].copy()
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    edited_layer.add_polygons(np.asarray([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]]))
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
    discard_reasons: list[str] = []

    def answer_discard(*, reason: str) -> bool:
        discard_reasons.append(reason)
        return accept

    monkeypatch.setattr(shapes_annotation, "_confirm_discard_annotation_layer", answer_discard)

    _shapes_card(viewer_widget, "other_polygons").primary_load_button.click()
    # After a cancel, Shapes Annotation makes its own layer active again on the
    # next event-loop turn.
    qtbot.wait(10)

    assert discard_reasons == ["shapes_target"]
    other_layer = _shapes_card(viewer_widget, "other_polygons").primary_row.binding.layer
    assert other_layer in viewer.layers
    if accept:
        assert shapes_annotation._annotation_layer is other_layer
        assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing(
            "other_polygons"
        )
        assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    else:
        assert shapes_annotation._annotation_layer is edited_layer
        assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing(
            "blobs_polygons"
        )
        assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
        assert viewer.layers.selection.active is edited_layer


def _record_discard_questions(
    monkeypatch: pytest.MonkeyPatch,
    annotation_widget: AnnotationWidget,
    *,
    accept: bool,
) -> list[str]:
    """Answer Shapes Annotation's discard questions with `accept`, and return the reason of each one."""
    discard_reasons: list[str] = []

    def answer_discard(*, reason: str) -> bool:
        discard_reasons.append(reason)
        return accept

    monkeypatch.setattr(annotation_widget.shapes_annotation, "_confirm_discard_annotation_layer", answer_discard)
    return discard_reasons


@pytest.mark.parametrize("accept", [False, True], ids=["cancel", "accept"])
def test_removing_the_edited_primary_shapes_layer_asks_before_discarding_unsaved_edits(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
    accept: bool,
) -> None:
    """The primary row's remove button asks Shapes Annotation before it removes a layer with unsaved edits.

    Removing the layer that Shapes Annotation edits ends its edit session, and
    unsaved edits are lost. The test checks that:

    - the remove button asks exactly once, with the "remove_layer" reason;
    - cancelling keeps the layer, its row, the edits and the target, and the
      Viewer shows nothing;
    - accepting removes the layer, after which Shapes Annotation has no unsaved
      edits, its target is create-new, and loading the element again opens a
      new edit session.

    Those last checks also hold without the question, since a removal from
    napari's layer list cleans up the same way: the recorded question is what
    guards it.
    """
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    edited_layer.add_polygons(np.asarray([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]]))
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
    discard_reasons = _record_discard_questions(monkeypatch, annotation_widget, accept=accept)
    row = _shapes_card(viewer_widget, "blobs_polygons").primary_row
    feedback = viewer_widget.global_action_feedback_label.text()

    row.remove_button.click()

    assert discard_reasons == ["remove_layer"]
    card = _shapes_card(viewer_widget, "blobs_polygons")
    if not accept:
        assert edited_layer in viewer.layers
        assert card.primary_row is row
        assert shapes_annotation._annotation_layer is edited_layer
        assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing(
            "blobs_polygons"
        )
        assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
        assert viewer_widget.global_action_feedback_label.text() == feedback
        return

    assert edited_layer not in viewer.layers
    assert card.primary_row is None
    assert "Shapes Layer Removed" in viewer_widget.global_action_feedback_label.text()
    assert shapes_annotation._annotation_layer is None
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.create_new()
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False

    # Loading the element again opens a new edit session on its new layer.
    card.primary_load_button.click()

    loaded_layer = card.primary_row.binding.layer
    assert loaded_layer is not edited_layer
    assert shapes_annotation._annotation_layer is loaded_layer
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing("blobs_polygons")
    assert discard_reasons == ["remove_layer"]


def test_removing_the_edited_primary_shapes_layer_without_unsaved_edits_asks_nothing(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    # A question would be cancelled, and the layer kept.
    discard_reasons = _record_discard_questions(monkeypatch, annotation_widget, accept=False)

    _shapes_card(viewer_widget, "blobs_polygons").primary_row.remove_button.click()

    assert discard_reasons == []
    assert edited_layer not in viewer.layers
    assert shapes_annotation._annotation_layer is None
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.create_new()


def test_removing_another_primary_shapes_layer_keeps_unsaved_edits_without_asking(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    edited_layer.add_polygons(np.asarray([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]]))
    discard_reasons = _record_discard_questions(monkeypatch, annotation_widget, accept=False)
    # The point-radius `blobs_circles` is loaded as a `Points` layer, which Shapes
    # Annotation does not adopt, so loading it while edits are unsaved asks
    # nothing either. An element rendered as `Shapes` would ask to switch first.
    circles_card = _shapes_card(viewer_widget, "blobs_circles")
    circles_card.primary_load_button.click()
    circles_layer = circles_card.primary_row.binding.layer
    assert discard_reasons == []

    circles_card.primary_row.remove_button.click()

    assert discard_reasons == []
    assert circles_layer not in viewer.layers
    assert circles_card.primary_row is None
    assert shapes_annotation._annotation_layer is edited_layer
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True


def test_shapes_annotation_save_and_reload_rebuild_a_styled_shapes_layer_in_the_viewer(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    """A save or reload in Shapes Annotation rebuilds the Viewer's styled layers of the element.

    The test checks that each rebuild:

    - replaces the styled layer with one built from the written geometry, in
      the same place;
    - leaves Shapes Annotation's edit session alone, and its layer the active
      one, although napari makes every inserted layer active;
    - shows no membership error and no error card.
    """
    # A column to color the styled layer with. It is added before the edit session
    # opens, so the save writes it to the store, and the reload reads it back.
    polygons = backed_sdata_blobs.shapes["blobs_polygons"]
    polygons["score"] = np.linspace(0.0, 1.0, len(polygons))
    viewer, viewer_widget, annotation_widget = _show_viewer_and_annotation(qtbot, backed_sdata_blobs)
    shapes_annotation = annotation_widget.shapes_annotation
    edited_layer = _edit_shapes_in_annotation(annotation_widget, "blobs_polygons")
    card = _shapes_card(viewer_widget, "blobs_polygons")
    # "Shapes column" is the first color source entry of an element with colorable columns.
    card.color_source_value_input.setText("score")
    card.color_source_value_input.returnPressed.emit()
    styled_layer = card.styled_rows[0].binding.layer
    assert list(viewer.layers) == [edited_layer, styled_layer]
    # Loading the styled layer made it active; the user goes back to the edited layer.
    viewer.layers.selection.active = edited_layer
    edited_layer.add_polygons(np.asarray([[0.0, 0.0], [0.0, 20.0], [20.0, 20.0], [20.0, 0.0]]))
    feedback_titles: list[str | None] = []
    set_action_feedback = viewer_widget._set_action_feedback

    def record_feedback(*args: object, **kwargs: object) -> None:
        feedback_titles.append(kwargs.get("title"))
        set_action_feedback(*args, **kwargs)

    monkeypatch.setattr(viewer_widget, "_set_action_feedback", record_feedback)

    shapes_annotation.save_shapes_button.click()

    saved_styled_layer = _shapes_card(viewer_widget, "blobs_polygons").styled_rows[0].binding.layer
    assert saved_styled_layer is not styled_layer
    assert list(viewer.layers) == [edited_layer, saved_styled_layer]
    assert len(saved_styled_layer.data) == len(polygons) + 1
    assert shapes_annotation._annotation_layer is edited_layer
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.edit_existing("blobs_polygons")
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    assert viewer.layers.selection.active is edited_layer

    shapes_annotation.reload_shapes_button.click()

    reloaded_layer = shapes_annotation._annotation_layer
    assert isinstance(reloaded_layer, Shapes)
    assert reloaded_layer is not edited_layer
    reloaded_styled_layer = _shapes_card(viewer_widget, "blobs_polygons").styled_rows[0].binding.layer
    assert reloaded_styled_layer is not saved_styled_layer
    assert set(viewer.layers) == {reloaded_layer, reloaded_styled_layer}
    assert len(reloaded_styled_layer.data) == len(polygons) + 1
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    assert viewer.layers.selection.active is reloaded_layer

    assert not any(title is not None and "Error" in title for title in feedback_titles)
    assert _shapes_card(viewer_widget, "blobs_polygons").styled_source_warnings == {}


# A shapes CSV in napari's format with four polygons inside the 512 x 512 blobs
# image: a square, a triangle, a hexagon and an L-shape.
_DUMMY_REGIONS_CSV = """\
index,shape-type,vertex-index,axis-0,axis-1
0,polygon,0,100.0,150.0
0,polygon,1,100.0,190.0
0,polygon,2,140.0,190.0
0,polygon,3,140.0,150.0
1,polygon,0,120.0,260.0
1,polygon,1,180.0,290.0
1,polygon,2,180.0,230.0
2,polygon,0,220.0,410.0
2,polygon,1,246.0,395.0
2,polygon,2,246.0,365.0
2,polygon,3,220.0,350.0
2,polygon,4,194.0,365.0
2,polygon,5,194.0,395.0
3,polygon,0,240.0,120.0
3,polygon,1,240.0,150.0
3,polygon,2,270.0,150.0
3,polygon,3,270.0,180.0
3,polygon,4,300.0,180.0
3,polygon,5,300.0,120.0
"""


def _import_shapes_csv(viewer: ViewerModel, path: Path) -> Shapes:
    """Add the shapes of a napari shapes CSV as napari's File > Open does, and return the layer.

    napari reads the file with its built-in reader and names the layer after the file.
    """
    loaded = csv_to_layer_data(str(path), require_type="shapes")
    assert loaded is not None
    data, meta, _layer_type = loaded
    layer = Shapes(data, **meta, name=path.stem)
    viewer.add_layer(layer)
    return layer


def _click_viewer_row(qtbot, row) -> None:
    """Click a row of the Viewer widget on its label, as the user does."""
    qtbot.mouseClick(row.layer_label, Qt.MouseButton.LeftButton)


def test_shapes_annotation_keeps_an_imported_csv_through_cancelled_switches_in_a_napari_viewer(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backed_sdata_blobs: SpatialData,
) -> None:
    """Shapes Annotation takes over shapes imported from a CSV, and keeps their unsaved edits through cancelled switches.

    The steps run one after the other in a napari `ViewerModel`, shown in
    napari's Qt layer list, with the Viewer and the Annotation widget:

    1. Load the image in the Viewer widget.
    2. Import a shapes CSV: Shapes Annotation takes the layer over as a new
       shapes element with unsaved edits.
    3. Import the CSV again, and cancel: the second import is removed.
    4. "Load in viewer" another shapes element, and cancel; then click its row
       in napari's layer list, and cancel.
    5. Click the image row in the Viewer widget, then the other element's row,
       and cancel.
    6. Delete the annotation layer in napari: the edit session ends.

    After each cancel, the annotation layer is active again, in napari and in
    its layer list, and its edits are still unsaved. Most steps also have a
    focused test; this one checks that they hold one after the other, on
    napari's own layer list instead of a fake.
    """
    backed_sdata_blobs.shapes["other_polygons"] = backed_sdata_blobs.shapes["blobs_polygons"].copy()
    csv_path = tmp_path / "spatiato_dummy_regions.csv"
    csv_path.write_text(_DUMMY_REGIONS_CSV)
    viewer = ViewerModel()
    layer_list = show_layer_list(qtbot, viewer)
    app_state = get_or_create_app_state(viewer)
    app_state.set_sdata(backed_sdata_blobs)
    viewer_widget = ViewerWidget(viewer)
    qtbot.addWidget(viewer_widget)
    annotation_widget = AnnotationWidget(viewer)
    qtbot.addWidget(annotation_widget)
    shapes_annotation = annotation_widget.shapes_annotation
    discard_reasons = _record_discard_questions(monkeypatch, annotation_widget, accept=False)

    def is_selected(layer: object) -> bool:
        return is_selected_in_napari_and_layer_list(viewer, layer_list, layer)

    # 1. Load the image.
    image_card = viewer_widget.image_cards[0]
    image_card.stack_toggle.setChecked(True)
    image_card.stack_load_button.click()

    image_layer = image_card.stack_row.binding.layer
    assert is_selected(image_layer)

    # 2. Import the CSV. A turn later, Shapes Annotation replaces the layer with
    #    a styled one, named after the file, and makes it active. Its shapes are
    #    not saved yet.
    _import_shapes_csv(viewer, csv_path)
    qtbot.waitUntil(lambda: shapes_annotation._annotation_layer is not None)

    annotation_layer = shapes_annotation._annotation_layer
    assert isinstance(annotation_layer, Shapes)
    assert annotation_layer.name == "spatiato_dummy_regions"
    assert len(annotation_layer.data) == 4
    assert list(viewer.layers) == [image_layer, annotation_layer]
    binding = app_state.viewer_adapter.layer_bindings.get_binding(annotation_layer)
    assert binding is not None
    assert binding.element_name == "spatiato_dummy_regions"
    assert annotation_layer.opacity == PRIMARY_SHAPES_OPACITY
    np.testing.assert_allclose(annotation_layer.edge_color, [to_rgba(PRIMARY_SHAPES_EDGE_COLOR)] * 4)
    assert is_selected(annotation_layer)
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.create_new()
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True
    assert discard_reasons == []

    # 3. Import the CSV again, and cancel. Shapes Annotation removes the second
    #    import and makes its own layer active again at once.
    second_import = _import_shapes_csv(viewer, csv_path)
    qtbot.waitUntil(lambda: discard_reasons == ["shapes_target"])

    assert second_import not in viewer.layers
    assert list(viewer.layers) == [image_layer, annotation_layer]
    assert is_selected(annotation_layer)
    assert shapes_annotation._annotation_layer is annotation_layer
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True

    # 4. "Load in viewer" the other element, and cancel; then click its row in
    #    napari's layer list, and cancel. Each time napari makes the other layer
    #    active, and Shapes Annotation makes its own layer active again a turn
    #    later.
    _shapes_card(viewer_widget, "other_polygons").primary_load_button.click()

    other_layer = _shapes_card(viewer_widget, "other_polygons").primary_row.binding.layer
    assert discard_reasons == ["shapes_target"] * 2
    qtbot.waitUntil(lambda: is_selected(annotation_layer))

    click_layer_list_row(layer_list, other_layer)

    assert discard_reasons == ["shapes_target"] * 3
    qtbot.waitUntil(lambda: is_selected(annotation_layer))
    assert shapes_annotation._annotation_layer is annotation_layer
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True

    # 5. Click the image row in the Viewer widget: the image becomes active,
    #    its row is highlighted, and Shapes Annotation does not ask.
    _click_viewer_row(qtbot, image_card.stack_row)

    assert is_selected(image_layer)
    assert image_card.stack_row.is_active
    assert discard_reasons == ["shapes_target"] * 3

    #    Then click the other element's row, and cancel. The annotation layer is
    #    active again; it has no row in the Viewer widget, as its element is
    #    not saved yet, so no row is highlighted.
    other_row = _shapes_card(viewer_widget, "other_polygons").primary_row
    _click_viewer_row(qtbot, other_row)

    assert discard_reasons == ["shapes_target"] * 4
    qtbot.waitUntil(lambda: is_selected(annotation_layer))
    assert not image_card.stack_row.is_active
    assert not other_row.is_active
    assert shapes_annotation._annotation_layer is annotation_layer
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is True

    # 6. Delete the annotation layer, as napari's delete button does. Shapes
    #    Annotation ends the session without asking, and its edits are gone.
    assert list(viewer.layers.selection) == [annotation_layer]
    viewer.layers.remove_selected()

    assert list(viewer.layers) == [image_layer, other_layer]
    assert app_state.viewer_adapter.layer_bindings.get_binding(annotation_layer) is None
    assert shapes_annotation._annotation_layer is None
    assert annotation_widget.annotation_context.shapes_target == ShapesAnnotationTarget.create_new()
    assert annotation_widget.annotation_context.has_unsaved_shapes_changes is False
    assert discard_reasons == ["shapes_target"] * 4

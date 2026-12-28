from __future__ import annotations

import re
from html import unescape
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from _choice_input import choose
from _napari_fakes import ActiveLayerSelection, EventEmitter
from napari.layers import Labels
from qtpy.QtCore import QObject, QPoint, Signal
from qtpy.QtWidgets import QCheckBox, QFormLayout, QLabel, QLineEdit, QScrollArea, QWidget
from spatialdata import SpatialData
from spatialdata.models import Image2DModel, Labels2DModel, TableModel
from spatialdata.transformations import Identity

import spatiato.widgets.feature_extraction.controller as feature_extraction_controller_module
import spatiato.widgets.feature_extraction.widget as feature_extraction_widget_module
from spatiato._app_state import TableBusyMark, TableDirtySnapshot, TableStateChangedEvent, get_or_create_app_state
from spatiato.core.feature_extraction import calculate_feature_matrix
from spatiato.core.persistence import TableComponentPath
from spatiato.widgets.common.inputs import SearchableChoiceInput
from spatiato.widgets.common.scroll_area import _ScrollBarSpaceReserver
from spatiato.widgets.common.status_card import STATUS_CARD_PALETTE
from spatiato.widgets.common.stylesheets import MAIN_ACTION_BUTTON_STYLESHEET
from spatiato.widgets.common.theme import WIDGET_MIN_WIDTH
from spatiato.widgets.feature_extraction.controller import (
    FeatureExtractionBindingState,
    FeatureExtractionResult,
    FeatureExtractionTriplet,
)
from spatiato.widgets.feature_extraction.widget import FeatureExtractionWidget
from spatiato.widgets.persistence.controller import PersistenceController
from spatiato.widgets.persistence.controls import TablePersistenceControls
from spatiato.widgets.viewer.widget import ViewerWidget


class DummyLayers(list):
    def __init__(self, layers: list[Labels] | None = None) -> None:
        super().__init__(layers or [])
        self.selection = ActiveLayerSelection()
        self.events = SimpleNamespace(
            inserted=EventEmitter(),
            removed=EventEmitter(),
            reordered=EventEmitter(),
        )


class DummyViewer:
    def __init__(self, layers: list[Labels] | None = None) -> None:
        self.layers = DummyLayers(layers)

    def add_layer(self, layer: Labels) -> Labels:
        self.layers.append(layer)
        self.layers.events.inserted.emit(layer)
        return layer


class _DeferredWorker(QObject):
    returned = Signal(object)
    errored = Signal(object)
    finished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.started = False
        self.quit_called = False

    def start(self) -> None:
        self.started = True

    def quit(self) -> None:
        self.quit_called = True


def _tooltip_text(widget) -> str:
    return unescape(widget.toolTip()).replace("&#8203;", "").replace("\u200b", "")


def add_coordinate_system(widget: FeatureExtractionWidget, coordinate_system: str) -> None:
    """Add `coordinate_system` to the list, as a user does: type its name, then Return."""
    search_field = widget.coordinate_system_list.search_field
    search_field.setText(coordinate_system)
    search_field.returnPressed.emit()


def remove_coordinate_system(widget: FeatureExtractionWidget, coordinate_system: str) -> None:
    """Remove `coordinate_system` from the list with the × of its row."""
    widget.coordinate_system_list.row_for(coordinate_system).remove_button.click()


def add_channel(widget: FeatureExtractionWidget, channel_name: str) -> None:
    """Add `channel_name` to the channel list, as a user does: type its name, then Return."""
    search_field = widget.channel_list.search_field
    search_field.setText(channel_name)
    search_field.returnPressed.emit()


def add_intensity_feature(widget: FeatureExtractionWidget, feature_name: str) -> None:
    """Add `feature_name` to the intensity features, as a user does: type its name, then Return."""
    search_field = widget.intensity_feature_list.search_field
    search_field.setText(feature_name)
    search_field.returnPressed.emit()


def add_morphology_feature(widget: FeatureExtractionWidget, feature_name: str) -> None:
    """Add `feature_name` to the morphology features, as a user does: type its name, then Return."""
    search_field = widget.morphology_feature_list.search_field
    search_field.setText(feature_name)
    search_field.returnPressed.emit()


def select_coordinate_system(widget: FeatureExtractionWidget, coordinate_system: str) -> None:
    """Select the row of `coordinate_system`, so that the card shows it, as a click on the row does."""
    widget.coordinate_system_list.row_for(coordinate_system).clicked.emit()


def choose_choice(choice_input: SearchableChoiceInput, index: int) -> None:
    """Choose the choice at `index` of `choice_input`, as a user does."""
    choose(choice_input, choice_input.choices()[index])


def select_segmentation(widget: FeatureExtractionWidget, coordinate_system: str, index: int) -> None:
    """Choose the labels element at `index` in the card of `coordinate_system`."""
    select_coordinate_system(widget, coordinate_system)
    choose_choice(widget.segmentation_input, index)


def select_image(widget: FeatureExtractionWidget, coordinate_system: str, index: int) -> None:
    """Choose the image at `index`, where 0 is "No image", in the card of `coordinate_system`."""
    select_coordinate_system(widget, coordinate_system)
    choose_choice(widget.image_input, index)


def _make_sdata(
    *,
    labels_by_coordinate_system: dict[str, list[str]],
    images_by_labels: dict[str, list[str]],
    channels_by_image: dict[str, list[str]] | None = None,
    tables: dict[str, list[str]] | None = None,
) -> SpatialData:
    """Build tiny real elements: the labels elements of each coordinate system, and the images of each labels element.

    A labels element is in every coordinate system that lists it, with an
    identity transform, and has a shape of its own and one object, with
    instance id 1. An image has the shape and the transforms of its labels
    element, so it fits that labels element only, and the channels named in
    `channels_by_image`, or else one channel, "DAPI". Each table in `tables`
    annotates the labels elements listed for it, with one row each.
    """
    channels_by_image = {} if channels_by_image is None else channels_by_image
    tables = {} if tables is None else tables
    coordinate_systems_by_labels: dict[str, list[str]] = {}
    for coordinate_system, labels_names in labels_by_coordinate_system.items():
        for labels_name in labels_names:
            coordinate_systems_by_labels.setdefault(labels_name, []).append(coordinate_system)
    image_names = {image_name for image_names in images_by_labels.values() for image_name in image_names}
    table_labels_names = {labels_name for labels_names in tables.values() for labels_name in labels_names}
    unknown_labels_names = sorted((set(images_by_labels) | table_labels_names) - set(coordinate_systems_by_labels))
    if unknown_labels_names:
        raise ValueError(f"Labels elements in no coordinate system: {unknown_labels_names}.")
    unknown_image_names = sorted(set(channels_by_image) - image_names)
    if unknown_image_names:
        raise ValueError(f"Channels are given for images that are not built: {unknown_image_names}.")

    labels_elements = {}
    images = {}
    for index, (labels_name, coordinate_systems) in enumerate(coordinate_systems_by_labels.items()):
        size = 16 + 4 * index
        transformations = {coordinate_system: Identity() for coordinate_system in coordinate_systems}
        segmentation = np.zeros((size, size), dtype=np.int32)
        segmentation[2:6, 2:6] = 1
        labels_elements[labels_name] = Labels2DModel.parse(
            segmentation, dims=("y", "x"), transformations=transformations
        )
        for image_name in images_by_labels.get(labels_name, []):
            channel_names = channels_by_image.get(image_name, ["DAPI"])
            images[image_name] = Image2DModel.parse(
                np.zeros((len(channel_names), size, size)),
                dims=("c", "y", "x"),
                c_coords=channel_names,
                transformations=transformations,
            )

    table_elements = {}
    for table_name, labels_names in tables.items():
        obs = pd.DataFrame(
            {"region": pd.Categorical(labels_names), "instance_id": [1] * len(labels_names)},
            index=[str(row) for row in range(len(labels_names))],
        )
        table_elements[table_name] = TableModel.parse(
            ad.AnnData(obs=obs), region=labels_names, region_key="region", instance_key="instance_id"
        )
    return SpatialData(labels=labels_elements, images=images, tables=table_elements)


def make_viewer_with_shared_sdata(sdata: SpatialData) -> DummyViewer:
    viewer = DummyViewer()
    get_or_create_app_state(viewer).set_sdata(sdata)
    return viewer


def make_blobs_labels_layer(sdata: SpatialData, labels_name: str = "blobs_labels") -> Labels:
    return Labels(
        sdata.labels[labels_name],
        name=labels_name,
        metadata={"sdata": sdata, "name": labels_name},
    )


def test_feature_extraction_widget_can_be_instantiated(qtbot) -> None:
    widget = FeatureExtractionWidget()

    qtbot.addWidget(widget)

    assert widget is not None
    assert widget.findChild(QLabel, "feature_extraction_header_logo") is not None
    assert widget.selected_segmentation_name is None
    assert widget.selected_spatialdata is None
    assert widget.selected_image_name is None
    assert widget.selected_table_name is None
    assert widget.selected_table_mode is None
    assert widget.selected_new_table_name is None
    assert widget.selected_coordinate_system is None
    assert widget.selected_feature_names == ()
    assert widget.selected_feature_key == "features"
    assert widget.overwrite_feature_key is False
    assert widget.segmentation_input.choices() == ()
    assert widget.image_input.choices() == ()
    assert widget.image_input.placeholderText() == "Choose labels first"
    assert widget.table_input.choices() == ()
    assert widget.table_input.isEnabled() is False
    assert widget.table_input.placeholderText() == "Add a coordinate system first"
    assert widget.findChild(QLineEdit, "feature_extraction_new_table_name_line_edit").isHidden()
    assert widget.coordinate_system_list.choices() == ()
    assert widget.coordinate_system_list.search_field.placeholderText() == "No coordinate systems to add"
    assert widget.triplet_card.isHidden()
    assert widget.calculate_button.isEnabled() is False
    assert "No SpatialData Loaded" in widget.status_card.text()
    assert "shared Spatiato state" in unescape(widget.status_card.text())
    assert all(button.text() != "Rescan Viewer" for button in widget.findChildren(type(widget.calculate_button)))


def test_feature_extraction_widget_destruction_keeps_the_table_busy_until_worker_finishes(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    sdata_blobs: SpatialData,
) -> None:
    """A deleted QWidget must keep a table still targeted by its Harpy worker busy."""
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    app_state = get_or_create_app_state(viewer)
    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)
    controller = widget._feature_extraction_controller
    worker = _DeferredWorker()
    monkeypatch.setattr(controller, "_create_feature_extraction_worker", lambda _job: worker)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_morphology_feature(widget, "area")

    assert app_state.is_table_busy(sdata_blobs, "table") is False
    assert widget.calculate_button.isEnabled()

    widget.calculate_button.click()
    widget.deleteLater()
    qtbot.waitUntil(lambda: worker.quit_called)

    assert app_state.is_table_busy(sdata_blobs, "table") is True
    assert controller.has_job_in_flight is True

    worker.finished.emit()
    qtbot.waitUntil(lambda: not app_state.is_table_busy(sdata_blobs, "table"))

    assert controller.has_job_in_flight is False


def test_feature_extraction_widget_disables_write_and_reload_of_its_table_with_the_reason(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(backed_sdata_blobs)
    app_state = get_or_create_app_state(viewer)
    widget = FeatureExtractionWidget(viewer)
    controls = TablePersistenceControls(app_state)
    qtbot.addWidget(widget)
    qtbot.addWidget(controls)
    worker = _DeferredWorker()
    monkeypatch.setattr(widget._feature_extraction_controller, "_create_feature_extraction_worker", lambda _job: worker)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_morphology_feature(widget, "area")
    controls.bind(backed_sdata_blobs, "table", "blobs_labels")
    reload_events: list[TableStateChangedEvent] = []
    app_state.table_state_changed.connect(
        lambda event: reload_events.append(event) if event.change_kind == "reloaded" else None
    )

    widget.calculate_button.click()

    assert not controls.reload_button.isEnabled()
    assert not controls.write_button.isEnabled()
    reason = 'Table "table" is busy: Feature Extraction is still writing its results.'
    assert reason in unescape(controls.reload_button.toolTip())
    assert reason in unescape(controls.write_button.toolTip())

    worker.finished.emit()

    assert controls.reload_button.isEnabled()
    controls.reload_button.click()

    assert len(reload_events) == 1
    assert "Reloaded" in unescape(controls.feedback_label.text())


def test_feature_extraction_widget_seeds_from_shared_sdata_on_construction(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    assert widget.coordinate_system_list.choices() == ("global",)
    assert widget.coordinate_system_list.values() == ()
    assert widget.coordinate_system_list.selected_value() is None
    assert widget.selected_coordinate_system is None
    assert widget.selected_segmentation_name is None
    assert widget.selected_image_name is None
    assert widget.triplet_card.isHidden()
    assert "Choose Coordinate Systems" in widget.status_card.text()
    assert widget.selected_spatialdata is sdata_blobs


def test_feature_extraction_widget_shortens_long_coordinate_system_names(qtbot) -> None:
    coordinate_system = "global_long_coordinate_system_name_" + "x" * 80
    # Two labels elements, so the card does not fill one in and the status names the coordinate system.
    sdata = _make_sdata(labels_by_coordinate_system={coordinate_system: ["labels_a", "labels_b"]}, images_by_labels={})
    viewer = make_viewer_with_shared_sdata(sdata)

    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)
    widget.resize(430, 900)
    with qtbot.waitExposed(widget):
        widget.show()

    add_coordinate_system(widget, coordinate_system)

    name_label = widget.coordinate_system_list.row_for(coordinate_system).name_label
    qtbot.waitUntil(lambda: "…" in name_label.text())
    assert coordinate_system in _tooltip_text(name_label)
    title = widget.triplet_card_title
    assert title.text() != coordinate_system
    assert "…" in title.text()
    assert coordinate_system in _tooltip_text(title)

    status_text = unescape(widget.status_card.text())
    assert "Batch Incomplete" in status_text
    assert coordinate_system not in status_text
    assert "…" in status_text
    assert coordinate_system in _tooltip_text(widget.status_card)


def test_feature_extraction_widget_refreshes_when_shared_sdata_changes(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = DummyViewer()
    app_state = get_or_create_app_state(viewer)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    assert widget.segmentation_input.choices() == ()
    assert "No SpatialData Loaded" in widget.status_card.text()

    app_state.set_sdata(sdata_blobs)

    assert widget.coordinate_system_list.choices() == ("global",)
    assert widget.coordinate_system_list.values() == ()
    assert widget.selected_coordinate_system is None
    assert widget.selected_segmentation_name is None
    assert widget.selected_image_name is None
    assert widget.triplet_card.isHidden()
    assert "Choose Coordinate Systems" in widget.status_card.text()
    assert widget.selected_spatialdata is sdata_blobs


def test_feature_extraction_widget_populates_selector_flow_from_spatialdata(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    assert widget.coordinate_system_list.values() == ()
    assert widget.selected_coordinate_system is None
    assert widget.triplet_card.isHidden()
    assert "Choose Coordinate Systems" in widget.status_card.text()

    add_coordinate_system(widget, "global")

    assert widget.coordinate_system_list.values() == ("global",)
    assert widget.coordinate_system_list.selected_value() == "global"
    assert not widget.triplet_card.isHidden()
    assert widget.triplet_card_title.full_text() == "global"
    assert widget.segmentation_input.choices() == ("blobs_labels", "blobs_multiscale_labels")
    assert widget.segmentation_input.value() is None
    assert widget.segmentation_input.placeholderText() == "Choose a labels element"
    assert widget.image_input.choices() == ()
    assert widget.image_input.isEnabled() is False
    assert widget.image_input.placeholderText() == "Choose labels first"
    assert widget.table_input.choices() == ()
    assert widget.table_input.isEnabled() is False
    assert widget.table_input.placeholderText() == "Choose a labels element first"
    assert widget.new_table_name_line_edit.isHidden()
    assert widget.selected_segmentation_name is None
    assert widget.selected_spatialdata is sdata_blobs
    assert widget.selected_image_name is None
    assert widget.selected_table_name is None
    assert widget.selected_coordinate_system == "global"
    assert "Batch Incomplete" in widget.status_card.text()
    assert widget.status_card.toolTip() == ""


def test_feature_extraction_widget_filters_labels_and_images_by_coordinate_system(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={"aligned": ["labels_aligned"], "global": ["labels_global"]},
        images_by_labels={"labels_aligned": ["image_aligned"], "labels_global": ["image_global"]},
        tables={"table": ["labels_aligned", "labels_global"]},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    assert widget.coordinate_system_list.choices() == ("aligned", "global")
    assert widget.selected_coordinate_system is None
    assert widget.selected_segmentation_name is None
    assert widget.triplet_card.isHidden()

    # Each coordinate system has one labels element, and it one image, so the card fills them in.
    add_coordinate_system(widget, "aligned")

    assert widget.selected_coordinate_system == "aligned"
    assert widget.segmentation_input.choices() == ("labels_aligned",)
    assert widget.selected_segmentation_name == "labels_aligned"
    assert widget.image_input.choices() == ("No image", "image_aligned")
    assert widget.image_input.value() == "image_aligned"
    assert widget.selected_image_name == "image_aligned"
    assert widget.table_input.choices() == ("table", "Create table...")
    assert widget.table_input.value() == "table"
    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "table"

    add_coordinate_system(widget, "global")

    assert widget.selected_coordinate_system == "global"
    assert widget.segmentation_input.choices() == ("labels_global",)
    assert widget.selected_segmentation_name == "labels_global"
    assert widget.image_input.choices() == ("No image", "image_global")
    assert widget.selected_image_name == "image_global"
    assert widget.table_input.choices() == ("table", "Create table...")
    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "table"


def test_feature_extraction_widget_shows_the_card_of_the_selected_coordinate_system(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={"aligned": ["labels_aligned"], "global": ["labels_global"]},
        images_by_labels={"labels_aligned": ["image_aligned"], "labels_global": ["image_global"]},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    coordinate_system_list = widget.coordinate_system_list
    assert coordinate_system_list.values() == ()
    assert widget.selected_coordinate_system is None
    assert widget.triplet_card.isHidden()

    add_coordinate_system(widget, "aligned")
    add_coordinate_system(widget, "global")

    # The coordinate system just added is selected, and the card shows it.
    assert coordinate_system_list.values() == ("aligned", "global")
    assert coordinate_system_list.selected_value() == "global"
    assert widget.selected_coordinate_system == "global"
    assert widget.triplet_card_title.full_text() == "global"
    assert widget.segmentation_input.value() == "labels_global"
    assert coordinate_system_list.row_for("aligned").detail == "labels_aligned · image_aligned"
    assert coordinate_system_list.row_for("global").detail == "labels_global · image_global"

    select_coordinate_system(widget, "aligned")

    assert widget.selected_coordinate_system == "aligned"
    assert widget.triplet_card_title.full_text() == "aligned"
    assert widget.segmentation_input.value() == "labels_aligned"
    assert widget.selected_segmentation_name == "labels_aligned"

    # Removing the selected row selects the next one, or else the one before it.
    remove_coordinate_system(widget, "aligned")

    assert widget.selected_coordinate_system == "global"
    assert widget.triplet_card_title.full_text() == "global"

    remove_coordinate_system(widget, "global")

    assert widget.selected_coordinate_system is None
    assert widget.triplet_card.isHidden()
    assert "Choose Coordinate Systems" in widget.status_card.text()


def test_feature_extraction_widget_rows_say_what_is_left_to_choose(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)
    coordinate_system_list = widget.coordinate_system_list

    # "global" has two labels elements, so the card does not fill one in.
    add_coordinate_system(widget, "global")

    row = coordinate_system_list.row_for("global")
    assert row.detail == "Choose a labels element"
    assert row.detail_is_next_step is True
    assert coordinate_system_list.count_label.full_text() == "1 of 1 coordinate systems · 1 to complete"

    select_segmentation(widget, "global", 0)

    assert row.detail == "blobs_labels · No image"
    assert row.detail_is_next_step is False
    assert coordinate_system_list.count_label.full_text() == "1 of 1 coordinate systems"

    select_image(widget, "global", 1)

    assert row.detail == f"blobs_labels · {widget.selected_image_name}"


def test_feature_extraction_widget_fills_in_a_labels_element_that_another_card_leaves_alone(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={"aligned": ["shared_labels", "aligned_only"], "global": ["shared_labels"]},
        images_by_labels={},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")

    # Two labels elements fit, so the card waits for the user.
    assert widget.selected_segmentation_name is None

    add_coordinate_system(widget, "global")

    # "global" fills in its only labels element, which leaves "aligned_only" as the only one for "aligned".
    assert widget.selected_segmentation_name == "shared_labels"
    select_coordinate_system(widget, "aligned")
    assert widget.selected_segmentation_name == "aligned_only"
    assert widget.coordinate_system_list.count_label.full_text() == "2 of 2 coordinate systems"


def test_feature_extraction_widget_keeps_a_labels_element_the_user_chose(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={"aligned": ["shared_labels", "aligned_only"], "global": ["shared_labels"]},
        images_by_labels={},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    choose(widget.segmentation_input, "shared_labels")
    add_coordinate_system(widget, "global")

    # "shared_labels" stays with "aligned"; "global" has none left to fill in.
    assert widget.selected_segmentation_name is None
    assert "shared_labels" in widget.segmentation_note_label.text()
    select_coordinate_system(widget, "aligned")
    assert widget.selected_segmentation_name == "shared_labels"


def test_feature_extraction_widget_fills_in_the_only_image_unless_the_user_chose_no_image(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={"aligned": ["labels_a", "labels_b"], "global": ["labels_global"]},
        images_by_labels={"labels_a": ["image_a"], "labels_b": ["image_b", "image_b_2"]},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    choose(widget.segmentation_input, "labels_a")

    assert widget.image_input.choices() == ("No image", "image_a")
    assert widget.selected_image_name == "image_a"

    # Two images fit "labels_b", so the card waits for the user.
    choose(widget.segmentation_input, "labels_b")

    assert widget.image_input.choices() == ("No image", "image_b", "image_b_2")
    assert widget.selected_image_name is None
    assert widget.image_input.value() == "No image"

    choose(widget.segmentation_input, "labels_a")
    choose(widget.image_input, "No image")

    assert widget.selected_image_name is None

    # Another change to the batch does not fill the image in again.
    add_coordinate_system(widget, "global")
    select_coordinate_system(widget, "aligned")

    assert widget.selected_image_name is None
    assert widget.image_input.value() == "No image"
    assert widget.coordinate_system_list.row_for("aligned").detail == "labels_a · No image"


def test_feature_extraction_widget_restores_explicit_triplet_when_returning_to_coordinate_system(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={"aligned": ["labels_aligned_1", "labels_aligned_2"], "global": ["labels_global"]},
        images_by_labels={
            "labels_aligned_1": ["image_aligned_1"],
            "labels_aligned_2": ["image_aligned_2"],
            "labels_global": ["image_global"],
        },
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    assert widget.selected_coordinate_system is None
    add_coordinate_system(widget, "aligned")

    assert widget.selected_coordinate_system == "aligned"
    assert widget.selected_segmentation_name is None
    assert widget.selected_image_name is None

    choose(widget.segmentation_input, "labels_aligned_2")

    assert widget.selected_coordinate_system == "aligned"
    assert widget.selected_segmentation_name == "labels_aligned_2"
    assert widget.selected_image_name == "image_aligned_2"

    add_coordinate_system(widget, "global")

    assert widget.selected_coordinate_system == "global"
    assert widget.selected_segmentation_name == "labels_global"
    assert widget.selected_image_name == "image_global"

    remove_coordinate_system(widget, "aligned")
    assert widget.coordinate_system_list.values() == ("global",)

    add_coordinate_system(widget, "aligned")

    assert widget.selected_coordinate_system == "aligned"
    assert widget.segmentation_input.value() == "labels_aligned_2"
    assert widget.image_input.value() == "image_aligned_2"
    assert widget.selected_segmentation_name == "labels_aligned_2"
    assert widget.selected_image_name == "image_aligned_2"


def test_feature_extraction_widget_excludes_duplicate_segmentation_across_visible_cards(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={
            "aligned": ["shared_labels", "aligned_only"],
            "global": ["shared_labels", "global_only"],
        },
        images_by_labels={},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    add_coordinate_system(widget, "global")
    select_coordinate_system(widget, "aligned")
    choose(widget.segmentation_input, "shared_labels")
    select_coordinate_system(widget, "global")

    # "shared_labels" is taken, so "global_only" is the only one left, and the card fills it in.
    assert widget.segmentation_input.choices() == ("global_only",)
    assert widget.segmentation_input.value() == "global_only"
    assert "shared_labels" in widget.segmentation_note_label.text()
    assert "aligned" in widget.segmentation_note_label.text()


def test_feature_extraction_widget_excludes_later_selected_shared_segmentation_from_earlier_card_options(
    qtbot,
) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={
            "aligned": ["aligned_only", "shared_labels"],
            "global": ["shared_labels", "global_only"],
        },
        images_by_labels={},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    add_coordinate_system(widget, "global")

    select_coordinate_system(widget, "aligned")
    choose(widget.segmentation_input, "aligned_only")
    select_coordinate_system(widget, "global")
    choose(widget.segmentation_input, "shared_labels")
    select_coordinate_system(widget, "aligned")

    assert widget.segmentation_input.value() == "aligned_only"
    assert widget.segmentation_input.choices() == ("aligned_only",)
    assert "shared_labels" in widget.segmentation_note_label.text()
    assert "global" in widget.segmentation_note_label.text()


def test_feature_extraction_widget_clears_blocked_remembered_segmentation_and_image_on_restore(qtbot) -> None:
    sdata = _make_sdata(
        # Two labels elements stay free in "aligned", so its card cannot fill one in.
        labels_by_coordinate_system={
            "aligned": ["shared_labels", "aligned_only", "aligned_other"],
            "global": ["shared_labels", "global_only"],
        },
        images_by_labels={"shared_labels": ["image_shared"]},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    choose(widget.segmentation_input, "shared_labels")

    assert widget.selected_image_name == "image_shared"

    remove_coordinate_system(widget, "aligned")

    add_coordinate_system(widget, "global")
    choose(widget.segmentation_input, "shared_labels")

    add_coordinate_system(widget, "aligned")

    select_coordinate_system(widget, "global")
    assert widget.segmentation_input.value() == "shared_labels"
    assert widget.image_input.value() == "image_shared"

    select_coordinate_system(widget, "aligned")
    assert widget.segmentation_input.value() is None
    assert widget.segmentation_input.placeholderText() == "Choose a labels element"
    assert widget.image_input.value() is None
    assert widget.image_input.isEnabled() is False
    assert "shared_labels" in widget.segmentation_note_label.text()
    assert "global" in widget.segmentation_note_label.text()
    assert widget.selected_segmentation_name is None
    assert widget._remembered_card_selection_by_coordinate_system["aligned"].label_identity is None
    assert widget._remembered_card_selection_by_coordinate_system["aligned"].image_identity is None


def test_feature_extraction_widget_channel_list_says_to_choose_an_image_first(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    assert widget.selected_image_name is None
    assert widget.selected_extraction_channel_names is None
    assert widget.selected_extraction_channel_indices is None
    assert not widget.channel_list.isHidden()
    assert widget.channel_list.choices() == ()
    assert widget.channel_list.search_field.placeholderText() == "Choose an image first"


def test_feature_extraction_widget_offers_the_image_channels_with_none_added(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    choose(widget.image_input, "blobs_image")

    assert widget.channel_list.choices() == ("0", "1", "2")
    assert widget.channel_list.values() == ()
    assert widget.selected_extraction_channel_names == ()
    assert widget.selected_extraction_channel_indices == ()
    assert widget.channel_list.search_field.placeholderText() == "Search and add channels"

    add_channel(widget, "2")

    assert widget.selected_extraction_channel_names == ("2",)
    assert widget.selected_extraction_channel_indices == (2,)

    # Without an image, the list offers nothing and says why.
    choose(widget.image_input, "No image")

    assert widget.selected_extraction_channel_names is None
    assert widget.channel_list.search_field.placeholderText() == "Choose an image first"


def test_feature_extraction_widget_blocks_intensity_features_without_added_channels(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_intensity_feature(widget, "mean")
    choose_choice(widget.image_input, 1)
    widget.output_key_line_edit.setText("features")

    # No channels are added by default, so intensity feature extraction is blocked:
    # the status card says so, as the next step of the extraction target.
    assert widget.selected_extraction_channel_names == ()
    assert widget.calculate_button.isEnabled() is False
    status_text = unescape(widget.status_card.text())
    assert "Batch Incomplete" in status_text
    assert "global: add at least one channel" in status_text
    assert f"color: {STATUS_CARD_PALETTE['info']['text']}" in widget.status_card.styleSheet()

    # Adding a channel unblocks calculation, and the card says the batch is ready.
    add_channel(widget, "0")

    assert widget.selected_extraction_channel_names == ("0",)
    assert widget.calculate_button.isEnabled() is True
    assert "Batch Ready" in widget.status_card.text()


def test_feature_extraction_widget_raises_when_selected_image_has_no_channel_axis(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    choose_choice(widget.image_input, 1)

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_image_channel_names_from_sdata",
        lambda sdata, image_name: [],
    )

    with pytest.raises(
        ValueError,
        match="does not expose channel names, but feature extraction expects images with an explicit channel axis",
    ):
        widget._resolve_batch_channel_state()


def test_feature_extraction_widget_keeps_the_channel_list_for_an_incompatible_later_image(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={"aligned": ["labels_aligned"], "global": ["labels_global"]},
        images_by_labels={"labels_aligned": ["image_aligned"], "labels_global": ["image_global"]},
        channels_by_image={"image_aligned": ["0", "1", "2"], "image_global": ["0", "2"]},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")

    assert widget.selected_image_name == "image_aligned"

    add_channel(widget, "0")
    add_channel(widget, "2")

    assert widget.selected_extraction_channel_names == ("0", "2")

    add_coordinate_system(widget, "global")

    assert widget.selected_image_name == "image_global"
    assert widget.selected_extraction_channel_names == ("0", "2")
    assert widget.channel_list.choices() == ("0", "1", "2")
    # Without intensity features the images are not used, so their channel names are no problem yet.
    title, kind, _lines, _tooltip = _shown_status_card(widget)
    assert (title, kind) == ("Choose Features", "info")

    add_intensity_feature(widget, "mean")

    title, kind, lines, _tooltip = _shown_status_card(widget)
    assert (title, kind, lines) == ("Batch Incomplete", "warning", ("global: channel names do not match",))
    assert 'The image in "global" has other channel names than the one in "aligned".' in _tooltip_text(
        widget.calculate_button
    )


@pytest.mark.parametrize(
    ("mismatched", "duplicate_channels", "expected_text"),
    [
        ((), (), None),
        (("b",), (), 'The image in "b" has other channel names than the one in "a".'),
        (
            (),
            ("a", "b"),
            'The images in "a", "b" have duplicate channel names. '
            'Rename them with "sdata.set_channel_names(...)", or choose another image.',
        ),
        (
            ("b",),
            ("c",),
            'The image in "b" has other channel names than the one in "a". '
            'The image in "c" has duplicate channel names. '
            'Rename them with "sdata.set_channel_names(...)", or choose another image.',
        ),
        (
            ("b", "c", "d", "e", "f", "g", "h"),
            (),
            'The images in "b", "c", "d", "e", "f" and 2 more have other channel names than the one in "a".',
        ),
    ],
    ids=["none", "other channel names", "duplicate channel names", "both", "five, then the count"],
)
def test_feature_extraction_batch_channel_state_names_the_images_the_channel_list_cannot_use(
    mismatched: tuple[str, ...],
    duplicate_channels: tuple[str, ...],
    expected_text: str | None,
) -> None:
    state = feature_extraction_widget_module._FeatureExtractionBatchChannelState(
        reference_coordinate_system="a",
        channel_names=("0", "1"),
        mismatched_coordinate_systems=mismatched,
        duplicate_channel_coordinate_systems=duplicate_channels,
    )

    assert state.error_text == expected_text
    assert state.incompatible_coordinate_systems == {*mismatched, *duplicate_channels}


@pytest.mark.parametrize(
    ("reference_coordinate_system", "channel_names", "mismatched", "match"),
    [
        ("a", (), (), "exactly when there is a reference"),
        (None, ("0", "1"), (), "exactly when there is a reference"),
        (None, (), ("b",), "need the reference image"),
    ],
    ids=["reference without channel names", "channel names without reference", "other names without reference"],
)
def test_feature_extraction_batch_channel_state_refuses_a_state_without_its_reference(
    reference_coordinate_system: str | None,
    channel_names: tuple[str, ...],
    mismatched: tuple[str, ...],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        feature_extraction_widget_module._FeatureExtractionBatchChannelState(
            reference_coordinate_system=reference_coordinate_system,
            channel_names=channel_names,
            mismatched_coordinate_systems=mismatched,
            duplicate_channel_coordinate_systems=(),
        )


def _make_channel_memory_sdata() -> SpatialData:
    """One coordinate system with one labels element and three images that fit it, each with other channels."""
    return _make_sdata(
        labels_by_coordinate_system={"global": ["labels"]},
        images_by_labels={"labels": ["image_abc", "image_abcd", "image_xy"]},
        channels_by_image={"image_abc": ["a", "b", "c"], "image_abcd": ["a", "b", "c", "d"], "image_xy": ["x", "y"]},
    )


def _choose_image(widget: FeatureExtractionWidget, image_name: str) -> None:
    choose(widget.image_input, image_name)


def _remove_channel(widget: FeatureExtractionWidget, channel_name: str) -> None:
    widget.channel_list.row_for(channel_name).remove_button.click()


def _remove_all_channels(widget: FeatureExtractionWidget, _argument: None) -> None:
    widget.channel_list.remove_all_button.click()


def _load_another_sdata(widget: FeatureExtractionWidget, _argument: None) -> None:
    # As after the user's Proceed on replacing the loaded SpatialData.
    widget.app_state.set_sdata(_make_channel_memory_sdata(), discard_current=True)


def test_feature_extraction_widget_channel_list_remembers_the_added_channels(qtbot) -> None:
    """The rows the channel list shows after each user action, and the rule that makes them so."""
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(_make_channel_memory_sdata()))
    qtbot.addWidget(widget)
    steps = [
        # action                    argument      rows afterwards  rule
        (add_coordinate_system,     "global",     (),              "three images fit, so none is filled in"),
        (_choose_image,             "image_abc",  (),              "none at first"),
        (add_channel,               "a",          ("a",),          ""),
        (add_channel,               "c",          ("a", "c"),      ""),
        (_choose_image,             "image_abcd", ("a", "c"),      "the new image has them all"),
        (_choose_image,             "image_xy",   (),              "none fit the new image ..."),
        (_choose_image,             "image_abc",  ("a", "c"),      "... and none are lost"),
        (_choose_image,             "image_xy",   (),              ""),
        (add_channel,               "y",          ("y",),          ""),
        (_choose_image,             "image_abcd", ("a", "c"),      "the channels added last with these channels, also when kept, not added"),
        (_remove_channel,           "c",          ("a",),          ""),
        (_choose_image,             "image_abc",  ("a",),          "the channels added last win over those of this image"),
        (_remove_all_channels,      None,         (),              ""),
        (_choose_image,             "image_xy",   ("y",),          "no channels added is not carried to another image"),
        (remove_coordinate_system,  "global",     (),              "without an image, nothing to offer"),
        (add_coordinate_system,     "global",     ("y",),          "the card gets its image back, and the channels with it"),
        (_load_another_sdata,       None,         (),              ""),
        (add_coordinate_system,     "global",     (),              ""),
        (_choose_image,             "image_xy",   (),              "another SpatialData forgets the added channels"),
    ]  # fmt: skip

    for number, (action, argument, expected_rows, rule) in enumerate(steps, start=1):
        action(widget, argument)

        shown_rows = tuple(row.value for row in widget.channel_list.rows)
        assert shown_rows == expected_rows, f"step {number}, {action.__name__}({argument!r}): {rule}"


def test_feature_extraction_widget_surfaces_duplicate_channel_names_as_batch_error_for_intensity_features(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    # An image that fits "blobs_labels", with two channels of the same name.
    sdata_blobs["duplicate_channels_image"] = Image2DModel.parse(
        np.zeros((2, *sdata_blobs["blobs_labels"].shape)), dims=("c", "y", "x"), c_coords=["dup", "dup"]
    )
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    bind_batch_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_bind_batch(*args, **kwargs):
        bind_batch_calls.append((args, kwargs))
        return True

    widget._feature_extraction_controller.bind_batch = fake_bind_batch  # type: ignore[method-assign]

    add_coordinate_system(widget, "global")
    choose(widget.segmentation_input, "blobs_labels")
    choose(widget.image_input, "duplicate_channels_image")
    add_intensity_feature(widget, "mean")

    duplicate_channel_names_text = (
        'The image in "global" has duplicate channel names. '
        'Rename them with "sdata.set_channel_names(...)", or choose another image.'
    )
    assert widget.selected_image_name == "duplicate_channels_image"
    assert widget.channel_list.choices() == ()
    # The empty list says why it has no channels to offer.
    assert widget.channel_list.search_field.placeholderText() == "Duplicate channel names"
    assert duplicate_channel_names_text in _tooltip_text(widget.calculate_button)
    status_text = unescape(widget.status_card.text())
    assert "Batch Incomplete" in status_text
    assert "global: duplicate channel names" in status_text
    assert f"color: {STATUS_CARD_PALETTE['warning']['text']}" in widget.status_card.styleSheet()
    assert bind_batch_calls
    args, kwargs = bind_batch_calls[-1]
    assert args == (sdata_blobs, (), "table", ("mean",), "features")
    assert kwargs == {"create_table": False}


def test_feature_extraction_widget_channel_selection_is_independent_from_viewer_overlay_state(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    feature_widget = FeatureExtractionWidget(viewer)
    viewer_widget = ViewerWidget(viewer)

    qtbot.addWidget(feature_widget)
    qtbot.addWidget(viewer_widget)

    add_coordinate_system(feature_widget, "global")
    select_segmentation(feature_widget, "global", 0)
    choose_choice(feature_widget.image_input, 1)
    add_channel(feature_widget, "1")
    add_channel(feature_widget, "2")

    assert feature_widget.selected_extraction_channel_indices == (1, 2)

    image_card = next(card for card in viewer_widget.image_cards if card.image_name == "blobs_image")
    image_card.overlay_toggle.setChecked(True)
    image_card.channel_search_input.setText("0")
    image_card.channel_search_input.returnPressed.emit()

    assert image_card.loaded_overlay_channel_indices == (0,)
    assert feature_widget.selected_extraction_channel_indices == (1, 2)


def test_feature_extraction_widget_reports_per_card_batch_ready_status_for_valid_batch(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_morphology_feature(widget, "area")

    status_text = unescape(widget.status_card.text())
    assert "Batch Ready" in status_text
    assert "Ready to calculate." in status_text
    assert "global: blobs_labels (no image)" in status_text
    assert widget.status_card.toolTip() == ""


def test_feature_extraction_widget_reports_one_line_per_checked_card_in_batch_ready_status(qtbot) -> None:
    sdata = _make_sdata(
        labels_by_coordinate_system={"aligned": ["labels_aligned"], "global": ["labels_global"]},
        images_by_labels={"labels_aligned": ["image_aligned"], "labels_global": ["image_global"]},
        tables={"table": ["labels_aligned", "labels_global"]},
    )
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)

    # Each coordinate system has one labels element, and it one image, so the cards fill them in.
    add_coordinate_system(widget, "aligned")
    add_coordinate_system(widget, "global")
    add_morphology_feature(widget, "area")

    status_text = unescape(widget.status_card.text())
    assert "Batch Ready" in status_text
    assert "aligned: labels_aligned and image_aligned" in status_text
    assert "global: labels_global and image_global" in status_text
    assert widget.status_card.toolTip() == ""


def test_feature_extraction_widget_selects_create_table_when_selected_segmentation_has_no_linked_table(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    choose_choice(widget.segmentation_input, 1)

    assert widget.selected_segmentation_name == "blobs_multiscale_labels"
    assert len(widget.image_input.choices()) == 3
    assert widget.selected_image_name is None
    assert widget.table_input.choices() == ("Create table...",)
    assert widget.table_input.value() == "Create table..."
    assert widget.table_input.isEnabled() is True
    assert widget.selected_table_mode == "create"
    assert widget.selected_table_name is None
    assert widget.selected_new_table_name == "features_table"
    assert not widget.new_table_name_line_edit.isHidden()
    assert widget.selected_coordinate_system == "global"
    add_morphology_feature(widget, "area")
    status_text = unescape(widget.status_card.text())
    assert "Batch Ready" in status_text
    assert 'Ready to create table "features_table" and calculate.' in status_text
    assert "global: blobs_multiscale_labels (no image)" in status_text
    tooltip = unescape(widget.status_card.toolTip()).replace("&#8203;", "").replace("\u200b", "")
    assert tooltip == ""


def test_feature_extraction_widget_suggests_uuid_table_name_when_default_exists(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    sdata_blobs.tables["features_table"] = sdata_blobs.tables["table"].copy()
    monkeypatch.setattr(feature_extraction_widget_module.uuid, "uuid4", lambda: "abc-123")
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    choose_choice(widget.segmentation_input, 1)

    assert widget.selected_table_mode == "create"
    assert widget.selected_new_table_name == "features_table_abc-123"
    assert widget.new_table_name_line_edit.text() == "features_table_abc-123"


def test_feature_extraction_widget_preserves_typed_create_table_name_when_toggling_modes(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)

    assert widget.table_input.choices() == ("table", "Create table...")
    choose(widget.table_input, "Create table...")
    widget.new_table_name_line_edit.setText("custom_features")

    assert widget.selected_table_mode == "create"
    assert widget.selected_table_name is None
    assert widget.selected_new_table_name == "custom_features"
    assert not widget.new_table_name_line_edit.isHidden()

    choose(widget.table_input, "table")

    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "table"
    assert widget.selected_new_table_name is None
    assert widget.new_table_name_line_edit.isHidden()
    assert widget.new_table_name_line_edit.text() == "custom_features"

    choose(widget.table_input, "Create table...")

    assert widget.selected_table_mode == "create"
    assert widget.selected_new_table_name == "custom_features"
    assert widget.new_table_name_line_edit.text() == "custom_features"


def test_feature_extraction_widget_binds_create_table_mode_into_controller(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    bind_batch_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_bind_batch(*args, **kwargs):
        bind_batch_calls.append((args, kwargs))
        return True

    widget._feature_extraction_controller.bind_batch = fake_bind_batch  # type: ignore[method-assign]

    add_coordinate_system(widget, "global")
    choose_choice(widget.segmentation_input, 1)
    add_morphology_feature(widget, "area")

    assert widget.selected_table_mode == "create"
    assert bind_batch_calls
    args, kwargs = bind_batch_calls[-1]
    assert args == (
        sdata_blobs,
        (
            FeatureExtractionTriplet(
                coordinate_system="global",
                labels_name="blobs_multiscale_labels",
                image_name=None,
                channels=None,
            ),
        ),
        "features_table",
        ("area",),
        "features",
    )
    assert kwargs == {"create_table": True}


def test_feature_extraction_widget_create_table_binding_matches_expected_controller_state(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    choose_choice(widget.segmentation_input, 1)
    add_morphology_feature(widget, "area")

    expected_state = FeatureExtractionBindingState(
        sdata=sdata_blobs,
        triplets=(
            FeatureExtractionTriplet(
                coordinate_system="global",
                labels_name="blobs_multiscale_labels",
                image_name=None,
                channels=None,
            ),
        ),
        table_name="features_table",
        create_table=True,
        feature_names=("area",),
        feature_key="features",
    )

    assert widget._expected_controller_binding_state() == expected_state
    assert widget._feature_extraction_controller.binding_state == expected_state
    assert widget.calculate_button.isEnabled() is True
    assert widget.calculate_button.toolTip() == ""
    status_text = unescape(widget.status_card.text())
    assert "Batch Ready" in status_text
    assert 'Ready to create table "features_table" and calculate.' in status_text


def test_feature_extraction_widget_blocks_create_table_mode_for_missing_or_invalid_table_name(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    choose_choice(widget.segmentation_input, 1)
    add_morphology_feature(widget, "area")

    widget.new_table_name_line_edit.clear()

    assert widget.selected_table_mode == "create"
    assert widget.selected_new_table_name is None
    assert widget.calculate_button.isEnabled() is False
    assert "Table Not Ready" in widget.status_card.text()
    assert "Enter a new table name." in widget.status_card.text()
    # An empty name is the next step, so the card is blue.
    assert f"color: {STATUS_CARD_PALETTE['info']['text']}" in widget.status_card.styleSheet()
    assert "Enter a new table name." in unescape(widget.calculate_button.toolTip())
    assert widget._feature_extraction_controller.binding_state.triplets == ()

    widget.new_table_name_line_edit.setText("bad name")

    assert widget.calculate_button.isEnabled() is False
    assert "Choose a valid table name." in widget.status_card.text()
    # An invalid name is a problem, so the card is amber.
    assert f"color: {STATUS_CARD_PALETTE['warning']['text']}" in widget.status_card.styleSheet()
    assert "Choose a valid table name." in unescape(widget.calculate_button.toolTip())
    assert widget._feature_extraction_controller.binding_state.triplets == ()


def test_feature_extraction_widget_blocks_create_table_mode_for_table_name_collision(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    choose_choice(widget.segmentation_input, 1)
    add_morphology_feature(widget, "area")
    widget.new_table_name_line_edit.setText("table")

    assert widget.selected_table_mode == "create"
    assert widget.calculate_button.isEnabled() is False
    assert "Table Not Ready" in widget.status_card.text()
    assert 'Table "table" already exists. Choose a different table name.' in widget.status_card.text()
    assert 'Table "table" already exists. Choose a different table name.' in unescape(widget.calculate_button.toolTip())
    assert widget._feature_extraction_controller.binding_state.triplets == ()

    widget.new_table_name_line_edit.setText("TABLE")

    assert widget.calculate_button.isEnabled() is False
    assert "Table Not Ready" in widget.status_card.text()
    assert 'Table "TABLE" already exists. Choose a different table name.' in widget.status_card.text()
    assert 'Table "TABLE" already exists. Choose a different table name.' in unescape(widget.calculate_button.toolTip())
    assert widget._feature_extraction_controller.binding_state.triplets == ()


def test_feature_extraction_widget_uses_batch_table_error_as_status_tooltip(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    # Two rows of "blobs_labels" with the same instance id, which the table validation refuses.
    obs = sdata_blobs["table"].obs
    obs.loc[obs.index[1], "instance_id"] = obs["instance_id"].iloc[0]
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    choose(widget.segmentation_input, "blobs_labels")
    add_morphology_feature(widget, "area")

    tooltip = unescape(widget.status_card.toolTip()).replace("&#8203;", "").replace("\u200b", "")
    assert "Table Not Ready" in widget.status_card.text()
    assert "global: blobs_labels (no image)" in tooltip
    assert "duplicate values within that region" in tooltip


def test_feature_extraction_widget_offers_the_features_with_none_added(qtbot) -> None:
    widget = FeatureExtractionWidget()

    qtbot.addWidget(widget)

    scroll_area = widget.findChild(QScrollArea, "feature_extraction_scroll_area")
    assert scroll_area is not None
    # The page keeps one width whether or not it scrolls.
    assert scroll_area.findChild(_ScrollBarSpaceReserver) is not None
    assert scroll_area.widgetResizable()
    assert widget.calculate_button.styleSheet() == MAIN_ACTION_BUTTON_STYLESHEET
    assert widget.intensity_feature_list.choices() == ("sum", "mean", "var", "min", "max", "kurtosis", "skew")
    assert widget.morphology_feature_list.choices() == (
        "area",
        "eccentricity",
        "major_axis_length",
        "minor_axis_length",
        "perimeter",
        "convex_area",
        "equivalent_diameter",
        "major_minor_axis_ratio",
        "perim_square_over_area",
        "major_axis_equiv_diam_ratio",
        "convex_hull_resid",
        "centroid_dif",
    )
    assert widget.intensity_feature_list.values() == ()
    assert widget.morphology_feature_list.values() == ()
    assert widget.intensity_feature_list.search_field.placeholderText() == "Search and add intensity features"
    assert widget.morphology_feature_list.search_field.placeholderText() == "Search and add morphology features"
    assert widget.selected_feature_names == ()
    assert widget.findChild(QCheckBox, "feature_extraction_overwrite_feature_key_checkbox") is None


def test_feature_extraction_widget_has_features_and_output_sections_then_one_status_card_above_calculate(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata_blobs))
    qtbot.addWidget(widget)
    widget.resize(WIDGET_MIN_WIDTH, 1600)
    with qtbot.waitExposed(widget):
        widget.show()
    add_coordinate_system(widget, "global")

    def top(target: QWidget) -> int:
        return target.mapTo(widget.scroll_content, QPoint(0, 0)).y()

    def x(target: QWidget) -> int:
        return target.mapTo(widget.scroll_content, QPoint(0, 0)).x()

    from_top_to_bottom = [
        widget.coordinate_system_list.search_field,
        widget.triplet_card,
        widget.features_section_heading,
        widget.channel_list.search_field,
        widget.intensity_feature_list.search_field,
        widget.morphology_feature_list.search_field,
        widget.output_section_heading,
        widget.table_input,
        widget.output_key_line_edit,
        widget.status_card,
        widget.calculate_button,
    ]
    tops = [top(target) for target in from_top_to_bottom]

    assert widget.features_section_heading.text() == "Features"
    assert widget.output_section_heading.text() == "Output"
    assert tops == sorted(tops)
    assert len(set(tops)) == len(tops)
    # One status card, just above Calculate.
    content_layout = widget.scroll_content.layout()
    assert content_layout.indexOf(widget.status_card) + 1 == content_layout.indexOf(widget.calculate_action_row)
    # The fields of the form above the card and of the form below it start at one x.
    fields = [
        widget.coordinate_system_list.search_field,
        widget.channel_list.search_field,
        widget.intensity_feature_list.search_field,
        widget.morphology_feature_list.search_field,
        widget.table_input,
        widget.output_key_line_edit,
    ]
    assert len({x(field) for field in fields}) == 1
    # The card's fields start at that x plus the card's inset, by which its labels are shifted too.
    outer_label = next(
        form.labelForField(widget.table_input)
        for form in widget.scroll_content.findChildren(QFormLayout)
        if form.labelForField(widget.table_input) is not None
    )
    card_label = widget.triplet_card_form.labelForField(widget.segmentation_input)
    card_inset = x(card_label) - x(outer_label)
    assert card_inset > 0
    assert x(widget.segmentation_input) == x(widget.image_input) == x(widget.table_input) + card_inset


def _shown_status_card(widget: FeatureExtractionWidget) -> tuple[str, str, tuple[str, ...], str]:
    """Return what the status card shows: its title, its kind (by its colour), its lines, and its tooltip."""
    spans = re.findall(r"<span[^>]*>(.*?)</span>", widget.status_card.text())
    title, *lines = (unescape(span).replace("\u200b", "") for span in spans)
    style_sheet = widget.status_card.styleSheet()
    (kind,) = (kind for kind, palette in STATUS_CARD_PALETTE.items() if f"; color: {palette['text']};" in style_sheet)
    return title, kind, tuple(lines), _tooltip_text(widget.status_card)


def _where_the_card_names_the_target(lines: tuple[str, ...], tooltip: str) -> str:
    """Return where the card names the extraction target of "global": under its message, in its tooltip, or nowhere."""
    target = "global: blobs_labels"
    if any(line.startswith(target) for line in lines[1:]):
        return "card"
    if target in tooltip:
        return "tooltip"
    return ""


def _choose_labels(widget: FeatureExtractionWidget, labels_name: str) -> None:
    choose(widget.segmentation_input, labels_name)


def _remove_all_intensity_features(widget: FeatureExtractionWidget, _argument: None) -> None:
    widget.intensity_feature_list.remove_all_button.click()


def _choose_table(widget: FeatureExtractionWidget, table_choice: str) -> None:
    choose(widget.table_input, table_choice)


def _set_new_table_name(widget: FeatureExtractionWidget, table_name: str) -> None:
    widget.new_table_name_line_edit.setText(table_name)


def _set_feature_key(widget: FeatureExtractionWidget, feature_key: str) -> None:
    widget.output_key_line_edit.setText(feature_key)


def _click_calculate(widget: FeatureExtractionWidget, _argument: None) -> None:
    widget.calculate_button.click()


def test_feature_extraction_widget_status_card_says_the_first_thing_left_to_do(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    """The status card after each user action: the first thing left to do, in the order of the form.

    That order is the SpatialData, the coordinate systems, the extraction
    targets, the features, the table, and the feature matrix key. Then the card
    says "Table Busy" while Calculate waits for another job that writes the
    table, unless the controller finds a problem first. Otherwise it shows the
    controller's message: a success in the one green card, which names the
    extraction targets under the message; other cards name them in their
    tooltip.
    """
    viewer = DummyViewer()
    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)
    worker = _DeferredWorker()
    widget._feature_extraction_controller._create_feature_extraction_worker = lambda _job: worker  # type: ignore[method-assign]

    def load_blobs(widget: FeatureExtractionWidget, _argument: None) -> None:
        widget.app_state.set_sdata(sdata_blobs)

    def finish_calculation(widget: FeatureExtractionWidget, _argument: None) -> None:
        # Stands in for harpy, which has written the matrix when the worker returns.
        worker.returned.emit(
            FeatureExtractionResult(
                job_id=1,
                labels_names=("blobs_labels",),
                table_name="table",
                feature_key="features",
                regions=("blobs_labels",),
            )
        )
        worker.finished.emit()

    other_jobs: list[TableBusyMark] = []

    def start_other_job(widget: FeatureExtractionWidget, _argument: None) -> None:
        # Stands in for the job of another widget, such as the centers calculation of Spatial Query.
        reason = "Annotation is still writing canonical centers."
        other_jobs.append(widget.app_state.mark_table_busy(sdata_blobs, "table", reason=reason))

    def finish_other_job(widget: FeatureExtractionWidget, _argument: None) -> None:
        widget.app_state.release_table_busy(other_jobs.pop())

    steps = [
        # action                          argument           title                         kind       message starts with                                          targets    rule
        (load_blobs,                      None,              "Choose Coordinate Systems",  "info",    "Choose one or more coordinate systems",                     "",        "the SpatialData first, then the coordinate systems"),
        (add_coordinate_system,           "global",          "Batch Incomplete",           "info",    "global: choose a labels element",                           "",        "then the extraction targets"),
        (_choose_labels,                  "blobs_labels",    "Choose Features",            "info",    "Add at least one intensity or morphology feature",          "tooltip", "then the features"),
        (add_intensity_feature,           "mean",            "Batch Incomplete",           "info",    "global: choose an image",                                   "",        "intensity features need an image in every extraction target ..."),
        (_choose_image,                   "blobs_image",     "Batch Incomplete",           "info",    "global: add at least one channel",                          "",        "... and a channel"),
        (add_channel,                     "0",               "Batch Ready",                "success", "Ready to calculate.",                                       "card",    "all complete: the controller's success, in one green card"),
        (_set_feature_key,                "",                "Enter a Feature Matrix Key", "info",    "Enter the key",                                             "tooltip", ""),
        (_choose_table,                   "Create table...", "Enter a Feature Matrix Key", "info",    "Enter the key",                                             "tooltip", "the suggested new table name is valid"),
        (_set_new_table_name,             "",                "Table Not Ready",            "info",    "Enter a new table name.",                                   "tooltip", "the table comes before the feature matrix key; an empty name is a next step ..."),
        (_set_new_table_name,             "bad name",        "Table Not Ready",            "warning", "Choose a valid table name.",                                "tooltip", "... and an invalid name a problem"),
        (_remove_all_intensity_features,  None,              "Choose Features",            "info",    "Add at least one intensity or morphology feature",          "tooltip", "the features come before the table"),
        (add_morphology_feature,          "area",            "Table Not Ready",            "warning", "Choose a valid table name.",                                "tooltip", ""),
        (_choose_table,                   "table",           "Enter a Feature Matrix Key", "info",    "Enter the key",                                             "tooltip", ""),
        (_set_feature_key,                "features tst",    "Feature Extraction Warning", "warning", "Choose a valid feature matrix key.",                        "tooltip", "another controller message names the targets in the tooltip"),
        (_set_feature_key,                "features",        "Batch Ready",                "success", "Ready to calculate.",                                       "card",    ""),
        (start_other_job,                 None,              "Table Busy",                 "info",    'Table "table" is busy: Annotation is still writing',       "tooltip", "once all is complete, a wait for another job that writes the table ..."),
        (_set_feature_key,                "features tst",    "Feature Extraction Warning", "warning", "Choose a valid feature matrix key.",                        "tooltip", "... comes after a problem the controller finds"),
        (_set_feature_key,                "features",        "Table Busy",                 "info",    'Table "table" is busy: Annotation is still writing',       "tooltip", ""),
        (finish_other_job,                None,              "Batch Ready",                "success", "Ready to calculate.",                                       "card",    "the wait is over"),
        (_click_calculate,                None,              "Feature Extraction",         "info",    'Calculating "features" for labels element "blobs_labels".', "tooltip", "its own job keeps the table busy too, but says what it does"),
        (finish_calculation,              None,              "Batch Ready",                "success", 'Wrote "features" into table "table"',                       "card",    "the result of a calculation"),
        (remove_coordinate_system,        "global",          "Choose Coordinate Systems",  "info",    "Choose one or more coordinate systems",                     "",        ""),
    ]  # fmt: skip

    title, kind, _lines, _tooltip = _shown_status_card(widget)
    assert (title, kind) == ("No SpatialData Loaded", "info"), "on first open, without SpatialData"

    for number, step in enumerate(steps, start=1):
        action, argument, expected_title, expected_kind, expected_message, expected_targets, rule = step
        action(widget, argument)

        title, kind, lines, tooltip = _shown_status_card(widget)
        failure = f"step {number}, {action.__name__}({argument!r}): {rule}"
        assert (title, kind) == (expected_title, expected_kind), failure
        assert lines[0].startswith(expected_message), failure
        assert _where_the_card_names_the_target(lines, tooltip) == expected_targets, failure


def test_feature_extraction_widget_reads_back_feature_selection_and_output_key(qtbot) -> None:
    widget = FeatureExtractionWidget()

    qtbot.addWidget(widget)

    # Added out of order: the features keep the order of their lists, intensity first.
    add_morphology_feature(widget, "area")
    add_intensity_feature(widget, "var")
    add_intensity_feature(widget, "mean")
    widget.output_key_line_edit.setText("object_features")

    assert widget.selected_feature_names == ("mean", "var", "area")
    assert widget.selected_feature_key == "object_features"
    assert widget.overwrite_feature_key is False


def test_feature_extraction_widget_rebinds_controller_when_inputs_change(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    bind_batch_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_bind_batch(*args, **kwargs):
        bind_batch_calls.append((args, kwargs))
        return True

    widget._feature_extraction_controller.bind_batch = fake_bind_batch  # type: ignore[method-assign]

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("features")

    assert bind_batch_calls
    args, kwargs = bind_batch_calls[-1]
    assert args == (
        sdata_blobs,
        (
            FeatureExtractionTriplet(
                coordinate_system="global",
                labels_name="blobs_labels",
                image_name=None,
                channels=None,
            ),
        ),
        "table",
        ("area",),
        "features",
    )
    assert kwargs == {"create_table": False}


def test_feature_extraction_widget_binds_selected_channels_into_controller(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    bind_batch_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_bind_batch(*args, **kwargs):
        bind_batch_calls.append((args, kwargs))
        return True

    widget._feature_extraction_controller.bind_batch = fake_bind_batch  # type: ignore[method-assign]

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_intensity_feature(widget, "mean")
    choose_choice(widget.image_input, 1)
    add_channel(widget, "0")
    add_channel(widget, "2")

    assert bind_batch_calls
    args, kwargs = bind_batch_calls[-1]
    assert args == (
        sdata_blobs,
        (
            FeatureExtractionTriplet(
                coordinate_system="global",
                labels_name="blobs_labels",
                image_name="blobs_image",
                channels=("0", "2"),
            ),
        ),
        "table",
        ("mean",),
        "features",
    )
    assert kwargs == {"create_table": False}


def test_feature_extraction_widget_enables_calculate_for_valid_morphology_batch(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("features")

    assert widget.calculate_button.isEnabled() is True
    assert widget.calculate_button.toolTip() == ""
    # One green card: the batch is ready, and the controller says so first.
    status_text = unescape(widget.status_card.text())
    assert "Batch Ready" in status_text
    assert "Ready to calculate." in status_text
    assert f"color: {STATUS_CARD_PALETTE['success']['text']}" in widget.status_card.styleSheet()


def test_feature_extraction_widget_blocks_spatialdata_invalid_feature_key(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("features tst")

    assert widget.calculate_button.isEnabled() is False
    tooltip = unescape(widget.calculate_button.toolTip())
    assert "choose a valid feature matrix key" in tooltip
    assert "alphanumeric characters, underscores, dots and hyphens" in tooltip
    status_text = unescape(widget.status_card.text())
    assert "Feature Extraction Warning" in status_text
    assert "Choose a valid feature matrix key" in status_text


def test_feature_extraction_widget_keeps_calculate_disabled_for_intensity_features_without_image(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_intensity_feature(widget, "mean")
    widget.output_key_line_edit.setText("features")

    assert widget.calculate_button.isEnabled() is False
    assert "choose an image for every extraction target" in unescape(widget.calculate_button.toolTip()).lower()
    status_text = unescape(widget.status_card.text())
    assert "Batch Incomplete" in status_text
    assert "global: choose an image" in status_text


def test_feature_extraction_widget_blocks_when_no_coordinate_system_is_checked(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("features")
    assert widget.coordinate_system_list.values() == ()
    widget._bind_current_selection()

    assert widget.selected_coordinate_system is None
    assert "Choose Coordinate Systems" in widget.status_card.text()
    assert widget.calculate_button.isEnabled() is False
    assert "choose one or more coordinate systems" in unescape(widget.calculate_button.toolTip()).lower()


def test_feature_extraction_widget_does_not_launch_controller_while_calculation_is_disabled(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("features")

    calls: list[bool | None] = []

    def fake_calculate(*, overwrite_feature_key: bool | None = None) -> bool:
        calls.append(overwrite_feature_key)
        return True

    widget._feature_extraction_controller.calculate = fake_calculate  # type: ignore[method-assign]

    widget.calculate_button.click()

    assert calls == []


def test_feature_extraction_widget_does_not_launch_non_overwrite_run_while_calculation_is_disabled(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("new_features")

    overwrite_calls: list[bool | None] = []

    def fake_calculate(*, overwrite_feature_key: bool | None = None) -> bool:
        overwrite_calls.append(overwrite_feature_key)
        return True

    widget._feature_extraction_controller.calculate = fake_calculate  # type: ignore[method-assign]

    widget.calculate_button.click()

    assert overwrite_calls == []


def test_feature_extraction_widget_does_not_prompt_before_overwriting_while_calculation_is_disabled(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("existing_features")
    sdata_blobs.tables["table"].obsm["existing_features"] = np.zeros((sdata_blobs.tables["table"].n_obs, 1))

    recorder = _record_launches(widget)

    widget.calculate_button.click()

    assert recorder.dialogs == []
    assert recorder.launches == []


def test_feature_extraction_widget_does_not_prompt_for_existing_feature_key_in_create_table_mode(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    choose_choice(widget.segmentation_input, 1)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("existing_features")
    sdata_blobs.tables["table"].obsm["existing_features"] = np.zeros((sdata_blobs.tables["table"].n_obs, 1))

    recorder = _record_launches(widget)

    assert widget.selected_table_mode == "create"
    assert widget.calculate_button.isEnabled() is True

    widget.calculate_button.click()

    # A new table has no existing entry to check: no dialog, no confirmed kind.
    assert recorder.dialogs == []
    assert recorder.launches == [{}]


class _LaunchRecorder:
    """Record the dialogs a Calculate click shows and the launches it requests."""

    def __init__(self, widget: FeatureExtractionWidget, *, confirm: bool) -> None:
        self.dialogs: list[tuple[str, tuple[object, ...]]] = []
        self.launches: list[dict[str, object]] = []
        self.dirty_snapshots: list[object] = []
        self._confirm = confirm
        widget._confirm_regional_update = self._regional  # type: ignore[method-assign]
        widget._confirm_full_replacement = self._full  # type: ignore[method-assign]
        widget._feature_extraction_controller.calculate = self._calculate  # type: ignore[method-assign]

    def _regional(self, *args: object) -> bool:
        self.dialogs.append(("regional", args))
        return self._confirm

    def _full(self, *args: object) -> bool:
        self.dialogs.append(("full", args))
        return self._confirm

    def _calculate(self, **kwargs: object) -> bool:
        self.dirty_snapshots.append(kwargs.pop("dirty_snapshot", None))
        self.launches.append(kwargs)
        return True


def _record_launches(widget: FeatureExtractionWidget, *, confirm: bool = True) -> _LaunchRecorder:
    return _LaunchRecorder(widget, confirm=confirm)


def _ready_widget(qtbot, sdata: SpatialData, feature_key: str) -> FeatureExtractionWidget:
    widget = FeatureExtractionWidget(make_viewer_with_shared_sdata(sdata))
    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText(feature_key)
    assert widget.selected_table_name == "table"
    assert widget.calculate_button.isEnabled() is True
    return widget


def test_feature_extraction_widget_disables_calculate_while_another_job_keeps_the_table_busy(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    widget = _ready_widget(qtbot, sdata_blobs, "features_new")
    app_state = widget._app_state

    other_job = app_state.mark_table_busy(
        sdata_blobs,
        "table",
        reason="Annotation is still writing canonical centers.",
    )

    assert widget.calculate_button.isEnabled() is False
    assert 'Table "table" is busy: Annotation is still writing canonical centers.' in _tooltip_text(
        widget.calculate_button
    )

    app_state.release_table_busy(other_job)

    assert widget.calculate_button.isEnabled() is True


def test_feature_extraction_widget_launches_new_key_without_dialog(qtbot, sdata_blobs: SpatialData) -> None:
    widget = _ready_widget(qtbot, sdata_blobs, "features_new")
    recorder = _record_launches(widget)

    widget.calculate_button.click()

    assert recorder.dialogs == []
    assert recorder.launches == [{"overwrite_feature_key": False, "confirmed_existing_entry": "absent"}]
    # The launch carries the table's dirty state, for recording the job's result.
    (dirty_snapshot,) = recorder.dirty_snapshots
    assert isinstance(dirty_snapshot, TableDirtySnapshot)
    assert dirty_snapshot.sdata is sdata_blobs
    assert dirty_snapshot.table_name == "table"


def test_feature_extraction_widget_confirms_regional_update_of_compatible_matrix(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    calculate_feature_matrix(
        sdata_blobs,
        table_name="table",
        feature_key="features_new",
        triplets=(FeatureExtractionTriplet("global", "blobs_labels", None),),
        feature_names=("area",),
    )
    widget = _ready_widget(qtbot, sdata_blobs, "features_new")
    recorder = _record_launches(widget)

    widget.calculate_button.click()

    assert recorder.dialogs == [("regional", ("features_new", "table", ("blobs_labels",)))]
    assert recorder.launches == [{"overwrite_feature_key": True, "confirmed_existing_entry": "compatible"}]


@pytest.mark.parametrize("confirm", [True, False])
def test_feature_extraction_widget_confirms_full_replacement_of_incompatible_matrix(
    qtbot,
    sdata_blobs: SpatialData,
    confirm: bool,
) -> None:
    table = sdata_blobs.tables["table"]
    table.obsm["existing_features"] = np.zeros((table.n_obs, 1))
    widget = _ready_widget(qtbot, sdata_blobs, "existing_features")
    recorder = _record_launches(widget, confirm=confirm)

    widget.calculate_button.click()

    assert recorder.dialogs == [("full", ("existing_features", "it has no harpy feature metadata", ()))]
    expected_launches = [{"overwrite_feature_key": True, "confirmed_existing_entry": "incompatible"}]
    assert recorder.launches == (expected_launches if confirm else [])


def test_feature_extraction_widget_shows_check_errors_without_dialog(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    widget = _ready_widget(qtbot, sdata_blobs, "features_new")
    recorder = _record_launches(widget)

    def fail(*args: object, **kwargs: object) -> None:
        raise ValueError("rows differ")

    monkeypatch.setattr(feature_extraction_controller_module, "check_existing_feature_matrix", fail)

    widget.calculate_button.click()

    assert recorder.dialogs == []
    assert recorder.launches == []
    assert widget._feature_extraction_controller.status_kind == "error"
    assert widget._feature_extraction_controller.status_message == "Feature extraction: rows differ"


def test_feature_extraction_widget_blocks_launch_on_unsaved_feature_metadata_when_backed(
    qtbot,
    backed_sdata_blobs: SpatialData,
) -> None:
    widget = _ready_widget(qtbot, backed_sdata_blobs, "features_new")
    # As Object Classification's "register feature metadata" does for a custom matrix.
    widget._app_state.record_table_mutation(
        TableStateChangedEvent(
            sdata=backed_sdata_blobs,
            table_name="table",
            paths=frozenset({TableComponentPath("uns", ("feature_matrices", "features_new"))}),
            regions=(),
            change_kind="updated",
            source="test",
        )
    )
    recorder = _record_launches(widget)

    widget.calculate_button.click()

    assert recorder.dialogs == []
    assert recorder.launches == []
    assert widget._feature_extraction_controller.status_message == (
        'Feature extraction: feature matrix "features_new" has unsaved changes; write or reload the table first.'
    )


def test_feature_extraction_widget_refreshes_table_selection_after_controller_success(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    calls: list[str] = []

    original_refresh_table_names = widget._refresh_table_names
    original_bind_current_selection = widget._bind_current_selection

    def recording_refresh_table_names(*, preferred_existing_table_name: str | None = None) -> None:
        calls.append("refresh_table_names")
        original_refresh_table_names(preferred_existing_table_name=preferred_existing_table_name)

    def recording_bind_current_selection() -> None:
        calls.append("bind_current_selection")
        original_bind_current_selection()

    widget._refresh_table_names = recording_refresh_table_names  # type: ignore[method-assign]
    widget._bind_current_selection = recording_bind_current_selection  # type: ignore[method-assign]

    widget._on_controller_table_selection_refresh_required(
        FeatureExtractionResult(
            job_id=1,
            labels_names=("blobs_labels",),
            table_name="table",
            feature_key="features",
            regions=("blobs_labels",),
        )
    )

    assert calls == ["refresh_table_names", "bind_current_selection"]


def test_feature_extraction_widget_promotes_created_table_to_existing_selection(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    choose(widget.table_input, "Create table...")
    widget.new_table_name_line_edit.setText("new_table")
    add_morphology_feature(widget, "area")

    assert widget.selected_table_mode == "create"
    assert widget.selected_new_table_name == "new_table"
    assert widget._feature_extraction_controller.binding_state.create_table is True

    sdata_blobs.tables["new_table"] = sdata_blobs.tables["table"].copy()
    widget._on_controller_table_selection_refresh_required(
        FeatureExtractionResult(
            job_id=1,
            labels_names=("blobs_labels",),
            table_name="new_table",
            feature_key="features",
            regions=("blobs_labels",),
        )
    )

    expected_state = FeatureExtractionBindingState(
        sdata=sdata_blobs,
        triplets=(
            FeatureExtractionTriplet(
                coordinate_system="global",
                labels_name="blobs_labels",
                image_name=None,
                channels=None,
            ),
        ),
        table_name="new_table",
        create_table=False,
        feature_names=("area",),
        feature_key="features",
    )

    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "new_table"
    assert widget.selected_new_table_name is None
    assert widget.new_table_name_line_edit.isHidden()
    assert widget._feature_extraction_controller.binding_state == expected_state


def test_feature_extraction_widget_uses_existing_overwrite_prompt_after_created_table_promotion(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    choose(widget.table_input, "Create table...")
    widget.new_table_name_line_edit.setText("new_table")
    add_morphology_feature(widget, "area")

    sdata_blobs.tables["new_table"] = sdata_blobs.tables["table"].copy()
    sdata_blobs.tables["new_table"].obsm["features"] = np.zeros((sdata_blobs.tables["new_table"].n_obs, 1))
    widget._on_controller_table_selection_refresh_required(
        FeatureExtractionResult(
            job_id=1,
            labels_names=("blobs_labels",),
            table_name="new_table",
            feature_key="features",
            regions=("blobs_labels",),
        )
    )

    recorder = _record_launches(widget)

    assert widget.selected_table_mode == "existing"
    assert widget._feature_extraction_controller.binding_state.create_table is False

    widget.calculate_button.click()

    assert recorder.dialogs == [("full", ("features", "it has no harpy feature metadata", ()))]
    assert recorder.launches == [{"overwrite_feature_key": True, "confirmed_existing_entry": "incompatible"}]


def _launch_create_table_job(qtbot, sdata: SpatialData) -> tuple[FeatureExtractionWidget, _DeferredWorker]:
    viewer = make_viewer_with_shared_sdata(sdata)
    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)
    worker = _DeferredWorker()
    widget._feature_extraction_controller._create_feature_extraction_worker = lambda _job: worker  # type: ignore[method-assign]
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    choose(widget.table_input, "Create table...")
    widget.new_table_name_line_edit.setText("new_table")
    add_morphology_feature(widget, "area")
    widget.calculate_button.click()
    assert worker.started is True
    return widget, worker


def _return_created_table(sdata: SpatialData, worker: _DeferredWorker) -> None:
    # Stands in for harpy, which creates the table before the worker returns.
    sdata.tables["new_table"] = sdata.tables["table"].copy()
    worker.returned.emit(
        FeatureExtractionResult(
            job_id=1,
            labels_names=("blobs_labels",),
            table_name="new_table",
            feature_key="features",
            regions=("blobs_labels",),
        )
    )
    worker.finished.emit()


def test_feature_extraction_widget_reports_write_after_promoting_table_created_by_active_job(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    widget, worker = _launch_create_table_job(qtbot, sdata_blobs)
    controller = widget._feature_extraction_controller

    _return_created_table(sdata_blobs, worker)

    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "new_table"
    assert controller.has_job_in_flight is False
    assert controller.status_kind == "success"
    assert controller.status_message.startswith('Feature extraction: wrote "features" into table "new_table"')
    assert widget.calculate_button.isEnabled()


def test_feature_extraction_widget_lists_table_created_by_detached_job_and_keeps_selection(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    widget, worker = _launch_create_table_job(qtbot, sdata_blobs)
    choose(widget.table_input, "table")

    assert "new_table" not in widget.table_input.choices()

    _return_created_table(sdata_blobs, worker)

    assert "new_table" in widget.table_input.choices()
    assert widget.table_input.value() == "table"
    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "table"
    assert widget._feature_extraction_controller.binding_state.table_name == "table"
    assert widget._feature_extraction_controller.status_message == "Feature extraction: ready to calculate."


def test_feature_extraction_widget_promotes_table_created_by_detached_job_that_is_still_the_target(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    widget, worker = _launch_create_table_job(qtbot, sdata_blobs)
    # Changing only the key detaches the job; "new_table" stays the create-table target.
    widget.output_key_line_edit.setText("features_2")

    assert widget._feature_extraction_controller.status_message == (
        "Feature extraction: waiting for the previous calculation to finish writing."
    )

    _return_created_table(sdata_blobs, worker)

    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "new_table"
    assert widget._feature_extraction_controller.binding_state.create_table is False
    assert widget._feature_extraction_controller.binding_state.feature_key == "features_2"


def test_feature_extraction_widget_records_feature_matrix_change_in_shared_app_state(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    app_state = get_or_create_app_state(viewer)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    result = FeatureExtractionResult(
        job_id=1,
        labels_names=("blobs_labels",),
        table_name="table",
        feature_key="features_new",
        regions=("blobs_labels",),
        change_kind="created",
    )

    with qtbot.waitSignal(app_state.table_state_changed) as blocker:
        widget._on_controller_feature_matrix_changed(result)

    event = blocker.args[0]
    assert isinstance(event, TableStateChangedEvent)
    assert event.paths == frozenset(
        {
            TableComponentPath("obsm", ("features_new",)),
            TableComponentPath("uns", ("feature_matrices", "features_new")),
        }
    )
    assert event.regions == ("blobs_labels",)
    assert app_state.is_table_dirty(sdata_blobs, "table") is True


def test_feature_extraction_widget_records_backed_result_as_persisted_with_its_launch_snapshot(
    qtbot,
    monkeypatch,
    backed_sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(backed_sdata_blobs)
    app_state = get_or_create_app_state(viewer)
    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)
    unrelated_path = TableComponentPath("obs", ("user_class",))
    # Unsaved changes elsewhere in the table do not block a launch.
    app_state.record_table_mutation(
        TableStateChangedEvent(
            sdata=backed_sdata_blobs,
            table_name="table",
            paths=frozenset({unrelated_path}),
            regions=("blobs_labels",),
            change_kind="updated",
            source="test",
        )
    )
    dirty_snapshot = app_state.snapshot_table_dirty_state(backed_sdata_blobs, "table")
    result = FeatureExtractionResult(
        job_id=1,
        labels_names=("blobs_labels",),
        table_name="table",
        feature_key="features_new",
        regions=("blobs_labels",),
        change_kind="created",
        dirty_snapshot=dirty_snapshot,
    )
    recorded_snapshots: list[TableDirtySnapshot | None] = []
    record_persisted_table_change = app_state.record_persisted_table_change

    def spy(event: TableStateChangedEvent, snapshot: TableDirtySnapshot | None = None) -> None:
        recorded_snapshots.append(snapshot)
        record_persisted_table_change(event, snapshot)

    monkeypatch.setattr(app_state, "record_persisted_table_change", spy)

    with qtbot.waitSignal(app_state.table_state_changed) as blocker:
        widget._on_controller_feature_matrix_changed(result)

    assert blocker.args[0].paths == {
        TableComponentPath("obsm", ("features_new",)),
        TableComponentPath("uns", ("feature_matrices", "features_new")),
    }
    # The widget records the result with the job's own launch snapshot.
    assert len(recorded_snapshots) == 1
    assert recorded_snapshots[0] is dirty_snapshot
    # harpy already wrote the key's paths, so recording the result as persisted
    # never marks them dirty (unlike `record_table_mutation`); other unsaved
    # changes stay dirty.
    assert app_state.snapshot_table_dirty_state(backed_sdata_blobs, "table").paths == {unrelated_path}


def test_feature_extraction_widget_adopts_reloaded_feature_matrix_state_without_republishing(
    qtbot,
    backed_sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(backed_sdata_blobs)
    app_state = get_or_create_app_state(viewer)
    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    add_morphology_feature(widget, "area")
    widget.output_key_line_edit.setText("features_1")
    table = backed_sdata_blobs.tables["table"]
    del table.obsm["features_1"]
    events: list[TableStateChangedEvent] = []
    app_state.table_state_changed.connect(events.append)
    persistence = PersistenceController(app_state)
    persistence.bind(backed_sdata_blobs, "table", "blobs_labels")

    persistence.reload_table_state()

    assert "features_1" in table.obsm
    assert widget.selected_table_name == "table"
    assert widget.selected_feature_key == "features_1"
    assert widget._feature_extraction_controller.binding_state.table_name == "table"
    assert widget._feature_extraction_controller.binding_state.feature_key == "features_1"
    assert [event.change_kind for event in events] == ["reloaded"]


def test_feature_extraction_widget_clears_when_shared_sdata_is_cleared(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    app_state = get_or_create_app_state(viewer)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)

    assert widget.selected_segmentation_name == "blobs_labels"

    app_state.clear_sdata(discard_current=True)

    assert widget.selected_segmentation_name is None
    assert widget.selected_spatialdata is None
    assert widget.selected_image_name is None
    assert widget.selected_table_name is None
    assert widget.selected_table_mode is None
    assert widget.selected_new_table_name is None
    assert widget.selected_coordinate_system is None
    assert widget.segmentation_input.choices() == ()
    assert widget.segmentation_input.isEnabled() is False
    assert widget.image_input.choices() == ()
    assert widget.image_input.isEnabled() is False
    assert widget.table_input.choices() == ()
    assert widget.table_input.isEnabled() is False
    assert widget.table_input.placeholderText() == "Add a coordinate system first"
    assert widget.new_table_name_line_edit.isHidden()
    assert widget.coordinate_system_list.choices() == ()
    assert widget.coordinate_system_list.values() == ()
    assert widget.triplet_card.isHidden()
    assert widget.calculate_button.isEnabled() is False
    assert "No SpatialData Loaded" in widget.status_card.text()
    assert "shared Spatiato state" in unescape(widget.status_card.text())

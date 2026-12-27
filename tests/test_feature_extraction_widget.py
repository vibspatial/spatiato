from __future__ import annotations

from html import unescape
from types import SimpleNamespace

import numpy as np
import pytest
from _choice_input import choose
from _napari_fakes import ActiveLayerSelection, EventEmitter
from napari.layers import Labels
from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QCheckBox, QLabel, QLineEdit, QScrollArea
from spatialdata import SpatialData
from spatialdata.models import Image2DModel, Labels2DModel
from spatialdata.transformations import Identity

import spatiato.widgets.feature_extraction.controller as feature_extraction_controller_module
import spatiato.widgets.feature_extraction.widget as feature_extraction_widget_module
from spatiato._app_state import TableDirtySnapshot, TableStateChangedEvent, get_or_create_app_state
from spatiato.core.feature_extraction import calculate_feature_matrix
from spatiato.core.persistence import TableComponentPath
from spatiato.core.spatialdata import (
    SpatialDataFeatureExtractionImageDiscovery,
    SpatialDataFeatureExtractionLabelDiscovery,
    SpatialDataImageOption,
    SpatialDataLabelsOption,
)
from spatiato.widgets.common.inputs import SearchableChoiceInput
from spatiato.widgets.common.scroll_area import _ScrollBarSpaceReserver
from spatiato.widgets.common.status_card import STATUS_CARD_PALETTE
from spatiato.widgets.common.stylesheets import MAIN_ACTION_BUTTON_STYLESHEET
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


def make_label_discovery(
    *,
    coordinate_system: str,
    options: list[SpatialDataLabelsOption],
    unavailable_label_count: int = 0,
) -> SpatialDataFeatureExtractionLabelDiscovery:
    return SpatialDataFeatureExtractionLabelDiscovery(
        coordinate_system=coordinate_system,
        eligible_label_options=options,
        coordinate_system_labels_count=len(options) + unavailable_label_count,
        unavailable_label_count=unavailable_label_count,
    )


def make_image_discovery(
    *,
    coordinate_system: str,
    labels_name: str,
    options: list[SpatialDataImageOption],
    unavailable_image_count: int = 0,
) -> SpatialDataFeatureExtractionImageDiscovery:
    return SpatialDataFeatureExtractionImageDiscovery(
        coordinate_system=coordinate_system,
        labels_name=labels_name,
        eligible_image_options=options,
        coordinate_system_image_count=len(options) + unavailable_image_count,
        unavailable_image_count=unavailable_image_count,
    )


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
    assert "No SpatialData Loaded" in widget.selection_status.text()
    assert "shared Spatiato state" in unescape(widget.selection_status.text())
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)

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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    assert "Choose Coordinate Systems" in widget.selection_status.text()
    assert widget.selected_spatialdata is sdata_blobs


def test_feature_extraction_widget_shortens_long_coordinate_system_names(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    coordinate_system = "global_long_coordinate_system_name_" + "x" * 80
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: [coordinate_system],
    )
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)
    widget.resize(430, 900)
    widget.show()
    qtbot.waitExposed(widget)

    add_coordinate_system(widget, coordinate_system)

    name_label = widget.coordinate_system_list.row_for(coordinate_system).name_label
    qtbot.waitUntil(lambda: "…" in name_label.text())
    assert coordinate_system in _tooltip_text(name_label)
    title = widget.triplet_card_title
    assert title.text() != coordinate_system
    assert "…" in title.text()
    assert coordinate_system in _tooltip_text(title)

    selection_status_text = unescape(widget.selection_status.text())
    assert "Batch Incomplete" in selection_status_text
    assert coordinate_system not in selection_status_text
    assert "…" in selection_status_text
    assert coordinate_system in _tooltip_text(widget.selection_status)


def test_feature_extraction_widget_refreshes_when_shared_sdata_changes(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = DummyViewer()
    app_state = get_or_create_app_state(viewer)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    assert widget.segmentation_input.choices() == ()
    assert "No SpatialData Loaded" in widget.selection_status.text()

    app_state.set_sdata(sdata_blobs)

    assert widget.coordinate_system_list.choices() == ("global",)
    assert widget.coordinate_system_list.values() == ()
    assert widget.selected_coordinate_system is None
    assert widget.selected_segmentation_name is None
    assert widget.selected_image_name is None
    assert widget.triplet_card.isHidden()
    assert "Choose Coordinate Systems" in widget.selection_status.text()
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
    assert "Choose Coordinate Systems" in widget.selection_status.text()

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
    assert "Batch Incomplete" in widget.selection_status.text()
    assert widget.selection_status.toolTip() == ""


def test_feature_extraction_widget_filters_labels_and_images_by_coordinate_system(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[
                SpatialDataLabelsOption(
                    labels_name=f"labels_{coordinate_system}",
                    display_name=f"labels_{coordinate_system}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[
                SpatialDataImageOption(
                    image_name=f"image_{coordinate_system}_{labels_name}",
                    display_name=f"image_{coordinate_system}_{labels_name}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_annotation_coverage",
        lambda sdata, table_name, labels_names: None,
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_region_instance_ids",
        lambda sdata, table_name, *, labels_names=None: None,
    )

    widget = FeatureExtractionWidget(viewer)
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
    assert widget.image_input.choices() == ("No image", "image_aligned_labels_aligned")
    assert widget.image_input.value() == "image_aligned_labels_aligned"
    assert widget.selected_image_name == "image_aligned_labels_aligned"
    assert widget.table_input.choices() == ("table", "Create table...")
    assert widget.table_input.value() == "table"
    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "table"

    add_coordinate_system(widget, "global")

    assert widget.selected_coordinate_system == "global"
    assert widget.segmentation_input.choices() == ("labels_global",)
    assert widget.selected_segmentation_name == "labels_global"
    assert widget.image_input.choices() == ("No image", "image_global_labels_global")
    assert widget.selected_image_name == "image_global_labels_global"
    assert widget.table_input.choices() == ("table", "Create table...")
    assert widget.selected_table_mode == "existing"
    assert widget.selected_table_name == "table"


def test_feature_extraction_widget_shows_the_card_of_the_selected_coordinate_system(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[
                SpatialDataLabelsOption(
                    labels_name=f"labels_{coordinate_system}",
                    display_name=f"labels_{coordinate_system}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[
                SpatialDataImageOption(
                    image_name=f"image_{coordinate_system}_{labels_name}",
                    display_name=f"image_{coordinate_system}_{labels_name}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_annotation_coverage",
        lambda sdata, table_name, labels_names: None,
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_region_instance_ids",
        lambda sdata, table_name, *, labels_names=None: None,
    )

    widget = FeatureExtractionWidget(viewer)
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
    assert coordinate_system_list.row_for("aligned").detail == "labels_aligned · image_aligned_labels_aligned"
    assert coordinate_system_list.row_for("global").detail == "labels_global · image_global_labels_global"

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
    assert "Choose Coordinate Systems" in widget.selection_status.text()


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


def _make_sdata(
    *,
    labels_by_coordinate_system: dict[str, list[str]],
    images_by_labels: dict[str, list[str]],
) -> SpatialData:
    """Build tiny real elements: the labels elements of each coordinate system, and the images of each labels element.

    A labels element is in every coordinate system that lists it, with an
    identity transform, and has a shape of its own. An image has the shape
    and the transforms of its labels element, so it fits that labels element
    only. There is no table.
    """
    coordinate_systems_by_labels: dict[str, list[str]] = {}
    for coordinate_system, labels_names in labels_by_coordinate_system.items():
        for labels_name in labels_names:
            coordinate_systems_by_labels.setdefault(labels_name, []).append(coordinate_system)
    unknown_labels_names = sorted(set(images_by_labels) - set(coordinate_systems_by_labels))
    if unknown_labels_names:
        raise ValueError(f"Images are given for labels elements in no coordinate system: {unknown_labels_names}.")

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
            images[image_name] = Image2DModel.parse(
                np.zeros((1, size, size)), dims=("c", "y", "x"), c_coords=["DAPI"], transformations=transformations
            )
    return SpatialData(labels=labels_elements, images=images)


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


def test_feature_extraction_widget_restores_explicit_triplet_when_returning_to_coordinate_system(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    aligned_label_1 = SpatialDataLabelsOption(
        labels_name="labels_aligned_1",
        display_name="labels_aligned_1",
        sdata=sdata_blobs,
        coordinate_systems=("aligned",),
    )
    aligned_label_2 = SpatialDataLabelsOption(
        labels_name="labels_aligned_2",
        display_name="labels_aligned_2",
        sdata=sdata_blobs,
        coordinate_systems=("aligned",),
    )
    global_label = SpatialDataLabelsOption(
        labels_name="labels_global",
        display_name="labels_global",
        sdata=sdata_blobs,
        coordinate_systems=("global",),
    )
    image_by_label = {
        "labels_aligned_1": SpatialDataImageOption(
            image_name="image_aligned_1",
            display_name="image_aligned_1",
            sdata=sdata_blobs,
            coordinate_systems=("aligned",),
        ),
        "labels_aligned_2": SpatialDataImageOption(
            image_name="image_aligned_2",
            display_name="image_aligned_2",
            sdata=sdata_blobs,
            coordinate_systems=("aligned",),
        ),
        "labels_global": SpatialDataImageOption(
            image_name="image_global",
            display_name="image_global",
            sdata=sdata_blobs,
            coordinate_systems=("global",),
        ),
    }

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[aligned_label_1, aligned_label_2] if coordinate_system == "aligned" else [global_label],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[image_by_label[labels_name]],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_annotation_coverage",
        lambda sdata, table_name, labels_names: None,
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_region_instance_ids",
        lambda sdata, table_name, *, labels_names=None: None,
    )

    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)

    assert widget.selected_coordinate_system is None
    add_coordinate_system(widget, "aligned")

    assert widget.selected_coordinate_system == "aligned"
    assert widget.selected_segmentation_name is None
    assert widget.selected_image_name is None

    select_segmentation(widget, "aligned", 1)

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


def test_feature_extraction_widget_excludes_duplicate_segmentation_across_visible_cards(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    shared_label = SpatialDataLabelsOption(
        labels_name="shared_labels",
        display_name="shared_labels",
        sdata=sdata_blobs,
        coordinate_systems=("aligned", "global"),
    )
    aligned_only_label = SpatialDataLabelsOption(
        labels_name="aligned_only",
        display_name="aligned_only",
        sdata=sdata_blobs,
        coordinate_systems=("aligned",),
    )
    global_only_label = SpatialDataLabelsOption(
        labels_name="global_only",
        display_name="global_only",
        sdata=sdata_blobs,
        coordinate_systems=("global",),
    )

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[shared_label, aligned_only_label]
            if coordinate_system == "aligned"
            else [shared_label, global_only_label],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )

    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "aligned", 0)
    select_coordinate_system(widget, "global")

    # "shared_labels" is taken, so "global_only" is the only one left, and the card fills it in.
    assert widget.segmentation_input.choices() == ("global_only",)
    assert widget.segmentation_input.value() == "global_only"
    assert "shared_labels" in widget.segmentation_note_label.text()
    assert "aligned" in widget.segmentation_note_label.text()


def test_feature_extraction_widget_excludes_later_selected_shared_segmentation_from_earlier_card_options(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    aligned_only_label = SpatialDataLabelsOption(
        labels_name="aligned_only",
        display_name="aligned_only",
        sdata=sdata_blobs,
        coordinate_systems=("aligned",),
    )
    shared_label = SpatialDataLabelsOption(
        labels_name="shared_labels",
        display_name="shared_labels",
        sdata=sdata_blobs,
        coordinate_systems=("aligned", "global"),
    )
    global_only_label = SpatialDataLabelsOption(
        labels_name="global_only",
        display_name="global_only",
        sdata=sdata_blobs,
        coordinate_systems=("global",),
    )

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[aligned_only_label, shared_label]
            if coordinate_system == "aligned"
            else [shared_label, global_only_label],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )

    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    add_coordinate_system(widget, "global")

    select_segmentation(widget, "aligned", 0)
    select_segmentation(widget, "global", 0)
    select_coordinate_system(widget, "aligned")

    assert widget.segmentation_input.value() == "aligned_only"
    assert widget.segmentation_input.choices() == ("aligned_only",)
    assert "shared_labels" in widget.segmentation_note_label.text()
    assert "global" in widget.segmentation_note_label.text()


def test_feature_extraction_widget_clears_blocked_remembered_segmentation_and_image_on_restore(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    shared_label = SpatialDataLabelsOption(
        labels_name="shared_labels",
        display_name="shared_labels",
        sdata=sdata_blobs,
        coordinate_systems=("aligned", "global"),
    )
    aligned_only_label = SpatialDataLabelsOption(
        labels_name="aligned_only",
        display_name="aligned_only",
        sdata=sdata_blobs,
        coordinate_systems=("aligned",),
    )
    # Two labels elements stay free in "aligned", so its card cannot fill one in.
    aligned_other_label = SpatialDataLabelsOption(
        labels_name="aligned_other",
        display_name="aligned_other",
        sdata=sdata_blobs,
        coordinate_systems=("aligned",),
    )
    global_only_label = SpatialDataLabelsOption(
        labels_name="global_only",
        display_name="global_only",
        sdata=sdata_blobs,
        coordinate_systems=("global",),
    )
    image_by_selection = {
        ("aligned", "shared_labels"): SpatialDataImageOption(
            image_name="image_aligned_shared",
            display_name="image_aligned_shared",
            sdata=sdata_blobs,
            coordinate_systems=("aligned",),
        ),
        ("global", "shared_labels"): SpatialDataImageOption(
            image_name="image_global_shared",
            display_name="image_global_shared",
            sdata=sdata_blobs,
            coordinate_systems=("global",),
        ),
    }

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[shared_label, aligned_only_label, aligned_other_label]
            if coordinate_system == "aligned"
            else [shared_label, global_only_label],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[]
            if (coordinate_system, labels_name) not in image_by_selection
            else [image_by_selection[(coordinate_system, labels_name)]],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )

    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    select_segmentation(widget, "aligned", 0)
    select_image(widget, "aligned", 1)

    remove_coordinate_system(widget, "aligned")

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    select_image(widget, "global", 1)

    add_coordinate_system(widget, "aligned")

    select_coordinate_system(widget, "global")
    assert widget.segmentation_input.value() == "shared_labels"
    assert widget.image_input.value() == "image_global_shared"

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


def test_feature_extraction_widget_hides_channel_selection_without_image(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    assert widget.selected_image_name is None
    assert widget.selected_extraction_channel_names is None
    assert widget.selected_extraction_channel_indices is None
    assert widget.channel_selection_label.isHidden()
    assert widget.channel_selection_container.isHidden()


def test_feature_extraction_widget_shows_selected_image_channels_and_defaults_to_no_selection(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    choose_choice(widget.image_input, 1)

    assert widget.selected_image_name == "blobs_image"
    assert [checkbox.text() for checkbox in widget._batch_channel_checkboxes] == ["0", "1", "2"]
    assert all(not checkbox.isChecked() for checkbox in widget._batch_channel_checkboxes)
    assert widget.selected_extraction_channel_names == ()
    assert widget.selected_extraction_channel_indices == ()
    assert not widget.channel_selection_label.isHidden()
    assert not widget.channel_selection_container.isHidden()


def test_feature_extraction_widget_blocks_intensity_features_without_selected_channels(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    widget.findChild(QCheckBox, "feature_checkbox_mean").setChecked(True)
    choose_choice(widget.image_input, 1)
    widget.output_key_line_edit.setText("features")

    # No channels are selected by default, so intensity feature extraction is blocked.
    assert widget.selected_extraction_channel_names == ()
    assert widget.calculate_button.isEnabled() is False
    assert not widget.intensity_features_hint.isHidden()
    assert "select at least one channel" in widget.intensity_features_hint.text().lower()

    # The same blocker also surfaces in the primary batch status, consistent with
    # other incomplete staged extraction targets.
    selection_status_text = unescape(widget.selection_status.text())
    assert "Batch Incomplete" in selection_status_text
    assert "select at least one channel" in selection_status_text.lower()
    assert f"color: {STATUS_CARD_PALETTE['info']['text']}" in widget.selection_status.styleSheet()
    assert widget.controller_feedback.isHidden()

    # Selecting a channel unblocks calculation and clears the hint.
    widget._batch_channel_checkboxes[0].setChecked(True)

    assert widget.selected_extraction_channel_names == ("0",)
    assert widget.calculate_button.isEnabled() is True
    assert widget.intensity_features_hint.isHidden()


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


def test_feature_extraction_widget_keeps_shared_channel_selector_visible_for_incompatible_later_image(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[
                SpatialDataLabelsOption(
                    labels_name=f"labels_{coordinate_system}",
                    display_name=f"labels_{coordinate_system}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[
                SpatialDataImageOption(
                    image_name=f"image_{coordinate_system}",
                    display_name=f"image_{coordinate_system}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_image_channel_names_from_sdata",
        lambda sdata, image_name: ["0", "1", "2"] if image_name == "image_aligned" else ["0", "2"],
    )

    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    select_segmentation(widget, "aligned", 0)
    select_image(widget, "aligned", 1)
    widget._batch_channel_checkboxes[0].setChecked(True)
    widget._batch_channel_checkboxes[2].setChecked(True)

    assert widget.selected_extraction_channel_names == ("0", "2")

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    select_image(widget, "global", 1)

    assert widget.selected_extraction_channel_names == ("0", "2")
    assert [checkbox.text() for checkbox in widget._batch_channel_checkboxes] == ["0", "1", "2"]
    assert not widget.channel_selection_label.isHidden()
    assert not widget.channel_selection_container.isHidden()
    assert widget.channel_selection_note_label.text() == "Channel names of selected images do not match."


def test_feature_extraction_widget_remembers_shared_channel_selection_by_schema(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)

    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[
                SpatialDataLabelsOption(
                    labels_name=f"labels_{coordinate_system}",
                    display_name=f"labels_{coordinate_system}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[
                SpatialDataImageOption(
                    image_name=f"image_{coordinate_system}",
                    display_name=f"image_{coordinate_system}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_image_channel_names_from_sdata",
        lambda sdata, image_name: ["0", "1", "2"] if image_name == "image_global" else ["a", "b"],
    )

    widget = FeatureExtractionWidget(viewer)
    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    select_image(widget, "global", 1)
    widget._batch_channel_checkboxes[0].setChecked(True)
    widget._batch_channel_checkboxes[2].setChecked(True)

    assert widget.selected_extraction_channel_names == ("0", "2")

    remove_coordinate_system(widget, "global")

    add_coordinate_system(widget, "aligned")
    select_segmentation(widget, "aligned", 0)
    select_image(widget, "aligned", 1)
    widget._batch_channel_checkboxes[1].setChecked(True)

    assert widget.selected_extraction_channel_names == ("b",)

    remove_coordinate_system(widget, "aligned")
    add_coordinate_system(widget, "global")

    select_segmentation(widget, "global", 0)
    select_image(widget, "global", 1)

    assert widget.selected_extraction_channel_names == ("0", "2")


def test_feature_extraction_widget_surfaces_duplicate_channel_names_as_batch_error_for_intensity_features(
    qtbot,
    monkeypatch,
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
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_image_channel_names_from_sdata",
        lambda sdata, image_name: (_ for _ in ()).throw(
            ValueError(
                "Image element `blobs_image` exposes duplicate channel names (`dup`), "
                "which spatiato does not support. "
                "Update the channel names in the SpatialData object with "
                "`sdata.set_channel_names(...)`."
            )
        ),
    )

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    choose_choice(widget.image_input, 1)
    widget.findChild(QCheckBox, "feature_checkbox_mean").setChecked(True)

    assert widget.selected_image_name == "blobs_image"
    assert widget.channel_selection_label.isHidden()
    assert widget.channel_selection_container.isHidden()
    assert widget.intensity_features_hint.text() == (
        "One or more selected images expose duplicate channel names. "
        'Rename channels with "sdata.set_channel_names(...)" or choose a different image.'
    )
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
    feature_widget._batch_channel_checkboxes[1].setChecked(True)
    feature_widget._batch_channel_checkboxes[2].setChecked(True)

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

    status_text = unescape(widget.selection_status.text())
    assert "Batch Ready" in status_text
    assert "global: blobs_labels (no image)" in status_text
    assert widget.selection_status.toolTip() == ""


def test_feature_extraction_widget_reports_one_line_per_checked_card_in_batch_ready_status(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_coordinate_system_names_from_sdata",
        lambda sdata: ["aligned", "global"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_label_discovery_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: make_label_discovery(
            coordinate_system=coordinate_system,
            options=[
                SpatialDataLabelsOption(
                    labels_name=f"labels_{coordinate_system}",
                    display_name=f"labels_{coordinate_system}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_spatialdata_feature_extraction_image_discovery_for_coordinate_system_and_label_from_sdata",
        lambda *, sdata, coordinate_system, labels_name: make_image_discovery(
            coordinate_system=coordinate_system,
            labels_name=labels_name,
            options=[
                SpatialDataImageOption(
                    image_name=f"image_{coordinate_system}_{labels_name}",
                    display_name=f"image_{coordinate_system}_{labels_name}",
                    sdata=sdata,
                    coordinate_systems=(coordinate_system,),
                )
            ],
        ),
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "get_annotating_table_names",
        lambda sdata, labels_name: ["table"],
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_annotation_coverage",
        lambda sdata, table_name, labels_names: None,
    )
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_region_instance_ids",
        lambda sdata, table_name, *, labels_names=None: None,
    )

    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "aligned")
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "aligned", 0)
    select_segmentation(widget, "global", 0)

    aligned_label = widget._triplet_card_states_by_coordinate_system["aligned"].selected_label_option
    global_label = widget._triplet_card_states_by_coordinate_system["global"].selected_label_option

    assert aligned_label is not None
    assert global_label is not None
    status_text = unescape(widget.selection_status.text())
    assert "Batch Ready" in status_text
    # Each labels element has one image, which the card fills in.
    assert f"aligned: {aligned_label.labels_name} and image_aligned_labels_aligned" in status_text
    assert f"global: {global_label.labels_name} and image_global_labels_global" in status_text
    assert widget.selection_status.toolTip() == ""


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
    assert "Batch Ready" in widget.selection_status.text()
    assert "global: blobs_multiscale_labels (no image)" in widget.selection_status.text()
    tooltip = unescape(widget.selection_status.toolTip()).replace("&#8203;", "").replace("\u200b", "")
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)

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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)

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
    controller_feedback_text = unescape(widget.controller_feedback.text())
    assert "Feature Extraction Ready" in controller_feedback_text
    assert 'ready to create table "features_table" and calculate.' in controller_feedback_text


def test_feature_extraction_widget_blocks_create_table_mode_for_missing_or_invalid_table_name(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    choose_choice(widget.segmentation_input, 1)
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)

    widget.new_table_name_line_edit.clear()

    assert widget.selected_table_mode == "create"
    assert widget.selected_new_table_name is None
    assert widget.calculate_button.isEnabled() is False
    assert "Table Not Ready" in widget.selection_status.text()
    assert "Enter a new table name." in widget.selection_status.text()
    assert "Enter a new table name." in unescape(widget.calculate_button.toolTip())
    assert widget._feature_extraction_controller.binding_state.triplets == ()

    widget.new_table_name_line_edit.setText("bad name")

    assert widget.calculate_button.isEnabled() is False
    assert "Choose a valid table name." in widget.selection_status.text()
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
    widget.new_table_name_line_edit.setText("table")

    assert widget.selected_table_mode == "create"
    assert widget.calculate_button.isEnabled() is False
    assert "Table Not Ready" in widget.selection_status.text()
    assert 'Table "table" already exists. Choose a different table name.' in widget.selection_status.text()
    assert 'Table "table" already exists. Choose a different table name.' in unescape(widget.calculate_button.toolTip())
    assert widget._feature_extraction_controller.binding_state.triplets == ()

    widget.new_table_name_line_edit.setText("TABLE")

    assert widget.calculate_button.isEnabled() is False
    assert "Table Not Ready" in widget.selection_status.text()
    assert 'Table "TABLE" already exists. Choose a different table name.' in widget.selection_status.text()
    assert 'Table "TABLE" already exists. Choose a different table name.' in unescape(widget.calculate_button.toolTip())
    assert widget._feature_extraction_controller.binding_state.triplets == ()


def test_feature_extraction_widget_uses_batch_table_error_as_status_tooltip(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    monkeypatch.setattr(
        feature_extraction_widget_module,
        "validate_table_region_instance_ids",
        lambda sdata, table_name, *, labels_names=None: (_ for _ in ()).throw(
            ValueError(
                "Table `table` cannot annotate labels element `blobs_labels` because "
                "`instance_id` contains duplicate values within that region: `1`, `2`."
            )
        ),
    )

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)

    tooltip = unescape(widget.selection_status.toolTip()).replace("&#8203;", "").replace("\u200b", "")
    assert "Table Not Ready" in widget.selection_status.text()
    assert "global: blobs_labels (no image)" in tooltip
    assert "duplicate values within that region" in tooltip


def test_feature_extraction_widget_exposes_grouped_feature_checkboxes(qtbot) -> None:
    widget = FeatureExtractionWidget()

    qtbot.addWidget(widget)

    scroll_area = widget.findChild(QScrollArea, "feature_extraction_scroll_area")
    assert scroll_area is not None
    # The page keeps one width whether or not it scrolls.
    assert scroll_area.findChild(_ScrollBarSpaceReserver) is not None
    assert scroll_area.widgetResizable()
    assert widget.intensity_features_group.title() == "Intensity features"
    assert widget.morphology_features_group.title() == "Morphology features"
    assert widget.calculate_button.styleSheet() == MAIN_ACTION_BUTTON_STYLESHEET
    assert widget.findChild(QCheckBox, "feature_checkbox_mean") is not None
    assert widget.findChild(QCheckBox, "feature_checkbox_var") is not None
    assert widget.findChild(QCheckBox, "feature_checkbox_area") is not None
    assert widget.findChild(QCheckBox, "feature_checkbox_perimeter") is not None
    assert widget.findChild(QCheckBox, "feature_extraction_overwrite_feature_key_checkbox") is None
    assert widget.intensity_features_hint.isHidden()


def test_feature_extraction_widget_places_feedback_above_main_controls(qtbot) -> None:
    widget = FeatureExtractionWidget()

    qtbot.addWidget(widget)

    content_layout = widget.scroll_content.layout()

    def widget_index(target) -> int:
        for index in range(content_layout.count()):
            item = content_layout.itemAt(index)
            if item.widget() is target:
                return index
        return -1

    selection_status_index = widget_index(widget.selection_status)
    controller_feedback_index = widget_index(widget.controller_feedback)
    triplet_card_index = widget_index(widget.triplet_card)

    assert selection_status_index >= 0
    assert controller_feedback_index >= 0
    assert triplet_card_index >= 0
    assert selection_status_index < triplet_card_index
    assert controller_feedback_index < triplet_card_index


def test_feature_extraction_widget_reads_back_feature_selection_and_output_key(qtbot) -> None:
    widget = FeatureExtractionWidget()

    qtbot.addWidget(widget)

    widget.findChild(QCheckBox, "feature_checkbox_mean").setChecked(True)
    widget.findChild(QCheckBox, "feature_checkbox_var").setChecked(True)
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
    widget.output_key_line_edit.setText("object_features")

    assert widget.selected_feature_names == ("mean", "var", "area")
    assert widget.selected_feature_key == "object_features"
    assert widget.overwrite_feature_key is False
    assert not widget.intensity_features_hint.isHidden()
    assert "choose an image" in widget.intensity_features_hint.text()


def test_feature_extraction_widget_hides_intensity_warning_when_image_is_selected(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    choose_choice(widget.image_input, 1)
    widget.findChild(QCheckBox, "feature_checkbox_mean").setChecked(True)
    widget._batch_channel_checkboxes[0].setChecked(True)

    assert widget.selected_image_name == "blobs_image"
    assert widget.intensity_features_hint.isHidden()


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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    widget.findChild(QCheckBox, "feature_checkbox_mean").setChecked(True)
    choose_choice(widget.image_input, 1)
    widget._batch_channel_checkboxes[0].setChecked(True)
    widget._batch_channel_checkboxes[2].setChecked(True)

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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
    widget.output_key_line_edit.setText("features")

    assert widget.calculate_button.isEnabled() is True
    assert widget.calculate_button.toolTip() == ""
    controller_feedback_text = unescape(widget.controller_feedback.text())
    assert "Feature Extraction Ready" in controller_feedback_text
    assert "ready to calculate." in controller_feedback_text.lower()


def test_feature_extraction_widget_blocks_spatialdata_invalid_feature_key(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
    widget.output_key_line_edit.setText("features tst")

    assert widget.calculate_button.isEnabled() is False
    tooltip = unescape(widget.calculate_button.toolTip())
    assert "choose a valid feature matrix key" in tooltip
    assert "alphanumeric characters, underscores, dots and hyphens" in tooltip
    feedback_text = unescape(widget.controller_feedback.text())
    assert "Feature Extraction Warning" in feedback_text
    assert "choose a valid feature matrix key" in feedback_text


def test_feature_extraction_widget_keeps_calculate_disabled_for_intensity_features_without_image(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    add_coordinate_system(widget, "global")
    select_segmentation(widget, "global", 0)
    widget.findChild(QCheckBox, "feature_checkbox_mean").setChecked(True)
    widget.output_key_line_edit.setText("features")

    assert widget.calculate_button.isEnabled() is False
    assert "choose an image for every extraction target" in unescape(widget.calculate_button.toolTip()).lower()
    assert "choose an image" in widget.intensity_features_hint.text()
    status_text = unescape(widget.selection_status.text())
    assert "Batch Incomplete" in status_text
    assert "global: choose an image" in status_text


def test_feature_extraction_widget_blocks_when_no_coordinate_system_is_checked(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)

    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
    widget.output_key_line_edit.setText("features")
    assert widget.coordinate_system_list.values() == ()
    widget._bind_current_selection()

    assert widget.selected_coordinate_system is None
    assert "Choose Coordinate Systems" in widget.selection_status.text()
    assert widget.calculate_button.isEnabled() is False
    assert "choose one or more coordinate systems" in unescape(widget.calculate_button.toolTip()).lower()


def test_feature_extraction_widget_does_not_launch_controller_while_calculation_is_disabled(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = make_viewer_with_shared_sdata(sdata_blobs)
    widget = FeatureExtractionWidget(viewer)

    qtbot.addWidget(widget)
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)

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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)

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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    widget.findChild(QCheckBox, "feature_checkbox_area").setChecked(True)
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
    assert "No SpatialData Loaded" in widget.selection_status.text()
    assert "shared Spatiato state" in unescape(widget.selection_status.text())
